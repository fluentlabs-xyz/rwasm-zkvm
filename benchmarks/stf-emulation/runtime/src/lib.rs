//! Benchmark-only whole-transaction rWasm interpreter with shared storage and nested rollback.
#![no_std]
extern crate alloc;
use alloc::{rc::Rc, sync::Arc, vec, vec::Vec};
use core::cell::RefCell;
use fluentbase_types::{import_linker_v1_preview, ExitCode, SysFuncIdx};
use rwasm::{
    ExecutionEngine, ImportLinker, RwasmModule, RwasmStore, StoreTr, TrapCode, TypedCaller, Value,
};
use rwasm_stf_types::{
    abi, hash, Call, Context, Hash, Journal, Outcome, Policy, Request, Snapshot,
};
use serde::{Deserialize, Serialize};

pub type Result<T> = core::result::Result<T, &'static str>;
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Input {
    pub transaction: Hash,
    pub request: Request,
    pub context: Context,
    pub policy: Policy,
    pub initial: Snapshot,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Frame {
    pub request: Request,
    pub outcome: Outcome,
    pub calls: Vec<Call>,
}
/// Common projection of the authenticated native receipt and the emulated execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Output {
    pub transaction: Hash,
    pub request: Request,
    pub context: Context,
    pub policy: Policy,
    pub initial_state: Hash,
    pub final_state: Hash,
    pub snapshot: Snapshot,
    pub outcome: Outcome,
    pub frames: Vec<Frame>,
}
impl Output {
    pub fn digest(&self) -> Hash {
        hash(b"rwasm/stf/emulation-comparison/v1\0", self)
    }
}
/// These artifacts must be compiled/approved before embedding them in a proving guest.
#[derive(Clone)]
pub struct Program {
    pub code_hash: Hash,
    pub selector: u32,
    pub module: RwasmModule,
}
struct Shared {
    programs: Vec<Program>,
    linker: Arc<ImportLinker>,
    context: Context,
    policy: Policy,
    journal: Journal,
    frames: Vec<Option<Frame>>,
    calls: u32,
    io: u64,
    fuel: u64,
    fatal: Option<&'static str>,
}
impl Shared {
    fn capacity(&self) -> Result<()> {
        if self.calls > self.policy.max_calls
            || self.io > u64::from(self.policy.max_io_bytes)
            || self.fuel > self.policy.max_total_fuel
        {
            return Err("emulation capacity exceeded");
        }
        Ok(())
    }
}
struct Invocation {
    shared: Rc<RefCell<Shared>>,
    frame: usize,
    depth: u32,
    request: Request,
    returned: Vec<u8>,
    output: Vec<u8>,
    exit: i32,
    halted: bool,
    calls: Vec<Call>,
}
/// All app instructions and all storage operations execute inside the proving guest.
/// No completed call tape, child outcome, final state or unverified app proof is input.
pub fn execute(programs: Vec<Program>, input: Input) -> Result<Output> {
    input.policy.validate()?;
    let journal = Journal::new(&input.initial, input.policy)?;
    let shared = Rc::new(RefCell::new(Shared {
        programs,
        linker: import_linker_v1_preview(),
        context: input.context,
        policy: input.policy,
        journal,
        frames: vec![],
        calls: 0,
        io: 0,
        fuel: 0,
        fatal: None,
    }));
    let outcome = invoke(shared.clone(), input.request.clone(), 0)?;
    let mut shared = shared.borrow_mut();
    let snapshot = shared.journal.snapshot();
    let frames = core::mem::take(&mut shared.frames)
        .into_iter()
        .map(|f| f.ok_or("unfinished application frame"))
        .collect::<Result<Vec<_>>>()?;
    Ok(Output {
        transaction: input.transaction,
        request: input.request,
        context: input.context,
        policy: input.policy,
        initial_state: input.initial.root(),
        final_state: snapshot.root(),
        snapshot,
        outcome,
        frames,
    })
}
fn invoke(shared: Rc<RefCell<Shared>>, request: Request, depth: u32) -> Result<Outcome> {
    let (module, linker, checkpoint, frame) = {
        let mut s = shared.borrow_mut();
        if depth >= s.policy.max_depth || s.frames.len() >= s.policy.max_frames as usize {
            return Err("frame/depth capacity exceeded");
        }
        let module = s
            .programs
            .iter()
            .find(|p| p.code_hash == request.code_hash && p.selector == request.state)
            .ok_or("unapproved module/selector")?
            .module
            .clone();
        s.fuel = s
            .fuel
            .checked_add(request.fuel_limit)
            .ok_or("fuel overflow")?;
        s.io = s.io.saturating_add(request.input.len() as u64);
        s.capacity()?;
        let frame = s.frames.len();
        s.frames.push(None);
        (module, s.linker.clone(), s.journal.clone(), frame)
    };
    let context = Invocation {
        shared: shared.clone(),
        frame,
        depth,
        request: request.clone(),
        returned: vec![],
        output: vec![],
        exit: 0,
        halted: false,
        calls: vec![],
    };
    let mut store = RwasmStore::new(
        linker,
        context,
        syscall,
        Some(request.fuel_limit),
        Some(1024),
    );
    let engine = ExecutionEngine::new();
    let initialized = engine.entrypoint(&mut store, &module);
    let during_initialization = initialized.is_err();
    let trap = initialized
        .and_then(|()| engine.execute(&mut store, &module, &[], &mut []))
        .err()
        .or_else(|| store.data().halted.then_some(TrapCode::ExecutionHalted));
    let remaining = store.remaining_fuel().ok_or("missing fuel accounting")?;
    let outcome = Outcome {
        result: 0,
        trap: trap.map(|t| t as u8),
        during_initialization,
        fuel_consumed: request.fuel_limit - remaining,
        fuel_remaining: remaining,
        exit_code: store.data().exit,
        output: store.data().output.clone(),
    };
    outcome.validate(request.fuel_limit)?;
    let calls = core::mem::take(&mut store.data_mut().calls);
    let mut s = shared.borrow_mut();
    if let Some(error) = s.fatal {
        return Err(error);
    }
    s.io = s.io.saturating_add(outcome.output.len() as u64);
    s.capacity()?;
    if outcome.status()? != 0 {
        s.journal = checkpoint;
    }
    s.frames[frame] = Some(Frame {
        request,
        outcome: outcome.clone(),
        calls,
    });
    Ok(outcome)
}
fn halt(caller: &mut TypedCaller<'_, Invocation>, exit: i32) -> TrapCode {
    caller.data_mut().exit = exit;
    caller.data_mut().halted = true;
    TrapCode::ExecutionHalted
}
fn syscall(
    caller: &mut TypedCaller<'_, Invocation>,
    id: u32,
    params: &[Value],
    result: &mut [Value],
) -> core::result::Result<(), TrapCode> {
    use SysFuncIdx::*;
    let p = |i: usize| {
        params
            .get(i)
            .and_then(|v| v.i32())
            .map(|v| v as u32 as usize)
            .ok_or(TrapCode::BadSignature)
    };
    match SysFuncIdx::from_repr(id).ok_or(TrapCode::UnknownExternalFunction)? {
        STATE => result[0] = Value::I32(caller.data().request.state as i32),
        INPUT_SIZE => result[0] = Value::I32(caller.data().request.input.len() as i32),
        OUTPUT_SIZE => result[0] = Value::I32(caller.data().returned.len() as i32),
        EXIT => {
            return Err(halt(
                caller,
                ExitCode::from(params[0].i32().ok_or(TrapCode::BadSignature)?).into_i32(),
            ))
        }
        RESUME => return Err(halt(caller, ExitCode::RootCallOnly as i32)),
        READ_INPUT | READ_OUTPUT => {
            let (dst, at, n) = (p(0)?, p(1)?, p(2)?);
            let bytes = if id == READ_INPUT as u32 {
                &caller.data().request.input
            } else {
                &caller.data().returned
            };
            if at > bytes.len() || n > bytes.len() - at {
                return Err(halt(caller, ExitCode::InputOutputOutOfBounds as i32));
            }
            let bytes = bytes[at..at + n].to_vec();
            caller.memory_write(dst, &bytes)?;
        }
        WRITE_OUTPUT => {
            let bytes = caller.memory_read_into_vec(p(0)?, p(1)?)?;
            if bytes.len() > 1024 * 1024 - caller.data().output.len() {
                return Err(TrapCode::IllegalOpcode);
            }
            caller.data_mut().output.extend(bytes);
        }
        EXEC => {
            let remaining = caller.remaining_fuel().ok_or(TrapCode::IllegalOpcode)?;
            let fuel_ptr = p(3)?;
            let fuel = if fuel_ptr == 0 {
                remaining
            } else {
                let bytes = caller.memory_read_into_vec(fuel_ptr, 16)?;
                u64::from_le_bytes(bytes[..8].try_into().unwrap()).min(remaining)
            };
            let code_hash = caller.memory_read_into_vec(p(0)?, 32)?.try_into().unwrap();
            let request = Request {
                code_hash,
                input: caller.memory_read_into_vec(p(1)?, p(2)?)?,
                state: p(4)? as u32,
                fuel_limit: fuel,
            };
            let (shared, depth, parent) = (
                caller.data().shared.clone(),
                caller.data().depth,
                caller.data().frame,
            );
            let (outcome, child) = {
                let mut s = shared.borrow_mut();
                s.calls = s.calls.checked_add(1).ok_or(TrapCode::IllegalOpcode)?;
                s.io = s.io.saturating_add(request.input.len() as u64);
                s.capacity().map_err(|_| TrapCode::IllegalOpcode)?;
                if request.code_hash == abi::STORAGE_READ || request.code_hash == abi::STORAGE_WRITE
                {
                    let context = s.context;
                    (
                        match s.journal.host(&request, context) {
                            Ok(outcome) => outcome,
                            Err(error) => {
                                s.fatal = Some(error);
                                return Err(TrapCode::IllegalOpcode);
                            }
                        },
                        None,
                    )
                } else {
                    let index = s.frames.len() as u32;
                    drop(s);
                    (
                        match invoke(shared.clone(), request.clone(), depth + 1) {
                            Ok(outcome) => outcome,
                            Err(error) => {
                                shared.borrow_mut().fatal = Some(error);
                                return Err(TrapCode::IllegalOpcode);
                            }
                        },
                        Some(index),
                    )
                }
            };
            {
                let mut s = shared.borrow_mut();
                s.io = s.io.saturating_add(outcome.output.len() as u64);
                s.capacity().map_err(|_| TrapCode::IllegalOpcode)?;
                if parent >= s.frames.len() {
                    return Err(TrapCode::IllegalOpcode);
                }
            }
            caller.try_consume_fuel(outcome.fuel_consumed)?;
            caller.data_mut().returned = outcome.output.clone();
            if fuel_ptr != 0 {
                let mut bytes = [0; 16];
                bytes[..8].copy_from_slice(&outcome.fuel_consumed.to_le_bytes());
                caller.memory_write(fuel_ptr, &bytes)?;
            }
            result[0] = Value::I32(outcome.status().map_err(|_| TrapCode::IllegalOpcode)?);
            caller.data_mut().calls.push(Call {
                request,
                outcome,
                child,
            });
        }
        _ => return Err(TrapCode::UnknownExternalFunction),
    }
    Ok(())
}
