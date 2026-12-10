//! Original Wasm apps interpreted by wasmi with the shared STF journal and policy.
#![no_std]
extern crate alloc;
use alloc::{rc::Rc, vec, vec::Vec};
use core::cell::RefCell;
use fluentbase_types::{import_linker_v1_preview, ExitCode, SysFuncIdx};
use rwasm_stf_types::{abi, Call, Context, Hash, Journal, Outcome, Policy, Request};
use stf_emulation::{Frame, Input, Output};
use wasmi::{Caller, Engine, Error, Module, Store, Val};

pub type Result<T> = core::result::Result<T, &'static str>;
#[derive(Clone)]
pub struct Program {
    pub code_hash: Hash,
    pub selector: u32,
    pub wasm: Vec<u8>,
}
struct Compiled {
    code_hash: Hash,
    selector: u32,
    module: Module,
}

fn host_error(message: &'static str) -> Error {
    Error::new(message)
}
fn memory_read(
    caller: &Caller<'_, Invocation>,
    ptr: usize,
    len: usize,
) -> core::result::Result<Vec<u8>, Error> {
    let memory = caller
        .get_export("__stf_memory")
        .and_then(wasmi::Extern::into_memory)
        .ok_or_else(|| host_error("missing memory"))?;
    let end = ptr
        .checked_add(len)
        .ok_or(wasmi::core::TrapCode::MemoryOutOfBounds)?;
    Ok(memory
        .data(caller)
        .get(ptr..end)
        .ok_or(wasmi::core::TrapCode::MemoryOutOfBounds)?
        .to_vec())
}
fn memory_write(
    caller: &mut Caller<'_, Invocation>,
    ptr: usize,
    bytes: &[u8],
) -> core::result::Result<(), Error> {
    let memory = caller
        .get_export("__stf_memory")
        .and_then(wasmi::Extern::into_memory)
        .ok_or_else(|| host_error("missing memory"))?;
    memory
        .write(caller, ptr, bytes)
        .map_err(|_| wasmi::core::TrapCode::MemoryOutOfBounds.into())
}
fn map_trap(code: wasmi::core::TrapCode) -> Result<u8> {
    use wasmi::core::TrapCode::*;
    Ok(match code {
        UnreachableCodeReached => rwasm::TrapCode::UnreachableCodeReached,
        MemoryOutOfBounds => rwasm::TrapCode::MemoryOutOfBounds,
        TableOutOfBounds => rwasm::TrapCode::TableOutOfBounds,
        IndirectCallToNull => rwasm::TrapCode::IndirectCallToNull,
        IntegerDivisionByZero => rwasm::TrapCode::IntegerDivisionByZero,
        IntegerOverflow => rwasm::TrapCode::IntegerOverflow,
        BadConversionToInteger => rwasm::TrapCode::BadConversionToInteger,
        StackOverflow => rwasm::TrapCode::StackOverflow,
        BadSignature => rwasm::TrapCode::BadSignature,
        OutOfFuel => rwasm::TrapCode::OutOfFuel,
        _ => return Err("unsupported Wasmi trap"),
    } as u8)
}

// Wasmi's safe host API addresses memory by export. Add only an export of memory 0;
// all original instruction, data and initializer section bytes remain unchanged.
fn expose_memory(bytes: &[u8]) -> Result<Vec<u8>> {
    fn leb(bytes: &[u8], at: &mut usize) -> Result<usize> {
        let mut word = 0usize;
        for shift in (0..35).step_by(7) {
            let b = *bytes.get(*at).ok_or("truncated Wasm")?;
            *at += 1;
            if shift == 28 && b > 15 {
                return Err("invalid Wasm length");
            }
            word |= usize::from(b & 127) << shift;
            if b & 128 == 0 {
                return Ok(word);
            }
        }
        Err("invalid Wasm LEB")
    }
    fn put(mut value: usize, out: &mut Vec<u8>) {
        loop {
            let b = (value & 127) as u8;
            value >>= 7;
            out.push(b | if value == 0 { 0 } else { 128 });
            if value == 0 {
                break;
            }
        }
    }
    if bytes.get(..8) != Some(b"\0asm\x01\0\0\0") {
        return Err("invalid Wasm header");
    }
    let mut out = bytes[..8].to_vec();
    let mut at = 8;
    let mut found = false;
    while at < bytes.len() {
        let start = at;
        let id = bytes[at];
        at += 1;
        let len = leb(bytes, &mut at)?;
        let end = at
            .checked_add(len)
            .filter(|&n| n <= bytes.len())
            .ok_or("invalid Wasm section")?;
        if id == 7 {
            let count = leb(bytes, &mut at)?;
            if at > end || found {
                return Err("invalid Wasm export section");
            }
            let mut section = Vec::new();
            put(count + 1, &mut section);
            section.extend_from_slice(&bytes[at..end]);
            put("__stf_memory".len(), &mut section);
            section.extend_from_slice(b"__stf_memory");
            section.extend_from_slice(&[2, 0]);
            out.push(id);
            put(section.len(), &mut out);
            out.extend(section);
            found = true;
        } else {
            out.extend_from_slice(&bytes[start..end]);
        }
        at = end;
    }
    if !found {
        return Err("Wasm entry export required");
    }
    Ok(out)
}

/// Compare application semantics across instruction engines without equating their fuel
/// schedules. Every proof still commits its own complete, unmodified fuel accounting.
pub fn application_projection(mut output: Output) -> Output {
    fn request(r: &mut Request) {
        r.fuel_limit = 0;
    }
    fn outcome(o: &mut Outcome) {
        o.fuel_consumed = 0;
        o.fuel_remaining = 0;
    }
    request(&mut output.request);
    outcome(&mut output.outcome);
    for frame in &mut output.frames {
        request(&mut frame.request);
        outcome(&mut frame.outcome);
        for call in &mut frame.calls {
            request(&mut call.request);
            outcome(&mut call.outcome);
        }
    }
    output
}
struct Shared {
    programs: Vec<Compiled>,
    engine: Engine,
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
    calls: Vec<Call>,
}
/// All app instructions and all storage operations execute inside the proving guest.
/// No completed call tape, child outcome, final state or unverified app proof is input.
pub fn execute(programs: Vec<Program>, input: Input) -> Result<Output> {
    input.policy.validate()?;
    let journal = Journal::new(&input.initial, input.policy)?;
    let mut config = wasmi::Config::default();
    config.consume_fuel(true).floats(false);
    let engine = Engine::new(&config);
    let mut compiled = Vec::new();
    for program in programs {
        if rwasm_stf_types::keccak(&program.wasm) != program.code_hash {
            return Err("Wasm code hash mismatch");
        }
        let bytes = expose_memory(&program.wasm)?;
        let module = Module::new(&engine, &bytes).map_err(|_| "invalid Wasm module")?;
        compiled.push(Compiled {
            code_hash: program.code_hash,
            selector: program.selector,
            module,
        });
    }
    let shared = Rc::new(RefCell::new(Shared {
        programs: compiled,
        engine,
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
    let (module, engine, checkpoint, frame) = {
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
        (module, s.engine.clone(), s.journal.clone(), frame)
    };
    let context = Invocation {
        shared: shared.clone(),
        frame,
        depth,
        request: request.clone(),
        returned: vec![],
        output: vec![],
        exit: 0,
        calls: vec![],
    };
    let mut store = Store::new(&engine, context);
    store
        .set_fuel(request.fuel_limit)
        .map_err(|_| "fuel setup failed")?;
    let mut linker = wasmi::Linker::new(&engine);
    let abi = import_linker_v1_preview();
    for import in module.imports() {
        let ty = import.ty().func().ok_or("non-function import")?.clone();
        let entry = abi
            .resolve_by_import_name(&rwasm::ImportName::new(import.module(), import.name()))
            .ok_or("unsupported Wasm import")?;
        if ty.params().len() != entry.params.len()
            || ty.results().len() != entry.result.len()
            || ty
                .params()
                .iter()
                .chain(ty.results())
                .any(|t| *t != wasmi::core::ValType::I32)
        {
            return Err("invalid Wasm import signature");
        }
        let id = entry.sys_func_idx;
        if !matches!(
            SysFuncIdx::from_repr(id),
            Some(
                SysFuncIdx::STATE
                    | SysFuncIdx::INPUT_SIZE
                    | SysFuncIdx::OUTPUT_SIZE
                    | SysFuncIdx::EXIT
                    | SysFuncIdx::RESUME
                    | SysFuncIdx::READ_INPUT
                    | SysFuncIdx::READ_OUTPUT
                    | SysFuncIdx::WRITE_OUTPUT
                    | SysFuncIdx::EXEC
            )
        ) {
            return Err("unsupported Wasmi host import");
        }
        linker
            .func_new(
                import.module(),
                import.name(),
                ty,
                move |mut caller, params, results| syscall(&mut caller, id, params, results),
            )
            .map_err(|_| "Wasm import linking failed")?;
    }
    let initialized = linker
        .instantiate(&mut store, &module)
        .and_then(|i| i.start(&mut store));
    let during_initialization = initialized.is_err();
    let execution = initialized.and_then(|i| {
        i.get_typed_func::<(), ()>(&store, "main")?
            .call(&mut store, ())
    });
    let trap = match execution {
        Ok(()) => None,
        Err(error) if error.i32_exit_status().is_some() => Some(rwasm_stf_types::abi::HALTED),
        Err(error) => Some(map_trap(
            error.as_trap_code().ok_or("unsupported Wasmi error")?,
        )?),
    };
    let remaining = store.get_fuel().map_err(|_| "missing fuel accounting")?;
    let outcome = Outcome {
        result: 0,
        trap,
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
fn halt(caller: &mut Caller<'_, Invocation>, exit: i32) -> Error {
    caller.data_mut().exit = exit;
    Error::i32_exit(exit)
}
fn syscall(
    caller: &mut Caller<'_, Invocation>,
    id: u32,
    params: &[Val],
    result: &mut [Val],
) -> core::result::Result<(), Error> {
    use SysFuncIdx::*;
    let p = |i: usize| {
        params
            .get(i)
            .and_then(|v| v.i32())
            .map(|v| v as u32 as usize)
            .ok_or_else(|| host_error("invalid host signature"))
    };
    match SysFuncIdx::from_repr(id).ok_or_else(|| host_error("unsupported host import"))? {
        STATE => result[0] = Val::I32(caller.data().request.state as i32),
        INPUT_SIZE => result[0] = Val::I32(caller.data().request.input.len() as i32),
        OUTPUT_SIZE => result[0] = Val::I32(caller.data().returned.len() as i32),
        EXIT => {
            return Err(halt(
                caller,
                ExitCode::from(
                    params[0]
                        .i32()
                        .ok_or_else(|| host_error("invalid host signature"))?,
                )
                .into_i32(),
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
            memory_write(caller, dst, &bytes)?;
        }
        WRITE_OUTPUT => {
            let bytes = memory_read(caller, p(0)?, p(1)?)?;
            if bytes.len() > 1024 * 1024 - caller.data().output.len() {
                return Err(host_error("host capacity exceeded"));
            }
            caller.data_mut().output.extend(bytes);
        }
        EXEC => {
            let remaining = caller.get_fuel()?;
            let fuel_ptr = p(3)?;
            let fuel = if fuel_ptr == 0 {
                remaining
            } else {
                let bytes = memory_read(caller, fuel_ptr, 16)?;
                u64::from_le_bytes(bytes[..8].try_into().unwrap()).min(remaining)
            };
            let code_hash = memory_read(caller, p(0)?, 32)?.try_into().unwrap();
            let request = Request {
                code_hash,
                input: memory_read(caller, p(1)?, p(2)?)?,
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
                s.calls = s
                    .calls
                    .checked_add(1)
                    .ok_or_else(|| host_error("host capacity exceeded"))?;
                s.io = s.io.saturating_add(request.input.len() as u64);
                s.capacity()
                    .map_err(|_| host_error("host capacity exceeded"))?;
                if request.code_hash == abi::STORAGE_READ || request.code_hash == abi::STORAGE_WRITE
                {
                    let context = s.context;
                    (
                        match s.journal.host(&request, context) {
                            Ok(outcome) => outcome,
                            Err(error) => {
                                s.fatal = Some(error);
                                return Err(host_error("host capacity exceeded"));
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
                                return Err(host_error("host capacity exceeded"));
                            }
                        },
                        Some(index),
                    )
                }
            };
            {
                let mut s = shared.borrow_mut();
                s.io = s.io.saturating_add(outcome.output.len() as u64);
                s.capacity()
                    .map_err(|_| host_error("host capacity exceeded"))?;
                if parent >= s.frames.len() {
                    return Err(host_error("host capacity exceeded"));
                }
            }
            let remaining = caller.get_fuel()?;
            if outcome.fuel_consumed > remaining {
                caller.set_fuel(0)?;
                return Err(wasmi::core::TrapCode::OutOfFuel.into());
            }
            caller.set_fuel(remaining - outcome.fuel_consumed)?;
            caller.data_mut().returned = outcome.output.clone();
            if fuel_ptr != 0 {
                let mut bytes = [0; 16];
                bytes[..8].copy_from_slice(&outcome.fuel_consumed.to_le_bytes());
                memory_write(caller, fuel_ptr, &bytes)?;
            }
            result[0] = Val::I32(
                outcome
                    .status()
                    .map_err(|_| host_error("host capacity exceeded"))?,
            );
            caller.data_mut().calls.push(Call {
                request,
                outcome,
                child,
            });
        }
        _ => return Err(host_error("unsupported host import")),
    }
    Ok(())
}
