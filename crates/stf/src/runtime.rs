//! Opt-in native OpenVM implementation of Fluentbase's contract runtime interface.
//! REVM remains responsible for authorization, journals, pricing and code resolution.
//! These operations discover witness data; they do not prove the surrounding block STF.
use anyhow::{ensure, Context, Result};
use fluentbase_runtime::{session::InvocationResult, RuntimeContext, RuntimeExecutor};
use fluentbase_types::{Address, BytecodeOrHash, ExitCode, SyscallInvocationParams, B256};
use rwasm::{RwasmModule, TrapCode};
use rwasm_openvm::{
    ExecutionOutcome, FluentOutcome, FrameCall, FrameProver, NativeFrame, NativeFrameEvent,
    StatelessLimits, StatelessRequest,
};
use std::collections::BTreeMap;

struct Pending {
    frame: NativeFrame,
    observed_fuel: u64,
}
/// A native contract backend. Unsupported privileged runtimes fail explicitly; there is no
/// interpreter fallback. The root must inspect `take_error` after block execution.
pub struct NativeRuntime {
    prover: FrameProver,
    system_prover: Option<FrameProver>,
    systems: BTreeMap<B256, NativeFrame>,
    system_pending: BTreeMap<u32, (B256, RuntimeContext)>,
    code: BTreeMap<B256, Vec<u8>>,
    pending: BTreeMap<u32, Pending>,
    next_id: u32,
    error: Option<String>,
    pub invocations: u64,
    pub interruptions: u64,
    pub resumptions: u64,
}
impl NativeRuntime {
    pub fn new(limits: StatelessLimits) -> Result<Self> {
        Ok(Self {
            prover: FrameProver::new_unified(limits)?,
            system_prover: None,
            systems: BTreeMap::new(),
            system_pending: BTreeMap::new(),
            code: BTreeMap::new(),
            pending: BTreeMap::new(),
            next_id: 1,
            error: None,
            invocations: 0,
            interruptions: 0,
            resumptions: 0,
        })
    }
    pub fn take_error(&mut self) -> Option<String> {
        self.error.take()
    }
    fn failure(&mut self, error: impl std::fmt::Display) -> InvocationResult {
        self.error.get_or_insert_with(|| error.to_string());
        InvocationResult {
            exit_code: ExitCode::UnexpectedFatalExecutionFailure.into_i32(),
            ..Default::default()
        }
    }
    fn advance(&mut self, mut pending: Pending, external: u64) -> Result<InvocationResult> {
        let consumed = pending.frame.fuel_consumed()?;
        let segment = consumed
            .checked_sub(pending.observed_fuel)
            .and_then(|v| v.checked_sub(external))
            .context("invalid native segment fuel accounting")?;
        pending.observed_fuel = consumed;
        match pending.frame.event()? {
            NativeFrameEvent::Call(_) => {
                let params = pending.frame.pending_parameters()?;
                let id = self.next_id;
                self.next_id = id
                    .checked_add(1)
                    .filter(|id| *id <= i32::MAX as u32)
                    .context("native continuation ID overflow")?;
                self.pending.insert(id, pending);
                self.interruptions += 1;
                Ok(InvocationResult {
                    exit_code: id as i32,
                    fuel_consumed: segment,
                    output: params.encode(),
                    ..Default::default()
                })
            }
            NativeFrameEvent::Complete(result) => Ok(InvocationResult {
                exit_code: crate::witness::outcome(&result)
                    .status()
                    .map_err(anyhow::Error::msg)?,
                // The existing framework burns the invocation allowance when store
                // instantiation traps, before a resumable runtime is created.
                fuel_consumed: if result.execution.during_initialization {
                    result
                        .execution
                        .fuel_consumed
                        .checked_add(result.execution.fuel_remaining)
                        .context("invalid initializer fuel accounting")?
                } else {
                    segment
                },
                output: result.output,
                ..Default::default()
            }),
        }
    }
    fn system_compiler(&mut self) -> Result<&FrameProver> {
        if self.system_prover.is_none() {
            let mut limits = StatelessLimits::default();
            limits.frame.max_compiled_instructions = 1 << 20;
            limits.frame.max_native_instructions = 1 << 24;
            limits.frame.max_execution_steps = 1 << 30;
            self.system_prover = Some(FrameProver::new_unified(limits)?);
        }
        Ok(self.system_prover.as_ref().unwrap())
    }
    fn system_context(context: &RuntimeContext) -> rwasm_openvm::FluentContext {
        rwasm_openvm::FluentContext {
            input: context.input.to_vec(),
            return_data: context.execution_result.return_data.clone(),
            state: context.state,
            max_output_bytes: StatelessLimits::default().max_output_bytes,
        }
    }
    fn complete_system(
        &mut self,
        hash: B256,
        context: RuntimeContext,
        frame: NativeFrame,
    ) -> Result<InvocationResult> {
        let NativeFrameEvent::Complete(outcome) = frame.event()? else {
            anyhow::bail!("system runtime attempted a contract-style interruption")
        };
        let consumed = frame.fuel_consumed()?;
        let status = if outcome.execution.trap.is_none() {
            outcome.execution.result as i32
        } else {
            crate::witness::outcome(&outcome)
                .status()
                .map_err(anyhow::Error::msg)?
        };
        if status == ExitCode::InterruptionCalled.into_i32() {
            let id = self.next_id;
            self.next_id = id
                .checked_add(1)
                .filter(|id| *id <= i32::MAX as u32)
                .context("native system continuation ID overflow")?;
            self.system_pending.insert(id, (hash, context));
            self.systems.insert(hash, frame);
            self.interruptions += 1;
            Ok(InvocationResult {
                exit_code: id as i32,
                fuel_consumed: consumed,
                output: outcome.output,
                ..Default::default()
            })
        } else {
            // A returned contract revert is a normal system entry result. Its cached
            // instance still holds suspended parent frames and must survive the child.
            if outcome.execution.trap.is_none() {
                self.systems.insert(hash, frame);
            }
            Ok(InvocationResult {
                exit_code: status,
                fuel_consumed: consumed,
                output: outcome.output,
                ..Default::default()
            })
        }
    }
    fn begin_system(
        &mut self,
        module: RwasmModule,
        hash: B256,
        address: Address,
        context: RuntimeContext,
    ) -> Result<InvocationResult> {
        ensure!(
            !fluentbase_types::is_engine_metered_precompile(&address),
            "engine-metered system runtime is not supported"
        );
        ensure!(
            context.state == fluentbase_types::STATE_MAIN,
            "native system deployment entry is not implemented"
        );
        ensure!(
            fluentbase_types::keccak256(module.serialize()) == hash,
            "system runtime preimage mismatch"
        );
        let frame = if let Some(mut frame) = self.systems.remove(&hash) {
            self.system_compiler()?.reenter_system_runtime(
                &mut frame,
                Self::system_context(&context),
                context.fuel_limit,
            )?;
            frame
        } else {
            let request = StatelessRequest {
                code_hash: hash.0,
                input: context.input.to_vec(),
                state: context.state,
                fuel_limit: context.fuel_limit,
            };
            let compiler = self.system_compiler()?;
            let program = compiler.compile_system_runtime(&module, &request)?;
            compiler.start(&program)?
        };
        self.invocations += 1;
        self.complete_system(hash, context, frame)
    }
    fn resume_system(
        &mut self,
        hash: B256,
        mut context: RuntimeContext,
        output: Vec<u8>,
        pointer: u32,
    ) -> Result<InvocationResult> {
        ensure!(
            pointer == 0,
            "native system resume fuel pointer is not implemented"
        );
        let mut frame = self
            .systems
            .remove(&hash)
            .context("native system instance missing")?;
        context.execution_result = InvocationResult {
            return_data: output,
            ..Default::default()
        };
        self.system_compiler()?.reenter_system_runtime(
            &mut frame,
            Self::system_context(&context),
            context.fuel_limit,
        )?;
        self.resumptions += 1;
        self.complete_system(hash, context, frame)
    }
    fn begin(&mut self, code: BytecodeOrHash, context: RuntimeContext) -> Result<InvocationResult> {
        let hash = match code {
            BytecodeOrHash::Bytecode {
                bytecode,
                hash,
                address,
            } => {
                if fluentbase_types::is_execute_using_system_runtime(&address) {
                    return self.begin_system(bytecode, hash, address, context);
                }
                let raw = bytecode.serialize();
                ensure!(
                    fluentbase_types::keccak256(&raw) == hash,
                    "noncanonical module preimage"
                );
                self.code.insert(hash, raw);
                hash
            }
            BytecodeOrHash::Hash(hash) => hash,
        };
        ensure!(
            context.call_depth > 0,
            "native application requires a root-owned caller"
        );
        let raw = self
            .code
            .get(&hash)
            .context("missing admitted native code preimage")?
            .clone();
        let request = StatelessRequest {
            code_hash: hash.0,
            input: context.input.to_vec(),
            state: context.state,
            fuel_limit: context.fuel_limit,
        };
        let compiled = self.prover.compile_admitted(&raw, &request, vec![])?;
        let frame = self.prover.start(&compiled)?;
        self.invocations += 1;
        self.advance(
            Pending {
                frame,
                observed_fuel: 0,
            },
            0,
        )
    }
    fn continue_frame(
        &mut self,
        id: u32,
        output: Vec<u8>,
        pointer: u32,
        fuel: u64,
        refunded: i64,
        status: i32,
    ) -> Result<InvocationResult> {
        if let Some((hash, context)) = self.system_pending.remove(&id) {
            return self.resume_system(hash, context, output, pointer);
        }
        let mut pending = self
            .pending
            .remove(&id)
            .context("unknown or consumed native continuation")?;
        let params: SyscallInvocationParams = pending.frame.pending_parameters()?;
        ensure!(
            pointer == params.fuel16_ptr && status <= 0 && fuel <= params.fuel_limit,
            "invalid native continuation response"
        );
        ensure!(refunded == 0, "native refund accounting is not implemented");
        let NativeFrameEvent::Call(request) = pending.frame.event()? else {
            anyhow::bail!("native continuation is not interrupted")
        };
        let outcome = FluentOutcome {
            execution: ExecutionOutcome {
                result: 0,
                trap: (status != 0).then_some(TrapCode::ExecutionHalted as u8),
                during_initialization: false,
                fuel_consumed: fuel,
                fuel_remaining: request.fuel_limit - fuel,
            },
            exit_code: status,
            output,
        };
        self.prover
            .resume(&mut pending.frame, FrameCall { request, outcome })?;
        self.resumptions += 1;
        self.advance(pending, fuel)
    }
}
impl RuntimeExecutor for NativeRuntime {
    fn execute(&mut self, code: BytecodeOrHash, context: RuntimeContext) -> InvocationResult {
        match self.begin(code, context) {
            Ok(result) => result,
            Err(error) => self.failure(error),
        }
    }
    fn resume(
        &mut self,
        id: u32,
        output: Vec<u8>,
        pointer: u32,
        fuel: u64,
        refunded: i64,
        status: i32,
    ) -> InvocationResult {
        match self.continue_frame(id, output, pointer, fuel, refunded, status) {
            Ok(result) => result,
            Err(error) => self.failure(error),
        }
    }
    fn forget_runtime(&mut self, id: u32) {
        self.pending.remove(&id);
        self.system_pending.remove(&id);
    }
    fn warmup(&mut self, module: RwasmModule, hash: B256, _address: Address) {
        let raw = module.serialize();
        if fluentbase_types::keccak256(&raw) == hash {
            self.code.insert(hash, raw);
        } else {
            self.failure("native warmup hash mismatch");
        }
    }
    fn reset_call_id_counter(&mut self) {
        self.pending.clear();
        self.system_pending.clear();
        self.next_id = 1;
    }
    fn memory_read(&mut self, id: u32, offset: usize, buffer: &mut [u8]) -> Result<(), TrapCode> {
        if let Some((hash, _)) = self.system_pending.get(&id) {
            let frame = self.systems.get(hash).ok_or(TrapCode::MemoryOutOfBounds)?;
            let bytes = frame
                .memory_read(offset, buffer.len())
                .map_err(|_| TrapCode::MemoryOutOfBounds)?;
            buffer.copy_from_slice(&bytes);
            return Ok(());
        }
        let pending = self.pending.get(&id).ok_or(TrapCode::MemoryOutOfBounds)?;
        let bytes = pending
            .frame
            .memory_read(offset, buffer.len())
            .map_err(|_| TrapCode::MemoryOutOfBounds)?;
        buffer.copy_from_slice(&bytes);
        Ok(())
    }
}
