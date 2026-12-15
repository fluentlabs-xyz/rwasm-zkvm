//! Benchmark-only, scoped executor selection for the v107 production STF driver.
//! All implementation and types come from the pinned interruption-session branch.
//! No global node executor is changed, and an uninstalled scope uses the original backend.
use fluentbase_types::{Address, BytecodeOrHash, B256};
use rwasm::{RwasmModule, TrapCode};
use std::{cell::RefCell, rc::Rc};
pub use upstream::session::InvocationResult;
#[cfg(feature = "native-exec")]
mod guest;
pub use upstream::*;

type Selected = Rc<RefCell<dyn RuntimeExecutor>>;
thread_local! { static SELECTED: RefCell<Option<Selected>> = const { RefCell::new(None) }; }
pub fn with_executor<T>(executor: Selected, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<Selected>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SELECTED.with(|selected| *selected.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(SELECTED.with(|selected| selected.borrow_mut().replace(executor)));
    run()
}
pub struct ScopedExecutor;
pub fn default_runtime_executor() -> ScopedExecutor {
    ScopedExecutor
}
impl ScopedExecutor {
    fn with<T>(&mut self, run: impl FnOnce(&mut dyn RuntimeExecutor) -> T) -> T {
        let executor = SELECTED.with(|selected| selected.borrow().clone());
        match executor {
            Some(executor) => run(&mut *executor.borrow_mut()),
            None => {
                #[cfg(feature = "native-exec")]
                {
                    run(&mut guest::GuestExecutor)
                }
                #[cfg(not(feature = "native-exec"))]
                {
                    run(&mut upstream::default_runtime_executor())
                }
            }
        }
    }
}
impl RuntimeExecutor for ScopedExecutor {
    fn execute_verified(
        &mut self,
        code: &VerifiedCode,
        address: Address,
        context: RuntimeContext,
    ) -> InvocationResult {
        self.with(|executor| executor.execute_verified(code, address, context))
    }
    fn warmup_verified(&mut self, code: &VerifiedCode, address: Address) {
        self.with(|executor| executor.warmup_verified(code, address));
    }

    fn execute(&mut self, code: BytecodeOrHash, context: RuntimeContext) -> InvocationResult {
        let address = match &code {
            BytecodeOrHash::Bytecode { address, .. } => *address,
            BytecodeOrHash::Hash(_) => Address::ZERO,
        };
        if let Some(verified) = upstream::verified_code::verified_code(code.code_hash()) {
            return self.execute_verified(&verified, address, context);
        }
        self.with(|executor| executor.execute(code, context))
    }
    fn resume(
        &mut self,
        id: u32,
        data: Vec<u8>,
        pointer: u32,
        fuel: u64,
        refund: i64,
        status: i32,
    ) -> InvocationResult {
        self.with(|executor| executor.resume(id, data, pointer, fuel, refund, status))
    }
    fn forget_runtime(&mut self, id: u32) {
        self.with(|executor| executor.forget_runtime(id));
    }
    fn warmup(&mut self, module: RwasmModule, hash: B256, address: Address) {
        if let Some(code) = upstream::verified_code::verified_code(hash) {
            return self.warmup_verified(&code, address);
        }
        self.with(|executor| executor.warmup(module, hash, address));
    }
    fn reset_call_id_counter(&mut self) {
        self.with(|executor| executor.reset_call_id_counter());
    }
    fn memory_read(&mut self, id: u32, offset: usize, buffer: &mut [u8]) -> Result<(), TrapCode> {
        self.with(|executor| executor.memory_read(id, offset, buffer))
    }
}
pub mod syscall_handler {
    use super::*;
    use fluentbase_types::{Bytes, ExitCode, CALL_STACK_LIMIT};
    use std::borrow::Cow;
    pub use upstream::syscall_handler::*;
    pub fn syscall_exec_impl<I: Into<BytecodeOrHash>>(
        context: &mut RuntimeContext,
        code: I,
        input: Cow<'_, [u8]>,
        fuel: u64,
        state: u32,
    ) -> (u64, i64, i32) {
        if context.call_depth >= CALL_STACK_LIMIT {
            return (fuel, 0, ExitCode::CallDepthOverflow.into_i32());
        }
        let child = RuntimeContext::default()
            .with_fuel_limit(fuel)
            .with_input(Bytes::from(input.into_owned()))
            .with_state(state)
            .with_call_depth(context.call_depth + 1);
        let result = super::default_runtime_executor().execute(code.into(), child);
        context.execution_result.return_data = result.output;
        (result.fuel_consumed, result.fuel_refunded, result.exit_code)
    }
    pub fn syscall_resume_impl(
        context: &mut RuntimeContext,
        id: u32,
        data: Vec<u8>,
        status: i32,
        fuel: u64,
        refund: i64,
        pointer: u32,
    ) -> Result<(u64, i64, i32), ExitCode> {
        if context.call_depth > 0 {
            return Err(ExitCode::RootCallOnly);
        }
        let result =
            super::default_runtime_executor().resume(id, data, pointer, fuel, refund, status);
        context.execution_result.return_data = result.output;
        Ok((result.fuel_consumed, result.fuel_refunded, result.exit_code))
    }
}
