//! Full STF guest-side adapter: all application execution crosses a root-only native boundary.
use super::*;
use fluent_native_abi::{Exchange, Reply, Request, REPLY_CAPACITY};
use std::collections::BTreeSet;

// Authenticated module residency lasts for this root execution, including transaction resets.
// A known hash denotes its already checked module, matching the canonical module cache.
thread_local! { static MODULES: RefCell<BTreeSet<B256>> = const { RefCell::new(BTreeSet::new()) }; }
fn authenticate(module: &RwasmModule, hash: B256) {
    MODULES.with(|modules| {
        let mut modules = modules.borrow_mut();
        if !modules.contains(&hash) {
            assert_eq!(
                fluentbase_types::keccak256(module.serialize()),
                hash,
                "native module preimage mismatch"
            );
            modules.insert(hash);
        }
    });
}
extern "C" {
    fn fluent_native_dispatch(exchange: *mut Exchange);
}
fn exchange(request: Request<'_>) -> [u32; fluent_native_abi::REPLY_WORDS] {
    let mut exchange = request.exchange();
    // SAFETY: the approved root's native bridge validates every request field and byte,
    // then writes a fixed reply. Reply slices refer to committed, app-inaccessible metadata.
    unsafe {
        fluent_native_dispatch(&mut exchange);
    }
    let words = exchange.reply;
    assert!(words[6] as usize + words[8] as usize <= REPLY_CAPACITY);
    assert!(words[9] <= 1);
    words
}
fn bytes(pointer: u32, length: u32) -> &'static [u8] {
    if length == 0 {
        return &[];
    }
    // SAFETY: the constrained bridge supplies bounded immutable slices in the reserved arena.
    unsafe { core::slice::from_raw_parts(pointer as *const u8, length as usize) }
}
fn call(request: Request<'_>) -> Reply {
    let words = exchange(request);
    Reply {
        status: words[0] as i32,
        consumed: u64::from(words[1]) | (u64::from(words[2]) << 32),
        refunded: (u64::from(words[3]) | (u64::from(words[4]) << 32)) as i64,
        output: bytes(words[5], words[6]).to_vec(),
        return_data: bytes(words[7], words[8]).to_vec(),
        memory_error: words[9] != 0,
    }
}
fn result(reply: Reply) -> InvocationResult {
    assert!(!reply.memory_error);
    InvocationResult {
        exit_code: reply.status,
        fuel_consumed: reply.consumed,
        fuel_refunded: reply.refunded,
        output: reply.output,
        return_data: reply.return_data,
    }
}
pub struct GuestExecutor;
impl RuntimeExecutor for GuestExecutor {
    fn execute_verified(
        &mut self,
        code: &VerifiedCode,
        address: Address,
        context: RuntimeContext,
    ) -> InvocationResult {
        result(call(Request::execute(
            &code.hash().0,
            &address.0 .0,
            &context.input,
            context.fuel_limit,
            context.state,
            context.call_depth,
        )))
    }
    fn warmup_verified(&mut self, code: &VerifiedCode, address: Address) {
        call(Request::warmup(&code.hash().0, &address.0 .0));
    }

    fn execute(&mut self, code: BytecodeOrHash, context: RuntimeContext) -> InvocationResult {
        let (hash, address) = match code {
            BytecodeOrHash::Bytecode {
                bytecode,
                hash,
                address,
            } => {
                authenticate(&bytecode, hash);
                (hash, address)
            }
            BytecodeOrHash::Hash(hash) => (hash, Address::ZERO),
        };
        result(call(Request::execute(
            &hash.0,
            &address.0 .0,
            &context.input,
            context.fuel_limit,
            context.state,
            context.call_depth,
        )))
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
        result(call(Request::resume(
            id, &output, pointer, fuel, refunded, status,
        )))
    }
    fn forget_runtime(&mut self, id: u32) {
        call(Request::forget(id));
    }
    fn reset_call_id_counter(&mut self) {
        call(Request::reset());
    }
    fn warmup(&mut self, module: RwasmModule, hash: B256, address: Address) {
        authenticate(&module, hash);
        call(Request::warmup(&hash.0, &address.0 .0));
    }
    fn memory_read(&mut self, id: u32, offset: usize, buffer: &mut [u8]) -> Result<(), TrapCode> {
        let words = exchange(Request::read(
            id,
            offset.try_into().map_err(|_| TrapCode::MemoryOutOfBounds)?,
            buffer
                .len()
                .try_into()
                .map_err(|_| TrapCode::MemoryOutOfBounds)?,
        ));
        if words[9] != 0 || words[6] as usize != buffer.len() {
            return Err(TrapCode::MemoryOutOfBounds);
        }
        buffer.copy_from_slice(bytes(words[5], words[6]));
        Ok(())
    }
}

// This marker must be replaced with a constrained switch by the full-block linker. Executing
// this ELF without that linker fails closed on the first application operation.
#[cfg(target_arch = "riscv32")]
core::arch::global_asm!(
    r#"
.section .text.fluent_native_dispatch;
.globl fluent_native_dispatch;
fluent_native_dispatch:
    .insn i 0x0b, 0, x0, x0, 255;
    ret;
"#
);
