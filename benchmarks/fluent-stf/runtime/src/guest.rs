//! Full STF guest-side adapter: all application execution crosses a root-only native boundary.
use super::*;
use fluent_native_abi::{Call, Exchange, Reply, REPLY_CAPACITY};
use sha2::{Digest, Sha256};

// The root is single-threaded. This buffer is reused between completed bridge calls, and no
// application can address it. The linker authenticates both the call digest and reply bytes.
#[no_mangle]
pub static mut FLUENT_NATIVE_REPLY: [u8; REPLY_CAPACITY] = [0; REPLY_CAPACITY];
extern "C" {
    fn fluent_native_dispatch(exchange: *mut Exchange);
}
fn call(request: Call) -> Reply {
    let encoded = postcard::to_allocvec(&request).expect("native request encoding");
    let mut exchange = Exchange {
        request_digest: Sha256::digest(encoded).into(),
        reply_pointer: core::ptr::addr_of_mut!(FLUENT_NATIVE_REPLY).cast::<u8>() as u32,
        reply_capacity: REPLY_CAPACITY as u32,
        reply_length: 0,
    };
    // SAFETY: the approved root's native bridge writes at most reply_capacity initialized bytes.
    unsafe {
        fluent_native_dispatch(&mut exchange);
    }
    assert!(exchange.reply_length <= exchange.reply_capacity);
    // SAFETY: bounded by the fixed buffer above, read only after the native call returns.
    let bytes = unsafe {
        core::slice::from_raw_parts(
            core::ptr::addr_of!(FLUENT_NATIVE_REPLY).cast::<u8>(),
            exchange.reply_length as usize,
        )
    };
    postcard::from_bytes(bytes).expect("native reply encoding")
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
    fn execute(&mut self, code: BytecodeOrHash, context: RuntimeContext) -> InvocationResult {
        let (hash, address) = match code {
            BytecodeOrHash::Bytecode {
                bytecode,
                hash,
                address,
            } => {
                assert_eq!(
                    fluentbase_types::keccak256(bytecode.serialize()),
                    hash,
                    "native module preimage mismatch"
                );
                (hash, address)
            }
            BytecodeOrHash::Hash(hash) => (hash, Address::ZERO),
        };
        result(call(Call::Execute {
            hash: hash.0,
            address: address.0 .0,
            input: context.input.to_vec(),
            fuel: context.fuel_limit,
            state: context.state,
            depth: context.call_depth,
        }))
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
        result(call(Call::Resume {
            id,
            output,
            pointer,
            fuel,
            refunded,
            status,
        }))
    }
    fn forget_runtime(&mut self, id: u32) {
        call(Call::Forget { id });
    }
    fn reset_call_id_counter(&mut self) {
        call(Call::Reset);
    }
    fn warmup(&mut self, module: RwasmModule, hash: B256, address: Address) {
        assert_eq!(fluentbase_types::keccak256(module.serialize()), hash);
        call(Call::Warmup {
            hash: hash.0,
            address: address.0 .0,
        });
    }
    fn memory_read(&mut self, id: u32, offset: usize, buffer: &mut [u8]) -> Result<(), TrapCode> {
        let reply = call(Call::Read {
            id,
            offset: offset.try_into().map_err(|_| TrapCode::MemoryOutOfBounds)?,
            length: buffer
                .len()
                .try_into()
                .map_err(|_| TrapCode::MemoryOutOfBounds)?,
        });
        if reply.memory_error || reply.output.len() != buffer.len() {
            return Err(TrapCode::MemoryOutOfBounds);
        }
        buffer.copy_from_slice(&reply.output);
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
