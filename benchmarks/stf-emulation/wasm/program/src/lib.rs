#![no_std]

extern crate alloc;
use alloc::{vec, vec::Vec};

#[global_allocator]
static ALLOCATOR: dlmalloc::GlobalDlmalloc = dlmalloc::GlobalDlmalloc;

#[link(wasm_import_module = "fluentbase_v1preview")]
extern "C" {
    fn _input_size() -> u32;
    fn _read(dst: *mut u8, offset: u32, len: u32);
    fn _write(src: *const u8, len: u32);
}

include!(concat!(env!("OUT_DIR"), "/programs.rs"));

#[no_mangle]
pub extern "C" fn main() {
    // Only the original invocation and snapshot enter the guest. All inner app execution,
    // fuel accounting, nested calls and journal rollback run in the canonical interpreter.
    let mut bytes = vec![0; unsafe { _input_size() } as usize];
    unsafe { _read(bytes.as_mut_ptr(), 0, bytes.len() as u32) };
    let input: stf_emulation::Input = postcard::from_bytes(&bytes).expect("invalid input");
    let output = stf_emulation::execute(programs(), input).expect("STF execution failed");
    let digest = output.digest();
    unsafe { _write(digest.as_ptr(), digest.len() as u32) };
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}
