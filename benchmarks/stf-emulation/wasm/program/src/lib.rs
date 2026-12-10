#![no_std]

extern crate alloc;
use alloc::{vec, vec::Vec};

#[global_allocator]
static ALLOCATOR: dlmalloc::GlobalDlmalloc = dlmalloc::GlobalDlmalloc;

#[cfg(not(feature = "powdr"))]
#[link(wasm_import_module = "fluentbase_v1preview")]
extern "C" {
    fn _input_size() -> u32;
    fn _read(dst: *mut u8, offset: u32, len: u32);
    fn _write(src: *const u8, len: u32);
}

include!(concat!(env!("OUT_DIR"), "/programs.rs"));

#[cfg(not(feature = "powdr"))]
#[no_mangle]
pub extern "C" fn main() {
    let mut bytes = vec![0; unsafe { _input_size() } as usize];
    unsafe { _read(bytes.as_mut_ptr(), 0, bytes.len() as u32) };
    let digest = run(&bytes);
    unsafe { _write(digest.as_ptr(), digest.len() as u32) };
}

fn run(bytes: &[u8]) -> [u8; 32] {
    // Only the original invocation and snapshot enter the guest. All inner app execution,
    // fuel accounting, nested calls and journal rollback run in the canonical interpreter.
    let input: stf_emulation::Input = postcard::from_bytes(bytes).expect("invalid input");
    #[cfg(not(feature = "wasmi"))]
    let output = stf_emulation::execute(programs(), input).expect("STF execution failed");
    #[cfg(feature = "wasmi")]
    let output = stf_wasm_emulation::execute(programs(), input).expect("Wasm STF execution failed");
    output.digest()
}

#[cfg(feature = "powdr")]
#[no_mangle]
pub static mut BENCH_INPUT: [u32; 1025] = [0; 1025];
#[cfg(feature = "powdr")]
#[no_mangle]
pub static mut BENCH_OUTPUT: [u32; 8] = [0; 8];

#[cfg(feature = "powdr")]
#[no_mangle]
pub extern "C" fn bench() {
    let pointer = core::ptr::addr_of!(BENCH_INPUT).cast::<u8>();
    // SAFETY: the aligned input cell is committed before execution and has no guest writer.
    let len = unsafe { pointer.cast::<u32>().read_volatile() } as usize;
    assert!(len <= 4096);
    let input = unsafe { core::slice::from_raw_parts(pointer.add(4), len) };
    let digest = run(input);
    // The adapter's final instructions publish these computed bytes through the normal
    // constrained load/store circuit. No expected result is supplied to the guest.
    for (i, word) in digest.chunks_exact(4).enumerate() {
        unsafe {
            core::ptr::addr_of_mut!(BENCH_OUTPUT)
                .cast::<u32>()
                .add(i)
                .write_volatile(u32::from_le_bytes(word.try_into().unwrap()));
        }
    }
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}
