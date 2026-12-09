#![no_std]
#![no_main]
extern crate alloc;

openvm::entry!(main);

// The host and independent verifier populate this ELF symbol in committed initial memory.
// First two LE words are frame length and header length, followed by at most 4096 input bytes.
#[no_mangle]
pub static mut BENCH_INPUT: [u8; 4104] = [0; 4104];

pub fn main() {
    let pointer = core::ptr::addr_of!(BENCH_INPUT).cast::<u8>();
    // SAFETY: initialized byte arrays within BENCH_INPUT; the guest has no concurrent writer.
    let length = u32::from_le_bytes(unsafe { pointer.cast::<[u8; 4]>().read_volatile() }) as usize;
    let header =
        u32::from_le_bytes(unsafe { pointer.add(4).cast::<[u8; 4]>().read_volatile() }) as usize;
    assert!(length <= 4096 && header <= length);
    // SAFETY: bounds checked above, and the input symbol is never modified by guest code.
    let input = unsafe { core::slice::from_raw_parts(pointer.add(8), length) };
    chess_app::validate(&input[header..]).expect("chess validation failed");
    openvm::io::reveal_u32(0, 0);
}
