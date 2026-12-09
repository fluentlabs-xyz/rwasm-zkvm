#![no_std]
#![no_main]

openvm::entry!(main);

#[no_mangle]
pub static mut BENCH_INPUT: [u8; 4104] = [0; 4104];

fn fib(mut n: u32) -> u32 {
    let (mut a, mut b) = (0u32, 1u32);
    while n != 0 {
        let next = a.wrapping_add(b);
        a = b;
        b = next;
        n -= 1;
    }
    a
}

pub fn main() {
    let pointer = core::ptr::addr_of!(BENCH_INPUT).cast::<u8>();
    // SAFETY: the fixed-size byte array is initialized and the guest has no concurrent writer.
    let read = |offset| {
        u32::from_le_bytes(unsafe { pointer.add(offset).cast::<[u8; 4]>().read_volatile() })
    };
    assert_eq!(read(0), 8);
    assert_eq!(read(4), 0);
    let n = read(8);
    let expected = read(12);
    assert_eq!(fib(n), expected);
    openvm::io::reveal_u32(0, 0);
}
