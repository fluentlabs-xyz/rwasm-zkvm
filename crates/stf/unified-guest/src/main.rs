//! Trusted block audit; application instructions execute natively before this postlude.
//! No interpreter, deferred proof verifier, or untrusted response oracle is linked here.
#![no_std]
#![no_main]
extern crate alloc;
use core::{
    alloc::{GlobalAlloc, Layout},
    arch::global_asm,
    fmt::{self, Write},
    ptr,
};
use rwasm_stf_types::unified::{
    transition_block, BlockInput, APP_MEMORY_START, BLOCK_INPUT_ADDRESS, ROOT_HEAP_END,
};

struct RootAllocator;
#[global_allocator]
static ALLOCATOR: RootAllocator = RootAllocator;
unsafe impl GlobalAlloc for RootAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        extern "C" {
            static _end: u8;
        }
        static mut NEXT: usize = 0;
        let start = if NEXT == 0 {
            ptr::addr_of!(_end) as usize
        } else {
            NEXT
        };
        let align = layout.align().max(4);
        let aligned = start.checked_add(align - 1).unwrap() & !(align - 1);
        let end = aligned.checked_add(layout.size()).unwrap();
        assert!(end <= ROOT_HEAP_END as usize, "root heap capacity exceeded");
        NEXT = end;
        aligned as *mut u8
    }
    unsafe fn dealloc(&self, _: *mut u8, _: Layout) {}
}
fn halt<const CODE: u8>() -> ! {
    openvm_custom_insn::custom_insn_i!(opcode = openvm_rv32im_guest::SYSTEM_OPCODE, funct3 = openvm_rv32im_guest::TERMINATE_FUNCT3, rd = Const "x0", rs1 = Const "x0", imm = Const CODE);
    loop {
        core::hint::spin_loop();
    }
}
struct Writer;
impl Write for Writer {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        openvm_rv32im_guest::print_str_from_bytes(s.as_bytes());
        Ok(())
    }
}
#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    let _ = writeln!(Writer, "{info}");
    halt::<1>()
}

#[no_mangle]
extern "C" fn __start() -> ! {
    let len = unsafe { ptr::read_volatile(BLOCK_INPUT_ADDRESS as *const u32) } as usize;
    assert!(len <= (APP_MEMORY_START - BLOCK_INPUT_ADDRESS - 4) as usize);
    // SAFETY: committed input is disjoint from the bounded heap and all application arenas.
    let bytes = unsafe { core::slice::from_raw_parts((BLOCK_INPUT_ADDRESS + 4) as *const u8, len) };
    let (input, trailing): (BlockInput, _) =
        postcard::take_from_bytes(bytes).expect("block encoding");
    assert!(trailing.is_empty());
    let (statement, _) = transition_block(&input).expect("invalid block transition");
    for (i, word) in statement.digest().chunks_exact(4).enumerate() {
        let index = (i * 4) as u32;
        let value = u32::from_le_bytes(word.try_into().unwrap());
        openvm_rv32im_guest::reveal!(index, value, 0);
    }
    halt::<0>()
}

global_asm!(
    r#"
.section .text._start;
.globl _start;
_start:
    .option push;
    .option norelax;
    la gp, __global_pointer$;
    .option pop;
    lui sp, 0x200;
    addi sp, sp, 1024;
    call __start;
"#
);
global_asm!(include_str!("memcpy.s"));
global_asm!(include_str!("memset.s"));
