//! The same whole-transaction interpreter as the SP1 baseline, inside OpenVM RV32.
#![no_std]
#![no_main]
extern crate alloc;
use alloc::{vec, vec::Vec};
openvm::entry!(main);
include!(concat!(env!("OUT_DIR"), "/programs.rs"));

pub fn main() {
    let input: stf_emulation::Input = openvm::io::read();
    let output = stf_emulation::execute(programs(), input).expect("invalid emulated transaction");
    openvm::io::reveal_bytes32(output.digest());
}
