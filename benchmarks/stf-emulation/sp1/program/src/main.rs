#![no_main]
sp1_zkvm::entrypoint!(main);
include!(concat!(env!("OUT_DIR"), "/programs.rs"));
pub fn main() {
    let input: stf_emulation::Input = sp1_zkvm::io::read();
    let output = stf_emulation::execute(programs(), input).expect("invalid emulated transaction");
    sp1_zkvm::io::commit_slice(&output.digest());
}
