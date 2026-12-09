#![no_std]
#![no_main]
extern crate alloc;
use openvm_verify_stark_guest::{verify_stark, ProofOutput};
use rwasm_stf_types::{transition, TransitionInput};
openvm::entry!(main);
pub fn main() {
    let input: TransitionInput = openvm::io::read();
    let (statement, _) = transition(&input, |frame, vm| {
        verify_stark::<0>(
            &frame.proof_input_commit,
            &ProofOutput {
                app_exe_commit: frame.executable_commit,
                app_vm_commit: vm,
                user_public_values: frame.outcome.public_values(),
            },
        );
        Ok(())
    })
    .expect("invalid STF transition");
    openvm::io::reveal_bytes32(statement.digest());
}
