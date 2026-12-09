#![no_std]
#![no_main]
extern crate alloc;
use alloc::vec;
use openvm_deferral_guest::{deferred_compute, get_deferred_output};
use rwasm_stf_types::continuation::{transition_continuations, ContinuationInput};
openvm::entry!(main);
pub fn main() {
    let input: ContinuationInput = openvm::io::read();
    let (statement, _) = transition_continuations(&input, |fragment, vm| {
        for segment in fragment.segments() {
            let expected = segment.proof_output(vm);
            let key = deferred_compute::<0>(&segment.proof_input_commit);
            assert_eq!(key.output_len as usize, expected.len());
            let mut actual = vec![0; expected.len()];
            get_deferred_output::<0>(&mut actual, &key);
            assert_eq!(actual, expected, "fragment proof verification failed");
        }
        Ok(())
    })
    .expect("invalid continuation transition");
    openvm::io::reveal_bytes32(statement.digest());
}
