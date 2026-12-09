use crate::verifier::DeferredVerifyPvsCols;
use openvm_circuit::arch::POSEIDON2_WIDTH;
use openvm_continuations::{
    circuit::deferral::DeferralCircuitPvs,
    utils::{digests_to_poseidon2_input, pad_slice_to_poseidon2_input, poseidon2_input_to_digests},
};
use openvm_cpu_backend::CpuBackend;
use openvm_poseidon2_air::Permutation;
use openvm_stark_backend::{proof::Proof, prover::AirProvingContext};
use openvm_stark_sdk::config::baby_bear_poseidon2::{
    poseidon2_compress_with_capacity, poseidon2_perm, BabyBearPoseidon2Config, DIGEST_SIZE, F,
};
use p3_field::PrimeCharacteristicRing;
use p3_matrix::dense::RowMajorMatrix;
use std::borrow::BorrowMut;
#[derive(Clone, Copy)]
pub struct DeferredVerifyPvsRecord<F> {
    pub program_commit_hash: [F; DIGEST_SIZE],
    pub initial_root_hash: [F; DIGEST_SIZE],
    pub initial_pc_hash: [F; DIGEST_SIZE],
    pub intermediate_exe_commit: [F; DIGEST_SIZE],
    pub app_exe_commit: [F; DIGEST_SIZE],
    pub app_vm_commit: [F; DIGEST_SIZE],
}
#[allow(clippy::type_complexity)]
pub fn generate_record(
    proof: &Proof<BabyBearPoseidon2Config>,
    app_vm_commit: [F; 8],
) -> (
    DeferredVerifyPvsRecord<F>,
    Vec<[F; POSEIDON2_WIDTH]>,
    Vec<[F; POSEIDON2_WIDTH]>,
    Vec<usize>,
) {
    let child_vm_pvs = crate::extension::native_pvs(proof);
    let padded_program_commit = pad_slice_to_poseidon2_input(&child_vm_pvs.program_commit, F::ZERO);
    let padded_initial_root = pad_slice_to_poseidon2_input(&child_vm_pvs.initial_root, F::ZERO);
    let padded_initial_pc = pad_slice_to_poseidon2_input(&[child_vm_pvs.initial_pc], F::ZERO);

    let perm = poseidon2_perm();
    let program_commit_hash = perm.permute(padded_program_commit)[..DIGEST_SIZE]
        .try_into()
        .unwrap();
    let initial_root_hash = perm.permute(padded_initial_root)[..DIGEST_SIZE]
        .try_into()
        .unwrap();
    let initial_pc_hash = perm.permute(padded_initial_pc)[..DIGEST_SIZE]
        .try_into()
        .unwrap();

    let mut poseidon2_compress_inputs = Vec::with_capacity(5);
    let poseidon2_permute_inputs = Vec::new();
    poseidon2_compress_inputs.extend_from_slice(&[
        padded_program_commit,
        padded_initial_root,
        padded_initial_pc,
    ]);

    let intermediate_exe_commit =
        poseidon2_compress_with_capacity(program_commit_hash, initial_root_hash).0;
    poseidon2_compress_inputs.push(digests_to_poseidon2_input(
        program_commit_hash,
        initial_root_hash,
    ));

    let app_exe_commit =
        poseidon2_compress_with_capacity(intermediate_exe_commit, initial_pc_hash).0;
    poseidon2_compress_inputs.push(digests_to_poseidon2_input(
        intermediate_exe_commit,
        initial_pc_hash,
    ));

    (
        DeferredVerifyPvsRecord {
            program_commit_hash,
            initial_root_hash,
            initial_pc_hash,
            intermediate_exe_commit,
            app_exe_commit,
            app_vm_commit,
        },
        poseidon2_compress_inputs,
        poseidon2_permute_inputs,
        vec![],
    )
}
pub fn generate_proving_ctx(
    proof: &Proof<BabyBearPoseidon2Config>,
    record: DeferredVerifyPvsRecord<F>,
    final_transcript_state: [F; POSEIDON2_WIDTH],
    output_commit: [F; DIGEST_SIZE],
    def_idx: usize,
    deferral_enabled: bool,
) -> AirProvingContext<CpuBackend<BabyBearPoseidon2Config>> {
    assert!(!deferral_enabled);
    let width = DeferredVerifyPvsCols::<u8>::width();
    let mut trace = vec![F::ZERO; width];
    let cols: &mut DeferredVerifyPvsCols<F> = trace.as_mut_slice().borrow_mut();
    cols.child_vm_pvs = crate::extension::native_pvs(proof);
    cols.program_commit_hash = record.program_commit_hash;
    cols.initial_root_hash = record.initial_root_hash;
    cols.initial_pc_hash = record.initial_pc_hash;
    cols.intermediate_exe_commit = record.intermediate_exe_commit;
    cols.app_exe_commit = record.app_exe_commit;
    cols.app_vm_commit = record.app_vm_commit;
    cols.final_transcript_state = final_transcript_state;
    let mut public_values = vec![F::ZERO; DeferralCircuitPvs::<u8>::width()];
    let pvs: &mut DeferralCircuitPvs<F> = public_values.as_mut_slice().borrow_mut();
    let (left, right) = poseidon2_input_to_digests(final_transcript_state);
    pvs.input_commit = poseidon2_compress_with_capacity(left, right).0;
    pvs.output_commit = output_commit;
    pvs.def_idx = F::from_usize(def_idx);
    AirProvingContext {
        cached_mains: vec![],
        common_main: RowMajorMatrix::new(trace, width),
        public_values,
    }
}
