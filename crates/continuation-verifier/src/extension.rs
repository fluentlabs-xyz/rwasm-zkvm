//! Native proof deferral encoding. Each job retains its own PC, memory and public journal.
use eyre::Result;
use itertools::Itertools;
use openvm_circuit::{
    arch::{
        hasher::poseidon2::vm_poseidon2_hasher, CONNECTOR_AIR_ID, MERKLE_AIR_ID, PROGRAM_AIR_ID,
        PROGRAM_CACHED_TRACE_INDEX,
    },
    system::{
        connector::VmConnectorPvs, memory::merkle::MemoryMerklePvs,
        program::trace::compute_exe_commit,
    },
};
use openvm_continuations::utils::poseidon2_input_to_digests;
use openvm_deferral_circuit::RawDeferralResult;
use openvm_recursion_circuit::utils::poseidon2_hash_slice;
use openvm_stark_backend::{p3_field::PrimeField32, verifier::verify, TranscriptHistory};
use openvm_stark_sdk::config::baby_bear_poseidon2::{
    default_duplex_sponge_recorder, poseidon2_compress_with_capacity,
    BabyBearPoseidon2Config as SC, Digest, F,
};
use openvm_verify_stark_host::{pvs::VmPvs, VmStarkProof};
use std::borrow::Borrow;

pub fn native_pvs(proof: &openvm_stark_backend::proof::Proof<SC>) -> VmPvs<F> {
    let connector: &VmConnectorPvs<F> = proof.public_values[CONNECTOR_AIR_ID].as_slice().borrow();
    let memory: &MemoryMerklePvs<F, 8> = proof.public_values[MERKLE_AIR_ID].as_slice().borrow();
    VmPvs {
        program_commit: proof.trace_vdata[PROGRAM_AIR_ID]
            .as_ref()
            .unwrap()
            .cached_commitments[PROGRAM_CACHED_TRACE_INDEX],
        initial_pc: connector.initial_pc,
        final_pc: connector.final_pc,
        exit_code: connector.exit_code,
        is_terminate: connector.is_terminate,
        initial_root: memory.initial_root,
        final_root: memory.final_root,
    }
}
fn output_raw_from_proof(proof: &VmStarkProof, app_vm_commit: Digest) -> Vec<u8> {
    let pvs = native_pvs(&proof.inner);
    let exe = compute_exe_commit(
        &vm_poseidon2_hasher(),
        &pvs.program_commit,
        &pvs.initial_root,
        pvs.initial_pc,
    );
    let fields = exe
        .into_iter()
        .chain(app_vm_commit)
        .chain(pvs.as_slice().iter().copied())
        .chain(proof.user_pvs_proof.public_values.iter().copied())
        .collect_vec();
    f_slice_to_bytes(&fields)
}
fn f_slice_to_bytes(slice: &[F]) -> Vec<u8> {
    slice
        .iter()
        .flat_map(|v| v.as_canonical_u32().to_le_bytes())
        .collect()
}
pub fn get_raw_deferral_results(
    vk: &openvm_stark_backend::keygen::types::MultiStarkVerifyingKey<SC>,
    app_vm_commit: Digest,
    proofs: &[VmStarkProof],
    cached_commit: Digest,
) -> Result<Vec<RawDeferralResult>> {
    let config = SC::default_from_params(vk.inner.params.clone());

    proofs
        .iter()
        .map(|proof| {
            // Boundary policy is constrained by the adapter AIR and root kernel.

            let mut ts = default_duplex_sponge_recorder();
            verify(&config, vk, &proof.inner, &mut ts)?;

            let final_ts_state = *ts.into_log().perm_results().last().unwrap();
            let (left_ts, right_ts) = poseidon2_input_to_digests(final_ts_state);
            let ts_commit = poseidon2_compress_with_capacity(left_ts, right_ts).0;
            let input_commit =
                poseidon2_hash_slice(&vec![ts_commit, cached_commit].into_flattened()).0;

            Ok(RawDeferralResult {
                input: f_slice_to_bytes(&input_commit),
                output_raw: output_raw_from_proof(proof, app_vm_commit),
            })
        })
        .collect()
}
