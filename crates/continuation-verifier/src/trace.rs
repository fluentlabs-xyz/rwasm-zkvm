use itertools::Itertools;
use openvm_circuit::system::memory::{
    dimensions::MemoryDimensions, merkle::public_values::UserPublicValuesProof,
};
use openvm_continuations::circuit::{deferral::DeferralMerkleProofs, root::memory};
use openvm_cpu_backend::CpuBackend;
use openvm_poseidon2_air::POSEIDON2_WIDTH;
use openvm_recursion_circuit::prelude::{DIGEST_SIZE, F, SC};
use openvm_stark_backend::{
    proof::Proof,
    prover::{AirProvingContext, ProverBackend},
};

use crate::{
    output::DeferralOutputCtx,
    verifier::{generate_record, DeferredVerifyPvsRecord},
};

pub struct PreVerifierData<PB: ProverBackend> {
    pub pre_verifier_ctxs: [AirProvingContext<PB>; 2],
    pub post_verifier_ctxs: Vec<AirProvingContext<PB>>,
    pub poseidon2_compress_inputs: Vec<[PB::Val; POSEIDON2_WIDTH]>,
    pub poseidon2_permute_inputs: Vec<[PB::Val; POSEIDON2_WIDTH]>,
    pub range_inputs: Vec<usize>,
    pub verifier_pvs_record: DeferredVerifyPvsRecord<PB::Val>,
    pub output_commit: [PB::Val; DIGEST_SIZE],
}

// Trait used to remain generic in PB
pub trait DeferredVerifyTraceGen<PB: ProverBackend, DC: Clone + Send + Sync> {
    fn new(deferral_enabled: bool, app_vm_commit: [F; 8]) -> Self;

    // Returns the AIR proving contexts, Poseidon2 and range inputs, and the data
    // needed to compute the DeferredVerifyPvsAir trace later
    fn pre_verifier_subcircuit_tracegen(
        &self,
        proof: &Proof<SC>,
        user_pvs_proof: &UserPublicValuesProof<DIGEST_SIZE, PB::Val>,
        memory_dimensions: MemoryDimensions,
        def_idx: usize,
        deferral_merkle_proofs: Option<&DeferralMerkleProofs<F>>,
        device_ctx: &DC,
    ) -> PreVerifierData<PB>;

    fn generate_verifier_pvs_ctx(
        &self,
        proof: &Proof<SC>,
        record: DeferredVerifyPvsRecord<PB::Val>,
        final_transcript_state: [PB::Val; POSEIDON2_WIDTH],
        output_commit: [PB::Val; DIGEST_SIZE],
        def_idx: usize,
        device_ctx: &DC,
    ) -> AirProvingContext<PB>;
}

pub struct DeferredVerifyTraceGenImpl {
    pub deferral_enabled: bool,
    pub app_vm_commit: [F; 8],
}

impl DeferredVerifyTraceGen<CpuBackend<SC>, ()> for DeferredVerifyTraceGenImpl {
    fn new(deferral_enabled: bool, app_vm_commit: [F; 8]) -> Self {
        Self {
            deferral_enabled,
            app_vm_commit,
        }
    }

    fn pre_verifier_subcircuit_tracegen(
        &self,
        proof: &Proof<SC>,
        user_pvs_proof: &UserPublicValuesProof<DIGEST_SIZE, F>,
        memory_dimensions: MemoryDimensions,
        def_idx: usize,
        deferral_merkle_proofs: Option<&DeferralMerkleProofs<F>>,
        _device_ctx: &(),
    ) -> PreVerifierData<CpuBackend<SC>> {
        let (
            verifier_pvs_record,
            verifier_p2_compress_inputs,
            verifier_p2_permute_inputs,
            verifier_range_inputs,
        ) = generate_record(proof, self.app_vm_commit);
        let (commit_ctx, commit_p2_inputs) =
            super::commit::generate_proving_ctx(user_pvs_proof.public_values.clone());
        let (memory_ctx, memory_p2_inputs) = memory::generate_proving_input(
            user_pvs_proof.public_values_commit,
            &user_pvs_proof.proof,
            memory_dimensions,
            user_pvs_proof.public_values.len(),
        );
        let DeferralOutputCtx {
            proving_ctx: output_ctx,
            poseidon2_inputs: output_p2_inputs,
            range_inputs,
            output_commit,
        } = super::output::generate_proving_ctx(
            verifier_pvs_record.app_exe_commit,
            verifier_pvs_record.app_vm_commit,
            crate::extension::native_pvs(proof).as_slice(),
            user_pvs_proof.public_values.clone(),
            def_idx,
        );

        assert!(
            deferral_merkle_proofs.is_none() && !self.deferral_enabled,
            "native applications cannot defer"
        );

        PreVerifierData {
            pre_verifier_ctxs: [commit_ctx, memory_ctx],
            post_verifier_ctxs: vec![output_ctx],
            poseidon2_compress_inputs: verifier_p2_compress_inputs
                .into_iter()
                .chain(commit_p2_inputs)
                .chain(memory_p2_inputs)
                .collect_vec(),
            poseidon2_permute_inputs: verifier_p2_permute_inputs
                .into_iter()
                .chain(output_p2_inputs)
                .collect_vec(),
            range_inputs: verifier_range_inputs
                .into_iter()
                .chain(range_inputs)
                .collect_vec(),
            verifier_pvs_record,
            output_commit,
        }
    }

    fn generate_verifier_pvs_ctx(
        &self,
        proof: &Proof<SC>,
        record: DeferredVerifyPvsRecord<F>,
        final_transcript_state: [F; POSEIDON2_WIDTH],
        output_commit: [F; DIGEST_SIZE],
        def_idx: usize,
        _device_ctx: &(),
    ) -> AirProvingContext<CpuBackend<SC>> {
        super::verifier::generate_proving_ctx(
            proof,
            record,
            final_transcript_state,
            output_commit,
            def_idx,
            self.deferral_enabled,
        )
    }
}
