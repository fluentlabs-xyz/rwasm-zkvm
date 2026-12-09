//! Recursive bridge: application STARKs become deferred proof obligations of a native STF.
use anyhow::{ensure, Result};
use openvm_circuit::{
    arch::hasher::poseidon2::vm_poseidon2_hasher,
    system::program::trace::compute_initial_memory_commit,
};
use openvm_instructions::exe::VmExe;
use openvm_recursion_circuit::batch_constraint::commit_child_vk;
use openvm_sdk::{
    config::{AggregationConfig, AggregationTreeConfig, AppConfig},
    prover::{AggProver, DeferralAggProver, MultiDeferralCircuitProver},
    DeferralInput, Sdk, StdIn, F,
};
use openvm_sdk_config::{deferral::SupportedDeferral, SdkVmConfig};
use openvm_stark_backend::{
    codec::Encode,
    p3_field::{PrimeCharacteristicRing, PrimeField32},
    StarkEngine,
};
use openvm_stark_sdk::config::{
    app_params_with_100_bits_security,
    baby_bear_poseidon2::{BabyBearPoseidon2CpuEngine, Digest},
    hook_params_with_100_bits_security,
};
use openvm_verify_stark_circuit::{
    default_verify_stark_circuit_params,
    extension::get_raw_deferral_results,
    prover::{DeferredVerifyCpuCircuitProver, DeferredVerifyCpuProver},
};
use openvm_verify_stark_host::{
    verify_vm_stark_proof_decoded,
    vk::{VerificationBaseline, VmStarkVerifyingKey},
    VmStarkProof,
};
use rwasm_openvm::{ConditionalFrame, ContinuationProgram, ContinuationProver, FrameProver};
use rwasm_stf_types::Hash;
use std::{sync::Arc, time::Instant};

pub(crate) fn cv<T, E: core::fmt::Display>(r: core::result::Result<T, E>) -> Result<T> {
    r.map_err(|e| anyhow::anyhow!("{e:#}"))
}
pub(crate) fn bytes(d: Digest) -> Hash {
    let mut out = [0; 32];
    for (i, f) in d.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&f.as_canonical_u32().to_le_bytes());
    }
    out
}

pub(crate) struct Bridge {
    pub applications: Option<AggProver>,
    native_key: Option<
        openvm_stark_backend::keygen::types::MultiStarkVerifyingKey<
            openvm_stark_sdk::config::baby_bear_poseidon2::BabyBearPoseidon2Config,
        >,
    >,
    pub app_vm_commit: Hash,
    sdk: Sdk,
    exe: Arc<VmExe<F>>,
    vk: VmStarkVerifyingKey,
    cached: Digest,
}
impl Bridge {
    pub fn new(frames: &FrameProver, approved_kernel_elf: &[u8]) -> Result<Self> {
        Self::new_profile(
            frames.verifying_key(),
            frames.config().rv32i.system.memory_config,
            approved_kernel_elf,
            false,
        )
    }
    pub fn new_continuations(
        frames: &ContinuationProver,
        approved_kernel_elf: &[u8],
    ) -> Result<Self> {
        Self::new_profile(
            frames.verifying_key(),
            frames.config().system.memory_config,
            approved_kernel_elf,
            true,
        )
    }
    fn new_profile(
        key: openvm_stark_backend::keygen::types::MultiStarkVerifyingKey<
            openvm_stark_sdk::config::baby_bear_poseidon2::BabyBearPoseidon2Config,
        >,
        memory_config: openvm_circuit::arch::MemoryConfig,
        approved_kernel_elf: &[u8],
        continuation: bool,
    ) -> Result<Self> {
        let agg = AggregationConfig::default();
        let native_key = continuation.then(|| key.clone());
        let applications = (!continuation).then(|| {
            AggProver::new(
                Arc::new(key.clone()),
                agg.clone(),
                AggregationTreeConfig::default(),
                None,
            )
        });
        let child_vk = if let Some(applications) = &applications {
            applications.internal_recursive_prover.get_vk()
        } else {
            Arc::new(key)
        };
        let engine: BabyBearPoseidon2CpuEngine =
            BabyBearPoseidon2CpuEngine::new(child_vk.inner.params.clone());
        let cached = commit_child_vk(&engine, &child_vk, true).commitment.into();
        let app_vm_commit = if let Some(applications) = &applications {
            bytes(applications.vm_or_hook_commit())
        } else {
            bytes(rwasm_continuation_verifier::native_vm_commit(
                openvm_continuations::VkCommitBytes {
                    cached_commit: cached,
                    vk_pre_hash: child_vk.pre_hash.into(),
                },
            ))
        };
        let multi = if continuation {
            let verifier = rwasm_continuation_verifier::prover::DeferredVerifyCpuProver::new::<
                BabyBearPoseidon2CpuEngine,
            >(
                child_vk,
                cached,
                default_verify_stark_circuit_params(),
                memory_config.memory_dimensions(),
                rwasm_openvm::CONTINUATION_PUBLIC_VALUES,
                None,
                0,
            );
            MultiDeferralCircuitProver::new(
                rwasm_continuation_verifier::prover::DeferredVerifyCpuCircuitProver::new(verifier),
                agg.clone(),
                hook_params_with_100_bits_security(),
            )
        } else {
            let verifier = DeferredVerifyCpuProver::new::<BabyBearPoseidon2CpuEngine>(
                child_vk,
                cached,
                default_verify_stark_circuit_params(),
                memory_config.memory_dimensions(),
                64,
                None,
                0,
            );
            MultiDeferralCircuitProver::new(
                DeferredVerifyCpuCircuitProver::new(verifier),
                agg.clone(),
                hook_params_with_100_bits_security(),
            )
        };
        let deferral = DeferralAggProver::new(agg.clone(), Arc::new(multi));
        let def_config = deferral
            .multi_deferral_circuit_prover
            .make_config(vec![SupportedDeferral::VerifyStark]);
        let vm = SdkVmConfig::builder()
            .system(Default::default())
            .rv32i(Default::default())
            .rv32m(Default::default())
            .io(Default::default())
            .deferral(def_config)
            .build()
            .optimize();
        let sdk = cv(Sdk::builder()
            .app_config(AppConfig::new(vm, app_params_with_100_bits_security(20)))
            .agg_params(agg.params)
            .deferral_agg_prover(deferral)
            .build())?;
        let exe = cv(sdk.convert_to_exe(approved_kernel_elf))?;
        let prover = cv(sdk.prover(exe.clone()))?;
        let baseline = prover.generate_baseline();
        let vk = VmStarkVerifyingKey {
            mvk: sdk.agg_vk().as_ref().clone(),
            baseline,
        };
        let commits = cv(sdk.deferral_circuit_cached_commits(0))?;
        ensure!(commits.len() == 1, "unexpected deferred verifier profile");
        Ok(Self {
            applications,
            native_key,
            app_vm_commit,
            sdk,
            exe,
            vk,
            cached: commits[0].into(),
        })
    }
    pub fn baseline(
        &self,
        prover: &FrameProver,
        frame: &ConditionalFrame,
    ) -> Result<VerificationBaseline> {
        let exe = prover.executable(frame)?;
        let config = prover.config();
        Ok(VerificationBaseline {
            program_commit: prover.program_commitment(frame)?.map(F::from_u32),
            initial_state: compute_initial_memory_commit(
                &vm_poseidon2_hasher(),
                &exe,
                &config.rv32i.system.memory_config,
            ),
            initial_pc: F::from_u32(exe.pc_start),
            memory_dimensions: config.rv32i.system.memory_config.memory_dimensions(),
            num_user_pvs: 64,
            app_vk_commit: self
                .applications
                .as_ref()
                .unwrap()
                .leaf_prover
                .get_vk_commit(false),
            leaf_vk_commit: self
                .applications
                .as_ref()
                .unwrap()
                .internal_for_leaf_prover
                .get_vk_commit(false),
            internal_for_leaf_vk_commit: self
                .applications
                .as_ref()
                .unwrap()
                .internal_recursive_prover
                .get_vk_commit(false),
            internal_recursive_vk_commit: self
                .applications
                .as_ref()
                .unwrap()
                .internal_recursive_prover
                .get_vk_commit(true),
            expected_def_hook_commit: None,
        })
    }
    pub fn continuation_executable_commit(
        &self,
        prover: &ContinuationProver,
        program: &ContinuationProgram,
    ) -> Result<Hash> {
        let b = prover.initial_boundary(program)?;
        Ok(bytes(
            openvm_circuit::system::program::trace::compute_exe_commit(
                &vm_poseidon2_hasher(),
                &b.program.map(F::from_u32),
                &b.memory_root.map(F::from_u32),
                F::from_u32(b.pc),
            ),
        ))
    }
    pub fn attach_fragment(
        &self,
        receipt: rwasm_openvm::InterruptionReceipt,
    ) -> Result<(
        rwasm_stf_types::continuation::Fragment,
        Vec<VmStarkProof>,
        Vec<openvm_deferral_circuit::RawDeferralResult>,
    )> {
        use rwasm_stf_types::continuation::{Boundary, Fragment, Segment};
        let mut openings = receipt.intermediate_public_values;
        openings.push(receipt.proof.user_public_values);
        ensure!(
            openings.len() == receipt.proof.per_segment.len(),
            "missing segment journals"
        );
        let packets: Vec<_> = receipt
            .proof
            .per_segment
            .into_iter()
            .zip(openings)
            .map(|(inner, user_pvs_proof)| VmStarkProof {
                inner,
                user_pvs_proof,
                deferral_merkle_proofs: None,
            })
            .collect();
        let raw = cv(
            rwasm_continuation_verifier::extension::get_raw_deferral_results(
                self.native_key.as_ref().unwrap(),
                self.app_vm_commit_fields(),
                &packets,
                self.cached,
            ),
        )?;
        let mut segments = vec![];
        for (proof, result) in packets.iter().zip(&raw) {
            let pvs = rwasm_continuation_verifier::extension::native_pvs(&proof.inner);
            let program = pvs.program_commit.map(|f| f.as_canonical_u32());
            let journal = proof
                .user_pvs_proof
                .public_values
                .iter()
                .map(|f| u8::try_from(f.as_canonical_u32()))
                .collect::<core::result::Result<Vec<_>, _>>()?;
            segments.push(Segment {
                initial: Boundary {
                    program,
                    pc: pvs.initial_pc.as_canonical_u32(),
                    memory_root: pvs.initial_root.map(|f| f.as_canonical_u32()),
                },
                final_state: Boundary {
                    program,
                    pc: pvs.final_pc.as_canonical_u32(),
                    memory_root: pvs.final_root.map(|f| f.as_canonical_u32()),
                },
                terminated: pvs.is_terminate == F::ONE,
                journal,
                executable_commit: result.output_raw[..32].try_into().unwrap(),
                proof_input_commit: result.input.as_slice().try_into().unwrap(),
            });
        }
        let initial = segments
            .first()
            .ok_or_else(|| anyhow::anyhow!("empty fragment"))?
            .initial
            .clone();
        let last = segments.pop().unwrap();
        Ok((
            Fragment {
                initial,
                final_state: last.final_state,
                terminated: last.terminated,
                journal: last.journal,
                call_id: 0,
                executable_commit: last.executable_commit,
                proof_input_commit: last.proof_input_commit,
                intermediate: segments,
            },
            packets,
            raw,
        ))
    }
    fn app_vm_commit_fields(&self) -> Digest {
        std::array::from_fn(|i| {
            F::from_u32(u32::from_le_bytes(
                self.app_vm_commit[i * 4..i * 4 + 4].try_into().unwrap(),
            ))
        })
    }
    pub fn attach(
        &self,
        proof: &VmStarkProof,
        baseline: VerificationBaseline,
    ) -> Result<([u8; 32], openvm_deferral_circuit::RawDeferralResult)> {
        let vk = VmStarkVerifyingKey {
            mvk: self
                .applications
                .as_ref()
                .unwrap()
                .internal_recursive_prover
                .get_vk()
                .as_ref()
                .clone(),
            baseline,
        };
        let mut results = cv(get_raw_deferral_results(
            &vk,
            std::slice::from_ref(proof),
            self.cached,
        ))?;
        let result = results.pop().unwrap();
        let commit = result
            .input
            .as_slice()
            .try_into()
            .map_err(|_| anyhow::anyhow!("bad deferral input"))?;
        Ok((commit, result))
    }
    pub fn prove<T: serde::Serialize>(
        &self,
        input: &T,
        proofs: &[VmStarkProof],
        raw: Vec<openvm_deferral_circuit::RawDeferralResult>,
    ) -> Result<(Vec<u8>, f64)> {
        let mut stdin = StdIn::default();
        stdin.write(input);
        // Each heterogeneous executable was authenticated against its own derived baseline
        // by attach(). The deferral circuit checks the common VM/VK and exposes each exe.
        let results = openvm_deferral_circuit::generate_deferral_results(
            raw,
            0,
            &openvm_deferral_circuit::poseidon2::deferral_poseidon2_chip::<F>(),
        );
        stdin.deferrals = vec![openvm_circuit::arch::deferral::DeferralState::new(results)];
        let def_inputs = vec![DeferralInput::from_inputs(proofs)];
        let start = Instant::now();
        let (proof, _) = cv(self.sdk.prove(self.exe.clone(), stdin, &def_inputs))?;
        cv(verify_vm_stark_proof_decoded(&self.vk, &proof))?;
        Ok((
            proof.encode_to_vec()?,
            start.elapsed().as_secs_f64() * 1000.0,
        ))
    }
    pub fn verify(&self, encoded: &[u8], expected: Hash) -> Result<()> {
        ensure!(
            encoded.len() <= 64 * 1024 * 1024,
            "STF proof exceeds service capacity"
        );
        let proof =
            VmStarkProof::decode_from_bytes_using_vk(&self.vk.mvk, &self.vk.baseline, encoded)?;
        cv(verify_vm_stark_proof_decoded(&self.vk, &proof))?;
        let actual = proof
            .user_pvs_proof
            .public_values
            .iter()
            .map(|v| u8::try_from(v.as_canonical_u32()))
            .collect::<core::result::Result<Vec<_>, _>>()?;
        ensure!(
            actual == expected,
            "STF statement does not match expected transition"
        );
        Ok(())
    }
}
