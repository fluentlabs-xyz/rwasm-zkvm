//! Native app frames and a block STF audit in one capacity-segmented OpenVM execution.
use crate::{bridge::cv, witness};
use anyhow::{ensure, Context, Result};
use openvm_instructions::{exe::VmExe, LocalOpcode};
use openvm_sdk::{config::AppConfig, Sdk, StdIn, F};
use openvm_sdk_config::SdkVmConfig;
use openvm_stark_backend::{codec::Encode, p3_field::PrimeField32};
use openvm_stark_sdk::config::app_params_with_100_bits_security;
use openvm_verify_stark_host::{
    verify_vm_stark_proof_decoded, vk::VmStarkVerifyingKey, VmStarkProof,
};
use rwasm_openvm::{FrameProver, ModuleCatalog, StatelessLimits};
use rwasm_stf_types::{
    self as types,
    unified::{transition_block, BlockInput, BlockStatement, Transaction, TransactionWitness},
    Hash, Policy, Snapshot,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc, time::Instant};
mod link;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedBlockReceipt {
    pub input: BlockInput,
    pub statement: BlockStatement,
    pub proof: Vec<u8>,
}
impl UnifiedBlockReceipt {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(postcard::to_allocvec(self)?)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= 64 * 1024 * 1024,
            "unified receipt capacity exceeded"
        );
        let (receipt, rest) = postcard::take_from_bytes(bytes)?;
        ensure!(rest.is_empty(), "trailing unified receipt bytes");
        Ok(receipt)
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedBlockMetrics {
    pub transactions: usize,
    pub frames: usize,
    pub interruptions: usize,
    pub linked_instructions: usize,
    pub preparation_ms: f64,
    pub proving_ms: f64,
    pub verification_ms: f64,
    pub receipt_bytes: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedSegment {
    #[serde(flatten)]
    pub segment: openvm_circuit::arch::execution_mode::metered::segment_ctx::Segment,
    pub final_pc: u32,
    pub active_frame: Option<usize>,
}

/// Execution-only instruction accounting, excluded from proving timings. Native SHA
/// calls count as one VM instruction each; their AIR work is not represented by this count.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UnifiedExecutionProfile {
    pub total_instructions: u64,
    pub app_instructions: u64,
    pub kernel_instructions: u64,
    pub switch_instructions: u64,
    pub native_sha256_compressions: u64,
    pub instructions_by_pc: BTreeMap<u32, u64>,
}

/// Software is retained for reproducible ablations. Both profiles compute identical
/// commitments; the native profile adds OpenVM's constrained SHA-256 extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnifiedHashing {
    NativeSha256,
    SoftwareSha256,
}

pub struct UnifiedBlockProver {
    catalog: ModuleCatalog,
    frames: FrameProver,
    policy: Policy,
    max_code: usize,
    sdk: Sdk,
    kernel: VmExe<F>,
}
impl UnifiedBlockProver {
    pub fn new(
        catalog: ModuleCatalog,
        limits: StatelessLimits,
        policy: Policy,
        approved_kernel_elf: &[u8],
    ) -> Result<Self> {
        Self::with_trace_memory(catalog, limits, policy, approved_kernel_elf, None)
    }
    /// The optional trace-memory budget controls physical segmentation only, not guest fuel
    /// or semantics. Logical app interruptions never force a physical proof cut.
    pub fn with_trace_memory(
        catalog: ModuleCatalog,
        limits: StatelessLimits,
        policy: Policy,
        approved_kernel_elf: &[u8],
        trace_memory: Option<usize>,
    ) -> Result<Self> {
        Self::with_hashing(
            catalog,
            limits,
            policy,
            approved_kernel_elf,
            trace_memory,
            UnifiedHashing::NativeSha256,
        )
    }
    /// Select the approved commitment circuit explicitly. Software preserves the old
    /// RV32-only profile for archived proofs and benchmark ablations.
    pub fn with_hashing(
        catalog: ModuleCatalog,
        limits: StatelessLimits,
        policy: Policy,
        approved_kernel_elf: &[u8],
        trace_memory: Option<usize>,
        hashing: UnifiedHashing,
    ) -> Result<Self> {
        policy.validate().map_err(anyhow::Error::msg)?;
        let frames = FrameProver::new_unified(limits)?;
        let mut system = openvm_circuit::arch::SystemConfig::default();
        system.memory_config.sparse_initial_memory = true;
        if let Some(bytes) = trace_memory {
            ensure!(
                bytes >= 1024 * 1024,
                "trace budget must be at least one MiB"
            );
            system.segmentation_max_memory = bytes;
        }
        let mut config = SdkVmConfig::builder()
            .system(openvm_sdk_config::SdkSystemConfig { config: system })
            .rv32i(Default::default())
            .rv32m(Default::default())
            .io(Default::default())
            .build();
        if hashing == UnifiedHashing::NativeSha256 {
            config.sha2 = Some(Default::default());
        }
        let config = config.optimize();
        let log = limits
            .frame
            .max_native_instructions
            .next_power_of_two()
            .trailing_zeros()
            .max(20) as usize;
        let sdk = cv(Sdk::builder()
            .app_config(AppConfig::new(
                config,
                app_params_with_100_bits_security(log),
            ))
            .agg_params(openvm_sdk::config::AggregationConfig::default().params)
            .build())?;
        let kernel = cv(sdk.convert_to_exe(approved_kernel_elf))?;
        // Keep all constructor/key generation outside the timed prove API.
        let _ = sdk.agg_vk();
        let _ = sdk.app_vk();
        Ok(Self {
            catalog,
            frames,
            policy,
            max_code: limits.frame.max_native_instructions as usize,
            sdk,
            kernel: (*kernel).clone(),
        })
    }
    /// Native witness discovery yields/resumes live frames. No application proof or
    /// interpreter is invoked here. All discovered values are checked by the unified proof.
    pub fn prepare(
        &self,
        block_id: Hash,
        transactions: &[Transaction],
        initial: &Snapshot,
    ) -> Result<BlockInput> {
        ensure!(
            !transactions.is_empty() && transactions.len() <= self.policy.max_frames as usize,
            "invalid transaction count"
        );
        let mut snapshot = initial.clone();
        let mut witnesses = Vec::new();
        let mut frames = 0usize;
        for transaction in transactions {
            let execution = witness::Witness::execute(
                &self.frames,
                &self.catalog,
                &witness::native_request(&transaction.request),
                &snapshot,
                transaction.context,
                self.policy,
            )?;
            frames += execution.frames.len();
            ensure!(
                frames <= self.policy.max_frames as usize,
                "unified frame capacity exceeded"
            );
            snapshot = execution.final_state;
            witnesses.push(TransactionWitness {
                transaction: transaction.clone(),
                frames: execution.frames,
            });
        }
        let input = BlockInput {
            block_id,
            policy: self.policy,
            initial: initial.clone(),
            transactions: witnesses,
        };
        let (_, checked) = transition_block(&input).map_err(anyhow::Error::msg)?;
        ensure!(checked == snapshot, "native/block journal mismatch");
        Ok(input)
    }
    fn executable(&self, input: &BlockInput) -> Result<Arc<VmExe<F>>> {
        ensure!(input.policy == self.policy, "unified policy mismatch");
        Ok(Arc::new(link::link(
            &self.kernel,
            &self.frames,
            &self.catalog,
            input,
            self.max_code,
        )?))
    }
    /// Execution-only diagnostic, including the actual native apps and trusted STF audit.
    pub fn execute_prepared(&self, input: &BlockInput) -> Result<Vec<u8>> {
        cv(self.sdk.execute(self.executable(input)?, StdIn::default()))
    }
    /// Capacity-driven segment diagnostics. This executes the native program without proving.
    pub fn execution_segments(&self, input: &BlockInput) -> Result<Vec<UnifiedSegment>> {
        let exe = self.executable(input)?;
        let (values, segments) = cv(self.sdk.execute_metered(exe.clone(), StdIn::default()))?;
        let (statement, _) = transition_block(input).map_err(anyhow::Error::msg)?;
        ensure!(
            values == statement.digest(),
            "metered unified execution mismatch"
        );
        let app = cv(self.sdk.app_prover(exe.clone()))?;
        let interpreter = app.vm().interpreter(&exe)?;
        let mut state = None;
        let mut output = Vec::new();
        for segment in segments {
            let next = if let Some(previous) = state.take() {
                interpreter.execute_from_state(previous, Some(segment.num_insns))?
            } else {
                interpreter.execute(Vec::<Vec<F>>::new(), Some(segment.num_insns))?
            };
            let final_pc = next.pc();
            let active_frame = exe.fn_bounds.values().find_map(|f| {
                (f.start <= final_pc && final_pc < f.end)
                    .then(|| f.name.strip_prefix("unified-frame-")?.parse::<usize>().ok())
                    .flatten()
            });
            output.push(UnifiedSegment {
                segment,
                final_pc,
                active_frame,
            });
            state = Some(next);
        }
        Ok(output)
    }
    /// Single-step the actual linked native execution to locate remaining overhead.
    /// This diagnostic neither generates nor verifies a proof.
    pub fn execution_profile(&self, input: &BlockInput) -> Result<UnifiedExecutionProfile> {
        let exe = self.executable(input)?;
        let (values, segments) = cv(self.sdk.execute_metered(exe.clone(), StdIn::default()))?;
        let (statement, _) = transition_block(input).map_err(anyhow::Error::msg)?;
        ensure!(values == statement.digest(), "profiled execution mismatch");
        let app = cv(self.sdk.app_prover(exe.clone()))?;
        let interpreter = app.vm().interpreter(&exe)?;
        let mut state = interpreter.execute(Vec::<Vec<F>>::new(), Some(0))?;
        let mut profile = UnifiedExecutionProfile {
            total_instructions: segments.iter().map(|s| s.num_insns).sum(),
            ..Default::default()
        };
        let kernel_end = self.kernel.program.pc_base + self.kernel.program.len() as u32 * 4;
        let sha = openvm_sha2_transpiler::Rv32Sha2Opcode::SHA256.global_opcode();
        for _ in 0..profile.total_instructions {
            let pc = state.pc();
            *profile.instructions_by_pc.entry(pc).or_default() += 1;
            if pc < kernel_end {
                profile.kernel_instructions += 1;
            } else if exe
                .fn_bounds
                .values()
                .any(|f| f.start <= pc && pc < f.end && f.name.starts_with("unified-frame-"))
            {
                profile.app_instructions += 1;
            } else {
                profile.switch_instructions += 1;
            }
            let index = ((pc - exe.program.pc_base) / 4) as usize;
            if exe
                .program
                .get_instruction_and_debug_info(index)
                .is_some_and(|(i, _)| i.opcode == sha)
            {
                profile.native_sha256_compressions += 1;
            }
            state = interpreter.execute_from_state(state, Some(1))?;
        }
        Ok(profile)
    }
    pub fn prove(
        &self,
        block_id: Hash,
        transactions: &[Transaction],
        initial: &Snapshot,
    ) -> Result<(UnifiedBlockReceipt, Snapshot, UnifiedBlockMetrics)> {
        let start = Instant::now();
        let input = self.prepare(block_id, transactions, initial)?;
        let (statement, final_state) = transition_block(&input).map_err(anyhow::Error::msg)?;
        let exe = self.executable(&input)?;
        let linked_instructions = exe.program.len();
        let preparation_ms = start.elapsed().as_secs_f64() * 1000.;
        let start = Instant::now();
        let (proof, baseline) = cv(self.sdk.prove(exe, StdIn::default(), &[]))?;
        let proving_ms = start.elapsed().as_secs_f64() * 1000.;
        let vk = VmStarkVerifyingKey {
            mvk: self.sdk.agg_vk().as_ref().clone(),
            baseline,
        };
        let start = Instant::now();
        cv(verify_vm_stark_proof_decoded(&vk, &proof))?;
        ensure!(
            public_values(&proof)? == statement.digest(),
            "unified statement mismatch"
        );
        let verification_ms = start.elapsed().as_secs_f64() * 1000.;
        let frames = input.transactions.iter().map(|tx| tx.frames.len()).sum();
        let interruptions = input
            .transactions
            .iter()
            .flat_map(|tx| &tx.frames)
            .map(|f| f.calls.len())
            .sum();
        let receipt = UnifiedBlockReceipt {
            input,
            statement,
            proof: proof.encode_to_vec()?,
        };
        let metrics = UnifiedBlockMetrics {
            transactions: transactions.len(),
            frames,
            interruptions,
            linked_instructions,
            preparation_ms,
            proving_ms,
            verification_ms,
            receipt_bytes: receipt.to_bytes()?.len(),
        };
        Ok((receipt, final_state, metrics))
    }
    /// Reconstructs approved code/initial memory and verifies one final proof. It performs
    /// no application execution, per-app proof verification or storage-journal replay.
    pub fn verify(
        &self,
        block_id: Hash,
        transactions: &[Transaction],
        initial_state: Hash,
        receipt: &UnifiedBlockReceipt,
    ) -> Result<BlockStatement> {
        ensure!(
            receipt.input.block_id == block_id && receipt.input.policy == self.policy,
            "unified block identity/policy mismatch"
        );
        ensure!(
            receipt
                .input
                .transactions
                .iter()
                .map(|t| &t.transaction)
                .eq(transactions.iter()),
            "unified transaction mismatch"
        );
        let statement = &receipt.statement;
        ensure!(
            statement.block_id == block_id
                && statement.policy == self.policy
                && statement.transactions == transactions
                && statement.initial_state == initial_state,
            "unexpected unified statement"
        );
        ensure!(
            receipt.input.initial.root() == initial_state
                && statement.outcomes
                    == receipt
                        .input
                        .transactions
                        .iter()
                        .map(|tx| tx
                            .frames
                            .first()
                            .map(|f| f.outcome.clone())
                            .context("missing root frame"))
                        .collect::<Result<Vec<_>>>()?
                && statement.trace
                    == types::hash(
                        b"rwasm/unified-block/trace/v1\0",
                        &receipt.input.transactions
                    ),
            "unified trace/state binding mismatch"
        );
        ensure!(
            receipt.proof.len() <= 64 * 1024 * 1024,
            "unified proof capacity exceeded"
        );
        let exe = self.executable(&receipt.input)?;
        let prover = cv(self.sdk.prover(exe))?;
        let vk = VmStarkVerifyingKey {
            mvk: self.sdk.agg_vk().as_ref().clone(),
            baseline: prover.generate_baseline(),
        };
        let proof =
            VmStarkProof::decode_from_bytes_using_vk(&vk.mvk, &vk.baseline, &receipt.proof)?;
        cv(verify_vm_stark_proof_decoded(&vk, &proof))?;
        ensure!(
            public_values(&proof)? == statement.digest(),
            "unified proof statement mismatch"
        );
        Ok(statement.clone())
    }
}
fn public_values(proof: &VmStarkProof) -> Result<Hash> {
    let values = proof
        .user_pvs_proof
        .public_values
        .iter()
        .map(|v| u8::try_from(v.as_canonical_u32()))
        .collect::<core::result::Result<Vec<_>, _>>()?;
    values
        .try_into()
        .map_err(|_| anyhow::anyhow!("unified public output width"))
}
