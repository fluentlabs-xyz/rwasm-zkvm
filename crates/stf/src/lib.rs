//! A bounded storage-transition kernel with native application proofs and recursive verification.
//! The verifier selects code, frame limits, policy and initial state; receipts carry no trusted keys.
pub mod runtime;
pub mod unified;
pub use unified::{
    UnifiedBlockMetrics, UnifiedBlockProver, UnifiedBlockReceipt, UnifiedExecutionProfile,
    UnifiedHashing,
};

mod bridge;
mod continuation;
mod session;
mod witness;
use anyhow::{ensure, Result};
use bridge::{bytes, cv, Bridge};
pub use continuation::{ContinuationMetrics, ContinuationStfProver, ContinuationStfReceipt};
use rwasm_openvm::{FrameProver, ModuleCatalog, ProofMetrics, StatelessLimits, StatelessRequest};
pub use rwasm_stf_types::{Cell, Context, Hash, Outcome, Policy, Snapshot, Statement};
use rwasm_stf_types::{Manifest, TransitionInput};
use serde::{Deserialize, Serialize};
pub use session::{ResumeHandle, RootEvent, RootSession};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct StfRequest {
    pub app: StatelessRequest,
    pub context: Context,
    pub initial_state: Hash,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StfReceipt {
    pub manifest: Manifest,
    pub final_state: Hash,
    pub outcome: Outcome,
    pub proof: Vec<u8>,
}
impl StfReceipt {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(postcard::to_allocvec(self)?)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= 64 * 1024 * 1024,
            "STF receipt exceeds service capacity"
        );
        let (receipt, tail): (Self, _) = postcard::take_from_bytes(bytes)?;
        ensure!(
            tail.is_empty() && receipt.manifest.frames.len() <= 1024,
            "invalid STF receipt framing"
        );
        Ok(receipt)
    }
}
#[derive(Debug, Serialize)]
pub struct StfMetrics {
    pub native_witness_ms: f64,
    pub applications: Vec<ProofMetrics>,
    pub application_aggregation_ms: f64,
    pub recursive_transition_ms: f64,
    pub receipt_bytes: usize,
}

/// Diagnostic execution only. This type carries no cryptographic validity claim.
pub struct NativeExecution {
    pub frames: Vec<rwasm_stf_types::Frame>,
    pub final_state: Snapshot,
}
fn validate_frame_limits(limits: StatelessLimits, policy: Policy) -> Result<()> {
    ensure!(
        policy.max_depth <= limits.max_depth
            && policy.max_frames <= limits.max_frames
            && policy.max_io_bytes <= limits.max_total_io_bytes
            && policy.max_total_fuel <= limits.max_total_fuel,
        "STF policy exceeds selected frame service limits"
    );
    Ok(())
}
pub struct NativeStf {
    catalog: ModuleCatalog,
    frames: FrameProver,
    policy: Policy,
}
impl NativeStf {
    pub fn new(catalog: ModuleCatalog, limits: StatelessLimits, policy: Policy) -> Result<Self> {
        policy.validate().map_err(anyhow::Error::msg)?;
        validate_frame_limits(limits, policy)?;
        Ok(Self {
            catalog,
            frames: FrameProver::new(limits)?,
            policy,
        })
    }
    pub fn execute(&self, expected: &StfRequest, initial: &Snapshot) -> Result<NativeExecution> {
        initial.validate(self.policy).map_err(anyhow::Error::msg)?;
        ensure!(
            initial.root() == expected.initial_state,
            "initial state witness does not match expected root"
        );
        let witness = witness::Witness::execute(
            &self.frames,
            &self.catalog,
            &expected.app,
            initial,
            expected.context,
            self.policy,
        )?;
        Ok(NativeExecution {
            frames: witness.frames,
            final_state: witness.final_state,
        })
    }
}

pub struct StfProver {
    catalog: ModuleCatalog,
    frames: FrameProver,
    policy: Policy,
    bridge: Bridge,
}
impl StfProver {
    /// `approved_kernel_elf` is a trusted verifier-selected artifact, never receipt-supplied code.
    /// Use the kernel built by `build-stf`. The state commitment is a bounded complete snapshot,
    /// not an Ethereum MPT, and this kernel does not implement full Fluent block validity.
    pub fn new(
        catalog: ModuleCatalog,
        frame_limits: StatelessLimits,
        policy: Policy,
        approved_kernel_elf: &[u8],
    ) -> Result<Self> {
        policy.validate().map_err(anyhow::Error::msg)?;
        validate_frame_limits(frame_limits, policy)?;
        let frames = FrameProver::new(frame_limits)?;
        let bridge = Bridge::new(&frames, approved_kernel_elf)?;
        Ok(Self {
            catalog,
            frames,
            policy,
            bridge,
        })
    }
    pub fn prove(
        &mut self,
        expected: &StfRequest,
        initial: &Snapshot,
    ) -> Result<(StfReceipt, Snapshot, StfMetrics)> {
        initial.validate(self.policy).map_err(anyhow::Error::msg)?;
        ensure!(
            initial.root() == expected.initial_state,
            "initial state witness does not match expected root"
        );
        let start = Instant::now();
        let witness = witness::Witness::execute(
            &self.frames,
            &self.catalog,
            &expected.app,
            initial,
            expected.context,
            self.policy,
        )?;
        let native_witness_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut frames = witness.frames;
        let mut applications = Vec::new();
        let mut proofs = Vec::new();
        let mut raw = Vec::new();
        let mut application_aggregation_ms = 0.0;
        for frame in &mut frames {
            let program = self.frames.compile(
                &self.catalog,
                &witness::native_request(&frame.request),
                witness::native_calls(&frame.calls),
            )?;
            let baseline = self.bridge.baseline(&self.frames, &program)?;
            frame.executable_commit = bytes(baseline.app_exe_commit());
            let (receipt, metrics) = self
                .frames
                .prove(&program, witness::native_outcome(&frame.outcome))?;
            applications.push(metrics);
            let start = Instant::now();
            let (proof, _) = cv(self
                .bridge
                .applications
                .as_ref()
                .unwrap()
                .prove_vm(receipt.proof))?;
            let (commit, result) = self.bridge.attach(&proof, baseline)?;
            application_aggregation_ms += start.elapsed().as_secs_f64() * 1000.0;
            frame.proof_input_commit = commit;
            raw.push(result);
            proofs.push(proof);
        }
        let input = TransitionInput {
            request: witness::request(&expected.app),
            context: expected.context,
            policy: self.policy,
            initial: initial.clone(),
            manifest: Manifest {
                frames,
                app_vm_commit: self.bridge.app_vm_commit,
            },
        };
        // This host run only checks witness construction. The same journal semantics and all
        // cryptographic frame-verification obligations are proved again by the native kernel.
        let (statement, final_state) =
            rwasm_stf_types::transition(&input, |_, _| Ok(())).map_err(anyhow::Error::msg)?;
        ensure!(
            final_state == witness.final_state,
            "native scheduler and transition journal disagree"
        );
        let (proof, recursive_transition_ms) = self.bridge.prove(&input, &proofs, raw)?;
        self.bridge.verify(&proof, statement.digest())?;
        let receipt = StfReceipt {
            manifest: input.manifest,
            final_state: statement.final_state,
            outcome: statement.outcome,
            proof,
        };
        let receipt_bytes = receipt.to_bytes()?.len();
        Ok((
            receipt,
            final_state,
            StfMetrics {
                native_witness_ms,
                applications,
                application_aggregation_ms,
                recursive_transition_ms,
                receipt_bytes,
            },
        ))
    }
    pub fn verify(&self, expected: &StfRequest, receipt: &StfReceipt) -> Result<Statement> {
        self.validate_metadata(&receipt.manifest)?;
        ensure!(
            receipt.manifest.frames[0].request == witness::request(&expected.app)
                && receipt.manifest.frames[0].outcome == receipt.outcome,
            "root invocation or outcome mismatch"
        );
        ensure!(
            receipt.manifest.app_vm_commit == self.bridge.app_vm_commit,
            "incorrect application VM policy"
        );
        // Reconstruct executable identities from approved code and untrusted invocation data.
        // No application execution or state replay occurs in verification.
        for frame in &receipt.manifest.frames {
            let program = self.frames.compile(
                &self.catalog,
                &witness::native_request(&frame.request),
                witness::native_calls(&frame.calls),
            )?;
            let baseline = self.bridge.baseline(&self.frames, &program)?;
            ensure!(
                frame.executable_commit == bytes(baseline.app_exe_commit()),
                "incorrect executable/context commitment"
            );
        }
        let statement = Statement {
            request: witness::request(&expected.app),
            context: expected.context,
            policy: self.policy,
            initial_state: expected.initial_state,
            final_state: receipt.final_state,
            manifest: receipt.manifest.root(),
            outcome: receipt.outcome.clone(),
        };
        self.bridge.verify(&receipt.proof, statement.digest())?;
        Ok(statement)
    }
    fn validate_metadata(&self, manifest: &Manifest) -> Result<()> {
        ensure!(
            !manifest.frames.is_empty() && manifest.frames.len() <= self.policy.max_frames as usize,
            "invalid STF frame count"
        );
        let mut calls = 0usize;
        let mut io = 0u64;
        let mut fuel = 0u64;
        for frame in &manifest.frames {
            frame
                .outcome
                .validate(frame.request.fuel_limit)
                .map_err(anyhow::Error::msg)?;
            calls += frame.calls.len();
            io += frame.request.input.len() as u64 + frame.outcome.output.len() as u64;
            fuel = fuel
                .checked_add(frame.request.fuel_limit)
                .ok_or_else(|| anyhow::anyhow!("fuel overflow"))?;
            for call in &frame.calls {
                io += call.request.input.len() as u64 + call.outcome.output.len() as u64;
            }
        }
        ensure!(
            calls <= self.policy.max_calls as usize
                && io <= self.policy.max_io_bytes as u64
                && fuel <= self.policy.max_total_fuel,
            "STF metadata exceeds resource policy"
        );
        Ok(())
    }
}
