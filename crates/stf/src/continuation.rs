//! Genuine application fragments composed by the root storage-transition proof.
use crate::{
    bridge::{bytes, cv, Bridge},
    validate_frame_limits, witness, Hash, Outcome, Policy, RootSession, Snapshot, StfRequest,
};
use anyhow::{ensure, Result};
use rwasm_openvm::{
    ContinuationBoundary, ContinuationEvent, ContinuationProver, FrameCall, InterruptionReceipt,
    ModuleCatalog, StatelessLimits, StatelessRequest,
};
use rwasm_stf_types::{
    self as types,
    continuation::{Boundary, ContinuationInput, ContinuationStatement, FrameFragments},
    Call, Frame, Journal, Manifest, TransitionInput,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Mutex, time::Instant};

#[derive(Clone, Serialize, Deserialize)]
pub struct ContinuationStfReceipt {
    pub manifest: Manifest,
    pub frames: Vec<FrameFragments>,
    pub final_state: Hash,
    pub outcome: Outcome,
    pub proof: Vec<u8>,
}
impl ContinuationStfReceipt {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(postcard::to_allocvec(self)?)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= 64 * 1024 * 1024,
            "continuation receipt exceeds service capacity"
        );
        let (receipt, tail): (Self, _) = postcard::take_from_bytes(bytes)?;
        ensure!(
            tail.is_empty() && receipt.frames.len() <= 1024,
            "invalid continuation receipt framing"
        );
        Ok(receipt)
    }
}
#[derive(Debug, Serialize)]
pub struct ContinuationMetrics {
    pub frames: usize,
    pub fragments: usize,
    pub native_segments: usize,
    pub application_ms: f64,
    pub aggregation_ms: f64,
    pub recursive_ms: f64,
    pub receipt_bytes: usize,
}
pub struct ContinuationStfProver {
    catalog: ModuleCatalog,
    frames: ContinuationProver,
    policy: Policy,
    bridge: Bridge,
    metadata: Mutex<BTreeMap<Hash, DerivedMetadata>>,
}
#[derive(Clone)]
struct DerivedMetadata {
    initial: Boundary,
    pause_pcs: Vec<u32>,
    executable_commit: Hash,
}
fn boundary(b: ContinuationBoundary) -> Boundary {
    Boundary {
        program: b.program,
        pc: b.pc,
        memory_root: b.memory_root,
    }
}
impl ContinuationStfProver {
    /// The root selects the transaction identifier, catalog, policy and approved native
    /// continuation kernel independently of any receipt. Existing whole-frame profiles
    /// and their verifier remain separate.
    pub fn new(
        catalog: ModuleCatalog,
        limits: StatelessLimits,
        policy: Policy,
        approved_kernel_elf: &[u8],
    ) -> Result<Self> {
        policy.validate().map_err(anyhow::Error::msg)?;
        validate_frame_limits(limits, policy)?;
        let frames = ContinuationProver::new(limits)?;
        let bridge = Bridge::new_continuations(&frames, approved_kernel_elf)?;
        Ok(Self {
            catalog,
            frames,
            policy,
            bridge,
            metadata: Mutex::new(BTreeMap::new()),
        })
    }
    pub fn prove(
        &mut self,
        transaction: Hash,
        expected: &StfRequest,
        initial: &Snapshot,
    ) -> Result<(ContinuationStfReceipt, Snapshot, ContinuationMetrics)> {
        initial.validate(self.policy).map_err(anyhow::Error::msg)?;
        ensure!(
            initial.root() == expected.initial_state,
            "incorrect initial state witness"
        );
        let start = Instant::now();
        let mut session = RootSession::new(&mut self.frames, &self.catalog, transaction);
        let mut scheduler = Scheduler {
            session: &mut session,
            policy: self.policy,
            context: expected.context,
            journal: Journal::new(initial, self.policy).map_err(anyhow::Error::msg)?,
            frames: vec![],
            fragments: vec![],
            calls: 0,
            io: 0,
            fuel: 0,
        };
        scheduler.frame(&expected.app, 0)?;
        let native_final = scheduler.journal.snapshot();
        let frames = scheduler.frames.into_iter().map(Option::unwrap).collect();
        let receipts: Vec<_> = scheduler
            .fragments
            .into_iter()
            .map(Option::unwrap)
            .collect();
        ensure!(session.is_complete(), "unconsumed root resume handles");
        let application_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut input = ContinuationInput {
            transaction,
            transition: TransitionInput {
                request: witness::request(&expected.app),
                context: expected.context,
                policy: self.policy,
                initial: initial.clone(),
                manifest: Manifest {
                    frames,
                    app_vm_commit: self.bridge.app_vm_commit,
                },
            },
            frames: vec![],
        };
        let mut proofs = vec![];
        let mut raw = vec![];
        let mut native_segments = 0;
        let start = Instant::now();
        for (frame, receipts) in input.transition.manifest.frames.iter_mut().zip(receipts) {
            let program = self
                .frames
                .compile(&self.catalog, &witness::native_request(&frame.request))?;
            let baseline = self.bridge.continuation_baseline(&self.frames, &program)?;
            frame.executable_commit = bytes(baseline.app_exe_commit());
            let mut entry = FrameFragments {
                initial: boundary(self.frames.initial_boundary(&program)?),
                pause_pcs: self.frames.pause_pcs(&program),
                fragments: vec![],
            };
            for (receipt, call_id) in receipts {
                native_segments += receipt.proof.per_segment.len();
                let (proof, _) = cv(self.bridge.applications.prove_vm(receipt.proof))?;
                let (mut fragment, result) =
                    self.bridge.attach_fragment(&proof, baseline.clone())?;
                fragment.call_id = call_id;
                entry.fragments.push(fragment);
                raw.push(result);
                proofs.push(proof);
            }
            input.frames.push(entry);
        }
        let aggregation_ms = start.elapsed().as_secs_f64() * 1000.0;
        let (statement, final_state) =
            types::continuation::transition_continuations(&input, |_, _| Ok(()))
                .map_err(anyhow::Error::msg)?;
        ensure!(final_state == native_final, "root journal mismatch");
        let (proof, recursive_ms) = self.bridge.prove(&input, &proofs, raw)?;
        self.bridge.verify(&proof, statement.digest())?;
        let receipt = ContinuationStfReceipt {
            manifest: input.transition.manifest,
            frames: input.frames,
            final_state: statement.transition.final_state,
            outcome: statement.transition.outcome,
            proof,
        };
        let metrics = ContinuationMetrics {
            frames: receipt.frames.len(),
            fragments: proofs.len(),
            native_segments,
            application_ms,
            aggregation_ms,
            recursive_ms,
            receipt_bytes: receipt.to_bytes()?.len(),
        };
        Ok((receipt, final_state, metrics))
    }
    fn derive_metadata(&self, request: &types::Request) -> Result<DerivedMetadata> {
        let key = types::hash(b"rwasm/stf/metadata-cache/v1\0", request);
        if let Some(metadata) = self
            .metadata
            .lock()
            .map_err(|_| anyhow::anyhow!("metadata cache poisoned"))?
            .get(&key)
        {
            return Ok(metadata.clone());
        }
        let program = self
            .frames
            .compile(&self.catalog, &witness::native_request(request))?;
        let baseline = self.bridge.continuation_baseline(&self.frames, &program)?;
        let metadata = DerivedMetadata {
            initial: boundary(self.frames.initial_boundary(&program)?),
            pause_pcs: self.frames.pause_pcs(&program),
            executable_commit: bytes(baseline.app_exe_commit()),
        };
        let mut cache = self
            .metadata
            .lock()
            .map_err(|_| anyhow::anyhow!("metadata cache poisoned"))?;
        if cache.len() < self.policy.max_frames as usize {
            cache.insert(key, metadata.clone());
        }
        Ok(metadata)
    }
    /// Checks one recursive proof. No application execution, native child proof verification,
    /// or storage replay occurs here; only approved executable metadata is reconstructed.
    pub fn verify(
        &self,
        transaction: Hash,
        expected: &StfRequest,
        receipt: &ContinuationStfReceipt,
    ) -> Result<ContinuationStatement> {
        ensure!(
            !receipt.frames.is_empty()
                && receipt.frames.len() == receipt.manifest.frames.len()
                && receipt.frames.len() <= self.policy.max_frames as usize,
            "invalid continuation frame count"
        );
        ensure!(
            receipt.manifest.app_vm_commit == self.bridge.app_vm_commit,
            "incorrect continuation VM profile"
        );
        ensure!(
            receipt.manifest.frames[0].request == witness::request(&expected.app)
                && receipt.manifest.frames[0].outcome == receipt.outcome,
            "incorrect root invocation/outcome"
        );
        let mut calls = 0usize;
        let mut io = 0u64;
        let mut fuel = 0u64;
        for (frame, entry) in receipt.manifest.frames.iter().zip(&receipt.frames) {
            calls = calls
                .checked_add(frame.calls.len())
                .ok_or_else(|| anyhow::anyhow!("call count overflow"))?;
            io = io
                .saturating_add(frame.request.input.len() as u64)
                .saturating_add(frame.outcome.output.len() as u64);
            fuel = fuel.saturating_add(frame.request.fuel_limit);
            for call in &frame.calls {
                io = io
                    .saturating_add(call.request.input.len() as u64)
                    .saturating_add(call.outcome.output.len() as u64);
            }
            ensure!(
                calls <= self.policy.max_calls as usize
                    && io <= u64::from(self.policy.max_io_bytes)
                    && fuel <= self.policy.max_total_fuel,
                "continuation metadata exceeds service capacity"
            );
            ensure!(
                entry.fragments.len() == frame.calls.len() + 1
                    && entry.fragments.iter().all(|f| f.journal.len() == 256),
                "invalid continuation fragment count/profile"
            );
            let metadata = self.derive_metadata(&frame.request)?;
            ensure!(
                entry.initial == metadata.initial
                    && entry.pause_pcs == metadata.pause_pcs
                    && frame.executable_commit == metadata.executable_commit
                    && frame.proof_input_commit == [0; 32],
                "incorrect continuation executable/context"
            );
        }
        let statement = ContinuationStatement {
            transaction,
            transition: types::Statement {
                request: witness::request(&expected.app),
                context: expected.context,
                policy: self.policy,
                initial_state: expected.initial_state,
                final_state: receipt.final_state,
                manifest: receipt.manifest.root(),
                outcome: receipt.outcome.clone(),
            },
            continuations: types::hash(b"rwasm/stf/continuations/v1\0", &receipt.frames),
        };
        self.bridge.verify(&receipt.proof, statement.digest())?;
        Ok(statement)
    }
}
struct Scheduler<'a, 'b> {
    session: &'a mut RootSession<'b>,
    policy: Policy,
    context: types::Context,
    journal: Journal,
    frames: Vec<Option<Frame>>,
    fragments: Vec<Option<Vec<(InterruptionReceipt, u32)>>>,
    calls: u32,
    io: u64,
    fuel: u64,
}
impl Scheduler<'_, '_> {
    fn frame(&mut self, request: &StatelessRequest, depth: u32) -> Result<Outcome> {
        ensure!(
            depth < self.policy.max_depth && self.frames.len() < self.policy.max_frames as usize,
            "frame/depth capacity exceeded"
        );
        self.fuel = self
            .fuel
            .checked_add(request.fuel_limit)
            .ok_or_else(|| anyhow::anyhow!("fuel overflow"))?;
        self.io = self.io.saturating_add(request.input.len() as u64);
        self.capacity()?;
        let index = self.frames.len();
        self.frames.push(None);
        self.fragments.push(None);
        let checkpoint = self.journal.clone();
        let mut calls = vec![];
        let mut fragments = vec![];
        let mut event = self.session.exec(request)?;
        let outcome = loop {
            let call_id = event.handle.map_or(0, |h| h.call_id);
            fragments.push((event.receipt.clone(), call_id));
            match event.receipt.event {
                ContinuationEvent::Complete(outcome) => break witness::outcome(&outcome),
                ContinuationEvent::Interrupted(pending) => {
                    self.calls = self
                        .calls
                        .checked_add(1)
                        .ok_or_else(|| anyhow::anyhow!("call overflow"))?;
                    self.io = self.io.saturating_add(pending.input.len() as u64);
                    self.capacity()?;
                    let r = witness::request(&pending);
                    let (outcome, child) = if r.code_hash == types::abi::STORAGE_READ
                        || r.code_hash == types::abi::STORAGE_WRITE
                    {
                        (
                            self.journal
                                .host(&r, self.context)
                                .map_err(anyhow::Error::msg)?,
                            None,
                        )
                    } else {
                        let child = self.frames.len() as u32;
                        (self.frame(&pending, depth + 1)?, Some(child))
                    };
                    self.io = self.io.saturating_add(outcome.output.len() as u64);
                    self.capacity()?;
                    event = self.session.resume(
                        event.handle.unwrap(),
                        &FrameCall {
                            request: pending,
                            outcome: witness::native_outcome(&outcome),
                        },
                    )?;
                    calls.push(Call {
                        request: r,
                        outcome,
                        child,
                    });
                }
            }
        };
        outcome
            .validate(request.fuel_limit)
            .map_err(anyhow::Error::msg)?;
        self.io = self.io.saturating_add(outcome.output.len() as u64);
        self.capacity()?;
        if outcome.status().map_err(anyhow::Error::msg)? != 0 {
            self.journal = checkpoint;
        }
        self.frames[index] = Some(Frame {
            request: witness::request(request),
            outcome: outcome.clone(),
            calls,
            executable_commit: [0; 32],
            proof_input_commit: [0; 32],
        });
        self.fragments[index] = Some(fragments);
        Ok(outcome)
    }
    fn capacity(&self) -> Result<()> {
        ensure!(
            self.calls <= self.policy.max_calls
                && self.io <= u64::from(self.policy.max_io_bytes)
                && self.fuel <= self.policy.max_total_fuel,
            "continuation work capacity exceeded"
        );
        Ok(())
    }
}
