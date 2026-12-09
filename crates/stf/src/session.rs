//! Transaction-scoped resume ownership. These APIs execute on the root, never in an app.
use crate::Hash;
use anyhow::{ensure, Context, Result};
use rwasm_openvm::{
    ContinuationBoundary, ContinuationEvent, ContinuationProgram, ContinuationProver, FrameCall,
    InterruptionReceipt, ModuleCatalog, StatelessRequest, SuspendedFrame,
};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResumeHandle {
    pub transaction: Hash,
    pub call_id: u32,
}
pub struct RootEvent {
    pub handle: Option<ResumeHandle>,
    pub receipt: InterruptionReceipt,
}
struct Pending {
    program: Arc<ContinuationProgram>,
    state: SuspendedFrame,
    boundary: ContinuationBoundary,
    sequence: u32,
}
/// A root capability: applications have no access to it. All nested frames, including B
/// and C, are resumed by this one root-owned ledger. Handles never escape their transaction.
pub struct RootSession<'a> {
    prover: &'a mut ContinuationProver,
    catalog: &'a ModuleCatalog,
    transaction: Hash,
    next: u32,
    pending: BTreeMap<u32, Pending>,
}
impl<'a> RootSession<'a> {
    pub fn new(
        prover: &'a mut ContinuationProver,
        catalog: &'a ModuleCatalog,
        transaction: Hash,
    ) -> Self {
        Self {
            prover,
            catalog,
            transaction,
            next: 1,
            pending: BTreeMap::new(),
        }
    }
    pub fn exec(&mut self, request: &StatelessRequest) -> Result<RootEvent> {
        let program = Arc::new(self.prover.compile(self.catalog, request)?);
        let (state, receipt) = self.prover.start(&program)?;
        let (boundary, sequence) = self.prover.verify(&program, &receipt, None)?;
        self.record(program, state, receipt, boundary, sequence)
    }
    pub fn resume(&mut self, handle: ResumeHandle, response: &FrameCall) -> Result<RootEvent> {
        ensure!(
            handle.transaction == self.transaction,
            "cross-transaction resume handle"
        );
        let pending = self
            .pending
            .get(&handle.call_id)
            .context("unknown or consumed resume handle")?;
        ensure!(
            matches!(pending.state.event(),ContinuationEvent::Interrupted(request) if request==&response.request),
            "resume response request mismatch"
        );
        // Consume before any execution/proving. Repeated interruptions allocate fresh IDs.
        let pending = self.pending.remove(&handle.call_id).unwrap();
        let (state, receipt) = self
            .prover
            .resume(&pending.program, pending.state, response)?;
        let (boundary, sequence) = self.prover.verify(
            &pending.program,
            &receipt,
            Some((&pending.boundary, pending.sequence, response)),
        )?;
        self.record(pending.program, state, receipt, boundary, sequence)
    }
    fn record(
        &mut self,
        program: Arc<ContinuationProgram>,
        state: SuspendedFrame,
        receipt: InterruptionReceipt,
        boundary: ContinuationBoundary,
        sequence: u32,
    ) -> Result<RootEvent> {
        let handle = if matches!(receipt.event, ContinuationEvent::Interrupted(_)) {
            let call_id = self.next;
            self.next = self.next.checked_add(1).context("resume ID overflow")?;
            self.pending.insert(
                call_id,
                Pending {
                    program,
                    state,
                    boundary,
                    sequence,
                },
            );
            Some(ResumeHandle {
                transaction: self.transaction,
                call_id,
            })
        } else {
            None
        };
        Ok(RootEvent { handle, receipt })
    }
    pub fn is_complete(&self) -> bool {
        self.pending.is_empty()
    }
}
