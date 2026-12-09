use anyhow::{ensure, Result};
use rwasm_openvm::{
    ExecutionOutcome, FluentOutcome, FrameCall, FrameProver, ModuleCatalog, NativeFrameEvent,
    StatelessRequest,
};
use rwasm_stf_types::{
    self as types, Call, Context, Frame, Journal, Outcome, Policy, Request, Snapshot,
};

pub(crate) fn request(r: &StatelessRequest) -> Request {
    Request {
        code_hash: r.code_hash,
        input: r.input.clone(),
        state: r.state,
        fuel_limit: r.fuel_limit,
    }
}
pub(crate) fn native_request(r: &Request) -> StatelessRequest {
    StatelessRequest {
        code_hash: r.code_hash,
        input: r.input.clone(),
        state: r.state,
        fuel_limit: r.fuel_limit,
    }
}
pub(crate) fn outcome(o: &FluentOutcome) -> Outcome {
    Outcome {
        result: o.execution.result,
        trap: o.execution.trap,
        during_initialization: o.execution.during_initialization,
        fuel_consumed: o.execution.fuel_consumed,
        fuel_remaining: o.execution.fuel_remaining,
        exit_code: o.exit_code,
        output: o.output.clone(),
    }
}
pub(crate) fn native_outcome(o: &Outcome) -> FluentOutcome {
    FluentOutcome {
        execution: ExecutionOutcome {
            result: o.result,
            trap: o.trap,
            during_initialization: o.during_initialization,
            fuel_consumed: o.fuel_consumed,
            fuel_remaining: o.fuel_remaining,
        },
        exit_code: o.exit_code,
        output: o.output.clone(),
    }
}
pub(crate) fn native_calls(calls: &[Call]) -> Vec<FrameCall> {
    calls
        .iter()
        .map(|c| FrameCall {
            request: native_request(&c.request),
            outcome: native_outcome(&c.outcome),
        })
        .collect()
}

pub(crate) struct Witness {
    pub frames: Vec<Frame>,
    pub final_state: Snapshot,
}
struct Scheduler<'a> {
    prover: &'a FrameProver,
    catalog: &'a ModuleCatalog,
    policy: Policy,
    context: Context,
    journal: Journal,
    frames: Vec<Option<Frame>>,
    calls: u32,
    io: u64,
    fuel: u64,
}
impl Witness {
    pub fn execute(
        prover: &FrameProver,
        catalog: &ModuleCatalog,
        root: &StatelessRequest,
        initial: &Snapshot,
        context: Context,
        policy: Policy,
    ) -> Result<Self> {
        let mut scheduler = Scheduler {
            prover,
            catalog,
            policy,
            context,
            journal: Journal::new(initial, policy).map_err(anyhow::Error::msg)?,
            frames: Vec::new(),
            calls: 0,
            io: 0,
            fuel: 0,
        };
        scheduler.frame(root, 0)?;
        Ok(Self {
            frames: scheduler.frames.into_iter().map(Option::unwrap).collect(),
            final_state: scheduler.journal.snapshot(),
        })
    }
}
impl Scheduler<'_> {
    fn frame(&mut self, root: &StatelessRequest, depth: u32) -> Result<Outcome> {
        ensure!(
            depth < self.policy.max_depth && self.frames.len() < self.policy.max_frames as usize,
            "STF frame/depth capacity exceeded"
        );
        self.fuel = self
            .fuel
            .checked_add(root.fuel_limit)
            .ok_or_else(|| anyhow::anyhow!("STF fuel overflow"))?;
        self.io += root.input.len() as u64;
        ensure!(
            self.fuel <= self.policy.max_total_fuel && self.io <= self.policy.max_io_bytes as u64,
            "STF work capacity exceeded"
        );
        let index = self.frames.len();
        self.frames.push(None);
        let checkpoint = self.journal.clone();
        let program = self.prover.compile(self.catalog, root, vec![])?;
        let mut state = self.prover.start(&program)?;
        let mut calls = Vec::new();
        let final_outcome = loop {
            match state.event()? {
                NativeFrameEvent::Complete(result) => break outcome(&result),
                NativeFrameEvent::Call(r) => {
                    self.calls += 1;
                    self.io += r.input.len() as u64;
                    ensure!(
                        self.calls <= self.policy.max_calls
                            && self.io <= self.policy.max_io_bytes as u64,
                        "STF call capacity exceeded"
                    );
                    let request = request(&r);
                    let (response, child) = if r.code_hash == types::abi::STORAGE_READ
                        || r.code_hash == types::abi::STORAGE_WRITE
                    {
                        (
                            self.journal
                                .host(&request, self.context)
                                .map_err(anyhow::Error::msg)?,
                            None,
                        )
                    } else {
                        let child = self.frames.len() as u32;
                        (self.frame(&r, depth + 1)?, Some(child))
                    };
                    self.io += response.output.len() as u64;
                    ensure!(
                        self.io <= self.policy.max_io_bytes as u64,
                        "STF IO capacity exceeded"
                    );
                    self.prover.resume(
                        &mut state,
                        FrameCall {
                            request: r,
                            outcome: native_outcome(&response),
                        },
                    )?;
                    calls.push(Call {
                        request,
                        outcome: response,
                        child,
                    });
                }
            }
        };
        final_outcome
            .validate(root.fuel_limit)
            .map_err(anyhow::Error::msg)?;
        self.io += final_outcome.output.len() as u64;
        ensure!(
            self.io <= self.policy.max_io_bytes as u64,
            "STF IO capacity exceeded"
        );
        if final_outcome.status().map_err(anyhow::Error::msg)? != 0 {
            self.journal = checkpoint;
        }
        self.frames[index] = Some(Frame {
            request: request(root),
            outcome: final_outcome.clone(),
            calls,
            executable_commit: [0; 32],
            proof_input_commit: [0; 32],
        });
        Ok(final_outcome)
    }
}
