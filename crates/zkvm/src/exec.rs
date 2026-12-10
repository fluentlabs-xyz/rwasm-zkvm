//! Stateless synchronous `_exec`: independently proved frames linked by expected invocation memory.
use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use fluentbase_types::ExitCode;
use num_traits::FromPrimitive;
use rwasm::{StoreTr, TrapCode, TypedCaller, Value};
use serde::{Deserialize, Serialize};

use crate::{
    syscall::{keccak256, ReferenceContext, MAX_IO_BYTES},
    FluentContext, FluentOutcome, FluentProver, FluentReceipt, ProofMetrics, ResourceLimits,
    RwasmProgram,
};

/// An invocation selected by the verifier. `state` selects a catalog entrypoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatelessRequest {
    pub code_hash: [u8; 32],
    pub input: Vec<u8>,
    pub state: u32,
    pub fuel_limit: u64,
}
pub(crate) type Request = StatelessRequest;

#[derive(Clone)]
struct Module {
    wasm: Vec<u8>,
    entries: BTreeMap<u32, String>,
}
/// Trusted code and selector mapping, supplied independently of the proof bundle.
#[derive(Clone, Default)]
pub struct ModuleCatalog {
    modules: BTreeMap<[u8; 32], Module>,
}
impl ModuleCatalog {
    /// The deployment identifier is Keccak-256 of the exact Wasm bytes. Compiler identity
    /// remains separate and also commits the pinned runtime, ABI and resource policy.
    pub fn insert(&mut self, wasm: &[u8], entries: &[(u32, &str)]) -> Result<[u8; 32]> {
        ensure!(!entries.is_empty(), "empty entrypoint map");
        let mut mapping = BTreeMap::new();
        for &(state, entry) in entries {
            ensure!(
                mapping.insert(state, entry.to_owned()).is_none(),
                "duplicate selector"
            );
        }
        let hash = keccak256(wasm);
        ensure!(!self.modules.contains_key(&hash), "duplicate module");
        self.modules.insert(
            hash,
            Module {
                wasm: wasm.to_vec(),
                entries: mapping,
            },
        );
        Ok(hash)
    }
    pub(crate) fn compile(
        &self,
        request: &Request,
        limits: StatelessLimits,
        calls: Vec<Call>,
    ) -> Result<RwasmProgram> {
        self.compile_profile(request, limits, calls, false)
    }
    pub(crate) fn compile_unified(
        &self,
        request: &Request,
        limits: StatelessLimits,
        calls: Vec<Call>,
    ) -> Result<RwasmProgram> {
        // Admit the root-only _resume import while retaining the response-record lowering
        // used by native witness discovery and the unified compiler.
        let mut program = self.compile_profile(request, limits, calls, true)?;
        program.continuations = false;
        Ok(program)
    }
    pub(crate) fn compile_continuation(
        &self,
        request: &Request,
        limits: StatelessLimits,
    ) -> Result<RwasmProgram> {
        self.compile_profile(request, limits, vec![], true)
    }
    fn compile_profile(
        &self,
        request: &Request,
        limits: StatelessLimits,
        calls: Vec<Call>,
        continuations: bool,
    ) -> Result<RwasmProgram> {
        let module = self
            .modules
            .get(&request.code_hash)
            .context("unknown stateless code hash")?;
        let entry = module
            .entries
            .get(&request.state)
            .context("unknown entry selector")?;
        RwasmProgram::compile_stateless(
            &module.wasm,
            entry,
            FluentContext {
                input: request.input.clone(),
                return_data: Vec::new(),
                state: request.state,
                max_output_bytes: limits.max_output_bytes,
            },
            limits.frame,
            calls,
            continuations,
        )
    }
}

/// Admission policy, chosen by the verifier; frame proofs always use metered execution.
#[derive(Debug, Clone, Copy)]
pub struct StatelessLimits {
    pub frame: ResourceLimits,
    pub max_depth: u32,
    pub max_frames: u32,
    pub max_total_io_bytes: u32,
    pub max_output_bytes: u32,
    /// Sum of requested frame budgets (deliberately includes nested budgets).
    pub max_total_fuel: u64,
}
impl Default for StatelessLimits {
    fn default() -> Self {
        Self {
            frame: ResourceLimits::default(),
            max_depth: 16,
            max_frames: 64,
            max_total_io_bytes: MAX_IO_BYTES as u32,
            max_output_bytes: 1024 * 1024,
            max_total_fuel: 100_000_000,
        }
    }
}
impl StatelessLimits {
    pub(crate) fn validate(self) -> Result<()> {
        self.frame.validate()?;
        ensure!(
            (1..=64).contains(&self.max_depth) && (1..=1024).contains(&self.max_frames),
            "invalid frame/depth limits"
        );
        ensure!(
            self.max_total_io_bytes as usize <= MAX_IO_BYTES
                && self.max_output_bytes as usize <= MAX_IO_BYTES,
            "invalid stateless IO limits"
        );
        ensure!(
            self.max_total_fuel < u64::MAX,
            "stateless fuel must be bounded"
        );
        Ok(())
    }
}
#[derive(Default)]
struct Budget {
    frames: u32,
    io: u64,
    fuel: u64,
}
impl Budget {
    fn enter(&mut self, request: &Request, depth: u32, limits: StatelessLimits) -> Result<()> {
        ensure!(depth < limits.max_depth, "stateless depth limit exceeded");
        self.frames += 1;
        self.io += request.input.len() as u64;
        self.fuel = self
            .fuel
            .checked_add(request.fuel_limit)
            .context("fuel overflow")?;
        ensure!(
            self.frames <= limits.max_frames && self.fuel <= limits.max_total_fuel,
            "stateless frame/fuel limit exceeded"
        );
        self.output(0, limits)
    }
    fn output(&mut self, n: usize, limits: StatelessLimits) -> Result<()> {
        self.io += n as u64;
        ensure!(
            self.io <= u64::from(limits.max_total_io_bytes),
            "stateless IO budget exceeded"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameCall {
    pub request: Request,
    pub outcome: FluentOutcome,
}
pub(crate) type Call = FrameCall;

impl FrameCall {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.outcome.execution.fuel_consumed <= self.request.fuel_limit,
            "child exceeded forwarded fuel"
        );
        ensure!(
            self.outcome.execution.fuel_remaining
                == self.request.fuel_limit - self.outcome.execution.fuel_consumed,
            "invalid child fuel accounting"
        );
        ensure!(
            self.outcome.exit_code <= 0
                && self.outcome.execution.trap != Some(TrapCode::InterruptionCalled as u8),
            "suspended children are unsupported"
        );
        Ok(())
    }
    fn exit_code(&self) -> Result<i32> {
        self.validate()?;
        Ok(match self.outcome.execution.trap {
            None => 0,
            Some(t) if t == TrapCode::ExecutionHalted as u8 => self.outcome.exit_code,
            Some(t) => {
                ExitCode::from(TrapCode::from_u8(t).context("unknown child trap")?).into_i32()
            }
        })
    }
}
/// Encoding has a fixed 64-byte header and padded byte arrays; all data lives in initial
/// memory, never in instructions. The verifier rebuilds it from verified direct children.
pub(crate) fn encode_calls(calls: &[Call]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for call in calls {
        call.validate()?;
        let r = &call.request;
        let required = 64usize
            .checked_add(r.input.len().next_multiple_of(4))
            .and_then(|n| n.checked_add(call.outcome.output.len().next_multiple_of(4)))
            .context("exec tape overflow")?;
        ensure!(
            required <= MAX_IO_BYTES - bytes.len(),
            "exec transcript exceeds service limit"
        );
        bytes.extend(r.code_hash);
        bytes.extend(r.state.to_le_bytes());
        bytes.extend((r.input.len() as u32).to_le_bytes());
        bytes.extend(r.fuel_limit.to_le_bytes());
        bytes.extend(call.outcome.execution.fuel_consumed.to_le_bytes());
        bytes.extend(call.exit_code()?.to_le_bytes());
        bytes.extend((call.outcome.output.len() as u32).to_le_bytes());
        for data in [&r.input, &call.outcome.output] {
            bytes.extend(data);
            bytes.resize(bytes.len().next_multiple_of(4), 0);
        }
    }
    Ok(bytes)
}

/// A flat preorder tree avoids unbounded recursive deserialization. Child indices are
/// consumed in strict preorder; every frame must be used exactly once.
#[derive(Clone, Serialize, Deserialize)]
pub struct StatelessFrameReceipt {
    pub request: StatelessRequest,
    pub children: Vec<u32>,
    pub receipt: FluentReceipt,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct StatelessReceipt {
    pub frames: Vec<StatelessFrameReceipt>,
}
impl StatelessReceipt {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(postcard::to_allocvec(self)?)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= 64 * 1024 * 1024,
            "stateless receipt exceeds size limit"
        );
        let (receipt, tail): (Self, _) = postcard::take_from_bytes(bytes)?;
        ensure!(
            tail.is_empty() && receipt.frames.len() <= 1024,
            "invalid stateless receipt framing"
        );
        Ok(receipt)
    }
}
struct Witness {
    request: Request,
    outcome: FluentOutcome,
    children: Vec<Witness>,
}

/// CPU STARK proofs for all frames; verification compiles only verifier-selected code.
/// This is a proof bundle, not recursive aggregation or a chain state-transition proof.
pub struct StatelessProver {
    catalog: ModuleCatalog,
    limits: StatelessLimits,
    inner: FluentProver,
}
impl StatelessProver {
    pub fn new(catalog: ModuleCatalog, limits: StatelessLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self {
            catalog,
            limits,
            inner: FluentProver::with_limits(limits.frame)?,
        })
    }
    fn witness(&self, request: Request, depth: u32, budget: &mut Budget) -> Result<Witness> {
        budget.enter(&request, depth, self.limits)?;
        let mut calls = Vec::new();
        let mut children = Vec::new();
        loop {
            let program = self.catalog.compile(&request, self.limits, calls.clone())?;
            let (outcome, _, pending) = program.run_fluent_reference(&[], request.fuel_limit)?;
            if let Some(next) = pending {
                let child = self.witness(next, depth + 1, budget)?;
                calls.push(Call {
                    request: child.request.clone(),
                    outcome: child.outcome.clone(),
                });
                encode_calls(&calls)?;
                children.push(child);
            } else {
                budget.output(outcome.output.len(), self.limits)?;
                Call {
                    request: request.clone(),
                    outcome: outcome.clone(),
                }
                .validate()?;
                return Ok(Witness {
                    request,
                    outcome,
                    children,
                });
            }
        }
    }
    pub fn prove(
        &mut self,
        request: &StatelessRequest,
    ) -> Result<(StatelessReceipt, Vec<ProofMetrics>)> {
        let witness = self.witness(request.clone(), 0, &mut Budget::default())?;
        let mut frames = Vec::new();
        let mut metrics = Vec::new();
        self.prove_frame(witness, &mut frames, &mut metrics)?;
        Ok((StatelessReceipt { frames }, metrics))
    }
    fn prove_frame(
        &mut self,
        witness: Witness,
        frames: &mut Vec<StatelessFrameReceipt>,
        metrics: &mut Vec<ProofMetrics>,
    ) -> Result<u32> {
        let calls = witness
            .children
            .iter()
            .map(|c| Call {
                request: c.request.clone(),
                outcome: c.outcome.clone(),
            })
            .collect();
        let program = self.catalog.compile(&witness.request, self.limits, calls)?;
        let (receipt, measured) = self
            .inner
            .prove(&program, &[], witness.request.fuel_limit)?;
        ensure!(
            receipt.outcome == witness.outcome,
            "canonical/native stateless execution mismatch"
        );
        let index = frames.len() as u32;
        frames.push(StatelessFrameReceipt {
            request: witness.request,
            children: Vec::new(),
            receipt,
        });
        metrics.push(measured);
        let mut children = Vec::new();
        for child in witness.children {
            children.push(self.prove_frame(child, frames, metrics)?);
        }
        frames[index as usize].children = children;
        Ok(index)
    }
    pub fn verify(
        &self,
        expected: &StatelessRequest,
        receipt: &StatelessReceipt,
    ) -> Result<FluentOutcome> {
        ensure!(
            !receipt.frames.is_empty() && receipt.frames.len() <= self.limits.max_frames as usize,
            "invalid frame count"
        );
        let mut next = 0;
        let outcome = self.verify_frame(expected, receipt, &mut next, 0, &mut Budget::default())?;
        ensure!(next == receipt.frames.len(), "unused proof frames");
        Ok(outcome)
    }
    fn verify_frame(
        &self,
        expected: &Request,
        bundle: &StatelessReceipt,
        next: &mut usize,
        depth: u32,
        budget: &mut Budget,
    ) -> Result<FluentOutcome> {
        budget.enter(expected, depth, self.limits)?;
        let frame = bundle.frames.get(*next).context("missing proof frame")?;
        ensure!(&frame.request == expected, "frame request mismatch");
        *next += 1;
        ensure!(
            frame.children.len() <= self.limits.max_frames as usize,
            "too many child references"
        );
        let mut calls = Vec::new();
        for &index in &frame.children {
            ensure!(
                index as usize == *next,
                "children must be used exactly once in preorder"
            );
            let request = bundle
                .frames
                .get(*next)
                .context("missing child frame")?
                .request
                .clone();
            let outcome = self.verify_frame(&request, bundle, next, depth + 1, budget)?;
            calls.push(Call { request, outcome });
        }
        let program = self.catalog.compile(expected, self.limits, calls)?;
        let outcome = self
            .inner
            .verify(&program, &[], expected.fuel_limit, &frame.receipt)?;
        Call {
            request: expected.clone(),
            outcome: outcome.clone(),
        }
        .validate()?;
        budget.output(outcome.output.len(), self.limits)?;
        Ok(outcome)
    }
}

/// Independent canonical interpreter adapter. Missing transcript entries expose requests
/// to witness discovery; they never produce an accepted proof or a successful reference run.
pub(crate) fn reference_exec(
    caller: &mut TypedCaller<'_, ReferenceContext>,
    params: &[Value],
    result: &mut [Value],
) -> std::result::Result<(), TrapCode> {
    let p = |i: usize| params[i].i32().unwrap() as u32 as usize;
    let remaining = caller.remaining_fuel().unwrap();
    let fuel_limit = if p(3) == 0 {
        remaining
    } else {
        let bytes = caller.memory_read_into_vec(p(3), 16)?;
        u64::from_le_bytes(bytes[..8].try_into().unwrap()).min(remaining)
    };
    let code_hash = caller.memory_read_into_vec(p(0), 32)?.try_into().unwrap();
    let input = caller.memory_read_into_vec(p(1), p(2))?;
    let request = Request {
        code_hash,
        input,
        state: p(4) as u32,
        fuel_limit,
    };
    let call = caller
        .data()
        .calls
        .as_ref()
        .and_then(|c| c.get(caller.data().cursor))
        .cloned();
    let Some(call) = call else {
        caller.data_mut().pending = Some(request);
        return Err(TrapCode::InterruptionCalled);
    };
    if call.request != request || call.validate().is_err() {
        return Err(TrapCode::IllegalOpcode);
    }
    caller.data_mut().cursor += 1;
    caller.try_consume_fuel(call.outcome.execution.fuel_consumed)?;
    caller.data_mut().invocation.return_data = call.outcome.output.clone();
    if p(3) != 0 {
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&call.outcome.execution.fuel_consumed.to_le_bytes());
        caller.memory_write(p(3), &bytes)?;
    }
    result[0] = Value::I32(call.exit_code().map_err(|_| TrapCode::IllegalOpcode)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(prover: &StatelessProver, witness: &Witness) -> Result<()> {
        let calls = witness
            .children
            .iter()
            .map(|c| Call {
                request: c.request.clone(),
                outcome: c.outcome.clone(),
            })
            .collect();
        let program = prover
            .catalog
            .compile(&witness.request, prover.limits, calls)?;
        let expected =
            program.execute_fluent_reference_with_memory(&[], witness.request.fuel_limit)?;
        let actual = prover
            .inner
            .execute_with_memory(&program, &[], witness.request.fuel_limit)?;
        assert_eq!(actual, expected, "request {:?}", witness.request);
        for child in &witness.children {
            check(prover, child)?;
        }
        Ok(())
    }
    fn pair(child_body: &str, call_body: &str) -> Result<(ModuleCatalog, Request)> {
        let mut catalog = ModuleCatalog::default();
        let child = wat::parse_str(format!(
            r#"(module
            (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
            (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
            (import "fluentbase_v1preview" "_exit" (func $exit (param i32)))
            (memory 1) (func (export "main") {child_body}))"#
        ))?;
        let hash = catalog.insert(&child, &[(7, "main")])?;
        let parent = wat::parse_str(format!(
            r#"(module
            (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
            (import "fluentbase_v1preview" "_exec" (func $exec (param i32 i32 i32 i32 i32) (result i32)))
            (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
            (import "fluentbase_v1preview" "_forward_output" (func $forward (param i32 i32)))
            (import "fluentbase_v1preview" "_output_size" (func $size (result i32)))
            (memory 1) (func (export "main")
                i32.const 0 i32.const 0 i32.const 32 call $read
                i32.const 64 i32.const 19 i32.store
                {call_body}))"#
        ))?;
        let code_hash = catalog.insert(&parent, &[(0, "main")])?;
        Ok((
            catalog,
            Request {
                code_hash,
                input: hash.to_vec(),
                state: 0,
                fuel_limit: 100_000,
            },
        ))
    }
    #[test]
    fn exec_memory_fuel_errors_and_multiple_calls_match_canonical_interpreter() -> Result<()> {
        let leaf =
            "i32.const 0 i32.const 0 i32.const 4 call $read i32.const 0 i32.const 4 call $write";
        for child in [
            leaf,
            "i32.const 0 i32.const 3 call $write unreachable",
            "",
            "unreachable",
            "i32.const -1 call $exit",
            "(loop $l br $l)",
        ] {
            for (pointer, fuel) in [
                (0, 0i64),
                (1, 0),
                (129, 0),
                (129, 500),
                (129, 1000000),
                (129, -1),
                (129, 1i64 << 33),
            ] {
                let body = format!("i32.const 129 i64.const {fuel} i64.store
                    i32.const 137 i64.const -1 i64.store
                    i32.const 80 i32.const 0 i32.const 64 i32.const 4 i32.const {pointer} i32.const 7 call $exec i32.store
                    i32.const 80 i32.const 4 call $write
                    i32.const 0 call $size call $forward i32.const 129 i32.const 16 call $write");
                // Use a bounded child for the null-pointer case; the loop otherwise uses the whole frame budget.
                let (catalog, request) = pair(child, &body)?;
                let prover = StatelessProver::new(catalog, StatelessLimits::default())?;
                let witness = prover.witness(request, 0, &mut Budget::default())?;
                check(&prover, &witness)?;
            }
        }
        for requested in [(1u64 << 32) + 50_000, (1u64 << 33) + 500_000] {
            let body = format!(
                "i32.const 129 i64.const {requested} i64.store
                i32.const 0 i32.const 64 i32.const 4 i32.const 129 i32.const 7 call $exec drop
                i32.const 129 i32.const 16 call $write"
            );
            let (catalog, mut request) = pair(leaf, &body)?;
            request.fuel_limit = (1u64 << 33) + 100_000;
            let limits = StatelessLimits {
                max_total_fuel: 1u64 << 36,
                ..Default::default()
            };
            let prover = StatelessProver::new(catalog, limits)?;
            let witness = prover.witness(request, 0, &mut Budget::default())?;
            check(&prover, &witness)?;
        }
        let body = "i32.const 0 i32.const 64 i32.const 4 i32.const 0 i32.const 7 call $exec drop
            i32.const 0 call $size call $forward
            i32.const 64 i32.const 23 i32.store
            i32.const 0 i32.const 64 i32.const 4 i32.const 0 i32.const 7 call $exec drop
            i32.const 0 call $size call $forward";
        let (catalog, request) = pair(leaf, body)?;
        let prover = StatelessProver::new(catalog, StatelessLimits::default())?;
        let witness = prover.witness(request, 0, &mut Budget::default())?;
        assert_eq!(witness.children.len(), 2);
        assert_eq!(
            witness.outcome.output,
            [19u32.to_le_bytes(), 23u32.to_le_bytes()].concat()
        );
        check(&prover, &witness)?;
        // Odd input/output lengths must advance over padding without consuming or exposing it.
        let body = "i32.const 0 i32.const 64 i32.const 3 i32.const 0 i32.const 7 call $exec drop
            i32.const 0 call $size call $forward
            i32.const 0 i32.const 64 i32.const 1 i32.const 0 i32.const 7 call $exec drop
            i32.const 0 call $size call $forward";
        let (catalog, request) = pair("i32.const 0 i32.const 3 call $write", body)?;
        let prover = StatelessProver::new(catalog, StatelessLimits::default())?;
        let witness = prover.witness(request, 0, &mut Budget::default())?;
        assert_eq!(witness.outcome.output, vec![0; 6]);
        check(&prover, &witness)?;
        // Validate all pointers before a child can be discovered. No phantom child proof is needed.
        for (hash, input, len, fuel) in [
            (65520, 0, 0, 0),
            (0, 65535, 2, 0),
            (0, 0, 0, 65530),
            (0, -1, 0, 0),
        ] {
            let (catalog,request) = pair(leaf,&format!("i32.const {hash} i32.const {input} i32.const {len} i32.const {fuel} i32.const 7 call $exec drop"))?;
            let prover = StatelessProver::new(catalog, StatelessLimits::default())?;
            let witness = prover.witness(request, 0, &mut Budget::default())?;
            assert!(witness.children.is_empty());
            assert_eq!(
                witness.outcome.execution.trap,
                Some(TrapCode::MemoryOutOfBounds as u8)
            );
            check(&prover, &witness)?;
        }
        Ok(())
    }
    #[test]
    fn native_constraints_reject_wrong_requests_and_unused_entries() -> Result<()> {
        let (catalog, request) = pair(
            "",
            "i32.const 0 i32.const 64 i32.const 4 i32.const 0 i32.const 7 call $exec drop",
        )?;
        let prover = StatelessProver::new(catalog, StatelessLimits::default())?;
        let witness = prover.witness(request.clone(), 0, &mut Budget::default())?;
        let child = &witness.children[0];
        let call = Call {
            request: child.request.clone(),
            outcome: child.outcome.clone(),
        };
        let program = prover
            .catalog
            .compile(&request, prover.limits, vec![call.clone()])?;
        let commitment = prover.inner.program_commitment(&program)?;
        for field in 0..6 {
            let mut changed = call.clone();
            match field {
                0 => changed.request.code_hash[0] ^= 1,
                1 => changed.request.input[0] ^= 1,
                2 => changed.request.state += 1,
                3 => {
                    changed.request.fuel_limit += 1;
                    changed.outcome.execution.fuel_remaining += 1;
                }
                _ => (),
            }
            let calls = if field == 4 {
                vec![changed.clone(), changed]
            } else if field == 5 {
                vec![]
            } else {
                vec![changed]
            };
            let program = prover.catalog.compile(&request, prover.limits, calls)?;
            assert_eq!(prover.inner.program_commitment(&program)?, commitment);
            assert!(
                prover
                    .inner
                    .execute(&program, &[], request.fuel_limit)
                    .is_err(),
                "field {field}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod proof_tests {
    use super::*;
    #[test]
    fn real_conditional_parent_proof_cannot_substitute_an_unproved_child_output() -> Result<()> {
        let mut catalog = ModuleCatalog::default();
        let leaf = wat::parse_str(
            r#"(module
            (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
            (memory 1) (data (i32.const 0) "good")
            (func (export "main") i32.const 0 i32.const 4 call $write))"#,
        )?;
        let leaf_hash = catalog.insert(&leaf, &[(0, "main")])?;
        let parent = wat::parse_str(
            r#"(module
            (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
            (import "fluentbase_v1preview" "_exec" (func $exec (param i32 i32 i32 i32 i32) (result i32)))
            (import "fluentbase_v1preview" "_forward_output" (func $forward (param i32 i32)))
            (memory 1) (func (export "main")
                i32.const 0 i32.const 0 i32.const 32 call $read
                i32.const 0 i32.const 0 i32.const 0 i32.const 0 i32.const 0 call $exec drop
                i32.const 0 i32.const 4 call $forward))"#,
        )?;
        let parent_hash = catalog.insert(&parent, &[(0, "main")])?;
        let request = Request {
            code_hash: parent_hash,
            input: leaf_hash.to_vec(),
            state: 0,
            fuel_limit: 100_000,
        };
        let mut prover = StatelessProver::new(catalog, StatelessLimits::default())?;
        let witness = prover.witness(request.clone(), 0, &mut Budget::default())?;
        let child = &witness.children[0];
        let leaf_program = prover
            .catalog
            .compile(&child.request, prover.limits, vec![])?;
        let (child_receipt, _) =
            prover
                .inner
                .prove(&leaf_program, &[], child.request.fuel_limit)?;
        let mut fake = child.outcome.clone();
        fake.output = b"evil".to_vec();
        let parent_program = prover.catalog.compile(
            &request,
            prover.limits,
            vec![Call {
                request: child.request.clone(),
                outcome: fake,
            }],
        )?;
        let (parent_receipt, _) = prover
            .inner
            .prove(&parent_program, &[], request.fuel_limit)?;
        // This is a real, valid conditional proof. Its expected memory contains a fabricated response.
        assert_eq!(
            prover
                .inner
                .verify(&parent_program, &[], request.fuel_limit, &parent_receipt)?
                .output,
            b"evil"
        );
        let bundle = StatelessReceipt {
            frames: vec![
                StatelessFrameReceipt {
                    request: request.clone(),
                    children: vec![1],
                    receipt: parent_receipt,
                },
                StatelessFrameReceipt {
                    request: child.request.clone(),
                    children: vec![],
                    receipt: child_receipt.clone(),
                },
            ],
        };
        // The bundle verifier reconstructs "good" from the verified child, so the parent's
        // expected executable commitment differs and the forged composition is rejected.
        assert!(prover.verify(&request, &bundle).is_err());
        let base_program = RwasmProgram::compile_fluent(&leaf, "main", FluentContext::default())?;
        assert!(prover
            .inner
            .verify(&base_program, &[], child.request.fuel_limit, &child_receipt)
            .is_err());
        Ok(())
    }
}
