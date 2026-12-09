use std::{sync::Arc, time::Instant};

use anyhow::{ensure, Context, Result};
use openvm_circuit::{
    arch::{
        hasher::poseidon2::vm_poseidon2_hasher, verify_segments, ContinuationVmProof,
        ContinuationVmProver, VirtualMachine, VmInstance, PROGRAM_AIR_ID,
        PROGRAM_CACHED_TRACE_INDEX,
    },
    system::program::trace::compute_exe_commit_from_mem_config,
};
use openvm_rv32im_circuit::{Rv32ImConfig, Rv32ImCpuBuilder};
use openvm_stark_backend::{
    keygen::types::MultiStarkVerifyingKey,
    p3_field::{PrimeCharacteristicRing, PrimeField32},
    StarkEngine,
};
use openvm_stark_sdk::config::{
    app_params_with_100_bits_security,
    baby_bear_poseidon2::{BabyBearPoseidon2Config, BabyBearPoseidon2CpuEngine},
};
use serde::{Deserialize, Serialize};

use crate::{
    lower::{lower, F, PUBLIC_VALUES, REGISTER_BYTES},
    ExecutionOutcome, LoweringStats, RwasmProgram,
};

type Engine = BabyBearPoseidon2CpuEngine;
type Vm = VirtualMachine<Engine, Rv32ImCpuBuilder>;
type Config = BabyBearPoseidon2Config;

/// Contains no prover-supplied verifying key or executable commitment.
#[derive(Clone, Serialize, Deserialize)]
pub struct Receipt {
    pub outcome: ExecutionOutcome,
    pub proof: ContinuationVmProof<Config>,
}

fn digest(commitment: impl Into<[F; 8]>) -> [u32; 8] {
    commitment.into().map(|word| word.as_canonical_u32())
}

/// The program commitment carried by a proof's first segment. Verification binds it, through
/// the executable commitment, to the expected module; every later segment must repeat it.
fn proved_program_commitment(proof: &ContinuationVmProof<Config>) -> Result<[u32; 8]> {
    let commitment = proof
        .per_segment
        .first()
        .and_then(|segment| segment.trace_vdata.get(PROGRAM_AIR_ID))
        .and_then(|data| data.as_ref())
        .and_then(|data| data.cached_commitments.get(PROGRAM_CACHED_TRACE_INDEX))
        .context("receipt carries no program commitment")?;
    Ok(digest(*commitment))
}

impl Receipt {
    /// Commitment to the lowered instructions this receipt was proved against. It identifies
    /// the module, entrypoint and resource policy, and is the same for every invocation.
    pub fn program_commitment(&self) -> Result<[u32; 8]> {
        proved_program_commitment(&self.proof)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(postcard::to_allocvec(self)?)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= 64 * 1024 * 1024,
            "receipt exceeds prototype size limit"
        );
        let (receipt, remaining) = postcard::take_from_bytes(bytes)?;
        ensure!(remaining.is_empty(), "trailing receipt bytes");
        Ok(receipt)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirMetrics {
    pub name: String,
    pub rows: u64,
    pub columns: usize,
    pub cells: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProofMetrics {
    pub lowering: LoweringStats,
    pub preparation_ms: f64,
    /// Includes metered execution, trace generation, and all segment proofs; excludes keygen.
    pub proving_ms: f64,
    pub segments: usize,
    pub receipt_bytes: usize,
    /// Sum of padded rows times total trace width for each present AIR, across segments.
    pub padded_trace_cells: u64,
    pub airs: Vec<AirMetrics>,
}

/// Diagnostic counts of one lowered execution. They are not part of any proof statement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionCounts {
    /// OpenVM instructions executed, including the terminating one.
    pub native_instructions: u64,
    /// Canonical rWasm instructions executed, including the module initializer. `None` on the
    /// straight-line path, which keeps no step counter.
    pub canonical_instructions: Option<u64>,
}

/// A fixed, locally constructed circuit configuration and its canonical verifying key.
/// Uses OpenVM's production App parameter constructor, rather than testing parameters.
pub struct CpuProver {
    pub(crate) vm: Option<Vm>,
    pub(crate) vk: MultiStarkVerifyingKey<Config>,
    /// Trace height (log2) of the selected parameter profile.
    log_trace_height: usize,
    pub keygen_ms: f64,
}

impl CpuProver {
    /// Prover and verifier for the default resource policy.
    pub fn new() -> Result<Self> {
        Self::with_limits(crate::ResourceLimits::default())
    }

    /// Prover and verifier for a resource policy. A native-instruction budget above the default
    /// selects a taller parameter profile and therefore a different verifying key, so both
    /// sides must construct it from the same policy.
    pub fn with_limits(limits: crate::ResourceLimits) -> Result<Self> {
        limits.validate()?;
        Self::new_with_public_values(PUBLIC_VALUES, limits.log_trace_height())
    }

    pub(crate) fn supports(&self, program: &RwasmProgram) -> Result<()> {
        ensure!(
            program.limits.log_trace_height() <= self.log_trace_height,
            "the program's resource policy admits native programs up to 2^{}, beyond this \
             prover's 2^{} profile; construct it with the same policy",
            program.limits.log_trace_height(),
            self.log_trace_height
        );
        Ok(())
    }

    pub(crate) fn new_with_public_values(
        public_values: usize,
        log_trace_height: usize,
    ) -> Result<Self> {
        let start = Instant::now();
        let mut config = Rv32ImConfig::with_public_values(public_values);
        // Keep the physical register window within the RV32 executors' operand encoding.
        // The lowerer reuses dead registers and loads constants from committed main memory.
        config.rv32i.system.memory_config.addr_spaces[1].num_cells = REGISTER_BYTES;
        let engine = Engine::new(app_params_with_100_bits_security(log_trace_height));
        let (vm, pk) = VirtualMachine::new_with_keygen(engine, Rv32ImCpuBuilder, config)?;
        Ok(Self {
            vm: Some(vm),
            vk: pk.get_vk(),
            log_trace_height,
            keygen_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn lowering_stats(
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<LoweringStats> {
        Ok(lower(program, inputs, fuel_limit)?.stats)
    }

    /// Commitment to the lowered instructions of `program`. The instructions read the inputs,
    /// the fuel limit and any Fluentbase frame from committed initial memory, so this value
    /// depends on the module, its entrypoint and the resource policy alone. A verifier can
    /// compute it once per module; only the initial-memory root changes between invocations.
    pub fn program_commitment(&self, program: &RwasmProgram) -> Result<[u32; 8]> {
        self.supports(program)?;
        let lowered = lower(program, &vec![0; program.input_count], 0)?;
        let vm = self
            .vm
            .as_ref()
            .context("prover is unavailable after failed initialization")?;
        Ok(digest(
            vm.commit_program_on_device(&lowered.exe.program).commitment,
        ))
    }

    /// Counts the instructions one invocation executes, by running the lowered program
    /// without proving. Use it to relate proving cost to canonical work.
    pub fn execution_counts(
        &self,
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<ExecutionCounts> {
        let lowered = lower(program, inputs, fuel_limit)?;
        let vm = self
            .vm
            .as_ref()
            .context("prover is unavailable after failed initialization")?;
        let interpreter = vm.interpreter(&lowered.exe)?;
        let finished = interpreter.execute(Vec::<Vec<F>>::new(), None)?;
        let canonical_instructions = lowered.general.then(|| {
            // SAFETY: the step counter is an aligned word of the configured register file.
            let left = u32::from_le_bytes(unsafe {
                finished
                    .memory
                    .read::<u8, 4>(1, crate::lower::general::STEPS)
            });
            u64::from(program.limits.max_execution_steps.wrapping_sub(left))
        });
        // The program counter reaches its final value exactly once, at termination: find the
        // first instruction count at which a bounded run has arrived there.
        let end = finished.pc();
        let arrived = |count: u64| -> Result<bool> {
            Ok(interpreter.execute(Vec::<Vec<F>>::new(), Some(count))?.pc() == end)
        };
        let mut high = 1u64;
        while !arrived(high)? {
            high *= 2;
        }
        let mut low = high / 2;
        while low < high {
            let middle = (low + high) / 2;
            if arrived(middle)? {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        Ok(ExecutionCounts {
            native_instructions: low + 1,
            canonical_instructions,
        })
    }

    /// Executes the lowered program for differential testing, without producing a proof.
    pub fn execute_lowered(
        &self,
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<ExecutionOutcome> {
        Ok(self
            .execute_lowered_inner(program, inputs, fuel_limit, false)?
            .0)
    }

    /// Diagnostic interpreter snapshot. These bytes are not a separately authenticated
    /// output API; real proofs bind the complete final memory root internally.
    pub fn execute_lowered_with_memory(
        &self,
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<(ExecutionOutcome, Vec<u8>)> {
        self.execute_lowered_inner(program, inputs, fuel_limit, true)
    }

    fn execute_lowered_inner(
        &self,
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
        snapshot: bool,
    ) -> Result<(ExecutionOutcome, Vec<u8>)> {
        ensure!(
            program.fluent.is_none(),
            "use FluentProver for Fluentbase programs"
        );
        let lowered = lower(program, inputs, fuel_limit)?;
        let vm = self
            .vm
            .as_ref()
            .context("prover is unavailable after failed initialization")?;
        let state = vm
            .interpreter(&lowered.exe)?
            .execute(Vec::<Vec<F>>::new(), None)?;
        // SAFETY: address space 3 is configured with PUBLIC_VALUES bytes, the address is zero,
        // and the generated program writes exactly that fixed output region before terminating.
        let bytes = unsafe { state.memory.read::<u8, PUBLIC_VALUES>(3, 0) };
        let outcome = ExecutionOutcome::decode(&bytes.map(F::from_u8))?;
        let mut memory = Vec::new();
        if snapshot {
            // SAFETY: this aligned private cell is initialized to zero or the committed
            // image length; only bounded native memory.grow can update it.
            let length = u32::from_le_bytes(unsafe {
                state
                    .memory
                    .read::<u8, 4>(2, crate::lower::memory::MEMORY_BYTES)
            }) as usize;
            ensure!(
                length <= program.limits.memory_bytes(),
                "invalid lowered memory length"
            );
            memory.reserve(length);
            for offset in (0..length).step_by(4) {
                // SAFETY: the validated layout reserves the configured guest capacity, this dedicated region
                // fits address space 2, and page lengths/offsets are multiples of four.
                let word = unsafe {
                    state
                        .memory
                        .read::<u8, 4>(2, crate::lower::memory::GUEST_MEMORY_BASE + offset as u32)
                };
                memory.extend_from_slice(&word);
            }
        }
        Ok((outcome, memory))
    }

    pub fn prove(
        &mut self,
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<(Receipt, ProofMetrics)> {
        ensure!(
            program.fluent.is_none(),
            "use FluentProver for Fluentbase programs"
        );
        self.supports(program)?;
        let start = Instant::now();
        let lowered = lower(program, inputs, fuel_limit)?;
        let lowering_ms = start.elapsed().as_secs_f64() * 1000.0;
        let (receipt, mut metrics) = self.prove_lowered(lowered)?;
        metrics.preparation_ms += lowering_ms;
        Ok((receipt, metrics))
    }

    pub(crate) fn prove_lowered(
        &mut self,
        lowered: crate::lower::LoweredProgram,
    ) -> Result<(Receipt, ProofMetrics)> {
        let start = Instant::now();
        let vm = self
            .vm
            .take()
            .context("prover is unavailable after failed initialization")?;
        let air_names: Vec<String> = vm.air_names().map(str::to_owned).collect();
        let cached_program = vm.commit_program_on_device(&lowered.exe.program);
        let mut instance = VmInstance::new(vm, Arc::new(lowered.exe), cached_program)?;
        let preparation_ms = start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        let result = instance.prove(Vec::<Vec<F>>::new());
        self.vm = Some(instance.vm);
        let proof = result?;
        let proving_ms = start.elapsed().as_secs_f64() * 1000.0;
        let outcome = decode_execution(&proof.user_public_values.public_values)?;
        let segments = proof.per_segment.len();
        let airs: Vec<_> = self
            .vk
            .inner
            .per_air
            .iter()
            .enumerate()
            .filter_map(|(idx, air)| {
                let rows: u64 = proof
                    .per_segment
                    .iter()
                    .filter_map(|segment| segment.trace_vdata[idx].as_ref())
                    .map(|trace| 1u64 << trace.log_height)
                    .sum();
                let columns = air.params.width.total_width();
                (rows != 0).then(|| AirMetrics {
                    name: air_names[idx].clone(),
                    rows,
                    columns,
                    cells: rows * columns as u64,
                })
            })
            .collect();
        let padded_trace_cells = airs.iter().map(|air| air.cells).sum();
        let receipt = Receipt { outcome, proof };
        let receipt_bytes = receipt.to_bytes()?.len();
        Ok((
            receipt,
            ProofMetrics {
                lowering: lowered.stats,
                preparation_ms,
                proving_ms,
                segments,
                receipt_bytes,
                padded_trace_cells,
                airs,
            },
        ))
    }

    /// Recompiles the expected canonical invocation. Neither the program commitment nor the
    /// verifying key is accepted from the receipt. Public outputs are authenticated to the final
    /// memory root, and must match the receipt's human-readable claim exactly.
    pub fn verify(
        &self,
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
        receipt: &Receipt,
    ) -> Result<ExecutionOutcome> {
        ensure!(
            program.fluent.is_none(),
            "use FluentProver for Fluentbase programs"
        );
        self.supports(program)?;
        self.verify_native(
            lower(program, inputs, fuel_limit)?,
            &receipt.proof,
            PUBLIC_VALUES,
        )?;
        let authenticated =
            ExecutionOutcome::decode(&receipt.proof.user_public_values.public_values)?;
        ensure!(
            authenticated == receipt.outcome,
            "claimed outcome differs from authenticated output"
        );
        Ok(authenticated)
    }

    fn verify_native(
        &self,
        lowered: crate::lower::LoweredProgram,
        proof: &ContinuationVmProof<Config>,
        public_values: usize,
    ) -> Result<()> {
        let vm = self
            .vm
            .as_ref()
            .context("prover is unavailable after failed initialization")?;
        let cached_program = vm.commit_program_on_device(&lowered.exe.program);
        let expected_commit = compute_exe_commit_from_mem_config(
            &cached_program.commitment,
            &lowered.exe,
            &vm.config().rv32i.system.memory_config,
        );
        let verified = verify_segments(&vm.engine, &self.vk, &proof.per_segment)?;
        ensure!(
            verified.exe_commit == expected_commit,
            "canonical executable commitment mismatch"
        );
        ensure!(
            proof.user_public_values.public_values.len() == public_values,
            "incorrect public-value length"
        );
        proof.user_public_values.verify(
            &vm_poseidon2_hasher(),
            vm.config().rv32i.system.memory_config.memory_dimensions(),
            verified.final_memory_root,
        )?;
        Ok(())
    }
}

fn decode_execution(values: &[crate::lower::F]) -> Result<ExecutionOutcome> {
    if values.len() == PUBLIC_VALUES {
        return ExecutionOutcome::decode(values);
    }
    ensure!(
        values.len() == crate::syscall::PUBLIC_VALUES,
        "incorrect public-value length"
    );
    let mut prefix = values[..PUBLIC_VALUES].to_vec();
    prefix[24..].fill(crate::lower::F::ZERO);
    ExecutionOutcome::decode(&prefix)
}

#[derive(Clone, Serialize, Deserialize)]
pub struct FluentReceipt {
    pub outcome: crate::FluentOutcome,
    pub proof: ContinuationVmProof<Config>,
}
impl FluentReceipt {
    /// See [`Receipt::program_commitment`].
    pub fn program_commitment(&self) -> Result<[u32; 8]> {
        proved_program_commitment(&self.proof)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(postcard::to_allocvec(self)?)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= 64 * 1024 * 1024,
            "receipt exceeds prototype size limit"
        );
        let (receipt, tail) = postcard::take_from_bytes(bytes)?;
        ensure!(tail.is_empty(), "trailing receipt bytes");
        Ok(receipt)
    }
}

/// Separate fixed circuit profile: 64 public bytes, including the constrained output digest.
pub struct FluentProver {
    pub(crate) inner: CpuProver,
}
impl FluentProver {
    pub fn new() -> Result<Self> {
        Self::with_limits(crate::ResourceLimits::default())
    }

    /// See [`CpuProver::with_limits`].
    pub fn with_limits(limits: crate::ResourceLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self {
            inner: CpuProver::new_with_public_values(
                crate::syscall::PUBLIC_VALUES,
                limits.log_trace_height(),
            )?,
        })
    }
    pub fn keygen_ms(&self) -> f64 {
        self.inner.keygen_ms
    }

    /// See [`CpuProver::program_commitment`]: independent of the frame context as well.
    pub fn program_commitment(&self, program: &RwasmProgram) -> Result<[u32; 8]> {
        ensure!(program.fluent.is_some(), "not a Fluentbase program");
        self.inner.program_commitment(program)
    }

    pub fn execute(
        &self,
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<crate::FluentOutcome> {
        Ok(self.execute_with_memory(program, inputs, fuel_limit)?.0)
    }

    pub fn execute_with_memory(
        &self,
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<(crate::FluentOutcome, Vec<u8>)> {
        let f = program
            .layout
            .fluent
            .as_ref()
            .context("not a Fluentbase program")?;
        let lowered = lower(program, inputs, fuel_limit)?;
        let vm = self.inner.vm.as_ref().context("prover unavailable")?;
        let state = vm
            .interpreter(&lowered.exe)?
            .execute(Vec::<Vec<F>>::new(), None)?;
        // SAFETY: the fixed profile configures 64 public bytes at AS3 address zero.
        let values = unsafe { state.memory.read::<u8, 64>(3, 0) }.map(F::from_u8);
        // SAFETY: control is a checked, aligned private region reserved by MemoryLayout.
        let len = u32::from_le_bytes(unsafe { state.memory.read::<u8, 4>(2, f.control.base) });
        let capacity = program
            .fluent
            .as_ref()
            .map_or(0, |context| context.max_output_bytes);
        ensure!(
            len <= capacity && capacity <= f.output.bytes,
            "invalid Fluentbase output length"
        );
        let mut output = Vec::with_capacity(len as usize);
        for i in 0..len {
            // SAFETY: i is bounded by the reserved output capacity above.
            output.push(unsafe { state.memory.read::<u8, 1>(2, f.output.base + i) }[0]);
        }
        let outcome = decode_fluent(&values, output)?;
        // SAFETY: this aligned private length cell is maintained by bounded memory.grow.
        let len = u32::from_le_bytes(unsafe {
            state
                .memory
                .read::<u8, 4>(2, crate::lower::memory::MEMORY_BYTES)
        });
        ensure!(
            len as usize <= program.limits.memory_bytes(),
            "invalid lowered memory length"
        );
        let mut memory = Vec::with_capacity(len as usize);
        for i in (0..len).step_by(4) {
            // SAFETY: page length and guest base are multiples of four and the layout reserves capacity.
            memory.extend_from_slice(&unsafe {
                state
                    .memory
                    .read::<u8, 4>(2, crate::lower::memory::GUEST_MEMORY_BASE + i)
            });
        }
        Ok((outcome, memory))
    }

    pub fn prove(
        &mut self,
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<(FluentReceipt, ProofMetrics)> {
        // Recover the output through constrained native execution, then authenticate its
        // digest against the real proof. No canonical interpreter is used by this path.
        self.inner.supports(program)?;
        let start = Instant::now();
        let outcome = self.execute(program, inputs, fuel_limit)?;
        let lowered = lower(program, inputs, fuel_limit)?;
        let preflight_ms = start.elapsed().as_secs_f64() * 1000.0;
        let (receipt, mut metrics) = self.inner.prove_lowered(lowered)?;
        ensure!(
            decode_fluent(
                &receipt.proof.user_public_values.public_values,
                outcome.output.clone()
            )? == outcome,
            "native execution/proof outcome mismatch"
        );
        let receipt = FluentReceipt {
            outcome,
            proof: receipt.proof,
        };
        metrics.preparation_ms += preflight_ms;
        metrics.receipt_bytes = receipt.to_bytes()?.len();
        Ok((receipt, metrics))
    }

    pub fn verify(
        &self,
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
        receipt: &FluentReceipt,
    ) -> Result<crate::FluentOutcome> {
        ensure!(program.fluent.is_some(), "not a Fluentbase program");
        self.inner.supports(program)?;
        self.inner.verify_native(
            lower(program, inputs, fuel_limit)?,
            &receipt.proof,
            crate::syscall::PUBLIC_VALUES,
        )?;
        let outcome = decode_fluent(
            &receipt.proof.user_public_values.public_values,
            receipt.outcome.output.clone(),
        )?;
        ensure!(
            outcome == receipt.outcome,
            "claimed Fluentbase outcome differs from authenticated output"
        );
        Ok(outcome)
    }
}

pub(crate) fn decode_fluent(values: &[F], output: Vec<u8>) -> Result<crate::FluentOutcome> {
    use openvm_stark_backend::p3_field::PrimeField32;
    ensure!(
        values.len() == crate::syscall::PUBLIC_VALUES,
        "incorrect public-value length"
    );
    let bytes: Vec<u8> = values
        .iter()
        .map(|v| u8::try_from(v.as_canonical_u32()))
        .collect::<std::result::Result<_, _>>()?;
    let exit_code = i32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let len = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
    ensure!(
        output.len() == len as usize,
        "claimed output length mismatch"
    );
    ensure!(
        crate::syscall::keccak256(&output) == bytes[32..64],
        "claimed output digest mismatch"
    );
    Ok(crate::FluentOutcome {
        execution: decode_execution(values)?,
        exit_code,
        output,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::memory::{SIGNATURE_INDEX, SIGNATURE_PRESENT};

    #[test]
    fn pending_signature_is_consumed_and_mismatches_have_real_proofs() -> Result<()> {
        let program = RwasmProgram::compile(
            &wat::parse_str(r#"(module (func (export "main") (result i32) i32.const 7))"#)?,
            "main",
        )?;
        let signature = program
            .opcodes()
            .iter()
            .find_map(|opcode| match opcode {
                rwasm::Opcode::SignatureCheck(index) => Some(*index),
                _ => None,
            })
            .unwrap();
        let fuel = 1000;
        let mut prover = CpuProver::new()?;
        // The public invocation API only permits None. These isolated component
        // fixtures exercise a future caller's committed latch, without accepting
        // arbitrary caller state as a canonical fresh invocation.
        for pending in [None, Some(signature), Some(signature.wrapping_add(1))] {
            let mut lowered = lower(&program, &[], fuel)?;
            for (address, value) in [
                (SIGNATURE_PRESENT, u32::from(pending.is_some())),
                (SIGNATURE_INDEX, pending.unwrap_or_default()),
            ] {
                for (i, byte) in value.to_le_bytes().into_iter().enumerate() {
                    lowered
                        .exe
                        .init_memory
                        .insert((2, address + i as u32), byte);
                }
            }
            let expected = if pending.is_some_and(|index| index != signature) {
                ExecutionOutcome {
                    result: 0,
                    trap: Some(rwasm::TrapCode::BadSignature as u8),
                    fuel_consumed: 0,
                    fuel_remaining: fuel,
                    during_initialization: false,
                }
            } else {
                program.execute_reference(&[], fuel)?
            };
            {
                let vm = prover.vm.as_ref().unwrap();
                let state = vm
                    .interpreter(&lowered.exe)?
                    .execute(Vec::<Vec<F>>::new(), None)?;
                // SAFETY: the fixed, aligned store cell occupies four bytes in address space 2.
                assert_eq!(
                    unsafe { state.memory.read::<u8, 4>(2, SIGNATURE_PRESENT) },
                    [0; 4]
                );
            }
            let vm = prover.vm.take().unwrap();
            let cached = vm.commit_program_on_device(&lowered.exe.program);
            let expected_commit = compute_exe_commit_from_mem_config(
                &cached.commitment,
                &lowered.exe,
                &vm.config().rv32i.system.memory_config,
            );
            let mut instance = VmInstance::new(vm, Arc::new(lowered.exe), cached)?;
            let proof = instance.prove(Vec::<Vec<F>>::new())?;
            let vm = &instance.vm;
            let verified = verify_segments(&vm.engine, &prover.vk, &proof.per_segment)?;
            assert_eq!(verified.exe_commit, expected_commit);
            proof.user_public_values.verify(
                &vm_poseidon2_hasher(),
                vm.config().rv32i.system.memory_config.memory_dimensions(),
                verified.final_memory_root,
            )?;
            let outcome = ExecutionOutcome::decode(&proof.user_public_values.public_values)?;
            assert_eq!(outcome, expected);
            prover.vm = Some(instance.vm);
            let receipt = Receipt { outcome, proof };
            if pending.is_some() {
                assert!(
                    prover.verify(&program, &[], fuel, &receipt).is_err(),
                    "a non-fresh signature latch was accepted as a fresh invocation"
                );
            } else {
                assert_eq!(prover.verify(&program, &[], fuel, &receipt)?, expected);
            }
        }
        Ok(())
    }
}
