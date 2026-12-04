use std::{sync::Arc, time::Instant};

use anyhow::{ensure, Context, Result};
use openvm_circuit::{
    arch::{
        hasher::poseidon2::vm_poseidon2_hasher, verify_segments, ContinuationVmProof,
        ContinuationVmProver, VirtualMachine, VmInstance,
    },
    system::program::trace::compute_exe_commit_from_mem_config,
};
use openvm_rv32im_circuit::{Rv32ImConfig, Rv32ImCpuBuilder};
use openvm_stark_backend::{
    keygen::types::MultiStarkVerifyingKey, p3_field::PrimeCharacteristicRing, StarkEngine,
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

impl Receipt {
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

/// A fixed, locally constructed circuit configuration and its canonical verifying key.
/// Uses OpenVM's production App parameter constructor, rather than testing parameters.
pub struct CpuProver {
    vm: Option<Vm>,
    vk: MultiStarkVerifyingKey<Config>,
    pub keygen_ms: f64,
}

impl CpuProver {
    pub fn new() -> Result<Self> {
        let start = Instant::now();
        let mut config = Rv32ImConfig::with_public_values(PUBLIC_VALUES);
        // Keep the physical register window within the RV32 executors' operand encoding.
        // The lowerer reuses dead registers and loads constants from committed main memory.
        config.rv32i.system.memory_config.addr_spaces[1].num_cells = REGISTER_BYTES;
        let engine = Engine::new(app_params_with_100_bits_security(20));
        let (vm, pk) = VirtualMachine::new_with_keygen(engine, Rv32ImCpuBuilder, config)?;
        Ok(Self {
            vm: Some(vm),
            vk: pk.get_vk(),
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
                length <= crate::program::MAX_MEMORY_PAGES * crate::program::MEMORY_PAGE_BYTES,
                "invalid lowered memory length"
            );
            memory.reserve(length);
            for offset in (0..length).step_by(4) {
                // SAFETY: the compiler limits memory to four pages, this dedicated region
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
        let start = Instant::now();
        let lowered = lower(program, inputs, fuel_limit)?;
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
        let outcome = ExecutionOutcome::decode(&proof.user_public_values.public_values)?;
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
        let vm = self
            .vm
            .as_ref()
            .context("prover is unavailable after failed initialization")?;
        let lowered = lower(program, inputs, fuel_limit)?;
        let cached_program = vm.commit_program_on_device(&lowered.exe.program);
        let expected_commit = compute_exe_commit_from_mem_config(
            &cached_program.commitment,
            &lowered.exe,
            &vm.config().rv32i.system.memory_config,
        );
        let verified = verify_segments(&vm.engine, &self.vk, &receipt.proof.per_segment)?;
        ensure!(
            verified.exe_commit == expected_commit,
            "canonical executable commitment mismatch"
        );
        ensure!(
            receipt.proof.user_public_values.public_values.len() == PUBLIC_VALUES,
            "incorrect public-value length"
        );
        receipt.proof.user_public_values.verify(
            &vm_poseidon2_hasher(),
            vm.config().rv32i.system.memory_config.memory_dimensions(),
            verified.final_memory_root,
        )?;
        let authenticated =
            ExecutionOutcome::decode(&receipt.proof.user_public_values.public_values)?;
        ensure!(
            authenticated == receipt.outcome,
            "claimed outcome differs from authenticated output"
        );
        Ok(authenticated)
    }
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
