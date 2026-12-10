//! Authenticated interruption fragments. Only the root scheduler owns saved states.
use std::{
    borrow::Borrow,
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

use anyhow::{ensure, Context, Result};
use openvm_circuit::{
    arch::{
        hasher::poseidon2::vm_poseidon2_hasher, AddressSpaceHostLayout, ContinuationVmProof,
        VmState, BOUNDARY_AIR_ID, CONNECTOR_AIR_ID, MERKLE_AIR_ID, PROGRAM_AIR_ID,
        PROGRAM_CACHED_TRACE_INDEX,
    },
    system::{
        connector::{VmConnectorPvs, DEFAULT_SUSPEND_EXIT_CODE},
        memory::merkle::{public_values::UserPublicValuesProof, MemoryMerklePvs},
        program::trace::compute_initial_memory_commit,
    },
};
use openvm_instructions::{exe::VmExe, instruction::Instruction, LocalOpcode, SystemOpcode};
use openvm_stark_backend::{
    p3_field::{PrimeCharacteristicRing, PrimeField32},
    StarkEngine,
};
use openvm_stark_sdk::config::baby_bear_poseidon2::{
    BabyBearPoseidon2Config as SC, BabyBearPoseidon2CpuEngine,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    exec::encode_calls,
    lower::{lower, F},
    FluentOutcome, FrameCall, ModuleCatalog, RwasmProgram, StatelessLimits, StatelessRequest,
};

pub const CONTINUATION_PUBLIC_VALUES: usize = 128;
/// Registers and all stacks, memories, tables, globals, fuel and pending syscall cells are
/// inside the authenticated memory root. PC and program identity are separately bound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuationBoundary {
    pub program: [u32; 8],
    pub pc: u32,
    pub memory_root: [u32; 8],
}
#[derive(Clone, Serialize, Deserialize)]
pub struct InterruptionReceipt {
    pub proof: ContinuationVmProof<SC>,
    pub event: ContinuationEvent,
    pub intermediate_public_values: Vec<UserPublicValuesProof<8, F>>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContinuationEvent {
    Interrupted(StatelessRequest),
    Complete(FluentOutcome),
}
/// Compiler-derived program and invocation. A receipt never chooses its executable or VK.
#[derive(Clone)]
pub struct ContinuationProgram {
    pub(crate) program: RwasmProgram,
    prepared: Arc<PreparedProgram>,
    origin: ContinuationBoundary,
    pauses: BTreeSet<u32>,
}
impl ContinuationProgram {
    /// Validated canonical artifact, for interpreters using the same pinned rWasm ISA.
    pub fn canonical_module_bytes(&self) -> Vec<u8> {
        self.program.canonical_module_bytes()
    }
}
type Vm = openvm_circuit::arch::VirtualMachine<
    BabyBearPoseidon2CpuEngine,
    openvm_keccak256_circuit::Keccak256Rv32CpuBuilder,
>;
type Config = openvm_keccak256_circuit::Keccak256Rv32Config;
type Preflight = openvm_circuit::arch::interpreter_preflight::PreflightInterpretedInstance<
    F,
    <Config as openvm_circuit::arch::VmExecutionConfig<F>>::Executor,
>;
struct PreparedProgram {
    exe: VmExe<F>,
    discovery: VmExe<F>,
    committed: openvm_stark_backend::prover::CommittedTraceData<openvm_cpu_backend::CpuBackend<SC>>,
    preflight: Mutex<Preflight>,
}
/// Opaque native context. No API permits modifying its memory, PC or pending request.
pub struct SuspendedFrame {
    origin: ContinuationBoundary,
    state: VmState<F>,
    event: ContinuationEvent,
    live_pages: BTreeSet<(u32, usize)>,
}
impl SuspendedFrame {
    pub fn event(&self) -> &ContinuationEvent {
        &self.event
    }
}
/// The trusted root invokes this prover; application `_resume` always raises RootCallOnly.
pub struct ContinuationProver {
    vm: Vm,
    vk: openvm_stark_backend::keygen::types::MultiStarkVerifyingKey<SC>,
    cache: Mutex<BTreeMap<[u8; 32], ContinuationProgram>>,
    limits: StatelessLimits,
    #[cfg(test)]
    segment_memory: Option<usize>,
}
impl ContinuationProver {
    pub fn new(limits: StatelessLimits) -> Result<Self> {
        limits.validate()?;
        let mut config = Config {
            system: openvm_circuit::arch::SystemConfig::default()
                .with_public_values(CONTINUATION_PUBLIC_VALUES),
            ..Default::default()
        };
        config.system.memory_config.addr_spaces[1].num_cells = crate::lower::REGISTER_BYTES;
        config.system.memory_config.sparse_initial_memory = true;
        let engine = BabyBearPoseidon2CpuEngine::new(
            openvm_stark_sdk::config::app_params_with_100_bits_security(
                limits.frame.log_trace_height(),
            ),
        );
        let (vm, pk) = Vm::new_with_keygen(
            engine,
            openvm_keccak256_circuit::Keccak256Rv32CpuBuilder,
            config,
        )?;
        Ok(Self {
            vm,
            vk: pk.get_vk(),
            cache: Mutex::new(BTreeMap::new()),
            limits,
            #[cfg(test)]
            segment_memory: None,
        })
    }
    pub fn compile(
        &self,
        catalog: &ModuleCatalog,
        request: &StatelessRequest,
    ) -> Result<ContinuationProgram> {
        // Catalog identity is included: callers may reuse a prover with different approved modules.
        let mut program = catalog.compile_continuation(request, self.limits)?;
        let mut h = Sha256::new();
        h.update(postcard::to_allocvec(request)?);
        h.update(program.code_hash);
        let key: [u8; 32] = h.finalize().into();
        if let Some(program) = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("program cache poisoned"))?
            .get(&key)
        {
            return Ok(program.clone());
        }
        ensure!(
            program.input_count == 0,
            "continuation entries use the byte input ABI"
        );
        let mut hash = Sha256::new();
        hash.update(b"rwasm-openvm/continuation/v2\0");
        hash.update(program.code_hash);
        program.code_hash = hash.finalize().into();
        let lowered = lower(&program, &[], request.fuel_limit)?;
        let pauses: BTreeSet<u32> = lowered
            .exec_yields
            .iter()
            .map(|&(i, _)| lowered.exe.program.pc_base + i as u32 * 4)
            .collect();
        let vm = &self.vm;
        let committed = vm.commit_program_on_device(&lowered.exe.program);
        let origin = ContinuationBoundary {
            program: committed.commitment.map(|f| f.as_canonical_u32()),
            pc: lowered.exe.pc_start,
            memory_root: compute_initial_memory_commit(
                &vm_poseidon2_hasher(),
                &lowered.exe,
                &vm.config().system.memory_config,
            )
            .map(|f| f.as_canonical_u32()),
        };
        let mut discovery = lowered.exe.clone();
        for &pc in &pauses {
            let i = ((pc - discovery.program.pc_base) / 4) as usize;
            discovery.program.instructions_and_debug_infos[i]
                .as_mut()
                .unwrap()
                .0 = Instruction {
                opcode: SystemOpcode::TERMINATE.global_opcode(),
                ..Default::default()
            };
        }
        let preflight = Mutex::new(vm.preflight_interpreter(&lowered.exe)?);
        let program = ContinuationProgram {
            program,
            prepared: Arc::new(PreparedProgram {
                exe: lowered.exe,
                discovery,
                committed,
                preflight,
            }),
            origin,
            pauses,
        };
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("program cache poisoned"))?;
        if cache.len() < self.limits.max_frames as usize {
            cache.insert(key, program.clone());
        }
        Ok(program)
    }
    pub fn pause_pcs(&self, program: &ContinuationProgram) -> Vec<u32> {
        program.pauses.iter().copied().collect()
    }
    pub fn config(&self) -> Config {
        self.vm.config().clone()
    }
    pub fn verifying_key(&self) -> openvm_stark_backend::keygen::types::MultiStarkVerifyingKey<SC> {
        self.vk.clone()
    }
    pub fn initial_boundary(&self, program: &ContinuationProgram) -> Result<ContinuationBoundary> {
        ensure!(
            program.program.limits.log_trace_height() <= self.limits.frame.log_trace_height(),
            "program exceeds continuation prover profile"
        );
        // This opaque program and its origin were derived together from approved
        // code and invocation in compile(). Neither is mutable or receipt-selected.
        Ok(program.origin.clone())
    }

    pub fn start(
        &mut self,
        program: &ContinuationProgram,
    ) -> Result<(SuspendedFrame, InterruptionReceipt)> {
        let vm = &self.vm;
        let state = vm.create_initial_state(&program.prepared.exe, Vec::<Vec<F>>::new());
        let pages = program
            .prepared
            .exe
            .init_memory
            .keys()
            .map(|&(space, byte)| (space, byte as usize / SNAPSHOT_PAGE_BYTES))
            .collect();
        self.advance(program, state, false, pages)
    }
    /// Only the root scheduler receives this opaque context. The response is a private
    /// witness read by constrained hint-store instructions; saved memory and PC are untouched.
    pub fn resume(
        &mut self,
        program: &ContinuationProgram,
        frame: SuspendedFrame,
        response: &FrameCall,
    ) -> Result<(SuspendedFrame, InterruptionReceipt)> {
        ensure!(
            frame.origin == self.initial_boundary(program)?,
            "frame belongs to a different program/invocation"
        );
        let ContinuationEvent::Interrupted(pending) = &frame.event else {
            anyhow::bail!("frame is complete")
        };
        ensure!(
            pending == &response.request,
            "response does not match pending request"
        );
        response.validate()?;
        let bytes = encode_calls(std::slice::from_ref(response))?;
        let mut state = frame.state;
        ensure!(
            state.streams.hint_stream.is_empty(),
            "unconsumed continuation witness"
        );
        state.streams.hint_stream.extend(
            (bytes.len() as u32)
                .to_le_bytes()
                .into_iter()
                .chain(bytes)
                .map(F::from_u8),
        );
        self.advance(program, state, true, frame.live_pages)
    }
    fn advance(
        &mut self,
        program: &ContinuationProgram,
        state: VmState<F>,
        resumed: bool,
        mut live_pages: BTreeSet<(u32, usize)>,
    ) -> Result<(SuspendedFrame, InterruptionReceipt)> {
        let origin = self.initial_boundary(program)?;
        let vm = &mut self.vm;
        // Metering uses a discovery copy with a halt at each boundary. The proved program
        // contains a no-op at those PCs; every proof stops BEFORE it. This cannot authorize
        // a different executable: load_program below always loads the compiler-derived one.
        let discovery = &program.prepared.discovery;
        let mut witness = snapshot(&state, &live_pages, &vm.config().system.memory_config);
        if resumed {
            witness = vm
                .interpreter(&program.prepared.exe)?
                .execute_from_state(witness, Some(1))?;
        }
        let metered = vm.build_metered_ctx(discovery);
        #[cfg(test)]
        let metered = match self.segment_memory {
            Some(bytes) => metered.with_max_memory(bytes),
            None => metered,
        };
        let (mut segments, end) = vm
            .metered_interpreter(discovery)?
            .execute_metered_from_state(witness, metered)?;
        let interrupted = program.pauses.contains(&end.pc());
        if interrupted {
            segments.last_mut().context("empty execution")?.num_insns -= 1;
        }
        if resumed {
            segments.first_mut().context("empty execution")?.num_insns += 1;
        }
        vm.load_program(program.prepared.committed.clone());
        let mut interpreter = program
            .prepared
            .preflight
            .lock()
            .map_err(|_| anyhow::anyhow!("preflight cache poisoned"))?;
        let mut state = state;
        let mut proofs = vec![];
        let mut openings = vec![];
        for segment in segments {
            if segment.num_insns == 0 {
                continue;
            }
            vm.transport_init_memory_to_device(&state.memory);
            // The discovery no-op/terminate substitution can add one ALU row; allow
            // a small allocation margin. It does not alter any proved trace constraint.
            let heights: Vec<_> = segment
                .trace_heights
                .iter()
                .map(|h| h.saturating_add(8))
                .collect();
            let executed =
                vm.execute_preflight(&mut interpreter, state, Some(segment.num_insns), &heights)?;
            state = executed.to_state;
            for &((space, ptr), _) in &executed.system_records.touched_memory {
                let size = vm.config().system.memory_config.addr_spaces[space as usize]
                    .layout
                    .size();
                let first = ptr as usize * size / SNAPSHOT_PAGE_BYTES;
                let last = (ptr as usize + openvm_circuit::arch::DEFAULT_BLOCK_SIZE - 1) * size
                    / SNAPSHOT_PAGE_BYTES;
                for page in first..=last {
                    live_pages.insert((space, page));
                }
            }
            let ctx = vm.generate_proving_ctx(executed.system_records, executed.record_arenas)?;
            proofs.push(vm.engine.prove(vm.pk(), ctx)?);
            openings.push(UserPublicValuesProof::compute(
                vm.config().system.memory_config.memory_dimensions(),
                CONTINUATION_PUBLIC_VALUES,
                &vm_poseidon2_hasher(),
                &state.memory.memory,
                vm.memory_top_tree().context("missing memory tree")?,
            ));
        }
        ensure!(
            state.pc() == end.pc(),
            "discovery and proved execution diverged"
        );
        ensure!(
            state.streams.hint_stream.is_empty(),
            "unused response witness"
        );
        let user_public_values = openings.pop().context("empty fragment proof")?;
        let values = &user_public_values.public_values;
        let event = if interrupted {
            ContinuationEvent::Interrupted(read_request(&state, &program.program)?)
        } else {
            let f = program.program.layout.fluent.as_ref().unwrap();
            let len = word(&state, f.control.base);
            ensure!(
                len <= program.program.fluent.as_ref().unwrap().max_output_bytes,
                "output capacity exceeded"
            );
            ContinuationEvent::Complete(crate::proof::decode_fluent(
                &values[..64],
                read_bytes(&state, f.output.base, len),
            )?)
        };
        let receipt = InterruptionReceipt {
            proof: ContinuationVmProof {
                per_segment: proofs,
                user_public_values,
            },
            event: event.clone(),
            intermediate_public_values: openings,
        };
        Ok((
            SuspendedFrame {
                origin,
                state,
                event,
                live_pages,
            },
            receipt,
        ))
    }
    /// Verifies genuine OpenVM STARK fragments and exact PC/memory continuity. Does not
    /// run rWasm or the native application. The root supplies the previous response.
    pub fn verify(
        &self,
        program: &ContinuationProgram,
        receipt: &InterruptionReceipt,
        previous: Option<(&ContinuationBoundary, u32, &FrameCall)>,
    ) -> Result<(ContinuationBoundary, u32)> {
        ensure!(
            receipt.intermediate_public_values.len() + 1 == receipt.proof.per_segment.len(),
            "missing segment journals"
        );
        let expected = self.initial_boundary(program)?;
        let (start, finish, terminated) = self.verify_proof(&receipt.proof)?;
        for (segment, opening) in receipt
            .proof
            .per_segment
            .iter()
            .zip(&receipt.intermediate_public_values)
        {
            let memory: &MemoryMerklePvs<F, 8> =
                segment.public_values[MERKLE_AIR_ID].as_slice().borrow();
            ensure!(
                opening.public_values.len() == CONTINUATION_PUBLIC_VALUES,
                "wrong intermediate journal profile"
            );
            opening.verify(
                &vm_poseidon2_hasher(),
                self.vm.config().system.memory_config.memory_dimensions(),
                memory.final_root,
            )?;
        }
        let expected_start = previous.map_or(&expected, |(b, _, _)| b);
        ensure!(&start == expected_start, "continuation context mismatch");
        let values = &receipt.proof.user_public_values.public_values;
        let bytes: Vec<u8> = values
            .iter()
            .map(|f| u8::try_from(f.as_canonical_u32()))
            .collect::<std::result::Result<_, _>>()?;
        let sequence = u32::from_le_bytes(bytes[80..84].try_into().unwrap());
        ensure!(
            bytes[116..].iter().all(|&b| b == 0),
            "invalid continuation padding"
        );
        let prior_sequence = previous.map_or(0, |(_, s, _)| s);
        let expected_response = if let Some((_, _, response)) = previous {
            response.validate()?;
            crate::syscall::keccak256(&encode_calls(std::slice::from_ref(response))?)
        } else {
            [0; 32]
        };
        ensure!(
            bytes[84..116] == expected_response,
            "continuation response mismatch"
        );
        match &receipt.event {
            ContinuationEvent::Interrupted(request) => {
                ensure!(
                    !terminated && program.pauses.contains(&finish.pc),
                    "illegal interruption PC or terminal status"
                );
                ensure!(
                    sequence == prior_sequence.checked_add(1).context("sequence overflow")?,
                    "skipped/replayed interruption"
                );
                ensure!(
                    bytes[0..32] == request.code_hash
                        && bytes[32..64] == crate::syscall::keccak256(&request.input)
                        && bytes[64..68] == (request.input.len() as u32).to_le_bytes()
                        && bytes[68..72] == request.state.to_le_bytes()
                        && bytes[72..80] == request.fuel_limit.to_le_bytes(),
                    "interruption request mismatch"
                );
            }
            ContinuationEvent::Complete(outcome) => {
                ensure!(
                    terminated && sequence == prior_sequence,
                    "incomplete or skipped continuation"
                );
                ensure!(
                    crate::proof::decode_fluent(&values[..64], outcome.output.clone())? == *outcome,
                    "continuation outcome mismatch"
                );
            }
        }
        Ok((finish, sequence))
    }
    fn verify_proof(
        &self,
        proof: &ContinuationVmProof<SC>,
    ) -> Result<(ContinuationBoundary, ContinuationBoundary, bool)> {
        ensure!(!proof.per_segment.is_empty(), "empty continuation proof");
        ensure!(
            proof.user_public_values.public_values.len() == CONTINUATION_PUBLIC_VALUES,
            "wrong continuation profile"
        );
        let vm = &self.vm;
        let engine: BabyBearPoseidon2CpuEngine =
            BabyBearPoseidon2CpuEngine::new(self.vk.inner.params.clone());
        let mut first = None;
        let mut last: Option<ContinuationBoundary> = None;
        let mut terminated = false;
        for (index, segment) in proof.per_segment.iter().enumerate() {
            engine.verify(&self.vk, segment)?;
            for id in [
                PROGRAM_AIR_ID,
                CONNECTOR_AIR_ID,
                MERKLE_AIR_ID,
                BOUNDARY_AIR_ID,
            ] {
                ensure!(
                    segment.trace_vdata.get(id).is_some_and(Option::is_some),
                    "missing system AIR"
                );
            }
            let program = segment.trace_vdata[PROGRAM_AIR_ID]
                .as_ref()
                .unwrap()
                .cached_commitments[PROGRAM_CACHED_TRACE_INDEX]
                .map(|f| f.as_canonical_u32());
            let connector: &VmConnectorPvs<F> =
                segment.public_values[CONNECTOR_AIR_ID].as_slice().borrow();
            let memory: &MemoryMerklePvs<F, 8> =
                segment.public_values[MERKLE_AIR_ID].as_slice().borrow();
            let start = ContinuationBoundary {
                program,
                pc: connector.initial_pc.as_canonical_u32(),
                memory_root: memory.initial_root.map(|f| f.as_canonical_u32()),
            };
            if let Some(last) = &last {
                ensure!(last == &start, "fragment context mismatch");
            } else {
                first = Some(start);
            }
            let flag = connector.is_terminate.as_canonical_u32();
            ensure!(flag <= 1, "invalid terminate flag");
            terminated = flag == 1;
            ensure!(
                !terminated || index + 1 == proof.per_segment.len(),
                "early termination"
            );
            ensure!(
                connector.exit_code.as_canonical_u32()
                    == if terminated {
                        0
                    } else {
                        DEFAULT_SUSPEND_EXIT_CODE
                    },
                "unsuccessful native execution"
            );
            for (id, pvs) in segment.public_values.iter().enumerate() {
                ensure!(
                    matches!(id, CONNECTOR_AIR_ID | MERKLE_AIR_ID) || pvs.is_empty(),
                    "unexpected system public values"
                );
            }
            last = Some(ContinuationBoundary {
                program,
                pc: connector.final_pc.as_canonical_u32(),
                memory_root: memory.final_root.map(|f| f.as_canonical_u32()),
            });
        }
        let finish = last.unwrap();
        proof.user_public_values.verify(
            &vm_poseidon2_hasher(),
            vm.config().system.memory_config.memory_dimensions(),
            finish.memory_root.map(F::from_u32),
        )?;
        Ok((first.unwrap(), finish, terminated))
    }
}
fn word(state: &VmState<F>, address: u32) -> u32 {
    u32::from_le_bytes(read_bytes(state, address, 4).try_into().unwrap())
}
fn read_bytes(state: &VmState<F>, address: u32, len: u32) -> Vec<u8> {
    (0..len)
        .map(|i| unsafe { state.memory.read::<u8, 1>(2, address + i) }[0])
        .collect()
}
fn read_request(state: &VmState<F>, program: &RwasmProgram) -> Result<StatelessRequest> {
    let c = program.layout.exec.as_ref().unwrap().control.base;
    let len = word(state, c + 16);
    ensure!(
        len as usize <= crate::syscall::MAX_IO_BYTES,
        "input capacity exceeded"
    );
    let base = crate::lower::memory::GUEST_MEMORY_BASE;
    Ok(StatelessRequest {
        code_hash: read_bytes(state, base + word(state, c + 8), 32)
            .try_into()
            .unwrap(),
        input: read_bytes(state, base + word(state, c + 12), len),
        state: word(state, c + 24),
        fuel_limit: u64::from(word(state, c + 32)) | (u64::from(word(state, c + 36)) << 32),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unaligned_request_and_saved_memory_match_the_canonical_interpreter() -> Result<()> {
        let wasm = wat::parse_str(
            r#"(module
          (import "fluentbase_v1preview" "_exec" (func $exec (param i32 i32 i32 i32 i32) (result i32)))
          (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
          (memory 1) (global $g (mut i32) (i32.const 0))
          (data (i32.const 65) "abc")
          (func (export "main") (local $v i32)
            i32.const 42 local.set $v i32.const 99 global.set $g
            i32.const 1 memory.grow drop
            i32.const 70000 local.get $v i32.store
            i32.const 1 i32.const 65 i32.const 3 i32.const 0 i32.const 7 call $exec drop
            i32.const 70004 global.get $g i32.store
            i32.const 70008 local.get $v i32.store
            i32.const 70000 i32.const 12 call $write))"#,
        )?;
        let mut catalog = ModuleCatalog::default();
        let hash = catalog.insert(&wasm, &[(0, "main")])?;
        let request = StatelessRequest {
            code_hash: hash,
            input: vec![],
            state: 0,
            fuel_limit: 100000,
        };
        let mut prover = ContinuationProver::new(Default::default())?;
        let program = prover.compile(&catalog, &request)?;
        let (state, prefix) = prover.start(&program)?;
        let (boundary, sequence) = prover.verify(&program, &prefix, None)?;
        let pending = match prefix.event.clone() {
            ContinuationEvent::Interrupted(r) => r,
            _ => panic!("expected interruption"),
        };
        assert_eq!(pending.input, b"abc");
        assert_eq!(pending.state, 7);
        let response = FrameCall {
            outcome: FluentOutcome {
                execution: crate::ExecutionOutcome {
                    result: 0,
                    trap: None,
                    fuel_consumed: 17,
                    fuel_remaining: pending.fuel_limit - 17,
                    during_initialization: false,
                },
                exit_code: 0,
                output: vec![8, 9],
            },
            request: pending,
        };
        let (_, suffix) = prover.resume(&program, state, &response)?;
        prover.verify(&program, &suffix, Some((&boundary, sequence, &response)))?;
        let mut canonical = program.program.clone();
        canonical.exec = Some(vec![response.clone()]);
        let expected = canonical.execute_fluent_reference(&[], request.fuel_limit)?;
        assert_eq!(suffix.event, ContinuationEvent::Complete(expected));
        for case in 0..6 {
            let mut changed = prefix.clone();
            match case {
                0 => {
                    if let ContinuationEvent::Interrupted(r) = &mut changed.event {
                        r.input[0] ^= 1;
                    }
                }
                1 => changed.proof.user_public_values.public_values[80] += F::ONE,
                2 => changed.proof.user_public_values.proof[0][0] += F::ONE,
                3 => changed.proof.per_segment[0].public_values[CONNECTOR_AIR_ID][0] += F::ONE,
                4 => {
                    changed.proof.per_segment.clear();
                }
                _ => changed.proof.user_public_values.public_values[116] = F::ONE,
            }
            assert!(
                prover.verify(&program, &changed, None).is_err(),
                "tamper {case}"
            );
        }
        assert!(prover.verify(&program, &suffix, None).is_err());
        let mut wrong_boundary = boundary.clone();
        wrong_boundary.memory_root[0] ^= 1;
        assert!(prover
            .verify(
                &program,
                &suffix,
                Some((&wrong_boundary, sequence, &response))
            )
            .is_err());
        let mut wrong = response.clone();
        wrong.outcome.output[0] ^= 1;
        assert!(prover
            .verify(&program, &suffix, Some((&boundary, sequence, &wrong)))
            .is_err());
        assert!(prover
            .verify(
                &program,
                &suffix,
                Some((&boundary, sequence + 1, &response))
            )
            .is_err());
        Ok(())
    }
    #[test]
    fn application_resume_rejects_before_reading_invalid_pointers() -> Result<()> {
        let wasm = wat::parse_str(
            r#"(module
          (import "fluentbase_v1preview" "_resume" (func $resume (param i32 i32 i32 i32 i32) (result i32)))
          (memory 1) (func (export "main")
            i32.const 1 i32.const -1 i32.const -1 i32.const -1 i32.const -1 call $resume drop))"#,
        )?;
        let mut catalog = ModuleCatalog::default();
        let hash = catalog.insert(&wasm, &[(0, "main")])?;
        let request = StatelessRequest {
            code_hash: hash,
            input: vec![],
            state: 0,
            fuel_limit: 10000,
        };
        let mut prover = ContinuationProver::new(Default::default())?;
        let program = prover.compile(&catalog, &request)?;
        let (_, receipt) = prover.start(&program)?;
        prover.verify(&program, &receipt, None)?;
        let expected = program
            .program
            .execute_fluent_reference(&[], request.fuel_limit)?;
        assert_eq!(receipt.event, ContinuationEvent::Complete(expected.clone()));
        assert_eq!(
            expected.exit_code,
            fluentbase_types::ExitCode::RootCallOnly as i32
        );
        Ok(())
    }
}

// Only initialized or trace-touched pages can differ from zero. Track these from the
// canonical initial image and every real preflight trace, never from discovery execution.
// This snapshot preserves the full VM memory image without copying virgin address space.
const SNAPSHOT_PAGE_BYTES: usize = 4096;
fn snapshot(
    state: &VmState<F>,
    pages: &BTreeSet<(u32, usize)>,
    config: &openvm_circuit::arch::MemoryConfig,
) -> VmState<F> {
    use openvm_circuit::system::memory::online::{AddressMap, GuestMemory, LinearMemory};
    let mut memory = GuestMemory::new(AddressMap::from_mem_config(config));
    for &(space, page) in pages {
        let source = state.memory.memory.get_memory()[space as usize].as_slice();
        let target = memory.memory.get_memory_mut()[space as usize].as_mut_slice();
        let start = page * SNAPSHOT_PAGE_BYTES;
        let end = (start + SNAPSHOT_PAGE_BYTES).min(source.len());
        target[start..end].copy_from_slice(&source[start..end]);
    }
    let mut copy = VmState::new_with_defaults(state.pc(), memory, state.streams.clone(), 0);
    copy.rng = state.rng.clone();
    copy
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;
    use openvm_circuit::system::memory::online::{AddressMap, GuestMemory, LinearMemory};
    #[test]
    fn sparse_initial_merkle_roots_match_dense_memory() {
        use openvm_circuit::system::memory::merkle::MerkleTree;
        let mut config = openvm_circuit::arch::SystemConfig::default()
            .with_public_values(128)
            .memory_config;
        for space in config.addr_spaces.iter_mut().skip(1) {
            space.num_cells = 32768;
        }
        let mut memory: AddressMap = AddressMap::from_mem_config(&config);
        let hasher = vm_poseidon2_hasher();
        let dims = config.memory_dimensions();
        for round in 0..12 {
            if round > 0 {
                for (space, at) in [(1, 4), (2, 4097), (2, 31000), (3, 16000), (4, 12000)] {
                    memory.get_memory_mut()[space].as_mut_slice()[at] = round;
                }
                if round % 3 == 0 {
                    memory.get_memory_mut()[2].as_mut_slice()[4097] = 0;
                }
            }
            memory.sparse_initial_memory = false;
            let dense = MerkleTree::<F, 8>::from_memory(&memory, &dims, &hasher).root();
            memory.sparse_initial_memory = true;
            let sparse = MerkleTree::<F, 8>::from_memory(&memory, &dims, &hasher).root();
            assert_eq!(dense, sparse, "memory root changed at round {round}");
        }
    }
    #[test]
    fn automatic_segments_keep_all_journal_openings_and_contexts() -> Result<()> {
        let wasm = wat::parse_str(
            r#"(module
            (import "fluentbase_v1preview" "_exec" (func $exec (param i32 i32 i32 i32 i32) (result i32)))
            (memory 1)
            (func $work (local $n i32)
                i32.const 60 local.set $n
                (loop $again local.get $n i32.const 1 i32.sub local.tee $n br_if $again))
            (func (export "main") call $work
                i32.const 0 i32.const 32 i32.const 0 i32.const 0 i32.const 0 call $exec drop call $work))"#,
        )?;
        let mut catalog = ModuleCatalog::default();
        let code_hash = catalog.insert(&wasm, &[(0, "main")])?;
        let request = StatelessRequest {
            code_hash,
            input: vec![],
            state: 0,
            fuel_limit: 100000,
        };
        let mut prover = ContinuationProver::new(Default::default())?;
        prover.segment_memory = Some(1); // Force the normal metered 1000-instruction cuts.
        let program = prover.compile(&catalog, &request)?;
        let cached = prover.compile(&catalog, &request)?;
        assert!(Arc::ptr_eq(&program.prepared, &cached.prepared));
        let (state, prefix) = prover.start(&program)?;
        assert!(prefix.proof.per_segment.len() > 1);
        let (boundary, count) = prover.verify(&program, &prefix, None)?;
        let ContinuationEvent::Interrupted(pending) = prefix.event else {
            panic!("missing interruption")
        };
        let response = FrameCall {
            outcome: FluentOutcome {
                execution: crate::ExecutionOutcome {
                    result: 0,
                    trap: None,
                    fuel_consumed: 0,
                    fuel_remaining: pending.fuel_limit,
                    during_initialization: false,
                },
                exit_code: 0,
                output: vec![],
            },
            request: pending,
        };
        let (_, suffix) = prover.resume(&program, state, &response)?;
        assert!(suffix.proof.per_segment.len() > 1);
        prover.verify(&program, &suffix, Some((&boundary, count, &response)))?;
        let mut changed = suffix.clone();
        changed.intermediate_public_values[0].public_values[0] += F::ONE;
        assert!(prover
            .verify(&program, &changed, Some((&boundary, count, &response)))
            .is_err());
        changed.intermediate_public_values.clear();
        assert!(prover
            .verify(&program, &changed, Some((&boundary, count, &response)))
            .is_err());
        let mut malformed = suffix.clone();
        malformed.proof.per_segment[0].public_values.clear();
        assert!(prover
            .verify(&program, &malformed, Some((&boundary, count, &response)))
            .is_err());
        Ok(())
    }
    #[test]
    fn sparse_snapshot_preserves_live_and_zero_pages_across_address_spaces() {
        let mut config = openvm_circuit::arch::SystemConfig::default()
            .with_public_values(128)
            .memory_config;
        for space in config.addr_spaces.iter_mut().skip(1) {
            space.num_cells = 8192;
        }
        let mut state = VmState::<F>::new_with_defaults(
            16,
            GuestMemory::new(AddressMap::from_mem_config(&config)),
            Vec::<Vec<F>>::new(),
            7,
        );
        let mut pages = BTreeSet::new();
        for (space, at, byte) in [(1, 4, 17), (2, 4097, 99), (3, 7000, 42), (4, 7000, 13)] {
            state.memory.memory.get_memory_mut()[space].as_mut_slice()[at] = byte;
            pages.insert((space as u32, at / SNAPSHOT_PAGE_BYTES));
        }
        let copy = snapshot(&state, &pages, &config);
        assert_eq!(copy.pc(), state.pc());
        for (a, b) in copy
            .memory
            .memory
            .get_memory()
            .iter()
            .zip(state.memory.memory.get_memory())
        {
            assert_eq!(a.as_slice(), b.as_slice());
        }
    }
}
