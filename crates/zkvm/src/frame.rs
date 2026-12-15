//! Conditional native frames for an external, proved scheduler. A frame receipt by itself
//! authenticates computation against supplied responses, not their shared-state semantics.
use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use openvm_circuit::arch::VmState;
use openvm_instructions::{exe::VmExe, instruction::Instruction, LocalOpcode, SystemOpcode};
use openvm_rv32im_circuit::Rv32ImConfig;
use openvm_stark_backend::{
    keygen::types::MultiStarkVerifyingKey,
    p3_field::{PrimeCharacteristicRing, PrimeField32},
};
use openvm_stark_sdk::config::baby_bear_poseidon2::BabyBearPoseidon2Config;

use crate::{
    exec::encode_calls,
    layout::ExecLayout,
    lower::{lower, F},
    FluentOutcome, FluentProver, FluentReceipt, FrameCall, ModuleCatalog, ProofMetrics,
    RwasmProgram, StatelessLimits, StatelessRequest,
};

/// Only a composition verifier can authenticate the external responses in this program.
pub struct ConditionalFrame {
    program: RwasmProgram,
    request: StatelessRequest,
}

#[derive(Debug, Clone)]
pub enum NativeFrameEvent {
    Call(StatelessRequest),
    Complete(FluentOutcome),
}

/// Host-only witness state. Its execution-only yield program is never accepted as a proof.
/// Resumption preserves registers, stack, guest memory and fuel; no interpreter prefix replay.
pub struct NativeFrame {
    exe: VmExe<F>,
    state: Option<VmState<F>>,
    layout: ExecLayout,
    returns: BTreeMap<u32, u32>,
    output_base: u32,
    output_control: u32,
    output_capacity: u32,
    transcript_bytes: u32,
    fuel_limit: u64,
    reentry_pc: u32,
    memory_layout: crate::layout::MemoryLayout,
    limits: crate::ResourceLimits,
    system_runtime: bool,
    calls: Vec<FrameCall>,
}
impl NativeFrame {
    pub fn calls(&self) -> &[FrameCall] {
        &self.calls
    }
    /// Invocation fuel, including external charges. Contract traps use the authenticated
    /// outcome's failure normalization; self-metered systems report explicit charges only.
    pub fn fuel_consumed(&self) -> Result<u64> {
        if !self.system_runtime {
            if let NativeFrameEvent::Complete(outcome) = self.event()? {
                return Ok(outcome.execution.fuel_consumed);
            }
        }
        let state = self.state()?;
        let lo = u32::from_le_bytes(read::<4>(state, 1, crate::lower::general::FUEL_LO));
        let hi = u32::from_le_bytes(read::<4>(state, 1, crate::lower::general::FUEL_HI));
        self.fuel_limit
            .checked_sub(u64::from(lo) | (u64::from(hi) << 32))
            .context("native frame fuel counter increased")
    }
    /// The original contract-memory request, for an STF using the existing REVM ABI.
    pub fn pending_parameters(&self) -> Result<fluentbase_types::SyscallInvocationParams> {
        let NativeFrameEvent::Call(request) = self.event()? else {
            anyhow::bail!("frame is not interrupted");
        };
        let state = self.state()?;
        let word = |address| u32::from_le_bytes(read::<4>(state, 2, address));
        let c = self.layout.control.base;
        let start = word(c + 12) as usize;
        Ok(fluentbase_types::SyscallInvocationParams {
            code_hash: request.code_hash.into(),
            input: start..start + request.input.len(),
            fuel_limit: request.fuel_limit,
            state: request.state,
            fuel16_ptr: word(c + 20),
        })
    }
    /// Reads a suspended guest's memory with bounds checked before allocation.
    pub fn memory_read(&self, offset: usize, length: usize) -> Result<Vec<u8>> {
        let state = self.state()?;
        let bytes =
            u32::from_le_bytes(read::<4>(state, 2, crate::lower::memory::MEMORY_BYTES)) as usize;
        ensure!(
            offset <= bytes && length <= bytes - offset,
            "native guest memory out of bounds"
        );
        Ok(read_bytes(
            state,
            crate::lower::memory::GUEST_MEMORY_BASE + offset as u32,
            length as u32,
        ))
    }
    fn state(&self) -> Result<&VmState<F>> {
        self.state.as_ref().context("native frame unavailable")
    }
    pub fn event(&self) -> Result<NativeFrameEvent> {
        let state = self.state()?;
        let word = |address| u32::from_le_bytes(read::<4>(state, 2, address));
        if self.returns.contains_key(&state.pc()) {
            let c = self.layout.control.base;
            let bytes = word(crate::lower::memory::MEMORY_BYTES);
            let hash_ptr = word(c + 8);
            let input_ptr = word(c + 12);
            let len = word(c + 16);
            ensure!(
                hash_ptr <= bytes
                    && 32 <= bytes - hash_ptr
                    && input_ptr <= bytes
                    && len <= bytes - input_ptr,
                "invalid native exec request bounds"
            );
            ensure!(
                len as usize <= crate::syscall::MAX_IO_BYTES,
                "exec input exceeds service capacity"
            );
            let base = crate::lower::memory::GUEST_MEMORY_BASE;
            let code_hash = read::<32>(state, 2, base + hash_ptr);
            let input = read_bytes(state, base + input_ptr, len);
            let fuel_limit = u64::from(word(c + 32)) | (u64::from(word(c + 36)) << 32);
            return Ok(NativeFrameEvent::Call(StatelessRequest {
                code_hash,
                input,
                state: word(c + 24),
                fuel_limit,
            }));
        }
        let values = read::<64>(state, 3, 0).map(F::from_u8);
        let len = word(self.output_control);
        ensure!(len <= self.output_capacity, "invalid native output length");
        let output = read_bytes(state, self.output_base, len);
        Ok(NativeFrameEvent::Complete(crate::proof::decode_fluent(
            &values, output,
        )?))
    }
}

/// A compiler-derived, relocatable native frame. Only a unified composition which
/// authenticates all external responses may accept this conditional execution.
pub struct UnifiedFrameProgram {
    pub executable: VmExe<F>,
    pub yields: Vec<(usize, usize)>,
    pub memory_base: u32,
    pub memory_bytes: u32,
    pub journal_address: u32,
    pub output_address: u32,
    pub bridge: NativeBridgeLayout,
}
/// Compiler-derived addresses for a constrained root/native dispatch linker.
#[derive(Clone, Debug)]
pub struct NativeBridgeLayout {
    pub reentry_pc: u32,
    pub guest_memory: u32,
    pub memory_size: u32,
    pub input_address: u32,
    pub input_capacity: u32,
    pub return_address: u32,
    pub return_capacity: u32,
    pub output_control: u32,
    pub exec_control: u32,
    pub state_address: u32,
    pub input_length: u32,
    pub return_length: u32,
    pub fuel_address: u32,
    pub unlimited_address: u32,
    pub register_reset: Vec<(u32, u32)>,
}

pub struct FrameProver {
    unified_profile: bool,
    inner: FluentProver,
    limits: StatelessLimits,
    config: Rv32ImConfig,
}
impl FrameProver {
    pub fn new(limits: StatelessLimits) -> Result<Self> {
        limits.validate()?;
        let inner = FluentProver::with_limits(limits.frame)?;
        let config = inner
            .inner
            .vm
            .as_ref()
            .context("prover unavailable")?
            .config()
            .clone();
        Ok(Self {
            unified_profile: false,
            inner,
            limits,
            config,
        })
    }
    /// Native discovery for unified execution, admitting `_resume` only as RootCallOnly.
    pub fn new_unified(limits: StatelessLimits) -> Result<Self> {
        let mut prover = Self::new(limits)?;
        prover.unified_profile = true;
        Ok(prover)
    }
    pub fn compile(
        &self,
        catalog: &ModuleCatalog,
        request: &StatelessRequest,
        calls: Vec<FrameCall>,
    ) -> Result<ConditionalFrame> {
        let program = if self.unified_profile {
            catalog.compile_unified(request, self.limits, calls)?
        } else {
            catalog.compile(request, self.limits, calls)?
        };
        ensure!(
            program.input_count == 0,
            "STF entries take their input through the SDK byte buffer"
        );
        Ok(ConditionalFrame {
            program,
            request: request.clone(),
        })
    }
    /// Lower an isolated frame into a shared native memory/program image. No execution or
    /// operand evaluation is performed by this compiler; the verifier rebuilds this image.
    pub fn unified_program(
        &self,
        catalog: &ModuleCatalog,
        request: &StatelessRequest,
        calls: Vec<FrameCall>,
        memory_base: u32,
        code_base: u32,
    ) -> Result<UnifiedFrameProgram> {
        let frame = ConditionalFrame {
            program: catalog.compile_unified(request, self.limits, calls)?,
            request: request.clone(),
        };
        let input_capacity = request.input.len();
        let return_capacity = frame
            .program
            .exec
            .as_ref()
            .unwrap()
            .iter()
            .map(|call| call.outcome.output.len())
            .max()
            .unwrap_or(0);
        self.place_frame(
            &frame,
            input_capacity,
            return_capacity,
            memory_base,
            code_base,
        )
    }
    /// Places a compiler-derived conditional frame alongside a native root program. Capacities
    /// must come from the verifier-selected service policy or its authenticated transcript.
    /// Admitted frames use the Keccak extension; the enclosing VM must enable that circuit.
    pub fn place_frame(
        &self,
        frame: &ConditionalFrame,
        input_capacity: usize,
        return_capacity: usize,
        memory_base: u32,
        code_base: u32,
    ) -> Result<UnifiedFrameProgram> {
        self.inner.inner.supports(&frame.program)?;
        let mut program = frame.program.clone();
        let request = &frame.request;
        ensure!(
            input_capacity <= crate::syscall::MAX_IO_BYTES
                && return_capacity <= crate::syscall::MAX_IO_BYTES,
            "placed I/O capacity exceeded"
        );
        ensure!(
            request.input.len() <= input_capacity,
            "placed input capacity too small"
        );
        let mut physical = program.limits;
        if let Some(memory) = program.memory.as_ref() {
            if !program.module.code_section[program.module.source_pc as usize..]
                .iter()
                .any(|op| matches!(op, rwasm::Opcode::MemoryGrow))
            {
                physical.max_memory_pages = (memory.len() / 65536) as u32;
            }
        } else if let Some(pages) = initializer_memory_pages(
            &program.module.code_section,
            program.module.source_pc as usize,
            physical.max_memory_pages,
        ) {
            physical.max_memory_pages = pages;
        }
        let tape = encode_calls(
            program
                .exec
                .as_ref()
                .context("missing conditional call tape")?,
        )?;
        let context = program.fluent.as_ref().unwrap();
        let mut layout = crate::layout::MemoryLayout::new(&program.module, physical)?;
        layout.add_unified_io(
            input_capacity,
            return_capacity,
            context.max_output_bytes as usize,
            tape.len(),
        )?;
        ensure!(
            memory_base.is_multiple_of(4) && code_base.is_multiple_of(4),
            "unaligned unified placement"
        );
        ensure!(
            memory_base
                .checked_add(layout.end)
                .is_some_and(|end| end <= crate::layout::ADDRESS_SPACE_BYTES),
            "unified frame exceeds native memory capacity"
        );
        let memory_bytes = layout.end;
        let f = layout.fluent.as_ref().unwrap();
        let output_address = memory_base + f.output.base;
        let mut bridge = NativeBridgeLayout {
            reentry_pc: 0,
            guest_memory: memory_base + crate::lower::memory::GUEST_MEMORY_BASE,
            memory_size: memory_base + crate::lower::memory::MEMORY_BYTES,
            input_address: memory_base + f.input.base,
            input_capacity: f.input.bytes,
            return_address: memory_base + f.return_data.base,
            return_capacity: f.return_data.bytes,
            output_control: memory_base + f.control.base,
            exec_control: memory_base + layout.exec.as_ref().unwrap().control.base,
            state_address: memory_base + crate::lower::FLUENT_STATE,
            input_length: memory_base + crate::lower::FLUENT_INPUT_BYTES,
            return_length: memory_base + crate::lower::FLUENT_RETURN_BYTES,
            fuel_address: memory_base + crate::lower::FUEL_LIMIT_LO,
            unlimited_address: memory_base + crate::lower::FUEL_UNLIMITED,
            register_reset: vec![
                (4, layout.stack.base),
                (8, layout.calls.base),
                (12, request.fuel_limit as u32),
                (16, (request.fuel_limit >> 32) as u32),
                (20, program.limits.max_execution_steps),
                (24, layout.stack.base),
                (
                    28,
                    layout.stack.base + crate::layout::STACK_SLOTS as u32 * 4,
                ),
                (124, memory_base),
            ],
        };
        program.layout = layout;
        let mut lowered = crate::lower::general::lower_placed(
            &program,
            &vec![0; program.input_count],
            request.fuel_limit,
            Some(crate::lower::UnifiedPlacement {
                memory: memory_base,
                code: code_base,
            }),
        )?;
        bridge.reentry_pc = lowered.reentry_pc.context("missing placed reentry")?;
        lowered.exe.pc_start = code_base;
        lowered.exe.init_memory = lowered
            .exe
            .init_memory
            .into_iter()
            .map(|((space, ptr), value)| {
                assert_eq!(space, 2);
                ((space, memory_base + ptr), value)
            })
            .collect();
        Ok(UnifiedFrameProgram {
            executable: lowered.exe,
            yields: lowered.exec_yields,
            memory_base,
            memory_bytes,
            journal_address: memory_base + crate::lower::UNIFIED_JOURNAL,
            output_address,
            bridge,
        })
    }
    /// Compiles a raw module already admitted by the STF's chain policy.
    pub fn compile_admitted(
        &self,
        raw: &[u8],
        request: &StatelessRequest,
        calls: Vec<FrameCall>,
    ) -> Result<ConditionalFrame> {
        let program = RwasmProgram::from_admitted_rwasm(
            raw,
            request.code_hash,
            crate::FluentContext {
                input: request.input.clone(),
                return_data: vec![],
                state: request.state,
                max_output_bytes: self.limits.max_output_bytes,
            },
            self.limits.frame,
            calls,
        )?;
        Ok(ConditionalFrame {
            program,
            request: request.clone(),
        })
    }
    /// Native entry for a self-metered, admitted system runtime; no interpreter is used.
    pub fn compile_system_runtime(
        &self,
        module: &rwasm::RwasmModule,
        request: &StatelessRequest,
    ) -> Result<ConditionalFrame> {
        let program = RwasmProgram::from_system_runtime(
            module,
            request.code_hash,
            crate::FluentContext {
                input: request.input.clone(),
                return_data: vec![],
                state: request.state,
                max_output_bytes: self.limits.max_output_bytes,
            },
            self.limits.frame,
        )?;
        Ok(ConditionalFrame {
            program,
            request: request.clone(),
        })
    }
    /// Re-enter the same trusted system instance, preserving its Wasm heap and globals.
    /// This is witness execution, not a proof of externally supplied memory changes.
    pub fn reenter_system_runtime(
        &self,
        frame: &mut NativeFrame,
        context: crate::FluentContext,
        fuel: u64,
    ) -> Result<NativeFrameEvent> {
        ensure!(
            frame.system_runtime,
            "native reentry requires a system runtime"
        );
        context.validate()?;
        let mut state = frame
            .state
            .take()
            .context("native system instance missing")?;
        let f = frame.memory_layout.fluent.as_ref().unwrap();
        ensure!(
            context.input.len() <= f.input.bytes as usize
                && context.return_data.len() <= f.return_data.bytes as usize,
            "system I/O capacity"
        );
        for (base, bytes) in [
            (f.input.base, &context.input),
            (f.return_data.base, &context.return_data),
        ] {
            for (i, &byte) in bytes.iter().enumerate() {
                write(&mut state, base + i as u32, [byte]);
            }
        }
        for (address, value) in [
            (f.control.base, 0),
            (f.control.base + 4, 0),
            (crate::lower::FLUENT_STATE, context.state),
            (crate::lower::FLUENT_INPUT_BYTES, context.input.len() as u32),
            (
                crate::lower::FLUENT_RETURN_BYTES,
                context.return_data.len() as u32,
            ),
            (crate::lower::FUEL_LIMIT_LO, fuel as u32),
            (crate::lower::FUEL_LIMIT_HI, (fuel >> 32) as u32),
            (crate::lower::FUEL_UNLIMITED, u32::from(fuel == u64::MAX)),
        ] {
            write(&mut state, address, value.to_le_bytes());
        }
        for (address, value) in [
            (4, frame.memory_layout.stack.base),
            (8, frame.memory_layout.calls.base),
            (crate::lower::general::FUEL_LO, fuel as u32),
            (crate::lower::general::FUEL_HI, (fuel >> 32) as u32),
            (
                crate::lower::general::STEPS,
                frame.limits.max_execution_steps,
            ),
            (24, frame.memory_layout.stack.base),
            (
                28,
                frame.memory_layout.stack.base + crate::layout::STACK_SLOTS as u32 * 4,
            ),
        ] {
            for (i, byte) in value.to_le_bytes().into_iter().enumerate() {
                unsafe {
                    state.memory.write(1, address + i as u32, [byte]);
                }
            }
        }
        state.set_pc(frame.reentry_pc);
        frame.fuel_limit = fuel;
        let vm = self.inner.inner.vm.as_ref().context("prover unavailable")?;
        frame.state = Some(
            vm.interpreter(&frame.exe)?
                .execute_from_state(state, None)?,
        );
        frame.event()
    }
    pub fn config(&self) -> Rv32ImConfig {
        self.config.clone()
    }
    pub fn verifying_key(&self) -> MultiStarkVerifyingKey<BabyBearPoseidon2Config> {
        self.inner.inner.vk.clone()
    }
    pub fn executable(&self, frame: &ConditionalFrame) -> Result<VmExe<F>> {
        Ok(lower(&frame.program, &[], frame.request.fuel_limit)?.exe)
    }
    pub fn program_commitment(&self, frame: &ConditionalFrame) -> Result<[u32; 8]> {
        self.inner.program_commitment(&frame.program)
    }
    pub fn start(&self, frame: &ConditionalFrame) -> Result<NativeFrame> {
        ensure!(
            frame.program.exec.as_ref().is_some_and(Vec::is_empty),
            "discovery starts with an empty call tape"
        );
        let lowered = lower(
            &frame.program,
            &vec![0; frame.program.input_count],
            frame.request.fuel_limit,
        )?;
        let layout = frame
            .program
            .layout
            .exec
            .clone()
            .context("not a conditional frame")?;
        let f = frame.program.layout.fluent.as_ref().unwrap();
        let mut exe = lowered.exe;
        let mut returns = BTreeMap::new();
        for (at, resume) in lowered.exec_yields {
            let destination = exe.program.len();
            let distance = (destination - at)
                .checked_mul(4)
                .context("yield branch overflow")?;
            ensure!(
                distance < F::ORDER_U32 as usize / 2,
                "yield branch exceeds field range"
            );
            exe.program.instructions_and_debug_infos[at]
                .as_mut()
                .unwrap()
                .0
                .c = F::from_u32(distance as u32);
            let pc = exe.program.pc_base + destination as u32 * 4;
            returns.insert(pc, exe.program.pc_base + resume as u32 * 4);
            exe.program.push_instruction(Instruction {
                opcode: SystemOpcode::TERMINATE.global_opcode(),
                ..Default::default()
            });
        }
        let vm = self.inner.inner.vm.as_ref().context("prover unavailable")?;
        let state = vm.interpreter(&exe)?.execute(Vec::<Vec<F>>::new(), None)?;
        Ok(NativeFrame {
            exe,
            state: Some(state),
            layout,
            returns,
            output_base: f.output.base,
            output_control: f.control.base,
            output_capacity: frame.program.fluent.as_ref().unwrap().max_output_bytes,
            transcript_bytes: 0,
            fuel_limit: frame.request.fuel_limit,
            reentry_pc: lowered.reentry_pc.context("missing native reentry")?,
            memory_layout: frame.program.layout.clone(),
            limits: frame.program.limits,
            system_runtime: frame.program.system_runtime,
            calls: Vec::new(),
        })
    }
    pub fn resume(&self, frame: &mut NativeFrame, response: FrameCall) -> Result<NativeFrameEvent> {
        let NativeFrameEvent::Call(request) = frame.event()? else {
            anyhow::bail!("frame already completed")
        };
        ensure!(
            request == response.request,
            "native response does not match pending request"
        );
        let bytes = encode_calls(std::slice::from_ref(&response))?;
        ensure!(
            bytes.len() <= frame.layout.tape.bytes as usize - frame.transcript_bytes as usize,
            "native transcript capacity exceeded"
        );
        let mut state = frame.state.take().context("native frame unavailable")?;
        let resume = frame.returns[&state.pc()];
        let base = frame.layout.tape.base + frame.transcript_bytes;
        for (i, &byte) in bytes.iter().enumerate() {
            write(&mut state, base + i as u32, [byte]);
        }
        frame.transcript_bytes += bytes.len() as u32;
        write(
            &mut state,
            frame.layout.control.base + 4,
            (frame.layout.tape.base + frame.transcript_bytes).to_le_bytes(),
        );
        state.set_pc(resume);
        let vm = self.inner.inner.vm.as_ref().context("prover unavailable")?;
        frame.state = Some(
            vm.interpreter(&frame.exe)?
                .execute_from_state(state, None)?,
        );
        frame.calls.push(response);
        frame.event()
    }
    /// Uses a native execution's output as untrusted witness data; the real proof must
    /// authenticate its exact journal. There is no canonical-interpreter replay or preflight.
    pub fn prove(
        &mut self,
        frame: &ConditionalFrame,
        outcome: FluentOutcome,
    ) -> Result<(FluentReceipt, ProofMetrics)> {
        self.inner.inner.supports(&frame.program)?;
        let (receipt, mut metrics) = self.inner.inner.prove_lowered(lower(
            &frame.program,
            &[],
            frame.request.fuel_limit,
        )?)?;
        ensure!(
            crate::proof::decode_fluent(
                &receipt.proof.user_public_values.public_values,
                outcome.output.clone()
            )? == outcome,
            "frame witness differs from actual proof output"
        );
        let receipt = FluentReceipt {
            outcome,
            proof: receipt.proof,
        };
        metrics.receipt_bytes = receipt.to_bytes()?.len();
        Ok((receipt, metrics))
    }
    pub fn verify(
        &self,
        frame: &ConditionalFrame,
        receipt: &FluentReceipt,
    ) -> Result<FluentOutcome> {
        self.inner
            .verify(&frame.program, &[], frame.request.fuel_limit, receipt)
    }
}

// All callers use the fixed profile's AS3 journal, checked private cells, or guest ranges
// validated by the native yield path before it pauses. u8 has alignment one.
fn read<const N: usize>(state: &VmState<F>, space: u32, address: u32) -> [u8; N] {
    // SAFETY: the caller's checked region reserves these N byte cells in the selected space.
    unsafe { state.memory.read::<u8, N>(space, address) }
}
fn read_bytes(state: &VmState<F>, address: u32, len: u32) -> Vec<u8> {
    (0..len)
        .map(|i| read::<1>(state, 2, address + i)[0])
        .collect()
}
fn write<const N: usize>(state: &mut VmState<F>, address: u32, bytes: [u8; N]) {
    // SAFETY: only bounded, host-owned transcript/control regions are modified for discovery.
    unsafe { state.memory.write::<u8, N>(2, address, bytes) }
}

#[cfg(test)]
mod unified_tests {
    use super::*;
    #[test]
    fn relocated_frames_match_canonical_calls_tables_signed_loads_growth_crypto_and_traps(
    ) -> Result<()> {
        let bodies = [
            r#"(module
              (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
              (memory 1) (global $g (mut i32) (i32.const 7))
              (type $t (func (param i32) (result i32))) (table 1 funcref) (elem (i32.const 0) $inc)
              (func $inc (param i32) (result i32) local.get 0 global.get $g i32.add)
              (func (export "main")
                i32.const 100 i32.const 41 i32.const 0 call_indirect (type $t) i32.store
                i32.const 1 memory.grow drop
                i32.const 65537 i32.const -1 i32.store16
                i32.const 104 i32.const 65537 i32.load16_s i32.store
                i32.const 100 i32.const 8 call $write))"#,
            r#"(module
              (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
              (import "fluentbase_v1preview" "_sha256" (func $hash (param i32 i32 i32)))
              (memory 1) (data (i32.const 0) "abc")
              (func (export "main") i32.const 0 i32.const 3 i32.const 128 call $hash i32.const 128 i32.const 32 call $write))"#,
            r#"(module (memory 1) (func (export "main") i32.const -65536 i32.const 1 i32.store))"#,
        ];
        let prover = FrameProver::new(Default::default())?;
        for body in bodies {
            let mut catalog = ModuleCatalog::default();
            let hash = catalog.insert(&wat::parse_str(body)?, &[(0, "main")])?;
            let request = StatelessRequest {
                code_hash: hash,
                input: vec![],
                state: 0,
                fuel_limit: 500_000,
            };
            let reference = catalog
                .compile(&request, StatelessLimits::default(), vec![])?
                .execute_fluent_reference(&[], request.fuel_limit)?;
            let program =
                prover.unified_program(&catalog, &request, vec![], 128 * 1024 * 1024, 0x10000)?;
            let vm = prover.inner.inner.vm.as_ref().unwrap();
            let state = vm
                .interpreter(&program.executable)?
                .execute(Vec::<Vec<F>>::new(), None)?;
            let output = read_bytes(
                &state,
                program.output_address,
                reference.output.len() as u32,
            );
            assert_eq!(output, reference.output);
            let mut values = read::<64>(&state, 2, program.journal_address);
            values[32..].copy_from_slice(&crate::syscall::keccak256(&output));
            assert_eq!(
                crate::proof::decode_fluent(&values.map(F::from_u8), output)?,
                reference
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn execute(
        prover: &FrameProver,
        catalog: &ModuleCatalog,
        request: &StatelessRequest,
    ) -> Result<FluentOutcome> {
        let program = prover.compile(catalog, request, vec![])?;
        let mut frame = prover.start(&program)?;
        loop {
            match frame.event()? {
                NativeFrameEvent::Call(request) => {
                    let outcome = execute(prover, catalog, &request)?;
                    prover.resume(&mut frame, FrameCall { request, outcome })?;
                }
                NativeFrameEvent::Complete(outcome) => {
                    let program = prover.compile(catalog, request, frame.calls().to_vec())?;
                    let expected = program
                        .program
                        .execute_fluent_reference(&[], request.fuel_limit)?;
                    assert_eq!(outcome, expected);
                    return Ok(outcome);
                }
            }
        }
    }
    #[test]
    fn native_yield_resume_preserves_parent_state_and_matches_canonical_frames() -> Result<()> {
        let mut catalog = ModuleCatalog::default();
        let a = catalog.insert(
            &wat::parse_str(include_str!("../../../examples/nested-exec/a.wat"))?,
            &[(0, "main")],
        )?;
        let b = catalog.insert(
            &wat::parse_str(include_str!("../../../examples/nested-exec/b.wat"))?,
            &[(1, "main")],
        )?;
        let c = catalog.insert(
            &wat::parse_str(include_str!("../../../examples/nested-exec/c.wat"))?,
            &[(2, "main")],
        )?;
        let mut input = b.to_vec();
        input.extend(c);
        input.extend(19u32.to_le_bytes());
        let request = StatelessRequest {
            code_hash: a,
            input,
            state: 0,
            fuel_limit: 200_000,
        };
        let prover = FrameProver::new(Default::default())?;
        assert_eq!(
            execute(&prover, &catalog, &request)?.output,
            42u32.to_le_bytes()
        );
        Ok(())
    }
    #[test]
    fn conditional_frames_cannot_bypass_the_provers_parameter_profile() -> Result<()> {
        let mut catalog = ModuleCatalog::default();
        let hash = catalog.insert(
            &wat::parse_str(r#"(module (func (export "main")))"#)?,
            &[(0, "main")],
        )?;
        let request = StatelessRequest {
            code_hash: hash,
            input: vec![],
            state: 0,
            fuel_limit: 1000,
        };
        let limits = StatelessLimits {
            frame: crate::ResourceLimits {
                max_native_instructions: 1 << 21,
                ..Default::default()
            },
            ..Default::default()
        };
        let larger = FrameProver::new(limits)?;
        let frame = larger.compile(&catalog, &request, vec![])?;
        let NativeFrameEvent::Complete(outcome) = larger.start(&frame)?.event()? else {
            unreachable!()
        };
        let mut smaller = FrameProver::new(Default::default())?;
        assert!(smaller.place_frame(&frame, 0, 0, 0, 0).is_err());
        assert!(smaller.prove(&frame, outcome).is_err());
        Ok(())
    }
}

/// Bound admitted modules from their authenticated instructions, never an allocation hint.
/// The initializer runs once. Only constant growth in an acyclic, call-free initializer
/// is compacted; body control flow must never reenter it and must contain no growth.
/// Unknown control flow keeps the full service capacity. Logical limits stay unchanged.
fn initializer_memory_pages(code: &[rwasm::Opcode], source: usize, limit: u32) -> Option<u32> {
    use rwasm::Opcode;
    if source == 0 || source >= code.len() || code[source - 1] != Opcode::Return {
        return None;
    }
    let mut growth_interiors = vec![false; source];
    let mut pages = 0u32;
    for pc in 0..source {
        if code[pc] != Opcode::MemoryGrow {
            continue;
        }
        // Canonical metered growth duplicates the page count, charges bytes / 64,
        // then consumes the duplicate. Match every instruction before using the constant.
        let metering = [
            Opcode::LocalGet(1),
            Opcode::I32Const(65536u32.into()),
            Opcode::I32Mul,
            Opcode::I32Const(6u32.into()),
            Opcode::I32ShrU,
            Opcode::ConsumeFuelStack,
        ];
        let before = if pc >= 7 && code[pc - 6..pc] == metering {
            pc - 7
        } else {
            pc.checked_sub(1)?
        };
        let Opcode::I32Const(delta) = code[before] else {
            return None;
        };
        pages = pages.checked_add(delta.to_bits())?;
        if pages > limit {
            return None;
        }
        growth_interiors[before + 1..=pc].fill(true);
    }
    let target = |pc: usize, offset: rwasm::BranchOffset| {
        pc.checked_add_signed(offset.to_i32() as isize)
            .filter(|target| *target < code.len())
    };
    for (pc, op) in code.iter().enumerate() {
        match *op {
            Opcode::Br(offset) | Opcode::BrIfEqz(offset) | Opcode::BrIfNez(offset) => {
                let to = target(pc, offset)?;
                if pc < source {
                    if to <= pc || to >= source || growth_interiors[to] {
                        return None;
                    }
                } else if to < source {
                    return None;
                }
            }
            Opcode::BrTable(_) | Opcode::CallIndirect(_) | Opcode::ReturnCallIndirect(_) => {
                return None;
            }
            Opcode::CallInternal(to) | Opcode::ReturnCallInternal(to) => {
                if pc < source || (to as usize) < source {
                    return None;
                }
            }
            Opcode::Call(_) | Opcode::ReturnCall(_) if pc < source => return None,
            Opcode::Return if pc < source - 1 => return None,
            Opcode::MemoryGrow if pc >= source => return None,
            _ => {}
        }
    }
    Some(pages)
}

#[cfg(test)]
mod placement_tests {
    use super::initializer_memory_pages;
    use rwasm::{CompilationConfig, Opcode, RwasmModule};

    #[test]
    fn bounds_real_compiler_initializer_with_data_and_internal_calls() {
        let wasm = wat::parse_str(
            r#"(module (memory 1) (data (i32.const 0) "hello")
            (func $callee i32.const 0 i32.load drop)
            (func (export "main") call $callee))"#,
        )
        .unwrap();
        let (module, _) = RwasmModule::compile(
            CompilationConfig::default().with_entrypoint_name("main".into()),
            &wasm,
        )
        .unwrap();
        assert_eq!(
            initializer_memory_pages(&module.code_section, module.source_pc as usize, 1024),
            Some(1),
            "source={} code={:?}",
            module.source_pc,
            module.code_section
        );
    }

    #[test]
    fn rejects_entry_into_or_changes_to_growth_fuel_guard() {
        use Opcode::*;
        let mut code = vec![
            StackCheck(5),
            I32Const(1u32.into()),
            LocalGet(1),
            I32Const(65536u32.into()),
            I32Mul,
            I32Const(6u32.into()),
            I32ShrU,
            ConsumeFuelStack,
            MemoryGrow,
            Drop,
            Return,
            Return,
        ];
        assert_eq!(initializer_memory_pages(&code, 11, 1024), Some(1));
        for target in 2i32..=8 {
            code[0] = Br(target.into());
            assert_eq!(initializer_memory_pages(&code, 11, 1024), None);
        }
        code[0] = StackCheck(5);
        code[2] = LocalGet(2);
        assert_eq!(initializer_memory_pages(&code, 11, 1024), None);
    }

    #[test]
    fn keeps_full_capacity_for_dynamic_repeated_or_reentered_growth() {
        use Opcode::*;
        let init = [I32Const(1u32.into()), MemoryGrow, Drop, Return];
        let mut code = init.to_vec();
        code.extend([I32Const(0u32.into()), Drop, Return]);
        assert_eq!(initializer_memory_pages(&code, 4, 1024), Some(1));
        // Forward branches may skip constants but must not jump directly into growth.
        let mut changed = code.clone();
        changed[0] = Br(1.into());
        assert_eq!(initializer_memory_pages(&changed, 4, 1024), None);
        let mut changed = code.clone();
        changed[2] = Br((-2).into());
        assert_eq!(initializer_memory_pages(&changed, 4, 1024), None);
        let mut changed = code.clone();
        changed[0] = LocalGet(0);
        assert_eq!(initializer_memory_pages(&changed, 4, 1024), None);
        for op in [
            MemoryGrow,
            Br((-4).into()),
            CallInternal(0),
            ReturnCallInternal(0),
            CallIndirect(0),
        ] {
            let mut changed = code.clone();
            changed[4] = op;
            assert_eq!(initializer_memory_pages(&changed, 4, 1024), None, "{op:?}");
        }
        assert_eq!(initializer_memory_pages(&code, 4, 0), None);
        assert_eq!(initializer_memory_pages(&code, 0, 1024), None);
    }
}
