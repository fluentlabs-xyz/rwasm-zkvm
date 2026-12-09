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
    calls: Vec<FrameCall>,
}
impl NativeFrame {
    pub fn calls(&self) -> &[FrameCall] {
        &self.calls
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

pub struct FrameProver {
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
            inner,
            limits,
            config,
        })
    }
    pub fn compile(
        &self,
        catalog: &ModuleCatalog,
        request: &StatelessRequest,
        calls: Vec<FrameCall>,
    ) -> Result<ConditionalFrame> {
        let program = catalog.compile(request, self.limits, calls)?;
        ensure!(
            program.input_count == 0,
            "STF entries take their input through the SDK byte buffer"
        );
        Ok(ConditionalFrame {
            program,
            request: request.clone(),
        })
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
        let lowered = lower(&frame.program, &[], frame.request.fuel_limit)?;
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
        assert!(smaller.prove(&frame, outcome).is_err());
        Ok(())
    }
}
