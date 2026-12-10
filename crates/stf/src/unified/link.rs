//! One committed native program. Switches are ordinary constrained instructions.
use super::*;
use openvm_instructions::{instruction::Instruction, LocalOpcode, SystemOpcode};
use openvm_stark_backend::p3_field::PrimeCharacteristicRing;
use rwasm_openvm::UnifiedFrameProgram;

// These cells lie below guest linear memory and outside every compiler runtime region.
const SAVED: u32 = 0x6100;
const RESUME: u32 = 0x6180;
const CALL: u32 = 0x6184;
const LIMIT: u32 = 1 << 29;
use openvm_rv32im_transpiler::{
    BaseAluOpcode as Alu, BranchEqualOpcode as Branch, Rv32JalLuiOpcode as Lui,
    Rv32JalrOpcode as Jalr, Rv32LoadStoreOpcode as Mem,
};

struct Assembly {
    exe: VmExe<F>,
    failures: Vec<usize>,
}
impl Assembly {
    fn pc(&self) -> u32 {
        self.exe.program.pc_base + self.exe.program.len() as u32 * 4
    }
    fn emit(&mut self, op: impl LocalOpcode, args: &[usize]) -> usize {
        let at = self.exe.program.len();
        let mut operands = [0usize; 7];
        operands[..args.len()].copy_from_slice(args);
        self.exe
            .program
            .push_instruction(Instruction::from_usize(op.global_opcode(), operands));
        at
    }
    fn set(&mut self, register: u32, value: u32) {
        self.emit(
            Lui::LUI,
            &[register as usize, 0, (value >> 12) as usize, 1, 0, 1],
        );
        self.emit(
            Alu::OR,
            &[
                register as usize,
                register as usize,
                (value & 0xfff) as usize,
                1,
                0,
            ],
        );
    }
    fn memory(&mut self, op: Mem, value: u32, base: u32, offset: u32) {
        self.emit(
            op,
            &[value as usize, base as usize, offset as usize, 1, 2, 1, 0],
        );
    }
    fn patch(&mut self, index: usize, target: u32) -> Result<()> {
        let source = self.exe.program.pc_base + index as u32 * 4;
        let distance = i64::from(target) - i64::from(source);
        ensure!(
            distance.unsigned_abs() < u64::from(F::ORDER_U32 / 2),
            "unified jump out of range"
        );
        self.exe.program.instructions_and_debug_infos[index]
            .as_mut()
            .unwrap()
            .0
            .c = if distance < 0 {
            -F::from_u32((-distance) as u32)
        } else {
            F::from_u32(distance as u32)
        };
        Ok(())
    }
    fn jump(&mut self, target: u32) -> Result<()> {
        let at = self.emit(Branch::BEQ, &[0, 0, 0, 1, 1]);
        self.patch(at, target)
    }
    fn reset(&mut self) {
        for r in (4..128).step_by(4) {
            self.emit(Alu::ADD, &[r, 0, 0, 1, 1]);
        }
    }
    fn check(&mut self, left: u32, right: u32, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.set(4, left);
        self.set(8, right);
        self.set(12, len as u32);
        self.set(24, 1);
        let head = self.pc();
        self.memory(Mem::LOADBU, 16, 4, 0);
        self.memory(Mem::LOADBU, 20, 8, 0);
        let fail = self.emit(Branch::BNE, &[16, 20, 0, 1, 1]);
        self.failures.push(fail);
        for r in [4, 8] {
            self.emit(Alu::ADD, &[r, r, 24, 1, 1]);
        }
        self.emit(Alu::SUB, &[12, 12, 24, 1, 1]);
        let again = self.emit(Branch::BNE, &[12, 0, 0, 1, 1]);
        self.patch(again, head)
    }
}
struct Frame {
    program: UnifiedFrameProgram,
    start: u32,
    expected: u32,
    parent: Option<usize>,
    next_root: Option<usize>,
    calls: Vec<Option<usize>>,
    output_len: usize,
}

fn tree(
    frames: &[types::Frame],
    at: &mut usize,
    parents: &mut Vec<Option<usize>>,
    parent: Option<usize>,
    depth: u32,
    policy: Policy,
) -> Result<()> {
    ensure!(depth < policy.max_depth, "unified depth capacity exceeded");
    let index = *at;
    let frame = frames.get(index).context("missing unified frame")?;
    parents.push(parent);
    *at += 1;
    for call in &frame.calls {
        if let Some(child) = call.child {
            ensure!(
                child as usize == *at,
                "unified child reused or out of order"
            );
            tree(frames, at, parents, Some(index), depth + 1, policy)?;
        }
    }
    Ok(())
}

pub(super) fn link(
    kernel: &VmExe<F>,
    compiler: &FrameProver,
    catalog: &ModuleCatalog,
    input: &BlockInput,
    max_code: usize,
) -> Result<VmExe<F>> {
    types::unified::validate_block(input).map_err(anyhow::Error::msg)?;
    let total: usize = input.transactions.iter().map(|tx| tx.frames.len()).sum();
    ensure!(
        total <= input.policy.max_frames as usize,
        "unified frame capacity exceeded"
    );
    let mut asm = Assembly {
        exe: kernel.clone(),
        failures: vec![],
    };
    ensure!(
        asm.exe
            .init_memory
            .keys()
            .all(|&(space, address)| space != 2 || address < types::unified::ROOT_HEAP_END),
        "kernel overlaps reserved block memory"
    );
    let encoded = postcard::to_allocvec(input)?;
    ensure!(
        encoded.len()
            <= (types::unified::APP_MEMORY_START - types::unified::BLOCK_INPUT_ADDRESS - 4)
                as usize,
        "block input capacity exceeded"
    );
    let bytes = (encoded.len() as u32)
        .to_le_bytes()
        .into_iter()
        .chain(encoded);
    for (i, byte) in bytes.enumerate() {
        asm.exe
            .init_memory
            .insert((2, types::unified::BLOCK_INPUT_ADDRESS + i as u32), byte);
    }
    let mut memory = types::unified::APP_MEMORY_START;
    let mut frames = Vec::with_capacity(total);
    for tx in &input.transactions {
        let first = frames.len();
        let mut parents = vec![];
        let mut next = 0;
        tree(&tx.frames, &mut next, &mut parents, None, 0, input.policy)?;
        ensure!(next == tx.frames.len(), "unused unified frames");
        for (i, frame) in tx.frames.iter().enumerate() {
            ensure!(
                frame.calls.len() <= input.policy.max_calls as usize,
                "unified call capacity exceeded"
            );
            let start = asm.pc();
            let program = compiler.unified_program(
                catalog,
                &witness::native_request(&frame.request),
                witness::native_calls(&frame.calls),
                memory,
                start,
            )?;
            asm.exe.fn_bounds.insert(
                start,
                openvm_instructions::exe::FnBound {
                    start,
                    end: start + program.executable.program.len() as u32 * 4,
                    name: format!("unified-frame-{}", frames.len()),
                },
            );
            let expected = memory
                .checked_add(program.memory_bytes)
                .context("memory overflow")?;
            let payload = frame.outcome.public_values()[..32]
                .iter()
                .copied()
                .chain(frame.outcome.output.iter().copied())
                .collect::<Vec<_>>();
            memory = expected
                .checked_add(payload.len() as u32)
                .and_then(|p| p.checked_add(3))
                .context("memory overflow")?
                & !3;
            ensure!(
                memory <= LIMIT,
                "unified block live memory capacity exceeded"
            );
            for (&key, &value) in &program.executable.init_memory {
                ensure!(
                    asm.exe.init_memory.insert(key, value).is_none(),
                    "overlapping unified memory"
                );
            }
            for (j, byte) in payload.into_iter().enumerate() {
                asm.exe.init_memory.insert((2, expected + j as u32), byte);
            }
            asm.exe.program.instructions_and_debug_infos.extend(
                program
                    .executable
                    .program
                    .instructions_and_debug_infos
                    .iter()
                    .cloned(),
            );
            ensure!(
                asm.exe.program.len() <= max_code,
                "unified linked instruction capacity exceeded"
            );
            frames.push(Frame {
                program,
                start,
                expected,
                parent: parents[i].map(|p| first + p),
                next_root: None,
                calls: frame
                    .calls
                    .iter()
                    .map(|c| c.child.map(|p| first + p as usize))
                    .collect(),
                output_len: frame.outcome.output.len(),
            });
        }
        let end = frames.len();
        if let Some(root) = frames.get_mut(first) {
            root.next_root = Some(end);
        }
    }
    let mut restores = vec![0u32; frames.len()];
    for (i, frame) in frames.iter().enumerate() {
        restores[i] = asm.pc();
        asm.set(120, frame.program.memory_base + SAVED);
        for r in (4..120).step_by(4) {
            asm.memory(Mem::LOADW, r, 120, r);
        }
        asm.memory(Mem::LOADW, 124, 120, 124);
        asm.memory(Mem::LOADW, 120, 120, RESUME - SAVED);
        asm.emit(Jalr::JALR, &[0, 120, 0, 1, 0]);
    }
    let kernel_start = kernel.pc_start;
    for (i, frame) in frames.iter().enumerate() {
        let completed = asm.pc();
        asm.check(frame.program.journal_address, frame.expected, 32)?;
        asm.check(
            frame.program.output_address,
            frame.expected + 32,
            frame.output_len,
        )?;
        asm.set(120, frame.program.memory_base + CALL);
        asm.memory(Mem::LOADW, 4, 120, 0);
        asm.set(8, frame.calls.len() as u32);
        let fail = asm.emit(Branch::BNE, &[4, 8, 0, 1, 1]);
        asm.failures.push(fail);
        if let Some(parent) = frame.parent {
            asm.jump(restores[parent])?;
        } else {
            asm.reset();
            asm.jump(
                frame
                    .next_root
                    .filter(|p| *p < frames.len())
                    .map_or(kernel_start, |p| frames[p].start),
            )?;
        }
        let base = ((frame.start - asm.exe.program.pc_base) / 4) as usize;
        for (j, ins) in frame
            .program
            .executable
            .program
            .instructions_and_debug_infos
            .iter()
            .enumerate()
        {
            if ins.as_ref().is_some_and(|(ins, _)| {
                ins.opcode == SystemOpcode::TERMINATE.global_opcode() && ins.c == F::ZERO
            }) {
                asm.exe.program.instructions_and_debug_infos[base + j]
                    .as_mut()
                    .unwrap()
                    .0 = Instruction::from_usize(Branch::BEQ.global_opcode(), [0, 0, 0, 1, 1]);
                asm.patch(base + j, completed)?;
            }
        }
        let mut dispatches = vec![];
        for &(at, resume) in &frame.program.yields {
            let handler = asm.pc();
            asm.patch(base + at, handler)?;
            asm.set(120, frame.program.memory_base + SAVED);
            for r in (4..120).step_by(4) {
                asm.memory(Mem::STOREW, r, 120, r);
            }
            asm.memory(Mem::STOREW, 124, 120, 124);
            asm.set(4, frame.start + resume as u32 * 4);
            asm.memory(Mem::STOREW, 4, 120, RESUME - SAVED);
            dispatches.push(asm.emit(Branch::BEQ, &[0, 0, 0, 1, 1]));
        }
        let dispatch = asm.pc();
        for at in dispatches {
            asm.patch(at, dispatch)?;
        }
        asm.set(120, frame.program.memory_base + CALL);
        asm.memory(Mem::LOADW, 4, 120, 0);
        let mut cases = vec![];
        for n in 0..frame.calls.len() {
            asm.set(8, n as u32);
            cases.push(asm.emit(Branch::BEQ, &[4, 8, 0, 1, 1]));
        }
        let fail = asm.emit(Branch::BEQ, &[0, 0, 0, 1, 1]);
        asm.failures.push(fail);
        for (n, (&at, child)) in cases.iter().zip(&frame.calls).enumerate() {
            asm.patch(at, asm.pc())?;
            asm.set(4, n as u32 + 1);
            asm.memory(Mem::STOREW, 4, 120, 0);
            if let Some(child) = child {
                asm.reset();
                asm.jump(frames[*child].start)?;
            } else {
                asm.jump(restores[i])?;
            }
        }
        ensure!(
            asm.exe.program.len() <= max_code,
            "unified linked instruction capacity exceeded"
        );
    }
    let failure = asm.pc();
    asm.exe.program.push_instruction(Instruction {
        opcode: SystemOpcode::TERMINATE.global_opcode(),
        c: F::ONE,
        ..Default::default()
    });
    for at in std::mem::take(&mut asm.failures) {
        asm.patch(at, failure)?;
    }
    asm.exe.pc_start = frames[0].start;
    ensure!(
        asm.exe.program.len() <= max_code,
        "unified linked instruction capacity exceeded"
    );
    Ok(asm.exe)
}
