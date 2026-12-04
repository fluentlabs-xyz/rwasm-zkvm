//! Fixed-size Wasm memory and explicit runtime store cells in committed main memory.
use anyhow::Result;
use openvm_instructions::{instruction::Instruction, LocalOpcode};
use openvm_rv32im_transpiler::{
    BaseAluOpcode as Alu, BranchEqualOpcode as Branch, LessThanOpcode as Lt,
    Rv32LoadStoreOpcode as Mem, ShiftOpcode as Shift,
};
use rwasm::{Opcode, TrapCode};

use super::{Lowerer, TrapExit};
use crate::{
    program::{MAX_MEMORY_PAGES, MEMORY_PAGE_BYTES},
    RwasmProgram,
};

pub(crate) const GUEST_MEMORY_BASE: u32 = 1 << 16;
pub(crate) const MEMORY_BYTES: u32 = 49152;
pub(crate) const SIGNATURE_PRESENT: u32 = MEMORY_BYTES + 4;
pub(crate) const SIGNATURE_INDEX: u32 = MEMORY_BYTES + 8;

pub(crate) fn supported(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::I32Load(_)
            | Opcode::I32Load8S(_)
            | Opcode::I32Load8U(_)
            | Opcode::I32Load16S(_)
            | Opcode::I32Load16U(_)
            | Opcode::I32Store(_)
            | Opcode::I32Store8(_)
            | Opcode::I32Store16(_)
            | Opcode::MemorySize
    )
}

pub(super) fn initialize(lowerer: &mut Lowerer, program: &RwasmProgram) {
    let memory = program.memory.as_deref().unwrap_or_default();
    for (address, byte) in memory.iter().copied().enumerate() {
        if byte != 0 {
            lowerer
                .exe
                .init_memory
                .insert((2, GUEST_MEMORY_BASE + address as u32), byte);
        }
    }
    // A fresh invocation has no pending indirect-call signature. Guest stores can
    // never reach these cells, the code metadata, or the constant pool.
    for (address, value) in [
        (MEMORY_BYTES, memory.len() as u32),
        (SIGNATURE_PRESENT, 0),
        (SIGNATURE_INDEX, 0),
    ] {
        for (i, byte) in value.to_le_bytes().into_iter().enumerate() {
            lowerer
                .exe
                .init_memory
                .insert((2, address + i as u32), byte);
        }
    }
}

impl Lowerer {
    pub(super) fn memory_instruction(&mut self, opcode: Mem, value: u32, base: u32, offset: u32) {
        self.emit(Instruction::from_usize(
            opcode.global_opcode(),
            [value as usize, base as usize, offset as usize, 1, 2, 1, 0],
        ));
    }

    pub(super) fn branch(&mut self, opcode: Branch, lhs: u32, rhs: u32) -> usize {
        let at = self.exe.program.len();
        self.emit(Instruction::from_usize(
            opcode.global_opcode(),
            [lhs as usize, rhs as usize, 0, 1, 1],
        ));
        at
    }

    pub(super) fn trap_exit(&mut self, trap: TrapCode, remaining: u64) -> usize {
        let index = self.exits.len();
        self.exits.push(TrapExit {
            branches: Vec::new(),
            trap,
            remaining,
        });
        index
    }

    pub(super) fn trap_branch(&mut self, opcode: Branch, lhs: u32, rhs: u32, exit: usize) {
        let at = self.branch(opcode, lhs, rhs);
        self.exits[exit].branches.push(at);
    }

    /// Returns a checked physical address plus two reusable scratch registers.
    /// Check subtraction bounds before adding anything: neither the Wasm effective
    /// address nor the private physical address can wrap on a successful path.
    fn memory_address(
        &mut self,
        address: u32,
        offset: u32,
        width: u32,
        remaining: u64,
    ) -> Result<(u32, u32, u32)> {
        let exit = self.trap_exit(TrapCode::MemoryOutOfBounds, remaining);
        let base = self.temporary(None)?;
        let work = self.temporary(None)?;
        let constant = self.temporary(None)?;
        let required = u64::from(offset) + u64::from(width);
        if required > (MAX_MEMORY_PAGES * MEMORY_PAGE_BYTES) as u64 {
            self.trap_branch(Branch::BEQ, 0, 0, exit);
        } else {
            self.memory_instruction(Mem::LOADW, base, 0, MEMORY_BYTES);
            self.constant(constant, required as u32)?;
            self.compute(Lt::SLTU, work, base, constant);
            self.trap_branch(Branch::BNE, work, 0, exit);
            self.compute(Alu::SUB, base, base, constant);
            self.compute(Lt::SLTU, work, base, address);
            self.trap_branch(Branch::BNE, work, 0, exit);
        }
        self.constant(constant, offset)?;
        self.compute(Alu::ADD, base, address, constant);
        self.constant(constant, GUEST_MEMORY_BASE)?;
        self.compute(Alu::ADD, base, base, constant);
        Ok((base, work, constant))
    }

    pub(super) fn memory(&mut self, opcode: Opcode, remaining: u64) -> Result<()> {
        if opcode == Opcode::MemorySize {
            let result = self.temporary(None)?;
            let shift = self.temporary(Some(16))?;
            self.memory_instruction(Mem::LOADW, result, 0, MEMORY_BYTES);
            self.compute(Shift::SRL, result, result, shift);
            self.push(result)?;
            return Ok(());
        }
        let (offset, width, signed, store) = match opcode {
            Opcode::I32Load(offset) => (offset, 4, false, false),
            Opcode::I32Load8S(offset) => (offset, 1, true, false),
            Opcode::I32Load8U(offset) => (offset, 1, false, false),
            Opcode::I32Load16S(offset) => (offset, 2, true, false),
            Opcode::I32Load16U(offset) => (offset, 2, false, false),
            Opcode::I32Store(offset) => (offset, 4, false, true),
            Opcode::I32Store8(offset) => (offset, 1, false, true),
            Opcode::I32Store16(offset) => (offset, 2, false, true),
            _ => unreachable!("memory lowering only accepts supported opcodes"),
        };
        let value = if store { self.pop()? } else { 0 };
        let address = self.pop()?;
        self.scratch.extend([value, address]);
        let (base, work, constant) = self.memory_address(address, offset, width, remaining)?;
        if store {
            for i in 0..width {
                let byte = if i == 0 {
                    value
                } else {
                    self.constant(constant, i * 8)?;
                    self.compute(Shift::SRL, work, value, constant);
                    work
                };
                self.memory_instruction(Mem::STOREB, byte, base, i);
            }
        } else {
            let result = self.temporary(None)?;
            self.memory_instruction(Mem::LOADBU, result, base, 0);
            for i in 1..width {
                self.memory_instruction(Mem::LOADBU, work, base, i);
                self.constant(constant, i * 8)?;
                self.compute(Shift::SLL, work, work, constant);
                self.compute(Alu::OR, result, result, work);
            }
            if signed {
                self.constant(constant, 32 - width * 8)?;
                self.compute(Shift::SLL, result, result, constant);
                self.compute(Shift::SRA, result, result, constant);
            }
            self.push(result)?;
        }
        Ok(())
    }

    pub(super) fn signature_check(&mut self, signature: u32, remaining: u64) -> Result<()> {
        let present = self.temporary(None)?;
        self.memory_instruction(Mem::LOADW, present, 0, SIGNATURE_PRESENT);
        let absent = self.branch(Branch::BEQ, present, 0);
        let pending = self.temporary(None)?;
        self.memory_instruction(Mem::LOADW, pending, 0, SIGNATURE_INDEX);
        // The canonical store uses Option::take(), including on a bad signature.
        self.memory_instruction(Mem::STOREW, 0, 0, SIGNATURE_PRESENT);
        let expected = self.temporary(Some(signature))?;
        let exit = self.trap_exit(TrapCode::BadSignature, remaining);
        self.trap_branch(Branch::BNE, pending, expected, exit);
        self.patch_branch(absent, self.exe.program.len())?;
        Ok(())
    }
}
