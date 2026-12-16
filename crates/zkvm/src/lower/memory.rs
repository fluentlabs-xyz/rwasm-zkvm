//! Fixed-size Wasm memory and explicit runtime store cells in committed main memory.
use anyhow::Result;
use openvm_instructions::{instruction::Instruction, LocalOpcode};
use openvm_rv32im_transpiler::{
    BaseAluOpcode as Alu, BranchEqualOpcode as Branch, BranchLessThanOpcode as BranchLt,
    Rv32LoadStoreOpcode as Mem, ShiftOpcode as Shift,
};
use rwasm::{Opcode, TrapCode};

use super::{Lowerer, TrapExit};
pub(crate) use crate::layout::GUEST_MEMORY_BASE;
use crate::RwasmProgram;

pub(crate) const MEMORY_BYTES: u32 = 49152;
pub(crate) const SIGNATURE_PRESENT: u32 = MEMORY_BYTES + 4;
pub(crate) const SIGNATURE_INDEX: u32 = MEMORY_BYTES + 8;
/// One while the general path runs the canonical initializer, zero during the invocation.
pub(crate) const INITIALIZING: u32 = MEMORY_BYTES + 12;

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
    // never reach these cells, the code metadata, or private runtime regions.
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
        if matches!(
            opcode,
            Mem::LOADW | Mem::LOADH | Mem::LOADHU | Mem::LOADB | Mem::LOADBU
        ) {
            self.invalidate(value);
        }
        debug_assert!(offset <= 0xffff, "load/store displacement exceeds 16 bits");
        self.emit(Instruction::from_usize(
            opcode.global_opcode(),
            [value as usize, base as usize, offset as usize, 1, 2, 1, 0],
        ));
    }

    /// Load or store with a signed displacement. The adapter takes a 16-bit immediate plus a
    /// sign flag that extends it with ones, so the range is `-65536..=65535`.
    pub(super) fn memory_signed(&mut self, opcode: Mem, value: u32, base: u32, offset: i32) {
        if matches!(
            opcode,
            Mem::LOADW | Mem::LOADH | Mem::LOADHU | Mem::LOADB | Mem::LOADBU
        ) {
            self.invalidate(value);
        }
        assert!(
            (-0x1_0000..=0xffff).contains(&offset),
            "load/store displacement exceeds the adapter range"
        );
        self.emit(Instruction::from_usize(
            opcode.global_opcode(),
            [
                value as usize,
                base as usize,
                (offset as u32 & 0xffff) as usize,
                1,
                2,
                1,
                usize::from(offset < 0),
            ],
        ));
    }

    pub(super) fn branch(&mut self, opcode: impl LocalOpcode, lhs: u32, rhs: u32) -> usize {
        self.flush_steps();
        let at = self.exe.program.len();
        self.emit(Instruction::from_usize(
            opcode.global_opcode(),
            [lhs as usize, rhs as usize, 0, 1, 1],
        ));
        at
    }

    pub(super) fn trap_exit(&mut self, trap: TrapCode, consumed: u64) -> usize {
        let index = self.exits.len();
        self.exits.push(TrapExit {
            branches: Vec::new(),
            trap,
            consumed,
        });
        index
    }

    pub(super) fn trap_branch(
        &mut self,
        opcode: impl LocalOpcode,
        lhs: u32,
        rhs: u32,
        exit: usize,
    ) {
        let at = self.branch(opcode, lhs, rhs);
        self.exits[exit].branches.push(at);
    }

    pub(super) fn memory(&mut self, opcode: Opcode, consumed: u64) -> Result<()> {
        if opcode == Opcode::MemorySize {
            let result = self.temporary(None)?;
            self.memory_instruction(Mem::LOADW, result, 0, MEMORY_BYTES);
            self.compute_imm(Shift::SRL, result, result, 16)?;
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
        let known = self
            .memory_optimizations
            .then(|| self.constant_value(address))
            .flatten();
        self.scratch.extend([value, address]);
        let exit = self.trap_exit(TrapCode::MemoryOutOfBounds, consumed);
        let ptr = self.temporary(None)?;
        let work = self.temporary(None)?;

        // Check the whole access before adding anything: neither the Wasm effective address nor
        // the private physical address can wrap on a successful path.
        //   memory_length >= offset + width   and   address <= memory_length - (offset + width)
        let required = u64::from(offset) + u64::from(width);
        let in_range = required <= self.limits.memory_bytes() as u64;
        let static_bounds = known.is_some_and(|a| u64::from(a) + required <= self.minimum_memory);
        let previous_bounds = self.memory_optimizations
            && self
                .checked_addresses
                .get(&address)
                .is_some_and(|&bound| bound >= required);
        if in_range && !(static_bounds || previous_bounds) {
            self.memory_instruction(Mem::LOADW, work, 0, MEMORY_BYTES);
            self.compute_imm(Alu::SUB, ptr, work, required as u32)?;
            // `required` is positive, so the difference exceeds the length exactly when it wrapped.
            self.trap_branch(BranchLt::BLTU, work, ptr, exit);
            self.trap_branch(BranchLt::BLTU, ptr, address, exit);
        } else if !in_range {
            self.trap_branch(Branch::BEQ, 0, 0, exit);
        }
        // A small constant offset stays in the access instruction's displacement.
        let displacement = if in_range && required <= 0x1_0000 {
            offset
        } else {
            0
        };
        self.constant(work, GUEST_MEMORY_BASE.wrapping_add(offset - displacement))?;
        self.compute(Alu::ADD, ptr, address, work);

        let result = if store { 0 } else { self.temporary(None)? };
        // OpenVM's word and halfword adapters require natural alignment, which Wasm does not.
        // The aligned case is selected inside the proof; other addresses use byte accesses.
        // The guest base is word aligned, so the physical pointer has the guest's alignment.
        let aligned = width > 1 && displacement % width == 0;
        let mut done = None;
        let known_alignment = known.map(|a| a.wrapping_add(offset) % width == 0);
        // Keep the common aligned path as fallthrough after one taken branch.
        // Only the cold path calls a helper and jumps over the direct access.
        if self.memory_optimizations
            && self.batch_steps
            && width == 4
            && aligned
            && known_alignment.is_none()
        {
            self.compute_imm(Alu::AND, work, ptr, width - 1)?;
            let fast = self.branch(Branch::BEQ, work, 0);
            self.call_memory_slow_path(
                width,
                signed,
                store,
                value,
                ptr,
                work,
                result,
                displacement,
            )?;
            let done = self.branch(Branch::BEQ, 0, 0);
            self.patch_branch(fast, self.exe.program.len())?;
            self.memory_instruction(
                if store { Mem::STOREW } else { Mem::LOADW },
                if store { value } else { result },
                ptr,
                displacement,
            );
            self.patch_branch(done, self.exe.program.len())?;
            if !store {
                self.push(result)?;
            }
            self.checked_addresses.insert(address, required);
            return Ok(());
        }
        if aligned && known_alignment != Some(false) {
            let unaligned = if known_alignment == Some(true) {
                None
            } else {
                self.compute_imm(Alu::AND, work, ptr, width - 1)?;
                Some(self.branch(Branch::BNE, work, 0))
            };

            let direct = match (store, width, signed) {
                (true, 4, _) => Mem::STOREW,
                (true, _, _) => Mem::STOREH,
                (false, 4, _) => Mem::LOADW,
                (false, _, true) => Mem::LOADH,
                (false, _, false) => Mem::LOADHU,
            };
            self.memory_instruction(
                direct,
                if store { value } else { result },
                ptr,
                displacement,
            );
            if let Some(unaligned) = unaligned {
                done = Some(self.branch(Branch::BEQ, 0, 0));
                self.patch_branch(unaligned, self.exe.program.len())?;
            } else {
                if !store {
                    self.push(result)?;
                }
                self.checked_addresses.insert(address, required);
                return Ok(());
            }
        }
        if self.memory_optimizations && self.batch_steps && width == 4 {
            self.call_memory_slow_path(
                width,
                signed,
                store,
                value,
                ptr,
                work,
                result,
                displacement,
            )?;
        } else {
            self.inline_memory_bytes(width, signed, store, value, ptr, work, result, displacement)?;
        }
        if let Some(done) = done {
            self.patch_branch(done, self.exe.program.len())?;
        }
        if !store {
            self.push(result)?;
        }
        if self.memory_optimizations && in_range {
            self.checked_addresses
                .entry(address)
                .and_modify(|bound| *bound = (*bound).max(required))
                .or_insert(required);
        }
        Ok(())
    }

    pub(super) fn signature_check(&mut self, signature: u32, consumed: u64) -> Result<()> {
        let present = self.temporary(None)?;
        self.memory_instruction(Mem::LOADW, present, 0, SIGNATURE_PRESENT);
        let absent = self.branch(Branch::BEQ, present, 0);
        let pending = self.temporary(None)?;
        self.memory_instruction(Mem::LOADW, pending, 0, SIGNATURE_INDEX);
        // The canonical store uses Option::take(), including on a bad signature.
        self.memory_instruction(Mem::STOREW, 0, 0, SIGNATURE_PRESENT);
        let expected = self.temporary(Some(signature))?;
        let exit = self.trap_exit(TrapCode::BadSignature, consumed);
        self.trap_branch(Branch::BNE, pending, expected, exit);
        self.patch_branch(absent, self.exe.program.len())?;
        Ok(())
    }
}
