//! Transcript checks are native RV32 constraints. A mismatch terminates unsuccessfully.
use super::*;

impl General {
    fn exec_equal(&mut self, a: u32, b: u32) {
        self.budget_exits.push(self.l.branch(Branch::BNE, a, b));
    }
    fn exec_field(&mut self, offset: u32) -> Result<u32> {
        let e = self.layout.exec.clone().unwrap();
        let ptr = self.absolute_load(e.control.base)?;
        self.imm(Alu::ADD, ptr, ptr, offset)?;
        let value = self.tmp(None)?;
        self.load(value, ptr);
        Ok(value)
    }
    fn exec_compare(
        &mut self,
        guest_cell: u32,
        tape_offset: u32,
        length_cell: Option<u32>,
        fixed: u32,
    ) -> Result<()> {
        self.l.scratch.clear();
        let guest = self.absolute_load(guest_cell)?;
        let count = if let Some(cell) = length_cell {
            self.absolute_load(cell)?
        } else {
            self.tmp(Some(fixed))?
        };
        self.guest_range(guest, count)?;
        let src = self.physical(guest, memory::GUEST_MEMORY_BASE, false)?;
        let tape = self.exec_field_pointer(tape_offset)?;
        let done = self.l.branch(Branch::BEQ, count, 0);
        let here = self.l.exe.program.len();
        let a = self.tmp(None)?;
        let b = self.tmp(None)?;
        self.l.memory_instruction(Mem::LOADBU, a, src, 0);
        self.l.memory_instruction(Mem::LOADBU, b, tape, 0);
        self.exec_equal(a, b);
        self.imm(Alu::ADD, src, src, 1)?;
        self.imm(Alu::ADD, tape, tape, 1)?;
        self.imm(Alu::SUB, count, count, 1)?;
        let again = self.l.branch(Branch::BNE, count, 0);
        self.l.patch_branch(again, here)?;
        self.l.patch_branch(done, self.l.exe.program.len())?;
        Ok(())
    }
    fn exec_field_pointer(&mut self, offset: u32) -> Result<u32> {
        let e = self.layout.exec.clone().unwrap();
        let ptr = self.absolute_load(e.control.base)?;
        self.imm(Alu::ADD, ptr, ptr, offset)?;
        Ok(ptr)
    }
    pub(super) fn exec_call(&mut self) -> Result<()> {
        let e = self
            .layout
            .exec
            .clone()
            .context("exec requires stateless bundle profile")?;
        let c = e.control.base;
        let f = self.layout.fluent.clone().unwrap();
        // Spill all arguments before using temporary registers. The store cannot alias guest memory.
        for offset in [24, 20, 16, 12, 8] {
            let value = self.pop()?;
            self.absolute_store(c + offset, value)?;
        }
        self.l.scratch.clear();
        // ABI ordering: read the full fuel buffer before the code hash and input.
        self.absolute_store(c + 32, FUEL_LO)?;
        self.absolute_store(c + 36, FUEL_HI)?;
        let ptr = self.absolute_load(c + 20)?;
        let no_pointer = self.l.branch(Branch::BEQ, ptr, 0);
        let count = self.tmp(Some(16))?;
        self.guest_range(ptr, count)?;
        let src = self.physical(ptr, memory::GUEST_MEMORY_BASE, false)?;
        let dst = self.tmp(Some(c + 32))?;
        self.transfer(dst, Some(src), 0, count, false)?;
        self.l.scratch.clear();
        let lo = self.absolute_load(c + 32)?;
        let hi = self.absolute_load(c + 36)?;
        let clamp_hi = self.l.branch(BranchLt::BLTU, FUEL_HI, hi);
        let smaller_hi = self.l.branch(BranchLt::BLTU, hi, FUEL_HI);
        let smaller_lo = self.l.branch(BranchLt::BGEU, FUEL_LO, lo);
        self.l.patch_branch(clamp_hi, self.l.exe.program.len())?;
        self.absolute_store(c + 32, FUEL_LO)?;
        self.absolute_store(c + 36, FUEL_HI)?;
        let end = self.l.exe.program.len();
        for branch in [no_pointer, smaller_hi, smaller_lo] {
            self.l.patch_branch(branch, end)?;
        }
        self.l.scratch.clear();
        for (cell, count) in [(c + 8, Some(32)), (c + 12, None)] {
            self.l.scratch.clear();
            let ptr = self.absolute_load(cell)?;
            let len = if let Some(n) = count {
                self.tmp(Some(n))?
            } else {
                self.absolute_load(c + 16)?
            };
            self.guest_range(ptr, len)?;
        }
        self.l.scratch.clear();
        let resume = self.l.exe.program.len();
        let cursor = self.absolute_load(c)?;
        let end = self.absolute_load(c + 4)?;
        let pending = self.l.branch(BranchLt::BGEU, cursor, end);
        self.budget_exits.push(pending);
        self.exec_yields.push((pending, resume));
        // Check all request fields against verifier-reconstructed child invocations.
        self.exec_compare(c + 8, 0, None, 32)?;
        for (cell, offset) in [(c + 24, 32), (c + 16, 36), (c + 32, 40), (c + 36, 44)] {
            self.l.scratch.clear();
            let actual = self.absolute_load(cell)?;
            let expected = self.exec_field(offset)?;
            self.exec_equal(actual, expected);
        }
        self.exec_compare(c + 12, 64, Some(c + 16), 0)?;
        self.l.scratch.clear();
        let lo = self.exec_field(48)?;
        let hi = self.exec_field(52)?;
        self.charge64(lo, hi)?;
        self.l.scratch.clear();
        // Child output replaces return_data; it does not append to this frame's output.
        let input_len = self.exec_field(36)?;
        self.imm(Alu::ADD, input_len, input_len, 3)?;
        self.imm(Alu::AND, input_len, input_len, !3)?;
        let output = self.exec_field_pointer(64)?;
        self.op(Alu::ADD, output, output, input_len);
        self.absolute_store(c + 48, output)?;
        let len = self.exec_field(60)?;
        self.absolute_store(crate::lower::FLUENT_RETURN_BYTES, len)?;
        self.imm(Alu::ADD, len, len, 3)?;
        self.imm(Alu::AND, len, len, !3)?;
        self.op(Alu::ADD, output, output, len);
        self.absolute_store(c + 52, output)?;
        self.l.scratch.clear();
        let src = self.absolute_load(c + 48)?;
        let dst = self.tmp(Some(f.return_data.base))?;
        let len = self.exec_field(60)?;
        self.bulk(dst, Some(src), 0, len)?;
        // ABI writes consumed fuel and zero refund after the request buffers have been read.
        self.l.scratch.clear();
        let lo = self.exec_field(48)?;
        self.absolute_store(c + 32, lo)?;
        self.l.scratch.clear();
        let hi = self.exec_field(52)?;
        self.absolute_store(c + 36, hi)?;
        self.absolute_store(c + 40, 0)?;
        self.absolute_store(c + 44, 0)?;
        self.l.scratch.clear();
        let ptr = self.absolute_load(c + 20)?;
        let no_pointer = self.l.branch(Branch::BEQ, ptr, 0);
        let dst = self.physical(ptr, memory::GUEST_MEMORY_BASE, false)?;
        let src = self.tmp(Some(c + 32))?;
        let count = self.tmp(Some(16))?;
        self.transfer(dst, Some(src), 0, count, false)?;
        self.l.patch_branch(no_pointer, self.l.exe.program.len())?;
        self.l.scratch.clear();
        let exit = self.exec_field(56)?;
        self.push(exit)?;
        let next = self.absolute_load(c + 52)?;
        self.absolute_store(c, next)?;
        Ok(())
    }
}
