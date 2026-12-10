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
    pub(super) fn exec_call(&mut self, continuation: bool) -> Result<()> {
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
        if self.l.unified.is_some() {
            // A logical yield is a normal proved branch into the root-owned switch stub.
            // It never stops OpenVM execution or creates a proof boundary.
            let at = self.l.branch(Branch::BEQ, 0, 0);
            self.exec_yields.push((at, at + 1));
        } else if continuation {
            self.continuation_request()?;
            self.l.scratch.clear();
            let nop = self.tmp(None)?;
            let pause = self.l.exe.program.len();
            // A constrained no-op marks the only legal interruption boundary. The next
            // segment executes this instruction and then imports its untrusted response.
            self.op(Alu::ADD, nop, nop, 0);
            self.exec_yields.push((pause, pause));
            self.continuation_response()?;
        } else {
            let resume = self.l.exe.program.len();
            let cursor = self.absolute_load(c)?;
            let end = self.absolute_load(c + 4)?;
            let pending = self.l.branch(BranchLt::BGEU, cursor, end);
            self.budget_exits.push(pending);
            self.exec_yields.push((pending, resume));
        }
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
        if continuation {
            let end = self.absolute_load(c + 4)?;
            self.exec_equal(next, end);
        }
        self.absolute_store(c, next)?;
        Ok(())
    }
}

impl General {
    fn continuation_digest(
        &mut self,
        src_cell: Option<u32>,
        base: u32,
        len_cell: u32,
        journal: usize,
    ) -> Result<()> {
        self.l.scratch.clear();
        let f = self.layout.fluent.clone().unwrap();
        let src = if let Some(cell) = src_cell {
            let ptr = self.absolute_load(cell)?;
            self.physical(ptr, memory::GUEST_MEMORY_BASE, false)?
        } else {
            self.tmp(Some(base))?
        };
        let len = self.absolute_load(len_cell)?;
        let dst = self.tmp(Some(f.crypto.base + 640))?;
        self.keccak_hash(src, len, dst)?;
        for i in 0..8 {
            self.l.scratch.clear();
            let word = self.absolute_load(f.crypto.base + 640 + i * 4)?;
            self.l.reveal(word, journal + i as usize * 4);
        }
        Ok(())
    }
    fn continuation_request(&mut self) -> Result<()> {
        let c = self.layout.exec.as_ref().unwrap().control.base;
        self.continuation_digest(Some(c + 12), 0, c + 16, 32)?;
        for i in 0..8 {
            self.l.scratch.clear();
            let guest = self.absolute_load(c + 8)?;
            let ptr = self.physical(guest, memory::GUEST_MEMORY_BASE + i * 4, false)?;
            let word = self.tmp(None)?;
            // Wasm permits unaligned hash pointers.
            self.op(Alu::ADD, word, 0, 0);
            for byte in 0..4 {
                let value = self.tmp(None)?;
                self.l.memory_instruction(Mem::LOADBU, value, ptr, byte);
                self.imm(Shift::SLL, value, value, byte * 8)?;
                self.op(Alu::OR, word, word, value);
            }
            self.l.reveal(word, i as usize * 4);
        }
        for (cell, offset) in [(c + 16, 64), (c + 24, 68), (c + 32, 72), (c + 36, 76)] {
            self.l.scratch.clear();
            let word = self.absolute_load(cell)?;
            self.l.reveal(word, offset);
        }
        self.l.scratch.clear();
        let count = self.absolute_load(c + 56)?;
        self.imm(Alu::ADD, count, count, 1)?;
        // A wrap cannot silently erase calls.
        self.budget_exits.push(self.l.branch(Branch::BEQ, count, 0));
        self.absolute_store(c + 56, count)?;
        self.l.reveal(count, 80);
        Ok(())
    }
    fn continuation_response(&mut self) -> Result<()> {
        use openvm_rv32im_transpiler::Rv32HintStoreOpcode;
        let e = self.layout.exec.clone().unwrap();
        let c = e.control.base;
        self.l.scratch.clear();
        let pointer = self.tmp(Some(c + 60))?;
        self.l.emit(Instruction::from_isize(
            Rv32HintStoreOpcode::HINT_STOREW.global_opcode(),
            0,
            pointer as isize,
            0,
            1,
            2,
        ));
        let len = self.absolute_load(c + 60)?;
        let minimum = self.tmp(Some(64))?;
        self.budget_exits
            .push(self.l.branch(BranchLt::BLTU, len, minimum));
        let maximum = self.tmp(Some(e.tape.bytes))?;
        self.budget_exits
            .push(self.l.branch(BranchLt::BLTU, maximum, len));
        let rem = self.tmp(None)?;
        self.imm(Alu::AND, rem, len, 3)?;
        self.budget_exits.push(self.l.branch(Branch::BNE, rem, 0));
        let dst = self.tmp(Some(e.tape.base))?;
        self.absolute_store(c, dst)?;
        let end = self.tmp(None)?;
        self.op(Alu::ADD, end, dst, len);
        self.absolute_store(c + 4, end)?;
        // Single-word hint stores have fixed trace cost and avoid a variable-size
        // instruction crossing an automatic OpenVM segmentation boundary.
        let here = self.l.exe.program.len();
        self.l.emit(Instruction::from_isize(
            Rv32HintStoreOpcode::HINT_STOREW.global_opcode(),
            0,
            dst as isize,
            0,
            1,
            2,
        ));
        self.imm(Alu::ADD, dst, dst, 4)?;
        let again = self.l.branch(Branch::BNE, dst, end);
        self.l.patch_branch(again, here)?;
        self.continuation_digest(None, e.tape.base, c + 60, 84)
    }
}
