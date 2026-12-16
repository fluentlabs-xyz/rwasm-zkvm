//! Shared native software routines. Arguments and live caller values reside in
//! protected memory; scratch registers are caller-clobbered. No guest call frame is used.
use super::*;
use openvm_rv32im_transpiler::Rv32JalLuiOpcode;

impl General {
    pub(super) fn crypto_read(&mut self, pointer_cell: u32, bytes: u32, dst: u32) -> Result<()> {
        self.l.scratch.clear();
        let ptr = self.word(pointer_cell)?;
        let len = self.tmp(Some(bytes))?;
        self.guest_range(ptr, len)?;
        let src = self.physical(ptr, memory::GUEST_MEMORY_BASE, false)?;
        let dst = self.tmp(Some(dst))?;
        self.crypto_copy(dst, src, len, bytes)?;
        self.l.scratch.clear();
        Ok(())
    }
    pub(super) fn crypto_write(&mut self, pointer_cell: u32, bytes: u32, src: u32) -> Result<()> {
        self.l.scratch.clear();
        let ptr = self.word(pointer_cell)?;
        let len = self.tmp(Some(bytes))?;
        self.guest_range(ptr, len)?;
        let dst = self.physical(ptr, memory::GUEST_MEMORY_BASE, false)?;
        let src = self.tmp(Some(src))?;
        self.crypto_copy(dst, src, len, bytes)?;
        self.l.scratch.clear();
        Ok(())
    }
    /// Guest and protected scratch ranges are disjoint. Both guest ranges have
    /// already been checked, including the complete length before any write.
    fn crypto_copy(&mut self, dst: u32, src: u32, len: u32, bytes: u32) -> Result<()> {
        if bytes.is_multiple_of(4) {
            let alignment = self.tmp(None)?;
            self.op(Alu::OR, alignment, dst, src);
            self.imm(Alu::AND, alignment, alignment, 3)?;
            let unaligned = self.l.branch(Branch::BNE, alignment, 0);
            let value = self.tmp(None)?;
            for offset in (0..bytes).step_by(4) {
                self.l.memory_instruction(Mem::LOADW, value, src, offset);
                self.l.memory_instruction(Mem::STOREW, value, dst, offset);
            }
            let done = self.l.branch(Branch::BEQ, 0, 0);
            self.l.patch_branch(unaligned, self.l.exe.program.len())?;
            self.transfer(dst, Some(src), 0, len, false)?;
            self.l.patch_branch(done, self.l.exe.program.len())?;
        } else {
            self.transfer(dst, Some(src), 0, len, false)?;
        }
        Ok(())
    }
    pub(super) fn word(&mut self, address: u32) -> Result<u32> {
        let mark = self.l.scratch.len();
        let value = self.absolute_load(address)?;
        self.l.scratch.remove(mark);
        Ok(value)
    }
    pub(super) fn put(&mut self, address: u32, value: u32) -> Result<()> {
        let mark = self.l.scratch.len();
        self.absolute_store(address, value)?;
        self.l.scratch.truncate(mark);
        Ok(())
    }
    pub(super) fn set_word(&mut self, address: u32, value: u32) -> Result<()> {
        let mark = self.l.scratch.len();
        let reg = self.tmp(Some(value))?;
        self.put(address, reg)?;
        self.l.scratch.truncate(mark);
        Ok(())
    }
    pub(super) fn copy_words(&mut self, dst: u32, src: u32, words: usize) -> Result<()> {
        self.l.scratch.clear();
        for i in 0..words as u32 {
            let value = self.word(src + i * 4)?;
            self.put(dst + i * 4, value)?;
            self.l.scratch.clear();
        }
        Ok(())
    }
    pub(super) fn rotate32(&mut self, dst: u32, src: u32, n: u32) -> Result<()> {
        let mark = self.l.scratch.len();
        let work = self.tmp(None)?;
        self.imm(Shift::SRL, dst, src, n)?;
        self.imm(Shift::SLL, work, src, 32 - n)?;
        self.op(Alu::OR, dst, dst, work);
        self.l.scratch.truncate(mark);
        Ok(())
    }
    pub(super) fn routine(
        &mut self,
        key: u32,
        body: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let (entry, return_cell) = if let Some(&routine) = self.routines.get(&key) {
            routine
        } else {
            ensure!(self.routines.len() < 128, "too many native crypto routines");
            let return_cell = self.layout.fluent.as_ref().unwrap().crypto.base
                + 15872
                + self.routines.len() as u32 * 4;
            let skip = self.l.branch(Branch::BEQ, 0, 0);
            let entry = self.l.exe.program.len();
            self.routines.insert(key, (entry, return_cell));
            self.l.scratch.clear();
            body(self)?;
            self.l.scratch.clear();
            let ret = self.word(return_cell)?;
            self.jalr(ret);
            self.l.patch_branch(skip, self.l.exe.program.len())?;
            (entry, return_cell)
        };
        self.l.scratch.clear();
        let ret = self.tmp(None)?;
        let high = self.l.exe.program.len();
        self.l.emit(Instruction::from_usize(
            Rv32JalLuiOpcode::LUI.global_opcode(),
            [ret as usize, 0, 0, 1, 0, 1],
        ));
        let low = self.l.exe.program.len();
        self.l.emit(Instruction::from_usize(
            Alu::OR.global_opcode(),
            [ret as usize, ret as usize, 0, 1, 0],
        ));
        self.put(return_cell, ret)?;
        let jump = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(jump, entry)?;
        let return_pc = self.l.exe.program.pc_base + self.l.exe.program.len() as u32 * 4;
        self.l.exe.program.instructions_and_debug_infos[high]
            .as_mut()
            .unwrap()
            .0
            .c = F::new(return_pc >> 12);
        self.l.exe.program.instructions_and_debug_infos[low]
            .as_mut()
            .unwrap()
            .0
            .c = F::new(return_pc & 0xfff);
        self.l.scratch.clear();
        self.l.check_capacity()
    }
}
