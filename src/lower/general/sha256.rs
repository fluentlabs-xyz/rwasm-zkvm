//! SHA-256 software, including the ABI's arbitrary 64-word compression schedules.
use super::*;
use crate::syscall::crypto_params::{SHA_IV, SHA_K};

impl General {
    fn sha_sigma(&mut self, x: u32, rotations: [u32; 2], last: u32, shift: bool) -> Result<u32> {
        let out = self.tmp(None)?;
        let mark = self.l.scratch.len();
        let b = self.tmp(None)?;
        let c = self.tmp(None)?;
        self.rotate32(out, x, rotations[0])?;
        self.rotate32(b, x, rotations[1])?;
        if shift {
            self.imm(Shift::SRL, c, x, last)?;
        } else {
            self.rotate32(c, x, last)?;
        }
        self.op(Alu::XOR, out, out, b);
        self.op(Alu::XOR, out, out, c);
        self.l.scratch.truncate(mark);
        Ok(out)
    }
    pub(super) fn sha_extend(&mut self) -> Result<()> {
        self.routine(1, |g| {
            let w = g.layout.fluent.as_ref().unwrap().crypto.base + 1024;
            for i in 16..64u32 {
                g.l.scratch.clear();
                let x = g.word(w + 4 * (i - 15))?;
                let y = g.word(w + 4 * (i - 2))?;
                let s0 = g.sha_sigma(x, [7, 18], 3, true)?;
                let s1 = g.sha_sigma(y, [17, 19], 10, true)?;
                let a = g.word(w + 4 * (i - 16))?;
                let b = g.word(w + 4 * (i - 7))?;
                g.op(Alu::ADD, s0, s0, s1);
                g.op(Alu::ADD, s0, s0, a);
                g.op(Alu::ADD, s0, s0, b);
                g.put(w + 4 * i, s0)?;
            }
            Ok(())
        })
    }
    pub(super) fn sha_compress(&mut self) -> Result<()> {
        self.routine(2, |g| {
            let w = g.layout.fluent.as_ref().unwrap().crypto.base + 1024;
            let h = w + 256;
            let mut r = Vec::new();
            for i in 0..8 {
                r.push(g.word(h + 4 * i)?);
            }
            let keep = g.l.scratch.len();
            let [a, b, c, d, e, f, z, hreg]: [u32; 8] = r.clone().try_into().unwrap();
            for (i, k) in SHA_K.into_iter().enumerate() {
                let s1 = g.sha_sigma(e, [6, 11], 25, false)?;
                let ch = g.tmp(None)?;
                let work = g.tmp(None)?;
                g.op(Alu::AND, ch, e, f);
                g.imm(Alu::XOR, work, e, u32::MAX)?;
                g.op(Alu::AND, work, work, z);
                g.op(Alu::XOR, ch, ch, work);
                let wi = g.word(w + i as u32 * 4)?;
                let ki = g.tmp(Some(k))?;
                let t1 = g.tmp(None)?;
                g.op(Alu::ADD, t1, hreg, s1);
                g.op(Alu::ADD, t1, t1, ch);
                g.op(Alu::ADD, t1, t1, wi);
                g.op(Alu::ADD, t1, t1, ki);
                // Earlier intermediates are dead; preserve only working state and t1.
                g.l.scratch.retain(|v| r.contains(v) || *v == t1);
                let s0 = g.sha_sigma(a, [2, 13], 22, false)?;
                let maj = g.tmp(None)?;
                let work = g.tmp(None)?;
                g.op(Alu::AND, maj, a, b);
                g.op(Alu::AND, work, a, c);
                g.op(Alu::XOR, maj, maj, work);
                g.op(Alu::AND, work, b, c);
                g.op(Alu::XOR, maj, maj, work);
                g.op(Alu::ADD, s0, s0, maj);
                g.op(Alu::ADD, hreg, z, 0);
                g.op(Alu::ADD, z, f, 0);
                g.op(Alu::ADD, f, e, 0);
                g.op(Alu::ADD, e, d, t1);
                g.op(Alu::ADD, d, c, 0);
                g.op(Alu::ADD, c, b, 0);
                g.op(Alu::ADD, b, a, 0);
                g.op(Alu::ADD, a, t1, s0);
                g.l.scratch.truncate(keep);
            }
            for (i, r) in r.into_iter().enumerate() {
                let prev = g.word(h + i as u32 * 4)?;
                g.op(Alu::ADD, r, r, prev);
                g.put(h + i as u32 * 4, r)?;
                g.l.scratch.pop();
            }
            Ok(())
        })
    }
    pub(super) fn store_be32(&mut self, address: u32, value: u32) -> Result<()> {
        let mark = self.l.scratch.len();
        let ptr = self.tmp(Some(address))?;
        let byte = self.tmp(None)?;
        for i in 0..4 {
            self.imm(Shift::SRL, byte, value, 24 - i * 8)?;
            self.l.memory_instruction(Mem::STOREB, byte, ptr, i);
        }
        self.l.scratch.truncate(mark);
        Ok(())
    }
    pub(super) fn sha_hash(&mut self, src: u32, len: u32) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        let w = c + 1024;
        let h = w + 256;
        let block = w + 288;
        let source = w + 352;
        let remaining = w + 356;
        let original = w + 360;
        let padded = w + 364;
        let final_block = w + 368;
        let block_len = w + 372;
        self.put(source, src)?;
        self.put(remaining, len)?;
        self.put(original, len)?;
        self.l.scratch.clear();
        self.set_word(padded, 0)?;
        for (i, v) in SHA_IV.into_iter().enumerate() {
            self.set_word(h + i as u32 * 4, v)?;
        }
        let next = self.l.exe.program.len();
        for i in 0..16 {
            self.set_word(block + i * 4, 0)?;
        }
        self.set_word(final_block, 0)?;
        self.l.scratch.clear();
        let src = self.word(source)?;
        let n = self.word(remaining)?;
        let count = self.tmp(None)?;
        self.l.constant(count, 64)?;
        let cap = self.tmp(Some(64))?;
        let short = self.tmp(None)?;
        self.op(Lt::SLTU, short, n, cap);
        let full = self.l.branch(Branch::BEQ, short, 0);
        self.op(Alu::ADD, count, n, 0);
        self.l.patch_branch(full, self.l.exe.program.len())?;
        self.put(block_len, count)?;
        let advanced = self.tmp(None)?;
        self.op(Alu::ADD, advanced, src, count);
        self.put(source, advanced)?;
        self.op(Alu::SUB, n, n, count);
        self.put(remaining, n)?;
        let dst = self.tmp(Some(block))?;
        self.transfer(dst, Some(src), 0, count, false)?;
        self.l.scratch.clear();
        let count = self.word(block_len)?;
        let cap = self.tmp(Some(64))?;
        let full = self.l.branch(Branch::BEQ, count, cap);
        let flag = self.word(padded)?;
        let already = self.l.branch(Branch::BNE, flag, 0);
        let ptr = self.physical(count, block, false)?;
        let byte = self.tmp(Some(128))?;
        self.l.memory_instruction(Mem::STOREB, byte, ptr, 0);
        self.set_word(padded, 1)?;
        self.l.patch_branch(already, self.l.exe.program.len())?;
        let limit = self.tmp(Some(56))?;
        let enough = self.tmp(None)?;
        self.op(Lt::SLTU, enough, count, limit);
        let extra = self.l.branch(Branch::BEQ, enough, 0);
        self.set_word(final_block, 1)?;
        let original = self.word(original)?;
        let lo = self.tmp(None)?;
        let hi = self.tmp(None)?;
        self.imm(Shift::SLL, lo, original, 3)?;
        self.imm(Shift::SRL, hi, original, 29)?;
        self.store_be32(block + 56, hi)?;
        self.store_be32(block + 60, lo)?;
        self.l.patch_branch(extra, self.l.exe.program.len())?;
        self.l.patch_branch(full, self.l.exe.program.len())?;
        self.l.scratch.clear();
        for i in 0..16u32 {
            let value = self.tmp(None)?;
            self.op(Alu::ADD, value, 0, 0);
            let byte = self.tmp(None)?;
            let ptr = self.tmp(Some(block + i * 4))?;
            for j in 0..4 {
                self.imm(Shift::SLL, value, value, 8)?;
                self.l.memory_instruction(Mem::LOADBU, byte, ptr, j);
                self.op(Alu::OR, value, value, byte);
            }
            self.put(w + i * 4, value)?;
            self.l.scratch.clear();
        }
        self.sha_extend()?;
        self.sha_compress()?;
        let flag = self.word(final_block)?;
        let again = self.l.branch(Branch::BEQ, flag, 0);
        self.l.patch_branch(again, next)?;
        for i in 0..8u32 {
            self.l.scratch.clear();
            let word = self.word(h + 4 * i)?;
            self.store_be32(c + 640 + 4 * i, word)?;
        }
        Ok(())
    }
}
