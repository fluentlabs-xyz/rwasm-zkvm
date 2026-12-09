//! Full unkeyed BLAKE3 tree hashing, including chunk counters and root-domain compression.
use super::*;
use crate::syscall::crypto_params::SHA_IV as IV;
const PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

impl General {
    fn blake_g(&mut self, bank: u32, indices: [u32; 4], mx: usize, my: usize) -> Result<()> {
        self.l.scratch.clear();
        let work = bank + 144;
        let mut r = Vec::new();
        for i in indices {
            r.push(self.word(work + i * 4)?);
        }
        let [a, b, c, d]: [u32; 4] = r.try_into().unwrap();
        let x = self.word(bank + 32 + mx as u32 * 4)?;
        let y = self.word(bank + 32 + my as u32 * 4)?;
        let rotate = self.tmp(None)?;
        self.op(Alu::ADD, a, a, b);
        self.op(Alu::ADD, a, a, x);
        self.op(Alu::XOR, d, d, a);
        self.rotate32(rotate, d, 16)?;
        self.op(Alu::ADD, d, rotate, 0);
        self.op(Alu::ADD, c, c, d);
        self.op(Alu::XOR, b, b, c);
        self.rotate32(rotate, b, 12)?;
        self.op(Alu::ADD, b, rotate, 0);
        self.op(Alu::ADD, a, a, b);
        self.op(Alu::ADD, a, a, y);
        self.op(Alu::XOR, d, d, a);
        self.rotate32(rotate, d, 8)?;
        self.op(Alu::ADD, d, rotate, 0);
        self.op(Alu::ADD, c, c, d);
        self.op(Alu::XOR, b, b, c);
        self.rotate32(rotate, b, 7)?;
        self.op(Alu::ADD, b, rotate, 0);
        for (i, v) in indices.into_iter().zip([a, b, c, d]) {
            self.put(work + i * 4, v)?;
        }
        Ok(())
    }
    fn blake_compress(&mut self) -> Result<()> {
        self.routine(3, |g| {
            let bank = g.layout.fluent.as_ref().unwrap().crypto.base + 2048;
            let work = bank + 144;
            g.copy_words(work, bank, 8)?;
            for (i, v) in IV[..4].iter().enumerate() {
                g.set_word(work + 32 + i as u32 * 4, *v)?;
            }
            g.copy_words(work + 48, bank + 96, 1)?;
            g.set_word(work + 52, 0)?;
            g.copy_words(work + 56, bank + 100, 2)?;
            let mut schedule: Vec<usize> = (0..16).collect();
            for _ in 0..7 {
                for (i, indices) in [
                    [0, 4, 8, 12],
                    [1, 5, 9, 13],
                    [2, 6, 10, 14],
                    [3, 7, 11, 15],
                    [0, 5, 10, 15],
                    [1, 6, 11, 12],
                    [2, 7, 8, 13],
                    [3, 4, 9, 14],
                ]
                .into_iter()
                .enumerate()
                {
                    g.blake_g(bank, indices, schedule[2 * i], schedule[2 * i + 1])?;
                }
                schedule = PERM.iter().map(|&i| schedule[i]).collect();
            }
            for i in 0..8 {
                g.l.scratch.clear();
                let a = g.word(work + i * 4)?;
                let b = g.word(work + 32 + i * 4)?;
                g.op(Alu::XOR, a, a, b);
                g.put(bank + 108 + i * 4, a)?;
            }
            Ok(())
        })
    }
    fn blake_iv(&mut self, bank: u32) -> Result<()> {
        self.l.scratch.clear();
        for (i, v) in IV.into_iter().enumerate() {
            self.set_word(bank + i as u32 * 4, v)?;
        }
        Ok(())
    }
    fn blake_parent(&mut self, bank: u32) -> Result<()> {
        self.copy_words(bank + 64, bank + 108, 8)?;
        self.l.scratch.clear();
        let count = self.word(bank + 224)?;
        self.imm(Alu::SUB, count, count, 1)?;
        self.put(bank + 224, count)?;
        let src = self.tmp(None)?;
        self.imm(Shift::SLL, src, count, 5)?;
        self.imm(Alu::ADD, src, src, bank + 256)?;
        let dst = self.tmp(Some(bank + 32))?;
        let words = self.tmp(Some(8))?;
        self.transfer(dst, Some(src), 0, words, true)?;
        self.blake_iv(bank)?;
        self.set_word(bank + 96, 0)?;
        self.set_word(bank + 100, 64)?;
        self.set_word(bank + 104, 4)?;
        Ok(())
    }
    pub(super) fn blake3_hash(&mut self, src: u32, len: u32) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        let bank = c + 2048;
        self.put(bank + 208, src)?;
        self.put(bank + 212, len)?;
        self.l.scratch.clear();
        for offset in [216, 220, 224] {
            self.set_word(bank + offset, 0)?;
        }
        self.blake_iv(bank)?;
        let block = self.l.exe.program.len();
        for i in 0..16 {
            self.set_word(bank + 32 + i * 4, 0)?;
        }
        self.l.scratch.clear();
        let src = self.word(bank + 208)?;
        let n = self.word(bank + 212)?;
        let count = self.tmp(None)?;
        self.l.constant(count, 64)?;
        let cap = self.tmp(Some(64))?;
        let short = self.tmp(None)?;
        self.op(Lt::SLTU, short, n, cap);
        let full = self.l.branch(Branch::BEQ, short, 0);
        self.op(Alu::ADD, count, n, 0);
        self.l.patch_branch(full, self.l.exe.program.len())?;
        self.put(bank + 100, count)?;
        let next = self.tmp(None)?;
        self.op(Alu::ADD, next, src, count);
        self.put(bank + 208, next)?;
        self.op(Alu::SUB, n, n, count);
        self.put(bank + 212, n)?;
        let dst = self.tmp(Some(bank + 32))?;
        self.transfer(dst, Some(src), 0, count, false)?;
        self.copy_words(bank + 96, bank + 216, 1)?;
        self.set_word(bank + 104, 0)?;
        self.set_word(bank + 232, 0)?;
        self.l.scratch.clear();
        let index = self.word(bank + 220)?;
        let not_first = self.l.branch(Branch::BNE, index, 0);
        self.set_word(bank + 104, 1)?;
        self.l.patch_branch(not_first, self.l.exe.program.len())?;
        let remaining = self.word(bank + 212)?;
        let end_a = self.l.branch(Branch::BEQ, remaining, 0);
        let fifteen = self.tmp(Some(15))?;
        let not_end = self.l.branch(Branch::BNE, index, fifteen);
        self.l.patch_branch(end_a, self.l.exe.program.len())?;
        let flags = self.word(bank + 104)?;
        self.imm(Alu::OR, flags, flags, 2)?;
        self.put(bank + 104, flags)?;
        self.set_word(bank + 232, 1)?;
        self.l.patch_branch(not_end, self.l.exe.program.len())?;
        self.l.scratch.clear();
        let remaining = self.word(bank + 212)?;
        let final_chunk = self.l.branch(Branch::BEQ, remaining, 0);
        self.blake_compress()?;
        let end = self.word(bank + 232)?;
        let continuation = self.l.branch(Branch::BEQ, end, 0);
        let chunks = self.word(bank + 216)?;
        self.imm(Alu::ADD, chunks, chunks, 1)?;
        self.put(bank + 236, chunks)?;
        let carry_loop = self.l.exe.program.len();
        self.l.scratch.clear();
        let count = self.word(bank + 236)?;
        let odd = self.tmp(None)?;
        self.imm(Alu::AND, odd, count, 1)?;
        let carry_done = self.l.branch(Branch::BNE, odd, 0);
        self.imm(Shift::SRL, count, count, 1)?;
        self.put(bank + 236, count)?;
        self.blake_parent(bank)?;
        self.blake_compress()?;
        let carry_again = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(carry_again, carry_loop)?;
        self.l.patch_branch(carry_done, self.l.exe.program.len())?;
        self.l.scratch.clear();
        let stacklen = self.word(bank + 224)?;
        let dst = self.tmp(None)?;
        self.imm(Shift::SLL, dst, stacklen, 5)?;
        self.imm(Alu::ADD, dst, dst, bank + 256)?;
        self.imm(Alu::ADD, stacklen, stacklen, 1)?;
        self.put(bank + 224, stacklen)?;
        let src = self.tmp(Some(bank + 108))?;
        let words = self.tmp(Some(8))?;
        self.transfer(dst, Some(src), 0, words, true)?;
        self.l.scratch.clear();
        let chunk = self.word(bank + 216)?;
        self.imm(Alu::ADD, chunk, chunk, 1)?;
        self.put(bank + 216, chunk)?;
        self.set_word(bank + 220, 0)?;
        self.blake_iv(bank)?;
        let next = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(next, block)?;
        self.l
            .patch_branch(continuation, self.l.exe.program.len())?;
        self.copy_words(bank, bank + 108, 8)?;
        let index = self.word(bank + 220)?;
        self.imm(Alu::ADD, index, index, 1)?;
        self.put(bank + 220, index)?;
        let next = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(next, block)?;
        self.l.patch_branch(final_chunk, self.l.exe.program.len())?;
        let merge = self.l.exe.program.len();
        self.l.scratch.clear();
        let stack = self.word(bank + 224)?;
        let root = self.l.branch(Branch::BEQ, stack, 0);
        self.blake_compress()?;
        self.blake_parent(bank)?;
        let more = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(more, merge)?;
        self.l.patch_branch(root, self.l.exe.program.len())?;
        self.l.scratch.clear();
        let flags = self.word(bank + 104)?;
        self.imm(Alu::OR, flags, flags, 8)?;
        self.put(bank + 104, flags)?;
        self.set_word(bank + 96, 0)?;
        self.blake_compress()?;
        self.copy_words(c + 640, bank + 108, 8)?;
        Ok(())
    }
}
