use super::*;
use fluentbase_types::SysFuncIdx;
use openvm_rv32im_transpiler::MulOpcode;

impl General {
    fn school_product(&mut self, a: u32, b: u32, out: u32, nb: usize) -> Result<()> {
        self.routine(300 + nb as u32, |g| {
            for i in 0..16 + nb {
                g.set_word(out + i as u32 * 4, 0)?;
            }
            g.set_word(g.math_control() + 16, 0)?;
            let outer = g.l.exe.program.len();
            g.l.scratch.clear();
            let i = g.word(g.math_control() + 16)?;
            let aptr = g.physical(i, a, true)?;
            let av = g.tmp(None)?;
            g.load(av, aptr);
            let dst = g.physical(i, out, true)?;
            let src = g.tmp(Some(b))?;
            let j = g.tmp(None)?;
            let carry = g.tmp(None)?;
            g.op(Alu::ADD, j, 0, 0);
            g.op(Alu::ADD, carry, 0, 0);
            let keep = g.l.scratch.len();
            let inner = g.l.exe.program.len();
            let bv = g.tmp(None)?;
            let old = g.tmp(None)?;
            let sum = g.tmp(None)?;
            g.load(bv, src);
            g.load(old, dst);
            g.multiply(MulOpcode::MUL, sum, av, bv);
            g.op(Alu::ADD, sum, sum, old);
            g.op(Alu::ADD, sum, sum, carry);
            g.imm(Shift::SRL, carry, sum, 16)?;
            g.imm(Alu::AND, sum, sum, 65535)?;
            g.store(sum, dst);
            g.imm(Alu::ADD, src, src, 4)?;
            g.imm(Alu::ADD, dst, dst, 4)?;
            g.imm(Alu::ADD, j, j, 1)?;
            let bound = g.tmp(Some(nb as u32))?;
            let again = g.l.branch(Branch::BNE, j, bound);
            g.l.patch_branch(again, inner)?;
            g.l.scratch.truncate(keep);
            g.store(carry, dst);
            g.imm(Alu::ADD, i, i, 1)?;
            g.put(g.math_control() + 16, i)?;
            let end = g.tmp(Some(16))?;
            let again = g.l.branch(Branch::BNE, i, end);
            g.l.patch_branch(again, outer)?;
            Ok(())
        })
    }
    fn uint_remainder(&mut self, product: u32, result: u32) -> Result<()> {
        self.l.scratch.clear();
        let nonzero = self.tmp(None)?;
        self.op(Alu::ADD, nonzero, 0, 0);
        let keep = self.l.scratch.len();
        for i in 0..16 {
            let x = self.word(self.slot(2) + i * 4)?;
            self.op(Alu::OR, nonzero, nonzero, x);
            self.l.scratch.truncate(keep);
        }
        let modular = self.l.branch(Branch::BNE, nonzero, 0);
        self.copy_words(result, product, 16)?;
        let finished = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(modular, self.l.exe.program.len())?;
        for i in 0..17 {
            self.set_word(result + i * 4, 0)?;
        }
        self.set_word(self.math_control() + 20, 511)?;
        let loop_pc = self.l.exe.program.len();
        self.l.scratch.clear();
        let bit = self.word(self.math_control() + 20)?;
        let index = self.tmp(None)?;
        self.imm(Shift::SRL, index, bit, 4)?;
        let ptr = self.physical(index, product, true)?;
        let digit = self.tmp(None)?;
        self.load(digit, ptr);
        let shift = self.tmp(None)?;
        self.imm(Alu::AND, shift, bit, 15)?;
        self.op(Shift::SRL, digit, digit, shift);
        self.imm(Alu::AND, digit, digit, 1)?;
        let carry = digit;
        let keep = self.l.scratch.len();
        for i in 0..17 {
            let x = self.word(result + i * 4)?;
            self.imm(Shift::SLL, x, x, 1)?;
            self.op(Alu::OR, x, x, carry);
            self.imm(Shift::SRL, carry, x, 16)?;
            self.imm(Alu::AND, x, x, 65535)?;
            self.put(result + i * 4, x)?;
            self.l.scratch.truncate(keep);
        }
        self.l.scratch.clear();
        let less = self.limb_less(result, self.slot(2), 17)?;
        let skip = self.l.branch(Branch::BNE, less, 0);
        self.l.scratch.clear();
        self.limb_sub(result, self.slot(2), result, 17)?;
        self.l.patch_branch(skip, self.l.exe.program.len())?;
        self.l.scratch.clear();
        let bit = self.word(self.math_control() + 20)?;
        let done = self.l.branch(Branch::BEQ, bit, 0);
        self.imm(Alu::SUB, bit, bit, 1)?;
        self.put(self.math_control() + 20, bit)?;
        let again = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(again, loop_pc)?;
        self.l.patch_branch(done, self.l.exe.program.len())?;
        self.l.patch_branch(finished, self.l.exe.program.len())?;
        Ok(())
    }
    pub(super) fn uint_call(&mut self, index: SysFuncIdx) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        for i in (0..if index == SysFuncIdx::UINT256_MUL_MOD {
            3
        } else {
            4
        })
            .rev()
        {
            let p = self.pop()?;
            self.put(c + 700 + i * 4, p)?;
        }
        if index == SysFuncIdx::UINT256_MUL_MOD {
            let (fallbacks, finished) = if self.native_modular {
                self.native_secp_mul()?
            } else {
                (vec![], None)
            };
            for branch in fallbacks {
                self.l.patch_branch(branch, self.l.exe.program.len())?;
            }
            self.l.scratch.clear();
            let a = self.slot(8);
            let b = self.slot(9);
            let product = self.slot(40);
            let result = self.slot(41);
            self.limb_read(c + 700, 0, 32, a)?;
            self.limb_read(c + 704, 0, 32, b)?;
            self.limb_read(c + 708, 0, 32, self.slot(2))?;
            self.school_product(a, b, product, 16)?;
            self.uint_remainder(product, result)?;
            self.limbs_to_bytes(result, c + 11000, 16)?;
            self.crypto_write(c + 700, 32, c + 11000)?;
            if let Some(branch) = finished {
                self.l.patch_branch(branch, self.l.exe.program.len())?;
            }
        } else {
            let a = c + 8192;
            let b = c + 8256;
            let product = c + 8772;
            self.limb_read(c + 700, 0, 32, a)?;
            self.limb_read(c + 704, 0, 256, b)?;
            self.school_product(a, b, product, 128)?;
            self.limbs_to_bytes(product, c + 11000, 128)?;
            self.crypto_write(c + 708, 256, c + 11000)?;
            self.limbs_to_bytes(product + 128 * 4, c + 11000, 16)?;
            self.crypto_write(c + 712, 32, c + 11000)?;
        }
        Ok(())
    }
}
