//! Constrained radix-2^16 arithmetic. Each multiply/add accumulator fits in a u32.
//! Public prime constants select Montgomery arithmetic; no guest arithmetic is evaluated on the host.
use super::*;
use crate::syscall::crypto_params::Prime;
use num_bigint::BigUint;
use num_traits::{One, ToPrimitive};
use openvm_rv32im_transpiler::MulOpcode;

impl General {
    pub(super) fn limb_difference(&mut self, a: u32, b: u32, n: usize) -> Result<u32> {
        self.l.scratch.clear();
        let out = self.tmp(None)?;
        self.op(Alu::ADD, out, 0, 0);
        let keep = self.l.scratch.len();
        for i in 0..n as u32 {
            let x = self.word(a + i * 4)?;
            let y = self.word(b + i * 4)?;
            self.op(Alu::XOR, x, x, y);
            self.op(Alu::OR, out, out, x);
            self.l.scratch.truncate(keep);
        }
        Ok(out)
    }
    pub(super) fn limb_nonzero(&mut self, a: u32, n: usize) -> Result<u32> {
        self.l.scratch.clear();
        let out = self.tmp(None)?;
        self.op(Alu::ADD, out, 0, 0);
        let keep = self.l.scratch.len();
        for i in 0..n as u32 {
            let x = self.word(a + i * 4)?;
            self.op(Alu::OR, out, out, x);
            self.l.scratch.truncate(keep);
        }
        Ok(out)
    }
    pub(super) fn limb_canonical(&mut self, a: u32, n: usize) -> Result<()> {
        self.l.scratch.clear();
        let valid = self.limb_less(a, self.slot(2), n)?;
        let invalid = self.tmp(None)?;
        self.imm(Alu::XOR, invalid, valid, 1)?;
        self.fluent_halt_if(invalid, -1003)?;
        self.l.scratch.clear();
        Ok(())
    }
    pub(super) fn raw_negate(&mut self, a: u32, n: usize) -> Result<()> {
        self.l.scratch.clear();
        self.limb_sub(self.slot(2), a, a, n + 1)?;
        self.limb_reduce(a, n)
    }
    pub(super) fn slot(&self, index: u32) -> u32 {
        self.layout.fluent.as_ref().unwrap().crypto.base + 4096 + 128 * index
    }
    pub(super) fn math_control(&self) -> u32 {
        self.layout.fluent.as_ref().unwrap().crypto.base + 12000
    }
    pub(super) fn limb_const(&mut self, slot: u32, value: &BigUint, n: usize) -> Result<()> {
        self.l.scratch.clear();
        let bytes = value.to_bytes_le();
        for i in 0..n {
            let v = u32::from(*bytes.get(i * 2).unwrap_or(&0))
                | (u32::from(*bytes.get(i * 2 + 1).unwrap_or(&0)) << 8);
            self.set_word(slot + i as u32 * 4, v)?;
        }
        self.set_word(slot + n as u32 * 4, 0)
    }
    pub(super) fn math_init(&mut self, prime: Prime) -> Result<usize> {
        let n = prime.bytes() / 2;
        let p = prime.modulus();
        let radix = BigUint::one() << (n * 16);
        self.limb_const(self.slot(2), &p, n)?;
        self.limb_const(self.slot(5), &((&radix * &radix) % &p), n)?;
        self.limb_const(self.slot(6), &(&radix % &p), n)?;
        self.limb_const(self.slot(7), &BigUint::one(), n)?;
        let p0 = (&p % 65536u32).to_u32().unwrap();
        let mut inverse = 1u32;
        for _ in 0..5 {
            inverse = inverse.wrapping_mul(2u32.wrapping_sub(p0.wrapping_mul(inverse)));
        }
        self.set_word(self.math_control(), inverse.wrapping_neg() & 65535)?;
        Ok(n)
    }
    pub(super) fn limb_read(&mut self, cell: u32, offset: u32, bytes: u32, dst: u32) -> Result<()> {
        self.l.scratch.clear();
        let ptr = self.word(cell)?;
        let len = self.tmp(Some(offset + bytes))?;
        self.guest_range(ptr, len)?;
        let ptr = self.physical(ptr, memory::GUEST_MEMORY_BASE + offset, false)?;
        let keep = self.l.scratch.len();
        for i in 0..bytes / 2 {
            let lo = self.tmp(None)?;
            let hi = self.tmp(None)?;
            self.l.memory_instruction(Mem::LOADBU, lo, ptr, i * 2);
            self.l.memory_instruction(Mem::LOADBU, hi, ptr, i * 2 + 1);
            self.imm(Shift::SLL, hi, hi, 8)?;
            self.op(Alu::OR, lo, lo, hi);
            self.put(dst + i * 4, lo)?;
            self.l.scratch.truncate(keep);
        }
        self.l.scratch.clear();
        self.set_word(dst + bytes * 2, 0)?;
        Ok(())
    }
    pub(super) fn limbs_to_bytes(&mut self, src: u32, dst: u32, n: usize) -> Result<()> {
        self.l.scratch.clear();
        let ptr = self.tmp(Some(dst))?;
        let keep = self.l.scratch.len();
        for i in 0..n as u32 {
            let value = self.word(src + i * 4)?;
            self.l.memory_instruction(Mem::STOREB, value, ptr, i * 2);
            let hi = self.tmp(None)?;
            self.imm(Shift::SRL, hi, value, 8)?;
            self.l.memory_instruction(Mem::STOREB, hi, ptr, i * 2 + 1);
            self.l.scratch.truncate(keep);
        }
        self.l.scratch.clear();
        Ok(())
    }
    pub(super) fn limb_less(&mut self, a: u32, b: u32, n: usize) -> Result<u32> {
        let borrow = self.tmp(None)?;
        self.op(Alu::ADD, borrow, 0, 0);
        let keep = self.l.scratch.len();
        for i in 0..n as u32 {
            let x = self.word(a + i * 4)?;
            let y = self.word(b + i * 4)?;
            self.op(Alu::ADD, y, y, borrow);
            self.op(Lt::SLTU, borrow, x, y);
            self.l.scratch.truncate(keep);
        }
        Ok(borrow)
    }
    pub(super) fn limb_sub(&mut self, a: u32, b: u32, out: u32, n: usize) -> Result<u32> {
        let borrow = self.tmp(None)?;
        self.op(Alu::ADD, borrow, 0, 0);
        let keep = self.l.scratch.len();
        for i in 0..n as u32 {
            let x = self.word(a + i * 4)?;
            let y = self.word(b + i * 4)?;
            self.op(Alu::ADD, y, y, borrow);
            self.op(Lt::SLTU, borrow, x, y);
            self.op(Alu::SUB, x, x, y);
            self.imm(Alu::AND, x, x, 65535)?;
            self.put(out + i * 4, x)?;
            self.l.scratch.truncate(keep);
        }
        Ok(borrow)
    }
    pub(super) fn limb_add(&mut self, a: u32, b: u32, out: u32, n: usize) -> Result<()> {
        self.l.scratch.clear();
        let carry = self.tmp(None)?;
        self.op(Alu::ADD, carry, 0, 0);
        let keep = self.l.scratch.len();
        for i in 0..n as u32 {
            let x = self.word(a + i * 4)?;
            let y = self.word(b + i * 4)?;
            self.op(Alu::ADD, x, x, y);
            self.op(Alu::ADD, x, x, carry);
            self.imm(Shift::SRL, carry, x, 16)?;
            self.imm(Alu::AND, x, x, 65535)?;
            self.put(out + i * 4, x)?;
            self.l.scratch.truncate(keep);
        }
        self.put(out + n as u32 * 4, carry)?;
        self.l.scratch.clear();
        Ok(())
    }
    pub(super) fn limb_reduce(&mut self, value: u32, n: usize) -> Result<()> {
        self.l.scratch.clear();
        let start = self.l.exe.program.len();
        let less = self.limb_less(value, self.slot(2), n + 1)?;
        let done = self.l.branch(Branch::BNE, less, 0);
        self.l.scratch.clear();
        self.limb_sub(value, self.slot(2), value, n + 1)?;
        let again = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(again, start)?;
        self.l.patch_branch(done, self.l.exe.program.len())?;
        self.l.scratch.clear();
        Ok(())
    }
    pub(super) fn math_add(
        &mut self,
        n: usize,
        a: u32,
        b: u32,
        out: u32,
        subtract: bool,
    ) -> Result<()> {
        // Use a distinct temporary so arbitrary output aliases preserve both inputs.
        let temp = self.slot(35);
        if subtract {
            self.limb_add(a, self.slot(2), temp, n)?;
            self.limb_sub(temp, b, temp, n + 1)?;
        } else {
            self.limb_add(a, b, temp, n)?;
        }
        self.limb_reduce(temp, n)?;
        self.copy_words(out, temp, n + 1)
    }
    pub(super) fn math_mul(&mut self, n: usize, a: u32, b: u32, out: u32) -> Result<()> {
        self.copy_words(self.slot(0), a, n)?;
        self.copy_words(self.slot(1), b, n)?;
        self.routine(100 + n as u32, |g| g.montgomery(n))?;
        self.copy_words(out, self.slot(3), n + 1)
    }
    fn montgomery(&mut self, n: usize) -> Result<()> {
        let a = self.slot(0);
        let b = self.slot(1);
        let p = self.slot(2);
        let t = self.slot(4);
        for i in 0..n as u32 + 2 {
            self.set_word(t + 4 * i, 0)?;
        }
        self.set_word(self.math_control() + 8, 0)?;
        let outer = self.l.exe.program.len();
        self.l.scratch.clear();
        let i = self.word(self.math_control() + 8)?;
        let ptr = self.physical(i, b, true)?;
        let bi = self.tmp(None)?;
        self.load(bi, ptr);
        let carry = self.tmp(None)?;
        self.op(Alu::ADD, carry, 0, 0);
        let keep = self.l.scratch.len();
        for j in 0..n as u32 {
            let x = self.word(a + j * 4)?;
            let tj = self.word(t + j * 4)?;
            let sum = self.tmp(None)?;
            self.multiply(MulOpcode::MUL, sum, x, bi);
            self.op(Alu::ADD, sum, sum, tj);
            self.op(Alu::ADD, sum, sum, carry);
            self.imm(Shift::SRL, carry, sum, 16)?;
            self.imm(Alu::AND, sum, sum, 65535)?;
            self.put(t + j * 4, sum)?;
            self.l.scratch.truncate(keep);
        }
        let top = self.word(t + n as u32 * 4)?;
        self.op(Alu::ADD, top, top, carry);
        let high = self.tmp(None)?;
        self.imm(Shift::SRL, high, top, 16)?;
        self.put(t + (n as u32 + 1) * 4, high)?;
        self.imm(Alu::AND, top, top, 65535)?;
        self.put(t + n as u32 * 4, top)?;
        self.l.scratch.clear();
        let m = self.word(t)?;
        let factor = self.word(self.math_control())?;
        self.multiply(MulOpcode::MUL, m, m, factor);
        self.imm(Alu::AND, m, m, 65535)?;
        let carry = self.tmp(None)?;
        self.op(Alu::ADD, carry, 0, 0);
        let keep = self.l.scratch.len();
        for j in 0..n as u32 {
            let pj = self.word(p + j * 4)?;
            let tj = self.word(t + j * 4)?;
            let sum = self.tmp(None)?;
            self.multiply(MulOpcode::MUL, sum, m, pj);
            self.op(Alu::ADD, sum, sum, tj);
            self.op(Alu::ADD, sum, sum, carry);
            self.imm(Shift::SRL, carry, sum, 16)?;
            if j != 0 {
                self.imm(Alu::AND, sum, sum, 65535)?;
                self.put(t + (j - 1) * 4, sum)?;
            }
            self.l.scratch.truncate(keep);
        }
        let top = self.word(t + n as u32 * 4)?;
        self.op(Alu::ADD, top, top, carry);
        let high = self.word(t + (n as u32 + 1) * 4)?;
        self.imm(Shift::SRL, carry, top, 16)?;
        self.op(Alu::ADD, high, high, carry);
        self.put(t + n as u32 * 4, high)?;
        self.imm(Alu::AND, top, top, 65535)?;
        self.put(t + (n as u32 - 1) * 4, top)?;
        self.l.scratch.clear();
        let i = self.word(self.math_control() + 8)?;
        self.imm(Alu::ADD, i, i, 1)?;
        self.put(self.math_control() + 8, i)?;
        let bound = self.tmp(Some(n as u32))?;
        let again = self.l.branch(Branch::BNE, i, bound);
        self.l.patch_branch(again, outer)?;
        self.limb_reduce(t, n)?;
        self.copy_words(self.slot(3), t, n + 1)
    }
    pub(super) fn math_encode(&mut self, n: usize, value: u32) -> Result<()> {
        self.limb_reduce(value, n)?;
        self.math_mul(n, value, self.slot(5), value)
    }
    pub(super) fn math_decode(&mut self, n: usize, value: u32) -> Result<()> {
        self.math_mul(n, value, self.slot(7), value)
    }
    fn coefficient_half(&mut self, value: u32, n: usize) -> Result<()> {
        self.l.scratch.clear();
        let low = self.word(value)?;
        let odd = self.tmp(None)?;
        self.imm(Alu::AND, odd, low, 1)?;
        let even = self.l.branch(Branch::BEQ, odd, 0);
        self.limb_add(value, self.slot(2), value, n)?;
        self.l.patch_branch(even, self.l.exe.program.len())?;
        self.limb_shift_right(value, n + 1)
    }
    pub(super) fn math_inverse(&mut self, n: usize, input: u32, out: u32) -> Result<()> {
        self.copy_words(self.slot(36), input, n + 1)?;
        self.math_decode(n, self.slot(36))?;
        self.routine(600 + n as u32, |g| {
            let u = g.slot(36);
            let v = g.slot(37);
            let x = g.slot(38);
            let y = g.slot(39);
            g.copy_words(v, g.slot(2), n + 1)?;
            g.limb_const(x, &BigUint::one(), n)?;
            g.limb_const(y, &BigUint::from(0u32), n)?;
            let nonzero = g.limb_nonzero(u, n)?;
            let zero = g.l.branch(Branch::BEQ, nonzero, 0);
            let outer = g.l.exe.program.len();
            let even_u = g.l.exe.program.len();
            g.l.scratch.clear();
            let bit = g.word(u)?;
            g.imm(Alu::AND, bit, bit, 1)?;
            let odd = g.l.branch(Branch::BNE, bit, 0);
            g.limb_shift_right(u, n)?;
            g.coefficient_half(x, n)?;
            let again = g.l.branch(Branch::BEQ, 0, 0);
            g.l.patch_branch(again, even_u)?;
            g.l.patch_branch(odd, g.l.exe.program.len())?;
            let even_v = g.l.exe.program.len();
            g.l.scratch.clear();
            let bit = g.word(v)?;
            g.imm(Alu::AND, bit, bit, 1)?;
            let odd = g.l.branch(Branch::BNE, bit, 0);
            g.limb_shift_right(v, n)?;
            g.coefficient_half(y, n)?;
            let again = g.l.branch(Branch::BEQ, 0, 0);
            g.l.patch_branch(again, even_v)?;
            g.l.patch_branch(odd, g.l.exe.program.len())?;
            let diff = g.limb_difference(u, g.slot(7), n)?;
            let found_u = g.l.branch(Branch::BEQ, diff, 0);
            let diff = g.limb_difference(v, g.slot(7), n)?;
            let found_v = g.l.branch(Branch::BEQ, diff, 0);
            g.l.scratch.clear();
            let less = g.limb_less(u, v, n)?;
            let v_larger = g.l.branch(Branch::BNE, less, 0);
            g.l.scratch.clear();
            g.limb_sub(u, v, u, n)?;
            g.math_add(n, x, y, x, true)?;
            let again = g.l.branch(Branch::BEQ, 0, 0);
            g.l.patch_branch(again, outer)?;
            g.l.patch_branch(v_larger, g.l.exe.program.len())?;
            g.l.scratch.clear();
            g.limb_sub(v, u, v, n)?;
            g.math_add(n, y, x, y, true)?;
            let again = g.l.branch(Branch::BEQ, 0, 0);
            g.l.patch_branch(again, outer)?;
            g.l.patch_branch(found_u, g.l.exe.program.len())?;
            g.copy_words(g.slot(3), x, n + 1)?;
            let end_u = g.l.branch(Branch::BEQ, 0, 0);
            g.l.patch_branch(found_v, g.l.exe.program.len())?;
            g.copy_words(g.slot(3), y, n + 1)?;
            let end_v = g.l.branch(Branch::BEQ, 0, 0);
            g.l.patch_branch(zero, g.l.exe.program.len())?;
            g.limb_const(g.slot(3), &BigUint::from(0u32), n)?;
            g.l.patch_branch(end_u, g.l.exe.program.len())?;
            g.l.patch_branch(end_v, g.l.exe.program.len())?;
            Ok(())
        })?;
        self.copy_words(out, self.slot(3), n + 1)?;
        self.math_encode(n, out)
    }
    pub(super) fn limb_shift_right(&mut self, value: u32, n: usize) -> Result<()> {
        self.l.scratch.clear();
        let carry = self.tmp(None)?;
        self.op(Alu::ADD, carry, 0, 0);
        let keep = self.l.scratch.len();
        for i in (0..n as u32).rev() {
            let x = self.word(value + i * 4)?;
            let bit = self.tmp(None)?;
            self.imm(Alu::AND, bit, x, 1)?;
            self.imm(Shift::SRL, x, x, 1)?;
            self.op(Alu::OR, x, x, carry);
            self.imm(Shift::SLL, carry, bit, 15)?;
            self.put(value + i * 4, x)?;
            self.l.scratch.truncate(keep);
        }
        self.l.scratch.clear();
        Ok(())
    }
    pub(super) fn math_pow(
        &mut self,
        n: usize,
        input: u32,
        exponent: &BigUint,
        out: u32,
    ) -> Result<()> {
        self.copy_words(self.slot(32), input, n + 1)?;
        self.limb_const(self.slot(33), exponent, n)?;
        self.routine(200 + n as u32, |g| {
            g.copy_words(g.slot(34), g.slot(6), n + 1)?;
            g.set_word(g.math_control() + 4, n as u32 * 16)?;
            let loop_pc = g.l.exe.program.len();
            g.l.scratch.clear();
            let bit = g.word(g.slot(33))?;
            g.imm(Alu::AND, bit, bit, 1)?;
            let skip = g.l.branch(Branch::BEQ, bit, 0);
            g.math_mul(n, g.slot(34), g.slot(32), g.slot(34))?;
            g.l.patch_branch(skip, g.l.exe.program.len())?;
            g.math_mul(n, g.slot(32), g.slot(32), g.slot(32))?;
            g.limb_shift_right(g.slot(33), n)?;
            let remaining = g.word(g.math_control() + 4)?;
            g.imm(Alu::SUB, remaining, remaining, 1)?;
            g.put(g.math_control() + 4, remaining)?;
            let again = g.l.branch(Branch::BNE, remaining, 0);
            g.l.patch_branch(again, loop_pc)?;
            Ok(())
        })?;
        self.copy_words(out, self.slot(34), n + 1)
    }
}
