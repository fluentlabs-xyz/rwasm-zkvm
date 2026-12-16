use super::*;
use crate::syscall::crypto_params::{curve_params, Prime};
use fluentbase_types::{ExitCode, SysFuncIdx};
use num_bigint::BigUint;
use num_traits::{One, Zero};

impl General {
    pub(super) fn curve_call(&mut self, id: SysFuncIdx) -> Result<()> {
        let (prime, decompress, double) = curve_params(id).context("unsupported curve syscall")?;
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        if !double {
            let second = self.pop()?;
            self.put(c + 704, second)?;
        }
        let first = self.pop()?;
        self.put(c + 700, first)?;
        if self.native_ecc && matches!(prime, Prime::Secp256k1) && !decompress {
            return self.native_curve_arithmetic(double);
        }
        let n = self.math_init(prime)?;
        if decompress {
            self.curve_decompress(prime, n)?;
        } else {
            self.curve_arithmetic(prime, n, double)?;
        }
        Ok(())
    }
    fn curve_arithmetic(&mut self, prime: Prime, n: usize, double: bool) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        let width = prime.bytes() as u32;
        // Each complete input point is checked/read before inspecting any coordinate.
        self.crypto_read(c + 700, width * 2, c + 1024)?;
        self.limb_read(c + 700, 0, width, self.slot(8))?;
        self.limb_read(c + 700, width, width, self.slot(9))?;
        if double {
            self.copy_words(self.slot(10), self.slot(8), n + 1)?;
            self.copy_words(self.slot(11), self.slot(9), n + 1)?;
        } else {
            self.crypto_read(c + 704, width * 2, c + 1024)?;
            self.limb_read(c + 704, 0, width, self.slot(10))?;
            self.limb_read(c + 704, width, width, self.slot(11))?;
        }
        if !matches!(prime, Prime::Ed25519) {
            if !double {
                let diff = self.limb_difference(self.slot(8), self.slot(10), n)?;
                self.put(c + 728, diff)?;
                let diff = self.limb_difference(self.slot(9), self.slot(11), n)?;
                let other = self.word(c + 728)?;
                self.op(Alu::OR, diff, diff, other);
                let equal = self.tmp(None)?;
                self.op(Lt::SLTU, equal, 0, diff);
                self.imm(Alu::XOR, equal, equal, 1)?;
                self.fluent_halt_if(equal, -1003)?;
            }
            for i in 8..12 {
                self.limb_canonical(self.slot(i), n)?;
            }
        }
        for i in 8..12 {
            self.math_encode(n, self.slot(i))?;
        }
        if matches!(prime, Prime::Ed25519) {
            self.math_mul(n, self.slot(8), self.slot(11), self.slot(12))?;
            self.math_mul(n, self.slot(9), self.slot(10), self.slot(13))?;
            self.math_add(n, self.slot(12), self.slot(13), self.slot(14), false)?;
            self.math_mul(n, self.slot(9), self.slot(11), self.slot(12))?;
            self.math_mul(n, self.slot(8), self.slot(10), self.slot(13))?;
            self.math_add(n, self.slot(12), self.slot(13), self.slot(15), false)?;
            self.math_mul(n, self.slot(8), self.slot(9), self.slot(16))?;
            self.math_mul(n, self.slot(10), self.slot(11), self.slot(17))?;
            self.math_mul(n, self.slot(16), self.slot(17), self.slot(18))?;
            self.limb_const(self.slot(20), &prime.b(), n)?;
            self.math_encode(n, self.slot(20))?;
            self.math_mul(n, self.slot(18), self.slot(20), self.slot(19))?;
            self.math_add(n, self.slot(6), self.slot(19), self.slot(21), false)?;
            self.math_add(n, self.slot(6), self.slot(19), self.slot(22), true)?;
            self.math_inverse(n, self.slot(21), self.slot(23))?;
            self.math_inverse(n, self.slot(22), self.slot(24))?;
            self.math_mul(n, self.slot(14), self.slot(23), self.slot(16))?;
            self.math_mul(n, self.slot(15), self.slot(24), self.slot(17))?;
        } else {
            if double {
                self.math_mul(n, self.slot(8), self.slot(8), self.slot(18))?;
                self.math_add(n, self.slot(18), self.slot(18), self.slot(12), false)?;
                self.math_add(n, self.slot(12), self.slot(18), self.slot(12), false)?;
                self.limb_const(self.slot(20), &prime.a(), n)?;
                self.math_encode(n, self.slot(20))?;
                self.math_add(n, self.slot(12), self.slot(20), self.slot(12), false)?;
                self.math_add(n, self.slot(9), self.slot(9), self.slot(13), false)?;
            } else {
                self.math_add(n, self.slot(11), self.slot(9), self.slot(12), true)?;
                self.math_add(n, self.slot(10), self.slot(8), self.slot(13), true)?;
            }
            self.math_inverse(n, self.slot(13), self.slot(14))?;
            self.math_mul(n, self.slot(12), self.slot(14), self.slot(15))?;
            self.math_mul(n, self.slot(15), self.slot(15), self.slot(16))?;
            self.math_add(n, self.slot(16), self.slot(8), self.slot(16), true)?;
            self.math_add(n, self.slot(16), self.slot(10), self.slot(16), true)?;
            self.math_add(n, self.slot(8), self.slot(16), self.slot(18), true)?;
            self.math_mul(n, self.slot(15), self.slot(18), self.slot(17))?;
            self.math_add(n, self.slot(17), self.slot(9), self.slot(17), true)?;
        }
        self.math_decode(n, self.slot(16))?;
        self.math_decode(n, self.slot(17))?;
        self.limbs_to_bytes(self.slot(16), c + 11000, n)?;
        self.limbs_to_bytes(self.slot(17), c + 11000 + width, n)?;
        self.crypto_write(c + 700, width * 2, c + 11000)
    }
    fn decompression_input(&mut self, width: u32) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        self.l.scratch.clear();
        let ptr = self.word(c + 700)?;
        let effective = self.tmp(None)?;
        self.imm(Alu::ADD, effective, ptr, width)?;
        let bound = self.tmp(Some(i32::MAX as u32))?;
        let negative = self.tmp(None)?;
        self.op(Lt::SLTU, negative, bound, ptr);
        let wrapped = self.tmp(None)?;
        self.op(Lt::SLTU, wrapped, effective, ptr);
        self.imm(Alu::XOR, wrapped, wrapped, 1)?;
        self.op(Alu::AND, negative, negative, wrapped);
        self.trap_if(Branch::BNE, negative, 0, TrapCode::MemoryOutOfBounds);
        self.put(c + 720, effective)?;
        self.limb_read(c + 720, 0, width, self.slot(8))?;
        self.l.scratch.clear();
        let sign = self.word(c + 704)?;
        let one = self.tmp(Some(1))?;
        let invalid = self.tmp(None)?;
        self.op(Lt::SLTU, invalid, one, sign);
        self.fluent_halt_if(invalid, ExitCode::MalformedBuiltinParams as i32)?;
        self.copy_words(self.slot(9), self.slot(8), width as usize / 2 + 1)
    }
    fn curve_decompress(&mut self, prime: Prime, n: usize) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        let width = prime.bytes() as u32;
        let p = prime.modulus();
        self.decompression_input(width)?;
        if matches!(prime, Prime::Ed25519) {
            self.edwards_decompress(n)?;
        } else {
            let mut infinity = None;
            if matches!(prime, Prime::Bls12381) {
                self.l.scratch.clear();
                let high = self.word(self.slot(8) + (n as u32 - 1) * 4)?;
                let sign = self.tmp(None)?;
                self.imm(Shift::SRL, sign, high, 13)?;
                self.imm(Alu::AND, sign, sign, 1)?;
                let arg = self.word(c + 704)?;
                self.op(Alu::OR, sign, sign, arg);
                self.put(c + 724, sign)?;
                let flag = self.tmp(None)?;
                self.imm(Alu::AND, flag, high, 0x4000)?;
                self.imm(Alu::AND, high, high, 0x1fff)?;
                self.put(self.slot(9) + (n as u32 - 1) * 4, high)?;
                infinity = Some(self.l.branch(Branch::BNE, flag, 0));
            } else {
                self.copy_words(c + 724, c + 704, 1)?;
            }
            self.limb_canonical(self.slot(9), n)?;
            self.math_encode(n, self.slot(9))?;
            self.math_mul(n, self.slot(9), self.slot(9), self.slot(10))?;
            self.math_mul(n, self.slot(10), self.slot(9), self.slot(11))?;
            if !prime.a().is_zero() {
                self.limb_const(self.slot(14), &prime.a(), n)?;
                self.math_encode(n, self.slot(14))?;
                self.math_mul(n, self.slot(14), self.slot(9), self.slot(14))?;
                self.math_add(n, self.slot(11), self.slot(14), self.slot(11), false)?;
            }
            self.limb_const(self.slot(14), &prime.b(), n)?;
            self.math_encode(n, self.slot(14))?;
            self.math_add(n, self.slot(11), self.slot(14), self.slot(11), false)?;
            self.math_pow(n, self.slot(11), &((&p + 1u32) >> 2), self.slot(12))?;
            self.math_mul(n, self.slot(12), self.slot(12), self.slot(13))?;
            let invalid = self.limb_difference(self.slot(13), self.slot(11), n)?;
            self.fluent_halt_if(invalid, ExitCode::MalformedBuiltinParams as i32)?;
            if matches!(prime, Prime::Bls12381) {
                let value = self.limb_nonzero(self.slot(11), n)?;
                let invalid = self.tmp(None)?;
                self.op(Lt::SLTU, invalid, 0, value);
                self.imm(Alu::XOR, invalid, invalid, 1)?;
                self.fluent_halt_if(invalid, ExitCode::MalformedBuiltinParams as i32)?;
            }
            self.math_decode(n, self.slot(12))?;
            self.l.scratch.clear();
            let actual = if matches!(prime, Prime::Bls12381) {
                self.limb_sub(self.slot(2), self.slot(12), self.slot(14), n + 1)?;
                self.l.scratch.clear();
                self.limb_less(self.slot(14), self.slot(12), n)?
            } else {
                let low = self.word(self.slot(12))?;
                let bit = self.tmp(None)?;
                self.imm(Alu::AND, bit, low, 1)?;
                bit
            };
            let desired = self.word(c + 724)?;
            let correct = self.l.branch(Branch::BEQ, actual, desired);
            self.raw_negate(self.slot(12), n)?;
            self.l.patch_branch(correct, self.l.exe.program.len())?;
            if let Some(infinity) = infinity {
                let finish = self.l.branch(Branch::BEQ, 0, 0);
                self.l.patch_branch(infinity, self.l.exe.program.len())?;
                let nonzero = self.limb_nonzero(self.slot(9), n)?;
                let sign = self.word(c + 724)?;
                self.op(Alu::OR, nonzero, nonzero, sign);
                self.fluent_halt_if(nonzero, -1003)?;
                self.limb_const(self.slot(12), &BigUint::one(), n)?;
                self.l.patch_branch(finish, self.l.exe.program.len())?;
            }
        }
        self.limbs_to_bytes(self.slot(12), c + 11000, n)?;
        self.limbs_to_bytes(self.slot(8), c + 11000 + width, n)?;
        self.crypto_write(c + 700, width * 2, c + 11000)
    }
    fn edwards_decompress(&mut self, n: usize) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        let prime = Prime::Ed25519;
        let p = prime.modulus();
        self.l.scratch.clear();
        let high = self.word(self.slot(9) + (n as u32 - 1) * 4)?;
        self.imm(Alu::AND, high, high, 32767)?;
        self.put(self.slot(9) + (n as u32 - 1) * 4, high)?;
        self.math_encode(n, self.slot(9))?;
        self.math_mul(n, self.slot(9), self.slot(9), self.slot(10))?;
        self.math_add(n, self.slot(10), self.slot(6), self.slot(11), true)?;
        self.limb_const(self.slot(18), &prime.b(), n)?;
        self.math_encode(n, self.slot(18))?;
        self.math_mul(n, self.slot(10), self.slot(18), self.slot(12))?;
        self.math_add(n, self.slot(12), self.slot(6), self.slot(12), false)?;
        self.math_inverse(n, self.slot(12), self.slot(13))?;
        self.math_mul(n, self.slot(11), self.slot(13), self.slot(14))?;
        self.math_pow(n, self.slot(14), &((&p + 3u32) >> 3), self.slot(15))?;
        self.math_mul(n, self.slot(15), self.slot(15), self.slot(16))?;
        self.limb_const(self.slot(19), &BigUint::zero(), n)?;
        self.math_add(n, self.slot(19), self.slot(14), self.slot(17), true)?;
        let diff = self.limb_difference(self.slot(16), self.slot(17), n)?;
        let skip = self.l.branch(Branch::BNE, diff, 0);
        let sqrt_m1 = BigUint::parse_bytes(
            b"19681161376707505956807079304988542015446066515923890162744021073123829784752",
            10,
        )
        .unwrap();
        self.limb_const(self.slot(18), &sqrt_m1, n)?;
        self.math_encode(n, self.slot(18))?;
        self.math_mul(n, self.slot(15), self.slot(18), self.slot(15))?;
        self.l.patch_branch(skip, self.l.exe.program.len())?;
        self.math_mul(n, self.slot(15), self.slot(15), self.slot(16))?;
        let invalid = self.limb_difference(self.slot(16), self.slot(14), n)?;
        self.fluent_halt_if(invalid, ExitCode::MalformedBuiltinParams as i32)?;
        self.math_decode(n, self.slot(15))?;
        self.l.scratch.clear();
        let low = self.word(self.slot(15))?;
        let bit = self.tmp(None)?;
        self.imm(Alu::AND, bit, low, 1)?;
        let desired = self.word(c + 704)?;
        let good = self.l.branch(Branch::BEQ, bit, desired);
        self.raw_negate(self.slot(15), n)?;
        self.l.patch_branch(good, self.l.exe.program.len())?;
        self.copy_words(self.slot(12), self.slot(15), n + 1)
    }
}
