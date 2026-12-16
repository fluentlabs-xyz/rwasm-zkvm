//! Explicit proof-target arithmetic and accelerated canonical curve imports.
use super::*;
use openvm_algebra_transpiler::Rv32ModularArithmeticOpcode as Modular;
use openvm_ecc_transpiler::Rv32WeierstrassOpcode as Ecc;
use openvm_instructions::VmOpcode;
use openvm_stark_backend::p3_field::PrimeCharacteristicRing;
use rwasm_openvm_crypto_abi::{ModularOp, COORDINATE_MODULUS, SCALAR_MODULUS};

impl General {
    fn modular_opcode(index: usize, op: Modular) -> VmOpcode {
        VmOpcode::from_usize(op.global_opcode().as_usize() + index * 8)
    }
    pub(super) fn setup_full_crypto(&mut self) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        for (i, word) in SCALAR_MODULUS.chunks_exact(4).enumerate() {
            self.l.init_word(
                c + 15392 + i as u32 * 4,
                u32::from_le_bytes(word.try_into().unwrap()),
            );
        }
        for index in 0..2 {
            for op in [
                Modular::SETUP_ADDSUB,
                Modular::SETUP_MULDIV,
                Modular::SETUP_ISEQ,
            ] {
                // Coordinate MUL/ISEQ setup was already emitted by the compatible path.
                if index == 0 && !matches!(op, Modular::SETUP_ADDSUB) {
                    continue;
                }
                self.l.scratch.clear();
                let dst = self.tmp(Some(c + 15424))?;
                let p = self.tmp(Some(c + 15360 + index as u32 * 32))?;
                self.l.emit(Instruction::from_usize(
                    Self::modular_opcode(index, op),
                    [dst as usize, p as usize, 0, 1, 2, 0, 0],
                ));
            }
        }
        // EC setup p1=(p,a=0), p2=(1,1), and 128-byte private setup destination.
        for (i, word) in COORDINATE_MODULUS.chunks_exact(4).enumerate() {
            self.l.init_word(
                c + 15456 + i as u32 * 4,
                u32::from_le_bytes(word.try_into().unwrap()),
            );
        }
        self.l.init_word(c + 15520, 1);
        self.l.init_word(c + 15552, 1);
        for op in [Ecc::SETUP_EC_ADD_NE, Ecc::SETUP_EC_DOUBLE] {
            self.l.scratch.clear();
            let dst = self.tmp(Some(c + 15584))?;
            let p1 = self.tmp(Some(c + 15456))?;
            let p2 = if matches!(op, Ecc::SETUP_EC_ADD_NE) {
                self.tmp(Some(c + 15520))?
            } else {
                0
            };
            self.l.emit(Instruction::from_usize(
                op.global_opcode(),
                [dst as usize, p1 as usize, p2 as usize, 1, 2, 0, 0],
            ));
        }
        self.l.scratch.clear();
        Ok(())
    }
    fn require_canonical(&mut self, buffer: u32, index: usize) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        let mut good = vec![];
        for i in (0..8).rev() {
            self.l.scratch.clear();
            let a = self.word(buffer + i * 4)?;
            let p = self.word(c + 15360 + index as u32 * 32 + i * 4)?;
            let less = self.tmp(None)?;
            self.op(Lt::SLTU, less, a, p);
            good.push(self.l.branch(Branch::BNE, less, 0));
            self.trap_if(Branch::BNE, a, p, TrapCode::IllegalOpcode);
        }
        self.trap_if(Branch::BEQ, 0, 0, TrapCode::IllegalOpcode);
        for at in good {
            self.l.patch_branch(at, self.l.exe.program.len())?;
        }
        self.l.scratch.clear();
        Ok(())
    }
    fn require_curve_canonical(&mut self, buffer: u32) -> Result<()> {
        // Match the chain ABI's malformed-input halt, with canonical byte encodings.
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        let mut good = vec![];
        for i in (0..8).rev() {
            self.l.scratch.clear();
            let a = self.word(buffer + i * 4)?;
            let p = self.word(c + 15360 + i * 4)?;
            let less = self.tmp(None)?;
            self.op(Lt::SLTU, less, a, p);
            good.push(self.l.branch(Branch::BNE, less, 0));
            let diff = self.tmp(None)?;
            self.op(Alu::XOR, diff, a, p);
            self.fluent_halt_if(diff, -1003)?;
        }
        let invalid = self.tmp(Some(1))?;
        self.fluent_halt_if(invalid, -1003)?;
        for at in good {
            self.l.patch_branch(at, self.l.exe.program.len())?;
        }
        self.l.scratch.clear();
        Ok(())
    }
    fn reduced_native(&mut self, index: usize, address: u32) -> Result<()> {
        self.l.scratch.clear();
        let ptr = self.tmp(Some(address))?;
        let out = self.tmp(None)?;
        self.l.emit(Instruction::from_usize(
            Self::modular_opcode(index, Modular::IS_EQ),
            [out as usize, ptr as usize, ptr as usize, 1, 2, 0, 0],
        ));
        self.l.scratch.clear();
        Ok(())
    }
    pub(super) fn native_modular_call(&mut self) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        for i in (0..5).rev() {
            let value = self.pop()?;
            self.put(c + 700 + i * 4, value)?;
        }
        self.routine(900, |g| g.native_modular_body())?;
        let result = self.word(c + 736)?;
        self.push(result)
    }
    fn native_modular_body(&mut self) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        self.l.scratch.clear();
        let index = self.word(c + 700)?;
        let one = self.tmp(Some(1))?;
        let invalid = self.tmp(None)?;
        self.op(Lt::SLTU, invalid, one, index);
        self.trap_if(Branch::BNE, invalid, 0, TrapCode::IllegalOpcode);
        self.l.scratch.clear();
        let kind = self.word(c + 704)?;
        let last = self.tmp(Some(ModularOp::Sqrt as u32))?;
        let invalid = self.tmp(None)?;
        self.op(Lt::SLTU, invalid, last, kind);
        self.trap_if(Branch::BNE, invalid, 0, TrapCode::IllegalOpcode);
        self.crypto_read(c + 712, 32, c + 1024)?;
        // Sqrt deliberately ignores right, including an out-of-range pointer.
        let kind = self.word(c + 704)?;
        let sqrt = self.tmp(Some(ModularOp::Sqrt as u32))?;
        let binary = self.l.branch(Branch::BNE, kind, sqrt);
        let mut done = vec![];
        for index in 0..2usize {
            self.l.scratch.clear();
            let actual = self.word(c + 700)?;
            let expected = self.tmp(Some(index as u32))?;
            let other = self.l.branch(Branch::BNE, actual, expected);
            self.require_canonical(c + 1024, index)?;
            self.native_sqrt_body(index)?;
            done.push(self.l.branch(Branch::BEQ, 0, 0));
            self.l.patch_branch(other, self.l.exe.program.len())?;
        }
        self.trap_if(Branch::BEQ, 0, 0, TrapCode::IllegalOpcode);
        self.l.patch_branch(binary, self.l.exe.program.len())?;
        self.l.scratch.clear();
        self.crypto_read(c + 716, 32, c + 1056)?;
        for index in 0..2usize {
            self.l.scratch.clear();
            let actual = self.word(c + 700)?;
            let expected = self.tmp(Some(index as u32))?;
            let other = self.l.branch(Branch::BNE, actual, expected);
            self.require_canonical(c + 1024, index)?;
            self.require_canonical(c + 1056, index)?;
            for (kind, opcode) in [
                (ModularOp::Add, Modular::ADD),
                (ModularOp::Sub, Modular::SUB),
                (ModularOp::Mul, Modular::MUL),
                (ModularOp::Div, Modular::DIV),
                (ModularOp::Equal, Modular::IS_EQ),
            ] {
                self.l.scratch.clear();
                let actual = self.word(c + 704)?;
                let expected = self.tmp(Some(kind as u32))?;
                let next = self.l.branch(Branch::BNE, actual, expected);
                if kind == ModularOp::Div {
                    let bits = self.tmp(None)?;
                    self.op(Alu::ADD, bits, 0, 0);
                    let keep = self.l.scratch.len();
                    for i in 0..8 {
                        let word = self.word(c + 1056 + i * 4)?;
                        self.op(Alu::OR, bits, bits, word);
                        self.l.scratch.truncate(keep);
                    }
                    self.trap_if(Branch::BEQ, bits, 0, TrapCode::IllegalOpcode);
                }
                self.l.scratch.clear();
                let a = self.tmp(Some(c + 1024))?;
                let b = self.tmp(Some(c + 1056))?;
                let dst = if kind == ModularOp::Equal {
                    self.tmp(None)?
                } else {
                    self.tmp(Some(c + 1152))?
                };
                self.l.emit(Instruction::from_usize(
                    Self::modular_opcode(index, opcode),
                    [dst as usize, a as usize, b as usize, 1, 2, 0, 0],
                ));
                if kind == ModularOp::Equal {
                    self.put(c + 736, dst)?;
                } else {
                    self.reduced_native(index, c + 1152)?;
                    self.crypto_write(c + 708, 32, c + 1152)?;
                    self.set_word(c + 736, 0)?;
                }
                done.push(self.l.branch(Branch::BEQ, 0, 0));
                self.l.patch_branch(next, self.l.exe.program.len())?;
            }
            self.trap_if(Branch::BEQ, 0, 0, TrapCode::IllegalOpcode);
            self.l.patch_branch(other, self.l.exe.program.len())?;
        }
        self.trap_if(Branch::BEQ, 0, 0, TrapCode::IllegalOpcode);
        for at in done {
            self.l.patch_branch(at, self.l.exe.program.len())?;
        }
        self.l.scratch.clear();
        Ok(())
    }
    /// Emits field arithmetic over private, aligned buffers. Intermediate values
    /// may be modularly equivalent; every value exposed to Wasm is checked reduced.
    fn sqrt_arithmetic(
        &mut self,
        index: usize,
        op: Modular,
        dst: u32,
        a: u32,
        b: u32,
    ) -> Result<()> {
        self.l.scratch.clear();
        let dst = self.tmp(Some(dst))?;
        let a = self.tmp(Some(a))?;
        let b = self.tmp(Some(b))?;
        self.l.emit(Instruction::from_usize(
            Self::modular_opcode(index, op),
            [dst as usize, a as usize, b as usize, 1, 2, 0, 0],
        ));
        self.l.scratch.clear();
        Ok(())
    }
    fn sqrt_equal(&mut self, index: usize, a: u32, b: u32) -> Result<()> {
        self.l.scratch.clear();
        let a = self.tmp(Some(a))?;
        let b = self.tmp(Some(b))?;
        let result = self.tmp(None)?;
        self.l.emit(Instruction::from_usize(
            Self::modular_opcode(index, Modular::IS_EQ),
            [result as usize, a as usize, b as usize, 1, 2, 0, 0],
        ));
        self.trap_if(Branch::BEQ, result, 0, TrapCode::IllegalOpcode);
        self.l.scratch.clear();
        Ok(())
    }
    fn sqrt_hint_words(&mut self, dst: u32, words: u32) -> Result<()> {
        use openvm_rv32im_transpiler::Rv32HintStoreOpcode;
        self.l.scratch.clear();
        let pointer = self.tmp(Some(dst))?;
        for i in 0..words {
            self.l.emit(Instruction::from_isize(
                Rv32HintStoreOpcode::HINT_STOREW.global_opcode(),
                0,
                pointer as isize,
                0,
                1,
                2,
            ));
            if i + 1 < words {
                self.imm(Alu::ADD, pointer, pointer, 4)?;
            }
        }
        self.l.scratch.clear();
        Ok(())
    }
    fn native_sqrt_body(&mut self, index: usize) -> Result<()> {
        use num_bigint::BigUint;
        use openvm_algebra_transpiler::ModularPhantom;
        use openvm_instructions::PhantomDiscriminant;
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        let p = BigUint::from_bytes_le(if index == 0 {
            &COORDINATE_MODULUS
        } else {
            &SCALAR_MODULUS
        });
        let minus_one = (&p - 1u32).to_bytes_le();
        for i in 0..8u32 {
            self.set_word(c + 1472 + i * 4, 0)?;
            self.set_word(
                c + 1440 + i * 4,
                u32::from_le_bytes(
                    minus_one[i as usize * 4..i as usize * 4 + 4]
                        .try_into()
                        .unwrap(),
                ),
            )?;
        }
        self.l.scratch.clear();
        let input = self.tmp(Some(c + 1024))?;
        self.l.emit(Instruction::phantom(
            PhantomDiscriminant(ModularPhantom::HintSqrt as u16),
            F::new(input),
            F::ZERO,
            index as u16,
        ));
        self.sqrt_hint_words(c + 1248, 1)?;
        self.sqrt_hint_words(c + 1280, 8)?;
        self.require_canonical(c + 1280, index)?;
        self.l.scratch.clear();
        let flag = self.word(c + 1248)?;
        let one = self.tmp(Some(1))?;
        let bad = self.tmp(None)?;
        self.op(Lt::SLTU, bad, one, flag);
        self.trap_if(Branch::BNE, bad, 0, TrapCode::IllegalOpcode);
        self.sqrt_arithmetic(index, Modular::MUL, c + 1344, c + 1280, c + 1280)?;
        let flag = self.word(c + 1248)?;
        let nonsquare = self.l.branch(Branch::BEQ, flag, 0);
        self.sqrt_equal(index, c + 1344, c + 1024)?;
        // The ABI chooses the even root so the observable result is deterministic.
        let low = self.word(c + 1280)?;
        let odd = self.tmp(None)?;
        self.imm(Alu::AND, odd, low, 1)?;
        let even = self.l.branch(Branch::BEQ, odd, 0);
        self.sqrt_arithmetic(index, Modular::SUB, c + 1280, c + 1472, c + 1280)?;
        self.reduced_native(index, c + 1280)?;
        self.l.patch_branch(even, self.l.exe.program.len())?;
        self.crypto_write(c + 708, 32, c + 1280)?;
        self.set_word(c + 736, 1)?;
        let done = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(nonsquare, self.l.exe.program.len())?;
        // Zero cannot be reported as a non-square: the twisted-root equation
        // alone would accept zero for both success flags.
        self.l.scratch.clear();
        let bits = self.tmp(None)?;
        self.op(Alu::ADD, bits, 0, 0);
        let keep = self.l.scratch.len();
        for i in 0..8 {
            let word = self.word(c + 1024 + i * 4)?;
            self.op(Alu::OR, bits, bits, word);
            self.l.scratch.truncate(keep);
        }
        self.trap_if(Branch::BEQ, bits, 0, TrapCode::IllegalOpcode);
        // Only the non-square path needs a nonresidue witness. Prove its Euler
        // criterion rather than trusting the phantom or its deterministic seed.
        self.l.emit(Instruction::phantom(
            PhantomDiscriminant(ModularPhantom::HintNonQr as u16),
            F::ZERO,
            F::ZERO,
            index as u16,
        ));
        self.sqrt_hint_words(c + 1504, 8)?;
        self.require_canonical(c + 1504, index)?;
        self.copy_words(c + 1408, c + 1472, 8)?;
        self.set_word(c + 1408, 1)?;
        let exponent = (&p - 1u32) >> 1usize;
        for byte in exponent.to_bytes_be() {
            for bit in (0..8).rev() {
                self.sqrt_arithmetic(index, Modular::MUL, c + 1408, c + 1408, c + 1408)?;
                if byte & (1 << bit) != 0 {
                    self.sqrt_arithmetic(index, Modular::MUL, c + 1408, c + 1408, c + 1504)?;
                }
            }
        }
        self.sqrt_equal(index, c + 1408, c + 1440)?;
        self.sqrt_arithmetic(index, Modular::MUL, c + 1376, c + 1024, c + 1504)?;
        self.sqrt_equal(index, c + 1344, c + 1376)?;
        self.crypto_write(c + 708, 32, c + 1472)?;
        self.set_word(c + 736, 0)?;
        self.l.patch_branch(done, self.l.exe.program.len())?;
        self.l.scratch.clear();
        Ok(())
    }
    pub(super) fn native_curve_arithmetic(&mut self, double: bool) -> Result<()> {
        self.routine(if double { 902 } else { 901 }, |g| {
            g.native_curve_body(double)
        })
    }
    fn native_curve_body(&mut self, double: bool) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        self.crypto_read(c + 700, 64, c + 1024)?;
        if !double {
            self.crypto_read(c + 704, 64, c + 1088)?;
        }
        for offset in if double {
            vec![1024, 1056]
        } else {
            vec![1024, 1056, 1088, 1120]
        } {
            self.require_curve_canonical(c + offset)?;
        }
        self.l.scratch.clear();
        let different = self.tmp(None)?;
        self.op(Alu::ADD, different, 0, 0);
        let keep = self.l.scratch.len();
        for i in 0..8 {
            let a = self.word(c + 1024 + if double { 32 + i * 4 } else { i * 4 })?;
            if double {
                self.op(Alu::OR, different, different, a);
            } else {
                let b = self.word(c + 1088 + i * 4)?;
                let diff = self.tmp(None)?;
                self.op(Alu::XOR, diff, a, b);
                self.op(Alu::OR, different, different, diff);
            }
            self.l.scratch.truncate(keep);
        }
        let nonzero = self.l.branch(Branch::BNE, different, 0);
        // The chain's low-level curve ABI defines inverse(0)=0. Preserve that
        // behavior, including off-curve inputs, instead of feeding zero into
        // OpenVM's nonzero-denominator instructions. Equal input points still halt.
        if !double {
            self.l.scratch.clear();
            let difference = self.tmp(None)?;
            self.op(Alu::ADD, difference, 0, 0);
            let keep = self.l.scratch.len();
            for i in 0..8 {
                let y = self.word(c + 1056 + i * 4)?;
                let v = self.word(c + 1120 + i * 4)?;
                let diff = self.tmp(None)?;
                self.op(Alu::XOR, diff, y, v);
                self.op(Alu::OR, difference, difference, diff);
                self.l.scratch.truncate(keep);
            }
            let unequal = self.l.branch(Branch::BNE, difference, 0);
            let invalid = self.tmp(Some(1))?;
            self.fluent_halt_if(invalid, -1003)?;
            self.l.patch_branch(unequal, self.l.exe.program.len())?;
        }
        for i in 0..8 {
            self.set_word(c + 1216 + i * 4, 0)?;
        }
        for (dst, left, right) in [
            (1152, 1216, 1024),
            (1152, 1152, if double { 1024 } else { 1088 }),
            (1184, 1216, 1056),
        ] {
            self.l.scratch.clear();
            let dst = self.tmp(Some(c + dst))?;
            let left = self.tmp(Some(c + left))?;
            let right = self.tmp(Some(c + right))?;
            self.l.emit(Instruction::from_usize(
                Modular::SUB.global_opcode(),
                [dst as usize, left as usize, right as usize, 1, 2, 0, 0],
            ));
        }
        let zero_done = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(nonzero, self.l.exe.program.len())?;
        self.l.scratch.clear();
        let dst = self.tmp(Some(c + 1152))?;
        let a = self.tmp(Some(c + 1024))?;
        let b = if double { 0 } else { self.tmp(Some(c + 1088))? };
        self.l.emit(Instruction::from_usize(
            if double {
                Ecc::EC_DOUBLE
            } else {
                Ecc::EC_ADD_NE
            }
            .global_opcode(),
            [dst as usize, a as usize, b as usize, 1, 2, 0, 0],
        ));
        self.l.patch_branch(zero_done, self.l.exe.program.len())?;
        self.reduced_native(0, c + 1152)?;
        self.reduced_native(0, c + 1184)?;
        self.crypto_write(c + 700, 64, c + 1152)
    }
}
