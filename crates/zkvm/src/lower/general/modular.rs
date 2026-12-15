//! Opt-in constrained modular acceleration. ABI bounds and general arithmetic semantics
//! are retained, including arbitrary moduli, noncanonical inputs, aliasing and zero modulus.
use super::*;
use num_traits::One;
use openvm_algebra_transpiler::Rv32ModularArithmeticOpcode as Modular;

impl General {
    pub(super) fn setup_secp_modular(&mut self) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        let p = (num_bigint::BigUint::one() << 256usize)
            - (num_bigint::BigUint::one() << 32usize)
            - 977u32;
        let bytes = p.to_bytes_le();
        for (i, chunk) in bytes.chunks_exact(4).enumerate() {
            self.l.init_word(
                c + 15360 + i as u32 * 4,
                u32::from_le_bytes(chunk.try_into().unwrap()),
            );
        }
        let dst = self.tmp(Some(c + 15424))?;
        let modulus = self.tmp(Some(c + 15360))?;
        self.l.emit(Instruction::from_usize(
            Modular::SETUP_MULDIV.global_opcode(),
            [dst as usize, modulus as usize, 0, 1, 2, 0, 0],
        ));
        let reduced = self.tmp(None)?;
        self.l.emit(Instruction::from_usize(
            Modular::SETUP_ISEQ.global_opcode(),
            [reduced as usize, modulus as usize, 0, 1, 2, 0, 0],
        ));
        self.l.scratch.clear();
        Ok(())
    }

    /// The fast path accepts only the configured modulus and canonical inputs. All
    /// reads complete before writing, preserving overlapping and unaligned buffers.
    pub(super) fn native_secp_mul(&mut self) -> Result<(Vec<usize>, Option<usize>)> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        for i in 0..3 {
            self.crypto_read(c + 700 + i * 4, 32, c + 1024 + i * 32)?;
        }
        let mut fallback = vec![];
        for i in 0..8 {
            self.l.scratch.clear();
            let m = self.word(c + 1088 + i * 4)?;
            let expected = self.word(c + 15360 + i * 4)?;
            fallback.push(self.l.branch(Branch::BNE, m, expected));
        }
        for start in [c + 1024, c + 1056] {
            fallback.extend(self.noncanonical_secp(start)?);
        }
        self.l.scratch.clear();
        let dst = self.tmp(Some(c + 1152))?;
        let a = self.tmp(Some(c + 1024))?;
        let b = self.tmp(Some(c + 1056))?;
        self.l.emit(Instruction::from_usize(
            Modular::MUL.global_opcode(),
            [dst as usize, a as usize, b as usize, 1, 2, 0, 0],
        ));
        // OpenVM modular arithmetic proves equivalence modulo p; the byte ABI requires
        // the unique canonical residue. Constrain output < p before exposing its bytes.
        // Match IntMod::assert_reduced: self-equality constrains both inputs < p.
        let reduced = self.tmp(None)?;
        self.l.emit(Instruction::from_usize(
            Modular::IS_EQ.global_opcode(),
            [reduced as usize, dst as usize, dst as usize, 1, 2, 0, 0],
        ));
        self.crypto_write(c + 700, 32, c + 1152)?;
        let finished = self.l.branch(Branch::BEQ, 0, 0);
        Ok((fallback, Some(finished)))
    }
    fn noncanonical_secp(&mut self, start: u32) -> Result<Vec<usize>> {
        let mut bad = vec![];
        self.l.scratch.clear();
        let diff = self.tmp(None)?;
        self.op(Alu::ADD, diff, 0, 0);
        let keep = self.l.scratch.len();
        for i in 2..8 {
            let word = self.word(start + i * 4)?;
            self.imm(Alu::XOR, word, word, u32::MAX)?;
            self.op(Alu::OR, diff, diff, word);
            self.l.scratch.truncate(keep);
        }
        // Any smaller upper word proves canonicality because p has all-one upper limbs.
        let canonical = self.l.branch(Branch::BNE, diff, 0);
        let high = self.word(start + 4)?;
        let bound = self.tmp(Some(0xffff_fffe))?;
        let less = self.tmp(None)?;
        self.op(Lt::SLTU, less, high, bound);
        let canonical_high = self.l.branch(Branch::BNE, less, 0);
        bad.push(self.l.branch(Branch::BNE, high, bound));
        let low = self.word(start)?;
        let bound = self.tmp(Some(0xffff_fc2f))?;
        self.op(Lt::SLTU, less, low, bound);
        bad.push(self.l.branch(Branch::BEQ, less, 0));
        self.l.patch_branch(canonical, self.l.exe.program.len())?;
        self.l
            .patch_branch(canonical_high, self.l.exe.program.len())?;
        Ok(bad)
    }
}
