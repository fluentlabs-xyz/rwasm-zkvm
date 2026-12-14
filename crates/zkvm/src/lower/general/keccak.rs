//! Software Keccak-f[1600], constrained entirely by existing RV32 chips.
//! Private scratch holds 25 little-endian u64 lanes as pairs of u32 limbs.
use super::*;

const ROTATIONS: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];
const ROUNDS: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

impl General {
    fn rotate_lane(&mut self, lo: u32, hi: u32, shift: u32) -> Result<(u32, u32)> {
        let (lo, hi) = if shift >= 32 { (hi, lo) } else { (lo, hi) };
        let n = shift % 32;
        if n == 0 {
            return Ok((lo, hi));
        }
        let a = self.tmp(None)?;
        let b = self.tmp(None)?;
        let work = self.tmp(None)?;
        self.imm(Shift::SLL, a, lo, n)?;
        self.imm(Shift::SRL, work, hi, 32 - n)?;
        self.op(Alu::OR, a, a, work);
        self.imm(Shift::SLL, b, hi, n)?;
        self.imm(Shift::SRL, work, lo, 32 - n)?;
        self.op(Alu::OR, b, b, work);
        Ok((a, b))
    }

    pub(super) fn keccak_permutation(&mut self) -> Result<()> {
        let base = self.layout.fluent.as_ref().unwrap().crypto.base;
        if self.native_keccak {
            let pointer = self.tmp(Some(
                base + self.l.unified.map_or(0, |placed| placed.memory),
            ))?;
            self.l.emit(Instruction::from_usize(
                openvm_keccak256_transpiler::KeccakfOpcode::KECCAKF.global_opcode(),
                [pointer as usize, 0, 0, 1, 2, 0, 0],
            ));
            return Ok(());
        }
        let bbase = base + 200;
        let cbase = base + 400;
        for rc in ROUNDS {
            // theta: column parities, then A[x,y] ^= C[x-1] ^ rol(C[x+1],1).
            for x in 0..5u32 {
                self.l.scratch.clear();
                let lo = self.tmp(None)?;
                let hi = self.tmp(None)?;
                self.op(Alu::ADD, lo, 0, 0);
                self.op(Alu::ADD, hi, 0, 0);
                let keep = self.l.scratch.len();
                for y in 0..5u32 {
                    let a = self.absolute_load(base + 8 * (x + 5 * y))?;
                    let b = self.absolute_load(base + 8 * (x + 5 * y) + 4)?;
                    self.op(Alu::XOR, lo, lo, a);
                    self.op(Alu::XOR, hi, hi, b);
                    self.l.scratch.truncate(keep);
                }
                self.absolute_store(cbase + 8 * x, lo)?;
                self.absolute_store(cbase + 8 * x + 4, hi)?;
            }
            for x in 0..5u32 {
                self.l.scratch.clear();
                let next = (x + 1) % 5;
                let prev = (x + 4) % 5;
                let nlo = self.absolute_load(cbase + 8 * next)?;
                let nhi = self.absolute_load(cbase + 8 * next + 4)?;
                let (dlo, dhi) = self.rotate_lane(nlo, nhi, 1)?;
                let plo = self.absolute_load(cbase + 8 * prev)?;
                let phi = self.absolute_load(cbase + 8 * prev + 4)?;
                self.op(Alu::XOR, dlo, dlo, plo);
                self.op(Alu::XOR, dhi, dhi, phi);
                let keep = self.l.scratch.len();
                for y in 0..5u32 {
                    let address = base + 8 * (x + 5 * y);
                    let lo = self.absolute_load(address)?;
                    let hi = self.absolute_load(address + 4)?;
                    self.op(Alu::XOR, lo, lo, dlo);
                    self.op(Alu::XOR, hi, hi, dhi);
                    self.absolute_store(address, lo)?;
                    self.absolute_store(address + 4, hi)?;
                    self.l.scratch.truncate(keep);
                }
            }
            // rho/pi, into a separate array so source lanes remain intact.
            for y in 0..5u32 {
                for x in 0..5u32 {
                    self.l.scratch.clear();
                    let i = x + 5 * y;
                    let lo = self.absolute_load(base + 8 * i)?;
                    let hi = self.absolute_load(base + 8 * i + 4)?;
                    let (lo, hi) = self.rotate_lane(lo, hi, ROTATIONS[i as usize])?;
                    let target = y + 5 * ((2 * x + 3 * y) % 5);
                    self.absolute_store(bbase + 8 * target, lo)?;
                    self.absolute_store(bbase + 8 * target + 4, hi)?;
                }
            }
            // chi: each 32-bit limb is independent.
            for y in 0..5u32 {
                for x in 0..5u32 {
                    for limb in [0, 4] {
                        self.l.scratch.clear();
                        let a = self.absolute_load(bbase + 8 * (x + 5 * y) + limb)?;
                        let b = self.absolute_load(bbase + 8 * ((x + 1) % 5 + 5 * y) + limb)?;
                        let c = self.absolute_load(bbase + 8 * ((x + 2) % 5 + 5 * y) + limb)?;
                        self.imm(Alu::XOR, b, b, u32::MAX)?;
                        self.op(Alu::AND, b, b, c);
                        self.op(Alu::XOR, a, a, b);
                        self.absolute_store(base + 8 * (x + 5 * y) + limb, a)?;
                    }
                }
            }
            self.l.scratch.clear();
            let lo = self.absolute_load(base)?;
            let hi = self.absolute_load(base + 4)?;
            self.imm(Alu::XOR, lo, lo, rc as u32)?;
            self.imm(Alu::XOR, hi, hi, (rc >> 32) as u32)?;
            self.absolute_store(base, lo)?;
            self.absolute_store(base + 4, hi)?;
        }
        Ok(())
    }

    /// Source/destination are physical addresses in protected AS2 or validated guest ranges.
    /// Complete absorption precedes destination writes, including overlapping guest buffers.
    pub(super) fn keccak_hash(&mut self, src: u32, count: u32, dst: u32) -> Result<()> {
        let base = self.layout.fluent.as_ref().unwrap().crypto.base;
        let source = base + 512;
        let remaining = base + 516;
        let destination = base + 520;
        let final_block = base + 524;
        self.absolute_store(source, src)?;
        self.absolute_store(remaining, count)?;
        self.absolute_store(destination, dst)?;
        self.l.scratch.clear();
        let state = self.tmp(Some(base))?;
        let words = self.tmp(Some(50))?;
        self.transfer(state, None, 0, words, true)?;

        self.l.scratch.clear();
        let block = self.l.exe.program.len();
        let src = self.absolute_load(source)?;
        let n = self.absolute_load(remaining)?;
        let pos = self.tmp(None)?;
        self.op(Alu::ADD, pos, 0, 0);
        let rate = self.tmp(Some(136))?;
        let absorb = self.l.exe.program.len();
        let tail = self.l.branch(Branch::BEQ, n, 0);
        let full = self.l.branch(Branch::BEQ, pos, rate);
        let ptr = self.physical(pos, base, false)?;
        let a = self.tmp(None)?;
        let b = self.tmp(None)?;
        self.l.memory_instruction(Mem::LOADBU, a, ptr, 0);
        self.l.memory_instruction(Mem::LOADBU, b, src, 0);
        self.op(Alu::XOR, a, a, b);
        self.l.memory_instruction(Mem::STOREB, a, ptr, 0);
        self.imm(Alu::ADD, pos, pos, 1)?;
        self.imm(Alu::ADD, src, src, 1)?;
        self.imm(Alu::SUB, n, n, 1)?;
        let again = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(again, absorb)?;

        let finish_absorb = self.l.exe.program.len();
        self.l.patch_branch(tail, finish_absorb)?;
        self.l.patch_branch(full, finish_absorb)?;
        self.absolute_store(source, src)?;
        self.absolute_store(remaining, n)?;
        let is_full = self.l.branch(Branch::BEQ, pos, rate);
        // Ethereum Keccak domain byte 0x01, followed by final rate-byte bit 0x80.
        let ptr = self.physical(pos, base, false)?;
        let value = self.tmp(None)?;
        self.l.memory_instruction(Mem::LOADBU, value, ptr, 0);
        self.imm(Alu::XOR, value, value, 1)?;
        self.l.memory_instruction(Mem::STOREB, value, ptr, 0);
        let ptr = self.tmp(Some(base + 135))?;
        self.l.memory_instruction(Mem::LOADBU, value, ptr, 0);
        self.imm(Alu::XOR, value, value, 128)?;
        self.l.memory_instruction(Mem::STOREB, value, ptr, 0);
        let one = self.tmp(Some(1))?;
        self.absolute_store(final_block, one)?;
        let padded = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(is_full, self.l.exe.program.len())?;
        self.absolute_store(final_block, 0)?;
        self.l.patch_branch(padded, self.l.exe.program.len())?;
        self.keccak_permutation()?;
        self.l.scratch.clear();
        let last = self.absolute_load(final_block)?;
        let more = self.l.branch(Branch::BEQ, last, 0);
        self.l.patch_branch(more, block)?;
        let dst = self.absolute_load(destination)?;
        let src = self.tmp(Some(base))?;
        let bytes = self.tmp(Some(32))?;
        self.transfer(dst, Some(src), 0, bytes, false)?;
        Ok(())
    }
}
