//! i32 semantics and arithmetic traps expressed entirely as proved RV32 operations.
use anyhow::Result;
use openvm_instructions::{instruction::Instruction, LocalOpcode};
use openvm_rv32im_transpiler::{
    BaseAluOpcode as Alu, BranchEqualOpcode as Branch, DivRemOpcode, LessThanOpcode as Lt,
    MulOpcode, ShiftOpcode as Shift,
};
use rwasm::Opcode;

use super::Lowerer;

pub(crate) fn supported(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::I32Add
            | Opcode::I32Sub
            | Opcode::I32Mul
            | Opcode::I32DivS
            | Opcode::I32DivU
            | Opcode::I32RemS
            | Opcode::I32RemU
            | Opcode::I32And
            | Opcode::I32Or
            | Opcode::I32Xor
            | Opcode::I32Eqz
            | Opcode::I32Eq
            | Opcode::I32Ne
            | Opcode::I32LtS
            | Opcode::I32LtU
            | Opcode::I32GtS
            | Opcode::I32GtU
            | Opcode::I32LeS
            | Opcode::I32LeU
            | Opcode::I32GeS
            | Opcode::I32GeU
            | Opcode::I32Shl
            | Opcode::I32ShrS
            | Opcode::I32ShrU
            | Opcode::I32Rotl
            | Opcode::I32Rotr
            | Opcode::I32Clz
            | Opcode::I32Ctz
            | Opcode::I32Popcnt
            | Opcode::I32Extend8S
            | Opcode::I32Extend16S
            | Opcode::Select
    )
}

impl Lowerer {
    pub(super) fn compute(&mut self, opcode: impl LocalOpcode, dest: u32, lhs: u32, rhs: u32) {
        assert_ne!(
            dest, 0,
            "native arithmetic cannot overwrite the immutable zero register"
        );
        self.emit(Instruction::from_usize(
            opcode.global_opcode(),
            [dest as usize, lhs as usize, rhs as usize, 1, 1],
        ));
    }

    fn invert_bool(&mut self, result: u32) -> Result<()> {
        self.scratch.push(result);
        let one = self.temporary(Some(1))?;
        self.compute(Alu::XOR, result, result, one);
        Ok(())
    }

    pub(super) fn integer(&mut self, opcode: Opcode, remaining: u64) -> Result<()> {
        match opcode {
            Opcode::I32DivS | Opcode::I32DivU | Opcode::I32RemS | Opcode::I32RemU => {
                let rhs = self.pop()?;
                let lhs = self.pop()?;
                self.scratch.extend([lhs, rhs]);
                let zero = self.trap_exit(rwasm::TrapCode::IntegerDivisionByZero, remaining);
                self.trap_branch(Branch::BEQ, rhs, 0, zero);
                if opcode == Opcode::I32DivS {
                    let constant = self.temporary(Some(0x8000_0000))?;
                    let work = self.temporary(None)?;
                    self.compute(Alu::XOR, work, lhs, constant);
                    self.constant(constant, u32::MAX)?;
                    self.compute(Alu::XOR, constant, rhs, constant);
                    self.compute(Alu::OR, work, work, constant);
                    let overflow = self.trap_exit(rwasm::TrapCode::IntegerOverflow, remaining);
                    self.trap_branch(Branch::BEQ, work, 0, overflow);
                }
                let result = self.register(None)?;
                let operation = match opcode {
                    Opcode::I32DivS => DivRemOpcode::DIV,
                    Opcode::I32DivU => DivRemOpcode::DIVU,
                    Opcode::I32RemS => DivRemOpcode::REM,
                    Opcode::I32RemU => DivRemOpcode::REMU,
                    _ => unreachable!(),
                };
                self.emit(Instruction::from_usize(
                    operation.global_opcode(),
                    [result as usize, lhs as usize, rhs as usize, 1],
                ));
                self.push(result)?;
            }
            Opcode::Select => {
                let condition = self.pop()?;
                let rhs = self.pop()?;
                let lhs = self.pop()?;
                self.scratch.extend([condition, lhs, rhs]);
                let mask = self.temporary(None)?;
                let result = self.temporary(None)?;
                // Wasm selects lhs for *any* nonzero condition, including negative i32.
                self.compute(Lt::SLTU, mask, 0, condition);
                self.compute(Alu::SUB, mask, 0, mask);
                self.compute(Alu::XOR, result, lhs, rhs);
                self.compute(Alu::AND, result, result, mask);
                self.compute(Alu::XOR, result, rhs, result);
                self.push(result)?;
            }
            Opcode::I32Eqz => {
                let source = self.pop()?;
                let result = self.register(None)?;
                self.compute(Lt::SLTU, result, 0, source);
                self.invert_bool(result)?;
                self.push(result)?;
            }
            Opcode::I32Extend8S | Opcode::I32Extend16S => {
                let source = self.pop()?;
                self.scratch.push(source);
                let result = self.temporary(None)?;
                let shift = self.temporary(Some(if opcode == Opcode::I32Extend8S {
                    24
                } else {
                    16
                }))?;
                self.compute(Shift::SLL, result, source, shift);
                self.compute(Shift::SRA, result, result, shift);
                self.push(result)?;
            }
            Opcode::I32Clz | Opcode::I32Ctz | Opcode::I32Popcnt => {
                let source = self.pop()?;
                self.scratch.push(source);
                let result = self.temporary(None)?;
                let work = self.temporary(None)?;
                let constant = self.temporary(None)?;
                self.compute(Alu::ADD, result, source, 0);
                if opcode == Opcode::I32Clz {
                    // Spread the highest set bit downwards. 32 - popcnt gives clz,
                    // including clz(0) = 32, without a host-side value-dependent path.
                    for shift in [1, 2, 4, 8, 16] {
                        self.constant(constant, shift)?;
                        self.compute(Shift::SRL, work, result, constant);
                        self.compute(Alu::OR, result, result, work);
                    }
                } else if opcode == Opcode::I32Ctz {
                    // popcnt((x & -x) - 1); wrapping arithmetic also gives ctz(0) = 32.
                    self.compute(Alu::SUB, work, 0, result);
                    self.compute(Alu::AND, result, result, work);
                    self.constant(constant, 1)?;
                    self.compute(Alu::SUB, result, result, constant);
                }
                self.popcount(result, work, constant)?;
                if opcode == Opcode::I32Clz {
                    self.constant(constant, 32)?;
                    self.compute(Alu::SUB, result, constant, result);
                }
                self.push(result)?;
            }
            _ => {
                let rhs = self.pop()?;
                let lhs = self.pop()?;
                if matches!(opcode, Opcode::I32Rotl | Opcode::I32Rotr) {
                    self.scratch.extend([lhs, rhs]);
                    let result = self.temporary(None)?;
                    let neg_shift = self.temporary(None)?;
                    let other = self.temporary(None)?;
                    let (forward, reverse) = if opcode == Opcode::I32Rotl {
                        (Shift::SLL, Shift::SRL)
                    } else {
                        (Shift::SRL, Shift::SLL)
                    };
                    self.compute(Alu::SUB, neg_shift, 0, rhs);
                    // Each RV32 shift masks its count to five bits, as Wasm requires.
                    // At count zero, both shifts produce lhs and their OR is still lhs.
                    self.compute(forward, result, lhs, rhs);
                    self.compute(reverse, other, lhs, neg_shift);
                    self.compute(Alu::OR, result, result, other);
                    self.push(result)?;
                    return Ok(());
                }
                let result = self.register(None)?;
                match opcode {
                    Opcode::I32Add => self.compute(Alu::ADD, result, lhs, rhs),
                    Opcode::I32Sub => self.compute(Alu::SUB, result, lhs, rhs),
                    // The multiplication adapter shares one register address space
                    // for all operands and requires e=0 (unlike the base ALU).
                    Opcode::I32Mul => self.emit(Instruction::from_usize(
                        MulOpcode::MUL.global_opcode(),
                        [result as usize, lhs as usize, rhs as usize, 1],
                    )),
                    Opcode::I32And => self.compute(Alu::AND, result, lhs, rhs),
                    Opcode::I32Or => self.compute(Alu::OR, result, lhs, rhs),
                    Opcode::I32Xor => self.compute(Alu::XOR, result, lhs, rhs),
                    Opcode::I32Shl => self.compute(Shift::SLL, result, lhs, rhs),
                    Opcode::I32ShrS => self.compute(Shift::SRA, result, lhs, rhs),
                    Opcode::I32ShrU => self.compute(Shift::SRL, result, lhs, rhs),
                    Opcode::I32Eq | Opcode::I32Ne => {
                        self.compute(Alu::XOR, result, lhs, rhs);
                        self.compute(Lt::SLTU, result, 0, result);
                        if opcode == Opcode::I32Eq {
                            self.invert_bool(result)?;
                        }
                    }
                    Opcode::I32LtS
                    | Opcode::I32LtU
                    | Opcode::I32GtS
                    | Opcode::I32GtU
                    | Opcode::I32LeS
                    | Opcode::I32LeU
                    | Opcode::I32GeS
                    | Opcode::I32GeU => {
                        let signed = matches!(
                            opcode,
                            Opcode::I32LtS | Opcode::I32GtS | Opcode::I32LeS | Opcode::I32GeS
                        );
                        let swap = matches!(
                            opcode,
                            Opcode::I32GtS | Opcode::I32GtU | Opcode::I32LeS | Opcode::I32LeU
                        );
                        let invert = matches!(
                            opcode,
                            Opcode::I32LeS | Opcode::I32LeU | Opcode::I32GeS | Opcode::I32GeU
                        );
                        let (left, right) = if swap { (rhs, lhs) } else { (lhs, rhs) };
                        self.compute(if signed { Lt::SLT } else { Lt::SLTU }, result, left, right);
                        if invert {
                            self.invert_bool(result)?;
                        }
                    }
                    _ => unreachable!("integer lowering only accepts supported opcodes"),
                }
                self.push(result)?;
            }
        }
        Ok(())
    }

    /// SWAR population count. All operations use the existing ALU/shift AIRs;
    /// constants are loaded from committed memory, never evaluated against the input.
    fn popcount(&mut self, value: u32, work: u32, constant: u32) -> Result<()> {
        self.constant(constant, 1)?;
        self.compute(Shift::SRL, work, value, constant);
        self.constant(constant, 0x5555_5555)?;
        self.compute(Alu::AND, work, work, constant);
        self.compute(Alu::SUB, value, value, work);

        self.constant(constant, 2)?;
        self.compute(Shift::SRL, work, value, constant);
        self.constant(constant, 0x3333_3333)?;
        self.compute(Alu::AND, work, work, constant);
        self.compute(Alu::AND, value, value, constant);
        self.compute(Alu::ADD, value, value, work);

        self.constant(constant, 4)?;
        self.compute(Shift::SRL, work, value, constant);
        self.compute(Alu::ADD, value, value, work);
        self.constant(constant, 0x0f0f_0f0f)?;
        self.compute(Alu::AND, value, value, constant);
        for shift in [8, 16] {
            self.constant(constant, shift)?;
            self.compute(Shift::SRL, work, value, constant);
            self.compute(Alu::ADD, value, value, work);
        }
        self.constant(constant, 0x3f)?;
        self.compute(Alu::AND, value, value, constant);
        Ok(())
    }
}
