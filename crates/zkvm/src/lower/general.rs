//! Native control-flow lowering with authenticated operand/call stacks and mutable store.
//! Every canonical instruction has a fixed native block; guest control flow selects blocks.
use super::{
    integer, memory, LoweredProgram, Lowerer, LoweringStats, F, FUEL_LIMIT_HI, FUEL_LIMIT_LO,
    FUEL_UNLIMITED, INITIALIZATION_STATUS, INPUTS, METADATA_ADDRESS,
};
use crate::{
    layout::{MemoryLayout, STACK_SLOTS},
    RwasmProgram,
};
use anyhow::{bail, ensure, Context, Result};
use openvm_instructions::{
    exe::VmExe, instruction::Instruction, program::Program, LocalOpcode, SystemOpcode,
};
use openvm_rv32im_transpiler::{
    BaseAluOpcode as Alu, BranchEqualOpcode as Branch, BranchLessThanOpcode as BranchLt,
    LessThanOpcode as Lt, Rv32JalLuiOpcode, Rv32JalrOpcode, Rv32LoadStoreOpcode as Mem,
    ShiftOpcode as Shift,
};
use rwasm::{Opcode, TrapCode};
use std::collections::BTreeMap;

mod bigint;
mod blake3;
mod cache;
mod curves;
mod ecc;
mod exec;
mod fields;
mod initialization;
mod keccak;
mod modular;
mod native;
mod register_ir;
mod sha256;
mod syscall;
mod uint;

const SP: u32 = 4;
const RP: u32 = 8;
pub(crate) const FUEL_LO: u32 = 12;
pub(crate) const FUEL_HI: u32 = 16;
/// Remaining execution budget as a signed word; negative once the budget is exceeded.
pub(crate) const STEPS: u32 = 20;
/// Constant bounds of the operand stack, kept in registers so each check is one branch.
const STACK_BASE: u32 = 24;
const STACK_END: u32 = 28;
const RESERVED: [u32; 7] = [SP, RP, FUEL_LO, FUEL_HI, STEPS, STACK_BASE, STACK_END];
const TABLE_LENGTHS: u32 = 49200;
/// Locals are addressed relative to the stack pointer with the load/store displacement.
const MAX_LOCAL_BYTES: u32 = 0x1_0000;

pub(crate) fn requires(op: Opcode) -> bool {
    supported(op)
}
pub(crate) fn supported(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Br(_)
            | Opcode::BrIfEqz(_)
            | Opcode::BrIfNez(_)
            | Opcode::BrTable(_)
            | Opcode::CallInternal(_)
            | Opcode::CallIndirect(_)
            | Opcode::ReturnCallIndirect(_)
            | Opcode::ConsumeFuelStack
            | Opcode::RefFunc(_)
            | Opcode::GlobalGet(_)
            | Opcode::GlobalSet(_)
            | Opcode::MemoryGrow
            | Opcode::MemoryFill
            | Opcode::MemoryCopy
            | Opcode::MemoryInit(_)
            | Opcode::DataDrop(_)
            | Opcode::TableSize(_)
            | Opcode::TableGrow(_)
            | Opcode::TableFill(_)
            | Opcode::TableGet(_)
            | Opcode::TableSet(_)
            | Opcode::TableCopy(_, _)
            | Opcode::TableInit(_)
            | Opcode::ElemDrop(_)
            | Opcode::I32WrapI64
            | Opcode::I32Mul64
            | Opcode::I32Add64
            | Opcode::I32Sub64
            | Opcode::I32And64
            | Opcode::I32Or64
            | Opcode::I32Xor64
            | Opcode::I64Const32S(_)
            | Opcode::I64Const32U(_)
            | Opcode::I64Add128
            | Opcode::I64Sub128
            | Opcode::I64MulWideS
            | Opcode::I64MulWideU
    )
}

/// Instructions after which execution may continue somewhere other than the next instruction.
/// Every cycle in canonical control flow passes through one, so checking the execution budget
/// there (and before publishing an outcome) bounds every execution.
fn transfers_control(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Br(_)
            | Opcode::BrIfEqz(_)
            | Opcode::BrIfNez(_)
            | Opcode::BrTable(_)
            | Opcode::CallInternal(_)
            | Opcode::CallIndirect(_)
            | Opcode::ReturnCallInternal(_)
            | Opcode::ReturnCallIndirect(_)
            | Opcode::Return
    )
}

struct General {
    l: Lowerer,
    ir_plan: register_ir::Plan,
    ir_active: Option<usize>,
    ir_pcs: Vec<usize>,
    ir_fixups: Vec<(usize, usize)>,
    ir_edges: Vec<register_ir::Edge>,
    cache: Vec<cache::Entry>,
    sp_delta: i32,
    stack_high: i32,
    stack_low: i32,
    cache_enabled: bool,
    output_always_empty: bool,
    native_keccak: bool,
    native_modular: bool,
    native_ecc: bool,
    specialize_empty_output: bool,
    fixups: Vec<(usize, usize)>,
    /// `LUI`/`OR` pairs to patch with the native address of a canonical instruction.
    address_fixups: Vec<(usize, usize)>,
    pcs: Vec<usize>,
    successes: Vec<usize>,
    initialized: Vec<usize>,
    budget_exits: Vec<usize>,
    exec_yields: Vec<(usize, usize)>,
    layout: MemoryLayout,
    result_count: usize,
    fluent_finishes: Vec<usize>,
    routines: BTreeMap<u32, (usize, u32)>,
}
impl General {
    fn tmp(&mut self, value: Option<u32>) -> Result<u32> {
        self.l.temporary(value)
    }
    fn op(&mut self, op: impl LocalOpcode, dst: u32, a: u32, b: u32) {
        self.l.compute(op, dst, a, b);
    }
    /// `dst = a op value`, as one instruction whenever the constant fits an immediate operand.
    fn imm(&mut self, op: impl LocalOpcode, dst: u32, a: u32, value: u32) -> Result<()> {
        self.l.compute_imm(op, dst, a, value)
    }
    fn load(&mut self, dst: u32, ptr: u32) {
        self.l.memory_instruction(Mem::LOADW, dst, ptr, 0);
    }
    fn store(&mut self, value: u32, ptr: u32) {
        self.l.memory_instruction(Mem::STOREW, value, ptr, 0);
    }
    /// Base register and displacement of an aligned private cell. Exactly one scratch entry,
    /// the base, is appended: callers in `native.rs` rely on that shape.
    fn cell(&mut self, address: u32) -> Result<(u32, u32)> {
        if address <= 0xffff {
            return Ok((self.tmp(Some(0))?, address));
        }
        let base = self.tmp(None)?;
        self.l.emit(Instruction::from_usize(
            Rv32JalLuiOpcode::LUI.global_opcode(),
            [base as usize, 0, (address >> 12) as usize, 1, 0, 1],
        ));
        Ok((base, address & 0xfff))
    }
    fn absolute_load(&mut self, address: u32) -> Result<u32> {
        let (base, displacement) = self.cell(address)?;
        let value = self.tmp(None)?;
        self.l
            .memory_instruction(Mem::LOADW, value, base, displacement);
        Ok(value)
    }
    fn absolute_store(&mut self, address: u32, value: u32) -> Result<()> {
        let (base, displacement) = self.cell(address)?;
        self.l
            .memory_instruction(Mem::STOREW, value, base, displacement);
        Ok(())
    }
    fn trap_if(&mut self, op: impl LocalOpcode, a: u32, b: u32, trap: TrapCode) {
        let exit = self.l.trap_exit(trap, 0);
        self.l.trap_branch(op, a, b, exit);
    }
    /// Traps with the canonical `StackOverflow` unless `n` more slots fit the value stack.
    fn reserve_stack(&mut self, n: u32) -> Result<()> {
        if n as usize > STACK_SLOTS {
            self.trap_if(Branch::BEQ, 0, 0, TrapCode::StackOverflow);
        } else if n != 0 {
            let delta = if self.ir_active.is_some() {
                self.sp_delta
            } else {
                0
            };
            let limit = self.tmp(Some(
                (i64::from(self.layout.stack.base)
                    + (STACK_SLOTS as i64 - i64::from(n) - i64::from(delta)) * 4)
                    as u32,
            ))?;
            self.trap_if(BranchLt::BLTU, limit, SP, TrapCode::StackOverflow);
            self.l.scratch.pop();
        }
        Ok(())
    }
    fn push(&mut self, value: u32) -> Result<()> {
        if self.cache_enabled {
            self.cached_reserve()?;
        } else {
            self.trap_if(BranchLt::BGEU, SP, STACK_END, TrapCode::StackOverflow);
        }
        self.push_unchecked(value)
    }
    /// Push without the capacity check. Only valid directly after this block popped at least
    /// as many values as it pushes back, so the stack pointer stays at or below its old value.
    fn push_unchecked(&mut self, value: u32) -> Result<()> {
        if self.cache_enabled {
            self.cached_push(value)?;
            Ok(())
        } else {
            self.store(value, SP);
            self.imm(Alu::ADD, SP, SP, 4)
        }
    }
    fn pop(&mut self) -> Result<u32> {
        Ok(self.pop_n(1)?[0])
    }
    /// Pops `n` values with one bounds check and returns them deepest first.
    fn pop_n(&mut self, n: u32) -> Result<Vec<u32>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        if self.cache_enabled {
            self.cached_pop_check(n)?;
            let values = (0..n)
                .map(|i| self.cached_read(n - i))
                .collect::<Result<Vec<_>>>()?;
            self.cached_drop(n);
            return Ok(values);
        }
        self.imm(Alu::SUB, SP, SP, 4 * n)?;
        self.trap_if(BranchLt::BLTU, SP, STACK_BASE, TrapCode::StackOverflow);
        (0..n)
            .map(|i| {
                let value = self.tmp(None)?;
                self.l.memory_signed(Mem::LOADW, value, SP, 4 * i as i32);
                Ok(value)
            })
            .collect()
    }
    /// Displacement of the canonical local `depth` slots below the stack pointer.
    fn local(depth: u32) -> Result<i32> {
        let bytes = depth.checked_mul(4).context("local depth overflow")?;
        ensure!(
            depth != 0 && bytes <= MAX_LOCAL_BYTES,
            "local depth is outside the canonical value stack"
        );
        Ok(-(bytes as i32))
    }
    fn jump(&mut self, pc: usize) {
        let at = self.l.branch(Branch::BEQ, 0, 0);
        if self.ir_active.is_some() {
            self.ir_branch(at, pc);
        } else {
            self.fixups.push((at, pc));
        }
    }
    fn jump_if(&mut self, op: Branch, a: u32, b: u32, pc: usize) {
        let at = self.l.branch(op, a, b);
        if self.ir_active.is_some() {
            self.ir_branch(at, pc);
        } else {
            self.fixups.push((at, pc));
        }
    }
    fn jalr(&mut self, address: u32) {
        self.l.flush_steps();
        self.l.emit(Instruction::from_usize(
            Rv32JalrOpcode::JALR.global_opcode(),
            [0, address as usize, 0, 1],
        ));
    }
    /// The native address of a canonical instruction as a constant, patched once every block
    /// has been placed.
    fn native_address(&mut self, pc: usize) -> Result<u32> {
        let address = self.tmp(None)?;
        self.address_fixups.push((self.l.exe.program.len(), pc));
        self.l.emit(Instruction::from_usize(
            Rv32JalLuiOpcode::LUI.global_opcode(),
            [address as usize, 0, 0, 1, 0, 1],
        ));
        self.l.emit(Instruction::from_usize(
            Alu::OR.global_opcode(),
            [address as usize, address as usize, 0, 1, 0],
        ));
        Ok(address)
    }
    fn call(&mut self, return_pc: usize) -> Result<()> {
        let limit = self.tmp(Some(
            self.layout.calls.base + rwasm::N_MAX_RECURSION_DEPTH as u32 * 4,
        ))?;
        self.trap_if(Branch::BEQ, RP, limit, TrapCode::StackOverflow);
        self.l.scratch.pop();
        let address = self.native_address(return_pc)?;
        self.store(address, RP);
        self.imm(Alu::ADD, RP, RP, 4)
    }
    /// Fails OpenVM execution once more canonical instructions ran than the service budget.
    fn check_budget(&mut self) {
        self.budget_exits
            .push(self.l.branch(BranchLt::BLT, STEPS, 0));
    }
    /// Subtracts a charge from the 64-bit remaining fuel. Exactly one of `constant` and
    /// `register` describes the charge. Nothing changes when the charge traps.
    fn charge(&mut self, constant: Option<u32>, register: u32) -> Result<()> {
        if constant == Some(0) {
            return Ok(());
        }
        let mark = self.l.scratch.len();
        let borrow = self.tmp(None)?;
        match constant {
            Some(value) => self.imm(Lt::SLTU, borrow, FUEL_LO, value)?,
            None => self.op(Lt::SLTU, borrow, FUEL_LO, register),
        }
        let covered = self.l.branch(Branch::BEQ, borrow, 0);
        let high = self.l.branch(Branch::BNE, FUEL_HI, 0);
        // The charge exceeds the remaining fuel, whose high word is zero.
        let saturated = self.exhausted()?;
        self.l.patch_branch(high, self.l.exe.program.len())?;
        self.imm(Alu::SUB, FUEL_HI, FUEL_HI, 1)?;
        self.l.patch_branch(covered, self.l.exe.program.len())?;
        match constant {
            Some(value) => self.imm(Alu::SUB, FUEL_LO, FUEL_LO, value)?,
            None => self.op(Alu::SUB, FUEL_LO, FUEL_LO, register),
        }
        self.l.patch_branch(saturated, self.l.exe.program.len())?;
        self.l.scratch.truncate(mark);
        Ok(())
    }
    /// A charge above the remaining fuel traps with `OutOfFuel`, unless the limit is
    /// `u64::MAX`: the canonical store saturates consumption there, so the charge succeeds and
    /// leaves no fuel. Returns the branch taken in that case, to be patched past the charge.
    fn exhausted(&mut self) -> Result<usize> {
        let unlimited = self.absolute_load(FUEL_UNLIMITED)?;
        self.trap_if(Branch::BEQ, unlimited, 0, TrapCode::OutOfFuel);
        self.op(Alu::ADD, FUEL_LO, 0, 0);
        self.op(Alu::ADD, FUEL_HI, 0, 0);
        Ok(self.l.branch(Branch::BEQ, 0, 0))
    }
    /// Check `offset <= len && count <= len-offset` without any wrapping sums.
    fn range(&mut self, offset: u32, count: u32, len: u32, trap: TrapCode) -> Result<()> {
        self.trap_if(BranchLt::BLTU, len, offset, trap);
        let rest = self.tmp(None)?;
        self.op(Alu::SUB, rest, len, offset);
        self.trap_if(BranchLt::BLTU, rest, count, trap);
        self.l.scratch.pop();
        Ok(())
    }
    fn physical(&mut self, index: u32, base: u32, word: bool) -> Result<u32> {
        let ptr = self.tmp(None)?;
        if word {
            self.imm(Shift::SLL, ptr, index, 2)?;
            self.imm(Alu::ADD, ptr, ptr, base)?;
        } else {
            self.imm(Alu::ADD, ptr, index, base)?;
        }
        Ok(ptr)
    }
    // Bounds are checked by the caller. Directional copy handles overlapping ranges like memmove.
    fn transfer(
        &mut self,
        dst: u32,
        src: Option<u32>,
        value: u32,
        count: u32,
        word: bool,
    ) -> Result<()> {
        let width = if word { 4 } else { 1 };
        let step = self.tmp(Some(width))?;
        let n = self.tmp(None)?;
        self.op(Alu::ADD, n, count, 0);
        let done = self.l.branch(Branch::BEQ, n, 0);
        let backward = self.tmp(None)?;
        if let Some(src) = src {
            self.op(Lt::SLTU, backward, src, dst);
            let forward = self.l.branch(Branch::BEQ, backward, 0);
            let bytes = self.tmp(None)?;
            if word {
                self.imm(Shift::SLL, bytes, n, 2)?;
            } else {
                self.op(Alu::ADD, bytes, n, 0);
            }
            self.op(Alu::ADD, dst, dst, bytes);
            self.op(Alu::ADD, src, src, bytes);
            self.op(Alu::SUB, dst, dst, step);
            self.op(Alu::SUB, src, src, step);
            self.op(Alu::SUB, step, 0, step);
            self.l.patch_branch(forward, self.l.exe.program.len())?;
        }
        let loop_pc = self.l.exe.program.len();
        let byte = if let Some(src) = src {
            let byte = self.tmp(None)?;
            self.l
                .memory_instruction(if word { Mem::LOADW } else { Mem::LOADBU }, byte, src, 0);
            byte
        } else {
            value
        };
        self.l
            .memory_instruction(if word { Mem::STOREW } else { Mem::STOREB }, byte, dst, 0);
        self.op(Alu::ADD, dst, dst, step);
        if let Some(src) = src {
            self.op(Alu::ADD, src, src, step);
        }
        self.imm(Alu::SUB, n, n, 1)?;
        let again = self.l.branch(Branch::BNE, n, 0);
        self.l.patch_branch(again, loop_pc)?;
        self.l.patch_branch(done, self.l.exe.program.len())?;
        Ok(())
    }
    fn here(&self) -> usize {
        self.l.exe.program.len()
    }
    fn goto(&mut self, target: usize) -> Result<()> {
        let at = self.l.branch(Branch::BEQ, 0, 0);
        self.l.patch_branch(at, target)
    }
    fn advance(&mut self, pointers: &[u32], n: u32, bytes: u32) -> Result<()> {
        for &pointer in pointers {
            self.imm(Alu::ADD, pointer, pointer, bytes)?;
        }
        self.imm(Alu::SUB, n, n, bytes)
    }
    /// Copies (`src` given) or fills (with the low byte of `value`) `count` guest-visible
    /// bytes. Bounds are checked by the caller, and `dst`/`src` are clobbered. Overlapping
    /// ranges behave like memmove. When source and destination share their word alignment the
    /// bulk moves as words, sixteen bytes per iteration; otherwise four bytes per iteration.
    fn bulk(&mut self, dst: u32, src: Option<u32>, value: u32, count: u32) -> Result<()> {
        let mark = self.l.scratch.len();
        let n = self.tmp(None)?;
        let work = self.tmp(None)?;
        let data = self.tmp(None)?;
        let chunk = self.tmp(None)?;
        self.op(Alu::ADD, n, count, 0);
        let mut done = vec![self.l.branch(Branch::BEQ, n, 0)];
        let pointers: Vec<u32> = std::iter::once(dst).chain(src).collect();
        let mut unaligned_pair = None;
        if let Some(src) = src {
            // Copy backwards only when the source lies below an overlapping destination,
            // that is 0 < dst - src < n as unsigned words. Distinct regions never overlap.
            self.op(Alu::SUB, work, dst, src);
            done.push(self.l.branch(Branch::BEQ, work, 0));
            let forward = self.l.branch(BranchLt::BGEU, work, n);
            self.op(Alu::ADD, dst, dst, n);
            self.op(Alu::ADD, src, src, n);
            let backward = self.here();
            self.imm(Alu::SUB, dst, dst, 1)?;
            self.imm(Alu::SUB, src, src, 1)?;
            self.l.memory_instruction(Mem::LOADBU, data, src, 0);
            self.l.memory_instruction(Mem::STOREB, data, dst, 0);
            self.imm(Alu::SUB, n, n, 1)?;
            let again = self.l.branch(Branch::BNE, n, 0);
            self.l.patch_branch(again, backward)?;
            done.push(self.l.branch(Branch::BEQ, 0, 0));
            self.l.patch_branch(forward, self.here())?;
            // Word accesses need both pointers aligned at once.
            self.op(Alu::XOR, work, dst, src);
            self.imm(Alu::AND, work, work, 3)?;
            unaligned_pair = Some(self.l.branch(Branch::BNE, work, 0));
        } else {
            // Replicate the byte into a word.
            self.imm(Alu::AND, data, value, 0xff)?;
            self.imm(Shift::SLL, work, data, 8)?;
            self.op(Alu::OR, data, data, work);
            self.imm(Shift::SLL, work, data, 16)?;
            self.op(Alu::OR, data, data, work);
        }
        // One byte, or one word, of the transfer at displacement `at`.
        let byte = |g: &mut Self, at: u32| {
            if let Some(src) = src {
                g.l.memory_instruction(Mem::LOADBU, data, src, at);
            }
            g.l.memory_instruction(Mem::STOREB, data, dst, at);
        };
        let word = |g: &mut Self, at: u32| {
            if let Some(src) = src {
                g.l.memory_instruction(Mem::LOADW, data, src, at);
            }
            g.l.memory_instruction(Mem::STOREW, data, dst, at);
        };
        // Leading bytes until the destination is word aligned.
        let head = self.here();
        self.imm(Alu::AND, work, dst, 3)?;
        let aligned = self.l.branch(Branch::BEQ, work, 0);
        byte(self, 0);
        self.advance(&pointers, n, 1)?;
        let more = self.l.branch(Branch::BNE, n, 0);
        self.l.patch_branch(more, head)?;
        done.push(self.l.branch(Branch::BEQ, 0, 0));
        self.l.patch_branch(aligned, self.here())?;
        // Sixteen bytes per iteration, then single words.
        self.l.constant(chunk, 16)?;
        let words16 = self.here();
        let below16 = self.l.branch(BranchLt::BLTU, n, chunk);
        for i in 0..4 {
            word(self, 4 * i);
        }
        self.advance(&pointers, n, 16)?;
        self.goto(words16)?;
        self.l.patch_branch(below16, self.here())?;
        self.l.constant(chunk, 4)?;
        let words4 = self.here();
        let mut tails = vec![self.l.branch(BranchLt::BLTU, n, chunk)];
        word(self, 0);
        self.advance(&pointers, n, 4)?;
        self.goto(words4)?;
        if let Some(unaligned_pair) = unaligned_pair {
            // Differently aligned pointers: four bytes per iteration.
            self.l.patch_branch(unaligned_pair, self.here())?;
            self.l.constant(chunk, 4)?;
            let bytes4 = self.here();
            tails.push(self.l.branch(BranchLt::BLTU, n, chunk));
            for i in 0..4 {
                byte(self, i);
            }
            self.advance(&pointers, n, 4)?;
            self.goto(bytes4)?;
        }
        // At most three trailing bytes.
        for at in tails {
            self.l.patch_branch(at, self.here())?;
        }
        done.push(self.l.branch(Branch::BEQ, n, 0));
        let tail = self.here();
        byte(self, 0);
        self.advance(&pointers, n, 1)?;
        let more = self.l.branch(Branch::BNE, n, 0);
        self.l.patch_branch(more, tail)?;
        for at in done {
            self.l.patch_branch(at, self.here())?;
        }
        self.l.scratch.truncate(mark);
        Ok(())
    }
    fn finish(&mut self, trap: Option<TrapCode>) -> Result<()> {
        self.l.stack.clear();
        self.l.scratch.clear();
        // An outcome is published only for executions within the budget.
        self.check_budget();
        let result = if trap.is_none() {
            let expected = self.tmp(Some(self.layout.stack.base + self.result_count as u32 * 4))?;
            self.trap_if(Branch::BNE, SP, expected, TrapCode::IllegalOpcode);
            if self.result_count == 0 {
                0
            } else {
                self.pop()?
            }
        } else {
            0
        };
        self.l.reveal(result, 0);
        // These destinations are mutable even when their initial word is zero.
        // temporary(Some(0)) aliases the immutable zero register and cannot be used here.
        let status = self.tmp(None)?;
        self.l.constant(status, trap.map_or(0, |t| t as u32 + 1))?;
        if trap.is_some() {
            // A trap of the canonical initializer is reported as such, not as an invocation trap.
            let phase = self.absolute_load(memory::INITIALIZING)?;
            self.imm(
                Shift::SLL,
                phase,
                phase,
                INITIALIZATION_STATUS.trailing_zeros(),
            )?;
            self.op(Alu::OR, status, status, phase);
        }
        self.l.reveal(status, 4);
        self.l.scratch.clear();
        if !self.l.fuel_metering {
            for offset in [8, 12, 16, 20, 24, 28] {
                self.l.reveal(0, offset);
            }
            if self.layout.fluent.is_some() {
                self.fluent_finishes.push(self.l.branch(Branch::BEQ, 0, 0));
            } else {
                self.l.emit(Instruction {
                    opcode: SystemOpcode::TERMINATE.global_opcode(),
                    ..Default::default()
                });
            }
            return Ok(());
        }
        // Consumed fuel is the committed public limit minus the remaining fuel.
        let consumed_lo = self.tmp(None)?;
        let consumed_hi = self.tmp(None)?;
        self.l
            .memory_instruction(Mem::LOADW, consumed_lo, 0, FUEL_LIMIT_LO);
        self.l
            .memory_instruction(Mem::LOADW, consumed_hi, 0, FUEL_LIMIT_HI);
        let borrow = self.tmp(None)?;
        self.op(Lt::SLTU, borrow, consumed_lo, FUEL_LO);
        self.op(Alu::SUB, consumed_lo, consumed_lo, FUEL_LO);
        self.op(Alu::SUB, consumed_hi, consumed_hi, FUEL_HI);
        self.op(Alu::SUB, consumed_hi, consumed_hi, borrow);
        for (reg, offset) in [
            (consumed_lo, 8),
            (consumed_hi, 12),
            (FUEL_LO, 16),
            (FUEL_HI, 20),
            (0, 24),
            (0, 28),
        ] {
            self.l.reveal(reg, offset);
        }
        if self.layout.fluent.is_some() {
            self.fluent_finishes.push(self.l.branch(Branch::BEQ, 0, 0));
            return Ok(());
        }
        self.l.emit(Instruction {
            opcode: SystemOpcode::TERMINATE.global_opcode(),
            ..Default::default()
        });
        Ok(())
    }
}

pub(super) fn lower(
    program: &RwasmProgram,
    inputs: &[u32],
    fuel_limit: u64,
) -> Result<LoweredProgram> {
    lower_placed(program, inputs, fuel_limit, None)
}

pub(crate) fn lower_placed(
    program: &RwasmProgram,
    inputs: &[u32],
    fuel_limit: u64,
    placement: Option<super::UnifiedPlacement>,
) -> Result<LoweredProgram> {
    lower_configured(program, inputs, fuel_limit, placement, false, false)
}

pub(crate) fn lower_with_native_keccak(
    program: &RwasmProgram,
    inputs: &[u32],
    fuel_limit: u64,
) -> Result<LoweredProgram> {
    lower_configured(program, inputs, fuel_limit, None, true, false)
}

pub(crate) fn lower_with_native_crypto(
    program: &RwasmProgram,
    inputs: &[u32],
    fuel_limit: u64,
) -> Result<LoweredProgram> {
    lower_configured(program, inputs, fuel_limit, None, true, true)
}

fn lower_configured(
    program: &RwasmProgram,
    inputs: &[u32],
    fuel_limit: u64,
    placement: Option<super::UnifiedPlacement>,
    native_keccak: bool,
    native_modular: bool,
) -> Result<LoweredProgram> {
    ensure!(
        !program.native_crypto_imports || native_modular,
        "native crypto imports require executable_with_native_crypto"
    );
    let mut reserved = RESERVED.to_vec();
    if placement.is_some() {
        ensure!(
            !program.options.register_ir,
            "unified register IR is not enabled"
        );
        reserved.extend([super::UNIFIED_ADDRESS, super::UNIFIED_BASE]);
    }
    let mut g = General {
        ir_plan: register_ir::Plan::build(program),
        ir_active: None,
        ir_pcs: vec![0; program.module.code_section.len()],
        ir_fixups: vec![],
        ir_edges: vec![],
        l: Lowerer {
            unified: placement,
            exe: VmExe::new(Program::new_empty(placement.map_or(0, |p| p.code))),
            limits: program.limits,
            stack: Vec::new(),
            scratch: Vec::new(),
            peak: 0,
            exits: Vec::new(),
            reserved,
            fuel_metering: program.options.fuel_metering,
            constants: BTreeMap::new(),
            checked_addresses: BTreeMap::new(),
            minimum_memory: 0,
            memory_optimizations: program.options.optimize_memory,
            batch_steps: program.options.optimize_memory,
            pending_steps: 0,
            memory_slow_paths: BTreeMap::new(),
            memory_island_start: 0,
        },
        cache: Vec::new(),
        sp_delta: 0,
        stack_high: 0,
        stack_low: 0,
        cache_enabled: false,
        output_always_empty: program.options.optimize_memory && !program.can_write_output,
        specialize_empty_output: program.options.optimize_memory,
        native_modular,
        native_ecc: program.native_crypto_imports,
        native_keccak: native_keccak
            || program.continuations
            || (placement.is_some() && program.admitted),
        fixups: Vec::new(),
        address_fixups: Vec::new(),
        pcs: vec![0; program.module.code_section.len()],
        successes: Vec::new(),
        initialized: Vec::new(),
        budget_exits: Vec::new(),
        exec_yields: Vec::new(),
        layout: program.layout.clone(),
        result_count: program.result_count,
        fluent_finishes: Vec::new(),
        routines: BTreeMap::new(),
    };
    if let Some(p) = placement {
        g.l.constant(super::UNIFIED_BASE, p.memory)?;
    }
    let initial = initialization::evaluate(program, fuel_limit);
    // Everything that depends on the invocation is committed initial memory. The instructions
    // emitted below depend on the module, its entrypoint and the resource policy alone.
    g.l.invocation(
        b"rwasm-openvm/statement/general/v3\0",
        program,
        inputs,
        fuel_limit,
    )?;
    if native_modular {
        g.setup_secp_modular()?;
        if g.native_ecc {
            g.setup_full_crypto()?;
        }
    }
    g.l.init_word(memory::INITIALIZING, u32::from(initial.is_none()));
    if let Some(image) = &initial {
        image.install(&mut g);
    }
    if let (Some(context), Some(layout)) = (&program.fluent, &g.layout.fluent) {
        for (region, bytes) in [
            (layout.input, &context.input),
            (layout.return_data, &context.return_data),
        ] {
            ensure!(
                bytes.len() <= region.bytes as usize,
                "Fluentbase buffer exceeds its reserved region"
            );
            for (i, &byte) in bytes.iter().enumerate() {
                if byte != 0 {
                    g.l.exe
                        .init_memory
                        .insert((2, region.base + i as u32), byte);
                }
            }
        }
        ensure!(
            context.max_output_bytes <= layout.output.bytes,
            "Fluentbase output capacity exceeds its reserved region"
        );
        g.l.init_word(super::FLUENT_STATE, context.state);
        g.l.init_word(super::FLUENT_INPUT_BYTES, context.input.len() as u32);
        g.l.init_word(super::FLUENT_RETURN_BYTES, context.return_data.len() as u32);
        g.l.init_word(super::FLUENT_OUTPUT_CAPACITY, context.max_output_bytes);
        // Fixed-size digest of the complete context also binds semantically unused fields.
        let context_hash = crate::syscall::keccak256(&serde_json::to_vec(context)?);
        for (i, byte) in context_hash.into_iter().enumerate() {
            g.l.exe
                .init_memory
                .insert((2, METADATA_ADDRESS + 1024 + i as u32), byte);
        }
    }
    if let (Some(calls), Some(e)) = (&program.exec, g.layout.exec.clone()) {
        let tape = crate::exec::encode_calls(calls)?;
        for (i, byte) in tape.iter().copied().enumerate() {
            if byte != 0 {
                g.l.exe
                    .init_memory
                    .insert((2, e.tape.base + i as u32), byte);
            }
        }
        g.l.init_word(e.control.base, e.tape.base);
        g.l.init_word(e.control.base + 4, e.tape.base + tape.len() as u32);
    }

    // A precomputed initializer needs no source blob when the body has no init operation.
    let body = &program.module.code_section[program.module.source_pc as usize..];
    let need_data = initial.is_none()
        || !program.options.optimize_memory
        || body.iter().any(|op| matches!(op, Opcode::MemoryInit(_)));
    let need_elements = initial.is_none()
        || !program.options.optimize_memory
        || body.iter().any(|op| matches!(op, Opcode::TableInit(_)));
    for (i, &byte) in program
        .module
        .data_section
        .iter()
        .enumerate()
        .filter(|_| need_data)
    {
        if byte != 0 {
            g.l.exe
                .init_memory
                .insert((2, g.layout.data.base + i as u32), byte);
        }
    }
    for (i, value) in program
        .module
        .elem_section
        .iter()
        .enumerate()
        .filter(|_| need_elements)
    {
        for (j, byte) in value.to_le_bytes().into_iter().enumerate() {
            if byte != 0 {
                g.l.exe
                    .init_memory
                    .insert((2, g.layout.elements.base + i as u32 * 4 + j as u32), byte);
            }
        }
    }
    for (reg, value) in [
        (SP, g.layout.stack.base),
        (STACK_BASE, g.layout.stack.base),
        (STACK_END, g.layout.stack.base + STACK_SLOTS as u32 * 4),
        (RP, g.layout.calls.base),
        (
            STEPS,
            program
                .limits
                .max_execution_steps
                .wrapping_sub(initial.as_ref().map_or(0, |i| i.steps)),
        ),
    ] {
        g.l.constant(reg, value)?;
    }
    if program.options.fuel_metering {
        g.l.memory_instruction(Mem::LOADW, FUEL_LO, 0, FUEL_LIMIT_LO);
        g.l.memory_instruction(Mem::LOADW, FUEL_HI, 0, FUEL_LIMIT_HI);
    }
    if let Some(image) = &initial {
        if image.fuel != 0 {
            let lo = g.tmp(Some(image.fuel as u32))?;
            let hi = g.tmp(Some((image.fuel >> 32) as u32))?;
            g.charge64(lo, hi)?;
            g.l.scratch.clear();
        }
    }
    let enter = initial.as_ref().map(|_| g.l.branch(Branch::BEQ, 0, 0));
    let leaders = cache::leaders(program);
    for (pc, &opcode) in program.module.code_section.iter().enumerate() {
        if initial.is_some() && pc < program.module.source_pc as usize {
            continue;
        }
        g.l.memory_island(matches!(opcode, Opcode::Call(_) | Opcode::ReturnCall(_)))?;
        g.l.stack.clear();
        g.l.scratch.clear();
        let ir_node = g.ir_plan.nodes[pc]
            .as_ref()
            .map(|n| (n.region, n.height, n.entry, n.low, n.high));
        // Fallthrough pays the previous block; transfers already paid before
        // branching and enter after this flush. IR nodes inside one block can
        // share a charge just like the ordinary stack cache.
        if leaders[pc] || !cache::simple(opcode) || ir_node.is_some_and(|n| n.2) {
            g.l.flush_steps();
        }
        if ir_node.is_some() || leaders[pc] || !cache::simple(opcode) {
            g.flush_cache()?;
        }
        if leaders[pc] || !cache::simple(opcode) || ir_node.is_some_and(|n| n.2) {
            g.l.forget_facts();
        }
        g.l.minimum_memory = if pc >= program.module.source_pc as usize {
            program.memory.as_ref().map_or(0, |m| m.len()) as u64
        } else {
            0
        };
        g.pcs[pc] = g.l.exe.program.len();
        if let Some((region, height, entry, low, high)) = ir_node {
            if entry {
                g.ir_enter(pc)?;
            }
            g.ir_pcs[pc] = g.l.exe.program.len();
            g.ir_active = Some(pc);
            g.sp_delta = height;
            g.stack_low = low;
            g.stack_high = high;
            g.l.reserved
                .extend(g.ir_plan.regions[region].slots.values().copied());
        }
        g.cache_enabled =
            ir_node.is_some() || (program.options.stack_cache && cache::simple(opcode));
        g.l.check_capacity()?;
        // Defer only through linear, cached code. Every native branch flushes
        // the executed prefix, including trap edges and shared helper calls.
        g.l.count_step();
        if !cache::simple(opcode) {
            g.l.flush_steps();
        }
        if transfers_control(opcode) {
            g.check_budget();
        }
        let target = |offset: rwasm::BranchOffset| -> Result<usize> {
            let target = pc as i64 + i64::from(offset.to_i32());
            ensure!(
                target >= 0 && target < program.module.code_section.len() as i64,
                "invalid branch target"
            );
            Ok(target as usize)
        };
        match opcode {
            Opcode::Call(index) | Opcode::ReturnCall(index) => g.fluent_call(program, index)?,
            Opcode::Br(offset) => g.jump(target(offset)?),
            Opcode::BrIfEqz(offset) | Opcode::BrIfNez(offset) => {
                let condition = g.pop()?;
                g.jump_if(
                    if matches!(opcode, Opcode::BrIfEqz(_)) {
                        Branch::BEQ
                    } else {
                        Branch::BNE
                    },
                    condition,
                    0,
                    target(offset)?,
                );
            }
            Opcode::BrTable(targets) => {
                let index = g.pop()?;
                ensure!(targets > 0, "invalid empty branch table");
                ensure!(
                    pc.checked_add(2 * targets as usize)
                        .is_some_and(|end| end <= program.module.code_section.len()),
                    "branch table exceeds canonical code"
                );
                if program.options.optimize_memory && targets >= 8 {
                    // Clamp unsigned indices to the default entry. Only the
                    // compiler-owned PC table supplies destinations to JALR.
                    let last = g.tmp(Some(targets - 1))?;
                    let selected = g.l.branch(BranchLt::BLTU, index, last);
                    g.op(Alu::ADD, index, last, 0);
                    g.l.patch_branch(selected, g.l.exe.program.len())?;
                    g.imm(Shift::SLL, index, index, 3)?;
                    let base = g.tmp(Some(g.layout.pcs.base + (pc as u32 + 1) * 4))?;
                    g.op(Alu::ADD, index, index, base);
                    let address = g.tmp(None)?;
                    g.load(address, index);
                    g.jalr(address);
                } else {
                    for i in 0..targets - 1 {
                        let value = g.tmp(Some(i))?;
                        g.jump_if(Branch::BEQ, index, value, pc + 2 * i as usize + 1);
                        g.l.scratch.pop();
                    }
                    g.jump(pc + 2 * (targets - 1) as usize + 1);
                }
            }
            Opcode::ReturnCallInternal(target) => g.jump(target as usize),
            Opcode::CallInternal(target) => {
                g.call(pc + 1)?;
                g.jump(target as usize);
            }
            Opcode::Return => {
                let base = g.tmp(Some(g.layout.calls.base))?;
                let outer = g.l.branch(Branch::BEQ, RP, base);
                g.imm(Alu::SUB, RP, RP, 4)?;
                let address = g.tmp(None)?;
                g.load(address, RP);
                g.jalr(address);
                g.l.patch_branch(outer, g.l.exe.program.len())?;
                let initializing = g.absolute_load(memory::INITIALIZING)?;
                g.initialized.push(g.l.branch(Branch::BNE, initializing, 0));
                g.successes.push(g.l.branch(Branch::BEQ, 0, 0));
            }
            Opcode::SignatureCheck(signature) => g.l.signature_check(signature, 0)?,
            Opcode::StackCheck(n) => g.reserve_stack(n)?,
            Opcode::ConsumeFuel(charge) => g.charge(Some(charge), 0)?,
            Opcode::ConsumeFuelStack => {
                let charge = g.pop()?;
                g.charge(None, charge)?;
            }
            Opcode::I32Const(value) => {
                g.constant_push(value.to_bits())?;
            }
            Opcode::RefFunc(value) => {
                g.constant_push(value)?;
            }
            Opcode::LocalGet(depth) => {
                let reg = g.cached_read(depth)?;
                g.push(reg)?;
            }
            Opcode::LocalSet(depth) => {
                let reg = g.pop()?;
                g.cached_write(depth, reg)?;
            }
            Opcode::LocalTee(depth) => {
                let reg = g.cached_read(1)?;
                g.cached_write(depth, reg)?;
            }
            Opcode::Drop => {
                if g.cache_enabled {
                    g.cached_drop(1);
                } else {
                    g.imm(Alu::SUB, SP, SP, 4)?;
                }
            }
            Opcode::BulkDrop(n) => {
                if g.cache_enabled {
                    if (i64::from(g.sp_delta) - i64::from(n)).unsigned_abs() > STACK_SLOTS as u64 {
                        g.flush_cache()?;
                    }
                    g.cached_drop(n);
                } else {
                    g.imm(
                        Alu::SUB,
                        SP,
                        SP,
                        n.checked_mul(4).context("bulk drop overflow")?,
                    )?;
                }
            }
            Opcode::BulkConst(n) => {
                g.reserve_stack(n)?;
                if g.ir_active.is_some() {
                    for _ in 0..n {
                        g.cached_push(0)?;
                    }
                } else if n <= 8 {
                    for i in 0..n {
                        g.l.memory_signed(Mem::STOREW, 0, SP, 4 * i as i32);
                    }
                } else {
                    let count = g.tmp(Some(n))?;
                    let ptr = g.tmp(None)?;
                    g.op(Alu::ADD, ptr, SP, 0);
                    g.transfer(ptr, None, 0, count, true)?;
                }
                if g.ir_active.is_none() {
                    g.imm(
                        Alu::ADD,
                        SP,
                        SP,
                        n.checked_mul(4).context("bulk const overflow")?,
                    )?;
                }
            }
            Opcode::GlobalGet(index) => {
                let reg = g.absolute_load(g.layout.globals.base + index * 4)?;
                g.push(reg)?;
            }
            Opcode::GlobalSet(index) => {
                let reg = g.pop()?;
                g.absolute_store(g.layout.globals.base + index * 4, reg)?;
            }
            Opcode::Unreachable => g.trap_if(Branch::BEQ, 0, 0, TrapCode::UnreachableCodeReached),
            Opcode::Trap(trap) => g.trap_if(Branch::BEQ, 0, 0, trap),
            op if integer::supported(op) || memory::supported(op) => {
                let arity = if matches!(op, Opcode::Select) {
                    3
                } else if matches!(
                    op,
                    Opcode::I32Eqz
                        | Opcode::I32Clz
                        | Opcode::I32Ctz
                        | Opcode::I32Popcnt
                        | Opcode::I32Extend8S
                        | Opcode::I32Extend16S
                        | Opcode::I32Load(_)
                        | Opcode::I32Load8S(_)
                        | Opcode::I32Load8U(_)
                        | Opcode::I32Load16S(_)
                        | Opcode::I32Load16U(_)
                ) {
                    1
                } else if op == Opcode::MemorySize {
                    0
                } else {
                    2
                };
                // The shared i32/memory lowerings work on register aliases.
                g.l.stack = g.pop_n(arity)?;
                if integer::supported(op) {
                    let destination = g.ir_destination();
                    g.l.integer_into(op, 0, destination)?;
                } else {
                    g.l.memory(op, 0)?;
                }
                let results = std::mem::take(&mut g.l.stack);
                let fits = results.len() as u32 <= arity;
                for reg in results {
                    g.l.scratch.push(reg);
                    if fits {
                        g.push_unchecked(reg)?;
                    } else {
                        g.push(reg)?;
                    }
                }
            }
            _ => g.extended(program, pc, opcode)?,
        }
        if let Some((region, _, _, _, _)) = ir_node {
            let after = g.ir_plan.nodes[pc].as_ref().unwrap().after;
            ensure!(
                g.sp_delta == after,
                "register IR stack effect mismatch at {pc}: {opcode:?}"
            );
            if !matches!(opcode, Opcode::Br(_)) {
                let next = g.ir_plan.nodes.get(pc + 1).and_then(Option::as_ref);
                if next.is_some_and(|n| n.region == region) {
                    if next.unwrap().entry {
                        let at = g.l.branch(Branch::BEQ, 0, 0);
                        g.ir_fixups.push((at, pc + 1));
                    }
                } else {
                    g.ir_exit(region, after)?;
                }
            }
            g.ir_active = None;
            g.sp_delta = 0;
            g.stack_high = 0;
            g.stack_low = 0;
            g.cache_enabled = false;
            g.l.reserved
                .truncate(RESERVED.len() + if placement.is_some() { 2 } else { 0 });
        }
    }
    g.flush_cache()?;
    g.cache_enabled = false;
    g.l.flush_steps();
    let initialized = g.l.exe.program.len();
    if let Some(at) = enter {
        g.l.patch_branch(at, initialized)?;
    }
    for at in std::mem::take(&mut g.initialized) {
        g.l.patch_branch(at, initialized)?;
    }
    g.l.scratch.clear();
    // Initialization returned: the operand stack restarts empty and the public parameters are
    // installed from the committed invocation.
    g.l.memory_instruction(Mem::STOREW, 0, 0, memory::INITIALIZING);
    g.op(Alu::ADD, SP, STACK_BASE, 0);
    for index in 0..inputs.len() {
        g.l.scratch.clear();
        let reg = g.tmp(None)?;
        g.l.memory_instruction(Mem::LOADW, reg, 0, INPUTS + 4 * index as u32);
        g.push(reg)?;
    }
    g.jump(program.module.source_pc as usize);
    let success = g.l.exe.program.len();
    for at in std::mem::take(&mut g.successes) {
        g.l.patch_branch(at, success)?;
    }
    g.finish(None)?;
    g.l.memory_island(true)?;
    // finish can add stack-shape traps, so collect exits only after constructing success.
    let exits = std::mem::take(&mut g.l.exits);
    let mut trap_targets = BTreeMap::new();
    for exit in exits {
        let code = exit.trap as u8;
        let destination = if let Some(&at) = trap_targets.get(&code) {
            at
        } else {
            let at = g.l.exe.program.len();
            g.finish(Some(exit.trap))?;
            trap_targets.insert(code, at);
            at
        };
        for at in exit.branches {
            g.l.patch_branch(at, destination)?;
        }
    }
    if program.fluent.is_some() {
        let destination = g.l.exe.program.len();
        for at in std::mem::take(&mut g.fluent_finishes) {
            g.l.patch_branch(at, destination)?;
        }
        g.finish_fluent()?;
    }
    let failed = g.l.exe.program.len();
    for at in std::mem::take(&mut g.budget_exits) {
        g.l.patch_branch(at, failed)?;
    }
    g.l.emit(Instruction {
        opcode: SystemOpcode::TERMINATE.global_opcode(),
        c: F::new(1),
        ..Default::default()
    });
    for edge in std::mem::take(&mut g.ir_edges) {
        g.l.patch_branch(edge.at, g.l.exe.program.len())?;
        g.l.scratch.clear();
        g.ir_exit(edge.region, edge.height)?;
        g.jump(edge.target);
    }
    for (at, target) in std::mem::take(&mut g.ir_fixups) {
        g.l.patch_branch(at, g.ir_pcs[target])?;
    }
    for (at, target) in g.fixups {
        let target = *g.pcs.get(target).context("invalid canonical target")?;
        g.l.patch_branch(at, target)?;
    }
    for (at, target) in g.address_fixups {
        let address = g.l.exe.program.pc_base
            + *g.pcs.get(target).context("invalid canonical target")? as u32 * 4;
        let instructions = &mut g.l.exe.program.instructions_and_debug_infos;
        instructions[at].as_mut().unwrap().0.c = F::new(address >> 12);
        instructions[at + 1].as_mut().unwrap().0.c = F::new(address & 0xfff);
    }
    let referenced: std::collections::BTreeSet<usize> = program
        .module
        .elem_section
        .iter()
        .copied()
        .chain(program.module.code_section.iter().filter_map(|op| {
            if let Opcode::RefFunc(pc) = op {
                Some(*pc)
            } else {
                None
            }
        }))
        .map(|pc| pc as usize)
        .chain(
            program
                .module
                .code_section
                .iter()
                .enumerate()
                .flat_map(|(pc, op)| {
                    let count = match op {
                        Opcode::BrTable(n) if *n >= 8 => *n as usize,
                        _ => 0,
                    };
                    (0..count).map(move |i| pc + 2 * i + 1)
                }),
        )
        .collect();
    for (pc, at) in g
        .pcs
        .into_iter()
        .enumerate()
        .filter(|(pc, _)| !program.options.optimize_memory || referenced.contains(pc))
    {
        for (i, byte) in (g.l.exe.program.pc_base + at as u32 * 4)
            .to_le_bytes()
            .into_iter()
            .enumerate()
        {
            g.l.exe
                .init_memory
                .insert((2, g.layout.pcs.base + pc as u32 * 4 + i as u32), byte);
        }
    }
    g.l.check_capacity()?;
    g.l.emit_memory_slow_paths()?;
    g.l.check_capacity()?;
    let stats = LoweringStats {
        register_ir_nodes: g.ir_plan.nodes.iter().filter(|n| n.is_some()).count(),
        register_ir_regions: g.ir_plan.regions.len(),
        canonical_opcodes: program.module.code_section.len(),
        visited_opcodes: program.module.code_section.len(),
        openvm_instructions: g.l.exe.program.len(),
        peak_stack_slots: STACK_SLOTS,
    };
    Ok(LoweredProgram {
        reentry_pc: Some(g.l.exe.program.pc_base + initialized as u32 * 4),
        exec_yields: g.exec_yields,
        exe: g.l.exe,
        stats,
        general: true,
    })
}

impl General {
    fn table_len(&mut self, index: u16) -> Result<u32> {
        ensure!(
            u32::from(index) < rwasm::N_MAX_TABLES,
            "table index exceeds canonical limit"
        );
        self.absolute_load(TABLE_LENGTHS + u32::from(index) * 4)
    }
    fn table_base(&self, index: u16) -> u32 {
        self.layout.tables.base + u32::from(index) * rwasm::N_MAX_TABLE_SIZE * 4
    }
    fn table_value(&mut self, index: u32, table: u16) -> Result<u32> {
        let len = self.table_len(table)?;
        let one = self.tmp(Some(1))?;
        self.range(index, one, len, TrapCode::TableOutOfBounds)?;
        let ptr = self.physical(index, self.table_base(table), true)?;
        let value = self.tmp(None)?;
        self.load(value, ptr);
        Ok(value)
    }
    fn segment_len(&mut self, id: u32, elements: bool, len: usize) -> Result<u32> {
        let dropped = self.absolute_load(
            (if elements {
                self.layout.element_drops.base
            } else {
                self.layout.data_drops.base
            }) + id * 4,
        )?;
        let size = self.tmp(None)?;
        self.l.constant(size, len as u32)?;
        let present = self.l.branch(Branch::BEQ, dropped, 0);
        self.op(Alu::ADD, size, 0, 0);
        self.l.patch_branch(present, self.l.exe.program.len())?;
        Ok(size)
    }
    fn extended(&mut self, program: &RwasmProgram, pc: usize, opcode: Opcode) -> Result<()> {
        match opcode {
            Opcode::MemoryGrow => {
                let delta = self.pop()?;
                let bytes = self.absolute_load(memory::MEMORY_BYTES)?;
                let old = self.tmp(None)?;
                self.imm(Shift::SRL, old, bytes, 16)?;
                let capacity = self.tmp(None)?;
                self.l.constant(capacity, self.l.limits.max_memory_pages)?;
                self.op(Alu::SUB, capacity, capacity, old);
                let invalid = self.tmp(None)?;
                self.op(Lt::SLTU, invalid, capacity, delta);
                let fail = self.l.branch(Branch::BNE, invalid, 0);
                let new = self.tmp(None)?;
                self.op(Alu::ADD, new, old, delta);
                self.imm(Shift::SLL, new, new, 16)?;
                self.absolute_store(memory::MEMORY_BYTES, new)?;
                let done = self.l.branch(Branch::BEQ, 0, 0);
                self.l.patch_branch(fail, self.l.exe.program.len())?;
                self.l.constant(old, u32::MAX)?;
                self.l.patch_branch(done, self.l.exe.program.len())?;
                self.push(old)?;
            }
            Opcode::MemoryFill | Opcode::MemoryCopy | Opcode::MemoryInit(_) => {
                let count = self.pop()?;
                let src = self.pop()?;
                let dst = self.pop()?;
                let memory_len = self.absolute_load(memory::MEMORY_BYTES)?;
                self.range(dst, count, memory_len, TrapCode::MemoryOutOfBounds)?;
                let source = match opcode {
                    Opcode::MemoryCopy => {
                        self.range(src, count, memory_len, TrapCode::MemoryOutOfBounds)?;
                        Some(self.physical(src, memory::GUEST_MEMORY_BASE, false)?)
                    }
                    Opcode::MemoryInit(id) => {
                        let size =
                            self.segment_len(id, false, program.module.data_section.len())?;
                        self.range(src, count, size, TrapCode::MemoryOutOfBounds)?;
                        Some(self.physical(src, self.layout.data.base, false)?)
                    }
                    _ => None,
                };
                let destination = self.physical(dst, memory::GUEST_MEMORY_BASE, false)?;
                self.bulk(destination, source, src, count)?;
            }
            Opcode::DataDrop(id) | Opcode::ElemDrop(id) => {
                let elements = matches!(opcode, Opcode::ElemDrop(_));
                let maximum = if elements {
                    rwasm::N_MAX_ELEM_SEGMENTS
                } else {
                    rwasm::N_MAX_DATA_SEGMENTS
                };
                ensure!(id as usize <= maximum, "invalid segment index");
                let one = self.tmp(Some(1))?;
                self.absolute_store(
                    (if elements {
                        self.layout.element_drops.base
                    } else {
                        self.layout.data_drops.base
                    }) + id * 4,
                    one,
                )?;
            }
            Opcode::TableSize(table) => {
                let len = self.table_len(table)?;
                self.push(len)?;
            }
            Opcode::TableGet(table) => {
                let index = self.pop()?;
                let value = self.table_value(index, table)?;
                self.push(value)?;
            }
            Opcode::TableSet(table) => {
                let value = self.pop()?;
                let index = self.pop()?;
                let len = self.table_len(table)?;
                let one = self.tmp(Some(1))?;
                self.range(index, one, len, TrapCode::TableOutOfBounds)?;
                let ptr = self.physical(index, self.table_base(table), true)?;
                self.store(value, ptr);
            }
            Opcode::TableGrow(table) => {
                let delta = self.pop()?;
                let value = self.pop()?;
                let old = self.table_len(table)?;
                let capacity = self.tmp(Some(rwasm::N_MAX_TABLE_SIZE))?;
                self.op(Alu::SUB, capacity, capacity, old);
                let invalid = self.tmp(None)?;
                self.op(Lt::SLTU, invalid, capacity, delta);
                let fail = self.l.branch(Branch::BNE, invalid, 0);
                let new = self.tmp(None)?;
                self.op(Alu::ADD, new, old, delta);
                self.absolute_store(TABLE_LENGTHS + u32::from(table) * 4, new)?;
                let ptr = self.physical(old, self.table_base(table), true)?;
                self.transfer(ptr, None, value, delta, true)?;
                let done = self.l.branch(Branch::BEQ, 0, 0);
                self.l.patch_branch(fail, self.l.exe.program.len())?;
                self.l.constant(old, u32::MAX)?;
                self.l.patch_branch(done, self.l.exe.program.len())?;
                self.push(old)?;
            }
            Opcode::TableFill(_) | Opcode::TableCopy(_, _) | Opcode::TableInit(_) => {
                let (table, src_table, segment) = match opcode {
                    Opcode::TableInit(id) => {
                        let Some(Opcode::TableGet(table)) = program.module.code_section.get(pc + 1)
                        else {
                            bail!("missing table.init payload")
                        };
                        (*table, None, Some(id))
                    }
                    Opcode::TableCopy(dst, src) => (dst, Some(src), None),
                    Opcode::TableFill(table) => (table, None, None),
                    _ => unreachable!(),
                };
                let count = self.pop()?;
                let src = self.pop()?;
                let dst = self.pop()?;
                let len = self.table_len(table)?;
                self.range(dst, count, len, TrapCode::TableOutOfBounds)?;
                let source = if let Some(id) = segment {
                    let len = self.segment_len(id, true, program.module.elem_section.len())?;
                    self.range(src, count, len, TrapCode::TableOutOfBounds)?;
                    Some(self.physical(src, self.layout.elements.base, true)?)
                } else if let Some(table) = src_table {
                    let len = self.table_len(table)?;
                    self.range(src, count, len, TrapCode::TableOutOfBounds)?;
                    Some(self.physical(src, self.table_base(table), true)?)
                } else {
                    None
                };
                let destination = self.physical(dst, self.table_base(table), true)?;
                self.transfer(destination, source, src, count, true)?;
                if segment.is_some() {
                    self.jump(pc + 2);
                }
            }
            Opcode::CallIndirect(signature) | Opcode::ReturnCallIndirect(signature) => {
                let Some(Opcode::TableGet(table)) = program.module.code_section.get(pc + 1) else {
                    bail!("missing indirect call payload")
                };
                let index = self.pop()?;
                let pending = self.tmp(Some(signature))?;
                let one = self.tmp(Some(1))?;
                self.absolute_store(memory::SIGNATURE_INDEX, pending)?;
                self.absolute_store(memory::SIGNATURE_PRESENT, one)?;
                let target = self.table_value(index, *table)?;
                self.trap_if(Branch::BEQ, target, 0, TrapCode::IndirectCallToNull);
                if matches!(opcode, Opcode::CallIndirect(_)) {
                    self.call(pc + 2)?;
                }
                let ptr = self.physical(target, self.layout.pcs.base, true)?;
                let address = self.tmp(None)?;
                self.load(address, ptr);
                self.jalr(address);
            }
            Opcode::I32WrapI64 => {
                let _hi = self.pop()?;
            }
            Opcode::I64Const32S(value) | Opcode::I64Const32U(value) => {
                let lo = self.tmp(Some(value.to_bits()))?;
                self.push(lo)?;
                let high = if matches!(opcode, Opcode::I64Const32S(_)) {
                    ((value.to_bits() as i32) >> 31) as u32
                } else {
                    0
                };
                let hi = self.tmp(Some(high))?;
                self.push(hi)?;
            }
            Opcode::I32Add64
            | Opcode::I32Sub64
            | Opcode::I32Mul64
            | Opcode::I32And64
            | Opcode::I32Or64
            | Opcode::I32Xor64
            | Opcode::I64Add128
            | Opcode::I64Sub128
            | Opcode::I64MulWideS
            | Opcode::I64MulWideU => self.wide(opcode)?,
            _ => bail!("unsupported general opcode: {opcode:?}"),
        }
        Ok(())
    }
}

impl General {
    fn multiply(&mut self, op: impl LocalOpcode, out: u32, a: u32, b: u32) {
        self.l.emit(Instruction::from_usize(
            op.global_opcode(),
            [out as usize, a as usize, b as usize, 1],
        ));
    }
    // The two carry/borrow bits are mutually exclusive, so OR gives the outgoing bit.
    fn limb_arithmetic(
        &mut self,
        subtract: bool,
        out: u32,
        a: u32,
        b: u32,
        carry: u32,
        work: [u32; 3],
    ) {
        let [sum, c1, c2] = work;
        let op = if subtract { Alu::SUB } else { Alu::ADD };
        self.op(op, sum, a, b);
        if subtract {
            self.op(Lt::SLTU, c1, a, b);
        } else {
            self.op(Lt::SLTU, c1, sum, a);
        }
        self.op(op, out, sum, carry);
        if subtract {
            self.op(Lt::SLTU, c2, sum, carry);
        } else {
            self.op(Lt::SLTU, c2, out, sum);
        }
        self.op(Alu::OR, carry, c1, c2);
    }
    fn wide(&mut self, opcode: Opcode) -> Result<()> {
        use openvm_rv32im_transpiler::{MulHOpcode, MulOpcode};
        match opcode {
            Opcode::I32Mul64 | Opcode::I32Add64 | Opcode::I32Sub64 => {
                let b = self.pop()?;
                let a = self.pop()?;
                let lo = self.tmp(None)?;
                let hi = self.tmp(None)?;
                match opcode {
                    Opcode::I32Mul64 => {
                        self.multiply(MulOpcode::MUL, lo, a, b);
                        self.multiply(MulHOpcode::MULHU, hi, a, b);
                    }
                    Opcode::I32Add64 => {
                        self.op(Alu::ADD, lo, a, b);
                        self.op(Lt::SLTU, hi, lo, a);
                    }
                    _ => {
                        self.op(Alu::SUB, lo, a, b);
                        self.op(Lt::SLTU, hi, a, b);
                        self.op(Alu::SUB, hi, 0, hi);
                    }
                }
                self.push(lo)?;
                self.push(hi)?;
            }
            Opcode::I32And64 | Opcode::I32Or64 | Opcode::I32Xor64 => {
                let bh = self.pop()?;
                let bl = self.pop()?;
                let ah = self.pop()?;
                let al = self.pop()?;
                let op = match opcode {
                    Opcode::I32And64 => Alu::AND,
                    Opcode::I32Or64 => Alu::OR,
                    _ => Alu::XOR,
                };
                let lo = self.tmp(None)?;
                let hi = self.tmp(None)?;
                self.op(op, lo, al, bl);
                self.op(op, hi, ah, bh);
                self.push(lo)?;
                self.push(hi)?;
            }
            Opcode::I64Add128 | Opcode::I64Sub128 => {
                let mut b = Vec::new();
                let mut a = Vec::new();
                for _ in 0..4 {
                    b.push(self.pop()?);
                }
                for _ in 0..4 {
                    a.push(self.pop()?);
                }
                a.reverse();
                b.reverse();
                let carry = self.tmp(None)?;
                self.op(Alu::ADD, carry, 0, 0);
                let work = [self.tmp(None)?, self.tmp(None)?, self.tmp(None)?];
                let mut result = Vec::new();
                for (a, b) in a.into_iter().zip(b) {
                    let out = self.tmp(None)?;
                    self.limb_arithmetic(opcode == Opcode::I64Sub128, out, a, b, carry, work);
                    result.push(out);
                }
                for out in result {
                    self.push(out)?;
                }
            }
            Opcode::I64MulWideS | Opcode::I64MulWideU => {
                let bh = self.pop()?;
                let bl = self.pop()?;
                let ah = self.pop()?;
                let al = self.pop()?;
                let a = [al, ah];
                let b = [bl, bh];
                let r = [
                    self.tmp(None)?,
                    self.tmp(None)?,
                    self.tmp(None)?,
                    self.tmp(None)?,
                ];
                for out in r {
                    self.op(Alu::ADD, out, 0, 0);
                }
                let lo = self.tmp(None)?;
                let hi = self.tmp(None)?;
                let carry = self.tmp(None)?;
                let work = [self.tmp(None)?, self.tmp(None)?, self.tmp(None)?];
                for (i, &a) in a.iter().enumerate() {
                    for (j, &b) in b.iter().enumerate() {
                        self.multiply(MulOpcode::MUL, lo, a, b);
                        self.multiply(MulHOpcode::MULHU, hi, a, b);
                        self.op(Alu::ADD, carry, 0, 0);
                        self.limb_arithmetic(false, r[i + j], r[i + j], lo, carry, work);
                        self.limb_arithmetic(false, r[i + j + 1], r[i + j + 1], hi, carry, work);
                        for &out in r.iter().skip(i + j + 2) {
                            self.limb_arithmetic(false, out, out, 0, carry, work);
                        }
                    }
                }
                if opcode == Opcode::I64MulWideS {
                    let sign = self.tmp(None)?;
                    let term = self.tmp(None)?;
                    for (high, other) in [(ah, b), (bh, a)] {
                        self.imm(Shift::SRA, sign, high, 31)?;
                        self.op(Alu::ADD, carry, 0, 0);
                        for k in 0..2 {
                            self.op(Alu::AND, term, other[k], sign);
                            self.limb_arithmetic(true, r[k + 2], r[k + 2], term, carry, work);
                        }
                    }
                }
                for out in r {
                    self.push(out)?;
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuProver, ExecutionOutcome};
    use rwasm::{
        always_failing_syscall_handler, ExecutionEngine, ImportLinker, RwasmStore, StoreTr, Value,
    };
    use std::sync::Arc;

    #[test]
    fn dynamic_fuel_component_matches_canonical_u64_borrow_and_atomic_failure() -> Result<()> {
        // ConsumeFuelStack is usually emitted only with optional bulk-fuel metering.
        // Construct an internal canonical component fixture; raw modules are never a public input API.
        let mut program = RwasmProgram::compile(
            &wat::parse_str(
                r#"(module (func (export "main") (param i32) (result i32) local.get 0))"#,
            )?,
            "main",
        )?;
        let mut module = (*program.module).clone();
        module.code_section.instr = vec![
            Opcode::Return,
            Opcode::ConsumeFuelStack,
            Opcode::I32Const(42u32.into()),
            Opcode::Return,
        ];
        module.source_pc = 1;
        program.module = module.into();
        program.general = true;
        program.code_hash =
            <sha2::Sha256 as sha2::Digest>::digest(program.module.serialize()).into();
        let mut prover = CpuProver::new()?;
        for charge in [0, 1, 3, u32::MAX] {
            for fuel in [
                0,
                2,
                u32::MAX as u64,
                1u64 << 32,
                (1u64 << 32) + 2,
                u64::MAX,
            ] {
                let mut store = RwasmStore::new(
                    Arc::new(ImportLinker::default()),
                    (),
                    always_failing_syscall_handler,
                    Some(fuel),
                    Some(program.limits.max_memory_pages),
                );
                let mut result = [Value::I32(0)];
                let trap = ExecutionEngine::new()
                    .execute(
                        &mut store,
                        &program.module,
                        &[Value::I32(charge as i32)],
                        &mut result,
                    )
                    .err();
                let remaining = store.remaining_fuel().unwrap();
                let expected = ExecutionOutcome {
                    result: if trap.is_none() { 42 } else { 0 },
                    trap: trap.map(|t| t as u8),
                    fuel_consumed: fuel - remaining,
                    fuel_remaining: remaining,
                    during_initialization: false,
                };
                assert_eq!(prover.execute_lowered(&program, &[charge], fuel)?, expected);
                if charge == 3 || (charge == u32::MAX && fuel == (1u64 << 32)) {
                    let (receipt, _) = prover.prove(&program, &[charge], fuel)?;
                    assert_eq!(
                        prover.verify(&program, &[charge], fuel, &receipt)?,
                        expected
                    );
                }
            }
        }
        Ok(())
    }
}
