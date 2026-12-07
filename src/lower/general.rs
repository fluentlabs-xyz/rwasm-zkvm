//! Native control-flow lowering with authenticated operand/call stacks and mutable store.
//! Every canonical instruction has a fixed native block; guest control flow selects blocks.
use super::{integer, memory, LoweredProgram, Lowerer, LoweringStats, F, METADATA_ADDRESS};
use crate::{
    layout::{MemoryLayout, STACK_SLOTS},
    RwasmProgram,
};
use anyhow::{bail, ensure, Context, Result};
use openvm_instructions::{
    exe::VmExe, instruction::Instruction, program::Program, LocalOpcode, SystemOpcode,
};
use openvm_rv32im_transpiler::{
    BaseAluOpcode as Alu, BranchEqualOpcode as Branch, LessThanOpcode as Lt, Rv32JalrOpcode,
    Rv32LoadStoreOpcode as Mem, ShiftOpcode as Shift,
};
use rwasm::{Opcode, TrapCode};
use std::collections::BTreeMap;

mod bigint;
mod blake3;
mod curves;
mod fields;
mod keccak;
mod native;
mod sha256;
mod syscall;
mod uint;

const SP: u32 = 4;
const RP: u32 = 8;
const FUEL_LO: u32 = 12;
const FUEL_HI: u32 = 16;
const STEPS: u32 = 20;
const INITIALIZING: u32 = 24;
const RESERVED: [u32; 6] = [SP, RP, FUEL_LO, FUEL_HI, STEPS, INITIALIZING];
const TABLE_LENGTHS: u32 = 49200;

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

struct General {
    l: Lowerer,
    fixups: Vec<(usize, usize)>,
    pcs: Vec<usize>,
    successes: Vec<usize>,
    initialized: Vec<usize>,
    budget_exits: Vec<usize>,
    fuel_limit: u64,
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
    fn imm(&mut self, op: impl LocalOpcode, dst: u32, a: u32, value: u32) -> Result<()> {
        let b = self.tmp(Some(value))?;
        self.op(op, dst, a, b);
        self.l.scratch.pop();
        Ok(())
    }
    fn load(&mut self, dst: u32, ptr: u32) {
        self.l.memory_instruction(Mem::LOADW, dst, ptr, 0);
    }
    fn store(&mut self, value: u32, ptr: u32) {
        self.l.memory_instruction(Mem::STOREW, value, ptr, 0);
    }
    fn absolute_load(&mut self, address: u32) -> Result<u32> {
        let ptr = self.tmp(Some(address))?;
        let value = self.tmp(None)?;
        self.load(value, ptr);
        Ok(value)
    }
    fn absolute_store(&mut self, address: u32, value: u32) -> Result<()> {
        let ptr = self.tmp(Some(address))?;
        self.store(value, ptr);
        Ok(())
    }
    fn trap_if(&mut self, op: Branch, a: u32, b: u32, trap: TrapCode) {
        let exit = self.l.trap_exit(trap, 0);
        self.l.trap_branch(op, a, b, exit);
    }
    fn reserve_stack(&mut self, n: u32) -> Result<()> {
        let limit = self.tmp(Some(
            self.layout.stack.base + (STACK_SLOTS as u32).saturating_sub(n) * 4,
        ))?;
        let invalid = self.tmp(None)?;
        self.op(Lt::SLTU, invalid, limit, SP);
        if n as usize > STACK_SLOTS {
            self.trap_if(Branch::BEQ, 0, 0, TrapCode::StackOverflow);
        }
        self.trap_if(Branch::BNE, invalid, 0, TrapCode::StackOverflow);
        self.l.scratch.truncate(self.l.scratch.len() - 2);
        Ok(())
    }
    fn push(&mut self, value: u32) -> Result<()> {
        self.reserve_stack(1)?;
        self.store(value, SP);
        self.imm(Alu::ADD, SP, SP, 4)
    }
    fn pop(&mut self) -> Result<u32> {
        self.imm(Alu::SUB, SP, SP, 4)?;
        let base = self.tmp(Some(self.layout.stack.base))?;
        let invalid = self.tmp(None)?;
        self.op(Lt::SLTU, invalid, SP, base);
        self.trap_if(Branch::BNE, invalid, 0, TrapCode::StackOverflow);
        self.l.scratch.truncate(self.l.scratch.len() - 2);
        let value = self.tmp(None)?;
        self.load(value, SP);
        Ok(value)
    }
    fn local_ptr(&mut self, depth: u32) -> Result<u32> {
        let ptr = self.tmp(None)?;
        self.imm(
            Alu::SUB,
            ptr,
            SP,
            depth.checked_mul(4).context("local depth overflow")?,
        )?;
        Ok(ptr)
    }
    fn jump(&mut self, pc: usize) {
        let at = self.l.branch(Branch::BEQ, 0, 0);
        self.fixups.push((at, pc));
    }
    fn jump_if(&mut self, op: Branch, a: u32, b: u32, pc: usize) {
        let at = self.l.branch(op, a, b);
        self.fixups.push((at, pc));
    }
    fn jalr(&mut self, address: u32) {
        self.l.emit(Instruction::from_usize(
            Rv32JalrOpcode::JALR.global_opcode(),
            [0, address as usize, 0, 1],
        ));
    }
    fn pc_address(&mut self, canonical: u32) -> Result<u32> {
        let ptr = self.tmp(Some(self.layout.pcs.base + 4 * canonical))?;
        let address = self.tmp(None)?;
        self.load(address, ptr);
        Ok(address)
    }
    fn call(&mut self, return_pc: usize) -> Result<()> {
        let limit = self.tmp(Some(
            self.layout.calls.base + rwasm::N_MAX_RECURSION_DEPTH as u32 * 4,
        ))?;
        self.trap_if(Branch::BEQ, RP, limit, TrapCode::StackOverflow);
        let address = self.pc_address(return_pc as u32)?;
        self.store(address, RP);
        self.imm(Alu::ADD, RP, RP, 4)
    }
    fn charge(&mut self, charge: u32) -> Result<()> {
        if self.layout.fluent.is_some() && self.fuel_limit == u64::MAX {
            return self.charge64(charge, 0);
        }
        let borrow = self.tmp(None)?;
        self.op(Lt::SLTU, borrow, FUEL_LO, charge);
        let enough_high = self.l.branch(Branch::BNE, FUEL_HI, 0);
        self.trap_if(Branch::BNE, borrow, 0, TrapCode::OutOfFuel);
        self.l.patch_branch(enough_high, self.l.exe.program.len())?;
        self.op(Alu::SUB, FUEL_LO, FUEL_LO, charge);
        self.op(Alu::SUB, FUEL_HI, FUEL_HI, borrow);
        Ok(())
    }
    /// Check `offset <= len && count <= len-offset` without any wrapping sums.
    fn range(&mut self, offset: u32, count: u32, len: u32, trap: TrapCode) -> Result<()> {
        let bad = self.tmp(None)?;
        self.op(Lt::SLTU, bad, len, offset);
        self.trap_if(Branch::BNE, bad, 0, trap);
        let rest = self.tmp(None)?;
        self.op(Alu::SUB, rest, len, offset);
        self.op(Lt::SLTU, bad, rest, count);
        self.trap_if(Branch::BNE, bad, 0, trap);
        self.l.scratch.truncate(self.l.scratch.len() - 2);
        Ok(())
    }
    fn physical(&mut self, index: u32, base: u32, word: bool) -> Result<u32> {
        let ptr = self.tmp(None)?;
        if word {
            self.imm(Shift::SLL, ptr, index, 2)?;
        } else {
            self.op(Alu::ADD, ptr, index, 0);
        }
        self.imm(Alu::ADD, ptr, ptr, base)?;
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
    fn finish(&mut self, trap: Option<TrapCode>) -> Result<()> {
        self.l.stack.clear();
        self.l.scratch.clear();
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
        let status = self.tmp(Some(trap.map_or(0, |t| t as u32 + 1)))?;
        self.l.reveal(status, 4);
        // These destinations are mutable even when their initial word is zero.
        // temporary(Some(0)) aliases the immutable zero register and cannot be used here.
        let consumed_lo = self.tmp(None)?;
        let consumed_hi = self.tmp(None)?;
        self.l.constant(consumed_lo, self.fuel_limit as u32)?;
        self.l
            .constant(consumed_hi, (self.fuel_limit >> 32) as u32)?;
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
    let mut g = General {
        l: Lowerer {
            exe: VmExe::new(Program::new_empty(0)),
            limits: program.limits,
            stack: Vec::new(),
            scratch: Vec::new(),
            peak: 0,
            exits: Vec::new(),
            reserved: RESERVED.to_vec(),
        },
        fixups: Vec::new(),
        pcs: vec![0; program.module.code_section.len()],
        successes: Vec::new(),
        initialized: Vec::new(),
        budget_exits: Vec::new(),
        fuel_limit,
        layout: program.layout.clone(),
        result_count: program.result_count,
        fluent_finishes: Vec::new(),
        routines: BTreeMap::new(),
    };
    let mut metadata = b"rwasm-openvm/statement/general/v2\0".to_vec();
    metadata.extend_from_slice(&program.code_hash);
    metadata.extend_from_slice(&program.limits.statement_bytes());
    metadata.extend_from_slice(&fuel_limit.to_le_bytes());
    metadata.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    for value in inputs {
        metadata.extend_from_slice(&value.to_le_bytes());
    }
    for (i, byte) in metadata.into_iter().enumerate() {
        g.l.exe
            .init_memory
            .insert((2, METADATA_ADDRESS + i as u32), byte);
    }
    if let (Some(context), Some(layout)) = (&program.fluent, &g.layout.fluent) {
        for (region, bytes) in [
            (layout.input, &context.input),
            (layout.return_data, &context.return_data),
        ] {
            for (i, &byte) in bytes.iter().enumerate() {
                if byte != 0 {
                    g.l.exe
                        .init_memory
                        .insert((2, region.base + i as u32), byte);
                }
            }
        }
        // Fixed-size digest of the complete context also binds semantically unused fields.
        let context_hash = crate::syscall::keccak256(&serde_json::to_vec(context)?);
        for (i, byte) in context_hash.into_iter().enumerate() {
            g.l.exe
                .init_memory
                .insert((2, METADATA_ADDRESS + 1024 + i as u32), byte);
        }
    }
    for (i, &byte) in program.module.data_section.iter().enumerate() {
        if byte != 0 {
            g.l.exe
                .init_memory
                .insert((2, g.layout.data.base + i as u32), byte);
        }
    }
    for (i, value) in program.module.elem_section.iter().enumerate() {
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
        (RP, g.layout.calls.base),
        (FUEL_LO, fuel_limit as u32),
        (FUEL_HI, (fuel_limit >> 32) as u32),
        (STEPS, program.limits.max_execution_steps),
        (INITIALIZING, 1),
    ] {
        g.l.constant(reg, value)?;
    }
    for (pc, &opcode) in program.module.code_section.iter().enumerate() {
        g.l.stack.clear();
        g.l.scratch.clear();
        g.pcs[pc] = g.l.exe.program.len();
        g.l.check_capacity()?;
        g.budget_exits.push(g.l.branch(Branch::BEQ, STEPS, 0));
        g.imm(Alu::SUB, STEPS, STEPS, 1)?;
        // Budget bookkeeping scratch is dead before the canonical block begins.
        g.l.scratch.clear();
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
                for i in 0..targets - 1 {
                    let value = g.tmp(Some(i))?;
                    g.jump_if(Branch::BEQ, index, value, pc + 2 * i as usize + 1);
                    g.l.scratch.pop();
                }
                g.jump(pc + 2 * (targets - 1) as usize + 1);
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
                g.initialized.push(g.l.branch(Branch::BNE, INITIALIZING, 0));
                g.successes.push(g.l.branch(Branch::BEQ, 0, 0));
            }
            Opcode::SignatureCheck(signature) => g.l.signature_check(signature, 0)?,
            Opcode::StackCheck(n) => g.reserve_stack(n)?,
            Opcode::ConsumeFuel(charge) => {
                let charge = g.tmp(Some(charge))?;
                g.charge(charge)?;
            }
            Opcode::ConsumeFuelStack => {
                let charge = g.pop()?;
                g.charge(charge)?;
            }
            Opcode::I32Const(value) => {
                let reg = g.tmp(Some(value.to_bits()))?;
                g.push(reg)?;
            }
            Opcode::RefFunc(value) => {
                let reg = g.tmp(Some(value))?;
                g.push(reg)?;
            }
            Opcode::LocalGet(depth) => {
                let ptr = g.local_ptr(depth)?;
                let reg = g.tmp(None)?;
                g.load(reg, ptr);
                g.push(reg)?;
            }
            Opcode::LocalSet(depth) => {
                let reg = g.pop()?;
                let ptr = g.local_ptr(depth)?;
                g.store(reg, ptr);
            }
            Opcode::LocalTee(depth) => {
                let top = g.local_ptr(1)?;
                let reg = g.tmp(None)?;
                g.load(reg, top);
                let ptr = g.local_ptr(depth)?;
                g.store(reg, ptr);
            }
            Opcode::Drop => {
                g.imm(Alu::SUB, SP, SP, 4)?;
            }
            Opcode::BulkDrop(n) => {
                g.imm(
                    Alu::SUB,
                    SP,
                    SP,
                    n.checked_mul(4).context("bulk drop overflow")?,
                )?;
            }
            Opcode::BulkConst(n) => {
                g.reserve_stack(n)?;
                let count = g.tmp(Some(n))?;
                let ptr = g.tmp(None)?;
                g.op(Alu::ADD, ptr, SP, 0);
                g.transfer(ptr, None, 0, count, true)?;
                g.imm(Alu::ADD, SP, SP, n * 4)?;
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
                let mut operands = Vec::new();
                for _ in 0..arity {
                    operands.push(g.pop()?);
                }
                g.l.stack = operands.into_iter().rev().collect();
                if integer::supported(op) {
                    g.l.integer(op, 0)?;
                } else {
                    g.l.memory(op, 0)?;
                }
                let results = std::mem::take(&mut g.l.stack);
                for reg in results {
                    g.l.scratch.push(reg);
                    g.push(reg)?;
                }
            }
            _ => g.extended(program, pc, opcode)?,
        }
    }
    let initialized = g.l.exe.program.len();
    for at in std::mem::take(&mut g.initialized) {
        g.l.patch_branch(at, initialized)?;
    }
    g.l.scratch.clear();
    g.l.constant(INITIALIZING, 0)?;
    g.l.constant(SP, g.layout.stack.base)?;
    for &input in inputs {
        g.l.scratch.clear();
        let reg = g.tmp(Some(input))?;
        g.push(reg)?;
    }
    g.jump(program.module.source_pc as usize);
    let success = g.l.exe.program.len();
    for at in std::mem::take(&mut g.successes) {
        g.l.patch_branch(at, success)?;
    }
    g.finish(None)?;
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
    for (at, target) in g.fixups {
        let target = *g.pcs.get(target).context("invalid canonical target")?;
        g.l.patch_branch(at, target)?;
    }
    for (pc, at) in g.pcs.into_iter().enumerate() {
        for (i, byte) in (at as u32 * 4).to_le_bytes().into_iter().enumerate() {
            g.l.exe
                .init_memory
                .insert((2, g.layout.pcs.base + pc as u32 * 4 + i as u32), byte);
        }
    }
    g.l.check_capacity()?;
    let stats = LoweringStats {
        canonical_opcodes: program.module.code_section.len(),
        visited_opcodes: program.module.code_section.len(),
        openvm_instructions: g.l.exe.program.len(),
        peak_stack_slots: STACK_SLOTS,
    };
    Ok(LoweredProgram {
        exe: g.l.exe,
        stats,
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
                self.transfer(destination, source, src, count, false)?;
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
