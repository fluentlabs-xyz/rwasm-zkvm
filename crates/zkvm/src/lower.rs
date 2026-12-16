use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use openvm_instructions::{
    exe::VmExe,
    instruction::Instruction,
    program::{Program, DEFAULT_PC_STEP, MAX_ALLOWED_PC},
    LocalOpcode, SystemOpcode,
};
use openvm_rv32im_transpiler::{
    BaseAluOpcode, BranchEqualOpcode, BranchLessThanOpcode, LessThanOpcode, Rv32JalLuiOpcode,
    Rv32LoadStoreOpcode, ShiftOpcode,
};
use openvm_stark_backend::p3_field::PrimeField32;
use openvm_stark_sdk::p3_baby_bear::BabyBear;
use rwasm::{Opcode, TrapCode};
use serde::{Deserialize, Serialize};

use crate::{program::MAX_STACK_SLOTS, ResourceLimits, RwasmProgram};

mod compact;
pub(crate) mod general;
pub(crate) mod integer;
pub(crate) mod memory;

pub(crate) const PUBLIC_VALUES: usize = 32;
pub(crate) const REGISTER_BYTES: usize = 32 * 4;
/// Domain separator, code identity and resource policy.
const METADATA_ADDRESS: u32 = 1 << 15;
/// Word-aligned invocation cells. The lowered program reads the public invocation from these
/// committed cells, so its instructions are the same for every invocation of a module.
pub(crate) const INVOCATION_ADDRESS: u32 = METADATA_ADDRESS + 2048;
pub(crate) const FUEL_LIMIT_LO: u32 = INVOCATION_ADDRESS;
pub(crate) const FUEL_LIMIT_HI: u32 = INVOCATION_ADDRESS + 4;
/// One when the fuel limit is `u64::MAX`: the canonical store saturates consumption there, so a
/// charge above the remaining fuel succeeds and leaves none instead of trapping.
pub(crate) const FUEL_UNLIMITED: u32 = INVOCATION_ADDRESS + 8;
pub(crate) const INPUT_COUNT: u32 = INVOCATION_ADDRESS + 12;
pub(crate) const INPUTS: u32 = INVOCATION_ADDRESS + 16;
/// Fluentbase frame cells: state selector, input length, return-data length, output capacity.
pub(crate) const FLUENT_STATE: u32 = INVOCATION_ADDRESS + 128;
pub(crate) const FLUENT_INPUT_BYTES: u32 = INVOCATION_ADDRESS + 132;
pub(crate) const FLUENT_RETURN_BYTES: u32 = INVOCATION_ADDRESS + 136;
pub(crate) const FLUENT_OUTPUT_CAPACITY: u32 = INVOCATION_ADDRESS + 140;
pub(crate) type F = BabyBear;

/// Status bit set when a trap was raised by the module initializer rather than the invocation.
pub(crate) const INITIALIZATION_STATUS: u32 = 1 << 16;

/// A trapped execution has no result; the result field is then normalized to zero.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionOutcome {
    pub result: u32,
    pub trap: Option<u8>,
    pub fuel_consumed: u64,
    pub fuel_remaining: u64,
    /// The trap was raised while instantiating the module (memory, table, global and segment
    /// initialization), before the entrypoint ran. The canonical instance API reports this as a
    /// failed instantiation; it is never an outcome of the invocation itself.
    #[serde(default)]
    pub during_initialization: bool,
}

impl ExecutionOutcome {
    pub(crate) fn decode(values: &[F]) -> Result<Self> {
        ensure!(
            values.len() == PUBLIC_VALUES,
            "incorrect public-value length"
        );
        let bytes: Vec<u8> = values
            .iter()
            .map(|x| u8::try_from(x.as_canonical_u32()))
            .collect::<std::result::Result<_, _>>()?;
        let word = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        let during_initialization = word(4) & INITIALIZATION_STATUS != 0;
        let status = word(4) & !INITIALIZATION_STATUS;
        ensure!(status <= u8::MAX as u32 + 1, "invalid execution status");
        ensure!(
            status != 0 || !during_initialization,
            "initialization status without a trap"
        );
        ensure!(
            bytes[24..].iter().all(|&x| x == 0),
            "invalid public-value padding"
        );
        let result = word(0);
        ensure!(status == 0 || result == 0, "trapped results must be zero");
        Ok(Self {
            result,
            trap: (status != 0).then(|| (status - 1) as u8),
            fuel_consumed: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            fuel_remaining: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            during_initialization,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoweringStats {
    pub canonical_opcodes: usize,
    pub visited_opcodes: usize,
    pub openvm_instructions: usize,
    pub peak_stack_slots: usize,
    #[serde(default)]
    pub register_ir_nodes: usize,
    #[serde(default)]
    pub register_ir_regions: usize,
}

pub(crate) struct LoweredProgram {
    pub exe: VmExe<F>,
    pub stats: LoweringStats,
    /// Lowered by the general path, which counts executed canonical instructions.
    pub general: bool,
    pub exec_yields: Vec<(usize, usize)>,
    pub reentry_pc: Option<u32>,
}

/// Stack locations are resolved statically to physical RV32 registers, preserving live aliases.
/// No input-dependent computation is evaluated by the lowerer.
struct Lowerer {
    unified: Option<UnifiedPlacement>,
    exe: VmExe<F>,
    limits: ResourceLimits,
    stack: Vec<u32>,
    scratch: Vec<u32>,
    peak: usize,
    exits: Vec<TrapExit>,
    reserved: Vec<u32>,
    fuel_metering: bool,
    constants: BTreeMap<u32, u32>,
    checked_addresses: BTreeMap<u32, u64>,
    minimum_memory: u64,
    memory_optimizations: bool,
    batch_steps: bool,
    pending_steps: u32,
    memory_slow_paths: BTreeMap<compact::MemorySlowPath, Vec<usize>>,
    memory_island_start: usize,
}

/// Relocatable app lowering for one shared native execution. The two reserved registers
/// cannot be selected by guest lowering; all main-memory accesses add the frame base.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UnifiedPlacement {
    pub memory: u32,
    pub code: u32,
}
pub(crate) const UNIFIED_BASE: u32 = 124;
pub(crate) const UNIFIED_ADDRESS: u32 = 120;
pub(crate) const UNIFIED_JOURNAL: u32 = 0x6000;

struct TrapExit {
    branches: Vec<usize>,
    trap: TrapCode,
    /// Fuel consumed before the trap on the straight-line path, where it is a static prefix.
    consumed: u64,
}

impl Lowerer {
    fn invalidate(&mut self, register: u32) {
        self.constants.remove(&register);
        self.checked_addresses.remove(&register);
    }
    fn constant_value(&self, register: u32) -> Option<u32> {
        if register == 0 {
            Some(0)
        } else {
            self.constants.get(&register).copied()
        }
    }
    fn forget_facts(&mut self) {
        self.constants.clear();
        self.checked_addresses.clear();
    }
    fn register(&mut self, initial: Option<u32>) -> Result<u32> {
        if initial == Some(0) {
            return Ok(0);
        }
        // The RV32 executors precompute register operands into u8 fields. Expanding the
        // host memory allocation cannot expand that encoding. Reuse a register only after
        // every stack alias is dead; rd may equal a consumed source, as in ordinary RV32.
        let address = (4..REGISTER_BYTES as u32)
            .step_by(4)
            .find(|address| {
                !self.stack.contains(address)
                    && !self.scratch.contains(address)
                    && !self.reserved.contains(address)
            })
            .context(
                "prototype register pressure exceeds 31 live values; spilling is unsupported",
            )?;
        self.invalidate(address);
        if let Some(value) = initial {
            self.constant(address, value)?;
        }
        Ok(address)
    }

    fn check_capacity(&self) -> Result<()> {
        ensure!(
            self.exe.program.len() <= self.limits.max_native_instructions as usize,
            "native instruction budget exceeded: limit {}",
            self.limits.max_native_instructions
        );
        Ok(())
    }

    fn constant(&mut self, address: u32, value: u32) -> Result<()> {
        ensure!(address != 0, "cannot overwrite the zero register");
        self.invalidate(address);
        // The ALU adapter permits a 16-bit word with an explicit 0/255 sign byte. Other words use the
        // native LUI chip plus a low-bit OR; no bounded memory constant pool is needed.
        if value <= 0xffff || value >= 0xffff_0000 {
            self.emit(Instruction::from_usize(
                BaseAluOpcode::OR.global_opcode(),
                [address as usize, 0, (value & 0xff_ffff) as usize, 1, 0],
            ));
        } else {
            self.emit(Instruction::from_usize(
                Rv32JalLuiOpcode::LUI.global_opcode(),
                [address as usize, 0, (value >> 12) as usize, 1, 0, 1],
            ));
            if value & 0xfff != 0 {
                self.emit(Instruction::from_usize(
                    BaseAluOpcode::OR.global_opcode(),
                    [
                        address as usize,
                        address as usize,
                        (value & 0xfff) as usize,
                        1,
                        0,
                    ],
                ));
            }
        }
        self.constants.insert(address, value);
        self.check_capacity()
    }

    /// `dest = lhs op value`. The ALU, comparison and shift adapters take a sign-extended
    /// immediate as their second operand; other constants go through a scratch register.
    /// Subtraction of a constant is an addition of its negation.
    pub(super) fn compute_imm(
        &mut self,
        opcode: impl LocalOpcode,
        dest: u32,
        lhs: u32,
        value: u32,
    ) -> Result<()> {
        assert_ne!(
            dest, 0,
            "native arithmetic cannot overwrite the immutable zero register"
        );
        self.invalidate(dest);
        let mut opcode = opcode.global_opcode();
        let mut value = value;
        if opcode == BaseAluOpcode::SUB.global_opcode() {
            opcode = BaseAluOpcode::ADD.global_opcode();
            value = value.wrapping_neg();
        }
        let shift = [
            ShiftOpcode::SLL.global_opcode(),
            ShiftOpcode::SRL.global_opcode(),
            ShiftOpcode::SRA.global_opcode(),
        ]
        .contains(&opcode);
        if shift {
            // RV32 shifts use the low five bits of their count.
            value &= 31;
        }
        let immediate = shift
            || [
                BaseAluOpcode::ADD.global_opcode(),
                BaseAluOpcode::XOR.global_opcode(),
                BaseAluOpcode::OR.global_opcode(),
                BaseAluOpcode::AND.global_opcode(),
                LessThanOpcode::SLT.global_opcode(),
                LessThanOpcode::SLTU.global_opcode(),
            ]
            .contains(&opcode);
        if immediate && (value <= 0xffff || value >= 0xffff_0000) {
            self.emit(Instruction::from_usize(
                opcode,
                [
                    dest as usize,
                    lhs as usize,
                    (value & 0xff_ffff) as usize,
                    1,
                    0,
                ],
            ));
            return Ok(());
        }
        // Keep the source alive while the constant is materialized.
        let mark = self.scratch.len();
        self.scratch.push(lhs);
        let rhs = self.temporary(Some(value))?;
        self.emit(Instruction::from_usize(
            opcode,
            [dest as usize, lhs as usize, rhs as usize, 1, 1],
        ));
        self.scratch.truncate(mark);
        Ok(())
    }

    fn temporary(&mut self, initial: Option<u32>) -> Result<u32> {
        let address = self.register(initial)?;
        self.scratch.push(address);
        Ok(address)
    }

    fn push(&mut self, register: u32) -> Result<()> {
        ensure!(
            self.stack.len() < MAX_STACK_SLOTS,
            "prototype stack limit exceeded"
        );
        self.stack.push(register);
        self.peak = self.peak.max(self.stack.len());
        Ok(())
    }

    fn pop(&mut self) -> Result<u32> {
        self.stack
            .pop()
            .context("invalid canonical stack underflow")
    }

    fn slot(&self, depth: usize) -> Result<usize> {
        ensure!(
            depth > 0 && depth <= self.stack.len(),
            "invalid canonical stack depth"
        );
        Ok(self.stack.len() - depth)
    }

    fn emit(&mut self, mut instruction: Instruction<F>) {
        if self.unified.is_some()
            && [
                Rv32LoadStoreOpcode::LOADW,
                Rv32LoadStoreOpcode::LOADBU,
                Rv32LoadStoreOpcode::LOADHU,
                Rv32LoadStoreOpcode::STOREW,
                Rv32LoadStoreOpcode::STOREH,
                Rv32LoadStoreOpcode::STOREB,
                Rv32LoadStoreOpcode::LOADB,
                Rv32LoadStoreOpcode::LOADH,
            ]
            .iter()
            .any(|op| instruction.opcode == op.global_opcode())
            && instruction.e == F::new(2)
        {
            // The original pointer remains frame-relative, including private stack and table
            // pointers. Only this adapter address reaches the shared memory bus.
            self.exe.program.push_instruction(Instruction::from_usize(
                BaseAluOpcode::ADD.global_opcode(),
                [
                    UNIFIED_ADDRESS as usize,
                    instruction.b.as_canonical_u32() as usize,
                    UNIFIED_BASE as usize,
                    1,
                    1,
                ],
            ));
            instruction.b = F::new(UNIFIED_ADDRESS);
        }
        self.exe.program.push_instruction(instruction);
    }

    fn init_word(&mut self, address: u32, value: u32) {
        for (i, byte) in value.to_le_bytes().into_iter().enumerate() {
            self.exe.init_memory.insert((2, address + i as u32), byte);
        }
    }

    /// Commits the code identity and the complete invocation, including unused inputs, to
    /// initial memory. The verifier reconstructs this memory; the instructions only read it.
    fn invocation(
        &mut self,
        domain: &[u8],
        program: &RwasmProgram,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<()> {
        let fuel_limit = if self.fuel_metering { fuel_limit } else { 0 };
        let mut metadata = domain.to_vec();
        metadata.extend_from_slice(&program.code_hash);
        metadata.extend_from_slice(&program.limits.statement_bytes());
        ensure!(metadata.len() <= 1024, "statement metadata overflow");
        ensure!(
            inputs.len() <= crate::program::MAX_INPUTS,
            "too many input parameters"
        );
        for (i, byte) in metadata.into_iter().enumerate() {
            self.exe
                .init_memory
                .insert((2, METADATA_ADDRESS + i as u32), byte);
        }
        self.init_word(FUEL_LIMIT_LO, fuel_limit as u32);
        self.init_word(FUEL_LIMIT_HI, (fuel_limit >> 32) as u32);
        self.init_word(FUEL_UNLIMITED, u32::from(fuel_limit == u64::MAX));
        self.init_word(INPUT_COUNT, inputs.len() as u32);
        for (i, &input) in inputs.iter().enumerate() {
            self.init_word(INPUTS + 4 * i as u32, input);
        }
        Ok(())
    }

    fn reveal(&mut self, source: u32, offset: usize) {
        if self.unified.is_some() {
            self.memory_instruction(
                Rv32LoadStoreOpcode::STOREW,
                source,
                0,
                UNIFIED_JOURNAL + offset as u32,
            );
            return;
        }
        // STOREW into OpenVM's authenticated public-value address space. Register zero
        // is initialized to zero and is never written by this lowering.
        self.emit(Instruction::from_usize(
            Rv32LoadStoreOpcode::STOREW.global_opcode(),
            [source as usize, 0, offset, 1, 3, 1, 0],
        ));
    }

    /// Traps with `OutOfFuel` unless the public fuel limit covers the static prefix `required`.
    /// The canonical store fails a charge exactly when total consumption would exceed the limit.
    fn fuel_check(&mut self, required: u64, consumed: u64) -> Result<()> {
        let exit = self.trap_exit(TrapCode::OutOfFuel, consumed);
        let limit = self.temporary(None)?;
        let bound = self.temporary(None)?;
        self.memory_instruction(Rv32LoadStoreOpcode::LOADW, limit, 0, FUEL_LIMIT_HI);
        let covered = if required >> 32 == 0 {
            self.branch(BranchEqualOpcode::BNE, limit, 0)
        } else {
            self.constant(bound, (required >> 32) as u32)?;
            self.trap_branch(BranchLessThanOpcode::BLTU, limit, bound, exit);
            self.branch(BranchLessThanOpcode::BLTU, bound, limit)
        };
        self.memory_instruction(Rv32LoadStoreOpcode::LOADW, limit, 0, FUEL_LIMIT_LO);
        self.constant(bound, required as u32)?;
        self.trap_branch(BranchLessThanOpcode::BLTU, limit, bound, exit);
        self.patch_branch(covered, self.exe.program.len())
    }

    /// Publishes the outcome of the straight-line path. `consumed` is the static fuel prefix; the
    /// remaining fuel is derived from the committed limit inside the proof. Every fuel check
    /// leading here has passed, so the subtraction cannot borrow out.
    fn finish(&mut self, result: u32, trap: Option<TrapCode>, consumed: u64) -> Result<()> {
        self.reveal(result, 0);
        // No stack values are needed after the result is written. Trap exits use constants
        // only, so their allocation must not depend on the success path's stack aliases.
        self.stack.clear();
        self.scratch.clear();
        for (offset, value) in [
            (4, trap.map_or(0, |code| code as u32 + 1)),
            (8, consumed as u32),
            (12, (consumed >> 32) as u32),
        ] {
            let reg = self.temporary(Some(value))?;
            self.reveal(reg, offset);
            self.scratch.clear();
        }
        if !self.fuel_metering {
            for offset in [16, 20, 24, 28] {
                self.reveal(0, offset);
            }
            self.emit(Instruction {
                opcode: SystemOpcode::TERMINATE.global_opcode(),
                ..Default::default()
            });
            return Ok(());
        }
        let low = self.temporary(None)?;
        let high = self.temporary(None)?;
        let borrow = self.temporary(None)?;
        self.memory_instruction(Rv32LoadStoreOpcode::LOADW, low, 0, FUEL_LIMIT_LO);
        self.memory_instruction(Rv32LoadStoreOpcode::LOADW, high, 0, FUEL_LIMIT_HI);
        self.compute_imm(LessThanOpcode::SLTU, borrow, low, consumed as u32)?;
        self.compute_imm(BaseAluOpcode::SUB, low, low, consumed as u32)?;
        self.compute_imm(BaseAluOpcode::SUB, high, high, (consumed >> 32) as u32)?;
        self.compute(BaseAluOpcode::SUB, high, high, borrow);
        for (reg, offset) in [(low, 16), (high, 20), (0, 24), (0, 28)] {
            self.reveal(reg, offset);
        }
        self.emit(Instruction {
            opcode: SystemOpcode::TERMINATE.global_opcode(),
            ..Default::default()
        });
        Ok(())
    }

    fn patch_branch(&mut self, at: usize, target: usize) -> Result<()> {
        self.forget_facts();
        let distance = (target as i64 - at as i64) * i64::from(DEFAULT_PC_STEP);
        ensure!(
            at < self.exe.program.len() && target <= self.exe.program.len(),
            "invalid native branch target"
        );
        ensure!(
            distance.unsigned_abs() < u64::from(F::ORDER_U32 / 2)
                && (target as u64) * u64::from(DEFAULT_PC_STEP) <= u64::from(MAX_ALLOWED_PC),
            "native branch exceeds unambiguous field/PC range"
        );
        self.exe.program.instructions_and_debug_infos[at]
            .as_mut()
            .unwrap()
            .0
            .c = if distance < 0 {
            -F::new((-distance) as u32)
        } else {
            F::new(distance as u32)
        };
        Ok(())
    }
}

pub(crate) fn lower(
    program: &RwasmProgram,
    inputs: &[u32],
    fuel_limit: u64,
) -> Result<LoweredProgram> {
    ensure!(inputs.len() == program.input_count, "input count mismatch");
    if program.general {
        return general::lower(program, inputs, fuel_limit);
    }
    // The choice of path depends on the module alone, never on the invocation.
    match lower_static(program, inputs, fuel_limit) {
        Ok(lowered) => Ok(lowered),
        Err(error)
            if [
                "register pressure",
                "prototype stack",
                "prototype locals",
                "static fuel prefix",
            ]
            .iter()
            .any(|message| error.to_string().contains(message)) =>
        {
            general::lower(program, inputs, fuel_limit)
        }
        Err(error) => Err(error),
    }
}

fn lower_static(program: &RwasmProgram, inputs: &[u32], fuel_limit: u64) -> Result<LoweredProgram> {
    let mut lowerer = Lowerer {
        unified: None,
        exe: VmExe::new(Program::new_empty(0)),
        limits: program.limits,
        stack: Vec::new(),
        scratch: Vec::new(),
        peak: 0,
        exits: Vec::new(),
        reserved: Vec::new(),
        fuel_metering: program.options.fuel_metering,
        constants: BTreeMap::new(),
        checked_addresses: BTreeMap::new(),
        minimum_memory: program.memory.as_ref().map_or(0, |m| m.len()) as u64,
        memory_optimizations: program.options.optimize_memory,
        batch_steps: false,
        pending_steps: 0,
        memory_slow_paths: BTreeMap::new(),
        memory_island_start: 0,
    };
    // Initial-memory commitment binds the canonical code identity and the entire invocation,
    // including unused inputs. The verifier reconstructs this memory and the lowered program.
    lowerer.invocation(b"rwasm-openvm/statement/v5\0", program, inputs, fuel_limit)?;
    for index in 0..inputs.len() {
        let reg = lowerer.register(None)?;
        lowerer.memory_instruction(
            Rv32LoadStoreOpcode::LOADW,
            reg,
            0,
            INPUTS + 4 * index as u32,
        );
        lowerer.push(reg)?;
    }
    memory::initialize(&mut lowerer, program);

    let mut pc = program.module.source_pc as usize;
    // Fuel consumed by the instructions lowered so far: a property of the code, not of the limit.
    let mut consumed = 0u64;
    let mut trap = None;
    let mut visited = 0;
    loop {
        ensure!(
            visited < program.limits.max_execution_steps as usize,
            "static control flow exceeds the prototype bound"
        );
        visited += 1;
        let opcode = *program
            .module
            .code_section
            .get(pc)
            .context("invalid canonical program counter")?;
        pc += 1;
        match opcode {
            Opcode::ReturnCallInternal(target) => pc = target as usize,
            Opcode::SignatureCheck(signature) => lowerer.signature_check(signature, consumed)?,
            Opcode::StackCheck(height) => {
                ensure!(
                    lowerer.stack.len() + height as usize <= MAX_STACK_SLOTS,
                    "prototype stack reservation limit exceeded"
                );
            }
            Opcode::ConsumeFuel(charge) => {
                if charge != 0 {
                    let required = consumed
                        .checked_add(charge as u64)
                        .context("static fuel prefix overflow")?;
                    lowerer.fuel_check(required, consumed)?;
                    consumed = required;
                }
            }
            Opcode::I32Const(value) => {
                let reg = lowerer.register(Some(value.to_bits()))?;
                lowerer.push(reg)?;
            }
            Opcode::LocalGet(depth) => {
                let index = lowerer.slot(depth as usize)?;
                let reg = lowerer.stack[index];
                lowerer.push(reg)?;
            }
            Opcode::LocalSet(depth) => {
                let reg = lowerer.pop()?;
                let index = lowerer.slot(depth as usize)?;
                lowerer.stack[index] = reg;
            }
            Opcode::LocalTee(depth) => {
                let reg = *lowerer.stack.last().context("empty stack in local.tee")?;
                let index = lowerer.slot(depth as usize)?;
                lowerer.stack[index] = reg;
            }
            Opcode::Drop => {
                lowerer.pop()?;
            }
            Opcode::BulkDrop(count) => {
                ensure!(count as usize <= lowerer.stack.len(), "invalid bulk drop");
                lowerer.stack.truncate(lowerer.stack.len() - count as usize);
            }
            Opcode::BulkConst(count) => {
                ensure!(
                    lowerer.stack.len() + count as usize <= MAX_STACK_SLOTS,
                    "prototype locals limit exceeded"
                );
                for _ in 0..count {
                    lowerer.push(0)?;
                }
            }
            opcode if integer::supported(opcode) => lowerer.integer(opcode, consumed)?,
            opcode if memory::supported(opcode) => lowerer.memory(opcode, consumed)?,
            Opcode::Unreachable => {
                trap = Some(TrapCode::UnreachableCodeReached);
                break;
            }
            Opcode::Trap(code) => {
                trap = Some(code);
                break;
            }
            Opcode::Return => break,
            _ => anyhow::bail!("unsupported rWasm opcode at pc {}: {opcode:?}", pc - 1),
        }
        // A multi-instruction lowering must keep consumed operands and intermediate
        // registers alive until its final read, even when no stack alias remains.
        lowerer.scratch.clear();
        lowerer.check_capacity()?;
    }
    let result = if trap.is_none() {
        ensure!(
            lowerer.stack.len() == 1,
            "canonical result stack shape mismatch"
        );
        lowerer.stack[0]
    } else {
        0
    };
    lowerer.finish(result, trap, consumed)?;
    let exits = std::mem::take(&mut lowerer.exits);
    for exit in exits {
        let target = lowerer.exe.program.len();
        for branch in exit.branches {
            lowerer.patch_branch(branch, target)?;
        }
        lowerer.finish(0, Some(exit.trap), exit.consumed)?;
    }
    lowerer.emit_memory_slow_paths()?;
    lowerer.check_capacity()?;
    let stats = LoweringStats {
        register_ir_nodes: 0,
        register_ir_regions: 0,
        canonical_opcodes: program.module.code_section.len(),
        visited_opcodes: visited,
        openvm_instructions: lowerer.exe.program.len(),
        peak_stack_slots: lowerer.peak,
    };
    Ok(LoweredProgram {
        exec_yields: Vec::new(),
        reentry_pc: None,
        exe: lowerer.exe,
        stats,
        general: false,
    })
}
