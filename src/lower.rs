use anyhow::{ensure, Context, Result};
use openvm_instructions::{
    exe::VmExe,
    instruction::Instruction,
    program::{Program, DEFAULT_PC_STEP},
    LocalOpcode, SystemOpcode,
};
use openvm_rv32im_transpiler::Rv32LoadStoreOpcode;
use openvm_stark_backend::p3_field::PrimeField32;
use openvm_stark_sdk::p3_baby_bear::BabyBear;
use rwasm::{Opcode, TrapCode};
use serde::{Deserialize, Serialize};

use crate::{
    program::{MAX_CODE_LEN, MAX_STACK_SLOTS},
    RwasmProgram,
};

pub(crate) mod general;
pub(crate) mod integer;
pub(crate) mod memory;

pub(crate) const PUBLIC_VALUES: usize = 32;
pub(crate) const REGISTER_BYTES: usize = 32 * 4;
const METADATA_ADDRESS: u32 = 1 << 15;
pub(crate) type F = BabyBear;

/// A trapped execution has no result; the result field is then normalized to zero.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionOutcome {
    pub result: u32,
    pub trap: Option<u8>,
    pub fuel_consumed: u64,
    pub fuel_remaining: u64,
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
        let status = word(4);
        ensure!(status <= u8::MAX as u32 + 1, "invalid execution status");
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
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoweringStats {
    pub canonical_opcodes: usize,
    pub visited_opcodes: usize,
    pub openvm_instructions: usize,
    pub peak_stack_slots: usize,
}

pub(crate) struct LoweredProgram {
    pub exe: VmExe<F>,
    pub stats: LoweringStats,
}

/// Stack locations are resolved statically to physical RV32 registers, preserving live aliases.
/// No input-dependent computation is evaluated by the lowerer.
struct Lowerer {
    exe: VmExe<F>,
    next_constant: u32,
    stack: Vec<u32>,
    scratch: Vec<u32>,
    peak: usize,
    exits: Vec<TrapExit>,
    reserved: Vec<u32>,
    constants: Option<std::collections::BTreeMap<u32, u32>>,
}

struct TrapExit {
    branches: Vec<usize>,
    trap: TrapCode,
    remaining: u64,
}

impl Lowerer {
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
        if let Some(value) = initial {
            self.constant(address, value)?;
        }
        Ok(address)
    }

    fn constant(&mut self, address: u32, value: u32) -> Result<()> {
        ensure!(address != 0, "cannot overwrite the zero register");
        let cached = self
            .constants
            .as_ref()
            .and_then(|pool| pool.get(&value))
            .copied();
        let constant_address = if let Some(address) = cached {
            address
        } else {
            ensure!(
                self.next_constant + 4 <= METADATA_ADDRESS,
                "constant pool budget exceeded"
            );
            let address = self.next_constant;
            self.next_constant += 4;
            for (i, byte) in value.to_le_bytes().into_iter().enumerate() {
                self.exe.init_memory.insert((2, address + i as u32), byte);
            }
            if let Some(pool) = &mut self.constants {
                pool.insert(value, address);
            }
            address
        };
        self.emit(Instruction::from_usize(
            Rv32LoadStoreOpcode::LOADW.global_opcode(),
            [address as usize, 0, constant_address as usize, 1, 2, 1, 0],
        ));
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

    fn emit(&mut self, instruction: Instruction<F>) {
        self.exe.program.push_instruction(instruction);
    }

    fn reveal(&mut self, source: u32, offset: usize) {
        // STOREW into OpenVM's authenticated public-value address space. Register zero
        // is initialized to zero and is never written by this lowering.
        self.emit(Instruction::from_usize(
            Rv32LoadStoreOpcode::STOREW.global_opcode(),
            [source as usize, 0, offset, 1, 3, 1, 0],
        ));
    }

    fn finish(
        &mut self,
        result: u32,
        trap: Option<TrapCode>,
        remaining: u64,
        fuel_limit: u64,
    ) -> Result<()> {
        self.reveal(result, 0);
        // No stack values are needed after the result is written. Trap exits use constants
        // only, so their allocation must not depend on the success path's stack aliases.
        self.stack.clear();
        self.scratch.clear();
        let consumed = fuel_limit - remaining;
        let values = [
            trap.map_or(0, |code| code as u32 + 1),
            consumed as u32,
            (consumed >> 32) as u32,
            remaining as u32,
            (remaining >> 32) as u32,
            0,
            0,
        ];
        for (i, value) in values.into_iter().enumerate() {
            let reg = self.register(Some(value))?;
            self.reveal(reg, 4 * (i + 1));
        }
        self.emit(Instruction {
            opcode: SystemOpcode::TERMINATE.global_opcode(),
            ..Default::default()
        });
        Ok(())
    }

    fn patch_branch(&mut self, at: usize, target: usize) -> Result<()> {
        let distance = (target as i64 - at as i64) * i64::from(DEFAULT_PC_STEP);
        ensure!(
            distance.unsigned_abs() < (1 << 20),
            "internal branch exceeds prototype bound"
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
    match lower_static(program, inputs, fuel_limit) {
        Ok(lowered) => Ok(lowered),
        Err(error)
            if [
                "register pressure",
                "constant pool budget",
                "prototype stack",
                "prototype locals",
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
        exe: VmExe::new(Program::new_empty(0)),
        next_constant: 0,
        stack: Vec::new(),
        scratch: Vec::new(),
        peak: 0,
        exits: Vec::new(),
        reserved: Vec::new(),
        constants: None,
    };
    for &value in inputs {
        let reg = lowerer.register(Some(value))?;
        lowerer.push(reg)?;
    }
    // Initial-memory commitment binds the canonical code identity and the entire invocation,
    // including unused inputs. The verifier reconstructs this memory and the lowered program.
    let mut metadata = b"rwasm-openvm/statement/v3\0".to_vec();
    metadata.extend_from_slice(&program.code_hash);
    metadata.extend_from_slice(&fuel_limit.to_le_bytes());
    metadata.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    for input in inputs {
        metadata.extend_from_slice(&input.to_le_bytes());
    }
    for (i, byte) in metadata.into_iter().enumerate() {
        lowerer
            .exe
            .init_memory
            .insert((2, METADATA_ADDRESS + i as u32), byte);
    }
    memory::initialize(&mut lowerer, program);

    let mut pc = program.module.source_pc as usize;
    let mut remaining = fuel_limit;
    let mut trap = None;
    let mut visited = 0;
    loop {
        ensure!(
            visited < MAX_CODE_LEN,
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
            Opcode::SignatureCheck(signature) => lowerer.signature_check(signature, remaining)?,
            Opcode::StackCheck(height) => {
                ensure!(
                    lowerer.stack.len() + height as usize <= MAX_STACK_SLOTS,
                    "prototype stack reservation limit exceeded"
                );
            }
            Opcode::ConsumeFuel(charge) => {
                let Some(next) = remaining.checked_sub(charge as u64) else {
                    trap = Some(TrapCode::OutOfFuel);
                    break;
                };
                remaining = next;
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
            opcode if integer::supported(opcode) => lowerer.integer(opcode, remaining)?,
            opcode if memory::supported(opcode) => lowerer.memory(opcode, remaining)?,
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
    lowerer.finish(result, trap, remaining, fuel_limit)?;
    let exits = std::mem::take(&mut lowerer.exits);
    for exit in exits {
        let target = lowerer.exe.program.len();
        for branch in exit.branches {
            lowerer.patch_branch(branch, target)?;
        }
        lowerer.finish(0, Some(exit.trap), exit.remaining, fuel_limit)?;
    }
    let stats = LoweringStats {
        canonical_opcodes: program.module.code_section.len(),
        visited_opcodes: visited,
        openvm_instructions: lowerer.exe.program.len(),
        peak_stack_slots: lowerer.peak,
    };
    Ok(LoweredProgram {
        exe: lowerer.exe,
        stats,
    })
}
