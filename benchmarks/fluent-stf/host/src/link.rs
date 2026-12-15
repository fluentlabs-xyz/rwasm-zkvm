//! Deterministic reconstruction of the approved root/native executable.
use crate::{
    plan::{Action, Invocation, Plan},
    Discovery,
};
use anyhow::{ensure, Context, Result};
use elf::{endian::LittleEndian, ElfBytes};
use fluent_native_abi::{
    APP_ARENA_BYTES, DATA_POINTER_WORD, REPLY_CAPACITY, REPLY_OFFSET, REPLY_WORDS, ROOT_STATE_BYTES,
};
use openvm_instructions::{exe::VmExe, instruction::Instruction, LocalOpcode, SystemOpcode};
use openvm_rv32im_transpiler::{
    BaseAluOpcode as Alu, BranchEqualOpcode as Branch, BranchLessThanOpcode as BranchLt,
    Rv32JalLuiOpcode as Lui, Rv32JalrOpcode as Jalr, Rv32LoadStoreOpcode as Mem,
};
use openvm_stark_backend::p3_field::{PrimeCharacteristicRing, PrimeField32};
use openvm_stark_sdk::p3_baby_bear::BabyBear as F;

pub fn symbol(elf: &[u8], name: &str) -> Result<(u32, u32)> {
    let parsed = ElfBytes::<LittleEndian>::minimal_parse(elf)?;
    let (symbols, strings) = parsed.symbol_table()?.context("missing root ELF symbols")?;
    let symbol = symbols
        .iter()
        .find(|symbol| strings.get(symbol.st_name as usize).ok() == Some(name))
        .context("missing native bridge symbol")?;
    Ok((symbol.st_value.try_into()?, symbol.st_size.try_into()?))
}
/// ELF BSS is implicit zero memory in OpenVM. Skip materializing those zero words in the
/// decoder while preserving every loaded byte, instruction, symbol and `_end` heap boundary.
pub fn sparse_elf(elf: &[u8]) -> Result<Vec<u8>> {
    ensure!(
        elf.len() >= 52 && elf.starts_with(b"\x7fELF") && elf[4] == 1 && elf[5] == 1,
        "expected little-endian RV32 ELF"
    );
    let read = |offset| u32::from_le_bytes(elf[offset..offset + 4].try_into().unwrap());
    let start = read(28) as usize;
    let size = u16::from_le_bytes(elf[42..44].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(elf[44..46].try_into().unwrap()) as usize;
    ensure!(
        size >= 32
            && start
                .checked_add(size * count)
                .is_some_and(|end| end <= elf.len()),
        "invalid ELF program headers"
    );
    let mut result = elf.to_vec();
    for index in 0..count {
        let at = start + index * size;
        if read(at) == 1 {
            let files = read(at + 16);
            let memory = read(at + 20);
            ensure!(files <= memory, "ELF file bytes exceed memory extent");
            result[at + 20..at + 24].copy_from_slice(&files.to_le_bytes());
        }
    }
    Ok(result)
}
struct Assembly {
    exe: VmExe<F>,
    failures: Vec<usize>,
}
impl Assembly {
    fn pc(&self) -> u32 {
        self.exe.program.pc_base + self.exe.program.len() as u32 * 4
    }
    fn emit(&mut self, opcode: impl LocalOpcode, args: &[usize]) -> usize {
        let index = self.exe.program.len();
        let mut operands = [0; 7];
        operands[..args.len()].copy_from_slice(args);
        self.exe
            .program
            .push_instruction(Instruction::from_usize(opcode.global_opcode(), operands));
        index
    }
    fn set(&mut self, register: u32, value: u32) {
        self.emit(
            Lui::LUI,
            &[register as usize, 0, (value >> 12) as usize, 1, 0, 1],
        );
        self.emit(
            Alu::OR,
            &[
                register as usize,
                register as usize,
                (value & 0xfff) as usize,
                1,
                0,
            ],
        );
    }
    fn mem(&mut self, op: Mem, value: u32, base: u32, offset: u32) {
        self.emit(
            op,
            &[value as usize, base as usize, offset as usize, 1, 2, 1, 0],
        );
    }
    fn patch(&mut self, index: usize, target: u32) -> Result<()> {
        let source = self.exe.program.pc_base + index as u32 * 4;
        let delta = i64::from(target) - i64::from(source);
        ensure!(
            delta.unsigned_abs() < u64::from(F::ORDER_U32 / 2),
            "root bridge jump exceeds field range"
        );
        self.exe.program.instructions_and_debug_infos[index]
            .as_mut()
            .unwrap()
            .0
            .c = if delta < 0 {
            -F::from_u32((-delta) as u32)
        } else {
            F::from_u32(delta as u32)
        };
        Ok(())
    }
    fn jump(&mut self, target: u32) -> Result<()> {
        let at = self.emit(Branch::BEQ, &[0, 0, 0, 1, 1]);
        self.patch(at, target)
    }
    fn reject_if_different(&mut self, left: u32, right: u32) {
        let at = self.emit(Branch::BNE, &[left as usize, right as usize, 0, 1, 1]);
        self.failures.push(at);
    }
    fn expect_word(&mut self, base: u32, offset: u32, value: u32) {
        self.mem(Mem::LOADW, 8, base, offset);
        self.set(12, value);
        self.reject_if_different(8, 12);
    }
    fn copy(&mut self, destination: u32, source: u32, length: usize) -> Result<()> {
        if length == 0 {
            return Ok(());
        }
        self.set(4, source);
        self.set(8, destination);
        let words = if (destination | source).is_multiple_of(4) {
            length / 4
        } else {
            0
        };
        if words > 0 {
            self.copy_loop(words, 4)?;
        }
        let tail = length - words * 4;
        if tail > 0 {
            self.copy_loop(tail, 1)?;
        }
        Ok(())
    }
    fn copy_loop(&mut self, count: usize, width: u32) -> Result<()> {
        self.set(12, count.try_into()?);
        self.set(24, width);
        let head = self.pc();
        self.mem(if width == 4 { Mem::LOADW } else { Mem::LOADBU }, 16, 4, 0);
        self.mem(if width == 4 { Mem::STOREW } else { Mem::STOREB }, 16, 8, 0);
        for register in [4, 8] {
            self.emit(Alu::ADD, &[register, register, 24, 1, 1]);
        }
        self.emit(Alu::SUB, &[12, 12, 1, 1, 0]);
        let at = self.emit(Branch::BNE, &[12, 0, 0, 1, 1]);
        self.patch(at, head)
    }
    /// A bounds-checked computed jump into a table of unconditional branches.
    fn dispatch_table(&mut self, count: usize) -> Result<Vec<usize>> {
        self.set(8, count.try_into()?);
        let reject = self.emit(BranchLt::BGEU, &[4, 8, 0, 1, 1]);
        self.failures.push(reject);
        self.emit(Alu::ADD, &[4, 4, 4, 1, 1]);
        self.emit(Alu::ADD, &[4, 4, 4, 1, 1]);
        let table = self.pc() + 16; // two constant instructions, add, jalr
        self.set(8, table);
        self.emit(Alu::ADD, &[4, 4, 8, 1, 1]);
        self.emit(Jalr::JALR, &[0, 4, 0, 1, 0]);
        debug_assert_eq!(self.pc(), table);
        Ok((0..count)
            .map(|_| self.emit(Branch::BEQ, &[0, 0, 0, 1, 1]))
            .collect())
    }
}
fn branch(target: u32, source: u32) -> Result<Instruction<F>> {
    let delta = i64::from(target) - i64::from(source);
    ensure!(
        delta.unsigned_abs() < u64::from(F::ORDER_U32 / 2),
        "bridge branch exceeds range"
    );
    let mut instruction = Instruction::from_usize(Branch::BEQ.global_opcode(), [0, 0, 0, 1, 1]);
    instruction.c = if delta < 0 {
        -F::from_u32((-delta) as u32)
    } else {
        F::from_u32(delta as u32)
    };
    Ok(instruction)
}

// The root calls an extern-C function: preserve ra/sp/gp/tp and the RV32 callee-saved
// registers. Applications suspend at arbitrary PCs and retain the complete register set.
const ROOT_REGISTERS: &[u32] = &[
    4, 8, 12, 16, 32, 36, 72, 76, 80, 84, 88, 92, 96, 100, 104, 108,
];
const SAVE: u32 = 0x6100;
const RESUME: u32 = 0x6180;
const CURSOR: u32 = 128;
const CONTROL: u32 = 132;
const EVENT: u32 = 136;
const INSTANCE: u32 = 140;
struct Metadata {
    reply: [u32; REPLY_WORDS],
    output: u32,
    input: u32,
    returns: u32,
    hash: u32,
    request: u32,
}

impl Assembly {
    fn put(&mut self, address: u32, value: u32) {
        self.set(120, address);
        self.set(8, value);
        self.mem(Mem::STOREW, 8, 120, 0);
    }
    fn expect(&mut self, address: u32, value: u32) {
        self.set(120, address);
        self.expect_word(120, 0, value);
    }
    fn bytes_at(&mut self, left: u32, right: u32, length: usize) -> Result<()> {
        self.set(4, left);
        self.bytes_register(4, right, length)
    }
    fn bytes_register(&mut self, left: u32, right: u32, length: usize) -> Result<()> {
        if length == 0 {
            return Ok(());
        }
        if left != 4 {
            self.emit(Alu::ADD, &[4, left as usize, 0, 1, 1]);
        }
        self.set(8, right);
        if length >= 4 {
            // Dynamic root and Wasm pointers may be unaligned: retain the byte path.
            self.emit(Alu::OR, &[28, 4, 8, 1, 1]);
            self.emit(Alu::AND, &[28, 28, 3, 1, 0]);
            let fallback = self.emit(Branch::BNE, &[28, 0, 0, 1, 1]);
            self.compare_loop(length / 4, 4)?;
            if !length.is_multiple_of(4) {
                self.compare_loop(length % 4, 1)?;
            }
            let done = self.emit(Branch::BEQ, &[0, 0, 0, 1, 1]);
            self.patch(fallback, self.pc())?;
            self.compare_loop(length, 1)?;
            self.patch(done, self.pc())?;
        } else {
            self.compare_loop(length, 1)?;
        }
        Ok(())
    }
    fn compare_loop(&mut self, count: usize, width: u32) -> Result<()> {
        self.set(12, count.try_into()?);
        self.set(24, width);
        let head = self.pc();
        let op = if width == 4 { Mem::LOADW } else { Mem::LOADBU };
        self.mem(op, 16, 4, 0);
        self.mem(op, 20, 8, 0);
        self.reject_if_different(16, 20);
        for register in [4, 8] {
            self.emit(Alu::ADD, &[register, register, 24, 1, 1]);
        }
        self.emit(Alu::SUB, &[12, 12, 1, 1, 0]);
        let at = self.emit(Branch::BNE, &[12, 0, 0, 1, 1]);
        self.patch(at, head)
    }
    fn save(&mut self, address: u32) {
        self.save_registers(address, &(4..124).step_by(4).collect::<Vec<_>>());
    }
    fn save_registers(&mut self, address: u32, registers: &[u32]) {
        self.set(124, address);
        for &register in registers {
            self.mem(Mem::STOREW, register, 124, register);
        }
    }
    fn restore_registers(&mut self, address: u32, registers: &[u32]) {
        self.set(124, address);
        for &register in registers {
            self.mem(Mem::LOADW, register, 124, register);
        }
    }
    fn restore(&mut self, address: u32) {
        self.restore_registers(address, &(4..124).step_by(4).collect::<Vec<_>>());
    }
    fn range(&mut self, size: u32, offset: u32, length: u32) -> Result<()> {
        let end = offset
            .checked_add(length)
            .context("native read range overflow")?;
        self.set(120, size);
        self.mem(Mem::LOADW, 8, 120, 0);
        self.set(12, end);
        let at = self.emit(BranchLt::BLTU, &[8, 12, 0, 1, 1]);
        self.failures.push(at);
        Ok(())
    }
    fn root_reply(&mut self, arena: u32, metadata: &Metadata, marker: u32) -> Result<()> {
        self.set(124, arena);
        self.mem(Mem::LOADW, 28, 124, CONTROL);
        for (index, word) in metadata.reply.iter().enumerate() {
            self.set(8, *word);
            self.mem(Mem::STOREW, 8, 28, REPLY_OFFSET + index as u32 * 4);
        }
        self.restore_registers(arena, ROOT_REGISTERS);
        self.jump(marker + 4)
    }
    fn context(
        &mut self,
        image: &rwasm_openvm::UnifiedFrameProgram,
        context: &Invocation,
        metadata: &Metadata,
    ) -> Result<()> {
        let layout = &image.bridge;
        ensure!(
            context.input.len() <= layout.input_capacity as usize
                && context.returns.len() <= layout.return_capacity as usize,
            "native context exceeds placed buffers"
        );
        self.copy(layout.input_address, metadata.input, context.input.len())?;
        self.copy(
            layout.return_address,
            metadata.returns,
            context.returns.len(),
        )?;
        for (address, value) in [
            (layout.output_control, 0),
            (layout.output_control + 4, 0),
            (layout.state_address, context.state),
            (layout.input_length, context.input.len() as u32),
            (layout.return_length, context.returns.len() as u32),
            (layout.fuel_address, context.fuel as u32),
            (layout.fuel_address + 4, (context.fuel >> 32) as u32),
            (
                layout.unlimited_address,
                u32::from(context.fuel == u64::MAX),
            ),
        ] {
            self.put(address, value);
        }
        for &(register, value) in &layout.register_reset {
            self.set(
                register,
                match register {
                    12 => context.fuel as u32,
                    16 => (context.fuel >> 32) as u32,
                    _ => value,
                },
            );
        }
        Ok(())
    }
}
fn reserve(exe: &mut VmExe<F>, next: &mut u32, bytes: &[u8], end: u32) -> Result<u32> {
    let address = *next;
    *next = address
        .checked_add(bytes.len().try_into()?)
        .and_then(|end| end.checked_add(3))
        .context("native metadata overflow")?
        & !3;
    ensure!(*next <= end, "native metadata arena exceeded");
    for (offset, byte) in bytes.iter().copied().enumerate() {
        ensure!(
            exe.init_memory
                .insert((2, address + offset as u32), byte)
                .is_none(),
            "native metadata overlaps root data"
        );
    }
    Ok(address)
}
fn decode_module(raw: &[u8]) -> Result<rwasm::RwasmModule> {
    let (inner, used): (rwasm::RwasmModuleInner, usize) =
        fluentbase_types::bincode::decode_from_slice(
            raw,
            fluentbase_types::bincode::config::legacy().with_limit::<{ 192 * 1024 * 1024 }>(),
        )?;
    ensure!(used == raw.len(), "trailing native module");
    Ok(inner.into())
}

pub struct LinkedProgram {
    pub exe: VmExe<F>,
    /// Half-open PC ranges; all remaining emitted instructions belong to the bridge.
    pub regions: Vec<(String, u32, u32)>,
}
pub fn link(exe: VmExe<F>, elf: &[u8], discovery: &Discovery) -> Result<VmExe<F>> {
    Ok(link_profiled(exe, elf, discovery)?.exe)
}
pub fn link_profiled(exe: VmExe<F>, elf: &[u8], discovery: &Discovery) -> Result<LinkedProgram> {
    let plan = Plan::new(discovery)?;
    let (marker, _) = symbol(elf, "fluent_native_dispatch")?;
    let (arena, size) = symbol(elf, "FLUENT_NATIVE_ARENA")?;
    ensure!(
        size as usize == ROOT_STATE_BYTES + APP_ARENA_BYTES,
        "root native arena layout mismatch"
    );
    let arena_end = arena.checked_add(size).context("root arena overflow")?;
    ensure!(
        arena.is_multiple_of(4) && arena_end < 1 << 29,
        "invalid root native arena"
    );
    ensure!(
        marker >= exe.program.pc_base && (marker - exe.program.pc_base).is_multiple_of(4),
        "invalid native marker"
    );
    let marker_index = ((marker - exe.program.pc_base) / 4) as usize;
    let original = exe.program.len();
    let mut regions = vec![(
        "root".into(),
        exe.program.pc_base,
        exe.program.pc_base + original as u32 * 4,
    )];
    let terminations: Vec<_> = exe
        .program
        .instructions_and_debug_infos
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| {
            let instruction = &entry.as_ref()?.0;
            (instruction.opcode == SystemOpcode::TERMINATE.global_opcode()
                && instruction.c == F::ZERO)
                .then_some(index)
        })
        .collect();
    let mut asm = Assembly {
        exe,
        failures: vec![],
    };
    let mut memory = arena + ROOT_STATE_BYTES as u32;
    let mut metadata = vec![];
    for (index, record) in discovery.records.iter().enumerate() {
        ensure!(
            record
                .reply
                .output
                .len()
                .checked_add(record.reply.return_data.len())
                .is_some_and(|len| len <= REPLY_CAPACITY),
            "root reply exceeds bridge capacity"
        );
        let output = reserve(&mut asm.exe, &mut memory, &record.reply.output, arena_end)?;
        let returned_data = reserve(
            &mut asm.exe,
            &mut memory,
            &record.reply.return_data,
            arena_end,
        )?;
        let reply = record.reply.words(output, returned_data);
        let request = reserve(
            &mut asm.exe,
            &mut memory,
            record.call.request().data,
            arena_end,
        )?;
        let (input, returns, hash) = if let Action::Run {
            invocation, params, ..
        } = &plan.actions[index]
        {
            (
                reserve(&mut asm.exe, &mut memory, &invocation.input, arena_end)?,
                reserve(&mut asm.exe, &mut memory, &invocation.returns, arena_end)?,
                reserve(
                    &mut asm.exe,
                    &mut memory,
                    &params
                        .as_ref()
                        .map(|params| params.code_hash.0)
                        .unwrap_or_default(),
                    arena_end,
                )?,
            )
        } else {
            (0, 0, 0)
        };
        metadata.push(Metadata {
            reply,
            request,
            output,
            input,
            returns,
            hash,
        });
    }
    let mut images = vec![];
    let mut returns = vec![];
    for (instance_index, instance) in plan.instances.iter().enumerate() {
        let mut limits = rwasm_openvm::StatelessLimits::default();
        if instance.system {
            limits.frame.max_compiled_instructions = 1 << 20;
            limits.frame.max_native_instructions = 1 << 24;
            limits.frame.max_execution_steps = 1 << 30;
        }
        let compiler = rwasm_openvm::FrameProver::new_unified(limits)?;
        let frame = if instance.system {
            compiler.compile_system_runtime(&decode_module(&instance.raw)?, &instance.initial)?
        } else {
            compiler.compile_admitted(&instance.raw, &instance.initial, instance.calls.clone())?
        };
        let start = asm.pc();
        let image = compiler.place_frame(
            &frame,
            instance.input_capacity,
            instance.return_capacity,
            memory,
            start,
        )?;
        memory = memory
            .checked_add(image.memory_bytes)
            .context("native frame arena overflow")?;
        ensure!(memory <= arena_end, "native live memory capacity exceeded");
        let begin = asm.exe.program.len();
        regions.push((
            format!("application-{instance_index}"),
            start,
            start + image.executable.program.len() as u32 * 4,
        ));
        for (&key, &value) in &image.executable.init_memory {
            ensure!(
                asm.exe.init_memory.insert(key, value).is_none(),
                "native images overlap"
            );
        }
        ensure!(
            asm.exe
                .program
                .len()
                .checked_add(image.executable.program.len())
                .is_some_and(|len| len <= 1 << 22),
            "native executable capacity exceeded"
        );
        asm.exe.program.instructions_and_debug_infos.extend(
            image
                .executable
                .program
                .instructions_and_debug_infos
                .iter()
                .cloned(),
        );
        let completed: Vec<_> = (begin..asm.exe.program.len())
            .filter(|&index| {
                asm.exe.program.instructions_and_debug_infos[index]
                    .as_ref()
                    .is_some_and(|entry| {
                        entry.0.opcode == SystemOpcode::TERMINATE.global_opcode()
                            && entry.0.c == F::ZERO
                    })
            })
            .collect();
        let finish = asm.pc();
        asm.save_registers(image.memory_base + SAVE, &[12, 16]);
        asm.put(arena + EVENT, 2);
        asm.put(arena + INSTANCE, instance_index as u32);
        returns.push(asm.emit(Branch::BEQ, &[0, 0, 0, 1, 1]));
        for index in completed {
            asm.exe.program.instructions_and_debug_infos[index]
                .as_mut()
                .unwrap()
                .0 = branch(finish, asm.exe.program.pc_base + index as u32 * 4)?;
        }
        for &(at, resume) in &image.yields {
            let hook = asm.pc();
            asm.save(image.memory_base + SAVE);
            asm.put(image.memory_base + RESUME, start + resume as u32 * 4);
            asm.put(arena + EVENT, 1);
            asm.put(arena + INSTANCE, instance_index as u32);
            returns.push(asm.emit(Branch::BEQ, &[0, 0, 0, 1, 1]));
            let index = begin + at;
            asm.exe.program.instructions_and_debug_infos[index]
                .as_mut()
                .unwrap()
                .0 = branch(hook, asm.exe.program.pc_base + index as u32 * 4)?;
        }
        images.push(image);
    }
    let dispatch = asm.pc();
    asm.save_registers(arena, ROOT_REGISTERS);
    asm.set(124, arena);
    asm.mem(Mem::STOREW, 40, 124, CONTROL);
    asm.mem(Mem::LOADW, 4, 124, CURSOR);
    let cases = asm.dispatch_table(discovery.records.len())?;
    for (index, (record, action)) in discovery.records.iter().zip(&plan.actions).enumerate() {
        asm.patch(cases[index], asm.pc())?;
        asm.set(124, arena);
        asm.mem(Mem::LOADW, 28, 124, CONTROL);
        let request = record.call.request();
        for (word, value) in request.words.iter().enumerate() {
            if word == DATA_POINTER_WORD && !request.data.is_empty() {
                continue;
            }
            asm.expect_word(28, word as u32 * 4, *value);
        }
        if !request.data.is_empty() {
            asm.mem(Mem::LOADW, 4, 28, DATA_POINTER_WORD as u32 * 4);
            asm.bytes_register(4, metadata[index].request, request.data.len())?;
        }
        asm.put(arena + CURSOR, index as u32 + 1);
        match action {
            Action::Noop => asm.root_reply(arena, &metadata[index], marker)?,
            Action::Read {
                instance,
                offset,
                length,
            } => {
                let image = &images[*instance];
                asm.range(image.bridge.memory_size, *offset, *length)?;
                asm.bytes_at(
                    image.bridge.guest_memory + *offset,
                    metadata[index].output,
                    *length as usize,
                )?;
                asm.root_reply(arena, &metadata[index], marker)?;
            }
            Action::Run {
                instance,
                fresh,
                resume,
                invocation,
                ..
            } => {
                let image = &images[*instance];
                if *fresh {
                    for register in (4..128).step_by(4) {
                        asm.set(register, 0);
                    }
                    asm.jump(image.executable.pc_start)?;
                } else if *resume {
                    asm.restore(image.memory_base + SAVE);
                    asm.set(124, image.memory_base);
                    asm.set(120, image.memory_base + RESUME);
                    asm.mem(Mem::LOADW, 120, 120, 0);
                    asm.emit(Jalr::JALR, &[0, 120, 0, 1, 0]);
                } else {
                    asm.context(image, invocation, &metadata[index])?;
                    asm.jump(image.bridge.reentry_pc)?;
                }
            }
        }
    }
    let returned = asm.pc();
    for at in returns {
        asm.patch(at, returned)?;
    }
    asm.set(124, arena);
    asm.mem(Mem::LOADW, 4, 124, CURSOR);
    let verification = asm.dispatch_table(discovery.records.len() + 1)?;
    for (index, at) in verification.into_iter().enumerate() {
        if index == 0 || !matches!(plan.actions[index - 1], Action::Run { .. }) {
            asm.failures.push(at);
            continue;
        }
        let index = index - 1;
        asm.patch(at, asm.pc())?;
        let Action::Run {
            instance,
            invocation,
            remaining,
            params,
            ..
        } = &plan.actions[index]
        else {
            unreachable!()
        };
        let image = &images[*instance];
        let record = &discovery.records[index];
        let system = plan.instances[*instance].system;
        let suspended = !system && params.is_some();
        asm.expect(arena + INSTANCE, *instance as u32);
        asm.expect(arena + EVENT, if suspended { 1 } else { 2 });
        asm.expect(image.memory_base + SAVE + 12, *remaining as u32);
        asm.expect(image.memory_base + SAVE + 16, (*remaining >> 32) as u32);
        if suspended {
            let params = params.as_ref().unwrap();
            let c = image.bridge.exec_control;
            asm.expect(c + 12, params.input.start.try_into()?);
            asm.expect(c + 16, params.input.len().try_into()?);
            asm.expect(c + 20, params.fuel16_ptr);
            asm.expect(c + 24, params.state);
            asm.expect(c + 32, params.fuel_limit as u32);
            asm.expect(c + 36, (params.fuel_limit >> 32) as u32);
            asm.set(120, c + 8);
            asm.mem(Mem::LOADW, 4, 120, 0);
            asm.set(24, image.bridge.guest_memory);
            asm.emit(Alu::ADD, &[4, 4, 24, 1, 1]);
            asm.bytes_register(4, metadata[index].hash, 32)?;
        } else {
            let journal = image.journal_address;
            let result = if system {
                if record.reply.status > 0 {
                    fluentbase_types::ExitCode::InterruptionCalled.into_i32()
                } else {
                    record.reply.status
                }
            } else {
                0
            };
            asm.expect(journal, result as u32);
            asm.expect(journal + 4, 0);
            asm.expect(journal + 24, 0);
            let consumed = invocation.fuel - *remaining;
            asm.expect(journal + 8, consumed as u32);
            asm.expect(journal + 12, (consumed >> 32) as u32);
            asm.expect(journal + 16, *remaining as u32);
            asm.expect(journal + 20, (*remaining >> 32) as u32);
            asm.expect(journal + 28, record.reply.output.len() as u32);
            asm.bytes_at(
                image.output_address,
                metadata[index].output,
                record.reply.output.len(),
            )?;
        }
        asm.root_reply(arena, &metadata[index], marker)?;
    }
    let final_check = asm.pc();
    asm.expect(arena + CURSOR, discovery.records.len() as u32);
    asm.exe.program.push_instruction(Instruction {
        opcode: SystemOpcode::TERMINATE.global_opcode(),
        ..Default::default()
    });
    let failure = asm.pc();
    asm.exe.program.push_instruction(Instruction {
        opcode: SystemOpcode::TERMINATE.global_opcode(),
        c: F::ONE,
        ..Default::default()
    });
    for at in std::mem::take(&mut asm.failures) {
        asm.patch(at, failure)?;
    }
    ensure!(
        marker_index < original,
        "native dispatch marker outside root code"
    );
    asm.exe.program.instructions_and_debug_infos[marker_index]
        .as_mut()
        .unwrap()
        .0 = branch(dispatch, marker)?;
    for index in terminations {
        asm.exe.program.instructions_and_debug_infos[index]
            .as_mut()
            .unwrap()
            .0 = branch(final_check, asm.exe.program.pc_base + index as u32 * 4)?;
    }
    ensure!(
        asm.exe.program.len() <= 1 << 22,
        "full STF native program capacity exceeded"
    );
    Ok(LinkedProgram {
        exe: asm.exe,
        regions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bridge_words_preserve_unaligned_tails_and_reject_corrupt_bytes() -> Result<()> {
        use openvm_circuit::arch::SystemConfig;
        use openvm_instructions::program::Program;
        use openvm_sdk::{
            config::{AggregationConfig, AppConfig},
            Sdk, StdIn,
        };
        use openvm_sdk_config::{SdkSystemConfig, SdkVmConfig};
        use openvm_stark_sdk::config::app_params_with_100_bits_security;
        let config = SdkVmConfig::builder()
            .system(SdkSystemConfig {
                config: SystemConfig::default().with_public_values(32),
            })
            .rv32i(Default::default())
            .rv32m(Default::default())
            .io(Default::default())
            .keccak(Default::default())
            .build()
            .optimize();
        let sdk = Sdk::builder()
            .app_config(AppConfig::new(
                config,
                app_params_with_100_bits_security(20),
            ))
            .agg_params(AggregationConfig::default().params)
            .build()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut asm = Assembly {
            exe: VmExe::new(Program::new_empty(0)),
            failures: vec![],
        };
        let mut address = 0x10000;
        for left in 0..4 {
            for right in 0..4 {
                for length in [0, 1, 3, 4, 5, 7, 16, 63] {
                    let source = address + left;
                    let destination = address + 128 + right;
                    for byte in 0..length {
                        asm.exe.init_memory.insert(
                            (2, source + byte as u32),
                            (byte as u8).wrapping_mul(17).wrapping_add(3),
                        );
                    }
                    asm.copy(destination, source, length)?;
                    asm.bytes_at(destination, source, length)?;
                    address += 256;
                }
            }
        }
        // Verify the exact RV32 root ABI save set, including stack and return registers.
        for &register in ROOT_REGISTERS {
            asm.set(register, register * 17);
        }
        asm.save_registers(address, ROOT_REGISTERS);
        for &register in ROOT_REGISTERS {
            asm.set(register, 0xdead);
        }
        asm.restore_registers(address, ROOT_REGISTERS);
        for &register in ROOT_REGISTERS {
            asm.set(120, register * 17);
            asm.reject_if_different(register, 120);
        }
        for index in 0..3 {
            asm.set(4, index);
            let table = asm.dispatch_table(3)?;
            let mut ends = vec![];
            for (target, at) in table.into_iter().enumerate() {
                asm.patch(at, asm.pc())?;
                asm.set(16, target as u32);
                asm.set(20, index);
                asm.reject_if_different(16, 20);
                ends.push(asm.emit(Branch::BEQ, &[0, 0, 0, 1, 1]));
            }
            for at in ends {
                asm.patch(at, asm.pc())?;
            }
        }
        // This last comparison is also executed against altered committed data below.
        let expected = 0x90000;
        let actual = expected + 128;
        for byte in 0..64 {
            asm.exe.init_memory.insert((2, expected + byte), byte as u8);
            asm.exe.init_memory.insert((2, actual + byte), byte as u8);
        }
        asm.bytes_at(actual, expected, 63)?;
        asm.exe.program.push_instruction(Instruction {
            opcode: SystemOpcode::TERMINATE.global_opcode(),
            ..Default::default()
        });
        let failure = asm.pc();
        asm.exe.program.push_instruction(Instruction {
            opcode: SystemOpcode::TERMINATE.global_opcode(),
            c: F::ONE,
            ..Default::default()
        });
        for at in std::mem::take(&mut asm.failures) {
            asm.patch(at, failure)?;
        }
        assert_eq!(
            sdk.execute(asm.exe.clone(), StdIn::default())
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            vec![0; 32]
        );
        for offset in [0, 3, 4, 60, 62] {
            let mut bad = asm.exe.clone();
            bad.init_memory.insert((2, actual + offset), 255);
            assert!(
                sdk.execute(bad, StdIn::default()).is_err(),
                "byte {offset} escaped comparison"
            );
        }
        Ok(())
    }
    #[test]
    fn placed_native_keccak_matches_canonical_at_relocated_unaligned_addresses() -> Result<()> {
        use fluentbase_runtime::{RuntimeContext, RuntimeExecutor};
        use fluentbase_types::{Address, BytecodeOrHash, STATE_MAIN};
        use openvm_circuit::arch::SystemConfig;
        use openvm_sdk::{
            config::{AggregationConfig, AppConfig},
            Sdk, StdIn,
        };
        use openvm_sdk_config::{SdkSystemConfig, SdkVmConfig};
        use openvm_stark_sdk::config::app_params_with_100_bits_security;
        for input in [vec![], b"abc".to_vec(), vec![0x41; 136]] {
            let data: String = input.iter().map(|b| format!("\\{b:02x}")).collect();
            let wasm = wat::parse_str(format!(
                r#"(module
                (import "fluentbase_v1preview" "_keccak256" (func $hash (param i32 i32 i32)))
                (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
                (memory 1) (data (i32.const 7) "{data}")
                (func (export "main")
                    i32.const 7 i32.const {} i32.const 257 call $hash
                    i32.const 257 i32.const 32 call $write))"#,
                input.len()
            ))?;
            let (module, _) = rwasm::RwasmModule::compile(
                rwasm::CompilationConfig::default()
                    .with_entrypoint_name("main".into())
                    .with_import_linker(fluentbase_types::import_linker_v1_preview()),
                &wasm,
            )?;
            let raw = module.serialize();
            let hash = fluentbase_types::keccak256(&raw);
            let expected = fluentbase_runtime::default_runtime_executor().execute(
                BytecodeOrHash::Bytecode {
                    bytecode: module,
                    hash,
                    address: Address::ZERO,
                },
                RuntimeContext::default()
                    .with_call_depth(1)
                    .with_state(STATE_MAIN)
                    .with_fuel_limit(1_000_000),
            );
            assert_eq!(expected.exit_code, 0);
            assert_eq!(
                expected.output,
                fluentbase_types::keccak256(&input).as_slice()
            );
            let compiler = rwasm_openvm::FrameProver::new_unified(Default::default())?;
            let frame = compiler.compile_admitted(
                &raw,
                &rwasm_openvm::StatelessRequest {
                    code_hash: hash.0,
                    input: vec![],
                    state: STATE_MAIN,
                    fuel_limit: 1_000_000,
                },
                vec![],
            )?;
            for memory in [0x100000, 0x500000] {
                let image = compiler.place_frame(&frame, 0, 0, memory, 0x200000)?;
                let end: Vec<_> = image
                    .executable
                    .program
                    .instructions_and_debug_infos
                    .iter()
                    .enumerate()
                    .filter_map(|(i, e)| {
                        e.as_ref().and_then(|e| {
                            (e.0.opcode == SystemOpcode::TERMINATE.global_opcode()
                                && e.0.c == F::ZERO)
                                .then_some(i)
                        })
                    })
                    .collect();
                let mut asm = Assembly {
                    exe: image.executable,
                    failures: vec![],
                };
                let publish = asm.pc();
                for i in 0..8 {
                    asm.set(120, image.output_address + i * 4);
                    asm.mem(Mem::LOADW, 8, 120, 0);
                    asm.emit(Mem::STOREW, &[8, 0, (i * 4) as usize, 1, 3, 1, 0]);
                }
                asm.exe.program.push_instruction(Instruction {
                    opcode: SystemOpcode::TERMINATE.global_opcode(),
                    ..Default::default()
                });
                for i in end {
                    let pc = asm.exe.program.pc_base + i as u32 * 4;
                    asm.exe.program.instructions_and_debug_infos[i]
                        .as_mut()
                        .unwrap()
                        .0 = branch(publish, pc)?;
                }
                let mut system = SystemConfig::default().with_public_values(32);
                system.memory_config.sparse_initial_memory = true;
                let config = SdkVmConfig::builder()
                    .system(SdkSystemConfig { config: system })
                    .rv32i(Default::default())
                    .rv32m(Default::default())
                    .io(Default::default())
                    .keccak(Default::default())
                    .build()
                    .optimize();
                let sdk = Sdk::builder()
                    .app_config(AppConfig::new(
                        config,
                        app_params_with_100_bits_security(20),
                    ))
                    .agg_params(AggregationConfig::default().params)
                    .build()
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let output = sdk
                    .execute(asm.exe, StdIn::default())
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                assert_eq!(output, expected.output, "memory {memory}");
            }
        }
        Ok(())
    }
    #[test]
    fn sparse_elf_preserves_file_data_and_implicit_zero_memory() -> Result<()> {
        let mut elf = vec![0u8; 100];
        elf[..6].copy_from_slice(b"\x7fELF\x01\x01");
        elf[28..32].copy_from_slice(&52u32.to_le_bytes());
        elf[42..44].copy_from_slice(&32u16.to_le_bytes());
        elf[44..46].copy_from_slice(&1u16.to_le_bytes());
        for (offset, value) in [(52, 1u32), (56, 84), (60, 4096), (68, 16), (72, 8192)] {
            elf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        elf[84..].copy_from_slice(&[0x5a; 16]);
        let sparse = sparse_elf(&elf)?;
        assert_eq!(&sparse[..72], &elf[..72]);
        assert_eq!(&sparse[76..], &elf[76..]);
        assert_eq!(&sparse[72..76], &16u32.to_le_bytes());
        let mut original_memory = vec![0u8; 8192];
        original_memory[..16].copy_from_slice(&elf[84..]);
        let mut sparse_memory = vec![0u8; 8192];
        sparse_memory[..16].copy_from_slice(&sparse[84..]);
        assert_eq!(original_memory, sparse_memory);
        elf[68..72].copy_from_slice(&8193u32.to_le_bytes());
        assert!(sparse_elf(&elf).is_err());
        elf[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(sparse_elf(&elf).is_err());
        Ok(())
    }
}
