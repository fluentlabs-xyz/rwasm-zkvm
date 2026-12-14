//! Partial evaluation of the compiler-generated, input-independent initialization prologue.
//! Unsupported or trapping initializers retain their original proved execution path.
use super::*;

#[derive(Default)]
pub(super) struct Image {
    pub steps: u32,
    pub fuel: u64,
    memory: Vec<u8>,
    globals: BTreeMap<u32, u32>,
    tables: BTreeMap<u16, Vec<u32>>,
    data_drops: BTreeMap<u32, bool>,
    element_drops: BTreeMap<u32, bool>,
}

pub(super) fn evaluate(program: &RwasmProgram, fuel_limit: u64) -> Option<Image> {
    // Source-Wasm profiles keep their invocation-independent instruction image. Admitted
    // chain modules may specialize a successful, input-independent initializer for the
    // authenticated invocation budget. Low-fuel or trapping initializers retain the original
    // proved path, including partial memory and exact fuel on failure.
    if (program.options.fuel_metering && !program.admitted) || !program.options.preinitialize {
        return None;
    }
    let mut image = Image::default();
    let mut stack = Vec::<u32>::new();
    let code = &program.module.code_section;
    let mut pc = 0usize;
    while pc < program.module.source_pc as usize
        && image.steps < program.module.source_pc.saturating_mul(4)
    {
        let op = *code.get(pc)?;
        image.steps += 1;
        pc += 1;
        match op {
            Opcode::ConsumeFuel(cost) => {
                image.fuel = image.fuel.checked_add(u64::from(cost))?;
            }
            Opcode::ConsumeFuelStack => {
                image.fuel = image.fuel.checked_add(u64::from(stack.pop()?))?;
            }
            Opcode::StackCheck(n) => {
                if stack.len().checked_add(n as usize)? > STACK_SLOTS {
                    return None;
                }
            }
            Opcode::I32Const(value) => stack.push(value.to_bits()),
            Opcode::RefFunc(value) => stack.push(value),
            Opcode::LocalGet(depth) => {
                stack.push(*stack.get(stack.len().checked_sub(depth as usize)?)?)
            }
            Opcode::GlobalSet(index) => {
                image.globals.insert(index, stack.pop()?);
            }
            Opcode::GlobalGet(index) => stack.push(*image.globals.get(&index)?),
            Opcode::Drop => {
                stack.pop()?;
            }
            Opcode::I32Eq
            | Opcode::I32Ne
            | Opcode::I32Add
            | Opcode::I32Sub
            | Opcode::I32Mul
            | Opcode::I32ShrU
            | Opcode::I32Shl => {
                let b = stack.pop()?;
                let a = stack.pop()?;
                stack.push(match op {
                    Opcode::I32Eq => u32::from(a == b),
                    Opcode::I32Ne => u32::from(a != b),
                    Opcode::I32Add => a.wrapping_add(b),
                    Opcode::I32Sub => a.wrapping_sub(b),
                    Opcode::I32Mul => a.wrapping_mul(b),
                    Opcode::I32ShrU => a.wrapping_shr(b),
                    Opcode::I32Shl => a.wrapping_shl(b),
                    _ => unreachable!(),
                });
            }
            Opcode::I32Eqz => {
                let value = stack.pop()?;
                stack.push(u32::from(value == 0));
            }
            Opcode::BrIfEqz(offset) | Opcode::BrIfNez(offset) => {
                let value = stack.pop()?;
                if (value == 0) == matches!(op, Opcode::BrIfEqz(_)) {
                    pc = usize::try_from(pc as i64 - 1 + i64::from(offset.to_i32())).ok()?;
                }
            }
            Opcode::MemoryGrow => {
                let delta = stack.pop()?;
                let old = image.memory.len() / crate::program::MEMORY_PAGE_BYTES;
                let new = old.checked_add(delta as usize)?;
                if new > program.limits.max_memory_pages as usize {
                    stack.push(u32::MAX);
                } else {
                    image
                        .memory
                        .resize(new * crate::program::MEMORY_PAGE_BYTES, 0);
                    stack.push(old as u32);
                }
            }
            Opcode::MemoryInit(id) => {
                let count = stack.pop()? as usize;
                let src = stack.pop()? as usize;
                let dst = stack.pop()? as usize;
                let source = if image.data_drops.get(&id).copied().unwrap_or(false) {
                    &[][..]
                } else {
                    &program.module.data_section[..]
                };
                let data = source.get(src..src.checked_add(count)?)?;
                image
                    .memory
                    .get_mut(dst..dst.checked_add(count)?)?
                    .copy_from_slice(data);
            }
            Opcode::DataDrop(id) => {
                image.data_drops.insert(id, true);
            }
            Opcode::ElemDrop(id) => {
                image.element_drops.insert(id, true);
            }
            Opcode::TableGrow(table) => {
                let delta = stack.pop()? as usize;
                let value = stack.pop()?;
                let values = image.tables.entry(table).or_default();
                let old = values.len();
                let new = old.checked_add(delta)?;
                if new > rwasm::N_MAX_TABLE_SIZE as usize {
                    stack.push(u32::MAX);
                } else {
                    values.resize(new, value);
                    stack.push(old as u32);
                }
            }
            Opcode::TableInit(id) => {
                let Opcode::TableGet(table) = *code.get(pc)? else {
                    return None;
                };
                pc += 1; // payload, not an executed instruction
                let count = stack.pop()? as usize;
                let src = stack.pop()? as usize;
                let dst = stack.pop()? as usize;
                let source = if image.element_drops.get(&id).copied().unwrap_or(false) {
                    &[][..]
                } else {
                    &program.module.elem_section[..]
                };
                let data = source.get(src..src.checked_add(count)?)?;
                image
                    .tables
                    .get_mut(&table)?
                    .get_mut(dst..dst.checked_add(count)?)?
                    .copy_from_slice(data);
            }
            Opcode::Return if stack.is_empty() => {
                return (image.fuel <= fuel_limit
                    && image.steps <= program.limits.max_execution_steps)
                    .then_some(image);
            }
            _ => return None,
        }
        if stack.len() > STACK_SLOTS {
            return None;
        }
    }
    None
}

impl Image {
    pub(super) fn install(&self, g: &mut General) {
        let mut byte = |address, value| {
            if value != 0 {
                g.l.exe.init_memory.insert((2, address), value);
            }
        };
        for (index, &value) in self.memory.iter().enumerate() {
            byte(memory::GUEST_MEMORY_BASE + index as u32, value);
        }
        let mut word = |address, value: u32| {
            for (i, value) in value.to_le_bytes().into_iter().enumerate() {
                byte(address + i as u32, value);
            }
        };
        word(memory::MEMORY_BYTES, self.memory.len() as u32);
        for (&index, &value) in &self.globals {
            word(g.layout.globals.base + index * 4, value);
        }
        for (&table, values) in &self.tables {
            word(TABLE_LENGTHS + u32::from(table) * 4, values.len() as u32);
            let base = g.layout.tables.base + u32::from(table) * rwasm::N_MAX_TABLE_SIZE * 4;
            for (i, &value) in values.iter().enumerate() {
                word(base + i as u32 * 4, value);
            }
        }
        for (&index, &dropped) in &self.data_drops {
            word(g.layout.data_drops.base + index * 4, u32::from(dropped));
        }
        for (&index, &dropped) in &self.element_drops {
            word(g.layout.element_drops.base + index * 4, u32::from(dropped));
        }
    }
}
