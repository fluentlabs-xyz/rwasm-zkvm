//! Basic-block stack/local promotion. Dirty slots are spilled at every control-flow boundary.
use super::*;

const CAPACITY: usize = 10;

pub(super) struct Entry {
    slot: i32,
    value: u32,
    dirty: bool,
}

pub(super) fn simple(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::I32Const(_)
            | Opcode::GlobalGet(_)
            | Opcode::GlobalSet(_)
            | Opcode::RefFunc(_)
            | Opcode::LocalGet(_)
            | Opcode::LocalSet(_)
            | Opcode::LocalTee(_)
            | Opcode::Drop
            | Opcode::ConsumeFuel(_)
    ) || matches!(op, Opcode::BulkDrop(n) if n <= STACK_SLOTS as u32)
        || integer::supported(op)
        || memory::supported(op)
}

pub(super) fn leaders(program: &RwasmProgram) -> Vec<bool> {
    let code = &program.module.code_section;
    let mut result = vec![false; code.len()];
    let mut mark = |pc: usize| {
        if let Some(value) = result.get_mut(pc) {
            *value = true;
        }
    };
    mark(0);
    mark(program.module.source_pc as usize);
    for (pc, &op) in code.iter().enumerate() {
        match op {
            Opcode::Br(offset) | Opcode::BrIfEqz(offset) | Opcode::BrIfNez(offset) => {
                let target = pc as i64 + i64::from(offset.to_i32());
                if target >= 0 {
                    mark(target as usize);
                }
            }
            Opcode::CallInternal(target)
            | Opcode::ReturnCallInternal(target)
            | Opcode::RefFunc(target) => mark(target as usize),
            Opcode::SignatureCheck(_) => mark(pc),
            Opcode::BrTable(n) => {
                for i in 0..n {
                    mark(pc + 2 * i as usize + 1);
                }
            }
            Opcode::TableInit(_) | Opcode::CallIndirect(_) | Opcode::ReturnCallIndirect(_) => {
                mark(pc + 2)
            }
            _ => (),
        }
        if !simple(op) {
            mark(pc + 1);
        }
    }
    for &target in &program.module.elem_section {
        mark(target as usize);
    }
    result
}

impl General {
    fn pins(&mut self) {
        self.l
            .reserved
            .truncate(RESERVED.len() + if self.l.unified.is_some() { 2 } else { 0 });
        self.l.reserved.extend(self.cache.iter().map(|e| e.value));
    }

    pub(super) fn flush_cache(&mut self) -> Result<()> {
        for entry in &self.cache {
            if entry.dirty {
                self.l
                    .memory_signed(Mem::STOREW, entry.value, SP, entry.slot * 4);
            }
        }
        self.cache.clear();
        if self.sp_delta != 0 {
            self.imm(Alu::ADD, SP, SP, (self.sp_delta * 4) as u32)?;
        }
        self.sp_delta = 0;
        self.stack_high = 0;
        self.stack_low = 0;
        self.pins();
        Ok(())
    }

    fn remember(&mut self, slot: i32, value: u32, dirty: bool) {
        if let Some(index) = self.cache.iter().position(|e| e.slot == slot) {
            self.cache.remove(index);
        } else if self.cache.len() == CAPACITY {
            let oldest = self.cache.remove(0);
            if oldest.dirty {
                self.l
                    .memory_signed(Mem::STOREW, oldest.value, SP, oldest.slot * 4);
            }
        }
        self.cache.push(Entry { slot, value, dirty });
        self.pins();
    }

    pub(super) fn cached_read(&mut self, depth: u32) -> Result<u32> {
        if self.ir_active.is_some() {
            return self.ir_read(self.sp_delta - depth as i32);
        }
        let mut displacement = Self::local(depth)?;
        if self.cache_enabled
            && !(-0x1_0000..=0xffff).contains(&((self.sp_delta - depth as i32) * 4))
        {
            self.flush_cache()?;
        }
        let slot = self.sp_delta - depth as i32;
        if self.cache_enabled {
            displacement = slot * 4;
        }
        if self.cache_enabled {
            if let Some(entry) = self.cache.iter().find(|e| e.slot == slot) {
                let value = entry.value;
                self.l.scratch.push(value);
                return Ok(value);
            }
        }
        let value = self.tmp(None)?;
        self.l.memory_signed(Mem::LOADW, value, SP, displacement);
        if self.cache_enabled {
            self.remember(slot, value, false);
        }
        Ok(value)
    }

    pub(super) fn cached_write(&mut self, depth: u32, value: u32) -> Result<()> {
        if self.ir_active.is_some() {
            self.ir_write(self.sp_delta - depth as i32, value);
            return Ok(());
        }
        let displacement = Self::local(depth)?;
        if self.cache_enabled
            && !(-0x1_0000..=0xffff).contains(&((self.sp_delta - depth as i32) * 4))
        {
            self.flush_cache()?;
        }
        if self.cache_enabled {
            self.remember(self.sp_delta - depth as i32, value, true);
        } else {
            self.l.memory_signed(Mem::STOREW, value, SP, displacement);
        }
        Ok(())
    }

    pub(super) fn cached_reserve(&mut self) -> Result<()> {
        if self.sp_delta >= STACK_SLOTS as i32 {
            self.flush_cache()?;
        }
        let new = self.sp_delta + 1;
        if new > self.stack_high {
            let limit = self.tmp(Some(
                self.layout.stack.base + (STACK_SLOTS as i32 - new) as u32 * 4,
            ))?;
            self.trap_if(BranchLt::BLTU, limit, SP, TrapCode::StackOverflow);
            self.stack_high = new;
        }
        Ok(())
    }

    pub(super) fn cached_pop_check(&mut self, n: u32) -> Result<()> {
        if (self.sp_delta - n as i32).unsigned_abs() > STACK_SLOTS as u32 {
            self.flush_cache()?;
        }
        let new = self.sp_delta - n as i32;
        if new < self.stack_low {
            let limit = self.tmp(Some(self.layout.stack.base.wrapping_sub((new * 4) as u32)))?;
            self.trap_if(BranchLt::BLTU, SP, limit, TrapCode::StackOverflow);
            self.stack_low = new;
        }
        Ok(())
    }

    pub(super) fn cached_push(&mut self, value: u32) -> Result<()> {
        if self.ir_active.is_some() {
            self.ir_write(self.sp_delta, value);
            self.sp_delta += 1;
            return Ok(());
        }
        if self.sp_delta >= STACK_SLOTS as i32 {
            self.flush_cache()?;
        }
        self.remember(self.sp_delta, value, true);
        self.sp_delta += 1;
        Ok(())
    }

    pub(super) fn cached_drop(&mut self, n: u32) {
        self.sp_delta -= n as i32;
        if self.ir_active.is_some() {
            return;
        }
        self.cache.retain(|entry| entry.slot < self.sp_delta);
        self.pins();
    }
}
