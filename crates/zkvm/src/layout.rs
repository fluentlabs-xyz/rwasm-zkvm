//! Checked, non-overlapping main-memory regions derived from the canonical artifact.
use crate::ResourceLimits;
use anyhow::{ensure, Context, Result};
use rwasm::{Opcode, RwasmModule};

pub(crate) const ADDRESS_SPACE_BYTES: u32 = 1 << 29;
pub(crate) const GUEST_MEMORY_BASE: u32 = 1 << 16;
pub(crate) const STACK_SLOTS: usize = rwasm::N_MAX_STACK_SIZE + rwasm::N_STACK_TRAMPOLINE_HEADROOM;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Region {
    pub base: u32,
    pub bytes: u32,
}
#[derive(Debug, Clone)]
pub(crate) struct MemoryLayout {
    pub guest: Region,
    pub stack: Region,
    pub calls: Region,
    pub globals: Region,
    pub tables: Region,
    pub pcs: Region,
    pub data: Region,
    pub elements: Region,
    pub data_drops: Region,
    pub element_drops: Region,
    pub end: u32,
    pub fluent: Option<FluentLayout>,
    pub exec: Option<ExecLayout>,
}
#[derive(Debug, Clone)]
pub(crate) struct FluentLayout {
    pub input: Region,
    pub return_data: Region,
    pub output: Region,
    /// Output length, signed exit code, crypto scratch, in that order.
    pub control: Region,
    pub crypto: Region,
}
#[derive(Debug, Clone)]
pub(crate) struct ExecLayout {
    pub tape: Region,
    pub control: Region,
}

struct Allocator {
    end: u32,
}
impl Allocator {
    fn take(&mut self, bytes: usize) -> Result<Region> {
        let base = self
            .end
            .checked_add(3)
            .context("memory alignment overflow")?
            & !3;
        let bytes = u32::try_from(bytes).context("memory region size overflow")?;
        self.end = base
            .checked_add(bytes)
            .context("memory region address overflow")?;
        ensure!(
            self.end <= ADDRESS_SPACE_BYTES,
            "canonical store exceeds OpenVM address space"
        );
        Ok(Region { base, bytes })
    }
}
impl MemoryLayout {
    /// Reserves the Fluentbase frame regions at their full service capacity. The layout, and
    /// with it every address in the lowered program, is the same for every invocation; actual
    /// lengths and the selected output capacity are committed invocation cells.
    pub(crate) fn add_fluent(&mut self) -> Result<()> {
        let mut a = Allocator { end: self.end };
        self.fluent = Some(FluentLayout {
            input: a.take(crate::syscall::MAX_IO_BYTES)?,
            return_data: a.take(crate::syscall::MAX_IO_BYTES)?,
            output: a.take(crate::syscall::MAX_IO_BYTES)?,
            control: a.take(8)?,
            crypto: a.take(16384)?,
        });
        self.end = a.end;
        self.validate()
    }
    /// Compact buffers for a committed unified frame. Return bytes and call tape are
    /// immutable witness-sized inputs; output retains the verifier's full service capacity.
    pub(crate) fn add_unified_io(
        &mut self,
        input: usize,
        returns: usize,
        output: usize,
        tape: usize,
    ) -> Result<()> {
        let mut a = Allocator { end: self.end };
        self.fluent = Some(FluentLayout {
            input: a.take(input)?,
            return_data: a.take(returns)?,
            output: a.take(output)?,
            control: a.take(8)?,
            crypto: a.take(16384)?,
        });
        self.exec = Some(ExecLayout {
            tape: a.take(tape)?,
            control: a.take(80)?,
        });
        self.end = a.end;
        self.validate()
    }
    pub(crate) fn add_exec(&mut self) -> Result<()> {
        let mut a = Allocator { end: self.end };
        self.exec = Some(ExecLayout {
            tape: a.take(crate::syscall::MAX_IO_BYTES)?,
            control: a.take(80)?,
        });
        self.end = a.end;
        self.validate()
    }
    fn validate(&self) -> Result<()> {
        let mut end = GUEST_MEMORY_BASE;
        for region in [
            self.guest,
            self.stack,
            self.calls,
            self.globals,
            self.tables,
            self.pcs,
            self.data,
            self.elements,
            self.data_drops,
            self.element_drops,
        ] {
            ensure!(
                region.base % 4 == 0 && region.base >= end,
                "overlapping or unaligned native memory regions"
            );
            end = region
                .base
                .checked_add(region.bytes)
                .context("memory region overflow")?;
            ensure!(
                end <= ADDRESS_SPACE_BYTES,
                "memory region exceeds OpenVM address space"
            );
        }
        if let Some(f) = &self.fluent {
            for region in [f.input, f.return_data, f.output, f.control, f.crypto] {
                ensure!(
                    region.base % 4 == 0 && region.base >= end,
                    "overlapping Fluentbase memory"
                );
                end = region
                    .base
                    .checked_add(region.bytes)
                    .context("Fluentbase region overflow")?;
                ensure!(
                    end <= ADDRESS_SPACE_BYTES,
                    "Fluentbase region exceeds address space"
                );
            }
        }
        if let Some(e) = &self.exec {
            for region in [e.tape, e.control] {
                ensure!(
                    region.base % 4 == 0 && region.base >= end,
                    "overlapping exec memory"
                );
                end = region
                    .base
                    .checked_add(region.bytes)
                    .context("exec address overflow")?;
                ensure!(end <= ADDRESS_SPACE_BYTES, "exec exceeds address space");
            }
        }
        ensure!(end == self.end, "native memory layout extent mismatch");
        Ok(())
    }

    pub(crate) fn new(module: &RwasmModule, limits: ResourceLimits) -> Result<Self> {
        // Element references expand from LEB-encoded indices to u32 cells. Bound the
        // expanded blob independently rather than assuming it fits a source-byte window.
        ensure!(
            module.data_section.len() <= limits.max_wasm_bytes as usize,
            "canonical data exceeds input budget"
        );
        ensure!(
            module.elem_section.len() <= limits.max_wasm_bytes as usize,
            "canonical element count exceeds input budget"
        );
        let mut globals = 0u32;
        let mut tables = 0u16;
        let mut data_drops = 0u32;
        let mut element_drops = 0u32;
        for op in module.code_section.iter() {
            match *op {
                Opcode::GlobalGet(i) | Opcode::GlobalSet(i) => {
                    globals = globals.max(i.checked_add(1).context("global index overflow")?)
                }
                Opcode::TableSize(i)
                | Opcode::TableGrow(i)
                | Opcode::TableFill(i)
                | Opcode::TableGet(i)
                | Opcode::TableSet(i) => {
                    tables = tables.max(i.checked_add(1).context("table index overflow")?)
                }
                Opcode::TableCopy(a, b) => {
                    tables = tables.max(a.max(b).checked_add(1).context("table index overflow")?)
                }
                Opcode::DataDrop(i) | Opcode::MemoryInit(i) => {
                    data_drops =
                        data_drops.max(i.checked_add(1).context("data segment index overflow")?)
                }
                Opcode::ElemDrop(i) | Opcode::TableInit(i) => {
                    element_drops = element_drops
                        .max(i.checked_add(1).context("element segment index overflow")?)
                }
                _ => {}
            }
        }
        ensure!(
            u32::from(tables) <= rwasm::N_MAX_TABLES,
            "table count exceeds canonical limit"
        );
        ensure!(
            data_drops as usize <= rwasm::N_MAX_DATA_SEGMENTS + 1,
            "data segment index exceeds canonical limit"
        );
        ensure!(
            element_drops as usize <= rwasm::N_MAX_ELEM_SEGMENTS + 1,
            "element segment index exceeds canonical limit"
        );
        let mut allocator = Allocator {
            end: GUEST_MEMORY_BASE,
        };
        let layout = Self {
            guest: allocator.take(limits.memory_bytes())?,
            stack: allocator.take(STACK_SLOTS * 4)?,
            calls: allocator.take(rwasm::N_MAX_RECURSION_DEPTH * 4)?,
            globals: allocator.take(globals as usize * 4)?,
            tables: allocator.take(usize::from(tables) * rwasm::N_MAX_TABLE_SIZE as usize * 4)?,
            pcs: allocator.take(
                module
                    .code_section
                    .len()
                    .checked_mul(4)
                    .context("PC map size overflow")?,
            )?,
            data: allocator.take(module.data_section.len())?,
            elements: allocator.take(
                module
                    .elem_section
                    .len()
                    .checked_mul(4)
                    .context("element blob size overflow")?,
            )?,
            data_drops: allocator.take(data_drops as usize * 4)?,
            element_drops: allocator.take(element_drops as usize * 4)?,
            end: allocator.end,
            fluent: None,
            exec: None,
        };
        layout.validate()?;
        Ok(layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn allocation_checks_alignment_overflow_and_the_last_legal_byte() -> Result<()> {
        let mut a = Allocator {
            end: ADDRESS_SPACE_BYTES - 5,
        };
        let r = a.take(4)?;
        assert_eq!(r.base, ADDRESS_SPACE_BYTES - 4);
        assert_eq!(r.bytes, 4);
        assert!(a.take(1).is_err());
        assert!(Allocator { end: u32::MAX }.take(0).is_err());
        assert!(Allocator { end: 0 }.take(usize::MAX).is_err());
        Ok(())
    }
}
