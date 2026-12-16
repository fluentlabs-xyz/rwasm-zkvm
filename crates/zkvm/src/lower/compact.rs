//! Shared cold memory paths and exact deferred canonical-step accounting.
use super::*;
use openvm_rv32im_transpiler::{
    BaseAluOpcode as Alu, Rv32JalrOpcode, Rv32LoadStoreOpcode as Mem, ShiftOpcode as Shift,
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct MemorySlowPath {
    width: u32,
    signed: bool,
    store: bool,
    value: u32,
    ptr: u32,
    work: u32,
    result: u32,
    link: u32,
}

impl Lowerer {
    pub(super) fn count_step(&mut self) {
        self.pending_steps += 1;
        if !self.batch_steps || self.pending_steps == 0xffff {
            self.flush_steps();
        }
    }
    pub(super) fn flush_steps(&mut self) {
        let count = std::mem::take(&mut self.pending_steps);
        if count == 0 {
            return;
        }
        self.invalidate(general::STEPS);
        self.emit(Instruction::from_usize(
            Alu::ADD.global_opcode(),
            [
                general::STEPS as usize,
                general::STEPS as usize,
                (0u32.wrapping_sub(count) & 0xff_ffff) as usize,
                1,
                0,
            ],
        ));
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inline_memory_bytes(
        &mut self,
        width: u32,
        signed: bool,
        store: bool,
        value: u32,
        ptr: u32,
        work: u32,
        result: u32,
        displacement: u32,
    ) -> Result<()> {
        if store {
            self.memory_instruction(Mem::STOREB, value, ptr, displacement);
            for i in 1..width {
                self.compute_imm(Shift::SRL, work, value, i * 8)?;
                self.memory_instruction(Mem::STOREB, work, ptr, displacement + i);
            }
        } else if width == 1 {
            self.memory_instruction(
                if signed { Mem::LOADB } else { Mem::LOADBU },
                result,
                ptr,
                displacement,
            );
        } else {
            self.memory_instruction(Mem::LOADBU, result, ptr, displacement);
            for i in 1..width {
                let byte = if signed && i == width - 1 {
                    Mem::LOADB
                } else {
                    Mem::LOADBU
                };
                self.memory_instruction(byte, work, ptr, displacement + i);
                self.compute_imm(Shift::SLL, work, work, i * 8)?;
                self.compute(Alu::OR, result, result, work);
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn call_memory_slow_path(
        &mut self,
        width: u32,
        signed: bool,
        store: bool,
        value: u32,
        ptr: u32,
        work: u32,
        result: u32,
        displacement: u32,
    ) -> Result<()> {
        self.flush_steps();
        if displacement != 0 {
            self.compute_imm(Alu::ADD, ptr, ptr, displacement)?;
        }
        // A short native JAL keeps the return address in a scratch register.
        // Helpers are emitted in nearby islands, preserve every other live
        // register, and never call other helpers.
        let link = self.temporary(None)?;
        let call = self.exe.program.len();
        self.emit(Instruction::from_usize(
            Rv32JalLuiOpcode::JAL.global_opcode(),
            [link as usize, 0, 0, 1, 0, 1, 0],
        ));
        self.memory_slow_paths
            .entry(MemorySlowPath {
                width,
                signed,
                store,
                value,
                ptr,
                work,
                result,
                link,
            })
            .or_default()
            .push(call);
        Ok(())
    }
    /// Called only between canonical instructions. Fallthrough skips the island;
    /// the pre-island budget flush belongs to the preceding block, while source
    /// PC labels begin after the island. Host native routines are preceded by
    /// an island so they cannot push a pending short call beyond its ISA range.
    pub(super) fn memory_island(&mut self, force: bool) -> Result<()> {
        if self.memory_slow_paths.is_empty()
            || (!force && self.exe.program.len() - self.memory_island_start < 32768)
        {
            return Ok(());
        }
        let skip = self.branch(BranchEqualOpcode::BEQ, 0, 0);
        self.emit_memory_slow_paths()?;
        self.patch_branch(skip, self.exe.program.len())?;
        self.memory_island_start = self.exe.program.len();
        Ok(())
    }
    pub(super) fn emit_memory_slow_paths(&mut self) -> Result<()> {
        self.flush_steps();
        for (path, calls) in std::mem::take(&mut self.memory_slow_paths) {
            let at = self.exe.program.len();
            for call in calls {
                ensure!(
                    (at as i64 - call as i64).unsigned_abs() * 4 < (1 << 20),
                    "cold memory helper exceeds JAL range"
                );
                self.patch_branch(call, at)?;
            }
            self.inline_memory_bytes(
                path.width,
                path.signed,
                path.store,
                path.value,
                path.ptr,
                path.work,
                path.result,
                0,
            )?;
            self.emit(Instruction::from_usize(
                Rv32JalrOpcode::JALR.global_opcode(),
                [0, path.link as usize, 0, 1],
            ));
        }
        Ok(())
    }
}
