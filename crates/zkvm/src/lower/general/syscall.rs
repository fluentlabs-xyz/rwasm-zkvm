//! Every syscall effect below is emitted as constrained RV32 operations. No host hint is used.
use super::*;
use crate::syscall::{
    crypto_params::{curve_params, field_params},
    IO_BOUNDS_EXIT,
};
use fluentbase_types::{
    ExitCode,
    SysFuncIdx::{self, *},
};

impl General {
    pub(super) fn charge64(&mut self, lo: u32, hi: u32) -> Result<()> {
        let high_less = self.tmp(None)?;
        let low_less = self.tmp(None)?;
        self.op(Lt::SLTU, high_less, FUEL_HI, hi);
        self.op(Lt::SLTU, low_less, FUEL_LO, lo);
        let high_diff = self.tmp(None)?;
        self.op(Alu::XOR, high_diff, FUEL_HI, hi);
        let unequal = self.l.branch(Branch::BNE, high_diff, 0);
        self.op(Alu::OR, high_less, high_less, low_less);
        self.l.patch_branch(unequal, self.l.exe.program.len())?;
        // The limit is read inside the proof: with `u64::MAX` the canonical store saturates
        // consumption, so an oversized charge succeeds and leaves zero remaining fuel.
        let enough = self.l.branch(Branch::BEQ, high_less, 0);
        let saturated = self.exhausted()?;
        self.l.patch_branch(enough, self.l.exe.program.len())?;
        self.op(Alu::SUB, FUEL_LO, FUEL_LO, lo);
        self.op(Alu::SUB, FUEL_HI, FUEL_HI, hi);
        self.op(Alu::SUB, FUEL_HI, FUEL_HI, low_less);
        self.l.patch_branch(saturated, self.l.exe.program.len())?;
        Ok(())
    }

    pub(super) fn fluent_halt_if(&mut self, invalid: u32, code: i32) -> Result<()> {
        let good = self.l.branch(Branch::BEQ, invalid, 0);
        let value = self.tmp(Some(code as u32))?;
        self.absolute_store(self.layout.fluent.as_ref().unwrap().control.base + 4, value)?;
        self.trap_if(Branch::BEQ, 0, 0, TrapCode::ExecutionHalted);
        self.l.patch_branch(good, self.l.exe.program.len())?;
        Ok(())
    }

    fn fluent_range(&mut self, offset: u32, count: u32, len: u32) -> Result<()> {
        let mark = self.l.scratch.len();
        let invalid = self.tmp(None)?;
        let rest = self.tmp(None)?;
        self.op(Lt::SLTU, invalid, len, offset);
        self.fluent_halt_if(invalid, IO_BOUNDS_EXIT)?;
        self.op(Alu::SUB, rest, len, offset);
        self.op(Lt::SLTU, invalid, rest, count);
        self.fluent_halt_if(invalid, IO_BOUNDS_EXIT)?;
        self.l.scratch.truncate(mark);
        Ok(())
    }

    pub(super) fn guest_range(&mut self, ptr: u32, len: u32) -> Result<()> {
        let mark = self.l.scratch.len();
        let bytes = self.absolute_load(memory::MEMORY_BYTES)?;
        self.range(ptr, len, bytes, TrapCode::MemoryOutOfBounds)?;
        self.l.scratch.truncate(mark);
        Ok(())
    }

    fn append_fluent(&mut self, src: u32, len: u32) -> Result<()> {
        let f = self.layout.fluent.clone().unwrap();
        let old_len = self.absolute_load(f.control.base)?;
        let cap = self.absolute_load(crate::lower::FLUENT_OUTPUT_CAPACITY)?;
        let remaining = self.tmp(None)?;
        self.op(Alu::SUB, remaining, cap, old_len);
        let invalid = self.tmp(None)?;
        self.op(Lt::SLTU, invalid, remaining, len);
        self.budget_exits
            .push(self.l.branch(Branch::BNE, invalid, 0));
        let new_len = self.tmp(None)?;
        self.op(Alu::ADD, new_len, old_len, len);
        let dst = self.physical(old_len, f.output.base, false)?;
        self.absolute_store(f.control.base, new_len)?;
        self.bulk(dst, Some(src), 0, len)
    }

    pub(super) fn fluent_call(&mut self, program: &RwasmProgram, index: u32) -> Result<()> {
        ensure!(
            program.fluent.is_some(),
            "host calls require Fluentbase ABI"
        );
        if index == rwasm_openvm_crypto_abi::FUNCTION_ID {
            ensure!(
                program.native_crypto_imports && self.native_ecc,
                "native crypto profile is required"
            );
            return self.native_modular_call();
        }
        let f = self.layout.fluent.clone().unwrap();
        let index = SysFuncIdx::from_repr(index).context("unknown syscall ID")?;
        match index {
            EXEC => self.exec_call(program.continuations)?,
            RESUME => {
                for _ in 0..5 {
                    self.pop()?;
                }
                let reject = self.tmp(Some(1))?;
                self.fluent_halt_if(reject, ExitCode::RootCallOnly as i32)?;
                self.push(0)?;
            }
            EXIT => {
                let code = self.pop()?;
                let valid = self.tmp(None)?;
                self.op(Alu::ADD, valid, 0, 0);
                for (base, len) in [
                    (ExitCode::Ok as u32, 1),
                    (ExitCode::Panic as u32, 1),
                    (ExitCode::InterruptionCalled as u32, 1),
                    (
                        ExitCode::InsufficientBalance as u32,
                        (ExitCode::RootCallOnly as i32 - ExitCode::InsufficientBalance as i32 + 1)
                            as u32,
                    ),
                    (
                        ExitCode::UnknownExternalFunction as u32,
                        (ExitCode::UnreachableCodeReached as i32
                            - ExitCode::UnknownExternalFunction as i32
                            + 1) as u32,
                    ),
                    (
                        ExitCode::MissingStorageSlot as u32,
                        (ExitCode::UnexpectedFatalExecutionFailure as i32
                            - ExitCode::MissingStorageSlot as i32
                            + 1) as u32,
                    ),
                ] {
                    let mark = self.l.scratch.len();
                    let delta = self.tmp(None)?;
                    self.imm(Alu::SUB, delta, code, base)?;
                    let bound = self.tmp(Some(len))?;
                    let inside = self.tmp(None)?;
                    self.op(Lt::SLTU, inside, delta, bound);
                    self.op(Alu::OR, valid, valid, inside);
                    self.l.scratch.truncate(mark);
                }
                let recognized = self.l.branch(Branch::BNE, valid, 0);
                self.l.constant(code, ExitCode::UnknownError as u32)?;
                self.l.patch_branch(recognized, self.l.exe.program.len())?;
                self.absolute_store(f.control.base + 4, code)?;
                self.trap_if(Branch::BEQ, 0, 0, TrapCode::ExecutionHalted);
            }
            STATE | INPUT_SIZE | OUTPUT_SIZE => {
                // Frame values are committed invocation cells, not constants of the program.
                let value = self.absolute_load(match index {
                    STATE => crate::lower::FLUENT_STATE,
                    INPUT_SIZE => crate::lower::FLUENT_INPUT_BYTES,
                    _ => crate::lower::FLUENT_RETURN_BYTES,
                })?;
                self.push(value)?;
            }
            FUEL => {
                if program.system_runtime {
                    self.constant_push(u32::MAX)?;
                    self.constant_push(u32::MAX)?;
                } else {
                    self.push(FUEL_LO)?;
                    self.push(FUEL_HI)?;
                }
            }
            CHARGE_FUEL => {
                let hi = self.pop()?;
                let lo = self.pop()?;
                self.charge64(lo, hi)?;
            }
            ENTER_UNCONSTRAINED | EXIT_UNCONSTRAINED => {}
            READ_INPUT | READ_OUTPUT => {
                let len = self.pop()?;
                let offset = self.pop()?;
                let ptr = self.pop()?;
                let (region, bytes) = if index == READ_INPUT {
                    (f.input, crate::lower::FLUENT_INPUT_BYTES)
                } else {
                    (f.return_data, crate::lower::FLUENT_RETURN_BYTES)
                };
                let size = self.absolute_load(bytes)?;
                self.fluent_range(offset, len, size)?;
                self.guest_range(ptr, len)?;
                let src = self.physical(offset, region.base, false)?;
                let dst = self.physical(ptr, memory::GUEST_MEMORY_BASE, false)?;
                self.bulk(dst, Some(src), 0, len)?;
            }
            WRITE_OUTPUT | FORWARD_OUTPUT | DEBUG_LOG => {
                let len = self.pop()?;
                let ptr = self.pop()?;
                let base = if index == FORWARD_OUTPUT {
                    let size = self.absolute_load(crate::lower::FLUENT_RETURN_BYTES)?;
                    self.fluent_range(ptr, len, size)?;
                    f.return_data.base
                } else {
                    self.guest_range(ptr, len)?;
                    memory::GUEST_MEMORY_BASE
                };
                if index != DEBUG_LOG {
                    let src = self.physical(ptr, base, false)?;
                    self.append_fluent(src, len)?;
                }
            }
            KECCAK256 | SHA256 | BLAKE3 => {
                let output = self.pop()?;
                let len = self.pop()?;
                let input = self.pop()?;
                self.guest_range(input, len)?;
                // Read/hash the complete source before validating/writing the destination.
                let src = self.physical(input, memory::GUEST_MEMORY_BASE, false)?;
                self.absolute_store(f.crypto.base + 700, output)?;
                let dst = self.tmp(Some(f.crypto.base + 640))?;
                match index {
                    KECCAK256 => self.keccak_hash(src, len, dst)?,
                    SHA256 => self.sha_hash(src, len)?,
                    _ => self.blake3_hash(src, len)?,
                }
                self.l.scratch.clear();
                let output = self.absolute_load(f.crypto.base + 700)?;
                let count = self.tmp(Some(32))?;
                self.guest_range(output, count)?;
                let dst = self.physical(output, memory::GUEST_MEMORY_BASE, false)?;
                let src = self.tmp(Some(f.crypto.base + 640))?;
                self.transfer(dst, Some(src), 0, count, false)?;
            }
            KECCAK256_PERMUTE => {
                let ptr = self.pop()?;
                let count = self.tmp(Some(200))?;
                self.guest_range(ptr, count)?;
                self.absolute_store(f.crypto.base + 700, ptr)?;
                let src = self.physical(ptr, memory::GUEST_MEMORY_BASE, false)?;
                let dst = self.tmp(Some(f.crypto.base))?;
                self.transfer(dst, Some(src), 0, count, false)?;
                self.keccak_permutation()?;
                self.l.scratch.clear();
                let ptr = self.absolute_load(f.crypto.base + 700)?;
                let dst = self.physical(ptr, memory::GUEST_MEMORY_BASE, false)?;
                let src = self.tmp(Some(f.crypto.base))?;
                let count = self.tmp(Some(200))?;
                self.transfer(dst, Some(src), 0, count, false)?;
            }
            SHA256_EXTEND | SHA256_COMPRESS => {
                if index == SHA256_COMPRESS {
                    let w = self.pop()?;
                    self.put(f.crypto.base + 704, w)?;
                }
                let h = self.pop()?;
                self.put(f.crypto.base + 700, h)?;
                if index == SHA256_EXTEND {
                    self.crypto_read(f.crypto.base + 700, 64, f.crypto.base + 1024)?;
                    self.sha_extend()?;
                    self.crypto_write(f.crypto.base + 700, 256, f.crypto.base + 1024)?;
                } else {
                    self.crypto_read(f.crypto.base + 700, 32, f.crypto.base + 1280)?;
                    self.crypto_read(f.crypto.base + 704, 256, f.crypto.base + 1024)?;
                    self.sha_compress()?;
                    self.crypto_write(f.crypto.base + 700, 32, f.crypto.base + 1280)?;
                }
            }
            index if field_params(index).is_some() => self.field_call(index)?,
            index if curve_params(index).is_some() => self.curve_call(index)?,
            UINT256_MUL_MOD | UINT256_X2048_MUL => self.uint_call(index)?,
            _ => bail!("unsupported Fluentbase syscall {index:?}"),
        }
        Ok(())
    }

    pub(super) fn finish_fluent(&mut self) -> Result<()> {
        self.l.scratch.clear();
        let f = self.layout.fluent.clone().unwrap();
        if let Some(e) = self.layout.exec.clone() {
            let cursor = self.absolute_load(e.control.base)?;
            let end = self.absolute_load(e.control.base + 4)?;
            self.budget_exits
                .push(self.l.branch(Branch::BNE, cursor, end));
            self.l.scratch.clear();
        }
        let code = self.absolute_load(f.control.base + 4)?;
        self.l.reveal(code, 24);
        let len = self.absolute_load(f.control.base)?;
        self.l.reveal(len, 28);
        if self.l.unified.is_some() {
            // The unified switch checks exact output bytes in the same memory argument.
            // No cross-proof output digest or public-value opening is necessary here.
            self.l.emit(Instruction {
                opcode: SystemOpcode::TERMINATE.global_opcode(),
                ..Default::default()
            });
            return Ok(());
        }
        if self.specialize_empty_output {
            let nonempty = if self.output_always_empty {
                self.budget_exits.push(self.l.branch(Branch::BNE, len, 0));
                None
            } else {
                Some(self.l.branch(Branch::BNE, len, 0))
            };
            // This branch is constrained to length zero. No application output is computed
            // outside the proof; only the hash of the fixed empty byte string is constant.
            let digest = crate::syscall::keccak256(&[]);
            for (i, bytes) in digest.chunks_exact(4).enumerate() {
                self.l.scratch.clear();
                let value = self.tmp(Some(u32::from_le_bytes(bytes.try_into().unwrap())))?;
                self.l.reveal(value, 32 + i * 4);
            }
            self.l.emit(Instruction {
                opcode: SystemOpcode::TERMINATE.global_opcode(),
                ..Default::default()
            });
            if let Some(at) = nonempty {
                self.l.patch_branch(at, self.l.exe.program.len())?;
                self.l.scratch.clear();
                // The empty branch's scratch registers are not initialized on this path.
                let len = self.absolute_load(f.control.base)?;
                return self.finish_dynamic_output(len);
            }
            return Ok(());
        }
        self.finish_dynamic_output(len)
    }

    fn finish_dynamic_output(&mut self, len: u32) -> Result<()> {
        let f = self.layout.fluent.clone().unwrap();
        let src = self.tmp(Some(f.output.base))?;
        let dst = self.tmp(Some(f.crypto.base + 640))?;
        self.keccak_hash(src, len, dst)?;
        for i in 0..8 {
            self.l.scratch.clear();
            let word = self.absolute_load(f.crypto.base + 640 + i * 4)?;
            self.l.reveal(word, 32 + i as usize * 4);
        }
        self.l.emit(Instruction {
            opcode: SystemOpcode::TERMINATE.global_opcode(),
            ..Default::default()
        });
        Ok(())
    }
}
