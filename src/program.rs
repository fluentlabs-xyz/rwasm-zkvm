use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use rwasm::{
    always_failing_syscall_handler, CompilationConfig, ImportLinker, Opcode, RwasmModule, StoreTr,
    StrategyDefinition, Value,
};
use sha2::{Digest, Sha256};
use wasmparser::{ExternalKind, Parser, Payload, ValType};

use crate::ExecutionOutcome;

pub const MAX_CODE_LEN: usize = 4096;
pub const MAX_STACK_SLOTS: usize = 256;
pub const MAX_INPUTS: usize = 16;
pub const MAX_WASM_BYTES: usize = 1024 * 1024;
pub const RUNTIME_REVISION: &str = "56625487d1afbcf4cc6eba9391ea48b2bb6b59d9";

/// A validated, canonical compiler artifact. Raw decoded rWasm is deliberately not accepted.
#[derive(Clone)]
pub struct RwasmProgram {
    pub(crate) module: RwasmModule,
    pub(crate) wasm: Vec<u8>,
    pub(crate) entrypoint: String,
    pub(crate) input_count: usize,
    pub(crate) code_hash: [u8; 32],
}

pub(crate) fn compilation_config(entrypoint: &str) -> CompilationConfig {
    CompilationConfig::default_strategy_compatible()
        .with_entrypoint_name(entrypoint.into())
        .with_consume_fuel(true)
        .with_max_code_len(MAX_CODE_LEN as u32)
}

impl RwasmProgram {
    /// The initial subset has one function, i32 parameters, one i32 result, and no host state.
    pub fn compile(wasm: &[u8], entrypoint: &str) -> Result<Self> {
        ensure!(
            wasm.len() <= MAX_WASM_BYTES,
            "Wasm exceeds the prototype input limit"
        );
        let (module, constructor) = RwasmModule::compile(compilation_config(entrypoint), wasm)
            .context("canonical rWasm compilation failed")?;
        ensure!(constructor.is_none(), "constructor inputs are unsupported");

        let mut types = Vec::new();
        let mut function_types = Vec::new();
        let mut entry_index = None;
        for payload in Parser::new(0).parse_all(wasm) {
            match payload? {
                Payload::TypeSection(section) => {
                    for ty in section.into_iter_err_on_gc_types() {
                        types.push(ty?);
                    }
                }
                Payload::FunctionSection(section) => {
                    for ty in section {
                        function_types.push(ty?);
                    }
                }
                Payload::ExportSection(section) => {
                    for export in section {
                        let export = export?;
                        if export.name == entrypoint && export.kind == ExternalKind::Func {
                            entry_index = Some(export.index as usize);
                        }
                    }
                }
                Payload::ImportSection(section) => {
                    ensure!(section.count() == 0, "imports are unsupported")
                }
                Payload::MemorySection(section) => {
                    ensure!(section.count() == 0, "linear memory is unsupported")
                }
                Payload::TableSection(section) => {
                    ensure!(section.count() == 0, "tables are unsupported")
                }
                Payload::GlobalSection(section) => {
                    ensure!(section.count() == 0, "globals are unsupported")
                }
                Payload::DataSection(section) => {
                    ensure!(section.count() == 0, "data segments are unsupported")
                }
                Payload::ElementSection(section) => {
                    ensure!(section.count() == 0, "element segments are unsupported")
                }
                Payload::StartSection { .. } => bail!("start functions are unsupported"),
                _ => {}
            }
        }
        ensure!(
            function_types.len() == 1,
            "the prototype requires exactly one defined function"
        );
        let entry_index = entry_index.context("entrypoint export not found")?;
        let type_index = *function_types
            .get(entry_index)
            .context("invalid entrypoint index")? as usize;
        let signature = types.get(type_index).context("invalid entrypoint type")?;
        ensure!(
            signature.params().iter().all(|ty| *ty == ValType::I32),
            "only i32 inputs are supported"
        );
        ensure!(
            signature.params().len() <= MAX_INPUTS,
            "too many input parameters"
        );
        ensure!(
            signature.results() == [ValType::I32],
            "exactly one i32 result is required"
        );

        // This also rejects operations in code that would be unreachable for a particular input.
        // A low fuel limit must never make an unsupported program appear supported.
        for (pc, opcode) in module.code_section.iter().enumerate() {
            ensure!(
                supported(*opcode),
                "unsupported rWasm opcode at pc {pc}: {opcode:?}"
            );
            ensure!(
                !matches!(opcode, Opcode::ReturnCallInternal(_)) || pc == module.source_pc as usize,
                "only the compiler's entrypoint tail jump is supported (pc {pc})"
            );
            ensure!(
                !matches!(
                    opcode,
                    Opcode::Trap(
                        rwasm::TrapCode::InterruptionCalled | rwasm::TrapCode::ExecutionHalted
                    )
                ),
                "host interruption and halt statuses are unsupported"
            );
        }
        // Only the compiler's side-effect-free stack reservation prologue is supported initially.
        let prologue = &module.code_section[..module.source_pc as usize];
        ensure!(
            matches!(prologue, [Opcode::StackCheck(_), Opcode::Return]) || prologue.is_empty(),
            "module initialization is unsupported"
        );
        let mut hash = Sha256::new();
        hash.update(b"rwasm-openvm/code/v1\0");
        hash.update(RUNTIME_REVISION.as_bytes());
        hash.update((entrypoint.len() as u64).to_le_bytes());
        hash.update(entrypoint.as_bytes());
        hash.update(module.serialize());
        Ok(Self {
            input_count: signature.params().len(),
            module,
            wasm: wasm.to_vec(),
            entrypoint: entrypoint.into(),
            code_hash: hash.finalize().into(),
        })
    }

    pub fn code_hash(&self) -> [u8; 32] {
        self.code_hash
    }

    /// Canonical artifact for external interpreter baselines. Its identity must be authenticated
    /// by those baselines; decoding these bytes alone does not validate their structure.
    pub fn canonical_module_bytes(&self) -> Vec<u8> {
        self.module.serialize()
    }

    pub fn input_count(&self) -> usize {
        self.input_count
    }

    pub fn opcodes(&self) -> &[Opcode] {
        &self.module.code_section
    }

    /// Independent canonical interpreter baseline; never used to generate or verify a proof.
    pub fn execute_reference(&self, inputs: &[u32], fuel_limit: u64) -> Result<ExecutionOutcome> {
        ensure!(inputs.len() == self.input_count, "input count mismatch");
        let strategy =
            StrategyDefinition::new_as_rwasm(compilation_config(&self.entrypoint), &self.wasm)?;
        let mut executor = strategy.create_executor(
            Arc::new(ImportLinker::default()),
            (),
            always_failing_syscall_handler,
            Some(fuel_limit),
            None,
        )?;
        let params: Vec<_> = inputs.iter().map(|&x| Value::I32(x as i32)).collect();
        let mut result = [Value::I32(0)];
        let trap = executor
            .execute(&self.entrypoint, &params, &mut result)
            .err();
        let remaining = executor.remaining_fuel().context("expected bounded fuel")?;
        Ok(ExecutionOutcome {
            result: if trap.is_none() {
                result[0].i32().context("expected i32")? as u32
            } else {
                0
            },
            trap: trap.map(|trap| trap as u8),
            fuel_consumed: fuel_limit - remaining,
            fuel_remaining: remaining,
        })
    }
}

fn supported(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::I32Const(_)
            | Opcode::LocalGet(_)
            | Opcode::LocalSet(_)
            | Opcode::LocalTee(_)
            | Opcode::Drop
            | Opcode::BulkConst(_)
            | Opcode::BulkDrop(_)
            | Opcode::StackCheck(_)
            | Opcode::SignatureCheck(_)
            | Opcode::ConsumeFuel(_)
            | Opcode::Return
            | Opcode::ReturnCallInternal(_)
            | Opcode::Unreachable
            | Opcode::Trap(_)
            | Opcode::I32Add
            | Opcode::I32Sub
            | Opcode::I32Mul
            | Opcode::I32And
            | Opcode::I32Or
            | Opcode::I32Xor
    )
}
