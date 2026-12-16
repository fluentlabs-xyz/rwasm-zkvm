//! A bounded, fresh Fluentbase frame. State transitions and resumptions are not accepted.
//! IDs, import signatures, fuel and exit codes come from the pinned `fluentbase-types` ABI.
use std::sync::Arc;

use anyhow::{ensure, Result};
use fluentbase_types::{import_linker_v1_preview, ExitCode, SysFuncIdx};
use rwasm::{ImportLinker, StoreTr, TrapCode, TypedCaller, Value};
use serde::{Deserialize, Serialize};
use tiny_keccak::{Hasher, Keccak};

use crate::ExecutionOutcome;
pub(crate) mod crypto_params;
pub(crate) mod crypto_reference;
mod native_crypto;

pub const FLUENTBASE_REVISION: &str = "5f1012a7294f73b5b290e0fa92046e99c00906fe";
pub(crate) const ABI: &[u8] = b"fluentbase_v1preview/openvm/metered-sdk/fresh-frame/v2\0";
pub(crate) const PUBLIC_VALUES: usize = 64;
pub(crate) const MAX_IO_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const IO_BOUNDS_EXIT: i32 = ExitCode::InputOutputOutOfBounds as i32;

/// All fields are committed invocation inputs. `return_data` is supplied by the caller,
/// not authenticated chain state or a proved child execution. `_output_size` and
/// `_read_output` observe this buffer, whereas `_write` appends to a fresh output buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FluentContext {
    pub input: Vec<u8>,
    pub return_data: Vec<u8>,
    pub state: u32,
    /// Service capacity, not a Fluentbase trap. Exceeding it fails execution/proving.
    pub max_output_bytes: u32,
}
impl Default for FluentContext {
    fn default() -> Self {
        Self {
            input: Vec::new(),
            return_data: Vec::new(),
            state: 0,
            max_output_bytes: 1024 * 1024,
        }
    }
}
impl FluentContext {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.input.len() <= MAX_IO_BYTES && self.return_data.len() <= MAX_IO_BYTES,
            "Fluentbase input/return data exceeds service limit"
        );
        ensure!(
            self.max_output_bytes as usize <= MAX_IO_BYTES,
            "Fluentbase output capacity exceeds service limit"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FluentOutcome {
    /// Raw canonical VM status and engine fuel; ExecutionHalted represents `_exit`
    /// or a host error whose signed code is stored in `exit_code`.
    pub execution: ExecutionOutcome,
    pub exit_code: i32,
    pub output: Vec<u8>,
}

pub(crate) fn keccak256(input: &[u8]) -> [u8; 32] {
    let mut h = Keccak::v256();
    h.update(input);
    let mut out = [0; 32];
    h.finalize(&mut out);
    out
}

/// Explicit capability allowlist: importing the upstream ABI never enables a host fallback.
fn supported(index: SysFuncIdx) -> bool {
    use SysFuncIdx::*;
    matches!(
        index,
        EXIT | STATE
            | READ_INPUT
            | INPUT_SIZE
            | WRITE_OUTPUT
            | OUTPUT_SIZE
            | READ_OUTPUT
            | FORWARD_OUTPUT
            | FUEL
            | DEBUG_LOG
            | CHARGE_FUEL
            | ENTER_UNCONSTRAINED
            | EXIT_UNCONSTRAINED
            | KECCAK256
            | KECCAK256_PERMUTE
            | SHA256_EXTEND
            | SHA256_COMPRESS
            | SHA256
            | BLAKE3
            | UINT256_MUL_MOD
            | UINT256_X2048_MUL
    ) || crypto_params::field_params(index).is_some()
        || crypto_params::curve_params(index).is_some()
}

#[cfg(test)]
pub(crate) fn import_linker() -> Arc<ImportLinker> {
    import_linker_for_profile(false, false)
}

pub(crate) fn import_linker_with_crypto(
    exec: bool,
    continuations: bool,
    enabled: bool,
) -> Arc<ImportLinker> {
    let mut linker = (*import_linker_for_profile(exec, continuations)).clone();
    if enabled {
        linker.insert_function(
            rwasm::ImportName::new(
                rwasm_openvm_crypto_abi::MODULE,
                rwasm_openvm_crypto_abi::FUNCTION,
            ),
            rwasm_openvm_crypto_abi::FUNCTION_ID,
            Default::default(),
            &[rwasm::ValType::I32; 5],
            &[rwasm::ValType::I32],
        );
    }
    Arc::new(linker)
}

pub(crate) fn import_linker_for_profile(exec: bool, continuations: bool) -> Arc<ImportLinker> {
    let mut linker = ImportLinker::default();
    for (name, entity) in import_linker_v1_preview().iter() {
        if SysFuncIdx::from_repr(entity.sys_func_idx).is_some_and(|id| {
            supported(id)
                || (exec && id == SysFuncIdx::EXEC)
                || (continuations && id == SysFuncIdx::RESUME)
        }) {
            linker.insert_entity(name, entity);
        }
    }
    Arc::new(linker)
}

pub(crate) fn normalize_exit(code: i32) -> i32 {
    ExitCode::from(code).into_i32()
}

/// Independent reference callback: uses Rust host routines, never the native lowerer.
/// Also discovers the stateless call tree as untrusted witness data. Native frame proofs
/// re-execute the code and the bundle verifier checks every child independently.
pub(crate) struct ReferenceContext {
    pub invocation: FluentContext,
    pub output: Vec<u8>,
    pub exit_code: i32,
    pub overflow: bool,
    pub halted: bool,
    pub calls: Option<Vec<crate::exec::Call>>,
    pub cursor: usize,
    pub pending: Option<crate::exec::Request>,
}
pub(crate) fn reference_handler(
    caller: &mut TypedCaller<'_, ReferenceContext>,
    index: u32,
    params: &[Value],
    result: &mut [Value],
) -> std::result::Result<(), TrapCode> {
    if index == rwasm_openvm_crypto_abi::FUNCTION_ID {
        return native_crypto::reference(caller, params, result);
    }
    use SysFuncIdx::*;
    let p = |i: usize| params[i].i32().unwrap() as u32 as usize;
    let halt = |caller: &mut TypedCaller<'_, ReferenceContext>, code| {
        caller.data_mut().exit_code = code;
        caller.data_mut().halted = true;
        TrapCode::ExecutionHalted
    };
    let index = SysFuncIdx::from_repr(index).ok_or(TrapCode::UnknownExternalFunction)?;
    match index {
        EXEC => return crate::exec::reference_exec(caller, params, result),
        RESUME => return Err(halt(caller, ExitCode::RootCallOnly as i32)),
        EXIT => return Err(halt(caller, normalize_exit(params[0].i32().unwrap()))),
        STATE => result[0] = Value::I32(caller.data().invocation.state as i32),
        INPUT_SIZE => result[0] = Value::I32(caller.data().invocation.input.len() as i32),
        OUTPUT_SIZE => result[0] = Value::I32(caller.data().invocation.return_data.len() as i32),
        FUEL => result[0] = Value::I64(caller.remaining_fuel().unwrap() as i64),
        READ_INPUT | READ_OUTPUT => {
            let buffer = if index == READ_INPUT {
                &caller.data().invocation.input
            } else {
                &caller.data().invocation.return_data
            };
            let offset = p(1);
            let len = p(2);
            if offset > buffer.len() || len > buffer.len() - offset {
                return Err(halt(caller, IO_BOUNDS_EXIT));
            }
            let bytes = buffer[offset..offset + len].to_vec();
            caller.memory_write(p(0), &bytes)?;
        }
        WRITE_OUTPUT | FORWARD_OUTPUT => {
            let data = if index == WRITE_OUTPUT {
                caller.memory_read_into_vec(p(0), p(1))?
            } else {
                let buffer = &caller.data().invocation.return_data;
                if p(0) > buffer.len() || p(1) > buffer.len() - p(0) {
                    return Err(halt(caller, IO_BOUNDS_EXIT));
                }
                buffer[p(0)..p(0) + p(1)].to_vec()
            };
            if data.len()
                > caller.data().invocation.max_output_bytes as usize - caller.data().output.len()
            {
                caller.data_mut().overflow = true;
                return Err(TrapCode::IllegalOpcode);
            }
            caller.data_mut().output.extend_from_slice(&data);
        }
        DEBUG_LOG => {
            caller.memory_read_into_vec(p(0), p(1))?;
        }
        CHARGE_FUEL => caller.try_consume_fuel(params[0].i64().unwrap() as u64)?,
        ENTER_UNCONSTRAINED | EXIT_UNCONSTRAINED => {}
        KECCAK256 => {
            let bytes = caller.memory_read_into_vec(p(0), p(1))?;
            caller.memory_write(p(2), &keccak256(&bytes))?;
        }
        KECCAK256_PERMUTE => {
            let mut bytes = [0; 200];
            caller.memory_read(p(0), &mut bytes)?;
            let mut state = [0; 25];
            for (lane, bytes) in state.iter_mut().zip(bytes.chunks_exact(8)) {
                *lane = u64::from_le_bytes(bytes.try_into().unwrap());
            }
            tiny_keccak::keccakf(&mut state);
            for (lane, bytes) in state.iter().zip(bytes.chunks_exact_mut(8)) {
                bytes.copy_from_slice(&lane.to_le_bytes());
            }
            caller.memory_write(p(0), &bytes)?;
        }
        SHA256 | BLAKE3 => {
            use sha2::Digest;
            let bytes = caller.memory_read_into_vec(p(0), p(1))?;
            let digest: [u8; 32] = if index == SHA256 {
                sha2::Sha256::digest(&bytes).into()
            } else {
                *blake3::hash(&bytes).as_bytes()
            };
            caller.memory_write(p(2), &digest)?;
        }
        SHA256_EXTEND => {
            let mut bytes = [0; 64];
            caller.memory_read(p(0), &mut bytes)?;
            let mut w = [0; 64];
            for (word, bytes) in w.iter_mut().zip(bytes.chunks_exact(4)) {
                *word = u32::from_le_bytes(bytes.try_into().unwrap());
            }
            crypto_reference::sha_extend(&mut w);
            let out: Vec<_> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            caller.memory_write(p(0), &out)?;
        }
        SHA256_COMPRESS => {
            let mut h = [0; 32];
            caller.memory_read(p(0), &mut h)?;
            let mut w = [0; 256];
            caller.memory_read(p(1), &mut w)?;
            let mut state = [0; 8];
            let mut words = [0; 64];
            for (word, bytes) in state.iter_mut().zip(h.chunks_exact(4)) {
                *word = u32::from_le_bytes(bytes.try_into().unwrap());
            }
            for (word, bytes) in words.iter_mut().zip(w.chunks_exact(4)) {
                *word = u32::from_le_bytes(bytes.try_into().unwrap());
            }
            crypto_reference::sha_compress(&mut state, &words);
            let bytes: Vec<_> = state.iter().flat_map(|v| v.to_le_bytes()).collect();
            caller.memory_write(p(0), &bytes)?;
        }
        index
            if crypto_params::field_params(index).is_some()
                || crypto_params::curve_params(index).is_some()
                || matches!(index, UINT256_MUL_MOD | UINT256_X2048_MUL) =>
        {
            return crypto_reference::arithmetic_handler(caller, index, params);
        }
        _ => return Err(TrapCode::UnknownExternalFunction),
    }
    Ok(())
}

impl crate::RwasmProgram {
    pub fn execute_fluent_reference(
        &self,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<FluentOutcome> {
        Ok(self
            .execute_fluent_reference_with_memory(inputs, fuel_limit)?
            .0)
    }

    pub fn execute_fluent_reference_with_memory(
        &self,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<(FluentOutcome, Vec<u8>)> {
        let (outcome, memory, pending) = self.run_fluent_reference(inputs, fuel_limit)?;
        ensure!(pending.is_none(), "unresolved stateless exec");
        Ok((outcome, memory))
    }

    pub(crate) fn run_fluent_reference(
        &self,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<(FluentOutcome, Vec<u8>, Option<crate::exec::Request>)> {
        let invocation = self
            .fluent
            .clone()
            .ok_or_else(|| anyhow::anyhow!("not a Fluentbase program"))?;
        ensure!(inputs.len() == self.input_count, "input count mismatch");
        let (module, _) = rwasm::RwasmModule::compile(self.config(), &self.wasm)?;
        let ctx = ReferenceContext {
            invocation,
            output: Vec::new(),
            exit_code: 0,
            overflow: false,
            halted: false,
            calls: self.exec.clone(),
            cursor: 0,
            pending: None,
        };
        let mut executor = rwasm::RwasmStore::new(
            import_linker_with_crypto(
                self.exec.is_some(),
                self.continuations,
                self.native_crypto_imports,
            ),
            ctx,
            reference_handler,
            self.options.fuel_metering.then_some(fuel_limit),
            Some(self.limits.max_memory_pages),
        );
        let params: Vec<_> = inputs.iter().map(|&x| Value::I32(x as i32)).collect();
        let mut results = vec![Value::I32(0); self.result_count];
        let engine = rwasm::ExecutionEngine::new();
        let initialization = engine.entrypoint(&mut executor, &module);
        let during_initialization = initialization.is_err();
        let trap = initialization
            .and_then(|()| engine.execute(&mut executor, &module, &params, &mut results))
            .err()
            .or_else(|| executor.data().halted.then_some(TrapCode::ExecutionHalted));
        ensure!(
            !executor.data().overflow,
            "Fluentbase output capacity exceeded"
        );
        let remaining = executor.remaining_fuel().unwrap_or(0);
        let execution = ExecutionOutcome {
            result: if trap.is_none() && self.result_count != 0 {
                results[0].i32().unwrap() as u32
            } else {
                0
            },
            trap: trap.map(|t| t as u8),
            fuel_consumed: if self.options.fuel_metering {
                fuel_limit - remaining
            } else {
                0
            },
            fuel_remaining: remaining,
            during_initialization,
        };
        let outcome = FluentOutcome {
            execution,
            exit_code: executor.data().exit_code,
            output: executor.data().output.clone(),
        };
        let memory = executor.memory_read_into_vec(0, executor.memory_size_bytes())?;
        if let Some(calls) = &self.exec {
            ensure!(
                executor.data().pending.is_some() || executor.data().cursor == calls.len(),
                "unused exec records"
            );
        }
        Ok((outcome, memory, executor.data().pending.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rwasm::{CompilationConfig, RwasmModule};

    #[test]
    fn canonical_import_table_matches_supported_capabilities() -> Result<()> {
        use SysFuncIdx::{EXEC, RESUME};
        let upstream = import_linker_v1_preview();
        let selected = import_linker();
        let mut accepted = 0;
        let mut rejected = 0;
        for (name, entity) in upstream.iter() {
            let index = SysFuncIdx::from_repr(entity.sys_func_idx).unwrap();
            let signature = |values: &[rwasm::ValType], kind| {
                if values.is_empty() {
                    String::new()
                } else {
                    format!(
                        "({kind} {})",
                        values
                            .iter()
                            .map(|t| match t {
                                rwasm::ValType::I32 => "i32",
                                rwasm::ValType::I64 => "i64",
                                _ => panic!("unexpected syscall value type"),
                            })
                            .collect::<Vec<_>>()
                            .join(" ")
                    )
                }
            };
            let wasm = wat::parse_str(format!(
                "(module (import \"{}\" \"{}\" (func {} {})) (func (export \"main\")))",
                name.module(),
                name.name(),
                signature(entity.params, "param"),
                signature(entity.result, "result"),
            ))?;
            let compile = |linker| {
                RwasmModule::compile(
                    CompilationConfig::default()
                        .with_entrypoint_name("main".into())
                        .with_import_linker(linker),
                    &wasm,
                )
            };
            assert!(compile(upstream.clone()).is_ok(), "upstream {name}");
            let compile_selected =
                crate::RwasmProgram::compile_fluent(&wasm, "main", FluentContext::default());
            if matches!(index, EXEC | RESUME) {
                assert!(compile_selected.is_err(), "must reject {name}");
                assert!(selected.resolve_by_func_idx(entity.sys_func_idx).is_none());
                rejected += 1;
            } else {
                assert!(
                    compile_selected.is_ok(),
                    "must accept {name}: {:?}",
                    compile_selected.err()
                );
                let actual = selected.resolve_by_func_idx(entity.sys_func_idx).unwrap();
                assert_eq!(actual.params, entity.params, "{name}");
                assert_eq!(actual.result, entity.result, "{name}");
                assert_eq!(
                    actual.syscall_fuel_param, entity.syscall_fuel_param,
                    "{name}"
                );
                assert!(
                    actual.intrinsic.is_none(),
                    "unexpected intrinsic for {name}"
                );
                accepted += 1;
            }
        }
        assert_eq!((accepted, rejected), (46, 2));
        assert_eq!(selected.iter().count(), accepted);
        for index in [
            SysFuncIdx::WRITE_FD as u32,
            SysFuncIdx::POSEIDON as u32,
            u32::MAX,
        ] {
            assert!(selected.resolve_by_func_idx(index).is_none());
        }
        Ok(())
    }
}
