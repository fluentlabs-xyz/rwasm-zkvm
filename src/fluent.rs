//! A bounded, fresh Fluentbase frame. State transitions and resumptions are not accepted.
//! ABI/fuel snapshot: fluentbase revision below, crates/types/{import_linker,block_fuel}.rs.
use std::sync::Arc;

use anyhow::{ensure, Result};
use rwasm::{
    ImportLinker, ImportName, LinearFuelParams, StoreTr, SyscallFuelParams, TrapCode, TypedCaller,
    Value,
};
use serde::{Deserialize, Serialize};
use tiny_keccak::{Hasher, Keccak};
use wasmparser::ValType;

use crate::ExecutionOutcome;
pub(crate) mod crypto_params;
pub(crate) mod crypto_reference;

pub const FLUENTBASE_REVISION: &str = "2a0687b2a5ea09a086e9e04d910b8425174630ab";
pub(crate) const ABI: &[u8] = b"fluentbase_v1preview/openvm/metered-sdk/fresh-frame/v2\0";
pub(crate) const PUBLIC_VALUES: usize = 64;
pub(crate) const MAX_IO_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const IO_BOUNDS_EXIT: i32 = -1007;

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

// Frozen identifiers and signatures, independent of Wasm import order.
pub(crate) mod id {
    pub const EXIT: u32 = 1;
    pub const STATE: u32 = 2;
    pub const READ: u32 = 3;
    pub const INPUT_SIZE: u32 = 4;
    pub const WRITE: u32 = 5;
    pub const OUTPUT_SIZE: u32 = 6;
    pub const READ_OUTPUT: u32 = 7;
    pub const FORWARD_OUTPUT: u32 = 0xb;
    pub const FUEL: u32 = 0xd;
    pub const DEBUG_LOG: u32 = 0x10;
    pub const CHARGE_FUEL: u32 = 0x11;
    pub const ENTER_UNCONSTRAINED: u32 = 0x12;
    pub const EXIT_UNCONSTRAINED: u32 = 0x13;
    pub const KECCAK256: u32 = 0x101;
    pub const KECCAK256_PERMUTE: u32 = 0x102;
    pub const SHA256_EXTEND: u32 = 0x105;
    pub const SHA256_COMPRESS: u32 = 0x106;
    pub const SHA256: u32 = 0x118;
    pub const BLAKE3: u32 = 0x117;
}

pub(crate) fn import_linker() -> Arc<ImportLinker> {
    use id::*;
    use ValType::{I32, I64};
    let mut linker = ImportLinker::default();
    let mut add = |name, id, params, result, fuel| {
        linker.insert_function(
            ImportName::new("fluentbase_v1preview", name),
            id,
            fuel,
            params,
            result,
        )
    };
    let constant = |n| SyscallFuelParams::Const(n);
    let linear = |param_index, base_fuel, word_cost| {
        SyscallFuelParams::LinearFuel(LinearFuelParams {
            param_index,
            base_fuel,
            word_cost,
        })
    };
    add("_exit", EXIT, &[I32], &[], SyscallFuelParams::None);
    add("_state", STATE, &[], &[I32], constant(400));
    add("_read", READ, &[I32; 3], &[], linear(1, 400, 60));
    add("_input_size", INPUT_SIZE, &[], &[I32], constant(400));
    add("_write", WRITE, &[I32; 2], &[], linear(1, 400, 500));
    add("_output_size", OUTPUT_SIZE, &[], &[I32], constant(400));
    add(
        "_read_output",
        READ_OUTPUT,
        &[I32; 3],
        &[],
        linear(1, 400, 60),
    );
    add(
        "_forward_output",
        FORWARD_OUTPUT,
        &[I32; 2],
        &[],
        linear(1, 400, 500),
    );
    add("_fuel", FUEL, &[], &[I64], constant(400));
    add(
        "_debug_log",
        DEBUG_LOG,
        &[I32; 2],
        &[],
        linear(1, 1000, 320),
    );
    add("_charge_fuel", CHARGE_FUEL, &[I64], &[], constant(400));
    add(
        "_enter_unconstrained",
        ENTER_UNCONSTRAINED,
        &[],
        &[],
        SyscallFuelParams::None,
    );
    add(
        "_exit_unconstrained",
        EXIT_UNCONSTRAINED,
        &[],
        &[],
        SyscallFuelParams::None,
    );
    add("_keccak256", KECCAK256, &[I32; 3], &[], linear(2, 600, 120));
    add(
        "_keccak256_permute",
        KECCAK256_PERMUTE,
        &[I32],
        &[],
        constant(600),
    );
    add("_sha256_extend", SHA256_EXTEND, &[I32], &[], constant(1200));
    add(
        "_sha256_compress",
        SHA256_COMPRESS,
        &[I32; 2],
        &[],
        constant(1200),
    );
    add("_sha256", SHA256, &[I32; 3], &[], linear(2, 1200, 240));
    add("_blake3", BLAKE3, &[I32; 3], &[], linear(2, 1200, 240));
    for (name, index, arity, fuel) in crypto_params::ARITHMETIC_IMPORTS {
        add(
            name,
            *index,
            if *arity == 1 {
                &[I32][..]
            } else if *arity == 2 {
                &[I32; 2][..]
            } else if *arity == 3 {
                &[I32; 3][..]
            } else {
                &[I32; 4][..]
            },
            &[],
            constant(*fuel),
        );
    }
    Arc::new(linker)
}

pub(crate) fn normalize_exit(code: i32) -> i32 {
    match code {
        0 | -1 | -3 | -1015..=-1002 | -2011..=-2001 | -3002..=-3001 => code,
        _ => -1006,
    }
}

/// Independent reference callback: uses Rust host routines, never the native lowerer.
/// These routines are only a differential oracle, never witness generators for proofs.
pub(crate) struct ReferenceContext {
    pub invocation: FluentContext,
    pub output: Vec<u8>,
    pub exit_code: i32,
    pub overflow: bool,
    pub halted: bool,
}
pub(crate) fn reference_handler(
    caller: &mut TypedCaller<'_, ReferenceContext>,
    index: u32,
    params: &[Value],
    result: &mut [Value],
) -> std::result::Result<(), TrapCode> {
    use id::*;
    let p = |i: usize| params[i].i32().unwrap() as u32 as usize;
    let halt = |caller: &mut TypedCaller<'_, ReferenceContext>, code| {
        caller.data_mut().exit_code = code;
        caller.data_mut().halted = true;
        TrapCode::ExecutionHalted
    };
    match index {
        EXIT => return Err(halt(caller, normalize_exit(params[0].i32().unwrap()))),
        STATE => result[0] = Value::I32(caller.data().invocation.state as i32),
        INPUT_SIZE => result[0] = Value::I32(caller.data().invocation.input.len() as i32),
        OUTPUT_SIZE => result[0] = Value::I32(caller.data().invocation.return_data.len() as i32),
        FUEL => result[0] = Value::I64(caller.remaining_fuel().unwrap() as i64),
        READ | READ_OUTPUT => {
            let buffer = if index == READ {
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
        WRITE | FORWARD_OUTPUT => {
            let data = if index == WRITE {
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
        0x201..=0x802 => return crypto_reference::arithmetic_handler(caller, index, params),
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
        };
        let mut executor = rwasm::RwasmStore::new(
            import_linker(),
            ctx,
            reference_handler,
            Some(fuel_limit),
            Some(self.limits.max_memory_pages),
        );
        let params: Vec<_> = inputs.iter().map(|&x| Value::I32(x as i32)).collect();
        let mut results = vec![Value::I32(0); self.result_count];
        let engine = rwasm::ExecutionEngine::new();
        let trap = engine
            .entrypoint(&mut executor, &module)
            .and_then(|()| engine.execute(&mut executor, &module, &params, &mut results))
            .err()
            .or_else(|| executor.data().halted.then_some(TrapCode::ExecutionHalted));
        ensure!(
            !executor.data().overflow,
            "Fluentbase output capacity exceeded"
        );
        let remaining = executor.remaining_fuel().unwrap();
        let execution = ExecutionOutcome {
            result: if trap.is_none() && self.result_count != 0 {
                results[0].i32().unwrap() as u32
            } else {
                0
            },
            trap: trap.map(|t| t as u8),
            fuel_consumed: fuel_limit - remaining,
            fuel_remaining: remaining,
        };
        let outcome = FluentOutcome {
            execution,
            exit_code: executor.data().exit_code,
            output: executor.data().output.clone(),
        };
        let memory = executor.memory_read_into_vec(0, executor.memory_size_bytes())?;
        Ok((outcome, memory))
    }
}
