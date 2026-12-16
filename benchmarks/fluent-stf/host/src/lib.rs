//! Untrusted execution discovery for the full STF proof bridge.
pub mod app_profile;
pub mod crypto;
pub mod link;
pub mod plan;
use fluent_native_abi::{Call, Reply};
use fluentbase_runtime::{InvocationResult, RuntimeContext, RuntimeExecutor};
use fluentbase_types::{Address, BytecodeOrHash, B256};
use rwasm::{RwasmModule, TrapCode};
use rwasm_stf::runtime::NativeRuntime;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    pub call: Call,
    pub reply: Reply,
    #[serde(deserialize_with = "interruption")]
    pub interruption: Option<rwasm_openvm::StatelessRequest>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Module {
    pub hash: [u8; 32],
    #[serde(deserialize_with = "code")]
    pub raw: Vec<u8>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Discovery {
    #[serde(deserialize_with = "records")]
    pub records: Vec<Record>,
    #[serde(deserialize_with = "modules")]
    pub modules: Vec<Module>,
}
pub struct RecordingExecutor {
    pub inner: NativeRuntime,
    pub records: Vec<Record>,
    modules: BTreeMap<[u8; 32], Vec<u8>>,
}
fn reply(result: &InvocationResult) -> Reply {
    Reply {
        status: result.exit_code,
        consumed: result.fuel_consumed,
        refunded: result.fuel_refunded,
        output: result.output.clone(),
        return_data: result.return_data.clone(),
        memory_error: false,
    }
}
impl RecordingExecutor {
    pub fn new() -> anyhow::Result<Self> {
        Ok(Self {
            inner: NativeRuntime::new(Default::default())?,
            records: vec![],
            modules: BTreeMap::new(),
        })
    }
    fn interruption(
        &mut self,
        result: &InvocationResult,
    ) -> Option<rwasm_openvm::StatelessRequest> {
        if result.exit_code <= 0 {
            return None;
        }
        let params = fluentbase_types::SyscallInvocationParams::decode(&result.output)?;
        let length = params.input.end.checked_sub(params.input.start)?;
        if length > fluent_native_abi::REPLY_CAPACITY {
            return None;
        }
        let mut input = vec![0; length];
        self.inner
            .memory_read(result.exit_code as u32, params.input.start, &mut input)
            .ok()?;
        Some(rwasm_openvm::StatelessRequest {
            code_hash: params.code_hash.0,
            input,
            state: params.state,
            fuel_limit: params.fuel_limit,
        })
    }
    pub fn discovery(&self) -> Discovery {
        Discovery {
            records: self.records.clone(),
            modules: self
                .modules
                .iter()
                .map(|(hash, raw)| Module {
                    hash: *hash,
                    raw: raw.clone(),
                })
                .collect(),
        }
    }
}
impl RuntimeExecutor for RecordingExecutor {
    fn execute(&mut self, code: BytecodeOrHash, context: RuntimeContext) -> InvocationResult {
        let (hash, address) = match &code {
            BytecodeOrHash::Bytecode {
                bytecode,
                hash,
                address,
            } => {
                self.modules.insert(hash.0, bytecode.serialize());
                (*hash, *address)
            }
            BytecodeOrHash::Hash(hash) => (*hash, Address::ZERO),
        };
        let call = Call::Execute {
            hash: hash.0,
            address: address.into_array(),
            input: context.input.to_vec(),
            fuel: context.fuel_limit,
            state: context.state,
            depth: context.call_depth,
        };
        let result = self.inner.execute(code, context);
        let interruption = self.interruption(&result);
        self.records.push(Record {
            call,
            reply: reply(&result),
            interruption,
        });
        result
    }
    fn resume(
        &mut self,
        id: u32,
        output: Vec<u8>,
        pointer: u32,
        fuel: u64,
        refunded: i64,
        status: i32,
    ) -> InvocationResult {
        let call = Call::Resume {
            id,
            output: output.clone(),
            pointer,
            fuel,
            refunded,
            status,
        };
        let result = self
            .inner
            .resume(id, output, pointer, fuel, refunded, status);
        let interruption = self.interruption(&result);
        self.records.push(Record {
            call,
            reply: reply(&result),
            interruption,
        });
        result
    }
    fn memory_read(&mut self, id: u32, offset: usize, buffer: &mut [u8]) -> Result<(), TrapCode> {
        let call = Call::Read {
            id,
            offset: offset.try_into().map_err(|_| TrapCode::MemoryOutOfBounds)?,
            length: buffer
                .len()
                .try_into()
                .map_err(|_| TrapCode::MemoryOutOfBounds)?,
        };
        let result = self.inner.memory_read(id, offset, buffer);
        self.records.push(Record {
            call,
            interruption: None,
            reply: Reply {
                output: if result.is_ok() {
                    buffer.to_vec()
                } else {
                    vec![]
                },
                memory_error: result.is_err(),
                ..Default::default()
            },
        });
        result
    }
    fn warmup(&mut self, module: RwasmModule, hash: B256, address: Address) {
        self.modules.insert(hash.0, module.serialize());
        self.inner.warmup(module, hash, address);
        self.records.push(Record {
            call: Call::Warmup {
                hash: hash.0,
                address: address.into_array(),
            },
            reply: Default::default(),
            interruption: None,
        });
    }
    fn forget_runtime(&mut self, id: u32) {
        self.inner.forget_runtime(id);
        self.records.push(Record {
            call: Call::Forget { id },
            reply: Default::default(),
            interruption: None,
        });
    }
    fn reset_call_id_counter(&mut self) {
        self.inner.reset_call_id_counter();
        self.records.push(Record {
            call: Call::Reset,
            reply: Default::default(),
            interruption: None,
        });
    }
}

fn records<'de, D: serde::Deserializer<'de>>(decoder: D) -> Result<Vec<Record>, D::Error> {
    fluent_native_abi::decode_vec::<D, Record, 4096>(decoder)
}
fn modules<'de, D: serde::Deserializer<'de>>(decoder: D) -> Result<Vec<Module>, D::Error> {
    fluent_native_abi::decode_vec::<D, Module, 64>(decoder)
}
fn code<'de, D: serde::Deserializer<'de>>(decoder: D) -> Result<Vec<u8>, D::Error> {
    fluent_native_abi::decode_vec::<D, u8, { fluentbase_types::RWASM_MAX_CODE_SIZE }>(decoder)
}

fn interruption<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<rwasm_openvm::StatelessRequest>, D::Error> {
    #[derive(Deserialize)]
    struct Request {
        code_hash: [u8; 32],
        #[serde(deserialize_with = "bounded_bytes")]
        input: Vec<u8>,
        state: u32,
        fuel_limit: u64,
    }
    Ok(
        Option::<Request>::deserialize(d)?.map(|v| rwasm_openvm::StatelessRequest {
            code_hash: v.code_hash,
            input: v.input,
            state: v.state,
            fuel_limit: v.fuel_limit,
        }),
    )
}
/// Bound file reads before allocating an untrusted receipt or transcript.
pub fn read_bounded(path: impl AsRef<std::path::Path>, limit: u64) -> anyhow::Result<Vec<u8>> {
    use std::io::Read;
    let mut bytes = vec![];
    std::fs::File::open(path)?
        .take(
            limit
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("file limit overflow"))?,
        )
        .read_to_end(&mut bytes)?;
    anyhow::ensure!(bytes.len() as u64 <= limit, "file capacity exceeded");
    Ok(bytes)
}

fn bounded_bytes<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    fluent_native_abi::decode_vec::<D, u8, { fluent_native_abi::REPLY_CAPACITY }>(d)
}

#[cfg(test)]
mod decode_tests {
    use super::*;
    #[test]
    fn oversized_call_and_interruption_vectors_are_rejected() {
        let input = vec![0; fluent_native_abi::REPLY_CAPACITY + 1];
        let call = Call::Execute {
            hash: [0; 32],
            address: [0; 20],
            input: input.clone(),
            fuel: 1,
            state: 0,
            depth: 1,
        };
        let bytes = postcard::to_allocvec(&call).unwrap();
        assert!(postcard::from_bytes::<Call>(&bytes).is_err());
        let record = Record {
            call: Call::Reset,
            reply: Reply::default(),
            interruption: Some(rwasm_openvm::StatelessRequest {
                code_hash: [0; 32],
                input,
                state: 0,
                fuel_limit: 1,
            }),
        };
        let bytes = postcard::to_allocvec(&record).unwrap();
        assert!(postcard::from_bytes::<Record>(&bytes).is_err());
    }
}

pub mod profile;
