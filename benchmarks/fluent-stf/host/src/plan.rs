//! Validates the root-only continuation ledger and derives native images without execution.
use crate::Discovery;
use anyhow::{ensure, Context, Result};
use fluent_native_abi::{Call, Reply};
use fluentbase_types::{Address, SyscallInvocationParams};
use rwasm_openvm::{ExecutionOutcome, FluentOutcome, FrameCall, StatelessRequest};
use std::collections::{BTreeMap, BTreeSet};
#[derive(Clone, Debug)]
pub struct Invocation {
    pub input: Vec<u8>,
    pub returns: Vec<u8>,
    pub fuel: u64,
    pub state: u32,
}
#[derive(Clone, Debug)]
pub struct Instance {
    pub hash: [u8; 32],
    pub raw: Vec<u8>,
    pub system: bool,
    pub initial: StatelessRequest,
    pub input_capacity: usize,
    pub return_capacity: usize,
    pub calls: Vec<FrameCall>,
    spent: u64,
}
#[derive(Clone, Debug)]
pub enum Action {
    Noop,
    Run {
        instance: usize,
        fresh: bool,
        resume: bool,
        invocation: Invocation,
        remaining: u64,
        params: Option<SyscallInvocationParams>,
    },
    Read {
        instance: usize,
        offset: u32,
        length: u32,
    },
}
pub struct Plan {
    pub instances: Vec<Instance>,
    pub actions: Vec<Action>,
}
#[derive(Clone)]
struct Pending {
    instance: usize,
    invocation: Invocation,
    params: SyscallInvocationParams,
    request: StatelessRequest,
}
fn invocation(call: &Call) -> Invocation {
    let Call::Execute {
        input, fuel, state, ..
    } = call
    else {
        unreachable!()
    };
    Invocation {
        input: input.clone(),
        returns: vec![],
        fuel: *fuel,
        state: *state,
    }
}
impl Plan {
    pub fn new(discovery: &Discovery) -> Result<Self> {
        ensure!(
            discovery.records.len() <= 4096 && discovery.modules.len() <= 64,
            "native discovery capacity exceeded"
        );
        let mut modules = BTreeMap::new();
        for module in &discovery.modules {
            ensure!(
                module.raw.len() <= fluentbase_types::RWASM_MAX_CODE_SIZE,
                "native module capacity exceeded"
            );
            ensure!(
                fluentbase_types::keccak256(&module.raw).0 == module.hash,
                "native module preimage mismatch"
            );
            ensure!(
                modules.insert(module.hash, module.raw.clone()).is_none(),
                "duplicate native module"
            );
        }
        let mut used = BTreeSet::new();
        let mut instances: Vec<Instance> = vec![];
        let mut actions = vec![];
        let mut systems = BTreeMap::new();
        let mut pending: BTreeMap<u32, Pending> = BTreeMap::new();
        let mut next = 1;
        for record in &discovery.records {
            let reply = &record.reply;
            ensure!(
                reply.status > 0 || record.interruption.is_none(),
                "unexpected interruption witness"
            );
            ensure!(
                !reply.memory_error && reply.refunded == 0 && reply.return_data.is_empty(),
                "unsupported native reply profile"
            );
            let mut active = None;
            let mut action = match &record.call {
                Call::Execute {
                    hash,
                    address,
                    input,
                    fuel,
                    state,
                    depth,
                } => {
                    ensure!(*depth > 0, "application acquired root privileges");
                    let address = Address::from(*address);
                    let system = fluentbase_types::is_execute_using_system_runtime(&address);
                    ensure!(
                        !system
                            || (!fluentbase_types::is_engine_metered_precompile(&address)
                                && *state == fluentbase_types::STATE_MAIN),
                        "unsupported native system policy"
                    );
                    let raw = modules
                        .get(hash)
                        .context("missing admitted native preimage")?;
                    used.insert(*hash);
                    let existing = system.then(|| systems.get(hash).copied()).flatten();
                    let fresh = existing.is_none();
                    let instance = if let Some(index) = existing {
                        index
                    } else {
                        ensure!(instances.len() < 64, "native instance capacity exceeded");
                        let index = instances.len();
                        instances.push(Instance {
                            hash: *hash,
                            raw: raw.clone(),
                            system,
                            initial: StatelessRequest {
                                code_hash: *hash,
                                input: input.clone(),
                                state: *state,
                                fuel_limit: *fuel,
                            },
                            input_capacity: input.len(),
                            return_capacity: 0,
                            calls: vec![],
                            spent: 0,
                        });
                        if system {
                            systems.insert(*hash, index);
                        }
                        index
                    };
                    let invocation = invocation(&record.call);
                    active = Some((instance, invocation.clone()));
                    Action::Run {
                        instance,
                        fresh,
                        resume: false,
                        invocation,
                        remaining: 0,
                        params: None,
                    }
                }
                Call::Resume {
                    id,
                    output,
                    pointer,
                    fuel,
                    refunded,
                    status,
                } => {
                    let previous = pending
                        .remove(id)
                        .context("unknown or reused native resume capability")?;
                    ensure!(
                        *pointer == previous.params.fuel16_ptr
                            && *status <= 0
                            && *fuel <= previous.params.fuel_limit,
                        "native resume differs from pending request"
                    );
                    let instance = previous.instance;
                    let image = &mut instances[instance];
                    let mut invocation = previous.invocation;
                    if image.system {
                        ensure!(*pointer == 0, "unsupported system fuel pointer");
                        invocation.returns = output.clone();
                    } else {
                        ensure!(*refunded == 0, "contract refund profile is not implemented");
                        image.spent = image
                            .spent
                            .checked_add(*fuel)
                            .context("native external fuel overflow")?;
                        image.calls.push(FrameCall {
                            request: previous.request.clone(),
                            outcome: FluentOutcome {
                                execution: ExecutionOutcome {
                                    result: 0,
                                    trap: (*status != 0)
                                        .then_some(rwasm::TrapCode::ExecutionHalted as u8),
                                    during_initialization: false,
                                    fuel_consumed: *fuel,
                                    fuel_remaining: previous.request.fuel_limit - *fuel,
                                },
                                exit_code: *status,
                                output: output.clone(),
                            },
                        });
                    }
                    active = Some((instance, invocation.clone()));
                    Action::Run {
                        instance,
                        fresh: false,
                        resume: !image.system,
                        invocation,
                        remaining: 0,
                        params: None,
                    }
                }
                Call::Read { id, offset, length } => {
                    let previous = pending
                        .get(id)
                        .context("memory read without a pending native frame")?;
                    ensure!(
                        reply.output.len() == *length as usize,
                        "native read length mismatch"
                    );
                    let expected = Reply {
                        output: reply.output.clone(),
                        ..Default::default()
                    };
                    ensure!(*reply == expected, "invalid native memory reply");
                    Action::Read {
                        instance: previous.instance,
                        offset: *offset,
                        length: *length,
                    }
                }
                Call::Forget { id } => {
                    pending.remove(id);
                    ensure!(*reply == Reply::default(), "nonempty native forget result");
                    Action::Noop
                }
                Call::Reset => {
                    pending.clear();
                    next = 1;
                    ensure!(*reply == Reply::default(), "nonempty native reset result");
                    Action::Noop
                }
                Call::Warmup { hash, .. } => {
                    ensure!(modules.contains_key(hash), "missing warmed native preimage");
                    used.insert(*hash);
                    ensure!(*reply == Reply::default(), "nonempty native warmup result");
                    Action::Noop
                }
            };
            if let Some((instance, invocation)) = active {
                let image = &mut instances[instance];
                image.input_capacity = image.input_capacity.max(invocation.input.len());
                image.return_capacity = image.return_capacity.max(invocation.returns.len());
                image.spent = if image.system {
                    reply.consumed
                } else {
                    image
                        .spent
                        .checked_add(reply.consumed)
                        .context("native segment fuel overflow")?
                };
                let remaining = invocation
                    .fuel
                    .checked_sub(image.spent)
                    .context("native invocation overspent fuel")?;
                let params = if reply.status > 0 {
                    ensure!(
                        reply.status as u32 == next,
                        "noncanonical native continuation ID"
                    );
                    next = next.checked_add(1).context("native ID overflow")?;
                    let params = SyscallInvocationParams::decode(&reply.output)
                        .context("malformed native interruption")?;
                    ensure!(
                        params.encode() == reply.output,
                        "noncanonical interruption encoding"
                    );
                    let request = record
                        .interruption
                        .clone()
                        .context("missing native request witness")?;
                    ensure!(
                        request.input.len() <= fluent_native_abi::REPLY_CAPACITY,
                        "native interruption I/O capacity exceeded"
                    );
                    ensure!(
                        request.code_hash == params.code_hash.0
                            && request.state == params.state
                            && request.fuel_limit == params.fuel_limit
                            && request.input.len()
                                == params
                                    .input
                                    .end
                                    .checked_sub(params.input.start)
                                    .context("invalid native input range")?,
                        "native request witness mismatch"
                    );
                    ensure!(
                        image.system || params.fuel_limit <= remaining,
                        "native request exceeds remaining fuel"
                    );
                    pending.insert(
                        reply.status as u32,
                        Pending {
                            instance,
                            invocation: invocation.clone(),
                            params: params.clone(),
                            request,
                        },
                    );
                    Some(params)
                } else {
                    ensure!(
                        image.system || reply.status == 0,
                        "contract trap profile is not implemented"
                    );
                    None
                };
                let Action::Run {
                    remaining: out,
                    params: target,
                    ..
                } = &mut action
                else {
                    unreachable!()
                };
                *out = remaining;
                *target = params;
            }
            actions.push(action);
        }
        ensure!(pending.is_empty(), "unconsumed native continuations");
        ensure!(used.len() == modules.len(), "unused native preimage");
        Ok(Self { instances, actions })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Record, RecordingExecutor};
    use fluentbase_runtime::{RuntimeContext, RuntimeExecutor};
    use fluentbase_types::{import_linker_v1_preview, BytecodeOrHash, STATE_MAIN};
    use rwasm::{CompilationConfig, RwasmModule};

    fn discovery() -> Result<Discovery> {
        let wasm = wat::parse_str(
            r#"(module
            (import "fluentbase_v1preview" "_exec" (func $exec (param i32 i32 i32 i32 i32) (result i32)))
            (memory 1)
            (func (export "main")
                i32.const 0 i32.const 64 i32.const 1 i32.const 0 i32.const 0 call $exec drop))"#,
        )?;
        let (module, _) = RwasmModule::compile(
            CompilationConfig::default()
                .with_entrypoint_name("main".into())
                .with_import_linker(import_linker_v1_preview()),
            &wasm,
        )?;
        let hash = fluentbase_types::keccak256(module.serialize());
        let mut runtime = RecordingExecutor::new()?;
        let result = runtime.execute(
            BytecodeOrHash::Bytecode {
                bytecode: module,
                hash,
                address: Address::ZERO,
            },
            RuntimeContext::default()
                .with_call_depth(1)
                .with_state(STATE_MAIN)
                .with_fuel_limit(100_000),
        );
        let params =
            SyscallInvocationParams::decode(&result.output).context("missing interruption")?;
        let mut bytes = [0];
        runtime.memory_read(result.exit_code as u32, params.input.start, &mut bytes)?;
        let result = runtime.resume(result.exit_code as u32, vec![], params.fuel16_ptr, 7, 0, 0);
        ensure!(
            result.exit_code == 0 && runtime.inner.take_error().is_none(),
            "native discovery failed"
        );
        Ok(runtime.discovery())
    }
    #[test]
    fn consuming_resume_ledger_rejects_replay_and_unknown_memory_access() -> Result<()> {
        let good = discovery()?;
        assert_eq!(Plan::new(&good)?.instances.len(), 1);
        let mut bad = good.clone();
        bad.records.push(bad.records.last().unwrap().clone());
        assert!(Plan::new(&bad).is_err());
        let mut bad = good.clone();
        bad.records.swap(0, 1);
        assert!(Plan::new(&bad).is_err());
        let mut bad = good.clone();
        bad.records.pop();
        assert!(Plan::new(&bad).is_err());
        let mut bad = good.clone();
        bad.records[2].call = Call::Reset;
        bad.records[2].reply = Reply::default();
        bad.records.push(good.records[2].clone());
        assert!(Plan::new(&bad).is_err());
        Ok(())
    }
    #[test]
    fn native_plan_rejects_unbound_preimages_privileges_fuel_and_responses() -> Result<()> {
        let good = discovery()?;
        for mutation in 0..8 {
            let mut bad = good.clone();
            match mutation {
                0 => bad.modules[0].raw.push(0),
                1 => bad.modules.push(bad.modules[0].clone()),
                2 => {
                    if let Call::Execute { depth, .. } = &mut bad.records[0].call {
                        *depth = 0;
                    }
                }
                3 => {
                    if let Call::Resume { fuel, .. } = &mut bad.records[2].call {
                        *fuel = u64::MAX;
                    }
                }
                4 => {
                    if let Call::Resume { pointer, .. } = &mut bad.records[2].call {
                        *pointer = 4;
                    }
                }
                5 => bad.records[1].reply.consumed = 1,
                6 => bad.records[0].interruption.as_mut().unwrap().code_hash[0] ^= 1,
                7 => bad.records.insert(
                    0,
                    Record {
                        call: Call::Reset,
                        reply: Reply {
                            consumed: 1,
                            ..Default::default()
                        },
                        interruption: None,
                    },
                ),
                _ => unreachable!(),
            }
            assert!(Plan::new(&bad).is_err(), "mutation {mutation} accepted");
        }
        Ok(())
    }
}
