use std::collections::BTreeMap;

use anyhow::{bail, ensure, Context, Result};
use rwasm_openvm::{CpuProver, ExecutionOutcome, Receipt, RwasmProgram};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use wast::{
    core::{FuncKind, Instruction, ModuleField, ModuleKind, WastArgCore, WastRetCore},
    parser::{self, ParseBuffer},
    QuoteWat, Wast, WastArg, WastDirective, WastExecute, WastRet, Wat,
};

pub const SOURCE: &str = include_str!("../upstream/i32.wast");

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expected {
    Value(u32),
    Trap(String),
}

pub struct Case {
    pub line: usize,
    pub entry: String,
    pub wasm: Vec<u8>,
    pub inputs: Vec<u32>,
    pub expected: Expected,
}

pub struct Suite {
    pub cases: Vec<Case>,
    pub invalid: usize,
    pub malformed: usize,
    pub modules: usize,
}

#[derive(Deserialize)]
pub struct Manifest {
    pub revision: String,
    pub sha256: String,
    pub invocations: usize,
    pub invalid: usize,
    pub malformed: usize,
    pub supported: BTreeMap<String, usize>,
    pub rejected: BTreeMap<String, usize>,
}

pub fn manifest() -> Result<Manifest> {
    Ok(serde_json::from_str(include_str!(
        "../upstream/manifest.json"
    ))?)
}

pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

// The upstream file uses one module with many independent arithmetic exports.
// Isolating a function is sound here only because every field is a function and
// every instruction is stateless and contains no references to another function.
fn assert_stateless(module: &wast::core::Module<'_>) -> Result<()> {
    let ModuleKind::Text(fields) = &module.kind else {
        bail!("expected textual stateless module")
    };
    for field in fields {
        let ModuleField::Func(func) = field else {
            bail!("projection would drop non-function state")
        };
        let FuncKind::Inline { expression, .. } = &func.kind else {
            bail!("imports cannot be projected")
        };
        ensure!(
            !func.exports.names.is_empty(),
            "unexported helper functions cannot be projected"
        );
        for instruction in expression.instrs.iter() {
            ensure!(
                matches!(
                    instruction,
                    Instruction::local_get(_)
                        | Instruction::i32_add
                        | Instruction::i32_sub
                        | Instruction::i32_mul
                        | Instruction::i32_div_s
                        | Instruction::i32_div_u
                        | Instruction::i32_rem_s
                        | Instruction::i32_rem_u
                        | Instruction::i32_and
                        | Instruction::i32_or
                        | Instruction::i32_xor
                        | Instruction::i32_shl
                        | Instruction::i32_shr_s
                        | Instruction::i32_shr_u
                        | Instruction::i32_rotl
                        | Instruction::i32_rotr
                        | Instruction::i32_clz
                        | Instruction::i32_ctz
                        | Instruction::i32_popcnt
                        | Instruction::i32_extend8_s
                        | Instruction::i32_extend16_s
                        | Instruction::i32_eqz
                        | Instruction::i32_eq
                        | Instruction::i32_ne
                        | Instruction::i32_lt_s
                        | Instruction::i32_lt_u
                        | Instruction::i32_gt_s
                        | Instruction::i32_gt_u
                        | Instruction::i32_le_s
                        | Instruction::i32_le_u
                        | Instruction::i32_ge_s
                        | Instruction::i32_ge_u
                ),
                "instruction cannot be safely projected: {instruction:?}"
            );
        }
    }
    Ok(())
}

fn project(source: &str, index: usize, entry: &str) -> Result<Vec<u8>> {
    let buffer = ParseBuffer::new(source)?;
    let mut script = parser::parse::<Wast<'_>>(&buffer)?;
    let WastDirective::Module(QuoteWat::Wat(Wat::Module(module))) = &mut script.directives[index]
    else {
        bail!("invocation has no core module")
    };
    assert_stateless(module)?;
    let ModuleKind::Text(fields) = &mut module.kind else {
        unreachable!()
    };
    fields.retain(
        |field| matches!(field, ModuleField::Func(func) if func.exports.names.contains(&entry)),
    );
    ensure!(
        fields.len() == 1,
        "export {entry} does not identify one independent function"
    );
    Ok(module.encode()?)
}

pub fn upstream() -> Result<Suite> {
    let pin = manifest()?;
    ensure!(
        digest(SOURCE.as_bytes()) == pin.sha256,
        "vendored upstream source changed; review its pin"
    );
    let buffer = ParseBuffer::new(SOURCE)?;
    let script = parser::parse::<Wast<'_>>(&buffer)?;
    let mut suite = Suite {
        cases: Vec::new(),
        invalid: 0,
        malformed: 0,
        modules: 0,
    };
    let mut current = None;
    let mut cache = BTreeMap::new();
    for (index, directive) in script.directives.into_iter().enumerate() {
        let line = directive.span().linecol_in(SOURCE).0 + 1;
        let (exec, expected) = match directive {
            WastDirective::Module(mut module) => {
                let QuoteWat::Wat(Wat::Module(ref core)) = module else {
                    bail!("non-core module at line {line}")
                };
                assert_stateless(core)?;
                wasmparser::Validator::new().validate_all(&module.encode()?)?;
                suite.modules += 1;
                current = Some(index);
                continue;
            }
            WastDirective::AssertReturn { exec, results, .. } => {
                let [WastRet::Core(WastRetCore::I32(value))] = results.as_slice() else {
                    bail!("non-i32 assertion at line {line}")
                };
                (exec, Expected::Value(*value as u32))
            }
            WastDirective::AssertTrap { exec, message, .. } => {
                (exec, Expected::Trap(message.into()))
            }
            WastDirective::AssertInvalid { mut module, .. } => {
                let bytes = module
                    .encode()
                    .with_context(|| format!("invalid module failed encoding at {line}"))?;
                ensure!(
                    wasmparser::Validator::new().validate_all(&bytes).is_err(),
                    "accepted invalid Wasm at line {line}"
                );
                suite.invalid += 1;
                continue;
            }
            WastDirective::AssertMalformed { mut module, .. } => {
                if let Ok(bytes) = module.encode() {
                    ensure!(
                        wasmparser::Parser::new(0)
                            .parse_all(&bytes)
                            .any(|item| item.is_err()),
                        "accepted malformed Wasm at line {line}"
                    );
                }
                suite.malformed += 1;
                continue;
            }
            other => bail!("unhandled upstream directive at line {line}: {other:?}"),
        };
        let WastExecute::Invoke(invoke) = exec else {
            bail!("non-invoke assertion at line {line}")
        };
        ensure!(
            invoke.module.is_none(),
            "named module invocation is unsupported"
        );
        let mut inputs = Vec::new();
        for arg in invoke.args {
            let WastArg::Core(WastArgCore::I32(value)) = arg else {
                bail!("non-i32 input at line {line}")
            };
            inputs.push(value as u32);
        }
        let module = current.context("invocation precedes its module")?;
        let key = (module, invoke.name.to_owned());
        if let std::collections::btree_map::Entry::Vacant(entry) = cache.entry(key.clone()) {
            entry.insert(project(SOURCE, module, invoke.name)?);
        }
        suite.cases.push(Case {
            line,
            entry: invoke.name.into(),
            wasm: cache[&key].clone(),
            inputs,
            expected,
        });
    }
    ensure!(suite.modules == 1, "upstream module count changed");
    ensure!(
        suite.cases.len() == pin.invocations
            && suite.invalid == pin.invalid
            && suite.malformed == pin.malformed,
        "upstream assertion inventory changed"
    );
    Ok(suite)
}

pub fn check_expected(case: &Case, actual: &ExecutionOutcome) -> Result<()> {
    match &case.expected {
        Expected::Value(value) => ensure!(
            actual.trap.is_none() && actual.result == *value,
            "upstream line {} {}: expected {value}, got {actual:?}",
            case.line,
            case.entry
        ),
        Expected::Trap(message) => {
            let code = match message.as_str() {
                "integer divide by zero" => rwasm::TrapCode::IntegerDivisionByZero,
                "integer overflow" => rwasm::TrapCode::IntegerOverflow,
                _ => bail!("unclassified upstream trap: {message}"),
            };
            ensure!(
                actual.trap == Some(code as u8) && actual.result == 0,
                "upstream line {} {}: expected {message}, got {actual:?}",
                case.line,
                case.entry
            );
        }
    }
    Ok(())
}

pub fn check_case(prover: &CpuProver, case: &Case) -> Result<ExecutionOutcome> {
    let program = RwasmProgram::compile(&case.wasm, &case.entry)?;
    let expected = program.execute_reference(&case.inputs, 1000)?;
    check_expected(case, &expected)?;
    ensure!(
        prover.execute_lowered(&program, &case.inputs, 1000)? == expected,
        "lowered mismatch at upstream line {}",
        case.line
    );
    Ok(expected)
}

pub fn prove_case(prover: &mut CpuProver, case: &Case) -> Result<()> {
    let program = RwasmProgram::compile(&case.wasm, &case.entry)?;
    let expected = program.execute_reference(&case.inputs, 1000)?;
    check_expected(case, &expected)?;
    let (receipt, _) = prover.prove(&program, &case.inputs, 1000)?;
    let decoded = Receipt::from_bytes(&receipt.to_bytes()?)?;
    ensure!(
        prover.verify(&program, &case.inputs, 1000, &decoded)? == expected,
        "proof mismatch at upstream line {}",
        case.line
    );
    Ok(())
}

#[derive(Debug, Default, Serialize)]
pub struct Coverage {
    pub upstream_revision: String,
    pub source_sha256: String,
    pub executed: BTreeMap<String, usize>,
    pub rejected: BTreeMap<String, usize>,
    pub invalid: usize,
    pub malformed: usize,
    pub proofs: usize,
}

/// The complete pinned module, without the isolated-function regression adapter.
pub fn original_module() -> Result<Vec<u8>> {
    let buffer = ParseBuffer::new(SOURCE)?;
    let script = parser::parse::<Wast<'_>>(&buffer)?;
    for directive in script.directives {
        if let WastDirective::Module(mut module) = directive {
            return Ok(module.encode()?);
        }
    }
    bail!("missing original upstream module")
}
