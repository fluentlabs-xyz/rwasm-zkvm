//! Differential fuzzing: random validated Wasm modules run on the canonical interpreter and as
//! lowered OpenVM instructions. Result, trap, fuel and the complete guest memory must agree.
//!
//! `make test` runs a fixed, short, deterministic sample. `make fuzz` runs a long one and also
//! proves a sample of cases. `RWASM_FUZZ_SEED`, `RWASM_FUZZ_MODULES` and `RWASM_FUZZ_PROVE_EVERY`
//! override the defaults; a failing case is written to `artifacts/fuzz/`.
use std::{collections::BTreeMap, fs, path::PathBuf};

use anyhow::Result;
use arbitrary::Unstructured;
use rwasm_openvm::{CpuProver, ResourceLimits, RwasmProgram};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

const EDGE_INPUTS: [u32; 12] = [
    0,
    1,
    2,
    31,
    32,
    0xff,
    0xffff,
    65536,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_fffe,
    0xffff_ffff,
];
const FUEL_LIMITS: [u64; 8] = [0, 1, 7, 100, 5_000, 60_000, 200_000, 200_000];
const ENTRYPOINTS: [(&str, usize); 4] = [("main", 2), ("one", 1), ("zero", 0), ("three", 3)];

fn config(rng: &mut Rng) -> wasm_smith::Config {
    let mut c = wasm_smith::Config::default();
    // Fixed exports give every module entrypoints with the public i32 ABI.
    c.exports = Some(
        wat::parse_str(
            r#"(module
            (func (export "main") (param i32 i32) (result i32) unreachable)
            (func (export "one") (param i32) (result i32) unreachable)
            (func (export "zero") (result i32) unreachable)
            (func (export "three") (param i32 i32 i32) (result i32) unreachable))"#,
        )
        .unwrap(),
    );
    c.allow_start_export = false;
    c.max_imports = 0;
    c.min_funcs = 4;
    c.max_funcs = 12;
    c.max_instructions = 60 + rng.below(400) as usize;
    c.max_memories = 1;
    c.min_memories = rng.below(2) as u32;
    c.max_memory32_bytes = 4 * 65536;
    c.memory64_enabled = false;
    c.max_tables = 2;
    c.max_table_elements = 64;
    c.max_data_segments = 6;
    c.max_element_segments = 6;
    c.max_elements = 16;
    c.max_globals = 8;
    c.simd_enabled = false;
    c.relaxed_simd_enabled = false;
    c.threads_enabled = false;
    c.exceptions_enabled = false;
    c.gc_enabled = false;
    c.custom_page_sizes_enabled = false;
    c.extended_const_enabled = false;
    // The default canonical build lowers floating point to `IllegalOpcode` traps.
    c.allow_floats = rng.below(8) == 0;
    c.saturating_float_to_int_enabled = c.allow_floats;
    c.reference_types_enabled = rng.below(2) == 0;
    c.wide_arithmetic_enabled = rng.below(4) == 0;
    c.multi_value_enabled = true;
    c.bulk_memory_enabled = true;
    c.sign_extension_ops_enabled = true;
    c.disallow_traps = rng.below(2) == 0;
    // The pinned canonical compiler reserves one value-stack slot too few for
    // `return_call_indirect`, so its interpreter reports `StackOverflow` on recursions that
    // Wasmtime and this backend complete (see docs/soundness.md). Enable tail calls here once
    // the rWasm pin includes the fix.
    c.tail_call_enabled = std::env::var_os("RWASM_FUZZ_TAIL_CALLS").is_some();
    c
}

#[derive(Default)]
struct Report {
    cases: usize,
    proofs: usize,
    classes: BTreeMap<String, usize>,
    failures: Vec<String>,
}

fn env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn run(seed: u64, modules: usize, prove_every: usize) -> Result<Report> {
    let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut prover = CpuProver::new()?;
    let mut report = Report::default();
    let output = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts/fuzz");
    for index in 0..modules {
        let length = 2048 + rng.below(6000) as usize;
        let raw: Vec<u8> = (0..length).map(|_| rng.next() as u8).collect();
        let config = config(&mut rng);
        let Ok(module) = wasm_smith::Module::new(config, &mut Unstructured::new(&raw)) else {
            *report.classes.entry("generator-error".into()).or_default() += 1;
            continue;
        };
        let wasm = module.to_bytes();
        for (entrypoint, arity) in ENTRYPOINTS {
            // The execution budget is a service bound, not canonical behaviour, and fuel does
            // not bound it: the i64 division snippets run thousands of instructions per unit
            // of fuel. Select the largest budget so that every case within the fuel limits
            // below completes and any failure of the lowered program is a real divergence.
            let limits = ResourceLimits {
                max_execution_steps: i32::MAX as u32,
                ..Default::default()
            };
            let program = match RwasmProgram::compile_with_limits(&wasm, entrypoint, limits) {
                Ok(program) => program,
                Err(error) => {
                    let class: String = error.root_cause().to_string().chars().take(48).collect();
                    *report
                        .classes
                        .entry(format!("rejected: {class}"))
                        .or_default() += 1;
                    break;
                }
            };
            for _ in 0..3 {
                let inputs: Vec<u32> = (0..arity)
                    .map(|_| {
                        if rng.below(2) == 0 {
                            EDGE_INPUTS[rng.below(EDGE_INPUTS.len() as u64) as usize]
                        } else {
                            rng.next() as u32
                        }
                    })
                    .collect();
                let fuel = FUEL_LIMITS[rng.below(FUEL_LIMITS.len() as u64) as usize];
                report.cases += 1;
                let reference = program.execute_reference_with_memory(&inputs, fuel);
                let lowered = prover.execute_lowered_with_memory(&program, &inputs, fuel);
                let mut failure = None;
                match (&reference, &lowered) {
                    (Ok((expected, expected_memory)), Ok((actual, actual_memory))) => {
                        if expected != actual {
                            failure = Some(format!(
                                "outcome mismatch\n reference={expected:?}\n lowered  ={actual:?}"
                            ));
                        } else if expected_memory != actual_memory {
                            failure = Some(format!("memory mismatch, outcome={expected:?}"));
                        } else {
                            *report
                                .classes
                                .entry(format!("match trap={:?}", expected.trap))
                                .or_default() += 1;
                            if prove_every != 0 && report.cases % prove_every == 0 {
                                let (receipt, _) = prover.prove(&program, &inputs, fuel)?;
                                let proved = prover.verify(&program, &inputs, fuel, &receipt)?;
                                if &proved != expected {
                                    failure = Some(format!(
                                        "proved outcome mismatch\n reference={expected:?}\n proved   ={proved:?}"
                                    ));
                                }
                                report.proofs += 1;
                            }
                        }
                    }
                    (Err(expected), Err(actual)) => {
                        let _ = (expected, actual);
                        *report.classes.entry("both rejected".into()).or_default() += 1;
                    }
                    (Ok((expected, _)), Err(error)) => {
                        failure = Some(format!(
                            "lowered execution failed: {error:#}\n reference={expected:?}"
                        ));
                    }
                    (Err(error), Ok((actual, _))) => {
                        failure = Some(format!(
                            "reference failed: {error:#}\n lowered  ={actual:?}"
                        ));
                    }
                }
                if let Some(failure) = failure {
                    let name = format!("seed{seed}-module{index}-{entrypoint}");
                    if report.failures.len() < 20 {
                        fs::create_dir_all(&output)?;
                        fs::write(output.join(format!("{name}.wasm")), &wasm)?;
                    }
                    report
                        .failures
                        .push(format!("{name} inputs={inputs:?} fuel={fuel}\n {failure}"));
                }
            }
        }
    }
    Ok(report)
}

fn check(seed: u64, modules: usize, prove_every: usize) -> Result<()> {
    let report = run(seed, modules, prove_every)?;
    println!(
        "seed={seed} modules={modules} cases={} proofs={} failures={}",
        report.cases,
        report.proofs,
        report.failures.len()
    );
    for (class, count) in &report.classes {
        println!("{count:>9}  {class}");
    }
    assert!(
        report.failures.is_empty(),
        "{} of {} cases diverge from the canonical interpreter; first cases:\n{}",
        report.failures.len(),
        report.cases,
        report.failures[..report.failures.len().min(5)].join("\n")
    );
    // A sample that only produced rejections would prove nothing.
    assert!(report.cases > modules, "too few executable cases");
    Ok(())
}

#[test]
fn random_modules_match_the_canonical_interpreter() -> Result<()> {
    check(
        env("RWASM_FUZZ_SEED", 1),
        env("RWASM_FUZZ_MODULES", 600) as usize,
        env("RWASM_FUZZ_PROVE_EVERY", 0) as usize,
    )
}

#[test]
#[ignore = "long differential run with sampled real proofs; run make fuzz"]
fn long_random_modules_match_and_sampled_cases_have_real_proofs() -> Result<()> {
    let modules = env("RWASM_FUZZ_MODULES", 20_000) as usize;
    let prove_every = env("RWASM_FUZZ_PROVE_EVERY", 4_000) as usize;
    check(env("RWASM_FUZZ_SEED", 2), modules, prove_every)
}
