//! Pure i32 Fibonacci with canonical differential checks and real OpenVM proofs.
use std::{env, fs, path::Path, time::Instant};

use anyhow::{ensure, Result};
use rwasm_openvm::{CompilerOptions, CpuProver, Receipt, ResourceLimits, RwasmProgram};
use serde_json::json;
use wasmparser::{Operator, Parser, Payload};

const WAT: &str = include_str!("../../../fib32/fib.wat");
const FUEL: u64 = 1_000_000_000;

// Independent O(log n) reference; the guests use the iterative recurrence.
fn expected(n: u32) -> u32 {
    let (mut a, mut b) = (0u32, 1u32);
    for bit in (0..32).rev() {
        let c = a.wrapping_mul(b.wrapping_mul(2).wrapping_sub(a));
        let d = a.wrapping_mul(a).wrapping_add(b.wrapping_mul(b));
        (a, b) = if n & (1 << bit) == 0 {
            (c, d)
        } else {
            (d, c.wrapping_add(d))
        };
    }
    a
}

fn fixture() -> Result<Vec<u8>> {
    let wasm = wat::parse_str(WAT)?;
    // A whitelist makes accidental i64/floating-point work in this fixture fail explicitly.
    for payload in Parser::new(0).parse_all(&wasm) {
        if let Payload::CodeSectionEntry(body) = payload? {
            let mut ops = body.get_operators_reader()?;
            while !ops.eof() {
                ensure!(
                    matches!(
                        ops.read()?,
                        Operator::LocalGet { .. }
                            | Operator::LocalSet { .. }
                            | Operator::I32Const { .. }
                            | Operator::I32Add
                            | Operator::I32Sub
                            | Operator::I32Eqz
                            | Operator::I32Ne
                            | Operator::I32Load { .. }
                            | Operator::Block { .. }
                            | Operator::Loop { .. }
                            | Operator::If { .. }
                            | Operator::Br { .. }
                            | Operator::BrIf { .. }
                            | Operator::Call { .. }
                            | Operator::Unreachable
                            | Operator::End
                    ),
                    "fib fixture must use only the approved i32 operations"
                );
            }
        }
    }
    Ok(wasm)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() == 2 && args[0] == "prepare" {
        let wasm = fixture()?;
        fs::write(&args[1], &wasm)?;
        println!(
            "{}",
            json!({"word_bits":32,"arithmetic":"wrapping","wasm_bytes":wasm.len()})
        );
        return Ok(());
    }
    ensure!((args.len() == 6 && args[0] == "prove") || (args.len() == 5 && args[0] == "verify")
        || (args.len() == 4 && args[0] == "count"),
        "usage: rwasm-fib-bench prepare OUTPUT | prove|verify|count WASM N OPTIONS [RECEIPT [REPORT]]");
    let n: u32 = args[2].parse()?;
    ensure!(
        n <= 1_000_000,
        "benchmark input exceeds 1,000,000 iterations"
    );
    let options: CompilerOptions = serde_json::from_slice(&fs::read(&args[3])?)?;
    let started = Instant::now();
    let program = RwasmProgram::compile_with_options(
        &fs::read(&args[1])?,
        "main",
        ResourceLimits::default(),
        options,
    )?;
    let compilation_ms = started.elapsed().as_secs_f64() * 1000.;
    let mut prover = CpuProver::new()?;
    let result = expected(n);
    if args[0] == "verify" {
        let receipt = Receipt::from_bytes(&fs::read(&args[4])?)?;
        let outcome = prover.verify(&program, &[n], FUEL, &receipt)?;
        ensure!(
            outcome.trap.is_none() && outcome.result == result,
            "unexpected Fibonacci result"
        );
        return Ok(());
    }
    let started = Instant::now();
    let reference = program.execute_reference_with_memory(&[n], FUEL)?;
    ensure!(
        reference.0.trap.is_none() && reference.0.result == result,
        "canonical Fibonacci mismatch"
    );
    ensure!(
        prover.execute_lowered_with_memory(&program, &[n], FUEL)? == reference,
        "canonical/native outcome or memory mismatch"
    );
    let execution_ms = started.elapsed().as_secs_f64() * 1000.;
    let counts = prover.execution_counts(&program, &[n], FUEL)?;
    if args[0] == "count" {
        println!(
            "{}",
            json!({"n":n,"result":result,"counts":counts,"lowering":CpuProver::lowering_stats(&program,&[n],FUEL)?})
        );
        return Ok(());
    }
    let (receipt, metrics) = prover.prove(&program, &[n], FUEL)?;
    fs::write(&args[4], receipt.to_bytes()?)?;
    let decoded = Receipt::from_bytes(&fs::read(&args[4])?)?;
    let started = Instant::now();
    ensure!(
        prover.verify(&program, &[n], FUEL, &decoded)? == reference.0,
        "proof/reference mismatch"
    );
    let verification_ms = started.elapsed().as_secs_f64() * 1000.;
    let report = json!({"schema":"rwasm-zkvm/fib32-benchmark/v1","backend":"openvm-rwasm","word_bits":32,
        "n":n,"result":result,"compiler_options":options,"outcome":receipt.outcome,"verified":true,
        "canonical_reference_matches":true,"full_memory_matched":true,"compilation_ms":compilation_ms,
        "keygen_ms":prover.keygen_ms,"execution_ms":execution_ms,"dynamic_instructions":counts.native_instructions,
        "canonical_instructions":counts.canonical_instructions,"preparation_ms":metrics.preparation_ms,
        "proving_ms":metrics.proving_ms,"verification_ms":verification_ms,"receipt_bytes":metrics.receipt_bytes,
        "metrics":metrics,"proof_type":"app-unaggregated","device":"cpu","version":"v2.1.0"});
    fs::write(Path::new(&args[5]), serde_json::to_vec_pretty(&report)?)?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_reference_matches_vectors_and_wrapping_recurrence() {
        for (n, result) in [
            (0, 0),
            (1, 1),
            (2, 1),
            (10, 55),
            (47, 2_971_215_073),
            (48, 512_559_680),
        ] {
            assert_eq!(expected(n), result);
        }
        let (mut a, mut b) = (0u32, 1u32);
        for n in 0..1000 {
            assert_eq!(expected(n), a);
            (a, b) = (b, a.wrapping_add(b));
        }
    }

    #[test]
    fn i32_fixture_matches_canonical_and_lowered_execution_across_policies() -> Result<()> {
        let wasm = fixture()?;
        let vm = CpuProver::new()?;
        for fuel_metering in [false, true] {
            for register_ir in [false, true] {
                let program = RwasmProgram::compile_with_options(
                    &wasm,
                    "main",
                    ResourceLimits::default(),
                    CompilerOptions {
                        fuel_metering,
                        register_ir,
                        ..Default::default()
                    },
                )?;
                for n in [0, 1, 2, 47, 48, 100] {
                    let reference = program.execute_reference_with_memory(&[n], FUEL)?;
                    assert_eq!(reference.0.result, expected(n));
                    assert!(reference.0.trap.is_none());
                    assert_eq!(
                        vm.execute_lowered_with_memory(&program, &[n], FUEL)?,
                        reference
                    );
                }
            }
        }
        Ok(())
    }
}
