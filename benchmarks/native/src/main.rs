use std::{env, fs, time::Instant};

use anyhow::{ensure, Result};
use rwasm_openvm::{CpuProver, RwasmProgram};
use serde_json::json;
use sha2::{Digest, Sha256};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() == 3 && args[0] == "identity" {
        let wasm = wat::parse_file(&args[1])?;
        let program = RwasmProgram::compile(&wasm, &args[2])?;
        println!(
            "{}",
            serde_json::to_string(
                &json!({"code_hash": program.code_hash(), "module_sha256": <[u8; 32]>::from(Sha256::digest(program.canonical_module_bytes()))})
            )?
        );
        return Ok(());
    }
    ensure!(args.len() >= 5, "usage: rwasm-native-bench <wasm/wat> <entry> <fuel> <report.json> <receipt.bin> [u32-inputs...]");
    let start = Instant::now();
    let wasm = wat::parse_file(&args[0])?;
    let program = RwasmProgram::compile(&wasm, &args[1])?;
    let compilation_ms = start.elapsed().as_secs_f64() * 1000.0;
    let fuel: u64 = args[2].parse()?;
    let inputs: Vec<u32> = args[5..]
        .iter()
        .map(|x| x.parse())
        .collect::<std::result::Result<_, _>>()?;
    let expected = program.execute_reference(&inputs, fuel)?;
    let mut prover = CpuProver::new()?;
    let start = Instant::now();
    ensure!(
        prover.execute_lowered(&program, &inputs, fuel)? == expected,
        "lowered execution mismatch"
    );
    let execution_ms = start.elapsed().as_secs_f64() * 1000.0;
    let (receipt, metrics) = prover.prove(&program, &inputs, fuel)?;
    let start = Instant::now();
    let outcome = prover.verify(&program, &inputs, fuel, &receipt)?;
    ensure!(outcome == expected, "proof output mismatch");
    let verification_ms = start.elapsed().as_secs_f64() * 1000.0;
    fs::write(&args[4], receipt.to_bytes()?)?;
    let report = json!({
        "schema": "rwasm-zkvm/backend-benchmark/v1", "backend": "openvm-native",
        "version": "v2.1.0", "proof_type": "app-unaggregated", "device": "cpu",
        "outcome": outcome, "canonical_reference_matches": true,
        "compilation_ms": compilation_ms, "keygen_ms": prover.keygen_ms,
        "execution_ms": execution_ms, "preparation_ms": metrics.preparation_ms,
        "proving_ms": metrics.proving_ms, "verification_ms": verification_ms,
        "receipt_bytes": metrics.receipt_bytes, "padded_trace_cells": metrics.padded_trace_cells,
        "lowering": metrics.lowering,
        "includes": "direct lowered instructions, authenticated invocation memory and result/fuel/status outputs",
    });
    fs::write(&args[3], serde_json::to_vec_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
