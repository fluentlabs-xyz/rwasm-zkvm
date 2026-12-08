use std::{env, fs, time::Instant};

use anyhow::{ensure, Context, Result};
use rwasm_openvm::{ExecutionOutcome, RwasmProgram};
use serde_json::json;
use sp1_sdk::{Elf, ProveRequest, Prover, ProverClient, ProvingKey, SP1Stdin};

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(args.len() >= 6, "usage: rwasm-sp1-bench <guest-elf> <wasm/wat> <entry> <fuel> <report.json> <receipt.bin> [u32-inputs...]");
    let elf = Elf::from(fs::read(&args[0])?);
    let wasm = wat::parse_file(&args[1])?;
    let program = RwasmProgram::compile(&wasm, &args[2])?;
    let fuel: u64 = args[3].parse()?;
    let inputs: Vec<u32> = args[6..]
        .iter()
        .map(|x| x.parse())
        .collect::<std::result::Result<_, _>>()?;
    let expected = program.execute_reference(&inputs, fuel)?;
    let mut stdin = SP1Stdin::new();
    stdin.write(&program.canonical_module_bytes());
    stdin.write(&args[2]);
    stdin.write(&inputs);
    stdin.write(&fuel);

    // Explicit local CPU client. Never use from_env(), mock mode, or the paid prover network.
    let start = Instant::now();
    let client = ProverClient::builder().cpu().build().await;
    let initialization_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let pk = client
        .setup(elf.clone())
        .await
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let keygen_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    // v6.0.2's execute path requires its default gas pass to extract final public values.
    // This standalone execution measurement is outside the proving timer.
    let (_, execution) = client
        .execute(elf, stdin.clone())
        .await
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let execution_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let proof = client
        .prove(&pk, stdin)
        .core()
        .await
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let proving_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    client.verify(&proof, pk.verifying_key(), None)?;
    let mut journal = proof.public_values.clone();
    ensure!(
        journal.read::<[u8; 32]>() == program.code_hash(),
        "canonical code identity mismatch"
    );
    ensure!(
        journal.read::<Vec<u32>>() == inputs,
        "invocation inputs mismatch"
    );
    ensure!(journal.read::<u64>() == fuel, "fuel limit mismatch");
    let outcome = ExecutionOutcome {
        result: journal.read(),
        trap: journal.read(),
        fuel_consumed: journal.read(),
        fuel_remaining: journal.read(),
        // The interpreter guest proves the invocation of an instantiated module.
        during_initialization: false,
    };
    ensure!(
        outcome == expected,
        "SP1 output differs from canonical rWasm"
    );
    let verification_ms = start.elapsed().as_secs_f64() * 1000.0;
    proof.save(&args[5])?;
    let receipt_bytes = fs::metadata(&args[5])?.len();
    let report = json!({
        "schema": "rwasm-zkvm/backend-benchmark/v1", "backend": "sp1-interpreter",
        "version": "v6.0.2", "proof_type": "core-unaggregated", "device": "cpu",
        "outcome": outcome, "canonical_reference_matches": true,
        "initialization_ms": initialization_ms, "keygen_ms": keygen_ms,
        "execution_ms": execution_ms, "riscv_instructions": execution.total_instruction_count(),
        "proving_ms": proving_ms, "verification_ms": verification_ms,
        "receipt_bytes": receipt_bytes,
        "includes": "canonical rWasm decode, code hashing, interpreter execution, fuel/status and public-output commitments",
    });
    fs::write(&args[4], serde_json::to_vec_pretty(&report)?).context("write benchmark report")?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
