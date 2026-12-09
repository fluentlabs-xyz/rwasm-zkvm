use std::{env, fs, io::Cursor, path::Path, time::Instant};

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use sp1_sdk::{Prover, ProverClient, SP1ProofWithPublicValues, SP1PublicValues, SP1Stdin};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(args.len() == 5 || args.len() == 6,
        "usage: sp1-app-bench <prove|verify> <elf> <context.json> <header-bytes> <receipt.bin> [report.json]");
    let prove = args[0] == "prove";
    ensure!(prove || args[0] == "verify", "unknown mode");
    ensure!(!prove || args.len() == 6, "proving requires a report path");
    let elf = fs::read(&args[1])?;
    ensure!(
        elf.starts_with(b"\x7fELF") && elf[4] == 1 && elf[18..20] == [0xf3, 0],
        "SP1 native application must be an ELF32 RISC-V program"
    );
    let context: Value = serde_json::from_slice(&fs::read(&args[2])?)?;
    let input: Vec<u8> = serde_json::from_value(context["input"].clone())?;
    let header: u32 = args[3].parse()?;
    ensure!(
        input.len() <= 4096 && header as usize <= input.len(),
        "invalid application frame"
    );
    ensure!(
        context["state"] == 0
            && context["max_output_bytes"] == 4096
            && context["return_data"] == json!([]),
        "benchmark requires the fixed stateless context"
    );
    let mut expected = SP1PublicValues::new();
    expected.write(&input);
    expected.write(&header);
    expected.write(&0i32);
    expected.write(&Vec::<u8>::new());
    let mut stdin = SP1Stdin::new();
    stdin.write(&input);
    stdin.write(&header);
    // Explicit CPU selection; mock/network prover configuration is never used.
    let started = Instant::now();
    let client = ProverClient::builder().cpu().build();
    let initialization_ms = started.elapsed().as_secs_f64() * 1000.;
    let started = Instant::now();
    let (pk, vk) = client.setup(&elf);
    let keygen_ms = started.elapsed().as_secs_f64() * 1000.;
    let mut report = json!({"schema":"rwasm-zkvm/application-benchmark/v1",
        "backend":"sp1-native-rv32","version":"v5.2.4","guest_isa":"rv32im",
        "proof_type":"core-unaggregated","device":"cpu",
        "initialization_ms":initialization_ms,"keygen_ms":keygen_ms,
        "elf_sha256":format!("{:x}",Sha256::digest(&elf)),
        "outcome":{"exit_code":0,"output":[]}});
    let proof = if prove {
        let started = Instant::now();
        let (values, execution) = client.execute(&elf, &stdin).run()?;
        report["execution_ms"] = json!(started.elapsed().as_secs_f64() * 1000.);
        report["riscv_instructions"] = json!(execution.total_instruction_count());
        ensure!(
            values.as_slice() == expected.as_slice(),
            "native execution output mismatch"
        );
        let started = Instant::now();
        let proof = client.prove(&pk, &stdin).core().run()?;
        report["proving_ms"] = json!(started.elapsed().as_secs_f64() * 1000.);
        proof.save(&args[4])?;
        proof
    } else {
        let bytes = fs::read(&args[4])?;
        let mut cursor = Cursor::new(&bytes);
        let proof: SP1ProofWithPublicValues = bincode::deserialize_from(&mut cursor)?;
        ensure!(
            cursor.position() == bytes.len() as u64,
            "trailing receipt bytes"
        );
        proof
    };
    let started = Instant::now();
    client
        .verify(&proof, &vk)
        .map_err(|err| anyhow::anyhow!("{err}"))?;
    ensure!(
        proof.public_values.as_slice() == expected.as_slice(),
        "proof does not authenticate the expected input, header and application output"
    );
    report["verification_ms"] = json!(started.elapsed().as_secs_f64() * 1000.);
    report["verified"] = json!(true);
    report["application_output_matches"] = json!(true);
    report["receipt_bytes"] = json!(fs::metadata(&args[4])?.len());
    report["public_values_bytes"] = json!(proof.public_values.as_slice().len());
    if prove {
        fs::write(Path::new(&args[5]), serde_json::to_vec_pretty(&report)?)
            .context("write application benchmark report")?;
    }
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
