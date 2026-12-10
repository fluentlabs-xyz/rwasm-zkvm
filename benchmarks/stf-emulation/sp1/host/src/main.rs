use anyhow::{ensure, Result};
use serde_json::json;
use sp1_sdk::{Prover, ProverClient, SP1ProofWithPublicValues, SP1Stdin};
use std::{env, fs, io::Cursor, path::PathBuf, time::Instant};
use stf_emulation::{Input, Output};
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 3,
        "usage: stf-sp1-emulation-host <execute|prove|verify|core|verify-core> <ELF> <output-dir>"
    );
    let dir = PathBuf::from(&args[2]);
    let elf = fs::read(&args[1])?;
    ensure!(
        elf.starts_with(b"\x7fELF") && elf[4] == 1 && elf[18..20] == [0xf3, 0],
        "SP1 guest must be RV32 ELF"
    );
    let input: Input = serde_json::from_slice(&fs::read(dir.join("input.json"))?)?;
    let expected: Output = serde_json::from_slice(&fs::read(dir.join("expected.json"))?)?;
    ensure!(
        expected.request == input.request
            && expected.context == input.context
            && expected.initial_state == input.initial.root()
            && expected.policy == input.policy
            && expected.transaction == input.transaction,
        "input/expected statement mismatch"
    );
    let mut stdin = SP1Stdin::new();
    stdin.write(&input);
    let start = Instant::now();
    let client = ProverClient::builder().cpu().build();
    let initialization_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let (pk, vk) = client.setup(&elf);
    let keygen_ms = start.elapsed().as_secs_f64() * 1000.;
    let core = args[0].contains("core");
    let filename = if core { "sp1-core.proof" } else { "sp1.proof" };
    let mut report = json!({"backend":"sp1-rv32-emulated-stf","version":"v5.2.4","guest_isa":"rv32im","proof_type":if core {"core"}else{"compressed-recursive"},"initialization_ms":initialization_ms,"keygen_ms":keygen_ms,"setup_ms":initialization_ms+keygen_ms,"digest":expected.digest()});
    if args[0] == "execute" {
        let start = Instant::now();
        let (values, execution) = client.execute(&elf, &stdin).run()?;
        ensure!(
            values.as_slice() == expected.digest(),
            "SP1 execution differs from canonical host interpreter"
        );
        report["execution_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
        report["riscv_instructions"] = json!(execution.total_instruction_count());
        fs::write(
            dir.join("sp1-execution.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        println!("{}", report);
        return Ok(());
    }
    let prove = matches!(args[0].as_str(), "prove" | "core");
    ensure!(
        prove || matches!(args[0].as_str(), "verify" | "verify-core"),
        "unknown mode"
    );
    let start = Instant::now();
    let proof = if prove {
        let builder = client.prove(&pk, &stdin);
        if core {
            builder.core().run()?
        } else {
            builder.compressed().run()?
        }
    } else {
        let bytes = fs::read(dir.join(filename))?;
        let mut cursor = Cursor::new(&bytes);
        let proof: SP1ProofWithPublicValues = bincode::deserialize_from(&mut cursor)?;
        ensure!(
            cursor.position() == bytes.len() as u64,
            "trailing receipt bytes"
        );
        proof
    };
    let proving_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    client
        .verify(&proof, &vk)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(
        proof.public_values.as_slice() == expected.digest(),
        "SP1 proof does not bind expected trace/state/fuel"
    );
    report["verification_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
    if prove {
        report["proving_ms"] = json!(proving_ms);
        report["operation_ms"] = json!(proving_ms + report["verification_ms"].as_f64().unwrap());
        proof.save(dir.join(filename))?;
    }
    report["receipt_bytes"] = json!(fs::metadata(dir.join(filename))?.len());
    report["verified"] = json!(true);
    fs::write(
        dir.join(format!("sp1-{}.json", args[0])),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", report);
    Ok(())
}
