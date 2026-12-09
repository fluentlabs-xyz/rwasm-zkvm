use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use anyhow::{bail, ensure, Context, Result};
use rwasm_openvm::{ExecutionOutcome, Receipt, RwasmProgram};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct Scenario {
    id: String,
    fixture: String,
    inputs: Vec<u32>,
    fuel: u64,
    result: u32,
    trap: Option<String>,
    consumed: Option<u64>,
}

#[derive(Deserialize)]
struct Rejection {
    id: String,
    wat: String,
}

#[derive(Deserialize)]
struct Suite {
    cases: Vec<Scenario>,
    rejections: Vec<Rejection>,
}

fn cli(
    command: &str,
    wasm: &Path,
    fuel: &str,
    receipt: &Path,
    inputs: &[String],
) -> Result<Output> {
    Ok(Command::new(env!("CARGO_BIN_EXE_rwasm-openvm"))
        .args([command])
        .arg(wasm)
        .arg("main")
        .arg(fuel)
        .arg(receipt)
        .args(inputs)
        .env("RAYON_NUM_THREADS", "8")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .output()?)
}

fn success(output: Output) -> Result<serde_json::Value> {
    ensure!(
        output.status.success(),
        "CLI failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).context("CLI did not return JSON")
}

fn rejected(output: Output) -> Result<String> {
    ensure!(
        output.status.code() == Some(1),
        "expected normal CLI error, got {:?}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let error = String::from_utf8(output.stderr)?;
    ensure!(
        error.starts_with("Error:"),
        "unexpected error format: {error}"
    );
    Ok(error)
}

fn trap(name: Option<&str>) -> Result<Option<u8>> {
    use rwasm::TrapCode;
    Ok(match name {
        None => None,
        Some("out_of_fuel") => Some(TrapCode::OutOfFuel as u8),
        Some("memory_out_of_bounds") => Some(TrapCode::MemoryOutOfBounds as u8),
        Some("unreachable") => Some(TrapCode::UnreachableCodeReached as u8),
        Some("indirect_call_to_null") => Some(TrapCode::IndirectCallToNull as u8),
        Some("integer_division_by_zero") => Some(TrapCode::IntegerDivisionByZero as u8),
        Some("integer_overflow") => Some(TrapCode::IntegerOverflow as u8),
        Some(other) => bail!("unknown golden trap {other}"),
    })
}

#[test]
fn binary_wasm_prove_and_fresh_process_verify_match_golden_scenarios() -> Result<()> {
    let suite: Suite = serde_json::from_str(include_str!("../../../e2e/cases.json"))?;
    assert_eq!(suite.cases.len(), 20);
    let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let artifacts = root.join("artifacts/e2e");
    fs::create_dir_all(&artifacts)?;
    let temp = tempfile::Builder::new()
        .prefix("cli-run-")
        .tempdir_in(&artifacts)?;
    let directory = temp.path();
    let mut rows = Vec::new();
    for case in &suite.cases {
        let wasm = wat::parse_file(root.join(&case.fixture))?;
        assert!(wasm.starts_with(b"\0asm"));
        let wasm_path = directory.join(format!("{}.wasm", case.id));
        let receipt_path = directory.join(format!("{}.bin", case.id));
        fs::write(&wasm_path, &wasm)?;
        let program = RwasmProgram::compile(&wasm, "main")?;
        let reference = program.execute_reference(&case.inputs, case.fuel)?;
        assert_eq!(reference.result, case.result, "{} golden value", case.id);
        assert_eq!(
            reference.trap,
            trap(case.trap.as_deref())?,
            "{} golden trap",
            case.id
        );
        if let Some(consumed) = case.consumed {
            assert_eq!(reference.fuel_consumed, consumed, "{} golden fuel", case.id);
        }
        let inputs: Vec<_> = case.inputs.iter().map(u32::to_string).collect();
        let proved = success(cli(
            "prove",
            &wasm_path,
            &case.fuel.to_string(),
            &receipt_path,
            &inputs,
        )?)?;
        assert_eq!(
            serde_json::from_value::<ExecutionOutcome>(proved["outcome"].clone())?,
            reference
        );
        ensure!(receipt_path.is_file(), "prove did not write its receipt");
        let verified = success(cli(
            "verify",
            &wasm_path,
            &case.fuel.to_string(),
            &receipt_path,
            &inputs,
        )?)?;
        assert_eq!(verified["verified"], true);
        assert_eq!(
            serde_json::from_value::<ExecutionOutcome>(verified["outcome"].clone())?,
            reference
        );
        let receipt = fs::read(&receipt_path)?;
        rows.push(json!({"id":case.id,"fixture":case.fixture,"wasm_sha256":format!("{:x}",Sha256::digest(&wasm)),
            "receipt_sha256":format!("{:x}",Sha256::digest(&receipt)),"outcome":reference,
            "fresh_process_verified":true,"proving_ms":proved["metrics"]["proving_ms"],
            "verification_ms":verified["verification_ms"]}));
    }
    // Verify binding and decoding through the actual CLI, not just the Rust API.
    let wasm = directory.join("add-exact-fuel.wasm");
    let receipt = directory.join("add-exact-fuel.bin");
    rejected(cli(
        "verify",
        &wasm,
        "4",
        &receipt,
        &["25".into(), "17".into()],
    )?)?; // same sum
    rejected(cli(
        "verify",
        &wasm,
        "5",
        &receipt,
        &["17".into(), "25".into()],
    )?)?;
    let mut altered_code = fs::read(&wasm)?;
    altered_code.extend_from_slice(&[0, 2, 1, b'x']);
    let other = directory.join("same-result-other-code.wasm");
    fs::write(&other, altered_code)?;
    rejected(cli(
        "verify",
        &other,
        "4",
        &receipt,
        &["17".into(), "25".into()],
    )?)?;
    let bytes = fs::read(&receipt)?;
    let mut forged = Receipt::from_bytes(&bytes)?;
    forged.outcome.result ^= 1;
    for (label, data) in [
        ("wrong-claim", forged.to_bytes()?),
        ("truncated", bytes[..bytes.len() / 2].to_vec()),
        ("trailing", {
            let mut value = bytes.clone();
            value.push(0);
            value
        }),
    ] {
        let bad = directory.join(format!("{label}.bin"));
        fs::write(&bad, data)?;
        rejected(cli(
            "verify",
            &wasm,
            "4",
            &bad,
            &["17".into(), "25".into()],
        )?)?;
    }
    let mut refusals = Vec::new();
    for case in &suite.rejections {
        let wasm = wat::parse_str(&case.wat)?;
        wasmparser::Validator::new().validate_all(&wasm)?;
        let path = directory.join(format!("rejected-{}.wasm", case.id));
        fs::write(&path, wasm)?;
        let proof = path.with_extension("bin");
        let error = rejected(cli("prove", &path, "1000", &proof, &[])?)?;
        ensure!(
            !proof.exists(),
            "unsupported case {} produced a receipt",
            case.id
        );
        refusals.push(json!({"id":case.id,"rejected":true,"error":error}));
    }
    let malformed = directory.join("malformed.wasm");
    fs::write(&malformed, b"\0asm\x01")?;
    let no_receipt = directory.join("malformed.bin");
    rejected(cli("prove", &malformed, "1000", &no_receipt, &[])?)?;
    ensure!(!no_receipt.exists(), "malformed input produced a receipt");
    let relative: PathBuf = directory.strip_prefix(root)?.into();
    fs::write(
        artifacts.join("cli-summary.json"),
        serde_json::to_vec_pretty(&json!({
            "schema":"rwasm-zkvm/wasm-cli-e2e/v1","artifact_directory":relative,
            "cases":rows,"refusals":refusals,"malformed_wasm_rejected":true,
            "adversarial_verifier_cases":6,"scope":"fresh binary Wasm invocations; actual prover and verifier processes",
        }))?,
    )?;
    // Preserve receipts and binary Wasm for diagnosis/reproduction under ignored artifacts/.
    let _ = temp.keep();
    Ok(())
}
