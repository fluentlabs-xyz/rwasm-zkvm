use anyhow::{ensure, Result};
use std::{fs, process::Command};
#[test]
fn cli_prove_and_fresh_verify_require_the_same_resource_policy() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let wasm = directory.path().join("main.wasm");
    let limits = directory.path().join("limits.json");
    let receipt = directory.path().join("receipt.bin");
    fs::write(
        &wasm,
        wat::parse_str(r#"(module (func (export "main") (result i32) i32.const 42))"#)?,
    )?;
    fs::write(
        &limits,
        r#"{"max_wasm_bytes":1048576,"max_memory_pages":4}"#,
    )?;
    for action in ["prove", "verify"] {
        let output = Command::new(env!("CARGO_BIN_EXE_rwasm-openvm"))
            .args([action, "--limits"])
            .arg(&limits)
            .arg(&wasm)
            .args(["main", "1000"])
            .arg(&receipt)
            .env("RAYON_NUM_THREADS", "4")
            .output()?;
        ensure!(
            output.status.success(),
            "{action}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let value: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(value["outcome"]["result"], 42);
        assert_eq!(value["limits"]["max_memory_pages"], 4);
    }
    let output = Command::new(env!("CARGO_BIN_EXE_rwasm-openvm"))
        .args(["verify"])
        .arg(&wasm)
        .args(["main", "1000"])
        .arg(&receipt)
        .env("RAYON_NUM_THREADS", "4")
        .output()?;
    assert_eq!(output.status.code(), Some(1));
    fs::write(&limits, r#"{"max_wasm_bytes":8}"#)?;
    let no_receipt = directory.path().join("rejected.bin");
    let output = Command::new(env!("CARGO_BIN_EXE_rwasm-openvm"))
        .args(["prove", "--limits"])
        .arg(&limits)
        .arg(&wasm)
        .args(["main", "1000"])
        .arg(&no_receipt)
        .env("RAYON_NUM_THREADS", "4")
        .output()?;
    assert_eq!(output.status.code(), Some(1));
    assert!(!no_receipt.exists());
    fs::write(&limits, r#"{"max_wasm_byte":1024}"#)?;
    let output = Command::new(env!("CARGO_BIN_EXE_rwasm-openvm"))
        .args(["prove", "--limits"])
        .arg(&limits)
        .arg(&wasm)
        .args(["main", "1000"])
        .arg(&no_receipt)
        .output()?;
    assert_eq!(output.status.code(), Some(1));
    assert!(!no_receipt.exists());
    Ok(())
}

#[test]
fn no_fuel_flag_proves_and_fresh_verifier_requires_the_same_flag() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let wasm = directory.path().join("main.wasm");
    let receipt = directory.path().join("receipt.bin");
    fs::write(
        &wasm,
        wat::parse_str(
            r#"(module (memory 1) (data (i32.const 8) "*")
      (func (export "main") (result i32) i32.const 8 i32.load8_u))"#,
        )?,
    )?;
    let cli = env!("CARGO_BIN_EXE_rwasm-openvm");
    for action in ["prove", "verify"] {
        let output = Command::new(cli)
            .args([action, "--no-fuel"])
            .arg(&wasm)
            .args(["main", "0"])
            .arg(&receipt)
            .env("RAYON_NUM_THREADS", "4")
            .output()?;
        ensure!(
            output.status.success(),
            "{action}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(report["outcome"]["result"], 42);
        assert_eq!(report["outcome"]["fuel_consumed"], 0);
        assert_eq!(report["compiler_options"]["fuel_metering"], false);
    }
    let output = Command::new(cli)
        .arg("verify")
        .arg(&wasm)
        .args(["main", "100000"])
        .arg(&receipt)
        .env("RAYON_NUM_THREADS", "4")
        .output()?;
    assert!(!output.status.success());
    Ok(())
}
