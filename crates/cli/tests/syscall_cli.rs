use anyhow::Result;
use serde_json::Value;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn run(command: &str, context: &Path, receipt: &Path) -> Result<Output> {
    Ok(Command::new(env!("CARGO_BIN_EXE_rwasm-openvm"))
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .args([command, "fixtures/fluent-keccak.wat", "main", "100000"])
        .arg(context)
        .arg(receipt)
        .output()?)
}

#[test]
fn fluent_cli_proves_verifies_and_rejects_changed_context_and_trailing_receipt() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let context = dir.path().join("context.json");
    let receipt = dir.path().join("receipt.bin");
    fs::write(
        &context,
        include_str!("../../../fixtures/fluent-context.json"),
    )?;
    let output = run("prove-fluent", &context, &receipt)?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(report["outcome"]["exit_code"], 0);
    assert_eq!(report["outcome"]["output"].as_array().unwrap().len(), 32);
    assert!(report["metrics"]["padded_trace_cells"].as_u64().unwrap() > 0);
    let verified = run("verify-fluent", &context, &receipt)?;
    assert!(
        verified.status.success(),
        "{}",
        String::from_utf8_lossy(&verified.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&verified.stdout)?["outcome"],
        report["outcome"]
    );
    let mut changed: Value = serde_json::from_slice(&fs::read(&context)?)?;
    changed["state"] = Value::from(1);
    fs::write(&context, serde_json::to_vec(&changed)?)?;
    assert!(!run("verify-fluent", &context, &receipt)?.status.success());
    fs::write(
        &context,
        include_str!("../../../fixtures/fluent-context.json"),
    )?;
    let mut bytes = fs::read(&receipt)?;
    bytes.push(0);
    fs::write(&receipt, bytes)?;
    assert!(!run("verify-fluent", &context, &receipt)?.status.success());
    Ok(())
}
