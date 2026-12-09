use anyhow::Result;
use rwasm_openvm::{FluentContext, FluentReceipt, RwasmProgram};
use serde_json::Value;
use std::{fs, path::Path, process::Command};

#[test]
fn sdk_wasm_hello_world_proves_and_rejects_changed_input_and_output() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let run = Command::new("python3")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .args([
            "scripts/prove-hello-world.py",
            "--zkvm",
            env!("CARGO_BIN_EXE_rwasm-openvm"),
            "--output-dir",
        ])
        .arg(dir.path())
        .output()?;
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report: Value = serde_json::from_slice(&run.stdout)?;
    assert_eq!(report["output_utf8"], "Hello, World!");
    assert_eq!(report["verified_in_separate_process"], true);
    assert!(report["metrics"]["padded_trace_cells"].as_u64().unwrap() > 0);

    let wasm = fs::read(dir.path().join("hello-world.wasm"))?;
    assert_eq!(&wasm[..4], b"\0asm");
    let mut writes = 0;
    for payload in wasmparser::Parser::new(0).parse_all(&wasm) {
        if let wasmparser::Payload::ImportSection(imports) = payload? {
            for import in imports.into_imports() {
                let import = import?;
                assert_eq!(import.module, "fluentbase_v1preview");
                assert_eq!(import.name, "_write");
                writes += 1;
            }
        }
    }
    assert_eq!(writes, 1);
    let context = dir.path().join("context.json");
    let original = fs::read(&context)?;
    let mut invocation: FluentContext = serde_json::from_slice(&original)?;
    let program = RwasmProgram::compile_fluent(&wasm, "main", invocation.clone())?;
    let canonical = program.execute_fluent_reference(&[], 100_000)?;
    assert_eq!(canonical.output, b"Hello, World!");
    assert_eq!(serde_json::to_value(canonical)?, report["outcome"]);

    let receipt_path = dir.path().join("receipt.bin");
    let verify = |context: &Path, receipt: &Path| -> Result<bool> {
        let result = Command::new(env!("CARGO_BIN_EXE_rwasm-openvm"))
            .arg("verify-fluent")
            .arg(dir.path().join("hello-world.wasm"))
            .args(["main", "100000"])
            .arg(context)
            .arg(receipt)
            .output()?;
        Ok(result.status.success())
    };
    // Even unused invocation input is authenticated by the expected context.
    invocation.input = b"changed".to_vec();
    fs::write(&context, serde_json::to_vec(&invocation)?)?;
    assert!(!verify(&context, &receipt_path)?);
    fs::write(&context, original)?;
    let mut changed = FluentReceipt::from_bytes(&fs::read(&receipt_path)?)?;
    changed.outcome.output[0] ^= 1;
    let changed_path = dir.path().join("changed-receipt.bin");
    fs::write(&changed_path, changed.to_bytes()?)?;
    assert!(!verify(&context, &changed_path)?);
    Ok(())
}
