#[path = "../../../e2e/support/mod.rs"]
mod support;

use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{ensure, Result};
use rwasm_openvm::{CpuProver, RwasmProgram};
use support::{check_case, manifest, prove_case, upstream, Coverage};

#[test]
fn official_i32_assertions_match_canonical_and_openvm_execution() -> Result<()> {
    let pin = manifest()?;
    let suite = upstream()?;
    let prover = CpuProver::new()?;
    let mut coverage = Coverage {
        upstream_revision: pin.revision,
        source_sha256: pin.sha256,
        invalid: suite.invalid,
        malformed: suite.malformed,
        ..Default::default()
    };
    for case in &suite.cases {
        if pin.rejected.contains_key(&case.entry) {
            let error = RwasmProgram::compile(&case.wasm, &case.entry)
                .err()
                .ok_or_else(|| {
                    anyhow::anyhow!("unsupported operation {} unexpectedly accepted", case.entry)
                })?;
            ensure!(
                error.to_string().contains("unsupported rWasm opcode"),
                "unexpected rejection at line {}: {error:#}",
                case.line
            );
            *coverage.rejected.entry(case.entry.clone()).or_default() += 1;
        } else {
            ensure!(
                pin.supported.contains_key(&case.entry),
                "unclassified export {}",
                case.entry
            );
            let result = check_case(&prover, case)?;
            let program = RwasmProgram::compile(&case.wasm, &case.entry)?;
            for fuel in [
                0,
                result.fuel_consumed.saturating_sub(1),
                result.fuel_consumed,
            ] {
                assert_eq!(
                    prover.execute_lowered(&program, &case.inputs, fuel)?,
                    program.execute_reference(&case.inputs, fuel)?,
                    "fuel boundary at line {}",
                    case.line
                );
            }
            *coverage.executed.entry(case.entry.clone()).or_default() += 1;
        }
    }
    assert_eq!(coverage.executed, pin.supported);
    assert_eq!(coverage.rejected, pin.rejected);
    let output = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).join("artifacts/e2e");
    fs::create_dir_all(&output)?;
    fs::write(
        output.join("upstream-coverage.json"),
        serde_json::to_vec_pretty(&coverage)?,
    )?;
    println!(
        "Upstream coverage: {} executed, {} explicitly rejected, {} invalid and {} malformed",
        coverage.executed.values().sum::<usize>(),
        coverage.rejected.values().sum::<usize>(),
        coverage.invalid,
        coverage.malformed
    );
    Ok(())
}

#[test]
fn official_i32_exports_have_real_serialized_proof_roundtrips() -> Result<()> {
    let pin = manifest()?;
    let suite = upstream()?;
    // The last upstream assertion per supported opcode is deterministic and includes
    // many boundary words. Full vectors execute above; all-vector proofs are opt-in.
    let mut samples = BTreeMap::new();
    for case in &suite.cases {
        if pin.supported.contains_key(&case.entry) {
            samples.insert(case.entry.clone(), case);
        }
    }
    assert_eq!(samples.len(), pin.supported.len());
    let mut prover = CpuProver::new()?;
    for (name, case) in &samples {
        prove_case(&mut prover, case)?;
        println!("Verified upstream {name}, line {}", case.line);
    }
    let output = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).join("artifacts/e2e");
    fs::create_dir_all(&output)?;
    let rows: Vec<_> = samples
        .iter()
        .map(|(entry, case)| {
            serde_json::json!({
                "entry": entry, "line": case.line, "inputs": case.inputs, "proof_verified": true,
            })
        })
        .collect();
    fs::write(
        output.join("upstream-proof-sample.json"),
        serde_json::to_vec_pretty(&rows)?,
    )?;
    Ok(())
}

#[test]
#[ignore = "proves every supported upstream vector; run make e2e-full"]
fn every_supported_official_i32_assertion_has_a_real_proof() -> Result<()> {
    let pin = manifest()?;
    let suite = upstream()?;
    let mut prover = CpuProver::new()?;
    let total = pin.supported.values().sum::<usize>();
    let mut count = 0;
    for case in &suite.cases {
        if pin.supported.contains_key(&case.entry) {
            prove_case(&mut prover, case)?;
            count += 1;
            if count % 25 == 0 || count == total {
                println!("Verified upstream proofs {count}/{total}");
            }
        }
    }
    assert_eq!(count, total);
    let output = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).join("artifacts/e2e");
    fs::create_dir_all(&output)?;
    fs::write(
        output.join("upstream-full-proofs.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "upstream_revision": pin.revision, "source_sha256": pin.sha256,
            "proofs_verified": count, "expected_supported_invocations": total,
            "scope": "isolated stateless upstream functions; no full Wasm conformance claim",
        }))?,
    )?;
    Ok(())
}

#[test]
fn original_multifunction_upstream_module_executes_and_proves_without_projection() -> Result<()> {
    let wasm = support::original_module()?;
    let mut prover = CpuProver::new()?;
    for (entry, inputs) in [
        ("div_s", vec![0x80000000, u32::MAX]),
        ("rem_s", vec![0x80000000, u32::MAX]),
        ("mul", vec![0x7fffffff, 0x7fffffff]),
    ] {
        let p = RwasmProgram::compile(&wasm, entry)?;
        let expected = p.execute_reference(&inputs, 1000)?;
        assert_eq!(prover.execute_lowered(&p, &inputs, 1000)?, expected);
        let (receipt, _) = prover.prove(&p, &inputs, 1000)?;
        assert_eq!(prover.verify(&p, &inputs, 1000, &receipt)?, expected);
    }
    Ok(())
}
