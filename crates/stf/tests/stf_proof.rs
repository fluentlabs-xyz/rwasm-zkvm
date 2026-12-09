use anyhow::{ensure, Result};
use rwasm_stf::{Policy, StfProver, StfReceipt};
use std::{fs, path::PathBuf, process::Command};
#[path = "../../../examples/shared-state/src/lib.rs"]
mod fixtures;
fn kernel() -> Result<Vec<u8>> {
    let path = std::env::var_os("STF_KERNEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/stf/kernel.elf")
        });
    if !path.exists() {
        ensure!(
            Command::new(env!("CARGO_BIN_EXE_build-stf"))
                .env("RUSTC_WRAPPER", "")
                .status()?
                .success(),
            "STF kernel build failed"
        );
    }
    Ok(fs::read(path)?)
}
#[test]
fn shared_state_and_nested_rollback_have_a_recursive_stf_proof() -> Result<()> {
    let elf = kernel()?;
    let (catalog, expected, initial) = fixtures::fixture()?;
    let mut prover = StfProver::new(catalog.clone(), Default::default(), Policy::default(), &elf)?;
    let (receipt, final_state, metrics) = prover.prove(&expected, &initial)?;
    assert_eq!(metrics.applications.len(), 3);
    assert!(metrics
        .applications
        .iter()
        .all(|m| m.segments > 0 && m.proving_ms > 0.0));
    assert_eq!(final_state.cells.len(), 1);
    assert_eq!(final_state.cells[0].value[0], 4);
    let bytes = receipt.to_bytes()?;
    let receipt = StfReceipt::from_bytes(&bytes)?;
    let verifier = StfProver::new(catalog, Default::default(), Policy::default(), &elf)?;
    let statement = verifier.verify(&expected, &receipt)?;
    assert_eq!(statement.outcome.output, 4u32.to_le_bytes());
    assert_eq!(statement.initial_state, initial.root());
    assert_eq!(statement.final_state, final_state.root());
    assert_eq!(receipt.manifest.frames[2].outcome.exit_code, -1);
    // Native app proofs are obligations inside this one proof; no host-side child proof
    // verification, app execution or journal replay occurs on this verification path.
    for case in 0..8 {
        let mut changed = receipt.clone();
        match case {
            0 => changed.final_state[0] ^= 1,
            1 => changed.outcome.output[0] ^= 1,
            2 => changed.manifest.frames[1].request.code_hash[0] ^= 1,
            3 => changed.manifest.frames[0].executable_commit[0] ^= 1,
            4 => changed.manifest.app_vm_commit[0] ^= 1,
            5 => changed.manifest.frames[1].proof_input_commit[0] ^= 1,
            6 => {
                changed.proof.pop();
            }
            _ => {
                changed.manifest.frames[0].calls[1].child = Some(0);
            }
        }
        assert!(
            verifier.verify(&expected, &changed).is_err(),
            "tamper case {case}"
        );
    }
    for field in 0..4 {
        let mut changed = expected.clone();
        match field {
            0 => changed.initial_state[0] ^= 1,
            1 => changed.context.storage_address[0] ^= 1,
            2 => changed.context.caller[0] ^= 1,
            _ => changed.context.is_static = true,
        }
        assert!(
            verifier.verify(&changed, &receipt).is_err(),
            "context case {field}"
        );
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert!(StfReceipt::from_bytes(&trailing).is_err());
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/stf/tests");
    fs::create_dir_all(&out)?;
    fs::write(out.join("transition.proof"), receipt.to_bytes()?)?;
    fs::write(
        out.join("metrics.json"),
        serde_json::to_vec_pretty(&metrics)?,
    )?;
    Ok(())
}
