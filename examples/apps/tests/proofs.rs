use std::path::{Path, PathBuf};

fn cli() -> PathBuf {
    std::env::var_os("ZKVM")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(apps::ROOT).join("target/release/rwasm-openvm"))
}

#[test]
fn chess_and_hash_applications_execute_and_have_real_proofs() -> anyhow::Result<()> {
    apps::run(
        &Path::new(apps::ROOT).join("artifacts/apps/standard"),
        &cli(),
        false,
        None,
    )?;
    Ok(())
}

#[test]
#[ignore = "proves every application scenario; run make -C examples/apps test-full"]
fn every_application_case_has_a_real_proof() -> anyhow::Result<()> {
    apps::run(
        &Path::new(apps::ROOT).join("artifacts/apps/full"),
        &cli(),
        true,
        None,
    )?;
    Ok(())
}
