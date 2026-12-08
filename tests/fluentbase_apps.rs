#[path = "../e2e/fluentbase_apps.rs"]
mod suite;

#[test]
fn upstream_chess_and_hash_applications_execute_and_have_real_proofs() -> anyhow::Result<()> {
    let output =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/fluentbase-apps/standard");
    suite::run(
        &output,
        std::path::Path::new(env!("CARGO_BIN_EXE_rwasm-openvm")),
        false,
    )?;
    Ok(())
}

#[test]
#[ignore = "proves all 14 real upstream application scenarios; run make fluentbase-apps-full"]
fn every_upstream_application_case_has_a_real_proof() -> anyhow::Result<()> {
    let output =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/fluentbase-apps/full");
    suite::run(
        &output,
        std::path::Path::new(env!("CARGO_BIN_EXE_rwasm-openvm")),
        true,
    )?;
    Ok(())
}
