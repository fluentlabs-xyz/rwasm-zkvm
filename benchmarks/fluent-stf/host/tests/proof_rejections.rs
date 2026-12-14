//! Run against an existing independently verified full-block receipt; never regenerates it.
use fluent_openvm_stf_bench::Discovery;
use std::{fs, path::PathBuf, process::Command};
#[test]
#[ignore = "requires FLUENT_STF_PROOF_DIR containing a full rwasm-storage block proof"]
fn full_block_receipt_rejects_tampered_memory_and_call_order() -> anyhow::Result<()> {
    let source = PathBuf::from(std::env::var("FLUENT_STF_PROOF_DIR")?);
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../fluent-stf-sp1/fixtures/stf/rwasm-storage");
    let proof = fs::read(source.join("native-stf.proof"))?;
    let discovery = fs::read(source.join("discovery.bin"))?;
    let original: Discovery = postcard::from_bytes(&discovery)?;
    let destination = std::env::temp_dir().join(format!(
        "fluent-native-proof-rejections-{}",
        std::process::id()
    ));
    fs::create_dir(&destination)?;
    fs::write(destination.join("native-stf.proof"), &proof)?;
    let verify = || {
        Command::new(env!("CARGO_BIN_EXE_prove-native-stf"))
            .env("RAYON_NUM_THREADS", "8")
            .arg("verify")
            .arg(&fixture)
            .arg(&destination)
            .output()
    };
    fs::write(destination.join("discovery.bin"), &discovery)?;
    assert!(
        verify()?.status.success(),
        "original receipt must verify first"
    );
    let mut changed = original.clone();
    let read = changed
        .records
        .iter_mut()
        .find(|r| matches!(r.call, fluent_native_abi::Call::Read { .. }))
        .unwrap();
    read.reply.output[0] ^= 1;
    fs::write(
        destination.join("discovery.bin"),
        postcard::to_allocvec(&changed)?,
    )?;
    assert!(
        !verify()?.status.success(),
        "tampered suspended memory accepted"
    );
    let mut changed = original.clone();
    let at = changed
        .records
        .iter()
        .position(|r| matches!(r.call, fluent_native_abi::Call::Resume { .. }))
        .unwrap();
    changed.records.insert(at + 1, changed.records[at].clone());
    fs::write(
        destination.join("discovery.bin"),
        postcard::to_allocvec(&changed)?,
    )?;
    assert!(
        !verify()?.status.success(),
        "replayed consuming resume accepted"
    );
    fs::write(destination.join("discovery.bin"), &discovery)?;
    let mut changed = proof;
    changed.push(0);
    fs::write(destination.join("native-stf.proof"), changed)?;
    assert!(!verify()?.status.success(), "trailing proof bytes accepted");
    fs::remove_dir_all(&destination)?;
    Ok(())
}
