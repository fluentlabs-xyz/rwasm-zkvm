//! Preserve the block and golden result, changing only its witness transport encoding.
use anyhow::{ensure, Result};
use fluent_stf_benchmarks::{fixture::Fixture, shared};
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 2,
        "usage: convert-stf-witness <legacy-fixture> <new-directory>"
    );
    let source = PathBuf::from(&args[0]);
    let out = PathBuf::from(&args[1]);
    ensure!(!out.exists(), "raw fixture already exists");
    let fixture = Fixture::load(&source)?;
    let input = fixture.input()?;
    let bytes = shared::encode_raw_witness(&input)?;
    ensure!(
        shared::decode(&bytes)? == input,
        "raw witness changed the block"
    );
    fs::create_dir_all(&out)?;
    for entry in fs::read_dir(&source)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            fs::copy(entry.path(), out.join(entry.file_name()))?;
        }
    }
    let mut expected: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("expected.json"))?)?;
    expected["input_sha256"] = hex::encode(Sha256::digest(&bytes)).into();
    fs::write(out.join("input.bin"), bytes)?;
    fs::write(
        out.join("expected.json"),
        serde_json::to_vec_pretty(&expected)?,
    )?;
    fs::write(
        out.join("witness-source.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"format":"raw-v1","legacy_input_sha256":fixture.expected.input_sha256}),
        )?,
    )?;
    Ok(())
}
