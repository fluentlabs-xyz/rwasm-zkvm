use anyhow::{ensure, Result};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};
use stf_emulation::{Input, Output};
use stf_wasm_emulation::{application_projection, execute, Program};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 2,
        "usage: prepare-wasmi <canonical-fixture> <output-dir>"
    );
    let source = PathBuf::from(&args[0]);
    let out = PathBuf::from(&args[1]);
    fs::create_dir_all(&out)?;
    let input: Input = serde_json::from_slice(&fs::read(source.join("input.json"))?)?;
    let canonical: Output = serde_json::from_slice(&fs::read(source.join("expected.json"))?)?;
    let entries: Vec<serde_json::Value> =
        serde_json::from_slice(&fs::read(source.join("programs.json"))?)?;
    let mut programs = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let bytes = fs::read(source.join(format!("{i}.wasm")))?;
        ensure!(format!("{:x}", Sha256::digest(&bytes)) == entry["wasm_sha256"].as_str().unwrap());
        programs.push(Program {
            code_hash: serde_json::from_value(entry["code_hash"].clone())?,
            selector: entry["selector"].as_u64().unwrap().try_into()?,
            wasm: bytes,
        });
    }
    let expected = execute(programs, input).map_err(anyhow::Error::msg)?;
    ensure!(
        application_projection(expected.clone()) == application_projection(canonical.clone()),
        "original Wasm interpreter differs from native application semantics"
    );
    fs::copy(source.join("input.json"), out.join("input.json"))?;
    fs::copy(source.join("programs.json"), out.join("programs.json"))?;
    fs::write(
        out.join("expected.json"),
        serde_json::to_vec_pretty(&expected)?,
    )?;
    fs::write(out.join("expected.digest"), expected.digest())?;
    let fuels = |output: &Output| {
        output.frames.iter().map(|f| json!({"selector":f.request.state,"limit":f.request.fuel_limit,"consumed":f.outcome.fuel_consumed,"remaining":f.outcome.fuel_remaining})).collect::<Vec<_>>()
    };
    fs::write(
        out.join("fuel-comparison.json"),
        serde_json::to_vec_pretty(
            &json!({"wasmi_version":"0.47.2","application_projection_matches":true,"scope":"only fuel fields normalized for cross-engine comparison; full native fuel committed in each proof","rwasm":fuels(&canonical),"wasmi":fuels(&expected)}),
        )?,
    )?;
    println!(
        "Original Wasm A -> B -> C matches complete application projection; Wasmi fuel: {}",
        expected.outcome.fuel_consumed
    );
    Ok(())
}
