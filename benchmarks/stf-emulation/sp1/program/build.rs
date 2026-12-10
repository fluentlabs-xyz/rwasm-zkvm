use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};
fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../..");
    println!("cargo:rerun-if-env-changed=STF_EMULATION_FIXTURE");
    let fixtures = env::var_os("STF_EMULATION_FIXTURE")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("artifacts/stf-emulation/fixture"));
    let entries: Vec<serde_json::Value> = serde_json::from_slice(
        &fs::read(fixtures.join("programs.json")).expect("run make prepare-stf-emulation first"),
    )
    .unwrap();
    assert_eq!(entries.len(), 3);
    let wasmi = env::var_os("CARGO_FEATURE_WASMI").is_some();
    let mut code = if wasmi {
        "pub fn programs() -> Vec<stf_wasm_emulation::Program> { vec![\n"
    } else {
        "pub fn programs() -> Vec<stf_emulation::Program> { vec![\n"
    }
    .to_string();
    for (i, entry) in entries.iter().enumerate() {
        let suffix = if wasmi { "wasm" } else { "rwasm" };
        let path = fixtures
            .join(format!("{i}.{suffix}"))
            .canonicalize()
            .unwrap();
        let bytes = fs::read(&path).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            entry[format!("{suffix}_sha256")].as_str().unwrap()
        );
        let hash: Vec<u8> = serde_json::from_value(entry["code_hash"].clone()).unwrap();
        assert_eq!(hash.len(), 32);
        if wasmi {
            code.push_str(&format!("stf_wasm_emulation::Program {{ code_hash: {:?}, selector: {}, wasm: include_bytes!({:?}).to_vec() }},\n",hash,entry["selector"],path));
        } else {
            code.push_str(&format!("stf_emulation::Program {{ code_hash: {:?}, selector: {}, module: rwasm::RwasmModule::new_checked_exact(include_bytes!({:?})).unwrap() }},\n",hash,entry["selector"],path));
        }
        println!("cargo:rerun-if-changed={}", path.display());
    }
    code.push_str("] }\n");
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("programs.rs"),
        code,
    )
    .unwrap();
    println!(
        "cargo:rerun-if-changed={}",
        fixtures.join("programs.json").display()
    );
}
