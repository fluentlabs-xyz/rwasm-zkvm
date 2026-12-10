use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};
fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../..");
    let fixtures = root.join("artifacts/stf-emulation/fixture");
    let entries: Vec<serde_json::Value> = serde_json::from_slice(
        &fs::read(fixtures.join("programs.json")).expect("run make prepare-stf-emulation first"),
    )
    .unwrap();
    assert_eq!(entries.len(), 3);
    let mut code = "pub fn programs() -> Vec<stf_emulation::Program> { vec![\n".to_string();
    for (i, entry) in entries.iter().enumerate() {
        let path = fixtures.join(format!("{i}.rwasm")).canonicalize().unwrap();
        let bytes = fs::read(&path).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            entry["rwasm_sha256"].as_str().unwrap()
        );
        let hash: Vec<u8> = serde_json::from_value(entry["code_hash"].clone()).unwrap();
        assert_eq!(hash.len(), 32);
        code.push_str(&format!("stf_emulation::Program {{ code_hash: {:?}, selector: {}, module: rwasm::RwasmModule::new_checked_exact(include_bytes!({:?})).unwrap() }},\n",hash,entry["selector"],path));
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
