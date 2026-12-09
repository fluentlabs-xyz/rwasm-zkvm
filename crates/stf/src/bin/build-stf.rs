use std::{fs, path::Path, process::Command};
fn main() -> anyhow::Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let guest = root.join("crates/stf/guest");
    let metadata = Command::new("cargo")
        .args([
            "metadata",
            "--locked",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(guest.join("Cargo.toml"))
        .output()?;
    anyhow::ensure!(
        metadata.status.success(),
        "guest dependency lock/metadata failed: {}",
        String::from_utf8_lossy(&metadata.stderr)
    );
    let metadata: serde_json::Value = serde_json::from_slice(&metadata.stdout)?;
    let packages = metadata["packages"].as_array().unwrap();
    let guest_id = packages
        .iter()
        .find(|p| p["name"] == "rwasm-stf-guest")
        .unwrap()["id"]
        .as_str()
        .unwrap();
    let nodes = metadata["resolve"]["nodes"].as_array().unwrap();
    let mut pending = vec![guest_id];
    let mut visited = std::collections::BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !visited.insert(id) {
            continue;
        }
        let package = packages.iter().find(|p| p["id"] == id).unwrap();
        anyhow::ensure!(
            !matches!(
                package["name"].as_str(),
                Some("rwasm" | "wasmi" | "wasmtime")
            ),
            "STF guest must not link an application interpreter"
        );
        let node = nodes.iter().find(|n| n["id"] == id).unwrap();
        for dep in node["deps"].as_array().unwrap() {
            if dep["dep_kinds"]
                .as_array()
                .unwrap()
                .iter()
                .any(|k| k["kind"].is_null())
            {
                pending.push(dep["pkg"].as_str().unwrap());
            }
        }
    }
    let package = openvm_build::get_package(&guest);
    let options = openvm_build::GuestOptions::default()
        .with_target_dir(root.join("target/stf-guest"))
        .with_profile("release".into());
    std::env::set_var("OPENVM_BUILD_LOCKED", "1");
    let directory = openvm_build::build_guest_package(&package, &options, None, &None)
        .map_err(|code| anyhow::anyhow!("STF guest build failed: {code:?}"))?;
    let elf = fs::read(directory.join("rwasm-stf-guest"))?;
    anyhow::ensure!(
        elf.starts_with(b"\x7fELF") && elf[18..20] == [0xf3, 0],
        "expected native RV32 kernel"
    );
    let out = root.join("artifacts/stf");
    fs::create_dir_all(&out)?;
    fs::write(out.join("kernel.elf"), elf)?;
    fs::copy(directory.join("continuation"), out.join("continuation.elf"))?;
    println!("{}", out.join("kernel.elf").display());
    Ok(())
}
