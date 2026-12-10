use std::{fs, path::Path, process::Command};
fn main() -> anyhow::Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let guest = root.join("crates/stf/unified-guest");
    let result = Command::new("cargo")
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
        result.status.success(),
        "unified guest lock/metadata failed"
    );
    let metadata: serde_json::Value = serde_json::from_slice(&result.stdout)?;
    let packages = metadata["packages"].as_array().unwrap();
    let nodes = metadata["resolve"]["nodes"].as_array().unwrap();
    let mut pending = vec![packages
        .iter()
        .find(|p| p["name"] == "rwasm-unified-guest")
        .unwrap()["id"]
        .as_str()
        .unwrap()];
    let mut visited = std::collections::BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !visited.insert(id) {
            continue;
        }
        let package = packages.iter().find(|p| p["id"] == id).unwrap();
        anyhow::ensure!(
            !matches!(
                package["name"].as_str(),
                Some(
                    "rwasm"
                        | "wasmi"
                        | "wasmtime"
                        | "openvm-verify-stark-guest"
                        | "openvm-deferral-guest"
                )
            ),
            "unified guest must not link an app interpreter or deferred verifier"
        );
        for dependency in nodes.iter().find(|n| n["id"] == id).unwrap()["deps"]
            .as_array()
            .unwrap()
        {
            if dependency["dep_kinds"]
                .as_array()
                .unwrap()
                .iter()
                .any(|kind| kind["kind"].is_null())
            {
                pending.push(dependency["pkg"].as_str().unwrap());
            }
        }
    }
    let package = openvm_build::get_package(&guest);
    std::env::set_var("OPENVM_BUILD_LOCKED", "1");
    let out = root.join("artifacts/stf");
    fs::create_dir_all(&out)?;
    for (name, features) in [
        ("unified-software.elf", vec![]),
        ("unified-native-sha.elf", vec!["native-sha256"]),
        ("unified.elf", vec!["native-sha256"]),
        (
            "unified-streaming.elf",
            vec!["native-sha256", "streaming-hash"],
        ),
        (
            "hash-conformance.elf",
            vec!["native-sha256", "hash-conformance"],
        ),
        (
            "hash-streaming-conformance.elf",
            vec!["native-sha256", "streaming-hash", "hash-conformance"],
        ),
    ] {
        let options = openvm_build::GuestOptions::default()
            .with_target_dir(root.join("target/unified-guest"))
            .with_profile("release".into())
            .with_options(["--no-default-features"])
            .with_features(features);
        let directory = openvm_build::build_guest_package(&package, &options, None, &None)
            .map_err(|code| anyhow::anyhow!("unified kernel build failed: {code:?}"))?;
        let elf = fs::read(directory.join("rwasm-unified-guest"))?;
        anyhow::ensure!(
            elf.starts_with(b"\x7fELF") && elf[18..20] == [0xf3, 0],
            "expected RV32 kernel"
        );
        fs::write(out.join(name), elf)?;
        println!("{}", out.join(name).display());
    }

    Ok(())
}
