use std::{fs, path::Path, process::Command};

fn main() -> anyhow::Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (guest, package, output, filename) = match std::env::args().nth(1).as_deref() {
        None => (
            root.join("benchmarks/openvm-app/program"),
            "chess-openvm-native",
            "artifacts/openvm-app",
            "chess-rv32.elf",
        ),
        Some("fib32") => (
            root.join("benchmarks/fib32/openvm"),
            "fib32-openvm-native",
            "artifacts/fib32",
            "fib32-rv32.elf",
        ),
        _ => anyhow::bail!("usage: build-openvm-app [fib32]"),
    };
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
    anyhow::ensure!(metadata.status.success(), "guest metadata failed");
    let metadata: serde_json::Value = serde_json::from_slice(&metadata.stdout)?;
    anyhow::ensure!(
        metadata["packages"]
            .as_array()
            .unwrap()
            .iter()
            .all(|p| !matches!(p["name"].as_str(), Some("rwasm" | "wasmi" | "wasmtime"))),
        "native guest contains an interpreter"
    );
    let pkg = openvm_build::get_package(&guest);
    let options = openvm_build::GuestOptions::default()
        .with_target_dir(root.join("target/openvm-app"))
        .with_profile("release".into());
    std::env::set_var("OPENVM_BUILD_LOCKED", "1");
    let directory = openvm_build::build_guest_package(&pkg, &options, None, &None)
        .map_err(|code| anyhow::anyhow!("guest build failed: {code:?}"))?;
    let bytes = fs::read(directory.join(package))?;
    anyhow::ensure!(
        bytes.starts_with(b"\x7fELF") && bytes[4] == 1 && bytes[18..20] == [0xf3, 0],
        "expected RV32 ELF"
    );
    let output = root.join(output);
    fs::create_dir_all(&output)?;
    fs::write(output.join(filename), bytes)?;
    Ok(())
}
