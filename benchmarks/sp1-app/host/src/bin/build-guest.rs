use std::{fs, path::Path, process::Command};

fn main() -> anyhow::Result<()> {
    let host = Path::new(env!("CARGO_MANIFEST_DIR"));
    let metadata = Command::new("cargo")
        .args([
            "metadata",
            "--locked",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(host.join("../program/Cargo.toml"))
        .output()?;
    anyhow::ensure!(metadata.status.success(), "native guest metadata failed");
    let metadata: serde_json::Value = serde_json::from_slice(&metadata.stdout)?;
    anyhow::ensure!(
        metadata["packages"]
            .as_array()
            .unwrap()
            .iter()
            .all(|p| !matches!(p["name"].as_str(), Some("rwasm" | "wasmtime" | "wasmi"))),
        "native SP1 baseline must not include a Wasm/rWasm interpreter"
    );
    let output = host.join("../../../artifacts/sp1-app");
    fs::create_dir_all(&output)?;
    sp1_build::build_program_with_args(
        host.join("../program").to_str().unwrap(),
        sp1_build::BuildArgs {
            locked: true,
            output_directory: Some(output.to_string_lossy().into_owned()),
            elf_name: Some("chess-rv32.elf".into()),
            ..Default::default()
        },
    );
    let elf = fs::read(output.join("chess-rv32.elf"))?;
    anyhow::ensure!(
        elf.starts_with(b"\x7fELF") && elf[4] == 1 && elf[18..20] == [0xf3, 0],
        "expected an ELF32 RISC-V guest, not an RV64 program"
    );
    println!("Built SP1 v5.2.4 native RV32 chess application");
    Ok(())
}
