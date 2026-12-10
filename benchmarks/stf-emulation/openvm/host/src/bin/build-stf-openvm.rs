use std::{fs, path::Path, process::Command};
fn main() -> anyhow::Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
    let guest = root.join("benchmarks/stf-emulation/openvm/program");
    let target = root.join("target/stf-openvm-emulation-nostd");
    std::env::set_var("OPENVM_BUILD_LOCKED", "1");
    // Keep the pinned SDK's target, toolchain, linker and atomic lowering flags.
    // Build only core/alloc for this no-std guest. Appending another -Z build-std
    // merges the sets, so replace the SDK's default set in the command template.
    let template = openvm_build::cargo_command("build", &[]);
    let mut command = Command::new(template.get_program());
    for arg in template.get_args() {
        if arg.to_string_lossy().starts_with("build-std=") {
            command.arg("build-std=core,alloc");
        } else {
            command.arg(arg);
        }
    }
    for (key, value) in template.get_envs() {
        if let Some(value) = value {
            command.env(key, value);
        } else {
            command.env_remove(key);
        }
    }
    command.env(
        "RUSTC_WRAPPER",
        root.join("benchmarks/stf-emulation/openvm/rustc-wrapper.py"),
    );
    let status = command
        .arg("--target-dir")
        .arg(&target)
        .args(["--profile", "release", "--manifest-path"])
        .arg(guest.join("Cargo.toml"))
        .status()?;
    anyhow::ensure!(status.success(), "OpenVM interpreter guest build failed");
    let directory = openvm_build::get_dir_with_profile(target, "release", false);
    let elf = fs::read(directory.join("stf-openvm-emulation-program"))?;
    anyhow::ensure!(
        elf.len() >= 20 && elf.starts_with(b"\x7fELF") && elf[4] == 1 && elf[18..20] == [0xf3, 0],
        "expected RV32 ELF"
    );
    let out = std::env::var_os("STF_EMULATION_OUTPUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.join("artifacts/stf-emulation"));
    fs::create_dir_all(&out)?;
    fs::write(out.join("emulation-openvm-rv32.elf"), elf)?;
    println!("Built OpenVM RV32 canonical interpreter + complete shared-state STF (software SHA)");
    Ok(())
}
