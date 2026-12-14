use std::{fs, path::Path, process::Command};
fn main() -> anyhow::Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let guest = root.join("benchmarks/fluent-stf/guest");
    let target = root.join("target/fluent-stf-guest");
    if std::env::var_os("OPENVM_UPDATE_GUEST_LOCK").is_none() {
        std::env::set_var("OPENVM_BUILD_LOCKED", "1");
    }

    let template = openvm_build::cargo_command("build", &[]);
    let mut command = Command::new(template.get_program());
    command.args(template.get_args());
    for (key, value) in template.get_envs() {
        if let Some(value) = value {
            command.env(key, value);
        } else {
            command.env_remove(key);
        }
    }
    let status = command
        .env("CARGO_BUILD_JOBS", "6")
        .env("CARGO_NET_OFFLINE", "true")
        .env(
            "RUSTC_WRAPPER",
            root.join("benchmarks/stf-emulation/openvm/rustc-wrapper.py"),
        )
        .arg("--target-dir")
        .arg(&target)
        .args(["--profile", "release", "--manifest-path"])
        .arg(guest.join("Cargo.toml"))
        .status()?;
    anyhow::ensure!(status.success(), "full Fluent STF guest build failed");
    let directory = openvm_build::get_dir_with_profile(target, "release", false);
    let elf = fs::read(directory.join("fluent-native-stf-guest"))?;
    let out = root.join("artifacts/fluent-stf");
    fs::create_dir_all(&out)?;
    fs::write(out.join("native-stf.elf"), elf)?;
    Ok(())
}
