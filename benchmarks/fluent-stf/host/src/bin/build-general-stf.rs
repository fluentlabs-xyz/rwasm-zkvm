use std::{fs, path::Path, process::Command};
fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let field = args.as_slice() == ["--field-signatures"];
    anyhow::ensure!(args.is_empty() || field, "unknown build mode");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    anyhow::ensure!(
        Command::new("python3")
            .arg(root.join("benchmarks/fluent-stf/prepare-general.py"))
            .status()?
            .success(),
        "general source preparation failed"
    );
    let guest = root.join(if field {
        "benchmarks/fluent-stf/general-rv32-field"
    } else {
        "benchmarks/fluent-stf/general-rv32"
    });
    let target = root.join(if field {
        "target/fluent-general-rv32-field"
    } else {
        "target/fluent-general-rv32"
    });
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
    let elf = fs::read(directory.join("fluent-general-rv32"))?;
    let out = root.join("artifacts/fluent-stf");
    fs::create_dir_all(&out)?;
    fs::write(
        out.join(if field {
            "general-stf-field.elf"
        } else {
            "general-stf.elf"
        }),
        elf,
    )?;
    Ok(())
}
