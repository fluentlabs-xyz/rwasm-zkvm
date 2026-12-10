use std::{fs, path::Path};
fn main() -> anyhow::Result<()> {
    let host = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = std::env::var_os("STF_EMULATION_OUTPUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| host.join("../../../../artifacts/stf-emulation"));
    fs::create_dir_all(&out)?;
    sp1_build::build_program_with_args(
        host.join("../program").to_str().unwrap(),
        sp1_build::BuildArgs {
            locked: true,
            output_directory: Some(out.to_string_lossy().into()),
            elf_name: Some("emulation-rv32.elf".into()),
            ..Default::default()
        },
    );
    let elf = fs::read(out.join("emulation-rv32.elf"))?;
    anyhow::ensure!(
        elf.starts_with(b"\x7fELF") && elf[4] == 1 && elf[18..20] == [0xf3, 0],
        "expected ELF32 RISC-V, not RV64"
    );
    println!("Built SP1 v5.2.4 RV32 rWasm interpreter + complete shared-state STF");
    Ok(())
}
