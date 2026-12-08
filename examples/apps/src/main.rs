fn main() -> anyhow::Result<()> {
    let root = std::path::Path::new(apps::ROOT);
    let mut output = root.join("artifacts/apps/demo");
    let mut cli = root.join("target/release/rwasm-openvm");
    let mut full = false;
    let mut app = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("usage: apps [--app chess|sha256|keccak|hashes] [--full] [--output-dir path] [--zkvm path]");
                return Ok(());
            }
            "--app" => app = Some(args.next().ok_or_else(|| anyhow::anyhow!("--app needs a name"))?),
            "--full" => full = true,
            "--output-dir" => {
                output = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--output-dir needs a path"))?
                    .into()
            }
            "--zkvm" => {
                cli = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--zkvm needs a path"))?
                    .into()
            }
            _ => anyhow::bail!("usage: apps [--app chess|sha256|keccak|hashes] [--full] [--output-dir path] [--zkvm path]"),
        }
    }
    let report = apps::run(&output, &cli, full, app.as_deref())?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
