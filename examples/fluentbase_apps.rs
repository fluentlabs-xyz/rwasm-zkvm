#[path = "../e2e/fluentbase_apps.rs"]
mod suite;

fn main() -> anyhow::Result<()> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut output = root.join("artifacts/fluentbase-apps/demo");
    let mut cli = root.join("target/release/rwasm-openvm");
    let mut full = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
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
            _ => anyhow::bail!("usage: fluentbase_apps [--full] [--output-dir path] [--zkvm path]"),
        }
    }
    let report = suite::run(&output, &cli, full)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
