use std::{env, fs, path::Path, time::Instant};

use anyhow::{bail, ensure, Context, Result};
use rwasm_openvm::{
    CompilerOptions, CpuProver, FluentContext, FluentProver, FluentReceipt, Receipt,
    ResourceLimits, RwasmProgram,
};
use serde_json::json;

fn main() -> Result<()> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    if matches!(args.first().map(String::as_str), Some("--version" | "-V")) {
        println!("rwasm-openvm {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if matches!(args.first().map(String::as_str), Some("--help" | "-h")) {
        println!("rwasm-openvm {}\n\nCommands: demo, prove, verify, prove-fluent, verify-fluent\n\nUse prove/verify with <wasm-or-wat> <entrypoint> <fuel> <receipt.bin> [u32-inputs...]\nUse prove-fluent/verify-fluent with an additional <context.json> before the receipt.\nOptions immediately after the command: --limits <limits.json>, --no-fuel (trusted programs), --compiler-options <options.json> (reproducible optimization profiles).\nDocumentation: https://github.com/fluentlabs-xyz/rwasm-zkvm/blob/devel/docs/guides/cli.md", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let mut limits = ResourceLimits::default();
    let mut options = CompilerOptions::default();
    if matches!(
        args.first().map(String::as_str),
        Some("prove" | "verify" | "prove-fluent" | "verify-fluent")
    ) {
        while args.get(1).is_some_and(|s| s.starts_with("--")) {
            match args[1].as_str() {
                "--no-fuel" => {
                    options.fuel_metering = false;
                    args.remove(1);
                }
                "--compiler-options" => {
                    let path = args
                        .get(2)
                        .context("--compiler-options requires a JSON file")?;
                    ensure!(
                        fs::metadata(path)?.len() <= 4096,
                        "compiler options JSON exceeds 4 KiB"
                    );
                    options = serde_json::from_slice(&fs::read(path)?)
                        .context("parse compiler options JSON")?;
                    args.drain(1..3);
                }
                "--limits" => {
                    let path = args.get(2).context("--limits requires a JSON file")?;
                    ensure!(
                        fs::metadata(path)?.len() <= 4096,
                        "resource limits JSON exceeds 4 KiB"
                    );
                    limits = serde_json::from_slice(&fs::read(path)?)
                        .context("parse resource limits JSON")?;
                    limits.validate()?;
                    args.drain(1..3);
                }
                option => bail!("unknown compiler option: {option}"),
            }
        }
    }
    match args.first().map(String::as_str) {
        Some(command @ ("prove-fluent" | "verify-fluent")) if args.len() >= 6 => {
            let wasm = wat::parse_file(&args[1]).context("read Wasm/WAT program")?;
            ensure!(fs::metadata(&args[4])?.len() <= 256 * 1024 * 1024, "Fluentbase context JSON exceeds service limit");
            let context: FluentContext = serde_json::from_slice(&fs::read(&args[4])?).context("parse Fluentbase context JSON")?;
            let program = RwasmProgram::compile_fluent_with_options(&wasm, &args[2], context, limits, options)?;
            let fuel: u64 = args[3].parse().context("fuel must be a u64")?;
            let inputs: Vec<u32> = args[6..].iter().map(|x| x.parse()).collect::<std::result::Result<_, _>>().context("inputs must be u32 values")?;
            let mut prover = FluentProver::with_limits(limits)?;
            if command == "prove-fluent" {
                let (receipt, metrics) = prover.prove(&program, &inputs, fuel)?;
                let outcome = prover.verify(&program, &inputs, fuel, &receipt)?;
                fs::write(&args[5], receipt.to_bytes()?)?;
                println!("{}", serde_json::to_string_pretty(&json!({"outcome":outcome,"metrics":metrics,"keygen_ms":prover.keygen_ms(),"limits":limits,"compiler_options":options}))?);
            } else {
                ensure!(fs::metadata(&args[5])?.len() <= 64 * 1024 * 1024, "receipt exceeds prototype size limit");
                let receipt = FluentReceipt::from_bytes(&fs::read(&args[5])?)?;
                let start = Instant::now();
                let outcome = prover.verify(&program, &inputs, fuel, &receipt)?;
                println!("{}", serde_json::to_string_pretty(&json!({"verified":true,"outcome":outcome,"verification_ms":start.elapsed().as_secs_f64()*1000.0,"limits":limits,"compiler_options":options}))?);
            }
            Ok(())
        }
        Some("demo") if args.len() <= 2 => demo(args.get(1).map_or("artifacts/demo", String::as_str)),
        Some(command @ ("prove" | "verify")) if args.len() >= 5 => {
            let wasm = wat::parse_file(&args[1]).context("read Wasm/WAT program")?;
            let program = RwasmProgram::compile_with_options(&wasm, &args[2], limits, options)?;
            let fuel: u64 = args[3].parse().context("fuel must be a u64")?;
            let inputs: Vec<u32> = args[5..].iter().map(|x| x.parse())
                .collect::<std::result::Result<_, _>>().context("inputs must be u32 values")?;
            let mut prover = CpuProver::with_limits(limits)?;
            if command == "prove" {
                let (receipt, metrics) = prover.prove(&program, &inputs, fuel)?;
                let outcome = prover.verify(&program, &inputs, fuel, &receipt)?;
                fs::write(&args[4], receipt.to_bytes()?)?;
                println!("{}", serde_json::to_string_pretty(&json!({
                    "outcome": outcome, "metrics": metrics, "keygen_ms": prover.keygen_ms, "limits":limits,"compiler_options":options,
                }))?);
            } else {
                ensure!(fs::metadata(&args[4])?.len() <= 64 * 1024 * 1024, "receipt exceeds prototype size limit");
                let receipt = Receipt::from_bytes(&fs::read(&args[4])?)?;
                let start = Instant::now();
                let outcome = prover.verify(&program, &inputs, fuel, &receipt)?;
                println!("{}", serde_json::to_string_pretty(&json!({
                    "verified": true, "outcome": outcome, "limits":limits,"compiler_options":options,
                    "verification_ms": start.elapsed().as_secs_f64() * 1000.0,
                }))?);
            }
            Ok(())
        }
        _ => bail!("usage:\n  rwasm-openvm demo [output-directory]\n  rwasm-openvm prove [--no-fuel] [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <receipt.bin> [u32-inputs...]\n  rwasm-openvm verify [--no-fuel] [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <receipt.bin> [u32-inputs...]\n  rwasm-openvm prove-fluent [--no-fuel] [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <context.json> <receipt.bin> [u32-inputs...]\n  rwasm-openvm verify-fluent [--no-fuel] [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <context.json> <receipt.bin> [u32-inputs...]"),
    }
}

fn demo(output: &str) -> Result<()> {
    let wasm = wat::parse_str(include_str!("../../../fixtures/add.wat"))?;
    let start = Instant::now();
    let program = RwasmProgram::compile(&wasm, "main")?;
    let compile_ms = start.elapsed().as_secs_f64() * 1000.0;
    let inputs = [17, 25];
    let fuel = 1000;
    let start = Instant::now();
    let reference = program.execute_reference(&inputs, fuel)?;
    let reference_ms = start.elapsed().as_secs_f64() * 1000.0;
    eprintln!("Generating a CPU proof using OpenVM App production parameters...");
    let mut prover = CpuProver::new()?;
    let (receipt, metrics) = prover.prove(&program, &inputs, fuel)?;
    let bytes = receipt.to_bytes()?;
    let decoded = Receipt::from_bytes(&bytes)?;
    let start = Instant::now();
    let verified = prover.verify(&program, &inputs, fuel, &decoded)?;
    let verification_ms = start.elapsed().as_secs_f64() * 1000.0;
    ensure!(
        verified == reference,
        "proof output differs from the canonical interpreter"
    );
    let report = json!({
        "schema": "rwasm-openvm/demo/v1",
        "workload": "add-i32", "inputs": inputs, "fuel_limit": fuel,
        "outcome": verified, "canonical_reference_matches": true,
        "compile_ms": compile_ms, "reference_compile_and_execute_ms": reference_ms,
        "keygen_ms": prover.keygen_ms, "verification_ms": verification_ms,
        "proof": metrics,
        "scope": "single CPU workload; no comparative speedup claim",
        "host": { "os": env::consts::OS, "arch": env::consts::ARCH,
            "available_parallelism": std::thread::available_parallelism()?.get() },
    });
    fs::create_dir_all(output)?;
    fs::write(Path::new(output).join("receipt.bin"), bytes)?;
    fs::write(
        Path::new(output).join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
