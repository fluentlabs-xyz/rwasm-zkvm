use std::{env, fs, path::Path, time::Instant};

use anyhow::{ensure, Context, Result};
use codec::{bytes::BytesMut, SolidityABI};
use rwasm_openvm::{
    CompilerOptions, FluentContext, FluentProver, FluentReceipt, ResourceLimits, RwasmProgram,
};
use serde_json::json;
use sha2::{Digest, Sha256};

fn prepare(build: &Path, output: &Path) -> Result<()> {
    let metadata: serde_json::Value = serde_json::from_slice(&fs::read(build)?)?;
    let header = metadata["shared_context_header_bytes"]
        .as_u64()
        .context("missing SDK header size")? as usize;
    ensure!(header > 0 && header < 4096, "invalid SDK header size");
    fs::create_dir_all(output)?;
    let mut cases = Vec::new();
    for (name, board, mv) in [
        (
            "chess-checkmate",
            "rnbq1k1r/1p1p3p/5npb/2pQ1p2/p1B1P2P/8/PPP2PP1/RNB1K1NR w KQ - 2 11",
            "Qf7",
        ),
        (
            "chess-fools-mate",
            "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2",
            "Qh4",
        ),
    ] {
        let mut payload = BytesMut::new();
        SolidityABI::<(String, String)>::encode(&(board.into(), mv.into()), &mut payload, 0)
            .map_err(|err| anyhow::anyhow!("encode chess ABI: {err}"))?;
        let mut input = vec![0; header];
        input.extend_from_slice(&payload);
        let context = FluentContext {
            input,
            return_data: Vec::new(),
            state: 0,
            max_output_bytes: 4096,
        };
        let path = output.join(format!("{name}.json"));
        fs::write(&path, serde_json::to_vec_pretty(&context)?)?;
        cases.push(
            json!({"name":name,"context":format!("{name}.json"),"board":board,"move":mv,
            "input_sha256":format!("{:x}",Sha256::digest(&context.input))}),
        );
    }
    let manifest = json!({"schema":"rwasm-zkvm/application-inputs/v1","app":"chess",
        "header_bytes":header,"fuel_limit":100_000_000u64,"cases":cases});
    fs::write(
        output.join("cases.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    println!("{}", serde_json::to_string(&manifest)?);
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() == 3 && args[0] == "prepare" {
        return prepare(Path::new(&args[1]), Path::new(&args[2]));
    }
    ensure!(
        args.len() == 4 || args.len() == 5,
        "usage: rwasm-app-bench <wasm> <context.json> <receipt.bin> <report.json> [compiler-options.json]"
    );
    let wasm = fs::read(&args[0])?;
    let context: FluentContext = serde_json::from_slice(&fs::read(&args[1])?)?;
    let started = Instant::now();
    let options: CompilerOptions = if let Some(path) = args.get(4) {
        serde_json::from_slice(&fs::read(path)?)?
    } else {
        CompilerOptions::default()
    };
    let program = RwasmProgram::compile_fluent_with_options(
        &wasm,
        "main",
        context,
        ResourceLimits::default(),
        options,
    )?;
    let compilation_ms = started.elapsed().as_secs_f64() * 1000.;
    let fuel = 100_000_000;
    let (expected, memory) = program.execute_fluent_reference_with_memory(&[], fuel)?;
    ensure!(
        expected.exit_code == 0 && expected.output.is_empty() && expected.execution.trap.is_none(),
        "chess application must succeed with an empty output"
    );
    let mut prover = FluentProver::new()?;
    let started = Instant::now();
    let (executed, native_memory) = prover.execute_with_memory(&program, &[], fuel)?;
    ensure!(
        executed == expected && native_memory == memory,
        "canonical/native outcome or memory mismatch"
    );
    let execution_ms = started.elapsed().as_secs_f64() * 1000.;
    let (receipt, metrics) = prover.prove(&program, &[], fuel)?;
    fs::write(&args[2], receipt.to_bytes()?)?;
    let receipt = FluentReceipt::from_bytes(&fs::read(&args[2])?)?;
    let started = Instant::now();
    ensure!(
        prover.verify(&program, &[], fuel, &receipt)? == expected,
        "proof/canonical outcome mismatch"
    );
    let verification_ms = started.elapsed().as_secs_f64() * 1000.;
    let report = json!({"schema":"rwasm-zkvm/application-benchmark/v1",
        "backend":"openvm-rwasm","compiler_options":options,"version":"v2.1.0","proof_type":"app-unaggregated","device":"cpu",
        "outcome":{"exit_code":expected.exit_code,"output":expected.output},"verified":true,
        "application_output_matches":true,"canonical_reference_matches":true,"full_memory_matched":true,
        "canonical_execution":expected.execution,"fuel_limit":fuel,"compilation_ms":compilation_ms,
        "keygen_ms":prover.keygen_ms(),"execution_ms":execution_ms,
        "preparation_ms":metrics.preparation_ms,"proving_ms":metrics.proving_ms,
        "verification_ms":verification_ms,"receipt_bytes":metrics.receipt_bytes,"metrics":metrics});
    fs::write(&args[3], serde_json::to_vec_pretty(&report)?)?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
