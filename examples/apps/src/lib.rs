//! Build, execute, prove and verify the local application guests.
use anyhow::{ensure, Context, Result};
use codec::{
    bytes::{Bytes, BytesMut},
    SolidityABI,
};
use fluentbase_types::ExitCode;
use rwasm::TrapCode;
use rwasm_openvm::{FluentContext, FluentOutcome, FluentProver, FluentReceipt, RwasmProgram};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};
use tiny_keccak::{Hasher, Keccak};

pub const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const FUEL: u64 = 100_000_000;
const MATE_FEN: &str = "rnbq1k1r/1p1p3p/5npb/2pQ1p2/p1B1P2P/8/PPP2PP1/RNB1K1NR w KQ - 2 11";
const INITIAL_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Clone)]
enum Expected {
    Success(Vec<u8>),
    Panic(&'static str),
    HostError(ExitCode),
    OutOfFuel,
}

struct Case {
    name: String,
    app: &'static str,
    input: Vec<u8>,
    fuel: u64,
    expected: Expected,
    standard_proof: bool,
}

fn keccak(data: &[u8]) -> [u8; 32] {
    let mut h = Keccak::v256();
    h.update(data);
    let mut out = [0; 32];
    h.finalize(&mut out);
    out
}

fn board(board: &str, mv: &str) -> Result<Vec<u8>> {
    let mut output = BytesMut::new();
    SolidityABI::<(String, String)>::encode(&(board.into(), mv.into()), &mut output, 0)
        .map_err(|err| anyhow::anyhow!("encode chess input: {err}"))?;
    Ok(output.to_vec())
}

fn framed(header: usize, data: &[u8]) -> Vec<u8> {
    // These IO-only apps skip this opaque prefix. No chain-state claim is made.
    let mut input = vec![0; header];
    input.extend_from_slice(data);
    input
}

fn cases(header: usize) -> Result<Vec<Case>> {
    let mate = board(MATE_FEN, "Qf7")?;
    let mut invalid_offset = mate.clone();
    invalid_offset[..32].fill(0xff);
    let mut cases = Vec::new();
    for (name, body, expected, standard_proof) in [
        (
            "chess-checkmate",
            mate.clone(),
            Expected::Success(Vec::new()),
            true,
        ),
        (
            "chess-fools-mate",
            board(
                "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2",
                "Qh4",
            )?,
            Expected::Success(Vec::new()),
            false,
        ),
        (
            "chess-legal-non-mating-move",
            board(INITIAL_FEN, "e4")?,
            Expected::Panic("not a checkmate"),
            true,
        ),
        (
            "chess-illegal-move",
            board(INITIAL_FEN, "Qh5")?,
            Expected::Panic("not a checkmate"),
            false,
        ),
        (
            "chess-invalid-fen",
            board("not-a-fen", "Qf7")?,
            Expected::Panic("not a checkmate"),
            false,
        ),
        (
            "chess-malformed-abi",
            vec![0; 32],
            Expected::Panic("malformed input"),
            true,
        ),
        (
            "chess-overflowing-abi-offset",
            invalid_offset,
            Expected::Panic("malformed input"),
            false,
        ),
        (
            "chess-truncated-abi",
            mate[..mate.len() - 32].to_vec(),
            Expected::Panic("malformed input"),
            false,
        ),
    ] {
        cases.push(Case {
            name: name.into(),
            app: "chess",
            input: framed(header, &body),
            fuel: FUEL,
            expected,
            standard_proof,
        });
    }
    cases.push(Case {
        name: "chess-short-context-header".into(),
        app: "chess",
        input: vec![0; header - 1],
        fuel: FUEL,
        expected: Expected::HostError(ExitCode::InputOutputOutOfBounds),
        standard_proof: false,
    });
    cases.push(Case {
        name: "chess-out-of-fuel".into(),
        app: "chess",
        input: framed(header, &mate),
        fuel: 1,
        expected: Expected::OutOfFuel,
        standard_proof: false,
    });
    for app in ["sha256", "keccak"] {
        for (label, data, standard_proof) in [
            ("empty", Vec::new(), false),
            (
                "multiblock",
                (0..257).map(|i| (i * 17 + 3) as u8).collect(),
                true,
            ),
        ] {
            let digest = if app == "sha256" {
                Sha256::digest(&data).to_vec()
            } else {
                keccak(&data).to_vec()
            };
            cases.push(Case {
                name: format!("{app}-{label}"),
                app,
                input: framed(header, &data),
                fuel: FUEL,
                expected: Expected::Success(digest),
                standard_proof,
            });
        }
    }
    Ok(cases)
}

fn check_expected(outcome: &FluentOutcome, expected: &Expected) -> Result<()> {
    match expected {
        Expected::Success(bytes) => {
            ensure!(
                outcome.exit_code == ExitCode::Ok as i32 && outcome.execution.trap.is_none(),
                "unexpected application failure: {outcome:?}"
            );
            ensure!(&outcome.output == bytes, "incorrect application output");
        }
        Expected::Panic(message) => {
            ensure!(
                outcome.exit_code == ExitCode::Panic as i32
                    && outcome.execution.trap == Some(TrapCode::ExecutionHalted as u8),
                "expected a proved SDK panic: {outcome:?}"
            );
            ensure!(
                outcome.output.starts_with(&keccak(b"Error(string)")[..4]),
                "missing SDK Error(string) output"
            );
            let data = Bytes::copy_from_slice(&outcome.output[4..]);
            ensure!(
                SolidityABI::<String>::decode(&data, 0)
                    .map_err(|err| anyhow::anyhow!("decode SDK panic: {err}"))?
                    == *message,
                "incorrect SDK panic message"
            );
        }
        Expected::HostError(code) => {
            ensure!(
                outcome.exit_code == *code as i32
                    && outcome.execution.trap == Some(TrapCode::ExecutionHalted as u8),
                "wrong host error: {outcome:?}"
            );
            ensure!(outcome.output.is_empty(), "unexpected error output");
        }
        Expected::OutOfFuel => {
            ensure!(
                outcome.execution.trap == Some(TrapCode::OutOfFuel as u8),
                "expected out-of-fuel: {outcome:?}"
            );
            ensure!(
                outcome.exit_code == 0 && outcome.output.is_empty(),
                "unexpected out-of-fuel output"
            );
        }
    }
    Ok(())
}

fn save(path: &Path, value: &Value) -> Result<()> {
    fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}

fn verify_process(
    cli: &Path,
    wasm: &Path,
    fuel: u64,
    context: &Path,
    receipt: &Path,
) -> Result<std::process::Output> {
    Ok(Command::new(cli)
        .current_dir(ROOT)
        .arg("verify-fluent")
        .arg(wasm)
        .arg("main")
        .arg(fuel.to_string())
        .arg(context)
        .arg(receipt)
        .output()?)
}

pub fn run(output: &Path, cli: &Path, full: bool, app: Option<&str>) -> Result<Value> {
    ensure!(
        matches!(app, None | Some("chess" | "sha256" | "keccak" | "hashes")),
        "unknown app; expected chess, sha256, keccak or hashes"
    );
    fs::create_dir_all(output)?;
    let output = fs::canonicalize(output)?;
    let built = Command::new("python3")
        .current_dir(ROOT)
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("build.py"))
        .arg("--output-dir")
        .arg(output.join("wasm"))
        .output()?;
    ensure!(
        built.status.success(),
        "guest Wasm build failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    let source: Value = serde_json::from_slice(&built.stdout)?;
    let header = usize::try_from(
        source["shared_context_header_bytes"]
            .as_u64()
            .context("missing context header size")?,
    )?;
    ensure!(header > 0 && header <= 4096, "unexpected SDK header size");
    let mut apps = BTreeMap::new();
    for app in ["chess", "sha256", "keccak"] {
        let path = PathBuf::from(
            source["apps"][app]["wasm"]
                .as_str()
                .context("missing Wasm path")?,
        );
        let bytes = fs::read(&path)?;
        ensure!(bytes.starts_with(b"\0asm"), "expected binary Wasm");
        let mut imports = Vec::new();
        for payload in wasmparser::Parser::new(0).parse_all(&bytes) {
            if let wasmparser::Payload::ImportSection(section) = payload? {
                for import in section.into_imports() {
                    let import = import?;
                    ensure!(
                        import.module == "fluentbase_v1preview",
                        "unexpected import module"
                    );
                    imports.push(import.name.to_owned());
                }
            }
        }
        apps.insert(app, (path, bytes, imports));
    }
    let mut prover = FluentProver::new()?;
    let mut report = json!({"schema":"rwasm-openvm/apps/v2", "source":source, "full_proof_matrix":full, "timings_are_isolated_benchmarks":false, "keygen_ms":prover.keygen_ms(), "complete":false, "cases":[]});
    let report_path = output.join("report.json");
    save(&report_path, &report)?;
    let cases: Vec<_> = cases(header)?
        .into_iter()
        .filter(|case| match app {
            None => true,
            Some("hashes") => matches!(case.app, "sha256" | "keccak"),
            Some(selected) => case.app == selected,
        })
        .collect();
    let expected_proofs = cases
        .iter()
        .filter(|case| full || case.standard_proof)
        .count();
    report["app"] = json!(app);
    for case in cases {
        eprintln!("{}: canonical/native execution", case.name);
        let (wasm_path, wasm, imports) = &apps[case.app];
        let context = FluentContext {
            input: case.input.clone(),
            return_data: Vec::new(),
            state: 0,
            max_output_bytes: 4096,
        };
        let program = RwasmProgram::compile_fluent(wasm, "main", context.clone())
            .with_context(|| case.name.clone())?;
        let started = Instant::now();
        let (expected, memory) = program.execute_fluent_reference_with_memory(&[], case.fuel)?;
        check_expected(&expected, &case.expected).with_context(|| case.name.clone())?;
        let (actual, native_memory) = prover.execute_with_memory(&program, &[], case.fuel)?;
        ensure!(
            actual == expected,
            "{}: native/canonical outcome mismatch",
            case.name
        );
        ensure!(
            native_memory == memory,
            "{}: native/canonical full memory mismatch",
            case.name
        );
        let execution_ms = started.elapsed().as_secs_f64() * 1000.0;
        let dir = output.join(&case.name);
        fs::create_dir_all(&dir)?;
        let context_path = dir.join("context.json");
        fs::write(&context_path, serde_json::to_vec(&context)?)?;
        let mut row = json!({"name":case.name,"app":case.app,"outcome":expected,"imports":imports,"differential_execution_ms":execution_ms,"canonical_memory_bytes":memory.len(),"full_memory_matched":true,"proof_generated":false});
        if full || case.standard_proof {
            eprintln!(
                "{}: real STARK proof and fresh-process verification",
                case.name
            );
            let (receipt, metrics) = prover.prove(&program, &[], case.fuel)?;
            ensure!(
                !receipt.proof.per_segment.is_empty(),
                "missing STARK segments"
            );
            ensure!(
                receipt.outcome == expected,
                "{}: proof/canonical mismatch",
                case.name
            );
            let receipt_path = dir.join("receipt.bin");
            fs::write(&receipt_path, receipt.to_bytes()?)?;
            let decoded = FluentReceipt::from_bytes(&fs::read(&receipt_path)?)?;
            ensure!(
                prover.verify(&program, &[], case.fuel, &decoded)? == expected,
                "receipt roundtrip mismatch"
            );
            let verified = verify_process(cli, wasm_path, case.fuel, &context_path, &receipt_path)?;
            ensure!(
                verified.status.success(),
                "fresh verification failed: {}",
                String::from_utf8_lossy(&verified.stderr)
            );
            let verification: Value = serde_json::from_slice(&verified.stdout)?;
            ensure!(
                verification["verified"] == true
                    && verification["outcome"] == serde_json::to_value(&expected)?,
                "fresh verifier outcome mismatch"
            );
            // Bind the board/hash input even when a successful chess app returns no bytes.
            let mut changed = context.clone();
            if changed.input.len() > header {
                changed.input[header] ^= 1;
            } else {
                changed.input.push(1);
            }
            let changed_context = dir.join("changed-context.json");
            fs::write(&changed_context, serde_json::to_vec(&changed)?)?;
            ensure!(
                !verify_process(cli, wasm_path, case.fuel, &changed_context, &receipt_path)?
                    .status
                    .success(),
                "changed input accepted"
            );
            let mut forged = decoded.clone();
            forged.outcome.exit_code ^= 1;
            ensure!(
                prover.verify(&program, &[], case.fuel, &forged).is_err(),
                "changed exit accepted"
            );
            forged = decoded;
            forged.outcome.output.push(1);
            ensure!(
                prover.verify(&program, &[], case.fuel, &forged).is_err(),
                "changed output accepted"
            );
            let mut changed_code = wasm.clone();
            // Change a data literal while keeping the Wasm valid, so code binding is tested.
            if let Some(at) = changed_code
                .windows(b"not a checkmate".len())
                .position(|x| x == b"not a checkmate")
            {
                changed_code[at] ^= 1;
                let changed_program =
                    RwasmProgram::compile_fluent(&changed_code, "main", context.clone())?;
                ensure!(
                    prover
                        .verify(&changed_program, &[], case.fuel, &receipt)
                        .is_err(),
                    "changed code accepted"
                );
                row["changed_code_rejected"] = json!(true);
            }
            ensure!(
                case.app != "chess" || row["changed_code_rejected"] == true,
                "missing chess code-binding check"
            );
            row["proof_generated"] = json!(true);
            row["verified_in_separate_process"] = json!(true);
            row["changed_input_rejected"] = json!(true);
            row["changed_exit_rejected"] = json!(true);
            row["changed_output_rejected"] = json!(true);
            row["metrics"] = serde_json::to_value(metrics)?;
            row["verification_ms"] = verification["verification_ms"].clone();
            save(&dir.join("verification.json"), &verification)?;
        }
        report["cases"].as_array_mut().unwrap().push(row);
        save(&report_path, &report)?;
    }
    let proofs = report["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["proof_generated"] == true)
        .count();
    ensure!(
        proofs == expected_proofs,
        "incomplete application proof coverage"
    );
    report["proof_cases"] = json!(proofs);
    report["complete"] = json!(true);
    save(&report_path, &report)?;
    Ok(report)
}
