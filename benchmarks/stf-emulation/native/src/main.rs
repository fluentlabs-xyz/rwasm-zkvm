use anyhow::{ensure, Result};
use rwasm_openvm::ContinuationProver;
use rwasm_stf::{ContinuationStfProver, ContinuationStfReceipt, Policy};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf, time::Instant};
use stf_emulation::{Frame, Input, Output, Program};
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 3,
        "usage: stf-native-comparison <prepare|prove|verify> <kernel.elf> <output-dir>"
    );
    let dir = PathBuf::from(&args[2]);
    fs::create_dir_all(&dir)?;
    let (catalog, mut request, mut initial) = shared_state::fixture()?;
    let input = Input {
        transaction: [0x51; 32],
        request: rwasm_stf_types::Request {
            code_hash: request.app.code_hash,
            input: request.app.input.clone(),
            state: request.app.state,
            fuel_limit: request.app.fuel_limit,
        },
        context: request.context,
        policy: Policy::default(),
        initial: initial.clone(),
    };
    if args[0] == "prepare" {
        let compiler = ContinuationProver::new(Default::default())?;
        let mut entries = vec![];
        let mut programs = vec![];
        let modules = shared_state::modules()?;
        for (i, wasm) in modules.into_iter().enumerate() {
            let mut cat = rwasm_openvm::ModuleCatalog::default();
            let hash = cat.insert(&wasm, &[(i as u32, "main")])?;
            let mut r = request.app.clone();
            r.code_hash = hash;
            r.state = i as u32;
            let bytes = compiler.compile(&cat, &r)?.canonical_module_bytes();
            fs::write(dir.join(format!("{i}.rwasm")), &bytes)?;
            fs::write(dir.join(format!("{i}.wasm")), &wasm)?;
            entries.push(json!({"code_hash":hash,"selector":i,"rwasm_sha256":format!("{:x}",Sha256::digest(&bytes)),"wasm_sha256":format!("{:x}",Sha256::digest(&wasm))}));
            programs.push(Program {
                code_hash: hash,
                selector: i as u32,
                module: rwasm::RwasmModule::new_checked_exact(&bytes)?,
            });
        }
        let expected =
            stf_emulation::execute(programs, input.clone()).map_err(anyhow::Error::msg)?;
        ensure!(
            expected.outcome.output == 4u32.to_le_bytes()
                && expected.frames.len() == 3
                && expected.frames.iter().map(|f| f.calls.len()).sum::<usize>() == 10,
            "emulation fixture failed"
        );
        fs::write(dir.join("input.json"), serde_json::to_vec_pretty(&input)?)?;
        fs::write(
            dir.join("programs.json"),
            serde_json::to_vec_pretty(&entries)?,
        )?;
        fs::write(
            dir.join("expected.json"),
            serde_json::to_vec_pretty(&expected)?,
        )?;
        fs::write(dir.join("expected.digest"), expected.digest())?;
        println!("Prepared three canonical modules and validated actual nested execution");
        return Ok(());
    }
    let input: Input = serde_json::from_slice(&fs::read(dir.join("input.json"))?)?;
    request.app = rwasm_openvm::StatelessRequest {
        code_hash: input.request.code_hash,
        input: input.request.input.clone(),
        state: input.request.state,
        fuel_limit: input.request.fuel_limit,
    };
    request.context = input.context;
    request.initial_state = input.initial.root();
    initial = input.initial.clone();
    let elf = fs::read(&args[1])?;
    let start = Instant::now();
    let mut prover = ContinuationStfProver::new(catalog, Default::default(), input.policy, &elf)?;
    let setup_ms = start.elapsed().as_secs_f64() * 1000.;
    let started = Instant::now();
    let (receipt, snapshot, metrics) = if args[0] == "prove" {
        let (receipt, state, metrics) = prover.prove(input.transaction, &request, &initial)?;
        (receipt, Some(state), Some(metrics))
    } else {
        ensure!(args[0] == "verify", "unknown mode");
        (
            ContinuationStfReceipt::from_bytes(&fs::read(dir.join("openvm.proof"))?)?,
            None,
            None,
        )
    };
    let operation_ms = started.elapsed().as_secs_f64() * 1000.;
    let verify = Instant::now();
    prover.verify(input.transaction, &request, &receipt)?;
    let verification_ms = verify.elapsed().as_secs_f64() * 1000.;
    let projection = Output {
        transaction: input.transaction,
        request: input.request,
        context: input.context,
        policy: input.policy,
        initial_state: initial.root(),
        final_state: receipt.final_state,
        snapshot: snapshot.unwrap_or_else(|| {
            serde_json::from_slice::<Output>(&fs::read(dir.join("expected.json")).unwrap())
                .unwrap()
                .snapshot
        }),
        outcome: receipt.outcome.clone(),
        frames: receipt
            .manifest
            .frames
            .iter()
            .map(|f| Frame {
                request: f.request.clone(),
                outcome: f.outcome.clone(),
                calls: f.calls.clone(),
            })
            .collect(),
    };
    ensure!(
        projection.snapshot.root() == receipt.final_state,
        "final snapshot is not authenticated"
    );
    let expected: Output = serde_json::from_slice(&fs::read(dir.join("expected.json"))?)?;
    ensure!(
        projection == expected,
        "native authenticated trace differs from emulated execution"
    );
    if args[0] == "prove" {
        fs::write(dir.join("openvm.proof"), receipt.to_bytes()?)?;
        fs::write(
            dir.join("openvm-projection.json"),
            serde_json::to_vec_pretty(&projection)?,
        )?;
    }
    let report = json!({"backend":"openvm-native-aggregated","mode":args[0],"setup_ms":setup_ms,"operation_ms":operation_ms,"verification_ms":verification_ms,"metrics":metrics,"receipt_bytes":fs::metadata(dir.join("openvm.proof"))?.len(),"digest":projection.digest(),"trace_matches":true});
    fs::write(
        dir.join(format!("openvm-{}.json", args[0])),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", report);
    Ok(())
}
