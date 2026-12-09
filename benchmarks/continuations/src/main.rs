use anyhow::{ensure, Result};
use rwasm_stf::{ContinuationStfProver, ContinuationStfReceipt, Policy, StfProver, StfReceipt};
use serde_json::json;
use std::{env, fs, path::PathBuf, time::Instant};
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    let mode = args.get(1).expect("mode");
    let artifacts = PathBuf::from(args.get(2).expect("kernel directory"));
    let output = PathBuf::from(args.get(3).expect("output directory"));
    fs::create_dir_all(&output)?;
    let (catalog, expected, initial) = shared_state::fixture()?;
    let continuation = mode.contains("continuation");
    let verify_only = mode.starts_with("verify");
    let kernel = fs::read(artifacts.join(if continuation {
        "continuation.elf"
    } else {
        "kernel.elf"
    }))?;
    let transaction = [0x51; 32];
    let total = Instant::now();
    let setup = Instant::now();
    let (setup_ms, report) = if continuation {
        let mut prover =
            ContinuationStfProver::new(catalog, Default::default(), Policy::default(), &kernel)?;
        let setup_ms = ms(setup);
        if verify_only {
            let receipt =
                ContinuationStfReceipt::from_bytes(&fs::read(output.join("receipt.proof"))?)?;
            let verify = Instant::now();
            let statement = prover.verify(transaction, &expected, &receipt)?;
            let verify_ms = ms(verify);
            ensure!(
                statement.transition.outcome.output == 4u32.to_le_bytes(),
                "wrong output"
            );
            (setup_ms, json!({"verify_api_ms":verify_ms,"output_u32":4}))
        } else {
            let prove = Instant::now();
            let (receipt, state, metrics) = prover.prove(transaction, &expected, &initial)?;
            let prove_ms = ms(prove);
            ensure!(
                state.cells.len() == 1
                    && state.cells[0].value[0] == 4
                    && receipt.outcome.output == 4u32.to_le_bytes(),
                "wrong state/output"
            );
            let bytes = receipt.to_bytes()?;
            fs::write(output.join("receipt.proof"), &bytes)?;
            let manifest = &receipt.manifest;
            (
                setup_ms,
                json!({"prove_api_ms":prove_ms,"metrics":metrics,"receipt_bytes":bytes.len(),"frames":manifest.frames.len(),"exec_calls":manifest.frames.iter().map(|f|f.calls.len()).sum::<usize>(),"output_u32":4,"final_state":state,"manifest":manifest}),
            )
        }
    } else {
        let mut prover = StfProver::new(catalog, Default::default(), Policy::default(), &kernel)?;
        let setup_ms = ms(setup);
        if verify_only {
            let receipt = StfReceipt::from_bytes(&fs::read(output.join("receipt.proof"))?)?;
            let verify = Instant::now();
            let statement = prover.verify(&expected, &receipt)?;
            let verify_ms = ms(verify);
            ensure!(
                statement.outcome.output == 4u32.to_le_bytes(),
                "wrong output"
            );
            (setup_ms, json!({"verify_api_ms":verify_ms,"output_u32":4}))
        } else {
            let prove = Instant::now();
            let (receipt, state, metrics) = prover.prove(&expected, &initial)?;
            let prove_ms = ms(prove);
            ensure!(
                state.cells.len() == 1
                    && state.cells[0].value[0] == 4
                    && receipt.outcome.output == 4u32.to_le_bytes(),
                "wrong state/output"
            );
            let bytes = receipt.to_bytes()?;
            fs::write(output.join("receipt.proof"), &bytes)?;
            let manifest = &receipt.manifest;
            (
                setup_ms,
                json!({"prove_api_ms":prove_ms,"metrics":metrics,"receipt_bytes":bytes.len(),"frames":manifest.frames.len(),"exec_calls":manifest.frames.iter().map(|f|f.calls.len()).sum::<usize>(),"output_u32":4,"final_state":state,"manifest":manifest}),
            )
        }
    };
    let result = json!({"mode":mode,"setup_ms":setup_ms,"operation":report,"setup_and_operation_ms":ms(total),"rayon_num_threads":env::var("RAYON_NUM_THREADS").ok(),"security":"OpenVM production 100-bit app parameters, log trace height 20"});
    let filename = if verify_only {
        "verification.json"
    } else {
        "run.json"
    };
    fs::write(output.join(filename), serde_json::to_vec_pretty(&result)?)?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}
