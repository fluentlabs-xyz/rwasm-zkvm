use anyhow::{ensure, Result};
use rwasm_stf::{ContinuationStfProver, ContinuationStfReceipt, Policy, StfProver, StfReceipt};
use std::{env, fs, path::PathBuf, time::Instant};
fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    let command = args.get(1).map(String::as_str).unwrap_or("prove");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let directory = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("artifacts/stf"));
    if command == "prove-continuations" || command == "verify-continuations" {
        return continuations(command, directory);
    }
    let elf = fs::read(directory.join("kernel.elf"))?;
    let (catalog, request, initial) = shared_state::fixture()?;
    eprintln!("Constructing app and recursive STF verifier profiles...");
    let start = Instant::now();
    let mut prover = StfProver::new(catalog, Default::default(), Policy::default(), &elf)?;
    eprintln!("Profiles ready in {:.2}s", start.elapsed().as_secs_f64());
    if command == "prove" {
        for (name, wasm) in ["a.wasm", "b.wasm", "c.wasm"]
            .iter()
            .zip(shared_state::modules()?)
        {
            fs::write(directory.join(name), wasm)?;
        }
        let (receipt, state, metrics) = prover.prove(&request, &initial)?;
        fs::write(directory.join("transition.proof"), receipt.to_bytes()?)?;
        fs::write(
            directory.join("metrics.json"),
            serde_json::to_vec_pretty(&metrics)?,
        )?;
        ensure!(
            state.cells.len() == 1 && state.cells[0].value[0] == 4,
            "incorrect final shared state"
        );
        println!("A wrote 1; B saw 1 and wrote 2; C saw 2, wrote 3 and reverted; B saw 2 and wrote 4; A saw 4.");
        println!(
            "{} native app proofs recursively verified by the STF proof.",
            metrics.applications.len()
        );
    } else {
        ensure!(
            command == "verify",
            "usage: shared-state prove|verify [artifact directory]"
        );
    }
    let receipt = StfReceipt::from_bytes(&fs::read(directory.join("transition.proof"))?)?;
    let statement = prover.verify(&request, &receipt)?;
    ensure!(
        statement.outcome.output == 4u32.to_le_bytes() && statement.outcome.trap.is_none(),
        "incorrect root result"
    );
    println!(
        "Verified recursive shared-state transition; output 4; final state root {:?}",
        statement.final_state
    );
    Ok(())
}

fn continuations(command: &str, directory: PathBuf) -> Result<()> {
    let elf = fs::read(directory.join("continuation.elf"))?;
    let (catalog, request, initial) = shared_state::fixture()?;
    // An outer transaction executor supplies a unique transaction identifier.
    let transaction = [0x51; 32];
    let mut prover =
        ContinuationStfProver::new(catalog, Default::default(), Policy::default(), &elf)?;
    if command == "prove-continuations" {
        let (receipt, state, metrics) = prover.prove(transaction, &request, &initial)?;
        ensure!(
            state.cells.len() == 1 && state.cells[0].value[0] == 4,
            "incorrect final state"
        );
        fs::write(directory.join("continuations.proof"), receipt.to_bytes()?)?;
        fs::write(
            directory.join("continuations-metrics.json"),
            serde_json::to_vec_pretty(&metrics)?,
        )?;
        println!(
            "{} authenticated fragments across {} apps; one recursive STF proof",
            metrics.fragments, metrics.frames
        );
    }
    let receipt =
        ContinuationStfReceipt::from_bytes(&fs::read(directory.join("continuations.proof"))?)?;
    let statement = prover.verify(transaction, &request, &receipt)?;
    ensure!(
        statement.transition.outcome.output == 4u32.to_le_bytes(),
        "incorrect root result"
    );
    println!("Verified A → B → C interruptions, root resumes, shared storage and child rollback; output 4.");
    Ok(())
}
