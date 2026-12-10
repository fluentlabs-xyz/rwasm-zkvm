use anyhow::{ensure, Result};
use rwasm_stf::{UnifiedBlockProver, UnifiedBlockReceipt, UnifiedHashing};
use rwasm_stf_types::unified::{transition_block, Transaction};
use serde_json::json;
use std::{env, fs, path::PathBuf, time::Instant};
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(args.len() >= 3, "usage: block-example <execute|profile|prove|verify> <kernel.elf> <out-dir> [transactions] [trace-MiB] [--software-sha256]");
    let out = PathBuf::from(&args[2]);
    fs::create_dir_all(&out)?;
    let count: usize = args
        .get(3)
        .filter(|s| !s.starts_with("--"))
        .map_or(Ok(1), |s| s.parse())?;
    ensure!((1..=16).contains(&count), "transaction count must be 1..16");
    let trace = args
        .get(4)
        .filter(|s| !s.starts_with("--"))
        .map(|s| s.parse::<usize>())
        .transpose()?
        .map(|v| v * 1024 * 1024);
    let scaled = args
        .iter()
        .position(|s| s == "--scaled")
        .map(|i| -> Result<(u32, u32)> {
            Ok((
                args.get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("missing rounds"))?
                    .parse()?,
                args.get(i + 2)
                    .ok_or_else(|| anyhow::anyhow!("missing slots"))?
                    .parse()?,
            ))
        })
        .transpose()?;
    let (catalog, request, initial) = match scaled {
        Some((rounds, slots)) => shared_state::scaled::fixture(rounds, slots)?,
        None => shared_state::fixture()?,
    };
    let transactions = (0..count)
        .map(|i| Transaction {
            id: {
                let mut id = [0x51; 32];
                for (dst, byte) in id[..8].iter_mut().zip((i as u64).to_le_bytes()) {
                    *dst ^= byte;
                }
                id
            },
            request: rwasm_stf_types::Request {
                code_hash: request.app.code_hash,
                input: request.app.input.clone(),
                state: request.app.state,
                fuel_limit: request.app.fuel_limit,
            },
            context: request.context,
        })
        .collect::<Vec<_>>();
    let block = [0x42; 32];
    let start = Instant::now();
    let hashing = if args.iter().any(|s| s == "--software-sha256") {
        UnifiedHashing::SoftwareSha256
    } else {
        UnifiedHashing::NativeSha256
    };
    let prover = UnifiedBlockProver::with_hashing(
        catalog,
        Default::default(),
        Default::default(),
        &fs::read(&args[1])?,
        trace,
        hashing,
    )?;
    let setup_ms = start.elapsed().as_secs_f64() * 1000.;
    let started = Instant::now();
    let mut metrics = None;
    let operation_ms;
    let statement = match args[0].as_str() {
        "execute" | "profile" => {
            let input = prover.prepare(block, &transactions, &initial)?;
            fs::write(out.join("input.json"), serde_json::to_vec_pretty(&input)?)?;
            let (statement, snapshot) = transition_block(&input).map_err(anyhow::Error::msg)?;
            fs::write(
                out.join("snapshot.json"),
                serde_json::to_vec_pretty(&snapshot)?,
            )?;
            ensure!(
                prover.execute_prepared(&input)? == statement.digest(),
                "unified native execution mismatch"
            );
            fs::write(
                out.join("segments.json"),
                serde_json::to_vec_pretty(&prover.execution_segments(&input)?)?,
            )?;
            if args[0] == "profile" {
                fs::write(
                    out.join("instructions.json"),
                    serde_json::to_vec_pretty(&prover.execution_profile(&input)?)?,
                )?;
            }
            operation_ms = started.elapsed().as_secs_f64() * 1000.;
            statement
        }
        "prove" => {
            let (receipt, snapshot, report) = prover.prove(block, &transactions, &initial)?;
            ensure!(receipt.statement.final_state == snapshot.root());
            fs::write(
                out.join("snapshot.json"),
                serde_json::to_vec_pretty(&snapshot)?,
            )?;
            operation_ms = started.elapsed().as_secs_f64() * 1000.;
            fs::write(out.join("block.proof"), receipt.to_bytes()?)?;
            fs::write(
                out.join("input.json"),
                serde_json::to_vec_pretty(&receipt.input)?,
            )?;
            metrics = Some(report);
            receipt.statement
        }
        "verify" => {
            let receipt = UnifiedBlockReceipt::from_bytes(&fs::read(out.join("block.proof"))?)?;
            let statement = prover.verify(block, &transactions, initial.root(), &receipt)?;
            operation_ms = started.elapsed().as_secs_f64() * 1000.;
            statement
        }
        _ => anyhow::bail!("unknown mode"),
    };
    let report = json!({"mode":args[0],"transactions":count,"scaled":scaled,"setup_ms":setup_ms,"operation_ms":operation_ms,"metrics":metrics,"statement":statement,"verified":matches!(args[0].as_str(), "prove" | "verify"), "execution_only":matches!(args[0].as_str(), "execute" | "profile")});
    fs::write(
        out.join(format!("{}.json", args[0])),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", report);
    Ok(())
}
