use anyhow::{ensure, Result};
use rwasm_openvm::ContinuationProver;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};
use stf_emulation::{Input, Program};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 3,
        "usage: prepare-scaled <rounds> <slots> <out-dir>"
    );
    let rounds: u32 = args[0].parse()?;
    let slots: u32 = args[1].parse()?;
    let dir = PathBuf::from(&args[2]);
    fs::create_dir_all(&dir)?;
    let (catalog, request, initial) = shared_state::scaled::fixture(rounds, slots)?;
    let compiler = ContinuationProver::new(Default::default())?;
    let mut programs = Vec::new();
    let mut entries = Vec::new();
    for (i, wasm) in shared_state::scaled::modules(false)?.iter().enumerate() {
        let mut r = request.app.clone();
        r.code_hash = rwasm_stf_types::keccak(wasm);
        r.state = i as u32;
        let bytes = compiler.compile(&catalog, &r)?.canonical_module_bytes();
        fs::write(dir.join(format!("{i}.rwasm")), &bytes)?;
        fs::write(dir.join(format!("{i}.wasm")), wasm)?;
        entries.push(json!({"code_hash":r.code_hash,"selector":i,"rwasm_sha256":format!("{:x}",Sha256::digest(&bytes)),"wasm_sha256":format!("{:x}",Sha256::digest(wasm))}));
        programs.push(Program {
            code_hash: r.code_hash,
            selector: i as u32,
            module: rwasm::RwasmModule::new_checked_exact(&bytes)?,
        });
    }
    let input = Input {
        transaction: [0x51; 32],
        request: rwasm_stf_types::Request {
            code_hash: request.app.code_hash,
            input: request.app.input,
            state: 0,
            fuel_limit: request.app.fuel_limit,
        },
        context: request.context,
        policy: Default::default(),
        initial,
    };
    let expected = stf_emulation::execute(programs, input.clone()).map_err(anyhow::Error::msg)?;
    ensure!(
        expected.outcome.output == shared_state::scaled::output(rounds, slots)
            && expected.frames.len() == 3
            && expected.frames.iter().map(|f| f.calls.len()).sum::<usize>()
                == 8 * slots as usize + 2,
        "scaled workload did not execute correctly"
    );
    let d = u32::from_le_bytes(expected.outcome.output[12..16].try_into()?);
    ensure!(expected.snapshot.cells.len() == slots as usize);
    for (i, cell) in expected.snapshot.cells.iter().enumerate() {
        let mut value = [0; 32];
        value[..4].copy_from_slice(&(d ^ i as u32).to_le_bytes());
        ensure!(cell.value == value, "incorrect final storage");
    }
    fs::write(dir.join("input.json"), serde_json::to_vec_pretty(&input)?)?;
    fs::write(
        dir.join("expected.json"),
        serde_json::to_vec_pretty(&expected)?,
    )?;
    fs::write(dir.join("expected.digest"), expected.digest())?;
    fs::write(
        dir.join("programs.json"),
        serde_json::to_vec_pretty(&entries)?,
    )?;
    fs::write(
        dir.join("workload.json"),
        serde_json::to_vec_pretty(
            &json!({"rounds_per_frame":rounds,"total_mix_rounds":rounds*3,"storage_slots":slots,"frames":3,"interruptions":8*slots+2,"storage_reads":4*slots,"storage_writes":4*slots,"child_reverts":1,"fuel_limit":input.request.fuel_limit}),
        )?,
    )?;
    println!(
        "Prepared {rounds} rounds/frame, {slots} slots, {} interruptions",
        8 * slots + 2
    );
    Ok(())
}
