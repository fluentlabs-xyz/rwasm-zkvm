use anyhow::{ensure, Result};
use rwasm_openvm::{
    ModuleCatalog, StatelessLimits, StatelessProver, StatelessReceipt, StatelessRequest,
};
use std::{env, fs, path::PathBuf, time::Instant};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    let command = args.get(1).map(String::as_str).unwrap_or("prove");
    let directory = PathBuf::from(
        args.get(2)
            .map(String::as_str)
            .unwrap_or("artifacts/nested-exec"),
    );
    let mut catalog = ModuleCatalog::default();
    let a = wat::parse_str(include_str!("../a.wat"))?;
    let b = wat::parse_str(include_str!("../b.wat"))?;
    let c = wat::parse_str(include_str!("../c.wat"))?;
    let a_hash = catalog.insert(&a, &[(0, "main")])?;
    let b_hash = catalog.insert(&b, &[(1, "main")])?;
    let c_hash = catalog.insert(&c, &[(2, "main")])?;
    let mut input = Vec::from(b_hash);
    input.extend(c_hash);
    input.extend(19u32.to_le_bytes());
    let request = StatelessRequest {
        code_hash: a_hash,
        input,
        state: 0,
        fuel_limit: 200_000,
    };
    let mut prover = StatelessProver::new(catalog, StatelessLimits::default())?;
    if command == "prove" {
        fs::create_dir_all(&directory)?;
        for (name, bytes) in [("a.wasm", &a), ("b.wasm", &b), ("c.wasm", &c)] {
            fs::write(directory.join(name), bytes)?;
        }
        let start = Instant::now();
        let (bundle, metrics) = prover.prove(&request)?;
        fs::write(directory.join("bundle.proof"), bundle.to_bytes()?)?;
        for (name, metric) in ["A", "B", "C"].iter().zip(metrics) {
            println!(
                "{name}: real STARK proof, {:.1} ms, {} bytes",
                metric.proving_ms, metric.receipt_bytes
            );
        }
        println!("A → B → C proved in {:.3}s", start.elapsed().as_secs_f64());
    } else {
        ensure!(
            command == "verify",
            "usage: nested-exec prove|verify [directory]"
        );
    }
    let bundle = StatelessReceipt::from_bytes(&fs::read(directory.join("bundle.proof"))?)?;
    let start = Instant::now();
    let outcome = prover.verify(&request, &bundle)?;
    ensure!(
        outcome.output == 42u32.to_le_bytes() && outcome.execution.trap.is_none(),
        "unexpected root result"
    );
    println!(
        "Verified {} frame proofs in {:.3}s: A → B → C, input 19, root output 42, root fuel consumed {}",
        bundle.frames.len(),
        start.elapsed().as_secs_f64(),
        outcome.execution.fuel_consumed
    );
    Ok(())
}
