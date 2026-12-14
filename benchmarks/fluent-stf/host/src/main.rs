//! Full offline Fluent block execution with opt-in native OpenVM contract frames.
use anyhow::{ensure, Result};
use fluent_openvm_stf_bench::RecordingExecutor;
use fluent_stf_benchmarks::{fixture::Fixture, shared};
use std::{cell::RefCell, env, fs, path::Path, rc::Rc, time::Instant};
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 3,
        "usage: fluent-openvm-stf-bench <canonical|native> <fixture-dir> <report.json>"
    );
    ensure!(!Path::new(&args[2]).exists(), "report exists");
    let fixture = Fixture::load(Path::new(&args[1]))?;
    let setup_start = Instant::now();
    let runtime = Rc::new(RefCell::new(RecordingExecutor::new()?));
    let setup_ms = setup_start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let input = shared::decode(&fixture.bytes)?;
    let result = match args[0].as_str() {
        "canonical" => shared::execute(input),
        "native" => fluentbase_runtime::with_executor(runtime.clone(), || shared::execute(input)),
        _ => anyhow::bail!("unknown backend"),
    };
    let execution_ms = start.elapsed().as_secs_f64() * 1000.;
    if let Some(error) = runtime.borrow_mut().inner.take_error() {
        anyhow::bail!("native runtime: {error}");
    }
    let (header, bridge) = result?;
    fixture.expected.check(&header, &bridge)?;
    let runtime = runtime.borrow();
    let report = serde_json::json!({"backend":args[0],"scope":"full-core-fluent-stf","fixture":fixture.expected.name,"input_sha256":fixture.expected.input_sha256,"execution_ms":execution_ms,"setup_ms":setup_ms,"native_invocations":runtime.inner.invocations,"native_interruptions":runtime.inner.interruptions,"native_resumptions":runtime.inner.resumptions,"public_values":hex::encode(shared::public_values(&header,&bridge)),"expected_output_matches":true,"proof_generated":false});
    if args[0] == "native" {
        let mut path = std::path::PathBuf::from(&args[2]);
        path.set_extension("discovery");
        fs::write(path, postcard::to_allocvec(&runtime.discovery())?)?;
    }
    fs::write(&args[2], serde_json::to_vec_pretty(&report)?)?;
    println!("{report}");
    Ok(())
}
