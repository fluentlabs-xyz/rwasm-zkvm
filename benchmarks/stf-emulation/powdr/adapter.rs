//! STF benchmark entry/I/O adapter; powdr's compiler, AIRs and recursive prover are unchanged.
use std::{env, fs, io::Cursor, path::PathBuf, sync::Arc, time::Instant};

use crush_circuit::CrushCpuBuilder;
use crush_translation::instruction_builder as ib;
use eyre::{ContextCompat, Result, ensure};
use openvm_instructions::exe::VmExe;
use openvm_sdk::{
    GenericSdk, StdIn,
    config::{AggregationSystemParams, AppConfig},
};
use openvm_stark_backend::{
    codec::{Decode, Encode},
    p3_field::PrimeField32,
};
use openvm_stark_sdk::config::{
    app_params_with_100_bits_security, baby_bear_poseidon2::BabyBearPoseidon2CpuEngine,
};
use serde_json::json;
use wasmparser::{ExternalKind, Operator, Parser, Payload};

type F = openvm_stark_sdk::p3_baby_bear::BabyBear;
type Sdk = GenericSdk<BabyBearPoseidon2CpuEngine, CrushCpuBuilder>;

#[derive(serde::Deserialize)]
struct Invocation {
    input: Vec<u8>,
    digest: [u8; 32],
    #[serde(default)]
    engine: String,
}

fn cv<T, E: std::fmt::Display>(r: core::result::Result<T, E>) -> Result<T> {
    r.map_err(|e| eyre::eyre!("{e}"))
}

fn executable(wasm: &[u8], input: &[u8]) -> Result<VmExe<F>> {
    ensure!(input.len() <= 4096, "input capacity exceeded");
    let mut globals = Vec::new();
    let mut exports = std::collections::BTreeMap::new();
    for payload in Parser::new(0).parse_all(wasm) {
        match payload? {
            Payload::ImportSection(s) => ensure!(s.count() == 0, "guest must have no imports"),
            Payload::GlobalSection(s) => {
                for g in s {
                    globals.push(match g?.init_expr.get_operators_reader().read()? {
                        Operator::I32Const { value } => Some(value as u32),
                        _ => None,
                    });
                }
            }
            Payload::ExportSection(s) => {
                for e in s {
                    let e = e?;
                    if e.kind == ExternalKind::Global {
                        exports.insert(e.name, e.index as usize);
                    }
                }
            }
            _ => (),
        }
    }
    let address = |name| -> Result<u32> {
        let i = *exports.get(name).context("missing buffer export")?;
        globals
            .get(i)
            .copied()
            .flatten()
            .context("invalid buffer export")
    };
    let (module, functions) = super::load_wasm(wasm, false);
    let base = module
        .linear_memory_start()
        .context("missing linear memory")?;
    let input_address = base
        .checked_add(address("BENCH_INPUT")?)
        .context("input address overflow")?;
    let output_address = base
        .checked_add(address("BENCH_OUTPUT")?)
        .context("output address overflow")?;
    ensure!(
        input_address % 4 == 0 && output_address % 4 == 0,
        "unaligned buffers"
    );
    let mut exe =
        crush_translation::LinkedProgram::new(module, functions).program_with_entry_point("bench");
    let mut frame = vec![0; 4100];
    frame[..4].copy_from_slice(&(input.len() as u32).to_le_bytes());
    frame[4..4 + input.len()].copy_from_slice(input);
    for (i, b) in frame.into_iter().enumerate() {
        exe.init_memory.insert((2, input_address + i as u32), b);
    }
    // bench() has no return values, so upstream startup ends in HALT after CALL.
    // Publish the computed output using ordinary constrained Crush loads/stores.
    // Startup register 0 remains zero; register 1 is scratch after the callee returns.
    let code = &mut exe.program.instructions_and_debug_infos;
    let (halt, debug) = code.pop().flatten().context("missing startup halt")?;
    ensure!(halt == ib::halt(), "unexpected startup terminator");
    for i in 0..8 {
        code.push(Some((ib::loadw(1, 0, output_address + i * 4), None)));
        code.push(Some((ib::reveal_imm(1, 0, i as usize * 4), None)));
    }
    code.push(Some((halt, debug)));
    Ok(exe)
}

pub fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(2).collect();
    ensure!(
        args.len() == 3,
        "usage: powdr-wasm bench-stf <execute|prove|verify> <Wasm> <output-dir>"
    );
    let dir = PathBuf::from(&args[2]);
    let invocation: Invocation = serde_json::from_slice(&fs::read(dir.join("powdr-input.json"))?)?;
    let start = Instant::now();
    let exe = Arc::new(executable(&fs::read(&args[1])?, &invocation.input)?);
    let static_instructions = exe.program.instructions_and_debug_infos.len();
    let sdk = cv(Sdk::new_without_transpiler(
        AppConfig::new(
            crush_circuit::CrushConfig::with_public_values_and_segment_len(32, 1 << 20),
            app_params_with_100_bits_security(20),
        ),
        AggregationSystemParams::default(),
    ))?;
    let _ = sdk.app_vk();
    let _ = sdk.agg_vk();
    let setup_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut report = json!({"backend":"powdr-wasm-emulated-stf","version":"7c246ef25945140b629f5f03da6d4ba97977f53c","openvm_version":"v2.0.0-beta.2-powdr.1","proof_type":"compressed-recursive","device":"cpu","guest_isa":"wasm32","sha256":"software","outer_fuel_metering":false,"inner_fuel_metering":true,"autoprecompiles":0,"setup_ms":setup_ms,"digest":invocation.digest,"static_instructions":static_instructions});
    report["fuel_schedule"] = json!(invocation.engine);
    report["max_segment_trace_height"] = json!(1 << 20);
    if args[0] == "execute" {
        let start = Instant::now();
        let (values, segments) = cv(sdk.execute_metered(exe, StdIn::default()))?;
        ensure!(
            values == invocation.digest,
            "powdr execution differs from canonical STF"
        );
        report["execution_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
        report["native_instructions"] = json!(segments.iter().map(|s| s.num_insns).sum::<u64>());
        report["physical_segments"] = json!(segments.len());
        report["execution_only"] = json!(true);
        report["verified"] = json!(false);
        fs::write(
            dir.join("powdr-segments.json"),
            serde_json::to_vec_pretty(&segments)?,
        )?;
        fs::write(
            dir.join("powdr-execute.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        println!("{report}");
        return Ok(());
    }
    let start = Instant::now();
    let (proof, baseline, proving_ms) = if args[0] == "prove" {
        let (proof, baseline) = cv(sdk.prove(exe, StdIn::default(), &[]))?;
        (proof, baseline, Some(start.elapsed().as_secs_f64() * 1000.))
    } else {
        ensure!(args[0] == "verify", "unknown mode");
        let prover = cv(sdk.prover(exe))?;
        let baseline = prover.generate_baseline();
        let bytes = fs::read(dir.join("powdr.proof"))?;
        ensure!(bytes.len() <= 64 * 1024 * 1024, "receipt capacity exceeded");
        let mut cursor = Cursor::new(bytes.as_slice());
        let proof = Decode::decode(&mut cursor)?;
        ensure!(
            cursor.position() as usize == bytes.len(),
            "trailing receipt bytes"
        );
        ensure!(
            Encode::encode_to_vec(&proof)? == bytes,
            "noncanonical receipt bytes"
        );
        (proof, baseline, None)
    };
    let start_verify = Instant::now();
    cv(Sdk::verify_proof(
        sdk.agg_vk().as_ref().clone(),
        baseline,
        &proof,
    ))?;
    let values: Vec<u8> = proof
        .user_pvs_proof
        .public_values
        .iter()
        .map(|v| u8::try_from(v.as_canonical_u32()))
        .collect::<core::result::Result<_, _>>()?;
    ensure!(
        values == invocation.digest,
        "powdr proof does not bind expected trace/state/fuel"
    );
    let verification_ms = start_verify.elapsed().as_secs_f64() * 1000.;
    report["verification_ms"] = json!(verification_ms);
    if let Some(ms) = proving_ms {
        report["proving_ms"] = json!(ms);
        report["operation_ms"] = json!(ms + verification_ms);
        fs::write(dir.join("powdr.proof"), proof.encode_to_vec()?)?;
    } else {
        report["operation_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
    }
    report["receipt_bytes"] = json!(fs::metadata(dir.join("powdr.proof"))?.len());
    report["verified"] = json!(true);
    fs::write(
        dir.join(format!("powdr-{}.json", args[0])),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{report}");
    Ok(())
}
