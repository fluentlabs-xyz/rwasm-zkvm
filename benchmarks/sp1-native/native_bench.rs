//! Diagnostic adapter for the pinned native-rWasm SP1 fork, not the RV64 interpreter.
//! Copy into crates/rwasm/machine/examples/ in that checkout and build without debug.
use std::{env, fs, time::Instant};

use p3_baby_bear::BabyBear;
use rwasm::{CompilationConfig, Opcode, RwasmModule};
use rwasm_executor::{Executor, Program, SP1Context};
use rwasm_machine::{io::SP1Stdin, rwasm::RwasmAir, shape::CoreShapeConfig, utils::prove_core};
use serde_json::json;
use sp1_stark::{
    baby_bear_poseidon2::BabyBearPoseidon2, CpuProver, MachineProver, SP1CoreOpts,
    StarkGenericConfig,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() != 5 {
        return Err("usage: native_bench <raw|compiled|fueled> <count|wasm> <expected> <report.json> <proof.bin>".into());
    }
    let compilation = Instant::now();
    let mut program = match args[0].as_str() {
        "raw" => {
            let count: usize = args[1].parse()?;
            if !(1..=512).contains(&count) {
                return Err("count must be in 1..512".into());
            }
            let mut ops = vec![
                Opcode::I32Const(17u32.into()),
                Opcode::I32Const(25u32.into()),
            ];
            for _ in 0..count {
                ops.extend([
                    Opcode::LocalGet(2),
                    Opcode::LocalGet(2),
                    Opcode::I32Add,
                    Opcode::LocalSet(2),
                ]);
            }
            ops.push(Opcode::LocalGet(2));
            Program::from_instrs(ops)
        }
        "compiled" | "fueled" => {
            let config = CompilationConfig::default()
                .with_entrypoint_name("main".into())
                .with_allow_malformed_entrypoint_func_type(true)
                .with_consume_fuel(args[0] == "fueled");
            let (module, _) = RwasmModule::compile(config, &fs::read(&args[1])?)
                .map_err(|err| format!("legacy compilation failed: {err:?}"))?;
            Program::new(module)
        }
        _ => return Err("unknown mode".into()),
    };
    let compilation_ms = compilation.elapsed().as_secs_f64() * 1000.;
    eprintln!("compiled opcodes: {:?}", program.module.code_section);
    let mut report = json!({
        "schema": "rwasm-zkvm/native-fork-diagnostic/v1",
        "backend": "sp1-native-rwasm", "version": "6582b0c32b65f4f94a96158a6b15097dabd2eb3b",
        "mode": args[0], "device": "cpu", "proof_verified": false,
        "result_publicly_bound": false, "fuel_statement_matches": false,
        "compilation_ms": compilation_ms, "phase": "compiled",
        "scope": "native AIR diagnostic; legacy runtime, hardcoded inputs, no matched public result/fuel statement",
    });
    fs::write(&args[3], serde_json::to_vec_pretty(&report)?)?;
    let expected: u32 = args[2].parse()?;
    let shape = CoreShapeConfig::<BabyBear>::default();
    shape.fix_preprocessed_shape(&mut program)?;
    let opts = SP1CoreOpts::default();
    let execution = Instant::now();
    let mut runtime = Executor::new(program.clone(), opts);
    runtime.run()?;
    let result = runtime
        .register_state
        .as_mut()
        .ok_or("no final register state")?
        .sp
        .pop()
        .to_bits();
    if result != expected {
        return Err(format!("wrong execution result: {result} != {expected}").into());
    }
    let execution_ms = execution.elapsed().as_secs_f64() * 1000.;
    report["execution_result"] = json!(result);
    report["execution_ms"] = json!(execution_ms);
    report["phase"] = json!("execution-checked");
    fs::write(&args[3], serde_json::to_vec_pretty(&report)?)?;
    let keygen = Instant::now();
    let machine = RwasmAir::machine(BabyBearPoseidon2::new());
    let prover = CpuProver::new(machine);
    let (pk, vk) = prover.setup(&program);
    let keygen_ms = keygen.elapsed().as_secs_f64() * 1000.;
    let proving = Instant::now();
    let (proof, output, cycles) = prove_core(
        &prover,
        &pk,
        &vk,
        program,
        &SP1Stdin::new(),
        opts,
        SP1Context::default(),
        Some(&shape),
        None,
    )?;
    let proving_ms = proving.elapsed().as_secs_f64() * 1000.;
    report["keygen_ms"] = json!(keygen_ms);
    report["proving_ms"] = json!(proving_ms);
    report["public_output_bytes"] = json!(output);
    report["cycles"] = json!(cycles);
    report["phase"] = json!("proof-generated-unverified");
    fs::write(&args[3], serde_json::to_vec_pretty(&report)?)?;
    let verification = Instant::now();
    let mut challenger = prover.machine().config().challenger();
    prover.machine().verify(&vk, &proof, &mut challenger)?;
    let verification_ms = verification.elapsed().as_secs_f64() * 1000.;
    let bytes = bincode::serialize(&proof)?;
    fs::write(&args[4], &bytes)?;
    report["phase"] = json!("verified");
    report["proof_verified"] = json!(true);
    report["verification_ms"] = json!(verification_ms);
    report["receipt_bytes"] = json!(bytes.len());
    fs::write(&args[3], serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
