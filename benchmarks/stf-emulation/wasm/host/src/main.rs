use anyhow::{ensure, Result};
use openvm_circuit::arch::SystemConfig;
use openvm_sdk::{
    config::{AggregationConfig, AppConfig},
    Sdk, StdIn, VmStarkProof,
};
use openvm_sdk_config::{SdkSystemConfig, SdkVmConfig};
use openvm_stark_backend::{codec::Encode, p3_field::PrimeField32};
use openvm_stark_sdk::config::app_params_with_100_bits_security;
use openvm_verify_stark_host::{verify_vm_stark_proof_decoded, vk::VmStarkVerifyingKey};
use rwasm_openvm::{CompilerOptions, CpuProver, FluentContext, ResourceLimits, RwasmProgram};
use serde_json::json;
use std::{env, fs, path::PathBuf, sync::Arc, time::Instant};
use stf_emulation::{Input, Output};
use tiny_keccak::{Hasher, Keccak};

fn cv<T, E: std::fmt::Display>(result: core::result::Result<T, E>) -> Result<T> {
    result.map_err(|e| anyhow::anyhow!("{e}"))
}

fn expected_public_values(output: &Output) -> Vec<u8> {
    // Standalone SDK ABI: successful result/trap/fuel/exit, output length and Keccak(output).
    // The output itself is the identical canonical STF digest used by both RV32 guests.
    let mut values = vec![0; 64];
    values[28..32].copy_from_slice(&32u32.to_le_bytes());
    let mut hash = Keccak::v256();
    hash.update(&output.digest());
    hash.finalize(&mut values[32..]);
    values
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 3,
        "usage: stf-rwasm-emulation-host <execute|prove|verify|prepare-powdr> <Wasm> <output-dir>"
    );
    let dir = PathBuf::from(&args[2]);
    fs::create_dir_all(&dir)?;
    let input: Input = serde_json::from_slice(&fs::read(dir.join("input.json"))?)?;
    let expected: Output = serde_json::from_slice(&fs::read(dir.join("expected.json"))?)?;
    ensure!(
        expected.request == input.request
            && expected.context == input.context
            && expected.initial_state == input.initial.root()
            && expected.policy == input.policy
            && expected.transaction == input.transaction,
        "input/expected statement mismatch"
    );
    if matches!(args[0].as_str(), "prepare-powdr" | "prepare-powdr-wasmi") {
        fs::write(
            dir.join("powdr-input.json"),
            serde_json::to_vec_pretty(
                &json!({"input":postcard::to_allocvec(&input)?,"digest":expected.digest(),"engine":if args[0].ends_with("-wasmi") {"wasmi-0.47.2"} else {"rwasm"}}),
            )?,
        )?;
        return Ok(());
    }
    let wasm = fs::read(&args[1])?;
    let start = Instant::now();
    let limits = ResourceLimits {
        max_compiled_instructions: 1 << 17,
        ..Default::default()
    };
    let options = CompilerOptions {
        // The approved outer interpreter is trusted system code, as on RV32. Consensus
        // app fuel is still enforced by the inner canonical execution engine, unchanged.
        fuel_metering: false,
        ..Default::default()
    };
    let program = RwasmProgram::compile_fluent_with_options(
        &wasm,
        "main",
        FluentContext {
            input: postcard::to_allocvec(&input)?,
            max_output_bytes: 32,
            ..Default::default()
        },
        limits,
        options,
    )?;
    let lowering = CpuProver::lowering_stats(&program, &[], 0)?;
    let exe = Arc::new(program.executable(&[], 0)?);
    let mut system = SystemConfig::default().with_public_values(64);
    system.memory_config.sparse_initial_memory = true;
    let config = SdkVmConfig::builder()
        .system(SdkSystemConfig { config: system })
        .rv32i(Default::default())
        .rv32m(Default::default())
        .io(Default::default())
        .build()
        .optimize();
    let sdk = cv(Sdk::builder()
        .app_config(AppConfig::new(
            config,
            app_params_with_100_bits_security(20),
        ))
        .agg_params(AggregationConfig::default().params)
        .build())?;
    let _ = sdk.app_vk();
    let _ = sdk.agg_vk();
    let setup_ms = start.elapsed().as_secs_f64() * 1000.;
    let values = expected_public_values(&expected);
    let mut report = json!({"backend":"rwasm-over-rwasm-emulated-stf","version":"v2.1.0","guest_isa":"rwasm","proof_type":"compressed-recursive","sha256":"software","outer_fuel_metering":false,"inner_fuel_metering":true,"setup_ms":setup_ms,"digest":expected.digest(),"lowering":lowering,"resource_limits":limits,"compiler_options":options});
    if args[0] == "execute" {
        let start = Instant::now();
        let (actual, segments) = cv(sdk.execute_metered(exe, StdIn::default()))?;
        ensure!(
            actual == values,
            "rWasm execution differs from canonical host interpreter: {actual:?}"
        );
        report["execution_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
        report["native_instructions"] = json!(segments.iter().map(|s| s.num_insns).sum::<u64>());
        report["physical_segments"] = json!(segments.len());
        report["execution_only"] = json!(true);
        report["verified"] = json!(false);
        fs::write(
            dir.join("rwasm-segments.json"),
            serde_json::to_vec_pretty(&segments)?,
        )?;
        fs::write(
            dir.join("rwasm-execute.json"),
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
        let bytes = fs::read(dir.join("rwasm.proof"))?;
        ensure!(bytes.len() <= 64 * 1024 * 1024, "receipt capacity exceeded");
        let proof =
            VmStarkProof::decode_from_bytes_using_vk(sdk.agg_vk().as_ref(), &baseline, &bytes)?;
        ensure!(
            proof.encode_to_vec()? == bytes,
            "noncanonical or trailing receipt bytes"
        );
        (proof, baseline, None)
    };
    let vk = VmStarkVerifyingKey {
        mvk: sdk.agg_vk().as_ref().clone(),
        baseline,
    };
    let verify_start = Instant::now();
    cv(verify_vm_stark_proof_decoded(&vk, &proof))?;
    let actual: Vec<u8> = proof
        .user_pvs_proof
        .public_values
        .iter()
        .map(|v| u8::try_from(v.as_canonical_u32()))
        .collect::<core::result::Result<_, _>>()?;
    ensure!(
        actual == values,
        "rWasm proof does not bind expected trace/state/fuel"
    );
    let verification_ms = verify_start.elapsed().as_secs_f64() * 1000.;
    report["verification_ms"] = json!(verification_ms);
    if let Some(ms) = proving_ms {
        report["proving_ms"] = json!(ms);
        report["operation_ms"] = json!(ms + verification_ms);
        fs::write(dir.join("rwasm.proof"), proof.encode_to_vec()?)?;
    } else {
        report["operation_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
    }
    report["receipt_bytes"] = json!(fs::metadata(dir.join("rwasm.proof"))?.len());
    report["verified"] = json!(true);
    fs::write(
        dir.join(format!("rwasm-{}.json", args[0])),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{report}");
    Ok(())
}
