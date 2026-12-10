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
use serde_json::json;
use std::{env, fs, path::PathBuf, time::Instant};
use stf_emulation::{Input, Output};
fn cv<T, E: std::fmt::Display>(result: core::result::Result<T, E>) -> Result<T> {
    result.map_err(|e| anyhow::anyhow!("{e}"))
}
fn digest(proof: &VmStarkProof) -> Result<Vec<u8>> {
    proof
        .user_pvs_proof
        .public_values
        .iter()
        .map(|v| Ok(u8::try_from(v.as_canonical_u32())?))
        .collect()
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 3,
        "usage: stf-openvm-emulation-host <execute|prove|verify> <ELF> <output-dir>"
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
    let elf = fs::read(&args[1])?;
    ensure!(
        elf.len() >= 20 && elf.starts_with(b"\x7fELF") && elf[4] == 1 && elf[18..20] == [0xf3, 0],
        "guest must be RV32 ELF"
    );
    let start = Instant::now();
    let mut system = SystemConfig::default();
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
    let exe = cv(sdk.convert_to_exe(elf.as_slice()))?;
    let _ = sdk.app_vk();
    let _ = sdk.agg_vk();
    let setup_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut stdin = StdIn::default();
    stdin.write(&input);
    let mut report = json!({"backend":"openvm-rv32-emulated-stf","version":"v2.1.0","guest_isa":"rv32im","proof_type":"compressed-recursive","sha256":"software","setup_ms":setup_ms,"digest":expected.digest()});
    if args[0] == "execute" {
        let start = Instant::now();
        let (values, segments) = cv(sdk.execute_metered(exe, stdin))?;
        ensure!(
            values == expected.digest(),
            "OpenVM execution differs from canonical host interpreter"
        );
        report["execution_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
        report["riscv_instructions"] = json!(segments.iter().map(|s| s.num_insns).sum::<u64>());
        report["physical_segments"] = json!(segments.len());
        report["execution_only"] = json!(true);
        report["verified"] = json!(false);
        fs::write(
            dir.join("openvm-rv32-segments.json"),
            serde_json::to_vec_pretty(&segments)?,
        )?;
        fs::write(
            dir.join("openvm-rv32-execute.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        println!("{report}");
        return Ok(());
    }
    let start = Instant::now();
    let (proof, baseline, proving_ms) = if args[0] == "prove" {
        let (proof, baseline) = cv(sdk.prove(exe, stdin, &[]))?;
        (proof, baseline, Some(start.elapsed().as_secs_f64() * 1000.))
    } else {
        ensure!(args[0] == "verify", "unknown mode");
        let prover = cv(sdk.prover(exe))?;
        let baseline = prover.generate_baseline();
        let bytes = fs::read(dir.join("openvm-rv32.proof"))?;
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
    ensure!(
        digest(&proof)? == expected.digest(),
        "OpenVM proof does not bind expected trace/state/fuel"
    );
    let verification_ms = verify_start.elapsed().as_secs_f64() * 1000.;
    report["verification_ms"] = json!(verification_ms);
    if let Some(ms) = proving_ms {
        report["proving_ms"] = json!(ms);
        report["operation_ms"] = json!(ms + verification_ms);
        fs::write(dir.join("openvm-rv32.proof"), proof.encode_to_vec()?)?;
    } else {
        report["operation_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
    }
    report["receipt_bytes"] = json!(fs::metadata(dir.join("openvm-rv32.proof"))?.len());
    report["verified"] = json!(true);
    fs::write(
        dir.join(format!("openvm-rv32-{}.json", args[0])),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{report}");
    Ok(())
}
