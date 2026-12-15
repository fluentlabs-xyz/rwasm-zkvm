//! Full Fluent STF proofs; reconstruction never executes the application or STF in verification.
use anyhow::{ensure, Result};
use fluent_openvm_stf_bench::{link, Discovery, RecordingExecutor};
use fluent_stf_benchmarks::{fixture::Fixture, shared};
use openvm_circuit::arch::SystemConfig;
use openvm_sdk::{
    config::{AggregationConfig, AppConfig},
    Sdk, StdIn, VmStarkProof,
};
use openvm_sdk_config::{SdkSystemConfig, SdkVmConfig};
use openvm_stark_backend::{codec::Encode, p3_field::PrimeField32};
use openvm_stark_sdk::config::app_params_with_100_bits_security;
use openvm_verify_stark_host::{verify_vm_stark_proof_decoded, vk::VmStarkVerifyingKey};
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    env, fs,
    path::{Path, PathBuf},
    rc::Rc,
    time::Instant,
};
fn cv<T, E: std::fmt::Display>(result: std::result::Result<T, E>) -> Result<T> {
    result.map_err(|error| anyhow::anyhow!("{error}"))
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 3 || (args.len() == 4 && args[3] == "--field-signatures"),
        "usage: prove-native-stf <execute|prove|verify|profile> <fixture-dir> <output-dir>"
    );
    let field = args.len() == 4;
    let mode = &args[0];
    ensure!(
        ["execute", "prove", "verify", "profile"].contains(&mode.as_str()),
        "unknown mode"
    );
    let directory = PathBuf::from(&args[2]);
    fs::create_dir_all(&directory)?;
    let fixture = Fixture::load(Path::new(&args[1]))?;
    let expected: [u8; 32] = Sha256::digest(fixture.expected.public_values()).into();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let elf = fs::read(root.join(if field {
        "artifacts/fluent-stf/native-stf-field.elf"
    } else {
        "artifacts/fluent-stf/native-stf.elf"
    }))?;
    let started = Instant::now();
    let discovery = if mode == "verify" {
        let bytes = fluent_openvm_stf_bench::read_bounded(
            directory.join("discovery.bin"),
            64 * 1024 * 1024,
        )?;
        ensure!(
            bytes.len() <= 64 * 1024 * 1024,
            "discovery capacity exceeded"
        );
        let (discovery, rest): (Discovery, _) = postcard::take_from_bytes(&bytes)?;
        ensure!(rest.is_empty(), "trailing discovery bytes");
        discovery
    } else {
        let runtime = Rc::new(RefCell::new(RecordingExecutor::new()?));
        let result = fluentbase_runtime::with_executor(runtime.clone(), || {
            shared::execute_witness(shared::decode_witness(&fixture.bytes).unwrap())
        });
        if let Some(error) = runtime.borrow_mut().inner.take_error() {
            anyhow::bail!("native discovery: {error}");
        }
        let (header, bridge) = result?;
        fixture.expected.check(&header, &bridge)?;
        let discovery = runtime.borrow().discovery();
        fs::write(
            directory.join("discovery.bin"),
            postcard::to_allocvec(&discovery)?,
        )?;
        discovery
    };
    let discovery_ms = started.elapsed().as_secs_f64() * 1000.;
    let mut system = SystemConfig::default().with_public_values(32);
    system.memory_config.sparse_initial_memory = true;
    let config = SdkVmConfig::builder()
        .system(SdkSystemConfig { config: system })
        .rv32i(Default::default())
        .rv32m(Default::default())
        .io(Default::default())
        .keccak(Default::default())
        .modular(fluent_openvm_stf_bench::crypto::modular())
        .ecc(fluent_openvm_stf_bench::crypto::ecc())
        .build()
        .optimize();
    // The full root plus native images must fit this verifier-selected program policy.
    let sdk = cv(Sdk::builder()
        .app_config(AppConfig::new(
            config,
            app_params_with_100_bits_security(fluent_openvm_stf_bench::crypto::TRACE_HEIGHT),
        ))
        .agg_params(AggregationConfig::default().params)
        .build())?;
    let started = Instant::now();
    let root_exe = cv(sdk.convert_to_exe(link::sparse_elf(&elf)?.as_slice()))?;
    let program = link::link_profiled(std::sync::Arc::unwrap_or_clone(root_exe), &elf, &discovery)?;
    let regions = program.regions;
    let exe = std::sync::Arc::new(program.exe);
    let preparation_ms = started.elapsed().as_secs_f64() * 1000.;
    let mut input = StdIn::default();
    input.write(&fixture.bytes);
    let mut report = serde_json::json!({"backend":"openvm-native-fluent-stf","scope":"full-core-stf","fixture":fixture.expected.name,"input_sha256":fixture.expected.input_sha256,"elf_sha256":hex::encode(Sha256::digest(&elf)),"proof_digest":hex::encode(expected),"discovery_ms":discovery_ms,"preparation_ms":preparation_ms,"bridge_calls":discovery.records.len(),"linked_instructions":exe.program.len()});
    report["signature_acceleration"] = (if field {
        "RustCrypto recovery with OpenVM coordinate-field multiplication"
    } else {
        "OpenVM secp256k1 ECC and coordinate/scalar fields"
    })
    .into();
    report["openvm_trace_height"] = fluent_openvm_stf_bench::crypto::TRACE_HEIGHT.into();

    if mode == "profile" {
        let profile = fluent_openvm_stf_bench::profile::execute(&sdk, &exe, &regions, &elf, input)?;
        report["profile"] = profile;
        report["proof_generated"] = false.into();
    } else if mode == "execute" {
        let started = Instant::now();
        let (values, segments) = cv(sdk.execute_metered(exe, input))?;
        ensure!(values == expected, "full native STF output mismatch");
        report["execution_ms"] = serde_json::json!(started.elapsed().as_secs_f64() * 1000.);
        report["instructions"] = serde_json::json!(segments
            .iter()
            .map(|segment| segment.num_insns)
            .sum::<u64>());
        report["segments"] = serde_json::json!(segments.len());
        report["proof_generated"] = false.into();
    } else {
        let setup = Instant::now();
        let _ = sdk.app_vk();
        let _ = sdk.agg_vk();
        report["keygen_ms"] = serde_json::json!(setup.elapsed().as_secs_f64() * 1000.);
        let started = Instant::now();
        let (proof, baseline) = if mode == "prove" {
            let (proof, baseline) = cv(sdk.prove(exe, input, &[]))?;
            report["proving_ms"] = serde_json::json!(started.elapsed().as_secs_f64() * 1000.);
            fs::write(directory.join("native-stf.proof"), proof.encode_to_vec()?)?;
            (proof, baseline)
        } else {
            let prover = cv(sdk.prover(exe))?;
            let baseline = prover.generate_baseline();
            let bytes = fluent_openvm_stf_bench::read_bounded(
                directory.join("native-stf.proof"),
                64 * 1024 * 1024,
            )?;
            ensure!(bytes.len() <= 64 * 1024 * 1024, "proof capacity exceeded");
            let proof =
                VmStarkProof::decode_from_bytes_using_vk(sdk.agg_vk().as_ref(), &baseline, &bytes)?;
            ensure!(
                proof.encode_to_vec()? == bytes,
                "noncanonical or trailing proof bytes"
            );
            (proof, baseline)
        };
        let vk = VmStarkVerifyingKey {
            mvk: sdk.agg_vk().as_ref().clone(),
            baseline,
        };
        let started = Instant::now();
        cv(verify_vm_stark_proof_decoded(&vk, &proof))?;
        let public: Vec<_> = proof
            .user_pvs_proof
            .public_values
            .iter()
            .map(|value| value.as_canonical_u32() as u8)
            .collect();
        ensure!(public == expected, "native STF proof statement mismatch");
        report["verification_ms"] = serde_json::json!(started.elapsed().as_secs_f64() * 1000.);
        report["proof_generated"] = (mode == "prove").into();
        report["verified"] = true.into();
        report["proof_bytes"] =
            serde_json::json!(fs::metadata(directory.join("native-stf.proof"))?.len());
    }
    fs::write(
        directory.join(format!("{mode}.json")),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{report}");
    Ok(())
}
