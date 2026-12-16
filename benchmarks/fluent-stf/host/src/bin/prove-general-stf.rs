//! Full Fluent STF proofs; reconstruction never executes the application or STF in verification.
use anyhow::{ensure, Result};
use fluent_openvm_stf_bench::{app_profile, link};
use fluent_stf_benchmarks::fixture::Fixture;
use openvm_circuit::{
    arch::{SystemConfig, VmCircuitConfig},
    system::program::FixedProgram,
};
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
    env, fs,
    path::{Path, PathBuf},
    time::Instant,
};
fn cv<T, E: std::fmt::Display>(result: std::result::Result<T, E>) -> Result<T> {
    result.map_err(|error| anyhow::anyhow!("{error}"))
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 4,
        "usage: prove-general-stf <rv32|rv32-field|rwasm|rwasm-field|rwasm-specialized> <inspect|execute|prove|verify> <fixture-dir> <output-dir>"
    );
    let backend = &args[0];
    ensure!(
        [
            "rv32",
            "rv32-field",
            "rwasm",
            "rwasm-field",
            "rwasm-specialized"
        ]
        .contains(&backend.as_str()),
        "unsupported backend"
    );
    let wasm_backend = backend.starts_with("rwasm");
    let specialized = backend == "rwasm-specialized";
    let mode = &args[1];
    ensure!(
        ["inspect", "execute", "prove", "verify"].contains(&mode.as_str()),
        "unknown mode"
    );
    let directory = PathBuf::from(&args[3]);
    fs::create_dir_all(&directory)?;
    let fixture = Fixture::load(Path::new(&args[2]))?;
    let expected: [u8; 32] = Sha256::digest(fixture.expected.public_values()).into();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let path = root.join(if !wasm_backend {
        if backend == "rv32-field" {
            "artifacts/fluent-stf/general-stf-field.elf"
        } else {
            "artifacts/fluent-stf/general-stf.elf"
        }
    } else if backend == "rwasm-field" {
        "artifacts/fluent-stf/general-stf-field.wasm"
    } else {
        "artifacts/fluent-stf/general-stf.wasm"
    });
    let code = fs::read(path)?;
    let expected_public = if !wasm_backend {
        expected.to_vec()
    } else {
        let mut bytes = vec![0; 64];
        bytes[28..32].copy_from_slice(&32u32.to_le_bytes());
        bytes[32..].copy_from_slice(fluentbase_types::keccak256(expected).as_slice());
        bytes
    };
    let compilation = Instant::now();
    let program = if wasm_backend {
        let limits = rwasm_openvm::ResourceLimits {
            max_wasm_bytes: 128 * 1024 * 1024,
            max_compiled_instructions: 1 << 22,
            max_native_instructions: 1 << 24,
            max_memory_pages: 4096,
            max_execution_steps: i32::MAX as u32,
        };
        let compile = if backend == "rwasm-field" {
            rwasm_openvm::RwasmProgram::compile_fluent_with_options
        } else {
            rwasm_openvm::RwasmProgram::compile_fluent_with_native_crypto
        };
        Some(compile(
            &code,
            "main",
            rwasm_openvm::FluentContext {
                input: fixture.bytes.clone(),
                max_output_bytes: 32,
                ..Default::default()
            },
            limits,
            rwasm_openvm::CompilerOptions {
                fuel_metering: false,
                ..Default::default()
            },
        )?)
    } else {
        None
    };
    let compilation_ms = compilation.elapsed().as_secs_f64() * 1000.;
    let preparation = Instant::now();
    let prepared_wasm = program
        .as_ref()
        .map(|p| {
            p.executable_with_native_crypto(&[], 0)
                .map(std::sync::Arc::new)
        })
        .transpose()?;
    let specialization = if specialized {
        Some(cv(FixedProgram::new(
            &prepared_wasm.as_ref().expect("Wasm executable").program,
            20,
        ))?)
    } else {
        None
    };
    let wasm_preparation_ms = preparation.elapsed().as_secs_f64() * 1000.;
    let mut system =
        SystemConfig::default().with_public_values(if !wasm_backend { 32 } else { 64 });
    system.memory_config.sparse_initial_memory = true;
    system.fixed_program = specialization.clone();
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
    let app_air_count =
        cv(<SdkVmConfig as VmCircuitConfig<openvm_sdk::SC>>::create_airs(&config))?.num_airs();
    app_profile::validate_air_count(app_air_count)?;
    // The full root plus native images must fit this verifier-selected program policy.
    let sdk = cv(Sdk::builder()
        .app_config(AppConfig::new(
            config,
            app_params_with_100_bits_security(fluent_openvm_stf_bench::crypto::TRACE_HEIGHT),
        ))
        .agg_params(AggregationConfig::default().params)
        .build())?;
    let started = Instant::now();
    let exe = if let Some(prepared) = prepared_wasm {
        prepared
    } else {
        cv(sdk.convert_to_exe(link::sparse_elf(&code)?.as_slice()))?
    };
    let preparation_ms = wasm_preparation_ms + started.elapsed().as_secs_f64() * 1000.;
    let mut input = StdIn::default();
    if !wasm_backend {
        input.write(&fixture.bytes);
    }
    let mut report = serde_json::json!({"backend":format!("{}-openvm-general",backend),"scope":"full-core-stf","fixture":fixture.expected.name,"input_sha256":fixture.expected.input_sha256,"guest_sha256":hex::encode(Sha256::digest(&code)),"proof_digest":hex::encode(expected),"compilation_ms":compilation_ms,"preparation_ms":preparation_ms,"linked_instructions":exe.program.len(),"canonical_instructions":program.as_ref().map(|p|p.opcodes().len()),"outer_fuel_metering":false,"inner_fuel_metering":true,"native_root_keccak":true});

    report["signature_acceleration"] = (if !wasm_backend {
        if backend == "rv32-field" {
            "RustCrypto recovery with OpenVM coordinate-field multiplication"
        } else {
            "OpenVM secp256k1 ECC and coordinate/scalar fields"
        }
    } else if backend == "rwasm-field" {
        "OpenVM secp256k1 coordinate-field multiplication via canonical import"
    } else {
        "OpenVM secp256k1 ECC and coordinate/scalar fields via Wasm ABI"
    })
    .into();
    report["openvm_trace_height"] = fluent_openvm_stf_bench::crypto::TRACE_HEIGHT.into();

    let defined = exe
        .program
        .instructions_and_debug_infos
        .iter()
        .filter(|entry| entry.is_some())
        .count();
    report["defined_instructions"] = serde_json::json!(defined);
    report["program_trace_height"] = serde_json::json!(if specialized {
        2
    } else {
        defined.next_power_of_two()
    });
    report["fixed_code_specialization"] = specialized.into();
    report["app_air_count"] = app_air_count.into();
    if let Some(image) = &specialization {
        report["fixed_code_regions"] = image.num_regions().into();
        report["fixed_code_region_size"] = image.region_size().into();
        report["fixed_code_total_preprocessed_rows"] = (0..image.num_regions())
            .map(|r| image.region_height(r))
            .sum::<usize>()
            .into();
        report["dense_equivalent_program_trace_height"] = defined.next_power_of_two().into();
    }
    if mode == "inspect" {
        report["inspection_only"] = true.into();
        report["execution_performed"] = false.into();
        report["proof_generated"] = false.into();
    } else if mode == "execute" {
        let started = Instant::now();
        let (values, segments) = cv(sdk.execute_metered(exe, input))?;
        ensure!(
            values == expected_public,
            "full General STF output mismatch"
        );
        report["execution_ms"] = serde_json::json!(started.elapsed().as_secs_f64() * 1000.);
        report["instructions"] = serde_json::json!(segments
            .iter()
            .map(|segment| segment.num_insns)
            .sum::<u64>());
        report["segments"] = serde_json::json!(segments.len());
        report["proof_generated"] = false.into();
    } else {
        let setup = Instant::now();
        report["app_profile"] = serde_json::to_value(app_profile::validate_vk(&sdk.app_vk().vk)?)?;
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
        ensure!(
            public == expected_public,
            "General STF proof statement mismatch"
        );
        report["verification_ms"] = serde_json::json!(started.elapsed().as_secs_f64() * 1000.);
        report["proof_generated"] = (mode == "prove").into();
        report["verified"] = true.into();
        report["proof_bytes"] =
            serde_json::json!(fs::metadata(directory.join("native-stf.proof"))?.len());
    }
    if mode == "execute" {
        report["app_profile"] = serde_json::to_value(app_profile::validate_vk(&sdk.app_vk().vk)?)?;
    }
    if mode == "prove" {
        if let Some(image) = &specialization {
            report["fixed_code_segment_usage"] = serde_json::to_value(image.proved_region_usage())?;
        }
    }
    fs::write(
        directory.join(format!("{mode}.json")),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{report}");
    Ok(())
}
