//! Explicit native-Keccak executable construction keeps canonical semantics and binds code.
use anyhow::Result;
use openvm_circuit::arch::SystemConfig;
use openvm_sdk::{
    config::{AggregationConfig, AppConfig},
    Sdk, StdIn,
};
use openvm_sdk_config::{SdkSystemConfig, SdkVmConfig};
use openvm_stark_sdk::config::app_params_with_100_bits_security;
use openvm_verify_stark_host::{verify_vm_stark_proof_decoded, vk::VmStarkVerifyingKey};
use rwasm_openvm::{CompilerOptions, FluentContext, ResourceLimits, RwasmProgram};
use std::sync::Arc;

fn cv<T, E: std::fmt::Display>(value: std::result::Result<T, E>) -> Result<T> {
    value.map_err(|error| anyhow::anyhow!("{error}"))
}
#[test]
fn native_keccak_permutation_matches_canonical_and_proof_rejects_other_lowering() -> Result<()> {
    let wasm = wat::parse_str(
        r#"(module
        (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
        (import "fluentbase_v1preview" "_keccak256_permute" (func $permute (param i32)))
        (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
        (memory 1)
        (func (export "main")
            i32.const 3 i32.const 0 i32.const 200 call $read
            i32.const 3 call $permute
            i32.const 3 call $permute
            i32.const 3 i32.const 200 call $write))"#,
    )?;
    let program = RwasmProgram::compile_fluent_with_options(
        &wasm,
        "main",
        FluentContext {
            input: (0..200).map(|i| (i * 13 + 7) as u8).collect(),
            max_output_bytes: 200,
            ..Default::default()
        },
        ResourceLimits::default(),
        CompilerOptions {
            fuel_metering: false,
            ..Default::default()
        },
    )?;
    assert!(program.executable_with_native_keccak(&[1], 0).is_err());
    let pure = RwasmProgram::compile(
        &wat::parse_str("(module (func (export \"main\") (result i32) i32.const 1))")?,
        "main",
    )?;
    assert!(pure.executable_with_native_keccak(&[], 0).is_err());
    let reference = program.execute_fluent_reference(&[], 0)?;
    assert_eq!(reference.output.len(), 200);
    let mut expected = vec![0; 64];
    expected[28..32].copy_from_slice(&200u32.to_le_bytes());
    expected[32..].copy_from_slice(fluentbase_types::keccak256(&reference.output).as_slice());
    let mut system = SystemConfig::default().with_public_values(64);
    system.memory_config.sparse_initial_memory = true;
    let config = SdkVmConfig::builder()
        .system(SdkSystemConfig { config: system })
        .rv32i(Default::default())
        .rv32m(Default::default())
        .io(Default::default())
        .keccak(Default::default())
        .build()
        .optimize();
    let sdk = cv(Sdk::builder()
        .app_config(AppConfig::new(
            config,
            app_params_with_100_bits_security(20),
        ))
        .agg_params(AggregationConfig::default().params)
        .build())?;
    let software = Arc::new(program.executable(&[], 0)?);
    let native = Arc::new(program.executable_with_native_keccak(&[], 0)?);
    let (a, _) = cv(sdk.execute_metered(software.clone(), StdIn::default()))?;
    let (b, _) = cv(sdk.execute_metered(native.clone(), StdIn::default()))?;
    assert_eq!(a, expected);
    assert_eq!(b, expected);
    let (proof, baseline) = cv(sdk.prove(native, StdIn::default(), &[]))?;
    let vk = VmStarkVerifyingKey {
        mvk: sdk.agg_vk().as_ref().clone(),
        baseline,
    };
    cv(verify_vm_stark_proof_decoded(&vk, &proof))?;
    let other = cv(sdk.prover(software))?.generate_baseline();
    let wrong = VmStarkVerifyingKey {
        mvk: sdk.agg_vk().as_ref().clone(),
        baseline: other,
    };
    assert!(
        verify_vm_stark_proof_decoded(&wrong, &proof).is_err(),
        "different executable accepted"
    );
    Ok(())
}
