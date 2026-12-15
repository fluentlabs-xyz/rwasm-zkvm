//! Differential and real-proof checks for opt-in modular acceleration.
use anyhow::Result;
use num_bigint::BigUint;
use num_traits::One;
use openvm_algebra_circuit::ModularExtension;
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
fn cv<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|e| anyhow::anyhow!("{e}"))
}
#[test]
fn accelerated_modular_matches_canonical_bounds_aliases_and_proof_binding() -> Result<()> {
    let p = (BigUint::one() << 256usize) - (BigUint::one() << 32usize) - 977u32;
    let max = (BigUint::one() << 256usize) - 1u32;
    let mut input = vec![];
    let mut calls = String::new();
    // Canonical inputs, exact modulus boundaries, noncanonical operands and generic fallback.
    for (a, b, m) in [
        (7u32.into(), 11u32.into(), p.clone()),
        (&p - 1u32, &p - 1u32, p.clone()),
        (p.clone(), 2u32.into(), p.clone()),
        (&p + 1u32, 3u32.into(), p.clone()),
        (max.clone(), max.clone(), p.clone()),
        (max.clone(), max.clone(), 0u32.into()),
        (max.clone(), 19u32.into(), &p - 1u32),
        (19u32.into(), 21u32.into(), 7u32.into()),
    ] {
        let at = input.len() + 1;
        input.push(0); // Deliberately unaligned operands.
        for value in [a, b, m] {
            let mut bytes = value.to_bytes_le();
            bytes.resize(32, 0);
            input.extend(bytes);
        }
        calls += &format!("i32.const {at} i32.const {} i32.const {} call $mul i32.const {at} i32.const 32 call $write\n",at+32,at+64);
    }
    // All aliases read before writes: x == y, then x == modulus.
    calls +=
        "i32.const 1 i32.const 1 i32.const 65 call $mul i32.const 1 i32.const 32 call $write\n";
    calls +=
        "i32.const 65 i32.const 33 i32.const 65 call $mul i32.const 65 i32.const 32 call $write\n";
    let wasm = wat::parse_str(format!(
        r#"(module
        (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
        (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
        (import "fluentbase_v1preview" "_uint256_mul_mod" (func $mul (param i32 i32 i32)))
        (memory 1) (func (export "main") i32.const 0 i32.const 0 i32.const {} call $read {}))"#,
        input.len(),
        calls
    ))?;
    let program = RwasmProgram::compile_fluent_with_options(
        &wasm,
        "main",
        FluentContext {
            input,
            max_output_bytes: 320,
            ..Default::default()
        },
        ResourceLimits::default(),
        CompilerOptions {
            fuel_metering: false,
            ..Default::default()
        },
    )?;
    let reference = program.execute_fluent_reference(&[], 0)?;
    assert!(reference.execution.trap.is_none());
    assert_eq!(reference.output.len(), 320);
    let mut expected = vec![0; 64];
    expected[28..32].copy_from_slice(&320u32.to_le_bytes());
    expected[32..].copy_from_slice(fluentbase_types::keccak256(&reference.output).as_slice());
    let mut system = SystemConfig::default().with_public_values(64);
    system.memory_config.sparse_initial_memory = true;
    let config = SdkVmConfig::builder()
        .system(SdkSystemConfig { config: system })
        .rv32i(Default::default())
        .rv32m(Default::default())
        .io(Default::default())
        .keccak(Default::default())
        .modular(ModularExtension::new(vec![p.clone()]))
        .build()
        .optimize();
    let sdk = cv(Sdk::builder()
        .app_config(AppConfig::new(
            config,
            app_params_with_100_bits_security(22),
        ))
        .agg_params(AggregationConfig::default().params)
        .build())?;
    let native = Arc::new(program.executable_with_native_crypto(&[], 0)?);
    let software = Arc::new(program.executable_with_native_keccak(&[], 0)?);
    let (a, _) = cv(sdk.execute_metered(native.clone(), StdIn::default()))?;
    let (b, _) = cv(sdk.execute_metered(software.clone(), StdIn::default()))?;
    assert_eq!(a, expected);
    assert_eq!(b, expected);
    // A native MUL permits congruent residues. Force an unreduced congruent value
    // into its result buffer and skip the MUL to check that the ABI rejects it.
    let mut invalid = (*native).clone();
    let modulus = p.to_bytes_le();
    let modulus_at = invalid
        .init_memory
        .keys()
        .filter_map(|&(space, at)| {
            (space == 2
                && (0..32).all(|i| {
                    invalid.init_memory.get(&(2, at + i)).copied().unwrap_or(0)
                        == modulus[i as usize]
                }))
            .then_some(at)
        })
        .max()
        .unwrap();
    let bad = (&p + 77u32).to_bytes_le();
    for (i, byte) in bad.into_iter().enumerate() {
        invalid
            .init_memory
            .insert((2, modulus_at - 15360 + 1152 + i as u32), byte);
    }
    use openvm_instructions::{instruction::Instruction, LocalOpcode};
    for entry in invalid
        .program
        .instructions_and_debug_infos
        .iter_mut()
        .flatten()
    {
        if entry.0.opcode
            == openvm_algebra_transpiler::Rv32ModularArithmeticOpcode::MUL.global_opcode()
        {
            entry.0 = Instruction::from_usize(
                openvm_rv32im_transpiler::BaseAluOpcode::ADD.global_opcode(),
                [0, 0, 0, 1, 1, 0, 0],
            );
        }
    }
    let invalid = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sdk.prove(Arc::new(invalid), StdIn::default(), &[])
    }));
    if let Ok(Ok((proof, baseline))) = invalid {
        let vk = VmStarkVerifyingKey {
            mvk: sdk.agg_vk().as_ref().clone(),
            baseline,
        };
        assert!(
            verify_vm_stark_proof_decoded(&vk, &proof).is_err(),
            "noncanonical residue escaped the byte ABI"
        );
    }
    let (proof, baseline) = cv(sdk.prove(native, StdIn::default(), &[]))?;
    let vk = VmStarkVerifyingKey {
        mvk: sdk.agg_vk().as_ref().clone(),
        baseline,
    };
    cv(verify_vm_stark_proof_decoded(&vk, &proof))?;
    let other = cv(sdk.prover(software))?.generate_baseline();
    assert!(verify_vm_stark_proof_decoded(
        &VmStarkVerifyingKey {
            mvk: vk.mvk,
            baseline: other
        },
        &proof
    )
    .is_err());
    Ok(())
}
