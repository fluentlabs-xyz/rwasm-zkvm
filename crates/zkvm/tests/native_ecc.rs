//! Native ECC/private modular ABI versus the independent canonical interpreter.
use anyhow::Result;
use num_bigint::BigUint;
use openvm_algebra_circuit::ModularExtension;
use openvm_circuit::arch::SystemConfig;
use openvm_ecc_circuit::{WeierstrassExtension, SECP256K1_CONFIG};
use openvm_sdk::{
    config::{AggregationConfig, AppConfig},
    Sdk, StdIn,
};
use openvm_sdk_config::{SdkSystemConfig, SdkVmConfig};
use openvm_stark_sdk::config::app_params_with_100_bits_security;
use openvm_verify_stark_host::{verify_vm_stark_proof_decoded, vk::VmStarkVerifyingKey};
use rwasm_openvm::{CompilerOptions, FluentContext, FluentOutcome, ResourceLimits, RwasmProgram};
use rwasm_openvm_crypto_abi::{COORDINATE_MODULUS, FUNCTION, MODULE, SCALAR_MODULUS};
use std::sync::Arc;
fn cv<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|e| anyhow::anyhow!("{e}"))
}
fn sdk() -> Result<Sdk> {
    let mut system = SystemConfig::default().with_public_values(64);
    system.memory_config.sparse_initial_memory = true;
    let curve = &*SECP256K1_CONFIG;
    let config = SdkVmConfig::builder()
        .system(SdkSystemConfig { config: system })
        .rv32i(Default::default())
        .rv32m(Default::default())
        .io(Default::default())
        .keccak(Default::default())
        .modular(ModularExtension::new(vec![
            curve.modulus.clone(),
            curve.scalar.clone(),
        ]))
        .ecc(WeierstrassExtension::new(vec![SECP256K1_CONFIG.clone()]))
        .build()
        .optimize();
    cv(Sdk::builder()
        .app_config(AppConfig::new(
            config,
            app_params_with_100_bits_security(22),
        ))
        .agg_params(AggregationConfig::default().params)
        .build())
}
fn compile(input: Vec<u8>, body: &str) -> Result<RwasmProgram> {
    let wasm = wat::parse_str(format!(
        r#"(module
 (import "{MODULE}" "{FUNCTION}" (func $op (param i32 i32 i32 i32 i32) (result i32)))
 (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
 (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
 (import "fluentbase_v1preview" "_secp256k1_add" (func $add (param i32 i32)))
 (import "fluentbase_v1preview" "_secp256k1_double" (func $double (param i32)))
 (memory 1) (func (export "main") i32.const 0 i32.const 0 i32.const {} call $read {body}))"#,
        input.len()
    ))?;
    let context = FluentContext {
        input,
        max_output_bytes: 4096,
        ..Default::default()
    };
    let options = CompilerOptions {
        fuel_metering: false,
        ..Default::default()
    };
    assert!(RwasmProgram::compile_fluent_with_options(
        &wasm,
        "main",
        context.clone(),
        ResourceLimits::default(),
        options
    )
    .is_err());
    let program = RwasmProgram::compile_fluent_with_native_crypto(
        &wasm,
        "main",
        context,
        ResourceLimits::default(),
        options,
    )?;
    assert!(program.executable(&[], 0).is_err());
    assert!(program.executable_with_native_keccak(&[], 0).is_err());
    Ok(program)
}
fn public(outcome: &FluentOutcome) -> Vec<u8> {
    assert!(!outcome.execution.during_initialization);
    let mut bytes = vec![0; 64];
    bytes[..4].copy_from_slice(&outcome.execution.result.to_le_bytes());
    let status = outcome.execution.trap.map_or(0, |t| u32::from(t) + 1);
    bytes[4..8].copy_from_slice(&status.to_le_bytes());
    bytes[8..16].copy_from_slice(&outcome.execution.fuel_consumed.to_le_bytes());
    bytes[16..24].copy_from_slice(&outcome.execution.fuel_remaining.to_le_bytes());
    bytes[24..28].copy_from_slice(&outcome.exit_code.to_le_bytes());
    bytes[28..32].copy_from_slice(&(outcome.output.len() as u32).to_le_bytes());
    bytes[32..].copy_from_slice(fluentbase_types::keccak256(&outcome.output).as_slice());
    bytes
}
fn point(point: k256::ProjectivePoint) -> Vec<u8> {
    use k256::elliptic_curve::sec1::ToEncodedPoint;
    point.to_affine().to_encoded_point(false).as_bytes()[1..]
        .chunks_exact(32)
        .flat_map(|x| x.iter().rev().copied())
        .collect()
}
#[test]
fn native_ecc_and_scalar_arithmetic_match_reference_and_proof() -> Result<()> {
    let mut input = vec![0];
    let mut body = String::new();
    for (index, modulus) in [COORDINATE_MODULUS, SCALAR_MODULUS].iter().enumerate() {
        let p = BigUint::from_bytes_le(modulus);
        for op in 0..5 {
            for (a, b) in [
                (0u32.into(), 1u32.into()),
                (&p - 1u32, &p - 1u32),
                (&p - 1u32, 2u32.into()),
                (7u32.into(), 11u32.into()),
            ] {
                let at = input.len();
                for value in [a, b] {
                    let mut bytes = value.to_bytes_le();
                    bytes.resize(32, 0);
                    input.extend(bytes);
                }
                input.extend([0; 5]);
                let dst = if op % 2 == 0 { at } else { at + 32 };
                if op == 4 {
                    body += &format!(" i32.const {} ", at + 64);
                }
                body+=&format!("i32.const {index} i32.const {op} i32.const {dst} i32.const {at} i32.const {} call $op ",at+32);
                if op == 4 {
                    body += &format!("i32.store i32.const {} i32.const 4 call $write ", at + 64);
                } else {
                    body += &format!("drop i32.const {dst} i32.const 32 call $write ");
                }
            }
        }
    }
    let at = input.len();
    input.extend(point(k256::ProjectivePoint::GENERATOR));
    input.extend(point(k256::ProjectivePoint::GENERATOR.double()));
    body += &format!(" i32.const {at} call $double i32.const {at} i32.const 64 call $write ");
    // The first point is now 2G; add the original G from a separate buffer to avoid equal points.
    let q = input.len();
    input.extend(point(k256::ProjectivePoint::GENERATOR));
    body +=
        &format!("i32.const {at} i32.const {q} call $add i32.const {at} i32.const 64 call $write");
    let at = input.len();
    input.extend([0; 64]);
    body += &format!(" i32.const {at} call $double i32.const {at} i32.const 64 call $write ");
    let at = input.len();
    input.extend(point(k256::ProjectivePoint::GENERATOR));
    let q = input.len();
    input.extend(point(-k256::ProjectivePoint::GENERATOR));
    body +=
        &format!("i32.const {at} i32.const {q} call $add i32.const {at} i32.const 64 call $write ");
    // Off-curve canonical coordinates retain the existing formula semantics.
    let at = input.len();
    input.extend([0; 64]);
    input[at] = 1;
    input[at + 32] = 1;
    body += &format!(" i32.const {at} call $double i32.const {at} i32.const 64 call $write ");
    let program = compile(input, &body)?;
    let expected = program.execute_fluent_reference(&[], 0)?;
    assert!(expected.execution.trap.is_none());
    let sdk = sdk()?;
    let exe = Arc::new(program.executable_with_native_crypto(&[], 0)?);
    let (actual, _) = cv(sdk.execute_metered(exe.clone(), StdIn::default()))?;
    assert_eq!(actual, public(&expected));
    let (proof, _) = cv(sdk.prove(exe, StdIn::default(), &[]))?;
    let verifier = self::sdk()?;
    let baseline = cv(verifier.prover(Arc::new(program.executable_with_native_crypto(&[], 0)?)))?
        .generate_baseline();
    let vk = VmStarkVerifyingKey {
        mvk: verifier.agg_vk().as_ref().clone(),
        baseline,
    };
    cv(verify_vm_stark_proof_decoded(&vk, &proof))?;
    // A different invocation cannot reuse the same receipt.
    let different = compile(vec![1; 64], "i32.const 0 i32.const 32 call $write")?;
    let baseline = cv(verifier.prover(Arc::new(different.executable_with_native_crypto(&[], 0)?)))?
        .generate_baseline();
    let wrong = VmStarkVerifyingKey {
        mvk: verifier.agg_vk().as_ref().clone(),
        baseline,
    };
    assert!(verify_vm_stark_proof_decoded(&wrong, &proof).is_err());
    Ok(())
}
#[test]
fn native_crypto_rejects_bad_selectors_noncanonical_zero_division_and_bounds() -> Result<()> {
    let sdk = sdk()?;
    let mut canonical = vec![0; 64];
    canonical[0] = 7;
    canonical[32] = 11;
    let mut p = COORDINATE_MODULUS.to_vec();
    p.extend([0; 32]);
    let mut n = SCALAR_MODULUS.to_vec();
    n.extend([0; 32]);
    let mut g = point(k256::ProjectivePoint::GENERATOR);
    g.extend(point(k256::ProjectivePoint::GENERATOR));
    for (input, body) in [
        (
            canonical.clone(),
            "i32.const 2 i32.const 0 i32.const 0 i32.const 0 i32.const 32 call $op drop",
        ),
        (
            canonical.clone(),
            "i32.const 0 i32.const 6 i32.const 0 i32.const -1 i32.const -1 call $op drop",
        ),
        (
            p,
            "i32.const 0 i32.const 2 i32.const 0 i32.const 0 i32.const 32 call $op drop",
        ),
        (
            n,
            "i32.const 1 i32.const 4 i32.const -1 i32.const 0 i32.const 32 call $op drop",
        ),
        (
            vec![0; 64],
            "i32.const 1 i32.const 3 i32.const 0 i32.const 0 i32.const 32 call $op drop",
        ),
        (
            canonical.clone(),
            "i32.const 0 i32.const 0 i32.const 65505 i32.const 0 i32.const 32 call $op drop",
        ),
        (
            canonical,
            "i32.const 0 i32.const 4 i32.const -1 i32.const 65505 i32.const 32 call $op drop",
        ),
        (g, "i32.const 0 i32.const 64 call $add"),
    ] {
        let p = compile(input, body)?;
        let reference = p.execute_fluent_reference(&[], 0)?;
        assert!(
            reference.execution.trap.is_some(),
            "expected trap for {body}"
        );
        let (actual, _) = cv(sdk.execute_metered(
            Arc::new(p.executable_with_native_crypto(&[], 0)?),
            StdIn::default(),
        ))?;
        assert_eq!(actual, public(&reference), "{body}");
    }
    // Equality intentionally ignores dst, including an out-of-range value.
    let p = compile(
        vec![0; 64],
        "i32.const 0 i32.const 4 i32.const -1 i32.const 0 i32.const 32 call $op drop",
    )?;
    let reference = p.execute_fluent_reference(&[], 0)?;
    assert!(reference.execution.trap.is_none());
    let (actual, _) = cv(sdk.execute_metered(
        Arc::new(p.executable_with_native_crypto(&[], 0)?),
        StdIn::default(),
    ))?;
    assert_eq!(actual, public(&reference));
    Ok(())
}

#[test]
fn scalar_native_result_must_be_canonical_even_when_congruent() -> Result<()> {
    use openvm_instructions::{instruction::Instruction, LocalOpcode, VmOpcode};
    let mut input = vec![0; 64];
    input[0] = 7;
    input[32] = 11;
    let program=compile(input,"i32.const 1 i32.const 2 i32.const 0 i32.const 0 i32.const 32 call $op drop i32.const 0 i32.const 32 call $write")?;
    let mut invalid = program.executable_with_native_crypto(&[], 0)?;
    let n = SCALAR_MODULUS;
    let modulus_at = invalid
        .init_memory
        .keys()
        .filter_map(|&(space, at)| {
            (space == 2
                && (0..32).all(|i| {
                    invalid.init_memory.get(&(2, at + i)).copied().unwrap_or(0) == n[i as usize]
                }))
            .then_some(at)
        })
        .next()
        .unwrap();
    let base = modulus_at - 15392;
    let bad = (BigUint::from_bytes_le(&n) + 77u32).to_bytes_le();
    for (i, b) in bad.into_iter().enumerate() {
        invalid.init_memory.insert((2, base + 1152 + i as u32), b);
    }
    let opcode = VmOpcode::from_usize(
        openvm_algebra_transpiler::Rv32ModularArithmeticOpcode::MUL
            .global_opcode()
            .as_usize()
            + 8,
    );
    let mut replaced = 0;
    for entry in invalid
        .program
        .instructions_and_debug_infos
        .iter_mut()
        .flatten()
    {
        if entry.0.opcode == opcode {
            entry.0 = Instruction::from_usize(
                openvm_rv32im_transpiler::BaseAluOpcode::ADD.global_opcode(),
                [0, 0, 0, 1, 1, 0, 0],
            );
            replaced += 1;
        }
    }
    assert!(replaced > 0);
    let sdk = sdk()?;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sdk.prove(Arc::new(invalid), StdIn::default(), &[])
    }));
    if let Ok(Ok((proof, baseline))) = result {
        let vk = VmStarkVerifyingKey {
            mvk: sdk.agg_vk().as_ref().clone(),
            baseline,
        };
        assert!(
            verify_vm_stark_proof_decoded(&vk, &proof).is_err(),
            "unreduced scalar escaped the byte ABI"
        );
    }
    Ok(())
}

#[test]
fn square_root_hints_match_oracle_across_fields_aliases_alignments_and_boundaries() -> Result<()> {
    let mut input = vec![];
    let mut body = String::new();
    for (index, modulus) in [COORDINATE_MODULUS, SCALAR_MODULUS].iter().enumerate() {
        let p = BigUint::from_bytes_le(modulus);
        for alignment in 0..4 {
            for value in [
                BigUint::from(0u32),
                1u32.into(),
                4u32.into(),
                5u32.into(),
                &p - 1u32,
                &p - 2u32,
            ] {
                while input.len() % 4 != alignment {
                    input.push(0);
                }
                let at = input.len();
                let mut bytes = value.to_bytes_le();
                bytes.resize(32, 0);
                input.extend(bytes);
                input.extend([0xa5; 40]);
                // Every alignment, plus a partial dst/input alias. right is ignored.
                let dst = if alignment % 2 == 0 { at } else { at + 1 };
                body += &format!("i32.const {} i32.const {index} i32.const 5 i32.const {dst} i32.const {at} i32.const -1 call $op i32.store i32.const {dst} i32.const 32 call $write i32.const {} i32.const 4 call $write ",at+64,at+64);
            }
        }
    }
    // Exactly the last full 32-byte buffer; same input/output pointer.
    body += "i32.const 65504 i32.const 4 i32.store i32.const 0 i32.const 5 i32.const 65504 i32.const 65504 i32.const -1 call $op drop i32.const 65504 i32.const 32 call $write";
    let program = compile(input, &body)?;
    let expected = program.execute_fluent_reference(&[], 0)?;
    assert!(expected.execution.trap.is_none());
    let sdk = sdk()?;
    let exe = Arc::new(program.executable_with_native_crypto(&[], 0)?);
    let (actual, _) = cv(sdk.execute_metered(exe.clone(), StdIn::default()))?;
    assert_eq!(actual, public(&expected));
    let (proof, baseline) = cv(sdk.prove(exe, StdIn::default(), &[]))?;
    cv(verify_vm_stark_proof_decoded(
        &VmStarkVerifyingKey {
            mvk: sdk.agg_vk().as_ref().clone(),
            baseline,
        },
        &proof,
    ))?;
    Ok(())
}

#[test]
fn square_root_rejects_noncanonical_inputs_bad_selectors_and_bounds() -> Result<()> {
    let sdk = sdk()?;
    for (input, body) in [
        (
            vec![4; 32],
            "i32.const 2 i32.const 5 i32.const 0 i32.const 0 i32.const -1 call $op drop",
        ),
        (
            COORDINATE_MODULUS.to_vec(),
            "i32.const 0 i32.const 5 i32.const 0 i32.const 0 i32.const -1 call $op drop",
        ),
        (
            SCALAR_MODULUS.to_vec(),
            "i32.const 1 i32.const 5 i32.const 0 i32.const 0 i32.const -1 call $op drop",
        ),
        (
            vec![0; 32],
            "i32.const 0 i32.const 5 i32.const 0 i32.const 65505 i32.const -1 call $op drop",
        ),
        (
            vec![0; 32],
            "i32.const 1 i32.const 5 i32.const 65505 i32.const 0 i32.const -1 call $op drop",
        ),
    ] {
        let program = compile(input, body)?;
        let expected = program.execute_fluent_reference(&[], 0)?;
        assert!(expected.execution.trap.is_some());
        let (actual, _) = cv(sdk.execute_metered(
            Arc::new(program.executable_with_native_crypto(&[], 0)?),
            StdIn::default(),
        ))?;
        assert_eq!(actual, public(&expected), "{body}");
    }
    Ok(())
}

/// Replace only the untrusted hint-producing/read instructions. Ordinary field
/// checks and control flow remain intact. This is witness fault injection, not
/// a candidate executable accepted by the canonical verifier.
fn forged_sqrt_hints(
    exe: &openvm_instructions::exe::VmExe<openvm_stark_sdk::p3_baby_bear::BabyBear>,
    flag: u32,
    root: BigUint,
    non_qr: BigUint,
) -> openvm_instructions::exe::VmExe<openvm_stark_sdk::p3_baby_bear::BabyBear> {
    use openvm_instructions::{instruction::Instruction, LocalOpcode, SystemOpcode};
    use openvm_rv32im_transpiler::Rv32HintStoreOpcode;
    use openvm_stark_backend::p3_field::{PrimeCharacteristicRing, PrimeField32};
    let mut altered = exe.clone();
    let base = altered
        .init_memory
        .keys()
        .find_map(|&(space, at)| {
            (space == 2
                && (0..32).all(|i| {
                    altered.init_memory.get(&(2, at + i)).copied().unwrap_or(0)
                        == SCALAR_MODULUS[i as usize]
                }))
            .then(|| at - 15392)
        })
        .unwrap();
    for (offset, mut bytes) in [
        (1248, flag.to_le_bytes().to_vec()),
        (1280, root.to_bytes_le()),
        (1504, non_qr.to_bytes_le()),
    ] {
        bytes.resize(if offset == 1248 { 4 } else { 32 }, 0);
        for (i, byte) in bytes.into_iter().enumerate() {
            altered
                .init_memory
                .insert((2, base + offset + i as u32), byte);
        }
    }
    for entry in altered
        .program
        .instructions_and_debug_infos
        .iter_mut()
        .flatten()
    {
        let phantom = entry.0.opcode == SystemOpcode::PHANTOM.global_opcode()
            && [
                openvm_algebra_transpiler::ModularPhantom::HintSqrt as u32,
                openvm_algebra_transpiler::ModularPhantom::HintNonQr as u32,
            ]
            .contains(&(entry.0.c.as_canonical_u32() & 0xffff));
        if phantom || entry.0.opcode == Rv32HintStoreOpcode::HINT_STOREW.global_opcode() {
            // Preserve the supplied private witness words instead of filling
            // them from the honest SDK hint stream. All checks still execute.
            entry.0 = Instruction::phantom(
                openvm_instructions::PhantomDiscriminant(0),
                openvm_stark_sdk::p3_baby_bear::BabyBear::ZERO,
                openvm_stark_sdk::p3_baby_bear::BabyBear::ZERO,
                0,
            );
        }
    }
    altered
}

#[test]
fn forged_square_root_flags_roots_and_nonresidues_cannot_escape_constraints() -> Result<()> {
    let sdk = sdk()?;
    let mut proof_case = None;
    for index in 0..2 {
        let p = BigUint::from_bytes_le(if index == 0 {
            &COORDINATE_MODULUS
        } else {
            &SCALAR_MODULUS
        });
        for (value, flag, root, non_qr) in [
            (4u32, 1, BigUint::from(3u32), BigUint::from(1u32)), // wrong root
            (4, 2, 2u32.into(), 1u32.into()),                    // non-boolean flag
            (0, 0, 0u32.into(), 1u32.into()),                    // zero claimed nonsquare
            (4, 0, 2u32.into(), 1u32.into()), // fake nonresidue satisfies twisted equation
            (4, 1, &p + 2u32, 1u32.into()),   // congruent but unreduced root
        ] {
            let mut input = vec![0; 32];
            input[0] = value as u8;
            let program = compile(input, &format!("i32.const {index} i32.const 5 i32.const 0 i32.const 0 i32.const -1 call $op drop i32.const 0 i32.const 32 call $write"))?;
            let expected = program.execute_fluent_reference(&[], 0)?;
            assert!(expected.execution.trap.is_none());
            let exe = program.executable_with_native_crypto(&[], 0)?;
            let altered = Arc::new(forged_sqrt_hints(&exe, flag, root, non_qr));
            let (actual, _) = cv(sdk.execute_metered(altered.clone(), StdIn::default()))?;
            assert_ne!(
                actual,
                public(&expected),
                "forged hint escaped for field {index}, flag {flag}, value {value}"
            );
            assert_ne!(&actual[4..8], &[0; 4], "invalid witness did not trap");
            if index == 0 && value == 4 && flag == 0 {
                proof_case = Some((altered, Arc::new(exe)));
            }
        }
    }
    let (altered, expected) = proof_case.unwrap();
    let (proof, baseline) = cv(sdk.prove(altered, StdIn::default(), &[]))?;
    let vk = VmStarkVerifyingKey {
        mvk: sdk.agg_vk().as_ref().clone(),
        baseline,
    };
    cv(verify_vm_stark_proof_decoded(&vk, &proof))?;
    use openvm_stark_backend::p3_field::PrimeField32;
    assert_ne!(proof.user_pvs_proof.public_values[4].as_canonical_u32(), 0);
    // Fault-injected executables cannot be substituted for the verifier's own
    // reconstruction, even when their genuine proof only attests a trap.
    let baseline = cv(sdk.prover(expected))?.generate_baseline();
    assert!(verify_vm_stark_proof_decoded(
        &VmStarkVerifyingKey {
            mvk: vk.mvk,
            baseline
        },
        &proof
    )
    .is_err());
    Ok(())
}
