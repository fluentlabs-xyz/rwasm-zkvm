//! Canonical RustCrypto oracle versus accelerated OpenVM recovery, with a real proof.
use anyhow::Result;
use k256::ecdsa::{RecoveryId, Signature, SigningKey, VerifyingKey};
use openvm_circuit::arch::SystemConfig;
use openvm_sdk::{
    config::{AggregationConfig, AppConfig},
    Sdk, StdIn,
};
use openvm_sdk_config::{SdkSystemConfig, SdkVmConfig};
use openvm_stark_backend::p3_field::{PrimeCharacteristicRing, PrimeField32};
use openvm_stark_sdk::config::app_params_with_100_bits_security;
use openvm_verify_stark_host::{verify_vm_stark_proof_decoded, vk::VmStarkVerifyingKey};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};
fn cv<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|e| anyhow::anyhow!("{e}"))
}
type Case = ([u8; 32], Vec<u8>, u8, Option<Vec<u8>>);
fn case(digest: [u8; 32], signature: Vec<u8>, id: u8) -> Case {
    let expected = RecoveryId::from_byte(id).and_then(|id| {
        Signature::from_slice(&signature).ok().and_then(|sig| {
            VerifyingKey::recover_from_prehash(&digest, &sig, id)
                .ok()
                .map(|key| key.to_encoded_point(false).as_bytes().to_vec())
        })
    });
    (digest, signature, id, expected)
}
fn vectors() -> Result<Vec<Case>> {
    let mut cases = vec![];
    for i in 1..=12u8 {
        let key = SigningKey::from_bytes((&[i; 32]).into())?;
        let digest: [u8; 32] = Sha256::digest([i, 0, 42]).into();
        let (sig, id) = key.sign_prehash_recoverable(&digest)?;
        cases.push(case(digest, sig.to_bytes().to_vec(), id.to_byte()));
        cases.push(case(digest, sig.to_bytes().to_vec(), id.to_byte() ^ 1));
        let mut high = sig.to_bytes().to_vec();
        let n = k256::U256::from_be_hex(
            "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141",
        );
        let s = k256::U256::from_be_slice(&high[32..]);
        use k256::elliptic_curve::bigint::Encoding;
        high[32..].copy_from_slice(&n.wrapping_sub(&s).to_be_bytes());
        cases.push(case(digest, high, id.to_byte() ^ 1));
    }
    for r in 1..=8u8 {
        for id in [2, 3] {
            let mut sig = vec![0; 64];
            sig[31] = r;
            sig[63] = 1;
            cases.push(case([0; 32], sig, id));
        }
    }
    for sig in [vec![0; 64], vec![0xff; 64], vec![1; 63], vec![1; 65]] {
        cases.push(case([3; 32], sig, 0));
    }
    for id in [4, 255] {
        cases.push(case([2; 32], vec![1; 64], id));
    }
    // Unreduced prehash encodings exercise the Wasm backend's normalization before
    // scalar division, including the scalar-order boundary and the largest digest.
    let n =
        k256::U256::from_be_hex("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141");
    use k256::elliptic_curve::bigint::Encoding;
    for digest in [
        n.to_be_bytes(),
        n.wrapping_sub(&k256::U256::ONE).to_be_bytes(),
        [255; 32],
    ] {
        let key = SigningKey::from_bytes((&[17; 32]).into())?;
        let (sig, id) = key.sign_prehash_recoverable(&digest)?;
        cases.push(case(digest, sig.to_bytes().to_vec(), id.to_byte()));
        cases.push(case(digest, sig.to_bytes().to_vec(), id.to_byte() ^ 1));
    }
    assert!(cases.iter().any(|c| c.2 == 2 && c.3.is_some()));
    assert!(cases.iter().any(|c| c.2 == 3 && c.3.is_some()));
    Ok(cases)
}
#[test]
#[ignore = "requires build-native-stf --signature-tests"]
fn accelerated_signature_recovery_matches_canonical_and_has_real_proof() -> Result<()> {
    prove_recovery("signature-test-stf.elf")
}
#[test]
#[ignore = "requires build-native-stf --signature-tests --field-signatures"]
fn field_signature_recovery_matches_canonical_and_has_real_proof() -> Result<()> {
    prove_recovery("signature-test-field-stf.elf")
}
fn prove_recovery(artifact: &str) -> Result<()> {
    let cases = vectors()?;
    let bytes = bincode::serialize(&cases)?;
    let expected: [u8; 32] = Sha256::digest(&bytes).into();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let elf = fs::read(root.join("artifacts/fluent-stf").join(artifact))?;
    let make_sdk = || -> Result<_> {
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
        cv(Sdk::builder()
            .app_config(AppConfig::new(
                config,
                app_params_with_100_bits_security(22),
            ))
            .agg_params(AggregationConfig::default().params)
            .build())
    };
    let sdk = make_sdk()?;
    let exe = cv(sdk.convert_to_exe(fluent_openvm_stf_bench::link::sparse_elf(&elf)?.as_slice()))?;
    let mut input = StdIn::default();
    input.write(&bytes);
    let (actual, _) = cv(sdk.execute_metered(exe.clone(), input.clone()))?;
    assert_eq!(actual, expected);
    // Execute the full oracle corpus in every mode. The field-only control proves
    // a bounded representative subset; full block proofs exercise the same primitive.
    let (bytes, expected, input) = if artifact.contains("field") {
        let mut selected = cases[..6].to_vec();
        for id in [2, 3] {
            selected.push(
                cases
                    .iter()
                    .find(|c| c.2 == id && c.3.is_some())
                    .unwrap()
                    .clone(),
            );
        }
        selected.extend_from_slice(&cases[52..]);
        let bytes = bincode::serialize(&selected)?;
        let expected: [u8; 32] = Sha256::digest(&bytes).into();
        let mut input = StdIn::default();
        input.write(&bytes);
        println!(
            "{} canonical cases executed; {} selected for the field proof",
            cases.len(),
            selected.len()
        );
        (bytes, expected, input)
    } else {
        (bytes, expected, input)
    };
    let _ = bytes;
    let (mut proof, _) = cv(sdk.prove(exe, input, &[]))?;
    let verifier = make_sdk()?;
    let expected_exe =
        cv(verifier.convert_to_exe(fluent_openvm_stf_bench::link::sparse_elf(&elf)?.as_slice()))?;
    let baseline = cv(verifier.prover(expected_exe))?.generate_baseline();
    let vk = VmStarkVerifyingKey {
        mvk: verifier.agg_vk().as_ref().clone(),
        baseline,
    };
    cv(verify_vm_stark_proof_decoded(&vk, &proof))?;
    let public: Vec<_> = proof
        .user_pvs_proof
        .public_values
        .iter()
        .map(|v| v.as_canonical_u32() as u8)
        .collect();
    assert_eq!(public, expected);
    proof.user_pvs_proof.public_values[0] += openvm_stark_sdk::p3_baby_bear::BabyBear::ONE;
    assert!(verify_vm_stark_proof_decoded(&vk, &proof).is_err());
    println!("canonical recovery proof independently verified");
    Ok(())
}

#[test]
#[ignore = "requires build-general-wasm.py --signature-tests"]
fn wasm_signature_recovery_matches_canonical_and_has_real_proof() -> Result<()> {
    check_wasm_recovery(false)
}
#[test]
#[ignore = "requires build-general-wasm.py --signature-tests --field-signatures"]
fn wasm_field_signature_recovery_matches_canonical() -> Result<()> {
    check_wasm_recovery(true)
}
fn check_wasm_recovery(field_only: bool) -> Result<()> {
    use rwasm_openvm::{CompilerOptions, FluentContext, ResourceLimits, RwasmProgram};
    let cases: Vec<_> = vectors()?
        .into_iter()
        .enumerate()
        .filter(|(i, _)| !field_only || *i < 9 || (36..44).contains(i) || *i >= 52)
        .map(|(_, c)| c)
        .collect();
    let bytes = bincode::serialize(&cases)?;
    let expected: [u8; 32] = Sha256::digest(&bytes).into();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let artifact = if field_only {
        "signature-test-field-stf.wasm"
    } else {
        "signature-test-stf.wasm"
    };
    let wasm = fs::read(root.join("artifacts/fluent-stf").join(artifact))?;
    let compile = if field_only {
        RwasmProgram::compile_fluent_with_options
    } else {
        RwasmProgram::compile_fluent_with_native_crypto
    };
    let program = compile(
        &wasm,
        "main",
        FluentContext {
            input: bytes,
            max_output_bytes: 32,
            ..Default::default()
        },
        ResourceLimits {
            max_wasm_bytes: 128 << 20,
            max_compiled_instructions: 1 << 22,
            max_native_instructions: 1 << 24,
            max_memory_pages: 4096,
            max_execution_steps: i32::MAX as u32,
        },
        CompilerOptions {
            fuel_metering: false,
            ..Default::default()
        },
    )?;
    let mut system = SystemConfig::default().with_public_values(64);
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
    let make_sdk = || {
        cv(Sdk::builder()
            .app_config(AppConfig::new(
                config.clone(),
                app_params_with_100_bits_security(24),
            ))
            .agg_params(AggregationConfig::default().params)
            .build())
    };
    let sdk = make_sdk()?;
    let exe = std::sync::Arc::new(program.executable_with_native_crypto(&[], 0)?);
    let (actual, segments) = cv(sdk.execute_metered(exe.clone(), StdIn::default()))?;
    println!(
        "Wasm recovery: {} native instructions, {} segments",
        segments.iter().map(|s| s.num_insns).sum::<u64>(),
        segments.len()
    );
    let mut public = vec![0; 64];
    public[28..32].copy_from_slice(&32u32.to_le_bytes());
    public[32..].copy_from_slice(fluentbase_types::keccak256(expected).as_slice());
    assert_eq!(actual, public);
    if !field_only {
        let (mut proof, _) = cv(sdk.prove(exe, StdIn::default(), &[]))?;
        let verifier = make_sdk()?;
        let expected_exe = std::sync::Arc::new(program.executable_with_native_crypto(&[], 0)?);
        let baseline = cv(verifier.prover(expected_exe))?.generate_baseline();
        let vk = VmStarkVerifyingKey {
            mvk: verifier.agg_vk().as_ref().clone(),
            baseline,
        };
        cv(verify_vm_stark_proof_decoded(&vk, &proof))?;
        let public: Vec<_> = proof
            .user_pvs_proof
            .public_values
            .iter()
            .map(|v| v.as_canonical_u32() as u8)
            .collect();
        assert_eq!(public, actual);
        proof.user_pvs_proof.public_values[0] += openvm_stark_sdk::p3_baby_bear::BabyBear::ONE;
        assert!(verify_vm_stark_proof_decoded(&vk, &proof).is_err());
        println!("Wasm full-ECC recovery proof independently verified");
    }
    println!(
        "{} Wasm recovery cases matched the canonical oracle",
        cases.len()
    );
    Ok(())
}
