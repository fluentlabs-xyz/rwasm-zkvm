use anyhow::Result;
use openvm_stark_backend::p3_field::PrimeCharacteristicRing;
use rwasm_openvm::{CpuProver, Receipt, RwasmProgram};

#[test]
fn real_proof_roundtrip_and_adversarial_statement_checks() -> Result<()> {
    let program = RwasmProgram::compile(
        &wat::parse_str(include_str!("../fixtures/add.wat"))?,
        "main",
    )?;
    let inputs = [u32::MAX, 2];
    let fuel = 1000;
    let mut prover = CpuProver::new()?;
    let (receipt, metrics) = prover.prove(&program, &inputs, fuel)?;
    let bytes = receipt.to_bytes()?;
    assert_eq!(metrics.receipt_bytes, bytes.len());
    let decoded = Receipt::from_bytes(&bytes)?;
    assert_eq!(
        prover.verify(&program, &inputs, fuel, &decoded)?,
        program.execute_reference(&inputs, fuel)?
    );

    let mut forged = decoded.clone();
    forged.outcome.result ^= 1;
    assert!(prover.verify(&program, &inputs, fuel, &forged).is_err());
    forged = decoded.clone();
    forged.outcome.fuel_remaining += 1;
    assert!(prover.verify(&program, &inputs, fuel, &forged).is_err());
    forged = decoded.clone();
    forged.outcome.trap = Some(9);
    assert!(prover.verify(&program, &inputs, fuel, &forged).is_err());
    forged = decoded.clone();
    forged.proof.user_public_values.public_values[0] +=
        openvm_stark_sdk::p3_baby_bear::BabyBear::ONE;
    assert!(prover.verify(&program, &inputs, fuel, &forged).is_err());
    forged = decoded.clone();
    forged.proof.per_segment.clear();
    assert!(prover.verify(&program, &inputs, fuel, &forged).is_err());
    forged = decoded.clone();
    forged.proof.per_segment[0].trace_vdata[0]
        .as_mut()
        .unwrap()
        .cached_commitments[0][0] += openvm_stark_sdk::p3_baby_bear::BabyBear::ONE;
    assert!(prover.verify(&program, &inputs, fuel, &forged).is_err());
    assert!(prover
        .verify(&program, &[u32::MAX, 3], fuel, &decoded)
        .is_err());
    assert!(prover
        .verify(&program, &[u32::MAX - 1, 3], fuel, &decoded)
        .is_err()); // Same arithmetic result, different invocation.
    assert!(prover
        .verify(&program, &inputs, fuel + 1, &decoded)
        .is_err());

    let other = RwasmProgram::compile(
        &wat::parse_str(
            r#"(module (func (export "main") (param i32 i32) (result i32) local.get 0 local.get 1 i32.sub))"#,
        )?,
        "main",
    )?;
    assert!(prover.verify(&other, &inputs, fuel, &decoded).is_err());
    // Even semantically irrelevant canonical bytes must remain bound to the statement.
    let mut with_custom_section = wat::parse_str(include_str!("../fixtures/add.wat"))?;
    with_custom_section.extend_from_slice(&[0, 2, 1, b'x']);
    let same_math = RwasmProgram::compile(&with_custom_section, "main")?;
    assert_ne!(same_math.code_hash(), program.code_hash());
    assert!(prover.verify(&same_math, &inputs, fuel, &decoded).is_err());

    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(Receipt::from_bytes(&trailing).is_err());
    assert!(Receipt::from_bytes(&bytes[..bytes.len() / 2]).is_err());
    Ok(())
}

#[test]
fn out_of_fuel_and_unreachable_have_verified_status_and_fuel() -> Result<()> {
    let mut prover = CpuProver::new()?;
    for (source, fuel) in [
        (include_str!("../fixtures/add.wat"), 3),
        (
            r#"(module (func (export "main") (param i32 i32) (result i32) unreachable))"#,
            1000,
        ),
    ] {
        let program = RwasmProgram::compile(&wat::parse_str(source)?, "main")?;
        let (receipt, _) = prover.prove(&program, &[17, 25], fuel)?;
        let actual = prover.verify(&program, &[17, 25], fuel, &receipt)?;
        assert_eq!(actual, program.execute_reference(&[17, 25], fuel)?);
        assert!(actual.trap.is_some());
    }
    Ok(())
}

#[test]
fn long_chain_generates_a_real_proof_with_reused_registers() -> Result<()> {
    let body = "local.get 0 local.get 1 i32.add local.set 0\n".repeat(256) + "local.get 0";
    let wasm = wat::parse_str(format!(
        "(module (func (export \"main\") (param i32 i32) (result i32) {body}))"
    ))?;
    let program = RwasmProgram::compile(&wasm, "main")?;
    let mut prover = CpuProver::new()?;
    let (receipt, _) = prover.prove(&program, &[17, 25], 1_000_000)?;
    assert_eq!(
        prover.verify(&program, &[17, 25], 1_000_000, &receipt)?,
        program.execute_reference(&[17, 25], 1_000_000)?
    );
    Ok(())
}
