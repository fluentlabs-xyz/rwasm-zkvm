use anyhow::Result;
use openvm_stark_backend::p3_field::PrimeCharacteristicRing;
use rwasm_openvm::{CpuProver, Receipt, RwasmProgram};

#[test]
fn multiplication_proofs_cover_zero_and_wrapping_products() -> Result<()> {
    let program = RwasmProgram::compile(
        &wat::parse_str(
            r#"(module (func (export "main") (param i32 i32) (result i32) local.get 0 local.get 1 i32.mul))"#,
        )?,
        "main",
    )?;
    let mut prover = CpuProver::new()?;
    for inputs in [
        [0, u32::MAX],
        [u32::MAX, u32::MAX],
        [0x7fff_ffff, 0x7fff_ffff],
    ] {
        let (receipt, _) = prover.prove(&program, &inputs, 1000)?;
        assert_eq!(
            prover.verify(&program, &inputs, 1000, &receipt)?,
            program.execute_reference(&inputs, 1000)?
        );
    }
    Ok(())
}

#[test]
fn real_proof_roundtrip_and_adversarial_statement_checks() -> Result<()> {
    let program = RwasmProgram::compile(
        &wat::parse_str(include_str!("../../../fixtures/add.wat"))?,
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
    let mut with_custom_section = wat::parse_str(include_str!("../../../fixtures/add.wat"))?;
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
        (include_str!("../../../fixtures/add.wat"), 3),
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

#[test]
fn expanded_integer_chips_prove_and_bind_code_inputs_and_outputs() -> Result<()> {
    let mut body = "local.get 0\n".to_owned();
    for op in [
        "i32.eq",
        "i32.ne",
        "i32.lt_s",
        "i32.lt_u",
        "i32.gt_s",
        "i32.gt_u",
        "i32.le_s",
        "i32.le_u",
        "i32.ge_s",
        "i32.ge_u",
        "i32.shl",
        "i32.shr_s",
        "i32.shr_u",
        "i32.rotl",
        "i32.rotr",
    ] {
        body += &format!("local.get 0 local.get 1 {op} i32.xor\n");
    }
    for op in [
        "i32.eqz",
        "i32.clz",
        "i32.ctz",
        "i32.popcnt",
        "i32.extend8_s",
        "i32.extend16_s",
    ] {
        body += &format!("local.get 0 {op} i32.xor\n");
    }
    body += "local.get 0 local.get 1 local.get 2 select i32.xor";
    let wasm = wat::parse_str(format!(
        "(module (func (export \"main\") (param i32 i32 i32) (result i32) {body}))"
    ))?;
    let program = RwasmProgram::compile(&wasm, "main")?;
    let mut prover = CpuProver::new()?;
    let inputs = [0x8000_0000, u32::MAX, 0x8000_0000];
    let fuel = 100_000;
    let (mut receipt, metrics) = prover.prove(&program, &inputs, fuel)?;
    assert_eq!(
        prover.verify(&program, &inputs, fuel, &receipt)?,
        program.execute_reference(&inputs, fuel)?
    );
    for chip in ["shift", "lessthan"] {
        assert!(
            metrics
                .airs
                .iter()
                .any(|air| air.name.replace('_', "").to_lowercase().contains(chip)),
            "missing chip {chip}"
        );
    }
    assert!(prover
        .verify(&program, &[inputs[0], 31, inputs[2]], fuel, &receipt)
        .is_err());
    assert!(prover
        .verify(&program, &inputs, fuel - 1, &receipt)
        .is_err());
    // A program differing only in a signed/unsigned operation has a distinct statement,
    // even when the selected input happens to yield an identical result.
    let other_wasm = wat::parse_str(format!(
        "(module (func (export \"main\") (param i32 i32 i32) (result i32) {}))",
        body.replacen("i32.lt_s", "i32.lt_u", 1)
    ))?;
    let other = RwasmProgram::compile(&other_wasm, "main")?;
    assert_eq!(
        other.execute_reference(&inputs, fuel)?,
        program.execute_reference(&inputs, fuel)?
    );
    assert!(prover.verify(&other, &inputs, fuel, &receipt).is_err());
    receipt.outcome.result ^= 1;
    assert!(prover.verify(&program, &inputs, fuel, &receipt).is_err());
    Ok(())
}

#[test]
fn bitmix_fixture_proves_zero_and_masked_shift_boundaries() -> Result<()> {
    let wasm = wat::parse_str(include_str!("../../../fixtures/bitmix.wat"))?;
    let program = RwasmProgram::compile(&wasm, "main")?;
    let mut prover = CpuProver::new()?;
    for inputs in [[0, 32, 0], [u32::MAX, 0x8000_0000, 2]] {
        let (receipt, _) = prover.prove(&program, &inputs, 10000)?;
        assert_eq!(
            prover.verify(&program, &inputs, 10000, &receipt)?,
            program.execute_reference(&inputs, 10000)?
        );
    }
    Ok(())
}

#[test]
fn real_memory_proofs_cover_unaligned_accesses_and_dynamic_traps() -> Result<()> {
    let wasm = wat::parse_str(include_str!("../../../fixtures/memory.wat"))?;
    let program = RwasmProgram::compile(&wasm, "main")?;
    let mut prover = CpuProver::new()?;
    for inputs in [
        [1, 0x8765_4321],
        [65532, u32::MAX],
        [65533, 25],
        [u32::MAX, 25],
    ] {
        let fuel = 1000;
        let (receipt, _) = prover.prove(&program, &inputs, fuel)?;
        assert_eq!(
            prover.verify(&program, &inputs, fuel, &receipt)?,
            program.execute_reference(&inputs, fuel)?
        );
        let decoded = Receipt::from_bytes(&receipt.to_bytes()?)?;
        assert_eq!(
            prover.verify(&program, &inputs, fuel, &decoded)?,
            receipt.outcome
        );
        assert!(prover
            .verify(
                &program,
                &[inputs[0].wrapping_sub(1), inputs[1]],
                fuel,
                &receipt
            )
            .is_err());
        assert!(prover
            .verify(&program, &inputs, fuel - 1, &receipt)
            .is_err());
    }
    let narrow = RwasmProgram::compile(
        &wat::parse_str(
            r#"(module (memory 1)
        (func (export "main") (param i32 i32) (result i32)
            local.get 0 local.get 1 i32.store16
            local.get 0 i32.load16_s local.get 0 i32.load16_u i32.xor
            local.get 0 i32.load8_s i32.xor local.get 0 i32.load8_u i32.xor
            i32.const 9 local.get 1 i32.store8
            i32.const 9 i32.load8_u i32.xor memory.size i32.xor))"#,
        )?,
        "main",
    )?;
    let inputs = [3, 0x1234_80ff];
    let (receipt, _) = prover.prove(&narrow, &inputs, 1000)?;
    assert_eq!(
        prover.verify(&narrow, &inputs, 1000, &receipt)?,
        narrow.execute_reference(&inputs, 1000)?
    );
    Ok(())
}

#[test]
fn memory_proofs_bind_initial_data_and_memory_size() -> Result<()> {
    let source = include_str!("../../../fixtures/memory.wat");
    let program = RwasmProgram::compile(&wat::parse_str(source)?, "main")?;
    let mut prover = CpuProver::new()?;
    let inputs = [1, 0x1234_5678];
    let (mut receipt, _) = prover.prove(&program, &inputs, 1000)?;
    for changed in [
        source.replace("\\01", "\\02"),
        source.replace("(memory 1)", "(memory 2)"),
    ] {
        let other = RwasmProgram::compile(&wat::parse_str(changed)?, "main")?;
        assert_eq!(other.execute_reference(&inputs, 1000)?, receipt.outcome);
        assert!(prover.verify(&other, &inputs, 1000, &receipt).is_err());
    }
    receipt.outcome.result ^= 1;
    assert!(prover.verify(&program, &inputs, 1000, &receipt).is_err());
    Ok(())
}
