use anyhow::Result;
use rwasm_openvm::{CpuProver, Receipt, RwasmProgram};
fn compile(source: &str) -> Result<RwasmProgram> {
    RwasmProgram::compile(&wat::parse_str(source)?, "main")
}
fn check(prover: &CpuProver, p: &RwasmProgram, inputs: &[u32]) -> Result<()> {
    let required = p.execute_reference(inputs, 100000)?.fuel_consumed;
    for fuel in [
        0,
        required.saturating_sub(1),
        required,
        100000,
        1 << 32,
        (1 << 32) + 1,
        u64::MAX,
    ] {
        assert_eq!(
            prover.execute_lowered(p, inputs, fuel)?,
            p.execute_reference(inputs, fuel)?,
            "fuel {fuel} inputs {inputs:?} code {:?}",
            p.opcodes()
        );
    }
    Ok(())
}
#[test]
fn branches_loops_calls_and_recursion_match_canonical() -> Result<()> {
    let prover = CpuProver::new()?;
    let cases = [
        r#"(module (func (export "main") (param i32) (result i32) local.get 0 if (result i32) i32.const 42 else i32.const 7 end))"#,
        r#"(module (func (export "main") (param i32) (result i32) (local i32) block loop local.get 0 i32.eqz br_if 1 local.get 1 local.get 0 i32.add local.set 1 local.get 0 i32.const 1 i32.sub local.set 0 br 0 end end local.get 1))"#,
        r#"(module (func $f (param i32) (result i32) local.get 0 i32.const 3 i32.mul) (func (export "main") (param i32) (result i32) local.get 0 call $f i32.const 1 i32.add))"#,
        r#"(module (func $f (param i32) (result i32) local.get 0 i32.eqz if (result i32) i32.const 1 else local.get 0 local.get 0 i32.const 1 i32.sub call $f i32.mul end) (export "main" (func $f)))"#,
        r#"(module (func (export "main") (param i32) (result i32) block $a block $b block $c local.get 0 br_table $c $b $a end i32.const 3 return end i32.const 5 return end i32.const 7))"#,
    ];
    for case in cases {
        let p = compile(case)?;
        for value in [0, 1, 2, 5, 10] {
            check(&prover, &p, &[value])?;
        }
    }
    Ok(())
}
#[test]
fn dynamic_control_has_real_proofs_and_binds_inputs_and_fuel() -> Result<()> {
    let mut prover = CpuProver::new()?;
    let p = compile(
        r#"(module (func $f (param i32) (result i32) local.get 0 i32.const 1 i32.add) (func (export "main") (param i32) (result i32) local.get 0 if (result i32) local.get 0 call $f else i32.const 9 end))"#,
    )?;
    for value in [0, 7] {
        let inputs = [value];
        let (receipt, _) = prover.prove(&p, &inputs, 1000)?;
        let receipt = Receipt::from_bytes(&receipt.to_bytes()?)?;
        assert_eq!(
            prover.verify(&p, &inputs, 1000, &receipt)?,
            p.execute_reference(&inputs, 1000)?
        );
        assert!(prover.verify(&p, &[value + 1], 1000, &receipt).is_err());
        assert!(prover.verify(&p, &inputs, 999, &receipt).is_err());
    }
    let (receipt, _) = prover.prove(&p, &[7], 0)?;
    assert_eq!(
        prover.verify(&p, &[7], 0, &receipt)?,
        p.execute_reference(&[7], 0)?
    );
    Ok(())
}

#[test]
fn recursion_limits_and_execution_budget_fail_without_forged_results() -> Result<()> {
    let mut prover = CpuProver::new()?;
    let p = compile(r#"(module (func $f (export "main") (result i32) call $f))"#)?;
    let expected = p.execute_reference(&[], 100000)?;
    assert_eq!(expected.trap, Some(rwasm::TrapCode::StackOverflow as u8));
    assert_eq!(prover.execute_lowered(&p, &[], 100000)?, expected);
    let (receipt, _) = prover.prove(&p, &[], 100000)?;
    assert_eq!(prover.verify(&p, &[], 100000, &receipt)?, expected);
    let locals = "i32 ".repeat(40);
    let p = compile(&format!(
        r#"(module (func $f (export "main") (result i32) (local {locals}) call $f))"#
    ))?;
    let expected = p.execute_reference(&[], 100000)?;
    assert_eq!(expected.trap, Some(rwasm::TrapCode::StackOverflow as u8));
    assert_eq!(prover.execute_lowered(&p, &[], 100000)?, expected);
    let tail = compile(
        r#"(module (func $f (export "main") (param i32) (result i32) local.get 0 i32.eqz if (result i32) i32.const 42 else local.get 0 i32.const 1 i32.sub return_call $f end))"#,
    )?;
    let expected = tail.execute_reference(&[1500], 100000)?;
    assert_eq!(expected.result, 42);
    assert!(expected.trap.is_none());
    assert_eq!(prover.execute_lowered(&tail, &[1500], 100000)?, expected);
    let (receipt, _) = prover.prove(&tail, &[1500], 100000)?;
    assert_eq!(prover.verify(&tail, &[1500], 100000, &receipt)?, expected);
    let p = RwasmProgram::compile_with_limits(
        &wat::parse_str(
            r#"(module (func (export "main") (result i32) loop br 0 end unreachable))"#,
        )?,
        "main",
        rwasm_openvm::ResourceLimits {
            max_execution_steps: 64,
            ..Default::default()
        },
    )?;
    assert_eq!(
        prover.execute_lowered(&p, &[], 10)?,
        p.execute_reference(&[], 10)?
    );
    assert!(prover.execute_lowered(&p, &[], u64::MAX).is_err());
    assert!(prover.prove(&p, &[], u64::MAX).is_err());
    Ok(())
}

#[test]
fn recursion_through_an_indirect_tail_call_returns_at_every_depth() -> Result<()> {
    // `$a` calls `$b`, which tail-calls `$a` through the table. The canonical compiler used to
    // reserve one value-stack slot too few for that shuffle, and its interpreter trapped with
    // StackOverflow from a depth of 27 on. Both sides must return the Wasm result.
    let p = compile(
        r#"(module
          (type $t (func (param i32) (result i32)))
          (table 1 funcref) (elem (i32.const 0) $a)
          (func $a (type $t) local.get 0 i32.eqz
            if (result i32) i32.const 7
            else local.get 0 i32.const 1 i32.sub call $b end)
          (func $b (type $t) local.get 0 i32.const 0 return_call_indirect (type $t))
          (func (export "main") (param i32) (result i32) local.get 0 call $a))"#,
    )?;
    let mut prover = CpuProver::new()?;
    for depth in [0, 1, 26, 27, 28, 100, 500] {
        let expected = p.execute_reference(&[depth], 10_000_000)?;
        assert_eq!(expected.result, 7, "depth {depth}: {expected:?}");
        assert!(expected.trap.is_none(), "depth {depth}: {expected:?}");
        assert_eq!(prover.execute_lowered(&p, &[depth], 10_000_000)?, expected);
    }
    // One call frame per round: the canonical recursion limit still applies.
    let expected = p.execute_reference(&[2000], 10_000_000)?;
    assert_eq!(expected.trap, Some(rwasm::TrapCode::StackOverflow as u8));
    assert_eq!(prover.execute_lowered(&p, &[2000], 10_000_000)?, expected);
    let (receipt, _) = prover.prove(&p, &[27], 10_000_000)?;
    assert_eq!(prover.verify(&p, &[27], 10_000_000, &receipt)?.result, 7);
    Ok(())
}
