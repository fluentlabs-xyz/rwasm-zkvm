use anyhow::Result;
use rwasm_openvm::{CompilerOptions, CpuProver, ResourceLimits, RwasmProgram};

fn compile(wat: &str, fuel: bool, optimized: bool) -> Result<RwasmProgram> {
    RwasmProgram::compile_with_options(
        &wat::parse_str(wat)?,
        "main",
        ResourceLimits::default(),
        CompilerOptions {
            fuel_metering: fuel,
            stack_cache: optimized,
            register_ir: optimized,
            preinitialize: optimized,
            optimize_memory: optimized,
        },
    )
}

#[test]
fn optimization_profiles_preserve_canonical_outcome_and_memory() -> Result<()> {
    let vm = CpuProver::new()?;
    let cases = [
        r#"(module (memory 1) (data (i32.const 8) "abcd") (global $g (mut i32) (i32.const 9))
        (func (export "main") (param i32) (result i32) (local i32 i32)
          local.get 0 local.set 1
          i32.const 2 local.tee 2 local.get 1 i32.add local.set 1
          local.get 1 local.get 2 i32.add global.get $g i32.add
          i32.const 8 i32.load i32.xor))"#,
        r#"(module (memory 1) (data $d "abc") (func (export "main") (param i32) (result i32)
          i32.const 0 i32.const 0 i32.const 3 memory.init $d data.drop $d
          i32.const 10 i32.const 0 i32.const 3 memory.copy
          local.get 0 if (result i32) i32.const 10 i32.load8_u else i32.const 0 end))"#,
        r#"(module (memory 1) (func (export "main") (param i32) (result i32)
          i32.const 0 i32.const 65535 local.get 0 select i32.load))"#,
        r#"(module (memory 1) (func (export "main") (param i32) (result i32)
          local.get 0 if (result i32) i32.const 0 else i32.const 65535 end i32.load))"#,
        r#"(module (memory 1) (global $g (mut i32) (i32.const 8))
        (func $f (param i32) (result i32) local.get 0 i32.const 1 i32.add)
        (table 1 funcref) (elem (i32.const 0) $f)
        (func (export "main") (param i32) (result i32)
          local.get 0 i32.const 0 call_indirect (param i32) (result i32) global.get $g i32.add))"#,
        r#"(module (memory 0) (data (i32.const 0) "x")
        (func (export "main") (param i32) (result i32) local.get 0))"#,
        r#"(module (memory 1) (func (export "main") (param i32) (result i32)
           i32.const 65532 i32.const 42 i32.store
           i32.const 65532 i32.load drop
           i32.const 65532 i32.const 1 i32.add i32.load))"#,
        r#"(module (memory 1) (func (export "main") (param i32) (result i32) (local i32)
           i32.const 0 local.set 1
           block loop local.get 1 local.get 0 i32.ge_u br_if 1
             local.get 1 i32.const 1 i32.add local.set 1 br 0 end end
           local.get 1))"#,
    ];
    for wat in cases {
        for fuel in [false, true] {
            for optimized in [false, true] {
                let program = compile(wat, fuel, optimized)?;
                for input in [0, 1, 3] {
                    for limit in [0, 1, 100_000] {
                        let reference = program.execute_reference_with_memory(&[input], limit)?;
                        let actual = vm.execute_lowered_with_memory(&program, &[input], limit)?;
                        assert_eq!(actual, reference, "fuel={fuel}, optimized={optimized}, input={input}, limit={limit}, {wat}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn unmetered_proof_is_real_and_cannot_verify_as_metered() -> Result<()> {
    let wat = r#"(module (memory 1) (data (i32.const 1) "abc")
        (func $f (param i32) (result i32) local.get 0 i32.const 1 i32.add)
        (func (export "main") (param i32) (result i32)
          local.get 0 call $f i32.const 1 i32.load8_u i32.add))"#;
    let program = compile(wat, false, true)?;
    let metered = compile(wat, true, true)?;
    assert_ne!(program.code_hash(), metered.code_hash());
    let mut prover = CpuProver::new()?;
    let (receipt, metrics) = prover.prove(&program, &[5], 0)?;
    assert!(metrics.receipt_bytes > 1000);
    let outcome = prover.verify(&program, &[5], 0, &receipt)?;
    assert_eq!(outcome.result, 103);
    assert_eq!((outcome.fuel_consumed, outcome.fuel_remaining), (0, 0));
    assert!(prover.verify(&metered, &[5], 100_000, &receipt).is_err());
    assert!(prover.verify(&program, &[6], 0, &receipt).is_err());
    let changed = compile(&wat.replace("abc", "abd"), false, true)?;
    assert!(prover.verify(&changed, &[5], 0, &receipt).is_err());
    let uncached = compile(wat, false, false)?;
    assert!(prover.verify(&uncached, &[5], 0, &receipt).is_err());
    Ok(())
}

#[test]
fn unmetered_profile_rejects_fuel_observing_imports() -> Result<()> {
    for (signature, body) in [
        ("(result i64)", "call $f drop"),
        ("(param i64)", "i64.const 1 call $f"),
    ] {
        let name = if signature.contains("result") {
            "_fuel"
        } else {
            "_charge_fuel"
        };
        let wasm = wat::parse_str(format!(
            r#"(module
            (import "fluentbase_v1preview" "{name}" (func $f {signature}))
            (func (export "main") {body}))"#
        ))?;
        let context = rwasm_openvm::FluentContext {
            input: vec![],
            return_data: vec![],
            state: 0,
            max_output_bytes: 4096,
        };
        assert!(RwasmProgram::compile_fluent_with_options(
            &wasm,
            "main",
            context,
            ResourceLimits::default(),
            CompilerOptions {
                fuel_metering: false,
                ..Default::default()
            }
        )
        .is_err());
    }
    Ok(())
}

#[test]
fn register_eviction_and_aliasing_preserve_locals() -> Result<()> {
    let mut body = String::new();
    for index in 1..=20 {
        body += &format!("i32.const {index} local.set {index} ");
    }
    body += "local.get 1 local.tee 2 drop local.get 2 ";
    for index in 3..=20 {
        body += &format!("local.get {index} i32.add ");
    }
    let wat = format!(
        "(module (func (export \"main\") (param i32) (result i32) (local {}) {body}))",
        "i32 ".repeat(20)
    );
    let program = compile(&wat, false, true)?;
    let vm = CpuProver::new()?;
    assert_eq!(
        vm.execute_lowered(&program, &[0], 0)?,
        program.execute_reference(&[0], 0)?
    );
    Ok(())
}

#[test]
fn precomputed_initialization_preserves_the_execution_budget_boundary() -> Result<()> {
    let wasm = wat::parse_str(
        r#"(module (memory 1) (data (i32.const 8) "abc")
      (global i32 (i32.const 7))
      (func (export "main") (result i32) i32.const 8 i32.load8_u global.get 0 i32.add))"#,
    )?;
    let vm = CpuProver::new()?;
    for budget in 1..40 {
        let limits = ResourceLimits {
            max_execution_steps: budget,
            ..Default::default()
        };
        let make = |preinitialize| {
            RwasmProgram::compile_with_options(
                &wasm,
                "main",
                limits,
                CompilerOptions {
                    fuel_metering: false,
                    preinitialize,
                    ..Default::default()
                },
            )
        };
        let normal = vm.execute_lowered(&make(false)?, &[], 0);
        let precomputed = vm.execute_lowered(&make(true)?, &[], 0);
        assert_eq!(normal.is_ok(), precomputed.is_ok(), "budget={budget}");
        if let (Ok(a), Ok(b)) = (normal, precomputed) {
            assert_eq!(a, b);
        }
    }
    Ok(())
}

#[test]
fn unmetered_output_specialization_preserves_empty_and_dynamic_journals() -> Result<()> {
    use rwasm_openvm::{FluentContext, FluentProver};
    let context = FluentContext {
        input: vec![],
        return_data: vec![],
        state: 0,
        max_output_bytes: 4096,
    };
    let options = CompilerOptions {
        fuel_metering: false,
        ..Default::default()
    };
    let empty = RwasmProgram::compile_fluent_with_options(
        &wat::parse_str(r#"(module (func (export "main")))"#)?,
        "main",
        context.clone(),
        ResourceLimits::default(),
        options,
    )?;
    let mut prover = FluentProver::new()?;
    let (mut receipt, _) = prover.prove(&empty, &[], 0)?;
    assert!(prover.verify(&empty, &[], 0, &receipt)?.output.is_empty());
    receipt.outcome.output.push(1);
    assert!(prover.verify(&empty, &[], 0, &receipt).is_err());
    for body in [
        "i32.const 0 i32.const 3 call $write",
        "i32.const 0 if i32.const 0 i32.const 3 call $write end",
    ] {
        let wasm = wat::parse_str(format!(
            r#"(module
          (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
          (memory 1) (data (i32.const 0) "abc")
          (func (export "main") {body}))"#
        ))?;
        let program = RwasmProgram::compile_fluent_with_options(
            &wasm,
            "main",
            context.clone(),
            ResourceLimits::default(),
            options,
        )?;
        assert_eq!(
            prover.execute_with_memory(&program, &[], 0)?,
            program.execute_fluent_reference_with_memory(&[], 0)?
        );
        let (receipt, _) = prover.prove(&program, &[], 0)?;
        assert_eq!(
            prover.verify(&program, &[], 0, &receipt)?,
            program.execute_fluent_reference(&[], 0)?
        );
    }
    Ok(())
}
