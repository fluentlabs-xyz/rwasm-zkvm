//! Compaction must preserve traps, exact budgets, protected dispatch and guest bytes.
use anyhow::Result;
use rwasm_openvm::{CompilerOptions, CpuProver, ResourceLimits, RwasmProgram};

fn compile(source: &str, fuel: bool, optimized: bool, budget: u32) -> Result<RwasmProgram> {
    RwasmProgram::compile_with_options(
        &wat::parse_str(source)?,
        "main",
        ResourceLimits {
            max_execution_steps: budget,
            ..Default::default()
        },
        CompilerOptions {
            fuel_metering: fuel,
            optimize_memory: optimized,
            preinitialize: false,
            ..Default::default()
        },
    )
}
fn switch() -> String {
    let mut body = String::from("block $out block $default ");
    for i in (0..8).rev() {
        body += &format!("block $c{i} ");
    }
    body += "local.get 0 br_table ";
    for i in 0..8 {
        body += &format!("$c{i} ");
    }
    body += "$default ";
    for i in 0..8 {
        body += &format!("end i32.const {} local.set 1 br $out ", 100 + i);
    }
    body += "end i32.const 999 local.set 1 end local.get 1";
    format!("(module (func (export \"main\") (param i32) (result i32) (local i32) {body}))")
}
fn memory() -> String {
    memory_repetitions(64)
}
fn memory_repetitions(count: u32) -> String {
    let mut body = String::new();
    for n in 1..=count {
        body += &format!("local.get 0 i32.const {n} i32.store local.get 0 i32.load global.set $g ");
    }
    format!(
        r#"(module (memory 1) (global $g (mut i32) (i32.const 7))
      (func $f (param i32) (result i32) {body} global.get $g)
      (func (export "main") (param i32) (result i32) local.get 0 call $f))"#
    )
}

#[test]
fn protected_switch_handles_every_case_and_unsigned_default() -> Result<()> {
    let vm = CpuProver::new()?;
    for fuel in [false, true] {
        for optimized in [false, true] {
            let p = compile(&switch(), fuel, optimized, 10000)?;
            for input in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1 << 31, u32::MAX] {
                assert_eq!(
                    vm.execute_lowered(&p, &[input], 10000)?,
                    p.execute_reference(&[input], 10000)?,
                    "case {input}, fuel {fuel}, optimized {optimized}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn shared_memory_paths_preserve_alignments_last_buffer_and_atomic_traps() -> Result<()> {
    let vm = CpuProver::new()?;
    let source = memory();
    for fuel in [false, true] {
        for optimized in [false, true] {
            let p = compile(&source, fuel, optimized, 10000)?;
            for address in [0, 1, 2, 3, 65532, 65533, 65535, u32::MAX] {
                assert_eq!(
                    vm.execute_lowered_with_memory(&p, &[address], 10000)?,
                    p.execute_reference_with_memory(&[address], 10000)?,
                    "address {address}, fuel {fuel}, optimized {optimized}"
                );
            }
        }
    }
    let old = compile(&source, false, false, 10000)?;
    let new = compile(&source, false, true, 10000)?;
    let before = CpuProver::lowering_stats(&old, &[1], 0)?;
    let after = CpuProver::lowering_stats(&new, &[1], 0)?;
    assert!(
        after.openvm_instructions < before.openvm_instructions,
        "before={before:?}, after={after:?}"
    );
    Ok(())
}

#[test]
fn deferred_charges_preserve_exact_budget_across_branches_and_traps() -> Result<()> {
    let vm = CpuProver::new()?;
    let cases = [
        switch(),
        r#"(module (memory 1) (global $g (mut i32) (i32.const 3))
          (func $f (param i32) (result i32)
             global.get $g i32.const 7 i32.mul global.set $g
             local.get 0 i32.const 65535 i32.and i32.load
             global.get $g i32.add)
          (func (export "main") (param i32) (result i32) local.get 0 call $f))"#
            .into(),
        r#"(module (func (export "main") (param i32) (result i32) (local i32)
          i32.const 0 local.set 1 block loop
            local.get 1 local.get 0 i32.ge_u br_if 1
            local.get 1 i32.const 1 i32.add local.set 1 br 0
          end end i32.const 100 local.get 0 i32.div_u))"#
            .into(),
    ];
    for source in cases {
        for fuel in [false, true] {
            for budget in 1..100 {
                let old = compile(&source, fuel, false, budget)?;
                let new = compile(&source, fuel, true, budget)?;
                for input in [0, 1, 3] {
                    for limit in [0, 10000] {
                        let a = vm.execute_lowered_with_memory(&old, &[input], limit);
                        let b = vm.execute_lowered_with_memory(&new, &[input], limit);
                        assert_eq!(
                            a.is_ok(),
                            b.is_ok(),
                            "budget {budget}, input {input}, fuel {fuel}, limit {limit}: {source}"
                        );
                        if let (Ok(a), Ok(b)) = (a, b) {
                            assert_eq!(a,b,"budget {budget}, input {input}, fuel {fuel}, limit {limit}: {source}");
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn deferred_charges_are_bounded_on_long_linear_blocks() -> Result<()> {
    let body = "i32.const 1 i32.add ".repeat(35000);
    let wasm = wat::parse_str(format!(
        r#"(module
      (func $f (param i32) (result i32) local.get 0 {body})
      (func (export "main") (param i32) (result i32) local.get 0 call $f))"#
    ))?;
    let vm = CpuProver::new()?;
    for budget in [1, 65534, 65535, 65536, 65537, 70000, 100000] {
        let run = |optimized| -> Result<_> {
            let p = RwasmProgram::compile_with_options(
                &wasm,
                "main",
                ResourceLimits {
                    max_compiled_instructions: 1 << 20,
                    max_native_instructions: 1 << 23,
                    max_execution_steps: budget,
                    ..Default::default()
                },
                CompilerOptions {
                    fuel_metering: false,
                    optimize_memory: optimized,
                    preinitialize: false,
                    ..Default::default()
                },
            )?;
            Ok(vm.execute_lowered(&p, &[7], 0))
        };
        let a = run(false)?;
        let b = run(true)?;
        assert_eq!(a.is_ok(), b.is_ok(), "budget {budget}");
        if let (Ok(a), Ok(b)) = (a, b) {
            assert_eq!(a, b);
            assert_eq!(a.result, 35007);
        }
    }
    Ok(())
}

#[test]
fn compacted_memory_and_dispatch_have_bound_real_proofs() -> Result<()> {
    let mut prover = CpuProver::new()?;
    for (source, input) in [
        (memory(), 1),
        (memory(), 65533),
        (switch(), u32::MAX),
        (switch(), 3),
    ] {
        let p = compile(&source, false, true, 10000)?;
        let old = compile(&source, false, false, 10000)?;
        let (receipt, _) = prover.prove(&p, &[input], 0)?;
        assert_eq!(
            prover.verify(&p, &[input], 0, &receipt)?,
            p.execute_reference(&[input], 0)?
        );
        assert!(prover.verify(&old, &[input], 0, &receipt).is_err());
        assert!(prover.verify(&p, &[input ^ 1], 0, &receipt).is_err());
    }
    Ok(())
}

#[test]
fn helper_islands_preserve_live_values_and_budget_on_large_memory_blocks() -> Result<()> {
    let source = memory_repetitions(4500);
    let vm = CpuProver::new()?;
    for fuel in [false, true] {
        let old = compile(&source, fuel, false, 1_000_000)?;
        let new = compile(&source, fuel, true, 1_000_000)?;
        for input in [0, 1, 2, 65532, 65533] {
            let expected = old.execute_reference_with_memory(&[input], 1_000_000)?;
            assert_eq!(
                vm.execute_lowered_with_memory(&new, &[input], 1_000_000)?,
                expected
            );
            assert_eq!(
                vm.execute_lowered_with_memory(&old, &[input], 1_000_000)?,
                expected
            );
        }
    }
    Ok(())
}
