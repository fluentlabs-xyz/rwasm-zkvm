use anyhow::Result;
use rwasm_openvm::{CompilerOptions, CpuProver, ResourceLimits, RwasmProgram};

fn compile(
    wasm: &[u8],
    fuel: bool,
    register_ir: bool,
    limits: ResourceLimits,
) -> Result<RwasmProgram> {
    RwasmProgram::compile_with_options(
        wasm,
        "main",
        limits,
        CompilerOptions {
            fuel_metering: fuel,
            register_ir,
            ..Default::default()
        },
    )
}

const LOOP: &str = r#"(module (memory 1)
  (func (export "main") (param i32) (result i32) (local i32 i32)
    i32.const 7 local.set 2
    block $done loop $loop
      local.get 0 i32.eqz br_if $done
      local.get 0 i32.const 1 i32.and
      if local.get 1 local.get 2 i32.add local.set 1
      else local.get 1 i32.const 3 i32.add local.set 1 end
      local.get 0 i32.const 1 i32.sub local.set 0
      br $loop
    end end
    i32.const 8 local.get 1 i32.store
    local.get 1))"#;

#[test]
fn register_ir_is_an_explicit_compiler_policy() -> Result<()> {
    assert!(!CompilerOptions::default().register_ir);
    let wasm = wat::parse_str(LOOP)?;
    let default = RwasmProgram::compile(&wasm, "main")?;
    let enabled = compile(&wasm, true, true, ResourceLimits::default())?;
    assert_ne!(default.code_hash(), enabled.code_hash());
    assert_eq!(
        CpuProver::lowering_stats(&default, &[2], 100_000)?.register_ir_nodes,
        0
    );
    assert!(CpuProver::lowering_stats(&enabled, &[2], 100_000)?.register_ir_nodes > 0);
    Ok(())
}

#[test]
fn cfg_joins_loops_barriers_and_switches_match_canonical_memory() -> Result<()> {
    let vm = CpuProver::new()?;
    let cases = [
        LOOP,
        r#"(module (memory 1)
          (func $f (param i32) (result i32 i32) local.get 0 i32.const 2)
          (func (export "main") (param i32) (result i32) (local i32)
            block loop local.get 0 i32.eqz br_if 1
              local.get 0 call $f i32.add local.get 1 i32.add local.set 1
              i32.const 0 i32.const 65 i32.const 3 memory.fill
              local.get 0 i32.const 1 i32.sub local.set 0 br 0 end end
            local.get 1))"#,
        r#"(module (func (export "main") (param i32) (result i32) (local i32)
          block $out block $two block $one block $zero
            local.get 0 br_table $zero $one $two
          end i32.const 11 local.set 1 br $out
          end i32.const 22 local.set 1 br $out
          end i32.const 33 local.set 1 end local.get 1))"#,
        r#"(module (memory 1)
          (func (export "main") (param i32) (result i32)
            local.get 0 if (result i32 i32) i32.const 0 i32.const 42
            else i32.const 65535 i32.const 13 end
            i32.store i32.const 0 i32.load))"#,
        r#"(module (func $rec (param i32) (result i32)
          local.get 0 i32.eqz if (result i32) i32.const 1
          else local.get 0 local.get 0 i32.const 1 i32.sub call $rec i32.mul end)
          (func (export "main") (param i32) (result i32) local.get 0 call $rec))"#,
        r#"(module (func (export "main") (param i32) (result i32)
          local.get 0 if (result i32) i32.const 1 local.get 0 i32.div_u
          else i32.const -2147483648 i32.const -1 i32.div_s end))"#,
    ];
    for source in cases {
        let wasm = wat::parse_str(source)?;
        for fuel in [false, true] {
            for enabled in [false, true] {
                let p = compile(&wasm, fuel, enabled, ResourceLimits::default())?;
                for input in [0, 1, 2, 5] {
                    let consumed = p.execute_reference(&[input], 100_000)?.fuel_consumed;
                    for limit in [0, 1, consumed.saturating_sub(1), consumed, 100_000] {
                        assert_eq!(
                            vm.execute_lowered_with_memory(&p, &[input], limit)?,
                            p.execute_reference_with_memory(&[input], limit)?,
                            "IR={enabled} fuel={fuel} input={input} limit={limit}: {source}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn register_pressure_aliases_and_loop_carried_locals_match() -> Result<()> {
    let vm = CpuProver::new()?;
    let mut body = String::new();
    for n in 1..=24 {
        body += &format!("i32.const {n} local.set {n} ");
    }
    body += "block loop local.get 0 i32.eqz br_if 1 ";
    for n in 1..=24 {
        body += &format!("local.get {n} local.get 0 i32.add local.set {n} ");
    }
    body +=
        "local.get 1 local.tee 2 drop local.get 0 i32.const 1 i32.sub local.set 0 br 0 end end ";
    body += "local.get 1 ";
    for n in 2..=24 {
        body += &format!("local.get {n} i32.xor ");
    }
    let wasm = wat::parse_str(format!(
        "(module (func (export \"main\") (param i32) (result i32) (local {}) {body}))",
        "i32 ".repeat(24)
    ))?;
    for fuel in [false, true] {
        let p = compile(&wasm, fuel, true, ResourceLimits::default())?;
        for input in [0, 1, 3, 10] {
            assert_eq!(
                vm.execute_lowered(&p, &[input], 100_000)?,
                p.execute_reference(&[input], 100_000)?
            );
        }
    }
    Ok(())
}

#[test]
fn register_ir_reduces_loop_code_and_has_an_authenticated_real_proof() -> Result<()> {
    let wasm = wat::parse_str(LOOP)?;
    let p = compile(&wasm, false, true, ResourceLimits::default())?;
    let old = compile(&wasm, false, false, ResourceLimits::default())?;
    let before = CpuProver::lowering_stats(&old, &[5], 0)?;
    let after = CpuProver::lowering_stats(&p, &[5], 0)?;
    assert!(after.register_ir_nodes > 0 && after.register_ir_regions > 0);
    assert_eq!(before.register_ir_nodes, 0);
    assert!(
        after.openvm_instructions < before.openvm_instructions,
        "before={before:?} after={after:?}"
    );
    let mut prover = CpuProver::new()?;
    let (receipt, _) = prover.prove(&p, &[5], 0)?;
    assert_eq!(
        prover.verify(&p, &[5], 0, &receipt)?,
        p.execute_reference(&[5], 0)?
    );
    assert!(prover.verify(&old, &[5], 0, &receipt).is_err());
    assert!(prover.verify(&p, &[6], 0, &receipt).is_err());
    let changed = compile(
        &wat::parse_str(LOOP.replace("i32.const 7", "i32.const 9"))?,
        false,
        true,
        ResourceLimits::default(),
    )?;
    assert!(prover.verify(&changed, &[5], 0, &receipt).is_err());
    Ok(())
}

#[test]
fn register_ir_preserves_exact_service_budget_boundary() -> Result<()> {
    let wasm = wat::parse_str(LOOP)?;
    let vm = CpuProver::new()?;
    for budget in 1..100 {
        let limits = ResourceLimits {
            max_execution_steps: budget,
            ..Default::default()
        };
        let old = vm.execute_lowered(&compile(&wasm, false, false, limits)?, &[2], 0);
        let new = vm.execute_lowered(&compile(&wasm, false, true, limits)?, &[2], 0);
        assert_eq!(old.is_ok(), new.is_ok(), "budget={budget}");
        if let (Ok(a), Ok(b)) = (old, new) {
            assert_eq!(a, b, "budget={budget}");
        }
    }
    Ok(())
}
