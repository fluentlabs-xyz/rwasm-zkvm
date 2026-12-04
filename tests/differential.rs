use anyhow::Result;
use rwasm_openvm::{CpuProver, RwasmProgram};

fn compile(body: &str) -> Result<RwasmProgram> {
    let wasm = wat::parse_str(format!(
        "(module (func (export \"main\") (param i32 i32) (result i32) {body}))"
    ))?;
    RwasmProgram::compile(&wasm, "main")
}

#[test]
fn supported_integer_paths_match_the_canonical_interpreter() -> Result<()> {
    let prover = CpuProver::new()?;
    let pairs = [
        (0, 0),
        (17, 25),
        (u32::MAX, 1),
        (0x8000_0000, u32::MAX),
        (1234567, 9876543),
    ];
    for op in [
        "i32.add", "i32.sub", "i32.mul", "i32.and", "i32.or", "i32.xor",
    ] {
        let program = compile(&format!("local.get 0 local.get 1 {op}"))?;
        for (lhs, rhs) in pairs {
            for fuel in [0, 3, 4, 1000, u64::MAX] {
                let expected = program.execute_reference(&[lhs, rhs], fuel)?;
                let actual = prover.execute_lowered(&program, &[lhs, rhs], fuel)?;
                assert_eq!(actual, expected, "{op}, inputs={lhs},{rhs}, fuel={fuel}");
            }
        }
    }
    Ok(())
}

#[test]
fn locals_constants_and_explicit_traps_match() -> Result<()> {
    let prover = CpuProver::new()?;
    let sources = [
        include_str!("../fixtures/locals.wat"),
        r#"(module (func (export "main") (param i32 i32) (result i32)
            (local i32) local.get 2 local.get 0 i32.add local.set 2
            local.get 2 i32.const -1 i32.or local.tee 1 local.get 1 i32.and))"#,
        r#"(module (func (export "main") (param i32 i32) (result i32) unreachable))"#,
        r#"(module (func (export "main") (param i32 i32) (result i32) i32.const -2147483648))"#,
    ];
    for source in sources {
        let program = RwasmProgram::compile(&wat::parse_str(source)?, "main")?;
        for inputs in [[0, 0], [17, 25], [u32::MAX, 1]] {
            for fuel in [0, 1, 4, 1000] {
                assert_eq!(
                    prover.execute_lowered(&program, &inputs, fuel)?,
                    program.execute_reference(&inputs, fuel)?
                );
            }
        }
    }
    Ok(())
}

#[test]
fn unsupported_programs_and_signatures_fail_explicitly() -> Result<()> {
    for source in [
        r#"(module (memory 5) (func (export "main") (result i32) i32.const 0))"#,
        r#"(module (import "host" "f" (func)) (func (export "main") (result i32) i32.const 0))"#,
        r#"(module (func (export "main") (param i64) (result i32) i32.const 0))"#,
        r#"(module (func (export "main") (param i32) (result i32) local.get 0 if (result i32) i32.const 1 else i32.const 2 end))"#,
        r#"(module (func (export "main") (param i32 i32) (result i32) local.get 0 local.get 1 i32.div_u))"#,
        r#"(module (func (export "main") (result i32) i32.const 1) (func))"#,
        r#"(module (func (export "main")))"#,
        r#"(module (func $f (export "main") (result i32) return_call $f))"#,
    ] {
        assert!(
            RwasmProgram::compile(&wat::parse_str(source)?, "main").is_err(),
            "accepted unsupported program: {source}"
        );
    }
    assert!(RwasmProgram::compile(b"not wasm", "main").is_err());
    assert!(CpuProver::lowering_stats(&compile("local.get 0")?, &[], 1000).is_err());
    Ok(())
}

#[test]
fn long_chains_reuse_registers_without_overwriting_live_aliases() -> Result<()> {
    let prover = CpuProver::new()?;
    for count in [1, 32, 64, 128, 512] {
        let body = "local.get 0 local.get 1 i32.add local.set 0\n".repeat(count) + "local.get 0";
        let program = compile(&body)?;
        for inputs in [[17, 25], [u32::MAX, 0x8000_0001]] {
            assert_eq!(
                prover.execute_lowered(&program, &inputs, 1_000_000)?,
                program.execute_reference(&inputs, 1_000_000)?
            );
        }
    }
    Ok(())
}

#[test]
fn excessive_register_pressure_is_rejected_before_execution() -> Result<()> {
    let mut body = (1..=40)
        .map(|value| format!("i32.const {value}\n"))
        .collect::<String>();
    body.push_str(&"i32.add\n".repeat(39));
    let program = compile(&body)?;
    let error = CpuProver::lowering_stats(&program, &[17, 25], 1_000_000).unwrap_err();
    assert!(error.to_string().contains("register pressure"));
    Ok(())
}
