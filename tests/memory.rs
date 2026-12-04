use anyhow::Result;
use rwasm_openvm::{CpuProver, RwasmProgram};

fn compile(body: &str, declarations: &str) -> Result<RwasmProgram> {
    RwasmProgram::compile(
        &wat::parse_str(format!(
            "(module {declarations} (func (export \"main\") (param i32 i32) (result i32) {body}))"
        ))?,
        "main",
    )
}

fn check(prover: &CpuProver, program: &RwasmProgram, inputs: &[u32]) -> Result<()> {
    for fuel in [0, 1, 3, 4, 8, 1000, u64::MAX] {
        assert_eq!(
            prover.execute_lowered(program, inputs, fuel)?,
            program.execute_reference(inputs, fuel)?,
            "inputs={inputs:?}, fuel={fuel}"
        );
    }
    Ok(())
}

#[test]
fn loads_match_byte_order_sign_extension_alignment_and_bounds() -> Result<()> {
    let prover = CpuProver::new()?;
    for op in [
        "i32.load",
        "i32.load8_s",
        "i32.load8_u",
        "i32.load16_s",
        "i32.load16_u",
    ] {
        for offset in [0, 1, 3, 65534, 65535, 65536, u32::MAX] {
            let program = compile(
                &format!("local.get 0 {op} offset={offset}"),
                r#"(memory 1) (data (i32.const 0) "\01\23\45\67\80\ab\cd\ff")"#,
            )?;
            for address in [
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                65532,
                65533,
                65534,
                65535,
                65536,
                0x8000_0000,
                u32::MAX,
            ] {
                check(&prover, &program, &[address, 0])?;
            }
        }
    }
    Ok(())
}

#[test]
fn stores_preserve_other_bytes_and_trap_before_any_partial_write() -> Result<()> {
    let prover = CpuProver::new()?;
    for store in ["i32.store", "i32.store8", "i32.store16"] {
        for offset in [0, 1, 65534, 65535, u32::MAX] {
            let program = compile(
                &format!("local.get 0 local.get 1 {store} offset={offset} i32.const 0"),
                r#"(memory 1) (data (i32.const 0) "abcdefgh") (data (i32.const 65528) "ABCDEFGH")"#,
            )?;
            for address in [0, 1, 3, 4, 65532, 65533, 65534, 65535, 65536, u32::MAX] {
                for value in [0, 0x8765_4321, u32::MAX] {
                    let inputs = [address, value];
                    assert_eq!(
                        prover.execute_lowered_with_memory(&program, &inputs, 1000)?,
                        program.execute_reference_with_memory(&inputs, 1000)?,
                        "{store} offset={offset}, inputs={inputs:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn initialization_overlaps_size_and_zero_page_memory_match() -> Result<()> {
    let prover = CpuProver::new()?;
    for declarations in [
        "(memory 0)",
        "(memory 1)",
        "(memory 4)",
        r#"(memory 1 8) (data (i32.const 1) "abcdefgh") (data (i32.const 3) "XY")"#,
        r#"(memory 1) (data (i32.const 65536) "")"#,
    ] {
        let program = compile("memory.size", declarations)?;
        check(&prover, &program, &[17, 25])?;
        assert_eq!(
            prover.execute_lowered_with_memory(&program, &[17, 25], 1000)?,
            program.execute_reference_with_memory(&[17, 25], 1000)?
        );
        let program = compile("local.get 0 i32.load", declarations)?;
        for address in [0, 1, 3, 65535, 262140, 262141, u32::MAX] {
            check(&prover, &program, &[address, 0])?;
        }
    }
    Ok(())
}

#[test]
fn dynamic_memory_trap_skips_later_traps_stores_and_fuel() -> Result<()> {
    let prover = CpuProver::new()?;
    // An early OOB load must preserve the earlier store and skip the later store/trap.
    let program = compile("i32.const 0 local.get 1 i32.store local.get 0 i32.load drop i32.const 4 i32.const -1 i32.store unreachable",
        r#"(memory 1) (data (i32.const 0) "abcdefgh")"#)?;
    for address in [0, 65533, u32::MAX] {
        for fuel in [0, 1, 10, 1000, u64::MAX] {
            assert_eq!(
                prover.execute_lowered_with_memory(&program, &[address, 0x1234_5678], fuel)?,
                program.execute_reference_with_memory(&[address, 0x1234_5678], fuel)?
            );
        }
    }
    Ok(())
}

#[test]
fn unsupported_store_features_and_initialization_fail_before_execution() -> Result<()> {
    for source in [
        r#"(module (memory 5) (func (export "main") (result i32) i32.const 0))"#,
        r#"(module (memory 1) (data "abc") (func (export "main") (result i32) i32.const 0))"#,
        r#"(module (memory 1) (data (i32.const 65535) "ab") (func (export "main") (result i32) i32.const 0))"#,
        r#"(module (memory 1) (func (export "main") (result i32) i32.const 1 memory.grow))"#,
        r#"(module (memory 1) (func (export "main") (result i32) i32.const 0 i32.const 1 i32.const 4 memory.fill i32.const 0))"#,
        r#"(module (global (mut i32) (i32.const 0)) (func (export "main") (result i32) global.get 0))"#,
        r#"(module (table 1 funcref) (func (export "main") (result i32) i32.const 0))"#,
    ] {
        assert!(
            RwasmProgram::compile(&wat::parse_str(source)?, "main").is_err(),
            "accepted: {source}"
        );
    }
    Ok(())
}
