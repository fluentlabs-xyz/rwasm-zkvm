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
fn unsupported_store_features_fail_before_execution() -> Result<()> {
    let source = r#"(module (memory 1025) (func (export "main") (result i32) i32.const 0))"#;
    assert!(
        RwasmProgram::compile(&wat::parse_str(source)?, "main").is_err(),
        "accepted: {source}"
    );
    Ok(())
}

#[test]
fn initializer_traps_are_outcomes_marked_as_initialization() -> Result<()> {
    let prover = CpuProver::new()?;
    // Instantiation fails in each module: an active data segment past the end of memory, and
    // an active element segment past the end of its table.
    for (source, trap) in [
        (
            r#"(module (memory 1) (data (i32.const 65535) "ab") (func (export "main") (result i32) i32.const 7))"#,
            rwasm::TrapCode::MemoryOutOfBounds,
        ),
        (
            r#"(module (table 1 funcref) (elem (i32.const 1) $f) (func $f (export "main") (result i32) i32.const 7))"#,
            rwasm::TrapCode::TableOutOfBounds,
        ),
    ] {
        let program = RwasmProgram::compile(&wat::parse_str(source)?, "main")?;
        for fuel in [0, 1, 1000, 10_000_000, u64::MAX] {
            let expected = program.execute_reference_with_memory(&[], fuel)?;
            // Initialization is metered, so a small limit runs out of fuel before the
            // out-of-bounds segment is reached. Either way the trap belongs to initialization.
            if fuel >= 10_000_000 {
                assert_eq!(expected.0.trap, Some(trap as u8), "{source}");
            } else {
                assert!(
                    [trap as u8, rwasm::TrapCode::OutOfFuel as u8]
                        .contains(&expected.0.trap.unwrap()),
                    "{source}, fuel={fuel}: {:?}",
                    expected.0
                );
            }
            assert!(expected.0.during_initialization, "{source}");
            assert_eq!(expected.0.result, 0);
            assert_eq!(
                prover.execute_lowered_with_memory(&program, &[], fuel)?,
                expected,
                "{source}, fuel={fuel}"
            );
        }
    }
    // A trap raised by the entrypoint is never attributed to initialization.
    let program = compile("unreachable", "(memory 1)")?;
    let outcome = prover.execute_lowered(&program, &[0, 0], 10_000_000)?;
    assert_eq!(
        outcome.trap,
        Some(rwasm::TrapCode::UnreachableCodeReached as u8)
    );
    assert!(!outcome.during_initialization);
    assert_eq!(outcome, program.execute_reference(&[0, 0], 10_000_000)?);
    Ok(())
}

/// `dst`, `src` (or the fill value) and the length arrive as `dst`, `src | length << 16`.
fn bulk(operation: &str) -> Result<RwasmProgram> {
    let pattern: String = (0..160u32)
        .map(|i| format!("\\{:02x}", (i * 7 + 3) % 251))
        .collect();
    let passive: String = (0..48u32).map(|i| format!("\\{:02x}", 255 - i)).collect();
    RwasmProgram::compile(
        &wat::parse_str(format!(
            r#"(module (memory 1) (data (i32.const 32) "{pattern}") (data $p "{passive}")
              (func (export "main") (param i32 i32) (result i32)
                local.get 0
                local.get 1 i32.const 65535 i32.and
                local.get 1 i32.const 16 i32.shr_u
                {operation}
                i32.const 0))"#
        ))?,
        "main",
    )
}

#[test]
fn bulk_copy_fill_and_init_match_for_every_alignment_overlap_and_length() -> Result<()> {
    let prover = CpuProver::new()?;
    let lengths = [0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 19, 31, 32, 33, 64, 67];
    let mut cases = 0;
    // Every pair of word alignments, both overlap directions, and lengths around the
    // sixteen-byte, word and byte loops.
    let copy = bulk("memory.copy")?;
    let fill = bulk("memory.fill")?;
    let init = bulk("memory.init $p")?;
    for dst in 60..72u32 {
        for src in 60..72u32 {
            for length in lengths {
                let inputs = [dst, src | length << 16];
                assert_eq!(
                    prover.execute_lowered_with_memory(&copy, &inputs, 1_000_000)?,
                    copy.execute_reference_with_memory(&inputs, 1_000_000)?,
                    "memory.copy dst={dst} src={src} length={length}"
                );
                cases += 1;
            }
        }
        for length in lengths {
            // The fill value has bits above the low byte, which must be ignored.
            let inputs = [dst, 0x1a5 | length << 16];
            assert_eq!(
                prover.execute_lowered_with_memory(&fill, &inputs, 1_000_000)?,
                fill.execute_reference_with_memory(&inputs, 1_000_000)?,
                "memory.fill dst={dst} length={length}"
            );
            for offset in [0, 1, 2, 3, 5, 47, 48, 49] {
                let inputs = [dst, offset | length << 16];
                assert_eq!(
                    prover.execute_lowered_with_memory(&init, &inputs, 1_000_000)?,
                    init.execute_reference_with_memory(&inputs, 1_000_000)?,
                    "memory.init dst={dst} offset={offset} length={length}"
                );
                cases += 1;
            }
            cases += 1;
        }
    }
    // Ranges at and beyond the end of memory, and fuel that runs out in the metered charge.
    for (dst, src, length) in [
        (65536 - 40, 32, 40),
        (65536 - 39, 32, 40),
        (32, 65536 - 40, 40),
        (32, 65536 - 39, 40),
        (65536, 0, 0),
        (65537, 0, 0),
        (0, 0, 65535),
    ] {
        for fuel in [0, 3, 40, 1_000_000] {
            let inputs = [dst, src | length << 16];
            for program in [&copy, &fill] {
                assert_eq!(
                    prover.execute_lowered_with_memory(program, &inputs, fuel)?,
                    program.execute_reference_with_memory(&inputs, fuel)?,
                    "dst={dst} src={src} length={length} fuel={fuel}"
                );
                cases += 1;
            }
        }
    }
    assert!(cases > 4000);
    Ok(())
}

#[test]
fn bulk_operations_charge_fuel_for_their_length() -> Result<()> {
    // The canonical configuration for untrusted code meters bulk operations, so fuel bounds
    // the bytes a proof has to move.
    let copy = bulk("memory.copy")?;
    let short = copy.execute_reference(&[4096, 8192 | 64 << 16], 1_000_000)?;
    let long = copy.execute_reference(&[4096, 8192 | 16384 << 16], 1_000_000)?;
    assert!(short.trap.is_none() && long.trap.is_none());
    assert!(
        long.fuel_consumed > short.fuel_consumed + 100,
        "a copy of 16 KiB must cost more fuel than one of 64 bytes: {} vs {}",
        long.fuel_consumed,
        short.fuel_consumed
    );
    let prover = CpuProver::new()?;
    assert_eq!(
        prover.execute_lowered(&copy, &[4096, 8192 | 16384 << 16], 1_000_000)?,
        long
    );
    Ok(())
}
