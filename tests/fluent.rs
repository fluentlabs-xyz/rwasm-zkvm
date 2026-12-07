use anyhow::Result;
use rwasm_openvm::{CpuProver, FluentContext, FluentProver, FluentReceipt, RwasmProgram};
use tiny_keccak::{Hasher, Keccak};

const IMPORTS: &str = r#"
  (import "fluentbase_v1preview" "_exit" (func $exit (param i32)))
  (import "fluentbase_v1preview" "_state" (func $state (result i32)))
  (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
  (import "fluentbase_v1preview" "_input_size" (func $input_size (result i32)))
  (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
  (import "fluentbase_v1preview" "_output_size" (func $output_size (result i32)))
  (import "fluentbase_v1preview" "_read_output" (func $read_output (param i32 i32 i32)))
  (import "fluentbase_v1preview" "_forward_output" (func $forward (param i32 i32)))
  (import "fluentbase_v1preview" "_fuel" (func $fuel (result i64)))
  (import "fluentbase_v1preview" "_debug_log" (func $log (param i32 i32)))
  (import "fluentbase_v1preview" "_charge_fuel" (func $charge (param i64)))
  (import "fluentbase_v1preview" "_enter_unconstrained" (func $enter))
  (import "fluentbase_v1preview" "_exit_unconstrained" (func $leave))
  (import "fluentbase_v1preview" "_keccak256" (func $keccak (param i32 i32 i32)))
  (import "fluentbase_v1preview" "_keccak256_permute" (func $permute (param i32)))
"#;

fn program(body: &str, context: FluentContext) -> Result<RwasmProgram> {
    RwasmProgram::compile_fluent(
        &wat::parse_str(format!(
            "(module {IMPORTS} (memory 1) (func (export \"main\") {body}))"
        ))?,
        "main",
        context,
    )
}

fn context() -> FluentContext {
    FluentContext {
        input: b"hello".to_vec(),
        return_data: b"world".to_vec(),
        state: 1,
        max_output_bytes: 1024,
    }
}

fn hash(data: &[u8]) -> [u8; 32] {
    let mut h = Keccak::v256();
    h.update(data);
    let mut result = [0; 32];
    h.finalize(&mut result);
    result
}

fn differential(prover: &FluentProver, p: &RwasmProgram, fuel: u64) -> Result<()> {
    let (actual, memory) = prover.execute_with_memory(p, &[], fuel)?;
    let (expected, reference_memory) = p.execute_fluent_reference_with_memory(&[], fuel)?;
    assert_eq!(actual, expected, "fuel limit {fuel}");
    assert_eq!(memory.len(), reference_memory.len(), "memory lengths");
    assert!(
        memory == reference_memory,
        "first memory difference: {:?}",
        memory
            .iter()
            .zip(&reference_memory)
            .position(|(a, b)| a != b)
    );
    Ok(())
}

#[test]
fn basic_imports_match_void_sdk_entrypoint_and_return_data_semantics() -> Result<()> {
    let p = program(
        r#"
        call $enter
        i32.const 0 i32.const 0 call $input_size call $read
        i32.const 0 call $input_size call $write
        i32.const 32 i32.const 0 call $output_size call $read_output
        i32.const 32 call $output_size call $log
        i32.const 1 i32.const 3 call $forward
        i32.const 64 call $state i32.store
        i32.const 64 i32.const 4 call $write
        i64.const 500 call $charge
        i32.const 80 call $fuel i64.store
        i32.const 80 i32.const 8 call $write
        call $leave
        i32.const -1 call $exit
        unreachable
    "#,
        context(),
    )?;
    let mut prover = FluentProver::new()?;
    differential(&prover, &p, 100_000)?;
    let outcome = prover.execute(&p, &[], 100_000)?;
    assert_eq!(&outcome.output[..8], b"helloorl");
    assert_eq!(&outcome.output[8..12], &1u32.to_le_bytes());
    assert_eq!(outcome.exit_code, -1);
    assert_eq!(
        outcome.execution.trap,
        Some(rwasm::TrapCode::ExecutionHalted as u8)
    );
    let (receipt, _) = prover.prove(&p, &[], 100_000)?;
    assert_eq!(prover.verify(&p, &[], 100_000, &receipt)?, outcome);
    Ok(())
}

#[test]
fn invalid_ranges_preserve_error_order_and_partial_output() -> Result<()> {
    let prover = FluentProver::new()?;
    for body in [
        "i32.const -1 i32.const -1 i32.const 2 call $read",
        "i32.const -1 i32.const 0 i32.const 1 call $read",
        "i32.const 65536 i32.const 5 i32.const 0 call $read",
        "i32.const 65537 i32.const 5 i32.const 0 call $read",
        "i32.const 0 i32.const 5 i32.const 1 call $read_output",
        "i32.const -1 i32.const 1 call $forward",
        "i32.const 65535 i32.const 2 call $write",
        "i32.const 65535 i32.const 2 call $log",
        "i32.const 0 i32.const 0 call $write i32.const -1 call $exit",
    ] {
        let p = program(body, context())?;
        differential(&prover, &p, 100_000)?;
    }
    let p = program(
        "i32.const -1 i32.const -1 i32.const 2 call $read",
        context(),
    )?;
    assert_eq!(prover.execute(&p, &[], 100_000)?.exit_code, -1007);
    Ok(())
}

#[test]
fn exits_normalize_unknown_codes_and_manual_fuel_is_u64() -> Result<()> {
    let prover = FluentProver::new()?;
    for code in [
        0,
        -1,
        -3,
        -1002,
        -1007,
        -1015,
        -1016,
        -2001,
        -2011,
        -2012,
        -3002,
        42,
        i32::MIN,
    ] {
        differential(
            &prover,
            &program(&format!("i32.const {code} call $exit"), context())?,
            100_000,
        )?;
    }
    for amount in [0, 1, 400, (1u64 << 32) - 1, 1u64 << 32, u64::MAX] {
        let p = program(
            &format!("i64.const {} call $charge", amount as i64),
            context(),
        )?;
        for fuel in [0, 400, 1000, 1u64 << 32, (1u64 << 32) + 1000, u64::MAX] {
            differential(&prover, &p, fuel)?;
        }
    }
    Ok(())
}

#[test]
fn io_fuel_boundaries_and_service_capacity_fail_explicitly() -> Result<()> {
    let prover = FluentProver::new()?;
    let p = program(
        "i32.const 0 i32.const 0 i32.const 5 call $read i32.const 0 i32.const 5 call $write",
        context(),
    )?;
    let used = p
        .execute_fluent_reference(&[], 100_000)?
        .execution
        .fuel_consumed;
    for fuel in [0, 1, 399, 400, 401, 459, 460, used - 1, used, used + 1] {
        differential(&prover, &p, fuel)?;
    }
    let mut small = context();
    small.max_output_bytes = 2;
    let p = program("i32.const 0 i32.const 3 call $write", small)?;
    assert!(prover.execute(&p, &[], 100_000).is_err());
    assert!(p.execute_fluent_reference(&[], 100_000).is_err());
    Ok(())
}

#[test]
fn keccak_matches_ethereum_vectors_rate_boundaries_and_aliases() -> Result<()> {
    let prover = FluentProver::new()?;
    for n in [0, 1, 3, 31, 32, 135, 136, 137, 271, 272, 273, 1024] {
        for output in [1, 5, 2048] {
            let mut ctx = context();
            ctx.input = (0..n).map(|i| (i as u8).wrapping_mul(73)).collect();
            let expected = hash(&ctx.input);
            let p = program(&format!("i32.const 1 i32.const 0 call $input_size call $read i32.const 1 call $input_size i32.const {output} call $keccak i32.const {output} i32.const 32 call $write"), ctx)?;
            differential(&prover, &p, 1_000_000)?;
            assert_eq!(prover.execute(&p, &[], 1_000_000)?.output, expected);
        }
    }
    Ok(())
}

#[test]
fn keccak_permutation_accepts_unaligned_states_and_checks_bounds() -> Result<()> {
    let prover = FluentProver::new()?;
    let mut ctx = context();
    ctx.input = (0..200).map(|i| i as u8).collect();
    let p = program("i32.const 3 i32.const 0 i32.const 200 call $read i32.const 3 call $permute i32.const 3 i32.const 200 call $write", ctx)?;
    differential(&prover, &p, 100_000)?;
    for body in [
        "i32.const 65400 call $permute",
        "i32.const -1 call $permute",
        "i32.const 0 i32.const 0 i32.const -1 call $keccak",
        "i32.const -1 i32.const 1 i32.const -1 call $keccak",
    ] {
        differential(&prover, &program(body, context())?, 100_000)?;
    }
    Ok(())
}

#[test]
fn strict_import_validation_preserves_pure_mode_and_rejects_pending_operations() -> Result<()> {
    for (module, name, params) in [
        ("env", "_state", "(result i32)"),
        ("fluentbase_v1preview", "_state", "(param i32)"),
        (
            "fluentbase_v1preview",
            "_exec",
            "(param i32 i32 i32 i32 i32) (result i32)",
        ),
        (
            "fluentbase_v1preview",
            "_resume",
            "(param i32 i32 i32 i32 i32) (result i32)",
        ),
        ("fluentbase_v1preview", "_poseidon", "(param i32 i32 i32)"),
    ] {
        let wasm = wat::parse_str(format!(
            "(module (import \"{module}\" \"{name}\" (func {params})) (func (export \"main\")))"
        ))?;
        assert!(RwasmProgram::compile_fluent(&wasm, "main", context()).is_err());
    }
    let p = program("", context())?;
    let mut pure = CpuProver::new()?;
    assert!(pure.execute_lowered(&p, &[], 1000).is_err());
    assert!(pure.prove(&p, &[], 1000).is_err());
    assert!(p.execute_reference(&[], 1000).is_err());
    Ok(())
}

#[test]
fn real_fluent_proofs_bind_context_output_exit_fuel_and_public_bytes() -> Result<()> {
    let body = "i32.const 128 call $permute i32.const 128 i32.const 200 call $write i32.const 1 i32.const 0 call $input_size call $read i32.const 1 call $input_size i32.const 3 call $keccak i32.const 3 i32.const 32 call $write i32.const -1 call $exit";
    let p = program(body, context())?;
    let mut prover = FluentProver::new()?;
    for fuel in [100_000, 400] {
        let (receipt, metrics) = prover.prove(&p, &[], fuel)?;
        let bytes = receipt.to_bytes()?;
        assert_eq!(metrics.receipt_bytes, bytes.len());
        let receipt = FluentReceipt::from_bytes(&bytes)?;
        assert_eq!(
            prover.verify(&p, &[], fuel, &receipt)?,
            p.execute_fluent_reference(&[], fuel)?
        );
        let mut forged = receipt.clone();
        forged.outcome.output.push(7);
        assert!(prover.verify(&p, &[], fuel, &forged).is_err());
        if !receipt.outcome.output.is_empty() {
            forged = receipt.clone();
            forged.outcome.output[0] ^= 1;
            assert!(prover.verify(&p, &[], fuel, &forged).is_err());
        }
        forged = receipt.clone();
        forged.outcome.exit_code ^= 1;
        assert!(prover.verify(&p, &[], fuel, &forged).is_err());
        forged = receipt.clone();
        forged.outcome.execution.fuel_remaining ^= 1;
        assert!(prover.verify(&p, &[], fuel, &forged).is_err());
        for offset in [24, 28, 32, 63] {
            use openvm_stark_backend::p3_field::PrimeCharacteristicRing;
            forged = receipt.clone();
            forged.proof.user_public_values.public_values[offset] +=
                openvm_stark_sdk::p3_baby_bear::BabyBear::ONE;
            assert!(prover.verify(&p, &[], fuel, &forged).is_err());
        }
        assert!(prover.verify(&p, &[], fuel + 1, &receipt).is_err());
        for field in 0..4 {
            let mut changed = context();
            match field {
                0 => changed.input.push(0),
                1 => changed.return_data.push(0),
                2 => changed.state ^= 1,
                _ => changed.max_output_bytes += 1,
            }
            assert!(prover
                .verify(&program(body, changed)?, &[], fuel, &receipt)
                .is_err());
        }
    }
    Ok(())
}

#[test]
fn imported_tail_calls_preserve_live_locals_and_i32_entry_results() -> Result<()> {
    let wasm = wat::parse_str(format!(
        r#"(module {IMPORTS}
        (func $state_value (result i32) return_call $state)
        (func (export "deploy") (param i32) (result i32)
            local.get 0 call $state_value i32.add))"#
    ))?;
    let p = RwasmProgram::compile_fluent(&wasm, "deploy", context())?;
    let prover = FluentProver::new()?;
    let expected = p.execute_fluent_reference(&[7], 100_000)?;
    assert_eq!(prover.execute(&p, &[7], 100_000)?, expected);
    assert_eq!(expected.execution.result, 8);
    for call in ["call_indirect", "return_call_indirect"] {
        let wasm = wat::parse_str(format!(
            r#"(module
            (type $getter (func (result i32)))
            {IMPORTS}
            (table 1 funcref) (elem (i32.const 0) $state)
            (func (export "main") (result i32)
                i32.const 0 {call} (type $getter)))"#
        ))?;
        let p = RwasmProgram::compile_fluent(&wasm, "main", context())?;
        differential(&prover, &p, 100_000)?;
        assert_eq!(prover.execute(&p, &[], 100_000)?.execution.result, 1);
    }
    Ok(())
}
