use anyhow::Result;
use rwasm_openvm::{FluentContext, FluentProver, RwasmProgram};

#[test]
fn mixed_crypto_calls_reuse_helpers_across_primes_widths_and_hashes() -> Result<()> {
    let mut input = vec![0; 1504];
    for (offset, value) in [
        (0, 2),
        (32, 3),
        (64, 2),
        (112, 7),
        (160, 3),
        (208, 11),
        (512, 1),
        (544, 2),
        (576, 1),
        (608, 2),
        (704, 1),
        (752, 2),
        (832, 1),
        (864, 2),
        (896, 3),
        (928, 4),
        (1024, 7),
        (1056, 11),
    ] {
        input[offset] = value;
    }
    let wasm = wat::parse_str(
        r#"(module
        (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
        (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
        (import "fluentbase_v1preview" "_tower_fp1_bn254_mul" (func $bn (param i32 i32)))
        (import "fluentbase_v1preview" "_tower_fp2_bls12381_mul" (func $fp2 (param i32 i32 i32 i32)))
        (import "fluentbase_v1preview" "_secp256r1_double" (func $r1 (param i32)))
        (import "fluentbase_v1preview" "_secp256k1_double" (func $k1 (param i32)))
        (import "fluentbase_v1preview" "_bls12381_double" (func $bls (param i32)))
        (import "fluentbase_v1preview" "_bls12381_decompress" (func $decompress (param i32 i32)))
        (import "fluentbase_v1preview" "_ed25519_add" (func $ed (param i32 i32)))
        (import "fluentbase_v1preview" "_uint256_x2048_mul" (func $wide (param i32 i32 i32 i32)))
        (import "fluentbase_v1preview" "_sha256" (func $sha (param i32 i32 i32)))
        (import "fluentbase_v1preview" "_blake3" (func $blake (param i32 i32 i32)))
        (import "fluentbase_v1preview" "_keccak256" (func $keccak (param i32 i32 i32)))
        (memory 1)
        (func (export "main")
            i32.const 0 i32.const 0 i32.const 1504 call $read
            i32.const 0 i32.const 32 call $bn
            i32.const 64 i32.const 112 i32.const 160 i32.const 208 call $fp2
            i32.const 512 call $r1
            i32.const 576 call $k1
            i32.const 832 i32.const 896 call $ed
            i32.const 704 call $bls
            i32.const 0 i32.const 32 call $bn
            i32.const 1024 i32.const 1056 i32.const 2048 i32.const 2304 call $wide
            i32.const 1408 i32.const 1 call $decompress
            i32.const 832 i32.const 896 call $ed
            i32.const 64 i32.const 112 i32.const 160 i32.const 208 call $fp2
            i32.const 0 i32.const 2336 i32.const 3072 call $sha
            i32.const 0 i32.const 2336 i32.const 3104 call $blake
            i32.const 0 i32.const 2336 i32.const 3136 call $keccak
            i32.const 3072 i32.const 96 call $write))"#,
    )?;
    let program = RwasmProgram::compile_fluent(
        &wasm,
        "main",
        FluentContext {
            input,
            max_output_bytes: 4096,
            ..Default::default()
        },
    )?;
    let prover = FluentProver::new()?;
    let (actual, memory) = prover.execute_with_memory(&program, &[], 1_000_000_000)?;
    let (expected, reference) = program.execute_fluent_reference_with_memory(&[], 1_000_000_000)?;
    assert_eq!(actual, expected);
    assert_eq!(actual.execution.trap, None);
    assert_eq!(actual.output.len(), 96);
    assert!(
        memory == reference,
        "first memory difference {:?}",
        memory.iter().zip(&reference).position(|(a, b)| a != b)
    );
    Ok(())
}
