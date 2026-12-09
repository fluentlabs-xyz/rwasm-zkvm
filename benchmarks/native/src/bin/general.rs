//! Measures the general (control-flow) path: native instructions per canonical instruction,
//! proving and verification time, trace cells and receipt size, for a few loop workloads.
//!
//!   cargo run --release --locked -p rwasm-benchmarks --bin rwasm-general-bench            # prove every row
//!   cargo run --release --locked -p rwasm-benchmarks --bin rwasm-general-bench -- count   # instruction counts only
//!
//! Single runs on one machine; see docs/benchmarks for a recorded sample and its limits.
use std::time::Instant;

use anyhow::Result;
use rwasm_openvm::{CpuProver, RwasmProgram};

const WORKLOADS: [(&str, &str, &[u32]); 5] = [
    (
        "arith-loop",
        r#"(module (func (export "main") (param i32 i32) (result i32) (local i32)
          (loop $l
            local.get 2 local.get 0 i32.add local.get 1 i32.xor i32.const 5 i32.rotl local.set 2
            local.get 0 i32.const 1 i32.sub local.tee 0 br_if $l)
          local.get 2))"#,
        &[1000, 10000, 40000],
    ),
    (
        "memory-loop",
        r#"(module (memory 1) (func (export "main") (param i32 i32) (result i32) (local i32)
          (loop $l
            local.get 0 i32.const 1023 i32.and i32.const 2 i32.shl
            local.get 0 i32.const 1023 i32.and i32.const 2 i32.shl i32.load
            local.get 1 i32.add local.get 0 i32.xor i32.store
            local.get 0 i32.const 1 i32.sub local.tee 0 br_if $l)
          i32.const 4 i32.load))"#,
        &[1000, 10000, 40000],
    ),
    (
        "i64-loop",
        r#"(module (func (export "main") (param i32 i32) (result i32) (local i64)
          (loop $l
            local.get 2 local.get 0 i64.extend_i32_u i64.add
            i64.const 6364136223846793005 i64.mul
            local.get 1 i64.extend_i32_u i64.xor local.set 2
            local.get 0 i32.const 1 i32.sub local.tee 0 br_if $l)
          local.get 2 i64.const 32 i64.shr_u i32.wrap_i64))"#,
        &[1000, 10000, 40000],
    ),
    (
        "call-loop",
        r#"(module
          (func $f (param i32 i32) (result i32) local.get 0 local.get 1 i32.mul i32.const 7 i32.add)
          (func (export "main") (param i32 i32) (result i32) (local i32)
          (loop $l
            local.get 2 local.get 0 call $f local.get 1 i32.xor local.set 2
            local.get 0 i32.const 1 i32.sub local.tee 0 br_if $l)
          local.get 2))"#,
        &[1000, 10000, 40000],
    ),
    (
        "copy-and-fill",
        r#"(module (memory 4) (func (export "main") (param i32 i32) (result i32)
          i32.const 65536 i32.const 0 local.get 0 memory.copy
          i32.const 0 local.get 1 local.get 0 memory.fill
          i32.const 65540 i32.load))"#,
        &[1024, 16384, 65536],
    ),
];

fn main() -> Result<()> {
    let prove = std::env::args().nth(1).is_none_or(|mode| mode != "count");
    let mut prover = CpuProver::new()?;
    println!("workload,n,canonical_code,native_code,fuel,canonical_executed,native_executed,native_per_canonical,proving_ms,verify_ms,segments,trace_cells,receipt_bytes");
    for (name, source, sizes) in WORKLOADS {
        let program = RwasmProgram::compile(&wat::parse_str(source)?, "main")?;
        for &n in sizes {
            let inputs = [n, 0x1234_5678];
            let fuel = 1_000_000_000;
            let reference = program.execute_reference(&inputs, fuel)?;
            assert!(reference.trap.is_none(), "{name}: {reference:?}");
            let stats = CpuProver::lowering_stats(&program, &inputs, fuel)?;
            let counts = prover.execution_counts(&program, &inputs, fuel)?;
            let canonical = counts.canonical_instructions.unwrap_or_default();
            let (proving_ms, verify_ms, segments, cells, receipt_bytes) = if prove {
                let (receipt, metrics) = prover.prove(&program, &inputs, fuel)?;
                let start = Instant::now();
                assert_eq!(prover.verify(&program, &inputs, fuel, &receipt)?, reference);
                (
                    metrics.proving_ms,
                    start.elapsed().as_secs_f64() * 1000.0,
                    metrics.segments,
                    metrics.padded_trace_cells,
                    metrics.receipt_bytes,
                )
            } else {
                (0.0, 0.0, 0, 0, 0)
            };
            println!(
                "{name},{n},{},{},{},{canonical},{},{:.2},{proving_ms:.0},{verify_ms:.0},{segments},{cells},{receipt_bytes}",
                stats.canonical_opcodes,
                stats.openvm_instructions,
                reference.fuel_consumed,
                counts.native_instructions,
                counts.native_instructions as f64 / canonical.max(1) as f64,
            );
        }
    }
    Ok(())
}
