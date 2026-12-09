# Rust API

The [`rwasm-openvm`](../../crates/zkvm/README.md) workspace crate exposes the host API.
Keep compiler and proof dependency revisions pinned with the workspace lockfile.

```rust,no_run
use rwasm_openvm::{CpuProver, Receipt, RwasmProgram};

fn prove_and_verify(wasm: &[u8]) -> anyhow::Result<()> {
    let program = RwasmProgram::compile(wasm, "main")?;
    let inputs = [17, 25];
    let fuel = 1_000;
    let mut prover = CpuProver::new()?;
    let (receipt, metrics) = prover.prove(&program, &inputs, fuel)?;
    let decoded = Receipt::from_bytes(&receipt.to_bytes()?)?;
    let outcome = prover.verify(&program, &inputs, fuel, &decoded)?;
    assert_eq!(outcome.result, 42);
    assert!(outcome.trap.is_none());
    println!("{} ms, {} bytes", metrics.proving_ms, metrics.receipt_bytes);
    Ok(())
}
```

Use `RwasmProgram::compile_with_limits` to select a `ResourceLimits` policy.
The verifier must use the same expected policy. Execution helpers such as
`execute_reference`, `execute_lowered` and `execution_counts` do not generate a proof.
`prove` returns a cryptographic receipt and timing/trace metrics.

For syscall applications, use `RwasmProgram::compile_fluent` with a `FluentContext`,
then `FluentProver` and `FluentReceipt`. See the
[application runner](../../examples/apps/src/lib.rs) for canonical differential
execution, full-memory comparisons, serialization, independent verification and
adversarial claim checks.

`CpuProver::program_commitment` identifies the invocation-independent lowered
program. Inputs and fuel remain authenticated through invocation memory. Changes
to compilation, layout, proof parameters or statement domains can invalidate
previous receipts; see the [proof statement](../security/soundness.md).

## External host crates

Workspace examples inherit the canonical dependency pins automatically. For a
host outside this workspace, select the library crate and apply the same rWasm
patch in the consuming workspace root:

```toml
[dependencies]
rwasm-openvm = { path = "../rwasm-zkvm/crates/zkvm" }

[patch.crates-io]
rwasm = { git = "https://github.com/fluentlabs-xyz/rwasm.git", rev = "70629413bb4c155945d1010194a24e42c78db7c4" }
```

Cargo patches do not propagate from a dependency's workspace. This patch keeps
SDK import-linker types and the canonical compiler on the same ISA revision.
Keep it aligned with the repository's root manifest. The isolated
[SP1 benchmark host](../../benchmarks/sp1/host/Cargo.toml) is a working example.
