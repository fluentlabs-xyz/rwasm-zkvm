# rwasm-openvm

Native rWasm compilation, execution, proving and verification on OpenVM.

The library compiles validated Wasm with the pinned canonical compiler, lowers
rWasm into native OpenVM instructions, and authenticates the expected program,
invocation, output, trap and fuel. `CpuProver` handles pure invocations;
`FluentProver` handles the allowlisted application syscall profile.

```rust,no_run
use rwasm_openvm::{CpuProver, Receipt, RwasmProgram};

fn main() -> anyhow::Result<()> {
    let wasm = wat::parse_str(
        r#"(module (func (export "main") (param i32 i32) (result i32)
             local.get 0 local.get 1 i32.add))"#,
    )?;
    let program = RwasmProgram::compile(&wasm, "main")?;
    let mut prover = CpuProver::new()?;
    let (receipt, metrics) = prover.prove(&program, &[17, 25], 1_000)?;
    let decoded = Receipt::from_bytes(&receipt.to_bytes()?)?;
    let outcome = prover.verify(&program, &[17, 25], 1_000, &decoded)?;
    assert_eq!(outcome.result, 42);
    println!("proving: {} ms", metrics.proving_ms);
    Ok(())
}
```

The workspace pins all compiler and proof dependencies. Receipts must be verified
against the expected Wasm, entrypoint, inputs, fuel and resource policy; proof-carried
claims are untrusted. No fallback interpreter is used to generate a proof.

See the repository's Rust API guide and exact proof-statement documentation for
limits, syscall frames and compatibility rules.
