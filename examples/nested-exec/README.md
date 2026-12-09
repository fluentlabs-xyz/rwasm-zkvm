# Nested execution

Three real Wasm modules call each other through `_exec`:

```text
A: B(value) + 1
B: C(value) + 3
C: value * 2

C(19) = 38, B(19) = 41, A(19) = 42
```

Each module checks its own `_state` selector, runs in fresh isolated memory and
receives only its input bytes. A passes B's hash, C's hash and the number; B passes
C's hash and the number. Return data flows back through `_read_output`.

```sh
RUSTC_WRAPPER= RAYON_NUM_THREADS=8 make -C examples/nested-exec prove
```

The real example crate compiles `a.wat`, `b.wat` and `c.wat` into Wasm, generates
three OpenVM CPU STARK proofs, serializes the bundle, verifies it, then starts a
fresh verifier process. Outputs go to `artifacts/nested-exec/`: three Wasm files
and `bundle.proof`. `make verify` checks the saved bundle against the code and root
input built into the runner. A successful run prints the verified value `42` and
per-frame proving metrics. No mock proofs or interpreter-only success checks are
accepted. The interpreter discovers the untrusted call tree before native proving.

The small Wasm source files make the import ABI visible; the host runner is a
workspace Rust crate. Replace these modules and the catalog/input construction in
`src/main.rs` to integrate another stateless application. IDs, signatures and fuel
charges remain sourced from the pinned ABI types in the zkVM library.

See [stateless execution](../../docs/guides/stateless-exec.md) for the Rust API,
verification statement, deployment identifiers and limits. This example uses a
proof bundle with independent verification of every frame. Recursive aggregation,
`_resume`, chain storage and transactional rollback are outside this profile.
