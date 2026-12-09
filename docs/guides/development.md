# Development

Use Rust 1.93.1, rustfmt, Clippy and the `wasm32-unknown-unknown` target. Linux
builds also need Clang, libclang development files and pkg-config.

## Workspace

`crates/zkvm` owns the public library and semantic tests. `crates/cli` owns command
parsing and tests that invoke the actual CLI executable. `benchmarks/native` owns
benchmark clients. `examples/apps` owns application proof tests; its Wasm guests,
the hello-world guest, and optional SP1 integrations use separate guest workspaces.
Host dependency pins are centralized in the root `Cargo.toml` and `Cargo.lock`.

## Checks

```sh
make check
make test-fast
make test
make docs
```

`make check` builds all workspace targets, runs Clippy and formatting checks,
validates local documentation links, and ensures every integration test belongs
to a CI group. Standard tests generate real CPU STARK proofs and may take tens
of minutes. Use `RAYON_NUM_THREADS` and `RUST_TEST_THREADS` to bound concurrency.

| Proof group | Coverage |
|---|---|
| `core` | Library unit tests, integers, differential execution, control flow and invocation binding |
| `state` | Globals, memory, tables, i64 and capacity policies, including CLI tests |
| `wasm` | Pinned official vectors and independent CLI scenarios |
| `syscalls` | Application imports, CLI contexts and stateless hello world |
| `crypto` | Crypto correctness, error behavior and representative real proofs |
| `apps` | Chess and hash application executions and proofs |
| `stf` | Native frame resumption, shared storage, rollback and recursive app-proof verification |

Run one with `make test-proofs GROUP=state`. CI runs fast checks and these seven
proof shards. `make check-test-groups` rejects missing or unassigned test files.

Opt-in suites:

```sh
make e2e-full      # prove every supported official i32 assertion
make crypto-full  # prove all 33 crypto imports
make examples-full
make fuzz         # long differential campaign with sampled real proofs
```

Diverging fuzz inputs and reports are saved under `artifacts/fuzz`. Benchmark
workflows are separate from correctness checks; see
[benchmark methodology](../../benchmarks/README.md).

Changes to semantics require canonical differential tests and adversarial proof
checks. Changes to dependencies, lowering, layout or statement domains require an
explicit receipt-compatibility review. Preserve unrelated working changes and use
Conventional Commits. See [CONTRIBUTING.md](../../CONTRIBUTING.md).

The `stf` shard builds the native verification kernel and covers shared storage,
rollback, native resumption and recursive app-proof verification.
