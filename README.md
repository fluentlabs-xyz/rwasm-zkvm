# rWasm on OpenVM

Local research prototype for [FLU-1824](https://linear.app/fluentlabs-xyz/issue/FLU-1824/implement-native-rwasm-zkvm-using-openvm).

This is a standalone implementation, not a fork of powdr-wasm. It compiles validated Wasm with the canonical rWasm compiler, deterministically lowers pure rWasm to OpenVM instructions, and generates and verifies real CPU STARK proofs with OpenVM v2.1.0.

**Current milestone:** a bounded, native instruction-lowering baseline. There are no custom rWasm stack AIRs yet. This does not execute a Rust rWasm interpreter inside a RISC-V guest. OpenVM directly proves the lowered arithmetic and authenticated memory operations.

```text
Validated Wasm
    │ canonical compiler, pinned rWasm revision
    ▼
Canonical rWasm module
    │ deterministic lowering, recomputed by the verifier
    ▼
OpenVM instructions + committed invocation memory
    │ existing ALU, multiplication, memory, program and connector AIRs
    ▼
CPU STARK segment proofs + authenticated public outputs
```

## Run locally

Requires Rust 1.93.1 with Clippy and rustfmt. `make test` and the hello-world example also require its `wasm32-unknown-unknown` target. `make demo` also uses Python 3 on macOS/Linux to measure peak process RSS. No guest toolchain, GPU, Solidity tooling, or API keys are required. The first Cargo build downloads pinned git dependencies and their submodules.

```sh
make build
make clippy
make test
make demo
```

The demo proves `17 + 25 = 42`, verifies a serialized receipt, compares it to the canonical interpreter, and writes `artifacts/demo/receipt.bin` and `artifacts/demo/report.json`. The report separates compilation, key generation, program preparation, proving, and verification; it includes per-AIR padded trace cells, serialized receipt size, process peak RSS and a source fingerprint. Cargo build time is excluded from process measurements. It is one workload, not an end-to-end performance comparison.

For the Rust-only demo without RSS measurement, use `cargo run --release --locked -- demo`.

```sh
cargo run --release --locked -- prove fixtures/add.wat main 1000 artifacts/add.bin 17 25
cargo run --release --locked -- verify fixtures/add.wat main 1000 artifacts/add.bin 17 25
```

Create the receipt's parent directory first. Inputs are unsigned 32-bit bit patterns; for example, use `4294967295` for the i32 value `-1`. Both `.wat` and `.wasm` files are accepted. Verification reconstructs the expected program and invocation; it does not accept a verifying key or executable commitment from the receipt.

## Application examples

The [`examples/apps`](examples/apps/README.md) crate contains local chess, SHA-256
and Keccak applications, a proof runner, an integration suite and its own Makefile.

```sh
make -C examples/apps build
make -C examples/apps chess
make -C examples/apps hashes
make -C examples/apps test-full
```

The standard suite executes 14 scenarios and generates five real STARK receipts,
verified in fresh processes. It checks complete guest memory against the canonical
interpreter and rejects changed input, output, exit codes and chess code. It is
included in `make test`; the full target proves all 14 scenarios.

The separate [`hello-world`](examples/hello-world/README.md) crate demonstrates a
stateless SDK application with raw input/output. Run `make -C examples/hello-world prove`
to prove its `Hello, World!` output. All examples require Rust's
`wasm32-unknown-unknown` target.

## Supported execution

The native backend implements all **92 non-host opcodes in the pinned default rWasm ISA**. The separate [Fluentbase frame profile](docs/fluentbase-imports.md) also lowers `Call`/`ReturnCall` for all 13 basic and 33 crypto imports. `exec`/`resume` remain rejected. The pure profile continues to reject host calls. See [the opcode inventory](docs/opcode-coverage.md) for the exact scope and tests. This is implementation coverage, not a claim of full Wasm conformance or exhaustive test coverage.

- Multiple internal functions, branches, loops, branch tables, ordinary/tail calls, recursion and indirect calls with authenticated tables and signature checks.
- All i32 operations, including division/remainder and their traps; canonical i64 snippets, widened limb operations and 128-bit arithmetic.
- Mutable globals and tables, growth/fill/copy/init/drop, active and passive segments.
- One memory32 up to 1,024 pages (64 MiB), growth, unaligned narrow/wide accesses, bulk operations and bounds traps.
- Exact u64 fuel accounting, including runtime stack charges, fuel underflow and high/low-word borrowing.
- Public invocation ABI: up to 16 i32 parameters and exactly one i32 result. Internal functions may use i64 values. Start functions remain rejected.

The pinned **default** rWasm build disables floating-point execution. Its compiler emits `IllegalOpcode` traps for floating-point operations. The optional 70-opcode FPU extension is not enabled or implemented here; this backend does not claim floating-point support.

The straight-line path retains register-alias optimization. General control flow uses a proved operand stack, call stack and mutable store in isolated OpenVM main-memory regions. It executes the canonical initializer as native instructions and binds its data/elements and PC map through the executable commitment. Register/constant-pool pressure in the fast path selects this same native backend with a memory-backed operand stack.

The default [resource profile](docs/capacity.md) permits 16 MiB input Wasm, 65,536 canonical instructions, 1,048,576 native instructions and 64 MiB guest memory. General execution defaults to a budget of 67,108,864 canonical instructions. Larger code and native budgets are selectable; a native budget above the default selects a taller proof parameter profile. The first exhausted budget rejects the job; these maxima do not imply all maximum workloads have the same proving cost. Private regions are allocated after the entire configured guest-memory capacity using checked, aligned arithmetic. Exceeding a service budget fails OpenVM execution and produces no valid receipt; it never substitutes an rWasm trap. These limits and all compilation settings are reconstructed by the verifier.

The lowered program does not depend on the invocation. Inputs, the fuel limit and a Fluentbase frame are read from committed initial memory, so every invocation of a module proves the same program commitment (`CpuProver::program_commitment`).

See [integer lowering](docs/integer-lowering.md), [store state](docs/store-state.md), and [general lowering](docs/general-lowering.md). Straight-line statements use domain `v5`; general statements use `general/v3`, and code identity uses `code/v2`. Resource policies are authenticated. Earlier receipts must be regenerated. Executable reconstruction determines compatibility; old benchmark receipts retain their historical source snapshots.

The library offers `RwasmProgram::compile_with_limits` with `ResourceLimits`. CLI users can pass `--limits limits.json` after `prove` or `verify`; omitted fields use the default profile. Both sides must use the same limits. See [capacity and examples](docs/capacity.md).

## Proof statement and trust boundary

See [docs/soundness.md](docs/soundness.md) for the exact statement and limitations.

The verifier reconstructs canonical compilation and lowering from the expected Wasm, entrypoint, inputs and fuel limit. It checks the resulting executable commitment, STARK segments, successful completion of the OpenVM program, the Merkle authentication of public outputs to final memory, and the claimed result/status/fuel.

OpenVM's production App parameter constructor is used, targeting its documented 100-bit proof-system security. This prototype and the semantic lowering have not been audited. There is no recursive aggregation, settlement wrapper, authenticated Fluent state transition, or whole-chain post-quantum security claim.

## Validation

`make capacity` runs exact input/code/native/memory boundary tests and real proofs for large memory, expanded data/elements, runtime isolation and long native branches.

`make test` runs release-mode tests including canonical-interpreter differential execution, integer edge cases, complete memory snapshots, unaligned/boundary accesses, atomic trapping stores, fuel, signature-latch behavior, real proof round trips, and rejection of changed code, initial state, inputs, fuel, output claims, and public values.

`tests/differential.rs` executes the OpenVM instructions without proving so it can cover many cases quickly. `tests/proof.rs` produces cryptographic proofs; it does not substitute a mock constraint check.

`tests/fuzz.rs` generates random validated Wasm modules and compares result, trap, fuel and the complete guest memory of the lowered program with the canonical interpreter. `make test-fast` runs a fixed sample with the other execution-only tests in seconds; `make fuzz` runs a long sample and proves some of its cases. CI runs `make test-fast` first and the proof-generating tests as parallel shards (`make test-proofs GROUP=...`).

`make e2e` runs the [Wasm end-to-end suite](e2e/README.md): pinned official i32 assertions, real proofs for every supported export, and binary Wasm scenarios proved and verified in separate CLI processes. `make e2e-full` proves all 374 upstream i32 invocations. Standard e2e coverage is included in `make test`; unsupported cases are counted explicitly.

## Performance comparison

The [general-path measurements](docs/benchmarks/2026-12-08-general-path-macos-arm64.md) give native instructions per canonical instruction and proving time for loops, memory access, i64 arithmetic, calls and bulk copies. They are the numbers to use for real programs.

The [measured CPU comparison](docs/benchmarks/2026-12-04-openvm-sp1-cpu.md) and [benchmark methodology](benchmarks/README.md) cover matched native OpenVM versus SP1-interpreter runs of straight-line addition chains only. Its 13.6–19.4× ratios do not carry over to programs with control flow: that workload runs on the register-aliased straight-line path, and the SP1 guest decodes and hashes the module in every run, which dominates such short executions. The SP1 integration is optional and has separate dependency lockfiles.

The [native rWasm SP1 fork assessment](docs/benchmarks/2026-12-04-sp1-native.md) covers the dedicated rWasm AIR fork separately, including reproducible bring-up failures and the statement differences that prevent a matched timing comparison.

Historical measurements use their recorded source snapshots. The historical `v3` store-state layout changed native receipts and traces; its [memory smoke record](docs/benchmarks/2026-12-04-memory-macos-arm64.json) is a correctness sample rather than an updated cross-backend benchmark.

## Next milestones

1. Add matched rWasm-interpreter-on-OpenVM, current SP1, and powdr-wasm benchmarks with pinned hardware, revisions, proof parameters, raw data and total costs.
2. Implement custom stack/control/fuel instruction adapters only where measured traces justify them; compare against this direct-lowering baseline.
3. Optimize the proved crypto software with compatible OpenVM chips, preserving the frozen ABI's accepted inputs, errors and mutation order. FPU remains out of scope.
4. Add CPU/GPU trace generation and aggregation measurements, including RAM/VRAM and verifier cost.
5. Integrate authenticated Fluent host/state witnesses, dynamic code, nested calls and rollback semantics, then demonstrate a block/state transition proof.

The 2–5× target remains an untested hypothesis. Production deployment and settlement migration are separate milestones.

## Dependency pins

- rWasm 0.7.3: `56625487d1afbcf4cc6eba9391ea48b2bb6b59d9` (canonical `devel` snapshot). This revision under-reserves the value stack for `return_call_indirect`; see [soundness](docs/soundness.md#known-divergence-from-the-pinned-canonical-interpreter). Move the pin once the fix is merged.
- Fluentbase types: `2a0687b2a5ea09a086e9e04d910b8425174630ab` (shared syscall ABI; patched to the same rWasm pin).
- OpenVM v2.1.0: `05f3b73e7294fbb6d38155abafc98f1fe2bcfb73`.
- OpenVM STARK backend v2.1.0: resolved commit recorded in `Cargo.lock`.

Commit `Cargo.lock` and use `--locked` for reproducible builds. Changes to the compiler, lowering, memory layout, parameter configuration or statement domain are verifier changes and need explicit compatibility review.
