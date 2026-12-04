# rWasm on OpenVM

Local research prototype for [FLU-1824](https://linear.app/fluentlabs-xyz/issue/FLU-1824/implement-native-rwasm-zkvm-using-openvm).

This is a standalone implementation, not a fork of powdr-wasm. It compiles validated Wasm with the canonical rWasm compiler, deterministically lowers a small rWasm subset to OpenVM instructions, and generates and verifies real CPU STARK proofs with OpenVM v2.1.0.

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

Requires Rust 1.93.1 with Clippy and rustfmt. `make demo` also uses Python 3 on macOS/Linux to measure peak process RSS. No guest toolchain, GPU, Solidity tooling, or API keys are required. The first Cargo build downloads pinned git dependencies and their submodules.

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

## Supported subset

- Exactly one defined function, up to 16 i32 parameters, one i32 result.
- Constants, local get/set/tee, drop, local initialization and cleanup.
- Wrapping i32 add/sub/mul and bitwise and/or/xor.
- i32 equality, signed/unsigned comparisons, shifts and rotates with Wasm shift masking.
- i32 leading/trailing zero counts, population count, 8/16-bit sign extension and `select`.
- One fixed-size memory32, up to 4 pages (256 KiB), active constant-offset data segments and `memory.size`.
- i32 8/16/32-bit loads/stores, including unaligned access, signed narrow loads and proved bounds traps.
- An explicit pending-signature latch, with proved consumption and `BadSignature` handling; fresh invocations start with no pending signature.
- The canonical entrypoint tail jump, signature marker, stack reservation, and return.
- Static fuel charges, out-of-fuel, and explicit terminal traps, with exact consumed and remaining fuel.
- Bounds: 1 MiB Wasm input, 4,096 compiled opcodes/static control steps, 256 stack slots, a 32 KiB committed constant pool, and at most 31 live physical registers including intermediate values. Register spilling is not implemented; excessive pressure is rejected explicitly.

Unsupported instructions are rejected across the entire compiled function before lowering, even if a particular fuel limit would stop execution before reaching them. The compiler's complete memory initializer is separately matched against the committed initial image. Imports, memory growth during execution, bulk memory operations, passive segments, tables, globals, start functions, conditional guest control flow, division/remainder, and indirect calls are rejected. The implementation has public invocation inputs, fresh instance memory and no external host state.

Stack operations resolve to physical RV32 register aliases. Dead registers are reused, live aliases are preserved, and constants are loaded from committed read-only main memory. The lowerer does not evaluate input-dependent arithmetic or addresses. Guest memory is isolated from metadata, constants and runtime state. Bounds checks and signature checks use proved branches into trap exits that publish the correct fuel prefix. Guest control flow remains static; its normal-path fuel charges are resolved during lowering.

See [integer lowering](docs/integer-lowering.md) for the proved instruction sequences, edge cases and validation. Composite operations reserve consumed operands and intermediate registers until their last read. `fixtures/bitmix.wat` exercises rotates, arithmetic shifts, bit counts, sign extension, signed comparison and selection in one program.

See [store state and memory](docs/store-state.md) for the memory layout, initialization binding, traps and signature-check scope. `fixtures/memory.wat` demonstrates an unaligned store/load or a proved bounds trap depending on its input address.

The current store layout uses statement domain `v3`. Earlier `v1`/`v2` receipts must be regenerated; the verifier recomputes the new executable commitment.

## Proof statement and trust boundary

See [docs/soundness.md](docs/soundness.md) for the exact statement and limitations.

The verifier reconstructs canonical compilation and lowering from the expected Wasm, entrypoint, inputs and fuel limit. It checks the resulting executable commitment, STARK segments, successful completion of the OpenVM program, the Merkle authentication of public outputs to final memory, and the claimed result/status/fuel.

OpenVM's production App parameter constructor is used, targeting its documented 100-bit proof-system security. This prototype and the semantic lowering have not been audited. There is no recursive aggregation, settlement wrapper, authenticated Fluent state transition, or whole-chain post-quantum security claim.

## Validation

`make test` runs release-mode tests including canonical-interpreter differential execution, integer edge cases, complete memory snapshots, unaligned/boundary accesses, atomic trapping stores, fuel, signature-latch behavior, real proof round trips, and rejection of changed code, initial state, inputs, fuel, output claims, and public values.

`tests/differential.rs` executes the OpenVM instructions without proving so it can cover many cases quickly. `tests/proof.rs` produces cryptographic proofs; it does not substitute a mock constraint check.

`make e2e` runs the [Wasm end-to-end suite](e2e/README.md): pinned official i32 assertions, real proofs for every supported export, and binary Wasm scenarios proved and verified in separate CLI processes. `make e2e-full` proves all 302 supported upstream invocations. Standard e2e coverage is included in `make test`; unsupported cases are counted explicitly.

## Performance comparison

See the [measured CPU comparison](docs/benchmarks/2026-12-04-openvm-sp1-cpu.md) and [benchmark methodology](benchmarks/README.md) for the matched native OpenVM versus SP1-interpreter runs, pinned versions, build commands and limitations. The SP1 integration is optional and has separate dependency lockfiles.

The [native rWasm SP1 fork assessment](docs/benchmarks/2026-12-04-sp1-native.md) covers the dedicated rWasm AIR fork separately, including reproducible bring-up failures and the statement differences that prevent a matched timing comparison.

Historical measurements use their recorded source snapshots. The current `v3` store-state layout changes native receipts and traces; its [memory smoke record](docs/benchmarks/2026-12-04-memory-macos-arm64.json) is a correctness sample rather than an updated cross-backend benchmark.

## Next milestones

1. Add matched rWasm-interpreter-on-OpenVM, current SP1, and powdr-wasm benchmarks with pinned hardware, revisions, proof parameters, raw data and total costs.
2. Implement custom stack/control/fuel instruction adapters only where measured traces justify them; compare against this direct-lowering baseline.
3. Expand control flow, calls, integer instructions, memory and tables with differential and adversarial tests. Authenticate any new dynamic lowering/code path.
4. Add CPU/GPU trace generation and aggregation measurements, including RAM/VRAM and verifier cost.
5. Integrate authenticated Fluent host/state witnesses, dynamic code, nested calls and rollback semantics, then demonstrate a block/state transition proof.

The 2–5× target remains an untested hypothesis. Production deployment and settlement migration are separate milestones.

## Dependency pins

- rWasm 0.7.3: `56625487d1afbcf4cc6eba9391ea48b2bb6b59d9` (canonical `devel` snapshot).
- OpenVM v2.1.0: `05f3b73e7294fbb6d38155abafc98f1fe2bcfb73`.
- OpenVM STARK backend v2.1.0: resolved commit recorded in `Cargo.lock`.

Commit `Cargo.lock` and use `--locked` for reproducible builds. Changes to the compiler, lowering, memory layout, parameter configuration or statement domain are verifier changes and need explicit compatibility review.
