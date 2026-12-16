# rWasm zkVM

[![CI](https://github.com/fluentlabs-xyz/rwasm-zkvm/actions/workflows/test.yml/badge.svg?branch=devel)](https://github.com/fluentlabs-xyz/rwasm-zkvm/actions/workflows/test.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Prove WebAssembly execution with native rWasm lowering and OpenVM.**

Compile Wasm into deterministic rWasm, lower it directly to OpenVM instructions,
and generate CPU STARK proofs of the result, traps, fuel and public input/output.
The verifier reconstructs the expected program and invocation locally. Applications
run as native proved instructions, without a guest rWasm interpreter.

- **Integer WebAssembly:** control flow, recursion, indirect and tail calls, i32/i64,
  mutable globals, tables, linear memory and bulk operations.
- **Application syscalls:** input/output, context access and 33 crypto imports with
  proved implementations and canonical error/fuel behavior.
- **Reusable programs:** invocation-independent program commitments; inputs and fuel
  are authenticated through committed memory.
- **Real proof validation:** interpreter differential tests, complete memory checks,
  adversarial receipt tests, differential fuzzing and separate CLI verification.
- **Working applications:** Rust guest crates for hello world, chess, SHA-256 and
  Keccak, each with a reproducible build and proof workflow.

## Quick start

Requires Rust **1.96.0**, Python 3 and a C/C++ build environment with Clang and
pkg-config. On Linux, install `clang libclang-dev pkg-config`. The first build
fetches pinned dependencies; normal proving needs no GPU, API key or external prover.

```sh
rustup toolchain install 1.96.0 --profile minimal --component clippy --component rustfmt
rustup target add wasm32-unknown-unknown --toolchain 1.96.0
make demo
```

This proves `17 + 25 = 42`, verifies the serialized receipt, checks the canonical
interpreter result, and writes `artifacts/demo/{receipt.bin,report.json}`. The
report separates compilation, key generation, proving, verification, proof size
and process memory.

Prove and verify your own `.wasm` or `.wat` module:

```sh
mkdir -p artifacts
cargo run --release --locked -- prove fixtures/add.wat main 1000 artifacts/add.bin 17 25
cargo run --release --locked -- verify fixtures/add.wat main 1000 artifacts/add.bin 17 25
```

Use `make install` to install the `rwasm-openvm` CLI, or depend on the
[`rwasm-openvm` library](crates/zkvm/README.md) from Rust. See the
[CLI guide](docs/guides/cli.md) and [Rust API guide](docs/guides/rust-api.md).

## Applications

```sh
make -C examples/hello-world prove   # stateless Hello, World!
make -C examples/nested-exec prove   # A → B → C, three real proofs and fresh verification
make -C examples/shared-state prove  # shared storage, nested rollback, recursive STF proof
make -C examples/shared-state continuations  # proofs at each _exec interruption
make bench-continuations                    # matched A -> B -> C proof comparison
make -C examples/apps chess         # FEN/SAN checkmate validation
make -C examples/apps hashes        # SHA-256 and Keccak
make -C examples/apps test-full     # prove and verify all 14 application scenarios
```

The [application crate](examples/apps/README.md) owns its guest sources, build
helper, proof runner and tests. Guest dependencies are isolated from the host
prover. The standard suite executes 14 cases, generates five representative
proofs, compares complete guest memory, and rejects changed code and claims.

## Optional fuel and optimized lowering

Fuel remains enabled by default. Add `--no-fuel` to both `prove` and `verify`
(or their framed variants) for trusted programs. The verifier authenticates the
selected compiler policy. Register/local caching, stack-pointer folding and safe
memory optimizations are enabled by default; unmetered programs can also use
precomputed constant initialization. Memory safety and the separate execution
budget remain enforced. See [compiler options](docs/architecture/optimizations.md).

```sh
mkdir -p artifacts
cargo run --release --locked -- prove --no-fuel fixtures/add.wat main 0 artifacts/add-unmetered.bin 17 25
cargo run --release --locked -- verify --no-fuel fixtures/add.wat main 0 artifacts/add-unmetered.bin 17 25
```

## Benchmarks

### Full Fluent blocks

The [Fluent Block comparisons](#full-fluent-block-benchmarks) cover eight direct rWasm contract calls across four execution profiles, including a fixed-code STF circuit experiment with freshly measured General controls. The following table retains the earlier fixture measurements.

Full core-STF fixtures run transaction recovery, REVM and trie processing, with application frames lowered natively, `_exec` interruptions and root-only `_resume`. On an M5 Max with eight CPU threads, isolated compressed-proof samples were:

| Full block | Native OpenVM STF | SP1 RV64 with rWasm interpretation |
|---|---:|---:|
| empty | 20.71 s | 373.48 s |
| transfer-10 | 794.64 s | 422.39 s |
| nested-abc | 993.28 s | unmeasured |
| rwasm-storage | 91.27 s | 414.85 s |

All eight blocks match the same expected headers, state/receipt roots, gas and public prefix; four new proofs verify in fresh processes. Execution medians use three samples; proof timings use one. The SP1 rows reuse the earlier same-machine run. Software root ECDSA and crypto embedded in the historical genesis Wasm remain; circuit/security profiles differ. [Measurements, limits and reproduction](docs/benchmarks/2026-12-14-full-fluent-stf.md).

### Fibonacci over 32-bit words

The standalone iterative i32 benchmark runs F(n) modulo 2^32, with no SDK code or
application i64 arithmetic. At 10,000 iterations:

| Profile | Proving median |
|---|---:|
| rWasm, metered | 3.734 s |
| rWasm + register IR, metered | 3.470 s |
| rWasm, unmetered with runtime initialization | 3.362 s |
| rWasm + register IR, unmetered with runtime initialization | 3.400 s |
| Native Rust/OpenVM RV32 | 1.341 s |
| powdr-wasm, no autoprecompiles | 1.716 s |

IR removes about 24% of executed instructions unmetered, but padded traces and
proving time depend on the profile. Constant preinitialization adds a large fixed
cost for this tiny module; the full report includes those default-optimization
profiles as well. All 64 actual proofs verified independently, and all 42 negative
checks passed. [Results, raw samples and comparison boundaries](docs/benchmarks/2026-12-09-fib32.md).

```sh
make bench-fib32
```

### Control-flow register IR

An opt-in register IR now keeps selected stack/local values in registers across
branches and loops, using liveness and interference coloring. rWasm bytecode and
the canonical runtime remain unchanged. Enable `{"register_ir": true}` through
`--compiler-options options.json` on both prove and verify; fuel remains independent.

The controlled chess comparison did **not** show a useful proving improvement:
unmetered Qf7 was 4.398 s versus 4.257 s, and Qh4 was 4.596 s versus 4.645 s.
Trace cells fell about 1.2%, while the program table retained its padded height.
The previous lowerer remains the default. All 40 proofs verified in fresh processes
and all 23 rejection checks passed. See [measurements and raw samples](docs/benchmarks/2026-12-09-register-ir.md).

### Earlier lowering measurements

Recorded 2026-12-09, Apple M5 Max / 48 GiB / CPU / eight workers. Medians of three
samples after warmup; all **40 real proofs** independently verified, with **27
negative checks**. The Qf7 input uses the same Wasm/frame across these profiles.

| Qf7 profile | Proving | Padded trace cells |
|---|---:|---:|
| Previous lowering, fuel on | 9.828 s | 92.4 M |
| Fuel off only | 10.428 s | 112.0 M |
| Optimized, `--no-fuel` | 4.215 s | 12.6 M |
| Optimized, fuel on (default) | 9.616 s | 90.2 M |
| Native Rust/OpenVM RV32 | 1.101 s | 5.6 M |

The optimized unmetered path is **2.33× faster** than the previous lowering on
Qf7; Qh4 proves in **4.090 s**. The largest win comes from precomputed
initialization. Fuel removal alone does not improve this workload. Nonempty output
keeps runtime hashing; empty output has a constrained fast path. Metered programs
retain their initialization/fuel semantics and remain close to baseline.

See the [full ablations, timing boundaries and raw samples](docs/benchmarks/2026-12-09-lowering-optimizations.md).

```sh
make bench-opt
```

### Baseline before lowering optimizations

This historical comparison precedes the current lowering optimizations.
All paths run the same Rust library: Solidity ABI decoding, FEN/SAN parsing,
applying the move and checking checkmate. The native guests compile Rust directly
to RISC-V. powdr-wasm uses its Wasm/crush extension, with autoprecompiles disabled.

Measured **2026-12-09**, Apple M5 Max / 48 GiB / macOS arm64, CPU only, eight
requested workers. Medians of three fresh-process runs after one warmup per
backend/input; all **32 real proofs** verified in independent processes.

| Chess input | Ours: rWasm/OpenVM | Rust → OpenVM RV32 | Rust → SP1 RV32 | powdr-wasm |
|---|---:|---:|---:|---:|
| Qf7 checkmate | 10.018 s | 1.159 s | 10.656 s | 1.201 s |
| Fool’s mate (Qh4) | 9.875 s | 1.126 s | 10.436 s | 1.582 s |

**Our current rWasm path is 8.6–8.8× slower than native OpenVM** on
these inputs. Both use the same **OpenVM v2.1.0 backend, RV32IM circuits and proof
profile**. Our larger trace (92.4 million cells versus 5.3–5.6 million) leaves
substantial room to optimize lowering, initialization and memory work.

Verification took **2.41–2.46 s** for ours, **251–254 ms** for native OpenVM,
**264–265 ms** for powdr-wasm and **148 ms** for SP1. Peak prover process RAM was
approximately **10.8 / 2.3 / 3.6 / 8.8 GB**, respectively.

The native OpenVM and powdr adapters bind the full input through committed initial
memory. They omit rWasm fuel/bounds/trap instrumentation and the SDK wrapper.
powdr-wasm uses a different OpenVM fork; SP1 is the pinned **v5.2.4 RV32 Core**
release. These application-level results do not isolate stack versus register
compilation or establish equal security across backends.
The archived SP1 baseline includes full-frame serialization and unpatched software
SHA-256; it is not an I/O-normalized prover-only comparison.
See the [full results and raw samples](docs/benchmarks/2026-12-09-chess-four-backends.md).

```sh
make bench-app
```

### SP1 interpreter baseline (microbenchmarks)

Recorded **2026-12-09**, Apple M5 Max / 48 GiB / macOS arm64, CPU only, eight
requested worker threads. Each cell is the median of three measured runs after
one warmup; every generated proof verified and matched canonical result/status/fuel.
OpenVM **v2.1.0 App** and SP1 **v6.0.2 Core** are unaggregated proof configurations.

| Workload | Native OpenVM proving | SP1 interpreter proving | Proving ratio |
|---|---:|---:|---:|
| 1 i32 addition | 0.855 s | 10.695 s | 12.5× |
| 512 i32 additions | 0.802 s | 14.831 s | 18.5× |

At 512 additions, native verification was **163 ms** versus **53 ms** for SP1;
peak process RSS was **1.48 GB** versus **13.51 GB**, and receipts were **0.527 MB**
versus **2.802 MB**. Proving excludes key generation and preparation.

These are **straight-line microbenchmarks**, comparing direct lowering
with an interpreter inside SP1. Interpreter decoding, module authentication and initialization
are included in SP1 execution. The ratios do not establish a general OpenVM/SP1
ranking or predict performance on loops, crypto or applications. Versions, security
assumptions and proof formats differ. The dedicated native rWasm SP1 fork is a
[separate assessment](docs/benchmarks/2026-12-04-sp1-native.md); its add-chain probes
did not produce verified proofs, so no timing ratio is reported for it.

[Methodology and raw samples](docs/benchmarks/2026-12-09-openvm-sp1-cpu.md)
record the exact source snapshots and measurement boundaries.

### General execution

Recorded **2026-12-08** on the same machine with eight Rayon threads, OpenVM CPU
App proofs. These are single verified samples, without a competing backend.

| Workload | Iterations | Canonical instructions executed | Native instructions executed | Proving | Verification |
|---|---:|---:|---:|---:|---:|
| Arithmetic loop | 40,000 | 560,013 | 3,320,099 | 20.8 s | 2.3 s |
| Memory loop | 40,000 | 880,025 | 6,000,195 | 39.0 s | 2.3 s |
| i64 arithmetic | 40,000 | 1,960,033 | 12,080,210 | 69.3 s | 2.4 s |
| Internal calls | 40,000 | 920,013 | 5,040,099 | 32.4 s | 2.3 s |

[General-path measurements](docs/benchmarks/2026-12-08-general-path-macos-arm64.md)
include bulk copies, receipt sizes, instruction expansion and before/after results.
Historical receipts must be regenerated after statement or compiler changes.

```sh
make bench-opt      # optional fuel and lowering ablations
make bench-app      # chess: rWasm, native OpenVM, SP1 RV32 and powdr-wasm
make bench          # repeated local CPU measurements; no SP1 required
make bench-count    # general-path instruction counts, without proving
make bench-general  # general-path execution and proof measurements
make bench-compare  # matched comparison; requires the optional pinned SP1 toolchain
```

See [benchmarks/](benchmarks/README.md) for setup, timing definitions and reproduction.

## Workspace

```text
crates/
  zkvm/                 Compiler, native lowering, syscalls, prover and verifier
  cli/                  rwasm-openvm CLI and fresh-process integration tests
examples/
  hello-world/          Stateless Rust guest and Makefile
  apps/                 Chess/hash guests, proof runner and Makefile
benchmarks/
  native/               Native and general-path benchmark runners
  openvm-app/           Native Rust/RV32 OpenVM application baseline
  powdr-app/            powdr-wasm extension application baseline
  sp1-app/              Native SP1 RV32 application baseline
  sp1/                  Optional interpreter baseline, isolated host/guest lockfiles
  sp1-native/           Dedicated rWasm AIR fork diagnostics
  scripts/              Workload generation, comparison and measurement tools
e2e/                    Pinned upstream corpus, binary fixtures and suite support
fixtures/               Small programs and invocation/resource-policy fixtures
docs/                   Guides, architecture, references, security and measured results
scripts/                Repository checks and example/demo helpers
```

## Development

```sh
make check                 # build, Clippy, formatting, docs links and CI test coverage
make test-fast             # execution-only differential and fuzz checks
make test                  # complete standard suite, including real STARK proofs
make test-proofs GROUP=core # individual CI proof shard
make docs                  # Rust API documentation
```

Proof suites can take substantial time and several GB of memory. CI runs fast
checks and seven proof shards. Larger opt-in suites cover all official i32 proof
vectors, all crypto imports and long fuzzing campaigns. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and [documentation](docs/README.md)
for the full index.

## Application and STF profiles

| API | Nested calls | Shared state | Proof acceptance |
|---|---|---|---|
| `FluentProver` | Rejected | Caller-supplied frame data only | One frame proof |
| `StatelessProver` | Completed `_exec` calls | None | Host verifies every app proof and links the bundle |
| `StfProver` | Native yield/resume across approved modules | Account-scoped storage snapshot and rollback journal | Native STF kernel recursively verifies app proofs and checks the transition |
| `UnifiedBlockProver` | Native context switches inside one execution | Shared journal across transactions and nested rollback | One final proof; trace cuts depend on capacity |
| `ContinuationStfProver` | Authenticated fragments at every `_exec`; root-only, single-use `_resume` handles | Same storage journal and rollback semantics | One recursive STF proof verifies fragment boundaries and response commitments |

The [block example](examples/block/README.md) links app frames and a native STF audit
into one execution. Logical `_exec`/root-owned resume switches stay inside the trace;
physical proof segments are cut only at proving-capacity limits. See the
[unified block guide](docs/guides/unified-blocks.md) for isolation and current bounds.

The [shared-state example](examples/shared-state/README.md) proves live reads,
a reverted child write and a committed parent result across three apps. Its native
STF guest contains no application interpreter. The [kernel guide](docs/guides/stf.md)
describes code binding, state commitments and the remaining chain integration.

### Continuation proving performance

For the same shared-storage A → B → C application (ten calls, C reverts), the matched
CPU medians are **119.7 s** for continuations and
**95.0 s** for whole-frame proving. Continuations are
**26% slower**, reduced from the previous 3.24× gap, while preserving all thirteen
fragments and root-only resume. Three fresh-process samples per mode, eight workers,
fuel enabled, production 100-bit parameters; setup/keygen excluded. All six receipts
verified independently. See [measurements and reproduction](docs/benchmarks/2026-12-10-continuations.md).

For the same transaction, a separate comparison puts the actual rWasm interpreter
and shared storage inside an SP1 RV32 guest. One fresh CPU sample took **27.6 s**
for SP1 compressed proving and verification versus **116.4 s** for native aggregated
OpenVM proofs (**4.21× faster on SP1**). Native recursive composition accounts for
105.3 s of that result. The complete transaction traces match; both receipts verified
independently and passed statement rejection checks. This small fixture does not
establish scaling behavior. See [results and reproduction](docs/benchmarks/2026-12-10-stf-emulation.md).

### Unified block proving performance

For the original software-SHA kernel, the shared-storage A → B → C comparison measured:

| Path | Full prove API |
|---|---:|
| Unified native OpenVM | **12.45 s** |
| Separate native fragments + recursive STF | 122.62 s |
| SP1 RV32 interpreter, compressed proof | 27.95 s |

The unified path is **9.85× faster** than separate-fragment composition and **2.25×
faster** than SP1 emulation on this small fixture. Eight unified transactions took
**28.58 s total**, with **two capacity segments for eighty logical interruptions**.
All four measured receipts verified independently and complete normalized traces
matched emulation. One sample per case, eight workers, setup/keygen excluded;
the eight-transaction case is not an SP1 batch comparison.
See [results and reproduction](docs/benchmarks/2026-12-10-unified-blocks.md).

A fresh rerun with the current native-SHA kernel measured **12.20 s** for one
transaction versus **27.90 s** for SP1 RV32 emulation (**2.29× faster**).
Eight native transactions took **17.18 s** in one physical segment. All four
receipts verified independently and full normalized traces matched. One CPU sample
per case, eight workers, complete compressed proof pipelines; the eight-transaction
case has no matched SP1 batch. See [rerun results](docs/benchmarks/2026-12-10-stf-sp1-rerun.md).

### Native SHA-256 commitments

The current default uses OpenVM native SHA-256 and skips unused standalone
transaction commitments. Streaming serialization stays an optional experiment.
The same block statement is retained.

| Matched block | Original instructions | Optimized instructions | Original prove API | Optimized prove API |
|---|---:|---:|---:|---:|
| One transaction | 396,447 | **118,019** | 12.62 s | **12.33 s** |
| Eight transactions | 2,940,357 | **889,652** | 29.48 s | **16.79 s** |

Three fresh proof samples per endpoint, eight CPU workers; medians shown. All twenty
ablation receipts verified independently and had identical witnesses, state and
commitments. The previous 65.1% software SHA compression loop is gone; native
SHA still has circuit work. Single-transaction proving remains around 12.3 s.
See [hashing measurements and reproduction](docs/benchmarks/2026-12-10-native-hashing.md)
and run `make bench-hashing`. Hashing ablations and the paired SP1 comparison are
separate runs; see the fresh STF rerun above for the current paired comparison.

### Five STF execution architectures

The same A → B → C transaction, with shared storage and nested rollback:

| Architecture | Full compressed prove + verify, median |
|---|---:|
| rWasm native interruptions/context switches | **13.15 s** |
| rWasm-over-rWasm interpreter | **34.77 s** |
| SP1 RV32 + rWasm interpreter | **29.41 s** |
| OpenVM RV32 + rWasm interpreter | **14.32 s** |
| powdr-wasm + wasmi (original Wasm apps) | **22.26 s** |

Three fresh CPU samples per path, eight workers, setup/keygen excluded. All fifteen
receipts verified independently; all twenty interpreter tampering cases were rejected.
Wasmi executes the original Wasm apps and includes validation/translation inside
the guest. Its fuel schedule differs (4,471 vs 15,080 rWasm fuel); application effects
match and each proof commits its own full fuel accounting. All interpreter rows use
software SHA; native uses its current SHA extension. powdr uses an older OpenVM fork.

See the [five-way report](docs/benchmarks/2026-12-10-five-way-stf.md),
[earlier four-way results](docs/benchmarks/2026-12-10-four-way-stf.md), and run
`make bench-interpreters`.

### Larger A → B → C workloads

One transaction and three app frames, with shared storage and C reverting. The
compute case runs 1,024 arithmetic rounds per app (3,072 total). The storage case
runs 128 rounds per app over 32 slots, with 128 reads, 128 writes and **258 logical
interruptions**. Both use the same app modules and interpreter guests as a matched
small control with zero mix rounds, one storage slot and ten interruptions.

| Architecture | Control: full prove + verify | Compute: full prove + verify | Storage: full prove + verify |
|---|---:|---:|---:|
| rWasm native interruptions/context switches | **13.00 s** | **14.63 s** | **23.04 s** |
| rWasm-over-rWasm interpreter | 34.09 s | 341.19 s | 307.89 s |
| SP1 RV32 + rWasm interpreter | 27.85 s | 101.91 s | 155.50 s |
| OpenVM RV32 + rWasm interpreter | 13.54 s | 27.97 s | 44.41 s |
| powdr-wasm + wasmi (original Wasm apps) | 19.86 s | 29.96 s | 49.01 s |

Three sequential CPU samples per cell, eight workers; setup/keygen excluded.
Native is **6.97× faster than SP1** for compute and **6.75×** for storage; against
OpenVM RV32 emulation, **1.91×** and **1.93×**. All 45 receipts across control and
larger cases verified independently, with 63 rejection checks. Fuel schedules and
backend/SHA differences follow the comparison boundaries above. powdr storage uses
three capacity-limited segments under its existing height-20 App parameters.

See the [full report, control and raw samples](docs/benchmarks/2026-12-10-scaled-stf.md)
and [case definitions](benchmarks/stf-emulation/SCALED.md). Run `make bench-scaled`.

### Interpreter lowering profile (2026-12-10)

The compute case runs the same canonical interpreter and apps through two outer
compilation paths: Rust → RV32 → OpenVM, and Rust → Wasm → rWasm → our OpenVM
lowerer. Execution profiling reproduces the instruction/segment counts from the
proved comparison above:

| Compute case | rWasm-over-rWasm | OpenVM RV32 interpreter |
|---|---:|---:|
| Executed VM instructions | 61,703,523 | 3,602,939 |
| Static program instructions | 484,421 | 51,765 |
| Physical proof segments | 29 | 2 |

The rWasm path executes **17.13× more instructions** and takes **12.20× longer**
for full prove + verify. Its standalone metered execution takes about **0.365 s**;
proving the expanded trace and compressing segment proofs dominate elapsed time.
The current lowering adds operand-stack traffic, checks and bookkeeping:

| Exact native instruction category, rWasm compute | Instructions | Share of executed instructions |
|---|---:|---:|
| Outer execution-step counter decrements | 14,351,125 | 23.26% |
| Outer operand-stack-relative loads/stores | 8,792,628 | 14.25% |
| Materializing high bits of stack-bound constants | 3,548,660 | 5.75% |

These are instruction shares, **not percentages of proving time**. Outer fuel is
already disabled; the separate execution-step budget still updates per canonical
opcode, while inner application fuel remains enforced. The ALU trace approaches
its height-20 segment limit repeatedly. The lowerer also implements `br_table` as
a linear comparison chain and spills cached stack values at control-flow boundaries.

An **execution-only** experiment with the existing register-IR option reduces
compute instructions by **8.6%** (61.70M → 56.38M), but increases segments
**29 → 31**. Storage instructions fall **5.4%** (54.92M → 51.95M), with segments
**28 → 31**. The control saves **2.2%** with three segments unchanged. Outputs match
in all cases. No new proofs or proving-speed improvements were established for
this IR experiment; both instruction count and per-AIR segment capacity matter.

[Profiling counts, experiment results and provenance](docs/benchmarks/2026-12-10-interpreter-profile.json)
are recorded separately from the measured proof timings. Complete execution-only
profiles, diagnostic source and logs are retained locally under ignored
`artifacts/stf-emulation/interpreter-profile-20261210/`.

## Full Fluent block benchmarks

The latest experiment freezes the STF instruction image into the verification key and
omits untouched code regions. This specializes instruction fetching; arithmetic, memory,
crypto and application interpretation retain the existing OpenVM circuits.

| Execution mode | Proving | Key generation | Executed instructions | Segments |
|---|---:|---:|---:|---:|
| rWasm OpenVM General | 146.89 s | 1.20 s | 14,914,679 | 3 |
| rWasm OpenVM Specialized STF (fixed fetch) | 141.19 s | 61.71 s | 14,914,679 | 2 |
| RISC-V OpenVM General | 33.43 s | 1.18 s | 2,271,133 | 1 |

Three fresh, independently verified compressed proofs of the same eight-transaction
Fluent Block, M5 Max, eight CPU workers, one sample per row. Guest binaries and raw input
are unchanged. Fixed-fetch proving is **1.04x faster** than general rWasm and
takes **4.22x** the RV32 control's proving time. Code preprocessing moves into key
generation; the [full report](docs/benchmarks/2026-12-16-fluent-stf-fixed-circuits.md) includes setup costs, actual
code-region usage, validation and source/proof evidence. This mode changes verifier identity.
The measured cold phase total is **205.46 s** versus **150.53 s** for general rWasm.
The small single-sample proving reduction does not establish a useful speed advantage;
this remains an opt-in experiment.

### Earlier compiler-compaction rerun

This earlier paired rerun adds compiler compaction and trace reduction. Both rows are
fresh, independently verified compressed proofs of the same eight-transaction Fluent Block
on M5 Max with eight CPU workers. Both General roots interpret applications.

| Execution mode | Proving | Executed instructions | Segments | Fresh verification | Proof bytes |
|---|---:|---:|---:|---:|---:|
| rWasm OpenVM General | 144.81 s | 14,914,679 | 3 | 9.46 ms | 267,383 |
| RISC-V OpenVM General | 33.84 s | 2,271,133 | 1 | 9.69 ms | 267,287 |

rWasm proving changes **165.96 → 144.81 s (1.15x faster)**,
with **10.50% fewer executed instructions**. Proof segments remain at three.
Linked native code shrinks **18.16%**, but the padded program table stays at
**16,777,216 rows**. rWasm still takes **4.28x** the fresh
RV32 control's proving time. Guest binaries, input and proof configuration are unchanged.
One sample per row.

[Results, compiler changes, tests and raw evidence](docs/benchmarks/2026-12-16-fluent-stf-compiler-compaction.md)

### Earlier square-root and marshalling rerun

This earlier paired rerun adds constrained square-root hints, aligned crypto word copies
and fewer guest point copies. These earlier, independently verified compressed proofs
used the same eight-transaction Fluent Block, M5 Max and eight workers.

| Execution mode | Proving | Executed instructions | Segments | Fresh verification | Proof bytes |
|---|---:|---:|---:|---:|---:|
| rWasm OpenVM General | 165.96 s | 16,663,768 | 3 | 9.58 ms | 267,383 |
| RISC-V OpenVM General | 36.06 s | 2,271,133 | 1 | 10.63 ms | 267,287 |

rWasm improves **256.25 → 165.96 s (1.54x)**, with
**47.12% fewer instructions** and **4 → 3 segments**.
It still takes **4.60x** the fresh RV32 control's proving time. Both General modes
interpret applications; this change adds no application interruptions. One sample per row.
The larger rWasm program table remains; these counters do not divide proof time by cause.

[Paired results, conditions, tests and raw evidence](docs/benchmarks/2026-12-16-fluent-stf-sqrt-marshalling.md)

### Earlier seven-mode full-ECC matrix

Full-ECC acceleration is now available for the **Wasm/rWasm General root**, with the same
pinned recovery/point algorithms and OpenVM ECC plus coordinate/scalar arithmetic circuits
used by RV32. General modes retain application interpretation; Interruptions use native
rWasm app frames. Fluent Block is the same eight signed direct rWasm contract calls,
208,424 gas, and eight native interruptions/root resumptions in the interruption modes.

| Execution mode | Signature acceleration | Proving | Executed instructions |
|---|---|---:|---:|
| rWasm OpenVM General | Full ECC | 256.25 s | 31,511,691 |
| rWasm OpenVM Interruptions | Full ECC | 33.79 s | 1,908,050 |
| RISC-V SP1 General | Pinned SP1 crypto | 428.10 s | 5,235,185 |
| RISC-V OpenVM General | Full ECC | 36.91 s | 2,271,133 |
| rWasm OpenVM General | Field only | 3,968.93 s | 535,752,097 |
| rWasm OpenVM Interruptions | Field only | 591.17 s | 76,580,001 |
| RISC-V OpenVM General | Field only | 619.27 s | 76,943,470 |

Seven fresh compressed CPU proofs, each independently verified in a new process. Identical
raw-v1 witnesses and core-STF result; M5 Max / 48 GiB / eight Rayon workers, sequential,
one sample per mode. Proving excludes builds, preparation, key generation and verification.
All OpenVM modes use the same height-24 crypto configuration; SP1 keeps its existing RV64
guest and patched crypto. Protocols, wrapper ABIs and security profiles differ.

Full-ECC Wasm improves from its new field-only control's **3,968.93 → 256.25 s**
(**15.49×**), with 69 → 4 segments.
Its root remains Wasm; this acceleration does not depend on app interruptions. Native
interruptions and RV32 General remain separate full-ECC profiles. Small single-sample
ordering differences are not statistically established speedups.

[Full-ECC Wasm results, conditions, tests and raw evidence](docs/benchmarks/2026-12-16-fluent-stf-wasm-ecc.md) · [Reproduce](benchmarks/fluent-stf/README.md#accelerated-signatures-and-matched-field-controls)

### Earlier field-only Wasm comparison

**Fluent Block** contains eight signed calls to eight direct rWasm storage contracts. Each
writes to its own account; all eight succeed, using 208,424 gas and eight `_exec`
interruptions/root resumptions in the native mode. The earlier mixed fixture remains
**EVM Block**, with its original input and block hash preserved.

This earlier run used two acceleration levels: full secp256k1 ECC for RV32 roots, and
RustCrypto recovery with accelerated coordinate-field multiplication for the field-only
controls and Wasm root.

| Execution mode | Signature acceleration | Proving | Executed instructions |
|---|---|---:|---:|
| rWasm OpenVM Interruptions | Full ECC | 32.78 s | 1,907,226 |
| RISC-V OpenVM General | Full ECC | 33.86 s | 2,272,393 |
| RISC-V SP1 General | Pinned SP1 crypto | 408.58 s | 5,235,185 |
| rWasm OpenVM General | Field only | 3,467.51 s | 535,761,820 |
| rWasm OpenVM Interruptions | Field only | 525.83 s | 76,580,001 |
| RISC-V OpenVM General | Field only | 514.08 s | 76,943,470 |

All six are real compressed CPU proofs of identical raw-v1 witness bytes and the same
core-STF result, verified in fresh processes. Apple M5 Max / 48 GiB / eight Rayon workers,
sequential, one sample per row. Proving excludes build, discovery, executable preparation,
key generation and verification. All OpenVM rows use the same height-24 crypto configuration.
SP1 retains its existing RV64 guest and patched crypto; proof/security profiles differ.

Full-ECC interruptions are **12.47× faster than SP1** here, while full-ECC OpenVM General is
**12.07× faster**. This improvement primarily comes from recovery/backend changes. Their
32.78 vs 33.86 s difference is small, and the field-only controls reverse the ordering;
one sample does not establish a small context-switching advantage. The three field-only
OpenVM rows use the same RustCrypto recovery algorithm. Wasm General had **field-only**
acceleration in that measurement; the new table above uses its full-ECC backend. General rows retain app interpretation.

[Accelerated results, conditions, tests and raw evidence](docs/benchmarks/2026-12-16-fluent-stf-signature-acceleration.md) · [Reproduce](benchmarks/fluent-stf/README.md#accelerated-signatures-and-matched-field-controls)

### Before signature acceleration

The previous same-block measurements are retained below. OpenVM root recovery was software
k256; SP1 already used its patched crypto. RV32 OpenVM used height 22, versus height 24 for
Wasm and every current OpenVM row. These historical comparisons are not crypto-only ablations.

| Backend | Fluent Block (8 rWasm tx) | Executed instructions |
|---|---:|---:|
| rWasm OpenVM General | 10,231.66 s | 1,612,534,413 |
| rWasm OpenVM Interruptions | 644.76 s | 90,490,261 |
| RISC-V SP1 General | 418.65 s | 5,235,185 |
| RISC-V OpenVM General | 684.01 s | 90,855,977 |

All four were real compressed CPU proofs with fresh-process verification on the same machine
and witness. Software recovery dominated the OpenVM root; native application and bridge work
was only 0.04% of executed instructions. SP1 is unchanged in the new run.

[Earlier Fluent Block results and instruction profile](docs/benchmarks/2026-12-15-direct-rwasm-block.md)

### Earlier raw-witness comparison

The preceding comparison uses raw bytecode witnesses and Fluentbase verified-code handles. Both backends prove identical raw-v1 witnesses for the same full synthetic blocks as the earlier runs. Real compressed CPU proofs on the Apple M5 Max, eight Rayon threads, one prover at a time.

| Backend | Empty | Transfer-10 | A → B → C | rWasm storage | EVM Block (8 tx) |
|---|---:|---:|---:|---:|---:|
| rWasm OpenVM Interruptions | 20.94 s | 790.84 s | 394.20 s | 99.04 s | 956.77 s |
| RISC-V OpenVM General | 21.02 s | 802.93 s | 849.13 s | 96.62 s | 1,446.44 s |

Interruptions are **1.51× faster on the mixed EVM Block** and **2.15× faster on A → B → C**. Raw witnesses reduce mixed-block interruption proving by a further **20.9%** (1,209.03 → 956.77 s), with 164.5M → 129.5M instructions and 25 → 20 segments. General improves from 1,558.35 → 1,446.44 s. Small fixtures remain close; these are single samples.

All ten raw-format proofs and an additional legacy-format compatibility proof passed fresh-process verification. State, receipt roots, gas and rollback match the legacy blocks. Existing witness serde, executor implementations and REVM persisted encoding remain compatible. Source APIs are implemented in Fluentbase and Fluent STF; this measurement still uses the benchmark-local native OpenVM adapter.

[Raw-witness results, profiles and source evidence](docs/benchmarks/2026-12-15-fluent-stf-raw-witness.md) · [Reproduce](benchmarks/fluent-stf/README.md#raw-bytecode-witnesses)

### Earlier bridge optimization with legacy witnesses

The preceding stage optimized the authenticated interruption bridge while retaining legacy witnesses. Real compressed CPU proofs on the same Apple M5 Max, eight Rayon threads, one prover at a time. Both backends prove identical serialized full-block fixtures and the same core-STF result.

| Backend | Empty | Transfer-10 | A → B → C | rWasm storage | EVM Block (8 tx) |
|---|---:|---:|---:|---:|---:|
| rWasm OpenVM Interruptions | 20.06 s | 802.18 s | 687.93 s | 94.66 s | 1,209.03 s |
| RISC-V OpenVM General | 21.21 s | 860.60 s | 946.98 s | 99.54 s | 1,558.35 s |

On the mixed EVM Block, interruptions are **1.29× faster than RISC-V OpenVM General**. Interruption proving fell **37.7%**, from 1,940.63 s to 1,209.03 s. Executed instructions fell from 247.8M to 164.5M, with 41 → 25 segments. The bridge now accounts for 0.036% of execution instructions; this is not a percentage of proving time.

All ten new proofs passed fresh-process verification. Invocation-field, memory and resume-replay attacks against a real receipt are rejected. There is one CPU proof per cell; small differences are not statistically established speedups. The root/native ABI, module authentication cache, copies and context saves were optimized; application compiler lowering is unchanged. This remains a benchmark-local STF integration.

[Optimization results, profile and raw evidence](docs/benchmarks/2026-12-15-fluent-stf-bridge-optimized.md) · [Reproduce](benchmarks/fluent-stf/README.md#optimized-interruption-bridge)

### Earlier four-backend baseline

The following measurements predate the interruption-bridge optimization above.

Real CPU compressed proofs on the Apple M5 Max with 48 GiB RAM and eight Rayon threads. All columns are full synthetic blocks; **EVM Block** mixes eight signed transactions, nested rollback, EVM storage and direct rWasm storage.

| Backend | Empty | Transfer-10 | A → B → C | rWasm storage | EVM Block (8 tx) |
|---|---:|---:|---:|---:|---:|
| rWasm OpenVM General | 45.51 s | 11,818.02 s | 6,234.28 s | 1,276.52 s | 14,922.78 s |
| rWasm OpenVM Interruptions | 20.71 s | 794.64 s | 993.28 s | 91.27 s | 1,940.63 s |
| RISC-V SP1 General | 373.48 s | 422.39 s | 2,195.46 s | 414.85 s | 2,291.48 s |
| RISC-V OpenVM General | 22.14 s | 829.78 s | 920.49 s | 93.69 s | 1,649.31 s |

All 20 cells have real compressed proofs and fresh-process verification. Seven earlier samples are retained; thirteen missing cells were measured by the new sequential runner. Proving times exclude compilation, discovery, executable preparation, key generation and fresh verification.

The Interruptions row uses an RV32 STF root and native lowered rWasm application frames. General rows retain rWasm application interpretation inside the proved STF. SP1 uses RV64; OpenVM uses RV32 circuits. EVM bytecode remains interpreted in every row. These are different circuit/security and crypto-acceleration profiles, with one CPU proof sample per cell.

[Detailed results, fixture contents and raw evidence](docs/benchmarks/2026-12-15-full-fluent-stf-matrix.md) · [Build and reproduce](benchmarks/fluent-stf/README.md)

## Execution and security scope

All **92 pure opcodes** of the pinned default rWasm ISA are lowered; the separate
syscall profile supports 13 basic and 33 crypto imports. Floating-point operations,
start functions, storage and resumption are outside the fresh-frame
profile. A separate [stateless `_exec` bundle API](docs/guides/stateless-exec.md)
supports authenticated nested calls across a verifier-selected module catalog. The
[recursive STF storage kernel](docs/guides/stf.md) verifies native app proofs inside
a proved scheduler and checks shared storage and nested rollback.
Unsupported operations are rejected explicitly. See the exact
[opcode inventory](docs/reference/opcodes.md) and [syscall reference](docs/reference/syscalls.md).

Defaults allow 16 MiB input Wasm, 64 MiB guest memory, 65,536 canonical instructions,
1,048,576 emitted native instructions and 67,108,864 general-path execution steps.
[Resource policies](docs/reference/limits.md) are configurable and authenticated.

The implementation generates and verifies real CPU proofs using production OpenVM
App parameters. The semantic lowering and STF kernel have **not been audited**.
The STF kernel includes recursive app-proof verification. The full-block benchmark
proves the production core STF on offline synthetic fixtures. DA/KZG, Nitro,
settlement and production chain integration remain separate work. See the [security model](SECURITY.md) and
[exact proof statement](docs/security/soundness.md).

Licensed under [Apache-2.0](LICENSE).
