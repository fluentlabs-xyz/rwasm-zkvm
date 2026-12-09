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

Requires Rust **1.93.1**, Python 3 and a C/C++ build environment with Clang and
pkg-config. On Linux, install `clang libclang-dev pkg-config`. The first build
fetches pinned dependencies; normal proving needs no GPU, API key or external prover.

```sh
rustup toolchain install 1.93.1 --profile minimal --component clippy --component rustfmt
rustup target add wasm32-unknown-unknown --toolchain 1.93.1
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
make -C examples/apps chess         # FEN/SAN checkmate validation
make -C examples/apps hashes        # SHA-256 and Keccak
make -C examples/apps test-full     # prove and verify all 14 application scenarios
```

The [application crate](examples/apps/README.md) owns its guest sources, build
helper, proof runner and tests. Guest dependencies are isolated from the host
prover. The standard suite executes 14 cases, generates five representative
proofs, compares complete guest memory, and rejects changed code and claims.

## Benchmarks

### Same chess application versus native SP1 RV32

Both guests compile the same Rust chess library, including Solidity ABI decoding,
FEN/SAN parsing, applying the move and checking checkmate. SP1 runs the application
directly as RV32IM code, with **no rWasm interpreter**.

Recorded **2026-12-09**, Apple M5 Max / 48 GiB / macOS arm64, CPU only, eight
requested workers. Medians of three fresh-process runs after one warmup per
backend and input; all 16 proofs also verified in independent processes.
OpenVM **v2.1.0 App** is compared with SP1 **v5.2.4 Core**, the pinned RV32 release.

| Chess input | Ours: Wasm/rWasm/OpenVM | Native SP1 RV32 |
|---|---:|---:|
| Qf7 checkmate | 9.942 s | 10.195 s |
| Fool’s mate (Qh4) | 9.884 s | 10.489 s |

Proving was close in this pilot run. SP1 verification took **146–147 ms** versus
**2.35–2.38 s** for ours, and peak process RAM was approximately **8.8 GB** versus
**10.8 GB**. Our receipts were approximately **1.80 MB** versus **2.89 MB**.
Three samples on two inputs do not establish a broad proving-speed advantage.

The comparison covers successful application inputs. OpenVM additionally enforces
rWasm fuel; the native Rust SP1 guest has no rWasm metering. Proof parameters and
public-value formats differ, and SP1 v6/RV64 is not measured by this baseline.
See the [full results and raw samples](docs/benchmarks/2026-12-09-native-sp1-chess.md)
for timing boundaries, setup overhead, ranges and adversarial checks.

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
make bench-app      # same chess application versus native SP1 RV32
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
checks and six proof shards. Larger opt-in suites cover all official i32 proof
vectors, all crypto imports and long fuzzing campaigns. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and [documentation](docs/README.md)
for the full index.

## Execution and security scope

All **92 pure opcodes** of the pinned default rWasm ISA are lowered; the separate
syscall profile supports 13 basic and 33 crypto imports. Floating-point operations,
start functions, storage, nested host execution and resumption are outside this
profile. Unsupported operations are rejected explicitly. See the exact
[opcode inventory](docs/reference/opcodes.md) and [syscall reference](docs/reference/syscalls.md).

Defaults allow 16 MiB input Wasm, 64 MiB guest memory, 65,536 canonical instructions,
1,048,576 emitted native instructions and 67,108,864 general-path execution steps.
[Resource policies](docs/reference/limits.md) are configurable and authenticated.

The implementation generates and verifies real CPU proofs using production OpenVM
App parameters. The semantic lowering has **not been audited**. Recursive
aggregation, settlement proofs and authenticated chain-state execution remain
separate integration work. See the [security model](SECURITY.md) and
[exact proof statement](docs/security/soundness.md).

Licensed under [Apache-2.0](LICENSE).
