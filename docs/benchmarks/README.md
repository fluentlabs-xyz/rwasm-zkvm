# Measurement archive

Use the dated records below with their recorded source snapshot. Historical
receipts and timing ratios are not automatically compatible with the current
compiler, statement domains or resource profile.

| Record | Scope |
|---|---|
| [Unified native blocks](2026-12-10-unified-blocks.md) | Native app switches within capacity segments; matched fragment/SP1 comparison and an eight-transaction block |
| [Native aggregation vs SP1 RV32 emulation](2026-12-10-stf-emulation.md) | Same shared-storage A → B → C; recursive final receipts, complete trace equality and six rejection checks |
| [Authenticated continuations](2026-12-10-continuations.md) | Same shared-storage A → B → C against whole-frame proving; three matched pairs, six independently verified recursive proofs |
| [32-bit Fibonacci](2026-12-09-fib32.md) | Iterative wrapping i32, two sizes, IR/fuel/init ablations, native OpenVM and powdr; 64 verified proofs |
| [Control-flow register IR](2026-12-09-register-ir.md) | Opt-in CFG allocation vs previous lowering and native OpenVM; 40 verified proofs, no useful chess proving gain |
| [Lowering optimizations](2026-12-09-lowering-optimizations.md) | Optional fuel, register caching, initialization and memory/journal ablations; 40 verified proofs |
| [Four-backend chess](2026-12-09-chess-four-backends.md) | Same chess app: rWasm, native OpenVM, SP1 RV32 and powdr-wasm; 32 independently verified proofs |
| [Native SP1 RV32 chess](2026-12-09-native-sp1-chess.md) | Same application library, two successful inputs, repeated verified CPU runs |
| [Current SP1 interpreter comparison](2026-12-09-openvm-sp1-cpu.md) | Verified 1/512-addition runs; three samples after warmup |
| [General-path CPU](2026-12-08-general-path-macos-arm64.md) | Loops, memory, i64, calls, bulk copies; single verified samples |
| [SP1 interpreter comparison](2026-12-04-openvm-sp1-cpu.md) | Matched addition chains; one warmup and three measured runs per backend |
| [Native rWasm SP1 assessment](2026-12-04-sp1-native.md) | Dedicated AIR fork diagnostics; no valid matched add-chain timing |
| [Application validation](2026-12-08-fluentbase-apps-macos-arm64.json) | Historical chess/hash conformance run, not isolated performance |
| [Capacity validation](2026-12-07-capacity-macos-arm64.json) | Resource-boundary proof checks |
| [Crypto validation](2026-12-07-crypto-macos-arm64.json) | Crypto import proof checks |

See [methodology and reproduction](../../benchmarks/README.md) for current commands.

## Initial CPU smoke measurement

`2026-12-04-add-macos-arm64.json` records a single local run of `make demo` on macOS/aarch64 with 18 available hardware threads. It is not a hardware-normalized comparison or a throughput forecast.

This is the historical `f0c0559` smoke result. The current lowerer reuses physical RV32 registers and loads constants from committed main memory, changing executable commitments and instruction counts. Use the [newer matched comparison](2026-12-04-openvm-sp1-cpu.md) for the later historical comparison; regenerate receipts with the current code.

The workload has two i32 parameters and one addition. It returned 42, consumed 4 of 1,000 fuel, and matched the canonical interpreter. The native lowering produced 10 OpenVM instructions, including eight output stores and termination; the canonical module contains 12 rWasm opcodes including initialization.

The captured run measured approximately:

- 828 ms for metering, trace generation and CPU proving, excluding key generation and executable preparation.
- 106 ms for verification, including reconstruction of the expected executable commitment.
- 525,883 bytes for the binary receipt, including public-output authentication and its claim.
- 3,844,952 padded trace cells, summed as each present AIR's total width times padded height.
- 1.49 GB peak process RSS and 1.74 s wall time for the complete demo process, excluding Cargo compilation.

Fixed lookup/range tables dominate this tiny trace. These numbers do not establish scaling behavior, cost per EVM gas, a benefit over interpreter proving, or the issue's proposed 2–5x improvement.

The raw report includes all measured phases, per-AIR dimensions, host information, and a source fingerprint covering the Rust sources, dependency manifests/lockfile, toolchain, fixtures and measurement script. Reproduce with `make demo`; the current run is written under `artifacts/demo/`. Cryptographic proofs and timings can vary between runs.
