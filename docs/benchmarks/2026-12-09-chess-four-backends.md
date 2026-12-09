# Chess: native OpenVM, powdr-wasm, rWasm and native SP1

On these two chess inputs, our current rWasm implementation took **8.6–8.8×** as long to prove as native Rust/RV32 on the **same OpenVM v2.1.0 backend and profile**, and **6.2–8.3×** as long as the pinned powdr-wasm extension. Its proving time remained close to native SP1 RV32. This is an application benchmark of the current implementations; it does not establish an inherent advantage of either stack or register machines.

Measured 2026-12-09 on Apple M5 Max, 48 GiB RAM, macOS 26.5.2 / aarch64, CPU only. The host exposes 18 physical/logical CPUs. Each backend requested eight Rayon/Tokio workers. Proofs ran serially without simultaneous builds or other proof suites. For each case/backend, one warmup was discarded and three fresh-process runs were retained. All **32 real proofs** were serialized and verified in separate processes.

## Proving time

| Input | Backend | Median | Min–max |
|---|---|---:|---:|
| Qf7 | Ours: rWasm/OpenVM | 10.018 s | 9.892–10.245 s |
| Qf7 | Rust → OpenVM RV32 | 1.159 s | 1.152–1.232 s |
| Qf7 | Rust → SP1 RV32 | 10.656 s | 10.625–10.659 s |
| Qf7 | powdr-wasm (no APCs) | 1.201 s | 1.181–1.296 s |
| Qh4 | Ours: rWasm/OpenVM | 9.875 s | 9.871–9.934 s |
| Qh4 | Rust → OpenVM RV32 | 1.126 s | 1.046–1.220 s |
| Qh4 | Rust → SP1 RV32 | 10.436 s | 10.403–10.647 s |
| Qh4 | powdr-wasm (no APCs) | 1.582 s | 1.276–1.709 s |

The timer includes metered execution (where applicable), trace generation and cryptographic proving. It excludes Rust/Wasm builds, frontend compilation/transpilation, key generation, executable preparation, the execution-only correctness/counting pass, serialization and verification. These are unaggregated CPU App/Core proofs; no recursive aggregation, EVM wrapper, mock parameters, GPU or network prover was used.

## Verification and process cost

| Input | Backend | Verify | Prepare + prove + verify | Whole prover process | Peak RSS | Receipt |
|---|---|---:|---:|---:|---:|---:|
| Qf7 | Ours: rWasm/OpenVM | 2.459 s | 12.837 s | 12.982 s | 10.83 GB | 1.803 MB |
| Qf7 | Rust → OpenVM RV32 | 0.254 s | 1.543 s | 1.676 s | 2.31 GB | 0.564 MB |
| Qf7 | Rust → SP1 RV32 | 0.148 s | 10.803 s | 14.293 s | 8.79 GB | 2.886 MB |
| Qf7 | powdr-wasm (no APCs) | 0.265 s | 1.587 s | 1.705 s | 3.55 GB | 0.621 MB |
| Qh4 | Ours: rWasm/OpenVM | 2.409 s | 12.491 s | 12.634 s | 10.81 GB | 1.803 MB |
| Qh4 | Rust → OpenVM RV32 | 0.251 s | 1.510 s | 1.653 s | 2.28 GB | 0.549 MB |
| Qh4 | Rust → SP1 RV32 | 0.148 s | 10.584 s | 14.111 s | 8.80 GB | 2.886 MB |
| Qh4 | powdr-wasm (no APCs) | 0.264 s | 1.969 s | 2.089 s | 3.58 GB | 0.622 MB |

Each column is the median of that metric; the sum of median phases need not equal the median of their per-sample sum. RSS is per-process peak resident memory from `wait4` (decimal GB), including setup, diagnostics, proving and in-process verification. Receipt sizes include backend-specific serialization and public data. Input authentication, statement reconstruction and public-output checks are included in verification. Fresh verifier process wall time/RSS, setup and execution-only timings are preserved in the raw samples. SP1 client initialization/key setup adds roughly 2.6 seconds outside its proving timer.

## Trace diagnostics

| Input | Backend | Static lowered instructions | Dynamic instructions | Padded trace cells |
|---|---|---:|---:|---:|
| Qf7 | Ours: rWasm/OpenVM | 213,722 | — | 92438863 |
| Qf7 | Rust → OpenVM RV32 | 13,633 | 13031 | 5565900 |
| Qf7 | Rust → SP1 RV32 | — | See SP1 note | — |
| Qf7 | powdr-wasm (no APCs) | 16,680 | 16267 | 7391484 |
| Qh4 | Ours: rWasm/OpenVM | 213,722 | — | 92426479 |
| Qh4 | Rust → OpenVM RV32 | 13,633 | 12840 | 5257452 |
| Qh4 | Rust → SP1 RV32 | — | See SP1 note | — |
| Qh4 | powdr-wasm (no APCs) | 16,680 | 15998 | 7085228 |

Static size is compiled program length, not executed work. rWasm dynamic counts were not collected in this run. SP1 reports 231,890 / 224,506 guest instructions for Qf7 / Qh4; its SDK instrumentation and guest I/O differ, so do not compare those counts as identical OpenVM execution units. Native OpenVM/powdr count diagnostics run outside the proving timer, within the complete process. Padded cells sum present AIR widths × padded heights across continuation segments; per-AIR rows/widths are in the raw JSON. All OpenVM/powdr samples used one segment.

The current rWasm trace has about **92.4 million cells**, versus **5.3–5.6 million** for native RV32 on the same backend. Load/store, memory boundary/Merkle and Poseidon2 AIRs account for roughly **75%** of its cells. This supports investigating memory traffic, initialization and lowering overhead. These measurements do not isolate the contribution of fuel checks, SDK code, stack spills, data initialization or bounds/trap handling.

## Workload and statement

All four paths link the same [`chess-app` library](../../examples/apps/guests/chess-app/src/lib.rs), including Solidity ABI decoding, Shakmaty FEN/SAN parsing, move application and checkmate validation. There is no Wasm/rWasm interpreter in either native RISC-V guest. The two inputs are the Qf7 checkmate and Fool's mate Qh4 cases; exact FENs, SANs and input digests are in the raw record. Each receives identical frame bytes and the 1,024-byte SDK header length derived from the pinned SDK. The stateless context has state 0, empty return data and a 4 KiB output limit. Successful exit 0 and empty application output are required.

Our rWasm verifier reconstructs the expected canonical program and full framed invocation. Native OpenVM and powdr use a bounded `BENCH_INPUT` symbol/export in committed initial memory: the independent verifier derives the expected executable and input memory itself. This keeps code invariant across inputs and authenticates unused frame bytes without adding a guest hash workload. These are benchmark input adapters, rather than the conventional private-hint I/O API. SP1 reads the frame/header through its SDK and commits the full frame/header/exit/output to its authenticated journal. The native/powdr guest's successful zero public output represents the empty application result; it does not reproduce rWasm's fuel/outcome journal format.

## Versions and comparability

| Path | Compiler / frontend | Prover |
|---|---|---|
| Ours | Rust 1.93.1 → SDK Wasm → rWasm `70629413` → RV32IM chips | OpenVM v2.1.0 `05f3b73e` |
| Native OpenVM | `nightly-2026-02-28` → `riscv32im-risc0-zkvm-elf` → upstream transpiler | Same OpenVM v2.1.0 / stark-backend v2.1.0 |
| Native SP1 RV32 | Succinct Rust 1.93.0-dev → RV32IM, `sp1-build` v5.2.4 | SP1 v5.2.4 Core |
| powdr-wasm | Rust 1.93.1 → Wasm → crush `330723c6` | powdr-wasm `7c246ef2`, OpenVM `v2.0.0-beta.2-powdr.1` |

The two OpenVM v2.1.0 paths use exactly the same RV32IM CPU builder/configuration, 128-byte register window, 64 public bytes and production `app_params_with_100_bits_security(20)` constructor. Rust targets, compilers and execution-model instrumentation differ: ours additionally proves canonical initialization, fuel (100,000,000 limit), bounds/traps and the SDK adapter. Native Rust omits that rWasm machinery. This controls the proof backend, rather than making compilation strategy the only variable.

The [pinned powdr-wasm revision](https://github.com/powdr-labs/powdr-wasm/tree/7c246ef25945140b629f5f03da6d4ba97977f53c) uses a different OpenVM/stark-backend fork and infinite-register crush circuits. The adapter uses its `CrushCpuBuilder`, 64 public bytes and its production security constructor at height 20. Autoprecompiles are disabled; this is the base Wasm extension, not powdr's best APC-optimized configuration. The host toolchain is explicitly overridden from upstream's 1.91.1 to 1.93.1. Compiler algorithms and AIRs are unchanged; the benchmark CLI compiles with one worker because parallel built-in discovery can renumber functions across fresh processes. Proving still uses eight workers. The adapter and patched-main/lock/binary fingerprints are recorded.

SP1 and the powdr fork use their own proof protocols, layouts, public-value encodings and assumptions. A matching nominal security constructor/height does not prove equal security across those backends. These two small successful chess inputs do not establish a general VM ranking, block throughput, crypto/precompile performance or production latency. The earlier SP1 interpreter baseline remains a separate measurement.

## Correctness and rejection checks

Every proof verified in a fresh process against expected code and input. Our rWasm executions also matched the canonical interpreter's complete outcome and guest memory. The runner passed **15 verifier rejection checks**: changed unused frame byte, changed code and appended receipt bytes on every backend, plus changed header length on all three direct adapters. It also rejected a valid non-checkmating move (`Qd6`) during native OpenVM, native SP1 and powdr execution (**three additional checks**). rWasm error/trap behavior remains covered by the application E2E suite.

## Reproduce

See [benchmark setup](../../benchmarks/README.md), [native OpenVM](../../benchmarks/openvm-app/README.md), [powdr-wasm](../../benchmarks/powdr-app/README.md) and [native SP1](../../benchmarks/sp1-app/README.md) for prerequisites and input/receipt APIs.

```sh
make bench-app BENCH_THREADS=8 BENCH_ARGS="--warmups 1 --repetitions 3"
```

[Raw summary and all samples](2026-12-09-chess-four-backends.json) include source and guest/binary hashes, build metadata, all discarded warmups, timing ranges, per-process RSS and rejection checks. Full receipts, inputs, logs and exact archived guest binaries remain locally under `artifacts/app-comparison-all/`. Source fingerprints were checked against the measured working tree before archiving. The failed parallel-compilation diagnostic was excluded from these samples.
