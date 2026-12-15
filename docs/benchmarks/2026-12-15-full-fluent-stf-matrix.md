# Full Fluent STF: four proving backends

Naming note: the historical internal fixture ID `fluent-block` in this report and its raw evidence refers to **EVM Block**, now stored as `evm-block`. The new **Fluent Block** fixture contains eight direct rWasm contract calls and has separate measurements.

Apple M5 Max, 48 GiB RAM, 18 logical CPUs, eight Rayon threads. Measured on 2026-12-14–15 (UTC). All 20 cells have compressed proofs and independent fresh verification.

## CPU proving time

| Backend | Empty | Transfer-10 | A → B → C | rWasm storage | EVM Block (8 tx) |
|---|---:|---:|---:|---:|---:|
| rWasm OpenVM General | 45.51 s | 11,818.02 s | 6,234.28 s | 1,276.52 s | 14,922.78 s |
| rWasm OpenVM Interruptions | 20.71 s | 794.64 s | 993.28 s | 91.27 s | 1,940.63 s |
| RISC-V SP1 General | 373.48 s | 422.39 s | 2,195.46 s | 414.85 s | 2,291.48 s |
| RISC-V OpenVM General | 22.14 s | 829.78 s | 920.49 s | 93.69 s | 1,649.31 s |

Times are seconds inside the CPU compressed-proving call. Compilation, discovery, executable preparation, key generation and fresh verification are recorded separately. All cells use one proving sample. The four earlier interruption samples and three earlier SP1 samples are reused from their recorded full-block runs; new cells have separate logs, receipts, hashes and source fingerprints. The results are implementation measurements with different circuit/security and crypto-acceleration profiles, not a matched-security or production-throughput comparison.

On the mixed EVM Block, interruptions are **7.69× faster than full-Wasm General** and **1.18× faster than SP1 General**, but **17.7% slower than OpenVM RV32 General**. These profiles differ in root compilation and crypto acceleration; the ratios do not isolate interruption overhead.

## What “EVM Block” contains

Every column is a full synthetic Fluent core-STF block. The explicitly named **EVM Block** column mixes eight signed transactions: four transfers, A → B → C delegate calls with C rollback, EVM storage commit and revert, and direct rWasm storage access. It uses 194,158 gas, six application entries, 13 interruptions and 13 resumptions. The proof bridge records 52 operations, including memory reads and root bookkeeping.

The fixture's block hash is `81ef5174a6c9ac0d0e839316bb43387afef60dcc723804ca98fa3890f313dc51`; input SHA-256 is `14897f5c536d8820432112c057bb27397d2cf0780899d4132f8cc838a136a527`. All four implementations produce the prefix SHA-256 `31322b53a425b89bfb119cba6f6210f3e270f76e701a4b383172187174533c2f`. The reference generator independently checks balances, nonce, gas, receipt statuses and storage, and its serialized fixtures regenerate byte for byte.

These are synthetic small parent states using production execution/trie logic and the pinned chain configuration. They are not recorded network blocks. The A → B → C column is a one-transaction full block, separate from the earlier storage-kernel microbenchmarks.

## Backend definitions and work

| Backend | Proved root and application execution | Mixed-block instructions | Segments |
|---|---|---:|---:|
| rWasm OpenVM General | Full STF through Wasm/rWasm, with canonical rWasm application interpretation inside | 2,374,311,345 | 270 |
| rWasm OpenVM Interruptions | RV32 STF root with native lowered rWasm application frames, `_exec` interruptions and root-only `_resume` | 247,782,903 | 41 |
| RISC-V SP1 General | Full STF on SP1 RV64, with canonical rWasm application interpretation inside | 245,484,696 | — |
| RISC-V OpenVM General | Full STF on OpenVM RV32, with canonical rWasm application interpretation inside | 208,523,764 | 33 |

Execution counts are not proof timings. RV32 and RV64 instructions have different costs. EVM bytecode is still interpreted by the historical Wasm EVM runtime in every row. The interruption profile removes the outer rWasm interpreter from application frames; its root is native RV32. Comparing it with a full Wasm STF root does not isolate context-switch cost.

OpenVM uses the pinned v2.1.0 SDK at `05f3b73`, 100-bit application parameter constructors, sparse initial memory, native Keccak and compressed recursion. RV32 profiles select maximum trace height 22; the full-Wasm profile selects 24 for its 11.32-million-instruction program. Its canonical module has 1,787,771 instructions. The selectable code ceiling is 4,194,304, while defaults remain 65,536 instructions, 16 MiB input Wasm and 64 MiB linear memory. Native-program and checked 512 MiB-layout bounds remain enforced.

Fluentbase source for OpenVM is PR #584 at `5f1012a`; the fixture/shared production-STF source is `634ae02`. The earlier SP1 guest and CPU CLI are reused with SHA-256-pinned binaries; that guest uses SDK 6.3.1, internal crates 6.8.0, circuit v6.1.0 and RV64. Its public prefix is 128 bytes; OpenVM exposes SHA-256 of that prefix, and the standalone rWasm output ABI further commits the digest through Keccak.

Both Rust root compilation paths use constrained Keccak. The Wasm route invokes the existing `_keccak256_permute` import; native executable construction explicitly enables the matching circuit. A real-proof test rejects verification against the software executable. Connecting this route reduced the mixed block from 5.22 billion instructions/584 segments to 2.37 billion/270. Empty-block proving fell from 116.31 s in the software control to 45.51 s. Software crypto already compiled into the historical EVM runtime and OpenVM-root k256 are preserved. The older SP1 direct-rWasm-storage timing includes a one-second sampling profiler.

## Scope and reproduction

The fixture suite excludes DA/KZG and Nitro. The full-proof native profile rejects ordinary contract trap/refund outcomes, privileged deployment and engine-metered precompiles; the selected system-runtime reverts are supported. This is not complete production network support. Full genesis data remains embedded in the guests; this run does not benchmark genesis pruning or isolate STF overhead from application work.

The full comparison takes many CPU hours; select `--cases empty` for a smaller proof smoke run.

Builds, workspace Clippy/format/test-group checks, standalone host Clippy, five host unit tests, three mixed-block tests, the native-Keccak canonical/real-proof test, resource boundary tests and real-proof policy binding passed. Full `make test` and remote CI were not run.

```sh
make -C benchmarks/fluent-stf build build-general
python3 benchmarks/fluent-stf/run-matrix.py --threads 8 --backends rv32 rwasm interruptions sp1 --cases empty transfer-10 nested-abc rwasm-storage evm-block --sp1-binary /absolute/path/to/stf-sp1-bench --sp1-elf /absolute/path/to/stf.elf --output artifacts/fluent-stf/matrix
```

[Raw measurements and source/binary fingerprints](2026-12-15-full-fluent-stf-matrix.json). [Runner, fixture generation, portability changes and bounds](../../benchmarks/fluent-stf/README.md). [Earlier full-block measurements](2026-12-14-full-fluent-stf.md). Receipts, transcripts and archived code remain under ignored `artifacts/fluent-stf/2026-12-14-matrix-*/` directories.
