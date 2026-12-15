# Fluent STF bridge optimization: interruptions vs RV32 OpenVM

Naming note: the historical internal fixture ID `fluent-block` in this report and its raw evidence refers to **EVM Block**, now stored as `evm-block`. The new **Fluent Block** fixture contains eight direct rWasm contract calls and has separate measurements.

Fresh CPU proofs of the same five full core-STF fixtures as the four-backend matrix. Eight Rayon threads, one prover at a time, one sample per cell, identical serialized blocks and 128-byte public prefixes. All ten compressed proofs were independently verified in fresh processes. Proving excludes discovery, executable preparation, key generation and verification.

## Proving results

| Fixture | Previous interruptions | Optimized interruptions | Fresh RV32 General | RV32 / optimized |
|---|---:|---:|---:|---:|
| empty | 20.71 s | 20.06 s | 21.21 s | 1.06× |
| transfer-10 | 794.64 s | 802.18 s | 860.60 s | 1.07× |
| nested-abc | 993.28 s | 687.93 s | 946.98 s | 1.38× |
| rwasm-storage | 91.27 s | 94.66 s | 99.54 s | 1.05× |
| EVM Block | 1,940.63 s | 1,209.03 s | 1,558.35 s | 1.29× |

A ratio above 1 means interruptions finish sooner. Small differences are single-sample observations, not statistically established speedups. Previous interruption timings are retained from the linked baseline; both optimized interruptions and RV32 General were measured again.

## Mixed EVM Block

Eight signed transactions: four transfers, A → B → C delegate calls with C rollback, EVM storage commit and revert, and a direct rWasm storage interruption. The block consumes 194,158 gas and exercises 13 interruptions and 13 resumptions. Transaction recovery, REVM, receipts, gas accounting and trie updates execute in the proved root. EVM bytecode remains interpreted by the historical Wasm EVM runtime in both profiles.

| Metric | Previous interruptions | Optimized interruptions | Fresh RV32 General |
|---|---:|---:|---:|
| Executed instructions | 247,782,903 | 164,500,722 | 208,523,764 |
| Segments | 41 | 25 | 33 |
| Static program instructions | 1,887,678 | 1,890,332 | 994,450 |

## Changes and execution profile

- Authenticate each module once per code hash during the root execution, retaining residency across transaction resets. First-use preimages are still checked.
- Check fixed typed request fields and every payload byte directly, removing per-call Postcard allocation and SHA-256. Postcard remains only in the host discovery file.
- Return committed reply slices; copy suspended-memory reads directly into the caller buffer.
- Use aligned word copies/comparisons with exact byte tails and an unaligned fallback.
- Use bounds-checked dispatch tables. Preserve the RV32 calling-convention registers for root calls and the complete application context at interruptions.

| Execution region | Instructions | Share |
|---|---:|---:|
| application-0 | 997,009 | 0.6061% |
| application-1 | 1,297 | 0.0008% |
| bridge | 58,390 | 0.0355% |
| root | 163,444,026 | 99.3576% |

These are per-PC execution frequencies summed across all segments, not percentages of proving time. Root ELF function counts are retained in the JSON. Software k256 and module serialization remain substantial root costs. The application compiler is unchanged; native program ROM remains larger than RV32 General.

## Scope and validation

The interruption path uses the benchmark-local RuntimeExecutor adapter from the pinned interruption-session branch. Its root is RV32 and application frames are lowered native rWasm. This is not a production Fluent STF backend migration. Both rows use the pinned OpenVM SDK, native Keccak, sparse initial memory, height-22 application parameters and compressed recursion. Existing unsupported production cases and the core-STF boundary are unchanged.

Build, clippy, formatting, test-group checks, six host unit tests, three mixed-fixture tests, ten fast differential tests and the real-receipt adversarial test passed. The receipt test rejects changed code hash/address/input/fuel/state/depth, resume fields, memory bounds/data, replay and trailing proof bytes. Full `make test` and remote CI were not run.

[Raw measurements and source/binary fingerprints](2026-12-15-fluent-stf-bridge-optimized.json) · [Previous four-backend matrix](2026-12-15-full-fluent-stf-matrix.md) · [Reproduction commands](../../benchmarks/fluent-stf/README.md#optimized-interruption-bridge)
