# Native SHA-256 commitments — 2026-12-10

The unified block kernel replaces software SHA rounds with OpenVM native SHA-256 and stops computing unused standalone transaction commitments. The one-transaction execution falls from **396,447 to 118,019 instructions (70.2% fewer)**. Eight-transaction proving improves from **29.48 s to 16.79 s (1.76×)** in fresh matched samples.

The original software compression function accounts for **65.13%** of execution instructions. The optimized kernel has **zero software SHA compression instructions** and executes **36 constrained native compression calls**. Native SHA is not free: each call creates SHA AIR work that is not represented by its single VM instruction count.

## Matched proof measurements

Apple M5 Max, 18 cores, 48 GiB, native arm64 CPU binaries, eight Rayon workers, pinned OpenVM v2.1.0. All profiles use the same current host binary and fixture; the original approved kernel is frozen from `38f2d2e`. The original and both native candidates have three proof samples each; the software-only ablation has one. Native-only samples 1 and 2 were collected in a supplemental run with the same binary and kernels after the interleaved primary run. These are real OpenVM STARKs with final SDK aggregation and the production 100-bit App parameter profile.

| Kernel | Transactions | Samples | Full prove API, median | Min–max | SDK proving, median | Executed instructions | Segments |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original software SHA | 1 | 3 | 12.620 s | 12.545–12.798 s | 12.593 s | 396,447 | 1 |
| Remove unused transaction commitments | 1 | 1 | 11.821 s | 11.821–11.821 s | 11.793 s | 259,405 | 1 |
| Also native SHA (default) | 1 | 3 | 12.332 s | 12.309–12.503 s | 12.302 s | 118,019 | 1 |
| Optional streaming experiment | 1 | 3 | 12.706 s | 12.537–13.136 s | 12.678 s | 124,255 | 1 |
| Original software SHA | 8 | 3 | 29.478 s | 27.171–29.543 s | 29.331 s | 2,940,357 | 2 |
| Remove unused transaction commitments | 8 | 1 | 20.411 s | 20.411–20.411 s | 20.281 s | 1,803,411 | 1 |
| Also native SHA (default) | 8 | 3 | 16.790 s | 16.737–16.912 s | 16.654 s | 889,652 | 1 |
| Optional streaming experiment | 8 | 3 | 17.428 s | 17.127–18.500 s | 17.288 s | 912,619 | 1 |

Full prove API time includes native witness discovery, linking, SDK proving and in-process verification. Constructor/key generation, instruction profiling and independent cold verification are separate. All **20 measured receipts** were verified in fresh processes; the harness checked equality of every witness field, block statement and final snapshot across all profiles. Fuel, native app execution and journal checks remain enabled.

The single-transaction result remains around 12.3 seconds despite the much smaller execution. Proof time does not scale directly with guest instruction count: native SHA has its own AIR, and program/initial-memory tables, power-of-two trace padding and recursive proof work remain. This benchmark measures totals; it does not attribute a percentage of wall time to each circuit. It does not remeasure SP1 or establish a 20× application speedup.

## Encoding and correctness

The streaming candidate increased execution instructions by 5.3% for one transaction and 2.6% for eight, and had higher median proving time. The shipped default therefore keeps the existing allocated serializer; streaming remains an optional allocation-saving experiment, disabled by default.

All profiles preserve `SHA-256(domain || postcard(value))`, including the state roots, ordered trace and final public statement. The block audit still executes the same policy, schedule, fuel, storage, rollback and outcome checks. It skips only the unused intermediate standalone transaction statement hashes; the standalone transaction API still constructs them.

The real-proof conformance kernel checks NIST empty/abc digests and 423 independent RustCrypto vectors across SHA padding, domain, multi-block, postcard-varint and 512-byte buffer boundaries. Host tests additionally compare mixed signed/unsigned integers, optional fields, Unicode and byte vectors. A native SHA kernel is rejected by the software-only transpiler. Changed proofs are rejected.

The full `make test` run passed **129 tests**, with four extended tests intentionally ignored and no failures. After choosing native-only as the default, the focused unified suite passed all six tests again, including both native-only and streaming conformance proofs. `make check`, Rust API documentation, both host hash feature combinations and the approved guest builds passed. The strengthened capacity test still cuts inside B while A is suspended; its optimized proof uses nine segments, down from eleven in the previous kernel.

## Artifacts and reproduction

Measured implementation commit: `d1005093359bde6bacd78d530f90c686a49fe2b6`; tree `e510767e47d7391ac09686c151e3268d7f7af48b`. The native-only candidate was selected as the default in `ac6638b85e31cfa55885e24416e204688ab2a824`; the rebuilt default ELF is byte-for-byte identical to the measured native candidate (`3f1ad4245e4a79b50fcc8b61d88829ce4fccc1d2ee954c91c78cfa6399a0add7`). The software baseline ELF SHA-256 is `8e4a6af338742437662a6376c74a4bc67a208d655ae903703b639efc87856c94`. Exact kernel/host hashes, per-sample metrics and environment are in the [JSON report](2026-12-10-native-hashing.json). Full receipts, PC histograms, copied kernels, source archive, validation logs and checksums are preserved locally under ignored `artifacts/hashing/20261210-native-sha/`.

```sh
RUSTC_WRAPPER= make bench-hashing BENCH_ARGS='--baseline-elf /absolute/path/to/original/unified.elf'
```

See the [harness instructions](../../benchmarks/hashing/README.md) and [unified block guide](../guides/unified-blocks.md). Upgrading changes the approved kernel and SHA circuit profile; archived receipts require the old approved kernel and explicit software profile. Both archived one- and eight-transaction receipts verified successfully with that profile.
