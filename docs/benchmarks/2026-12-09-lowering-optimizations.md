# Lowering optimizations and optional fuel

The optimized unmetered Qf7 chess proof took **4.215 seconds**, versus **9.828 seconds** with the previous lowering (**2.33× faster**). Padded trace cells fell from **92.4 million to 12.6 million**. The default metered path remained close to baseline. Fuel removal alone did not improve this workload.

Measured 2026-12-09 on Apple M5 Max / 48 GiB / macOS aarch64. All paths used OpenVM v2.1.0 RV32IM CPU circuits and `app_params_with_100_bits_security(20)`, with eight requested workers. One warmup and three measured fresh-process samples were taken per case/profile. All **40 actual unaggregated proofs** were serialized and independently verified in fresh processes. There were no simultaneous builds or other proof jobs during measured proving runs.

## Controlled Qf7 ablations

Each row adds the next optimization to the unmetered path, except the separate default-metered and native baselines. The previous-lowering row disables the new optimizations in the same current binary. It reproduces the earlier 213,722-instruction lowering and 92,438,863-cell trace. All use the same guest Wasm, frame and shared chess library.

| Profile | Prove median | Min–max | Trace cells | Static OpenVM instructions |
|---|---:|---:|---:|---:|
| Previous lowering, fuel on | 9.828 s | 9.670–10.737 s | 92,438,863 | 213,722 |
| Fuel off only | 10.428 s | 10.247–10.488 s | 112,023,828 | 195,706 |
| + Register/local cache and pointer folding | 10.479 s | 10.158–10.516 s | 110,221,588 | 159,187 |
| + Constant initialization | 4.630 s | 4.608–4.637 s | 14,430,484 | 158,817 |
| + Memory/image and empty-output specialization | 4.215 s | 4.187–4.319 s | 12,629,268 | 155,007 |
| All eligible optimizations, fuel on | 9.616 s | 9.527–9.854 s | 90,178,895 | 172,920 |
| Native Rust/OpenVM RV32 | 1.101 s | 1.064–1.236 s | 5,565,900 | 13,633 |

Disabling fuel changes generated code/layout and does not guarantee a smaller padded trace. Here fuel-off-only produced 112.0 million cells, versus 92.4 million in the baseline. Register promotion reduces generated instructions, but the large initialization copy continues to dominate until it is folded. Three samples provide a preliminary median/range, not a reliable tail-latency estimate.

The main initialization win is avoiding an approximately 750 KB static-data copy during proved execution. Unmetered eligible programs start from verifier-derived constant memory/global/table/drop state. Metered programs retain initialization execution so low-fuel failures and partial side effects remain correct. The final layer reuses safe memory facts, prunes unused private initialization blobs and PC-map entries, and skips runtime hashing on a constrained empty-output branch. Nonempty output retains its runtime Keccak path.

## Final profiles on both inputs

| Input | Profile | Prove | Verify | Prepare + prove + verify | Process wall | Peak RSS | Receipt |
|---|---|---:|---:|---:|---:|---:|---:|
| Qf7 | + Memory/image and empty-output specialization | 4.215 s | 2.371 s | 6.773 s | 6.881 s | 6.34 GB | 0.655 MB |
| Qf7 | All eligible optimizations, fuel on | 9.616 s | 2.395 s | 12.216 s | 12.341 s | 10.77 GB | 1.773 MB |
| Qf7 | Native Rust/OpenVM RV32 | 1.101 s | 0.249 s | 1.478 s | 1.607 s | 2.30 GB | 0.565 MB |
| Qh4 | + Memory/image and empty-output specialization | 4.090 s | 2.359 s | 6.639 s | 6.750 s | 6.35 GB | 0.655 MB |
| Qh4 | All eligible optimizations, fuel on | 9.733 s | 2.378 s | 12.307 s | 12.437 s | 10.79 GB | 1.773 MB |
| Qh4 | Native Rust/OpenVM RV32 | 1.053 s | 0.247 s | 1.424 s | 1.552 s | 2.28 GB | 0.549 MB |

Every column is its own median; a sum of medians need not equal the median per-sample sum. RSS uses per-child `wait4` maxima, in decimal GB. Proving includes trace generation and cryptographic proving, excluding build, compilation, key setup, executable preparation, serialization and verification. Process wall time also includes canonical/reference execution and complete memory comparisons for rWasm, setup and in-process verification. Native instruction diagnostics and fresh-process verifier wall/RSS are separate in the raw record.

The unmetered path is still slower than native RV32 on these inputs. Its roughly 155,000 static OpenVM instructions remain far larger than the native guest's roughly 13,600; static size is not dynamic execution count. This run does not isolate the remaining costs of lowering, SDK/runtime code, program commitments or verification reconstruction. It does not establish a fundamental Wasm/native performance limit.

## Statement and policy

The same ABI decoding, FEN/SAN parsing, move application and checkmate validation execute in every profile. Exact FENs, input digests, compiler options and binary/source hashes are in the raw record. Native OpenVM uses the same existing committed-memory frame adapter. rWasm paths retain the SDK wrapper and all require successful empty application output.

Fuel is **on by default**. `--no-fuel` removes fuel instrumentation and uses zero consumed/remaining fields as an explicit unmetered convention; it makes no fuel claim. Fuel-query/manual-charge imports are rejected in this profile. The separate proved canonical instruction budget and code/memory limits remain active. The verifier selects the compiler policy; changed fuel modes cannot reuse a proof.

Trusted constant initialization is evaluated from the expected module alone, not from invocation inputs or a prover-provided image. Unsupported/trapping initializers stay on the original proved path. Generic memory semantics, out-of-bounds traps, overlap ordering and nonempty output authentication are retained. See [optimization design](../architecture/optimizations.md).

These are application-level profile comparisons. The metered and unmetered statements intentionally differ in their fuel claims. Native Rust omits the rWasm runtime/SDK machinery. No GPU, aggregation, settlement wrapper or mock parameters are involved. The historical SP1 measurements also include different I/O and unpatched software SHA-256 and must not be treated as a normalized prover-only comparison.

## Checks and reproduction

All 40 benchmark receipts verified in separate processes. Every rWasm sample matched the canonical interpreter's complete outcome and guest memory. All **27 adversarial checks** passed: changed unused input, changed valid code and trailing receipt bytes on every profile, plus changed fuel mode on all six rWasm profiles.

Additional repository tests cover register eviction/aliasing, branch joins and address facts, trapping/passive initialization, the initialization service-budget boundary, empty/nonempty journals and output-claim tampering, rejection of fuel-dependent imports, and CLI verification requiring the same fuel flag. The full suite includes existing opcode, storage, crypto and Wasm conformance checks.

```sh
make bench-opt BENCH_THREADS=8 BENCH_ARGS="--warmups 1 --repetitions 3"
```

[Raw samples and summary](2026-12-09-lowering-optimizations.json). Full receipts, inputs, selected compiler-option files, logs and frozen measured binaries are retained under `artifacts/optimization-comparison/`. The source fingerprint was checked after the complete run. Earlier exploratory runs were excluded.
