# Native OpenVM versus rWasm in SP1: local CPU results

Measured on 2026-12-04 on an Apple M5 Max, 48 GiB RAM, macOS/arm64. Both runners requested 8 Rayon/Tokio threads. Each size has one discarded warmup and three measured fresh-process runs; the table shows medians. Builds were completed before the serial measurements.

These results compare direct rWasm lowering on OpenVM v2.1.0 with the same canonical rWasm programs executed by an interpreter inside SP1 v6.0.2 (the installed toolchain). They are unaggregated CPU proofs, not settlement proofs or benchmarks of each VM's best native Rust execution. SP1 v6.0.2 is not the latest release.

These ratios do not apply to the dedicated rWasm AIR fork `fluentlabs-xyz/rwasm-sp1-zkvm`. See its separate [native fork assessment](2026-12-04-sp1-native.md) for the pinned revision, successful controls and add-chain proof failures.

| i32 additions | Native proving | SP1 interpreter proving | Proving ratio |
|---:|---:|---:|---:|
| 1 | 0.788 s | 10.740 s | 13.6x |
| 32 | 0.829 s | 11.303 s | 13.6x |
| 256 | 0.809 s | 13.116 s | 16.2x |
| 512 | 0.786 s | 15.210 s | 19.4x |

At 512 additions:

| Metric | Native OpenVM | SP1 interpreter |
|---|---:|---:|
| Preparation + proving + verification | 1.072 s | 15.261 s |
| Verification | 166.4 ms | 50.8 ms |
| Peak process RSS | 1.48 GB | 13.30 GB |
| Serialized receipt | 0.526 MB | 2.802 MB |
| Whole runner wall time | 1.12 s | 27.05 s |

All 32 generated receipts (including warmups) verified and matched canonical result, trap status and fuel. The native long-chain failure found during setup was fixed with bounded physical register reuse and committed constant loads; it is covered by differential and real-proof regression tests. Earlier aborted/pre-fix runs are excluded.

Native proving stayed approximately flat over this range because fixed lookup/range tables dominate these small traces. This does not establish steady-state throughput or a cost per EVM gas. SP1 verification is faster in this configuration. Native verification includes reconstruction of the invocation's lowered executable commitment.

Whole-process wall/RSS include client/key setup and extra execution-only checks. The proving timer excludes those phases. Default upstream parameters, cryptographic assumptions, proof formats and serialization differ; this is an integration comparison, not a claim of equal security or a general zkVM ranking. The SP1 guest uses the official SHA-256 precompile patch and authenticates an allowlist of validated canonical code identities before execution.

The workloads are straight-line arithmetic with two public i32 inputs. The native subset is much narrower than the canonical interpreter. Dynamic memory, cryptography, nested calls, state witnesses and Fluent block proofs remain unmeasured. Interpreter-on-OpenVM, powdr-wasm and current production GPU configurations are the next useful baselines.

[Raw samples and fingerprints](2026-12-04-openvm-sp1-cpu.json) contain min/median/max and all warmups. [Methodology and reproduction](../../benchmarks/README.md) describe the exact statements, timing boundaries and commands. Run `make bench` after installing the pinned SP1 tooling; full artifacts are saved under `artifacts/comparison/`.
