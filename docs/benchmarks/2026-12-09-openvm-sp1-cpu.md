# Native lowering versus an SP1 interpreter: CPU comparison

Measured 2026-12-09 on an Apple M5 Max, 48 GiB physical RAM, macOS/arm64.
Both backends requested eight Rayon/Tokio workers. Builds completed before the
serial measurements; no correctness proof suite ran during measurement.

OpenVM v2.1.0 App proves native rWasm lowering. SP1 v6.0.2 Core proves a canonical
rWasm interpreter in its guest, using the official SHA-256 precompile patch.
Both are unaggregated CPU proofs with their pinned default upstream parameters.
Versions, proof formats and security assumptions differ.

## Results

Each entry is the median of three fresh-process runs after one discarded warmup
per backend and workload. All 16 generated proofs verified and matched canonical
result, trap status, consumed fuel and remaining fuel.

| Workload | Native OpenVM proving | SP1 interpreter proving | Proving ratio |
|---|---:|---:|---:|
| 1 i32 addition | 0.855 s | 10.695 s | 12.5× |
| 512 i32 additions | 0.802 s | 14.831 s | 18.5× |

At 512 additions, native verification was **163 ms** versus **53 ms** for SP1;
peak process RSS was **1.48 GB** versus **13.51 GB**, and receipts were **0.527 MB**
versus **2.802 MB**. Proving excludes key generation and preparation.

| Metric, 512 additions | Native OpenVM | SP1 interpreter |
|---|---:|---:|
| Preparation + proving + verification | 1.084 s | 14.882 s |
| Whole process wall time | 1.126 s | 26.390 s |

## Workload and statement

The same generated WAT recurrence adds public input 25 to input 17, one or 512
times, with fuel limit 1,000,000. Both compilers use canonical rWasm revision
`70629413bb4c155945d1010194a24e42c78db7c4`. The benchmark authenticates code identity,
inputs, fuel and output. It does not prove storage or an authenticated chain state.

The native verifier reconstructs the expected program and invocation. The SP1 ELF
embeds a frozen map from canonical-module SHA-256 hashes to identities produced
by the native compiler and default resource policy. It hashes and checks module
bytes before the trusted raw-artifact decoder executes them. The guest requires
entrypoint `main`; the host verifies the matched identity and public invocation.
An unlisted canonical program was also tested and rejected before proving.

The SP1 adapter now shares the canonical runtime pin with its host library and
uses generated identities rather than duplicating an obsolete identity algorithm.
This is a fixed-workload interpreter baseline, distinct from the
[dedicated native rWasm SP1 AIR fork](2026-12-04-sp1-native.md).

## Timing and limits

- Proving includes trace generation and cryptographic proving, excluding compilation,
  client initialization, key generation and separate execution-only checks.
- Native preparation is reported separately. Verification includes reconstruction
  of the expected native statement or checks of the SP1 guest's public values.
- Whole-process wall time and RSS include setup and the extra execution checks.
  RSS is process peak memory, not trace-only memory.
- Tiny straight-line programs benefit from register-alias lowering. Fixed tables
  dominate the native proving cost in this range. These results do not establish
  general throughput or an OpenVM/SP1 ranking.
- No matched general-path, application, GPU, recursive or settlement benchmark was
  run. See [general execution measurements](2026-12-08-general-path-macos-arm64.md)
  for unmatched loop, memory, i64 and call samples.

The [raw summary](2026-12-09-openvm-sp1-cpu.json) includes every warmup and sample,
min/median/max, outcomes, source fingerprint and binary/ELF hashes. Its final
summary was regenerated from the unchanged saved samples after making hardware
metadata lookup optional in restricted environments. `source_sha256` identifies
the measured tree; `aggregation_source_sha256` identifies the updated reporter.

## Reproduce

```sh
make bench-compare BENCH_ARGS="--counts 1 512"
```

The default is one warmup, three repetitions and eight requested workers. Override
`BENCH_THREADS` or pass runner arguments through `BENCH_ARGS`. SP1 tooling is
optional; see [setup and measurement definitions](../../benchmarks/README.md).
Receipts, individual reports, workloads and logs are written under
`artifacts/comparison/`. The captured run used `artifacts/comparison-2026-12-09/`.

The [2026-12-04 comparison](2026-12-04-openvm-sp1-cpu.md) retains the previous
four-size measurements under its recorded compiler and source snapshot.
