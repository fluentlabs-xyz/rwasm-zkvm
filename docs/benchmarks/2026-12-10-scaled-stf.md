# Larger A → B → C workloads — 2026-12-10

Native rWasm context switching is **6.97× faster than SP1 RV32 emulation** in the compute case and **6.75× faster** in the storage case. Against OpenVM RV32 emulation the factors are **1.91×** and **1.93×**. These measurements cover full compressed recursive proof pipelines and verification.

| Case | Native rWasm switches | rWasm-over-rWasm | SP1 RV32 interpreter | OpenVM RV32 interpreter | powdr-wasm + wasmi |
|---|---:|---:|---:|---:|---:|
| Small | **13.00 s** | 34.09 s | 27.85 s | 13.54 s | 19.86 s |
| Compute | **14.63 s** | 341.19 s | 101.91 s | 27.97 s | 29.96 s |
| Storage | **23.04 s** | 307.89 s | 155.50 s | 44.41 s | 49.01 s |

Three fresh sequential samples per cell, **45 measured proofs**, eight CPU workers, Apple M5 Max (18 physical cores, 48 GiB), native arm64 binaries. Compilation, constructor/key generation, standalone execution diagnostics and the additional fresh-process verification are excluded from the table. Native timings include witness discovery/linking. [Raw samples, fuel tables and provenance](2026-12-10-scaled-stf.json).

## Workload and correctness

All three cases run **one transaction and three app frames** using the same fixed original Wasm modules, canonical rWasm modules and interpreter guest executables. Only original request bytes and the initial storage snapshot vary. The small control uses this generic catalog too; it differs from the earlier tiny hardcoded fixture, so scaling comparisons should use the control in this report.

| Case | Mix rounds per frame | Total mix rounds | Storage slots | Reads / writes | Logical `_exec` interruptions |
|---|---:|---:|---:|---:|---:|
| Small | 0 | 0 | 1 | 4 / 4 | 10 |
| Compute | 1,024 | 3,072 | 1 | 4 / 4 | 10 |
| Storage | 128 | 384 | 32 | 128 / 128 | 258 |

Each round performs wrapping 32-bit multiply/add, rotate and XOR with a dependent accumulator. A derives a seed and writes every slot; B checks all A values, derives a dependent seed and replaces them; C checks B values, derives another seed, writes every slot, returns its seed and reverts. B checks that **every C write was rolled back**, combines the seeds and updates every slot. A checks all final values and returns A/B/C seeds, the final seed, slot count and round count. The proving guests receive original inputs and initial state only. Expected results stay host-side.

Independent Rust arithmetic and complete final storage are checked against native, canonical interpreter and Wasmi execution. Native/canonical comparisons retain every fuel field. Wasmi compares the complete application projection with only fuel fields normalized; each proof commits its own full, unmodified fuel accounting. All cases use a **20-million top-level fuel budget**, identical policy limits and storage prices of 100 per read and 1,000 per write.

| Case | Canonical rWasm total fuel | Wasmi total fuel |
|---|---:|---:|
| Small | 17,543 | 4,644 |
| Compute | 75,911 | 29,220 |
| Storage | 256,967 | 147,309 |

The host differential test also runs a **4,096-round-per-frame** stress case. Its execution-only rWasm-over-rWasm preflight produced 233,766,243 VM instructions and 107 physical segments; it was not included in the repeated proof table. The repeated compute case uses 1,024 rounds per frame to keep the five-backend sweep practical. The 32-slot fixture cap keeps the powdr wrapper's original-input buffer within 4 KiB; production STF limits are unchanged.

## Trace growth and boundaries

Cells show executed VM instructions / physical segments. These are different instruction sets, with different circuit costs; native SHA compressions count as single instructions. SP1 physical segment counts are not recorded.

| Case | Native rWasm | rWasm-over-rWasm | SP1 RV32 | OpenVM RV32 | powdr-wasm + wasmi |
|---|---:|---:|---:|---:|---:|
| Small | 130,450 / 1 | 4,348,263 / 3 | 517,642 / not recorded | 524,745 / 1 | 1,587,656 / 1 |
| Compute | 379,337 / 1 | 61,703,523 / 29 | 3,525,180 / not recorded | 3,602,939 / 2 | 2,186,792 / 1 |
| Storage | 2,766,419 / 1 | 54,915,721 / 28 | 6,010,762 / not recorded | 6,197,185 / 3 | 6,836,282 / 3 |

Native proving still has fixed compression costs, but larger compute workloads expose the cost of interpreting each app opcode. The storage case also adds scheduler, journal and state commitment work. It measures the implemented end-to-end architectures; it does not isolate context switching from SHA acceleration, compiler lowering or backend proof costs.

Native uses the current SHA extension. All interpreter guests use software SHA. The SP1 and OpenVM RV32 rows run the same canonical rWasm interpreter. The powdr row runs **wasmi 0.47.2 interpreting the original Wasm apps**, including Wasm validation and translation inside the proving guest, with Wasmi fuel. It does not run a canonical rWasm interpreter.

OpenVM paths use pinned v2.1.0; SP1 uses v5.2.4 CPU compression. powdr-wasm is pinned to `7c246ef25945140b629f5f03da6d4ba97977f53c` and its OpenVM `v2.0.0-beta.2-powdr.1` fork. App parameters use the upstream 100-bit constructor at height 2^20; backend protocols, memory layouts and recursive verifier circuits differ. GPU and autoprecompiles are disabled. Inner app fuel is enforced; outer interpreter fuel is disabled. Statement encodings differ between native blocks and interpreter digests. These synthetic one-transaction workloads do not establish production throughput or a universal speedup.

## Capacity fix and provenance

The first powdr storage attempt executed correctly but could not be proved: its largest trace needed height 22, exceeding the selected height-20 App PCS layout. The adapter now caps physical segment traces at **2^20**, matching the existing App parameters. Storage splits into **three physical segments** and proves successfully. No instruction circuit, compiler, App parameters or claimed security profile changed. The failed attempt is preserved separately and excluded from reported timings.

Compute and the first four completed storage samples were measured at clean source `0c86911836df4018f57a3fb2f23509c432469831`. Remaining storage samples and the small control use the capacity/resume fix at `4abe8fc`. Guest binaries, app catalog and inputs were unchanged. Existing compute receipts also verify with the corrected adapter. The archive retains separate source snapshots, binary hashes and generation tags for the resumed samples; completed verified samples were kept.

## Verification and reproduction

All **45 measured receipts** verified independently in fresh processes. All **63 rejection checks** passed: changed transaction, caller and output expectations, changed proof bytes and trailing bytes on all four interpreter paths in each case (60), plus changed native workload input (3). The two targeted differential tests pass, including the larger arithmetic/storage cases, nested rollback, static/root rollback, Wasmi out-of-fuel and altered-code rejection. `make check` and `make docs` pass, as does Clippy for the external powdr adapter. The full unchanged production proof suite was not rerun.

```sh
RUSTC_WRAPPER= make bench-scaled \
  SP1_STF_TARGET_DIR=/path/to/sp1/cache POWDR_CHECKOUT=/path/to/powdr-wasm \
  BENCH_ARGS='--samples 3 --threads 8 --output artifacts/stf-emulation/scaled-local'
```

The harness builds all guests before measurement, then runs each backend sequentially. For a partially completed run, use `python3 benchmarks/stf-emulation/scaled.py run --resume` with the same input/build/output paths. See [case definitions and commands](../../benchmarks/stf-emulation/SCALED.md) and [powdr/Wasmi details](../../benchmarks/stf-emulation/powdr/README.md).

All receipts, source archives, Wasm/ELFs, fixtures, original and resumed environments, failed capacity diagnostics, verifier/rejection logs and checksums are preserved locally under ignored `artifacts/stf-emulation/scaled-20261210/`.

## Sample ranges

| Case | Architecture | Median seconds | Min–max seconds |
|---|---|---:|---:|
| Small | Native rWasm context switching | 13.004 | 12.675–13.039 |
| Small | rWasm-over-rWasm interpreter | 34.094 | 33.746–34.514 |
| Small | SP1 RV32 + rWasm interpreter | 27.851 | 27.652–27.962 |
| Small | OpenVM RV32 + rWasm interpreter | 13.536 | 13.529–13.753 |
| Small | powdr-wasm + wasmi (original Wasm) | 19.859 | 19.362–20.532 |
| Compute | Native rWasm context switching | 14.625 | 14.138–14.684 |
| Compute | rWasm-over-rWasm interpreter | 341.186 | 337.137–360.635 |
| Compute | SP1 RV32 + rWasm interpreter | 101.907 | 100.080–104.093 |
| Compute | OpenVM RV32 + rWasm interpreter | 27.973 | 27.320–30.515 |
| Compute | powdr-wasm + wasmi (original Wasm) | 29.964 | 29.621–31.149 |
| Storage | Native rWasm context switching | 23.044 | 23.023–23.218 |
| Storage | rWasm-over-rWasm interpreter | 307.892 | 297.703–322.992 |
| Storage | SP1 RV32 + rWasm interpreter | 155.496 | 154.898–158.712 |
| Storage | OpenVM RV32 + rWasm interpreter | 44.408 | 43.409–45.937 |
| Storage | powdr-wasm + wasmi (original Wasm) | 49.008 | 48.238–49.577 |
