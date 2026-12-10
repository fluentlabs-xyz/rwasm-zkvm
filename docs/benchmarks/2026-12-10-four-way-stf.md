# Native switches and three interpreter targets — 2026-12-10

For the same one-transaction A → B → C workload, native rWasm context switching takes **13.16 s**. It is **2.43× faster** than rWasm-over-rWasm, **2.20× faster** than SP1 RV32 interpretation, and **1.09× faster** than OpenVM RV32 interpretation.

| Architecture | Full prove + verify, median | Min–max | Executed VM instructions | OpenVM physical segments |
|---|---:|---:|---:|---:|
| rWasm with native interruptions/context switches | **13.162 s** | 12.314–13.337 s | 118,019 | 1 |
| rWasm interpreter compiled to rWasm | **32.031 s** | 31.639–34.349 s | 3,750,524 | 2 |
| SP1 RV32 with the rWasm interpreter | **29.015 s** | 28.786–29.289 s | 458,401 | Not recorded |
| OpenVM RV32 with the rWasm interpreter | **14.392 s** | 14.088–14.534 s | 462,395 | 1 |

Three fresh sequential CPU samples per path, eight Rayon workers, Apple M5 Max (18 physical cores, 48 GiB), native arm64 host binaries. Compilation, constructor/key generation and standalone execution diagnostics are excluded. Every row measures a real compressed recursive proof pipeline, including verification; the native API also includes witness discovery/linking. OpenVM uses the pinned v2.1.0 revision and 100-bit App parameters; SP1 uses v5.2.4 CPU compression. Their proof protocols and security defaults differ. Instruction counts refer to their respective VMs, so they are not equal-cost cycles; native SHA compressions count as one instruction each.

## Identical application work

A writes 1, B reads 1 and writes 2, C reads 2 and writes 3 before reverting, B reads 2 and writes 4, and A returns 4. There are three app frames and ten logical interruptions (eight storage calls and two app calls). The native trace matches the canonical interpreter's complete frame/call requests, outcomes, fuel, caller/context, initial/final roots and final snapshot. All three interpreter guests call the same `stf-emulation::execute`, embed identical canonical modules using the same checksum-checked loader, and authenticate the same complete `Output::digest()`. No interpreter guest receives a completed call trace, child outcome or final state.

The rWasm-over-rWasm guest compiles that Rust interpreter to Wasm, then uses the normal Wasm → rWasm compiler and native OpenVM lowerer. Its outer fuel metering is disabled because it is approved system code, just as the RV32 wrappers have no system fuel counter. Inner consensus app fuel stays enabled and authenticated. Stack caching, initialization and memory optimizations use their production defaults; register IR stays disabled. Its 82,566 canonical opcodes require a 131,072-opcode admission cap instead of the default 65,536; the native instruction cap and App trace-height profile stay at 2^20.

All three interpreter guests use software SHA-256. Native context switching uses the current production SHA extension. The native block statement also commits block identity and ordering. The standalone rWasm interpreter publishes its common STF digest through the normal 64-byte SDK ABI (status, fuel, exit, output length and Keccak of output); the two RV32 wrappers reveal the 32-byte STF digest directly. These are matched application semantics, not identical statement encodings or circuits. The [earlier RV32 backend control](2026-12-10-rv32-interpreters.md) includes an additional software-SHA native control; the current runner can include it with `--software-control`.

## What the measurements show

On this fixture, compiling the interpreter through rWasm is **2.23× slower** than compiling it to OpenVM RV32. The outer interpreter lowers to 484,471 static OpenVM instructions, compared with 51,764 for the RV32 interpreter and 27,444 for native linked app frames plus STF. It executes 3,750,524 instructions and needs two capacity segments. The native path executes 118,019 instructions in one segment. These measurements expose substantial overhead in the current general rWasm lowering of an interpreter.

The full proving-time gap is much smaller than the instruction gap. OpenVM's recursive compression and system/memory circuit work still matter on a tiny transaction. Keeping the RV32 interpreter workload fixed, OpenVM is **2.02× faster** than SP1 here. These results do not establish a 20× end-to-end native advantage or production block throughput; larger transactions and blocks need separate measurements.

## Verification and reproduction

All **12 measured receipts** verified in fresh processes. All **12 interpreter rejection checks** passed: coherently changed transaction IDs/callers, appended bytes and altered proof bytes on each of the three interpreter paths. The native/interpreter differential test also passed storage rollback, static context, root rollback and fuel checks. `make check` covers all-target builds, Clippy, formatting, documentation links and test groups; API documentation is built with `make docs`. The full unchanged production proof suite was not rerun for this addition.

```sh
RUSTC_WRAPPER= make bench-interpreters SP1_STF_TARGET_DIR=/path/to/sp1/cache
# Optional native software-SHA control:
RUSTC_WRAPPER= make bench-interpreters SP1_STF_TARGET_DIR=/path/to/sp1/cache BENCH_ARGS=--software-control
```

See the [rWasm guest and verifier instructions](../../benchmarks/stf-emulation/wasm/README.md), [OpenVM RV32 instructions](../../benchmarks/stf-emulation/openvm/README.md) and [JSON report](2026-12-10-four-way-stf.json). Measured source: `437356c98e6941e0dd70f6a7932ea5b8c49d5a05` with a clean working tree. Raw reports, all proof receipts, canonical fixtures, approved Wasm/ELFs, independent verifier and rejection logs, source archive, binary hashes and checksums are preserved under ignored `artifacts/stf-emulation/four-way-20261210/`.
