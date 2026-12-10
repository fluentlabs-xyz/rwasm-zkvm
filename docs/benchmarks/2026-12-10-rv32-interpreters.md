# The same RV32 interpreter on OpenVM and SP1 — 2026-12-10

The same A → B → C interpreter proves in **13.93 s on OpenVM** versus **28.90 s on SP1**: **2.08× faster** at the backend level on this fixture. The current native OpenVM path takes **13.20 s**, so most of its full-pipeline advantage over SP1 here comes from the backend, rather than bypassing interpretation.

| Path | SHA | Samples | Full prove + verify, median | Min–max | SDK proving, median | Executed guest instructions |
|---|---|---:|---:|---:|---:|---:|
| Native rWasm → OpenVM (current SHA default) | Native extension | 3 | **13.195 s** | 12.969–13.868 s | 13.156 s | 118,019 |
| Native rWasm → OpenVM (software SHA control) | Software | 3 | **11.833 s** | 11.743–11.873 s | 11.804 s | 259,405 |
| Canonical rWasm interpreter → OpenVM RV32 | Software | 3 | **13.925 s** | 13.919–13.952 s | 13.914 s | 462,395 |
| Same canonical interpreter → SP1 RV32 | Software | 3 | **28.898 s** | 28.701–29.260 s | 28.846 s | 458,401 |

All paths generate real compressed recursive proofs. Apple M5 Max, 18 physical cores, 48 GiB, native arm64 CPU binaries, eight Rayon workers. Three fresh samples per path, interleaved in fixed profile order; all compilation finishes first. Constructor/key generation and standalone instruction diagnostics are excluded. Proving includes the complete SDK compression pipeline and verification; the native API additionally includes witness discovery/linking.

## What this isolates

Both interpreter guests call the exact same `stf-emulation::execute` library, share the same canonical-module embedding/checksum build script and module bytes, and take the same logical transaction Input. The guest receives no completed trace, child outcomes or final state. It executes A → B → C with real shared storage and nested rollback, then commits the same `Output::digest()` to public values. Both use software SHA-256. Only the guest entry/I/O wrapper, target toolchain and proving backend differ.

A writes 1, B sees 1 and writes 2, C sees 2 and writes 3 before reverting, B sees 2 and writes 4, and A returns 4. The native runs match every normalized frame/call request, outcome, fuel value and context and the entire final snapshot. Both interpreter proofs authenticate that same complete projection through their identical public digest. All **12 measured receipts** verified in fresh processes. Eight additional checks rejected coherently changed transaction IDs/callers, appended bytes and modified proof bytes on both interpreter backends.

The software-SHA native control selects the same OpenVM RV32I/M/IO circuit profile and 100-bit App parameter set as the OpenVM interpreter. It avoids attributing the default kernel's SHA precompile to native lowering. Native block statements additionally commit block identity and ordering; the interpreter statement is the existing single-transaction projection. Backend protocols/security defaults and toolchains are not identical.

## Interpretation

Keeping OpenVM fixed, native lowering is **1.06× faster** with the current SHA default, or **1.18×** in the software-SHA control. This does **not** demonstrate a 20× end-to-end proving advantage for native execution. Recursive proof packaging and memory/system circuit work dominate this small workload; guest instruction counts alone are not proving-time estimates.

The SHA-enabled native default is slower than the software-SHA native control for this one-transaction fixture. That is consistent with the extra recursive-verifier cost measured in the separate SDK phase diagnostic. The default remains beneficial on the previously measured larger blocks; this comparison does not change the production kernel or protocol.

## Build, verification and evidence

The new OpenVM no-std guest builds `core`/`alloc` using the pinned SDK toolchain/target/linker/atomic-lowering flags. A narrowly scoped Rust compiler wrapper removes the duplicate `alloc` extern alias introduced by hashbrown/alloc plus nightly build-std. It keeps the real allocator binding; no interpreter or dependency source is patched. The SP1 guest was rebuilt from current shared source as well. Both lockfiles and exact ELF hashes are preserved.

Measured source: `73ecadc355dd335bc9873669c174bf73be1feb9d`. See the [JSON report](2026-12-10-rv32-interpreters.json) and [benchmark instructions](../../benchmarks/stf-emulation/openvm/README.md). Complete reports, source snapshot, ELFs, all receipts, independent verifier/rejection logs and checksums are preserved locally under ignored `artifacts/stf-emulation/interpreters-20261210/`.

```sh
RUSTC_WRAPPER= make bench-interpreters SP1_STF_TARGET_DIR=/path/to/sp1/cache
```

`make check` passed, including all-target builds, Clippy, formatting and documentation links. The existing canonical-interpreter/native-scheduler differential test passed for rollback and static context. The new guest executed, generated actual proofs and passed independent verification/tamper checks. The full unchanged production proof suite was not rerun for this benchmark-only addition.
