# Five STF execution architectures, including wasmi on powdr — 2026-12-10

**powdr-wasm proving wasmi interpreting the original Wasm apps takes 22.26 s** for the same A → B → C transaction. Native rWasm context switching takes 13.15 s. These are full compressed recursive proof pipelines, including verification.

| Architecture | Full prove + verify, median | Min–max | Executed VM instructions | OpenVM physical segments |
|---|---:|---:|---:|---:|
| rWasm native interruptions/context switches | **13.154 s** | 12.946–13.483 s | 118,019 | 1 |
| rWasm-over-rWasm interpreter | **34.767 s** | 33.964–35.045 s | 3,771,941 | 2 |
| SP1 RV32 + rWasm interpreter | **29.414 s** | 29.199–29.838 s | 458,401 | Not recorded |
| OpenVM RV32 + rWasm interpreter | **14.321 s** | 14.093–14.778 s | 462,395 | 1 |
| powdr-wasm + wasmi (original Wasm apps) | **22.264 s** | 21.418–22.669 s | 1,334,438 | 1 |

Three fresh sequential samples per path, eight CPU workers, Apple M5 Max (18 physical cores, 48 GiB), native arm64 binaries. Compilation, host constructor/key generation and standalone execution diagnostics are excluded. Native timings additionally include witness discovery/linking. Instruction counts refer to different VM operations and are not equal-cost cycles; native SHA compressions count as one instruction each. All interpreter guests use software SHA; the current native STF uses its SHA extension.

## Original Wasm interpretation

The new row uses **wasmi 0.47.2**, compiled to Wasm and lowered by the pinned powdr-wasm Crush compiler. It executes the original `.wasm` apps, not the canonical rWasm interpreter. Wasm validation and translation to wasmi's internal instructions run inside the proving guest and are included. The other interpreter rows consume canonical rWasm compiled before proving. Wasmi adds only an export of memory 0 to support its safe host API; original instruction, initializer and data bytes remain unchanged, and original code hashes are checked first. Floating point is disabled for the inner apps.

All paths perform three app frames and ten logical interruptions: A writes 1; B reads 1 and writes 2; C reads 2, writes 3 and reverts; B observes rollback to 2 and writes 4; A returns 4. Initial/final storage, complete non-fuel frame/call trace, context/caller, outcomes and rollback match. The same STF journal and storage policy are used. The guest receives original input and snapshot only; no expected result, response tape, child outcome or completed trace enters it.

**Wasmi fuel is deliberately distinct.** Total consumption is **4,471 Wasmi fuel**, versus **15,080 rWasm fuel**. The top-level requested budget remains 200,000 and the storage read/write prices remain 100/1,000. Wasmi's different instruction/host-call charges also change nested budgets. The host compares application projections with only fuel fields normalized. Each proof commits the complete unmodified accounting for its own engine, so the Wasmi digest differs from the canonical rWasm digest. The [JSON report](2026-12-10-five-way-stf.json) contains both complete fuel tables; no rWasm fuel is substituted into the Wasmi statement.

The powdr I/O wrapper uses a committed input buffer and publishes the computed 32-byte digest with sixteen ordinary constrained Crush load/reveal instructions. The expected digest stays host-side. Its verifier rebuilds the approved executable and expected initial memory, verifies the compressed proof and checks public output without replaying apps. The standalone rWasm row wraps its digest in the normal 64-byte SDK ABI; native block statements additionally commit block identity/order. Application effects match, while statement encodings and circuits differ.

## Performance interpretation

Native context switching is **1.69× faster** than Wasmi on powdr here. Wasmi on powdr is **1.32× faster** than the SP1 rWasm-interpreter row and **1.55× slower** than the OpenVM RV32 rWasm-interpreter row. Those comparisons change both the inner instruction engine and the backend; they do not isolate a pure powdr/OpenVM compiler speedup.

The wasmi guest executes **1,334,438** VM instructions in one segment, versus **3,771,941** in two segments for rWasm-over-rWasm. Its static program has 346,802 instructions, compared with 484,421 for rWasm-over-rWasm. Wasmi module setup, memory/system work, proof compression and the different circuit profiles all affect elapsed time.

powdr-wasm is pinned to `7c246ef25945140b629f5f03da6d4ba97977f53c` and its **OpenVM v2.0.0-beta.2-powdr.1** fork. The other OpenVM paths use pinned v2.1.0; SP1 uses v5.2.4 CPU compression. App parameters use each upstream 100-bit constructor at height 2^20, but backend protocols, memory configurations and security defaults differ. GPU and autoprecompiles are disabled. Outer interpreter fuel is disabled; inner app fuel is enforced. This small one-transaction test is not a production throughput result.

## Verification and reproduction

All **15 measured receipts** verified independently in fresh processes. All **20 rejection checks** passed: changed transaction/caller/output expectations, altered proof bytes and appended bytes on all four interpreter paths. Host differential tests pass nested rollback, root rollback and static contexts, and verify Wasmi out-of-fuel behavior and altered-code rejection. `make check` and `make docs` pass, as does Clippy for the external powdr adapter. The existing chess receipt also verifies with the extended adapter. The full unchanged production proof suite was not rerun.

```sh
RUSTC_WRAPPER= make bench-interpreters POWDR_CHECKOUT=/path/to/powdr-wasm SP1_STF_TARGET_DIR=/path/to/sp1/cache
# Optional extra control: same canonical rWasm interpreter on powdr:
# add BENCH_ARGS=--powdr-rwasm-control
```

The optional control preserves canonical rWasm fuel/digest and is distinct from the requested Wasmi row; it is not included in these measurements. See the [powdr/wasmi instructions](../../benchmarks/stf-emulation/powdr/README.md) and [earlier four-way results](2026-12-10-four-way-stf.md).

Measured source: `8e36f7fd7ba88464850a1a7f33b298cf6a1d9381` with a clean working tree. Raw reports, all receipts, Wasm/ELFs, canonical and Wasmi fixtures, both fuel tables, source archives, powdr lockfile/patch, binary fingerprints, independent verifier/rejection logs and checksums are preserved under ignored `artifacts/stf-emulation/five-way-wasmi-20261210/`.
