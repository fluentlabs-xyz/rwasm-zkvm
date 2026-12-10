# Native app proofs versus an emulated transaction

This compares the same shared-storage A → B → C application in two architectures:

| Path | Application execution | Final receipt |
|---|---|---|
| OpenVM v2.1.0 | Native rWasm lowering; thirteen proved fragments at ten `_exec` interruptions | One recursive STF proof aggregating native app obligations |
| SP1 v5.2.4 RV32IM | Canonical rWasm interpreter, three stores, and one shared rollback journal inside the RISC-V guest | One compressed recursive SP1 proof for the entire transaction |

The SP1 guest receives the transaction request, context, initial snapshot and policy.
Its ELF embeds the same three prevalidated canonical rWasm modules, compiled from the
same Wasm used by OpenVM. It executes the actual apps and services storage inside the
proving guest. It receives no completed response tape, child outcomes, claimed final
state or precomputed app proofs. FPU is unused.

A writes 1, B sees 1 and writes 2, C sees 2 then writes 3 and reverts, B sees 2 and
writes 4, and A returns 4. There are eight storage and two application calls. Both
paths authenticate the complete request/context/policy, initial and final state,
all ordered frame/call outcomes, fuel and transaction identity. The comparison
projects these authenticated fields out of the native receipt and requires exact
equality with the emulated trace and its 32-byte commitment.

The proof formats/public statement encodings differ. Native receipts additionally
expose the interruption contexts and root resume handles. The SP1 receipt proves
one uninterrupted interpreter transaction, with SP1's normal internal sharding and
recursion. SP1 supports recursive proof aggregation; state consistency must be
constrained in an STF on either backend. This benchmark does not establish a
fundamental SP1 inability to aggregate shared-state computations. See Succinct's
[STF aggregation protocol](https://github.com/succinctlabs/network/blob/main/PROTOCOL.md#proof-aggregation).

## Build and run

Requires the pinned Succinct RV32 toolchain used by the existing native SP1 baseline.
The pinned v5 `sp1-build` helper rejects an ELF64 guest. SDK CPU clients are explicit;
mock, GPU and prover-network modes are never selected.

```sh
RUSTC_WRAPPER= make bench-stf-emulation
# Optional Core-only diagnostic in addition to the main compressed comparison:
RUSTC_WRAPPER= make bench-stf-emulation BENCH_ARGS="--include-core"
```

`make build-stf-emulation` only builds. The default run measures one workload/pair,
eight Rayon workers, sequential fresh processes. Both receipts verify in separate
processes, then changed transaction/caller and trailing receipt bytes must be rejected.
`SP1_STF_TARGET_DIR` can reuse an existing local SP1 v5 host target directory.
`BENCH_ARGS` accepts `--output /tmp/new-benchmark` and `--threads 8`; output must be empty.

Compilation and fixture preparation are outside the timers. Setup/keygen and an
SP1 standalone execution count are separate. OpenVM's full `prove()` API includes
native preparation, fragment proving, recursive composition and built-in verification.
SP1's primary time includes the complete compressed proof pipeline plus verification;
its pure proving time is also recorded. Core-only receipts are explicitly labeled,
and are not substituted for compressed receipts in the primary comparison.

Both guest paths use the shared transition types' unpatched software SHA-256; this
is not a separately optimized SP1 cryptographic-precompile benchmark. OpenVM uses
production 100-bit constructors and the native continuation Keccak extension; SP1
uses its standard v5.2.4 CPU/default proof options. These are architecture and backend
comparisons, not instruction-for-instruction or security-parameter equivalence claims.

Artifacts under `artifacts/stf-emulation/` retain exact ELFs, canonical modules,
Wasm source bytes, input/state/trace data, raw receipts, independent verification
logs, rejection cases, execution counts, source/binary hashes and per-phase timings.
The guest and host lockfiles are independent of the main workspace. This benchmark
runtime implements the imports used by this fixture; it is not a full Fluent node.

The [2026-12-10 measurements](../../docs/benchmarks/2026-12-10-stf-emulation.md)
record 116.4 s for native aggregation versus 27.6 s for compressed SP1 emulation
on the small A → B → C fixture, including independent verification and rejection checks.

## Interpreter and backend comparison

`make bench-interpreters` compares native rWasm context switches with the same
canonical rWasm interpreter compiled to rWasm, SP1 RV32 and OpenVM RV32, plus
wasmi interpreting the original Wasm apps on powdr-wasm. State, outputs and rollback
match; Wasmi fuel and its full output digest are tracked separately. The optional
`--powdr-rwasm-control` also runs the canonical rWasm interpreter on powdr. A native software-SHA control is optional (`BENCH_ARGS=--software-control`).
See the [OpenVM RV32 instructions](openvm/README.md),
[rWasm-over-rWasm instructions](wasm/README.md),
[powdr-wasm instructions](powdr/README.md),
[the five-way report](../../docs/benchmarks/2026-12-10-five-way-stf.md) and the earlier
[RV32-only measured comparison](../../docs/benchmarks/2026-12-10-rv32-interpreters.md).

## Larger workloads

`make bench-scaled` builds one shared app catalog and runs a matched small control,
a 1,024-round-per-frame compute case and a 32-slot storage/rollback case on all five
backends. See [case definitions and commands](SCALED.md) and the
[measured results](../../docs/benchmarks/2026-12-10-scaled-stf.md).
