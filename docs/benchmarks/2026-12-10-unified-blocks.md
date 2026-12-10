# Unified native blocks versus fragment composition and SP1 emulation

The unified A → B → C proof took **12.446 s**, versus **122.621 s** for native
per-interruption proof composition and **27.947 s** for SP1 RV32 emulation.
It was **9.85× faster** than the separate-fragment path and **2.25× faster** than
the interpreter path on this single matched CPU run.

An eight-transaction unified block took **28.583 s** total, or **3.573 s per
transaction**, with two physical proof segments for eighty logical interruptions.
That batch measurement is not a measured SP1 batch comparison.

## Measurements

Measured 2026-12-10 (Asia/Dubai), Apple M5 Max, 18 cores, 48 GiB RAM. Native arm64
host binaries, Rust 1.93.1, eight Rayon workers. One sample per profile, sequential
fresh processes, with no concurrent builds or prover jobs. Hardware metadata was
read separately because the benchmark sandbox denied its optional `sysctl` probes.

| Profile | Transactions | App frames | Logical interruptions | Physical app-layer segments | Full prove API | Receipt bytes |
|---|---:|---:|---:|---:|---:|---:|
| Unified native OpenVM | 1 | 3 | 10 | **1** | **12.446 s** | 269,319 |
| Separate native fragments + recursive STF | 1 | 3 | 10 | 13 application STARKs, plus composition | 122.621 s | 279,542 |
| SP1 RV32 interpreter, compressed | 1 | 3 | 10 emulated calls | SP1 internal sharding | 27.947 s | 1,315,562 |
| Unified native OpenVM | 8 | 24 | 80 | **2** | **28.583 s** | 282,136 |

Physical segment counts describe the application layer, not the total number of
STARKs generated internally by recursive compression. Native execution is
distributed across opcode AIRs, rather than one monolithic CPU trace matrix.

The full proving API includes native witness preparation, proving, recursive
compression and built-in verification. Compilation, constructor/keygen, standalone
diagnostic execution and fresh-process verification are separate. SP1's primary
time includes compressed proving plus explicit verification; its pure compressed
proving time was 27.895 s. No Core-only proof replaces that primary comparison.

| Profile | Setup before proving | Cold verification API | Cold verifier setup |
|---|---:|---:|---:|
| Unified, one transaction | 1.173 s | 0.169 s | 1.143 s |
| Separate native fragments | 4.371 s | 0.440 s | 4.367 s |
| SP1 compressed | 2.335 s | 0.052 s | 2.344 s |
| Unified, eight transactions | 1.163 s | 0.198 s | 1.194 s |

Each of the four measured receipts verified in a fresh process. Unified verification
includes receipt decoding and deterministic reconstruction of the linked program
and initial memory; it does not execute apps or replay storage. Process wall times,
individual phases and hashes are in the [recorded metrics](2026-12-10-unified-blocks.json).

## Equal application work

All paths execute the same approved Wasm applications, selectors, input bytes,
context, fuel and storage policy. A writes 1; B reads 1 and writes 2; C reads 2,
writes 3 and reverts; B sees 2 and writes 4; A returns 4. Each transaction has eight
storage operations and two application calls. The single-transaction comparison
also uses the same transaction identity.

The complete normalized frame requests, ordered calls/responses, outcomes, fuel,
context and initial/final snapshots matched actual canonical rWasm emulation.
Every transaction in the eight-transaction block matched those same app semantics;
transaction IDs are distinct and storage carries forward between transactions.
The independent counter-app tests additionally require reads of prior transaction
writes, including rollback of a reverted transaction.

The unified block statement additionally binds block identity and transaction
ordering. Its statement domain and proof encoding differ from the older single-
transaction receipts. This establishes equal application work, not identical
instructions, public encodings or circuit security settings across backends.

## What removes the overhead

The separate-fragment path spent 11.398 s on application fragments/preparation,
0.321 s attaching native obligations, and **110.886 s in recursive STF composition**.
The unified path replaces those per-interruption obligations with one linked native
execution containing the apps, compiler-generated switches and the native block audit.

Frames have disjoint arenas inside the global memory argument. Switch stubs save
and restore registers/PC using protected cells. Actual outcome fields and output
bytes are compared inside the same execution, so internal app switches need no
separate proof verification or cross-proof output/request/response hashes.
Normal OpenVM capacity cuts still authenticate global PC and memory continuity.

The one-transaction unified execution used **396,447 native instructions**; eight
transactions used **2,940,357**. The SP1 single-transaction interpreter used
**458,748 RV32 instructions**. These counts are diagnostics, not equivalent trace
cells or an isolated interpreter-overhead measurement. Native STF hashing and
the fixed proof pipeline remain substantial work in this small fixture.

Both OpenVM paths use production 100-bit App parameter constructors at log trace
height 20. The unified path uses the existing RV32IM/I/O circuits with no deferred
app verifier; the separate-fragment path retains its continuation/Keccak profile.
SP1 is pinned to v5.2.4 RV32IM with explicit CPU clients and default compressed
proof options. No mock, GPU or prover-network mode is selected. Shared STF hashing
uses unpatched software SHA-256; this is not a tuned SP1 hash-precompile comparison.

## Validation, bounds and provenance

`make test` passed **126 tests**, with zero failures and four extended tests ignored.
The final focused unified suite passed **five tests**, including the strengthened
capacity test: a two-transaction proof spans **eleven physical segments**, with cuts
inside B while A remains suspended. A new verifier using normal segmentation settings
accepted it. The final relocated-frame canonical comparison also passed for calls,
tables/globals, signed loads, growing memory, SHA-256 and traps.

Adversarial coverage includes coherent fabricated storage responses, false outputs
and fuel, reused/reordered children, reentrant memory/global isolation, app `_resume`
with invalid pointers, changed caller/block/transaction/code/state/proof data and
trailing receipt bytes. `make check`, Rust API docs and the approved guest builds
passed. The guest build checks that no app interpreter or deferred verifier is in
the unified kernel's runtime dependency graph.

The [unified block guide](../guides/unified-blocks.md) describes the witnessed schedule
and native audit postlude. This remains the bounded raw-module/snapshot STF profile;
transaction signatures/nonces/fees, deployment and chain trie integration are separate.
The current global memory envelope is 512 MiB, with arenas reserved for all invocations
and no recycling yet. The linker/lowering have not received an independent audit.

The measured tree is `48ca57107735fcc962d9535adeebef0c040a5425`, committed as
`77e5778d157e04cc2e665a7caeb80abdab6ff3a4`. The run captured the equivalent staged
tree before commit, based on `b201098fd70d6e40fca25401fa488cd9b91069c2`.
The full source patch, source archive, binary/ELF hashes, raw reports, four measured
receipts, independent verifier logs, the eleven-segment test proof and validation
logs are preserved locally under `artifacts/unified/benchmarks/comparison-20261210/`.
These proof artifacts are ignored by Git; the metrics and reproduction harness are committed.

## Reproduction

```sh
RUSTC_WRAPPER= make bench-unified
```

Defaults are one fresh sample per case, eight workers, unified blocks with one and
eight transactions, and both single-transaction baselines. See the
[harness instructions](../../benchmarks/unified/README.md) and the
[block example](../../examples/block/README.md).
