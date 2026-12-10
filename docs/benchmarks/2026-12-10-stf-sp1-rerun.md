# Native A → B → C STF versus SP1 — rerun, 2026-12-10

The current unified OpenVM kernel proves the same shared-storage A → B → C transaction in **12.20 s**, versus **27.90 s** for the pinned SP1 RV32 interpreter: **2.29× faster** in this fresh run. Both are real compressed recursive receipts, verified again in independent processes.

| Path | Transactions | Full prove API | Physical execution segments |
|---|---:|---:|---:|
| Current unified native OpenVM, SHA extension | 1 | **12.205 s** | 1 |
| SP1 v5.2.4 RV32 interpreter, compressed | 1 | 27.897 s | SP1 default sharding/recursion |
| Previous native per-interruption composition | 1 | 120.584 s | 13 proved app fragments + recursive STF |
| Current unified native OpenVM batch | 8 | **17.176 s** (2.147 s/tx) | 1 |

Apple M5 Max, 18 cores, 48 GiB, native arm64 binaries, eight Rayon workers. One fresh sample per profile; all builds finish before sequential proving begins. Compilation, constructor/key generation and separate diagnostic execution are outside the full prove API timer. The native timer includes witness discovery, proving and verification; SP1 includes its compressed proving pipeline and verification. Pure SP1 proving took **27.845 s**.

The single-transaction native run executes **118,019 OpenVM instructions**. SP1 executes **458,748 RV32 instructions**, including the canonical rWasm interpreter. These instruction counts represent different ISAs and operations. The native batch executes 889,652 instructions, with 80 logical interruptions in one physical segment. No SP1 batch was measured.

## Equivalent application work

A writes 1; B sees 1 and writes 2; C sees 2, writes 3 and reverts; B sees 2 and writes 4; A returns 4. The harness checks every normalized frame request, nested call, outcome, fuel value and context, plus the complete final snapshot, against the actual canonical interpreter. All four measured receipts verified in fresh processes. The transaction identity is the same for all single-transaction paths.

The OpenVM block statement also commits block identity and transaction ordering. Proof formats, circuit work and backend parameter profiles differ; this is a matched application/architecture comparison. OpenVM uses the production 100-bit App profile and pinned v2.1.0 SDK; SP1 uses its pinned v5.2.4 CPU/default compressed settings. The SP1 RV32 ELF is byte-for-byte identical to the earlier reference, retaining software SHA-256; this run does not add SP1 SHA precompiles. SP1 supports recursive aggregation; the result does not establish a fundamental inability to aggregate shared-state computations.

## Reproduction and evidence

Measured source: `71e1fa3a0b317c19b51c3c45f27c35ab2aec0f60`. Exact binaries, copied guest ELFs, source fingerprint, complete inputs/outputs, four receipts, independent verifier logs, canonical projections and checksums are saved locally under ignored `artifacts/unified/benchmarks/comparison-20261210-native-sha-rerun/`. See the [JSON report](2026-12-10-stf-sp1-rerun.json) and [harness instructions](../../benchmarks/unified/README.md).

```sh
RUSTC_WRAPPER= make bench-unified SP1_STF_TARGET_DIR=/path/to/cached/sp1/target
```

This rerun uses the existing harness unchanged. The [earlier software-SHA comparison](2026-12-10-unified-blocks.md), [hashing ablations](2026-12-10-native-hashing.md) and locally saved SDK phase profile remain separate measurements.

Validation: the actual benchmark and four fresh-process verifications passed; full normalized traces matched. Documentation links and `git diff --check` passed. No runtime code changed, so the full test suite was not rerun for this report.
