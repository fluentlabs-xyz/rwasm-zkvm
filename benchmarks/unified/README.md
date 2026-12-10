# Unified block comparison

`make bench-unified` proves native A → B → C transactions in a unified OpenVM
execution, then compares the single-transaction case with native per-interruption
proof composition and SP1 RV32 whole-transaction emulation. Both baselines use the
existing STF-emulation harness and pinned SP1 v5.2.4 CPU/compressed profile.

```sh
RUSTC_WRAPPER= make bench-unified
# Optional SP1 host build cache override:
RUSTC_WRAPPER= make bench-unified SP1_STF_TARGET_DIR=/path/to/sp1/target
```

Defaults: one fresh sample each, eight workers, unified blocks with one and eight
transactions. No concurrent builds or prover jobs should run during measurement.
`BENCH_ARGS="--transactions 1 4 8 --output /tmp/unified-comparison"` changes block
sizes and destination. The destination must be empty; build prerequisites are the
same as [the SP1 baseline](../stf-emulation/README.md).

All receipts verify in fresh processes. The runner compares complete normalized
frame requests/calls/outcomes, fuel, context and final snapshots with actual
canonical rWasm emulation. The one-transaction case uses the same transaction ID
on all paths. Batch transactions get distinct IDs and share the evolving journal.
Native instructions and capacity segments are recorded by separate diagnostic
execution, outside proving timers.

The unified block statement additionally includes block identity and transaction
ordering; its proof/public encoding differs from the older single-transaction
receipts. The single-transaction comparison establishes equal application work,
not identical circuit work or security settings. The eight-transaction run is a
native batch measurement, not an SP1 batch comparison. Compilation and setup/keygen
are excluded from the full proving API timers, which include witness preparation
and proof verification. Pure SP1 compressed proving is recorded separately.

Raw receipts, exact approved ELFs, initial/final snapshots, complete traces, source
and binary hashes and logs are kept under `artifacts/unified/`. The compiler emits
native app instructions; neither the unified trace nor its kernel interprets apps.

The [2026-12-10 results](../../docs/benchmarks/2026-12-10-unified-blocks.md) record
verified timings, full trace matching and the eight-transaction capacity measurement.

The [native-SHA rerun](../../docs/benchmarks/2026-12-10-stf-sp1-rerun.md) refreshes
the same compressed-proof comparison with the current default OpenVM kernel and
the unchanged SP1 RV32 guest ELF.
