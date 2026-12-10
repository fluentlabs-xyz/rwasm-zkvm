# A block with native application switches

This host crate runs transactions containing the shared-storage A → B → C apps.
C reverts its write; B and A finish with 4. Every app instruction and switch is
part of one native OpenVM execution. `_exec` and root-owned resumption remain
logical context switches, without a separate application proof at each call.
The approved block kernel authenticates transaction ordering, shared reads,
rollback, context, fuel and the final snapshot in that same execution.

```sh
RUSTC_WRAPPER= make prove
RUSTC_WRAPPER= make verify
# A batch of eight transactions:
RUSTC_WRAPPER= make prove TRANSACTIONS=8 OUT=../../artifacts/unified/block-eight
RUSTC_WRAPPER= make verify TRANSACTIONS=8 OUT=../../artifacts/unified/block-eight
# Execution and capacity-segment diagnostics, without generating a proof:
RUSTC_WRAPPER= make execute TRANSACTIONS=8 OUT=../../artifacts/unified/block-eight
# Single-step instruction profile, also execution-only:
RUSTC_WRAPPER= make profile TRANSACTIONS=8 OUT=../../artifacts/unified/block-eight
```

Builds use the pinned OpenVM guest toolchain. `TRACE_MIB` can lower the prover's
trace-memory budget to exercise capacity-driven segmentation. This changes where
proofs cut, never the app's fuel or semantic policy. Very small budgets create
many small proofs and are unsuitable for performance measurements. This is a
segmentation threshold, not an operating-system RSS cap.

The fixture imports the existing example's Wasm sources. Each transaction gets
fresh app instances and a distinct ID; all transactions use the same evolving
storage journal. `block.proof`, complete input/trace data, metrics and statement
are saved below `OUT`. The verifier runs independently and reconstructs the
linked executable from the approved catalog and expected transaction list.

The [unified block guide](../../docs/guides/unified-blocks.md) describes code binding,
memory isolation, witnessed scheduling, capacity bounds and chain-integration scope.

The default kernel uses OpenVM native SHA-256 and skips unused transaction commitments.
Streaming serialization remains an optional benchmark experiment.
Every compression is constrained by the SHA extension; the commitment bytes remain
unchanged. See the [hashing benchmark](../../benchmarks/hashing/README.md) for
software and native ablations. Rebuild the approved kernel and verifier profile
together when upgrading; the circuit/executable identity changes.
