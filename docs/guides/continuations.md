# Authenticated `_exec` continuations

`ContinuationStfProver` proves the application prefix **before** the root services
an `_exec` interruption. The root later resumes that same native frame; the suffix
starts at the exact proved memory root and PC. It does not rebuild a complete
response tape in initial memory or re-prove the completed application from entry.
The earlier whole-frame `StfProver` and stateless proof-bundle APIs remain available.

```mermaid
sequenceDiagram
    participant Root as Root STF
    participant A
    participant B
    participant C
    A->>Root: _exec(B), proved prefix A0
    Root->>B: Start B
    B->>Root: _exec(C), proved prefix B0
    Root->>C: Start C
    C->>Root: Proved completion C0
    Root->>B: _resume(handle B, C result)
    B->>Root: Proved suffix B1
    Root->>A: _resume(handle A, B result)
    A->>Root: Proved suffix A1
```

Storage operations also interrupt. The root checks them against the shared journal
before resuming the requesting app. A child can read its parent's writes; failed
children roll back their writes. The root can resume a suspended frame at any depth.
Root-only describes who owns the resume operation, not the resumed frame's depth.

## Proof boundaries and response binding

The continuation profile has its own code-identity domain, compiler-derived pause
PCs, 128-byte public journal and locally generated OpenVM verifying key. Each
fragment authenticates the program commitment, initial/final PC and native memory
roots. The roots cover registers, operand/call stacks, linear memory, tables,
globals, fuel and pending syscall cells. The verifier reconstructs the initial
executable and allowed pause PCs from its approved module catalog and invocation.

At an interruption, constrained instructions publish the pending code hash, input
Keccak hash, input length, selector, clamped forwarded fuel and monotonic call
counter. The next fragment reads one bounded response record using OpenVM hint-store
instructions, publishes its Keccak hash, validates its request fields and performs
the ABI return-data, status and fuel updates. The root binds that hash to the child
result or shared-state response it verified. No host memory or PC patch is permitted
between fragments. Unused response bytes, skipped calls and partial completions fail
verification. Native trace-capacity splits may create several STARKs inside one
interruption fragment; their memory roots and PCs must also chain.

Metering uses a native discovery copy that halts at the next interruption marker.
The actual proof always uses the approved executable and stops before that marker.
The prover may replay the **current fragment** for metering and trace generation,
as OpenVM normally does; it does not replay previously proved prefixes on resume.
Fuel metering remains enabled for this untrusted application profile.

## Prover preparation and snapshots

The continuation-only circuit includes OpenVM's native Keccak-f extension. Absorption,
Keccak padding, byte-range checks and the guest-visible hashing ABI stay the same;
each permutation is constrained by the native Keccak AIR. Request and response
commitments still use Keccak-256. The whole-frame circuit is unchanged.

The 128-byte journal reuses bytes 0..64: pending code/input hashes at an interrupted
boundary, or the final outcome at completion. Request length/selector/fuel occupy
64..80, the call counter 80..84, the preceding response hash 84..116, and zero padding
116..128. The native suspension flag and approved pause PC distinguish the meanings.
The code identity and statement domains are version 2; rebuild the approved kernel
and regenerate continuation receipts when upgrading from version 1.

The prover caches executable commitments, discovery programs, preflight interpreter
precomputation and initial boundaries in a cache bounded by `max_frames`. Its key
binds the approved program and complete invocation. Metering snapshots copy only pages
present in initial memory or touched by prior real traces. All other pages are zero;
this preserves the complete memory image while avoiding copies of unused address
space. Saved states remain opaque, and no snapshot hash replaces the native Merkle
root. A pinned, opt-in [OpenVM witness-generation patch](../../vendor/openvm-circuit/PATCH.md)
omits zero-valued initial Merkle chunks at their original indices. It preserves
canonical zero subtree hashes, memory dimensions, AIRs and verifying keys; dense
construction remains the default for the whole-frame and root profiles. Receipt proof buffers are moved into the scheduler without cloning.

## Root-owned `_resume`

`RootSession` retains opaque saved states and issues `ResumeHandle { transaction,
call_id }` at each interruption. `resume` rejects unknown, consumed and foreign
transaction handles and mismatched requests. It removes a valid handle before
execution. If the frame interrupts again, it receives a fresh positive ID. A
completed frame has no handle. The root transition kernel independently enforces
single-use IDs, nested call order, response linkage and completion of every frame.
The outer transaction executor must supply the expected transaction identifier;
it is bound into the final statement.

Application `_resume` imports are linked to a deterministic `RootCallOnly` halt,
including with invalid memory pointers. Applications cannot access `RootSession`
or resume another application. The root API is native Rust orchestration, rather
than a Wasm root contract or a drop-in live-node runtime implementation.

## Recursive verification

`crates/continuation-verifier` adapts the pinned OpenVM deferred STARK verifier.
It directly verifies each native application STARK and accepts successful termination
or native suspension. Its fixed native verifying key authenticates the program-table
commitment, connector PCs/status and Merkle memory roots. It exposes those boundary
fields, executable/VM identity and the final-memory public-journal opening in its
authenticated output. Canonical field encoding and STARK verification remain constrained.
All obligations use one shared deferral aggregation tree; there is no separate
leaf/internal application aggregation tree per interruption. Automatic trace splits
retain their own proofs and journal openings, and the root checks every physical
segment's continuity before accepting the logical interruption.
The small adapter has separate circuit keys from the whole-frame verifier; its
provenance and changes are recorded in its NOTICE.

The approved native `continuation.elf` kernel checks these outputs, exact context
links, root resume ownership and the shared-state journal. OpenVM recursively
composes all fragment obligations with the kernel proof. Final `verify` reconstructs
approved metadata and checks **one recursive proof**. Derived metadata is cached within the
immutable verifier instance, bounded by its frame policy; receipt-provided metadata
is never used to populate that cache. It performs no application
execution, child proof verification or storage replay. The receipt contains no
trusted executable, verification key or policy.

```rust,ignore
let mut zkvm = ContinuationStfProver::new(catalog, limits, policy, &approved_elf)?;
let (receipt, final_state, metrics) = zkvm.prove(transaction_id, &request, &initial)?;
let statement = zkvm.verify(transaction_id, &request, &receipt)?;
```

Build both approved kernel profiles with `RUSTC_WRAPPER= make stf-kernel`. Run the
[shared-state example](../../examples/shared-state/README.md) with
`RUSTC_WRAPPER= make -C examples/shared-state continuations`. Its tests prove A → B → C
with storage interruptions and child rollback, then reject modified boundaries,
responses, handles, call counters, code identities, context and transaction IDs.
A smaller test proves the five-fragment stateless A → B → C chain. Canonical
interpreter comparisons also cover unaligned request buffers, preserved locals,
globals, grown memory and fuel, plus root-only resume error ordering.

The storage model and service bounds are the same as the [STF kernel](stf.md).
This is an unaudited continuation/storage composition profile, not full chain block
validity, transaction authentication, trie state proofs or high-level CALL/CREATE
routing. Fragment hashing and recursive verification add proving cost; the reported
metrics separate application fragments, aggregation and root proof time.

## Matched benchmark

`RUSTC_WRAPPER= make bench-continuations` builds the approved kernels and runs the
same shared-storage A → B → C fixture through both continuation and whole-frame
provers. C reverts; B and A finish with storage/output value 4. Both paths perform
eight storage and two application calls, with identical fuel and outcomes.

The default is three samples per mode and eight Rayon workers. Each prove and verify
runs in a fresh process, sequentially; order alternates between samples. Reports
separate setup/keygen, full `prove()` and cold `verify()` API times, keep both matching
ELFs/proofs, record machine/source hashes, and assert equality of requests, calls,
outcomes, fuel and final snapshots. Pass `BENCH_ARGS="--samples 1 --threads 8"` for a
single sample. Results are local CPU measurements, not a cross-machine throughput claim.
