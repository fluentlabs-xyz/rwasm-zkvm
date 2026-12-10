# Unified native block execution

`UnifiedBlockProver` runs approved rWasm apps, root-owned context switches and a
trusted block-transition audit in one native OpenVM execution. A logical `_exec`
does not create a separate application STARK or deferred-verifier obligation.
OpenVM cuts the execution only when its normal proving-capacity limits require it.

```text
A prefix → root switch → B prefix → root switch → C → B suffix → A suffix
                             one logical execution
                capacity cuts may occur anywhere in this sequence
```

## Code and memory binding

The verifier selects a `ModuleCatalog`, metered frame limits, block service policy
and approved `unified.elf`. It regenerates each canonical compilation and native
lowering, relocates the app instructions, and links them with the kernel and
compiler-generated switch stubs. App instructions, branch targets, initial memory,
expected request/response records and the block input are all committed by the
resulting executable. There is no receipt-selected trusted code or verifying key.
The same opcode AIRs and parameter profile support different linked programs.

Each invocation has a separate memory arena, including reentrant calls to the same
module. Registers hold frame-relative pointers; generated load/store adapters add
a compiler-owned arena base before accessing the shared memory bus. Two RV32
registers are reserved for this translation. Wasm memory bounds, protected stacks,
globals, tables, native return addresses and runtime metadata retain their original
constraints. Guest pointers cannot address scheduler cells or another frame.

Switch stubs save live execution registers and a return PC in protected frame cells.
A protected call counter dispatches the next approved child invocation or resumes
an authenticated host-operation response. Child completion compares the actual
outcome fields and output bytes against the committed manifest. It then restores
the caller registers and PC. The app `_resume` import retains its deterministic
root-only failure; apps cannot choose a native resume target or another frame ID.

Because these values live in one proved memory history, internal switches require
no per-fragment memory-root opening, request/response commitment or output hash.
Physical OpenVM segments still authenticate their boundary PCs and memory roots.

## Witnessed scheduling and the block audit

Native witness discovery yields and resumes frames to discover the dynamic call
plan. It generates no app proofs and runs no canonical app interpreter. Its
responses and outcomes remain untrusted witness data.

The linked program executes actual app prefixes/suffixes in nested call order.
Response records are committed data, and the app checks every actual request
before accepting its response. They are not accepted based on the host scheduler's
claims. After native frames complete, the trusted native Rust kernel checks the
entire ordered journal: every storage response, child result, rollback, transaction
handoff, context and fuel value. An internally coherent fabricated response tape
still fails this audit. All of this occurs inside the same proved execution.

The kernel is an audit postlude, rather than a Rust storage-service function
invoked synchronously at every switch. This is a witnessed execution design;
acceptance proves both the native computations and that their responses satisfy
the ordered STF. It never replays application instructions in an interpreter.

Transactions have distinct IDs. Each starts from the preceding transaction's
committed state; a reverted transaction restores its own entry checkpoint. Frame
and call budgets, counted I/O and requested fuel are bounded across the block.
The public statement commits block identity, expected transactions/context,
policy, initial/final state, outcomes and the complete ordered trace.

The kernel has a bounded 32 MiB root heap. Serialized block input occupies the
separate 32–64 MiB region, and app arenas start at 64 MiB. No kernel allocation
can overwrite an app arena or committed input. Guest compilation links no app
interpreter or deferred proof verifier.

## Commitment hashing

The default kernel uses OpenVM's constrained SHA-256 compression extension rather
than emulating SHA rounds with RV32 instructions. Domain separators, postcard
encoding, initial/final state roots, trace commitment and public statement digest
retain exactly the existing bytes. The host keeps the software reference backend.
An optional benchmark profile streams serialization through a bounded 512-byte
writer. It avoids a serialized allocation but increases instruction counts on the
measured small blocks, so it is disabled by default. The block audit applies all
transaction journal checks
without computing unused standalone transaction statement commitments.

This changes the approved kernel and VM circuit profile, so old receipts require
the old approved kernel and `UnifiedHashing::SoftwareSha256` profile. The default
`UnifiedBlockProver` includes the SHA extension. The verifier selects that profile;
receipts cannot select their own backend or verifying key. The software profile
is retained for explicit benchmark ablations and rejects native SHA instructions.

`make unified-kernel` also builds software, streaming and hash-conformance variants.
The conformance kernels check independent RustCrypto/NIST reference digests across
padding, domain, multi-block and streaming-buffer boundaries inside a real proof.
These are test kernels, separate from the default production kernel. See the
[hashing benchmark](../../benchmarks/hashing/README.md).

## Capacity and implementation scope

The current main-memory envelope is 512 MiB. The linker rejects overlapping or
oversized layouts and checks the combined native instruction budget. Arenas are
currently reserved for every invocation in the block; completed arenas are not
recycled. Large growable app memories can therefore exhaust this envelope even
when the transactions are sequential.

For apps with no body `memory.grow`, the arena reserves their declared initial
linear memory. Growable apps retain the full configured memory capacity. Input
and response buffers use committed lengths; output retains its full configured
capacity. These layout changes preserve canonical memory and fuel semantics.
The optional register-IR profile is not enabled for unified lowering.

The default production App parameters support log trace height 20; a larger
selected instruction-budget profile derives its matching parameters and key.
Trace height and timestamp/memory constraints apply independently of transaction
or interruption counts. Large executions use ordinary capacity-based OpenVM
continuations and final recursive aggregation. Reducing the trace-memory budget
is useful for correctness testing but may make proving much slower.

This API proves the existing bounded raw-module/snapshot STF profile. It does not
add transaction signature checks, nonce/fee settlement, account deployment,
Ethereum trie proofs or high-level CALL/CREATE routing. The compiler/lowering and
new linker are unaudited. See the existing [STF scope](stf.md).

## API and reproduction

```rust,ignore
use rwasm_stf::UnifiedBlockProver;
let zkvm = UnifiedBlockProver::new(catalog, limits, policy, &approved_elf)?;
let (receipt, final_state, metrics) = zkvm.prove(block_id, &transactions, &initial)?;
let statement = zkvm.verify(block_id, &transactions, initial.root(), &receipt)?;
```

Verification rebuilds approved code and initial-memory commitments and verifies
one final proof. It performs no app execution, storage-journal replay or separate
child-proof verification. Full initial state is currently included as a snapshot
witness in the receipt; it is not a private or compact trie opening.

```sh
RUSTC_WRAPPER= make unified-kernel
RUSTC_WRAPPER= make -C examples/block prove
RUSTC_WRAPPER= make -C examples/block verify
RUSTC_WRAPPER= make -C examples/block test
```

Tests cover shared reads and nested rollback, static execution, transaction-to-
transaction storage and root rollback, reentrant instances with globals/tables,
forged responses and outcomes, caller/transaction/code/state/proof tampering,
and real proofs spanning capacity-driven segments, including cuts inside a child
while its parent remains suspended.
