# Proof statement

The pure-profile verifier is given the expected Wasm bytes, entrypoint name, resource policy, i32 input bit patterns, fuel limit, and an untrusted receipt. It compiles with the pinned canonical rWasm compiler in its configuration for untrusted code (fuel metering that includes bulk memory/table operations and locals), checks the supported subset, and regenerates the OpenVM executable. The separate [Fluentbase frame profile](../reference/syscalls.md) uses a different compiler/import policy and 64-byte public format, described below.

## What is bound

The canonical code identity is SHA-256 over a domain separator, pinned rWasm revision, five fixed-width resource limits, length-prefixed entrypoint, and serialized canonical rWasm module. The module includes its original-code hint. The executable's initial memory holds a domain-separated record of that code identity and the resource limits, followed by word-aligned invocation cells: the fuel limit, the input count and every input. This also binds inputs that the program does not use.

OpenVM's executable commitment binds the generated instructions, complete initial-memory root, and starting PC. Verification recomputes this commitment from the expected invocation and compares it to the commitment extracted from verified segment proofs. Merely placing an original-code hash next to a different proved executable would be insufficient: recomputing the lowering at verification is essential.

The generated instructions are a function of the module, its entrypoint and the resource policy alone. Inputs, the fuel limit and a Fluentbase frame are read from the committed cells inside the proof; none of them is a constant of the program. Every invocation of a module therefore proves the same program commitment (`CpuProver::program_commitment`, `Receipt::program_commitment`), and only the initial-memory root differs between invocations. The verifier still recomputes the lowering to obtain that commitment, but it can do so once per module. Binding the commitment to deployed code without re-running the lowerer, and exposing the invocation as public values for recursive aggregation, remain future work.

The verifier constructs its circuit configuration and verifying key locally. It does not trust proof-carried keys, code hashes, or parameters.

## Public output layout

The public-value address space contains exactly 32 bytes, all authenticated to the verified final-memory root:

| Bytes | Meaning |
|---|---|
| 0–3 | i32 result bit pattern, zero on a trap |
| 4–7 | 0 for success, otherwise canonical rWasm trap code plus 1; bit 16 is set when module initialization raised the trap |
| 8–15 | Consumed fuel, little-endian u64 |
| 16–23 | Remaining fuel, little-endian u64 |
| 24–31 | Zero padding |

Receipt claims must equal these authenticated values. A rWasm trap is an ordinary output status; the enclosing OpenVM execution must terminate successfully. OpenVM termination failure must not be confused with a proved rWasm trap.

A trap raised by the module initializer (an active segment that is out of bounds, or fuel that runs out while initializing) is published with the initialization bit. The canonical instance API reports the same condition as a failed instantiation and rolls the store back; the raw canonical engine is the reference for its trap code, fuel and memory.

## Semantic assumptions

- Wasm validation and the pinned canonical compiler are trusted. Arbitrary decoded or hand-built rWasm modules are not an input API.
- The deterministic lowerer is trusted and is run by both prover and verifier. Its correctness is not itself proved inside a circuit. Differential tests check it against canonical execution but are not a formal proof.
- The lowerer maps stack aliases and emits guest arithmetic as OpenVM instructions; it does not evaluate that arithmetic on the host. Constants of the canonical code may use the zero register. No value of the invocation is ever folded into an instruction.
- On the straight-line path the fuel consumed before each instruction is a static property of the code. Each charge compares that prefix with the committed fuel limit inside the proof, and remaining fuel is derived from the committed limit. With a limit of `u64::MAX` the canonical store saturates consumption instead of failing a charge; a committed flag derived from the limit selects that behaviour inside the proof. The general path keeps u64 remaining fuel in proved registers, checks a charge before subtracting, and propagates low-word borrowing. Guest branches, calls, traps and fuel exhaustion select native control-flow paths inside the proof. No canonical interpreter or host-computed guest address selects a proved trap.
- The proof relies on the pinned OpenVM circuits, memory argument, transcript, parameters and cryptographic assumptions. Physical register operands remain within the RV32 register encoding: changing host memory capacity alone cannot widen those operands. The lowerer preserves live register aliases, reuses dead registers, and uses the general native memory-stack path when the fast path exceeds register pressure. Constants live in committed native instructions, and invocation metadata lives in committed main memory.
- Comparisons and shifts use the existing RV32 less-than and shift AIRs. Equality, selection, rotates, sign extension and bit counts are deterministic sequences of proved operations; their values are never calculated by the host lowerer. Multi-instruction sequences reserve consumed source registers and scratch values until their final read, including sources without a remaining stack alias. See [integer lowering](../architecture/integers.md).
- Initial memory is derived from the validated Wasm's declared initial pages and active constant-offset data segments, in source order. The complete canonical initializer must match the expected stack reservation, memory growth/failure guard, data sources/destinations/lengths, segment drops and return before it can be materialized into committed initial memory. The general path instead executes the full canonical initializer as native blocks, including globals, tables and segment initialization. Its operand stack begins empty, and public parameters are loaded from the committed invocation cells only after initialization returns. Initialization is metered in this configuration, so only modules whose initializer carries no charge (in practice modules without a memory, table or global) take the straight-line path. Imports and host state remain rejected.
- Runtime store cells and guest memory occupy disjoint regions in address space 2. Proved nonwrapping bounds checks protect the entire load/store width before any access, including unaligned cross-word stores. The pending-signature latch starts empty and is protected from guest writes. Its comparison/consumption and mismatch trap are constrained; the general path authenticates table reads and indirect-call resolution through memory, then consumes the pending signature in the callee. See [store state](../architecture/memory.md).

## Stateless nested execution

The separate [stateless bundle profile](../guides/stateless-exec.md) adds the
`stateless-exec/v1\0` code-identity domain. A frame's initial memory binds an immutable
call transcript reconstructed by the verifier from independently verified child
frames. The proved `_exec` checks the actual request bytes, selector and forwarded
fuel before applying the matching child outcome, updating return data and charging
child fuel. A frame can publish an outcome only after consuming all records.
Strict preorder links consume every frame exactly once. The verifier selects the
root invocation, module catalog, entrypoint map, default metered compiler policy
and resource bounds; it never adopts these from the receipt. Ordinary fresh-frame
verification cannot accept the different stateless executable commitment.

Witness generation uses a canonical interpreter adapter to discover the call tree,
but each frame proof executes native lowering, and verification performs no
interpreter execution. The bundle is not recursive aggregation. A conditional
parent proof without verified children is not an authenticated nested execution.
The profile establishes synchronous stateless completion only; node interruption
routing, root-owned resumption, storage and rollback remain outside its statement.

## Recursive storage-transition kernel

The [STF kernel](../guides/stf.md) recursively verifies native application proofs
using OpenVM's pinned deferred STARK-verification circuit. A trusted verifier-selected
native kernel ELF checks every frame's executable/VM commitment and complete public
journal, ordered call linkage, storage operations and nested rollback. Final proof
verification authenticates a domain-separated SHA-256 transition statement containing
the root invocation/context, policy, initial/final snapshot roots, manifest and outcome.

The host derives expected per-frame executable commitments from its own approved
catalog and the untrusted invocation/tape descriptions; their manifest hash is bound
into the final statement. The receipt cannot choose code or keys. The host does no
app execution or state replay during verification. Native execution-only yield programs
are distinct from the canonical executables accepted by proof verification.

Storage roots commit a canonical bounded full snapshot, not an Ethereum MPT. Host
witness execution is untrusted; native application proofs plus the proved scheduler
and journal establish the accepted transition. Full chain transaction validation,
account/value-transfer semantics and the chain-state backend remain outside this
component. The trusted ELF, compiler/lowerer and pinned circuits remain assumptions.

## Authenticated interruption profile

The [continuation profile](../guides/continuations.md) adds a separate code identity,
256-byte journal, compiler-derived pause PCs and native root kernel. Every prefix and
suffix is a real OpenVM proof. Native program commitments, memory roots and PCs chain
exactly across each interruption; host response data enters only through constrained
hint stores in the suffix. Keccak binds input and response bytes. A monotonic proved
counter prevents omitted calls even when the application revisits one pause PC.

The local adapter to OpenVM's deferred verifier exposes all verified native boundary
fields to the root kernel and accepts suspended proofs. Canonical field-byte encoding,
verifier provenance and public-memory Merkle openings remain constrained. The kernel
checks boundary links, one-use transaction-scoped handles, ordered requests/responses,
completion, shared storage and rollback. Transaction identity and continuation manifest
are part of the final statement. External verification derives approved executable
metadata and verifies one recursive proof; it does not trust claimed boundary hashes.
Application `_resume` raises the pinned `RootCallOnly` error before pointer reads.
The native root API is not a Wasm root contract or live-node handle implementation.

## Scope limits

The Fluentbase frame profile additionally binds a frozen ABI/fuel revision and the complete caller-selected input/return-data/state/capacity context. It lowers only allowlisted typed imports and proves output length, signed host exit and Ethereum Keccak-256 of output bytes. The verifier checks receipt-carried output bytes against that proved digest. Keccak absorption, permutation, padding and writes are constrained RV32 software, not host hints. This adds reliance on Keccak collision resistance for output-byte authentication. Its fixed 64-byte circuit profile and verifying key are locally constructed, independently of the pure 32-byte profile.

This frame profile observes raw initialization/invocation and raw partial output. It does not establish node-wide compilation-policy compatibility, instance-initialization rollback, state-router equivalence, chain-state reads, nested-call authentication or transaction rollback. `exec`/`resume` and other unsupported imports are rejected. Canonical differential execution uses an independent host-handler port pinned to Fluentbase source; it is not a live node integration test. See [the profile and coverage matrix](../reference/syscalls.md) for exact boundaries.

All 33 crypto imports are lowered as constrained software, including complete SHA/BLAKE3 hashing, modular arithmetic, inverses, roots, curve formulas and wide integer multiplication/reduction. Public prime parameters determine emitted constants; no arithmetic on guest operands is evaluated by the host lowerer. Native helper return cells and scratch arrays are protected from guest memory. Radix-2^16 limb normalization bounds the arithmetic used by the u32 multiply/add instructions. The crypto profile's ABI domain is v2, so earlier Fluentbase-profile receipts must be regenerated. This does not add a custom crypto AIR or an authenticated chain-state interface.

No claim is made about private input hiding, full Wasm/rWasm coverage, Fluent block validity, host-response authenticity, recursive aggregation, GPU execution, settlement verification, or measured speedup over another prover.

The CLI is a research tool, not a hardened untrusted-proof verification service. It bounds receipt file size and rejects trailing or truncated encodings; upstream verifier/parser resource limits and malformed-proof robustness need further review before exposing it as a service.

Keeping the present hash-based STARK path separate from a future elliptic-curve settlement wrapper avoids conflating their assumptions. This is not a post-quantum security assessment of Fluent or its full proof pipeline.

The native statement domain is `rwasm-openvm/statement/v5`; code identity uses `rwasm-openvm/code/v2`. Resource limits are included in both code identity and invocation metadata. Receipts of earlier domains must be regenerated: the invocation moved from instruction constants to committed cells, the compiler configuration now meters bulk operations and locals, and the status word gained the initialization bit. The runtime revision and the default OpenVM proof parameters are unchanged. Historical benchmark receipts and measurements retain their original version and source fingerprints.

General statements use `rwasm-openvm/statement/general/v3`. The initial memory binds the complete data and element blobs, native PC map, invocation cells and metadata. The private operand/call stacks, globals, tables, segment-drop flags and signature latch occupy disjoint regions outside bounded guest linear memory. Indirect targets originate in compiler-produced function references and the authenticated tables; public APIs accept validated Wasm only.

The default compiler profile permits at most 1,024 memory pages (64 MiB) and emits its normal growth guards for that bound. This matches canonical reference execution using the same compiler configuration. A separate execution budget bounds general control flow: 67,108,864 canonical instructions by default, selectable up to 2,147,483,647. A signed counter is decremented once per canonical instruction and checked at every control transfer and before an outcome is published; exhaustion terminates OpenVM with failure, which is rejected rather than published as an rWasm outcome. The budget is a service bound, not a canonical one: fuel does not bound the instruction count tightly, because the canonical i64 division snippets loop for thousands of instructions without charging. Final guest-memory snapshots are diagnostic APIs, not additional public proof claims. The new general backend and its lowering are unaudited.

The native instruction budget defaults to 2^20, which fits OpenVM's production App parameters at trace height 2^20. A policy with a larger budget (up to 2^24) selects the taller App parameter profile, and with it a different verifying key, on both sides (`CpuProver::with_limits`). Checked, four-byte-aligned allocation reserves the complete configured guest capacity before allocating stacks, globals, tables, PC map, data, expanded u32 elements and drop flags. Each expanded section is sized independently. All region ends must fit the 29-bit OpenVM main address space; guest bounds never include these private regions. Branch offsets remain within the native PC range and the unambiguous half-field range. Native instruction budgets are checked while lowering and before returning an executable. See [capacity](../reference/limits.md).

## Compiler policies

The verifier selects `CompilerOptions`, including whether canonical fuel is part
of the statement. The compiler options are bound into the code identity and
expected initial-memory commitment. A proof from `--no-fuel` cannot satisfy the
metered profile. Unmetered receipts make no fuel claim, and fuel-dependent imports
are rejected. The service instruction budget and memory constraints still apply.

Precomputed initialization is derived only from the expected program's constant
prologue and committed as expected initial memory. It does not accept a
prover-provided snapshot. Trapping or unsupported initializers retain proved
execution; metered initialization is never skipped. Register caching and memory
check elimination preserve the validated program's semantics. See
[lowering optimizations](../architecture/optimizations.md).

## Unified block execution

The [unified profile](../guides/unified-blocks.md) derives one linked executable
from approved canonical modules, expected resource limits, a committed block
witness and the approved native audit kernel. Frame-relative addresses are
translated using reserved registers; saved registers, resume PCs, call counters,
response records and expected outcomes remain outside guest linear memory.
Compiler-generated dispatch checks every frame completion and consumes each call
in order. Exact output bytes and native status/fuel fields are checked in shared
proved memory, without separate app-proof obligations.

The native kernel validates the complete ordered storage/rollback and transaction
trace. Its input is committed initial memory, disjoint from both the bounded root
heap and app arenas. The final statement uses the domain
`rwasm/unified-block/statement/v1` and binds expected block/transaction identities,
context, policy, initial/final state, outcomes and the trace commitment. Verification
reconstructs this executable and checks one final proof, without executing apps or
replaying storage. The circuit profile is reusable across linked code images;
program and initial-memory commitments remain specific to each block witness.

Logical interruptions do not create proof cuts. Physical capacity cuts use OpenVM's
ordinary PC and memory-root adjacency checks, including while a caller is suspended.
Compilation/linking and the resulting isolation have not received an independent audit.
