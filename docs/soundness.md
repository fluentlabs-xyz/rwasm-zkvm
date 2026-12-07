# Proof statement

The pure-profile verifier is given the expected Wasm bytes, entrypoint name, resource policy, i32 input bit patterns, fuel limit, and an untrusted receipt. It compiles with the pinned canonical rWasm compiler and the fixed strategy-compatible, fuel-metered configuration, checks the supported subset, and regenerates the OpenVM executable. The separate [Fluentbase frame profile](fluentbase-imports.md) uses a different compiler/import policy and 64-byte public format, described below.

## What is bound

The canonical code identity is SHA-256 over a domain separator, pinned rWasm revision, five fixed-width resource limits, length-prefixed entrypoint, and serialized canonical rWasm module. The module includes its original-code hint. A domain-separated invocation record containing that code identity, the fuel limit, input count and every input is placed in the executable's initial memory. This also binds inputs that the program does not use.

OpenVM's executable commitment binds the generated instructions, complete initial-memory root, and starting PC. Verification recomputes this commitment from the expected invocation and compares it to the commitment extracted from verified segment proofs. Merely placing an original-code hash next to a different proved executable would be insufficient: recomputing the lowering at verification is essential.

The verifier constructs its circuit configuration and verifying key locally. It does not trust proof-carried keys, code hashes, or parameters.

## Public output layout

The public-value address space contains exactly 32 bytes, all authenticated to the verified final-memory root:

| Bytes | Meaning |
|---|---|
| 0–3 | i32 result bit pattern, zero on a trap |
| 4–7 | 0 for success, otherwise canonical rWasm trap code plus 1 |
| 8–15 | Consumed fuel, little-endian u64 |
| 16–23 | Remaining fuel, little-endian u64 |
| 24–31 | Zero padding |

Receipt claims must equal these authenticated values. A rWasm trap is an ordinary output status; the enclosing OpenVM execution must terminate successfully. OpenVM termination failure must not be confused with a proved rWasm trap.

## Semantic assumptions

- Wasm validation and the pinned canonical compiler are trusted. Arbitrary decoded or hand-built rWasm modules are not an input API.
- The deterministic lowerer is trusted and is run by both prover and verifier. Its correctness is not itself proved inside a circuit. Differential tests check it against canonical execution but are not a formal proof.
- The lowerer maps stack aliases and emits guest arithmetic as OpenVM instructions; it does not evaluate that arithmetic on the host. It may represent publicly specified zero values with the zero register, and the verifier regenerates that representation from the expected invocation.
- The straight-line path specializes static fuel prefixes. The general path keeps u64 remaining fuel in proved registers, checks a charge before subtracting, and propagates low-word borrowing. Guest branches, calls, traps and fuel exhaustion select native control-flow paths inside the proof. No canonical interpreter or host-computed guest address selects a proved trap.
- The proof relies on the pinned OpenVM circuits, memory argument, transcript, parameters and cryptographic assumptions. Physical register operands remain within the RV32 register encoding: changing host memory capacity alone cannot widen those operands. The lowerer preserves live register aliases, reuses dead registers, and uses the general native memory-stack path when the fast path exceeds register pressure. Constants live in committed native instructions, and invocation metadata lives in committed main memory.
- Comparisons and shifts use the existing RV32 less-than and shift AIRs. Equality, selection, rotates, sign extension and bit counts are deterministic sequences of proved operations; their values are never calculated by the host lowerer. Multi-instruction sequences reserve consumed source registers and scratch values until their final read, including sources without a remaining stack alias. See [integer lowering](integer-lowering.md).
- Initial memory is derived from the validated Wasm's declared initial pages and active constant-offset data segments, in source order. The complete canonical initializer must match the expected stack reservation, memory growth/failure guard, data sources/destinations/lengths, segment drops and return before it can be materialized into committed initial memory. The general path instead executes the full canonical initializer as native blocks, including globals, tables and segment initialization. Its operand stack begins empty, and public parameters are installed only after initialization returns. Imports and host state remain rejected.
- Runtime store cells and guest memory occupy disjoint regions in address space 2. Proved nonwrapping bounds checks protect the entire load/store width before any access, including unaligned cross-word stores. The pending-signature latch starts empty and is protected from guest writes. Its comparison/consumption and mismatch trap are constrained; the general path authenticates table reads and indirect-call resolution through memory, then consumes the pending signature in the callee. See [store state](store-state.md).

## Scope limits

The Fluentbase frame profile additionally binds a frozen ABI/fuel revision and the complete caller-selected input/return-data/state/capacity context. It lowers only allowlisted typed imports and proves output length, signed host exit and Ethereum Keccak-256 of output bytes. The verifier checks receipt-carried output bytes against that proved digest. Keccak absorption, permutation, padding and writes are constrained RV32 software, not host hints. This adds reliance on Keccak collision resistance for output-byte authentication. Its fixed 64-byte circuit profile and verifying key are locally constructed, independently of the pure 32-byte profile.

This frame profile observes raw initialization/invocation and raw partial output. It does not establish node-wide compilation-policy compatibility, instance-initialization rollback, state-router equivalence, chain-state reads, nested-call authentication or transaction rollback. `exec`/`resume` and other unsupported imports are rejected. Canonical differential execution uses an independent host-handler port pinned to Fluentbase source; it is not a live node integration test. See [the profile and coverage matrix](fluentbase-imports.md) for exact boundaries.

All 33 crypto imports are lowered as constrained software, including complete SHA/BLAKE3 hashing, modular arithmetic, inverses, roots, curve formulas and wide integer multiplication/reduction. Public prime parameters determine emitted constants; no arithmetic on guest operands is evaluated by the host lowerer. Native helper return cells and scratch arrays are protected from guest memory. Radix-2^16 limb normalization bounds the arithmetic used by the u32 multiply/add instructions. The crypto profile's ABI domain is v2, so earlier Fluentbase-profile receipts must be regenerated. This does not add a custom crypto AIR or an authenticated chain-state interface.

No claim is made about private input hiding, full Wasm/rWasm coverage, Fluent block validity, host-response authenticity, recursive aggregation, GPU execution, settlement verification, or measured speedup over another prover.

The CLI is a research tool, not a hardened untrusted-proof verification service. It bounds receipt file size and rejects trailing or truncated encodings; upstream verifier/parser resource limits and malformed-proof robustness need further review before exposing it as a service.

Keeping the present hash-based STARK path separate from a future elliptic-curve settlement wrapper avoids conflating their assumptions. This is not a post-quantum security assessment of Fluent or its full proof pipeline.

The native statement domain is `rwasm-openvm/statement/v4`; code identity uses `rwasm-openvm/code/v2`. Resource limits are included in both code identity and invocation metadata. Earlier receipts must be regenerated. Runtime revision, public-output format, OpenVM circuit configuration and proof parameters remain unchanged. Historical benchmark receipts and measurements retain their original version and source fingerprints.

General statements use `rwasm-openvm/statement/general/v2`. The initial memory binds the complete data and element blobs, native PC map, invocation metadata . The private operand/call stacks, globals, tables, segment-drop flags and signature latch occupy disjoint regions outside bounded guest linear memory. Indirect targets originate in compiler-produced function references and the authenticated tables; public APIs accept validated Wasm only.

The default compiler profile permits at most 1,024 memory pages (64 MiB) and emits its normal growth guards for that bound. This matches canonical reference execution using the same compiler configuration. A separate 1,048,576-block execution budget bounds general control flow; exhaustion terminates OpenVM with failure, which is rejected rather than published as an rWasm outcome. Final guest-memory snapshots are diagnostic APIs, not additional public proof claims. The new general backend and its lowering are unaudited.

The native instruction budget is at most 2^20, matching the fixed production App parameter profile. Checked, four-byte-aligned allocation reserves the complete configured guest capacity before allocating stacks, globals, tables, PC map, data, expanded u32 elements and drop flags. Each expanded section is sized independently. All region ends must fit the 29-bit OpenVM main address space; guest bounds never include these private regions. Branch offsets remain within the native PC range and the unambiguous half-field range. Native instruction budgets are checked while lowering and before returning an executable. See [capacity](capacity.md).
