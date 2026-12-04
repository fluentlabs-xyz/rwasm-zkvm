# Initial proof statement

The verifier is given the expected Wasm bytes, entrypoint name, i32 input bit patterns, fuel limit, and an untrusted receipt. It compiles with the pinned canonical rWasm compiler and the fixed strategy-compatible, fuel-metered configuration, checks the supported subset, and regenerates the OpenVM executable.

## What is bound

The canonical code identity is SHA-256 over a domain separator, pinned rWasm revision, length-prefixed entrypoint, and serialized canonical rWasm module. The module includes its original-code hint. A domain-separated invocation record containing that code identity, the fuel limit, input count and every input is placed in the executable's initial memory. This also binds inputs that the program does not use.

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
- Normal-path fuel is static in the accepted guest control flow. Memory bounds and signature failures are input/state-dependent: proved internal branches select trap exits containing the correct consumed/remaining fuel at that instruction. No canonical interpreter or host-computed address is used to decide a proved trap. Conditional guest branches, loops and dynamic fuel charges remain rejected.
- The proof relies on the pinned OpenVM circuits, memory argument, transcript, parameters and cryptographic assumptions. Physical register operands remain within the RV32 register encoding: changing host memory capacity alone cannot widen those operands. The lowerer preserves live register aliases, reuses dead registers, and rejects excessive register pressure. Constants and invocation metadata live in committed main memory.
- Comparisons and shifts use the existing RV32 less-than and shift AIRs. Equality, selection, rotates, sign extension and bit counts are deterministic sequences of proved operations; their values are never calculated by the host lowerer. Multi-instruction sequences reserve consumed source registers and scratch values until their final read, including sources without a remaining stack alias. See [integer lowering](integer-lowering.md).
- Initial memory is derived from the validated Wasm's declared initial pages and active constant-offset data segments, in source order. The complete canonical initializer must match the expected stack reservation, memory growth/failure guard, data sources/destinations/lengths, segment drops and return before it can be materialized into committed initial memory. No arbitrary initializer, import, global, passive segment or host state is accepted.
- Runtime store cells and guest memory occupy disjoint regions in address space 2. Proved nonwrapping bounds checks protect the entire load/store width before any access, including unaligned cross-word stores. The pending-signature latch starts empty and is protected from guest writes. Its comparison/consumption and mismatch trap are constrained; authenticated table resolution and indirect calls remain unsupported. See [store state](store-state.md).

## Scope limits

No claim is made about private input hiding, full Wasm/rWasm coverage, Fluent block validity, host-response authenticity, recursive aggregation, GPU execution, settlement verification, or measured speedup over another prover.

The CLI is a research tool, not a hardened untrusted-proof verification service. It bounds receipt file size and rejects trailing or truncated encodings; upstream verifier/parser resource limits and malformed-proof robustness need further review before exposing it as a service.

Keeping the present hash-based STARK path separate from a future elliptic-curve settlement wrapper avoids conflating their assumptions. This is not a post-quantum security assessment of Fluent or its full proof pipeline.

The native statement domain is now `rwasm-openvm/statement/v3`. The store cells, signature-check instructions and trap exits change executable commitments; earlier `v1`/`v2` receipts must be regenerated. The canonical code-identity domain and runtime revision, public-output format, OpenVM circuit configuration and proof parameters remain unchanged. Historical benchmark receipts and measurements retain their original version and source fingerprints.
