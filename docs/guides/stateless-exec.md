# Stateless `_exec`

`StatelessProver` supports synchronous, completed child calls through the pinned
`_exec(hash_ptr, input_ptr, input_len, fuel16_ptr, state) -> i32` ABI. Each frame
receives fresh guest memory, an empty output and return-data buffer, its input and
selector. Children can make further calls. This is a separate profile; the existing
`FluentProver` fresh-frame API continues rejecting `_exec` and `_resume` imports.

The [nested-exec example](../../examples/nested-exec/README.md) includes a runnable
Rust host crate, three Wasm modules and a Makefile. It generates real proofs for
A → B → C and verifies the serialized bundle in a separate process.

For shared storage and in-proof app verification, use the separate
[recursive STF kernel](stf.md). The stateless bundle below retains its existing semantics.

## API

```rust,no_run
use rwasm_openvm::{ModuleCatalog, StatelessLimits, StatelessProver, StatelessRequest};
# fn example(wasm_a: &[u8], wasm_b: &[u8]) -> anyhow::Result<()> {
let mut catalog = ModuleCatalog::default();
let a = catalog.insert(wasm_a, &[(0, "main")])?;
let b = catalog.insert(wasm_b, &[(7, "main")])?;
let request = StatelessRequest {
    code_hash: a,
    input: b.to_vec(), // Application-defined input containing the target hash.
    state: 0,
    fuel_limit: 200_000,
};
let mut prover = StatelessProver::new(catalog.clone(), StatelessLimits::default())?;
let (bundle, metrics) = prover.prove(&request)?;
let verifier = StatelessProver::new(catalog, StatelessLimits::default())?;
let outcome = verifier.verify(&request, &bundle)?;
# Ok(())
# }
```

The verifier supplies its own catalog, selector-to-entrypoint mapping, root input,
fuel budget and resource policy. Code identifiers are Keccak-256 of the exact Wasm
bytes; they are local catalog identifiers, with no claim of equality to deployed
chain code identifiers. The canonical compiler identity separately binds the
pinned runtime, typed ABI, entrypoint, compiler options and frame resource limits.
The stateless profile extends that identity with `stateless-exec/v1\0`. State is an
entry selector and the value observed by `_state`; it is not a storage root. Every
catalog entry uses the fixed, metered default compiler policy.

## Call effects

The caller validates the optional 16-byte fuel buffer first, then the 32-byte code
hash and complete input range. A zero fuel pointer forwards remaining fuel. An
explicit pointer forwards `min(requested_u64, remaining)`; requested zero forwards
zero. The child executes with this budget, its input and the selected entrypoint.
The caller charges the child's consumed fuel exactly once, replaces return data
with the child's output and writes `[consumed_u64, refund_i64 = 0]` back when a fuel
pointer is present. Input/hash/fuel buffers can overlap; request bytes are checked
before the response writes. The return value is zero on normal completion, the
normalized signed code on `_exit`, or the pinned `ExitCode` mapping for a VM trap.
`_output_size`, `_read_output` and `_forward_output` observe the new return data;
`_write` continues appending only to the caller's own output. A failed child can be
inspected by its caller; output is raw partial output and there is no rollback.

Unknown code hashes/selectors and admission-limit exhaustion reject the job. They
do not synthesize guest error results. Suspended children, positive exit codes,
transaction state, journals and storage rollback are unsupported. This profile rejects `_resume`
imports; root-owned resumption is provided by the separate
[continuation profile](continuations.md). The
adapter implements synchronous stateless completion, rather than the full node's
root interruption/resumption protocol. It does not prove a Fluent block or STF.

## What makes the calls authenticated

1. An independent canonical interpreter adapter discovers an untrusted call tree.
   Each frame is then executed and proved as native RV32 instructions on OpenVM.
2. A parent has a bounded immutable transcript in committed initial memory. Its
   proved `_exec` compares the actual hash, input bytes, selector and clamped fuel
   against the next record before applying its response. Mismatches terminate
   OpenVM unsuccessfully. Every record must be consumed before any frame outcome,
   including traps, can be published.
3. The bundle verifier verifies each child against code from its own catalog. It
   reconstructs the parent's transcript from the verified child request, output,
   status and consumed fuel. It then derives the expected parent executable and
   initial-memory commitment and verifies the parent proof against them.
4. Frames occur in strict preorder, each index is used once, and every frame is
   consumed. Missing, extra, reused and reordered frames are rejected. No receipt
   supplies a trusted code mapping, verifying key or unchecked result.

The transcript is invocation data, not instruction constants. A frame's native
program commitment is independent of its child results; its executable commitment
also binds the transcript's initial memory. One conditional frame proof alone is
not an authenticated nested execution. Applications must use `StatelessProver::verify`
on the entire `StatelessReceipt`. This is host-verified composition of real frame
proofs, with verification cost proportional to the bundle, not recursive proof
aggregation. Canonical witness discovery is not part of verification.

## Bounds and validation

Defaults are 16 frame levels including the root, 64 total frames, 16 MiB total
input plus output bytes across all frames, 1 MiB output per frame and 100 million
summed requested fuel units. Nested budgets count again in that service total;
actual caller fuel accounting still charges execution once. Per-frame memory,
code and instruction limits use `ResourceLimits`. Each transcript is at most
16 MiB including fixed headers/padding, and all buffers occupy checked private
regions beyond guest memory. Profiles admit at most 64 levels and 1,024 frames.
Serialized bundles are limited to 64 MiB and reject trailing bytes. These are
admission limits, not runtime call-depth failure semantics or performance promises.

Tests cover canonical outcome/full-memory agreement for null/unaligned fuel
pointers, 64-bit clamping, zero fuel, traps, signed exits, empty/partial output,
repeated calls and pointer errors. Real-proof tests verify A → B → C and reject
changed requests, outputs, status, fuel, tree shape, catalog and resource policy.
The lowering remains unaudited, and upstream malformed-proof robustness remains a
separate hardening concern, as described in the [security model](../../SECURITY.md).
