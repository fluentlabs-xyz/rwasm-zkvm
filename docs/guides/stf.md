# Recursive STF storage kernel

`rwasm-stf` composes native app proofs into a real recursive shared-state transition
proof. The [example](../../examples/shared-state/README.md) runs A → B → C, including
live reads of parent writes and a reverted child write. It extends the earlier
[stateless bundle](stateless-exec.md); that API remains available separately.

For authenticated proof boundaries at each interruption, use
[`ContinuationStfProver`](continuations.md). The flow below describes the retained
`StfProver` whole-frame profile.

## Execution and proof flow

1. A native app executor pauses at `_exec`. Its registers, operand/call stacks,
   linear memory and remaining fuel remain in the same execution frame.
2. The scheduler services SDK storage operations against the account-scoped journal,
   or enters a fresh native frame for another approved module. Raw module `_exec`
   inherits the root storage account, caller and static flag.
3. The executor resumes at the pending native call boundary with the response. It
   does not rerun a canonical interpreter or replay the parent prefix. This path
   creates witness data, not a proof-validity claim.
4. Each application is proved independently using the existing metered RV32 lowering.
   Its immutable response tape is bound into its initial-memory commitment. The proof
   checks every actual request before consuming a response and rejects unused records.
5. OpenVM aggregates each application's segments. Its native deferred STARK-verification
   circuit authenticates each app's executable, circuit configuration and exact 64-byte
   public journal inside the STF computation.
6. A native Rust/RV32 kernel checks ordered call linkage and storage semantics,
   including rollback, and reveals a SHA-256 commitment to the transition statement.
   SDK aggregation joins the kernel and deferred-verifier proofs. Verification accepts
   only this final recursive proof and its expected statement.

App code is not emulated by the STF guest. Proving the apps, authenticating storage
and recursively verifying proofs still have costs. The host witness scheduler is
untrusted; final acceptance does not rely on its state updates or output claims.

## API

`StfProver::new` takes a verifier-selected module catalog, app frame limits, a kernel
policy and an approved native kernel ELF. The approved kernel is never loaded from
the receipt. Build it with `make stf-kernel`; deployments must agree on the exact
approved artifact. `prove` takes a root `StfRequest` and an initial state witness;
`verify` needs the root request and receipt, without the initial state contents.

The root request binds code, input, selector, fuel, storage account, caller, static
flag and initial state commitment. The final statement also binds policy, call
manifest, root outcome and final state commitment. Returned storage values, results,
status and fuel cannot be substituted between applications or execution contexts.

`NativeStf::execute` is an execution-only diagnostic API. It produces no proof and
makes no cryptographic validity claim. `ConditionalFrame`/`FrameProver` likewise
require a composition verifier to authenticate external response semantics; a valid
conditional app receipt alone is not an STF proof.

## Code and invocation binding

This integration keeps the existing app profile's invocation-bound initial memory.
The verifier reconstructs each expected executable from its own approved Wasm and
entrypoint mapping plus the receipt's untrusted invocation/tape descriptions. It
checks the executable commitments and derives the expected app VM identity locally.
The resulting manifest commitment is an input to the final STF statement. Receipt
fields cannot select trusted code, verifying keys, compiler settings or parameters.

The kernel's deferred verifier checks every frame proof against these commitments
and the claimed public journal. The kernel then checks that those same frames form
one ordered tree and that every storage response matches the journal at that point.
Every frame is consumed once. Dropped, extra, reused, reordered and mismatched frame
references cannot satisfy the transition.

Host verification performs deterministic compilation/lowering and commitment
reconstruction. It does not execute app instructions, rerun the storage journal,
or separately verify child app proofs. This is a composition component, not yet a
constant-size deployed-code registry verifier: a future fixed executable/input ABI
can avoid reconstructing invocation-specific initial-memory commitments per frame.

## Storage and rollback

Supported stateful operation IDs and encodings come from the pinned SDK:

- storage read: SDK operation hash, main selector, exactly one 32-byte little-endian slot;
- storage write: SDK operation hash, main selector, slot followed by a 32-byte value.

Read/write operations access `(root storage address, slot)`. Zero writes delete the
entry. Static context rejects writes. Child failure restores its entry checkpoint;
parent failure restores its entire subtree, including otherwise successful nested
writes. Return bytes and consumed execution fuel are not rolled back.

The policy specifies read/write service-fuel costs. Forwarded fuel, consumed fuel,
refund zero and returned status follow the app response ABI. These service costs do
not implement Ethereum warm/cold storage accounting or transaction gas settlement.
Malformed payloads, insufficient forwarded fuel and static writes produce explicit
signed results. Unsupported host-operation hashes and exhausted service capacity
reject the job rather than silently selecting another runtime.

The first state backend is a canonical complete snapshot: entries sorted by
`(address, slot)`, unique keys, no zero-valued entries, and a domain-separated SHA-256
commitment. The guest authenticates the initial snapshot and computes the final
commitment after all journal actions. It is deliberately not presented as an
Ethereum MPT root or an authenticated opening of arbitrary Fluent chain state.

## Bounds and scope

Defaults: 16 nested frame levels, 64 application frames, 4,096 total calls, 16 MiB
conservatively counted call/frame input and output data, 1,024 occupied storage slots
and 100 million summed requested app fuel units. App memory/code/output limits use
`StatelessLimits`/`ResourceLimits`. All policies are verifier-selected. Receipt size
is limited to 64 MiB, trailing encodings are rejected, and upstream proof decoding
uses locally derived verifying keys and baseline bounds.

This kernel proves the stated raw-module/storage profile. It does not yet prove
Fluent block validity, transaction signatures/nonces/fees, balances or value transfer,
account-code deployment, Ethereum trie openings, SDK high-level `CALL`/`CREATE` routing,
logs or the complete gas/refund schedule. `caller` is committed context supplied by
the outer transaction executor; this kernel does not authenticate a transaction's
signature. The whole-frame profile keeps native witness resumption as an internal scheduler
operation. The separate continuation profile implements root-owned resume handles
and authenticated interruption fragments. In that profile, application `_resume` raises
`RootCallOnly` before reading pointers. Both profiles use the same bounded storage
semantics; neither is a live-node transaction executor.

The lowering and kernel are unaudited. Tests cover live shared reads, child/root
rollback, static writes, namespacing, zero deletion and service bounds. A real
recursive proof test changes state roots, app identity, responses, proof inputs,
call references and caller context and requires rejection. CI has a dedicated STF
proof shard. The SDK is used as a host build dependency to generate ABI constants;
its interpreter/runtime code is not a runtime dependency of the STF guest.
