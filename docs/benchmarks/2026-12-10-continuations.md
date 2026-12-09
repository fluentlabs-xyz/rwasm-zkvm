# A → B → C: optimized continuations versus whole-frame proving

Optimized continuations took **119.682 s**, versus
**94.997 s** for the retained whole-frame implementation:
**1.26× the proving time (26.0% slower)**. The previous continuation
measurement was 315.524 s; the optimized median is **62.1% lower**
(about 2.64× faster). The previous result was one sample;
the new comparison has three samples per mode.

## Matched measurements

Measured 2026-12-10 (Asia/Dubai) on Apple M5 Max, 18 CPU cores, 48 GiB RAM.
The timed Rust executable is native arm64, built with Rust 1.93.1. Each prove and
verify ran in a separate fresh process, serially, with eight Rayon workers.
Order alternated between pairs; there were no concurrent builds or prover jobs.

| Profile | Full prove API median | Prove min-max | Cold verify API median | Setup/keygen median | Receipt bytes |
|---|---:|---:|---:|---:|---:|
| Whole frame | 94.997 s | 94.692-96.476 s | 13.929 s | 5.474 s | 274,657 |
| Optimized continuations | 119.682 s | 118.191-120.201 s | 0.442 s | 4.415 s | 279,542 |

The full `prove()` timer excludes constructor/keygen and Cargo compilation. It includes
preparation, native proving, recursive composition and built-in proof validation.
Cold `verify()` excludes its separately measured constructor/keygen; its metadata cache
starts empty. All six receipts verified independently. No proof or verifier cache is
reused between samples. Three samples describe this local run, not a tail-latency or
cross-machine throughput estimate.

## Same application work

Both paths use the same three Wasm modules, inputs, selectors, fuel limits, initial
storage snapshot and default admission policies. A writes 1; B reads 1 and writes 2;
C reads 2, writes 3 and reverts; B sees 2 and writes 4; A outputs 4. There are eight
storage calls and two nested application calls. Every normalized request, response,
frame outcome, fuel value and final snapshot matched exactly in all three pairs.

Whole-frame proving creates three application proofs against completed response tapes.
Continuations retain all ten authenticated interruptions and thirteen logical fragments
(thirteen physical STARKs here). Each fragment keeps exact program/PC/memory linkage,
request/response commitments, counters and transaction-scoped, single-use root resume
ownership. Fuel remains enabled. Both use production 100-bit OpenVM App parameters
at log trace height 20 and production recursive parameter constructors.

## What changed

- Native application STARKs feed directly into one shared deferral aggregation tree.
  The previous per-fragment leaf/internal application aggregation trees are removed.
  The native verifier exposes each fragment's complete authenticated boundary and
  final-memory journal. Automatic trace cuts keep their own openings and context links.
- The continuation circuit uses native Keccak-f, with unchanged Keccak absorption,
  padding and ABI commitments. Other guest hashing semantics are retained.
- Bounded caches reuse executable commitments, discovery programs, preflight interpreter
  preparation and approved initial metadata. Scheduler receipts are moved without
  copying their proof buffers.
- Initial Merkle construction skips zero chunks at their original indices; page
  snapshots copy initialized or trace-touched pages. Canonical roots, AIRs and native
  memory dimensions remain unchanged. The [small pinned OpenVM patch](../../vendor/openvm-circuit/PATCH.md)
  is opt-in and leaves the dense whole-frame/root paths unchanged.
- The public journal is 128 bytes instead of 256, reusing request/output fields according
  to the authenticated boundary kind. Continuation code/statement domains are version 2.

| Continuation phase | Previous single sample | Optimized median |
|---|---:|---:|
| Application fragments, including host checks/preparation | 104.909 s | 10.983 s |
| Per-fragment app wrapping / native obligation preparation | 114.601 s | 0.321 s |
| Shared recursive composition | 95.999 s | 108.105 s |

The wrapping/preparation phase changes coverage because its former aggregation work is
removed. Phase timers are diagnostic; the full API timer is the matched latency measure.
Recursive composition is now the main remaining cost. The native Keccak verifier and
thirteen separate boundary obligations still cost more than three whole-frame obligations.
These results do not establish an optimized continuation advantage over a whole-frame
implementation receiving the same new hashing and memory optimizations.

## Validation and provenance

`make check` and Rust API docs passed. The standard real-proof suite passed **120 tests**,
with no failures and four extended tests ignored. A final focused run passed all five
continuation tests, including malformed native public values. Coverage includes canonical
memory/fuel behavior, sparse/dense root equality, automatic physical segmentation,
root-only resume error ordering, replay/transaction rejection, rollback, native verifier
journal/boundary tampering and final recursive proof rejection checks.

The measured source tree is `5539b3b90f9421c9c098e75ff7c5119c54c3a904`, committed as
`286a1a57ff35c38b37c2bfe80474c803a99c3a42`. The benchmark started from the equivalent
staged tree before that commit was created; its original base commit is recorded along
with the full source patch and hashes. Later changes only clarify benchmark driver
architecture metadata and add this report; the measured Rust prover code is unchanged.

Raw logs, exact semantic manifests, all proofs, matching approved kernel ELFs, source
patch and original/corrected environment metadata are under
`artifacts/stf/benchmarks/optimized-continuations-20261210/`. Historical v1 artifacts
remain separate. Rebuild the approved continuation kernel and regenerate receipts when
upgrading to v2; older continuation receipts use a different profile.

## Reproduction

```sh
RUSTC_WRAPPER= make bench-continuations
```

Default: three samples per mode, eight Rayon workers. Use
`BENCH_ARGS="--samples 1 --threads 8 --output /tmp/abc-benchmark"` for a single pair;
the output directory must be empty. See the [harness](../../benchmarks/continuations/README.md)
and [raw recorded metrics](2026-12-10-continuations.json).
