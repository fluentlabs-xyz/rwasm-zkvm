# A → B → C: native aggregation versus SP1 RV32 emulation

On this small shared-storage transaction, **SP1 RV32 emulation took 27.620 s**
for a compressed recursive proof and verification, versus **116.402 s** for native
OpenVM application fragments and recursive STF composition. SP1 was **4.21× faster**
in this single matched run. OpenVM's receipt was **4.71× smaller**.

## Matched measurements

Measured 2026-12-10 (Asia/Dubai), Apple M5 Max, 18 cores, 48 GiB RAM. Both CPU
executables were native arm64, built with Rust 1.93.1. Eight Rayon workers; sequential
fresh processes with no concurrent builds or prover jobs. One fresh sample per
profile, as requested. Compilation, fixture preparation and setup/keygen are excluded
from the proving API times and reported separately.

| Metric | Native aggregated OpenVM | Emulated SP1 RV32 |
|---|---:|---:|
| Full proving API, including verification | **116.402 s** | **27.620 s** |
| Pure compressed proving | Included above | 27.568 s |
| Cold verification API | 0.427 s | 0.052 s |
| Setup/keygen before proving | 4.090 s | 2.324 s |
| Receipt bytes | 279,542 | 1,315,562 |

OpenVM v2.1.0 uses the existing production 100-bit constructors and native
continuation/Keccak profile. Its full `prove()` timer covers native preparation,
fragment proving, recursive composition and built-in verification. SP1 v5.2.4
uses a pinned RV32IM guest and explicit CPU client with standard default proof
options. Its primary timer includes the complete compressed recursive proving
pipeline and explicit verification. It is not a Core-only proof comparison.
Neither path uses mock proofs, a GPU or the prover network. These defaults are
not a claim of identical security parameters across the two systems.

Each receipt also verified in a separate fresh process. Cold verification excludes
its constructor/keygen: 4.316 s for OpenVM and 2.273 s for SP1. Full process wall
times, including setup and serialization, were 121.101 s and 30.470 s for proving,
and 4.775 s and 2.405 s for fresh verification, respectively.

## The same transaction inside different proving architectures

Both paths execute the same three Wasm applications compiled with the same pinned
canonical rWasm compiler. A writes 1; B reads 1 and writes 2; C reads 2, writes 3
and reverts; B sees 2 and writes 4; A returns 4. There are eight storage calls and
two application calls. Initial storage, request, transaction identity, selectors,
context, admission policy and fuel are identical. Fuel is enabled.

The native path proves thirteen application fragments at ten `_exec` interruptions.
The recursive STF kernel verifies those obligations, shared storage, rollback and
root-only resume ownership. It contains no application interpreter.

The SP1 guest embeds those same three approved canonical rWasm modules in its ELF.
It runs the actual interpreter with three separate application stores and one shared
rollback journal, servicing nested calls and storage inside the proved RV32 guest.
Its input contains the request, context, initial snapshot and policy. It receives
no completed host-call tape, claimed final state, child outcomes or app proofs.
It commits a digest of the complete transaction trace. The standalone execution
probe counted **458,748 RV32 instructions** and took **9.414 ms**; that execution-only
time is outside the proof timers.

All ordered frame requests, call requests/responses, outcomes, fuel values, context,
policy, transaction identity and initial/final state match exactly. Native receipt
metadata additionally exposes fragment boundaries and resume handles; proof formats
and public encodings differ. The shared normalized trace hashes to
`94efe34c86e052f693b2683a830f8f4f9de3b89754b094d6c3f6912c69e6fcc9`.

## Where the native time goes

| Native phase | Time |
|---|---:|
| Application fragments and host preparation/checks | 10.764 s |
| Native proof attachment | 0.292 s |
| Shared recursive composition | **105.331 s** |

Recursive composition consumes about 90% of the native API time. This tiny fixture
does not amortize thirteen separate boundary obligations. It does not establish a
break-even workload or a general ranking of interpreters versus native app proofs.
Both guest paths use the shared transition types' unpatched software SHA-256;
this is not an SP1 SHA-precompile tuning result.

A separate SP1 Core-only diagnostic took 14.058 s proving, 14.213 s with verification,
and produced a 2,951,197-byte receipt. It also verified in a fresh process. That
unaggregated diagnostic is excluded from the primary ratio above.

SP1 supports recursive aggregation. Shared-state composition must constrain state
handoffs on either backend; state collisions do not imply a fundamental inability
to aggregate SP1 proofs. Succinct's own [STF aggregation protocol](https://github.com/succinctlabs/network/blob/main/PROTOCOL.md#proof-aggregation)
describes recursive SP1 verification and adjacent state-root consistency checks.
This benchmark measures the requested whole-transaction emulation alternative,
not every possible SP1 composition design.

## Validation and provenance

Both primary receipts and the optional Core receipt verified independently. Each
primary verifier rejected a changed transaction, changed caller and trailing receipt
bytes: **six rejection checks passed**. A separate conformance test compares the
actual interpreter against the native scheduler across normal/static execution and
root success/revert with nonempty initial storage, nested child rollback and exact
fuel. It also checks unknown-child rejection and statement identity binding.

`make check`, Rust API docs, the optional SP1 host's release Clippy checks and the
RV32 guest build passed. The full existing real-proof regression suite was not rerun
for this benchmark addition. The only core API addition exposes the validated
canonical module bytes; execution and proof constraints are unchanged.

The measured staged source tree was `c8e4304375a2338066e4dd9d7dda8c212a61b3b0`,
based on `04775b313f29b03c1bfa27c572de6958045a9de2`. The recorded full source patch,
source/binary/ELF hashes and independent lockfiles identify the measured harness.
Subsequent documentation adds this report without changing the measured Rust code.
The pinned canonical rWasm revision is `70629413bb4c155945d1010194a24e42c78db7c4`;
Fluent syscall identifiers come from the typed SDK dependency, not a copied table.

The [raw metrics](2026-12-10-stf-emulation.json) include every phase. Local artifacts
under `artifacts/stf-emulation/comparison-20261210/` retain exact ELFs, Wasm/canonical
modules, initial/final state, complete traces, three receipts, fresh verification
logs, six rejection cases, validation logs and a SHA-256 manifest. These artifacts
are local and ignored by Git; the metrics and reproduction harness are committed.

## Reproduction

```sh
RUSTC_WRAPPER= make bench-stf-emulation
# Also reproduce the separately labeled Core-only diagnostic:
RUSTC_WRAPPER= make bench-stf-emulation BENCH_ARGS="--include-core"
```

The default is one sample per backend and eight workers. The output directory must
be empty. See [build prerequisites and statement boundaries](../../benchmarks/stf-emulation/README.md).
