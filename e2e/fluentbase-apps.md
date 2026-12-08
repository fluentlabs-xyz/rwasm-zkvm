# Real Fluentbase application proofs

This suite builds the original `examples/checkmate`, `examples/sha256` and
`examples/keccak` crates from Fluentbase. Their source and dependencies are not
rewritten into WAT or copied into this repository. The chess app executes the
pinned Shakmaty engine: it decodes two strings, parses FEN and SAN, validates and
plays the move, and requires the resulting position to be checkmate.

## Run

Install the `wasm32-unknown-unknown` target for the repository's Rust 1.93.1 toolchain.
From the repository root:

```sh
make fluentbase-apps
make fluentbase-apps-full
```

`make fluentbase-apps` builds the host CLI and runner, builds all three upstream
Wasm applications, compares 14 scenarios with the canonical rWasm interpreter,
and creates five real CPU STARK receipts. Every generated receipt is serialized,
verified in-process and verified by a separate CLI invocation. The runner also
rejects modified invocation input, output bytes, exit codes and chess code.

`make test` includes the same standard application suite. The explicit
`make fluentbase-apps-full` target additionally proves all 14 scenarios, including
out-of-fuel and input-header failure. It is an ignored test in the default suite.
No execution-only result is reported as a generated proof.

## Inputs and proof coverage

| Application / scenario | Default validation | Full matrix |
|---|---|---|
| Chess: upstream Qf7 checkmate | Full-memory differential + proof | Proof |
| Chess: Fool's Mate (Qh4) | Full-memory differential | Proof |
| Chess: legal non-mating move | Full-memory differential + panic proof | Proof |
| Chess: illegal SAN move / invalid FEN | Full-memory differential | Proof |
| Chess: malformed ABI | Full-memory differential + panic proof | Proof |
| Chess: overflowing ABI offset / truncated ABI | Full-memory differential | Proof |
| Chess: short SDK header / out of fuel | Full-memory differential | Proof |
| SHA-256: empty input | Full-memory differential | Proof |
| SHA-256: 257-byte multi-block input | Full-memory differential + proof | Proof |
| Keccak: empty input | Full-memory differential | Proof |
| Keccak: 257-byte multi-block input | Full-memory differential + proof | Proof |

The existing upstream apps use `SharedAPI`. Their read helpers skip a fixed
`SharedContextInputV1` prefix, whose length is read from the pinned SDK source.
The fixtures provide an opaque zero-filled prefix and then the actual app data.
They do not claim authenticated blockchain context or storage. The apps only use
allowlisted IO and crypto imports; linking rejects unsupported imports.

Chess arguments are encoded with the actual pinned `fluentbase-codec` host crate,
including the dynamic tuple's outer offset. Accepted mates return no bytes and
exit normally. Invalid boards/moves return the SDK's `Error(string)` panic bytes
and exit code; malformed ABI, header bounds and fuel failures are checked
separately. Hash outputs are compared with independent host SHA-256/Keccak.

## Reproducibility and artifacts

The SDK Git revision is anchored by
`examples/fluentbase-hello-world/{Cargo.toml,Cargo.lock}`. The build helper uses
Cargo metadata to find that immutable checkout and builds its example workspace
with the upstream `examples/Cargo.lock`, `--locked`, release settings and
`--no-default-features`. Shakmaty is pinned by that upstream lockfile. No toolchain
or service limits are increased to admit chess.

`scripts/build-fluentbase-apps.py` verifies that the checkout HEAD agrees with the
pinned revision and that tracked source and lockfiles are unchanged. It records
the SDK revision, upstream lock hash, Rust version, app source/manifest hashes,
Wasm hashes/sizes and derived header length. Build outputs live under
`target/fluentbase-apps/`, apart from copied Wasm fixtures and reports.

The standalone runner writes `artifacts/fluentbase-apps/demo/`; standard and full
tests write `artifacts/fluentbase-apps/standard/` and `full/`. Each contains:

- `wasm/build.json` and the three Wasm files with source provenance.
- Per-scenario committed context JSON and, where proved, a serialized receipt and
  fresh-verifier report.
- `report.json` with separate differential/proof status, guest memory sizes,
  native instruction/trace counts, preparation/proving/verification times,
  segment counts, receipt sizes and tamper-test results.

The report is marked incomplete until all scenarios and expected proof counts
pass. Proof timing includes trace generation and STARK generation, while canonical
comparison and key generation are reported separately. Fresh CLI `verification_ms`
includes native executable reconstruction and proof checking, excluding process
startup, canonical frontend compilation and key generation. These are sequential
conformance measurements, not isolated backend comparisons or throughput claims.

The suite proves a bounded fresh invocation. Exec/resume, authenticated chain state,
transaction rollback, recursive aggregation and settlement remain separate work.


## Recorded local validation

The [2026-12-08 validation record](../docs/benchmarks/2026-12-08-fluentbase-apps-macos-arm64.json)
contains all 14 generated and verified proof cases, canonical outcomes and memory
comparisons, tamper rejection, immutable source/lock/Wasm hashes and per-case proof
metrics. The full matrix completed in about 729 seconds alongside the standard
regressions, using eight requested Rayon threads per process. It is conformance
evidence rather than an isolated performance benchmark; peak RSS was not measured.

The original chess Wasm is 785,210 bytes. Its valid upstream Qf7 case lowers to
22,225 canonical blocks and 403,671 static OpenVM instructions, within the existing
limits. The initial standalone smoke proof used four segments and took about
36 seconds to generate. Per-case metrics in the record are from the full matrix;
concurrent execution affects those timings.
