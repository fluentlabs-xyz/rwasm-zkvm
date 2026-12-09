# Application proofs

This crate builds local Rust applications into Wasm, compares their execution
against the canonical interpreter, and generates real CPU STARK proofs with
OpenVM. Each serialized receipt is verified again in a fresh CLI process.

The guest sources live in [`guests/`](guests):

- `chess` parses a FEN position and SAN move using Shakmaty, applies the move and
  succeeds only on checkmate. Invalid input and non-mating moves revert.
- `sha256` hashes the input using the SHA-256 syscall and writes its digest.
- `keccak` hashes the input using the Keccak-256 syscall and writes its digest.

The host runner is a workspace member. The guests have their own workspace and
committed lockfile, so their Wasm builds do not include prover dependencies.
SDK dependencies and Shakmaty are pinned to exact Git revisions. The build reads
the context-header size from the pinned SDK source and records the guest source,
manifest, lockfile and Wasm hashes in `build.json`.

Install Rust 1.93.1 and its `wasm32-unknown-unknown` target, then run from this folder:

```sh
make build       # build the host runner, zkVM CLI and three guest binaries
make prove       # execute all 14 cases and generate five representative proofs
make chess       # execute the chess cases and generate three proofs
make hashes      # execute the hash cases and generate two proofs
make test        # run the standard proof suite as a Cargo integration test
make test-full   # generate and verify proofs for all 14 cases
```

The parent folder also provides these targets, for example `make -C examples chess`
from the repository root. `make test` at the repository root includes the standard
suite. For direct runner use:

```sh
cargo run --release --locked -p apps -- --app chess
cargo run --release --locked -p apps -- --app hashes --full
```

Build the zkVM CLI first (`make host`) when invoking Cargo directly. The runner
also accepts `--zkvm PATH` and `--output-dir PATH`.

The 14 cases cover two successful mates, a legal non-mating move, an illegal move,
invalid FEN, three malformed ABI inputs, a short context header, fuel exhaustion,
and empty and 257-byte inputs for each hash. The standard suite proves the first
mate, a non-mating move, malformed ABI and both multiblock hashes. It compares
outcomes and complete guest memory for every case, and rejects changed input,
output, exit codes and chess code during verification.

The chess ABI is `(string fen, string san)`. These apps use the shared entrypoint:
the runner prefixes application input with an opaque zeroed context header of the
size required by the SDK. The apps only use input, output and crypto operations;
these proofs make no claim about authenticated chain state. See the separate
[`hello-world`](../hello-world) crate for a stateless entrypoint with raw input.

Artifacts are written under `artifacts/apps/`: `wasm/` for a build, `demo/`,
`chess/` or `hashes/` for a run, and `standard/` or `full/` for tests. Reports
record fuel, execution and proving time, proof size and verification results.
Those conformance timings include setup and other work and are not isolated
performance benchmarks. Chess proofs can use several GB of memory; run proof
suites sequentially on smaller machines.

## Native application comparison

The chess SDK guest delegates its payload validation to the local
[`chess-app`](guests/chess-app/src/lib.rs) library. The SP1 RV32 guest compiles that
same library directly. Run `make bench-app` from the repository root for repeated
application-level measurements; see the [benchmark setup](../../benchmarks/sp1-app/README.md).
