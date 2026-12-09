# Same application: rWasm/OpenVM versus native SP1 RV32

This baseline compiles the chess application directly into a standard SP1 RISC-V
guest. It contains no Wasm/rWasm interpreter and does not use the custom rWasm AIR
fork. The Wasm and RISC-V entrypoints call the same
[`chess-app` library](../../examples/apps/guests/chess-app/src/lib.rs), including
Solidity ABI decoding, Shakmaty FEN/SAN parsing, move application and checkmate validation.

| Backend | Application pipeline | Version | Proof |
|---|---|---|---|
| `openvm-rwasm` | Rust → Wasm → canonical rWasm → native OpenVM instructions | OpenVM v2.1.0 | CPU App, unaggregated |
| `sp1-native-rv32` | Rust → RV32IM ELF → standard SP1 | SP1 v5.2.4 | CPU Core, unaggregated |

SP1 v5.2.4 is pinned for the requested RV32 baseline. The existing SP1 v6 interpreter
benchmark uses RV64 and answers a different question. Results for different SP1
versions or execution architectures must remain labeled separately.

## Build and run

Requires the normal Rust/Wasm prerequisites and a Succinct Rust toolchain with
`riscv32im-succinct-zkvm-elf` standard libraries. A v5 toolchain can be installed
with `sp1up -v 5.2.4`. The build helper uses the pinned `sp1-build` v5 API; it does
not depend on the installed `cargo-prove` CLI version or replace the global toolchain.
The current toolchain must support the shared app's dependencies (Rust 1.88+).

From the repository root:

```sh
make bench-app
# Same defaults, explicitly:
make bench-app BENCH_THREADS=8 BENCH_ARGS="--warmups 1 --repetitions 3"
```

`make bench-app` now includes native OpenVM and powdr-wasm as well; see the
[comparison overview](../README.md) for prerequisites and backend selection.
`make build-bench-app` builds without running the measurements. Host and RISC-V
guest dependencies have separate committed lockfiles and stay outside normal
workspace builds. The builder rejects an ELF64 output and checks that the native
guest dependency graph contains no rWasm, Wasmtime or Wasmi runtime.

The comparison runner starts a fresh process for every proof and verifies each
serialized receipt in another process. It runs both successful mate scenarios,
with one discarded warmup and three measured repetitions per backend by default.
Compilation finishes before measurement; do not run other proof suites or builds
at the same time.

Artifacts are written under `artifacts/app-comparison-all/`: input contexts, workloads,
receipts, per-run reports/logs, `run.json` with fingerprints, and `summary.json`.
The native ELF is stored at `artifacts/sp1-app/chess-rv32.elf`.

## Application statement

Both backends receive the exact same public frame bytes. They parse the same ABI
payload after the SDK context header, evaluate the same chess code, and authenticate
successful exit code 0 with empty application output. The header length comes
from the pinned SDK build metadata. SP1 commits it alongside the full frame and
application output, and its verifier checks the complete public-values encoding.
The OpenVM verifier reconstructs the expected Wasm program and invocation.

The stateless context is fixed to state 0, empty return data and a 4 KiB output
limit. These apps do not read chain fields or storage. The comparison proves
successful application executions; it does not establish equivalent handling of
arbitrary Wasm traps or SP1 guest panics. A non-mating move was separately checked
to fail native SP1 execution without generating a proof.

OpenVM also enforces 100,000,000 units of canonical rWasm fuel. The directly compiled
SP1 Rust program has no rWasm metering. This measures application-level cost,
including the cost of supporting the Wasm execution model. It is not an equivalence
claim about the two VMs' instruction, fuel, memory or syscall semantics.

After generating the samples, the runner requires rejection of modified input,
changed code and trailing receipt bytes on both backends. It also rejects a changed
SP1 header length. The code test changes a valid instruction in the ELF executable
section, preserving a valid RV32 file, and changes a data literal in the Wasm.

## Measurements

Proving, preparation, key generation, execution-only checks and verification are
reported separately. The proving timer includes trace generation and cryptographic
proving. Whole-process wall time/RSS include setup, extra execution checks and an
in-process verification. Fresh-process verification wall time/RSS are separate fields.
OpenVM execution is also compared with the canonical interpreter and complete
guest memory; memory layouts are not compared across different compilers.

Proof stages, default parameters, public-value encodings and cryptographic
assumptions differ. SP1 publishes the full input frame/header/output; OpenVM uses
its frame commitments and public-outcome format. These differences are part of the
measured integrations. Neither CPU baseline uses mock parameters, recursive
aggregation, a settlement wrapper, a GPU or a paid network prover.

For a saved run, `--summarize-only` aggregates existing samples and reruns the
adversarial verification checks without regenerating proofs. Keep the same
repetition, warmup and worker arguments as `run.json`. Hardware metadata is optional;
`--host-cpu` and `--host-memory-bytes` can record separately measured values.
