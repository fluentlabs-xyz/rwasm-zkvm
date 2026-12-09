# Same chess application: OpenVM/rWasm versus native SP1 RV32

Measured 2026-12-09 on Apple M5 Max, 48 GiB physical RAM, macOS/arm64, eight
requested Rayon/Tokio workers. Builds and conformance checks completed before
serial measurements. Every repetition used a fresh host process; each serialized
receipt was verified again in a separate process. One warmup per backend/input
was discarded, then three runs were measured. All 16 proofs verified.

## Proving time

| Chess input | Ours: Wasm/rWasm/OpenVM | Native SP1 RV32 |
|---|---:|---:|
| Qf7 checkmate | 9.942 s | 10.195 s |
| Fool’s mate (Qh4) | 9.884 s | 10.489 s |

This pilot shows similar proving times for these two successful chess inputs.
The measured median advantage for OpenVM is small (about 3–6%); three runs on one
machine do not justify a broad claim that it is faster than native SP1.

## Other costs

| Input | Backend | Verification | Preparation + proof + verification | Whole prover process | Peak RSS | Receipt |
|---|---|---:|---:|---:|---:|---:|
| Qf7 checkmate | openvm-rwasm | 2.351 s | 12.500 s | 12.632 s | 10.81 GB | 1.80 MB |
| Qf7 checkmate | sp1-native-rv32 | 0.146 s | 10.340 s | 13.751 s | 8.79 GB | 2.89 MB |
| Fool’s mate (Qh4) | openvm-rwasm | 2.382 s | 12.478 s | 12.614 s | 10.87 GB | 1.80 MB |
| Fool’s mate (Qh4) | sp1-native-rv32 | 0.147 s | 10.636 s | 14.036 s | 8.83 GB | 2.89 MB |

SP1's in-process cryptographic verification is faster and its prover process uses
less RAM in these measurements. Its client initialization and key setup add to
whole-process wall time. The same costs appear again in a fresh verifier process:

| Input | Backend | Fresh verifier wall time | Fresh verifier peak RSS |
|---|---|---:|---:|
| Qf7 checkmate | openvm-rwasm | 2.388 s | 5.12 GB |
| Qf7 checkmate | sp1-native-rv32 | 2.703 s | 1.72 GB |
| Fool’s mate (Qh4) | openvm-rwasm | 2.447 s | 5.11 GB |
| Fool’s mate (Qh4) | sp1-native-rv32 | 2.727 s | 1.71 GB |

Verification timers exclude client initialization/key setup; fresh-verifier wall
time includes them, receipt loading and invocation checks. Proving excludes
compilation, setup, preparation, execution-only checks and verification. Whole
prover process time/RSS include these phases; guest/Cargo compilation is excluded.
GB and MB use decimal units. Raw samples include min/median/max and per-AIR metrics.

## Shared application and inputs

The shared [`chess-app`](../../examples/apps/guests/chess-app/src/lib.rs) crate
contains the Solidity ABI decoder and the original Shakmaty checkmate algorithm.
The Wasm SDK entrypoint and the SP1 RISC-V guest call that exact library.
Shakmaty is pinned to `8ca641170c18cd5f9cada9471448110ec20e4911`; the codec/SDK is
pinned to `ed76f418dfe3dafc77403e3e7a7132627aac2ae7`.

Both backends receive the same framed ABI payload, with a 1,024-byte SDK header
read from pinned SDK metadata. Both inputs are successful mate validations and
produce exit code 0 and empty application output. SP1 publicly commits the full
input, header length and outcome; OpenVM authenticates expected context and outcome
through its program, initial-memory commitments and frame public-value format.
The state selector is 0, return data empty and output limit 4 KiB.

The native SP1 ELF is checked to be **ELF32/RV32IM**. Its dependency graph is
checked to contain no rWasm, Wasmtime or Wasmi runtime. It uses standard upstream
SP1 v5.2.4, not the dedicated rWasm AIR fork. The installed Succinct compiler used
here reports `rustc 1.93.0-dev`; Wasm compilation used Rust 1.93.1.

## Statement and configuration differences

- OpenVM v2.1.0 uses production App parameters; SP1 v5.2.4 uses its standard CPU Core
  prover. Both are unaggregated. Their cryptographic assumptions and parameters
  have not been normalized to an equal-security comparison.
- OpenVM runs metered Wasm/rWasm with fuel limit 100,000,000. The native Rust SP1
  application has no rWasm fuel instrumentation. Native SP1's cycle counts are
  231,890 for Qf7 and 224,506 for Qh4; they are not rWasm instruction/fuel counts.
- Code and successful public application input/output are authenticated by both
  backends. Public-value formats differ: SP1 exposes the frame directly; OpenVM
  uses its fixed frame-commitment/outcome format.
- These are successful application runs. SP1 guest panic behavior is not equivalent
  to a proved rWasm trap. A legal non-mating move was checked separately and
  rejected by SP1 execution without generating a proof. The existing Wasm suite
  still passes 14 execution cases, including malformed input, error returns and fuel.
- The OpenVM benchmark also compares complete guest memory with the canonical
  interpreter. Raw memory layouts across the two compilers are not compared.
- No GPU, mock/test parameters, recursive aggregation, settlement wrapper, paid
  prover service, authenticated chain state or general zkVM ranking is involved.

## Adversarial verification

Both backends rejected a changed unused input byte, a changed expected program and
trailing receipt bytes. The SP1 verifier also rejected a changed header length.
The Wasm code probe changes a data literal while preserving a valid module; the
SP1 code probe changes an immediate of a valid instruction in an executable ELF
section. All seven negative checks completed successfully after the timing run.

## Reproduce and raw data

```sh
make bench-app BENCH_THREADS=8 BENCH_ARGS="--warmups 1 --repetitions 3"
```

See [setup and adapters](../../benchmarks/sp1-app/README.md). The runner journals
source hashes, dependency manifest/lockfile hashes and binary/ELF/Wasm fingerprints
before proving. Receipts, contexts, logs and individual reports are retained under
`artifacts/app-comparison/`. The [raw summary](2026-12-09-native-sp1-chess.json)
contains all warmups/samples, outcomes, full timing ranges and negative-check flags.

The [SP1 v6 interpreter microbenchmark](2026-12-09-openvm-sp1-cpu.md) is a different
workload and integration. Its 12.5–18.5× ratios do not describe this native-app run.
