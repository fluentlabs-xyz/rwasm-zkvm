# Benchmarks

The [full Fluent STF benchmark](fluent-stf/README.md) runs the production core STF on offline block fixtures, with native application interruption/resume and real compressed OpenVM proofs. It uses the same blocks as the separate native/SP1 suite.

`make bench-app` compares the same chess application through four compilation paths:

| Backend | Guest path | Integration |
|---|---|---|
| `openvm-rwasm` | Rust → SDK Wasm → rWasm → OpenVM v2.1.0 | Native rWasm prover |
| `openvm-native-rv32` | Rust → RV32IM → OpenVM v2.1.0 | [Native OpenVM](openvm-app/README.md) |
| `sp1-native-rv32` | Rust → RV32IM → SP1 v5.2.4 | [Native SP1](sp1-app/README.md) |
| `powdr-wasm` | Rust → Wasm → crush extension | [powdr-wasm](powdr-app/README.md) |

The two OpenVM v2.1.0 paths share the backend revision, circuits and security
profile. powdr-wasm uses its pinned OpenVM fork. Every path runs the same shared
application library and exact input frame; adapters and metering differ. The
[earlier SP1-only comparison](../docs/benchmarks/2026-12-09-native-sp1-chess.md)
remains archived separately.

Install the native OpenVM compiler as described in its integration and the optional
SP1 toolchain as described in its integration. powdr additionally needs LLVM and
wabt. Build before timing; do not run other compilation or proof jobs concurrently.

```sh
make bench-app BENCH_THREADS=8
# Select fewer already-built backends without rebuilding optional toolchains:
python3 benchmarks/scripts/compare-apps.py --backends openvm-rwasm openvm-native-rv32 \
  --output artifacts/openvm-only --threads 8 --warmups 1 --repetitions 3
```

The runner saves samples, receipts, input contexts, archived guest binaries and
source/build fingerprints under `artifacts/app-comparison-all`. It discards one
warmup and takes three samples per case/backend, with fresh prover and verifier
processes. It rejects changed unused input bytes, changed code and trailing receipt
bytes for each backend, plus changed header lengths and non-checkmating moves for
the direct adapters. `--summarize-only` reaggregates saved reports and reruns these
checks with the same binaries and options. Output directories containing a run are
protected from accidental replacement.

The separate interpreter comparison measures two ways to prove the same canonical rWasm programs:

| Backend | Execution being proved | Pinned version | Proof stage |
|---|---|---|---|
| `openvm-native` | Deterministic direct lowering to OpenVM instructions | OpenVM v2.1.0 | App, unaggregated |
| `sp1-interpreter` | Canonical rWasm decoder and interpreter inside an SP1 guest | SP1 v6.0.2 | Core, unaggregated |

SP1 v6.0.2 matches the installed local toolchain; this is not a benchmark of the latest SP1 release. The guest uses Succinct's SHA-256 precompile patch `patch-sha2-0.10.9-sp1-6.0.0`. Both backends use the same pinned rWasm compiler/runtime revision and check result, terminal status, consumed fuel and remaining fuel against canonical execution.

This measures the rWasm proving architecture. It is not a general ranking of OpenVM versus SP1, a native Rust program benchmark, or an EVM/block throughput benchmark.

The separate [native rWasm SP1 fork diagnostic](sp1-native/README.md) tests the dedicated rWasm AIR implementation. It must not be confused with the interpreter baseline above, and its legacy public statement is not yet aligned with this comparison.

## Optimization ablations

`make bench-opt` compares the same chess app with fuel enabled/disabled, register
caching, control-flow register IR, precomputed initialization and memory optimizations, plus native OpenVM.
It uses one warmup and three measured fresh-process samples, authenticates the full
input and checks canonical outcome and complete guest memory before proving.
Each receipt is verified again by a separate process using the same compiler policy.
It also requires changed input/code, trailing receipts and changed fuel-profile
and changed register-IR-policy rejections. Artifacts and exact measured binaries are saved under
`artifacts/optimization-comparison/` before subsequent builds can replace them.

```sh
make bench-opt BENCH_THREADS=8
# Compare the previous lowering, register IR, and native OpenVM on both inputs:
make bench-opt BENCH_THREADS=8 BENCH_ARGS="--output artifacts/register-ir-comparison --profiles optimized,register-ir,metered-optimized,metered-register-ir,native-openvm"
```

Fuel is enabled by default. `--no-fuel` removes instrumentation; it is not an
unlimited-fuel setting. Source-Wasm precomputed initialization is eligible only without fuel;
the other optimizations also apply to metered programs. The separate proved
execution budget remains active. See [optimization details](../docs/architecture/optimizations.md).

## Native CPU measurements

The benchmark clients are a separate `rwasm-benchmarks` workspace crate. The
normal CLI/library build does not require the optional SP1 SDK or toolchain.

```sh
make bench          # serial fresh-process runs, one warmup and three repetitions
make bench-count    # loop/memory/i64/call/bulk-copy instruction counts only
make bench-general  # the same workloads with real proofs
```

`make bench` saves individual samples, verified receipts, binary/source fingerprints,
min/median/max timings and per-process peak RSS under `artifacts/comparison/`.
`make bench-count` and `make bench-general` emit CSV; redirect it to retain samples.
Build first and run measurements without simultaneous compilation or proof suites.

## Optional SP1 comparison


Requires the existing Rust prerequisites, Python 3.7+ on macOS/Linux, and `cargo-prove`/the `succinct` Rust toolchain compatible with SP1 v6.0.2. The SP1 host and guest have separate manifests and committed lockfiles so they do not add SP1 to normal workspace builds.

```sh
cargo build --release --locked -p rwasm-benchmarks --bin rwasm-native-bench
python3 benchmarks/scripts/prepare-sp1-bench.py
cd benchmarks/sp1/program
cargo prove build --locked --output-directory ../../../artifacts/sp1 --elf-name rwasm-interpreter.elf
cd ../../..
cargo build --release --locked --manifest-path benchmarks/sp1/host/Cargo.toml
python3 benchmarks/scripts/compare-zkvms.py \
  --counts 1 32 256 512 --repetitions 3 --warmups 1 --threads 8 \
  --sp1-binary benchmarks/sp1/host/target/release/rwasm-sp1-bench \
  --sp1-elf artifacts/sp1/rwasm-interpreter.elf
```

Omit both SP1 arguments to measure only native scaling. SP1 accepts only the four listed workload sizes: their canonical code hashes are embedded in its guest before execution. Regenerate those identities and rebuild the guest after changing the workload or compiler. Each child process has a 300-second timeout by default. The script runs proofs serially and records individual logs, binary receipts, JSON samples, and `summary.json` under `artifacts/comparison/`. Build everything before measuring; concurrent compilations distort timings.

## Workload and measurements

The workload repeats `local.get 0; local.get 1; i32.add; local.set 0`, then returns local 0. Inputs are `[17, 25]` and the fuel limit is 1,000,000. The result is `17 + 25 × count` with i32 wrapping semantics. The exact WAT file and its SHA-256 are recorded for each size.

For every size, one warmup per backend is discarded and three measured runs are retained. Each run starts a fresh host process. The script sets `RAYON_NUM_THREADS` and `TOKIO_WORKER_THREADS` to the same requested value. This controls those pools; it does not assert identical internal threading across implementations.

- `proving_ms` includes execution/trace generation and cryptographic proving, excluding client initialization and key setup.
- `preparation_ms` is native lowering and executable preparation, reported separately.
- `verification_ms` checks the proof and expected invocation/output. Native verification reconstructs and commits the lowered executable; SP1 verifies the guest key and compares its authenticated journal to the canonical invocation.
- `online_ms` sums preparation, proving and verification. It excludes build, compiler, client/key setup and the extra execution-only correctness pass.
- `wall_ms` and `peak_rss_bytes` cover the complete runner process, including client/key setup and correctness passes. RSS is collected separately for each child with `wait4`, not as a cumulative maximum across all runs.
- `receipt_bytes` measures each backend's serialized receipt container. Native uses Postcard; SP1 uses its SDK serialization. These are not normalized cryptographic proof encodings.
- Native padded trace cells and SP1 guest instruction counts are reported as diagnostic metrics, not equivalent units of work.

The summary includes min/median/max and every raw sample, including discarded warmups, plus source and tested binary/ELF fingerprints. Three runs give a preliminary median and range, not a reliable tail-latency estimate.

## Statement binding and limitations

The native verifier recompiles and lowers the expected canonical invocation, then checks its program and initial-memory commitments. The SP1 guest hashes the supplied canonical module and looks it up in a frozen mapping of module hashes to canonical code identities embedded in its ELF **before** decoding or executing raw rWasm. The build helper derives that mapping from the current native compiler and default resource policy, avoiding a duplicated identity algorithm or runtime pin in the guest. The guest requires the allowlisted entrypoint `main`, commits the matched identity, inputs, fuel and outcome, and the host verifies those public values against its expected compiler artifact. Neither backend accepts an unauthenticated host-computed result.

The pre-execution check matters: rWasm's raw artifact decoder checks encoding, not instruction-target structure. Checking the hash only after executing arbitrary decoded bytecode would expose a trusted-artifact API to an untrusted prover. This SP1 guest is deliberately a benchmark for a fixed set of compiler outputs, not a general-purpose rWasm proving service.

SP1's additional guest work includes decoding/hashing canonical rWasm bytes and interpreter/runtime initialization. This is intentional for an interpreter baseline; do not present the measured gap as the overhead of opcode dispatch alone.

Upstream default proof parameters and assumptions differ. OpenVM uses its production App parameter constructor targeting 100-bit security; SP1 uses its pinned default Core configuration. No testing/mock parameters, recursive aggregation, EVM wrappers, paid network prover, or GPU are used. This comparison is not a proof of equal security or an audit of either integration.

The workload remains small and arithmetic-only, and the native path supports a much narrower language. It does not predict performance for dynamic memory, indirect/nested calls, cryptography, authenticated host state, or Fluent blocks. Further useful baselines are interpreter-on-OpenVM (to isolate instruction architecture) and a current SP1 release on the same production GPU host.

## Saved samples and host metadata

The runner writes `run.json` with its source/binary fingerprints and configuration
before proving. CPU model and physical memory are optional metadata; restricted
hardware queries do not invalidate completed measurements. Supply `--host-cpu`
and `--host-memory-bytes` when those facts have been measured separately.

`--summarize-only` rebuilds the aggregate from saved per-run reports without
rerunning proofs. Use the same counts, backends, repetitions, warmups and thread
settings as `run.json`. It checks sample identities, workload hashes and canonical
outcomes. Keep the raw reports and receipts when archiving or transferring a run.

## Fibonacci over 32-bit words

`make bench-fib32` compares the standalone iterative i32 recurrence on the rWasm
lowerer with register IR off/on, native OpenVM and powdr-wasm. It includes metered
and unmetered profiles plus an initialization ablation, fresh-process verification,
executed instruction counts and negative checks. See [setup](fib32/README.md) and
[recorded results](../docs/benchmarks/2026-12-09-fib32.md).

## Shared-state transaction: native aggregation versus emulation

`make bench-stf-emulation` compares the same A → B → C shared-storage transaction:
native rWasm continuation fragments recursively composed on OpenVM, versus actual
application interpretation and a shared rollback journal inside an SP1 v5.2.4 RV32
guest. Both primary receipts use recursive proving and verify in fresh processes.
The harness checks the complete trace and rejects changed statements and trailing
receipt data. See [setup](stf-emulation/README.md) and
[recorded measurements](../docs/benchmarks/2026-12-10-stf-emulation.md).

## Unified native blocks

`make bench-unified` compares one unified A → B → C transaction with native
per-interruption proof composition and SP1 RV32 emulation, then measures an
eight-transaction unified block. It requires exact normalized trace equality and
fresh-process receipt verification. See [setup](unified/README.md) and
[recorded measurements](../docs/benchmarks/2026-12-10-unified-blocks.md).
