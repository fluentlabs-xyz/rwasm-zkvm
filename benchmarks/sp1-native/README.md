# Native rWasm SP1 fork diagnostic

This is a separate baseline from `benchmarks/sp1/`, which runs the rWasm 0.7.3 interpreter inside SP1 v6.0.2. The [native fork](https://github.com/fluentlabs-xyz/rwasm-sp1-zkvm/tree/6582b0c32b65f4f94a96158a6b15097dabd2eb3b) has dedicated rWasm execution AIRs and pins rWasm 0.3.2. Its default branch is `change-executor-to-rwasm-native`; the similarly named old local `dev` checkout is not this baseline.

The adapter uses the fork's `CpuProver`, `RwasmAir`, shape configuration and `prove_core`, followed by a mandatory machine verification. No circuits, dependencies or proof parameters are patched. It builds without the optional `debug` constraint checker and without `sys`/GPU features. The fork's committed lockfile supplies all dependency pins; the harness checks the exact revision and refuses tracked modifications.

## Reproduce

Requires Rust 1.93.1, Python 3.7+ on macOS/Linux, Git and WABT's `wat2wasm`. Run from the root of this repository. The fork has substantial transitive runtime dependencies, including Fluentbase, Wasmtime and Solana; the initial build downloads and compiles these.

```sh
git clone https://github.com/fluentlabs-xyz/rwasm-sp1-zkvm.git /tmp/rwasm-sp1-native
git -C /tmp/rwasm-sp1-native checkout --detach 6582b0c32b65f4f94a96158a6b15097dabd2eb3b
mkdir -p /tmp/rwasm-sp1-native/crates/rwasm/machine/examples
cp benchmarks/sp1-native/native_bench.rs benchmarks/sp1-native/upstream_smoke.rs /tmp/rwasm-sp1-native/crates/rwasm/machine/examples/
cargo +1.93.1 build --release --locked \
  --manifest-path /tmp/rwasm-sp1-native/Cargo.toml \
  -p rwasm-machine --no-default-features \
  --example native_bench --example upstream_smoke
python3 benchmarks/scripts/compare-sp1-native.py \
  --checkout /tmp/rwasm-sp1-native \
  --counts 1 32 256 512 --threads 8 --repetitions 1 --warmups 0
```

Use a fresh checkout or a dedicated worktree, preserving existing local work. The copied examples are the only additions to the fork. Build before measuring. Successful timing runs should use `--repetitions 3 --warmups 1`; one attempt per case is sufficient for the recorded bring-up failures. Default per-child timeout is 300 seconds. A zero harness exit means the diagnostic report was written; inspect `proof_verified` and `verified_measured_samples` for success. Failures never contribute performance medians.

## Statements and controls

The harness first calls the upstream `run_test` helper on its unchanged `build_elf()` and `simple_program()` examples. These test whether native machine proofs work independently of the workload adapter.

The recurrence is `a = a + b`, repeated N times with `a = 17, b = 25`, matching the arithmetic of the OpenVM/SP1 interpreter workload. Three probes separate integration boundaries:

- `raw` constructs legacy rWasm opcodes directly: two initial constants, then `LocalGet(2); LocalGet(2); I32Add; LocalSet(2)` per iteration and a final `LocalGet(2)`. It checks the final executor stack value before proving. It deliberately does not use the current 0.7.3 module decoder or claim compiler equivalence.
- `compiled` uses the pinned legacy compiler with fuel instrumentation disabled. Its no-argument Wasm wrapper initializes two locals with the constants, because the fork's prover creates an empty initial stack at pc=0.
- `fueled` uses the same wrapper with legacy compiler fuel instrumentation enabled. This tests opcode compatibility; it does not establish equivalence to the current runtime's fuel accounting.

The diagnostic has hardcoded inputs and checks its result in the host. It does **not** add a public result/fuel journal or claim that this check authenticates the result to a remote verifier. In contrast, the main comparison verifies the expected public invocation, result, trap and fuel on both backends. A successful diagnostic would still require statement alignment before quoting a relative speedup.

JSON records phase progress, verification status, exact binary/source/lockfile hashes, results, logs and per-child RSS/wall time. `proving_ms` in a failed sample is time spent generating an **unverified** proof, not valid proof performance. Full logs, generated WAT/Wasm and successful binary proofs remain under ignored `artifacts/`.
