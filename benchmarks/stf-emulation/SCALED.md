# Larger A → B → C cases

One fixed Wasm/rWasm app catalog runs all cases. Only original input bytes and the
initial snapshot change; each proof covers one transaction and three app frames.

| Case | Mix rounds per frame | Total mix rounds | Storage slots | Storage reads/writes | `_exec` interruptions |
|---|---:|---:|---:|---:|---:|
| Small control | 0 | 0 | 1 | 4 / 4 | 10 |
| Compute | 1,024 | 3,072 | 1 | 4 / 4 | 10 |
| Storage | 128 | 384 | 32 | 128 / 128 | 258 |

Each mix round uses wrapping 32-bit multiply/add, rotate and XOR. A computes a seed
and writes every slot; B checks A's values, computes its seed and updates every slot;
C checks B's values, computes a third seed, writes every slot and reverts. B checks
that **all** C writes rolled back, combines its seed with C's returned result and
updates every slot. A verifies all final values and returns A/B/C seeds, the final
value and workload parameters. No expected result enters a proving guest.

The fixture generator and tests compare complete native/canonical traces and final
snapshots, check Wasmi application equivalence with only engine fuel fields
normalized, and compare all arithmetic/storage outputs with an independent Rust
reference. Each proof still commits its complete, unmodified engine fuel accounting.
Every case has a 20-million top-level fuel budget; all other policies stay fixed.
The generic control includes the same app code as larger cases, so static interpreter
program tables are shared rather than changing the guest executable between cases.

```sh
RUSTC_WRAPPER= make bench-scaled \
  SP1_STF_TARGET_DIR=/path/to/sp1/cache POWDR_CHECKOUT=/path/to/powdr-wasm \
  BENCH_ARGS='--output artifacts/stf-emulation/scaled-results-local'
```

All guests build **before** measurement. The default is three sequential CPU samples
per backend/case, eight workers, full compressed recursive proof plus verification,
and separate execution diagnostics. Every receipt verifies in a fresh process;
each case rejects altered caller, transaction, output and proof expectations on all
four interpreter paths, plus changed workload input on the native verifier.

For separate build and run phases, use `make build-bench-scaled`, then
`python3 benchmarks/stf-emulation/scaled.py run` with `--samples`, `--threads`,
`--cases small compute storage`, `--sp1-target-dir` and a fresh `--output` directory.
`STF_EMULATION_FIXTURE` selects module embedding at build time; the build verifies
that all cases use identical module bytes. `STF_EMULATION_OUTPUT` isolates RV32
ELFs from the original small fixture. Existing benchmark fixtures/receipts stay intact.

Use `--resume` with the same output directory to finish an interrupted run. Verified
samples are retained; changed input fixtures or guest executables are rejected.
Each resumed generation archives its source and host-binary fingerprints separately.
The powdr adapter caps segment trace height at 2^20, matching its selected App
parameters; larger execution traces are capacity-segmented under the same circuit
profile rather than requiring a taller proof layout.

The native and rWasm interpreter policies retain canonical rWasm fuel. Wasmi executes
the original Wasm with its own fuel schedule, including validation/translation inside
the proving VM. Native uses SHA acceleration; interpreter paths use software SHA.
powdr uses its pinned older OpenVM fork. See [the backend notes](powdr/README.md).
