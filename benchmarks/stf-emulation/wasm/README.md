# rWasm interpreter inside rWasm

This guest compiles the same `stf-emulation::execute` used by the SP1 and OpenVM
RV32 guests to `wasm32-unknown-unknown`. The normal canonical compiler reduces it
to rWasm; the native lowerer produces its OpenVM executable. It interprets the
embedded A → B → C rWasm modules, including shared storage, fuel accounting and
nested rollback. It receives only the original invocation and snapshot, never a
completed call tape, app outcome or final state.

The approved outer interpreter has fuel metering disabled, as do the RV32 system
programs. Inner app fuel remains enabled and part of the common `Output::digest()`.
The standard stack cache, memory optimizations and initialization policy stay
enabled. Register IR retains its production default (disabled). The guest uses
software SHA-256, matching the two RV32 interpreter guests. It has a real Wasm heap
allocator; no host execution fallback or hardcoded result is used.

The host compiles the approved Wasm with the expected input in committed initial
memory, then calls the ordinary `Sdk::prove` recursive compression pipeline.
The standalone SDK ABI publishes 64 bytes: execution/fuel/exit status, length and
Keccak-256 of the output. The 32-byte output is the identical canonical STF digest
used by both RV32 guests. The verifier rebuilds the executable/baseline from the
approved guest and invocation, verifies the compressed proof, and checks all 64
public bytes against the expected successful output. It does not replay the apps.

```sh
RUSTC_WRAPPER= make build-stf-rwasm-emulation
RAYON_NUM_THREADS=8 target/release/stf-rwasm-emulation-host execute \
  artifacts/stf-emulation/emulation.wasm artifacts/stf-emulation/fixture
RAYON_NUM_THREADS=8 target/release/stf-rwasm-emulation-host prove \
  artifacts/stf-emulation/emulation.wasm artifacts/stf-emulation/fixture
RAYON_NUM_THREADS=8 target/release/stf-rwasm-emulation-host verify \
  artifacts/stf-emulation/emulation.wasm artifacts/stf-emulation/fixture
```

The optional `wasmi` feature executes original Wasm for the powdr row; its fuel
schedule and expected digest differ from the canonical rWasm cases.

The guest has its own committed lockfile and reuses the two RV32 guests' exact
canonical-module embedding/checksum build script. The host inherits root pins.
`make bench-interpreters` measures all five architectures sequentially, including
the [powdr Wasm interpreter](../powdr/README.md), verifies
each receipt in a fresh process, and rejects altered transaction IDs, callers,
output expectations, proof bytes and appended bytes on all four interpreter paths. Add
`BENCH_ARGS=--software-control` to include the native software-SHA control.
