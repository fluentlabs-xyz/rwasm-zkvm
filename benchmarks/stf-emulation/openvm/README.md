# The RV32 interpreter on OpenVM

This guest runs the exact `stf-emulation` Rust library used by the SP1 baseline:
the canonical rWasm interpreter, nested A → B → C execution, shared storage,
rollback, fuel and context checks. Both guests reuse the same module-embedding
build script and canonical module files. The guest accepts only the original
transaction input; it receives no completed trace, response tape or final state.

The output is the same 32-byte commitment as SP1, binding all inputs, the ordered
frame/call trace, fuel and final snapshot. SHA-256 stays software-only, matching
the existing SP1 guest. OpenVM enables only RV32I, RV32M and I/O; no SHA extension.

```sh
RUSTC_WRAPPER= make build-stf-openvm-emulation
RUSTC_WRAPPER= make bench-interpreters SP1_STF_TARGET_DIR=/path/to/sp1/cache
# A quick single-sample comparison:
RUSTC_WRAPPER= make bench-interpreters SP1_STF_TARGET_DIR=/path/to/sp1/cache BENCH_ARGS='--samples 1'
```

The comparison includes native context switches on OpenVM and the same interpreter
compiled to rWasm, SP1 RV32 and OpenVM RV32, plus wasmi executing the original
Wasm on powdr-wasm (its distinct fuel is reported separately). Add `BENCH_ARGS=--software-control` for
a native software-SHA control. That control uses the same OpenVM opcode/AIR and 100-bit App profile
as the OpenVM interpreter. Native block statements additionally bind block identity
and transaction order, so equal application work does not mean identical circuits.
Guest compilers, input I/O and proof systems differ between the two RV32 backends.

All builds finish before timing. Defaults are three fresh sequential CPU samples,
eight workers, setup/key generation excluded, and complete compressed recursive
proof pipelines. Each receipt verifies in a fresh process. Execution-only counts
are collected separately and are never reported as proofs. All four interpreter
verifiers must reject changed transaction/caller/output expectations, appended
proof bytes and a modified proof byte.

Results, complete receipts, copied ELFs, source snapshots, binary hashes and logs
are saved under ignored `artifacts/stf-emulation/`. The guest has its own lockfile
and uses the pinned OpenVM guest toolchain. It builds only `core` and `alloc` for
its `no_std` target. A build-scoped compiler wrapper removes hashbrown's duplicate
`alloc` extern alias from nightly `build-std`; it retains the real allocator and
changes no interpreter or dependency source. All other compiler arguments and
the SDK's target, linker and atomic lowering flags stay unchanged.
