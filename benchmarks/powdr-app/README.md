# powdr-wasm application baseline

This integration runs the shared chess library through the upstream
[powdr-wasm WebAssembly extension](https://github.com/powdr-labs/powdr-wasm/tree/7c246ef25945140b629f5f03da6d4ba97977f53c).
It uses the upstream crush compiler and circuits without changing their semantics.
Autoprecompiles, recursion and GPU proving are disabled for this baseline.

Prerequisites are Rust 1.93.1 with `wasm32-unknown-unknown`, a WebAssembly-capable
`clang`, `lld`, and `wat2wasm` (wabt). On Apple Silicon, the build script selects
Homebrew LLVM clang and Rust's bundled Wasm-capable linker when available. The
upstream manifest requests Rust 1.91.1; we explicitly use the repository's installed
1.93.1 for both the host and Wasm guest and record that override.

```sh
make build-bench-powdr
# Or reuse a clean clone at the exact pinned commit:
make build-bench-powdr POWDR_CHECKOUT=/path/to/powdr-wasm
```

`prepare.py` checks the exact upstream commit, preserves unexpected local edits,
and installs `adapter.rs` as a benchmark-only CLI module in that checkout. It adds
`powdr-wasm bench prove|verify` commands and selects one compilation worker in that
mode. Parallel built-in discovery can otherwise assign different function numbers
in fresh processes, changing the executable commitment. Proving still uses the
requested Rayon pool; the compiler algorithms and AIR files remain unchanged. The copied binary and a build fingerprint are saved under
`artifacts/powdr-app/`. All upstream dependencies remain pinned by its own lockfile.

The Wasm guest exposes `bench() -> u32` and `BENCH_INPUT`. The adapter derives the
input symbol's Wasm address from the export/global sections, uses crush's linear
memory relocation, and places the expected input frame/header in committed initial
memory. Thus input and code are authenticated even when a context byte is unused
by chess. Successful execution returns zero, revealed by crush's startup code.
This avoids adding input hashing inside the guest solely for the comparison.

The adapter directly uses `CrushCpuBuilder`, `CrushConfig::with_public_values(64)`
and the upstream fork's `app_params_with_100_bits_security(20)`. It saves the real
unaggregated continuation proof, then independently reconstructs the expected
program/input commitment, verifies segments, checks successful public output and
authenticates it against the final memory root. A fresh process repeats verification.
The MessagePack receipt decoder rejects trailing bytes and oversized receipts.

```sh
artifacts/powdr-app/powdr-wasm bench prove \
  benchmarks/powdr-app/program/target/wasm32-unknown-unknown/release/chess_powdr_wasm.wasm \
  artifacts/app-comparison-all/inputs/chess-checkmate.json 1024 receipt.bin report.json
```

This revision depends on **OpenVM v2.0.0-beta.2-powdr.1**, not our v2.1.0 backend.
Its infinite-register crush circuits, memory configuration, backend revision and
serialization differ. The same nominal security constructor/height is not proof
of identical security. This baseline is the Wasm extension without automatically
generated precompiles; it does not measure powdr's best optimized configuration.
It also omits rWasm fuel/trap instrumentation and the SDK wrapper.

The separate [STF interpreter benchmark](../stf-emulation/powdr/README.md) uses
`prepare.py --stf` and the `bench-stf` CLI. It runs the common Wasm interpreter
with inner app fuel and the full recursive compression pipeline, and stores its
binary/evidence separately from this unaggregated chess baseline.
