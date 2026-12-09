# Native OpenVM application baseline

The shared [`chess-app`](../../examples/apps/guests/chess-app/Cargo.toml) library
is compiled directly from Rust to RV32IM, using OpenVM v2.1.0's build helper and
`nightly-2026-02-28`. No Wasm/rWasm interpreter or transpilation frontend is linked
into the guest. The build helper rejects interpreter dependencies and checks ELF32.

```sh
rustup toolchain install nightly-2026-02-28 --profile minimal --component rust-src
make build-bench-openvm
```

The guest exposes a `BENCH_INPUT` ELF symbol with a bounded input frame and SDK
header length. The benchmark host and independent verifier reconstruct this
symbol's bytes in **committed initial memory**. The code remains unchanged across
inputs. Both sides transpile the expected ELF with OpenVM's RV32I/M/IO transpilers
and derive the executable commitment themselves. This is a benchmark input ABI,
rather than the usual private-hint `openvm::io::read_vec` interface; it matches our
rWasm path's input-binding mechanism without adding an extra guest hash workload.

The prover uses the same pinned backend, `Rv32ImCpuBuilder`, RV32IM configuration,
128-byte register window, 64 public bytes and
`app_params_with_100_bits_security(20)` as our framed rWasm prover. Successful
termination and zero public bytes represent the expected successful empty output.
The verifier checks segments, the expected executable/input commitment, the public
values and their authentication against the final memory root. Receipts contain
no prover-selected verifying key. Trailing bytes are rejected.

```sh
target/release/openvm-app-bench prove artifacts/openvm-app/chess-rv32.elf \
  artifacts/app-comparison-all/inputs/chess-checkmate.json 1024 receipt.bin report.json
target/release/openvm-app-bench verify artifacts/openvm-app/chess-rv32.elf \
  artifacts/app-comparison-all/inputs/chess-checkmate.json 1024 receipt.bin
```

Use the header size derived by `examples/apps/build.py`; `1024` above is the
current pinned SDK's value. Generate contexts with `rwasm-app-bench prepare` or
`make bench-app` rather than crafting an application frame manually.

The native app omits rWasm fuel accounting, bounds/trap machinery and the Wasm SDK
adapter. Its Rust target/compiler also differs from the Wasm build. This controls
the proof backend, but does not isolate stack-versus-register representation as
its only variable. Dynamic instruction counts are execution diagnostics, collected
outside the proving timer. Padded trace cells use the same width/height convention
as our rWasm backend.
