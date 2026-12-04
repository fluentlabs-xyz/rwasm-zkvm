# Initial CPU smoke measurement

`2026-12-04-add-macos-arm64.json` records a single local run of `make demo` on macOS/aarch64 with 18 available hardware threads. It is not a hardware-normalized comparison or a throughput forecast.

This is the historical `f0c0559` smoke result. The current lowerer reuses physical RV32 registers and loads constants from committed main memory, changing executable commitments and instruction counts. Use the [newer matched comparison](2026-12-04-openvm-sp1-cpu.md) for current measurements; regenerate receipts with the current code.

The workload has two i32 parameters and one addition. It returned 42, consumed 4 of 1,000 fuel, and matched the canonical interpreter. The native lowering produced 10 OpenVM instructions, including eight output stores and termination; the canonical module contains 12 rWasm opcodes including initialization.

The captured run measured approximately:

- 828 ms for metering, trace generation and CPU proving, excluding key generation and executable preparation.
- 106 ms for verification, including reconstruction of the expected executable commitment.
- 525,883 bytes for the binary receipt, including public-output authentication and its claim.
- 3,844,952 padded trace cells, summed as each present AIR's total width times padded height.
- 1.49 GB peak process RSS and 1.74 s wall time for the complete demo process, excluding Cargo compilation.

Fixed lookup/range tables dominate this tiny trace. These numbers do not establish scaling behavior, cost per EVM gas, a benefit over interpreter proving, or the issue's proposed 2–5x improvement.

The raw report includes all measured phases, per-AIR dimensions, host information, and a source fingerprint covering the Rust sources, dependency manifests/lockfile, toolchain, fixtures and measurement script. Reproduce with `make demo`; the current run is written under `artifacts/demo/`. Cryptographic proofs and timings can vary between runs.
