# Fibonacci over 32-bit words

`fib.wat` contains the iterative i32 recurrence shared by rWasm and powdr. The
`openvm/` crate contains the equivalent native Rust u32 implementation. Both return
F(n) modulo 2^32, with F(0)=0 and F(1)=1. No application arithmetic uses i64.

```sh
make build-bench-powdr
make bench-fib32 BENCH_THREADS=8
# Custom sizes or a subset of profiles:
make bench-fib32 BENCH_ARGS="--output artifacts/my-fib32 --sizes 1000,10000 --backends rwasm-metered,rwasm-ir-metered,openvm-native-rv32"
```

The powdr prerequisite builds its pinned upstream CLI; it can be omitted when that
backend is excluded. Native OpenVM requires the same pinned guest toolchain as the
native chess benchmark. The builder uses the guest's separate committed lockfile.

The default comparison runs eight profiles: metered/unmetered rWasm with register
IR off/on, two unmetered profiles with runtime initialization, native OpenVM and
powdr-wasm without autoprecompiles. Each gets one warmup and three measured samples
at n=1,000 and n=10,000. Each actual proof is saved and verified by a fresh process;
changed inputs/code/compiler policies and invalid result claims are rejected.
Existing output directories are preserved; select a new `--output` to repeat a run.

The independent host oracle uses fast doubling, while every guest uses the linear
recurrence. Runtime inputs prevent constant folding. Native/powdr assert the result
against a committed u32 claim; rWasm publishes the authenticated result directly.
Their adapters and public-value capacities differ. Reported proving excludes
reference/count diagnostics, compilation, setup, preparation and verification.

[Recorded results and timing boundaries](../../docs/benchmarks/2026-12-09-fib32.md).
