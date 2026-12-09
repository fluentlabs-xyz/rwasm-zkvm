# A → B → C continuation comparison

```sh
RUSTC_WRAPPER= make bench-continuations
```

Uses the [shared-state fixture](../../examples/shared-state): A writes 1, B writes 2,
C writes 3 and reverts, B writes 4, and A returns 4. Both proof modes must agree on
all requests, responses, fuel, outcomes and final state. The continuation mode cuts
at all ten `_exec` calls and retains thirteen logical fragments.

The harness uses production 100-bit OpenVM parameters, default resource limits,
fuel metering and eight Rayon workers. It runs three samples per mode, sequentially
in fresh processes, alternating order. Each receipt is verified in a separate fresh
process. Compilation is outside the timers; constructor/keygen time is reported
separately from the full `prove()` API. The proving timer includes the host's built-in
proof validation and recursive STF proof construction.

Results under `artifacts/stf/benchmarks/` include all samples, stage metrics, machine
and source hashes, raw proofs, matching kernel ELFs and verification logs. To change
the sample count, worker count or output directory:

```sh
RUSTC_WRAPPER= make bench-continuations BENCH_ARGS="--samples 1 --threads 8 --output /tmp/abc-benchmark"
```

The output directory must be empty. Compare medians from the same run; per-stage
timers have different coverage in the two implementations. The external prove API
timer is the matched latency measure.
