# Control-flow register IR

The compiler now has a register IR with stack-height analysis, liveness, interference
coloring and register values across branches and loops. It preserves canonical
rWasm semantics on the existing RV32 circuits. **This pass did not produce a useful
chess proving speedup, so it is opt-in; the previous lowerer remains the default.**

Measured 2026-12-09 on Apple M5 Max / 48 GiB / CPU, eight requested workers. Each
case/profile had one warmup and three measured fresh-process samples, run serially
without concurrent builds or proof jobs. All 40 real unaggregated proofs verified
again in independent processes. All 23 rejection checks passed.

## Proving and verification

| Input | Profile | Prove median | Prove min-max | Verify median | Peak RSS |
|---|---|---:|---:|---:|---:|
| Qf7 | Previous, unmetered | 4.257 s | 4.250-4.290 s | 2.437 s | 6.35 GB |
| Qf7 | Register IR, unmetered | 4.398 s | 4.188-4.470 s | 2.616 s | 6.35 GB |
| Qf7 | Previous, metered | 10.269 s | 10.103-10.577 s | 2.469 s | 10.76 GB |
| Qf7 | Register IR, metered | 10.809 s | 9.806-11.145 s | 2.583 s | 10.50 GB |
| Qf7 | Native Rust/OpenVM RV32 | 1.138 s | 1.105-1.333 s | 0.260 s | 2.30 GB |
| Qh4 | Previous, unmetered | 4.645 s | 4.595-4.752 s | 2.640 s | 6.35 GB |
| Qh4 | Register IR, unmetered | 4.596 s | 4.514-4.614 s | 2.739 s | 6.35 GB |
| Qh4 | Previous, metered | 11.025 s | 10.892-11.093 s | 2.700 s | 10.77 GB |
| Qh4 | Register IR, metered | 11.112 s | 10.780-11.320 s | 2.789 s | 10.57 GB |
| Qh4 | Native Rust/OpenVM RV32 | 1.242 s | 1.182-1.244 s | 0.266 s | 2.27 GB |

The unmetered Qf7 median rose from 4.257 to 4.398 seconds; Qh4 changed from 4.645 to
4.596 seconds. Metered medians also did not improve. These three-sample runs do not
establish a general performance ranking or a reliable tail-latency estimate. The
native reference remains much faster.

## What changed in the trace

| Input | Profile | Static instructions | Padded trace cells | IR nodes / regions |
|---|---|---:|---:|---:|
| Qf7 | Previous, unmetered | 155,007 | 12,629,268 | 0 / 0 |
| Qf7 | Register IR, unmetered | 155,119 | 12,481,812 | 14100 / 162 |
| Qf7 | Previous, metered | 172,920 | 90,178,895 | 0 / 0 |
| Qf7 | Register IR, metered | 172,995 | 90,031,439 | 15902 / 163 |
| Qf7 | Native Rust/OpenVM RV32 | 13,633 | 5,565,900 | -  |
| Qh4 | Previous, unmetered | 155,007 | 12,616,884 | 0 / 0 |
| Qh4 | Register IR, unmetered | 155,119 | 12,469,428 | 14100 / 162 |
| Qh4 | Previous, metered | 172,920 | 90,166,511 | 0 / 0 |
| Qh4 | Register IR, metered | 172,995 | 90,019,055 | 15902 / 163 |
| Qh4 | Native Rust/OpenVM RV32 | 13,633 | 5,257,452 | -  |

The unmetered IR path covers 14,100 canonical instructions across 162 regions.
Its generated program is 155,119 instructions, versus 155,007 for the previous
lowerer. Both pad to 262,144 program rows. Padded cells fall by 147,456 (about
1.2% unmetered), entirely in the Jal/LUI table. The other circuit heights remain
the same. There is no program-table-height reduction or demonstrated chess
proving win from this change. Static instruction count is not executed work.

The compiler retains the existing alias cache on straight-line regions. CFG
regions use a fixed stack anchor, merge slot values through consistent register
assignments, and materialize modified live stack slots at opaque boundaries.
Calls, recursion, syscalls and wide snippets retain their native stack path.
This pass still has the stock RV32 register bank and 32-bit circuits; frame-relative
virtual registers and native 64-bit circuits are separate changes. See the
[IR design and policy](../architecture/optimizations.md#control-flow-register-ir).

## Statement, checks and provenance

All profiles run the same shared chess library and frame, requiring successful
empty application output. The rWasm profiles use the same Wasm. Every rWasm sample matched the canonical interpreter's full
outcome and complete guest memory. Metered profiles additionally prove canonical
fuel; unmetered profiles make no fuel claim. The separate canonical instruction
budget, bounds/trap behavior, memory limits and output authentication remain active.
Native Rust uses the existing committed-frame input adapter and omits the SDK wrapper.

The comparison changes only `register_ir` within each metered/unmetered pair. All
other optimization switches are explicitly enabled. All paths use the same OpenVM
v2.1.0 RV32IM CPU circuits and `app_params_with_100_bits_security(20)`. Proving
includes trace generation and cryptographic proving, excluding compilation, setup,
preparation and verification. Complete process costs and raw samples are retained.

Each of the five profiles rejected changed code, changed unused input and trailing
receipt bytes. All four rWasm profiles also rejected changed fuel mode and changed
IR policy. Repository tests cover loops, joins, switches, recursive calls, aliases,
register pressure, full memory/trap outcomes, exact fuel/service-budget boundaries
and real proofs that reject changed input/code/compiler policy.

After the measurement, the sole compiler-policy change was making `register_ir`
default to false, with a test for that default. Every measured profile explicitly
specifies the flag, so the measured allocation policy is unchanged. The exact
measured source snapshot, binaries, receipts, options and logs are archived under
`artifacts/register-ir-comparison-final/`, including `code/source/` matching the
recorded source hashes. Earlier exploratory runs were excluded. Regenerate older
receipts with the current compiler identity (`rwasm-openvm/code/v4`).

## Reproduction

```sh
make bench-opt BENCH_THREADS=8 BENCH_ARGS="--output artifacts/register-ir-comparison-final --profiles optimized,register-ir,metered-optimized,metered-register-ir,native-openvm"
```

To opt into the IR outside the benchmark, pass `--compiler-options options.json`
containing `{"register_ir": true}` on both prove and verify. Fuel stays enabled by
default; `--no-fuel` is independent of this option.

[Raw samples and summary](2026-12-09-register-ir.json).
