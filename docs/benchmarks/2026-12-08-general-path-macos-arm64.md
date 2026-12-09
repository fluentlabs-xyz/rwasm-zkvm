# General-path measurements: loops, memory, i64, calls and bulk copies

Measured on 2026-12-08 on an Apple M5 Max, 48 GiB RAM, macOS/arm64, Rust 1.93.1, eight Rayon threads, CPU proving with OpenVM's App parameters at trace height 2^20. Every row is one run of `examples/general_bench.rs`; each proof was verified and its outcome compared with the canonical interpreter. These are single samples on one machine. They are not a comparison with another prover.

The [addition-chain comparison](2026-12-04-openvm-sp1-cpu.md) measures only the straight-line path, where stack slots are register aliases and one canonical instruction is about one native instruction. Any program with a branch, a loop, a call, a global or a table takes the general path measured here, which keeps the operand stack in authenticated memory.

## Cost per canonical instruction

`execution_counts` runs the lowered program without proving and reports the canonical and native instructions it executes.

| Workload | Canonical instructions per iteration | Native per iteration, before | Native per iteration, now | Native per canonical, now |
|---|---:|---:|---:|---:|
| `arith-loop` (add, xor, rotl, counter) | 14 | 209 | 83 | 5.9 |
| `memory-loop` (aligned i32 load and store) | 22 | 385 | 150 | 6.8 |
| `i64-loop` (i64 add, mul, xor through snippets) | 49 | 696 | 302 | 6.2 |
| `call-loop` (one internal call) | 23 | 293 | 126 | 5.5 |
| `copy-and-fill` (per byte copied and filled) | n/a | 12.0 | 1.3 | n/a |

"Before" is commit `03baf55`, measured the same way on the same machine. The reductions come from immediate operands, stack bounds kept in registers so that each check is one branch, operands popped with one check, locals addressed through the load/store displacement, return addresses as constants, a three-instruction fuel charge, one instruction of budget accounting per canonical instruction, word accesses for aligned loads and stores, and word-wise bulk copies. The operand stack still lives in memory: removing those loads and stores needs the stack-elimination work tracked separately.

## Proving

| Workload | n | Canonical executed | Native executed | Proving | Verification | Segments | Receipt |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arith-loop` | 1,000 | 14,013 | 83,099 | 3.6 s | 2.1 s | 1 | 0.59 MB |
| `arith-loop` | 10,000 | 140,013 | 830,099 | 8.1 s | 2.1 s | 1 | 1.23 MB |
| `arith-loop` | 40,000 | 560,013 | 3,320,099 | 20.8 s | 2.3 s | 2 | 3.19 MB |
| `memory-loop` | 1,000 | 22,025 | 150,195 | 4.2 s | 2.2 s | 1 | 0.67 MB |
| `memory-loop` | 10,000 | 220,025 | 1,500,195 | 12.2 s | 2.2 s | 1 | 1.55 MB |
| `memory-loop` | 40,000 | 880,025 | 6,000,195 | 39.0 s | 2.3 s | 3 | 5.48 MB |
| `i64-loop` | 1,000 | 49,033 | 302,210 | 5.3 s | 2.2 s | 1 | 0.79 MB |
| `i64-loop` | 10,000 | 490,033 | 3,020,210 | 21.2 s | 2.2 s | 2 | 2.98 MB |
| `i64-loop` | 40,000 | 1,960,033 | 12,080,210 | 69.3 s | 2.4 s | 6 | 10.20 MB |
| `call-loop` | 1,000 | 23,013 | 126,099 | 3.8 s | 2.2 s | 1 | 0.62 MB |
| `call-loop` | 10,000 | 230,013 | 1,260,099 | 12.4 s | 2.2 s | 1 | 1.57 MB |
| `call-loop` | 40,000 | 920,013 | 5,040,099 | 32.4 s | 2.3 s | 3 | 4.76 MB |
| `copy-and-fill` | 1,024 bytes | 42 | 1,699 | 3.3 s | 2.2 s | 1 | 0.53 MB |
| `copy-and-fill` | 16,384 bytes | 42 | 21,859 | 3.5 s | 2.2 s | 1 | 0.56 MB |
| `copy-and-fill` | 65,536 bytes | 42 | 86,371 | 4.0 s | 2.2 s | 1 | 0.65 MB |

At the largest sizes this is about 27,000 canonical instructions per second for `arith-loop` and about 23,000 for `memory-loop`. A fixed cost of roughly three seconds of proving and two seconds of verification dominates small executions.

The same workloads at commit `03baf55`, for the largest size each could prove:

| Workload | n | Native executed | Proving | Segments | Receipt |
|---|---:|---:|---:|---:|---:|
| `arith-loop` | 40,000 | 8,360,166 | 62.1 s | 4 | 6.85 MB |
| `memory-loop` | 40,000 | 15,400,292 | 108.6 s | 7 | 12.55 MB |
| `i64-loop` | 10,000 | 6,960,421 | 52.9 s | 4 | 6.09 MB |
| `call-loop` | 40,000 | 11,720,166 | 73.0 s | 6 | 10.15 MB |
| `copy-and-fill` | 65,536 bytes | 786,843 | 7.8 s | 1 | 1.11 MB |

`i64-loop` at 40,000 iterations executes 1.96 million canonical instructions. It could not be proved before, because the execution budget was fixed at 1,048,576.

## Application sample

The chess application of `examples/apps` (22,225 canonical instructions, 750 KiB of data) lowers to 213,628 native instructions, down from 403,671. Its checkmate scenario proved in 7.4 s in one segment with a 2.09 MB receipt in the standard suite, against about 36 s to 54 s in four segments and 6.35 MB before; most of that difference is the data segment, which is now copied as words. These application timings were taken while other tests ran and are not isolated.

## Limits of these numbers

- One run per row, no warm-up or repetition, one machine, CPU only.
- Fuel in the pure profile now includes bulk operations and locals, so the fuel of a workload differs from earlier records.
- Verification recomputes the lowering and the program commitment on every call. The program no longer depends on the invocation, so a verifier could compute that commitment once per module; this prototype does not cache it.
- No interpreter-in-a-zkVM baseline was run on these workloads. The measurements say how the general path scales, not how it compares.

## Reproduce

```sh
cargo run --release --locked -p rwasm-benchmarks --bin rwasm-general-bench            # counts and proofs
cargo run --release --locked -p rwasm-benchmarks --bin rwasm-general-bench -- count   # instruction counts only
```
