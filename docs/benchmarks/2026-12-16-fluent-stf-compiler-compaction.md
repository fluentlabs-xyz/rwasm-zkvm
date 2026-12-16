# Fluent Block: compiler compaction and trace reduction

Two fresh compressed proofs of the same synthetic Fluent Block, measured December 16,
2026 on Apple M5 Max, 48 GiB RAM and 18 logical CPUs. CPU only, eight Rayon workers,
sequential runs, one sample per mode. Both General roots interpret the same rWasm
applications and use the pinned OpenVM SDK, height-24
`app_params_with_100_bits_security`, p/n modular arithmetic, secp256k1 ECC and Keccak.

| Execution mode | Proving | Executed instructions | Segments | Fresh verification | Proof bytes |
|---|---:|---:|---:|---:|---:|
| rWasm OpenVM General | 144.81 s | 14,914,679 | 3 | 9.46 ms | 267,383 |
| RISC-V OpenVM General | 33.84 s | 2,271,133 | 1 | 9.69 ms | 267,287 |

Compared with the [preceding square-root/marshalling rerun](2026-12-16-fluent-stf-sqrt-marshalling.md),
rWasm proving changes **165.96 → 144.81 s**, a **1.15x**
speedup (12.75% less time). Executed native instructions fall **10.50%**,
from 16,663,768 to 14,914,679; proof segments remain at **three**.
The fresh RV32 control takes **33.84 s**, leaving a **4.28x** proving-time gap.
Single samples do not establish variance or sustained throughput.

## Compiler changes

- Share cold unaligned 32-bit memory routines using short native JAL/JALR calls,
  preserving live registers and whole-access bounds checks. Aligned words retain a
  direct load/store path with one fewer branch in its common execution path.
- Batch exact canonical step charges through linear cached code. Charges flush before
  branches, traps, canonical transfers and outcomes; each batch is bounded to 65,535
  steps. Fuel, gas and the separate service execution limit remain enforced.
- Use a protected, committed native-PC table for branch tables with at least eight
  entries. Unsigned out-of-range indices select the default entry.
- Retain operand-cache values across global gets/sets and discard dead cached slots
  at bulk drops. Calls, joins and frame interruptions still materialize required state.

These changes use the existing compiler optimization policies. The canonical rWasm format,
resource ceilings, circuit configuration and default register-IR setting are unchanged.
The verifier reconstructs helpers and dispatch metadata from the canonical invocation.
See [implementation and invariants](../architecture/compiler-compaction.md).

The linked rWasm program shrinks **11,272,494 → 9,225,692**
native instructions (**18.16%**). Its 1,778,495 canonical
instructions are unchanged. The new defined-instruction count is
9,225,692; it still exceeds 8,388,608, so the padded
program table remains **16,777,216 rows**. This implementation
does not halve the table. RV32 has 990,362 linked slots,
990,362 defined instructions and a
1,048,576-row program table.
The program-table floor and remaining execution work still matter. These aggregate
measurements do not attribute proof time to individual circuits or compiler changes.

## Matched block and timing boundary

Both rows prove the same eight signed direct rWasm storage transactions and 208,424 gas,
including sender recovery, routing, application interpretation, receipts and state/trie
processing. They match the same expected block and core-STF public prefix. No application
interruption mode is measured here; proof-system segmentation is independent of that feature.

The raw-v1 witness SHA-256 is
`7288056bda7a62d5a1b0d1bceb227a87b48fc2d75dea7bf1d24f590b2cee7b62`;
the 128-byte public-prefix SHA-256 is
`3de9cdaaa077a14c2701b5e481ed5a4d1e11ee31a72e683b7a63aa9e9f529532`.
Both the Wasm guest and RV32 ELF are byte-for-byte unchanged from the preceding pair.
Only the host/compiler implementation changes. The Wasm root and interpreter remain
Wasm/rWasm in its row. Outer fuel is disabled; application gas/fuel remains enabled.
SDK, proof parameters and extension set match. Compiler targets and wrapper ABIs differ.

Proving measures `Sdk::prove`, including witness execution, cold program commitment,
application proofs and proof-system recursion. Compilation, executable preparation,
key generation and verification are excluded and reported separately. Each stored proof
is independently verified in a new process against a reconstructed executable.

The accepted run began after three quiet minutes. A process monitor sampled every two
seconds and rejected known competing work immediately, or other external load of at least
300% CPU sustained for ten seconds. All 109 accepted samples passed.
No builds or validation provers ran during measurement; brief background OS/app activity
is tolerated. No contended attempts occurred. Other jobs were not paused.

## Validation and provenance

- Six new compaction tests cover every switch case and unsigned default, all byte
  alignments, last-buffer access, atomic trapping stores, large helper groups and live
  globals, exact small budgets and batches crossing 65,535 steps. Real proofs reject
  changed input and compiler policy.
- Another 69 library/integration tests pass across control flow, memory, optimizations,
  register IR, crypto, differential execution, i64, storage, continuation and nested exec.
  One extended fuzz test remains ignored by the normal regression command.
- The 64-case Wasm recovery guest matches its software oracle; its real proof verifies
  independently and altered public values are rejected.
- Workspace build, Clippy, formatting, test-group, documentation-link and whitespace
  checks pass.
- Full `make test` remains blocked at the existing STF guest dependency lock check:
  `crates/stf/guest/Cargo.lock` needs an update under `--locked`. Unrelated pins were
  preserved. Remote CI was not run.
- Source fingerprints, current and archived binaries, all six phase reports, witness
  and public hashes, proof sizes and proof hashes were audited after measurement.

Implementation: `ee3d2fb91d9162b4a9ed0fc47356a60f1ab3ca23` on `devel`.
Fluentbase: `cfea1af463bb9047fb0058295c514384b284da8c`.
STF: `4eec479539746f26bf540f6a3a5024e3db48a63b`.
Raw reports, immutable binary copies, compressed proofs, CPU samples and validation logs:
`artifacts/fluent-stf/2026-12-16-compiler-compaction-matched-1/` (ignored local artifacts).

[Machine-readable measurements and integrity checks](2026-12-16-fluent-stf-compiler-compaction.json).

## Reproduce

Build the General host and full-ECC guests using
[the benchmark guide](../../benchmarks/fluent-stf/README.md#accelerated-signatures-and-matched-field-controls),
then run on a quiet machine:

```sh
python3 benchmarks/fluent-stf/run-matrix.py --backends rv32 rwasm --cases fluent-block --witness-format raw --threads 8 --output artifacts/fluent-stf/compiler-compaction-rerun
```
