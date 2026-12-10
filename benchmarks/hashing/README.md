# Native SHA-256 block benchmark

This harness proves the same shared-storage A → B → C blocks using three kernels:

- `software`: removes unused standalone transaction commitments, retaining software SHA and allocated serialization.
- `native` (default): adds OpenVM's constrained SHA-256 compression extension.
- `native-streaming`: an optional allocation-saving serialization experiment; it executes more instructions on the measured small blocks and is not the default.

An optional `original` kernel measures the implementation before these changes.
All kernels retain SHA-256(domain || postcard(value)) and the same block statement.
The harness asserts equality of every witness field, statement and final snapshot.
Each measured receipt is verified in a separate fresh process. No execution-only
result is included in a proving measurement.

```sh
RUSTC_WRAPPER= make bench-hashing
# Include an archived, approved kernel from commit 38f2d2e:
RUSTC_WRAPPER= make bench-hashing BENCH_ARGS='--baseline-elf /absolute/path/to/old/unified.elf'
# Reduce samples for a quick comparison:
RUSTC_WRAPPER= make bench-hashing BENCH_ARGS='--samples 1 --transactions 1 8'
```

The old kernel can be rebuilt in a separate checkout of `38f2d2e` with
`RUSTC_WRAPPER= make unified-kernel`; preserve its `artifacts/stf/unified.elf`
before building the current version. Do not use a kernel supplied by a receipt
as an approved production kernel.

Defaults are eight CPU workers, three fresh proof samples for the original and
both native candidates, and one for the software-only ablation. Profiles are
interleaved by sample. Constructor/key generation time, full prove API time,
SDK proving time and fresh verification time are reported separately. Program
and capacity-segment diagnostics execute separately from all proof timings.

`instructions.json` counts actual native PC visits. The harness uses ELF32
function symbols to attribute software SHA compression instructions. Native SHA
compression calls each count as one instruction; they also create constrained
SHA AIR rows. Removing software instructions does not make hashing free or imply
an equal percentage reduction in proof time.

Reports, complete receipts, copied kernels, hashes, logs, a source patch and a
complete source archive are saved under ignored `artifacts/hashing/`. The committed benchmark report records
representative results and hardware. Historical SP1 numbers are a separate
comparison; this harness does not remeasure SP1 or claim a matched SP1 batch.
