# Fluent Block: fixed-code STF fetch circuits

This experiment specializes instruction fetching for the fixed STF image. Instruction
PCs, opcodes and operands are preprocessed into the application verification key in
1,048,576-instruction regions. Untouched regions have no frequency trace or openings in
the application proof. Arithmetic, memory, crypto and application interpretation retain
the existing OpenVM circuits. It does not yet generate bespoke STF basic-block AIRs.

Three fresh compressed proofs of the same synthetic Fluent Block, measured December 16,
2026 on Apple M5 Max, 48 GiB RAM and 18 logical CPUs. CPU only, eight Rayon workers,
sequential runs, one sample per mode; no application interruptions. Both rWasm rows use
the same native instruction image and guest binary. All three proofs verify in fresh
processes against reconstructed expected executables and keys.

| Execution mode | Proving | Key generation | Executed instructions | Segments |
|---|---:|---:|---:|---:|
| rWasm OpenVM General | 146.89 s | 1.20 s | 14,914,679 | 3 |
| rWasm OpenVM Specialized STF (fixed fetch) | 141.19 s | 61.71 s | 14,914,679 | 2 |
| RISC-V OpenVM General | 33.43 s | 1.18 s | 2,271,133 | 1 |

Specialized proving is **1.04x faster** than the freshly measured general rWasm
control and takes **4.22x** the RV32 control's proving time. These single samples
do not establish variance or sustained throughput.

This is not a compelling performance improvement yet: proving time falls only **3.88%**
in this sample, while the measured cold phase total rises **36.49%**. The mode remains
opt-in. The same 14.91M instruction execution and memory work remain. Logical code-row
reduction does not account for all physical stacked-PCS processing, and these aggregate
measurements do not attribute proof time to an individual circuit. Further STF execution
specialization would need to reduce the arithmetic and memory events themselves.

## Code-table work and setup

The general rWasm program has 9,225,692 defined instructions,
padding its table to 16,777,216 rows per segment. Its metered
execution has 3 segments, corresponding to 50,331,648 dense
program-table rows. The specialized proof uses these fixed regions:

| Proof segment | Present regions | Preprocessed code rows |
|---|---:|---:|
| 1 | 7 | 7,340,032 |
| 2 | 7 | 7,340,032 |

The specialized proof totals **14,680,064 code rows**, plus
4 identity-marker rows. That is
**70.83% fewer code rows** than the dense-table
count above. These counters describe code-table rows, not total trace cells or an
attribution of proving time. Diagnostics are collected during actual application
proof generation; tests compare the counters with the proof's authenticated trace data.

Specialization moves code commitment work into key generation. The sum of measured
compilation, executable preparation, key generation and proving is **205.46 s**
for specialization, **150.53 s** for general rWasm and **39.23 s** for RV32.
This excludes binary builds, startup, serialization and verification; it is not process
wall time. Persistent keys can amortize setup across invocations of the same native
image, but this benchmark reconstructs keys in each process.

The small required program AIR is now a two-row marker with zero frequencies. It
cannot supply instruction fetches. Actual code identity is in the expected app VK;
the marker commitment alone must never authorize code. Each included region retains
its full padded height. Omitted regions still contribute fixed verification-key
metadata and proof-shape processing.

## Matched conditions and timing

The same eight signed direct rWasm storage transactions consume 208,424 gas. Sender
recovery, routing, application interpretation, receipts and state/trie processing remain
inside every proof. The Wasm guest and RV32 ELF are byte-for-byte unchanged from the
[compiler-compaction comparison](2026-12-16-fluent-stf-compiler-compaction.md).
The raw-v1 witness SHA-256 is `7288056bda7a62d5a1b0d1bceb227a87b48fc2d75dea7bf1d24f590b2cee7b62`;
the 128-byte core-STF public-prefix SHA-256 is `3de9cdaaa077a14c2701b5e481ed5a4d1e11ee31a72e683b7a63aa9e9f529532`.

All rows use the pinned OpenVM SDK, height-24 `app_params_with_100_bits_security`,
p/n modular arithmetic, secp256k1 ECC and Keccak. Outer fuel is disabled, application
gas/fuel is enabled. Circuit identities differ; the specialized mode has fixed code
regions and the recursion presence fix. Source and binary hashes include both vendored
circuit crates. Compiler targets and wrapper ABIs differ between rWasm and RV32.

Proving measures `Sdk::prove`, including witness execution, cold program commitment,
application proofs and proof-system recursion. Compilation, preparation, key generation
and verification are excluded and reported separately. The accepted run starts after
three quiet minutes. A monitor samples every two seconds, rejecting the known competing
job immediately or other external load of at least 300% CPU sustained for ten seconds.
All 273 accepted samples passed. The initial 141-region attempt
was excluded because it exceeded the profile's 100-AIR assumption. No builds or validation
provers ran during the accepted measurement. No accepted proving phase was profiled.

The initial execution/setup process was sampled for one second before being discarded.
It was spending time in `stacked_commit`: the backend gives each preprocessed commitment
a height-24 layout, even for a shorter logical table. Nine larger regions amortize that
setup work. The accepted host checks the profile's AIR, constraint, interaction and total
column limits. Each phase records the actual dimensions; none of those limits were raised.

## Validation and provenance

88 tests passed; 1 extended fuzz test remained ignored by the normal command.
The new tests cover both execution branches, shared keys across inputs, code holes,
malformed image metadata, omitted regions, missing/wrong-height region rejection,
changed-code rejection, compressed proofs and independently reconstructed baselines.
Altered public values and a different invocation are rejected. Direct leaf constraints
are checked with absent preprocessed regions. Default memory, integer, crypto,
control-flow, continuation and nested-exec regressions also pass.

The approved recursion fix makes fixed-height checks conditional on AIR presence and
advances commitment indices only for included AIRs. Present/absent cases preserve the
original constraint-degree limit. Included AIR heights and all transcript/opening
checks remain enforced. The [exact source patch](../../vendor/openvm-recursion-circuit/PATCH.diff)
and [architecture/invariants](../architecture/fixed-stf-circuits.md) are recorded.
Compressed receipts require the matching reconstructed verifier identity.

Build, Clippy, formatting, test-group and documentation-link checks pass. Full `make test`
remains blocked at the existing STF guest dependency lock check under `--locked`;
unrelated guest pins were preserved. Remote CI was not run. CPU proving is supported;
fixed-code GPU inventory construction is explicitly rejected.

Implementation: `20b7b2ba49c0c8a02e9fb28195a7e065b72fc636` on `devel`.
Fluentbase: `cfea1af463bb9047fb0058295c514384b284da8c`. STF: `4eec479539746f26bf540f6a3a5024e3db48a63b`.
Raw reports, immutable binary copies, compressed proofs, CPU samples and validation logs:
`artifacts/fluent-stf/2026-12-16-fixed-stf-matched-2/` (ignored local artifacts).

[Machine-readable measurements and integrity checks](2026-12-16-fluent-stf-fixed-circuits.json).

## Reproduce

Follow the [fixed-code guide](../architecture/fixed-stf-circuits.md#run), then run:

```sh
python3 benchmarks/fluent-stf/run-matrix.py --backends rv32 rwasm rwasm-specialized --cases fluent-block --witness-format raw --threads 8 --output artifacts/fluent-stf/fixed-code-rerun
```
