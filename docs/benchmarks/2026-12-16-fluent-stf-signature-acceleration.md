# Fluent Block: accelerated signature recovery

The same synthetic **Fluent Block** has eight signed transactions calling eight distinct
rWasm storage contracts. Each writes 42 through 49 to its own account's slot zero, initially
7. All eight succeed, consuming **208,424 gas**. Sender recovery, REVM routing, receipts and
state/trie updates are proved. The interruption profiles have eight native
application entries, eight `_exec` interruptions, eight root-only `_resume` operations and
44 bridge calls. The General profiles interpret those same applications.

This is the direct-rWasm fixture introduced on December 15. It is not the earlier mixed
**EVM Block**, and it is not a recorded network block. The core-STF scope excludes DA/KZG,
Nitro attestation and settlement.

## Real compressed proof results

Measured December 15 UTC / December 16 Dubai time, 2026, on **Apple M5 Max, 48 GiB RAM,
18 logical CPUs**, with eight Rayon threads. Each row was executed and proved, then
independently verified in a new process. All six proofs passed. One sample per row, run sequentially
without concurrent builds or proofs; no remote prover or execution-only estimate.

| Execution mode | Signature acceleration | Proving | Executed instructions | Segments | Fresh verification | Proof bytes |
|---|---|---:|---:|---:|---:|---:|
| rWasm OpenVM Interruptions | Full ECC | 32.78 s | 1,907,226 | 1 | 9.57 ms | 267,287 |
| RISC-V OpenVM General | Full ECC | 33.86 s | 2,272,393 | 1 | 9.53 ms | 267,287 |
| RISC-V SP1 General | Pinned SP1 crypto | 408.58 s | 5,235,185 | — | 26.78 ms | 1,272,697 |
| rWasm OpenVM General | Field only | 3,467.51 s | 535,761,820 | 69 | 10.31 ms | 315,431 |
| rWasm OpenVM Interruptions | Field only | 525.83 s | 76,580,001 | 10 | 9.47 ms | 267,287 |
| RISC-V OpenVM General | Field only | 514.08 s | 76,943,470 | 10 | 9.53 ms | 267,287 |

Full-ECC interruptions are **12.47× faster than SP1** here; full-ECC OpenVM General is
**12.07× faster**. The General result shows that this gain primarily concerns the signature
implementation and proof backend, rather than application interruptions. The native row
uses 16.07% fewer instructions than RV32 General but only 3.20% less proving time in this
sample. The field-only controls reverse that small time difference: interruptions take
525.83 s against 514.08 s. Single samples do not establish small performance differences.
These contracts are tiny, so this block does not estimate throughput for larger applications.

With the same height-24 OpenVM configuration, full ECC reduces proving time by **16.04×**
against the field-only interruption control, and **15.18×** against the field-only RV32
General control. Those are different recovery implementations on the same execution targets.
The three field-only rows retain the same RustCrypto recovery algorithm and accelerate the
same coordinate-field multiplication primitive; use them to compare execution architectures
without changing the recovery algorithm. Wasm General does **not** yet use the full-ECC path.
Executed instruction counts are architecture-specific, not equivalent units across targets.

## Implementation

Default RV32 guests use the pinned OpenVM k256 fork and its secp256k1 point, coordinate-field
and scalar-field instructions. A small compatibility facade supplies the `FieldElement`
operations required by the existing `sp1-curves` dependency and preserves zero-safe scalar
inversion. Upstream point and recovery arithmetic are retained.

The full-Wasm guest keeps RustCrypto k256 and routes its 32-bit coordinate multiplication
through the existing canonical `_uint256_mul_mod` import. The opt-in
`RwasmProgram::executable_with_native_crypto` API lowers canonical operands modulo secp256k1
p to OpenVM modular multiplication. It constrains the output to the unique reduced residue
before returning bytes. Noncanonical inputs and other moduli keep the existing constrained
software path; bounds, unaligned buffers and aliasing retain their semantics. Existing
executable constructors retain their previous defaults, and ordinary host k256 is unchanged.

`interruptions-field` and `rv32-field` use separate locked guest workspaces and artifacts.
They share the original RustCrypto coordinate formulas with Wasm and select the same OpenVM
field primitive. The full-ECC rows are separately labeled optimized implementations.
[Patch provenance and exact changes](../../benchmarks/fluent-stf/crypto/NOTICE.md).

## Conditions and remaining backend differences

- **Input:** identical raw-v1 witness bytes in every row, including the same signed transactions,
  bytecode, genesis and trie witnesses. All validate the same 128-byte core-STF public prefix.
- **CPU:** all three host binaries are arm64, CPU only, eight Rayon/Tokio threads. SP1 core,
  recursion-prover, recursion-executor and splicing worker counts are each one, as in the
  previous baseline. There is one prover process at a time.
- **Timing:** the compressed proving call, including its proof-system recursion. Builds,
  discovery, executable preparation, key generation, and verification are reported separately
  and excluded for every backend. Separate setup metrics are retained.
- **OpenVM:** the same height-24 `app_params_with_100_bits_security` configuration and the
  same secp256k1 coordinate/scalar/ECC and Keccak circuits for all five rows. Outer fuel is
  disabled; application fuel and gas remain enforced. The interruption root is RV32 with
  native rWasm app frames; RV32 General interprets apps; Wasm General also lowers the root
  through Wasm/rWasm and retains its wrapper ABI.
- **SP1:** the same frozen RV64 ELF, CPU host, SDK/circuit and patched crypto as the earlier
  Fluent Block measurement. SDK 6.3.1, internal crates 6.8.0, circuit v6.1.0. It retains the
  canonical application interpreter and application gas/fuel accounting.

Operational settings and the core-STF result are aligned; proof protocols, compiler targets,
public-output wrapper ABIs and security profiles differ. This is not a matched-security
comparison. Both SDKs support proof segmentation/continuations; that is distinct from the
application `_exec` interruption and root-controlled resumption implemented here.

## Earlier software-recovery baseline

The previous real proofs used the same block, raw witness and machine:

| Execution mode | Earlier proving | Earlier executed instructions |
|---|---:|---:|
| rWasm OpenVM General | 10,231.66 s | 1,612,534,413 |
| rWasm OpenVM Interruptions | 644.76 s | 90,490,261 |
| RISC-V SP1 General | 418.65 s | 5,235,185 |
| RISC-V OpenVM General | 684.01 s | 90,855,977 |

Earlier RV32 OpenVM profiles used height 22, while Wasm already used height 24. The new
matrix aligns all OpenVM modes to height 24 and adds the crypto circuits. These historical
before/after timings are not a single-variable crypto ablation. The new matched field-only
controls above provide that comparison on each RV32 target. The SP1 ELF is unchanged; its
418.65 → 408.58 s difference is run variation, not a new SP1 optimization.
[Original baseline and profile](2026-12-15-direct-rwasm-block.md).

## Validation and provenance

Workspace build/check, Clippy, formatting and test-group coverage checks passed, together
with standalone host Clippy. Focused library, memory, mixed-crypto, fuzz-smoke, host and
block-fixture regressions passed. Both EVM and Fluent Block fixtures regenerate byte for byte.

Both RV32 implementations matched **58 software-oracle recovery cases** each: valid keys,
recovery parity, high-s, overflow recovery IDs 2/3, invalid scalar/length/ID and compatibility
field operations. All 58 full-ECC cases were proved together; a representative 14-case
field-only subset was also proved. Both passed independent SDK verification and rejected
changed public values. Wasm passed 23 recovery cases in execution; its full-block proof is
measured above. The native modular proof test covers boundaries, arbitrary/zero modulus,
aliasing, a wrong executable and a deliberately unreduced but congruent output.

The new full-ECC interruption receipt rejected **17 mutations** covering invocation fields,
suspended memory, resume replay and trailing proof bytes. SP1 rejected changed public
statements. After all timed runs, the source fingerprint, all **nine current and archived
binary hashes**, and all **18 execute/prove/verify reports** were checked again. Full
`make test` and remote CI were not run.

- Source: `0521bdc1a95c00e7dd9923f000706e35bf181fe8` on `devel`.
- Fluentbase: `cfea1af463bb9047fb0058295c514384b284da8c`.
- Fluent STF: `4eec479539746f26bf540f6a3a5024e3db48a63b`.
- OpenVM: `05f3b73e7294fbb6d38155abafc98f1fe2bcfb73` (v2.1).
- rWasm: `70629413bb4c155945d1010194a24e42c78db7c4`.
- Legacy fixture SHA-256: `3b5ab432fa7aeba04c1b246007341bc72efa4c087b8d3f2fbc86c13d171bbfe7`.
- Raw witness SHA-256: `7288056bda7a62d5a1b0d1bceb227a87b48fc2d75dea7bf1d24f590b2cee7b62`.
- Block hash: `2175c9225c25aaf853920657780fb1c55da3d60a27dd24b00f5c3e41af8301dd`.
- Public prefix SHA-256: `3de9cdaaa077a14c2701b5e481ed5a4d1e11ee31a72e683b7a63aa9e9f529532`.
- Source fingerprint SHA-256: `808f6137cab0d0536d284a3533e98c3b692523bf733bf64b9051bf00a50b0319`.

Archived code, receipts, phase logs and the integrity report remain under ignored
`artifacts/fluent-stf/2026-12-16-signature-acceleration/`. The orchestration Python process
reports x86_64 in `platform.platform()`; the measured native hosts were all verified arm64.
[Complete raw measurements, hashes and validation](2026-12-16-fluent-stf-signature-acceleration.json).

## Reproduce

Build the regular and field-only guests and hosts first; use the pinned SP1 fixture suite:

```sh
make -C benchmarks/fluent-stf build build-general
make -C benchmarks/fluent-stf signature-tests
python3 benchmarks/fluent-stf/run-matrix.py --backends interruptions rv32 interruptions-field rv32-field sp1 rwasm --cases fluent-block --witness-format raw --threads 8 --sp1-binary /absolute/path/to/stf-sp1-bench --sp1-elf /absolute/path/to/stf.elf --output artifacts/fluent-stf/accelerated-signatures
```

[Build details and recovery controls](../../benchmarks/fluent-stf/README.md#accelerated-signatures-and-matched-field-controls).
