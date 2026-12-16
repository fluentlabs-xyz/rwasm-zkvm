# Fluent Block: constrained square-root hints and crypto marshalling

Two fresh compressed proofs of the same synthetic Fluent Block, measured December 16,
2026 on Apple M5 Max, 48 GiB RAM and 18 logical CPUs. Both use eight Rayon workers,
CPU only, sequential runs, one sample, the pinned OpenVM SDK and height-24
`app_params_with_100_bits_security` parameters with p/n modular, secp256k1 ECC and Keccak.
Both General roots interpret the same rWasm applications. No interruption mode is included.

| Execution mode | Proving | Executed instructions | Segments | Fresh verification | Proof bytes |
|---|---:|---:|---:|---:|---:|
| rWasm OpenVM General | 165.96 s | 16,663,768 | 3 | 9.58 ms | 267,383 |
| RISC-V OpenVM General | 36.06 s | 2,271,133 | 1 | 10.63 ms | 267,287 |

The optimized rWasm root takes **165.96 s**, compared with **256.25 s**
in the [previous matrix](2026-12-16-fluent-stf-wasm-ecc.md): **1.54x faster**.
Executed instructions fall **47.12%**, from 31,511,691
to 16,663,768; segments fall 4 to 3.
Against the freshly remeasured RV32 control (36.06 s), rWasm still takes
**4.60x** as long. These are single samples, not a throughput or variance study.

## What changed

The opt-in modular ABI now admits `ModularOp::Sqrt`. The pinned SDK supplies untrusted
root witnesses, and native instructions check the success flag, canonical encoding and
root equation. Success returns the unique even root, including zero. Failure requires
nonzero input, a nonresidue proven by Euler's criterion, and a root of input times that
nonresidue. Exponentiation is confined to the non-square certificate path; ordinary
successful recovery avoids the previous 504 constrained multiply/square steps per root.
Neither the witness nor a recovered key is trusted without proof.

Aligned guest/protected crypto transfers use unrolled word copies. The three 32-byte
copies around modular arithmetic need 48 copy instructions instead of 576 byte-loop
instructions, before bounds checks and dispatch. Unaligned fallback and read-before-write
alias behavior remain enforced. The Wasm point bridge also avoids redundant input/output
copies for in-place addition and doubling. Existing chain imports and selectors 0 through
4 retain their behavior. The private Sqrt selector is 5, and ordinary compiler/admitted
contract constructors still reject this proof-target import.

The linked programs remain 11,272,494 instructions for rWasm
versus 990,362 RV32 slots; rWasm has
1,778,495 canonical instructions. Its larger program
table and three execution segments remain relevant costs. Aggregate counters do not
attribute proving time to individual circuits, instructions or these optimizations.

## Matched input, conditions and timing boundary

The same eight signed direct rWasm storage transactions consume 208,424 gas. Sender
recovery, routing, application interpretation, receipts and state/trie processing remain
inside both proofs. Input bytes and the 128-byte core-STF public prefix match the previous
matrix. The raw-v1 witness SHA-256 is
`7288056bda7a62d5a1b0d1bceb227a87b48fc2d75dea7bf1d24f590b2cee7b62`;
the public prefix SHA-256 is
`3de9cdaaa077a14c2701b5e481ed5a4d1e11ee31a72e683b7a63aa9e9f529532`.

The RV32 ELF is byte-for-byte unchanged from the previous full-ECC measurement. The
Wasm root, application code and interpreter remain Wasm/rWasm in its row. Outer fuel is
disabled in both modes; application fuel/gas remains enabled. Both use the same SDK,
proof parameters and extension set. Their public-value wrappers and compiler targets differ.

Timing covers `Sdk::prove`, including witness execution, cold program commitment,
application proofs and proof-system recursion. Wasm compilation, ELF/native executable
conversion, key generation and verification are measured separately and excluded. A new
process independently verifies each stored proof against a freshly reconstructed executable.

Unrelated CPU-intensive work was allowed to finish. Two preliminary attempts were
excluded when that work resumed; no timing from them is used here. The accepted attempt
started after three quiet minutes. A process monitor sampled every two seconds and
rejected known competing work immediately or other sustained load of at least 300% CPU
for ten seconds. All 121 accepted samples passed. Brief background
OS/app activity is tolerated; no builds or validation provers ran during the accepted run.

## Validation and provenance

- Seven focused modular/ECC tests pass, including differential real proofs, all byte
  alignments, partial aliases, last-buffer bounds and malformed selectors/encodings.
- Forged roots, non-boolean flags, false non-square zero claims, fake nonresidue
  certificates and unreduced roots trap. A genuine proof of the fault-injected trap
  cannot substitute for the canonical executable's proof.
- The Wasm recovery guest matches all 64 software-oracle cases and its real proof is
  independently verified; changed public values are rejected.
- Another 38 library, crypto, memory and fuzz regression tests pass. Workspace build,
  Clippy, formatting, documentation-link and test-group checks pass.
- Full `make test` is blocked before its suite by the STF guest dependency lock check:
  `crates/stf/guest/Cargo.lock` needs an update under `--locked`. Those unrelated pins
  were preserved. Remote CI was not run.
- Source fingerprints, all three current/archived binary hashes, all six phase reports,
  input/public hashes, proof sizes and proof hashes were checked after measurement.

Implementation: `04d0de24e056b03613616d650bfad9b19be5e7e6` on `devel`.
Fluentbase: `cfea1af463bb9047fb0058295c514384b284da8c`.
STF: `4eec479539746f26bf540f6a3a5024e3db48a63b`.
Raw reports, immutable binary copies, compressed proofs, CPU samples and validation logs:
`artifacts/fluent-stf/2026-12-16-sqrt-marshalling-matched-2/` (ignored local artifacts).

[Machine-readable measurements and integrity checks](2026-12-16-fluent-stf-sqrt-marshalling.json) ·
[Native crypto API](../guides/native-crypto.md)

## Reproduce

Build the General host and Wasm root as described in
[the benchmark guide](../../benchmarks/fluent-stf/README.md#accelerated-signatures-and-matched-field-controls),
then run on a quiet machine:

```sh
python3 benchmarks/fluent-stf/run-matrix.py --backends rv32 rwasm --cases fluent-block --witness-format raw --threads 8 --output artifacts/fluent-stf/sqrt-marshalling-rerun
```
