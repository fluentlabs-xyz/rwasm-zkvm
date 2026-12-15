# Fluent Block: eight native rWasm contracts

The new **Fluent Block** has eight signed transactions calling eight distinct direct rWasm
storage contracts, using the same `_exec` storage-write pattern as transaction 8 of the old
fixture. Each contract writes 42 through 49 to slot zero of its own account, initially 7.
All eight receipts succeed. The block consumes **208,424 gas**, with eight native application
entries, eight interruptions, eight root resumptions and 44 bridge operations. There is no
EVM bytecode or EVM runtime in its code witnesses. Full transaction recovery, REVM routing,
receipts and trie updates remain inside the proof.

The earlier mixed fixture is now **EVM Block** (`evm-block`). Its input bytes, post-state and
block hash are unchanged. Historical JSON using ID `fluent-block` refers to that older
EVM-heavy fixture; those measurements have not been attributed to this new block.

## Matched real proofs

Measured 2026-12-15 on Apple M5 Max, 48 GiB, macOS arm64; eight Rayon workers, CPU only,
one prover at a time. One fresh compressed proof per profile, independently verified in a
new process. Every row consumes the same raw-v1 witness and validates the same core-STF
public prefix. No mock prover, remote service or execution-only timing is used for proving.

| Profile | Fluent Block proving | Executed instructions | Segments | Fresh verification |
|---|---:|---:|---:|---:|
| rWasm OpenVM General | 10,231.66 s | 1,612,534,413 | 173 | 12.02 ms |
| rWasm OpenVM Interruptions | 644.76 s | 90,490,261 | 12 | 10.04 ms |
| RISC-V SP1 General | 418.65 s | 5,235,185 | — | 27.10 ms |
| RISC-V OpenVM General | 684.01 s | 90,855,977 | 12 | 12.56 ms |

Proving excludes builds, discovery, executable preparation, key generation and verification.
Interruptions use **5.74% less proving time** than RISC-V OpenVM General in this sample
(1.06× speedup), and are 15.87× faster than full-Wasm General. SP1 is the fastest profile:
interruption proving takes 1.54× its time. Small single-sample differences are not statistically
established speedups. Instructions are architecture-specific and are not directly comparable
between RV64, RV32 and rWasm lowering.

The interruption profile has an RV32 STF root and native lowered application frames. RV32
General uses the same root architecture with the canonical rWasm interpreter inside.
Full-Wasm General also lowers the entire STF root through Wasm/rWasm, so that comparison
does not isolate interruption overhead. SP1 uses RV64 and its patched crypto precompiles;
OpenVM root ECDSA remains software k256. These are different crypto/circuit/security profiles,
not a matched-security comparison.

## Where this block spends work

| Native execution region | Instructions | Share |
|---|---:|---:|
| STF root | 90,453,710 | 99.9596% |
| Interruption bridge | 26,175 | 0.0289% |
| Eight native contracts | 10,376 | 0.0115% |

Two root k256 field multiplication/squaring functions alone account for **75.02% of executed
instructions**. The contract bodies are tiny; eliminating their interpreter work changes total
instructions by only 0.40%. Signature recovery dominates this workload. These are instruction
frequencies, not proving-time attribution. This block does not demonstrate a large application
compute advantage from native interruptions.

## Implementation and compatibility

The generator supports both fixtures and refuses overwrite. Tests regenerate both byte for
byte and check eight isolated storage values, nonce, fees, gas, receipt success and invalid
transaction order, alongside the older EVM rollback checks. Raw and legacy witnesses produce
the same block. Both SP1 and Wasm General guests retain the verified-code catalogue during
execution; the rebuilt SP1 guest also accepts the legacy fixture.

The linked native program initially exceeded its existing 192 MiB application arena because
it reserved 64 MiB per admitted frame. The compiler now derives a conservative physical
memory bound from authenticated initializer instructions. Constant growth must be acyclic,
call-free and unreachable from body control flow. Growth metering is matched exactly;
branches into its guard, dynamic growth and unknown control flow keep the full reservation.
Logical limits, fuel and memory checks are preserved. Eight one-page contracts fit without
raising the arena or sharing their memories. Three compiler tests cover real compiler output,
altered fuel guards, backward branches, initializer reentry and dynamic growth.

## Provenance and reproduction

- Root source: `f42cb48cbf72a89d5066e949962b987670531c80`, branch `devel`.
- Fluentbase: `cfea1af463bb9047fb0058295c514384b284da8c`.
- Fluent STF: `4eec479539746f26bf540f6a3a5024e3db48a63b`.
- Legacy fixture SHA-256: `3b5ab432fa7aeba04c1b246007341bc72efa4c087b8d3f2fbc86c13d171bbfe7`.
- Raw witness SHA-256: `7288056bda7a62d5a1b0d1bceb227a87b48fc2d75dea7bf1d24f590b2cee7b62`.
- Block hash: `2175c9225c25aaf853920657780fb1c55da3d60a27dd24b00f5c3e41af8301dd`.
- Public prefix SHA-256: `3de9cdaaa077a14c2701b5e481ed5a4d1e11ee31a72e683b7a63aa9e9f529532`.

OpenVM is pinned to `05f3b73`, v2.1, with native Keccak and compressed recursion. RV32 profiles
use height 22; full-Wasm General uses height 24 for its 11,429,588-instruction native program.
SP1 uses SDK 6.3.1, internal crates 6.8.0 and circuit v6.1.0, with its existing patched k256,
secp256k1 and hash implementations. Source fingerprints and all seven guest/host asset hashes
were checked again after the run. Archived code, receipts and separate phase logs remain at
`artifacts/fluent-stf/2026-12-15-direct-rwasm-block/`.

```sh
python3 benchmarks/fluent-stf/run-matrix.py --backends interruptions rv32 sp1 rwasm --cases fluent-block --witness-format raw --threads 8 --sp1-binary /absolute/path/to/stf-sp1-bench --sp1-elf /absolute/path/to/stf.elf --output artifacts/fluent-stf/direct-rwasm-block
```

This remains the offline core-STF fixture suite, excluding DA/KZG, Nitro and deployment.
Local builds, workspace/standalone Clippy and formatting passed, as did 20 compiler/runtime
library tests and 12 standalone host/fixture tests. The new native receipt rejected all
17 mutations of invocation fields, suspended memory, resume replay and proof encoding;
SP1 rejected changed public statements. Legacy SP1 execution produced the same public prefix.
Full `make test` and remote CI were not run.

[Raw measurements, hashes and profiles](2026-12-15-direct-rwasm-block.json) ·
[Builds and fixture generation](../../benchmarks/fluent-stf/README.md#evm-block-and-fluent-block) ·
[Earlier EVM Block measurements](2026-12-15-fluent-stf-raw-witness.md)
