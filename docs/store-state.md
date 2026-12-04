# Proved store state and bounded linear memory

The OpenVM backend now accepts one ordinary, unshared memory32 with a fixed initial size of zero to four 64 KiB pages. It supports active data segments with constant i32 offsets, `memory.size`, and all canonical i32 8/16/32-bit load/store variants. Guest addresses and values are computed by proved OpenVM instructions. Runtime growth, bulk operations, passive segments, globals, tables, host calls and indirect calls remain explicitly rejected.

## State and initialization

| Address space | Region/address | Meaning |
|---|---|---|
| 1 | 0–127 | RV32 registers; register zero is immutable |
| 2 | 0–32767 | Committed constants, loaded by generated instructions |
| 2 | 32768 onward | Domain-separated code/invocation metadata, ending before runtime state |
| 2 | 49152–49155 | Current linear-memory byte length, little-endian u32 |
| 2 | 49156–49159 | Pending-signature presence flag |
| 2 | 49160–49163 | Pending-signature index |
| 2 | 65536 onward | Separate guest linear-memory region, at most 256 KiB |
| 3 | 0–31 | Authenticated result, trap status, fuel and padding |

Initial memory starts at zero. Active segments are applied in source order, so later overlapping segments replace earlier bytes. Data outside the initial memory, nonconstant offsets, unsupported memory types, and memories larger than four pages are rejected before proving. There is no caller-supplied store snapshot or host memory input API in this milestone.

The lowerer materializes initialization into the executable's committed initial memory rather than running a guest initializer. Before accepting that image, it reconstructs and exactly matches the complete pinned compiler prologue: stack reservation, initial allocation and its failure guard, every segment's destination/source/length and drop index, and return. Arbitrary initialization code is not accepted. The canonical module and its original-code hint remain part of the code identity. The verifier recompiles and derives this same image itself.

## Loads, stores and traps

For an access of width `w` and constant offset `o`, successful execution requires both:

```text
memory_length >= o + w
unsigned_address <= memory_length - (o + w)
```

The offset-plus-width check uses host arithmetic only for the public instruction immediate, in u64; the input-dependent comparison and trap choice are proved. Oversized immediates generate an unconditional proved trap. All other effective-address additions occur after the checks, so an overflowing Wasm address cannot wrap into constants, metadata, runtime cells or the public outputs.

OpenVM's pinned RV32 word/halfword adapter requires natural alignment. Wasm permits unaligned accesses, so this implementation emits byte loads/stores and packs/unpacks little-endian values. Narrow signed loads use proved sign extension. Narrow stores discard higher bits. The entire range is checked before the first byte write; an out-of-bounds store cannot partially modify memory.

Normal guest control flow remains straight-line. A memory or signature failure branches to a generated trap exit, which writes zero result, the canonical trap code and the exact fuel prefix for that instruction, then terminates OpenVM successfully. This proves the input-dependent trap choice. It does not introduce guest conditional branches, loops or dynamic fuel charges. Initial allocation and active-segment materialization follow the pinned strategy-compatible compiler configuration, whose initializer has no fuel charges.

`execute_reference_with_memory` and `execute_lowered_with_memory` return full memory snapshots for differential diagnostics, including bytes after a trap. These snapshots are not a separate cryptographically authenticated output API. Real proofs constrain memory reads/writes and bind the complete final memory root internally; public outputs still contain result, status and fuel. A composable Fluent state-transition commitment remains future work.

## Signature check

`SignatureCheck` compares function-type indices. It does not verify a cryptographic signature. The generated instructions read the pending-signature presence flag; if set, they read its index, clear the flag like the canonical store's `Option::take()`, and trap with `BadSignature` if it differs from the callee's marker. Both matching and mismatching checks consume the pending value. With no pending signature, the check succeeds without consuming fuel.

Fresh invocations commit an absent pending signature. Guest memory stores cannot reach its cells. Tables and indirect calls remain rejected, so the public API does not yet establish a pending signature through a caller. The comparison/consumption component is implemented and proved; table resolution, null/bounds traps, callee-entry authentication and return-stack transitions still need implementation before indirect calls can be accepted.

## Validation and compatibility

At the store-state milestone, the suite had 25 tests, including 16 real STARK proof generations across the proof tests and signature-state component test. The later [Wasm e2e suite](../e2e/README.md) adds upstream vectors and CLI coverage. Differential tests check values, status, consumed/remaining fuel and complete memory contents for unaligned accesses, cross-word writes, sign extension, zero pages, page boundaries, large/overflowing addresses, immediate offsets, overlapping initialization and atomic trapping stores.

Real proofs cover successful unaligned word and narrow accesses, `memory.size`, end-of-page access, dynamic bounds traps, and signature absence/match/mismatch. Adversarial checks reject changes to initial data, memory size, code, inputs, fuel and output claims. Component proofs made with a nonempty signature latch are rejected by the public fresh-invocation verifier, even when their result and fuel match a fresh run.

The statement domain is now `rwasm-openvm/statement/v3`. This intentionally changes executable commitments for all programs. Old `v1`/`v2` receipts must be regenerated. Canonical runtime/compiler pins, code-identity domain, public-output layout, OpenVM circuit configuration and proof parameters are unchanged. Earlier performance records describe their original source snapshots; they are not measurements of the new store-state traces.

A [local smoke record](benchmarks/2026-12-04-memory-macos-arm64.json) saves successful unaligned access and bounds-trap receipts, canonical outcomes, fresh-process verification, fingerprints and the observed rejection of an old `v2` receipt. Each case was run once on CPU; those timings are not comparative performance results.

## Reproduce

```sh
make build
make clippy
make test
make fmt
cargo build --release --locked --bin rwasm-native-bench --bin rwasm-openvm
mkdir -p artifacts/memory
RAYON_NUM_THREADS=8 target/release/rwasm-native-bench fixtures/memory.wat main 1000 artifacts/memory/unaligned.json artifacts/memory/unaligned.bin 1 2271560481
RAYON_NUM_THREADS=8 target/release/rwasm-openvm verify fixtures/memory.wat main 1000 artifacts/memory/unaligned.bin 1 2271560481
```

Replace address `1` with `65533` to produce a proved four-byte store bounds trap. Use the same invocation when verifying that receipt. `cargo run --release --locked --example inspect -- fixtures/memory.wat` shows the pinned compiler's exact initialization and body opcodes.
