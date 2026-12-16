# Sparse initial memory construction

Source: OpenVM `crates/vm` at revision
`05f3b73e7294fbb6d38155abafc98f1fe2bcfb73` (2.1.0), under the accompanying MIT
and Apache-2.0 licenses. Cargo dependencies are resolved explicitly to the same
upstream versions/revisions because this copy is outside OpenVM's workspace.

The original sparse-memory patch changes these five upstream Rust files:

- `src/arch/config.rs`: add a host-only, serialization-skipped
  `sparse_initial_memory` option, default false. Constructor signatures stay the same.
- `src/arch/vm.rs`: propagate the option when constructing initial VM memory.
- `src/system/program/trace.rs`: propagate it when deriving initial commitments.
- `src/system/memory/online.rs`: carry that option with each host memory image.
- `src/system/memory/merkle/mod.rs`: when opted in, retain original chunk indices
  and omit zero chunks from initial-tree construction. `MerkleTree` already represents
  absent nodes using the canonical zero subtree for that height.

The sparse-memory patch itself changes no AIR, trace layout, hash function, field
encoding, memory dimensions, verification key or proof format. The dense default path is retained verbatim. The
continuation prover opts in; whole-frame applications and the native STF kernel
keep the dense path. This checkout supports CPU proving; CUDA builds of the vendored
crate are not validated here.

The zkVM's standard tests compare sparse/dense roots for empty memory, sparse byte
and field address spaces, distant pages, updates and zeroed cells. Real native and
recursive proofs cover interruptions, automatic trace cuts, journal openings and
root-only resume. Keep this patch small when updating the pinned OpenVM revision.

## Experimental fixed-code STF fetch circuits

The optional `SystemConfig::fixed_program` profile changes application AIRs and
verification keys. It binds instruction PCs/opcodes/operands as preprocessed data
in fixed region AIRs and omits unused regions during CPU proof generation. The
ordinary program AIR becomes a two-row marker whose frequencies are constrained
to zero. Code identity therefore requires the expected application VK, in addition
to executable initial-memory/PC binding. Default configurations retain the general
program table.

Additional modified files are `src/system/mod.rs`, `src/system/program/{mod,air}.rs`
and `src/system/cuda/mod.rs`; `src/system/program/fixed.rs` is new. Configuration
and VM commitment/metering changes are in the already modified `arch/{config,vm}.rs`.
GPU inventory construction explicitly rejects fixed-code mode. The associated
optional-preprocessed-AIR recursion fix is recorded separately in
[the recursion notice](../openvm-recursion-circuit/PATCH.md).
