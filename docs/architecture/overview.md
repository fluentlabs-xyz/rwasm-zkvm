# Architecture

```mermaid
flowchart LR
    W[Validated Wasm] --> R[Canonical rWasm compiler]
    R --> L[Deterministic native lowering]
    L --> O[OpenVM instructions]
    I[Expected invocation] --> M[Committed initial memory]
    O --> P[OpenVM CPU STARK prover]
    M --> P
    P --> S[Serialized receipt]
    S --> V[Independent verifier]
    W --> V
    I --> V
    V --> A[Authenticated outcome]
```

The verifier rebuilds compilation and lowering from expected source and policy.
It reconstructs the program and initial-memory commitments, verifies each STARK
segment and authenticates public output against proved final memory.

## Ownership

| Location | Responsibility |
|---|---|
| `crates/zkvm/src/program.rs` | Canonical compilation, resource policy and code identity |
| `crates/zkvm/src/lower/` | Direct native lowering and proved arithmetic/control/crypto helpers |
| `crates/zkvm/src/layout.rs` | Checked allocation of guest and runtime memory regions |
| `crates/zkvm/src/syscall/` | Canonical import definitions, crypto parameters and independent oracles |
| `crates/zkvm/src/proof.rs` | Circuit setup, execution, proving, serialization and verification |
| `crates/cli/` | File/JSON interface and independent-process integration checks |
| `benchmarks/native/` | Native and general-path benchmark clients |

Straight-line code can retain stack values as register aliases. General programs
use proved operand/call stacks and isolated mutable memory regions. Both paths
produce native OpenVM instructions. The expected invocation lives in committed
initial memory, so changing inputs or fuel does not change the program commitment.

The canonical interpreter is an independent execution oracle in validation. Its
host-side computation does not substitute for proof constraints. See
[lowering](lowering.md), [memory](memory.md), [syscalls](../reference/syscalls.md)
and the [exact statement](../security/soundness.md).
