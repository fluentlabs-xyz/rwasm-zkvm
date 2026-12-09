# Shared state with recursive app proofs

A, B and C are separate Wasm programs proved by the native rWasm backend. One
native Rust/RV32 STF kernel recursively verifies their proofs and validates the
storage journal:

```text
A writes slot 0 = 1
  B reads 1, then writes 2
    C reads 2, writes 3, returns bytes and reverts
  B reads 2 after C's rollback, then writes 4
A reads 4
Final committed slot 0 = 4
```

Raw module `_exec` inherits the root account's storage context. Each module keeps
its own linear memory. C's return bytes and consumed fuel survive its failed
call; its storage changes do not. The operation hashes and selector are generated
from the pinned SDK constants, not duplicated in these Wasm templates.

```sh
RUSTC_WRAPPER= RAYON_NUM_THREADS=8 make -C examples/shared-state prove
```

The Makefile builds the native verification kernel with OpenVM's pinned toolchain,
proves the three apps, aggregates their proofs, proves the state transition with
OpenVM's deferred STARK verifier, serializes the final receipt and starts a fresh
verifier process. `make verify` checks the saved receipt. Artifacts live under
`artifacts/stf/`: the three Wasm modules, `kernel.elf`, `transition.proof` and
`metrics.json`. All of these proofs are real CPU STARK proofs.

The STF guest contains journal and proof-verification code. It does not execute an
rWasm/Wasm interpreter. Native app witness generation pauses at `_exec` and resumes
the same VM state after the scheduler handles the request; it does not replay a
canonical interpreter to discover calls.

This example proves the bounded [storage-transition kernel](../../docs/guides/stf.md).
It uses a committed complete storage snapshot, not a chain MPT root. Full transaction
validation, balances, high-level contract-call routing and the chain's gas schedule
remain integration work. These limits are explicit in the kernel's policy and ABI.

## Authenticated interruptions

```sh
RUSTC_WRAPPER= make continuations
RUSTC_WRAPPER= make verify-continuations
RUSTC_WRAPPER= make test-continuations
```

This runs the same A → B → C storage flow with a real proof fragment at every
`_exec`. The root retains suspended contexts, consumes each `_resume` handle once,
and gives repeated interruptions new IDs. Registers, stack, memory and fuel are
bound by matching OpenVM memory roots and PCs. Responses enter through constrained
witness reads in the next fragment. A native kernel verifies every fragment and
the storage journal inside one recursive proof. See the
[protocol guide](../../docs/guides/continuations.md).
