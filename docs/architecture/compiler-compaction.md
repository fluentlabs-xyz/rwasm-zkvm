# Compiler compaction and exact trace accounting

The canonical rWasm format and OpenVM circuit configuration are unchanged. These
optimizations operate in the native lowerer, under the existing `optimize_memory`
compiler policy and stack-cache policy. The verifier reconstructs the executable;
it does not accept a prover-supplied jump table or helper image.

## Shared unaligned memory code

General lowering keeps whole-access bounds checks before either access path. A common
aligned word access uses a direct OpenVM load/store. Its fast branch skips a short
native call and falls through after the direct access. The unaligned path calls a shared
byte-assembly routine, preserving little-endian loads and atomic out-of-bounds stores.
Halfword and byte accesses retain their existing lowering.

Helpers are specialized on the existing scratch-register assignment, so live operand
cache values need no argument copies or spills. Native JAL supplies the return PC in a
separate scratch register. The helper does not nest calls or overwrite that register;
JALR returns to the following instruction. There is no guest-writable return-address cell.

The lowerer groups helpers near their callers after roughly 32,768 emitted native
instructions and before host routines that may emit large bodies. Fallthrough skips each
helper group. Every call displacement is checked against the native JAL range. Register
allocation and frame-relative memory relocation retain their existing isolation rules.

## Protected branch tables

Branch tables with at least eight entries use the compiler-owned PC array. The unsigned
index is clamped to the default entry, and the array supplies the destination for JALR.
The whole canonical table is validated before lowering. Its selected PCs are initialized
from final native labels and authenticated by the executable's initial-memory commitment.
Guest linear-memory stores cannot reach this array. Smaller tables retain comparisons.

## Exact execution budgets

Fuel/gas and the service execution budget remain separate. Disabling outer fuel does not
disable the service bound. Every canonical instruction still costs one service step.

The lowerer accumulates charges through linear cached code and emits a subtraction before
native branches, traps, canonical control transfers and outcomes. Non-simple instructions
are charged before their native bodies, so a reusable helper does not accidentally charge
only its first caller. Branch targets and IR entries delimit accounting blocks. A batch
contains at most 65,535 steps, including on long straight-line blocks. Traps therefore pay
only their executed prefix, and the existing signed-counter check still enforces the exact
budget boundary before publishing an outcome.

The operand cache now keeps global gets/sets within a block and discards dead slots at
bulk drops. Calls, frame interruptions and control-flow joins continue to materialize the
required stack. The experimental register-IR option remains disabled by default.

## Validation and inspection

The `compaction` integration suite covers aligned and unaligned memory, the last legal
buffer, atomic failures, helper groups spanning large blocks, every branch-table case,
unsigned default indices, exact small budgets, batches above 65,535 steps, and real-proof
binding to the selected program and invocation. Existing control-flow, memory, store,
register-IR, continuation and crypto suites remain applicable.

The full-STF host supports compilation-only inspection:

```sh
target/release/prove-general-stf rwasm inspect /path/to/fixture /path/to/report
```

This mode builds the authenticated executable and reports slot count, defined instruction
count and padded program-table height. It neither executes the guest nor generates a proof.
Program size and executed instruction count are distinct: reducing code without crossing a
power-of-two boundary does not reduce the program-table height. Comparative proof timing
must be measured separately on an idle machine.
