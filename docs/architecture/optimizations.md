# Lowering optimizations and optional fuel

`CompilerOptions` is a verifier-selected policy included in the code identity.
Fuel is enabled by default. Register caching, eligible initialization folding and
memory optimizations are also enabled by default. The independent verifier must
use the same options as the prover. An option supplied by a receipt is never
accepted as the verifier's policy.

## Optional fuel

Use `--no-fuel` on both CLI commands, or set `CompilerOptions::fuel_metering` to
`false` through `RwasmProgram::compile_with_options` or
`compile_fluent_with_options`. The compiler omits instruction and builtin fuel
instrumentation; the lowerer omits fuel-register initialization and outcome
arithmetic. This differs from supplying an enormous fuel limit, which still
executes the metering instructions.

The positional fuel argument remains accepted for CLI compatibility and is ignored
in this profile. Fuel consumed/remaining fields are zero and make no metering
claim. Programs that observe remaining fuel or manually charge it are rejected
when fuel is disabled, including references in otherwise unused compiled code.
Their behavior cannot be silently treated as equivalent to an unmetered program.

The separate canonical instruction budget and memory/code admission limits remain
enforced. Removing fuel therefore does not disable the proof's work bound or
memory safety. CPU/proof parameters and circuit constraints remain unchanged.

```rust,ignore
use rwasm_openvm::{CompilerOptions, ResourceLimits, RwasmProgram};
let program = RwasmProgram::compile_with_options(
    &wasm, "main", ResourceLimits::default(),
    CompilerOptions { fuel_metering: false, ..Default::default() },
)?;
```

## Stack and local promotion

The general lowerer caches up to ten stack/local slots in physical RV32 registers
within a basic block. Aliases keep their registers alive. Cache pressure evicts a
slot, storing it only if dirty. Logical stack offsets are tracked while physical
stack-pointer updates are folded into one update at a block boundary.

Dirty slots are spilled at branch targets, calls and other operations that require
the physical stack. Branches, function references and table entries identify block
leaders. Bounds checks are retained when execution reaches a new stack-depth
extreme; previously established depths are reused. Trapping operations preserve
canonical guest-memory side effects, fuel, status and error precedence.

## Control-flow register IR

`register_ir` is opt-in and independent of `stack_cache`. The chess comparison
did not establish a proving improvement, so the previous lowerer remains the default.
The compiler builds connected control-flow regions from canonical rWasm instructions, resolves
stack heights, and expresses operand/local slots as mutable virtual registers.
Regions with internal branches or loops use backward liveness and interference
coloring to retain values in physical registers across edges. Join values occupy
consistent registers; their values are computed by the executed predecessor.
Straight-line regions retain the existing alias cache to avoid extra copies.

A region uses a fixed stack-pointer anchor. Every external entry normalizes the
pointer and loads its live incoming slots. Internal branches skip those entry
loads. Exits store modified promoted slots that remain on the canonical stack and
restore the physical pointer. Calls, recursion, syscalls, wide snippets and complex
store operations use the existing native lowering with the physical stack.
Uncolored slots remain in private stack memory. This is an internal compiler IR;
the canonical rWasm bytecode, runtime revision and OpenVM RV32 circuits are unchanged.

The compiler considers at most 64 slot candidates per region and assigns up to ten
physical registers, reusing registers across disjoint lifetimes. Components with
inconsistent stack heights or coordinates outside the bounded displacement range
retain the original native lowering. These bounds limit optimization, rather than
accepted rWasm semantics. A forward must-analysis retains only stack-depth checks
established on every incoming edge. Memory facts are invalidated at control-flow
joins. Fuel charges, canonical instruction-budget accounting, traps and guest-memory
side effects remain in their original order.

For a controlled comparison, pass `--compiler-options options.json` to both prove
and verify with `{"register_ir": true}`. The verifier independently derives the IR
and allocation; a receipt cannot select its own compiler policy. Lowering metrics
include `register_ir_nodes` and `register_ir_regions`; these are static coverage,
not dynamic instruction counts. This implementation retains the RV32 register bank;
it does not add powdr-style frame-relative registers or dedicated 64-bit circuits.

## Constant initialization

For unmetered programs, the compiler may partially evaluate its input-independent
initialization prologue. The supported evaluator handles constant memory, globals,
tables, function references and segment-drop state. It has an iteration bound and
never runs the application or reads invocation inputs. The verifier independently
reconstructs the resulting initial memory from its expected Wasm and policy.

An unsupported or trapping initializer keeps the original proved initializer path.
Metered programs always keep that path, preserving low-fuel failures and partial
initialization effects. Successful precomputed initialization still deducts its
exact canonical instruction count from the separate service budget.

## Memory access and image optimization

Constant-address accesses can omit bounds checks when the declared minimum memory
already proves the complete access in range. Constant alignment chooses a direct
word/halfword access or the existing byte path. A successful range check can cover
later accesses on the same unchanged base register in the same basic block. Facts
are invalidated on register writes/reuse and at control-flow boundaries.

After precomputing initialization, a source data/element blob is omitted only when
the body contains no corresponding `memory.init`/`table.init` operation. Guest
memory cannot address these private blobs. The indirect-call PC map contains only
function targets referenced by `ref.func` or the element section; direct control
transfers use patched instruction addresses. Function references remain checked
by the existing table bounds, null and signature constraints.

Empty output takes a constrained fast path that publishes the constant Keccak
digest of empty bytes. When an output-writing import exists, the runtime length
selects this path or the unchanged generic hash for nonempty data. If no writing
or forwarding import is declared, the compiler can omit the generic routine and
additionally constrain the length to zero. This covers indirect import references
conservatively. Public output length/digest authentication is unchanged.

`optimize_memory: false` disables these optimizations, including journal
specialization, not memory checks.

## Reproduction and compatibility

`CompilerOptions` also exposes `stack_cache`, `preinitialize` and `optimize_memory`
for controlled ablations. The CLI accepts `--compiler-options options.json` before
positional arguments. Omitted fields use defaults; unknown fields are rejected.
Options are processed in order, so a subsequent `--no-fuel` overrides the file.

`make bench-opt` runs serial chess ablations with archived binaries, source hashes,
full canonical outcome/memory comparisons, fresh-process verification and negative
input/code/receipt/fuel-profile checks. See the [benchmark guide](../../benchmarks/README.md).

The code-identity domain changed to `rwasm-openvm/code/v4`; options are authenticated
even when they do not change a particular module's instructions. Historical
receipts must use their recorded source snapshot. Regenerate receipts with the
current compiler rather than accepting old profile identities.
