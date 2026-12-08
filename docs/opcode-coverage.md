# Opcode implementation coverage

Pinned runtime: `56625487d1afbcf4cc6eba9391ea48b2bb6b59d9`, default build (`std`, without `fpu`). Its base ISA contains 94 opcode variants. All 92 pure variants have native lowerings. `Call` and `ReturnCall` are additionally lowered for the [allowlisted Fluentbase imports](fluentbase-imports.md) in the separate frame profile; the pure profile rejects them. The unit inventory classifies the 94 variants under the pure profile. This count describes implemented variants, not exhaustive execution/proof coverage or complete host ABI coverage.

| Family | Implemented semantics | Main validation |
|---|---|---|
| Stack/control | Constants, references, locals, drop/select, bulk locals, stack checks, branches, branch tables, returns | `control_flow`, `differential`, `integer` |
| Calls/signatures | Internal/indirect/tail calls, signature latch, null/bounds/signature traps, recursion bounds | `control_flow`, `store` |
| Fuel/traps | Immediate and stack fuel charges, exact u64 accounting and failures, pure terminal traps | `control_flow`, `general::tests`, upstream vectors |
| i32 | All arithmetic, comparisons, shifts, bit counts, division/remainder, sign extension | All 374 pinned official assertions, integer edge vectors, proof tests |
| Wider limbs | Wrap, widened add/sub/mul, two-limb bitwise operations, sign/zero-extended constants, 128-bit arithmetic | `i64` |
| Memory | Size/grow, narrow loads/stores, fill/copy/init/drop, unsigned nonwrapping bounds | `memory`, `store`, CLI |
| Globals | Default/initialized/mutable cells, including canonical i64 layout | `store`, i64/internal calls |
| Tables | Size/grow/get/set/fill/copy/init/drop, passive/active elements | `store` |

Canonical i64 Wasm operators expand into these base instructions and shared snippets. They execute as native OpenVM blocks, including snippet loops and nested calls. Tests observe both result limbs through the existing i32 public ABI.

Remaining boundaries:

- The Fluentbase profile supports 46 of 48 active imports: all 13 basic and 33 crypto imports, including signed host exits. `exec`/`resume` and interruptions remain rejected. The pure profile rejects all imports. There are no unauthenticated host-response witnesses.
- The optional FPU extension contains 70 additional variants and is disabled in this pinned canonical build. Floating-point arithmetic is not implemented. The default compiler's explicit `IllegalOpcode` behavior is preserved; this is not floating-point support.
- The pure public invocation ABI remains at most 16 i32 inputs and one i32 output. The Fluentbase profile also permits void entrypoints and authenticated byte output. Internal functions can use i64 and multiple results. Start functions remain rejected.
- Limits remain: one 64 MiB memory, 16 MiB Wasm, canonical stack/call bounds, and the selected [resource policy](capacity.md): by default 65,536 canonical instructions, 1,048,576 native instructions and an execution budget of 67,108,864 canonical instructions. This is not full Wasm conformance.
- Indirect tail calls follow the Wasm specification, which the pinned canonical interpreter does not for deep recursions; see [soundness](soundness.md#known-divergence-from-the-pinned-canonical-interpreter).

Real proof generation, interpreter differential checks, classification coverage and full conformance are distinct. Passing the inventory alone does not prove semantic correctness. See `artifacts/e2e/` for execution/proof reports and the recorded validation command log for the current checkout.
