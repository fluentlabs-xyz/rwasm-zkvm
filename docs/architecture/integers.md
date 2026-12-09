# Extended i32 execution on OpenVM

The native backend supports the complete base i32 arithmetic/selection set, including division/remainder. These use the existing OpenVM RV32 ALU, shift and less-than chips. No guest interpreter, custom AIR or host-computed result is introduced.

| Canonical operation | Proved lowering | Important cases |
|---|---|---|
| `eq`, `ne`, `eqz` | XOR and unsigned less-than against zero, with boolean inversion where needed | Equal operands, zero, negative bit patterns; results are 0 or 1 |
| `lt_s/u`, `gt_s/u`, `le_s/u`, `ge_s/u` | Signed/unsigned less-than, swapping operands and/or inverting its boolean result | Signed minimum/maximum, equal operands, high-bit values |
| `shl`, `shr_s`, `shr_u` | Native RV32 shifts | Count uses only its low five bits; arithmetic right shift preserves the sign |
| `rotl`, `rotr` | Opposite shifts by `count` and wrapping `-count`, then OR | Counts 0, 32 and multiples of 32 return the original value |
| `extend8_s`, `extend16_s` | Left shift by 24/16, then arithmetic right shift by the same amount | Sign bit of the low byte/halfword; higher source bits are discarded |
| `popcnt` | SWAR masks, shifts, additions and subtraction | Counts all 32 bits, returning 0 through 32 |
| `clz` | Spread the highest set bit downwards; subtract its population count from 32 | `clz(0) = 32` |
| `ctz` | Population count of wrapping `(x & -x) - 1` | `ctz(0) = 32` |
| `select` | Convert the condition to a boolean and then an all-zero/all-one mask; select through XOR/AND | Every nonzero i32 condition selects the first value, including negative values |

Constants are committed directly in the native instructions. Both the prover and verifier independently regenerate the same instruction sequences. The code identity still uses the pinned rWasm 0.7.3 compiler/runtime revision.

## Registers and bounds

The stack retains physical register aliases. A single-instruction binary operation may reuse a consumed source register because RV32 reads its operands before writing the result. Composite operations additionally reserve their consumed sources and intermediate registers. These reservations are released after each canonical opcode, while any result or other live alias remains protected by the stack.

The optimized path has 31 writable registers; intermediate values count against that limit. When register pressure exceeds it, lowering selects the general native path with a memory-backed operand stack. Constants use OpenVM ALU immediates when the word has zero/one upper limbs, or native LUI followed by a low-bit OR. The immediate adapter requires its third byte to be 0 or 255; an arbitrary 24-bit immediate is invalid. There is no fixed-size constant pool. Native-code expansion is independently capped by the authenticated resource profile.

## Validation

`crates/zkvm/tests/integer.rs` compares full result/status/consumed-fuel/remaining-fuel outcomes with the canonical interpreter. It covers signed and unsigned comparison boundaries, shifts above 31, every power of two and adjacent words, deterministic random words, sign-extension boundaries, arbitrary nonzero selection conditions, dead operands, live aliases, long chains and register pressure. Each semantic case is checked at zero fuel, just below the exact required fuel, the exact charge, one above it and `u64::MAX`.

`crates/zkvm/tests/proof.rs` proves a combined program containing all 22 new opcodes and verifies that the shift and less-than AIRs appear in its trace metrics. It rejects changed input, fuel, code and claimed results. Two additional real proofs exercise `fixtures/bitmix.wat` at zero-count and high-bit boundaries. Existing wrapping arithmetic, trap, fuel and long-chain proof tests remain in the suite.

A historical [single-proof smoke record](../benchmarks/2026-12-04-bitmix-macos-arm64.json) saves the integer-only milestone's outcome, trace cells, proof size, timings, fresh-process verification and source/binary fingerprints. It uses statement `v2` and is a correctness sample, not a throughput benchmark or a new cross-VM comparison. The later [store-state milestone](memory.md) expands the tests and uses statement `v3`.

To reproduce that fixture:

```sh
cargo build --release --locked -p rwasm-benchmarks --bin rwasm-native-bench --bin rwasm-openvm
mkdir -p artifacts/integer
RAYON_NUM_THREADS=8 target/release/rwasm-native-bench fixtures/bitmix.wat main 10000 artifacts/integer/bitmix.json artifacts/integer/bitmix.bin 2147483648 4294967295 2
RAYON_NUM_THREADS=8 target/release/rwasm-openvm verify fixtures/bitmix.wat main 10000 artifacts/integer/bitmix.bin 2147483648 4294967295 2
```

At the integer-only commit `274639e`, the `v2` statement and prior instruction sequences stayed compatible; an existing serialized 512-add receipt was checked in a fresh verifier process. The current `v4`/`general/v2` statements require those receipts to be regenerated. Dependency pins, public-output layout and default proof configuration remain unchanged. These tests support the implementation but are not a lowering soundness proof or audit.

## Division and wider integers

Signed/unsigned i32 division and remainder use OpenVM's RV32 DivRem chips. A proved zero-divisor check precedes every operation; signed division also checks `INT_MIN / -1`. Signed remainder for that pair returns zero. Multiply, multiply-high and division use the RV32 multiplication adapter encoding (`d=1`, `e=0`), rather than the ALU adapter encoding.

The general native path runs the canonical i64 snippets directly, including their branches and nested calls. Widened u32 add/sub/multiply produce both limbs; bitwise i64 primitives operate on both limbs. 128-bit add/sub propagate proved carry/borrow bits. Wide multiplication accumulates four u32 products using low/high multiplication chips; signed products apply two's-complement corrections to the high limbs. See `crates/zkvm/tests/i64.rs` for low/high-word observations, traps and real proofs.
