# Native cryptography for Wasm guests

The full crypto profile maps explicit Wasm operations to the pinned OpenVM secp256k1 ECC
and modular-arithmetic circuits. Wasm application execution and its state model are unchanged.
It works with standalone General execution and does not require application interruptions.

The compiler and verifier select the profile explicitly:

```rust,ignore
let program = RwasmProgram::compile_fluent_with_native_crypto(
    &wasm, "main", context, limits, options,
)?;
let executable = program.executable_with_native_crypto(&[], fuel_limit)?;
```

Configure the SDK with the pinned secp256k1 coordinate modulus at modular index 0, its scalar
modulus at index 1, the secp256k1 ECC curve at index 0, and Keccak. The full-STF
[host configuration](../../benchmarks/fluent-stf/host/src/crypto.rs) is a working example.
The verifier rebuilds the executable from the approved Wasm, invocation, resource policy
and compiler profile. The profile marker and lowered instruction commitment bind this choice.
A prover-provided executable or recovered key is not an authenticated code identity.

## Guest ABI

`crates/crypto-abi` owns the separately versioned `rwasm_openvm_crypto_v1.modular` import:

```text
modular(index: i32, operation: i32, dst: i32, left: i32, right: i32) -> i32
```

Index 0 selects p and index 1 selects n. All operand/result buffers contain 32 little-endian
bytes. Operations are Add, Sub, Mul, Div, Equal and Sqrt, with selectors defined by the shared
`ModularOp` enum. Invalid indices/selectors, noncanonical operands and division by zero trap.
All operands are bounds-checked and consumed before writes, supporting aliases and unaligned
buffers. Arithmetic writes a canonical residue to dst and returns zero. Equal returns 0/1,
writes no memory and deliberately ignores dst. Canonicality is also enforced in the proof;
a congruent but unreduced result cannot cross the byte ABI.

Sqrt consumes only left and deliberately ignores right, including its address. It writes
an even canonical root and returns one for squares (including zero), or writes 32 zero
bytes and returns zero for non-squares. Both source and destination may be unaligned or
overlap. The even-root rule makes the observable result unique.

Witnesses come from the pinned SDK's untrusted square-root and nonresidue hints. The
lowering checks the success flag, canonical encoding and squared-root equation. A failure
claim additionally requires nonzero input, a nonresidue with Euler criterion -1, and a
root of input times that nonresidue. The nonresidue proof runs only for non-square inputs;
normal sender recovery does not pay for modular exponentiation. No hint bypasses these
checks. Aligned guest/scratch transfers use unrolled word copies; unaligned transfers
retain their byte-copy fallback. Bounds and read-before-write alias semantics apply to
both paths.

This import is a proof-target extension, not a new Fluentbase chain syscall. Ordinary compiler
constructors, including admitted contract construction, reject it. The original constructor
plus `executable_with_native_crypto` retains its existing coordinate-MUL optimization and
arbitrary-modulus fallback. Existing fuel and memory policies remain enforced; this extension
has no chain gas schedule and is selected explicitly for the trusted STF root build.

## Recovery implementation

The [Wasm k256 backend](../../benchmarks/fluent-stf/crypto/k256-openvm/src/wasm.rs) reuses the
pinned OpenVM recovery, point/windowing, parsing and validation logic. Its arithmetic dispatch
uses the modular ABI; its point operations use the existing `_secp256k1_add` and
`_secp256k1_double` imports, which this profile lowers to ECC instructions. Square roots use
the constrained Sqrt operation described above. Arithmetic
normalizes unchecked 256-bit encodings before dispatch; equality retains its canonical-input
requirement. Normal host and RV32 dispatch are unchanged.

The low-level chain curve ABI accepts some degenerate/off-curve inputs with a defined formula
using inverse(0)=0. The native lowering preserves those outputs through modular subtraction;
equal-point addition still reports the original malformed-input halt. The higher-level k256
implementation handles group identities before invoking native nonidentity operations.

The benchmark has separate full-ECC and field-only Wasm workspaces and artifacts. The latter
retains the original RustCrypto implementation as an execution-architecture control.
[Patch provenance and licenses](../../benchmarks/fluent-stf/crypto/NOTICE.md) ·
[Build and compare modes](../../benchmarks/fluent-stf/README.md#accelerated-signatures-and-matched-field-controls).
