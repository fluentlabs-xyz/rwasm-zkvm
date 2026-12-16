# RustCrypto Keccak patches

Sources: crates.io `keccak` 0.1.6 (checksum `cb26cec98cce3a3d96cbb7bced3c4b16e3d13f27ec56dbd62cbc8f39cfb9d653`) and 0.2.2 (`d8f198d1db720e4940b5a493201d199d9f24f568f8f746bd13706243a2f71598`). Original source, README and MIT/Apache license files are retained. The manifests omit development-only dependencies.

Changes: add the exact pinned `openvm-keccak256-guest` dependency for `target_os = "zkvm"`; dispatch full Keccak-f1600 to its constrained instruction. In 0.1.6 only `f1600` changes. In 0.2.2 `with_p1600::<24>` changes; other round counts keep the upstream implementation. On Wasm, the same full permutation calls the existing `fluentbase_v1preview._keccak256_permute` import, which the General backend lowers to the same constrained Keccak instruction. This shares the pinned 25-lane little-endian ABI; reduced-round permutations retain software behavior. Host behavior is unchanged. No digest algorithm or witness computation is replaced with an unchecked host result.

The host must enable the matching Keccak circuit/transpiler. The full-block fixture golden values and real proofs test the zkVM path, including streaming hashes of large runtime preimages. These patches are confined to the full-STF guest workspace.


# aHash cache seeding

`ahash/` retains crates.io 0.8.12 (MIT OR Apache-2.0). Source is copied from the registry package without build artifacts; licenses and original manifest are retained. Guest-only `get_fixed_seeds` uses the upstream PI/PI2 constants, as its no-entropy fallback does. Host behavior is unchanged. This affects non-cryptographic interpreter-cache hashing, not signatures or authenticated state hashing. All other Wasm entropy requests fail explicitly. The source change is limited to `src/random_state.rs`.

# Signature recovery acceleration

`k256-openvm/` retains the source files from OpenVM's `guest-libs/k256` at
`05f3b73e7294fbb6d38155abafc98f1fe2bcfb73` (RustCrypto k256 API version 0.13.4,
MIT OR Apache-2.0). The standalone manifest expands upstream workspace dependency pins.
Compatibility additions are confined to `src/lib.rs` (FieldBytes and FieldElement facade
used by the legacy Fluentbase/SP1 precompile helpers) and `src/scalar.rs` (inherent
zero-safe inversion). The arithmetic, ECDSA recovery, point operations and validation
remain upstream OpenVM code. The isolated RV32 guests and the full-ECC Wasm guest select this dependency. The field-only guests retain RustCrypto.

`k256/` retains crates.io RustCrypto k256 0.13.4 and its licenses. Development-only
bench targets were removed from the manifest. On wasm32, `FieldElement10x26::mul` and
`square` normalize and encode operands, call the canonical `_uint256_mul_mod` import,
and decode the result. `src/openvm_backend.rs` confines the unsafe import call to a
safe wrapper over three live 32-byte arrays; unsafe remains forbidden on ordinary hosts and denied in proof guests, with the
explicit allowance confined to the private import/intrinsic backend. The field-only RV32 control uses the identical normalization and recovery algorithm, with the same multiplication delegated to OpenVM modular arithmetic. Host code and the 64-bit backend are unchanged.
The recovery algorithm and signature validation rules are unchanged.

The full-Wasm host explicitly selects `executable_with_native_crypto`. Modular index
zero is secp256k1's coordinate modulus. Only that modulus and canonical operands take
the constrained MUL path; arbitrary moduli, zero modulus and noncanonical inputs retain
the general arithmetic implementation. All reads and writes preserve canonical bounds,
alignment and aliasing semantics. Prover and verifier select the same circuit parameters
and reconstruct the executable independently. This is primitive arithmetic acceleration;
no recovered key or signature validity is supplied as an unchecked host result.


# Wasm backend for OpenVM k256

`wasm-moduli-macros/` and `wasm-sw-macros/` copy the respective OpenVM macro sources
at `05f3b73e7294fbb6d38155abafc98f1fe2bcfb73`, with the original MIT and Apache licenses.
Only the full-ECC Wasm workspace patches these packages. Manifests expand upstream pins.
Additional wasm32 branches route arithmetic and point operations through
`k256-openvm/src/wasm.rs`; host and RV32 instruction dispatch remain unchanged.
The generic OpenVM recovery, point/windowing, parsing and validation logic is reused.

The Wasm modular backend supports only secp256k1 p and n. It uses the separately
versioned `rwasm_openvm_crypto_v1.modular` ABI from `crates/crypto-abi`, without
repurposing chain syscall IDs. It normalizes unchecked arithmetic operands and
constrains canonical inputs/results; equality preserves the original canonicality
requirement. All source buffers are consumed before destination writes. Ordinary
compiler constructors reject these imports; the explicit full-crypto compiler profile
and matching executable constructor bind the capability into the code commitment.
The verifier reconstructs that same executable rather than trusting a supplied helper.

Wasm square roots use the shared ABI's Sqrt operation. It obtains the pinned SDK's
untrusted square-root hints, checks canonical roots and their equations, and proves
nonresidue certificates on the failure path. The even-root result is deterministic.
Aligned guest/scratch crypto transfers use word copies with an unaligned fallback. Native OpenVM ECC instructions accelerate the existing canonical
`_secp256k1_add` and `_secp256k1_double` imports. The low-level chain ABI's degenerate
zero-inverse and off-curve formula behavior is preserved by constrained modular
subtractions; equal-point addition retains its existing malformed-input halt.
This profile requires both p/n modular circuits and the secp256k1 ECC circuit.
No signature validity, key or square root is accepted as an unchecked host result.

`general-wasm-field/` is the separately locked previous field-only control, sharing the
STF source entrypoint with the full-ECC guest. `rwasm-field` selects it in the matrix.
