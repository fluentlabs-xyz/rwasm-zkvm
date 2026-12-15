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
remain upstream OpenVM code. Only the isolated RV32 proof guests select this dependency.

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
