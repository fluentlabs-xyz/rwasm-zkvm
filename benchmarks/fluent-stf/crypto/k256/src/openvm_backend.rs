//! Safe fixed-size wrapper around the canonical Fluentbase modular multiplication ABI.
#[cfg(target_arch = "wasm32")]
#[allow(unsafe_code)]
#[inline(always)]
pub(crate) fn multiply(left: &mut [u8; 32], right: &[u8; 32], modulus: &[u8; 32]) {
    #[link(wasm_import_module = "fluentbase_v1preview")]
    extern "C" {
        fn _uint256_mul_mod(left: *mut u8, right: *const u8, modulus: *const u8);
    }
    // All buffers are live 32-byte arrays. The import reads both operands/modulus
    // before replacing the first operand and preserves the canonical memory bounds.
    unsafe { _uint256_mul_mod(left.as_mut_ptr(), right.as_ptr(), modulus.as_ptr()) };
}

#[cfg(target_os = "zkvm")]
openvm_algebra_guest::moduli_macros::moduli_declare! {
    Secp256k1Field { modulus = "0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F" }
}
#[cfg(target_os = "zkvm")]
#[inline(always)]
pub(crate) fn multiply(left: &mut [u8; 32], right: &[u8; 32], modulus: &[u8; 32]) {
    use openvm_algebra_guest::IntMod;
    // Only normalized field encodings reach this private backend. Copy directly into
    // the field representation; the result's as_le_bytes still constrains reduction.
    let _ = modulus;
    let x = Secp256k1Field::from_const_bytes(*left);
    let y = Secp256k1Field::from_const_bytes(*right);
    left.copy_from_slice((&x * &y).as_le_bytes());
}
