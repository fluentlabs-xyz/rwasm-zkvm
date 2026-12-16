//! Wasm bridge for the pinned OpenVM modular/point algorithms.
use openvm_algebra_guest::IntMod;
use rwasm_openvm_crypto_abi::{ModularOp, COORDINATE_MODULUS, SCALAR_MODULUS};

// A 256-bit encoding needs at most one subtraction for either admitted modulus.
fn normalize(value: &mut [u8; 32], modulus: &[u8; 32]) {
    if value.iter().rev().cmp(modulus.iter().rev()).is_lt() {
        return;
    }
    let mut borrow = 0i16;
    for (a, b) in value.iter_mut().zip(modulus) {
        let v = *a as i16 - *b as i16 - borrow;
        *a = v as u8;
        borrow = (v < 0) as i16;
    }
}
/// Inputs are copied before writing dst, including when dst aliases either operand.
pub unsafe fn modular(
    op: ModularOp,
    modulus: &[u8; 32],
    dst: *mut u8,
    left: *const u8,
    right: *const u8,
) -> bool {
    let index = if modulus == &COORDINATE_MODULUS {
        0
    } else {
        assert_eq!(modulus, &SCALAR_MODULUS, "unsupported Wasm modulus");
        1
    };
    // The intrinsic reads both sources before writing dst. Keep normal canonical
    // values in place; only unchecked encodings need temporary normalized copies.
    let canonical = |ptr: *const u8| {
        core::slice::from_raw_parts(ptr, 32)
            .iter()
            .rev()
            .cmp(modulus.iter().rev())
            .is_lt()
    };
    if op == ModularOp::Equal || (canonical(left) && canonical(right)) {
        return rwasm_openvm_crypto_abi::modular(index, op as u32, dst, left, right) != 0;
    }
    let mut a = core::ptr::read_unaligned(left as *const [u8; 32]);
    let mut b = core::ptr::read_unaligned(right as *const [u8; 32]);
    normalize(&mut a, modulus);
    normalize(&mut b, modulus);
    rwasm_openvm_crypto_abi::modular(index, op as u32, dst, a.as_ptr(), b.as_ptr()) != 0
}
#[link(wasm_import_module = "fluentbase_v1preview")]
extern "C" {
    fn _secp256k1_add(left: *mut u8, right: *const u8);
    fn _secp256k1_double(point: *mut u8);
}
pub unsafe fn point_add(dst: *mut u8, left: *const u8, right: *const u8) {
    if core::ptr::eq(dst, left) {
        _secp256k1_add(dst, right);
        return;
    }
    let mut a = core::ptr::read_unaligned(left as *const [u8; 64]);
    _secp256k1_add(a.as_mut_ptr(), right);
    core::ptr::write_unaligned(dst as *mut [u8; 64], a);
}
pub unsafe fn point_double(dst: *mut u8, point: *const u8) {
    if core::ptr::eq(dst, point) {
        _secp256k1_double(dst);
        return;
    }
    let mut a = core::ptr::read_unaligned(point as *const [u8; 64]);
    _secp256k1_double(a.as_mut_ptr());
    core::ptr::write_unaligned(dst as *mut [u8; 64], a);
}
/// Square-root witness generation is untrusted. The native ABI constrains the
/// result, its canonical encoding and the nonresidue certificate for None.
pub fn sqrt<T: IntMod>(value: &T) -> Option<T> {
    let modulus: [u8; 32] = T::MODULUS.as_ref().try_into().expect("32-byte field");
    let index = if modulus == COORDINATE_MODULUS {
        0
    } else {
        assert_eq!(modulus, SCALAR_MODULUS, "unsupported Wasm modulus");
        1
    };
    let mut input: [u8; 32] = value
        .as_le_bytes_unchecked()
        .try_into()
        .expect("32-byte field");
    normalize(&mut input, &modulus);
    let mut root = [0u8; 32];
    let success = unsafe {
        rwasm_openvm_crypto_abi::modular(
            index,
            ModularOp::Sqrt as u32,
            root.as_mut_ptr(),
            input.as_ptr(),
            core::ptr::null(),
        )
    };
    (success == 1).then(|| T::from_le_bytes_unchecked(&root))
}
