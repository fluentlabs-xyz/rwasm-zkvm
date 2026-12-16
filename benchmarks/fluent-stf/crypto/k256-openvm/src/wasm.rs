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
    let mut a = core::ptr::read_unaligned(left as *const [u8; 64]);
    let b = core::ptr::read_unaligned(right as *const [u8; 64]);
    _secp256k1_add(a.as_mut_ptr(), b.as_ptr());
    core::ptr::write_unaligned(dst as *mut [u8; 64], a);
}
pub unsafe fn point_double(dst: *mut u8, point: *const u8) {
    let mut a = core::ptr::read_unaligned(point as *const [u8; 64]);
    _secp256k1_double(a.as_mut_ptr());
    core::ptr::write_unaligned(dst as *mut [u8; 64], a);
}
fn shift(value: &mut [u8; 32]) {
    let mut high = 0;
    for v in value.iter_mut().rev() {
        let next = *v & 1;
        *v = (*v >> 1) | (high << 7);
        high = next;
    }
}
fn decrement(value: &mut [u8; 32]) {
    for v in value {
        let (next, borrow) = v.overflowing_sub(1);
        *v = next;
        if !borrow {
            break;
        }
    }
}
fn increment(value: &mut [u8; 32]) {
    for v in value {
        let (next, carry) = v.overflowing_add(1);
        *v = next;
        if !carry {
            break;
        }
    }
}
fn pow<T: IntMod>(value: &T, exponent: &[u8; 32]) -> T {
    let mut result = T::ONE;
    for byte in exponent.iter().rev() {
        for bit in (0..8).rev() {
            result = result.clone() * result;
            if byte & (1 << bit) != 0 {
                result = result * value.clone();
            }
        }
    }
    result
}
// Deterministic Tonelli-Shanks, with a shorter p == 3 mod 4 path. Every arithmetic
// operation goes through the constrained modular ABI; no square-root hint is trusted.
pub fn sqrt<T: IntMod>(value: &T) -> Option<T> {
    if value == &T::ZERO {
        return Some(T::ZERO);
    }
    let modulus: [u8; 32] = T::MODULUS.as_ref().try_into().expect("32-byte field");
    if modulus[0] & 3 == 3 {
        let mut exponent = modulus;
        increment(&mut exponent);
        shift(&mut exponent);
        shift(&mut exponent);
        let root = pow(value, &exponent);
        return (root.clone() * root.clone() == *value).then_some(root);
    }
    let mut q = modulus;
    decrement(&mut q);
    let mut m = 0;
    while q[0] & 1 == 0 {
        shift(&mut q);
        m += 1;
    }
    let mut legendre = modulus;
    decrement(&mut legendre);
    shift(&mut legendre);
    let minus_one = -T::ONE;
    if pow(value, &legendre) != T::ONE {
        return None;
    }
    let mut z = T::from_u8(2);
    while pow(&z, &legendre) != minus_one {
        z += T::ONE;
    }
    let mut c = pow(&z, &q);
    let mut exponent = q;
    increment(&mut exponent);
    shift(&mut exponent);
    let mut root = pow(value, &exponent);
    let mut t = pow(value, &q);
    while t != T::ONE {
        let mut i = 1;
        let mut square = t.clone() * t.clone();
        while square != T::ONE {
            square = square.clone() * square;
            i += 1;
            if i >= m {
                return None;
            }
        }
        let mut b = c.clone();
        for _ in 0..(m - i - 1) {
            b = b.clone() * b;
        }
        root *= b.clone();
        c = b.clone() * b;
        t *= c.clone();
        m = i;
    }
    Some(root)
}
