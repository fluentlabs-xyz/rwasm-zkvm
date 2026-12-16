// Fork of RustCrypto's k256 crate https://docs.rs/k256/latest/k256/
// that uses zkvm instructions

#![no_std]
extern crate alloc;

use elliptic_curve::{consts::U32, point::PointCompression, Curve, CurveArithmetic, PrimeCurve};

mod coord;
mod internal;
mod point;
mod scalar;

#[cfg(feature = "ecdsa-core")]
pub mod ecdsa;

pub use elliptic_curve::{self, bigint::U256};
// Needs to be public so that the `sw_init` macro can access it
pub use internal::{
    Secp256k1Coord, Secp256k1Point, Secp256k1Point as AffinePoint,
    Secp256k1Point as ProjectivePoint, Secp256k1Scalar as Scalar, Secp256k1Scalar,
};

// -- Define the ZST for implementing the elliptic curve traits --
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, PartialOrd, Ord)]
pub struct Secp256k1;

// --- Implement the Curve trait on Secp256k1 ---

/// Order of the secp256k1 elliptic curve in hexadecimal.
const ORDER_HEX: &str = "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141";

/// Order of the secp256k1 elliptic curve.
const ORDER: U256 = U256::from_be_hex(ORDER_HEX);

impl Curve for Secp256k1 {
    /// 32-byte serialized field elements.
    type FieldBytesSize = U32;

    type Uint = U256;

    /// Curve order.
    const ORDER: U256 = ORDER;
}

impl PrimeCurve for Secp256k1 {}

impl CurveArithmetic for Secp256k1 {
    type AffinePoint = AffinePoint;
    type ProjectivePoint = ProjectivePoint;
    type Scalar = Scalar;
}

impl PointCompression for Secp256k1 {
    /// secp256k1 points are typically compressed.
    const COMPRESS_POINTS: bool = true;
}

/// SEC1-encoded secp256k1 (K-256) curve point.
pub type EncodedPoint = elliptic_curve::sec1::EncodedPoint<Secp256k1>;

/// RustCrypto-compatible field-byte representation.
pub type FieldBytes = elliptic_curve::FieldBytes<Secp256k1>;

/// Compatibility surface used by the legacy Fluentbase precompile dependency.
/// Arithmetic and roots still use OpenVM's constrained field implementation.
#[derive(Clone, Copy)]
pub struct FieldElement(Secp256k1Coord);
impl FieldElement {
    pub fn from_bytes(bytes: &FieldBytes) -> elliptic_curve::subtle::CtOption<Self> {
        use openvm_algebra_guest::IntMod;
        let value = Secp256k1Coord::from_be_bytes(bytes);
        elliptic_curve::subtle::CtOption::new(
            Self(value.clone().unwrap_or(Secp256k1Coord::ZERO)),
            elliptic_curve::subtle::Choice::from(value.is_some() as u8),
        )
    }
    pub fn sqrt(&self) -> elliptic_curve::subtle::CtOption<Self> {
        use openvm_algebra_guest::{IntMod, Sqrt};
        let value = self.0.sqrt();
        elliptic_curve::subtle::CtOption::new(
            Self(value.clone().unwrap_or(Secp256k1Coord::ZERO)),
            elliptic_curve::subtle::Choice::from(value.is_some() as u8),
        )
    }
    pub fn normalize(&self) -> Self {
        use openvm_algebra_guest::IntMod;
        Self(self.0.clone() + Secp256k1Coord::ZERO)
    }
    pub fn to_bytes(&self) -> FieldBytes {
        use openvm_algebra_guest::IntMod;
        self.0.to_be_bytes().into()
    }
}

impl FieldElement {
    pub fn is_zero(&self) -> elliptic_curve::subtle::Choice {
        use elliptic_curve::subtle::ConstantTimeEq;
        use openvm_algebra_guest::IntMod;
        self.0.ct_eq(&Secp256k1Coord::ZERO)
    }
    pub fn is_odd(&self) -> elliptic_curve::subtle::Choice {
        elliptic_curve::subtle::Choice::from(self.normalize().to_bytes()[31] & 1)
    }
    pub fn negate(&self, _magnitude: u32) -> Self {
        Self(-self.0)
    }
}
impl core::ops::Mul for FieldElement {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm;
