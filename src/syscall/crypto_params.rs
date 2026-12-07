//! Syscall classification and public standard parameters. Host arithmetic here only derives
//! constants; all arithmetic on guest operands is emitted as constrained native instructions.
use fluentbase_types::SysFuncIdx;
use num_bigint::BigUint;
use num_traits::{One, Zero};
#[derive(Clone, Copy, Debug)]
pub(crate) enum Prime {
    Bn254,
    Bls12381,
    Secp256k1,
    Secp256r1,
    Ed25519,
}
impl Prime {
    pub(crate) fn bytes(self) -> usize {
        if matches!(self, Self::Bls12381) {
            48
        } else {
            32
        }
    }
    pub(crate) fn modulus(self) -> BigUint {
        match self {
            Self::Bn254=>BigUint::parse_bytes(b"21888242871839275222246405745257275088696311157297823662689037894645226208583",10).unwrap(),
            Self::Bls12381=>BigUint::parse_bytes(b"4002409555221667393417789825735904156556882819939007885332058136124031650490837864442687629129015664037894272559787",10).unwrap(),
            Self::Secp256k1=>(BigUint::one()<<256)-(BigUint::one()<<32)-977u32,
            Self::Secp256r1=>BigUint::parse_bytes(b"ffffffff00000001000000000000000000000000ffffffffffffffffffffffff",16).unwrap(),
            Self::Ed25519=>(BigUint::one()<<255)-19u32,
        }
    }
    pub(crate) fn a(self) -> BigUint {
        if matches!(self, Self::Secp256r1) {
            self.modulus() - 3u32
        } else {
            BigUint::zero()
        }
    }
    pub(crate) fn b(self) -> BigUint {
        match self {
            Self::Secp256k1 => 7u32.into(),
            Self::Bn254 => 3u32.into(),
            Self::Bls12381 => 4u32.into(),
            Self::Secp256r1 => BigUint::parse_bytes(
                b"5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b",
                16,
            )
            .unwrap(),
            Self::Ed25519 => BigUint::parse_bytes(
                b"37095705934669439343138083508754565189542113879843219016388785533085940283555",
                10,
            )
            .unwrap(),
        }
    }
}

pub(crate) const SHA_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
pub(crate) const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Classify by canonical enum variants, without assuming any numeric ID layout.
pub(crate) fn field_params(index: SysFuncIdx) -> Option<(Prime, bool, u32)> {
    use Prime::{Bls12381, Bn254};
    use SysFuncIdx::*;
    Some(match index {
        TOWER_FP1_BN254_ADD => (Bn254, false, 0),
        TOWER_FP1_BN254_SUB => (Bn254, false, 1),
        TOWER_FP1_BN254_MUL => (Bn254, false, 2),
        TOWER_FP1_BLS12381_ADD => (Bls12381, false, 0),
        TOWER_FP1_BLS12381_SUB => (Bls12381, false, 1),
        TOWER_FP1_BLS12381_MUL => (Bls12381, false, 2),
        TOWER_FP2_BN254_ADD => (Bn254, true, 0),
        TOWER_FP2_BN254_SUB => (Bn254, true, 1),
        TOWER_FP2_BN254_MUL => (Bn254, true, 2),
        TOWER_FP2_BLS12381_ADD => (Bls12381, true, 0),
        TOWER_FP2_BLS12381_SUB => (Bls12381, true, 1),
        TOWER_FP2_BLS12381_MUL => (Bls12381, true, 2),
        _ => return None,
    })
}

pub(crate) fn curve_params(index: SysFuncIdx) -> Option<(Prime, bool, bool)> {
    use Prime::*;
    use SysFuncIdx::*;
    Some(match index {
        ED25519_DECOMPRESS => (Ed25519, true, false),
        ED25519_ADD => (Ed25519, false, false),
        SECP256K1_ADD => (Secp256k1, false, false),
        SECP256K1_DECOMPRESS => (Secp256k1, true, false),
        SECP256K1_DOUBLE => (Secp256k1, false, true),
        SECP256R1_ADD => (Secp256r1, false, false),
        SECP256R1_DECOMPRESS => (Secp256r1, true, false),
        SECP256R1_DOUBLE => (Secp256r1, false, true),
        BLS12381_ADD => (Bls12381, false, false),
        BLS12381_DECOMPRESS => (Bls12381, true, false),
        BLS12381_DOUBLE => (Bls12381, false, true),
        BN254_ADD => (Bn254, false, false),
        BN254_DOUBLE => (Bn254, false, true),
        _ => return None,
    })
}
