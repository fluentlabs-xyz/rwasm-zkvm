#![no_std]
//! Explicit proof-target modular ABI. This is separate from the chain syscall ABI.
//! All buffers are 32 little-endian bytes. Inputs and outputs are canonical residues.
//! Index 0 is the secp256k1 coordinate field, index 1 its scalar field. Division by
//! zero and invalid selectors trap. Equality ignores dst and returns 0 or 1; other
//! arithmetic operations write dst and return 0. Sqrt writes the even root and
//! returns 1, or writes zero and returns 0 for a non-square; right is ignored.
//! All used inputs are read before any output write.
pub const MODULE: &str = "rwasm_openvm_crypto_v1";
pub const FUNCTION: &str = "modular";
pub const FUNCTION_ID: u32 = 0x1fff_0001;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ModularOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Equal = 4,
    /// Writes the even square root of left and returns 1, or writes zero and
    /// returns 0 for a non-square. Ignores right, including its address.
    Sqrt = 5,
}
impl ModularOp {
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Add),
            1 => Some(Self::Sub),
            2 => Some(Self::Mul),
            3 => Some(Self::Div),
            4 => Some(Self::Equal),
            5 => Some(Self::Sqrt),
            _ => None,
        }
    }
}
#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "rwasm_openvm_crypto_v1")]
extern "C" {
    /// # Safety
    /// left/right point to live 32-byte buffers; dst does too except for Equal.
    /// Sqrt ignores right and requires only left and dst to be live.
    pub fn modular(index: u32, op: u32, dst: *mut u8, left: *const u8, right: *const u8) -> u32;
}

pub const COORDINATE_MODULUS: [u8; 32] = [
    47, 252, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
];

pub const SCALAR_MODULUS: [u8; 32] = [
    65, 65, 54, 208, 140, 94, 210, 191, 59, 160, 72, 175, 230, 220, 174, 186, 254, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
];
