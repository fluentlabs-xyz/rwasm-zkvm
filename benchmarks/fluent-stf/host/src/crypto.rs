//! One verifier-selected crypto configuration for all full-STF OpenVM modes.
use openvm_algebra_circuit::ModularExtension;
use openvm_ecc_circuit::{WeierstrassExtension, SECP256K1_CONFIG};

pub fn modular() -> ModularExtension {
    let curve = &*SECP256K1_CONFIG;
    ModularExtension::new(vec![curve.modulus.clone(), curve.scalar.clone()])
}
pub fn ecc() -> WeierstrassExtension {
    WeierstrassExtension::new(vec![SECP256K1_CONFIG.clone()])
}
/// Same trace-height parameter for each OpenVM row; SP1 retains its own protocol.
pub const TRACE_HEIGHT: usize = 24;
