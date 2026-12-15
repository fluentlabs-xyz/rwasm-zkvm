//! Full core STF with canonical rWasm interpretation inside the proved guest.
#[cfg(not(feature = "field-signatures"))]
#[allow(unused_imports)]
use k256::Secp256k1Point;
openvm::init!("../crypto/secp256k1-init.rs");
#[path = "../../../../../fluent-stf-sp1/benchmarks/stf/shared.rs"]
mod shared;
openvm::entry!(main);
fn main() {
    let bytes: Vec<u8> = openvm::io::read();
    let (header, bridge) =
        shared::execute_witness(shared::decode_witness(&bytes).expect("invalid block encoding"))
            .expect("invalid block");
    use sha2::{Digest, Sha256};
    openvm::io::reveal_bytes32(Sha256::digest(shared::public_values(&header, &bridge)).into());
}
