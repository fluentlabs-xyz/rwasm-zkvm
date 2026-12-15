//! Full Fluent core STF. Native app execution is supplied only by the approved linked bridge.
#[cfg(not(feature = "field-signatures"))]
#[allow(unused_imports)]
use k256::Secp256k1Point;
openvm::init!("../crypto/secp256k1-init.rs");
openvm::entry!(main);
#[path = "../../../../../fluent-stf-sp1/benchmarks/stf/shared.rs"]
mod shared;
// This zero-initialized ELF BSS reservation is outside the root's allocator: `_end` and
// hence the heap start follow it. Lowered Wasm memories occupy only this private arena.
#[no_mangle]
#[used]
pub static mut FLUENT_NATIVE_ARENA: [u8; fluent_native_abi::ROOT_STATE_BYTES
    + fluent_native_abi::APP_ARENA_BYTES] =
    [0; fluent_native_abi::ROOT_STATE_BYTES + fluent_native_abi::APP_ARENA_BYTES];
#[cfg(not(feature = "signature-tests"))]
fn main() {
    core::hint::black_box(core::ptr::addr_of_mut!(FLUENT_NATIVE_ARENA));
    let bytes: Vec<u8> = openvm::io::read();
    let input = shared::decode_witness(&bytes).expect("invalid Fluent block encoding");
    let (header, bridge) = shared::execute_witness(input).expect("invalid Fluent block");
    let values = shared::public_values(&header, &bridge);
    use sha2::{Digest, Sha256};
    openvm::io::reveal_bytes32(Sha256::digest(values).into());
}

#[cfg(feature = "signature-tests")]
fn main() {
    let bytes: Vec<u8> = openvm::io::read();
    openvm::io::reveal_bytes32(signature_vectors::check(&bytes));
}
#[cfg(feature = "signature-tests")]
#[path = "../../crypto/signature-vectors.rs"]
mod signature_vectors;
