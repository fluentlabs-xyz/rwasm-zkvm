//! Full core STF with canonical rWasm interpretation inside the proved guest.
#[path = "../../../../../fluent-stf-sp1/benchmarks/stf/shared.rs"]
mod shared;
#[link(wasm_import_module = "fluentbase_v1preview")]
extern "C" {
    fn _input_size() -> u32;
    fn _read(destination: *mut u8, offset: u32, length: u32);
    fn _write(source: *const u8, length: u32);
}
#[no_mangle]
pub extern "C" fn main() {
    let mut bytes = vec![0; unsafe { _input_size() } as usize];
    unsafe { _read(bytes.as_mut_ptr(), 0, bytes.len() as u32) };
    let (header, bridge) = shared::execute_witness(
        shared::decode_witness(&bytes).unwrap_or_else(|_| panic!("invalid block encoding")),
    )
    .unwrap_or_else(|_| panic!("invalid block"));
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(shared::public_values(&header, &bridge));
    unsafe { _write(digest.as_ptr(), digest.len() as u32) };
}

// The STF is deterministic. Unexpected entropy requests fail explicitly.
fn no_entropy(_: &mut [u8]) -> Result<(), getrandom_02::Error> {
    Err(getrandom_02::Error::UNSUPPORTED)
}
getrandom_02::register_custom_getrandom!(no_entropy);
#[no_mangle]
unsafe extern "Rust" fn __getrandom_v03_custom(
    _: *mut u8,
    _: usize,
) -> Result<(), getrandom_03::Error> {
    Err(getrandom_03::Error::UNSUPPORTED)
}
#[no_mangle]
unsafe extern "Rust" fn __getrandom_v04_custom(
    _: *mut u8,
    _: usize,
) -> Result<(), getrandom_04::Error> {
    Err(getrandom_04::Error::UNSUPPORTED)
}
