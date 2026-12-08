#![cfg_attr(target_arch = "wasm32", no_std, no_main)]
extern crate fluentbase_sdk;

use fluentbase_sdk::{crypto::crypto_keccak256, entrypoint, SharedAPI};

pub fn main_entry<SDK: SharedAPI>(mut sdk: SDK) {
    let input = sdk.bytes_input();
    let hash = crypto_keccak256(input);
    sdk.write(hash.as_slice());
}

entrypoint!(main_entry);
