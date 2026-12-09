#![cfg_attr(target_arch = "wasm32", no_std, no_main)]
use fluentbase_sdk::{entrypoint, SharedAPI};

pub use chess_app::is_checkmate;

pub fn main_entry(sdk: impl SharedAPI) {
    if let Err(message) = chess_app::validate(&sdk.bytes_input()) {
        panic!("{message}");
    }
}

entrypoint!(main_entry);
