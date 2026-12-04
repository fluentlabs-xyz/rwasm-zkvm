#![no_main]

use std::sync::Arc;

use rwasm::{
    always_failing_syscall_handler, ExecutionEngine, ImportLinker, RwasmModule, RwasmStore,
    StoreTr, Value,
};
use sha2::{Digest, Sha256};

sp1_zkvm::entrypoint!(main);

mod allowed_codes;

pub fn main() {
    let module_bytes = sp1_zkvm::io::read::<Vec<u8>>();
    let entrypoint = sp1_zkvm::io::read::<String>();
    let inputs = sp1_zkvm::io::read::<Vec<u32>>();
    let fuel_limit = sp1_zkvm::io::read::<u64>();
    assert!(inputs.len() <= 16 && module_bytes.len() <= 2 * 1024 * 1024);

    // Same canonical code identity as the native verifier. The host checks this commitment
    // against its validated compiler artifact; arbitrary decoded modules are not trusted.
    let mut hash = Sha256::new();
    hash.update(b"rwasm-openvm/code/v1\0");
    hash.update(b"56625487d1afbcf4cc6eba9391ea48b2bb6b59d9");
    hash.update((entrypoint.len() as u64).to_le_bytes());
    hash.update(entrypoint.as_bytes());
    hash.update(&module_bytes);
    let code_hash: [u8; 32] = hash.finalize().into();
    // Raw rWasm decoding does not structurally validate instruction targets. Authenticate to
    // these known compiler outputs BEFORE executing, rather than exposing the interpreter's
    // trusted-artifact API to arbitrary prover-supplied bytecode.
    assert!(allowed_codes::ALLOWED_CODE_HASHES.contains(&code_hash));

    let module = RwasmModule::new_checked_exact(&module_bytes).unwrap();
    let linker = Arc::new(ImportLinker::default());
    let mut store = RwasmStore::new(
        linker.clone(),
        (),
        always_failing_syscall_handler,
        Some(fuel_limit),
        Some(0),
    );
    let instance = linker
        .instantiate(&mut store, ExecutionEngine::new(), module)
        .unwrap();
    let params: Vec<_> = inputs.iter().map(|&x| Value::I32(x as i32)).collect();
    let mut result = [Value::I32(0)];
    let trap = instance.execute(&mut store, &params, &mut result).err();
    let remaining = store.remaining_fuel().unwrap();
    let output = if trap.is_none() {
        result[0].i32().unwrap() as u32
    } else {
        0
    };

    sp1_zkvm::io::commit(&code_hash);
    sp1_zkvm::io::commit(&inputs);
    sp1_zkvm::io::commit(&fuel_limit);
    sp1_zkvm::io::commit(&output);
    sp1_zkvm::io::commit(&trap.map(|code| code as u8));
    sp1_zkvm::io::commit(&(fuel_limit - remaining));
    sp1_zkvm::io::commit(&remaining);
}
