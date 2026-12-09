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

    // The ELF freezes module hashes paired with identities from the current canonical
    // compiler. Authenticate raw bytes BEFORE calling the trusted-artifact decoder.
    // This benchmark proves only these prevalidated programs with the default policy.
    assert_eq!(entrypoint, "main");
    let module_hash: [u8; 32] = Sha256::digest(&module_bytes).into();
    let code_hash = allowed_codes::ALLOWED_MODULES
        .iter()
        .find(|(expected, _)| *expected == module_hash)
        .expect("module is not an allowlisted canonical compiler output")
        .1;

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
