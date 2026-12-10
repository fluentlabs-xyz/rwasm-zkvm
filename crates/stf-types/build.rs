use fluentbase_sdk::{
    syscall::{SYSCALL_ID_STORAGE_READ, SYSCALL_ID_STORAGE_WRITE},
    ExitCode, STATE_MAIN,
};
fn main() {
    let source = format!("pub const STORAGE_READ: [u8;32] = {:?};\npub const STORAGE_WRITE: [u8;32] = {:?};\npub const STATE_MAIN:u32 = {STATE_MAIN};\npub const STATIC_WRITE_EXIT:i32 = {};\npub const MALFORMED_EXIT:i32 = {};\npub const OUT_OF_FUEL_EXIT:i32 = {};\n",
        SYSCALL_ID_STORAGE_READ.0,SYSCALL_ID_STORAGE_WRITE.0,ExitCode::StateChangeDuringStaticCall as i32,
        ExitCode::MalformedBuiltinParams as i32,ExitCode::OutOfFuel as i32);
    let source = format!(
        "{source}pub const ROOT_CALL_ONLY:i32 = {};\n",
        ExitCode::RootCallOnly as i32
    );
    use fluentbase_sdk::rwasm_core::TrapCode;
    let traps = [
        TrapCode::UnreachableCodeReached,
        TrapCode::MemoryOutOfBounds,
        TrapCode::TableOutOfBounds,
        TrapCode::IndirectCallToNull,
        TrapCode::IntegerDivisionByZero,
        TrapCode::IntegerOverflow,
        TrapCode::BadConversionToInteger,
        TrapCode::StackOverflow,
        TrapCode::BadSignature,
        TrapCode::OutOfFuel,
        TrapCode::UnknownExternalFunction,
        TrapCode::IllegalOpcode,
    ];
    let source = format!("{source}pub const TRAP_EXITS:&[(u8,i32)] = &{:?};\npub const HALTED:u8 = {};\npub const OUT_OF_FUEL_TRAP:u8 = {};\n",traps.map(|t| (t as u8,ExitCode::from(t) as i32)),TrapCode::ExecutionHalted as u8,TrapCode::OutOfFuel as u8);
    std::fs::write(
        std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("abi.rs"),
        source,
    )
    .unwrap();
    println!("cargo:rerun-if-changed=build.rs");
}
