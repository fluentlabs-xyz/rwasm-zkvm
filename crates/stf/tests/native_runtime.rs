use anyhow::Result;
use fluentbase_runtime::{default_runtime_executor, RuntimeContext, RuntimeExecutor};
use fluentbase_types::{
    import_linker_v1_preview, keccak256, Address, BytecodeOrHash, SyscallInvocationParams,
    STATE_MAIN,
};
use rwasm::{CompilationConfig, RwasmModule};
use rwasm_stf::runtime::NativeRuntime;

fn module() -> Result<(RwasmModule, fluentbase_types::B256)> {
    let wasm = wat::parse_str(
        r#"(module
        (import "fluentbase_v1preview" "_exec" (func $exec (param i32 i32 i32 i32 i32) (result i32)))
        (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
        (memory 1)
        (func (export "main") (local $status i32)
            i32.const 64 i32.const 42 i32.store8
            i32.const 0 i32.const 64 i32.const 1 i32.const 0 i32.const 0 call $exec
            local.set $status i32.const 80 local.get $status i32.store
            i32.const 64 i32.const 20 call $write))"#,
    )?;
    let (module, _) = RwasmModule::compile(
        CompilationConfig::default()
            .with_entrypoint_name("main".into())
            .with_import_linker(import_linker_v1_preview()),
        &wasm,
    )?;
    let hash = keccak256(module.serialize());
    Ok((module, hash))
}
#[test]
fn admitted_frames_match_canonical_interruptions_memory_status_and_fuel() -> Result<()> {
    for status in [0, -1] {
        let (module, hash) = module()?;
        let run = |executor: &mut dyn RuntimeExecutor| -> Result<_> {
            executor.reset_call_id_counter();
            let first = executor.execute(
                BytecodeOrHash::Bytecode {
                    bytecode: module.clone(),
                    hash,
                    address: Address::ZERO,
                },
                RuntimeContext::default()
                    .with_call_depth(1)
                    .with_state(STATE_MAIN)
                    .with_fuel_limit(100_000),
            );
            assert!(first.exit_code > 0, "{first:?}");
            let params = SyscallInvocationParams::decode(&first.output).unwrap();
            let mut input = [0];
            executor.memory_read(first.exit_code as u32, params.input.start, &mut input)?;
            assert_eq!(input, [42]);
            let final_result = executor.resume(
                first.exit_code as u32,
                vec![77],
                params.fuel16_ptr,
                73,
                0,
                status,
            );
            assert_eq!(final_result.exit_code, 0);
            Ok((
                params,
                first.fuel_consumed,
                final_result.output,
                final_result.fuel_consumed,
            ))
        };
        let canonical = run(&mut default_runtime_executor())?;
        let mut native = NativeRuntime::new(Default::default())?;
        let observed = run(&mut native)?;
        assert_eq!(canonical, observed);
        assert!(native.take_error().is_none());
        assert_eq!(
            (native.invocations, native.interruptions, native.resumptions),
            (1, 1, 1)
        );
    }
    Ok(())
}
#[test]
fn admitted_bytecode_hash_and_trailing_encoding_are_rejected() -> Result<()> {
    let (module, hash) = module()?;
    let raw = module.serialize();
    let make = |bytes: &[u8], expected| {
        rwasm_openvm::RwasmProgram::from_admitted_rwasm(
            bytes,
            expected,
            Default::default(),
            Default::default(),
            vec![],
        )
    };
    assert!(make(&raw, [0; 32]).is_err());
    let mut trailing = raw.clone();
    trailing.push(0);
    assert!(make(&trailing, keccak256(&trailing).0).is_err());
    assert!(make(&raw, hash.0).is_ok());
    Ok(())
}

#[test]
fn self_metered_system_instance_preserves_heap_and_globals_between_entries() -> Result<()> {
    let wasm = wat::parse_str(
        r#"(module
        (import "fluentbase_v1preview" "_charge_fuel" (func $charge (param i64)))
        (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
        (memory 1) (global $counter (mut i32) (i32.const 0))
        (func (export "main") (param i32 i32) (result i32)
            global.get $counter i32.const 1 i32.add global.set $counter
            i32.const 0 global.get $counter i32.store8
            i64.const 37 call $charge
            i32.const 0 i32.const 1 call $write global.get $counter i32.const 2 i32.eq if (result i32) i32.const -1 else i32.const 0 end))"#,
    )?;
    let module: RwasmModule = rwasm::RwasmModuleInner {
        code_section: Default::default(),
        data_section: vec![],
        elem_section: vec![],
        hint_section: wasm,
        source_pc: 0,
    }
    .into();
    let hash = keccak256(module.serialize());
    let address = fluentbase_types::PRECOMPILE_EVM_RUNTIME;
    let mut native = NativeRuntime::new(Default::default())?;
    for value in 1..=3 {
        let result = native.execute(
            BytecodeOrHash::Bytecode {
                bytecode: module.clone(),
                hash,
                address,
            },
            RuntimeContext::default()
                .with_call_depth(1)
                .with_state(STATE_MAIN)
                .with_fuel_limit(100_000),
        );
        assert_eq!(native.take_error(), None);
        assert_eq!(result.exit_code, if value == 2 { -1 } else { 0 });
        assert_eq!(result.output, [value]);
        assert_eq!(result.fuel_consumed, 37);
    }
    Ok(())
}

#[test]
fn admitted_initializer_keeps_canonical_fuel_failures() -> Result<()> {
    let (module, hash) = module()?;
    for budget in [0, 1, 2, 16, 65535, 65536, 65537, 100_000] {
        let mut canonical = default_runtime_executor();
        canonical.reset_call_id_counter();
        let mut native = NativeRuntime::new(Default::default())?;
        let execute = |executor: &mut dyn RuntimeExecutor| {
            executor.execute(
                BytecodeOrHash::Bytecode {
                    bytecode: module.clone(),
                    hash,
                    address: Address::ZERO,
                },
                RuntimeContext::default()
                    .with_call_depth(1)
                    .with_state(STATE_MAIN)
                    .with_fuel_limit(budget),
            )
        };
        let expected = execute(&mut canonical);
        let actual = execute(&mut native);
        assert_eq!(native.take_error(), None, "budget {budget}");
        assert_eq!(actual.exit_code, expected.exit_code, "budget {budget}");
        assert_eq!(
            actual.fuel_consumed, expected.fuel_consumed,
            "budget {budget}"
        );
        assert_eq!(actual.output, expected.output, "budget {budget}");
        if expected.exit_code > 0 {
            canonical.forget_runtime(expected.exit_code as u32);
        }
    }
    Ok(())
}

#[test]
fn admitted_data_globals_and_tables_match_canonical_initialization() -> Result<()> {
    let wasm = wat::parse_str(
        r#"(module
        (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
        (memory 1) (data (i32.const 16) "\2a")
        (type $f (func (param i32) (result i32)))
        (global $n (mut i32) (i32.const 7))
        (table 1 funcref) (elem (i32.const 0) $add)
        (func $add (type $f) local.get 0 global.get $n i32.add)
        (func (export "main")
            i32.const 64 i32.const 16 i32.load8_u i32.const 0 call_indirect (type $f) i32.store
            i32.const 64 i32.const 4 call $write))"#,
    )?;
    let (module, _) = RwasmModule::compile(
        CompilationConfig::default()
            .with_entrypoint_name("main".into())
            .with_import_linker(import_linker_v1_preview()),
        &wasm,
    )?;
    let hash = keccak256(module.serialize());
    for budget in [0, 20, 65535, 65536, 100_000, 1_000_000] {
        let invoke = |executor: &mut dyn RuntimeExecutor| {
            executor.execute(
                BytecodeOrHash::Bytecode {
                    bytecode: module.clone(),
                    hash,
                    address: Address::ZERO,
                },
                RuntimeContext::default()
                    .with_call_depth(1)
                    .with_state(STATE_MAIN)
                    .with_fuel_limit(budget),
            )
        };
        let expected = invoke(&mut default_runtime_executor());
        let mut native = NativeRuntime::new(Default::default())?;
        let observed = invoke(&mut native);
        assert_eq!(
            (observed.exit_code, observed.fuel_consumed, &observed.output),
            (expected.exit_code, expected.fuel_consumed, &expected.output),
            "budget {budget}"
        );
        assert!(native.take_error().is_none());
        if observed.exit_code == 0 {
            assert_eq!(observed.output, [49, 0, 0, 0]);
        }
    }
    Ok(())
}
