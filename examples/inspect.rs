use rwasm::{CompilationConfig, RwasmModule};

fn main() -> anyhow::Result<()> {
    let wasm = if let Some(path) = std::env::args().nth(1) {
        wat::parse_file(path)?
    } else {
        wat::parse_str(
            r#"(module (func (export "main") (param i32 i32) (result i32) local.get 0 local.get 1 i32.add))"#,
        )?
    };
    let config = CompilationConfig::default_strategy_compatible()
        .with_entrypoint_name("main".into())
        .with_consume_fuel(true);
    let (module, params) = RwasmModule::compile(config, &wasm)?;
    println!("source_pc={} params={params:?}", module.source_pc);
    for (pc, opcode) in module.code_section.iter().enumerate() {
        println!("{pc}: {opcode:?}");
    }
    Ok(())
}
