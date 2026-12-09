use anyhow::Result;
use rwasm_openvm::{CpuProver, Receipt, RwasmProgram};
fn compile(source: &str) -> Result<RwasmProgram> {
    RwasmProgram::compile(&wat::parse_str(source)?, "main")
}
fn check(prover: &CpuProver, p: &RwasmProgram, inputs: &[u32]) -> Result<()> {
    let needed = p.execute_reference(inputs, 100000)?.fuel_consumed;
    for fuel in [0, needed.saturating_sub(1), needed, 100000, u64::MAX] {
        assert_eq!(
            prover.execute_lowered_with_memory(p, inputs, fuel)?,
            p.execute_reference_with_memory(inputs, fuel)?,
            "fuel={fuel} inputs={inputs:?} code={:?}",
            p.opcodes()
        );
    }
    Ok(())
}
#[test]
fn mutable_globals_growing_memory_and_bulk_operations_match() -> Result<()> {
    let prover = CpuProver::new()?;
    let grow = compile(
        r#"(module (memory 1 4) (func (export "main") (param i32) (result i32) local.get 0 memory.grow))"#,
    )?;
    for delta in [0, 1, 2, 3, 4, 65535, 65536, 0x8000_0000, u32::MAX] {
        check(&prover, &grow, &[delta])?;
    }
    let fill = compile(
        r#"(module (memory 1) (data (i32.const 0) "abcdefghijklmnop") (func (export "main") (param i32 i32 i32) (result i32) local.get 0 local.get 1 local.get 2 memory.fill i32.const 0 i32.load))"#,
    )?;
    for input in [
        [0, 0x123456ab, 0],
        [1, 0xff, 9],
        [65535, 7, 1],
        [65536, 7, 0],
        [65536, 7, 1],
        [u32::MAX, 7, 0],
        [0, 7, u32::MAX],
    ] {
        check(&prover, &fill, &input)?;
    }
    let copy = compile(
        r#"(module (memory 1) (data (i32.const 0) "abcdefghijklmnop") (func (export "main") (param i32 i32 i32) (result i32) local.get 0 local.get 1 local.get 2 memory.copy i32.const 0 i32.load))"#,
    )?;
    for input in [
        [0, 0, 0],
        [0, 3, 9],
        [3, 0, 9],
        [0, 0, 16],
        [65535, 0, 2],
        [0, 65535, 2],
        [65536, 65536, 0],
        [0, u32::MAX, 0],
        [0, 0, u32::MAX],
    ] {
        check(&prover, &copy, &input)?;
    }
    let globals = compile(
        r#"(module (global $g (mut i32) (i32.const 41)) (func $f (param i32) local.get 0 global.set $g) (func (export "main") (param i32) (result i32) global.get $g local.get 0 call $f global.get $g i32.add))"#,
    )?;
    for value in [0, 1, 42, u32::MAX] {
        check(&prover, &globals, &[value])?;
    }
    Ok(())
}
#[test]
fn passive_data_drop_and_repeated_init_are_proved() -> Result<()> {
    let mut prover = CpuProver::new()?;
    for body in [
        "i32.const 1 i32.const 0 i32.const 5 memory.init $d i32.const 1 i32.load",
        "data.drop $d data.drop $d i32.const 65536 i32.const 0 i32.const 0 memory.init $d i32.const 0",
        "data.drop $d i32.const 0 i32.const 0 i32.const 1 memory.init $d i32.const 0",
        "i32.const 0 i32.const 0 i32.const 5 memory.init $d i32.const 3 i32.const 0 i32.const 5 memory.init $d i32.const 0 i32.load",
    ] {
        let p=compile(&format!(r#"(module (memory 1) (data $d "abcde") (func (export "main") (result i32) {body}))"#))?;
        check(&prover,&p,&[])?;
        let (receipt,_) =prover.prove(&p,&[],1000)?; let receipt=Receipt::from_bytes(&receipt.to_bytes()?)?;
        assert_eq!(prover.verify(&p,&[],1000,&receipt)?,p.execute_reference(&[],1000)?);
    }
    Ok(())
}
#[test]
fn tables_indirect_calls_signatures_and_mutation_match() -> Result<()> {
    let mut prover = CpuProver::new()?;
    let p = compile(
        r#"(module (type $t (func (param i32) (result i32))) (table 4 funcref)
        (func $inc (type $t) local.get 0 i32.const 1 i32.add)
        (func $wrong (result i32) i32.const 9)
        (elem (i32.const 0) $inc $wrong)
        (func (export "main") (param i32 i32) (result i32) local.get 0 local.get 1 call_indirect (type $t)))"#,
    )?;
    for index in [0, 1, 2, 3, 4, u32::MAX] {
        check(&prover, &p, &[41, index])?;
        let (receipt, _) = prover.prove(&p, &[41, index], 1000)?;
        assert_eq!(
            prover.verify(&p, &[41, index], 1000, &receipt)?,
            p.execute_reference(&[41, index], 1000)?
        );
    }
    let p = compile(
        r#"(module (type $t (func (result i32))) (table 2 8 funcref) (func $a (type $t) i32.const 17) (func $b (type $t) i32.const 29)
        (elem declare func $a $b)
        (func (export "main") (result i32)
            i32.const 0 ref.func $a table.set 0
            i32.const 1 i32.const 0 table.get 0 table.set 0
            ref.func $b i32.const 2 table.grow 0 drop
            i32.const 0 i32.const 2 i32.const 2 table.copy 0 0
            i32.const 2 ref.func $a i32.const 2 table.fill 0
            i32.const 0 call_indirect (type $t) i32.const 3 call_indirect (type $t) i32.add table.size 0 i32.add))"#,
    )?;
    check(&prover, &p, &[])?;
    let (receipt, _) = prover.prove(&p, &[], 1000)?;
    assert_eq!(
        prover.verify(&p, &[], 1000, &receipt)?,
        p.execute_reference(&[], 1000)?
    );
    Ok(())
}
#[test]
fn passive_elements_init_drop_cross_table_copy_and_tail_indirect_match() -> Result<()> {
    let prover = CpuProver::new()?;
    for body in [
        "i32.const 0 i32.const 0 i32.const 2 table.init 0 $e i32.const 0 i32.const 0 i32.const 2 table.copy 1 0 i32.const 1 return_call_indirect 1 (type $t)",
        "elem.drop $e elem.drop $e i32.const 2 i32.const 0 i32.const 0 table.init 0 $e i32.const 7",
        "elem.drop $e i32.const 0 i32.const 0 i32.const 1 table.init 0 $e i32.const 7",
    ] {
        let p=compile(&format!(r#"(module (type $t (func (result i32))) (table 2 funcref) (table 2 funcref) (func $a (type $t) i32.const 17) (func $b (type $t) i32.const 29) (elem $e func $a $b) (func (export "main") (result i32) {body}))"#))?;
        check(&prover,&p,&[])?;
    }
    Ok(())
}

#[test]
fn zero_length_segments_and_table_growth_boundaries_match() -> Result<()> {
    let mut prover = CpuProver::new()?;
    let p = compile(
        r#"(module (memory 0) (data $d "") (table 0 funcref) (elem $e func)
        (func (export "main") (result i32)
            i32.const 0 i32.const 0 i32.const 0 memory.init $d data.drop $d
            i32.const 0 i32.const 0 i32.const 0 table.init 0 $e elem.drop $e table.size 0))"#,
    )?;
    check(&prover, &p, &[])?;
    let (receipt, _) = prover.prove(&p, &[], 1000)?;
    assert_eq!(
        prover.verify(&p, &[], 1000, &receipt)?,
        p.execute_reference(&[], 1000)?
    );
    let p = compile(
        r#"(module (table 2 8 funcref) (func (export "main") (param i32) (result i32) ref.null func local.get 0 table.grow 0))"#,
    )?;
    for delta in [0, 1, 6, 7, 1024, 0x7fffffff, 0x80000000, u32::MAX] {
        check(&prover, &p, &[delta])?;
    }
    let (receipt, _) = prover.prove(&p, &[u32::MAX], 1000)?;
    assert_eq!(
        prover.verify(&p, &[u32::MAX], 1000, &receipt)?,
        p.execute_reference(&[u32::MAX], 1000)?
    );
    Ok(())
}
