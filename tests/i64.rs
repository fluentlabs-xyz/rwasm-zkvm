use anyhow::Result;
use rwasm_openvm::{CpuProver, RwasmProgram};
fn compile(body: &str) -> Result<RwasmProgram> {
    RwasmProgram::compile(
        &wat::parse_str(format!(
            r#"(module (memory 1) (func (export "main") (param i32 i32 i32 i32) (result i32) {body}))"#
        ))?,
        "main",
    )
}
fn operand(index: usize) -> String {
    format!("local.get {index} i64.extend_i32_u local.get {} i64.extend_i32_u i64.const 32 i64.shl i64.or",index+1)
}
fn check(prover: &CpuProver, p: &RwasmProgram, inputs: &[u32]) -> Result<()> {
    let required = p.execute_reference(inputs, 100000)?.fuel_consumed;
    for fuel in [0, required.saturating_sub(1), required, u64::MAX] {
        assert_eq!(
            prover.execute_lowered(p, inputs, fuel)?,
            p.execute_reference(inputs, fuel)?,
            "inputs={inputs:?} fuel={fuel} code={:?}",
            p.opcodes()
        );
    }
    Ok(())
}
#[test]
fn i64_snippets_cover_arithmetic_bitwise_comparisons_division_and_shifts() -> Result<()> {
    let prover = CpuProver::new()?;
    let inputs = [
        [0, 0, 0, 0],
        [1, 0, 3, 0],
        [u32::MAX, u32::MAX, 1, 0],
        [u32::MAX, 0, u32::MAX, 0],
        [0, 0x8000_0000, u32::MAX, u32::MAX],
        [0, 0x8000_0000, 2, 0],
        [0x89ab_cdef, 0x0123_4567, 33, 0],
        [0x7654_3210, 0xfedc_ba98, 63, 0],
        [0x8000_0001, 0x7fff_ffff, 64, u32::MAX],
    ];
    for op in [
        "i64.add",
        "i64.sub",
        "i64.mul",
        "i64.div_s",
        "i64.div_u",
        "i64.rem_s",
        "i64.rem_u",
        "i64.and",
        "i64.or",
        "i64.xor",
        "i64.shl",
        "i64.shr_s",
        "i64.shr_u",
        "i64.rotl",
        "i64.rotr",
    ] {
        for high in [false, true] {
            let select = if high { "i64.const 32 i64.shr_u" } else { "" };
            let p = compile(&format!(
                "{} {} {op} {select} i32.wrap_i64",
                operand(0),
                operand(2)
            ))?;
            for input in inputs {
                check(&prover, &p, &input)?;
            }
        }
    }
    for op in [
        "i64.eq", "i64.ne", "i64.lt_s", "i64.lt_u", "i64.gt_s", "i64.gt_u", "i64.le_s", "i64.le_u",
        "i64.ge_s", "i64.ge_u",
    ] {
        let p = compile(&format!("{} {} {op}", operand(0), operand(2)))?;
        for input in inputs {
            check(&prover, &p, &input)?;
        }
    }
    for op in [
        "i64.eqz",
        "i64.clz",
        "i64.ctz",
        "i64.popcnt",
        "i64.extend8_s",
        "i64.extend16_s",
        "i64.extend32_s",
    ] {
        let suffix = if op == "i64.eqz" { "" } else { "i32.wrap_i64" };
        let p = compile(&format!("{} {op} {suffix}", operand(0)))?;
        for input in inputs {
            check(&prover, &p, &input)?;
        }
    }
    Ok(())
}
#[test]
fn wide_128_arithmetic_carry_borrow_and_signed_products_match() -> Result<()> {
    let mut prover = CpuProver::new()?;
    for op in [
        "i64.add128",
        "i64.sub128",
        "i64.mul_wide_s",
        "i64.mul_wide_u",
    ] {
        for (value, rhs) in [
            (0_i64, -1_i64),
            (1, -1),
            (-1, -1),
            (i64::MIN, -1),
            (i64::MAX, -1),
            (0x123456789abcdef, -1),
            (0x123456789abcdef, 0x7654321089abcdef),
            (0x7fffffff80000001, -0x7654321089abcdef),
            (i64::MIN, i64::MIN),
            (0x100000001, 0x100000001),
        ] {
            for word in 0..4 {
                let operands = if op.contains("128") {
                    format!("i64.const {value} i64.const -1 i64.const {rhs} i64.const {value}")
                } else {
                    format!("i64.const {value} i64.const {rhs}")
                };
                let select = if word >= 2 {
                    "local.get $hi"
                } else {
                    "local.get $lo"
                };
                let shift = if word % 2 == 1 {
                    "i64.const 32 i64.shr_u"
                } else {
                    ""
                };
                let p = RwasmProgram::compile(
                    &wat::parse_str(format!(
                        r#"(module (func (export "main") (result i32) (local $lo i64) (local $hi i64) {operands} {op} local.set $hi local.set $lo {select} {shift} i32.wrap_i64))"#
                    ))?,
                    "main",
                )?;
                check(&prover, &p, &[])?;
                if value == -1 && word == 3 {
                    let (receipt, _) = prover.prove(&p, &[], 100000)?;
                    assert_eq!(
                        prover.verify(&p, &[], 100000, &receipt)?,
                        p.execute_reference(&[], 100000)?
                    );
                }
            }
        }
    }
    Ok(())
}
#[test]
fn i64_memory_load_store_and_real_division_proofs_match() -> Result<()> {
    let mut prover = CpuProver::new()?;
    for op in [
        "i64.load",
        "i64.load8_s",
        "i64.load8_u",
        "i64.load16_s",
        "i64.load16_u",
        "i64.load32_s",
        "i64.load32_u",
    ] {
        let p = compile(&format!(
            "local.get 2 {} i64.store local.get 2 {op} i64.const 32 i64.shr_u i32.wrap_i64",
            operand(0)
        ))?;
        for inputs in [
            [u32::MAX, u32::MAX, 1, 0],
            [0x12345678, 0x87654321, 65528, 0],
            [0, 0, 65529, 0],
            [0, 0, u32::MAX, 0],
        ] {
            check(&prover, &p, &inputs)?;
        }
    }
    for op in ["i64.div_s", "i64.div_u", "i64.rem_s", "i64.rem_u"] {
        let p = compile(&format!(
            "{} {} {op} i64.const 32 i64.shr_u i32.wrap_i64",
            operand(0),
            operand(2)
        ))?;
        for inputs in [
            [0x89abcdef, 0x01234567, 33, 0],
            [1, 0, 0, 0],
            [0, 0x80000000, u32::MAX, u32::MAX],
        ] {
            let (receipt, _) = prover.prove(&p, &inputs, 100000)?;
            assert_eq!(
                prover.verify(&p, &inputs, 100000, &receipt)?,
                p.execute_reference(&inputs, 100000)?
            );
        }
    }
    Ok(())
}
