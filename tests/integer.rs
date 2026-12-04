use anyhow::Result;
use rwasm_openvm::{CpuProver, RwasmProgram};

const COMPARISONS: [&str; 10] = [
    "i32.eq", "i32.ne", "i32.lt_s", "i32.lt_u", "i32.gt_s", "i32.gt_u", "i32.le_s", "i32.le_u",
    "i32.ge_s", "i32.ge_u",
];
const SHIFTS: [&str; 5] = ["i32.shl", "i32.shr_s", "i32.shr_u", "i32.rotl", "i32.rotr"];
const UNARY: [&str; 6] = [
    "i32.eqz",
    "i32.clz",
    "i32.ctz",
    "i32.popcnt",
    "i32.extend8_s",
    "i32.extend16_s",
];

fn compile(params: usize, body: &str) -> Result<RwasmProgram> {
    let wasm = wat::parse_str(format!(
        "(module (func (export \"main\") (param {}) (result i32) {body}))",
        vec!["i32"; params].join(" ")
    ))?;
    RwasmProgram::compile(&wasm, "main")
}

fn check(prover: &CpuProver, program: &RwasmProgram, inputs: &[u32]) -> Result<()> {
    let complete = program.execute_reference(inputs, u64::MAX)?;
    let required = complete.fuel_consumed;
    for fuel in [
        0,
        required.saturating_sub(1),
        required,
        required + 1,
        u64::MAX,
    ] {
        assert_eq!(
            prover.execute_lowered(program, inputs, fuel)?,
            program.execute_reference(inputs, fuel)?,
            "inputs={inputs:?}, fuel={fuel}, opcodes={:?}",
            program.opcodes()
        );
    }
    Ok(())
}

#[test]
fn comparisons_cover_signed_boundaries_and_boolean_results() -> Result<()> {
    let prover = CpuProver::new()?;
    let values = [
        0,
        1,
        2,
        127,
        128,
        65535,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        u32::MAX,
    ];
    for op in COMPARISONS {
        let program = compile(2, &format!("local.get 0 local.get 1 {op}"))?;
        for lhs in values {
            for rhs in values {
                check(&prover, &program, &[lhs, rhs])?;
            }
        }
    }
    Ok(())
}

#[test]
fn shifts_and_rotates_mask_all_but_the_low_five_count_bits() -> Result<()> {
    let prover = CpuProver::new()?;
    let values = [
        0,
        1,
        0x0123_4567,
        0x7fff_ffff,
        0x8000_0000,
        0xdead_beef,
        u32::MAX,
    ];
    let counts = [
        0,
        1,
        7,
        8,
        15,
        16,
        24,
        31,
        32,
        33,
        63,
        64,
        255,
        0x8000_0000,
        u32::MAX,
    ];
    for op in SHIFTS {
        let program = compile(2, &format!("local.get 0 local.get 1 {op}"))?;
        for value in values {
            for count in counts {
                check(&prover, &program, &[value, count])?;
            }
        }
    }
    Ok(())
}

#[test]
fn bit_counts_and_sign_extension_cover_zero_powers_and_random_words() -> Result<()> {
    let prover = CpuProver::new()?;
    let mut values = vec![
        0,
        u32::MAX,
        0x7f,
        0x80,
        0xff,
        0x100,
        0x7fff,
        0x8000,
        0xffff,
        0x10000,
        0x1234_5678,
        0xaaaa_aaaa,
        0x5555_5555,
    ];
    for bit in 0..32 {
        let power = 1u32 << bit;
        values.extend([power, power - 1, power.wrapping_add(1)]);
    }
    let mut random = 0xd1b5_4a35u32;
    for _ in 0..128 {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        values.push(random);
    }
    values.sort_unstable();
    values.dedup();
    for op in UNARY {
        let program = compile(1, &format!("local.get 0 {op}"))?;
        for &value in &values {
            check(&prover, &program, &[value])?;
        }
    }
    Ok(())
}

#[test]
fn select_accepts_every_nonzero_condition_and_preserves_consumed_operands() -> Result<()> {
    let prover = CpuProver::new()?;
    for body in [
        "local.get 0 local.get 1 local.get 2 select",
        // None of these computed operands has another stack alias when select starts.
        "local.get 0 i32.const -1 i32.xor local.get 1 i32.const 1 i32.add local.get 2 i32.const 1 i32.sub select",
        "local.get 0 local.get 0 local.get 2 select",
    ] {
        let program = compile(3, body)?;
        for (lhs, rhs) in [(0, 0), (0, u32::MAX), (0x8000_0000, 0x7fff_ffff), (17, 25)] {
            for condition in [0, 1, 2, 0x8000_0000, u32::MAX] {
                check(&prover, &program, &[lhs, rhs, condition])?;
            }
        }
    }
    Ok(())
}

#[test]
fn composite_integer_lowering_preserves_live_aliases_and_releases_temporaries() -> Result<()> {
    let prover = CpuProver::new()?;
    for body in [
        "(local i32) local.get 0 local.tee 2 local.get 1 i32.rotl local.get 2 i32.add".to_owned(),
        "local.get 0 local.get 1 i32.xor i32.const -1 i32.add i32.const -1 i32.rotl".to_owned(),
        "local.get 0 local.get 1 i32.xor i32.eqz".to_owned(),
        "local.get 0 local.get 1 i32.add i32.clz".to_owned(),
        "local.get 0 i32.popcnt local.get 1 i32.rotl local.get 1 i32.ctz i32.xor local.set 0\n"
            .repeat(64)
            + "local.get 0",
    ] {
        let program = compile(2, &body)?;
        for inputs in [[0, 0], [17, 25], [0x8000_0000, u32::MAX]] {
            check(&prover, &program, &inputs)?;
        }
    }
    // Most registers stay live while a composite opcode needs its own scratch registers.
    let prefix = (1..=25)
        .map(|n| format!("i32.const {n}\n"))
        .collect::<String>();
    let program = compile(2, &(prefix + "i32.popcnt\n" + &"i32.add\n".repeat(24)))?;
    check(&prover, &program, &[17, 25])?;
    let prefix = (1..=27)
        .map(|n| format!("i32.const {n}\n"))
        .collect::<String>();
    let program = compile(2, &(prefix + "i32.popcnt\n" + &"i32.add\n".repeat(26)))?;
    check(&prover, &program, &[17, 25])?;
    Ok(())
}

#[test]
fn general_constant_pool_deduplicates_long_composite_sequences() -> Result<()> {
    let prover = CpuProver::new()?;
    let program = compile(1, &("local.get 0\n".to_owned() + &"i32.clz\n".repeat(500)))?;
    check(&prover, &program, &[17])?;
    let program = compile(1, &("local.get 0\n".to_owned() + &"i32.clz\n".repeat(600)))?;
    check(&prover, &program, &[17])?;
    Ok(())
}

#[test]
fn division_and_remainder_cover_traps_signed_rounding_and_extremes() -> Result<()> {
    let mut prover = CpuProver::new()?;
    let values = [0, 1, 2, 3, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, u32::MAX];
    for op in ["i32.div_s", "i32.div_u", "i32.rem_s", "i32.rem_u"] {
        let program = compile(2, &format!("local.get 0 local.get 1 {op}"))?;
        for lhs in values {
            for rhs in values {
                check(&prover, &program, &[lhs, rhs])?;
            }
        }
        for inputs in [[u32::MAX, 3], [1, 0], [0x8000_0000, u32::MAX]] {
            let (receipt, _) = prover.prove(&program, &inputs, 1000)?;
            assert_eq!(
                prover.verify(&program, &inputs, 1000, &receipt)?,
                program.execute_reference(&inputs, 1000)?
            );
        }
    }
    Ok(())
}
