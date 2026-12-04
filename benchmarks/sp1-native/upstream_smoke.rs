//! Runs the fork's own program and proof helper without adapting its instructions.
use p3_baby_bear::BabyBear;
use rwasm_machine::{
    io::SP1Stdin,
    programs::tests::{build_elf, simple_program},
    rwasm::RwasmAir,
    utils::run_test,
};
use sp1_stark::{baby_bear_poseidon2::BabyBearPoseidon2, CpuProver};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let name = std::env::args().nth(1).unwrap_or_else(|| "const".into());
    let program = match name.as_str() {
        "const" => build_elf(),
        "alu" => simple_program(),
        _ => return Err("usage: upstream_smoke [const|alu]".into()),
    };
    run_test::<CpuProver<BabyBearPoseidon2, RwasmAir<BabyBear>>>(program, SP1Stdin::new())?;
    println!("upstream {name} smoke proof verified");
    Ok(())
}
