//! Fixed-code fetch specialization: canonical execution and cryptographic code binding.
use anyhow::Result;
use openvm_circuit::{
    arch::{verify_segments, ContinuationVmProver, VirtualMachine, VmInstance},
    system::program::FixedProgram,
};
use openvm_rv32im_circuit::{Rv32ImConfig, Rv32ImCpuBuilder};
use openvm_stark_backend::{p3_field::PrimeField32, StarkEngine};
use openvm_stark_sdk::config::{
    app_params_with_100_bits_security,
    baby_bear_poseidon2::{BabyBearPoseidon2Config as SC, BabyBearPoseidon2CpuEngine as Engine, F},
};
use rwasm_openvm::{CompilerOptions, CpuProver, ResourceLimits, RwasmProgram};
use std::sync::Arc;

fn program(value: u32) -> Result<RwasmProgram> {
    let cold = "i32.const 1 i32.add ".repeat(1500);
    let source = format!(
        r#"(module (memory 1)
      (func $cold (result i32) i32.const 0 {cold})
      (func (export "main") (param i32) (result i32)
        i32.const 4 local.get 0 if (result i32) call $cold else i32.const {value} end
        i32.store i32.const 4 i32.load))"#
    );
    RwasmProgram::compile_with_options(
        &wat::parse_str(source)?,
        "main",
        ResourceLimits::default(),
        CompilerOptions {
            fuel_metering: false,
            preinitialize: false,
            ..Default::default()
        },
    )
}
fn vm(
    exe: &openvm_instructions::exe::VmExe<F>,
) -> Result<(
    VirtualMachine<Engine, Rv32ImCpuBuilder>,
    openvm_stark_backend::keygen::types::MultiStarkVerifyingKey<SC>,
)> {
    let mut config = Rv32ImConfig::with_public_values(32);
    config.rv32i.system.memory_config.sparse_initial_memory = true;
    config.rv32i.system.fixed_program =
        Some(FixedProgram::new(&exe.program, 10).map_err(|e| anyhow::anyhow!("{e}"))?);
    let (vm, pk) = VirtualMachine::new_with_keygen(
        Engine::new(app_params_with_100_bits_security(22)),
        Rv32ImCpuBuilder,
        config,
    )?;
    Ok((vm, pk.get_vk()))
}

#[test]
fn fixed_code_proofs_bind_instructions_and_omit_cold_regions() -> Result<()> {
    let p = program(7)?;
    let exe = Arc::new(p.executable(&[0], 0)?);
    let image = FixedProgram::new(&exe.program, 10).map_err(|e| anyhow::anyhow!("{e}"))?;
    assert!(image.num_regions() > 2);
    let mut dense = CpuProver::new()?;
    let (expected, _) = dense.prove(&p, &[0], 0)?;
    assert_eq!(
        dense.verify(&p, &[0], 0, &expected)?,
        p.execute_reference(&[0], 0)?
    );
    let (machine, vk) = vm(&exe)?;
    let regions: Vec<_> = machine
        .air_names()
        .enumerate()
        .filter(|(_, name)| name.contains("FixedProgramAir"))
        .map(|(i, _)| i)
        .collect();
    let diagnostics = machine
        .config()
        .rv32i
        .system
        .fixed_program
        .as_ref()
        .unwrap()
        .clone();
    let marker = machine.commit_program_on_device(&exe.program);
    let mut instance = VmInstance::new(machine, exe.clone(), marker)?;
    let proof = instance.prove(Vec::<Vec<F>>::new())?;
    verify_segments(&instance.vm.engine, &vk, &proof.per_segment)?;
    assert_eq!(
        proof.user_public_values.public_values,
        expected.proof.user_public_values.public_values
    );
    let usage = diagnostics.proved_region_usage();
    assert_eq!(usage.len(), proof.per_segment.len());
    for (segment, recorded) in proof.per_segment.iter().zip(usage) {
        let present: Vec<_> = regions
            .iter()
            .filter_map(|&i| segment.trace_vdata[i].as_ref())
            .collect();
        assert_eq!(recorded.present_regions, present.len());
        assert_eq!(
            recorded.preprocessed_rows,
            present
                .iter()
                .map(|t| 1usize << t.log_height)
                .sum::<usize>()
        );
    }
    assert_eq!(regions.len(), image.num_regions());
    let active: Vec<_> = regions
        .iter()
        .copied()
        .filter(|&i| proof.per_segment.iter().any(|s| s.trace_vdata[i].is_some()))
        .collect();
    assert!(!active.is_empty() && active.len() < regions.len());
    assert!(proof
        .per_segment
        .iter()
        .all(|s| s.trace_vdata[0].as_ref().unwrap().log_height == 1));
    let mut missing = proof.per_segment.clone();
    missing[0].trace_vdata[active[0]] = None;
    assert!(verify_segments(&instance.vm.engine, &vk, &missing).is_err());
    let mut wrong_height = proof.per_segment.clone();
    wrong_height[0].trace_vdata[active[0]]
        .as_mut()
        .unwrap()
        .log_height -= 1;
    assert!(verify_segments(&instance.vm.engine, &vk, &wrong_height).is_err());

    // Same marker commitment, different VK: program identity cannot come from the marker alone.
    let changed = program(8)?;
    let changed_exe = Arc::new(changed.executable(&[0], 0)?);
    assert!(!image.matches(&changed_exe.program));
    let (other, other_vk) = vm(&changed_exe)?;
    assert!(verify_segments(&other.engine, &other_vk, &proof.per_segment).is_err());
    let serialized = serde_json::to_string(&image)?;
    let restored: FixedProgram = serde_json::from_str(&serialized)?;
    assert!(restored.matches(&exe.program));
    assert!(!restored.matches(&changed_exe.program));
    let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        instance.vm.commit_program_on_device(&changed_exe.program);
    }));
    assert!(rejected.is_err());

    // Reuse the same image and VK for a different invocation that executes cold code.
    let hot_exe = Arc::new(p.executable(&[1], 0)?);
    assert!(image.matches(&hot_exe.program));
    let marker = instance.vm.commit_program_on_device(&hot_exe.program);
    let mut hot_instance = VmInstance::new(instance.vm, hot_exe, marker)?;
    let hot_proof = hot_instance.prove(Vec::<Vec<F>>::new())?;
    verify_segments(&hot_instance.vm.engine, &vk, &hot_proof.per_segment)?;
    let result = u32::from_le_bytes(std::array::from_fn(|i| {
        hot_proof.user_public_values.public_values[i].as_canonical_u32() as u8
    }));
    assert_eq!(result, p.execute_reference(&[1], 0)?.result);
    let hot_active = regions
        .iter()
        .filter(|&&i| {
            hot_proof
                .per_segment
                .iter()
                .any(|segment| segment.trace_vdata[i].is_some())
        })
        .count();
    assert!(hot_active > active.len());
    Ok(())
}

#[test]
fn fixed_code_validates_holes_offsets_and_region_policy() -> Result<()> {
    use openvm_instructions::{instruction::Instruction, program::Program, VmOpcode};
    let instruction = Instruction::<F>::from_usize(VmOpcode::from_usize(0), [0; 0]);
    let mut code = Program::new_without_debug_infos_with_option(
        &[Some(instruction.clone()), None, Some(instruction)],
        100,
    );
    let image = FixedProgram::new(&code, 2).map_err(|e| anyhow::anyhow!("{e}"))?;
    assert_eq!(image.defined_instructions(), 2);
    assert!(image.matches(&code));
    code.pc_base += 4;
    assert!(!image.matches(&code));
    assert!(FixedProgram::new(&code, 1).is_err());
    assert!(FixedProgram::new(&code, 21).is_err());
    let mut json = serde_json::to_value(&image)?;
    json["instructions"][1][0] = 100.into();
    assert!(serde_json::from_value::<FixedProgram>(json).is_err());
    Ok(())
}

#[test]
fn fixed_code_compressed_proof_and_fresh_expected_key_verify() -> Result<()> {
    use openvm_circuit::arch::SystemConfig;
    use openvm_sdk::{
        config::{AggregationConfig, AppConfig},
        Sdk, StdIn,
    };
    use openvm_sdk_config::{SdkSystemConfig, SdkVmConfig};
    use openvm_verify_stark_host::{verify_vm_stark_proof_decoded, vk::VmStarkVerifyingKey};
    fn cv<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
        r.map_err(|e| anyhow::anyhow!("{e}"))
    }
    let p = program(7)?;
    let exe = Arc::new(p.executable(&[0], 0)?);
    let mut system = SystemConfig::default().with_public_values(32);
    system.memory_config.sparse_initial_memory = true;
    system.fixed_program = Some(cv(FixedProgram::new(&exe.program, 10))?);
    let config = SdkVmConfig::builder()
        .system(SdkSystemConfig { config: system })
        .rv32i(Default::default())
        .rv32m(Default::default())
        .io(Default::default())
        .build()
        .optimize();
    let sdk = cv(Sdk::builder()
        .app_config(AppConfig::new(
            config.clone(),
            app_params_with_100_bits_security(22),
        ))
        .agg_params(AggregationConfig::default().params)
        .build())?;
    let (expected, _) = cv(sdk.execute_metered(exe.clone(), StdIn::default()))?;

    let mut app = cv(sdk.app_prover(exe.clone()))?;
    let raw = cv(app.prove(StdIn::default()))?;
    verify_segments(&app.vm().engine, &sdk.app_vk().vk, &raw.per_segment)?;

    use openvm_continuations::{
        circuit::{inner::ProofsType, Circuit},
        prover::ChildVkKind,
    };
    let aggregation = sdk.agg_prover();
    let leaf = &aggregation.leaf_prover;
    let leaf_engine: Engine = Engine::new(leaf.get_pk().params.clone());
    let ctx = leaf.generate_proving_ctx(
        &raw.per_segment,
        ChildVkKind::App,
        ProofsType::Vm,
        None,
        &(),
    );
    leaf_engine.debug(&leaf.get_circuit().airs(), &ctx);

    let (proof, _) = cv(sdk.prove(exe.clone(), StdIn::default(), &[]))?;
    let verifier = cv(Sdk::builder()
        .app_config(AppConfig::new(
            config,
            app_params_with_100_bits_security(22),
        ))
        .agg_params(AggregationConfig::default().params)
        .build())?;
    let vk = VmStarkVerifyingKey {
        mvk: verifier.agg_vk().as_ref().clone(),
        baseline: cv(verifier.prover(exe))?.generate_baseline(),
    };
    cv(verify_vm_stark_proof_decoded(&vk, &proof))?;
    let wrong_invocation = VmStarkVerifyingKey {
        mvk: verifier.agg_vk().as_ref().clone(),
        baseline: cv(verifier.prover(Arc::new(p.executable(&[1], 0)?)))?.generate_baseline(),
    };
    assert!(verify_vm_stark_proof_decoded(&wrong_invocation, &proof).is_err());
    let mut altered = proof.clone();
    use openvm_stark_backend::p3_field::PrimeCharacteristicRing;
    altered.user_pvs_proof.public_values[0] += F::ONE;
    assert!(verify_vm_stark_proof_decoded(&vk, &altered).is_err());
    assert_eq!(
        expected,
        proof
            .user_pvs_proof
            .public_values
            .iter()
            .map(|x| x.as_canonical_u32() as u8)
            .collect::<Vec<_>>()
    );
    Ok(())
}
