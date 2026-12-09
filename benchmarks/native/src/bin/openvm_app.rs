//! Native Rust/RV32 baseline using the exact same OpenVM backend as rWasm.
use std::{env, fs, sync::Arc, time::Instant};

use anyhow::{ensure, Context, Result};
use elf::{endian::LittleEndian, ElfBytes};
use openvm_circuit::{
    arch::{
        hasher::poseidon2::vm_poseidon2_hasher, verify_segments, ContinuationVmProof,
        ContinuationVmProver, VirtualMachine, VmInstance,
    },
    system::program::trace::compute_exe_commit_from_mem_config,
};
use openvm_instructions::exe::VmExe;
use openvm_rv32im_circuit::{Rv32ImConfig, Rv32ImCpuBuilder};
use openvm_rv32im_transpiler::{
    Rv32ITranspilerExtension, Rv32IoTranspilerExtension, Rv32MTranspilerExtension,
};
use openvm_stark_backend::{
    keygen::types::MultiStarkVerifyingKey, p3_field::PrimeCharacteristicRing, StarkEngine,
};
use openvm_stark_sdk::{
    config::{
        app_params_with_100_bits_security,
        baby_bear_poseidon2::{BabyBearPoseidon2Config, BabyBearPoseidon2CpuEngine},
    },
    p3_baby_bear::BabyBear,
};
use openvm_transpiler::{elf::Elf, transpiler::Transpiler, FromElf};
use rwasm_openvm::FluentContext;
use serde_json::json;

type F = BabyBear;
type SC = BabyBearPoseidon2Config;
type Engine = BabyBearPoseidon2CpuEngine;
type Vm = VirtualMachine<Engine, Rv32ImCpuBuilder>;
const PUBLIC_VALUES: usize = 64;

fn executable(elf: &[u8], context: &FluentContext, header: usize) -> Result<VmExe<F>> {
    ensure!(
        context.input.len() <= 4096 && header <= context.input.len(),
        "invalid frame/header"
    );
    ensure!(
        context.return_data.is_empty() && context.state == 0 && context.max_output_bytes == 4096,
        "native benchmark requires the fixed stateless context"
    );
    let parsed = ElfBytes::<LittleEndian>::minimal_parse(elf)?;
    let (symbols, strings) = parsed.symbol_table()?.context("missing ELF symbols")?;
    let symbol = symbols
        .iter()
        .find(|s| strings.get(s.st_name as usize).ok() == Some("BENCH_INPUT"))
        .context("missing BENCH_INPUT symbol")?;
    ensure!(
        symbol.st_size == 4104 && symbol.st_value + symbol.st_size < (1 << 29),
        "invalid input symbol"
    );
    let transpiler = Transpiler::<F>::default()
        .with_extension(Rv32ITranspilerExtension)
        .with_extension(Rv32MTranspilerExtension)
        .with_extension(Rv32IoTranspilerExtension);
    let decoded = Elf::decode(elf, 1 << 29).map_err(|e| anyhow::anyhow!("ELF: {e}"))?;
    let mut exe = VmExe::from_elf(decoded, transpiler)?;
    let mut frame = vec![0u8; 4104];
    frame[..4].copy_from_slice(&(context.input.len() as u32).to_le_bytes());
    frame[4..8].copy_from_slice(&(header as u32).to_le_bytes());
    frame[8..8 + context.input.len()].copy_from_slice(&context.input);
    for (i, byte) in frame.into_iter().enumerate() {
        exe.init_memory
            .insert((2, symbol.st_value as u32 + i as u32), byte);
    }
    Ok(exe)
}

fn vm() -> Result<(Vm, MultiStarkVerifyingKey<SC>, f64)> {
    let start = Instant::now();
    // Same public-value capacity, register window, CPU builder and 2^20 security profile as FluentProver.
    let mut config = Rv32ImConfig::with_public_values(PUBLIC_VALUES);
    config.rv32i.system.memory_config.addr_spaces[1].num_cells = 128;
    let engine = Engine::new(app_params_with_100_bits_security(20));
    let (vm, pk) = VirtualMachine::new_with_keygen(engine, Rv32ImCpuBuilder, config)?;
    Ok((vm, pk.get_vk(), start.elapsed().as_secs_f64() * 1000.))
}

fn decode(bytes: &[u8]) -> Result<ContinuationVmProof<SC>> {
    ensure!(bytes.len() <= 64 * 1024 * 1024, "oversize receipt");
    let (proof, rest) = postcard::take_from_bytes(bytes)?;
    ensure!(rest.is_empty(), "trailing receipt bytes");
    Ok(proof)
}

fn verify(
    vm: &Vm,
    vk: &MultiStarkVerifyingKey<SC>,
    exe: &VmExe<F>,
    proof: &ContinuationVmProof<SC>,
) -> Result<()> {
    let program = vm.commit_program_on_device(&exe.program);
    let expected = compute_exe_commit_from_mem_config(
        &program.commitment,
        exe,
        &vm.config().rv32i.system.memory_config,
    );
    let verified = verify_segments(&vm.engine, vk, &proof.per_segment)?;
    ensure!(
        verified.exe_commit == expected,
        "expected executable/input commitment mismatch"
    );
    ensure!(
        proof.user_public_values.public_values == vec![F::ZERO; PUBLIC_VALUES],
        "unexpected application output"
    );
    proof.user_public_values.verify(
        &vm_poseidon2_hasher(),
        vm.config().rv32i.system.memory_config.memory_dimensions(),
        verified.final_memory_root,
    )?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        (args.len() == 6 && args[0] == "prove") || (args.len() == 5 && args[0] == "verify"),
        "usage: openvm-app-bench prove|verify ELF CONTEXT HEADER RECEIPT [REPORT]"
    );
    let start = Instant::now();
    let context: FluentContext = serde_json::from_slice(&fs::read(&args[2])?)?;
    let exe = executable(&fs::read(&args[1])?, &context, args[3].parse()?)?;
    let compilation_ms = start.elapsed().as_secs_f64() * 1000.;
    let (vm, vk, keygen_ms) = vm()?;
    if args[0] == "verify" {
        return verify(&vm, &vk, &exe, &decode(&fs::read(&args[4])?)?);
    }
    let start = Instant::now();
    let interpreter = vm.interpreter(&exe)?;
    let state = interpreter.execute(Vec::<Vec<F>>::new(), None)?;
    let execution_ms = start.elapsed().as_secs_f64() * 1000.;
    // Count dynamically executed instructions outside the proof timer.
    let end = state.pc();
    let arrived =
        |n| -> Result<bool> { Ok(interpreter.execute(Vec::<Vec<F>>::new(), Some(n))?.pc() == end) };
    let mut high = 1;
    while !arrived(high)? {
        high *= 2;
    }
    let mut low = high / 2;
    while low < high {
        let middle = (low + high) / 2;
        if arrived(middle)? {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    let dynamic_instructions = low + 1;
    let names: Vec<_> = vm.air_names().map(str::to_owned).collect();
    let static_instructions = exe.program.instructions_and_debug_infos.len();
    let start = Instant::now();
    let cached = vm.commit_program_on_device(&exe.program);
    let mut instance = VmInstance::new(vm, Arc::new(exe.clone()), cached)?;
    let preparation_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let proof = instance.prove(Vec::<Vec<F>>::new())?;
    let proving_ms = start.elapsed().as_secs_f64() * 1000.;
    let bytes = postcard::to_allocvec(&proof)?;
    fs::write(&args[4], &bytes)?;
    let proof = decode(&fs::read(&args[4])?)?;
    let start = Instant::now();
    verify(&instance.vm, &vk, &exe, &proof)?;
    let verification_ms = start.elapsed().as_secs_f64() * 1000.;
    let airs: Vec<_> = vk.inner.per_air.iter().enumerate().filter_map(|(i, air)| {
        let rows: u64 = proof.per_segment.iter().filter_map(|s| s.trace_vdata[i].as_ref()).map(|t| 1u64 << t.log_height).sum();
        let columns = air.params.width.total_width();
        (rows > 0).then(|| json!({"name":names[i],"rows":rows,"columns":columns,"cells":rows * columns as u64}))
    }).collect();
    let cells: u64 = airs.iter().map(|a| a["cells"].as_u64().unwrap()).sum();
    let report = json!({"schema":"rwasm-zkvm/application-benchmark/v1", "backend":"openvm-native-rv32",
        "version":"v2.1.0", "proof_type":"app-unaggregated", "device":"cpu", "verified":true,
        "outcome":{"exit_code":0,"output":[]}, "application_output_matches":true,
        "compilation_ms":compilation_ms,"keygen_ms":keygen_ms,"execution_ms":execution_ms,
        "preparation_ms":preparation_ms,"proving_ms":proving_ms,"verification_ms":verification_ms,
        "receipt_bytes":bytes.len(),"dynamic_instructions":dynamic_instructions,"static_instructions":static_instructions,
        "segments":proof.per_segment.len(),"padded_trace_cells":cells,"airs":airs});
    fs::write(&args[5], serde_json::to_vec_pretty(&report)?)?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
