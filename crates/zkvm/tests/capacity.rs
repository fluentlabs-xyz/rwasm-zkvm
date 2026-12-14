use anyhow::{ensure, Result};
use rwasm_openvm::{CpuProver, Receipt, ResourceLimits, RwasmProgram};
use std::{fs, path::Path, time::Instant};

fn compile(source: &str) -> Result<RwasmProgram> {
    RwasmProgram::compile(&wat::parse_str(source)?, "main")
}
fn check(prover: &CpuProver, p: &RwasmProgram, inputs: &[u32]) -> Result<()> {
    for fuel in [0, 100000, u64::MAX] {
        assert_eq!(
            prover.execute_lowered(p, inputs, fuel)?,
            p.execute_reference(inputs, fuel)?
        );
    }
    Ok(())
}
fn proof(prover: &mut CpuProver, p: &RwasmProgram, inputs: &[u32], name: &str) -> Result<()> {
    let expected = p.execute_reference(inputs, 100000)?;
    let start = Instant::now();
    let (receipt, metrics) = prover.prove(p, inputs, 100000)?;
    let decoded = Receipt::from_bytes(&receipt.to_bytes()?)?;
    assert_eq!(prover.verify(p, inputs, 100000, &decoded)?, expected);
    let output =
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).join("artifacts/capacity");
    fs::create_dir_all(&output)?;
    fs::write(
        output.join(format!("{name}.json")),
        serde_json::to_vec_pretty(&serde_json::json!({
            "limits":p.limits(),"outcome":expected,"proof":metrics,"prove_and_verify_ms":start.elapsed().as_secs_f64()*1000.,
            "scope":"single correctness sample; no throughput claim"
        }))?,
    )?;
    fs::write(output.join(format!("{name}.bin")), receipt.to_bytes()?)?;
    Ok(())
}
fn leb(mut n: usize, out: &mut Vec<u8>) {
    loop {
        let byte = (n & 127) as u8;
        n >>= 7;
        out.push(byte | if n == 0 { 0 } else { 128 });
        if n == 0 {
            break;
        }
    }
}
fn padded_module(bytes: usize) -> Result<Vec<u8>> {
    let mut wasm = wat::parse_str(r#"(module (func (export "main") (result i32) i32.const 42))"#)?;
    // One custom section with a one-byte name. Find the exact payload length,
    // including its LEB section-length prefix, so the binary hits the boundary.
    let payload = (1..6)
        .find_map(|prefix| {
            bytes.checked_sub(wasm.len() + 1 + prefix).filter(|&n| {
                let mut encoded = Vec::new();
                leb(n, &mut encoded);
                encoded.len() == prefix
            })
        })
        .ok_or_else(|| anyhow::anyhow!("invalid padding size"))?;
    wasm.push(0);
    leb(payload, &mut wasm);
    wasm.extend_from_slice(&[1, b'x']);
    wasm.resize(bytes, 0);
    Ok(wasm)
}
#[test]
fn exact_16_mib_input_proves_and_one_extra_byte_is_rejected() -> Result<()> {
    let limit = ResourceLimits::default().max_wasm_bytes as usize;
    let wasm = padded_module(limit)?;
    let p = RwasmProgram::compile(&wasm, "main")?;
    assert_eq!(wasm.len(), 16 * 1024 * 1024);
    let mut prover = CpuProver::new()?;
    check(&prover, &p, &[])?;
    proof(&mut prover, &p, &[], "16mib-module")?;
    let excessive = padded_module(limit + 1)?;
    let error = RwasmProgram::compile(&excessive, "main").err().unwrap();
    ensure!(error.to_string().contains("input limit"), "{error:#}");
    Ok(())
}
#[test]
fn full_64_mib_memory_end_access_grow_and_overflow_traps_prove() -> Result<()> {
    let mut prover = CpuProver::new()?;
    let p = compile(
        r#"(module (memory 1024) (func (export "main") (param i32 i32) (result i32) local.get 0 local.get 1 i32.store local.get 0 i32.load))"#,
    )?;
    let end = 64 * 1024 * 1024;
    for address in [
        0,
        1,
        1 << 20,
        (1 << 20) + 1,
        16 * 1024 * 1024,
        end - 4,
        end - 3,
        end,
        u32::MAX,
    ] {
        check(&prover, &p, &[address, 0x89abcdef])?;
    }
    proof(&mut prover, &p, &[end - 4, 0x89abcdef], "64mib-end-access")?;
    proof(&mut prover, &p, &[end - 3, 1], "64mib-end-trap")?;
    let p = compile(
        r#"(module (memory 1) (func (export "main") (param i32) (result i32) local.get 0 memory.grow drop i32.const 67108860 i32.const 287454020 i32.store i32.const 67108860 i32.load))"#,
    )?;
    for delta in [0, 1022, 1023, 1024, u32::MAX] {
        check(&prover, &p, &[delta])?;
    }
    proof(&mut prover, &p, &[1023], "64mib-grown-memory")?;
    let bad = wat::parse_str(
        r#"(module (memory 1025) (func (export "main") (result i32) i32.const 0))"#,
    )?;
    assert!(RwasmProgram::compile(&bad, "main").is_err());
    Ok(())
}
#[test]
fn more_than_one_mib_data_and_expanded_elements_do_not_alias_drop_flags() -> Result<()> {
    let mut prover = CpuProver::new()?;
    let mut source = String::from(
        r#"(module (memory 1) (table 1 funcref) (type $t (func (result i32))) (func $f (type $t) i32.const 77) (data $d ""#,
    );
    source.push_str(&"a".repeat((1 << 20) + 3));
    source.push_str(r#"") (elem $e func "#);
    // 262,145 u32 references occupy more than one MiB after compilation, despite
    // compact Wasm function indices. Previously they overlapped drop flags.
    source.push_str(&"$f ".repeat((1 << 18) + 1));
    source.push_str(
        r#") (func (export "main") (result i32)
        i32.const 0 i32.const 1048576 i32.const 3 memory.init $d
        i32.const 0 i32.const 262144 i32.const 1 table.init 0 $e
        i32.const 0 call_indirect (type $t) i32.const 0 i32.load8_u i32.add))"#,
    );
    let p = compile(&source)?;
    check(&prover, &p, &[])?;
    assert_eq!(p.execute_reference(&[], 100000)?.result, 174);
    proof(&mut prover, &p, &[], "large-data-and-elements")?;
    Ok(())
}
#[test]
fn large_native_program_proves_forward_and_backward_branches_beyond_one_mib() -> Result<()> {
    let mut source = String::from(
        r#"(module
        (func $main (export "main") (param i32) (result i32)
            local.get 0 if (result i32) i32.const 0 call $other else i32.const 42 end)
        (func $padding (param i32) (result i32) local.get 0 "#,
    );
    // Each count lowers to a few dozen native instructions; enough of them to pass 1 MiB of PC.
    source.push_str(&"i32.clz ".repeat(9000));
    source.push_str(r#") (func $other (param i32) (result i32) local.get 0 return_call $main))"#);
    let p = compile(&source)?;
    assert!(p.opcodes().len() > 4096);
    let mut prover = CpuProver::new()?;
    check(&prover, &p, &[1])?;
    let stats = CpuProver::lowering_stats(&p, &[1], 100000)?;
    assert!(stats.openvm_instructions * 4 > 1 << 20);
    proof(&mut prover, &p, &[1], "long-native-branches")?;
    Ok(())
}
#[test]
fn exact_compiled_code_boundary_and_native_budget_are_checked() -> Result<()> {
    let base = compile(r#"(module (func (export "main") (param i32) (result i32) local.get 0))"#)?
        .opcodes()
        .len();
    let n = ResourceLimits::default().max_compiled_instructions as usize - base;
    let body = "i32.extend8_s ".repeat(n);
    let source =
        format!(r#"(module (func (export "main") (param i32) (result i32) local.get 0 {body}))"#);
    let p = compile(&source)?;
    assert_eq!(p.opcodes().len(), 65536);
    let stats = CpuProver::lowering_stats(&p, &[17], 1000000)?;
    assert!(
        stats.openvm_instructions <= ResourceLimits::default().max_native_instructions as usize
    );
    let mut prover = CpuProver::new()?;
    proof(&mut prover, &p, &[17], "65536-opcode-program")?;
    let excessive = source.replacen("local.get 0", "local.get 0 i32.clz", 1);
    assert!(compile(&excessive).is_err());
    let limits = ResourceLimits {
        max_native_instructions: 32,
        ..Default::default()
    };
    let bounded = RwasmProgram::compile_with_limits(&wat::parse_str(&source)?, "main", limits)?;
    let error = CpuProver::lowering_stats(&bounded, &[17], 1000000).unwrap_err();
    assert!(error.to_string().contains("native instruction budget"));
    Ok(())
}
#[test]
fn configured_policies_are_validated_bound_and_reproduce_canonical_memory_limits() -> Result<()> {
    let wasm = wat::parse_str(
        r#"(module (memory 1) (func (export "main") (param i32) (result i32) local.get 0 memory.grow))"#,
    )?;
    let limits = ResourceLimits {
        max_wasm_bytes: 1 << 20,
        max_memory_pages: 4,
        max_execution_steps: 10000,
        ..Default::default()
    };
    let p = RwasmProgram::compile_with_limits(&wasm, "main", limits)?;
    let exact = CpuProver::lowering_stats(&p, &[3], 100000)?.openvm_instructions as u32;
    let exact_policy = ResourceLimits {
        max_native_instructions: exact,
        ..limits
    };
    let exact_program = RwasmProgram::compile_with_limits(&wasm, "main", exact_policy)?;
    assert_eq!(
        CpuProver::lowering_stats(&exact_program, &[3], 100000)?.openvm_instructions,
        exact as usize
    );
    let too_small = RwasmProgram::compile_with_limits(
        &wasm,
        "main",
        ResourceLimits {
            max_native_instructions: exact - 1,
            ..limits
        },
    )?;
    assert!(CpuProver::lowering_stats(&too_small, &[3], 100000).is_err());
    let mut prover = CpuProver::new()?;
    for delta in [0, 3, 4, u32::MAX] {
        check(&prover, &p, &[delta])?;
    }
    let (receipt, _) = prover.prove(&p, &[3], 100000)?;
    prover.verify(&p, &[3], 100000, &receipt)?;
    for altered in [
        ResourceLimits::default(),
        ResourceLimits {
            max_compiled_instructions: 1 << 22,
            ..limits
        },
        ResourceLimits {
            max_wasm_bytes: 128 * 1024 * 1024,
            ..limits
        },
        ResourceLimits {
            max_execution_steps: 10001,
            ..limits
        },
        ResourceLimits {
            max_native_instructions: limits.max_native_instructions - 1,
            ..limits
        },
    ] {
        let other = RwasmProgram::compile_with_limits(&wasm, "main", altered)?;
        assert!(prover.verify(&other, &[3], 100000, &receipt).is_err());
    }
    for invalid in [
        ResourceLimits {
            max_wasm_bytes: 128 * 1024 * 1024 + 1,
            ..Default::default()
        },
        ResourceLimits {
            max_memory_pages: 4097,
            ..Default::default()
        },
        ResourceLimits {
            max_execution_steps: 0,
            ..Default::default()
        },
    ] {
        assert!(RwasmProgram::compile_with_limits(&wasm, "main", invalid).is_err());
    }
    let zero = ResourceLimits {
        max_memory_pages: 0,
        ..Default::default()
    };
    let p = RwasmProgram::compile_with_limits(
        &wat::parse_str(
            r#"(module (memory 0) (func (export "main") (result i32) i32.const 0 memory.grow))"#,
        )?,
        "main",
        zero,
    )?;
    check(&prover, &p, &[])?;
    Ok(())
}

#[test]
fn immediate_and_lui_constants_cover_word_encoding_boundaries_with_real_proofs() -> Result<()> {
    let mut prover = CpuProver::new()?;
    for value in [
        0u32,
        1,
        0x7fff,
        0x8000,
        0xffff,
        0x10000,
        0x7fffff,
        0x800000,
        0x7fffffff,
        0x80000000,
        0xff800000,
        0xfffeffff,
        0xffff0000,
        u32::MAX,
    ] {
        let p = compile(&format!(
            r#"(module (func (export "main") (result i32) i32.const {}))"#,
            value as i32
        ))?;
        check(&prover, &p, &[])?;
        let (receipt, _) = prover.prove(&p, &[], 100000)?;
        assert_eq!(prover.verify(&p, &[], 100000, &receipt)?.result, value);
    }
    Ok(())
}

#[test]
fn large_guest_memory_cannot_alias_runtime_stacks_globals_tables_or_code_maps() -> Result<()> {
    let p = compile(
        r#"(module (memory 1024) (global $g (mut i32) (i32.const 17))
        (type $t (func (result i32))) (table 1 funcref)
        (func $callback (type $t) i32.const 29) (elem (i32.const 0) $callback)
        (func $write (param i32 i32) (result i32) local.get 0 local.get 1 i32.store local.get 0 i32.load)
        (func (export "main") (param i32 i32) (result i32)
            local.get 0 local.get 1 call $write global.get $g i32.add
            i32.const 0 call_indirect (type $t) i32.add))"#,
    )?;
    let mut prover = CpuProver::new()?;
    for address in [
        0x100000 - 65536,
        0x110000 - 65536,
        0x120000 - 65536,
        0x130000 - 65536,
        0x200000 - 65536,
        0x300000 - 65536,
        0x400000 - 65536,
        0x500000 - 65536,
        0x600000 - 65536,
    ] {
        check(&prover, &p, &[address, 0x89abcdef])?;
    }
    proof(
        &mut prover,
        &p,
        &[0x100000 - 65536, 0x89abcdef],
        "guest-store-isolation",
    )?;
    Ok(())
}

#[test]
fn a_program_beyond_the_default_native_budget_proves_with_a_taller_profile() -> Result<()> {
    // About 1.5 million native instructions: more than the default 2^20 budget admits.
    let mut source = String::from(
        r#"(module
        (func $main (export "main") (param i32) (result i32)
            local.get 0 if (result i32) i32.const 0 call $other else i32.const 42 end)
        (func $padding (param i32) (result i32) local.get 0 "#,
    );
    source.push_str(&"i32.clz ".repeat(40_000));
    source.push_str(r#") (func $other (param i32) (result i32) local.get 0 return_call $main))"#);
    let wasm = wat::parse_str(&source)?;
    let default = RwasmProgram::compile(&wasm, "main")?;
    let error = CpuProver::lowering_stats(&default, &[1], 100000).unwrap_err();
    assert!(error.to_string().contains("native instruction budget"));

    let limits = ResourceLimits {
        max_native_instructions: 1 << 21,
        ..Default::default()
    };
    let p = RwasmProgram::compile_with_limits(&wasm, "main", limits)?;
    let stats = CpuProver::lowering_stats(&p, &[1], 100000)?;
    assert!(stats.openvm_instructions > 1 << 20);
    // The default profile cannot commit this program, and says so instead of failing later.
    let mut small = CpuProver::new()?;
    let error = small
        .prove(&p, &[1], 100000)
        .err()
        .expect("the default profile must refuse a larger policy");
    assert!(error.to_string().contains("resource policy"), "{error:#}");
    let mut prover = CpuProver::with_limits(limits)?;
    check(&prover, &p, &[1])?;
    proof(&mut prover, &p, &[1], "two-million-instruction-budget")?;
    // A receipt of the taller profile is not accepted by the default one.
    let (receipt, _) = prover.prove(&p, &[0], 100000)?;
    assert_eq!(prover.verify(&p, &[0], 100000, &receipt)?.result, 42);
    assert!(small.verify(&p, &[0], 100000, &receipt).is_err());
    Ok(())
}
