use anyhow::Result;
use rwasm_openvm::{FluentContext, FluentProver, RwasmProgram};

fn module(name: &str, arity: usize, body: &str, input: Vec<u8>) -> Result<RwasmProgram> {
    RwasmProgram::compile_fluent(
        &wat::parse_str(format!(
            r#"(module
      (import "fluentbase_v1preview" "{name}" (func $op (param {})))
      (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
      (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
      (memory 1) (func (export "main")
        i32.const 0 i32.const 0 i32.const {} call $read {body}))"#,
            "i32 ".repeat(arity),
            input.len()
        ))?,
        "main",
        FluentContext {
            input,
            max_output_bytes: 4096,
            ..Default::default()
        },
    )
}
fn operation(
    name: &str,
    args: &[u32],
    input: Vec<u8>,
    out: u32,
    bytes: u32,
) -> Result<RwasmProgram> {
    let args_text = args
        .iter()
        .map(|a| format!("i32.const {} ", *a as i32))
        .collect::<String>();
    module(
        name,
        args.len(),
        &format!("{args_text} call $op i32.const {out} i32.const {bytes} call $write"),
        input,
    )
}
fn compare(prover: &FluentProver, p: &RwasmProgram) -> Result<()> {
    let (actual, memory) = prover.execute_with_memory(p, &[], 1_000_000_000)?;
    let (expected, reference) = p.execute_fluent_reference_with_memory(&[], 1_000_000_000)?;
    assert_eq!(actual, expected);
    assert_eq!(memory.len(), reference.len());
    assert!(
        memory == reference,
        "first memory difference {:?}",
        memory.iter().zip(&reference).position(|(a, b)| a != b)
    );
    Ok(())
}
fn bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        })
        .collect()
}

#[test]
fn full_hashes_cover_sha_padding_and_blake3_tree_boundaries() -> Result<()> {
    let prover = FluentProver::new()?;
    for name in ["_sha256", "_blake3"] {
        for n in [
            0, 1, 3, 55, 56, 63, 64, 65, 127, 128, 1023, 1024, 1025, 2048, 3072, 4096, 8193, 16384,
        ] {
            let p = operation(
                name,
                &[1, n as u32, 3],
                {
                    let mut b = vec![0];
                    b.extend(bytes(n, 13));
                    b
                },
                3,
                32,
            )?;
            compare(&prover, &p)?;
        }
    }
    Ok(())
}
#[test]
fn raw_sha_accepts_arbitrary_schedules_unaligned_memory_and_overlapping_inputs() -> Result<()> {
    let prover = FluentProver::new()?;
    for offset in [0, 1, 3, 64] {
        compare(
            &prover,
            &operation(
                "_sha256_extend",
                &[offset],
                bytes(512, offset + 1),
                offset,
                256,
            )?,
        )?;
        for schedule in [0, 1, 17, 256] {
            compare(
                &prover,
                &operation(
                    "_sha256_compress",
                    &[offset, schedule],
                    bytes(512, 91),
                    offset,
                    32,
                )?,
            )?;
        }
    }
    for (name, args) in [
        ("_sha256_extend", vec![65472]),
        ("_sha256_compress", vec![0, 65400]),
        ("_sha256_compress", vec![u32::MAX, 0]),
        ("_sha256", vec![0, 1, u32::MAX]),
        ("_blake3", vec![u32::MAX, 0, 0]),
    ] {
        compare(&prover, &operation(name, &args, bytes(512, 5), 0, 32)?)?;
    }
    Ok(())
}
#[test]
fn hash_routines_are_reusable_and_have_real_proofs() -> Result<()> {
    let mut prover = FluentProver::new()?;
    for (name, args, out, len) in [
        ("_sha256", vec![0, 80, 3], 3, 32),
        ("_blake3", vec![0, 3073, 1], 1, 32),
        ("_sha256_extend", vec![3], 3, 256),
        ("_sha256_compress", vec![1, 32], 1, 32),
    ] {
        let a = args
            .iter()
            .map(|v| format!("i32.const {v} "))
            .collect::<String>();
        let p = module(
            name,
            args.len(),
            &format!("{a} call $op {a} call $op i32.const {out} i32.const {len} call $write"),
            bytes(4096, 53),
        )?;
        compare(&prover, &p)?;
        let (receipt, _) = prover.prove(&p, &[], 1_000_000_000)?;
        assert_eq!(
            prover.verify(&p, &[], 1_000_000_000, &receipt)?,
            p.execute_fluent_reference(&[], 1_000_000_000)?
        );
        let mut forged = receipt.clone();
        forged.outcome.output[0] ^= 1;
        assert!(prover.verify(&p, &[], 1_000_000_000, &forged).is_err());
    }
    Ok(())
}

fn put(input: &mut Vec<u8>, offset: usize, value: &num_bigint::BigUint, width: usize) {
    let mut value = value.to_bytes_le();
    value.resize(width, 0);
    if input.len() < offset + width {
        input.resize(offset + width, 0);
    }
    input[offset..offset + width].copy_from_slice(&value);
}
fn modulus(bls: bool) -> num_bigint::BigUint {
    num_bigint::BigUint::parse_bytes(if bls {b"4002409555221667393417789825735904156556882819939007885332058136124031650490837864442687629129015664037894272559787"}else{b"21888242871839275222246405745257275088696311157297823662689037894645226208583"},10).unwrap()
}
#[test]
fn all_fp1_fp2_operations_match_noncanonical_inputs_and_aliases() -> Result<()> {
    use num_bigint::BigUint;
    use num_traits::One;
    let prover = FluentProver::new()?;
    for bls in [false, true] {
        let width: usize = if bls { 48 } else { 32 };
        let p = modulus(bls);
        let max: BigUint = (BigUint::one() << (width * 8)) - 1u32;
        for fp2 in [false, true] {
            for op in ["add", "sub", "mul"] {
                let name = format!(
                    "_tower_fp{}_{}_{}",
                    if fp2 { 2 } else { 1 },
                    if bls { "bls12381" } else { "bn254" },
                    op
                );
                for (a, b) in [
                    (0u32.into(), 0u32.into()),
                    (1u32.into(), max.clone()),
                    (p.clone() - 1u32, p.clone() - 1u32),
                    (p.clone() + 1u32, p.clone() + 2u32),
                    (max.clone(), max.clone()),
                ] {
                    let mut input = vec![0; 512];
                    put(&mut input, 1, &a, width);
                    put(&mut input, 65, &(&a + 1u32), width);
                    put(&mut input, 129, &b, width);
                    put(&mut input, 193, &(&b + 2u32), width);
                    let args = if fp2 {
                        vec![1, 65, 129, 193]
                    } else {
                        vec![1, 129]
                    };
                    compare(&prover, &operation(&name, &args, input.clone(), 1, 128)?)?;
                    if fp2 {
                        compare(
                            &prover,
                            &operation(&name, &[1, 17, 129, 193], input, 1, 128)?,
                        )?;
                    }
                }
                let args = if fp2 {
                    vec![1, 65, u32::MAX, 193]
                } else {
                    vec![1, u32::MAX]
                };
                compare(&prover, &operation(&name, &args, vec![0xff; 512], 1, 128)?)?;
            }
        }
    }
    Ok(())
}
#[test]
fn wide_integers_cover_zero_even_moduli_carries_and_sequential_writes() -> Result<()> {
    use num_bigint::BigUint;
    use num_traits::One;
    let prover = FluentProver::new()?;
    let max: BigUint = (BigUint::one() << 256usize) - 1u32;
    for m in [
        0u32.into(),
        1u32.into(),
        2u32.into(),
        3u32.into(),
        BigUint::one() << 255,
        max.clone(),
    ] {
        for (a, b) in [
            (0u32.into(), max.clone()),
            (max.clone(), max.clone()),
            (
                BigUint::from_bytes_le(&bytes(32, 7)),
                BigUint::from_bytes_le(&bytes(32, 13)),
            ),
        ] {
            let mut input = vec![0; 128];
            put(&mut input, 1, &a, 32);
            put(&mut input, 33, &b, 32);
            put(&mut input, 65, &m, 32);
            compare(
                &prover,
                &operation("_uint256_mul_mod", &[1, 33, 65], input, 1, 32)?,
            )?;
        }
    }
    for (lo, hi) in [(4096, 4352), (1, 32), (65, 321), (4096, 65530), (65500, 0)] {
        for input in [vec![0xff; 512], bytes(512, 17)] {
            compare(
                &prover,
                &operation("_uint256_x2048_mul", &[1, 65, lo, hi], input, 4096, 288)?,
            )?;
        }
    }
    Ok(())
}

fn decimal(s: &str) -> num_bigint::BigUint {
    num_bigint::BigUint::parse_bytes(s.as_bytes(), 10).unwrap()
}
fn curve(
    name: &str,
) -> (
    usize,
    num_bigint::BigUint,
    num_bigint::BigUint,
    num_bigint::BigUint,
) {
    use k256::elliptic_curve::sec1::ToEncodedPoint;
    use num_bigint::BigUint;
    use num_traits::One;
    match name {
        "secp256k1"=>{let point=k256::AffinePoint::GENERATOR.to_encoded_point(false);(32,(BigUint::one()<<256usize)-(BigUint::one()<<32usize)-977u32,BigUint::from_bytes_be(point.x().unwrap()),BigUint::from_bytes_be(point.y().unwrap()))},
        "secp256r1"=>{let point=p256::AffinePoint::GENERATOR.to_encoded_point(false);(32,BigUint::parse_bytes(b"ffffffff00000001000000000000000000000000ffffffffffffffffffffffff",16).unwrap(),BigUint::from_bytes_be(point.x().unwrap()),BigUint::from_bytes_be(point.y().unwrap()))},
        "bn254"=>(32,modulus(false),1u32.into(),2u32.into()),
        "bls12381"=>(48,modulus(true),decimal("3685416753713387016781088315183077757961620795782546409894578378688607592378376318836054947676345821548104185464507"),decimal("1339506544944476473020471379941921221584933875938349620426543736416511423956333506472724655353366534992391756441569")),
        "ed25519"=>(32,(BigUint::one()<<255usize)-19u32,decimal("15112221349535400772501151409588531511454012693041857206046113283949847762202"),decimal("46316835694926478169428394003475163141307993866256225615783033603165251855960")),
        _=>unreachable!(),
    }
}
fn points(
    width: usize,
    x: &num_bigint::BigUint,
    y: &num_bigint::BigUint,
    u: &num_bigint::BigUint,
    v: &num_bigint::BigUint,
) -> Vec<u8> {
    let mut input = vec![0; 512];
    for (offset, value) in [(3, x), (3 + width, y), (257, u), (257 + width, v)] {
        put(&mut input, offset, value, width);
    }
    input
}
#[test]
fn raw_curve_arithmetic_matches_valid_off_curve_noncanonical_and_zero_denominator_cases(
) -> Result<()> {
    use num_bigint::BigUint;
    use num_traits::{One, Zero};
    let prover = FluentProver::new()?;
    for name in ["secp256k1", "secp256r1", "bn254", "bls12381", "ed25519"] {
        let (width, p, x, y) = curve(name);
        let add = format!("_{name}_add");
        let double = format!("_{name}_double");
        let initial = points(width, &x, &y, &x, &y);
        let doubled = operation(
            if name == "ed25519" { &add } else { &double },
            if name == "ed25519" { &[3, 257] } else { &[3] },
            initial,
            3,
            width as u32 * 2,
        )?;
        compare(&prover, &doubled)?;
        let output = doubled.execute_fluent_reference(&[], 1_000_000_000)?.output;
        let qx = BigUint::from_bytes_le(&output[..width]);
        let qy = BigUint::from_bytes_le(&output[width..]);
        for (a, b, u, v) in [
            (x.clone(), y.clone(), qx, qy),
            (
                BigUint::zero(),
                BigUint::one(),
                BigUint::one(),
                BigUint::one(),
            ),
            (0u32.into(), 0u32.into(), 0u32.into(), 1u32.into()),
            (p.clone(), 1u32.into(), x.clone(), y.clone()),
            (x.clone(), y.clone(), x.clone(), y.clone()),
        ] {
            compare(
                &prover,
                &operation(
                    &add,
                    &[3, 257],
                    points(width, &a, &b, &u, &v),
                    3,
                    width as u32 * 2,
                )?,
            )?;
            if name != "ed25519" {
                compare(
                    &prover,
                    &operation(
                        &double,
                        &[3],
                        points(width, &a, &b, &u, &v),
                        3,
                        width as u32 * 2,
                    )?,
                )?;
            }
        }
        compare(
            &prover,
            &operation(&add, &[3, u32::MAX], vec![0xff; 512], 3, width as u32 * 2)?,
        )?;
    }
    let a =
        decimal("90393249858788985237231628593243673548167146579814268721945474994541877372611");
    let b =
        decimal("33321104029277118100578831462130550309254424135206412570121538923759338004303");
    let u =
        decimal("61717728572175158701898635111983295176935961585742968051419350619945173564869");
    let v =
        decimal("28137966556353620208933066709998005335145594788896528644015312259959272398451");
    let p = operation("_ed25519_add", &[3, 257], points(32, &a, &b, &u, &v), 3, 64)?;
    compare(&prover, &p)?;
    let mut expected = vec![];
    put(
        &mut expected,
        0,
        &decimal("36213413123116753589144482590359479011148956763279542162278577842046663495729"),
        32,
    );
    put(
        &mut expected,
        32,
        &decimal("17093345531692682197799066694073110060588941459686871373458223451938707761683"),
        32,
    );
    assert_eq!(prover.execute(&p, &[], 1_000_000_000)?.output, expected);
    Ok(())
}
#[test]
fn decompression_matches_original_bytes_signs_flags_and_error_precedence() -> Result<()> {
    let prover = FluentProver::new()?;
    for name in ["secp256k1", "secp256r1", "bls12381", "ed25519"] {
        let (width, p, x, y) = curve(name);
        let op = format!("_{name}_decompress");
        let coordinate = if name == "ed25519" { y } else { x };
        for value in [coordinate.clone(), p, 0u32.into(), 1u32.into(), 2u32.into()] {
            for sign in 0..=2 {
                let mut input = vec![0; 512];
                put(&mut input, 3 + width, &value, width);
                compare(
                    &prover,
                    &operation(&op, &[3, sign], input, 3, width as u32 * 2)?,
                )?;
            }
        }
        for sign in [0, 2] {
            let mut input = vec![0; 512];
            put(&mut input, width - 1, &coordinate, width);
            compare(
                &prover,
                &operation(&op, &[u32::MAX, sign], input, 3, width as u32 * 2)?,
            )?;
        }
        compare(
            &prover,
            &operation(&op, &[u32::MAX - 64, 2], vec![0; 512], 3, width as u32 * 2)?,
        )?;
        if name == "bls12381" {
            for flag in [0x20, 0x40, 0x80, 0xc0, 0x60] {
                for sign in [0, 1] {
                    let mut input = vec![0; 512];
                    input[3 + 2 * width - 1] = flag;
                    compare(
                        &prover,
                        &operation(&op, &[3, sign], input, 3, width as u32 * 2)?,
                    )?;
                }
            }
        } else if name == "ed25519" {
            let mut input = vec![0; 512];
            put(&mut input, 35, &coordinate, 32);
            input[66] |= 128;
            compare(&prover, &operation(&op, &[3, 0], input, 3, 64)?)?;
        }
    }
    Ok(())
}

fn crypto_cases() -> Result<Vec<(String, RwasmProgram)>> {
    use num_bigint::BigUint;
    let mut cases = Vec::new();
    for name in ["_keccak256", "_sha256", "_blake3"] {
        cases.push((
            name.to_owned(),
            operation(name, &[1, 3073, 3], bytes(4096, 31), 3, 32)?,
        ));
    }
    for (name, args, out) in [
        ("_keccak256_permute", vec![3], 200),
        ("_sha256_extend", vec![3], 256),
        ("_sha256_compress", vec![1, 32], 32),
    ] {
        cases.push((
            name.into(),
            operation(name, &args, bytes(512, 11), args[0], out)?,
        ));
    }
    for bls in [false, true] {
        let width = if bls { 48 } else { 32 };
        for fp2 in [false, true] {
            for op in ["add", "sub", "mul"] {
                let name = format!(
                    "_tower_fp{}_{}_{}",
                    if fp2 { 2 } else { 1 },
                    if bls { "bls12381" } else { "bn254" },
                    op
                );
                let mut input = vec![0; 512];
                for (offset, value) in [(1, 2u32), (65, 7), (129, 3), (193, 11)] {
                    put(&mut input, offset, &value.into(), width);
                }
                cases.push((
                    name.clone(),
                    operation(
                        &name,
                        if fp2 { &[1, 65, 129, 193] } else { &[1, 129] },
                        input,
                        1,
                        128,
                    )?,
                ));
            }
        }
    }
    for name in ["secp256k1", "secp256r1", "bn254", "bls12381", "ed25519"] {
        let (width, _, x, y) = curve(name);
        let add = format!("_{name}_add");
        let double = format!("_{name}_double");
        let p = operation(
            if name == "ed25519" { &add } else { &double },
            if name == "ed25519" { &[3, 257] } else { &[3] },
            points(width, &x, &y, &x, &y),
            3,
            width as u32 * 2,
        )?;
        let out = p.execute_fluent_reference(&[], 1_000_000_000)?.output;
        let qx = BigUint::from_bytes_le(&out[..width]);
        let qy = BigUint::from_bytes_le(&out[width..]);
        cases.push((
            add.clone(),
            operation(
                &add,
                &[3, 257],
                points(width, &x, &y, &qx, &qy),
                3,
                width as u32 * 2,
            )?,
        ));
        if name != "ed25519" {
            cases.push((double, p));
        }
        if name != "bn254" {
            let op = format!("_{name}_decompress");
            let mut input = vec![0; 512];
            put(
                &mut input,
                3 + width,
                if name == "ed25519" { &y } else { &x },
                width,
            );
            cases.push((
                op.clone(),
                operation(&op, &[3, 1], input, 3, width as u32 * 2)?,
            ));
        }
    }
    cases.push((
        "_uint256_mul_mod".into(),
        operation("_uint256_mul_mod", &[1, 33, 65], bytes(128, 61), 1, 32)?,
    ));
    cases.push((
        "_uint256_x2048_mul".into(),
        operation(
            "_uint256_x2048_mul",
            &[1, 65, 4096, 4352],
            vec![0xff; 512],
            4096,
            288,
        )?,
    ));
    assert_eq!(cases.len(), 33);
    Ok(cases)
}

#[test]
fn arithmetic_proofs_cover_success_and_canonical_errors() -> Result<()> {
    let mut prover = FluentProver::new()?;
    let selected = [
        "_tower_fp2_bls12381_mul",
        "_uint256_x2048_mul",
        "_secp256k1_double",
        "_ed25519_decompress",
    ];
    let mut cases: Vec<_> = crypto_cases()?
        .into_iter()
        .filter(|(name, _)| selected.contains(&name.as_str()))
        .collect();
    let mut input = vec![0; 512];
    input[35] = 2;
    cases.push((
        "invalid-edwards-y".into(),
        operation("_ed25519_decompress", &[3, 0], input, 3, 64)?,
    ));
    let mut input = vec![0; 128];
    input[33..65].fill(255);
    cases.push((
        "invalid-field-subtraction".into(),
        operation("_tower_fp1_bn254_sub", &[1, 33], input, 1, 32)?,
    ));
    cases.push((
        "wide-multiply-partial-write".into(),
        operation(
            "_uint256_x2048_mul",
            &[1, 65, 4096, 65530],
            vec![255; 512],
            4096,
            288,
        )?,
    ));
    for (name, p) in cases {
        eprintln!("proving {name}");
        compare(&prover, &p)?;
        let (receipt, metrics) = prover.prove(&p, &[], 1_000_000_000)?;
        assert_eq!(
            prover.verify(&p, &[], 1_000_000_000, &receipt)?,
            p.execute_fluent_reference(&[], 1_000_000_000)?
        );
        eprintln!(
            "proved {name}: {} ms, {} segments",
            metrics.proving_ms, metrics.segments
        );
        let mut forged = receipt.clone();
        forged.outcome.execution.fuel_remaining ^= 1;
        assert!(prover.verify(&p, &[], 1_000_000_000, &forged).is_err());
    }
    Ok(())
}

fn source_fingerprint() -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::path::{Path, PathBuf};
    fn walk(path: &Path, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for entry in std::fs::read_dir(path)? {
            let path = entry?.path();
            if path.is_dir() {
                walk(&path, files)?;
            } else {
                files.push(path);
            }
        }
        Ok(())
    }
    let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let mut files = vec![
        root.join("Cargo.toml"),
        root.join("Cargo.lock"),
        root.join("crates/zkvm/Cargo.toml"),
        root.join("crates/zkvm/tests/crypto.rs"),
    ];
    walk(&root.join("crates/zkvm/src"), &mut files)?;
    files.sort();
    let mut hash = Sha256::new();
    for path in files {
        hash.update(path.strip_prefix(root)?.to_string_lossy().as_bytes());
        hash.update([0]);
        let bytes = std::fs::read(path)?;
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[test]
#[ignore = "proves all 33 crypto imports; run make crypto-full"]
fn every_crypto_import_has_a_real_proof() -> Result<()> {
    let mut prover = FluentProver::new()?;
    let fingerprint = source_fingerprint()?;
    let mut rows = Vec::new();
    let output = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .join("artifacts/crypto");
    std::fs::create_dir_all(&output)?;
    for (name, p) in crypto_cases()? {
        eprintln!("proving {name} ({}/33)", rows.len() + 1);
        compare(&prover, &p)?;
        let (receipt, metrics) = prover.prove(&p, &[], 1_000_000_000)?;
        let start = std::time::Instant::now();
        assert_eq!(
            prover.verify(&p, &[], 1_000_000_000, &receipt)?,
            p.execute_fluent_reference(&[], 1_000_000_000)?
        );
        let verification_ms = start.elapsed().as_secs_f64() * 1000.;
        let mut forged = receipt.clone();
        forged.outcome.output[0] ^= 1;
        assert!(prover.verify(&p, &[], 1_000_000_000, &forged).is_err());
        eprintln!(
            "proved {name}: {:.0} ms, {} segments",
            metrics.proving_ms, metrics.segments
        );
        rows.push(
            serde_json::json!({"import":name,"metrics":metrics,"verification_ms":verification_ms}),
        );
        std::fs::write(
            output.join("import-proofs.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"schema":"rwasm-openvm/crypto-imports/v1","source_fingerprint_sha256":fingerprint,"fluentbase_revision":rwasm_openvm::FLUENTBASE_REVISION,"fuel_limit":1_000_000_000u64,"complete":rows.len()==33,"timings_not_isolated":true,"imports":rows}),
            )?,
        )?;
    }
    Ok(())
}
