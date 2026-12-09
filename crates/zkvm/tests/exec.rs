use anyhow::Result;
use rwasm_openvm::{
    ModuleCatalog, StatelessLimits, StatelessProver, StatelessReceipt, StatelessRequest,
};

fn fixture() -> Result<(ModuleCatalog, StatelessRequest)> {
    let mut catalog = ModuleCatalog::default();
    let a = catalog.insert(
        &wat::parse_str(include_str!("../../../examples/nested-exec/a.wat"))?,
        &[(0, "main")],
    )?;
    let b = catalog.insert(
        &wat::parse_str(include_str!("../../../examples/nested-exec/b.wat"))?,
        &[(1, "main")],
    )?;
    let c = catalog.insert(
        &wat::parse_str(include_str!("../../../examples/nested-exec/c.wat"))?,
        &[(2, "main")],
    )?;
    let mut input = Vec::from(b);
    input.extend(c);
    input.extend(19u32.to_le_bytes());
    Ok((
        catalog,
        StatelessRequest {
            code_hash: a,
            input,
            state: 0,
            fuel_limit: 200_000,
        },
    ))
}

#[test]
fn a_b_c_real_proofs_bind_every_call_and_reject_tampered_bundles() -> Result<()> {
    let (catalog, request) = fixture()?;
    let mut prover = StatelessProver::new(catalog.clone(), StatelessLimits::default())?;
    let (bundle, metrics) = prover.prove(&request)?;
    assert_eq!(metrics.len(), 3);
    assert!(metrics
        .iter()
        .all(|m| m.segments > 0 && m.receipt_bytes > 0));
    let bytes = bundle.to_bytes()?;
    let bundle = StatelessReceipt::from_bytes(&bytes)?;
    // A fresh verifier derives all three executables and initial memories from its own catalog.
    let verifier = StatelessProver::new(catalog.clone(), StatelessLimits::default())?;
    let result = verifier.verify(&request, &bundle)?;
    assert_eq!(result.output, 42u32.to_le_bytes());
    assert!(result.execution.trap.is_none());
    assert_eq!(
        bundle
            .frames
            .iter()
            .map(|f| f.children.clone())
            .collect::<Vec<_>>(),
        vec![vec![1], vec![2], vec![]]
    );
    assert!(
        bundle.frames[0].receipt.outcome.execution.fuel_consumed
            > bundle.frames[1].receipt.outcome.execution.fuel_consumed
    );
    let reject = |changed: StatelessReceipt| {
        assert!(verifier.verify(&request, &changed).is_err());
    };
    for index in 0..3 {
        for field in 0..7 {
            let mut changed = bundle.clone();
            let frame = &mut changed.frames[index];
            match field {
                0 => frame.request.code_hash[0] ^= 1,
                1 => frame.request.input[0] ^= 1,
                2 => frame.request.state ^= 1,
                3 => frame.request.fuel_limit -= 1,
                4 => frame.receipt.outcome.output[0] ^= 1,
                5 => frame.receipt.outcome.exit_code = -1,
                _ => frame.receipt.outcome.execution.fuel_consumed += 1,
            }
            reject(changed);
        }
    }
    let mut changed = bundle.clone();
    changed.frames.pop();
    reject(changed);
    let mut changed = bundle.clone();
    changed.frames.push(bundle.frames[2].clone());
    reject(changed);
    let mut changed = bundle.clone();
    changed.frames[0].children.clear();
    reject(changed);
    let mut changed = bundle.clone();
    changed.frames[0].children.push(1);
    reject(changed);
    let mut changed = bundle.clone();
    changed.frames[1].children = vec![1];
    reject(changed);
    let mut changed = bundle.clone();
    changed.frames.swap(1, 2);
    reject(changed);
    let mut trailing = bytes;
    trailing.push(0);
    assert!(StatelessReceipt::from_bytes(&trailing).is_err());
    assert!(
        StatelessProver::new(ModuleCatalog::default(), StatelessLimits::default())?
            .verify(&request, &bundle)
            .is_err()
    );
    let policy = StatelessLimits {
        max_depth: 2,
        ..Default::default()
    };
    assert!(StatelessProver::new(catalog.clone(), policy)?
        .verify(&request, &bundle)
        .is_err());
    let policy = StatelessLimits {
        max_frames: 2,
        ..Default::default()
    };
    assert!(StatelessProver::new(catalog.clone(), policy)?
        .verify(&request, &bundle)
        .is_err());
    let policy = StatelessLimits {
        frame: rwasm_openvm::ResourceLimits {
            max_memory_pages: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(StatelessProver::new(catalog, policy)?
        .verify(&request, &bundle)
        .is_err());
    Ok(())
}

#[test]
fn discovery_rejects_unknown_code_selectors_and_excessive_work_before_proving() -> Result<()> {
    let (catalog, mut request) = fixture()?;
    let mut prover = StatelessProver::new(catalog.clone(), StatelessLimits::default())?;
    request.input[0] ^= 1;
    assert!(prover.prove(&request).is_err());
    let (_, mut request) = fixture()?;
    request.state = 99;
    assert!(prover.prove(&request).is_err());
    let (_, request) = fixture()?;
    let limits = StatelessLimits {
        max_depth: 2,
        ..Default::default()
    };
    assert!(StatelessProver::new(catalog.clone(), limits)?
        .prove(&request)
        .is_err());
    let limits = StatelessLimits {
        max_total_fuel: 10,
        ..Default::default()
    };
    assert!(StatelessProver::new(catalog, limits)?
        .prove(&request)
        .is_err());
    Ok(())
}

#[test]
fn base_profile_rejects_exec_and_stateless_profile_rejects_resume() -> Result<()> {
    let a = wat::parse_str(include_str!("../../../examples/nested-exec/a.wat"))?;
    assert!(rwasm_openvm::RwasmProgram::compile_fluent(&a, "main", Default::default()).is_err());
    let resume = wat::parse_str(
        r#"(module
        (import "fluentbase_v1preview" "_resume" (func (param i32 i32 i32 i32 i32) (result i32)))
        (func (export "main")))"#,
    )?;
    let mut catalog = ModuleCatalog::default();
    let code_hash = catalog.insert(&resume, &[(0, "main")])?;
    let request = StatelessRequest {
        code_hash,
        input: vec![],
        state: 0,
        fuel_limit: 1000,
    };
    assert!(StatelessProver::new(catalog, Default::default())?
        .prove(&request)
        .is_err());
    Ok(())
}
