use anyhow::Result;
use rwasm_openvm::{
    ContinuationEvent, ContinuationProver, FluentOutcome, FrameCall, ModuleCatalog,
    StatelessRequest,
};

fn run(
    prover: &mut ContinuationProver,
    catalog: &ModuleCatalog,
    request: &StatelessRequest,
    proofs: &mut usize,
) -> Result<FluentOutcome> {
    let program = prover.compile(catalog, request)?;
    let (mut state, mut receipt) = prover.start(&program)?;
    let (mut boundary, mut sequence) = prover.verify(&program, &receipt, None)?;
    *proofs += 1;
    loop {
        match &receipt.event {
            ContinuationEvent::Complete(outcome) => return Ok(outcome.clone()),
            ContinuationEvent::Interrupted(pending) => {
                let response = FrameCall {
                    request: pending.clone(),
                    outcome: run(prover, catalog, pending, proofs)?,
                };
                (state, receipt) = prover.resume(&program, state, &response)?;
                (boundary, sequence) =
                    prover.verify(&program, &receipt, Some((&boundary, sequence, &response)))?;
                *proofs += 1;
            }
        }
    }
}
#[test]
fn nested_abc_has_real_interruption_and_resumption_proofs() -> Result<()> {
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
    let mut input = b.to_vec();
    input.extend(c);
    input.extend(19u32.to_le_bytes());
    let request = StatelessRequest {
        code_hash: a,
        input,
        state: 0,
        fuel_limit: 200_000,
    };
    let mut prover = ContinuationProver::new(Default::default())?;
    let mut proofs = 0;
    let outcome = run(&mut prover, &catalog, &request, &mut proofs)?;
    assert_eq!(outcome.output, 42u32.to_le_bytes());
    assert_eq!(proofs, 5); // A0, B0, C0, B1, A1: two genuine suspended prefixes.
    Ok(())
}
