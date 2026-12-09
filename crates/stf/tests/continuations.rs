use anyhow::Result;
use rwasm_stf::{ContinuationStfProver, ContinuationStfReceipt, Policy};
use std::{fs, path::PathBuf};
#[path = "../../../examples/shared-state/src/lib.rs"]
mod fixtures;
#[test]
fn abc_storage_interruptions_resume_only_at_root_with_one_recursive_proof() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let elf = fs::read(root.join("artifacts/stf/continuation.elf"))?;
    let (catalog, expected, initial) = fixtures::fixture()?;
    let transaction = [0x51; 32];
    let mut prover =
        ContinuationStfProver::new(catalog.clone(), Default::default(), Policy::default(), &elf)?;
    let (receipt, final_state, metrics) = prover.prove(transaction, &expected, &initial)?;
    assert_eq!(receipt.frames.len(), 3);
    assert!(receipt.frames.iter().all(|f| f.fragments.len() > 1));
    assert_eq!(
        metrics.fragments,
        receipt
            .manifest
            .frames
            .iter()
            .map(|f| f.calls.len() + 1)
            .sum::<usize>()
    );
    assert_eq!(final_state.cells[0].value[0], 4);
    assert_eq!(receipt.outcome.output, 4u32.to_le_bytes());
    assert_eq!(receipt.manifest.frames[2].outcome.exit_code, -1);
    drop(prover);
    let verifier =
        ContinuationStfProver::new(catalog, Default::default(), Policy::default(), &elf)?;
    let encoded = receipt.to_bytes()?;
    let receipt = ContinuationStfReceipt::from_bytes(&encoded)?;
    let statement = verifier.verify(transaction, &expected, &receipt)?;
    assert_eq!(statement.transition.final_state, final_state.root());
    for case in 0..12 {
        let mut changed = receipt.clone();
        match case {
            0 => changed.frames[0].fragments[0].final_state.memory_root[0] ^= 1,
            1 => changed.frames[1].fragments[1].initial.pc ^= 4,
            2 => changed.frames[0].fragments[1].journal[144] ^= 1,
            3 => changed.frames[1].fragments[0].call_id = changed.frames[0].fragments[0].call_id,
            4 => {
                changed.frames[0].fragments.remove(0);
            }
            5 => changed.frames[0].fragments.swap(0, 1),
            6 => changed.frames[2].initial.program[0] ^= 1,
            7 => changed.manifest.frames[0].calls[0].outcome.output.push(1),
            8 => changed.frames[0].fragments[0].terminated = true,
            9 => changed.frames[0].fragments[0].journal[176] ^= 1,
            10 => {
                changed.proof.pop();
            }
            _ => changed.frames[1].fragments[0].proof_input_commit[0] ^= 1,
        }
        assert!(
            verifier.verify(transaction, &expected, &changed).is_err(),
            "tamper case {case}"
        );
    }
    assert!(verifier.verify([0x52; 32], &expected, &receipt).is_err());
    let mut changed = expected.clone();
    changed.context.is_static = true;
    assert!(verifier.verify(transaction, &changed, &receipt).is_err());
    let out = root.join("artifacts/stf/continuations");
    fs::create_dir_all(&out)?;
    fs::write(out.join("abc.proof"), encoded)?;
    fs::write(
        out.join("metrics.json"),
        serde_json::to_vec_pretty(&metrics)?,
    )?;
    eprintln!("{}", serde_json::to_string(&metrics)?);
    Ok(())
}

#[test]
fn root_resume_handles_are_single_use_scoped_and_renewed() -> Result<()> {
    use rwasm_openvm::{
        ContinuationEvent, ContinuationProver, ExecutionOutcome, FluentOutcome, FrameCall,
        ModuleCatalog, StatelessRequest,
    };
    use rwasm_stf::{ResumeHandle, RootSession};
    let wasm = wat::parse_str(
        r#"(module
        (import "fluentbase_v1preview" "_exec" (func $exec (param i32 i32 i32 i32 i32) (result i32)))
        (memory 1)
        (func (export "main")
          i32.const 0 i32.const 32 i32.const 0 i32.const 0 i32.const 0 call $exec drop
          i32.const 0 i32.const 32 i32.const 0 i32.const 0 i32.const 0 call $exec drop))"#,
    )?;
    let mut catalog = ModuleCatalog::default();
    let hash = catalog.insert(&wasm, &[(0, "main")])?;
    let mut prover = ContinuationProver::new(Default::default())?;
    let mut root = RootSession::new(&mut prover, &catalog, [1; 32]);
    let request = StatelessRequest {
        code_hash: hash,
        input: vec![],
        state: 0,
        fuel_limit: 10000,
    };
    let first = root.exec(&request)?;
    let pending = match first.receipt.event {
        ContinuationEvent::Interrupted(r) => r,
        _ => panic!("expected interruption"),
    };
    let handle = first.handle.unwrap();
    let response = |r: StatelessRequest| {
        let fuel_remaining = r.fuel_limit;
        FrameCall {
            request: r,
            outcome: FluentOutcome {
                execution: ExecutionOutcome {
                    result: 0,
                    trap: None,
                    fuel_consumed: 0,
                    fuel_remaining,
                    during_initialization: false,
                },
                exit_code: 0,
                output: vec![],
            },
        }
    };
    let answer = response(pending.clone());
    assert!(root
        .resume(
            ResumeHandle {
                transaction: [2; 32],
                ..handle
            },
            &answer
        )
        .is_err());
    assert!(root
        .resume(
            ResumeHandle {
                call_id: 999,
                ..handle
            },
            &answer
        )
        .is_err());
    let mut wrong = answer.clone();
    wrong.request.state ^= 1;
    assert!(root.resume(handle, &wrong).is_err());
    let second = root.resume(handle, &answer)?;
    assert!(root.resume(handle, &answer).is_err());
    let second_handle = second.handle.unwrap();
    assert_ne!(handle, second_handle);
    let pending = match second.receipt.event {
        ContinuationEvent::Interrupted(r) => r,
        _ => panic!("expected renewed interruption"),
    };
    let answer = response(pending);
    assert!(root.resume(handle, &answer).is_err());
    let last = root.resume(second_handle, &answer)?;
    assert!(matches!(last.receipt.event, ContinuationEvent::Complete(_)));
    assert!(last.handle.is_none() && root.is_complete());
    assert!(root.resume(second_handle, &answer).is_err());
    Ok(())
}
