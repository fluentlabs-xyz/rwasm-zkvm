use anyhow::Result;
use rwasm_stf::{Cell, NativeStf, Policy, Snapshot};
use rwasm_stf_types::{abi, transition, Manifest, TransitionInput};
#[path = "../../../examples/shared-state/src/lib.rs"]
mod fixtures;

#[test]
fn native_apps_share_live_journal_and_failed_child_writes_are_rolled_back() -> Result<()> {
    let (catalog, request, initial) = fixtures::fixture()?;
    let scheduler = NativeStf::new(catalog, Default::default(), Policy::default())?;
    let run = scheduler.execute(&request, &initial)?;
    assert_eq!(run.frames.len(), 3);
    assert_eq!(run.frames[0].outcome.output, 4u32.to_le_bytes());
    assert_eq!(run.frames[2].outcome.exit_code, -1);
    assert_eq!(run.final_state.cells.len(), 1);
    assert_eq!(run.final_state.cells[0].value[0], 4);
    let input = TransitionInput {
        request: run.frames[0].request.clone(),
        context: request.context,
        policy: Policy::default(),
        initial,
        manifest: Manifest {
            frames: run.frames,
            app_vm_commit: [0; 32],
        },
    };
    let (_, state) = transition(&input, |_, _| Ok(())).map_err(anyhow::Error::msg)?;
    assert_eq!(state, run.final_state);
    // Host semantic checks are not proof verification. These adversarial cases target the
    // same journal logic executed inside the real recursive STF guest.
    for change in 0..5 {
        let mut altered = input.clone();
        match change {
            0 => {
                altered.context.is_static = true;
            }
            1 => {
                let call = altered.manifest.frames[1]
                    .calls
                    .iter_mut()
                    .find(|c| c.request.code_hash == abi::STORAGE_READ)
                    .unwrap();
                call.outcome.output[0] = 0;
            }
            2 => {
                altered.manifest.frames[0].calls[1].child = Some(0);
            }
            3 => {
                altered.manifest.frames[2].outcome.fuel_consumed += 1;
            }
            _ => {
                altered
                    .manifest
                    .frames
                    .push(altered.manifest.frames[2].clone());
            }
        }
        assert!(
            transition(&altered, |_, _| Ok(())).is_err(),
            "case {change}"
        );
    }
    Ok(())
}
#[test]
fn static_storage_and_root_rollback_preserve_the_initial_authenticated_state() -> Result<()> {
    let (catalog, mut request, initial) = fixtures::fixture()?;
    request.context.is_static = true;
    let run = NativeStf::new(catalog, Default::default(), Policy::default())?
        .execute(&request, &initial)?;
    assert_eq!(run.frames.len(), 1);
    assert!(run.frames[0].outcome.trap.is_some());
    assert_eq!(
        run.frames[0].calls[0].outcome.exit_code,
        abi::STATIC_WRITE_EXIT
    );
    assert_eq!(run.final_state, initial);
    let [a, b, c] = fixtures::modules_with_root_exit(true)?;
    let mut catalog = rwasm_openvm::ModuleCatalog::default();
    let a = catalog.insert(&a, &[(0, "main")])?;
    let b = catalog.insert(&b, &[(1, "main")])?;
    let c = catalog.insert(&c, &[(2, "main")])?;
    let mut input = b.to_vec();
    input.extend(c);
    request.app.code_hash = a;
    request.app.input = input;
    request.context.is_static = false;
    let mut value = [0; 32];
    value[0] = 7;
    let initial = Snapshot {
        cells: vec![Cell {
            address: request.context.storage_address,
            slot: [0; 32],
            value,
        }],
    };
    request.initial_state = initial.root();
    let run = NativeStf::new(catalog, Default::default(), Policy::default())?
        .execute(&request, &initial)?;
    assert_eq!(run.frames.len(), 3);
    assert_eq!(run.frames[0].outcome.exit_code, -1);
    assert_eq!(run.final_state, initial);
    Ok(())
}

#[test]
fn mismatched_state_witness_and_broader_policy_fail_before_execution() -> Result<()> {
    let (catalog, mut request, initial) = fixtures::fixture()?;
    request.initial_state[0] ^= 1;
    let scheduler = NativeStf::new(catalog.clone(), Default::default(), Policy::default())?;
    assert!(scheduler.execute(&request, &initial).is_err());
    let limits = rwasm_openvm::StatelessLimits {
        max_frames: 1,
        ..Default::default()
    };
    assert!(NativeStf::new(catalog, limits, Policy::default()).is_err());
    Ok(())
}
