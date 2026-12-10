use anyhow::Result;
use rwasm_openvm::{ContinuationProver, ModuleCatalog, StatelessRequest};
use rwasm_stf::{Cell, Context, NativeStf, Policy, Snapshot, StfRequest};
use stf_emulation::{execute, Frame, Input, Program};
#[test]
fn actual_nested_interpreter_matches_native_scheduler_fuel_storage_and_rollback() -> Result<()> {
    let compiler = ContinuationProver::new(Default::default())?;
    for revert in [false, true] {
        let modules = shared_state::modules_with_root_exit(revert)?;
        let mut catalog = ModuleCatalog::default();
        let mut ids = vec![];
        for (i, wasm) in modules.iter().enumerate() {
            ids.push(catalog.insert(wasm, &[(i as u32, "main")])?);
        }
        for is_static in [false, true] {
            let context = Context {
                storage_address: [0x11; 20],
                caller: [0x22; 20],
                is_static,
            };
            let mut value = [0; 32];
            value[0] = 7;
            let initial = Snapshot {
                cells: vec![Cell {
                    address: context.storage_address,
                    slot: [0; 32],
                    value,
                }],
            };
            let request = StatelessRequest {
                code_hash: ids[0],
                input: [ids[1], ids[2]].concat(),
                state: 0,
                fuel_limit: 200_000,
            };
            let expected = NativeStf::new(catalog.clone(), Default::default(), Policy::default())?
                .execute(
                    &StfRequest {
                        app: request.clone(),
                        context,
                        initial_state: initial.root(),
                    },
                    &initial,
                )?;
            let mut programs = vec![];
            for (i, id) in ids.iter().enumerate() {
                let mut r = request.clone();
                r.code_hash = *id;
                r.state = i as u32;
                let module = rwasm::RwasmModule::new_checked_exact(
                    &compiler.compile(&catalog, &r)?.canonical_module_bytes(),
                )?;
                programs.push(Program {
                    code_hash: *id,
                    selector: i as u32,
                    module,
                });
            }
            let input = Input {
                transaction: [0x51; 32],
                request: expected.frames[0].request.clone(),
                context,
                policy: Policy::default(),
                initial: initial.clone(),
            };
            let actual = execute(programs.clone(), input.clone()).map_err(anyhow::Error::msg)?;
            let frames: Vec<_> = expected
                .frames
                .iter()
                .map(|f| Frame {
                    request: f.request.clone(),
                    outcome: f.outcome.clone(),
                    calls: f.calls.clone(),
                })
                .collect();
            assert_eq!(actual.frames, frames, "revert={revert} static={is_static}");
            assert_eq!(actual.snapshot, expected.final_state);
            let wasm_programs = modules
                .iter()
                .enumerate()
                .map(|(i, wasm)| stf_wasm_emulation::Program {
                    code_hash: ids[i],
                    selector: i as u32,
                    wasm: wasm.clone(),
                })
                .collect::<Vec<_>>();
            let wasmi = stf_wasm_emulation::execute(wasm_programs.clone(), input.clone())
                .map_err(anyhow::Error::msg)?;
            assert_eq!(
                stf_wasm_emulation::application_projection(wasmi.clone()),
                stf_wasm_emulation::application_projection(actual.clone()),
                "wasmi revert={revert} static={is_static}"
            );
            assert_ne!(wasmi.outcome.fuel_consumed, actual.outcome.fuel_consumed);
            for frame in &wasmi.frames {
                frame
                    .outcome
                    .validate(frame.request.fuel_limit)
                    .map_err(anyhow::Error::msg)?;
                for call in &frame.calls {
                    call.outcome
                        .validate(call.request.fuel_limit)
                        .map_err(anyhow::Error::msg)?;
                }
            }
            let mut empty_fuel = input.clone();
            empty_fuel.request.fuel_limit = 0;
            let exhausted = stf_wasm_emulation::execute(wasm_programs.clone(), empty_fuel)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(
                exhausted.outcome.trap,
                Some(rwasm_stf_types::abi::OUT_OF_FUEL_TRAP)
            );
            assert_eq!(exhausted.snapshot, initial);
            let mut changed_code = wasm_programs;
            changed_code[0].wasm.push(0);
            assert!(stf_wasm_emulation::execute(changed_code, input.clone()).is_err());
            if revert || is_static {
                assert_eq!(actual.snapshot, initial);
            }
            let mut changed = actual.clone();
            changed.context.caller[0] ^= 1;
            assert_ne!(changed.digest(), actual.digest());
            changed = actual.clone();
            changed.transaction[0] ^= 1;
            assert_ne!(changed.digest(), actual.digest());
            let mut unknown = input.clone();
            unknown.request.input[0] ^= 1;
            if !is_static {
                assert!(execute(programs, unknown).is_err());
            }
        }
    }
    Ok(())
}

#[test]
fn scaled_apps_match_native_and_wasmi_with_independent_arithmetic_and_storage() -> Result<()> {
    let compiler = ContinuationProver::new(Default::default())?;
    for (rounds, slots) in [(0, 1), (4096, 1), (128, 32)] {
        let (catalog, request, initial) = shared_state::scaled::fixture(rounds, slots)?;
        let native = NativeStf::new(catalog.clone(), Default::default(), Policy::default())?
            .execute(&request, &initial)?;
        let mut programs = Vec::new();
        let mut wasm = Vec::new();
        for (i, bytes) in shared_state::scaled::modules(false)?
            .into_iter()
            .enumerate()
        {
            let hash = rwasm_stf_types::keccak(&bytes);
            let mut r = request.app.clone();
            r.code_hash = hash;
            r.state = i as u32;
            programs.push(Program {
                code_hash: hash,
                selector: i as u32,
                module: rwasm::RwasmModule::new_checked_exact(
                    &compiler.compile(&catalog, &r)?.canonical_module_bytes(),
                )?,
            });
            wasm.push(stf_wasm_emulation::Program {
                code_hash: hash,
                selector: i as u32,
                wasm: bytes,
            });
        }
        let input = Input {
            transaction: [0x51; 32],
            request: native.frames[0].request.clone(),
            context: request.context,
            policy: Policy::default(),
            initial: initial.clone(),
        };
        let interpreted = execute(programs, input.clone()).map_err(anyhow::Error::msg)?;
        let wasmi = stf_wasm_emulation::execute(wasm, input).map_err(anyhow::Error::msg)?;
        assert_eq!(
            interpreted.frames,
            native
                .frames
                .iter()
                .map(|f| Frame {
                    request: f.request.clone(),
                    outcome: f.outcome.clone(),
                    calls: f.calls.clone()
                })
                .collect::<Vec<_>>()
        );
        assert_eq!(interpreted.snapshot, native.final_state);
        assert_eq!(
            interpreted.outcome.output,
            shared_state::scaled::output(rounds, slots)
        );
        assert_eq!(interpreted.frames.len(), 3);
        assert_eq!(
            interpreted
                .frames
                .iter()
                .map(|f| f.calls.len())
                .sum::<usize>(),
            8 * slots as usize + 2
        );
        assert_eq!(
            stf_wasm_emulation::application_projection(wasmi),
            stf_wasm_emulation::application_projection(interpreted.clone())
        );
        let d = u32::from_le_bytes(interpreted.outcome.output[12..16].try_into()?);
        assert_eq!(interpreted.snapshot.cells.len(), slots as usize);
        for (i, cell) in interpreted.snapshot.cells.iter().enumerate() {
            assert_eq!(
                u32::from_le_bytes(cell.value[..4].try_into()?),
                d ^ i as u32
            );
            assert!(cell.value[4..].iter().all(|&b| b == 0));
        }
        assert_eq!(interpreted.frames[2].outcome.exit_code, -1);
    }
    assert!(shared_state::scaled::fixture(0, 0).is_err());
    assert!(shared_state::scaled::fixture(0, 33).is_err());
    Ok(())
}
