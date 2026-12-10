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
