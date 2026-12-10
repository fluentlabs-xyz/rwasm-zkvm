use super::escaped;
use anyhow::{ensure, Result};
use rwasm_openvm::{ModuleCatalog, StatelessRequest};
use rwasm_stf::{Context, Snapshot, StfRequest};
use rwasm_stf_types::abi;

/// One fixed app catalog, with computation and storage volume selected by input bytes.
pub fn modules(revert_root: bool) -> Result<[Vec<u8>; 3]> {
    let imports = include_str!("../wasm/imports.wat")
        .replace("{{READ_ID}}", &escaped(&abi::STORAGE_READ))
        .replace("{{WRITE_ID}}", &escaped(&abi::STORAGE_WRITE))
        .replace("{{STATE_MAIN}}", &abi::STATE_MAIN.to_string());
    [
        include_str!("../wasm/scaled-a.wat"),
        include_str!("../wasm/scaled-b.wat"),
        include_str!("../wasm/scaled-c.wat"),
    ]
    .map(|s| {
        wat::parse_str(
            s.replace("{{IMPORTS}}", &imports)
                .replace("{{COMMON}}", include_str!("../wasm/scaled-common.wat"))
                .replace(
                    "{{ROOT_EXIT}}",
                    if revert_root {
                        "i32.const -1 call $exit"
                    } else {
                        ""
                    },
                ),
        )
    })
    .into_iter()
    .collect::<core::result::Result<Vec<_>, _>>()?
    .try_into()
    .map_err(|_| anyhow::anyhow!("expected three modules"))
}

pub fn fixture(rounds: u32, slots: u32) -> Result<(ModuleCatalog, StfRequest, Snapshot)> {
    ensure!(
        rounds <= 65536 && (1..=32).contains(&slots),
        "scaled workload capacity exceeded"
    );
    let modules = modules(false)?;
    let mut catalog = ModuleCatalog::default();
    let ids = modules
        .iter()
        .enumerate()
        .map(|(i, wasm)| catalog.insert(wasm, &[(i as u32, "main")]))
        .collect::<Result<Vec<_>>>()?;
    let mut input = [ids[1], ids[2]].concat();
    input.extend(rounds.to_le_bytes());
    input.extend(slots.to_le_bytes());
    let context = Context {
        storage_address: [0x11; 20],
        caller: [0x22; 20],
        is_static: false,
    };
    let initial = Snapshot {
        cells: (0..slots)
            .map(|i| {
                let mut slot = [0; 32];
                slot[..4].copy_from_slice(&i.to_le_bytes());
                let mut value = [0; 32];
                value[..4].copy_from_slice(&(i + 7).to_le_bytes());
                rwasm_stf::Cell {
                    address: context.storage_address,
                    slot,
                    value,
                }
            })
            .collect(),
    };
    Ok((
        catalog,
        StfRequest {
            app: StatelessRequest {
                code_hash: ids[0],
                input,
                state: 0,
                fuel_limit: 20_000_000,
            },
            context,
            initial_state: initial.root(),
        },
        initial,
    ))
}

/// Independent reference for the fixed-width arithmetic result, outside either interpreter.
pub fn output(rounds: u32, slots: u32) -> Vec<u8> {
    let mix = |mut x: u32| {
        for _ in 0..rounds {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223) ^ x.rotate_left(7);
        }
        x
    };
    let a = mix(0x12345678);
    let b = mix(a ^ 0x9e3779b9);
    let c = mix(b ^ 0x85ebca6b);
    [a, b, c, b ^ c, slots, rounds]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}
