use anyhow::Result;
use rwasm_openvm::{ModuleCatalog, StatelessRequest};
use rwasm_stf::{Context, Snapshot, StfRequest};
use rwasm_stf_types::abi;
fn escaped(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("\\{b:02x}")).collect()
}
pub fn modules() -> Result<[Vec<u8>; 3]> {
    modules_with_root_exit(false)
}
pub fn modules_with_root_exit(revert: bool) -> Result<[Vec<u8>; 3]> {
    let imports = include_str!("../wasm/imports.wat")
        .replace("{{READ_ID}}", &escaped(&abi::STORAGE_READ))
        .replace("{{WRITE_ID}}", &escaped(&abi::STORAGE_WRITE))
        .replace("{{STATE_MAIN}}", &abi::STATE_MAIN.to_string());
    [
        include_str!("../wasm/a.wat"),
        include_str!("../wasm/b.wat"),
        include_str!("../wasm/c.wat"),
    ]
    .map(|s| {
        wat::parse_str(s.replace("{{IMPORTS}}", &imports).replace(
            "{{ROOT_EXIT}}",
            if revert {
                "i32.const -1 call $exit"
            } else {
                ""
            },
        ))
    })
    .into_iter()
    .collect::<core::result::Result<Vec<_>, _>>()?
    .try_into()
    .map_err(|_| anyhow::anyhow!("expected three modules"))
}
pub fn fixture() -> Result<(ModuleCatalog, StfRequest, Snapshot)> {
    let [a, b, c] = modules()?;
    let mut catalog = ModuleCatalog::default();
    let a = catalog.insert(&a, &[(0, "main")])?;
    let b = catalog.insert(&b, &[(1, "main")])?;
    let c = catalog.insert(&c, &[(2, "main")])?;
    let mut input = b.to_vec();
    input.extend(c);
    let initial = Snapshot::default();
    Ok((
        catalog,
        StfRequest {
            app: StatelessRequest {
                code_hash: a,
                input,
                state: 0,
                fuel_limit: 200_000,
            },
            context: Context {
                storage_address: [0x11; 20],
                caller: [0x22; 20],
                is_static: false,
            },
            initial_state: initial.root(),
        },
        initial,
    ))
}

// This fixture module is also path-included by tests that only use the original apps.
#[allow(dead_code)]
pub mod scaled;
