use anyhow::Result;
use rwasm_openvm::ModuleCatalog;
use rwasm_stf::{Cell, Policy, Snapshot, UnifiedBlockProver, UnifiedBlockReceipt, UnifiedHashing};
use rwasm_stf_types::{
    abi, transition,
    unified::{transition_block, BlockInput, BlockStatement, Transaction},
    Context, Manifest, Request, TransitionInput,
};
use std::{fs, path::PathBuf};
#[path = "../../../examples/shared-state/src/lib.rs"]
mod fixtures;

fn kernel() -> Result<Vec<u8>> {
    Ok(fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/stf/unified.elf"),
    )?)
}
fn transaction(request: &rwasm_stf::StfRequest, id: u8) -> Transaction {
    Transaction {
        id: [id; 32],
        request: Request {
            code_hash: request.app.code_hash,
            input: request.app.input.clone(),
            state: request.app.state,
            fuel_limit: request.app.fuel_limit,
        },
        context: request.context,
    }
}
// Reference the standalone transition route to ensure removing its unused
// intermediate commitments preserves every field of the final block statement.
fn check_legacy_block_commitments(input: &BlockInput) -> Result<()> {
    let mut snapshot = input.initial.clone();
    let mut outcomes = Vec::new();
    for tx in &input.transactions {
        let (statement, next) = transition(
            &TransitionInput {
                request: tx.transaction.request.clone(),
                context: tx.transaction.context,
                policy: input.policy,
                initial: snapshot,
                manifest: Manifest {
                    frames: tx.frames.clone(),
                    app_vm_commit: [0; 32],
                },
            },
            |_, _| Ok(()),
        )
        .map_err(anyhow::Error::msg)?;
        outcomes.push(statement.outcome);
        snapshot = next;
    }
    let expected = BlockStatement {
        block_id: input.block_id,
        policy: input.policy,
        initial_state: input.initial.root(),
        final_state: snapshot.root(),
        transactions: input
            .transactions
            .iter()
            .map(|t| t.transaction.clone())
            .collect(),
        outcomes,
        trace: rwasm_stf_types::hash(b"rwasm/unified-block/trace/v1\0", &input.transactions),
    };
    let (actual, state) = transition_block(input).map_err(anyhow::Error::msg)?;
    assert_eq!(actual, expected);
    assert_eq!(actual.digest(), expected.digest());
    assert_eq!(state, snapshot);
    Ok(())
}

fn escaped(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("\\{b:02x}")).collect()
}

#[test]
fn unified_native_switches_preserve_shared_reads_rollback_and_static_context() -> Result<()> {
    for revert in [false, true] {
        let mut catalog = ModuleCatalog::default();
        let [a, b, c] = fixtures::modules_with_root_exit(revert)?;
        let a = catalog.insert(&a, &[(0, "main")])?;
        let b = catalog.insert(&b, &[(1, "main")])?;
        let c = catalog.insert(&c, &[(2, "main")])?;
        let prover =
            UnifiedBlockProver::new(catalog, Default::default(), Policy::default(), &kernel()?)?;
        for is_static in [false, true] {
            let tx = Transaction {
                id: [1; 32],
                request: Request {
                    code_hash: a,
                    input: [b, c].concat(),
                    state: 0,
                    fuel_limit: 200_000,
                },
                context: Context {
                    storage_address: [0x11; 20],
                    caller: [0x22; 20],
                    is_static,
                },
            };
            let initial = Snapshot {
                cells: vec![Cell {
                    address: tx.context.storage_address,
                    slot: [0; 32],
                    value: {
                        let mut v = [0; 32];
                        v[0] = 7;
                        v
                    },
                }],
            };
            let input = prover.prepare([2; 32], &[tx], &initial)?;
            check_legacy_block_commitments(&input)?;
            let (statement, snapshot) = transition_block(&input).map_err(anyhow::Error::msg)?;
            assert_eq!(prover.execute_prepared(&input)?, statement.digest());
            if revert || is_static {
                assert_eq!(snapshot, initial);
            } else {
                assert_eq!(snapshot.cells[0].value[0], 4);
                assert_eq!(input.transactions[0].frames.len(), 3);
            }
            if is_static {
                continue;
            }
            for case in 0..5 {
                let mut bad = input.clone();
                match case {
                    0 => bad.transactions[0].frames[0].calls[1].child = Some(0),
                    1 => bad.transactions[0].frames[0].outcome.output[0] ^= 1,
                    2 => bad.transactions[0].frames[2].outcome.fuel_consumed += 1,
                    3 => bad.transactions[0].frames[0].calls.clear(),
                    _ => {
                        let frame = bad.transactions[0].frames[2].clone();
                        bad.transactions[0].frames.push(frame);
                    }
                }
                assert!(prover.execute_prepared(&bad).is_err(), "case {case}");
            }
        }
    }
    Ok(())
}

fn counter() -> Result<(ModuleCatalog, Transaction)> {
    let imports = include_str!("../../../examples/shared-state/wasm/imports.wat")
        .replace("{{READ_ID}}", &escaped(&abi::STORAGE_READ))
        .replace("{{WRITE_ID}}", &escaped(&abi::STORAGE_WRITE))
        .replace("{{STATE_MAIN}}", &abi::STATE_MAIN.to_string());
    let wasm = wat::parse_str(format!(
        r#"(module {imports}
    (func (export "main")
      call $load i32.const 1 i32.add call $store
      call $load drop i32.const 448 i32.const 4 call $output
      i32.const 0 i32.const 0 i32.const 1 call $read
      i32.const 0 i32.load8_u if i32.const -1 call $exit end))"#
    ))?;
    let mut catalog = ModuleCatalog::default();
    let hash = catalog.insert(&wasm, &[(0, "main")])?;
    Ok((
        catalog,
        Transaction {
            id: [1; 32],
            request: Request {
                code_hash: hash,
                input: vec![0],
                state: 0,
                fuel_limit: 100_000,
            },
            context: Context {
                storage_address: [0x11; 20],
                caller: [0x22; 20],
                is_static: false,
            },
        },
    ))
}

#[test]
fn unified_block_chains_transactions_and_guest_rejects_coherent_forged_storage() -> Result<()> {
    let (catalog, tx) = counter()?;
    let prover =
        UnifiedBlockProver::new(catalog, Default::default(), Policy::default(), &kernel()?)?;
    let mut transactions = vec![tx.clone(); 3];
    for (i, t) in transactions.iter_mut().enumerate() {
        t.id = [i as u8; 32];
    }
    transactions[1].request.input[0] = 1;
    let input = prover.prepare([5; 32], &transactions, &Snapshot::default())?;
    check_legacy_block_commitments(&input)?;
    let (statement, snapshot) = transition_block(&input).map_err(anyhow::Error::msg)?;
    assert_eq!(
        statement
            .outcomes
            .iter()
            .map(|o| o.output[0])
            .collect::<Vec<_>>(),
        vec![1, 2, 2]
    );
    assert_eq!(statement.outcomes[1].exit_code, -1);
    assert_eq!(snapshot.cells[0].value[0], 2);
    assert_eq!(prover.execute_prepared(&input)?, statement.digest());
    // Every native app accepts this coherent, fabricated response tape: it sees 5,
    // writes 6, reads 6 and returns 6. The trusted block audit must reject the first read.
    let mut bad = prover.prepare([5; 32], &[tx], &Snapshot::default())?;
    let frame = &mut bad.transactions[0].frames[0];
    frame.calls[0].outcome.output[0] = 5;
    frame.calls[1].request.input[32] = 6;
    frame.calls[2].outcome.output[0] = 6;
    frame.outcome.output[0] = 6;
    assert!(prover.execute_prepared(&bad).is_err());
    let mut duplicate = input.clone();
    duplicate.transactions[1].transaction.id = duplicate.transactions[0].transaction.id;
    assert!(prover.execute_prepared(&duplicate).is_err());
    Ok(())
}

#[test]
fn unified_reentrant_app_instances_have_separate_globals_memories_and_resume_contexts() -> Result<()>
{
    let wasm = wat::parse_str(
        r#"(module
      (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
      (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
      (import "fluentbase_v1preview" "_exec" (func $exec (param i32 i32 i32 i32 i32) (result i32)))
      (memory 1) (global $g (mut i32) (i32.const 7))
      (type $t (func (result i32))) (table 1 funcref) (elem (i32.const 0) $get)
      (func $get (result i32) global.get $g)
      (func (export "main")
        i32.const 0 i32.const 0 i32.const 33 call $read
        i32.const 80 i32.const 111 i32.store
        ;; These guest offsets must never reach the root's saved registers/PC/call index.
        i32.const 24832 i32.const -1 i32.store
        i32.const 24960 i32.const -1 i32.store
        i32.const 32 i32.load8_u
        if
          i32.const 22 global.set $g
          i32.const 32 i32.const 0 i32.store8
          i32.const 0 i32.const 0 i32.const 33 i32.const 0 i32.const 0 call $exec drop
          i32.const 0 call_indirect (type $t) i32.const 22 i32.ne if unreachable end
          i32.const 80 i32.load i32.const 111 i32.ne if unreachable end
        else
          i32.const 99 global.set $g
          i32.const 80 i32.const 222 i32.store
        end
        i32.const 80 i32.const 4 call $write))"#,
    )?;
    let mut catalog = ModuleCatalog::default();
    let hash = catalog.insert(&wasm, &[(0, "main")])?;
    let mut request = hash.to_vec();
    request.push(1);
    let tx = Transaction {
        id: [7; 32],
        request: Request {
            code_hash: hash,
            input: request,
            state: 0,
            fuel_limit: 100_000,
        },
        context: Context {
            storage_address: [1; 20],
            caller: [2; 20],
            is_static: false,
        },
    };
    let prover =
        UnifiedBlockProver::new(catalog, Default::default(), Policy::default(), &kernel()?)?;
    let input = prover.prepare([8; 32], &[tx], &Snapshot::default())?;
    let (statement, _) = transition_block(&input).map_err(anyhow::Error::msg)?;
    assert_eq!(
        input.transactions[0].frames[1].outcome.output,
        222u32.to_le_bytes()
    );
    assert_eq!(statement.outcomes[0].output, 111u32.to_le_bytes());
    assert_eq!(prover.execute_prepared(&input)?, statement.digest());
    Ok(())
}

#[test]
fn unified_real_block_proof_survives_capacity_cuts_and_rejects_changed_claims() -> Result<()> {
    let (mut catalog, mut request, initial) = fixtures::fixture()?;
    let imports = include_str!("../../../examples/shared-state/wasm/imports.wat")
        .replace("{{READ_ID}}", &escaped(&abi::STORAGE_READ))
        .replace("{{WRITE_ID}}", &escaped(&abi::STORAGE_WRITE))
        .replace("{{STATE_MAIN}}", &abi::STATE_MAIN.to_string());
    let b = include_str!("../../../examples/shared-state/wasm/b.wat").replace("{{IMPORTS}}", &imports)
        .replace("(func (export \"main\")", r#"(func $burn (local $i i32)
          (loop $loop local.get $i i32.const 1 i32.add local.tee $i i32.const 50000 i32.lt_u br_if $loop))
          (func (export "main") call $burn"#);
    let b = catalog.insert(&wat::parse_str(b)?, &[(1, "main")])?;
    request.app.input[..32].copy_from_slice(&b);
    request.app.fuel_limit = 2_000_000;
    let txs = vec![transaction(&request, 1), transaction(&request, 2)];
    let elf = kernel()?;
    let prover = UnifiedBlockProver::with_trace_memory(
        catalog.clone(),
        Default::default(),
        Policy::default(),
        &elf,
        Some(1024 * 1024 * 1024),
    )?;
    let input = prover.prepare([3; 32], &txs, &initial)?;
    let segments = prover.execution_segments(&input)?;
    eprintln!(
        "capacity test: {} segments, active frames {:?}",
        segments.len(),
        segments.iter().map(|s| s.active_frame).collect::<Vec<_>>()
    );
    assert!(segments.len() > 1, "test must force capacity-driven cuts");
    assert!(
        segments[..segments.len() - 1]
            .iter()
            .any(|s| matches!(s.active_frame, Some(1 | 4))),
        "a capacity cut must occur inside B while A is suspended"
    );
    let (receipt, snapshot, metrics) = prover.prove([3; 32], &txs, &initial)?;
    assert_eq!(metrics.frames, 6);
    assert_eq!(metrics.interruptions, 20);
    assert_eq!(snapshot.cells[0].value[0], 4);
    let bytes = receipt.to_bytes()?;
    let restored = UnifiedBlockReceipt::from_bytes(&bytes)?;
    let verifier = UnifiedBlockProver::new(catalog, Default::default(), Policy::default(), &elf)?;
    assert_eq!(
        verifier.verify([3; 32], &txs, initial.root(), &restored)?,
        receipt.statement
    );
    for case in 0..8 {
        let mut bad = restored.clone();
        match case {
            0 => bad.input.transactions[0].transaction.context.caller[0] ^= 1,
            1 => bad.input.transactions[0].frames[0].outcome.output[0] ^= 1,
            2 => bad.statement.final_state[0] ^= 1,
            3 => bad.input.initial.cells.push(Cell {
                address: [1; 20],
                slot: [0; 32],
                value: [1; 32],
            }),
            4 => bad.proof[100] ^= 1,
            5 => bad.input.transactions.swap(0, 1),
            6 => bad.input.transactions[0].frames[0].request.code_hash[0] ^= 1,
            _ => bad.proof.push(0),
        }
        assert!(
            verifier
                .verify([3; 32], &txs, initial.root(), &bad)
                .is_err(),
            "case {case}"
        );
    }
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(UnifiedBlockReceipt::from_bytes(&trailing).is_err());
    assert!(verifier
        .verify([4; 32], &txs, initial.root(), &restored)
        .is_err());
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/unified/tests");
    fs::create_dir_all(&out)?;
    fs::write(out.join("block.proof"), bytes)?;
    fs::write(
        out.join("metrics.json"),
        serde_json::to_vec_pretty(&metrics)?,
    )?;
    fs::write(
        out.join("segments.json"),
        serde_json::to_vec_pretty(&segments)?,
    )?;
    Ok(())
}

#[test]
fn unified_apps_cannot_resume_any_frame_even_with_invalid_pointers() -> Result<()> {
    let wasm = wat::parse_str(
        r#"(module
      (import "fluentbase_v1preview" "_resume" (func $resume (param i32 i32 i32 i32 i32) (result i32)))
      (func (export "main") i32.const -1 i32.const -1 i32.const -1 i32.const -1 i32.const -1 call $resume drop))"#,
    )?;
    let mut catalog = ModuleCatalog::default();
    let hash = catalog.insert(&wasm, &[(0, "main")])?;
    let tx = Transaction {
        id: [9; 32],
        request: Request {
            code_hash: hash,
            input: vec![],
            state: 0,
            fuel_limit: 1000,
        },
        context: Context {
            storage_address: [1; 20],
            caller: [2; 20],
            is_static: false,
        },
    };
    let prover =
        UnifiedBlockProver::new(catalog, Default::default(), Policy::default(), &kernel()?)?;
    let input = prover.prepare([8; 32], &[tx], &Snapshot::default())?;
    check_legacy_block_commitments(&input)?;
    let (statement, snapshot) = transition_block(&input).map_err(anyhow::Error::msg)?;
    assert_eq!(snapshot, Snapshot::default());
    assert_eq!(
        statement.outcomes[0].exit_code,
        rwasm_stf_types::abi::ROOT_CALL_ONLY
    );
    assert_eq!(prover.execute_prepared(&input)?, statement.digest());
    Ok(())
}

#[test]
fn unified_native_sha_vectors_are_constrained_in_a_real_proof() -> Result<()> {
    for kernel_name in ["hash-conformance.elf", "hash-streaming-conformance.elf"] {
        let (catalog, request, initial) = fixtures::fixture()?;
        let elf = fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../artifacts/stf")
                .join(kernel_name),
        )?;
        // A native-SHA guest must fail transpilation on the RV32-only profile, never
        // silently execute a host hash implementation or accept an unconstrained hint.
        assert!(UnifiedBlockProver::with_hashing(
            catalog.clone(),
            Default::default(),
            Policy::default(),
            &elf,
            None,
            UnifiedHashing::SoftwareSha256
        )
        .is_err());
        let prover =
            UnifiedBlockProver::new(catalog.clone(), Default::default(), Policy::default(), &elf)?;
        let txs = vec![transaction(&request, 0x31)];
        let (receipt, snapshot, _) = prover.prove([0x32; 32], &txs, &initial)?;
        let input = &receipt.input;
        check_legacy_block_commitments(input)?;
        let profile = prover.execution_profile(input)?;
        assert!(
            profile.native_sha256_compressions > 400,
            "must actually execute the native compression vectors"
        );
        assert_eq!(
            profile.total_instructions,
            profile.kernel_instructions + profile.app_instructions + profile.switch_instructions
        );
        assert_eq!(snapshot.cells[0].value[0], 4);
        let bytes = receipt.to_bytes()?;
        let restored = UnifiedBlockReceipt::from_bytes(&bytes)?;
        let verifier =
            UnifiedBlockProver::new(catalog, Default::default(), Policy::default(), &elf)?;
        assert_eq!(
            verifier.verify([0x32; 32], &txs, initial.root(), &restored)?,
            receipt.statement
        );
        let mut bad = restored.clone();
        bad.proof[100] ^= 1;
        assert!(verifier
            .verify([0x32; 32], &txs, initial.root(), &bad)
            .is_err());
        let out = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/unified/hash-conformance")
            .join(kernel_name.trim_end_matches(".elf"));
        fs::create_dir_all(&out)?;
        fs::write(out.join("block.proof"), bytes)?;
        fs::write(
            out.join("profile.json"),
            serde_json::to_vec_pretty(&profile)?,
        )?;
    }
    Ok(())
}
