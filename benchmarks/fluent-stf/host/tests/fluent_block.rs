//! Mixed full-block effects, canonical/native parity and invalid-witness rejection.
use alloy_primitives::{keccak256, Address, U256};
use fluent_openvm_stf_bench::RecordingExecutor;
use fluent_stf_benchmarks::{fixture::Fixture, shared};
use reth_trie::TrieAccount;
use std::{cell::RefCell, fs, path::PathBuf, process::Command, rc::Rc};

fn path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/evm-block")
}
#[test]
fn mixed_block_preserves_nested_rollback_and_matches_native_interruptions() -> anyhow::Result<()> {
    let fixture = Fixture::load(&path())?;
    assert!(fixture.expected.synthetic);
    assert_eq!(fixture.expected.transactions, 8);
    assert_eq!(fixture.expected.gas_used, 194_158);
    let (header, bridge) = shared::execute(fixture.input()?)?;
    fixture.expected.check(&header, &bridge)?;
    for (last, value) in [(0xa1, 4), (0xd2, 42), (0xe2, 7), (0xf2, 42)] {
        let address = Address::with_last_byte(last);
        let actual: U256 = fixture.post_state.storage_tries[&keccak256(address)]
            .get_rlp(keccak256(U256::ZERO.to_be_bytes::<32>()).as_slice())?
            .unwrap_or_default();
        assert_eq!(actual, U256::from(value));
    }
    let recipient: TrieAccount = fixture
        .post_state
        .state_trie
        .get_rlp(keccak256(Address::with_last_byte(0xd1)).as_slice())?
        .unwrap();
    assert_eq!(recipient.balance, U256::from(4000));
    let executor = Rc::new(RefCell::new(RecordingExecutor::new()?));
    let native = fluentbase_runtime::with_executor(executor.clone(), || {
        shared::execute(fixture.input().unwrap())
    })?;
    fixture.expected.check(&native.0, &native.1)?;
    let mut executor = executor.borrow_mut();
    assert!(executor.inner.take_error().is_none());
    assert_eq!(executor.inner.invocations, 6);
    assert_eq!(executor.inner.interruptions, 13);
    assert_eq!(executor.inner.resumptions, 13);
    Ok(())
}
#[test]
fn mixed_block_rejects_reordered_transactions_and_changed_gas() -> anyhow::Result<()> {
    let fixture = Fixture::load(&path())?;
    let mut changed = fixture.input()?;
    changed.current_block.body.transactions.swap(0, 1);
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| shared::execute(changed)));
    assert!(!matches!(result, Ok(Ok(_))), "invalid mixed block accepted");
    let mut changed = fixture.input()?;
    changed.current_block.header.gas_used += 1;
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| shared::execute(changed)));
    assert!(!matches!(result, Ok(Ok(_))), "invalid mixed block accepted");
    Ok(())
}
#[test]
fn mixed_fixture_regenerates_byte_for_byte_and_refuses_overwrite() -> anyhow::Result<()> {
    let destination =
        std::env::temp_dir().join(format!("fluent-block-regeneration-{}", std::process::id()));
    assert!(!destination.exists());
    assert!(Command::new(env!("CARGO_BIN_EXE_generate-fluent-block"))
        .arg("--evm")
        .arg(&destination)
        .status()?
        .success());
    for name in ["input.bin", "post-state.bin", "expected.json"] {
        assert_eq!(
            fs::read(path().join(name))?,
            fs::read(destination.join(name))?,
            "nondeterministic {name}"
        );
    }
    assert!(!Command::new(env!("CARGO_BIN_EXE_generate-fluent-block"))
        .arg("--evm")
        .arg(&destination)
        .status()?
        .success());
    fs::remove_dir_all(destination)?;
    Ok(())
}

#[test]
fn raw_mixed_block_matches_legacy_and_native_execution() -> anyhow::Result<()> {
    let fixture = Fixture::load(&path())?;
    let input = fixture.input()?;
    let raw = shared::encode_raw_witness(&input)?;
    assert_eq!(shared::decode(&raw)?, input);
    let canonical = shared::execute_witness(shared::decode_witness(&raw)?)?;
    fixture.expected.check(&canonical.0, &canonical.1)?;
    let executor = Rc::new(RefCell::new(RecordingExecutor::new()?));
    let native = fluentbase_runtime::with_executor(executor.clone(), || {
        shared::execute_witness(shared::decode_witness(&raw).unwrap())
    })?;
    fixture.expected.check(&native.0, &native.1)?;
    assert!(executor.borrow_mut().inner.take_error().is_none());
    assert_eq!(executor.borrow().inner.interruptions, 13);
    assert_eq!(executor.borrow().inner.resumptions, 13);
    Ok(())
}

#[test]
fn fluent_block_is_eight_isolated_rwasm_storage_transactions() -> anyhow::Result<()> {
    let fixture =
        Fixture::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/fluent-block"))?;
    assert_eq!(fixture.expected.transactions, 8);
    assert_eq!(fixture.expected.gas_used, 208_424);
    assert_eq!(fixture.expected.storage.len(), 8);
    let input = fixture.input()?;
    assert_eq!(input.bytecodes.len(), 8);
    assert!(input.bytecodes.iter().all(|code| code.is_rwasm()));
    let raw = shared::encode_raw_witness(&input)?;
    assert_eq!(shared::decode(&raw)?, input);
    let canonical = shared::execute_witness(shared::decode_witness(&raw)?)?;
    fixture.expected.check(&canonical.0, &canonical.1)?;
    for i in 0..8u8 {
        let address = Address::with_last_byte(0xa0 + i);
        let value: U256 = fixture.post_state.storage_tries[&keccak256(address)]
            .get_rlp(keccak256(U256::ZERO.to_be_bytes::<32>()).as_slice())?
            .unwrap();
        assert_eq!(value, U256::from(42 + i));
    }
    let executor = Rc::new(RefCell::new(RecordingExecutor::new()?));
    let native = fluentbase_runtime::with_executor(executor.clone(), || {
        shared::execute_witness(shared::decode_witness(&raw).unwrap())
    })?;
    fixture.expected.check(&native.0, &native.1)?;
    let mut executor = executor.borrow_mut();
    assert!(executor.inner.take_error().is_none());
    assert_eq!(
        (
            executor.inner.invocations,
            executor.inner.interruptions,
            executor.inner.resumptions
        ),
        (8, 8, 8)
    );
    Ok(())
}
#[test]
fn fluent_block_regenerates_and_rejects_reordered_transactions() -> anyhow::Result<()> {
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/fluent-block");
    let destination = std::env::temp_dir().join(format!(
        "rwasm-fluent-block-regeneration-{}",
        std::process::id()
    ));
    assert!(!destination.exists());
    assert!(Command::new(env!("CARGO_BIN_EXE_generate-fluent-block"))
        .arg(&destination)
        .status()?
        .success());
    for name in ["input.bin", "post-state.bin", "expected.json"] {
        assert_eq!(
            fs::read(source.join(name))?,
            fs::read(destination.join(name))?
        );
    }
    fs::remove_dir_all(destination)?;
    let mut changed = Fixture::load(&source)?.input()?;
    changed.current_block.body.transactions.swap(0, 1);
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| shared::execute(changed)));
    assert!(
        !matches!(result, Ok(Ok(_))),
        "reordered rWasm block accepted"
    );
    Ok(())
}
