//! EVM-heavy and direct-rWasm synthetic full blocks, adapted from the pinned fixture suite generator (634ae02).
//! No RPC or production keys; reference execution computes every expected root.
use alloy_consensus::{
    proofs, Block, BlockBody, Header, SignableTransaction, TxEip1559, TxReceipt,
};
use alloy_network::TxSignerSync;
use alloy_primitives::{keccak256, Address, Bloom, Bytes, TxKind, B256, U256};
use alloy_signer_local::PrivateKeySigner;
use anyhow::{ensure, Result};
use fluent_stf_benchmarks::{
    fixture::{self, AccountCheck, Expected, StorageCheck},
    shared,
};
use reth_ethereum_primitives::TransactionSigned;
use reth_evm::execute::{BasicBlockExecutor, Executor};
use reth_primitives_traits::Block as _;
use reth_trie::{HashedPostState, KeccakKeyHasher, TrieAccount};
use revm::{
    database::InMemoryDB,
    state::{AccountInfo, Bytecode},
};
use rsp_client_executor::{evm::FluentEvmConfig, io::ClientExecutorInput};
use rsp_mpt::EthereumState;
use serde::{ser::SerializeStruct, Serialize, Serializer};
use serde_with::serde_as;
use std::{collections::BTreeMap, fs, sync::Arc};

// Sort map entries only for fixture serialization, preserving the production bincode wire format.
struct SortedState<'a>(&'a EthereumState);
impl Serialize for SortedState<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut state = serializer.serialize_struct("EthereumState", 2)?;
        state.serialize_field("state_trie", &self.0.state_trie)?;
        state.serialize_field(
            "storage_tries",
            &self.0.storage_tries.iter().collect::<BTreeMap<_, _>>(),
        )?;
        state.end()
    }
}
#[serde_as]
#[derive(Serialize)]
struct CanonicalInput<'a> {
    current_block: Bytes,
    #[serde_as(as = "Vec<alloy_consensus::serde_bincode_compat::Header>")]
    ancestor_headers: Vec<Header>,
    parent_state: SortedState<'a>,
    bytecodes: &'a [Bytecode],
    custom_beneficiary: Option<Address>,
    opcode_tracking: bool,
}

const A: Address = Address::with_last_byte(0xa1);
const B: Address = Address::with_last_byte(0xb1);
const C: Address = Address::with_last_byte(0xc1);
const RECIPIENT: Address = Address::with_last_byte(0xd1);
const BENEFICIARY: Address = Address::with_last_byte(0xe1);
const FUNDING: u64 = 10_000_000_000_000_000_000;

struct Account {
    address: Address,
    balance: U256,
    nonce: u64,
    code: Bytecode,
    storage: BTreeMap<U256, U256>,
}
impl Account {
    fn new(address: Address, code: Bytecode) -> Self {
        Self {
            address,
            balance: U256::ZERO,
            nonce: 1,
            code,
            storage: BTreeMap::new(),
        }
    }
}
fn raw(code: &str) -> Bytecode {
    Bytecode::new_legacy(hex::decode(code).unwrap().into())
}
fn check_stack(condition: &mut Vec<u8>) {
    // Continue only if the boolean on the stack is true; otherwise revert.
    let target = condition.len() + 9;
    condition.extend([
        0x61,
        (target >> 8) as u8,
        target as u8,
        0x57,
        0x60,
        0,
        0x60,
        0,
        0xfd,
        0x5b,
    ]);
}
fn expect_slot(code: &mut Vec<u8>, value: u8) {
    code.extend([0x60, 0, 0x54, 0x60, value, 0x14]);
    check_stack(code);
}
fn delegate(code: &mut Vec<u8>, to: Address, success: bool) {
    code.extend([0x60, 0, 0x60, 0, 0x60, 0, 0x60, 0, 0x73]);
    code.extend(to.as_slice());
    code.extend([0x5a, 0xf4]);
    if !success {
        code.push(0x15);
    }
    check_stack(code);
}
fn wasm_storage(value: u8) -> Result<Bytecode> {
    use fluentbase_sdk::{import_linker_v1_preview, syscall::SYSCALL_ID_STORAGE_WRITE};
    let id = SYSCALL_ID_STORAGE_WRITE
        .as_slice()
        .iter()
        .map(|b| format!("\\{b:02x}"))
        .collect::<String>();
    let wasm = wat::parse_str(format!(
        r#"(module
        (import "fluentbase_v1preview" "_exec" (func $exec (param i32 i32 i32 i32 i32) (result i32)))
        (memory (export "memory") 1)
        (data (i32.const 0) "{id}")
        (func (export "main")
            i32.const 64 i32.const {value} i32.store8
            i32.const 0 i32.const 32 i32.const 64 i32.const 0 i32.const 0 call $exec
            if unreachable end))"#
    ))?;
    let config = rwasm::CompilationConfig::default()
        .with_entrypoint_name("main".into())
        .with_import_linker(import_linker_v1_preview());
    let (module, _) = rwasm::RwasmModule::compile(config, &wasm)?;
    Ok(Bytecode::new_rwasm(module, None))
}

#[derive(Clone, Copy)]
enum BlockKind {
    Evm,
    Fluent,
}
impl BlockKind {
    fn name(self) -> &'static str {
        match self {
            Self::Evm => "evm-block",
            Self::Fluent => "fluent-block",
        }
    }
}
fn build(kind: BlockKind, destination: &std::path::Path) -> Result<()> {
    let name = kind.name();
    let tx_count = 8;
    let native = matches!(kind, BlockKind::Fluent);
    let nested = !native;
    // Public, fixed test key (0x01 repeated), strictly for synthetic fixtures.
    let signer: PrivateKeySigner =
        "0101010101010101010101010101010101010101010101010101010101010101".parse()?;
    let sender = signer.address();
    let spec = Arc::new(fluent_stf_primitives::fluent_chainspec());
    let mut accounts = vec![
        Account::new(sender, Bytecode::default()),
        Account::new(BENEFICIARY, Bytecode::default()),
    ];
    accounts[0].balance = U256::from(FUNDING);
    accounts[0].nonce = 0;
    accounts[1].balance = U256::from(1);
    accounts[1].nonce = 0;
    if nested {
        let mut a = vec![0x60, 1, 0x60, 0, 0x55];
        delegate(&mut a, B, true);
        expect_slot(&mut a, 4);
        a.push(0x00);
        let mut b = vec![];
        expect_slot(&mut b, 1);
        b.extend([0x60, 2, 0x60, 0, 0x55]);
        delegate(&mut b, C, false);
        expect_slot(&mut b, 2);
        b.extend([0x60, 4, 0x60, 0, 0x55, 0x00]);
        let mut c = vec![];
        expect_slot(&mut c, 2);
        c.extend([0x60, 3, 0x60, 0, 0x55, 0x60, 0, 0x60, 0, 0xfd]);
        let mut aa = Account::new(A, Bytecode::new_legacy(a.into()));
        aa.storage.insert(U256::ZERO, U256::from(7));
        accounts.extend([
            aa,
            Account::new(B, Bytecode::new_legacy(b.into())),
            Account::new(C, Bytecode::new_legacy(c.into())),
        ]);
    }

    if native {
        for index in 0..8u8 {
            let mut account = Account::new(
                Address::with_last_byte(0xa0 + index),
                wasm_storage(42 + index)?,
            );
            account.storage.insert(U256::ZERO, U256::from(7));
            accounts.push(account);
        }
    } else {
        for (address, code) in [
            (Address::with_last_byte(0xd2), raw("602a60005500")),
            (Address::with_last_byte(0xe2), raw("602a60005560006000fd")),
            (Address::with_last_byte(0xf2), wasm_storage(42)?),
        ] {
            let mut account = Account::new(address, code);
            account.storage.insert(U256::ZERO, U256::from(7));
            accounts.push(account);
        }
    }
    let mut needs_evm_runtime = false;
    for account in &mut accounts {
        if !account.code.is_empty() && account.code.is_legacy() {
            account.code = Bytecode::new_ownable_account(
                fluentbase_types::PRECOMPILE_EVM_RUNTIME,
                fluentbase_evm::EthereumMetadata::new_analyzed(account.code.original_bytes())
                    .write_to_bytes(),
            );
            needs_evm_runtime = true;
        }
    }
    if needs_evm_runtime {
        let address = fluentbase_types::PRECOMPILE_EVM_RUNTIME;
        let genesis = spec
            .genesis()
            .alloc
            .get(&address)
            .ok_or_else(|| anyhow::anyhow!("EVM runtime missing from pinned Fluent genesis"))?;
        let code = Bytecode::new_raw_checked(genesis.code.clone().unwrap())?;
        println!(
            "{name}: EVM owner runtime {} bytes",
            code.original_bytes().len()
        );
        let mut runtime = Account::new(address, code);
        runtime.balance = genesis.balance;
        runtime.nonce = genesis.nonce.unwrap_or_default();
        runtime.storage = genesis
            .storage
            .as_ref()
            .map(|m| {
                m.iter()
                    .map(|(k, v)| (U256::from_be_bytes(k.0), U256::from_be_bytes(v.0)))
                    .collect()
            })
            .unwrap_or_default();
        accounts.push(runtime);
    }
    let mut db = InMemoryDB::default();
    let mut initial = EthereumState {
        state_trie: Default::default(),
        storage_tries: Default::default(),
    };
    let mut bytecodes = vec![];
    for a in &accounts {
        let code_hash = a.code.hash_slow();
        let info = AccountInfo {
            balance: a.balance,
            nonce: a.nonce,
            code_hash,
            code: Some(a.code.clone()),
            ..Default::default()
        };
        db.insert_account_info(a.address, info);
        let trie = initial
            .storage_tries
            .entry(keccak256(a.address))
            .or_default();
        for (slot, value) in &a.storage {
            trie.insert_rlp(keccak256(slot.to_be_bytes::<32>()).as_slice(), *value)?;
            db.insert_account_storage(a.address, *slot, *value)?;
        }
        initial.state_trie.insert_rlp(
            keccak256(a.address).as_slice(),
            TrieAccount {
                nonce: a.nonce,
                balance: a.balance,
                storage_root: trie.hash(),
                code_hash,
            },
        )?;
        if !a.code.is_empty() {
            bytecodes.push(a.code.clone());
        }
    }
    let mut parent = spec.genesis_header().clone();
    parent.number = 1;
    parent.timestamp += 12;
    parent.gas_limit = 50_000_000;
    parent.gas_used = 25_000_000;
    parent.base_fee_per_gas = Some(1_000_000_000);
    parent.state_root = initial.state_root();
    parent.blob_gas_used = Some(0);
    parent.excess_blob_gas = Some(0);
    let mut txs = vec![];
    for nonce in 0..tx_count {
        let mut tx = TxEip1559 {
            chain_id: fluent_stf_primitives::FLUENT_CHAIN_ID,
            nonce: nonce as u64,
            gas_limit: 1_000_000,
            max_fee_per_gas: 2_000_000_000,
            max_priority_fee_per_gas: 1_000_000_000,
            to: TxKind::Call(if native {
                Address::with_last_byte(0xa0 + nonce as u8)
            } else {
                match nonce {
                    0..=3 => RECIPIENT,
                    4 => A,
                    5 => Address::with_last_byte(0xd2),
                    6 => Address::with_last_byte(0xe2),
                    7 => Address::with_last_byte(0xf2),
                    _ => unreachable!(),
                }
            }),
            value: if !native && nonce < 4 {
                U256::from(1000)
            } else {
                U256::ZERO
            },
            ..Default::default()
        };
        let signature = signer.sign_transaction_sync(&mut tx)?;
        txs.push(TransactionSigned::Eip1559(tx.into_signed(signature)));
    }
    let mut header = Header {
        parent_hash: parent.hash_slow(),
        beneficiary: BENEFICIARY,
        number: 2,
        timestamp: parent.timestamp + 12,
        gas_limit: parent.gas_limit,
        base_fee_per_gas: parent.base_fee_per_gas,
        transactions_root: proofs::calculate_transaction_root(&txs),
        withdrawals_root: Some(proofs::calculate_withdrawals_root(&[])),
        blob_gas_used: Some(0),
        excess_blob_gas: Some(0),
        parent_beacon_block_root: Some(B256::ZERO),
        requests_hash: parent.requests_hash,
        ..Default::default()
    };
    let body = BlockBody {
        transactions: txs,
        withdrawals: Some(Default::default()),
        ..Default::default()
    };
    let block = Block {
        header: header.clone(),
        body: body.clone(),
    }
    .try_into_recovered()
    .map_err(|_| anyhow::anyhow!("failed to recover fixture senders"))?;
    let config = FluentEvmConfig::new_with_default_factory(spec);
    let execution = BasicBlockExecutor::new(config, db).execute(&block)?;
    let mut post = initial.clone();
    post.update(&HashedPostState::from_bundle_state::<KeccakKeyHasher>(
        &execution.state.state,
    ));
    header.state_root = post.state_root();
    header.gas_used = execution.result.gas_used;
    let receipts = execution
        .result
        .receipts
        .iter()
        .map(|r| r.with_bloom_ref())
        .collect::<Vec<_>>();
    header.receipts_root = proofs::calculate_receipt_root(&receipts);
    header.logs_bloom = execution
        .result
        .receipts
        .iter()
        .fold(Bloom::ZERO, |mut b, r| {
            b.accrue_bloom(&r.bloom());
            b
        });
    header.requests_hash = Some(execution.result.requests.requests_hash());
    ensure!(
        execution
            .result
            .receipts
            .iter()
            .enumerate()
            .all(|(i, r)| r.status() == (native || i != 6)),
        "unexpected receipt status in {name}"
    );
    let input = ClientExecutorInput {
        current_block: Block {
            header: header.clone(),
            body,
        },
        ancestor_headers: vec![parent],
        parent_state: initial,
        bytecodes,
        custom_beneficiary: None,
        opcode_tracking: false,
    };
    let (actual, bridge) = shared::execute(input.clone())?;
    ensure!(actual == header, "reference/client headers differ");
    let mut storage = vec![];
    let storage_values: Vec<_> = if native {
        (0..8u8)
            .map(|i| (Address::with_last_byte(0xa0 + i), u64::from(42 + i)))
            .collect()
    } else {
        vec![
            (A, 4),
            (Address::with_last_byte(0xd2), 42),
            (Address::with_last_byte(0xe2), 7),
            (Address::with_last_byte(0xf2), 42),
        ]
    };
    for (address, value) in storage_values {
        let actual: U256 = post.storage_tries[&keccak256(address)]
            .get_rlp(keccak256(U256::ZERO.to_be_bytes::<32>()).as_slice())?
            .unwrap_or_default();
        ensure!(
            actual == U256::from(value),
            "independent mixed storage check failed"
        );
        storage.push(StorageCheck {
            address,
            slot: U256::ZERO,
            value: U256::from(value),
        });
    }
    let after = post
        .state_trie
        .get_rlp::<TrieAccount>(keccak256(sender).as_slice())?
        .unwrap();
    ensure!(after.nonce == tx_count as u64, "sender nonce mismatch");
    ensure!(
        after.balance
            == U256::from(FUNDING)
                - U256::from(if native { 0u64 } else { 4000 })
                - U256::from(header.gas_used) * U256::from(2_000_000_000u64),
        "independent sender balance mismatch"
    );
    let mut checks = vec![AccountCheck {
        address: sender,
        balance: after.balance,
        nonce: after.nonce,
    }];
    if !native {
        let recipient = post
            .state_trie
            .get_rlp::<TrieAccount>(keccak256(RECIPIENT).as_slice())?
            .unwrap();
        ensure!(
            recipient.balance == U256::from(4000u64),
            "independent transfer value mismatch"
        );
        checks.push(AccountCheck {
            address: RECIPIENT,
            balance: recipient.balance,
            nonce: recipient.nonce,
        });
    }
    let bytes = bincode::serialize(&CanonicalInput {
        current_block: alloy_rlp::encode(&input.current_block).into(),
        ancestor_headers: input.ancestor_headers.clone(),
        parent_state: SortedState(&input.parent_state),
        bytecodes: &input.bytecodes,
        custom_beneficiary: input.custom_beneficiary,
        opcode_tracking: input.opcode_tracking,
    })?;
    ensure!(
        shared::decode(&bytes)? == input,
        "canonical fixture encoding changed input"
    );
    let post_bytes = bincode::serialize(&SortedState(&post))?;
    let expected = Expected {
        name: name.into(),
        description: if native {
            "Synthetic Fluent block: eight direct rWasm contracts each commit one isolated storage write".into()
        } else {
            "Synthetic EVM-heavy block: four transfers, nested EVM rollback, EVM storage commit/revert and one direct rWasm storage call".into()
        },
        synthetic: true,
        chain_id: fluent_stf_primitives::FLUENT_CHAIN_ID,
        transactions: tx_count,
        input_sha256: fixture::sha256(&bytes),
        post_state_sha256: fixture::sha256(&post_bytes),
        parent_hash: header.parent_hash,
        block_hash: header.hash_slow(),
        state_root: header.state_root,
        receipts_root: header.receipts_root,
        gas_used: header.gas_used,
        withdrawal_hash: bridge.withdrawal_hash,
        deposit_hash: bridge.deposit_hash,
        storage,
        accounts: checks,
    };
    let dir = destination;
    fs::create_dir_all(dir)?;
    fs::write(dir.join("input.bin"), bytes)?;
    fs::write(dir.join("post-state.bin"), post_bytes)?;
    fs::write(
        dir.join("expected.json"),
        serde_json::to_vec_pretty(&expected)?,
    )?;
    println!(
        "{name}: {} tx, {} gas, block {}",
        tx_count, header.gas_used, expected.block_hash
    );
    Ok(())
}
fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let kind = if args.first().is_some_and(|arg| arg == "--evm") {
        args.remove(0);
        BlockKind::Evm
    } else {
        BlockKind::Fluent
    };
    ensure!(
        args.len() <= 1,
        "usage: generate-fluent-block [--evm] [new-directory]"
    );
    let destination = args.pop().map(std::path::PathBuf::from).unwrap_or_else(|| {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../fixtures")
            .join(kind.name())
    });
    ensure!(!destination.exists(), "fixture directory already exists");
    build(kind, &destination)
}
