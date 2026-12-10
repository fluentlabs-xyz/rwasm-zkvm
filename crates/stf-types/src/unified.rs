//! Block statements for native apps and STF orchestration in one execution history.
use super::*;

pub const ROOT_HEAP_END: u32 = 32 * 1024 * 1024;
pub const BLOCK_INPUT_ADDRESS: u32 = ROOT_HEAP_END;
pub const APP_MEMORY_START: u32 = 64 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Transaction {
    pub id: Hash,
    pub request: Request,
    pub context: Context,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransactionWitness {
    pub transaction: Transaction,
    pub frames: Vec<Frame>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockInput {
    pub block_id: Hash,
    pub policy: Policy,
    pub initial: Snapshot,
    pub transactions: Vec<TransactionWitness>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockStatement {
    pub block_id: Hash,
    pub policy: Policy,
    pub initial_state: Hash,
    pub final_state: Hash,
    pub transactions: Vec<Transaction>,
    pub outcomes: Vec<Outcome>,
    pub trace: Hash,
}
impl BlockStatement {
    pub fn digest(&self) -> Hash {
        hash(b"rwasm/unified-block/statement/v1\0", self)
    }
}

/// Bounded shape checks only: no app execution, storage replay or proof verification.
pub fn validate_block(input: &BlockInput) -> Result<()> {
    input.policy.validate()?;
    require(
        !input.transactions.is_empty()
            && input.transactions.len() <= input.policy.max_frames as usize,
        "invalid transaction count",
    )?;
    let mut frames = 0usize;
    let mut calls = 0usize;
    let mut io = 0u64;
    let mut fuel = 0u64;
    for (i, tx) in input.transactions.iter().enumerate() {
        require(
            input.transactions[..i]
                .iter()
                .all(|p| p.transaction.id != tx.transaction.id),
            "duplicate transaction identity",
        )?;
        frames = frames
            .checked_add(tx.frames.len())
            .ok_or("frame overflow")?;
        for frame in &tx.frames {
            require(
                frame.executable_commit == [0; 32] && frame.proof_input_commit == [0; 32],
                "unexpected standalone proof metadata",
            )?;
            fuel = fuel
                .checked_add(frame.request.fuel_limit)
                .ok_or("fuel overflow")?;
            calls = calls
                .checked_add(frame.calls.len())
                .ok_or("call overflow")?;
            io += frame.request.input.len() as u64 + frame.outcome.output.len() as u64;
            for call in &frame.calls {
                io += call.request.input.len() as u64 + call.outcome.output.len() as u64;
            }
        }
    }
    require(
        frames <= input.policy.max_frames as usize
            && calls <= input.policy.max_calls as usize
            && io <= input.policy.max_io_bytes as u64
            && fuel <= input.policy.max_total_fuel,
        "block work capacity exceeded",
    )?;
    input.initial.validate(input.policy)?;
    Ok(())
}

/// Semantic audit only. A unified executable must additionally execute every approved
/// native frame and compare its actual journal/output with the claimed outcome.
/// This function is not a standalone app-proof verifier.
pub fn transition_block(input: &BlockInput) -> Result<(BlockStatement, Snapshot)> {
    validate_block(input)?;
    let mut snapshot = input.initial.clone();
    let mut outcomes = Vec::new();
    for tx in &input.transactions {
        let transition_input = TransitionInput {
            request: tx.transaction.request.clone(),
            context: tx.transaction.context,
            policy: input.policy,
            initial: snapshot,
            manifest: Manifest {
                frames: tx.frames.clone(),
                app_vm_commit: [0; 32],
            },
        };
        snapshot = transition_journal(&transition_input, &mut |_, _| Ok(()))?;
        outcomes.push(transition_input.manifest.frames[0].outcome.clone());
    }
    Ok((
        BlockStatement {
            block_id: input.block_id,
            policy: input.policy,
            initial_state: input.initial.root(),
            final_state: snapshot.root(),
            transactions: input
                .transactions
                .iter()
                .map(|tx| tx.transaction.clone())
                .collect(),
            outcomes,
            trace: hash(b"rwasm/unified-block/trace/v1\0", &input.transactions),
        },
        snapshot,
    ))
}
