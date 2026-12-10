//! Shared, no-interpreter transition semantics compiled both for the host and native STF guest.
#![no_std]
extern crate alloc;
use alloc::{collections::BTreeMap, vec::Vec};
use serde::{Deserialize, Serialize};
use tiny_keccak::{Hasher, Keccak};

mod hashing;
pub use hashing::hash;
pub mod continuation;
pub mod unified;

pub type Hash = [u8; 32];
pub type Address = [u8; 20];
pub type Word = [u8; 32];
pub mod abi {
    include!(concat!(env!("OUT_DIR"), "/abi.rs"));
}
pub type Result<T> = core::result::Result<T, &'static str>;
fn require(ok: bool, error: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(error)
    }
}
pub fn keccak(bytes: &[u8]) -> Hash {
    let mut h = Keccak::v256();
    h.update(bytes);
    let mut out = [0; 32];
    h.finalize(&mut out);
    out
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Request {
    pub code_hash: Hash,
    pub input: Vec<u8>,
    pub state: u32,
    pub fuel_limit: u64,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Outcome {
    pub result: u32,
    pub trap: Option<u8>,
    pub during_initialization: bool,
    pub fuel_consumed: u64,
    pub fuel_remaining: u64,
    pub exit_code: i32,
    pub output: Vec<u8>,
}
impl Outcome {
    pub fn validate(&self, fuel: u64) -> Result<()> {
        require(
            self.fuel_consumed <= fuel && self.fuel_remaining == fuel - self.fuel_consumed,
            "invalid fuel accounting",
        )?;
        require(self.exit_code <= 0, "suspended outcomes are unsupported")?;
        require(
            self.trap.is_some() || !self.during_initialization,
            "invalid initializer status",
        )?;
        require(
            self.trap.is_none() || self.result == 0,
            "trapped result is not zero",
        )?;
        if let Some(t) = self.trap {
            require(
                t == abi::HALTED || abi::TRAP_EXITS.iter().any(|(code, _)| *code == t),
                "unsupported trap",
            )?;
        }
        Ok(())
    }
    pub fn status(&self) -> Result<i32> {
        match self.trap {
            None => Ok(0),
            Some(t) if t == abi::HALTED => Ok(self.exit_code),
            Some(t) => abi::TRAP_EXITS
                .iter()
                .find(|(code, _)| *code == t)
                .map(|(_, exit)| *exit)
                .ok_or("unsupported trap"),
        }
    }
    pub fn public_values(&self) -> Vec<u8> {
        let mut bytes = alloc::vec![0;64];
        bytes[..4].copy_from_slice(&self.result.to_le_bytes());
        let status = self.trap.map_or(0, |t| u32::from(t) + 1)
            | if self.during_initialization {
                1 << 16
            } else {
                0
            };
        bytes[4..8].copy_from_slice(&status.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.fuel_consumed.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.fuel_remaining.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.exit_code.to_le_bytes());
        bytes[28..32].copy_from_slice(&(self.output.len() as u32).to_le_bytes());
        bytes[32..].copy_from_slice(&keccak(&self.output));
        bytes
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Context {
    pub storage_address: Address,
    pub caller: Address,
    pub is_static: bool,
}
/// Explicit STF-kernel service policy. Fuel costs are not an Ethereum gas schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Policy {
    pub max_depth: u32,
    pub max_frames: u32,
    pub max_calls: u32,
    pub max_io_bytes: u32,
    pub max_state_slots: u32,
    pub max_total_fuel: u64,
    pub storage_read_fuel: u64,
    pub storage_write_fuel: u64,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            max_depth: 16,
            max_frames: 64,
            max_calls: 4096,
            max_io_bytes: 16 * 1024 * 1024,
            max_state_slots: 1024,
            max_total_fuel: 100_000_000,
            storage_read_fuel: 100,
            storage_write_fuel: 1000,
        }
    }
}
impl Policy {
    pub fn validate(self) -> Result<()> {
        require(
            (1..=64).contains(&self.max_depth) && (1..=1024).contains(&self.max_frames),
            "invalid frame limits",
        )?;
        require(
            (1..=16384).contains(&self.max_calls) && self.max_io_bytes <= 16 * 1024 * 1024,
            "invalid IO limits",
        )?;
        require(
            self.max_state_slots <= 65536 && self.max_total_fuel < u64::MAX,
            "invalid state/fuel limits",
        )
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cell {
    pub address: Address,
    pub slot: Word,
    pub value: Word,
}
/// Canonical sorted complete snapshot. This commitment is not Ethereum's MPT state root.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Snapshot {
    pub cells: Vec<Cell>,
}
impl Snapshot {
    pub fn validate(&self, policy: Policy) -> Result<()> {
        require(
            self.cells.len() <= policy.max_state_slots as usize,
            "state capacity exceeded",
        )?;
        let mut previous = None;
        for cell in &self.cells {
            let key = (cell.address, cell.slot);
            require(
                cell.value != [0; 32] && previous.is_none_or(|p| p < key),
                "state must be sorted, unique and nonzero",
            )?;
            previous = Some(key);
        }
        Ok(())
    }
    pub fn root(&self) -> Hash {
        hash(b"rwasm/stf/state/v1\0", self)
    }
}
#[derive(Clone)]
pub struct Journal {
    cells: BTreeMap<(Address, Word), Word>,
    policy: Policy,
}
impl Journal {
    pub fn new(snapshot: &Snapshot, policy: Policy) -> Result<Self> {
        policy.validate()?;
        snapshot.validate(policy)?;
        Ok(Self {
            cells: snapshot
                .cells
                .iter()
                .map(|c| ((c.address, c.slot), c.value))
                .collect(),
            policy,
        })
    }
    pub fn read(&self, address: Address, slot: Word) -> Word {
        self.cells.get(&(address, slot)).copied().unwrap_or([0; 32])
    }
    pub fn write(&mut self, address: Address, slot: Word, value: Word) -> Result<()> {
        let key = (address, slot);
        require(
            value == [0; 32]
                || self.cells.contains_key(&key)
                || self.cells.len() < self.policy.max_state_slots as usize,
            "state capacity exceeded",
        )?;
        if value == [0; 32] {
            self.cells.remove(&key);
        } else {
            self.cells.insert(key, value);
        }
        Ok(())
    }
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            cells: self
                .cells
                .iter()
                .map(|(&(address, slot), &value)| Cell {
                    address,
                    slot,
                    value,
                })
                .collect(),
        }
    }
    pub fn host(&mut self, request: &Request, context: Context) -> Result<Outcome> {
        let read = request.code_hash == abi::STORAGE_READ;
        require(
            read || request.code_hash == abi::STORAGE_WRITE,
            "unsupported STF host operation",
        )?;
        let cost = if read {
            self.policy.storage_read_fuel
        } else {
            self.policy.storage_write_fuel
        };
        if request.fuel_limit < cost {
            return Ok(Outcome {
                result: 0,
                trap: Some(abi::OUT_OF_FUEL_TRAP),
                during_initialization: false,
                fuel_consumed: request.fuel_limit,
                fuel_remaining: 0,
                exit_code: 0,
                output: Vec::new(),
            });
        }
        let valid =
            request.state == abi::STATE_MAIN && request.input.len() == if read { 32 } else { 64 };
        let mut code = if valid { 0 } else { abi::MALFORMED_EXIT };
        if valid && !read && context.is_static {
            code = abi::STATIC_WRITE_EXIT;
        }
        let mut output = Vec::new();
        if code == 0 {
            let slot = request.input[..32].try_into().unwrap();
            if read {
                output = self.read(context.storage_address, slot).to_vec();
            } else {
                self.write(
                    context.storage_address,
                    slot,
                    request.input[32..].try_into().unwrap(),
                )?;
            }
        }
        Ok(Outcome {
            result: 0,
            trap: (code != 0).then_some(abi::HALTED),
            during_initialization: false,
            fuel_consumed: cost,
            fuel_remaining: request.fuel_limit - cost,
            exit_code: code,
            output,
        })
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Call {
    pub request: Request,
    pub outcome: Outcome,
    pub child: Option<u32>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Frame {
    pub request: Request,
    pub outcome: Outcome,
    pub calls: Vec<Call>,
    /// Derived from the approved module by the verifier, never accepted verbatim from a receipt.
    pub executable_commit: Hash,
    /// Deferred-verifier proof input commitment; its proof obligation is discharged recursively.
    pub proof_input_commit: Hash,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub frames: Vec<Frame>,
    pub app_vm_commit: Hash,
}
impl Manifest {
    pub fn root(&self) -> Hash {
        hash(b"rwasm/stf/manifest/v1\0", self)
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Statement {
    pub request: Request,
    pub context: Context,
    pub policy: Policy,
    pub initial_state: Hash,
    pub final_state: Hash,
    pub manifest: Hash,
    pub outcome: Outcome,
}
impl Statement {
    pub fn digest(&self) -> Hash {
        hash(b"rwasm/stf/statement/v1\0", self)
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransitionInput {
    pub request: Request,
    pub context: Context,
    pub policy: Policy,
    pub initial: Snapshot,
    pub manifest: Manifest,
}
struct Budget {
    calls: u32,
    io: u64,
    fuel: u64,
}
/// Proves scheduling and journal semantics. The callback MUST cryptographically authenticate
/// each frame's exact executable, VM configuration and 64 public bytes in the guest circuit.
pub fn transition(
    input: &TransitionInput,
    mut verify: impl FnMut(&Frame, Hash) -> Result<()>,
) -> Result<(Statement, Snapshot)> {
    let final_state = transition_journal(input, &mut verify)?;
    let statement = Statement {
        request: input.request.clone(),
        context: input.context,
        policy: input.policy,
        initial_state: input.initial.root(),
        final_state: final_state.root(),
        manifest: input.manifest.root(),
        outcome: input.manifest.frames[0].outcome.clone(),
    };
    Ok((statement, final_state))
}
/// Apply ordered journal semantics without constructing a standalone transaction statement.
/// Native block execution authenticates frame computation in its shared execution history.
pub(crate) fn transition_journal(
    input: &TransitionInput,
    verify: &mut impl FnMut(&Frame, Hash) -> Result<()>,
) -> Result<Snapshot> {
    input.policy.validate()?;
    require(
        !input.manifest.frames.is_empty()
            && input.manifest.frames.len() <= input.policy.max_frames as usize,
        "invalid frame count",
    )?;
    let mut journal = Journal::new(&input.initial, input.policy)?;
    let mut next = 0;
    let mut budget = Budget {
        calls: 0,
        io: 0,
        fuel: 0,
    };
    run_frame(
        input,
        &input.request,
        &mut next,
        0,
        &mut journal,
        &mut budget,
        verify,
    )?;
    require(next == input.manifest.frames.len(), "unused frames")?;
    let final_state = journal.snapshot();
    Ok(final_state)
}

fn run_frame(
    input: &TransitionInput,
    expected: &Request,
    next: &mut usize,
    depth: u32,
    journal: &mut Journal,
    budget: &mut Budget,
    verify: &mut impl FnMut(&Frame, Hash) -> Result<()>,
) -> Result<()> {
    require(depth < input.policy.max_depth, "depth limit exceeded")?;
    let frame = input.manifest.frames.get(*next).ok_or("missing frame")?;
    require(&frame.request == expected, "frame request mismatch")?;
    frame.outcome.validate(expected.fuel_limit)?;
    budget.fuel = budget
        .fuel
        .checked_add(expected.fuel_limit)
        .ok_or("fuel overflow")?;
    budget.io += expected.input.len() as u64 + frame.outcome.output.len() as u64;
    require(
        budget.fuel <= input.policy.max_total_fuel && budget.io <= input.policy.max_io_bytes as u64,
        "frame work limit exceeded",
    )?;
    verify(frame, input.manifest.app_vm_commit)?;
    *next += 1;
    let checkpoint = journal.clone();
    for call in &frame.calls {
        budget.calls += 1;
        budget.io += call.request.input.len() as u64 + call.outcome.output.len() as u64;
        require(
            budget.calls <= input.policy.max_calls && budget.io <= input.policy.max_io_bytes as u64,
            "call limit exceeded",
        )?;
        call.outcome.validate(call.request.fuel_limit)?;
        if let Some(child) = call.child {
            require(child as usize == *next, "frame reused or out of order")?;
            let child_frame = input.manifest.frames.get(*next).ok_or("missing child")?;
            require(
                child_frame.outcome == call.outcome,
                "child response mismatch",
            )?;
            run_frame(
                input,
                &call.request,
                next,
                depth + 1,
                journal,
                budget,
                verify,
            )?;
        } else {
            require(
                journal.host(&call.request, input.context)? == call.outcome,
                "incorrect shared-state response",
            )?;
        }
    }
    if frame.outcome.status()? != 0 {
        *journal = checkpoint;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request(code_hash: Hash, input: Vec<u8>) -> Request {
        Request {
            code_hash,
            input,
            state: abi::STATE_MAIN,
            fuel_limit: 10_000,
        }
    }
    #[test]
    fn canonical_snapshot_and_journal_enforce_namespace_delete_and_limits() {
        let policy = Policy {
            max_state_slots: 1,
            ..Default::default()
        };
        let mut journal = Journal::new(&Snapshot::default(), policy).unwrap();
        let mut value = [0; 32];
        value[0] = 7;
        journal.write([1; 20], [0; 32], value).unwrap();
        assert_eq!(journal.read([1; 20], [0; 32]), value);
        assert_eq!(journal.read([2; 20], [0; 32]), [0; 32]);
        assert!(journal.write([2; 20], [0; 32], value).is_err());
        let snapshot = journal.snapshot();
        let mut duplicate = snapshot.clone();
        duplicate.cells.push(snapshot.cells[0].clone());
        assert!(Journal::new(&duplicate, Policy::default()).is_err());
        journal.write([1; 20], [0; 32], [0; 32]).unwrap();
        assert_eq!(journal.snapshot(), Snapshot::default());
        assert_ne!(snapshot.root(), journal.snapshot().root());
    }
    #[test]
    fn sdk_storage_payloads_check_static_context_fuel_and_error_order() {
        let policy = Policy::default();
        let mut journal = Journal::new(&Snapshot::default(), policy).unwrap();
        let context = Context {
            storage_address: [1; 20],
            caller: [2; 20],
            is_static: false,
        };
        let mut payload = alloc::vec![0;64];
        payload[32] = 9;
        assert_eq!(
            journal
                .host(&request(abi::STORAGE_WRITE, payload.clone()), context)
                .unwrap()
                .status()
                .unwrap(),
            0
        );
        assert_eq!(
            journal
                .host(&request(abi::STORAGE_READ, alloc::vec![0;32]), context)
                .unwrap()
                .output[0],
            9
        );
        let mut changed = context;
        changed.is_static = true;
        payload[32] = 3;
        assert_eq!(
            journal
                .host(&request(abi::STORAGE_WRITE, payload), changed)
                .unwrap()
                .status()
                .unwrap(),
            abi::STATIC_WRITE_EXIT
        );
        assert_eq!(journal.read(context.storage_address, [0; 32])[0], 9);
        let mut call = request(abi::STORAGE_WRITE, alloc::vec![0;64]);
        call.fuel_limit = 0;
        let out = journal.host(&call, context).unwrap();
        assert_eq!(out.trap, Some(abi::OUT_OF_FUEL_TRAP));
        out.validate(0).unwrap();
        let call = request(abi::STORAGE_WRITE, alloc::vec![0;63]);
        assert_eq!(
            journal.host(&call, changed).unwrap().status().unwrap(),
            abi::MALFORMED_EXIT
        );
    }
}
