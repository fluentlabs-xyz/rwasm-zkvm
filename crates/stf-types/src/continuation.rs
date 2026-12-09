//! Root-owned interruption protocol, shared by host and the native verification guest.
use super::*;
use alloc::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Boundary {
    pub program: [u32; 8],
    pub pc: u32,
    pub memory_root: [u32; 8],
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fragment {
    pub initial: Boundary,
    pub final_state: Boundary,
    pub terminated: bool,
    pub journal: Vec<u8>,
    /// A positive, transaction-scoped, single-use handle; zero only on completion.
    pub call_id: u32,
    pub executable_commit: Hash,
    pub proof_input_commit: Hash,
    pub intermediate: Vec<Segment>,
}
/// One physical OpenVM segment. A logical interruption can span automatic trace cuts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Segment {
    pub initial: Boundary,
    pub final_state: Boundary,
    pub terminated: bool,
    pub journal: Vec<u8>,
    pub executable_commit: Hash,
    pub proof_input_commit: Hash,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameFragments {
    /// Reconstructed by the external verifier from approved code and invocation.
    pub initial: Boundary,
    pub pause_pcs: Vec<u32>,
    pub fragments: Vec<Fragment>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContinuationInput {
    pub transaction: Hash,
    pub transition: TransitionInput,
    pub frames: Vec<FrameFragments>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuationStatement {
    pub transaction: Hash,
    pub transition: Statement,
    pub continuations: Hash,
}
impl ContinuationStatement {
    pub fn digest(&self) -> Hash {
        hash(b"rwasm/stf/continuation-statement/v2\0", self)
    }
}
impl Fragment {
    pub fn segments(&self) -> impl Iterator<Item = Segment> + '_ {
        self.intermediate
            .iter()
            .cloned()
            .chain(core::iter::once(Segment {
                initial: self
                    .intermediate
                    .last()
                    .map_or(&self.initial, |s| &s.final_state)
                    .clone(),
                final_state: self.final_state.clone(),
                terminated: self.terminated,
                journal: self.journal.clone(),
                executable_commit: self.executable_commit,
                proof_input_commit: self.proof_input_commit,
            }))
    }
}
impl Segment {
    /// Exact byte output of the pinned continuation deferred-verifier circuit.
    /// Field elements have canonical four-byte little-endian encodings.
    pub fn proof_output(&self, vm: Hash) -> Vec<u8> {
        let mut output = self.executable_commit.to_vec();
        output.extend(vm);
        for word in self
            .initial
            .program
            .into_iter()
            .chain([
                self.initial.pc,
                self.final_state.pc,
                if self.terminated { 0 } else { 42 },
                u32::from(self.terminated),
            ])
            .chain(self.initial.memory_root)
            .chain(self.final_state.memory_root)
        {
            output.extend(word.to_le_bytes());
        }
        for &byte in &self.journal {
            output.extend(u32::from(byte).to_le_bytes());
        }
        output
    }
}
pub fn response_digest(call: &Call) -> Result<Hash> {
    call.outcome.validate(call.request.fuel_limit)?;
    let r = &call.request;
    let mut bytes = r.code_hash.to_vec();
    bytes.extend(r.state.to_le_bytes());
    bytes.extend((r.input.len() as u32).to_le_bytes());
    bytes.extend(r.fuel_limit.to_le_bytes());
    bytes.extend(call.outcome.fuel_consumed.to_le_bytes());
    bytes.extend(call.outcome.status()?.to_le_bytes());
    bytes.extend((call.outcome.output.len() as u32).to_le_bytes());
    for data in [&r.input, &call.outcome.output] {
        bytes.extend(data);
        bytes.resize(bytes.len().next_multiple_of(4), 0);
    }
    Ok(keccak(&bytes))
}
/// Validates root-only resume ownership by construction: applications can only supply
/// request/response bytes. This kernel consumes each suspended context once in DFS call
/// order and authenticates the exact memory/PC passed to its successor fragment.
pub fn transition_continuations(
    input: &ContinuationInput,
    mut verify: impl FnMut(&Fragment, Hash) -> Result<()>,
) -> Result<(ContinuationStatement, Snapshot)> {
    let base = &input.transition;
    require(
        input.frames.len() == base.manifest.frames.len(),
        "continuation frame count mismatch",
    )?;
    let mut frame_index = 0;
    let mut handles = BTreeSet::new();
    let (statement, state) = transition(base, |frame, vm| {
        let entry = &input.frames[frame_index];
        frame_index += 1;
        require(
            entry.fragments.len() == frame.calls.len() + 1,
            "missing/extra continuation fragments",
        )?;
        let mut previous = &entry.initial;
        for (index, fragment) in entry.fragments.iter().enumerate() {
            require(
                &fragment.initial == previous,
                "continuation context mismatch",
            )?;
            require(
                fragment.initial.program == fragment.final_state.program,
                "continuation program mismatch",
            )?;
            require(
                fragment.journal.len() == 128 && fragment.journal[116..].iter().all(|&b| b == 0),
                "invalid continuation journal",
            )?;
            let journal = &fragment.journal;
            let count = u32::from_le_bytes(journal[80..84].try_into().unwrap());
            let expected_response = if index == 0 {
                [0; 32]
            } else {
                response_digest(&frame.calls[index - 1])?
            };
            require(
                journal[84..116] == expected_response,
                "resume response mismatch",
            )?;
            if index < frame.calls.len() {
                let request = &frame.calls[index].request;
                require(
                    !fragment.terminated && entry.pause_pcs.contains(&fragment.final_state.pc),
                    "invalid interruption boundary",
                )?;
                require(count as usize == index + 1, "skipped/replayed interruption")?;
                require(
                    fragment.call_id > 0 && handles.insert(fragment.call_id),
                    "reused resume handle",
                )?;
                require(
                    journal[0..32] == request.code_hash
                        && journal[32..64] == keccak(&request.input)
                        && journal[64..68] == (request.input.len() as u32).to_le_bytes()
                        && journal[68..72] == request.state.to_le_bytes()
                        && journal[72..80] == request.fuel_limit.to_le_bytes(),
                    "pending request mismatch",
                )?;
            } else {
                require(
                    fragment.terminated && fragment.call_id == 0 && count as usize == index,
                    "unfinished continuation",
                )?;
                require(
                    journal[..64] == frame.outcome.public_values(),
                    "completed outcome mismatch",
                )?;
            }
            let mut segment_previous = &fragment.initial;
            for segment in &fragment.intermediate {
                require(
                    &segment.initial == segment_previous
                        && segment.initial.program == segment.final_state.program
                        && !segment.terminated
                        && segment.journal.len() == 128,
                    "invalid automatic segment boundary",
                )?;
                segment_previous = &segment.final_state;
            }
            require(
                segment_previous.program == fragment.final_state.program,
                "automatic segment program mismatch",
            )?;
            verify(fragment, vm)?;
            previous = &fragment.final_state;
        }
        Ok(())
    })?;
    // IDs are allocated by the root at the interruption, before entering a child.
    // Every resume consumes that exact ID; a repeated interruption gets the next ID.
    fn order(input: &ContinuationInput, frame: usize, next: &mut u32) -> Result<()> {
        for (index, call) in input.transition.manifest.frames[frame]
            .calls
            .iter()
            .enumerate()
        {
            require(
                input.frames[frame].fragments[index].call_id == *next,
                "out-of-order resume handle",
            )?;
            *next = next.checked_add(1).ok_or("handle overflow")?;
            if let Some(child) = call.child {
                order(input, child as usize, next)?;
            }
        }
        Ok(())
    }
    order(input, 0, &mut 1)?;
    Ok((
        ContinuationStatement {
            transaction: input.transaction,
            transition: statement,
            continuations: hash(b"rwasm/stf/continuations/v2\0", &input.frames),
        },
        state,
    ))
}
