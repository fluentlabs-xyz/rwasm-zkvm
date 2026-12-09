//! Control-flow register IR for canonical stack slots.
//!
//! Connected regions stop at calls and operations that require the physical stack. A region
//! has a fixed stack-pointer anchor, statically resolved stack heights, mutable virtual slot
//! registers, and liveness at every edge. Slot registers implement the merges at CFG joins;
//! interference coloring reuses physical registers for disjoint lifetimes. Uncolored slots
//! remain in private stack memory. External edges materialize the canonical stack.
use super::*;
use std::collections::{BTreeSet, VecDeque};

const COLORS: usize = 10;
const CANDIDATES: usize = 64;
const MAX_HEIGHT: i32 = 4096;

#[derive(Default)]
pub(super) struct Plan {
    pub nodes: Vec<Option<Node>>,
    pub regions: Vec<Region>,
}
pub(super) struct Node {
    pub region: usize,
    pub height: i32,
    pub after: i32,
    pub entry: bool,
    pub live_in: BTreeSet<i32>,
    pub low: i32,
    pub high: i32,
    reads: BTreeSet<i32>,
    writes: BTreeSet<i32>,
    successors: Vec<usize>,
    checked_low: i32,
    checked_high: i32,
}
pub(super) struct Region {
    pub slots: BTreeMap<i32, u32>,
    pub written: BTreeSet<i32>,
}
pub(super) struct Edge {
    pub at: usize,
    pub target: usize,
    pub region: usize,
    pub height: i32,
}

fn shape(op: Opcode) -> Option<(u32, u32)> {
    Some(match op {
        Opcode::I32Const(_) | Opcode::RefFunc(_) | Opcode::GlobalGet(_) | Opcode::MemorySize => {
            (0, 1)
        }
        Opcode::LocalGet(_) => (0, 1),
        Opcode::LocalSet(_) | Opcode::GlobalSet(_) | Opcode::Drop => (1, 0),
        Opcode::LocalTee(_)
        | Opcode::ConsumeFuel(_)
        | Opcode::StackCheck(_)
        | Opcode::SignatureCheck(_)
        | Opcode::Br(_) => (0, 0),
        Opcode::BrIfEqz(_) | Opcode::BrIfNez(_) => (1, 0),
        Opcode::BulkDrop(n) => (n, 0),
        Opcode::BulkConst(n) if n <= 8 => (0, n),
        Opcode::I32Store(_) | Opcode::I32Store8(_) | Opcode::I32Store16(_) => (2, 0),
        Opcode::Select => (3, 1),
        Opcode::I32Eqz
        | Opcode::I32Clz
        | Opcode::I32Ctz
        | Opcode::I32Popcnt
        | Opcode::I32Extend8S
        | Opcode::I32Extend16S
        | Opcode::I32Load(_)
        | Opcode::I32Load8S(_)
        | Opcode::I32Load8U(_)
        | Opcode::I32Load16S(_)
        | Opcode::I32Load16U(_) => (1, 1),
        op if integer::supported(op) => (2, 1),
        _ => return None,
    })
}
fn target(pc: usize, offset: rwasm::BranchOffset, len: usize) -> Option<usize> {
    let n = pc as i64 + i64::from(offset.to_i32());
    (n >= 0 && n < len as i64).then_some(n as usize)
}
fn successors(code: &[Opcode], pc: usize) -> Vec<usize> {
    match code[pc] {
        Opcode::Br(offset) => target(pc, offset, code.len()).into_iter().collect(),
        Opcode::BrIfEqz(offset) | Opcode::BrIfNez(offset) => target(pc, offset, code.len())
            .into_iter()
            .chain((pc + 1 < code.len()).then_some(pc + 1))
            .collect(),
        _ => (pc + 1 < code.len())
            .then_some(pc + 1)
            .into_iter()
            .collect(),
    }
}

impl Plan {
    pub fn build(program: &RwasmProgram) -> Self {
        let code = &program.module.code_section;
        let mut plan = Self {
            nodes: (0..code.len()).map(|_| None).collect(),
            regions: vec![],
        };
        if !program.options.register_ir {
            return plan;
        }
        let effects: Vec<_> = code.iter().copied().map(shape).collect();
        let mut predecessors = vec![vec![]; code.len()];
        let mut entries = vec![false; code.len()];
        for (pc, &op) in code.iter().enumerate() {
            if effects[pc].is_some() {
                for next in successors(code, pc) {
                    if effects[next].is_some() {
                        predecessors[next].push(pc);
                    }
                }
            } else if pc + 1 < code.len() {
                entries[pc + 1] = true;
            }
            let mut mark = |n: usize| {
                if let Some(e) = entries.get_mut(n) {
                    *e = true;
                }
            };
            match op {
                Opcode::CallInternal(n) | Opcode::ReturnCallInternal(n) | Opcode::RefFunc(n) => {
                    mark(n as usize)
                }
                Opcode::BrTable(n) => {
                    for i in 0..n {
                        mark(pc + 2 * i as usize + 1);
                    }
                }
                Opcode::CallIndirect(_) | Opcode::ReturnCallIndirect(_) | Opcode::TableInit(_) => {
                    mark(pc + 2)
                }
                _ => (),
            }
        }
        if !entries.is_empty() {
            entries[0] = true;
        }
        if let Some(e) = entries.get_mut(program.module.source_pc as usize) {
            *e = true;
        }
        for &pc in &program.module.elem_section {
            if let Some(e) = entries.get_mut(pc as usize) {
                *e = true;
            }
        }

        let mut seen = vec![false; code.len()];
        for root in 0..code.len() {
            if seen[root] || effects[root].is_none() {
                continue;
            }
            let mut heights = BTreeMap::from([(root, 0i32)]);
            let mut queue = VecDeque::from([root]);
            let mut valid = true;
            while let Some(pc) = queue.pop_front() {
                seen[pc] = true;
                let h = heights[&pc];
                let (pop, push) = effects[pc].unwrap();
                let delta = i64::from(push) - i64::from(pop);
                let neighbors = successors(code, pc)
                    .into_iter()
                    .filter(|&n| effects[n].is_some())
                    .map(|n| (n, i64::from(h) + delta))
                    .chain(predecessors[pc].iter().map(|&n| {
                        let (p, q) = effects[n].unwrap();
                        (n, i64::from(h) + i64::from(p) - i64::from(q))
                    }));
                for (next, height) in neighbors {
                    if let Some(&old) = heights.get(&next) {
                        valid &= i64::from(old) == height;
                    } else {
                        valid &= height.abs() <= i64::from(MAX_HEIGHT);
                        // Clamp invalid components so discovery stays bounded even on a bad cycle.
                        heights.insert(
                            next,
                            height.clamp(-i64::from(MAX_HEIGHT), i64::from(MAX_HEIGHT)) as i32,
                        );
                        queue.push_back(next);
                    }
                }
            }
            if !valid {
                continue;
            }
            // The existing alias cache already handles straight-line traces without copies.
            // Use CFG allocation where values can cross an internal control-flow edge.
            if !heights.keys().any(|&pc| {
                matches!(
                    code[pc],
                    Opcode::Br(_) | Opcode::BrIfEqz(_) | Opcode::BrIfNez(_)
                ) && successors(code, pc).iter().any(|n| heights.contains_key(n))
            }) {
                continue;
            }
            let region = plan.regions.len();
            let mut weights = BTreeMap::<i32, usize>::new();
            for (&pc, &height) in &heights {
                let (pop, push) = effects[pc].unwrap();
                let after = height - pop as i32 + push as i32;
                let mut reads: BTreeSet<_> = (height - pop as i32..height).collect();
                // Dropping a slot changes its lifetime, but never reads its value.
                if matches!(code[pc], Opcode::Drop | Opcode::BulkDrop(_)) {
                    reads.clear();
                }
                let mut writes: BTreeSet<_> = (height - pop as i32..after).collect();
                match code[pc] {
                    Opcode::LocalGet(n) => {
                        reads.insert(height - n as i32);
                    }
                    Opcode::LocalSet(n) => {
                        writes.insert(after - n as i32);
                    }
                    Opcode::LocalTee(n) => {
                        reads.insert(height - 1);
                        writes.insert(height - n as i32);
                    }
                    _ => (),
                }
                if reads
                    .iter()
                    .chain(&writes)
                    .any(|n| n.unsigned_abs() > MAX_HEIGHT as u32)
                {
                    valid = false;
                    break;
                }
                for &slot in reads.iter().chain(&writes) {
                    *weights.entry(slot).or_default() += 1;
                }
                let checked_low = if matches!(code[pc], Opcode::Drop | Opcode::BulkDrop(_)) {
                    height
                } else {
                    height - pop as i32
                };
                let checked_high = if let Opcode::StackCheck(n) = code[pc] {
                    height.saturating_add(i32::try_from(n).unwrap_or(i32::MAX))
                } else {
                    height.max(after)
                };
                plan.nodes[pc] = Some(Node {
                    region,
                    height,
                    after,
                    entry: entries[pc],
                    live_in: BTreeSet::new(),
                    low: -MAX_HEIGHT,
                    high: MAX_HEIGHT,
                    reads,
                    writes,
                    successors: successors(code, pc),
                    checked_low,
                    checked_high,
                });
            }
            if !valid {
                for &pc in heights.keys() {
                    plan.nodes[pc] = None;
                }
                continue;
            }
            let mut ranked: Vec<_> = weights.into_iter().collect();
            ranked.sort_by_key(|&(slot, count)| (std::cmp::Reverse(count), slot));
            ranked.truncate(CANDIDATES);
            let candidates: BTreeSet<_> = ranked.iter().map(|&(slot, _)| slot).collect();
            let mut live_out = BTreeMap::<usize, BTreeSet<i32>>::new();
            // Backward liveness, including every potentially live canonical slot at opaque exits.
            loop {
                let mut changed = false;
                for (&pc, _) in heights.iter().rev() {
                    let node = plan.nodes[pc].as_ref().unwrap();
                    let mut out = BTreeSet::new();
                    for &next in &node.successors {
                        if heights.contains_key(&next) {
                            out.extend(&plan.nodes[next].as_ref().unwrap().live_in);
                        } else {
                            out.extend(candidates.iter().copied().filter(|&s| s < node.after));
                        }
                    }
                    if node.successors.is_empty() {
                        out.extend(candidates.iter().copied().filter(|&s| s < node.after));
                    }
                    let input: BTreeSet<_> = out
                        .difference(&node.writes)
                        .copied()
                        .chain(node.reads.intersection(&candidates).copied())
                        .collect();
                    changed |= input != node.live_in;
                    live_out.insert(pc, out);
                    plan.nodes[pc].as_mut().unwrap().live_in = input;
                }
                if !changed {
                    break;
                }
            }
            // A write must not overwrite any other value that remains live after this opcode.
            let mut interference = BTreeMap::<i32, BTreeSet<i32>>::new();
            for &pc in heights.keys() {
                let node = plan.nodes[pc].as_ref().unwrap();
                let sets = [
                    node.live_in.clone(),
                    live_out[&pc]
                        .union(&node.writes)
                        .copied()
                        .filter(|s| candidates.contains(s))
                        .collect(),
                ];
                for set in sets {
                    for &a in &set {
                        for &b in &set {
                            if a != b {
                                interference.entry(a).or_default().insert(b);
                            }
                        }
                    }
                }
            }
            let mut slots = BTreeMap::new();
            for &(slot, _) in &ranked {
                let taken: BTreeSet<_> = interference
                    .get(&slot)
                    .into_iter()
                    .flatten()
                    .filter_map(|other| slots.get(other).copied())
                    .collect();
                if let Some(color) = (0..COLORS)
                    .map(|c| 32 + c as u32 * 4)
                    .find(|c| !taken.contains(c))
                {
                    slots.insert(slot, color);
                }
            }
            let written = heights
                .keys()
                .flat_map(|pc| plan.nodes[*pc].as_ref().unwrap().writes.iter().copied())
                .collect();
            plan.regions.push(Region { slots, written });

            // Forward must-analysis of stack bounds already checked on every incoming path.
            let mut bounds_out = BTreeMap::<usize, (i32, i32)>::new();
            for &pc in heights.keys() {
                bounds_out.insert(pc, (-MAX_HEIGHT, MAX_HEIGHT));
            }
            loop {
                let mut changed = false;
                for &pc in heights.keys() {
                    let node = plan.nodes[pc].as_mut().unwrap();
                    let mut low = -MAX_HEIGHT;
                    let mut high = MAX_HEIGHT;
                    if node.entry {
                        low = node.height;
                        high = node.height;
                    }
                    for pred in &predecessors[pc] {
                        if let Some(&(lo, hi)) = bounds_out.get(pred) {
                            low = low.max(lo);
                            high = high.min(hi);
                        }
                    }
                    let out = (low.min(node.checked_low), high.max(node.checked_high));
                    node.low = low;
                    node.high = high;
                    changed |= bounds_out[&pc] != out;
                    bounds_out.insert(pc, out);
                }
                if !changed {
                    break;
                }
            }
        }
        plan
    }
}

impl General {
    pub(super) fn ir_destination(&self) -> Option<u32> {
        let pc = self.ir_active?;
        let region = self.ir_plan.nodes[pc].as_ref()?.region;
        self.ir_plan.regions[region]
            .slots
            .get(&self.sp_delta)
            .copied()
    }
    pub(super) fn constant_push(&mut self, value: u32) -> Result<()> {
        if let Some(reg) = self.ir_destination() {
            self.cached_reserve()?;
            self.l.constant(reg, value)?;
            self.sp_delta += 1;
        } else {
            let reg = self.tmp(Some(value))?;
            self.push(reg)?;
        }
        Ok(())
    }
    pub(super) fn ir_read(&mut self, slot: i32) -> Result<u32> {
        let pc = self.ir_active.expect("IR read outside region");
        let region = self.ir_plan.nodes[pc].as_ref().unwrap().region;
        if let Some(&reg) = self.ir_plan.regions[region].slots.get(&slot) {
            self.l.scratch.push(reg);
            return Ok(reg);
        }
        let value = self.tmp(None)?;
        self.l.memory_signed(Mem::LOADW, value, SP, slot * 4);
        Ok(value)
    }
    pub(super) fn ir_write(&mut self, slot: i32, value: u32) {
        let pc = self.ir_active.expect("IR write outside region");
        let region = self.ir_plan.nodes[pc].as_ref().unwrap().region;
        if let Some(&reg) = self.ir_plan.regions[region].slots.get(&slot) {
            let constant = self.l.constant_value(value);
            if reg != value {
                self.op(Alu::ADD, reg, value, 0);
            }
            if let Some(value) = constant {
                self.l.constants.insert(reg, value);
            }
        } else {
            self.l.memory_signed(Mem::STOREW, value, SP, slot * 4);
        }
    }
    pub(super) fn ir_enter(&mut self, pc: usize) -> Result<()> {
        let node = self.ir_plan.nodes[pc].as_ref().unwrap();
        let height = node.height;
        let loads: Vec<_> = node
            .live_in
            .iter()
            .filter_map(|s| {
                self.ir_plan.regions[node.region]
                    .slots
                    .get(s)
                    .map(|&r| (*s, r))
            })
            .collect();
        if height != 0 {
            self.imm(Alu::SUB, SP, SP, (height * 4) as u32)?;
        }
        for (slot, reg) in loads {
            self.l.memory_signed(Mem::LOADW, reg, SP, slot * 4);
        }
        Ok(())
    }
    pub(super) fn ir_exit(&mut self, region: usize, height: i32) -> Result<()> {
        let stores: Vec<_> = self.ir_plan.regions[region]
            .slots
            .iter()
            .filter(|(slot, _)| {
                **slot < height && self.ir_plan.regions[region].written.contains(slot)
            })
            .map(|(&s, &r)| (s, r))
            .collect();
        for (slot, reg) in stores {
            self.l.memory_signed(Mem::STOREW, reg, SP, slot * 4);
        }
        if height != 0 {
            self.imm(Alu::ADD, SP, SP, (height * 4) as u32)?;
        }
        Ok(())
    }
    pub(super) fn ir_branch(&mut self, at: usize, target: usize) {
        let pc = self.ir_active.unwrap();
        let region = self.ir_plan.nodes[pc].as_ref().unwrap().region;
        if self
            .ir_plan
            .nodes
            .get(target)
            .and_then(Option::as_ref)
            .is_some_and(|n| n.region == region)
        {
            self.ir_fixups.push((at, target));
        } else {
            self.ir_edges.push(Edge {
                at,
                target,
                region,
                height: self.sp_delta,
            });
        }
    }
}
