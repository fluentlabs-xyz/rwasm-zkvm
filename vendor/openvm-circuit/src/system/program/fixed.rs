//! Experimental fixed-code fetch circuits. Code is bound by preprocessed VK data.
use std::sync::{Arc, Mutex};

use eyre::{ensure, Result};
use openvm_circuit_primitives::{ColumnsAir, StructReflection, StructReflectionHelper};
use openvm_circuit_primitives_derive::AlignedBorrow;
use openvm_cpu_backend::CpuBackend;
use openvm_instructions::{
    instruction::Instruction,
    program::{Program, MAX_ALLOWED_PC},
};
use openvm_stark_backend::{
    air_builders::PartitionedAirBuilder,
    interaction::InteractionBuilder,
    p3_air::{Air, BaseAir, PairBuilder},
    p3_field::{Field, PrimeCharacteristicRing, PrimeField32},
    p3_matrix::{dense::RowMajorMatrix, Matrix},
    prover::AirProvingContext,
    BaseAirWithPublicValues, PartitionedBaseAir,
};
use openvm_stark_backend::{StarkProtocolConfig, Val};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::ProgramBus;

#[derive(Debug, Serialize, Deserialize)]
struct FixedProgramData {
    region_log2: usize,
    pc_base: u32,
    slots: usize,
    // Packed defined instructions: pc, opcode, a..g. Holes retain their original PCs.
    instructions: Vec<[u32; 9]>,
    #[serde(skip)]
    usage: Mutex<Vec<FixedProgramSegmentUsage>>,
}

/// Prover diagnostics only; not public values or a verifier input.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct FixedProgramSegmentUsage {
    pub present_regions: usize,
    pub preprocessed_rows: usize,
}

/// A verifier-selected instruction image. Cloning shares immutable code.
/// Changing any instruction or the region policy changes the preprocessed VK.
#[derive(Debug, Clone)]
pub struct FixedProgram(Arc<FixedProgramData>);

impl Serialize for FixedProgram {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for FixedProgram {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let data = FixedProgramData::deserialize(deserializer)?;
        validate(&data).map_err(serde::de::Error::custom)?;
        Ok(Self(Arc::new(data)))
    }
}
fn validate(data: &FixedProgramData) -> Result<()> {
    ensure!(
        (2..=20).contains(&data.region_log2),
        "fixed-code region log2 must be 2..20"
    );
    ensure!(
        !data.instructions.is_empty() && data.slots <= 1 << 24,
        "invalid fixed-code size"
    );
    ensure!(
        data.instructions.len() <= data.slots,
        "more instructions than slots"
    );
    ensure!(
        data.instructions.len().div_ceil(1 << data.region_log2) <= 1024,
        "too many fixed-code regions"
    );
    let end = u64::from(data.pc_base) + 4 * data.slots as u64;
    ensure!(
        data.pc_base.is_multiple_of(4),
        "unaligned fixed-code PC base"
    );
    ensure!(
        end <= u64::from(MAX_ALLOWED_PC) + 1,
        "fixed-code PC overflow"
    );
    let mut previous = None;
    for row in &data.instructions {
        let pc = row[0];
        ensure!(
            pc >= data.pc_base && u64::from(pc) < end && (pc - data.pc_base) % 4 == 0,
            "invalid fixed-code PC"
        );
        ensure!(
            previous.is_none_or(|p| p < pc),
            "fixed-code PCs must be unique and increasing"
        );
        previous = Some(pc);
    }
    Ok(())
}
fn rows<F: PrimeField32>(program: &Program<F>) -> impl Iterator<Item = [u32; 9]> + '_ {
    program
        .instructions_and_debug_infos
        .iter()
        .enumerate()
        .filter_map(|(i, entry)| {
            entry.as_ref().map(|(inst, _)| {
                [
                    program.pc_base + 4 * i as u32,
                    inst.opcode.as_usize() as u32,
                    inst.a.as_canonical_u32(),
                    inst.b.as_canonical_u32(),
                    inst.c.as_canonical_u32(),
                    inst.d.as_canonical_u32(),
                    inst.e.as_canonical_u32(),
                    inst.f.as_canonical_u32(),
                    inst.g.as_canonical_u32(),
                ]
            })
        })
}
impl FixedProgram {
    pub fn new<F: PrimeField32>(program: &Program<F>, region_log2: usize) -> Result<Self> {
        ensure!(
            program.len() <= 1 << 24,
            "fixed-code program exceeds 2^24 slots"
        );
        ensure!(
            u64::from(program.pc_base) + 4 * program.len() as u64 <= u64::from(MAX_ALLOWED_PC) + 1,
            "fixed-code PC overflow"
        );
        let data = FixedProgramData {
            region_log2,
            pc_base: program.pc_base,
            slots: program.len(),
            instructions: rows(program).collect(),
            usage: Mutex::default(),
        };
        validate(&data)?;
        Ok(Self(Arc::new(data)))
    }
    pub fn matches<F: Field>(&self, program: &Program<F>) -> bool {
        program.pc_base == self.0.pc_base && program.len() == self.0.slots && {
            let mut expected = self.0.instructions.iter();
            let all = program
                .instructions_and_debug_infos
                .iter()
                .enumerate()
                .filter_map(|(i, e)| {
                    e.as_ref()
                        .map(|(inst, _)| (program.pc_base + 4 * i as u32, inst))
                })
                .all(|(pc, inst)| {
                    expected.next().is_some_and(|row| {
                        pc == row[0]
                            && inst.opcode.as_usize() == row[1] as usize
                            && [inst.a, inst.b, inst.c, inst.d, inst.e, inst.f, inst.g]
                                .into_iter()
                                .zip(&row[2..])
                                .all(|(actual, &value)| actual == F::from_u32(value))
                    })
                });
            all && expected.next().is_none()
        }
    }
    pub fn proved_region_usage(&self) -> Vec<FixedProgramSegmentUsage> {
        self.0.usage.lock().expect("fixed-code usage lock").clone()
    }
    pub fn num_regions(&self) -> usize {
        self.0.instructions.len().div_ceil(1 << self.0.region_log2)
    }
    pub fn region_size(&self) -> usize {
        1 << self.0.region_log2
    }
    pub fn defined_instructions(&self) -> usize {
        self.0.instructions.len()
    }
    pub fn region_height(&self, region: usize) -> usize {
        self.region(region).len().next_power_of_two().max(2)
    }
    fn region(&self, region: usize) -> &[[u32; 9]] {
        let start = region * self.region_size();
        &self.0.instructions[start..(start + self.region_size()).min(self.0.instructions.len())]
    }
    pub(crate) fn airs(&self, bus: ProgramBus) -> impl Iterator<Item = FixedProgramAir> + '_ {
        (0..self.num_regions()).map(move |region| FixedProgramAir {
            bus,
            image: self.clone(),
            region,
        })
    }
    pub(crate) fn contexts<SC: StarkProtocolConfig>(
        &self,
        frequencies: &[u32],
    ) -> Vec<AirProvingContext<CpuBackend<SC>>>
    where
        Val<SC>: PrimeField32,
    {
        assert_eq!(
            frequencies.len(),
            self.0.instructions.len(),
            "fixed-code frequency image mismatch"
        );
        let mut usage = FixedProgramSegmentUsage::default();
        let contexts = frequencies
            .chunks(self.region_size())
            .enumerate()
            .map(|(region, freqs)| {
                // Optional AIRs with no lookups are omitted, including their preprocessed openings.
                let values = if freqs.iter().any(|&v| v != 0) {
                    usage.present_regions += 1;
                    usage.preprocessed_rows += self.region_height(region);
                    let mut values = Val::<SC>::zero_vec(self.region_height(region));
                    for (value, &count) in values.iter_mut().zip(freqs) {
                        *value = Val::<SC>::from_u32(count);
                    }
                    values
                } else {
                    Vec::new()
                };
                AirProvingContext {
                    cached_mains: vec![],
                    common_main: RowMajorMatrix::new(values, 1),
                    public_values: vec![],
                }
            })
            .collect();
        self.0
            .usage
            .lock()
            .expect("fixed-code usage lock")
            .push(usage);
        contexts
    }
    /// Small identity marker retained for OpenVM's existing segment/aggregation ABI.
    /// It supplies no instruction lookups; the expected VK binds all executable code.
    pub(crate) fn marker<F: Field>() -> Program<F> {
        let instruction =
            Instruction::from_usize(openvm_instructions::VmOpcode::from_usize(0), [0; 0]);
        Program::from_instructions(&[instruction.clone(), instruction])
    }
}

#[derive(AlignedBorrow, StructReflection)]
#[repr(C)]
pub struct FixedProgramFreqCols<T> {
    pub frequency: T,
}

#[derive(Clone, Debug, ColumnsAir)]
#[columns_via(FixedProgramFreqCols<u8>)]
pub struct FixedProgramAir {
    bus: ProgramBus,
    image: FixedProgram,
    region: usize,
}
impl<F: Field> BaseAir<F> for FixedProgramAir {
    fn width(&self) -> usize {
        1
    }
    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.image.region_height(self.region) * 10);
        for (row, instruction) in values.chunks_mut(10).zip(self.image.region(self.region)) {
            row[0] = F::ONE;
            for (dst, &src) in row[1..].iter_mut().zip(instruction) {
                *dst = F::from_u32(src);
            }
        }
        Some(RowMajorMatrix::new(values, 10))
    }
}
impl<F: Field> BaseAirWithPublicValues<F> for FixedProgramAir {}
impl<F: Field> PartitionedBaseAir<F> for FixedProgramAir {}
impl<AB: PartitionedAirBuilder + PairBuilder + InteractionBuilder> Air<AB> for FixedProgramAir {
    fn eval(&self, builder: &mut AB) {
        let prep = builder.preprocessed();
        let row = prep.row_slice(0).expect("fixed-code preprocessed row");
        let main = builder.common_main();
        let frequency = main.row_slice(0).expect("fixed-code frequency row")[0];
        // Padding can never serve an instruction fetch, even under a malicious witness.
        builder.assert_zero(frequency * (AB::Expr::ONE - row[0].clone()));
        self.bus
            .inner
            .add_key_with_lookups(builder, row[1..].iter().cloned(), frequency);
    }
}
