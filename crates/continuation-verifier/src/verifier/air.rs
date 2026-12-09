//! Direct native-STARK verifier: expose every suspension, without a per-fragment recursion tree.
use crate::{
    bus::{OutputCommitBus, OutputCommitMessage, OutputValBus, OutputValMessage},
    output::VALS_IN_DIGEST,
};
use openvm_circuit::arch::{
    CONNECTOR_AIR_ID, MERKLE_AIR_ID, POSEIDON2_WIDTH, PROGRAM_AIR_ID, PROGRAM_CACHED_TRACE_INDEX,
};
use openvm_circuit_primitives::{ColumnsAir, StructReflection, StructReflectionHelper};
use openvm_continuations::{
    circuit::{
        deferral::DeferralCircuitPvs,
        root::bus::{MemoryMerkleCommitBus, MemoryMerkleCommitMessage},
    },
    utils::{digests_to_poseidon2_input, pad_slice_to_poseidon2_input},
    VkCommitBytes,
};
use openvm_recursion_circuit::bus::{
    CachedCommitBus, CachedCommitBusMessage, FinalTranscriptStateBus, FinalTranscriptStateMessage,
    Poseidon2CompressBus, Poseidon2CompressMessage, PreHashBus, PreHashMessage, PublicValuesBus,
    PublicValuesBusMessage,
};
use openvm_recursion_circuit_derive::AlignedBorrow;
use openvm_stark_backend::{
    interaction::InteractionBuilder, BaseAirWithPublicValues, PartitionedBaseAir,
};
use openvm_stark_sdk::config::baby_bear_poseidon2::DIGEST_SIZE;
use openvm_verify_stark_host::pvs::VmPvs;
use p3_air::{Air, AirBuilder, AirBuilderWithPublicValues, BaseAir};
use p3_field::PrimeCharacteristicRing;
use p3_matrix::Matrix;
use std::{array::from_fn, borrow::Borrow};

#[repr(C)]
#[derive(AlignedBorrow, StructReflection)]
pub struct DeferredVerifyPvsCols<F> {
    pub child_vm_pvs: VmPvs<F>,
    pub program_commit_hash: [F; DIGEST_SIZE],
    pub initial_root_hash: [F; DIGEST_SIZE],
    pub initial_pc_hash: [F; DIGEST_SIZE],
    pub intermediate_exe_commit: [F; DIGEST_SIZE],
    pub app_exe_commit: [F; DIGEST_SIZE],
    pub app_vm_commit: [F; DIGEST_SIZE],
    pub final_transcript_state: [F; POSEIDON2_WIDTH],
}
#[derive(ColumnsAir)]
#[columns_via(DeferredVerifyPvsCols<u8>)]
pub struct DeferredVerifyPvsAir {
    pub public_values_bus: PublicValuesBus,
    pub cached_commit_bus: CachedCommitBus,
    pub pre_hash_bus: PreHashBus,
    pub poseidon2_compress_bus: Poseidon2CompressBus,
    pub memory_merkle_commit_bus: MemoryMerkleCommitBus,
    pub output_val_bus: OutputValBus,
    pub output_commit_bus: OutputCommitBus,
    pub final_state_bus: FinalTranscriptStateBus,
    /// Fixed at keygen from the approved native VK, never selected by the receipt.
    pub expected_native_vk_commit: VkCommitBytes,
    pub app_vm_commit: [u32; DIGEST_SIZE],
    pub def_idx: usize,
}
impl<F> BaseAir<F> for DeferredVerifyPvsAir {
    fn width(&self) -> usize {
        DeferredVerifyPvsCols::<u8>::width()
    }
}
impl<F> BaseAirWithPublicValues<F> for DeferredVerifyPvsAir {
    fn num_public_values(&self) -> usize {
        DeferralCircuitPvs::<u8>::width()
    }
}
impl<F> PartitionedBaseAir<F> for DeferredVerifyPvsAir {}
impl<AB: AirBuilder + InteractionBuilder + AirBuilderWithPublicValues> Air<AB>
    for DeferredVerifyPvsAir
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0).unwrap();
        let local: &DeferredVerifyPvsCols<AB::Var> = (*local).borrow();
        builder.assert_bool(local.child_vm_pvs.is_terminate);
        builder.assert_eq(
            local.child_vm_pvs.exit_code,
            (AB::Expr::ONE - local.child_vm_pvs.is_terminate)
                * AB::Expr::from_u32(openvm_circuit::system::connector::DEFAULT_SUSPEND_EXIT_CODE),
        );
        self.memory_merkle_commit_bus.send(
            builder,
            MemoryMerkleCommitMessage {
                merkle_root: local.child_vm_pvs.final_root,
            },
            AB::F::ONE,
        );
        // Native ProgramAir has a cached program trace, not VmPvs public values.
        self.cached_commit_bus.receive(
            builder,
            AB::F::ZERO,
            CachedCommitBusMessage {
                air_idx: AB::Expr::from_usize(PROGRAM_AIR_ID),
                cached_idx: AB::Expr::from_usize(PROGRAM_CACHED_TRACE_INDEX),
                global_cached_idx: AB::Expr::ZERO,
                cached_commit: local.child_vm_pvs.program_commit.map(Into::into),
            },
            AB::F::ONE,
        );
        // VmConnectorPvs field order followed by MemoryMerklePvs field order.
        for (air_idx, values) in [
            (CONNECTOR_AIR_ID, &local.child_vm_pvs.as_slice()[8..12]),
            (MERKLE_AIR_ID, &local.child_vm_pvs.as_slice()[12..28]),
        ] {
            for (pv_idx, value) in values.iter().enumerate() {
                self.public_values_bus.receive(
                    builder,
                    AB::F::ZERO,
                    PublicValuesBusMessage {
                        air_idx: AB::Expr::from_usize(air_idx),
                        pv_idx: AB::Expr::from_usize(pv_idx),
                        value: (*value).into(),
                    },
                    AB::F::ONE,
                );
            }
        }
        // The verifier subcircuit fixes the entire native VK. Bind its public pre-hash bus
        // and the output's VM identity to this same key, without recursive provenance fields.
        self.pre_hash_bus.receive(
            builder,
            AB::F::ZERO,
            PreHashMessage::<AB::F> {
                vk_pre_hash: self.expected_native_vk_commit.vk_pre_hash.into(),
            },
            AB::F::ONE,
        );
        for (value, expected) in local.app_vm_commit.iter().zip(self.app_vm_commit) {
            builder.assert_eq(*value, AB::F::from_u32(expected));
        }
        self.poseidon2_compress_bus.lookup_key(
            builder,
            Poseidon2CompressMessage {
                input: pad_slice_to_poseidon2_input(
                    &local.child_vm_pvs.program_commit.map(Into::into),
                    AB::Expr::ZERO,
                ),
                output: local.program_commit_hash.map(Into::into),
            },
            AB::F::ONE,
        );

        self.poseidon2_compress_bus.lookup_key(
            builder,
            Poseidon2CompressMessage {
                input: pad_slice_to_poseidon2_input(
                    &local.child_vm_pvs.initial_root.map(Into::into),
                    AB::Expr::ZERO,
                ),
                output: local.initial_root_hash.map(Into::into),
            },
            AB::F::ONE,
        );

        self.poseidon2_compress_bus.lookup_key(
            builder,
            Poseidon2CompressMessage {
                input: pad_slice_to_poseidon2_input(
                    &[local.child_vm_pvs.initial_pc.into()],
                    AB::Expr::ZERO,
                ),
                output: local.initial_pc_hash.map(Into::into),
            },
            AB::F::ONE,
        );

        self.poseidon2_compress_bus.lookup_key(
            builder,
            Poseidon2CompressMessage {
                input: digests_to_poseidon2_input(
                    local.program_commit_hash,
                    local.initial_root_hash,
                ),
                output: local.intermediate_exe_commit,
            },
            AB::F::ONE,
        );

        self.poseidon2_compress_bus.lookup_key(
            builder,
            Poseidon2CompressMessage {
                input: digests_to_poseidon2_input(
                    local.intermediate_exe_commit,
                    local.initial_pc_hash,
                ),
                output: local.app_exe_commit,
            },
            AB::F::ONE,
        );

        /*
         * Finally, we constrain the public values of this AIR - input_commit should be the
         * compression of the final verifier sub-circuit transcript state, and output_commit
         * binds app_exe_commit, app_vm_commit, all native VmPvs boundary fields,
         * and the final user public values. The latter is constrained by the
         * DeferralOutputCommitAir, to which we need to send the app commits. def_idx must be
         * constrained against a constant.
         */
        let &DeferralCircuitPvs::<_> {
            input_commit,
            output_commit,
            def_idx,
        } = builder.public_values().borrow();

        builder.assert_eq(def_idx, AB::Expr::from_usize(self.def_idx));

        self.final_state_bus.receive(
            builder,
            AB::Expr::ZERO,
            FinalTranscriptStateMessage {
                state: local.final_transcript_state,
            },
            AB::F::ONE,
        );

        self.poseidon2_compress_bus.lookup_key(
            builder,
            Poseidon2CompressMessage {
                input: local.final_transcript_state.map(Into::into),
                output: input_commit.map(Into::into),
            },
            AB::F::ONE,
        );

        let mut output_idx = 0;
        for exe_val in local.app_exe_commit.chunks_exact(VALS_IN_DIGEST) {
            self.output_val_bus.send(
                builder,
                OutputValMessage {
                    values: from_fn(|i| exe_val[i].into()),
                    idx: AB::Expr::from_u8(output_idx),
                },
                AB::F::ONE,
            );
            output_idx += 1;
        }

        for vk_val in local.app_vm_commit.chunks_exact(VALS_IN_DIGEST) {
            self.output_val_bus.send(
                builder,
                OutputValMessage {
                    values: from_fn(|i| vk_val[i].into()),
                    idx: AB::Expr::from_u8(output_idx),
                },
                AB::F::ONE,
            );
            output_idx += 1;
        }

        for pair in local.child_vm_pvs.as_slice().chunks_exact(VALS_IN_DIGEST) {
            self.output_val_bus.send(
                builder,
                OutputValMessage {
                    values: from_fn(|i| pair[i].into()),
                    idx: AB::Expr::from_u8(output_idx),
                },
                AB::F::ONE,
            );
            output_idx += 1;
        }

        self.output_commit_bus.receive(
            builder,
            OutputCommitMessage {
                commit: output_commit,
            },
            AB::F::ONE,
        );
    }
}
