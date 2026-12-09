use std::sync::Arc;

use openvm_circuit::system::memory::dimensions::MemoryDimensions;
use openvm_continuations::{
    circuit::{
        root::{bus::MemoryMerkleCommitBus, memory::UserPvsInMemoryAir},
        subair::{MerkleRootBus, MerkleTreeInternalBus},
        Circuit,
    },
    CommitBytes, VkCommitBytes,
};
use openvm_recursion_circuit::{prelude::F, system::AggregationSubCircuit};
use openvm_stark_backend::{AirRef, StarkProtocolConfig, SystemParams};
use openvm_stark_sdk::config::internal_params_with_100_bits_security;

use crate::{
    bus::{OutputCommitBus, OutputValBus},
    commit::UserPvsCommitValuesAir,
    output::DeferralOutputCommitAir,
    verifier::DeferredVerifyPvsAir,
};

// AIR definitions
pub mod bus;
pub mod commit;
pub mod output;
pub mod verifier;

// Integration with deferral extension + SDK
pub mod extension;
pub mod prover;

mod trace;
pub use trace::*;

pub fn default_verify_stark_circuit_params() -> SystemParams {
    // Internal params are tuned well for the verify-stark circuit's size and proof cost
    internal_params_with_100_bits_security()
}

#[derive(derive_new::new, Clone)]
pub struct DeferredVerifyCircuit<S: AggregationSubCircuit> {
    pub verifier_circuit: Arc<S>,
    native_vk_commit: VkCommitBytes,
    def_hook_commit: Option<CommitBytes>,
    pub(crate) memory_dimensions: MemoryDimensions,
    pub(crate) num_user_pvs: usize,
    pub(crate) def_idx: usize,
}

impl<SC: StarkProtocolConfig<F = F>, S: AggregationSubCircuit> Circuit<SC>
    for DeferredVerifyCircuit<S>
{
    fn airs(&self) -> Vec<AirRef<SC>> {
        assert!(
            self.def_hook_commit.is_none(),
            "native application profiles cannot defer"
        );
        let bus_inventory = self.verifier_circuit.bus_inventory();
        let next_bus_idx = self.verifier_circuit.next_bus_idx();

        let merkle_root_bus = MerkleRootBus::new(next_bus_idx);
        let merkle_tree_internal_bus = MerkleTreeInternalBus::new(next_bus_idx + 1);
        let memory_merkle_commit_bus = MemoryMerkleCommitBus::new(next_bus_idx + 2);
        let output_val_bus = OutputValBus::new(next_bus_idx + 3);
        let output_commit_bus = OutputCommitBus::new(next_bus_idx + 4);

        let verifier_pvs_air = DeferredVerifyPvsAir {
            public_values_bus: bus_inventory.public_values_bus,
            cached_commit_bus: bus_inventory.cached_commit_bus,
            pre_hash_bus: bus_inventory.pre_hash_bus,
            poseidon2_compress_bus: bus_inventory.poseidon2_compress_bus,
            memory_merkle_commit_bus,
            output_val_bus,
            output_commit_bus,
            final_state_bus: bus_inventory.final_state_bus,
            expected_native_vk_commit: self.native_vk_commit,
            app_vm_commit: native_vm_commit(self.native_vk_commit)
                .map(|f| p3_field::PrimeField32::as_canonical_u32(&f)),
            def_idx: self.def_idx,
        };
        let user_pvs_commit_air = UserPvsCommitValuesAir::new(
            bus_inventory.poseidon2_compress_bus,
            merkle_root_bus,
            merkle_tree_internal_bus,
            output_val_bus,
            self.num_user_pvs,
        );
        let user_pvs_memory_air = UserPvsInMemoryAir::new(
            bus_inventory.poseidon2_compress_bus,
            merkle_root_bus,
            memory_merkle_commit_bus,
            self.memory_dimensions,
            self.num_user_pvs,
        );
        let output_commit_air = DeferralOutputCommitAir {
            poseidon2_bus: bus_inventory.poseidon2_permute_bus,
            range_bus: bus_inventory.range_checker_bus,
            output_val_bus,
            output_commit_bus,
            def_idx: self.def_idx,
        };

        [Arc::new(verifier_pvs_air) as AirRef<SC>]
            .into_iter()
            .chain([Arc::new(user_pvs_commit_air) as AirRef<SC>])
            .chain([Arc::new(user_pvs_memory_air) as AirRef<SC>])
            .chain(self.verifier_circuit.airs())
            .chain([Arc::new(output_commit_air) as AirRef<SC>])
            .collect()
    }
}

/// Identity of the fixed native VK used by both the AIR and the external verifier.
pub fn native_vm_commit(vk: VkCommitBytes) -> [F; 8] {
    let cached: [F; 8] = vk.cached_commit.into();
    let pre: [F; 8] = vk.vk_pre_hash.into();
    openvm_recursion_circuit::utils::poseidon2_hash_slice([cached, pre].as_flattened()).0
}
