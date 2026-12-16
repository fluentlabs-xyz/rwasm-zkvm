//! Verifier-selected resource policy. Limits are part of the authenticated statement.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

pub const MAX_WASM_BYTES: u32 = 128 * 1024 * 1024;
pub const DEFAULT_WASM_BYTES: u32 = 16 * 1024 * 1024;
/// Largest selectable canonical code size, and the default.
pub const MAX_CODE_LEN: u32 = 1 << 22;
pub const DEFAULT_CODE_LEN: u32 = 65536;
pub const MAX_MEMORY_PAGES: u32 = 4096;
pub const DEFAULT_MEMORY_PAGES: u32 = 1024;
/// Largest selectable execution budget. The proved step counter is a signed 32-bit word that is
/// charged for every canonical instruction (in exact batches where possible) and checked
/// at every canonical control transfer and before publishing an outcome.
pub const MAX_EXECUTION_STEPS: u32 = i32::MAX as u32;
/// Default execution budget in canonical instructions. This is a service bound on prover work,
/// not a canonical limit: canonical execution is bounded by fuel, and one unit of fuel can cover
/// thousands of instructions (the i64 division snippets loop without charging).
pub const DEFAULT_EXECUTION_STEPS: u32 = 1 << 26;
/// Largest selectable native program, and the default. The committed program is one trace, so
/// its length fixes the minimum trace height of the proof system: the default fits OpenVM's
/// App parameters at height 2^20, and a larger budget selects a taller parameter profile (up to
/// the 2^24 those parameters support), with a different verifying key.
pub const MAX_NATIVE_INSTRUCTIONS: u32 = 1 << 24;
pub const DEFAULT_NATIVE_INSTRUCTIONS: u32 = 1 << 20;
pub const MEMORY_PAGE_BYTES: usize = 65536;

/// Supported capacity envelope. Callers can select smaller caps, and the verifier
/// must compile with the same policy. These are admission limits, not performance guarantees.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ResourceLimits {
    pub max_wasm_bytes: u32,
    pub max_compiled_instructions: u32,
    pub max_memory_pages: u32,
    pub max_execution_steps: u32,
    pub max_native_instructions: u32,
}
impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_wasm_bytes: DEFAULT_WASM_BYTES,
            max_compiled_instructions: DEFAULT_CODE_LEN,
            max_memory_pages: DEFAULT_MEMORY_PAGES,
            max_execution_steps: DEFAULT_EXECUTION_STEPS,
            max_native_instructions: DEFAULT_NATIVE_INSTRUCTIONS,
        }
    }
}
impl ResourceLimits {
    pub fn validate(&self) -> Result<()> {
        for (name, value, maximum) in [
            ("max_wasm_bytes", self.max_wasm_bytes, MAX_WASM_BYTES),
            (
                "max_compiled_instructions",
                self.max_compiled_instructions,
                MAX_CODE_LEN,
            ),
            (
                "max_execution_steps",
                self.max_execution_steps,
                MAX_EXECUTION_STEPS,
            ),
            (
                "max_native_instructions",
                self.max_native_instructions,
                MAX_NATIVE_INSTRUCTIONS,
            ),
        ] {
            ensure!(
                value > 0 && value <= maximum,
                "{name} must be between 1 and {maximum}"
            );
        }
        ensure!(
            self.max_memory_pages <= MAX_MEMORY_PAGES,
            "max_memory_pages must not exceed {MAX_MEMORY_PAGES}"
        );
        Ok(())
    }
    /// Base-two logarithm of the trace height the proof parameters must support for this
    /// policy: at least the default 2^20, and enough for the largest admitted native program.
    pub(crate) fn log_trace_height(self) -> usize {
        let needed = self
            .max_native_instructions
            .next_power_of_two()
            .trailing_zeros();
        needed.max(DEFAULT_NATIVE_INSTRUCTIONS.trailing_zeros()) as usize
    }
    pub(crate) fn memory_bytes(self) -> usize {
        self.max_memory_pages as usize * MEMORY_PAGE_BYTES
    }
    pub(crate) fn statement_bytes(self) -> [u8; 20] {
        let mut bytes = [0; 20];
        for (i, word) in [
            self.max_wasm_bytes,
            self.max_compiled_instructions,
            self.max_memory_pages,
            self.max_execution_steps,
            self.max_native_instructions,
        ]
        .into_iter()
        .enumerate()
        {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selectable_capacity_preserves_defaults_and_rejects_one_past_each_ceiling() {
        let defaults = ResourceLimits::default();
        assert_eq!(defaults.max_wasm_bytes, 16 * 1024 * 1024);
        assert_eq!(defaults.max_compiled_instructions, 65_536);
        assert_eq!(defaults.max_memory_pages, 1024);
        assert_eq!(defaults.max_native_instructions, 1 << 20);
        defaults.validate().unwrap();
        let maximum = ResourceLimits {
            max_wasm_bytes: MAX_WASM_BYTES,
            max_compiled_instructions: MAX_CODE_LEN,
            max_memory_pages: MAX_MEMORY_PAGES,
            max_execution_steps: MAX_EXECUTION_STEPS,
            max_native_instructions: MAX_NATIVE_INSTRUCTIONS,
        };
        maximum.validate().unwrap();
        assert_eq!(maximum.memory_bytes(), 256 * 1024 * 1024);
        assert_eq!(maximum.log_trace_height(), 24);
        for invalid in [
            ResourceLimits {
                max_wasm_bytes: MAX_WASM_BYTES + 1,
                ..maximum
            },
            ResourceLimits {
                max_compiled_instructions: MAX_CODE_LEN + 1,
                ..maximum
            },
            ResourceLimits {
                max_memory_pages: MAX_MEMORY_PAGES + 1,
                ..maximum
            },
            ResourceLimits {
                max_native_instructions: MAX_NATIVE_INSTRUCTIONS + 1,
                ..maximum
            },
        ] {
            assert!(invalid.validate().is_err());
            assert_ne!(invalid.statement_bytes(), maximum.statement_bytes());
        }
        assert_ne!(maximum.statement_bytes(), defaults.statement_bytes());
    }
}
