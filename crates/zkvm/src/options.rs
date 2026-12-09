use serde::{Deserialize, Serialize};

/// Verifier-selected compilation and lowering policy. Included in the code identity.
/// Fuel remains enabled by default. Optimization switches support reproducible ablations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CompilerOptions {
    pub fuel_metering: bool,
    pub stack_cache: bool,
    pub register_ir: bool,
    pub preinitialize: bool,
    pub optimize_memory: bool,
}
impl Default for CompilerOptions {
    fn default() -> Self {
        Self {
            fuel_metering: true,
            stack_cache: true,
            register_ir: false,
            preinitialize: true,
            optimize_memory: true,
        }
    }
}
impl CompilerOptions {
    pub(crate) fn identity(self) -> [u8; 5] {
        [
            self.fuel_metering as u8,
            self.stack_cache as u8,
            self.register_ir as u8,
            self.preinitialize as u8,
            self.optimize_memory as u8,
        ]
    }
}
