//! Experimental native rWasm proving on OpenVM. See README.md for the supported subset.

mod layout;
mod limits;
mod lower;
mod program;
mod proof;
mod syscall;

pub use limits::ResourceLimits;
pub use lower::{ExecutionOutcome, LoweringStats};
pub use program::RwasmProgram;
pub use proof::{
    AirMetrics, CpuProver, ExecutionCounts, FluentProver, FluentReceipt, ProofMetrics, Receipt,
};
pub use syscall::{FluentContext, FluentOutcome, FLUENTBASE_REVISION};
