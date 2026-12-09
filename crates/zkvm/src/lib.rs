#![doc = include_str!("../README.md")]

mod exec;
mod layout;
mod limits;
mod lower;
mod options;
mod program;
mod proof;
mod syscall;

pub use limits::ResourceLimits;
pub use lower::{ExecutionOutcome, LoweringStats};
pub use options::CompilerOptions;
pub use program::RwasmProgram;
pub use proof::{
    AirMetrics, CpuProver, ExecutionCounts, FluentProver, FluentReceipt, ProofMetrics, Receipt,
};
pub use syscall::{FluentContext, FluentOutcome, FLUENTBASE_REVISION};

pub use exec::{
    ModuleCatalog, StatelessFrameReceipt, StatelessLimits, StatelessProver, StatelessReceipt,
    StatelessRequest,
};
