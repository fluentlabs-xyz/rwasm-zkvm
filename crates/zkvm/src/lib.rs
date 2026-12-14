#![doc = include_str!("../README.md")]

mod continuation;
mod exec;
mod frame;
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
    FrameCall, ModuleCatalog, StatelessFrameReceipt, StatelessLimits, StatelessProver,
    StatelessReceipt, StatelessRequest,
};

pub use frame::{
    ConditionalFrame, FrameProver, NativeBridgeLayout, NativeFrame, NativeFrameEvent,
    UnifiedFrameProgram,
};

pub use continuation::{
    ContinuationBoundary, ContinuationEvent, ContinuationProgram, ContinuationProver,
    InterruptionReceipt, SuspendedFrame, CONTINUATION_PUBLIC_VALUES,
};
