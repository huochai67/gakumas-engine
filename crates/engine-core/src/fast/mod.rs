//! Zero-allocation flat compiled simulation core (`SimCore<O, S>`, `FastEngine`) and bare-metal GNRPA solver.
pub(crate) mod bootstrap;
pub(crate) mod exec;
pub mod gnrpa;
pub(crate) mod master;
pub mod observer;
pub(crate) mod overflow;
pub mod select;
pub(crate) mod state;
#[cfg(test)]
mod tests;

pub use exec::FastErr;
pub use gnrpa::{gnrpa_solve_board_fast, gnrpa_solve_fast_engine};
pub use observer::{
    AuditCardMeta, AuditCardSnap, AuditFrame, AuditObserver, AuditProbe, NativeCreatedEntry,
    NoopObserver, SimObserver,
};
pub use select::{
    AutoSelect, CapturedSelect, EndgameCaptureSelect, ExplicitQueueSelect, HistoryReplaySelect,
    LiveSamplingSelect, SelectCand, SelectDriver, SelectOutcome,
};
pub use state::{FastEngine, SimCore};
