//! Zero-allocation flat compiled simulation core (`SimCore<O, S>`, `FastEngine`) and bare-metal GNRPA solver.
pub(crate) mod bootstrap;
pub(crate) mod exec;
pub mod gnrpa;
pub(crate) mod master;
pub mod observer;
pub(crate) mod overflow;
pub mod select;
pub(crate) mod state;
mod template;
#[cfg(test)]
mod tests;

pub use exec::FastErr;
pub(crate) use gnrpa::gnrpa_solve_fast_deadline;
pub use gnrpa::{
    gnrpa_solve_board_fast, gnrpa_solve_board_fast_with_objective, gnrpa_solve_fast_engine,
    gnrpa_solve_fast_engine_with_objective, FastRank,
};
pub use observer::{
    AuditCardMeta, AuditCardSnap, AuditFrame, AuditObserver, AuditProbe, NativeCreatedEntry,
    NoopObserver, SimObserver,
};
pub use select::{
    pick_auto_deck_hold, AutoSelect, CapturedSelect, EndgameCaptureSelect, ExplicitQueueSelect,
    HistoryReplaySelect, HostedPicks, LiveSamplingSelect, LiveSelectFn, SelectCand, SelectDriver, SelectMeta,
    SelectOutcome, SilentHostedSelect, WireSelectMode,
};
pub use state::{FastEngine, SimCore};
pub use template::AuditionTemplate;
