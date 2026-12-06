//! Zero-allocation flat compiled simulation core (`FastEngine`) and bare-metal GNRPA solver.
pub(crate) mod exec;
pub mod gnrpa;
pub(crate) mod master;
pub(crate) mod overflow;
pub(crate) mod state;
#[cfg(test)]
mod tests;

pub use exec::FastErr;
pub use gnrpa::{gnrpa_solve_board_fast, gnrpa_solve_fast_engine};
pub use state::FastEngine;
