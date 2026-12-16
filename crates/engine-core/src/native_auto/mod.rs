//! Native exam auto-play is game behavior, not an optimization solver.
//! Every branch runs the same SimCore and AutoSelect as the committed command.
mod evaluation;
mod features;
mod projection;
mod search;
mod tables;
#[cfg(test)]
mod tests;

use crate::sim::{AuditFrame, AutoSelect, SimCore, SimObserver};
use crate::{Master, R};
use tables::{Profile, Tables};

/// Only the extra counters read by the native evaluator. No wire frames,
/// identifiers from a recorded game, or select answers are captured here.
#[derive(Clone, Default)]
pub struct AutoCounters {
    draws: i32,
    grows: Vec<(u16, u16)>,
}

impl SimObserver for AutoCounters {
    const ENABLED: bool = true;
    type PlayGuard = ();
    type EffectPre = ();

    fn probes_enabled(&self) -> bool {
        false
    }
    fn on_effect_pre<F: FnOnce() -> AuditFrame>(&mut self, _: i32, _: F) {}
    fn on_effect_draw(&mut self, count: usize) {
        self.draws += count as i32;
    }
    fn on_grow_applied(&mut self, card: u16, gid: u16, _: bool) {
        self.grows.push((card, gid));
    }
}

pub type AutoBoard = SimCore<AutoCounters, AutoSelect>;

pub struct NativeAuto(Tables);

impl NativeAuto {
    pub fn load(master: &Master) -> R<Self> {
        Tables::load(master).map(Self)
    }

    /// The initial turn is included in the horizon. The command limit counts
    /// bonus plays and passes, not just consecutive changes of turn. A session
    /// may be reused across deals with this master, profile and horizon.
    pub fn session<'a>(
        &'a self,
        board: &AutoBoard,
        effect: &str,
        turns: i32,
        commands: i32,
    ) -> R<Session<'a>> {
        if !(1..=8).contains(&turns) || !(1..=12).contains(&commands) {
            return Err(format!(
                "invalid auto-play horizon: {turns} turns, {commands} commands"
            ));
        }
        let profile = self.0.profile(effect)?;
        Ok(Session {
            tables: &self.0,
            profile,
            turns,
            scratch: vec![board.clone(); commands as usize],
            evaluation: EvalScratch {
                projection: board.clone(),
                growth: Vec::new(),
            },
        })
    }
}

pub struct Session<'a> {
    tables: &'a Tables,
    profile: &'a Profile,
    turns: i32,
    scratch: Vec<AutoBoard>,
    evaluation: EvalScratch,
}

struct EvalScratch {
    projection: AutoBoard,
    growth: Vec<i64>,
}

#[derive(Default, Debug)]
pub struct Segment {
    actions: [i32; 12],
    len: usize,
    pub evaluation: i32,
    pub searched_nodes: u32,
}

impl Segment {
    pub fn actions(&self) -> &[i32] {
        &self.actions[..self.len]
    }
}
