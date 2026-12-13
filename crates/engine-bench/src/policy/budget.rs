//! One compute envelope for seed recovery, public decisions and open replanning.
use super::PimcConfig;
use serde_json::Value;
use std::time::{Duration, Instant};

#[derive(Clone, Default)]
pub(super) struct EpisodeBudget {
    start: Option<Instant>,
    pub(super) transport: Duration,
    pub(super) compute: Duration,
    first_solve_spent: bool,
}

impl EpisodeBudget {
    pub(super) fn new(start: Instant) -> Self {
        Self { start: Some(start), ..Self::default() }
    }

    pub(super) fn deadline(&mut self, obs: &Value, now: Instant, cfg: &PimcConfig, warm: bool) -> Instant {
        let start = *self.start.get_or_insert(now);
        let used = now.saturating_duration_since(start).saturating_sub(self.transport).max(self.compute);
        let room = Duration::from_secs(28).saturating_sub(used).as_millis() as u64;
        let cap = if cfg.step_cap_ms == 0 { 7800 } else { cfg.step_cap_ms.min(7800) };
        let mut burst = cfg.budget_ms.saturating_mul(16).clamp(1, cap);
        let turn = obs["exam"]["turn"].as_u64().unwrap_or(1).max(1);
        let limit = obs["exam"]["limit"].as_u64().unwrap_or(turn);
        let left = limit.saturating_sub(turn) + 1;
        if warm && turn >= 2 && left >= 4 {
            // Pace new-turn improvements while reserving up to 2.3s for the last three turns.
            let reserve = 2300.0_f64.min(room as f64 * 0.45);
            let weight = if turn <= 5 { 1.25 } else { 1.08 };
            let paced = ((room as f64 - reserve) * weight / (left - 3) as f64).ceil() as u64;
            burst = burst.min(paced.max(150));
        }
        now + Duration::from_millis(room.min(burst))
    }

    pub(super) fn open_slice(&mut self, cfg: &PimcConfig, available: u64, hosted: bool,
        turn: i32, remaining: i32, warm: bool, challenge_drink: bool) -> u64 {
        let scale = cfg.budget_ms.clamp(100, 1000);
        let requested = if !self.first_solve_spent {
            self.first_solve_spent = true;
            let cap = if hosted && cfg.step_cap_ms == 0 { 3500 } else { 7500 };
            (scale * 15).min(cap)
        } else if challenge_drink {
            (scale * 24 / 10).clamp(900, 1300)
        } else if !warm {
            (scale * 44 / 10).clamp(1000, 2200)
        } else if remaining <= 2 {
            (scale * 4).clamp(800, if remaining == 2 { 1800 } else { 2000 })
        } else if remaining == 3 {
            (scale * 48 / 10).clamp(800, 2400)
        } else {
            (scale * 64 / 10).clamp(800, if turn <= 5 { 3200 } else { 2400 })
        };
        // The enclosing deadline already includes the step cap, even when below the nominal minimum.
        requested.min(available)
    }
}
