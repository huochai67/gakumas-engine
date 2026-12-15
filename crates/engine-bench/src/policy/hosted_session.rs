//! A request starts after a policy decision. Only the next actual screen
//! can confirm the speculative continuation computed during that request.
use super::{decide_action, open_plan::PonderQuote, HostedSession, HostedStep, ObsTracker,
    PimcConfig, SeedEvent, PUBLIC_TAPE_START};
use crate::problem::BenchMasterIndex;
use engine_core::R;
use serde_json::Value;
use std::time::{Duration, Instant};

impl HostedSession {
    pub(crate) fn new(start: Instant, target_ms: u64, opening: Duration, cfg: &PimcConfig) -> Self {
        Self {
            tracker: ObsTracker::for_hosted(start, target_ms, opening),
            current: cfg.clone(),
            episode_ms: cfg.episode_ms,
            world_rng: PUBLIC_TAPE_START,
            previous_ponder_ms: 0.0,
        }
    }

    pub(crate) fn decide(&mut self, idx: &BenchMasterIndex, obs: &Value, loadout: &Value,
        step: usize) -> R<HostedStep> {
        let tracker = &mut self.tracker;
        tracker.observe(obs);
        self.current.episode_ms = tracker.foreground_ms(self.episode_ms, obs);
        // A pending Select has no unique predicted successor yet.
        let seed = &tracker.seed_tracker;
        let predicted_score = if seed.waiting_for_select() { None }
            else { seed.locked_engine.as_ref().map(|board| board.score_of()) };
        let mut decision = decide_action(idx, obs, loadout, tracker, &mut self.world_rng, &self.current)?;
        let event = SeedEvent {
            decision: tracker.last_decision,
            lock_turn: tracker.seed_tracker.lock_turn,
            scan_ms: tracker.seed_tracker.scan_ms,
            predicted_score,
        };
        if self.previous_ponder_ms > 0.0 {
            decision.meta["previousPonderMs"] = self.previous_ponder_ms.into();
        }
        let client_ms = ((decision.elapsed_ms + self.previous_ponder_ms) * 100.0).round() / 100.0;
        tracker.record_action(obs, &decision.action);
        let ms = tracker.ponder_ms(self.episode_ms);
        let seed = self.world_rng.wrapping_add(((step + 1) as u32).wrapping_mul(0x9e37_79b9));
        let ponder = tracker.ponder_job(&self.current, ms, seed);
        Ok(HostedStep { decision, client_ms, event, ponder })
    }

    pub(crate) fn complete_step(&mut self, elapsed: Duration, overlap: Duration, search_ms: Option<f64>,
        quote: Option<PonderQuote>) -> u64 {
        self.previous_ponder_ms = search_ms.unwrap_or_default();
        self.tracker.note_round_trip(elapsed, overlap);
        let Some(quote) = quote else { return 0; };
        let rollouts = quote.route.rollouts;
        self.tracker.open_plan.offer(quote);
        rollouts
    }
}
