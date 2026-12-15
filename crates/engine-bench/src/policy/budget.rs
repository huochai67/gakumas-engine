//! One compute envelope for seed recovery, public decisions and open replanning.
mod hosted;
use super::PimcConfig;
use hosted::HostedClock;
use std::time::{Duration, Instant};

#[derive(Clone, Default)]
pub(super) struct EpisodeBudget {
    start: Option<Instant>,
    hosted: HostedClock,
    pub(super) compute: Duration,
    first_solve_spent: bool,
}

impl EpisodeBudget {
    pub(super) fn new(start: Instant) -> Self {
        Self { start: Some(start), ..Self::default() }
    }

    fn left_ms(&self, now: Instant, cfg: &PimcConfig) -> u64 {
        let wall = now.saturating_duration_since(self.start.unwrap_or(now));
        // The hosted cap already includes a debit for any search that
        // ran inside a request. Only foreground time remains to be charged.
        let used = wall.saturating_sub(self.hosted.spent).max(self.compute);
        // Leave some slack for scheduling, wire projection and the last cached commands.
        let slack = (cfg.episode_ms / 30).min(125);
        Duration::from_millis(cfg.episode_ms - slack).saturating_sub(used).as_millis() as u64
    }

    pub(super) fn deadline(&mut self, now: Instant, cfg: &PimcConfig) -> Instant {
        self.start.get_or_insert(now);
        let cap = if cfg.step_cap_ms == 0 { 7800 } else { cfg.step_cap_ms.min(7800) };
        let burst = cfg.budget_ms.saturating_mul(16).clamp(1, cap);
        now + Duration::from_millis(self.left_ms(now, cfg).min(burst))
    }

    pub(super) fn blind_slice(cfg: &PimcConfig, fan: u64) -> u64 {
        // Higher search width matters most just before choosing an irreversible
        // opener. A long sequence of drinks must still leave room for a solve.
        (fan.min(1000) * cfg.episode_ms.min(28_000) / 28_000).max(40)
    }

    pub(super) fn open_slice(
        &mut self,
        cfg: &PimcConfig,
        available: u64,
        plan3: bool,
        remaining: i32,
        warm: bool,
        challenge_drink: bool,
    ) -> u64 {
        let left = self.left_ms(Instant::now(), cfg);
        let first = !std::mem::replace(&mut self.first_solve_spent, true);
        let requested = if remaining <= 1 {
            // Small branches terminate on proof and return unused time.
            left
        } else if first || !warm {
            // The first solve is the only one that can still change every
            // subsequent play. Stance combos also benefit from late repairs.
            let pct = if remaining <= 3 {
                75
            } else if plan3 {
                41
            } else {
                53
            };
            left.saturating_mul(pct) / 100
        } else if challenge_drink {
            left / 12
        } else {
            // A descending series of slices. Recompute after every real cost,
            // so a short or forced turn donates its unused time to the rest.
            let weight = if plan3 { 155 } else { 200 };
            left.saturating_mul(weight) / (100 * remaining as u64)
        };
        requested.max(35).min(available).min(left)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transport_is_excluded_but_cannot_erase_compute_or_the_step_cap() {
        let start = Instant::now();
        let cfg = PimcConfig { episode_ms: 5000, step_cap_ms: 1250, ..Default::default() };
        let mut b = EpisodeBudget::new(start);
        let now = start + Duration::from_millis(7100);
        assert_eq!(b.deadline(now, &cfg), now);
        b.hosted.spent = Duration::from_millis(5300);
        assert_eq!(b.left_ms(now, &cfg), 3075);
        assert_eq!(b.deadline(now, &cfg), now + Duration::from_millis(1250));
        b.compute = Duration::from_millis(4800);
        assert_eq!(b.left_ms(now, &cfg), 75);
        assert!(b.open_slice(&cfg, 20, false, 8, false, false) <= 20);
        assert!(b.open_slice(&cfg, 800, true, 1, true, false) <= 75);
    }
}
