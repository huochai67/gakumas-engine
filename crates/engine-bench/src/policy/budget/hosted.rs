//! Adapt the foreground allowance to measured HTTP latency within this
//! episode. The limit for search during requests uses the same clock.
use crate::policy::{ObsTracker, PimcConfig};
use serde_json::Value;
use std::time::{Duration, Instant};

impl PimcConfig {
    pub(crate) fn for_hosted(&self, step_seconds: f64) -> Self {
        let max_safe_ms = ((step_seconds * 1000.0) - 1800.0).max(200.0) as u64;
        let mut config = self.clone();
        config.step_cap_ms = max_safe_ms.min(7800);
        config.budget_ms = config.budget_ms.min(max_safe_ms);
        config
    }
}

struct Workload {
    cached_commands: usize,
    recovering: bool,
}

impl ObsTracker {
    pub(in crate::policy) fn for_hosted(start: Instant, target_ms: u64, opening: Duration) -> Self {
        let mut tracker = Self::for_episode(start);
        tracker.seed_tracker.online_hosted = true;
        tracker.budget.hosted = HostedClock::new(target_ms, opening);
        tracker
    }

    pub(in crate::policy) fn note_round_trip(&mut self, elapsed: Duration, overlap: Duration) {
        self.budget.hosted.observe(elapsed, overlap);
    }

    fn workload(&self) -> Workload {
        Workload {
            cached_commands: self.open_plan.commands.len(),
            recovering: self.seed_tracker.initialized && !self.seed_tracker.failed
                && self.open_plan.commands_at_search == 0,
        }
    }

    pub(in crate::policy) fn foreground_ms(&self, cap: u64, obs: &Value) -> u64 {
        let elapsed = self.budget.start.map_or(Duration::ZERO, |t| t.elapsed());
        self.budget.hosted.decision_ms(cap, obs, self.workload(), elapsed)
    }

    pub(in crate::policy) fn ponder_ms(&self, cap: u64) -> u64 {
        let elapsed = self.budget.start.map_or(Duration::ZERO, |t| t.elapsed());
        self.budget.hosted.ponder_ms(cap, elapsed)
    }
}

/// Predict remaining HTTP time from this episode alone. The target is soft:
/// a pending request can outlast it and a completed run still needs a reply
/// for every legal command. Never extend the user's compute allowance.
#[derive(Clone, Default)]
pub(super) struct HostedClock {
    target: Duration,
    pub(super) spent: Duration,
    overlap: Duration,
    step: Option<Duration>,
}

impl HostedClock {
    fn new(target_ms: u64, opening: Duration) -> Self {
        Self { target: Duration::from_millis(target_ms), spent: opening, overlap: Duration::ZERO, step: None }
    }

    fn observe(&mut self, elapsed: Duration, overlap: Duration) {
        debug_assert!(overlap <= elapsed);
        self.overlap += overlap;
        self.spent = self.spent.saturating_add(elapsed);
        if self.target.is_zero() {
            return;
        }
        self.step = Some(self.step.map_or(elapsed, |old| {
            // Charge an outlier in full for this request, but avoid predicting
            // that same network stall on every future play.
            let clipped = elapsed.min(old.saturating_mul(2));
            old.saturating_mul(3).saturating_add(clipped) / 4
        }));
    }

    // Time outside a request already includes any worker startup or
    // overhang. Charge the intersection only, rounded once per episode.
    fn foreground_cap(&self, cap: u64) -> u64 {
        cap.saturating_sub(self.overlap.as_nanos().div_ceil(1_000_000) as u64)
    }

    fn ponder_ms(&self, cap: u64, wall: Duration) -> u64 {
        if self.target.is_zero() || wall >= self.target {
            return 0;
        }
        let active_ms = wall.saturating_sub(self.spent).as_millis() as u64;
        let headroom = self.foreground_cap(cap).saturating_sub(active_ms).saturating_sub(125);
        let estimated = self.step.unwrap_or_default().as_millis() as u64;
        (estimated.saturating_mul(4) / 5).min(65).min(headroom)
    }

    /// A long sequence of public decisions may already have consumed the
    /// ordinary opening floor. Keep a little room for certification and a
    /// first solve, bounded across the entire opening. The wall clock only
    /// tightens the configured compute budget, never extends it.
    fn decision_ms(&self, cap: u64, obs: &Value, work: Workload, elapsed: Duration) -> u64 {
        let cap = self.foreground_cap(cap).max(1);
        let nominal = self.compute_ms(cap, obs, work.cached_commands);
        if nominal >= cap || !work.recovering {
            return nominal;
        }
        // Once the policy retires the replay model it clears the tracker.
        // Never advance this ceiling as commands or requests accumulate.
        let ceiling = (self.target / 4).min(Duration::from_millis(1100));
        let used = elapsed.saturating_sub(self.spent);
        let protect = (used.saturating_add(Duration::from_millis(320))).min(ceiling);
        nominal.max(cap.min(protect.as_millis() as u64))
    }

    fn compute_ms(&self, cap: u64, obs: &Value, cached_commands: usize) -> u64 {
        if self.target.is_zero() {
            return cap;
        }
        let estimate = if cached_commands > 0 {
            // Hosted normally resolves Selects within a command. If an actual
            // prompt arrives the next estimate includes its observed cost.
            cached_commands.min(300) as u32
        } else {
            let exam = &obs["exam"];
            let turn = exam["turn"].as_u64().unwrap_or(1);
            let limit = exam["limit"].as_u64().unwrap_or(10);
            let turns = limit.saturating_sub(turn).min(99) as u32 + 1;
            3 * turns + 2
        };
        let expected = self.step.unwrap_or(Duration::from_millis(60));
        // Leave time to solve once even when a long command count or high
        // latency suggests the target will be difficult to reach.
        let fraction = if cached_commands == 0 { 60 } else { 78 };
        // Reserving the mean alone leaves little room for correlated RTT
        // changes. Return the extra slack as each actual response arrives.
        let count = f64::from(estimate);
        let padding = (0.8 * count.sqrt()).min(0.2 * count);
        let reserve = expected.mul_f64(count + padding).min(self.target / 100 * fraction);
        // Final replies include persistence work. Reserve a little extra
        // for that long tail, distinct from the CPU scheduling allowance.
        let final_reply = (self.target / 30).min(Duration::from_millis(180));
        let compute =
            self.target.saturating_sub(self.spent.saturating_add(reserve).saturating_add(final_reply));
        // A slow open followed by a few stalls can eat even the unreserved
        // 40%. Without a route that would force the cheap screen policy for
        // the rest of the episode. Protect a small cumulative allowance for
        // inference and one solve. EpisodeBudget still subtracts prior work.
        let floor = if cached_commands == 0 { (self.target.as_millis() / 7).min(750) as u64 } else { 0 };
        cap.min((compute.as_millis() as u64).max(floor).max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::HostedSession;
    use crate::problem::BenchMasterIndex;

    #[test]
    fn each_request_charges_only_the_preceding_search_even_without_a_quote() {
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        use serde_json::json;
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        let idx = BenchMasterIndex::build(std::sync::Arc::new(
            Master::from_pack(data!({"version":2,"tables":tables,"rules":{}})).unwrap()));
        let mut session = HostedSession::new(Instant::now(), 5000, Duration::ZERO,
            &PimcConfig { mode: "seedlock-fast".into(), ..Default::default() });
        let obs = json!({"legal":[["select",[0]]]});
        let ms = Duration::from_millis;
        session.complete_step(ms(25), ms(10), Some(12.25), None);
        let step = session.decide(&idx, &obs, &Value::Null, 1).unwrap();
        assert_eq!(step.decision.meta["previousPonderMs"], 12.25);
        assert_eq!(step.client_ms, ((step.decision.elapsed_ms + 12.25) * 100.0).round() / 100.0);
        assert_eq!(session.tracker.budget.hosted.foreground_cap(5000), 4990);
        session.complete_step(ms(25), Duration::ZERO, None, None);
        let step = session.decide(&idx, &obs, &Value::Null, 2).unwrap();
        assert!(step.decision.meta.get("previousPonderMs").is_none());
        assert_eq!(step.client_ms, (step.decision.elapsed_ms * 100.0).round() / 100.0);
    }

    #[test]
    fn compute_only_gives_the_same_decision_window_after_any_http_delay() {
        let ms = Duration::from_millis;
        let start = Instant::now();
        let config = crate::PimcConfig { episode_ms: 5000, budget_ms: 500, ..Default::default() };
        let mut local = ObsTracker::for_episode(start);
        let mut online = ObsTracker::for_hosted(start, 0, ms(720));
        let mut spent = 0;
        let mut network = 720;
        for rtt in [50, 1500, 84, 5900, 20, 35] {
            spent += 650;
            network += rtt;
            online.note_round_trip(ms(rtt), Duration::ZERO);
            assert_eq!(online.foreground_ms(config.episode_ms, &Value::Null), 5000);
            assert_eq!(online.ponder_ms(config.episode_ms), 0);
            let a = start + ms(spent);
            let b = a + ms(network);
            assert_eq!(local.budget.deadline(a, &config) - a, online.budget.deadline(b, &config) - b);
        }
    }

    #[test]
    fn overlap_is_charged_exactly_once_even_across_fractional_steps() {
        let ms = Duration::from_millis;
        let mut pace = HostedClock::new(5000, ms(200));
        pace.observe(ms(50), ms(45));
        pace.observe(ms(50), Duration::from_micros(20_100));
        pace.observe(ms(50), Duration::from_micros(19_900));
        assert_eq!(pace.foreground_cap(3000), 2915);
        assert_eq!(pace.ponder_ms(2000, ms(2200)), 0);
        assert_eq!(pace.ponder_ms(3000, ms(2200)), 40);
        assert_eq!(pace.ponder_ms(8000, ms(5100)), 0);
        assert_eq!(HostedClock::new(0, ms(100)).ponder_ms(2000, ms(500)), 0);
        let obs = serde_json::json!({"exam":{"turn":10, "limit":10}});
        assert_eq!(pace.decision_ms(3000, &obs, ObsTracker::default().workload(), ms(2200)), 2915);
        assert_eq!(pace.decision_ms(50, &obs, ObsTracker::default().workload(), ms(2200)), 1);
    }

    #[test]
    fn wall_target_debits_actual_http_once_and_never_extends_compute() {
        let obs = serde_json::json!({"exam":{"turn":2, "limit":10}});
        let ms = Duration::from_millis;
        let mut pacing = HostedClock::new(5000, ms(200));
        assert_eq!(pacing.compute_ms(5000, &obs, 0), 2634);
        pacing.observe(ms(50), Duration::ZERO);
        assert_eq!(pacing.compute_ms(5000, &obs, 32), 2757);
        assert_eq!(pacing.compute_ms(2000, &obs, 32), 2000);
        assert_eq!(pacing.compute_ms(5000, &obs, 100), 5000 - 250 - 3900 - 167);
        pacing.observe(ms(600), Duration::ZERO);
        assert_eq!(pacing.step, Some(Duration::from_micros(62_500)));
        assert_eq!(pacing.compute_ms(5000, &obs, 20), 2509);
        pacing.observe(ms(6000), Duration::ZERO);
        assert_eq!(pacing.compute_ms(5000, &obs, 1), 1);
        assert_eq!(HostedClock::new(0, ms(6000)).compute_ms(5000, &obs, 0), 5000);
    }

    #[test]
    fn slow_open_does_not_starve_the_first_plan_or_renew_its_budget() {
        let ms = Duration::from_millis;
        let obs = serde_json::json!({"exam":{"turn":3, "limit":12}});
        let mut pacing = HostedClock::new(5000, ms(1166));
        pacing.observe(ms(99), Duration::ZERO);
        pacing.observe(ms(418), Duration::ZERO);
        assert_eq!(pacing.compute_ms(5000, &obs, 0), 714);
        for delay in [105, 406, 408, 515] {
            pacing.observe(ms(delay), Duration::ZERO);
            assert_eq!(pacing.compute_ms(5000, &obs, 0), 714);
        }
        assert_eq!(pacing.compute_ms(300, &obs, 0), 300);
        assert_eq!(pacing.compute_ms(5000, &obs, 30), 1);
        assert_eq!(HostedClock::new(20_000, ms(21_000)).compute_ms(5000, &obs, 0), 750);
    }

    #[test]
    fn long_opening_can_finish_without_replenishing_the_whole_episode() {
        // Nine moves on turn one of a twelve-turn exam spent the ordinary
        // 600 ms floor before the next screen could certify a plan.
        let ms = Duration::from_millis;
        let obs = serde_json::json!({"exam":{"turn":1, "limit":12}});
        let mut pace = HostedClock::new(4200, ms(292));
        let mut tracker = ObsTracker::default();
        for rtt in [75, 74, 188, 52, 54, 57, 56, 56, 57] {
            pace.observe(ms(rtt), Duration::ZERO);
        }
        let elapsed = pace.spent + ms(599);
        assert_eq!(pace.compute_ms(3000, &obs, 0), 600);
        assert_eq!(pace.decision_ms(3000, &obs, tracker.workload(), elapsed), 600);
        tracker.seed_tracker.initialized = true;
        assert_eq!(pace.decision_ms(3000, &obs, tracker.workload(), elapsed), 919);
        assert_eq!(pace.decision_ms(650, &obs, tracker.workload(), elapsed), 650);
        assert_eq!(pace.decision_ms(3000, &obs, tracker.workload(), pace.spent + ms(220)), 600);
        for stall in [200, 2000, 3000] {
            pace.observe(ms(stall), Duration::ZERO);
            assert_eq!(pace.decision_ms(3000, &obs, tracker.workload(), pace.spent + ms(599)), 919);
            assert_eq!(pace.decision_ms(3000, &obs, tracker.workload(), pace.spent + ms(1300)), 1050);
        }
        tracker.seed_tracker.failed = true;
        assert_eq!(pace.decision_ms(3000, &obs, tracker.workload(), pace.spent + ms(700)), 600);
        tracker.seed_tracker.failed = false;
        tracker.open_plan.commands_at_search = 12;
        assert_eq!(pace.decision_ms(3000, &obs, tracker.workload(), pace.spent + ms(700)), 600);
        tracker.open_plan.commands_at_search = 0;
        assert_eq!(HostedClock::new(0, ms(0)).decision_ms(3000, &obs, tracker.workload(), elapsed), 3000);
        assert_eq!(HostedClock::new(9000, ms(8700)).decision_ms(3000, &obs, tracker.workload(), ms(9900)), 1100);
    }
}
