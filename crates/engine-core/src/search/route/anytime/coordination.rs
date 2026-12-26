//! One shared incumbent and separate votes from independent lanes.
//! A vote can suspend further search. Only exhaustive search can prove a score.
use super::*;
use std::sync::{
    atomic::{AtomicI32, Ordering},
    Mutex,
};

/// Exchange only verified command transcripts on one immutable root. The
/// atomic is a hint to avoid a lock on almost every generation. A reader
/// rebuilds its own physical checkpoints using the same strict Select driver.
pub(super) struct Exchange {
    score: AtomicI32,
    line: Mutex<Option<(LineRank, Vec<RecordedCommand>)>>,
}

impl Exchange {
    pub(super) fn new() -> Self {
        Self { score: AtomicI32::new(i32::MIN), line: Mutex::new(None) }
    }

    pub(super) fn publish(&self, g: &Guide) {
        if g.rank.eff_score() <= self.score.load(Ordering::Relaxed) {
            return;
        }
        let mut line = self.line.lock().unwrap();
        if line.as_ref().is_none_or(|(rank, _)| g.rank > *rank) {
            *line = Some((g.rank, g.commands.clone()));
            self.score.store(g.rank.eff_score(), Ordering::Relaxed);
        }
    }

    pub(super) fn refresh(&self, bank: &mut Bank, root: &LiveSim, legal: &[i32]) {
        let current = bank.0.first().map_or(i32::MIN, |(_, g)| g.rank.eff_score());
        if self.score.load(Ordering::Relaxed) <= current {
            return;
        }
        let Some((rank, commands)) = self.line.lock().unwrap().clone() else {
            return;
        };
        if let Some(g) = Guide::replay(root, legal, commands).filter(|g| g.rank == rank) {
            bank.admit(g);
        }
    }
}

const MAX_LANES: usize = 32;

#[derive(Clone, Copy)]
pub(super) enum Role {
    Inherit,
    Restart,
    Refine,
    Forward,
    Import,
}

#[derive(Clone, Copy)]
pub(super) struct LaneSpec {
    pub(super) index: usize,
    pub(super) role: Role,
}

impl LaneSpec {
    fn new(index: usize) -> Self {
        let role = match index % 4 {
            0 if index == 0 => Role::Inherit,
            0 => Role::Restart,
            1 => Role::Refine,
            2 => Role::Forward,
            _ => Role::Import,
        };
        Self { index, role }
    }

    pub(super) fn team(threads: usize) -> impl ExactSizeIterator<Item = Self> + Clone {
        (0..threads.clamp(1, MAX_LANES)).map(Self::new)
    }

    pub(super) fn imports(self) -> bool {
        matches!(self.role, Role::Refine | Role::Import)
    }

    // Reserve the inheritor even on a cold root. Only independent restarts
    // and forward searches can corroborate a score.
    fn vote_slot(self) -> Option<usize> {
        match self.role {
            Role::Restart | Role::Forward => Some(self.index / 2),
            Role::Inherit | Role::Refine | Role::Import => None,
        }
    }

    fn independent(threads: usize) -> usize {
        Self::team(threads).filter_map(Self::vote_slot).count()
    }
}

/// A heuristic stop for the rolling player, not a proof of optimality.
pub(in crate::search) struct Agreement {
    // None collects the final independent lane scores only. In that mode
    // every worker uses its full slice before voting on subsequent requests.
    earliest: Option<Instant>,
    scores: [AtomicI32; MAX_LANES / 2],
    stop: AtomicI32,
    required: usize,
}

impl Agreement {
    pub(in crate::search) fn new(opts: SolveOptions) -> Option<Self> {
        let independent = LaneSpec::independent(opts.threads);
        if !opts.objective.is_max_score() || independent < 4 || opts.budget_ms < 140 || opts.level == 0 {
            return None;
        }
        let delay = (opts.budget_ms / 3).clamp(110, 220);
        let earliest = Instant::now() + Duration::from_millis(delay);
        Some(Self::with_threshold(Some(earliest), independent.div_ceil(3).max(4)))
    }

    pub(in crate::search) fn background(opts: SolveOptions) -> Option<Self> {
        let independent = LaneSpec::independent(opts.threads);
        if !opts.objective.is_max_score() || independent < 6 || opts.level == 0 {
            return None;
        }
        Some(Self::with_threshold(None, independent.div_ceil(2).max(6)))
    }

    fn with_threshold(earliest: Option<Instant>, required: usize) -> Self {
        Self {
            earliest,
            scores: std::array::from_fn(|_| AtomicI32::new(i32::MIN)),
            stop: AtomicI32::new(i32::MIN),
            required,
        }
    }

    pub(super) fn can_stop_early(&self) -> bool {
        self.earliest.is_some()
    }

    pub(super) fn record(&self, lane: LaneSpec, score: i32) -> bool {
        let Some(slot) = lane.vote_slot() else { return false };
        if score <= 0 {
            return false;
        }
        let own = &self.scores[slot];
        if own.load(Ordering::Relaxed) != score {
            own.store(score, Ordering::Relaxed);
        }
        true
    }

    fn enough(&self, score: i32) -> bool {
        self.scores.iter().filter(|s| s.load(Ordering::Relaxed) == score).count() >= self.required
    }

    pub(super) fn ready(&self, lane: LaneSpec, score: i32, exchange: &Exchange, now: Instant) -> bool {
        if self.stop.load(Ordering::Relaxed) != i32::MIN {
            return true;
        }
        if !self.record(lane, score)
            || self.earliest.is_none_or(|t| now < t)
            || score != exchange.score.load(Ordering::Relaxed)
            || !self.enough(score)
        {
            return false;
        }
        self.stop.store(score, Ordering::Relaxed);
        true
    }

    pub(in crate::search) fn settled(&self, score: i32) -> bool {
        // Another worker may have beaten the consensus while shutting down.
        score > 0
            && match self.earliest {
                Some(_) => self.stop.load(Ordering::Relaxed) == score,
                None => self.enough(score),
            }
    }
}

#[cfg(test)]
#[test]
fn agreement_only_counts_independent_scores_and_never_certifies_optimality() {
    let start = Instant::now();
    let opts = SolveOptions { budget_ms: 2000, threads: 24, ..Default::default() };
    let ex = Exchange::new();
    let stop = Agreement::new(opts).unwrap();
    let now = stop.earliest.unwrap() + Duration::from_millis(1);
    ex.score.store(100, Ordering::Relaxed);
    for i in 0..24 {
        if i == 0 || i % 2 == 1 {
            assert!(!stop.ready(LaneSpec::new(i), 100, &ex, now));
        }
    }
    // Repeated generations from one thread are a single source.
    for _ in 0..20 {
        assert!(!stop.ready(LaneSpec::new(2), 100, &ex, now));
    }
    for i in (4..24).step_by(2) {
        assert!(!stop.ready(LaneSpec::new(i), 100, &ex, start));
    }
    assert!(!stop.settled(100));
    // An imported line beat every independent worker. Do not count the
    // earlier agreement until independent restarts also match the new price.
    ex.score.store(110, Ordering::Relaxed);
    assert!(!stop.ready(LaneSpec::new(2), 100, &ex, now));
    for i in 1..stop.required {
        assert!(!stop.ready(LaneSpec::new(i * 2), 110, &ex, now));
    }
    assert!(stop.ready(LaneSpec::new(stop.required * 2), 110, &ex, now));
    assert!(stop.ready(LaneSpec::new(1), 90, &ex, now));
    assert!(stop.settled(110));
    assert!(!stop.settled(120));
    assert!(Agreement::new(SolveOptions { threads: 4, ..opts }).is_none());
    assert!(Agreement::new(SolveOptions { objective: SearchObjective::target_score(70), ..opts }).is_none());
}

#[cfg(test)]
#[test]
fn a_beam_can_finish_a_quorum_but_repeated_layers_only_count_once() {
    let agreement = Agreement::new(SolveOptions {
        threads: 24, budget_ms: 1200, ..Default::default()
    }).unwrap();
    let ex = Exchange::new();
    ex.score.store(80, Ordering::Relaxed);
    let now = agreement.earliest.unwrap();
    for i in [4, 8, 12] {
        assert!(!agreement.ready(LaneSpec::new(i), 80, &ex, now));
    }
    // A better verified layer supersedes the old price. Even after other
    // lanes finish, the new price needs four independent discoveries.
    ex.score.store(90, Ordering::Relaxed);
    for i in [2, 2, 2, 2, 4, 8] {
        assert!(!agreement.ready(LaneSpec::new(i), 90, &ex, now));
    }
    assert!(!agreement.settled(80));
    assert!(agreement.ready(LaneSpec::new(12), 90, &ex, now));
    assert!(agreement.settled(90));
    assert!(!agreement.settled(91));
}

#[cfg(test)]
#[test]
fn background_vote_counts_only_final_independent_results() {
    let opts = SolveOptions { budget_ms: 45, threads: 24, ..Default::default() };
    let votes = Agreement::background(opts).unwrap();
    assert!(votes.earliest.is_none());
    assert!(Agreement::new(opts).is_none());
    assert!(Agreement::background(SolveOptions { threads: 12, ..opts }).is_none());
    assert!(Agreement::background(SolveOptions { objective: SearchObjective::target_score(60), ..opts })
        .is_none());
    assert_eq!(Agreement::background(SolveOptions { threads: 32, ..opts }).unwrap().required, 8);
    for lane in LaneSpec::team(12) {
        votes.record(lane, 100);
    }
    assert!(!votes.settled(100));
    votes.record(LaneSpec::new(2), 100);
    votes.record(LaneSpec::new(12), 0);
    assert!(!votes.settled(100));
    votes.record(LaneSpec::new(12), 100);
    assert!(votes.settled(100));
    assert!(!votes.settled(101));
    assert!(!votes.settled(0));
    votes.record(LaneSpec::new(12), 99);
    assert!(!votes.settled(100));
}

#[cfg(test)]
#[test]
fn capped_team_excludes_imports_and_inheritor_from_both_quorums() {
    let opts = SolveOptions { threads: 64, budget_ms: 2000, ..Default::default() };
    let foreground = Agreement::new(opts).unwrap();
    let background = Agreement::background(opts).unwrap();
    assert_eq!(foreground.required, 5);
    assert_eq!(background.required, 8);
    let mut team = LaneSpec::team(opts.threads);
    assert_eq!(team.len(), 32);
    let owner = team.next().unwrap();
    assert!(matches!(owner.role, Role::Inherit));
    assert!(!background.record(owner, 100));
    for lane in team {
        assert_eq!(lane.imports(), lane.index % 2 == 1);
        assert_eq!(background.record(lane, 100), !lane.imports());
    }
    assert!(background.settled(100));
    assert!(Agreement::new(SolveOptions { threads: 8, ..opts }).is_none());
    assert!(Agreement::new(SolveOptions { threads: 9, ..opts }).is_some());
    assert!(Agreement::background(SolveOptions { threads: 13, ..opts }).is_some());
}
