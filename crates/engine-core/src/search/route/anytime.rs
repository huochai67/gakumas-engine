//! Open-board search. Each lane runs the same sequence of bounded generations regardless of
//! the requested duration. A longer run continues exploring, never discards its incumbent,
//! and can use a partially completed generation. No independent per-phase clocks.
use super::*;
mod frontier;
mod refine;
mod zeal;
use std::sync::{
    atomic::{AtomicI32, Ordering},
    Mutex,
};
pub(in crate::search) use zeal::opening_multipliers;

/// Exchange only verified command transcripts on one immutable root. The
/// atomic is a hint to avoid a lock on almost every generation. A reader
/// rebuilds its own physical checkpoints using the same strict Select driver.
struct Exchange {
    score: AtomicI32,
    line: Mutex<Option<(LineRank, Vec<RecordedCommand>)>>,
}

impl Exchange {
    fn new() -> Self {
        Self {
            score: AtomicI32::new(i32::MIN),
            line: Mutex::new(None),
        }
    }

    fn publish(&self, g: &Guide) {
        if g.rank.eff_score <= self.score.load(Ordering::Relaxed) {
            return;
        }
        let mut line = self.line.lock().unwrap();
        if line.as_ref().is_none_or(|(rank, _)| g.rank > *rank) {
            *line = Some((g.rank, g.commands.clone()));
            self.score.store(g.rank.eff_score, Ordering::Relaxed);
        }
    }

    fn refresh(&self, bank: &mut Bank, root: &LiveSim, legal: &[i32]) {
        let current = bank.0.first().map_or(i32::MIN, |(_, g)| g.rank.eff_score);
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

pub(in crate::search) struct Rollout {
    pub(in crate::search) deadline: Instant,
    pub(in crate::search) prior: Option<(&'static prior::Model, f32)>,
    zeal: Option<zeal::Timing>,
    tempo: bool,
    save_drinks: bool,
    dates: Option<drink_timing::Timing>,
}

impl Rollout {
    #[inline]
    pub(in crate::search) fn bias(&self, b: &LiveSim, a: i32) -> f32 {
        let tempo = if self.tempo {
            drink_timing::tempo_bias(b, a)
        } else {
            0.0
        };
        let hold = if self.save_drinks && a < -1 {
            match b.limit_turn() - b.turn() {
                5.. => -3.0,
                ..=2 => 0.8,
                _ => 0.0,
            }
        } else {
            0.0
        };
        let stance = self.zeal.as_ref().map_or(0.0, |timing| timing.bias(b, a));
        stance + hold + (tempo + self.dates.as_ref().map_or(0.0, |d| d.bias(b, a)))
    }
}

/// Price a single deal for pre-lock voting. Reuse the same compact NRPA path,
/// Select driver and learned logits as the full-information solve. No
/// checkpoints or route bank are needed for a vote. The caller pairs worlds.
pub(in crate::search) fn vote(
    board: &crate::sim::FastEngine,
    deadline: Instant,
    seed: u32,
    actions: &[i32],
    round_limit: usize,
) -> (i32, i32, u64, u64) {
    let root = board.clone_with_selector(live_selector(true));
    let mut arena = NrpaFastArena::new(&root, 2);
    let mut stats = SearchStats {
        steps: 0,
        rollouts: 0,
    };
    let mut rank = LineRank::MIN;
    let mut action = -1;
    let mut rng = seed;
    for round in 0..round_limit {
        if Instant::now() >= deadline {
            break;
        }
        let scale = [1.15, 0.8, 1.45, 0.0][round % 4];
        let rollout = Rollout {
            deadline,
            prior: (scale > 0.0).then(|| (&*prior::MODEL, scale)),
            zeal: zeal::Timing::new(&root, round),
            tempo: scale == 0.0,
            save_drinks: false,
            dates: None,
        };
        let width = if round % 4 == 2 { 16 } else { 10 };
        nrpa_portfolio_rec_fast::<true>(
            2,
            &root,
            &mut rng,
            &rollout,
            width,
            1,
            0.95,
            1.0,
            Some(actions),
            &mut stats,
            &mut arena,
        );
        let line = &arena.level_bests[2];
        if line.rank > rank {
            rank = line.rank;
            action = line.first_action;
        }
    }
    (rank.score, action, stats.rollouts, stats.steps)
}

// One champion per setup, priced at the terminal, not at the cut. A new setup can displace
// the weakest challenger even if its first conversion is poor, but never the champion.
#[derive(Default)]
struct Bank(Vec<(u64, Guide)>);

impl Bank {
    fn admit(&mut self, guide: Guide) {
        let start = &guide.before[0];
        let mid = start.turn() + (start.limit_turn() - start.turn()) / 2;
        let cut = guide.before.partition_point(|b| b.turn() < mid);
        let niche = guide.before[cut.min(guide.before.len() - 1)].waypoints_niche();
        if let Some((_, old)) = self.0.iter_mut().find(|(key, _)| *key == niche) {
            if guide.rank <= old.rank {
                return;
            }
            *old = guide;
        } else {
            if self.0.len() == 4 {
                self.0.pop();
            }
            self.0.push((niche, guide));
        }
        // Retain the first verified incumbent on a tie.
        self.0.sort_by(|a, b| b.1.rank.cmp(&a.1.rank));
    }
}

/// A heuristic stop for the rolling player. Odd workers can import a shared
/// champion, and worker zero may have inherited a cached route. Neither is
/// evidence that a fresh search can find the same score independently.
pub(in crate::search) struct Agreement {
    // None collects the final independent lane scores only. In that mode
    // every worker uses its full slice before voting on subsequent requests.
    earliest: Option<Instant>,
    scores: [AtomicI32; 16],
    stop: AtomicI32,
    required: usize,
}

impl Agreement {
    pub(in crate::search) fn new(opts: SolveOptions) -> Option<Self> {
        let independent = opts.threads.min(32).saturating_sub(1) / 2;
        if !opts.objective.is_max_score()
            || independent < 4
            || opts.budget_ms < 140
            || opts.level == 0
        {
            return None;
        }
        let delay = (opts.budget_ms / 3).clamp(110, 220);
        let earliest = Instant::now() + Duration::from_millis(delay);
        Some(Self::with_threshold(Some(earliest), independent.div_ceil(3).max(4)))
    }

    pub(in crate::search) fn background(opts: SolveOptions) -> Option<Self> {
        let independent = opts.threads.min(32).saturating_sub(1) / 2;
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

    fn record(&self, lane: usize, score: i32) -> bool {
        if lane == 0 || lane % 2 != 0 || score <= 0 {
            return false;
        }
        let own = &self.scores[lane / 2];
        if own.load(Ordering::Relaxed) != score {
            own.store(score, Ordering::Relaxed);
        }
        true
    }

    fn enough(&self, score: i32) -> bool {
        self.scores.iter().filter(|s| s.load(Ordering::Relaxed) == score).count() >= self.required
    }

    fn ready(&self, lane: usize, score: i32, exchange: &Exchange, now: Instant) -> bool {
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
        score > 0 && match self.earliest {
            Some(_) => self.stop.load(Ordering::Relaxed) == score,
            None => self.enough(score),
        }
    }
}

#[cfg(test)]
#[test]
fn agreement_only_counts_independent_scores_and_never_certifies_optimality() {
    let start = Instant::now();
    let opts = SolveOptions {
        budget_ms: 2000,
        threads: 24,
        ..Default::default()
    };
    let ex = Exchange::new();
    let stop = Agreement::new(opts).unwrap();
    let now = stop.earliest.unwrap() + Duration::from_millis(1);
    ex.score.store(100, Ordering::Relaxed);
    for i in 0..24 {
        if i == 0 || i % 2 == 1 {
            assert!(!stop.ready(i, 100, &ex, now));
        }
    }
    // Repeated generations from one thread are a single source.
    for _ in 0..20 {
        assert!(!stop.ready(2, 100, &ex, now));
    }
    for i in (4..24).step_by(2) {
        assert!(!stop.ready(i, 100, &ex, start));
    }
    assert!(!stop.settled(100));
    // An imported line beat every independent worker. Do not count the
    // earlier agreement until independent restarts also match the new price.
    ex.score.store(110, Ordering::Relaxed);
    assert!(!stop.ready(2, 100, &ex, now));
    for i in 1..stop.required {
        assert!(!stop.ready(i * 2, 110, &ex, now));
    }
    assert!(stop.ready(stop.required * 2, 110, &ex, now));
    assert!(stop.ready(1, 90, &ex, now));
    assert!(stop.settled(110));
    assert!(!stop.settled(120));
    assert!(Agreement::new(SolveOptions { threads: 4, ..opts }).is_none());
    assert!(Agreement::new(SolveOptions {
        objective: SearchObjective::target_score(70),
        ..opts
    })
    .is_none());
}

#[cfg(test)]
#[test]
fn background_vote_counts_only_final_independent_results() {
    let opts = SolveOptions { budget_ms: 45, threads: 24, ..Default::default() };
    let votes = Agreement::background(opts).unwrap();
    assert!(votes.earliest.is_none());
    assert!(Agreement::new(opts).is_none());
    assert!(Agreement::background(SolveOptions { threads: 12, ..opts }).is_none());
    assert!(Agreement::background(SolveOptions {
        objective: SearchObjective::target_score(60), ..opts
    }).is_none());
    assert_eq!(Agreement::background(SolveOptions { threads: 32, ..opts }).unwrap().required, 8);
    for lane in 0..12 {
        votes.record(lane, 100);
    }
    assert!(!votes.settled(100));
    votes.record(2, 100);
    votes.record(12, 0);
    assert!(!votes.settled(100));
    votes.record(12, 100);
    assert!(votes.settled(100));
    assert!(!votes.settled(101));
    assert!(!votes.settled(0));
    votes.record(12, 99);
    assert!(!votes.settled(100));
}

struct Lane<'a> {
    root: &'a LiveSim,
    legal: &'a [i32],
    opts: SolveOptions,
    deadline: Instant,
    rng: u32,
    arena: NrpaFastArena,
    stats: SearchStats,
    siblings: Vec<i32>,
    actions: Vec<i32>,
    trial: Vec<RecordedCommand>,
    winner: Vec<RecordedCommand>,
    checkpoints: Vec<LiveSim>,
}

impl Lane<'_> {
    // Cold restarts and forced root coverage alternate with warm, off-policy continuations.
    // A parent donates physical checkpoints; a policy only biases legal actions on that board.
    fn discover<const REMAINING: bool>(
        &mut self,
        bank: &Bank,
        generation: usize,
        lane: usize,
    ) -> Option<Guide> {
        let style = generation % 4;
        let parent = if bank.0.is_empty() || style % 2 == 0 {
            None
        } else {
            let slot = if generation % 8 == 1 {
                0
            } else {
                index(&mut self.rng, bank.0.len())
            };
            Some(&bank.0[slot].1)
        };
        let pivot = parent.map_or(0, |g| {
            let i = index(&mut self.rng, g.before.len());
            // Change a whole turn or break a multi-play combo in the middle.
            if index(&mut self.rng, 2) == 0 {
                g.before.partition_point(|b| b.turn() < g.before[i].turn())
            } else {
                i
            }
        });
        let board = parent.map_or(self.root, |g| &g.before[pivot]);
        self.siblings.clear();
        if style == 2 {
            let i = (lane + generation / 4) % self.legal.len();
            self.siblings.push(self.legal[i]);
        } else if pivot == 0 {
            self.siblings.extend_from_slice(self.legal);
        } else {
            self.arena.scratch.work.reset_state_from(board);
            legal_actions_into_sim(&mut self.arena.scratch.work, &mut self.siblings);
        }
        let depth = self.opts.level.min(3);
        let lv = depth as usize;
        let prior = &mut self.arena.policies[lv + 1];
        prior.clear();
        if let Some(g) = parent {
            // Force the first discrepancy, except when the Select itself can be changed.
            let old = &g.commands[pivot];
            if self.siblings.len() > 1 && old.selects.is_empty() {
                self.siblings.retain(|&a| a != old.action);
            }
            for (b, c) in g.before[pivot..].iter().zip(&g.commands[pivot..]) {
                let code = move_key_sim(b, c.action, move_context_mode::<REMAINING>(b));
                prior.set_max(code, GUIDE_PICK_BIAS);
            }
        }
        // Split work across different basins instead of adapting an already saturated
        // policy. At level two, halving the width buys four independent proposals.
        let inner = self.opts.inner_iter.clamp(1, 64);
        let n = match depth {
            // Periodically let a cold policy run to full depth. Stagger the deep batches
            // across workers so a short solve still gets a variety of proposals.
            2 if style == 0 && (generation / 4 + lane) % 4 == 2 => inner,
            2 => inner.div_ceil(if parent.is_some() { 3 } else { 2 }),
            3 => inner.min(6),
            _ => inner,
        };
        let dates = parent.and_then(|g| {
            let mut dates = drink_timing::Timing::new(board)?;
            for (b, cmd) in g.before[pivot..].iter().zip(&g.commands[pivot..]) {
                dates.note(b, cmd.action);
            }
            dates.retime(&mut self.rng);
            if index(&mut self.rng, 2) == 0 {
                dates.bundle(board, &g.before[pivot..], &mut self.rng);
            }
            Some(dates)
        });
        let late = (lane + generation / 2 + generation / 4) % 2 == 1;
        let prior = if self.opts.objective.is_max_score() && (1..=3).contains(&board.plan_code()) {
            match (lane + generation / 4) % 4 {
                1 => Some((&*prior::MODEL, 0.95)),
                2 => Some((&*prior::MODEL, 1.35)),
                3 => Some((&*prior::MODEL, 1.82)),
                _ => None,
            }
        } else {
            None
        };
        let rollout = Rollout {
            deadline: self.deadline,
            prior,
            zeal: self
                .opts
                .objective
                .is_max_score()
                .then(|| zeal::Timing::new(board, lane + generation / 4 + generation % 3))
                .flatten(),
            tempo: prior.is_none() && REMAINING && self.opts.objective.is_max_score(),
            save_drinks: late && dates.is_none() && prior.is_none(),
            dates,
        };
        let bias = if REMAINING { 1.0 } else { 0.45 };
        nrpa_portfolio_rec_fast::<REMAINING>(
            depth,
            board,
            &mut self.rng,
            &rollout,
            n,
            2,
            0.95,
            bias,
            Some(&self.siblings),
            &mut self.stats,
            &mut self.arena,
        );
        let line = &mut self.arena.level_bests[lv];
        if line.rank == LineRank::MIN {
            return None;
        }
        if let Some(g) = parent {
            g.splice(pivot, self.legal, &mut line.commands, line.rank)
        } else {
            Guide::replay(self.root, self.legal, std::mem::take(&mut line.commands))
                .filter(|g| g.rank == line.rank)
        }
    }

    // A policy restart can destroy an entire combo. Instead, occasionally perturb a short
    // window of the champion and preserve the rest. Price several such neighbors, then
    // polish even the best *losing* one: coordinated improvements can cross a score valley.
    fn perturb(&mut self, g: &Guide) -> Option<Guide> {
        let mut best = LineRank::MIN;
        let mut cut = 0;
        for _ in 0..self.opts.inner_iter.clamp(4, 24) {
            if Instant::now() >= self.deadline {
                break;
            }
            let pivot = index(&mut self.rng, g.commands.len());
            let window = 2 + index(&mut self.rng, 5);
            let Some(rank) = repair_bounded(
                g,
                pivot,
                window,
                None,
                self.legal,
                &mut self.rng,
                &mut self.actions,
                &mut self.trial,
                self.deadline,
                &mut self.stats,
            ) else {
                continue;
            };
            self.stats.rollouts += 1;
            if rank > best {
                best = rank;
                cut = pivot;
                std::mem::swap(&mut self.trial, &mut self.winner);
            }
        }
        if best == LineRank::MIN {
            return None;
        }
        g.splice(cut, self.legal, &mut self.winner, best)
    }

    // Only the challenger is mutable. Stage changed checkpoints separately until the
    // transcript has passed strict replay, then reuse the prefix and both allocations.
    fn improve(&mut self, g: &mut Guide, pivot: usize, rank: LineRank) {
        self.checkpoints.clear();
        if g.verify_suffix(pivot, self.legal, &self.winner, rank, &mut self.checkpoints)
            .is_some()
        {
            g.before.truncate(pivot);
            g.before.append(&mut self.checkpoints);
            g.commands.truncate(pivot);
            g.commands.append(&mut self.winner);
            g.rank = rank;
        }
    }

    // Reverse sweep: replacing a suffix leaves all unvisited checkpoints valid. Try every
    // sibling once, then a wider perturbation. Repair rebinds cards, not hand slots, and
    // records the actual Select transcript even if a mutation changes the set of prompts.
    fn polish(&mut self, g: &mut Guide) {
        for pivot in (0..g.commands.len()).rev() {
            if Instant::now() >= self.deadline {
                return;
            }
            self.arena.scratch.work.reset_state_from(&g.before[pivot]);
            legal_actions_into_sim(&mut self.arena.scratch.work, &mut self.siblings);
            let old = &g.commands[pivot];
            self.siblings.retain(|a| {
                (pivot != 0 || self.legal.contains(a))
                    && (*a != old.action || !old.selects.is_empty())
            });
            if self.siblings.is_empty() {
                continue;
            }
            let mut best = g.rank;
            for first in self.siblings.iter().copied().map(Some).chain([None]) {
                let window = if first.is_some() {
                    1
                } else {
                    2 + index(&mut self.rng, 4)
                };
                let rank = repair_bounded(
                    g,
                    pivot,
                    window,
                    first,
                    self.legal,
                    &mut self.rng,
                    &mut self.actions,
                    &mut self.trial,
                    self.deadline,
                    &mut self.stats,
                );
                if let Some(rank) = rank {
                    self.stats.rollouts += 1;
                    if rank > best {
                        best = rank;
                        std::mem::swap(&mut self.trial, &mut self.winner);
                    }
                } else if Instant::now() >= self.deadline {
                    break;
                }
            }
            if best > g.rank {
                self.improve(g, pivot, best);
            }
        }
    }

    fn finish_tail(&mut self, g: &mut Guide) {
        // A proof here applies only to this prefix. The score-only TT is not valid for
        // TargetScore's resource priorities, even after the target has been reached.
        if !self.opts.objective.is_max_score() || Instant::now() >= self.deadline {
            return;
        }
        let pivot = g.before.partition_point(|b| b.turn() + 1 < b.limit_turn());
        if pivot == 0 || pivot == g.before.len() {
            return;
        }
        let (mut tail, steps, _) =
            endgame::fixed_before_sim(&g.before[pivot], 512, self.deadline, None);
        self.stats.steps += steps;
        if tail.rank > g.rank {
            std::mem::swap(&mut self.winner, &mut tail.commands);
            self.improve(g, pivot, tail.rank);
        }
    }

    fn run(
        mut self,
        lane: usize,
        mut bank: Bank,
        exchange: Option<&Exchange>,
        agreement: Option<&Agreement>,
    ) -> (BestLine, SearchStats) {
        let _objective = ObjectiveGuard::enter(self.opts.objective);
        PICKS.with_borrow_mut(|p| {
            p.rng = sample_u32(&mut self.rng);
            p.actual.clear();
            p.hint.clear();
        });
        // Some effects convert an accumulated review resource only late
        // in the exam. Preserve their setup while re-learning the finish.
        let refine = lane % 4 == 1
            && self.opts.objective.is_max_score()
            && self.opts.level >= 2
            && self.root.limit_turn() - self.root.turn() > 2
            && self.root.has_review_conversion();
        let mut generation = 0;
        while Instant::now() < self.deadline {
            if let (Some(stop), Some(ex)) = (agreement, exchange) {
                let score = bank.0.first().map_or(i32::MIN, |(_, g)| g.rank.eff_score);
                if stop.ready(lane, score, ex, Instant::now()) {
                    break;
                }
            }
            // Independent restarts and the forward beam donate improvements.
            // Import only on the other lanes to avoid early convergence.
            if lane % 2 == 1 && generation % 4 == 0 {
                if let Some(ex) = exchange {
                    ex.refresh(&mut bank, self.root, self.legal);
                }
            }
            let forward = lane % 4 == 2
                && self.opts.objective.is_max_score()
                && self.opts.level > 0
                && self.root.limit_turn() - self.root.turn() >= 4;
            let challenger = if forward {
                self.frontier(generation, exchange)
            } else if refine && !bank.0.is_empty() && generation % 4 != 0 {
                self.refine(&bank, generation)
            } else if generation % 4 == 3 && !bank.0.is_empty() {
                self.perturb(&bank.0[0].1)
            } else if (generation + lane) % 3 == 0 {
                self.discover::<false>(&bank, generation, lane)
            } else {
                self.discover::<true>(&bank, generation, lane)
            };
            if let Some(mut guide) = challenger {
                // A reverse sweep is expensive on a long, poor continuation.
                // Keep a periodic unconditional sweep to rescue strong setups
                // with an initially weak finish. Preserve target-score semantics.
                let promising = bank.0.first().is_none_or(|(_, current)| {
                    i64::from(guide.rank.eff_score) * 10 >= i64::from(current.rank.eff_score) * 7
                });
                if !self.opts.objective.is_max_score() || promising || generation % 8 == 1 {
                    self.polish(&mut guide);
                    self.finish_tail(&mut guide);
                }
                if let Some(ex) = exchange {
                    ex.publish(&guide);
                }
                bank.admit(guide);
            }
            generation += 1;
        }
        let mut best = BestLine::empty(-1);
        if let Some((_, g)) = bank.0.into_iter().next() {
            best.rank = g.rank;
            best.first_action = g.commands[0].action;
            best.commands = g.commands;
        }
        (best, self.stats)
    }
}

#[cfg(test)]
#[test]
fn deterministic_prefixes_preserve_rng_learning_and_select_transcripts() {
    let mut tables = data!({});
    for &key in crate::master_pack::REQUIRED_TABLES {
        tables[key] = data!([]);
    }
    tables["ProduceDrink"] = data!([
        {"id":"pick","produceDrinkEffectIds":["discard"]},
        {"id":"gain","produceDrinkEffectIds":["score"]}
    ]);
    tables["ProduceCardSearch"] =
        data!([{"id":"hand","cardPositionType":"ProduceCardPositionType_Hand"}]);
    tables["ProduceExamEffect"] = data!([
        {"id":"discard","effectType":"ExamCardMove","produceCardSearchId":"hand",
         "pickRangeType":"Select","pickCountMin":0,"pickCountMax":1,"effectCount":1,
         "movePositionType":"ProduceCardMovePositionType_Grave"},
        {"id":"score","effectType":"ExamLesson","effectValue1":30,"effectCount":1}
    ]);
    tables["ProduceCard"] = data!([
        {"id":"p_card-03-act-2_102","playEffects":[{"produceExamEffectId":"score"}]},
        {"id":"other"}
    ]);
    let master =
        Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap();
    let mut engine = Engine::new(
        Arc::new(master),
        data!({
            "planType":"Plan3","skipInitialTurnStart":true,"drawPerTurn":1,"playPerTurn":1,
            "initialHand":[{"id":"p_card-03-act-2_102"},{"id":"other"}],
            "deck":[{"id":"other"},{"id":"p_card-03-act-2_102"}],
            "startTurn":1,"limitTurn":3,"maxStamina":20,"stamina":20
        }),
    )
    .unwrap();
    engine.drinks.push(Drink::new(data!("pick")).unwrap());
    engine.drinks.push(Drink::new(data!("gain")).unwrap());
    let root = to_live_sim(&engine).unwrap();
    let policy = &mut PortfolioFastPolicy::new_boxed();
    let (mut a, mut b) = (
        FastPlayoutScratch::new(&root),
        FastPlayoutScratch::new(&root),
    );
    let (mut ra, mut rb) = (917u32, 917u32);
    let mut sa = SearchStats {
        steps: 0,
        rollouts: 0,
    };
    let mut sb = SearchStats {
        steps: 0,
        rollouts: 0,
    };
    let mut prompts = 0;
    for first in [-2, -3, -1, 0] {
        a.cache.start(0);
        b.cache.start(120);
        let rollout = Rollout {
            deadline: Instant::now() + Duration::from_secs(5),
            zeal: None,
            prior: (first < -1).then(|| (&*prior::MODEL, 1.2)),
            tempo: false,
            save_drinks: false,
            dates: None,
        };
        for _ in 0..72 {
            let play =
                |rng: &mut u32, stats: &mut SearchStats, scratch: &mut FastPlayoutScratch| {
                    playout_portfolio_fast::<true>(
                        &root,
                        policy,
                        rng,
                        Some(&[first]),
                        1.0,
                        &rollout,
                        stats,
                        scratch,
                    )
                };
            let left = play(&mut ra, &mut sa, &mut a);
            let right = play(&mut rb, &mut sb, &mut b);
            assert_eq!(left.unwrap().1, first);
            assert_eq!(left, right);
            assert_eq!(ra, rb);
            assert!(a.commands == b.commands);
            assert_eq!(a.seq.options, b.seq.options);
            assert_eq!(a.seq.ends, b.seq.ends);
            prompts += a
                .commands
                .iter()
                .filter(|cmd| !cmd.selects.is_empty())
                .count();
            adapt_fast(policy, &a.seq, 0.15);
        }
    }
    assert!(prompts >= 72);
    assert_eq!(sa.rollouts, sb.rollouts);
    assert!(sb.steps < sa.steps);
}

#[cfg(test)]
#[test]
fn nested_winners_survive_buffer_reuse_without_learning_stale_menus() {
    let root = to_live_sim(&score_drink_test_root()).unwrap();
    let mut arena = NrpaFastArena::new(&root, 2);
    let rollout = Rollout {
        deadline: Instant::now() + Duration::from_secs(5),
        zeal: None,
        prior: None,
        tempo: false,
        save_drinks: false,
        dates: None,
    };
    let run = |arena: &mut NrpaFastArena, actions: &[i32]| {
        let mut tape = 0x1234_5678;
        let mut stats = SearchStats { steps: 0, rollouts: 0 };
        nrpa_portfolio_rec_fast::<true>(
            2, &root, &mut tape, &rollout, 6, 2, 0.95, 1.0,
            Some(actions), &mut stats, arena,
        );
        assert_eq!(stats.rollouts, 72);
        tape
    };
    let legal = [-2, -1];
    let first = run(&mut arena, &legal);
    let winner = arena.level_bests[2].clone();
    assert_eq!((winner.rank.score, winner.first_action), (75, -2));
    assert!(!winner.seq.is_empty());
    assert_eq!(Guide::follow(&root, &winner.commands, |_| ()), Some(winner.rank));

    // An empty filter rejects all trajectories, even when a previous
    // generation left an excellent result in this arena's buffers.
    run(&mut arena, &[]);
    assert_eq!(arena.level_bests[2].rank, LineRank::MIN);
    assert_eq!(arena.policies[2].len, 0);
    assert_eq!(arena.policies[1].len, 0);
    run(&mut arena, &[-1]);
    assert_eq!(arena.level_bests[2].rank.score, 0);
    assert!(arena.level_bests[2].seq.is_empty());

    assert_eq!(run(&mut arena, &legal), first);
    let repeated = &arena.level_bests[2];
    assert_eq!(winner.rank, repeated.rank);
    assert!(winner.commands == repeated.commands);
    assert_eq!(winner.seq.options, repeated.seq.options);
    assert_eq!(winner.seq.ends, repeated.seq.ends);
}

#[cfg(test)]
#[test]
fn cutoff_keeps_only_a_complete_repriced_and_admissible_suffix() {
    let root = crate::sim::FastEngine::try_from_engine(&score_drink_test_root()).unwrap();
    let cmd = |action| RecordedCommand {
        action,
        selects: Vec::new(),
    };
    let opts = SolveOptions {
        objective: SearchObjective::target_score(70),
        ..Default::default()
    };
    let expired = Instant::now();
    let (line, stats) = solve(&root, opts, None, expired, vec![cmd(-2), cmd(-1)], None);
    assert_eq!(stats.rollouts, 0);
    assert!(line.rank.achieved);
    assert_eq!((line.rank.score, line.rank.drinks_remaining), (75, 0));
    let (blocked, _) = solve(
        &root,
        opts,
        Some(&[-1]),
        expired,
        vec![cmd(-2), cmd(-1)],
        None,
    );
    assert_eq!(blocked.rank, LineRank::MIN);
    let (truncated, _) = solve(&root, opts, None, expired, vec![cmd(-2)], None);
    assert_eq!(truncated.rank, LineRank::MIN);
}

pub(in crate::search) fn solve(
    base: &crate::sim::FastEngine,
    opts: SolveOptions,
    root_filter: Option<&[i32]>,
    deadline: Instant,
    incumbent: Vec<RecordedCommand>,
    agreement: Option<&Agreement>,
) -> (BestLine, SearchStats) {
    let _objective = ObjectiveGuard::enter(opts.objective);
    let root = base.clone_with_selector(live_selector(false));
    let mut legal = Vec::new();
    legal_actions_into_sim(&mut root.clone(), &mut legal);
    if let Some(filter) = root_filter {
        legal.retain(|a| filter.contains(a));
    }
    if legal.is_empty() || root.is_finished() {
        let mut best = BestLine::empty(-1);
        if root.is_finished() {
            best.rank = LineRank::of_sim(&root);
        }
        return (
            best,
            SearchStats {
                steps: 0,
                rollouts: 0,
            },
        );
    }
    if Instant::now() >= deadline {
        // A just-expired warm solve still reprices the cached commands. No worker
        // or checkpoint allocation is needed when there is no time for repair.
        let mut best = BestLine::empty(-1);
        if let Some(first) = incumbent.first().filter(|c| legal.contains(&c.action)) {
            if let Some(rank) = Guide::follow(&root, &incumbent, |_| ()) {
                best.rank = rank;
                best.first_action = first.action;
                best.commands = incumbent;
            }
        }
        return (
            best,
            SearchStats {
                steps: 0,
                rollouts: 0,
            },
        );
    }
    let mut initial = Bank::default();
    if !incumbent.is_empty() {
        // Never carry a stale price across live snapshots. Revalidate on the new root.
        if let Some(g) = Guide::replay(&root, &legal, incumbent) {
            initial.admit(g);
        }
    }
    let hosted = AUTO_DECK_HOLD_INIT_LEN.get();
    let exchange = (opts.threads > 1 && opts.objective.is_max_score()).then(Exchange::new);
    if let (Some(ex), Some((_, g))) = (&exchange, initial.0.first()) {
        ex.publish(g);
    }
    let early_stop = agreement.filter(|a| a.earliest.is_some());
    let at_join = agreement.filter(|a| a.earliest.is_none());
    let run = |lane: usize, bank| {
        // Live sampling, checkpoint repair, strict replay and exact tail probes
        // all reconstruct selectors on the executing thread.
        let _hold = AutoDeckHoldGuard::set(hosted);
        let arena = NrpaFastArena::new(&root, opts.level.min(3));
        Lane {
            root: &root,
            legal: &legal,
            opts,
            deadline,
            rng: opts
                .seed
                .wrapping_add((lane as u32).wrapping_mul(0x9e37_79b9)),
            arena,
            stats: SearchStats {
                steps: 0,
                rollouts: 0,
            },
            siblings: Vec::new(),
            actions: Vec::new(),
            trial: Vec::new(),
            winner: Vec::new(),
            checkpoints: Vec::new(),
        }
        .run(lane, bank, exchange.as_ref(), early_stop)
    };
    // All checkpoints, RNG tapes and policy tables remain private to a worker.
    std::thread::scope(|scope| {
        let workers: Vec<_> = (1..opts.threads.clamp(1, 32))
            .map(|i| scope.spawn(move || run(i, Bank::default())))
            .collect();
        let (mut best, mut stats) = run(0, initial);
        for (i, worker) in workers.into_iter().enumerate() {
            let (line, st) = worker.join().unwrap();
            if let Some(votes) = at_join {
                // Spawn order starts at lane one. Zero always owns the incumbent.
                votes.record(i + 1, line.rank.score);
            }
            stats.steps += st.steps;
            stats.rollouts += st.rollouts;
            if line.rank > best.rank {
                best = line;
            }
        }
        (best, stats)
    })
}
