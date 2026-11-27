//! Paired root racing on synthetic completions of a public observation. A terminal
//! trajectory from a teacher is a continuation-policy example, never a root value.

pub mod afterstate;
pub mod branch_policy;
mod branch_train;
mod calendar;
pub mod calendar_search;
pub mod card_window;
pub mod commitment;
mod contingent;
mod continuation_duel;
pub mod episode;
mod exercise;
pub mod labels;
mod lookahead;
mod portfolio;
mod refine;
mod resource;
mod sequence;
mod stopping;
mod strata;
use strata::DrawStrata;
use resource::{ResourceTiming, TimingStyle};
use super::*;
use std::sync::{mpsc, Mutex};

pub struct Opening {
    pub base: Engine,
    pub legal: Vec<i32>,
    /// Only the reducer sees the plan index. It is not a feature or policy selector.
    pub plan: usize,
    pub world_tape: u32,
    pub play_tape: u32,
}

#[derive(Default)]
struct Scratch {
    actions: Vec<i32>,
    weights: Vec<f32>,
    nn: crate::nn::PolicyWorkspace,
    after: afterstate::Features,
}

#[derive(Default)]
struct Trial {
    rank: Option<LineRank>,
    steps: u32,
    started: bool,
    prefix_steps: u8,
    advice_steps: u32,
    priority_changes: u32,
    window_eligible: u32,
    stopping_changes: u32,
    calendar_changes: u32,
    cascade_calls: u32,
    cascade_teacher: u32,
    switch_menus: u32,
    switch_changes: u32,
    switch_executed: u32,
    graph_hits: u8,
    graph_changes: u8,
    nested: lookahead::Work,
    failed: bool,
}

impl Trial {
    #[inline]
    fn record_gate(&mut self, g: &NnGuidance<'_>, ws: &crate::nn::PolicyWorkspace) {
        if g.net.has_cascade() {
            self.cascade_calls += 1;
            self.cascade_teacher += u32::from(ws.used_teacher());
        }
        if g.net.has_actor_switch() {
            self.switch_menus += u32::from(ws.switch_conflict());
            self.switch_changes += u32::from(ws.switch_used());
        }
    }
}

enum Continuation<'a> {
    Plain,
    Strict,
    Committed(commitment::Suffix),
    SelectCursor(u32),
    Backup(lookahead::Kind, &'a mut Scratch),
    Graph(&'a contingent::graph::Table, u8),
}

// Unlike a teacher rollout this does not construct a line, allocate policy sequences
// at each move, or evaluate the score of an interrupted board. The policy only sees
// legal moves and public state. Roots share deal/tape; timing styles are learned on other deals.
#[allow(clippy::too_many_arguments)]
fn terminal(world: &Engine, root: i32, tape: u32, policy: &PolicyMap, until: Option<Instant>,
            guide: Option<(&NnGuidance<'_>, TimingStyle)>, timing: &ResourceTiming, line: sequence::Line, scratch: &mut Scratch) -> Trial {
    trajectory(world, root, tape, policy, until, guide, timing, line, scratch, Continuation::Plain)
}

#[allow(clippy::too_many_arguments)]
fn terminal_strict(world: &Engine, root: i32, tape: u32, policy: &PolicyMap, until: Option<Instant>,
            guide: Option<(&NnGuidance<'_>, TimingStyle)>, timing: &ResourceTiming, line: sequence::Line, scratch: &mut Scratch) -> Trial {
    trajectory(world, root, tape, policy, until, guide, timing, line, scratch, Continuation::Strict)
}

#[allow(clippy::too_many_arguments)]
fn terminal_committed(world: &Engine, root: i32, tape: u32, policy: &PolicyMap, until: Option<Instant>,
        guide: Option<(&NnGuidance<'_>, TimingStyle)>, timing: &ResourceTiming, suffix: commitment::Suffix, scratch: &mut Scratch) -> Trial {
    trajectory(world,root,tape,policy,until,guide,timing,Default::default(),scratch,Continuation::Committed(suffix))
}

// A continuation of OUR simulated wait-prefix, including its current Select
// stream. No server RNG or server continuation ever enters this interface.
#[allow(clippy::too_many_arguments)]
fn terminal_from_select(world: &Engine, root: i32, tape: u32, select_prng: u32, policy: &PolicyMap, until: Option<Instant>,
            guide: Option<(&NnGuidance<'_>, TimingStyle)>, timing: &ResourceTiming, line: sequence::Line, scratch: &mut Scratch) -> Trial {
    trajectory(world, root, tape, policy, until, guide, timing, line, scratch, Continuation::SelectCursor(select_prng))
}

#[allow(clippy::too_many_arguments)]
fn trajectory(world: &Engine, root: i32, mut tape: u32, policy: &PolicyMap, until: Option<Instant>,
        guide: Option<(&NnGuidance<'_>, TimingStyle)>, timing: &ResourceTiming, mut line: sequence::Line,
        scratch: &mut Scratch, mode: Continuation<'_>) -> Trial {
    let strict_trial = matches!(&mode, Continuation::Strict | Continuation::Committed(_) | Continuation::Graph(..) | Continuation::SelectCursor(_));
    let (mut backup, select_prng, table, mut ply, mut intended) = match mode {
        Continuation::Plain | Continuation::Strict => (None,None,None,0,None),
        Continuation::Committed(s) => (None,None,None,0,Some(s)),
        Continuation::SelectCursor(i) => (None,Some(i),None,0,None),
        Continuation::Backup(kind,inner) => (Some((kind,inner)),None,None,0,None),
        Continuation::Graph(table,ply) => (None,None,(ply < contingent::graph::H && !table.is_empty()).then_some(table),ply,None),
    };
    let reply_tape = tape ^ 0x92d1_ac5b;
    let mut closing_rng = tape ^ 0xc6ad_38b5;
    let mut last_backup = i32::MIN;
    // The forced root already used this turn's opportunity (exercise or defer).
    let mut option_turn = world.turn;
    let mut stop = guide.and_then(|(g,_)| g.priority).and_then(|p| p.stop.as_ref())
        .filter(|_| world.drinks.iter().any(|d| d.uses > 0));
    let mut calendar = guide.and_then(|(g,_)| g.priority).and_then(|p| p.calendar.as_ref());
    let priorities = guide.and_then(|(g,_)| g.priority).filter(|p| p.has_bids());
    let mut used = 0u8;
    let mut result = Trial::default();
    if until.is_some_and(|t| Instant::now() >= t) { return result; }
    let mut b = world.clone();
    // Use a separate, common policy tape. The probe never gets the rollout's upcoming draws.
    let advisor = guide.and_then(|(g, _)| g.advisor).filter(|_| tape & 1 == 0);
    let mut probe_rng = tape ^ 0x7684_7aa1;
    b.select_live = true;
    let select_seed = sample_u32(&mut tape);
    LIVE_SELECT.with(|s| *s.borrow_mut() = Some(LiveSelectCtx {
        // Synchronous engine steps only; the guard clears this before policy expires.
        policy_ptr: policy, prng: select_prng.unwrap_or(select_seed), seq: Vec::new(), recorded: Vec::new(),
    }));
    let _guard = LiveSelectGuard;
    result.started = true;
    let mut action = root;
    loop {
        if b.step(action).is_err() { result.failed = true; break; }
        result.steps += 1;
        if strict_trial && b.unsupported.len() != world.unsupported.len() { result.failed = true; break; }
        if b.is_finished() { result.rank = Some(LineRank::of(&b)); break; }
        if result.steps >= 160 { result.failed = true; break; }
        if until.is_some_and(|t| Instant::now() >= t) { break; }
        if b.select_fired {
            b.select_fired = false;
            if let Some(s) = &mut intended { s.clear(); }
            LIVE_SELECT.with(|s| {
                if let Some(ctx) = s.borrow_mut().as_mut() {
                    ctx.recorded.clear();
                    ctx.seq.clear();
                }
            });
        }
        let cards = legal_actions_into(&mut b, &mut scratch.actions);
        if (stop.is_some() || calendar.is_some()) && !b.drinks.iter().any(|d| d.uses > 0) {
            stop = None;
            calendar = None;
        }
        let prefix = if let Some(s) = &mut intended {
            guide.and_then(|(g,_)| s.take(g.vocab,&b,&scratch.actions))
        } else { line.take(world,&b,&scratch.actions) };
        if let Some(a) = prefix.filter(|_| stop.is_none() && calendar.is_none()) {
            action = a;
            result.prefix_steps += u8::from(scratch.actions.len() > 1);
            continue;
        }
        action = scratch.actions[0];
        if scratch.actions.len() == 1 { continue; }
        // Measure a continuation that can also play tomorrow's observed hand well.
        // Otherwise spending every drink now looks artificially cheap.
        if let Some((g, style)) = guide {
            let scores = g.net.action_scores(g.vocab, &mut b, &scratch.actions, g.val_weight, g.pol_weight, &mut scratch.nn);
            let use_weights = advisor.is_some() || priorities.is_some();
            if let Some(advisor) = advisor {
                scratch.after.encode(&b, &scratch.actions, scores, sample_u32(&mut probe_rng));
                scratch.weights.clear();
                scratch.weights.extend(scratch.after.rows.iter().map(|row| advisor.adjust(row)));
                result.advice_steps += 1;
            } else if priorities.is_some() {
                scratch.weights.clear();
                scratch.weights.extend_from_slice(scores);
            }
            if let Some(p) = priorities {
                let eligible = p.apply(g.vocab, &b, &scratch.actions, &mut scratch.weights);
                result.window_eligible += u32::from(eligible != 0);
            }
            let raw = scores;
            let scores = if use_weights { &scratch.weights[..] } else { scores };
            if strict_trial && !scores.iter().all(|v| v.is_finite()) { result.failed = true; break; }
            action = prefix.unwrap_or_else(|| timing.select(&b, &scratch.actions, scores, style));
            if priorities.is_some() && prefix.is_none() {
                result.priority_changes += u32::from(action != timing.select(&b, &scratch.actions, raw, style));
            }
            let nominal = action;
            if let Some(rule) = stop {
                action = episode::exercise_action(rule, g.vocab, &b, &scratch.actions, scores, nominal, &mut option_turn);
            }
            let exercised = action;
            if prefix == Some(action) {
                if let Some(c) = calendar {
                    action = c.act(g.vocab, &b, &scratch.actions, scores, action);
                    result.calendar_changes += u32::from(action != exercised);
                }
                if prefix != Some(action) { if let Some(s) = &mut intended { s.clear(); } }
                result.prefix_steps += u8::from(prefix == Some(action));
                result.record_gate(g,&scratch.nn);
                continue;
            }
            if prefix.is_some() { if let Some(s) = &mut intended { s.clear(); } }
            if cards {
                if let (Some((kind, inner)), Some(deadline)) = (backup.as_mut(), until) {
                    let eligible = match *kind {
                        lookahead::Kind::NextHand => used == 0 && b.turn > world.turn,
                        lookahead::Kind::Closing => used < 2 && b.limit_turn - b.turn <= 1 && b.turn != last_backup,
                    };
                    if eligible {
                        let t = if *kind == lookahead::Kind::Closing { sample_u32(&mut closing_rng) } else { reply_tape };
                        action = lookahead::reply(*kind, &b, &scratch.actions, scores, action, t, policy,
                            deadline, g, style, timing, inner, &mut result.nested);
                        used += 1;
                        last_backup = b.turn;
                    }
                }
            }
            result.stopping_changes += u32::from(nominal != exercised && action == exercised);
            if let Some(t) = table.filter(|_| ply < contingent::graph::H) {
                if let Some(a) = t.choose(ply,g.vocab,&b,&scratch.actions) {
                    result.graph_hits += 1;
                    result.graph_changes += u8::from(action != a);
                    action = a;
                }
                ply += 1;
            }
            if let Some(c) = calendar {
                let next = c.act(g.vocab, &b, &scratch.actions, scores, action);
                result.calendar_changes += u32::from(next != action);
                action = next;
            }
            result.record_gate(g,&scratch.nn);
            // A plain greedy follow-up, not a recommendation overridden by a timing
            // style, graph, committed prefix, resource plan or nested search.
            if g.net.has_actor_switch() && style == TimingStyle::Network && !use_weights && prefix.is_none()
                && backup.is_none() && table.is_none() && stop.is_none() && calendar.is_none()
                && scratch.nn.switch_used() && scratch.nn.switch_choice() == Some(action)
                && scratch.nn.switch_original_raw_choice().is_some_and(|old| old != action) {
                result.switch_executed += 1;
            }
            continue;
        }
        scratch.weights.clear();
        let mut total = 0.0;
        for &a in &scratch.actions {
            let learned = if policy.is_empty() { 0.0 } else {
                policy.get(&move_code(&b, a)).copied().unwrap_or(0.0)
            };
            let w = ((move_bias(&b, a, cards) + learned) * 1.8).clamp(-12.0, 12.0).exp();
            total += w;
            scratch.weights.push(total);
        }
        let pick = sample_f32(&mut tape) * total;
        let i = scratch.weights.partition_point(|&w| w < pick);
        action = scratch.actions[i.min(scratch.actions.len() - 1)];
    }
    result
}

// A worker processes one (world, arm), not an entire arm's budget. World-major
// dispatch completes useful pairs even when there are more arms than workers.
enum Job {
    Roll { board: Arc<Engine>, action: i32, tape: u32, policy: Arc<PolicyMap>, slot: usize, style: Option<TimingStyle>,
        backup: Option<lookahead::Kind>, line: sequence::Line, until: Instant },
    Graph { board: Arc<Engine>, action: i32, tape: u32, table: Arc<contingent::graph::Table>, ply: u8, slot: usize, until: Instant },
    Teach { board: Box<Engine>, tape: u32, until: Instant },
    Price { board: Arc<Engine>, action: i32, tape: u32, until: Instant, max_ms: u64, slot: usize },
}
enum Answer {
    Roll(usize, Trial),
    Teach(Vec<SeqStep>, SearchStats),
    Price(usize, Option<(i32, bool)>, u64),
}

// Derive a planner-local stream from a job tag, not the adjacent xorshift output.
// A variable-length synthetic shuffle cannot consume the next job's random stream.
fn stream(seed: u32, tag: u32) -> u32 {
    let x = seed.wrapping_add(tag.wrapping_mul(0x9e37_79b9));
    let x = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
    let x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

fn public_draw(base: &Engine, rng: &mut u32) -> Engine {
    let mut board = sample_world(base, sample_u32(rng));
    // Not a source of cards for public inference, even on a malformed hydration.
    board.future_deck.clear();
    board
}

// Repeated continuations reduce policy noise, but are NOT independent observations
// of the hidden deck. Average each ordered pair within its own world first.
#[derive(Default, Clone, Copy)]
struct WorldPair {
    gain: f64,
    scale: f64,
    preference: i32,
    n: u32,
}
impl WorldPair {
    fn add(&mut self, a: LineRank, b: LineRank) {
        self.gain += f64::from(a.score) - f64::from(b.score);
        self.scale += f64::from(a.score).abs().max(f64::from(b.score).abs());
        self.preference += match a.cmp(&b) {
            std::cmp::Ordering::Greater => 1, std::cmp::Ordering::Less => -1, _ => 0,
        };
        self.n += 1;
    }
}
#[derive(Default, Clone, Copy)]
struct Edge {
    worlds: u32,
    samples: u32,
    wins: u32,
    losses: u32,
    mean: f64,
    m2: f64,
    scale: f64,
    preference: f64,
}
impl Edge {
    fn push(&mut self, p: WorldPair, sign: f64) {
        if p.n == 0 { return; }
        let n = f64::from(p.n);
        let gain = sign * p.gain / n;
        self.worlds += 1;
        self.samples += p.n;
        self.wins += u32::from(gain > 0.0);
        self.losses += u32::from(gain < 0.0);
        let d = gain - self.mean;
        self.mean += d / f64::from(self.worlds);
        self.m2 += d * (gain - self.mean);
        self.scale += p.scale / n;
        self.preference += sign * f64::from(p.preference) / n;
    }
    fn se(self) -> f64 {
        (self.m2.max(0.0) / (f64::from(self.worlds) * f64::from(self.worlds - 1))).sqrt()
    }
    fn separated(self, min_worlds: u32) -> bool {
        if self.worlds < min_worlds { return false; }
        let n = f64::from(self.worlds);
        // A small range floor keeps coincidentally identical pilots from declaring
        // a tiny gain conclusive. This is a racing heuristic, not a proof.
        self.mean > 3.0 * self.se() + 0.08 * (self.scale / n).max(1.0) / n.sqrt()
    }
}

struct World {
    board: Arc<Engine>,
    pairs: Vec<WorldPair>,
    compared: bool,
}
fn pair_slot(a: usize, b: usize) -> usize {
    let (lo, hi) = (a.min(b), a.max(b));
    hi * (hi - 1) / 2 + lo
}
fn edge(bank: &[World], a: usize, b: usize) -> Edge {
    let i = pair_slot(a, b);
    let mut e = Edge::default();
    for w in bank { e.push(w.pairs[i], if a < b { 1.0 } else { -1.0 }); }
    e
}

// An independent, offline forecast of a pair's *fractional score difference*.
// Precompute it once from the raw network bids, before any episode-specific
// adjustments. Nothing from an interrupted rollout is a synthetic observation.
struct MarginPrior { fraction: Vec<f64>, error: f64 }
impl MarginPrior {
    fn new(scores: &[f32], fit: crate::nn::ReturnPrior) -> Self {
        let mut fraction = Vec::with_capacity(scores.len() * scores.len().saturating_sub(1) / 2);
        for (hi, &b) in scores.iter().enumerate() {
            for &a in &scores[..hi] {
                let d = f64::from(a - b);
                fraction.push(d.signum() * -(-fit.slope * d.abs()).exp_m1());
            }
        }
        Self { fraction, error: fit.error }
    }

    fn points(&self, e: Edge, a: usize, b: usize) -> f64 {
        let scale = (e.scale / f64::from(e.worlds)).max(1.0);
        let implied = self.fraction[pair_slot(a, b)] * if a < b { 1.0 } else { -1.0 };
        let se = if e.worlds > 1 { e.se() / scale } else { 0.15 };
        let mc_var = se * se;
        // A conflict with the sampled game *increases* model uncertainty. Even
        // one extremely noisy pair never surrenders a majority vote to the prior.
        let sd = self.error.max(0.5 * (e.mean / scale - implied).abs());
        let weight = (mc_var / (mc_var + sd * sd)).min(0.45);
        e.mean + weight * (implied * scale - e.mean)
    }
}

fn leader(active: &[usize], bank: &[World], priors: &[f32], calibrated: Option<&MarginPrior>) -> usize {
    let mut best = active[0];
    let mut best_key = (false, f64::NEG_INFINITY, 0.0, f32::NEG_INFINITY);
    for &a in active {
        let mut total = 0.0;
        let mut preferences = 0.0;
        let mut opponents = 0;
        for &b in active {
            if a == b { continue; }
            let e = edge(bank, a, b);
            if e.worlds > 0 {
                // Price indistinguishable alternatives toward the public prior;
                // do not let one noisy paired margin overrule it for free. This
                // tie region shrinks with independent evidence, not replay count.
                total += if let Some(p) = calibrated { p.points(e, a, b) } else {
                    let uncertainty = if e.worlds > 1 { e.se() } else { 0.15 * e.scale };
                    e.mean + f64::from(priors[a] - priors[b]).tanh() * uncertainty
                };
                preferences += e.preference / f64::from(e.worlds);
                opponents += 1;
            }
        }
        let k = f64::from(opponents.max(1));
        let key = (opponents != 0, total / k, preferences / k, priors[a]);
        if key > best_key { best = a; best_key = key; }
    }
    best
}

#[derive(Default)]
struct Counts {
    rollouts: u64,
    steps: u64,
    terminals: u64,
    failures: u64,
    pilot_rollouts: u64,
    prefix_steps: u64,
    advice_steps: u64,
    priority_changes: u64,
    window_eligible: u64,
    stopping_changes: u64,
    calendar_changes: u64,
    cascade_calls: u64,
    cascade_teacher: u64,
    switch_menus: u64,
    switch_changes: u64,
    switch_executed: u64,
    closing_forks: u64,
    closing_changes: u64,
    closing_rollouts: u64,
}

/// `base` must be freshly hydrated from public UI state. `seed` is a planner-local
/// draw, and `worlds` caps the evaluation bank (zero chooses its size automatically).
pub fn choose(base: &Engine, legal: &[i32], seed: u32, budget_ms: u64, threads: usize,
              worlds: usize, nn: Option<&NnGuidance<'_>>, mut pending: Option<&mut commitment::Pending>) -> R<Cell> {
    let start = Instant::now();
    if legal.is_empty() { return Err("public-tree: no public legal root".into()); }
    if base.is_finished() { return Err("public-tree: root is terminal".into()); }
    let mut actions = Vec::with_capacity(legal.len());
    for &a in legal { if !actions.contains(&a) { actions.push(a); } }
    let workers = threads.clamp(1, 32);
    let fit = nn.and_then(|g| g.prior);
    let nw = if worlds != 0 { worlds.min(256) } else if fit.is_some() { (workers * 8).clamp(24, 192) }
        else { (workers * 4).clamp(12, 128) };
    let na = actions.len();
    let workers = workers.min(na.saturating_mul(nw));
    let ordinary_deadline = start.checked_add(Duration::from_millis(budget_ms)).ok_or("public-tree: invalid duration")?;
    let received = match (pending.as_deref_mut(),nn) {
        (Some(p),Some(g)) => p.receive(g.vocab,base,&actions),
        _ => commitment::Received::default(),
    };
    let reserve = if received.candidate.is_some() && na > 1 && workers >= 2 {
        Duration::from_millis((budget_ms / 5).min(40))
    } else { Duration::ZERO };
    let until = ordinary_deadline - reserve;
    let late = base.limit_turn - base.turn <= 2;
    let resource_choice = na >= 3 && actions.iter().any(|&a| a < -1);
    let replan = nn.is_some() && !late && na >= 3 && actions.iter().any(|&a| a >= 0)
        && workers >= 4 && nw >= 6 && budget_ms >= if fit.is_some() { 235 } else { 260 };
    let refine_roots = budget_ms >= 65 && nw >= 4 && (late || resource_choice);
    let rollout_end = if replan {
        until - (until - start).mul_f64(0.39).min(Duration::from_millis(145))
    } else if refine_roots {
        start + (until - start).mul_f64(if late { 0.60 } else { 0.75 })
    } else { until };
    let cards = actions.iter().any(|&a| a >= 0);
    let mut priors: Vec<f32> = actions.iter().map(|&a| move_bias(base, a, cards)).collect();
    let mut price_prior = None;
    let mut window_root_arms = 0;
    if let Some(g) = nn.filter(|_| na > 1 && Instant::now() < until) {
        let mut root = base.clone();
        let mut finite = true;
        let st = g.vocab.extract_state(&mut root, Some(&actions));
        let (logits, adv, _) = g.net.forward_v2(&st);
        for (i, p) in priors.iter_mut().enumerate() {
            let v = g.pol_weight * logits[i] + if g.net.has_adv_head { g.val_weight * adv[i] } else { 0.0 };
            if v.is_finite() { *p = v; } else { finite = false; }
        }
        if let Some(f) = fit.filter(|_| finite) { price_prior = Some(MarginPrior::new(&priors, f)); }
        if let Some(advisor) = g.advisor {
            let mut after = afterstate::Features::default();
            after.encode(base, &actions, &priors, seed ^ 0x467a_382b);
            for (score, row) in priors.iter_mut().zip(&after.rows) { *score = advisor.adjust(row); }
        }
        if let Some(p) = g.priority { window_root_arms = p.apply(g.vocab, base, &actions, &mut priors); }
    }
    let mut bank: Vec<World> = Vec::with_capacity(nw);
    let mut active: Vec<_> = (0..na).collect();
    // Process the fallback first if only a fraction of the first row can finish.
    active.sort_by(|&a, &b| priors[b].total_cmp(&priors[a]));
    let mut counts = Counts::default();
    let mut completed = vec![false; na];
    let mut early = false;
    let mut portfolio = portfolio::Portfolio::default();
    let mut sequences = sequence::Sequences::default();
    let mut refinement = refine::Refinement::default();
    let mut second = lookahead::Result::default();
    let mut graph = contingent::Outcome::default();
    if na > 1 && Instant::now() < until {
        let train_timing = nn.is_some() && resource_choice && !late && nw >= 4 && budget_ms >= 90;
        let timing = if train_timing { ResourceTiming::new(base) } else { ResourceTiming::default() };
        std::thread::scope(|scope| {
            let (tx, rx) = mpsc::channel();
            let rx = Arc::new(Mutex::new(rx));
            let (res, answers) = mpsc::channel();
            for _ in 0..workers {
                let rx = Arc::clone(&rx);
                let res = res.clone();
                let roots = &actions;
                let timing = &timing;
                scope.spawn(move || {
                    let mut scratch = Scratch::default();
                    let mut inner = Scratch::default();
                    let neutral = PolicyMap::default();
                    loop {
                        let job = rx.lock().unwrap().recv();
                        let Ok(job) = job else { break; };
                        let answer = match job {
                            Job::Roll { board, action, tape, policy, slot, style, backup, line, until } => Answer::Roll(slot,
                                trajectory(&board, action, tape, &policy, Some(until), nn.zip(style), timing, line,
                                    &mut scratch, backup.map_or(Continuation::Plain, |kind| Continuation::Backup(kind,&mut inner)))),
                            Job::Graph { board, action, tape, table, ply, slot, until } => {
                                Answer::Roll(slot,trajectory(&board,action,tape,&neutral,Some(until),nn.map(|g| (g,TimingStyle::Network)),
                                    timing,Default::default(),&mut scratch,Continuation::Graph(&table,ply)))
                            }
                            Job::Price { board, action, tape, until, max_ms, slot } => {
                                let (value, rollouts) = refine::price(&board, action, tape, until, max_ms);
                                Answer::Price(slot, value, rollouts)
                            }
                            Job::Teach { board, mut tape, until } => {
                                let mut stats = SearchStats { rollouts: 0, steps: 0 };
                                let mut seq = Vec::new();
                                if Instant::now() < until {
                                    seq = nrpa_alpha(1, &PolicyMap::default(), &board, &mut tape, until,
                                                     48, 1.0, Some(roots), &mut stats).seq;
                                }
                                Answer::Teach(seq, stats)
                            }
                        };
                        if res.send(answer).is_err() { break; }
                    }
                });
            }
            drop(res);
            let mut policy = Arc::new(PolicyMap::default());
            let mut rng = seed;
            if train_timing {
                let now = Instant::now();
                let slice = (rollout_end.saturating_duration_since(now) / 4).min(Duration::from_millis(52));
                portfolio = portfolio::train(base, &actions, &active, sample_u32(&mut rng), nw.min(16), workers,
                    now + slice, &policy, &tx, &answers, &mut counts);
            }
            if let Some(g) = nn.filter(|_| !late && na >= 3 && cards && nw >= 8 && workers >= 4 && budget_ms >= 115) {
                let now = Instant::now();
                let slice = (rollout_end.saturating_duration_since(now) * 2 / 5).min(Duration::from_millis(76));
                sequences = sequence::train(base, &actions, g, sample_u32(&mut rng), nw.min(12), now + slice,
                    &portfolio, &policy, &tx, &answers, &mut counts);
            }
            let mut strata = DrawStrata::new(base.pools.deck.len());
            let min_worlds = base.pools.deck.len().clamp(6, 24) as u32;
            let mut cursor = 0;
            let mut wave = 0;
            let mut pass = 0;
            let mut scores = Vec::new();
            // A deterministic NN replay of the same deal is not another draw.
            let pass_limit = if nn.is_none() { 8 } else if train_timing || price_prior.is_some() { 1 } else { 2 };
            while Instant::now() < rollout_end && pass < pass_limit {
                let width = if wave == 0 { workers.div_ceil(na).clamp(1, 3) }
                            else { (workers * 3).div_ceil(active.len()).max(1) };
                let rows = width.min(nw - cursor);
                scores.resize(rows * active.len(), None);
                for row in 0..rows {
                    let wi = cursor + row;
                    if wi == bank.len() {
                        bank.push(World { board: Arc::new(strata.world(base, &mut rng)),
                            pairs: vec![WorldPair::default(); na * (na - 1) / 2], compared: false });
                    }
                    let tape = sample_u32(&mut rng);
                    for (i, &arm) in active.iter().enumerate() {
                        let style = if train_timing {
                            match (wi + pass) % 8 {
                                7 => None,
                                3 => Some(TimingStyle::Network),
                                _ => Some(portfolio.style(actions[arm])),
                            }
                        } else {
                            ((wi + pass) % 4 != 3).then_some(TimingStyle::Network)
                        };
                        // A closing specialist is useful near conversion; far from
                        // the finish its inner calls displace independent root deals.
                        let backup = (late && fit.is_some() && style.is_none()).then_some(lookahead::Kind::Closing);
                        let style = style.or_else(|| backup.map(|_| portfolio.style(actions[arm])));
                        let line = if style.is_some() && (wi + pass) % 8 != 3 { sequences.line(arm) } else { Default::default() };
                        tx.send(Job::Roll { board: Arc::clone(&bank[wi].board), action: actions[arm],
                            tape, policy: Arc::clone(&policy), slot: row * active.len() + i, style, backup, line, until: rollout_end }).unwrap();
                    }
                }
                for _ in 0..scores.len() {
                    let Answer::Roll(slot, trial) = answers.recv().unwrap() else { unreachable!() };
                    scores[slot] = trial.rank;
                    counts.prefix_steps += u64::from(trial.prefix_steps);
                    counts.advice_steps += u64::from(trial.advice_steps);
                    counts.priority_changes += u64::from(trial.priority_changes);
                    counts.window_eligible += u64::from(trial.window_eligible);
                    counts.stopping_changes += u64::from(trial.stopping_changes);
                    counts.calendar_changes += u64::from(trial.calendar_changes);
                    counts.cascade_calls += u64::from(trial.cascade_calls);
                    counts.cascade_teacher += u64::from(trial.cascade_teacher);
                    counts.switch_menus += u64::from(trial.switch_menus);
                    counts.switch_changes += u64::from(trial.switch_changes);
                    counts.switch_executed += u64::from(trial.switch_executed);
                    counts.closing_forks += u64::from(trial.nested.forks);
                    counts.closing_changes += u64::from(trial.nested.changes);
                    counts.closing_rollouts += u64::from(trial.nested.rollouts);
                    completed[active[slot % active.len()]] |= trial.rank.is_some();
                    counts.rollouts += u64::from(trial.started) + u64::from(trial.nested.rollouts);
                    counts.failures += u64::from(trial.failed);
                    counts.terminals += u64::from(trial.rank.is_some());
                    counts.steps += u64::from(trial.steps) + u64::from(trial.nested.steps);
                }
                for (row, ranks) in scores.chunks_exact(active.len()).enumerate() {
                    let w = &mut bank[cursor + row];
                    for (i, &a) in active.iter().enumerate() {
                        let Some(x) = ranks[i] else { continue; };
                        for (j, &b) in active[..i].iter().enumerate() {
                            let Some(y) = ranks[j] else { continue; };
                            w.compared = true;
                            let p = &mut w.pairs[pair_slot(a, b)];
                            if a < b { p.add(x, y); } else { p.add(y, x); }
                        }
                    }
                }
                let top = leader(&active, &bank, &priors, price_prior.as_ref());
                active.retain(|&a| a == top || !edge(&bank, top, a).separated(min_worlds));
                if active.len() == 1 { early = true; break; }
                cursor += rows;
                if cursor == nw { cursor = 0; pass += 1; }
                wave += 1;
                // First secure actual paired evidence. Distill independent synthetic
                // teachers only with spare time; their best scores never enter a duel.
                let now = Instant::now();
                let remain = rollout_end.saturating_duration_since(now);
                if !train_timing && (!late || fit.is_none()) && wave == 1 && remain >= Duration::from_millis(12) && base.turn < base.limit_turn {
                    let train_until = now + remain / if nn.is_some() { 8 } else { 4 };
                    let teachers = workers.min(12);
                    for _ in 0..teachers {
                        let board = Box::new(public_draw(base, &mut rng));
                        tx.send(Job::Teach { board, tape: sample_u32(&mut rng), until: train_until }).unwrap();
                    }
                    let warm = Arc::make_mut(&mut policy);
                    for _ in 0..teachers {
                        let Answer::Teach(seq, stats) = answers.recv().unwrap() else { unreachable!() };
                        counts.steps += stats.steps;
                        counts.pilot_rollouts += stats.rollouts;
                        counts.rollouts += stats.rollouts;
                        if !seq.is_empty() { adapt(warm, &seq, 1.6 / (teachers as f32).sqrt()); }
                    }
                }
            }
            if replan {
                let top = leader(&active, &bank, &priors, price_prior.as_ref());
                second = lookahead::compare(base, &actions, top, &bank, nw, workers, sample_u32(&mut rng), until,
                    &portfolio, &sequences, &policy, &tx, &answers);
            } else if refine_roots {
                let top = leader(&active, &bank, &priors, price_prior.as_ref());
                if let Some(g) = nn.filter(|g| late && g.prior.is_none() && g.advisor.is_none() && g.priority.is_none() && workers >= 4) {
                    graph = contingent::compare(base,&actions,top,&bank,g,workers,sample_u32(&mut rng),until,&tx,&answers);
                }
                if graph.rules == 0 && !early {
                    refinement = refine::select(base, &actions, top, &bank, &active, &mut rng, nw, workers, until, &tx, &answers);
                }
            }
            drop(tx);
        });
    }
    // If every pair was interrupted or invalid, do not prefer a root whose
    // simulation always failed to one with at least one executable terminal line.
    if !bank.iter().any(|w| w.compared) && completed.iter().any(|&ok| ok) {
        active.retain(|&a| completed[a]);
    }
    let rollout_choice = leader(&active, &bank, &priors, price_prior.as_ref());
    let ordinary = graph.chosen.or(second.chosen).or(refinement.chosen).unwrap_or(rollout_choice);
    let mut chosen = ordinary;
    let mut contest = continuation_duel::Outcome::default();
    let mut stored = 0;
    if let (Some(p),Some(g)) = (pending.as_deref_mut(),nn) {
        let mut elected = commitment::Suffix::from_line(g.vocab,base,sequences.line(ordinary));
        if let Some(past) = received.candidate {
            let end = (Instant::now() + reserve).min(ordinary_deadline);
            contest = continuation_duel::price(base,&actions,(ordinary,elected),past,g,stream(seed,0xd2f4_59c7),workers,end);
            if contest.accepted { (chosen,elected) = past; }
        }
        stored = p.store(if actions[chosen] == -1 { Default::default() } else { elected });
    }
    let option_chosen = chosen;
    let mut comparison = Vec::with_capacity(na - 1);
    for (i, &other) in actions.iter().enumerate() {
        if i == chosen { continue; }
        let e = edge(&bank, chosen, i);
        let gain = if e.worlds == 0 { Cell::Null } else { data!(e.mean) };
        let error = if e.worlds < 2 { Cell::Null } else { data!(e.se()) };
        comparison.push(data!({"against":other,"pairedWorlds":e.worlds,"pairedSamples":e.samples,
            "meanGain":gain,"standardError":error,"wins":e.wins,"losses":e.losses}));
    }
    let compared = bank.iter().filter(|w| w.compared).count();
    let challenger = received.candidate.map_or(Cell::Null, |(a,_)| data!(actions[a]));
    let option_gain = if contest.pairs > 0 { data!(contest.gain) } else { Cell::Null };
    let option_se = if contest.pairs > 1 { data!(contest.se) } else { Cell::Null };
    let result = data!({"action":actions[chosen],"mode":"public-tree","rollouts":counts.rollouts + refinement.rollouts + second.rollouts + graph.rollouts + contest.rollouts,
        "steps":counts.steps + second.steps + graph.steps + contest.steps,"worlds":compared,
        "earlyStop":early && chosen == rollout_choice && !contest.accepted,"sampledWorlds":bank.len(),
        "optionReceive":received.status,"optionChallenger":challenger,"optionOrdinary":actions[ordinary],"optionStored":stored,
        "optionAgreement":contest.agreement,"optionAccepted":contest.accepted,"optionRootChange":option_chosen != ordinary,
        "optionPairs":contest.pairs,"optionSuffixPairs":contest.suffix_pairs,"optionRollouts":contest.rollouts,
        "optionGain":option_gain,"optionSE":option_se,
        "graphVisits":graph.visits,"graphContexts":graph.contexts,"graphRetained":graph.retained,"graphPriced":graph.priced,"graphRules":graph.rules,
        "graphEvalWorlds":graph.eval_worlds,"graphHeldoutHits":graph.hits,"graphHeldoutChanges":graph.changes,
        "graphOverrides":graph.chosen.is_some(),"graphRollouts":graph.rollouts,
        "rolloutChoice":actions[rollout_choice],"routePairs":refinement.worlds,"routeRollouts":refinement.rollouts,
        "timingStyles":portfolio.labels(),"timingWorlds":portfolio.worlds,"timingPilotTrials":portfolio.trials,
        "prefixCandidates":sequences.candidates,"prefixSelected":sequences.selected,"prefixPilotRows":sequences.paired_rows,
        "prefixPilotTrials":sequences.trials,"prefixHeldoutSteps":counts.prefix_steps,
        "advisedHeldoutSteps":counts.advice_steps,
        "priorityHeldoutChanges":counts.priority_changes,
        "cardWindowRootArms":window_root_arms,"cardWindowRaceMenus":counts.window_eligible,
        "stoppingHeldoutChanges":counts.stopping_changes,
        "agendaRaceChanges":counts.calendar_changes,
        "cascadeRaceCalls":counts.cascade_calls,"cascadeRaceTeacher":counts.cascade_teacher,
        "closingForks":counts.closing_forks,"closingChanges":counts.closing_changes,"closingRollouts":counts.closing_rollouts,
        "calibratedRacing":price_prior.is_some(),"worldCap":nw,
        "nextHandPairs":second.worlds,"nextHandForks":second.forks,"nextHandChanges":second.changes,
        "nextHandOverrides":second.chosen.is_some(),"nextHandRollouts":second.rollouts,
        "terminalRollouts":counts.terminals,"pilotRollouts":counts.pilot_rollouts,
        "failedRollouts":counts.failures,"fallback":na > 1 && compared == 0,
        "paired":Cell::array(comparison),"elapsedMs":start.elapsed().as_secs_f64() * 1000.0});
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_prior_prices_noisy_pairs_but_not_a_certain_observed_return() {
        let p = MarginPrior::new(&[0.0, -0.1], crate::nn::ReturnPrior { slope: 2.2, error: 0.118 });
        let edge = |a, b| {
            let mut e = Edge::default();
            for gain in [a,b] { e.push(WorldPair { gain, scale:1000.0, n:1, preference:0 }, 1.0); }
            e
        };
        assert_eq!(p.points(edge(-50.0, -50.0), 0, 1), -50.0);
        let lifted = p.points(edge(-250.0, 270.0), 0, 1);
        assert!(lifted > 10.0 && lifted < 110.0);
        assert_eq!(p.points(edge(250.0, -270.0), 1, 0), -lifted);
    }

    fn last_turn() -> Engine {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["gain"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamAggressive","effectValue1":75,"effectCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut b = Engine::empty(Arc::new(master), &mut data!({}));
        b.turn = 1;
        b.limit_turn = 1;
        b.drinks.push(Drink::new(data!("juice")).unwrap());
        b
    }

    #[test]
    fn duplicate_drink_slots_and_id_commands_spend_one_live_copy() {
        let mut b = last_turn();
        b.drinks.extend([Drink::new(data!("juice")).unwrap(), Drink::new(data!("juice")).unwrap()]);
        b.step(-3).unwrap();
        assert_eq!(b.drinks.iter().map(|d| d.uses).collect::<Vec<_>>(), [1, 0, 1]);
        assert!(b.step(-3).is_err()); // spent slot, despite two live namesakes
        for remaining in [[0, 0, 1], [0, 0, 0]] {
            b.apply_command(&data!({"op":"drink","id":"juice"})).unwrap();
            assert_eq!(b.drinks.iter().map(|d| d.uses).collect::<Vec<_>>(), remaining);
        }
        assert!(b.use_drink("juice").is_err());
        assert_eq!(b.score_of(), 3 * 75);
    }

    #[test]
    fn public_tree_prices_irreversible_pass_at_terminal_score() {
        let b = last_turn();
        let d = choose(&b, &[-1, -2], 19, 1000, 1, 2, None, None).unwrap();
        assert_eq!(n(&d["action"]), -2);
        let p = &arr(&d["paired"])[0];
        assert_eq!(n(&p["against"]), -1);
        assert_eq!(n(&p["meanGain"]), 75);
        assert_eq!(n(&d["worlds"]), 2);
        assert!(!crate::b(&d["earlyStop"]));
        assert_eq!(b.drinks[0].uses, 1);
    }

    #[test]
    fn public_tree_obeys_ui_filter_without_inventing_evidence() {
        let b = last_turn();
        let only = choose(&b, &[-1], 4, 1, 0, 0, None, None).unwrap();
        assert_eq!(n(&only["action"]), -1);
        assert_eq!(n(&only["rollouts"]), 0);
        let none = choose(&b, &[-1, -2], 4, 0, 0, 0, None, None).unwrap();
        assert_eq!(n(&none["worlds"]), 0);
        assert!(crate::b(&none["fallback"]));
        assert!(arr(&none["paired"])[0]["meanGain"].is_null());
        assert!(choose(&b, &[], 4, 0, 1, 1, None, None).is_err());
    }

    #[test]
    fn public_tree_failed_arm_is_not_a_zero_score_comparison() {
        let d = choose(&last_turn(), &[-9, -1], 7, 1000, 1, 1, None, None).unwrap();
        assert_eq!(n(&d["action"]), -1);
        assert_eq!(n(&d["worlds"]), 0);
        assert!(n(&d["failedRollouts"]) > 0);
        assert!(arr(&d["paired"])[0]["meanGain"].is_null());
    }
}
