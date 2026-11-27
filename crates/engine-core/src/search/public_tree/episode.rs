//! Qualify an executable, episode-local policy on independent whole games.
//! Training scores and the roll-in futures never enter a root valuation.
use super::*;
use super::branch_policy::Program;

#[derive(Default)]
pub struct Fit {
    pub policy: Option<Program>,
    pub states: u32,
    pub pairs: u32,
    pub paths: usize,
    pub opportunities: u32,
    pub priced_exercises: u32,
    pub training_rollouts: u32,
    pub test_worlds: u32,
    pub changes: u32,
    pub rollouts: u32,
    pub steps: u32,
    pub relative_gain: f64,
    pub relative_se: f64,
}

#[derive(Default)]
struct Heldout {
    deal: u32,
    tape: u32,
    pair: WorldPair,
    changes: u32,
    rollouts: u32,
    steps: u32,
}

fn qualifies(e: Edge, responsive: u32) -> bool {
    e.worlds >= 16 && responsive >= 3 && e.mean - e.se() > 0.01 * (e.scale / f64::from(e.worlds)).max(1.0)
}

pub fn last_drink(v: &crate::nn::NnVocab, base: &Engine, legal: &[i32]) -> Option<u16> {
    let (i, face) = stopping::sole(v,base)?;
    legal.contains(&(-2-i as i32)).then_some(face)
}

pub(super) fn exercise_action(rule: &stopping::Rule, v: &crate::nn::NnVocab, b: &Engine, legal: &[i32],
        scores: &[f32], nominal: i32, checked_turn: &mut i32) -> i32 {
    let Some((d, a)) = stopping::options(v,b,legal,scores,rule.target()) else { return nominal; };
    let use_now = if *checked_turn == b.turn { false } else {
        *checked_turn = b.turn;
        let x = stopping::features(b,legal,scores,d,a);
        rule.bid(b.turn,&x).map_or(nominal == legal[d], |gain| gain > 0.)
    };
    if use_now { legal[d] } else if nominal == legal[d] { legal[a] } else { nominal }
}

/// Train at the first eligible public screen or when just one use remains.
pub fn fit(base: &Engine, legal: &[i32], g: &NnGuidance<'_>, target: Option<u16>, seed: u32, budget_ms: u64, workers: usize) -> Fit {
    let start = Instant::now();
    let mut result = Fit::default();
    if workers < 4 || budget_ms < 80 || legal.len() < 2 || g.prior.is_none() || base.limit_turn - base.turn < 3 { return result; }
    let duration = Duration::from_millis(budget_ms.min(440));
    let until = start + duration;
    let workers = workers.min(32);
    // Independent planner-local streams chosen before training, unaffected by
    // how many examples finish or which hypotheses look promising.
    let train_seed = stream(seed, 0x12c4);
    let heldout_seed = stream(seed, 0x72bd);
    let train_until = start + duration.mul_f64(0.68);
    let program = if let Some(target) = target {
        let batch = exercise::sample(base, legal, g, target, train_seed, train_until, workers);
        result.paths = batch.paths.len();
        result.opportunities = batch.paths.iter().map(|path| path.nodes.len() as u32).sum();
        result.priced_exercises = batch.opportunities;
        result.training_rollouts = batch.rollouts;
        result.steps = batch.steps;
        result.rollouts = batch.rollouts;
        let Some(rule) = stopping::fit(&batch.paths, target) else { return result; };
        let mut p = g.priority.cloned().unwrap_or_default();
        p.stop = Some(rule);
        p
    } else {
        let learned = branch_train::learn(base, legal, g, train_seed, train_until, workers);
        result.states = learned.states;
        result.pairs = learned.pairs;
        result.training_rollouts = learned.rollouts;
        result.rollouts = learned.rollouts;
        result.steps = learned.steps;
        learned.program
    };
    if program.is_empty() || Instant::now() >= until { return result; }
    let bare = NnGuidance { priority: if target.is_some() { g.priority } else { None }, advisor: None, ..*g };
    let guided = NnGuidance { priority: Some(&program), ..bare };
    let timing = ResourceTiming::default();
    let mut ws = crate::nn::PolicyWorkspace::default();
    let scores = g.net.action_scores(g.vocab, &mut base.clone(), legal, g.val_weight, g.pol_weight, &mut ws);
    let mut adjusted = scores.to_vec();
    if let Some(p) = bare.priority { p.apply(g.vocab, base, legal, &mut adjusted); }
    let base_root = timing.select(base, legal, &adjusted, TimingStyle::Network);
    let learned_root = if let Some(rule) = program.stop.as_ref() {
        let mut checked_turn = i32::MIN;
        exercise_action(rule,g.vocab,base,legal,&adjusted,base_root,&mut checked_turn)
    } else {
        program.apply(g.vocab, base, legal, &mut adjusted);
        timing.select(base, legal, &adjusted, TimingStyle::Network)
    };
    let policy = PolicyMap::default();
    let mut rows: Vec<_> = (0..48).map(|i| Heldout { deal: stream(heldout_seed, 2*i), tape: stream(heldout_seed, 2*i+1),
        ..Heldout::default() }).collect();
    let width = rows.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for chunk in rows.chunks_mut(width) {
            let (guided, bare, timing, policy) = (&guided, &bare, &timing, &policy);
            scope.spawn(move || {
                let mut ws = Scratch::default();
                for r in chunk {
                    if Instant::now() >= until { break; }
                    let world = afterstate::public_probe(base, r.deal);
                    let x = terminal(&world, learned_root, r.tape, policy, Some(until), Some((guided, TimingStyle::Network)),
                        timing, Default::default(), &mut ws);
                    r.rollouts = u32::from(x.started);
                    r.steps = x.steps;
                    let Some(xr) = x.rank else { continue; };
                    let changes = (if target.is_some() { x.stopping_changes } else { x.priority_changes })
                        + u32::from(learned_root != base_root);
                    let yr = if changes == 0 { xr } else {
                        let y = terminal(&world, base_root, r.tape, policy, Some(until), Some((bare, TimingStyle::Network)),
                            timing, Default::default(), &mut ws);
                        r.rollouts += u32::from(y.started);
                        r.steps += y.steps;
                        let Some(yr) = y.rank else { continue; };
                        yr
                    };
                    r.pair.add(xr, yr);
                    r.changes = changes;
                }
            });
        }
    });
    let mut e = Edge::default();
    let mut responsive = 0;
    for r in rows {
        result.rollouts += r.rollouts;
        result.steps += r.steps;
        result.changes += r.changes;
        responsive += u32::from(r.changes != 0);
        e.push(r.pair, 1.);
    }
    result.test_worlds = e.worlds;
    if e.worlds >= 2 {
        let scale = (e.scale / f64::from(e.worlds)).max(1.);
        result.relative_gain = e.mean / scale;
        result.relative_se = e.se() / scale;
    }
    if qualifies(e, responsive) { result.policy = Some(program); }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn qualification_rejects_a_jackpot_and_unexecuted_training() {
        let mut e = Edge::default();
        for k in 0..32 { e.push(WorldPair { gain:if k == 0 { 900. } else { -10. }, scale:1000., n:1, preference:0 },1.); }
        assert!(!qualifies(e,32));
        let mut e = Edge::default();
        for _ in 0..32 { e.push(WorldPair { gain:40., scale:1000., n:1, preference:0 },1.); }
        assert!(!qualifies(e,2));
        assert!(qualifies(e,32));
    }
}
