//! Price exercising the last bottle once per public turn on a synthetic wait path.
//! Only terminal payoffs leave the worker; the hypothetical suffix never chooses a move.
use super::*;
use super::stopping::{Node, Path};

const PATHS: usize = 96;

#[derive(Default)]
pub(super) struct Batch {
    pub(super) paths: Vec<Path>,
    pub(super) rollouts: u32,
    pub(super) steps: u32,
    pub(super) opportunities: u32,
}


#[allow(clippy::too_many_arguments)]
fn collect(base: &Engine, root: &[i32], g: &NnGuidance<'_>, target: u16, deal: u32, mut tape: u32,
           policy: &PolicyMap, timing: &ResourceTiming, until: Instant, ws: &mut Scratch, work: &mut Batch) -> Option<Path> {
    let mut b = afterstate::public_probe(base, deal);
    b.select_live = true;
    LIVE_SELECT.with(|slot| slot.replace(Some(LiveSelectCtx {
        policy_ptr: policy, prng: sample_u32(&mut tape), seq: Vec::new(), recorded: Vec::new(),
    })));
    let _guard = LiveSelectGuard;
    let mut nodes: Vec<Node> = Vec::new();
    ws.actions.clear();
    ws.actions.extend_from_slice(root);
    work.rollouts += 1;
    for step in 0..160 {
        if Instant::now() >= until { return None; }
        if step != 0 { legal_actions_into(&mut b, &mut ws.actions); }
        let legal = &ws.actions;
        let mut action = legal[0];
        if legal.len() == 1 {
            // The external UI can filter out all alternatives. A forced use of
            // the target is not a valid observation of its never-exercise value.
            if action < -1 && b.drinks.get((-2_i64 - i64::from(action)) as usize).is_some_and(|d| g.vocab.drink_idx(d.id()) == target && d.uses == 1)
                && b.drinks.iter().filter(|d| d.uses > 0).count() == 1 { return None; }
        } else {
            let raw = g.net.action_scores(g.vocab, &mut b, legal, g.val_weight, g.pol_weight, &mut ws.nn);
            let bids = if let Some(p) = g.priority {
                ws.weights.clear();
                ws.weights.extend_from_slice(raw);
                p.apply(g.vocab, &b, legal, &mut ws.weights);
                &ws.weights[..]
            } else { raw };
            if !bids.iter().all(|s| s.is_finite()) { return None; }
            action = timing.select(&b, legal, bids, TimingStyle::Network);
            if let Some((drink, other)) = stopping::options(g.vocab, &b, legal, bids, target) {
                let exercise = legal[drink];
                let nominal = action == exercise;
                action = legal[other]; // Also suppress repeat opportunities in the same turn.
                if nodes.last().is_none_or(|n| n.turn != b.turn) {
                    let x = stopping::features(&b, legal, bids, drink, other);
                    let cursor = LIVE_SELECT.with(|slot| slot.borrow().as_ref().unwrap().prng);
                    let trial = {
                        let _restore = lookahead::RestoreSampler::suspend();
                        terminal_from_select(&b, exercise, tape, cursor, policy, Some(until),
                                             Some((g, TimingStyle::Network)), timing, Default::default(), ws)
                    };
                    work.rollouts += u32::from(trial.started);
                    work.steps += trial.steps;
                    let payoff = trial.rank?.score;
                    work.opportunities += 1;
                    nodes.push(Node { turn: b.turn, x, nominal, exercise: payoff });
                }
            }
        }
        if Instant::now() >= until { return None; }
        b.step(action).ok()?;
        work.steps += 1;
        if b.is_finished() {
            return (!nodes.is_empty()).then(|| Path { nodes, never: b.score_of() });
        }
        if b.select_fired {
            b.select_fired = false;
            LIVE_SELECT.with(|slot| {
                if let Some(ctx) = slot.borrow_mut().as_mut() { ctx.seq.clear(); ctx.recorded.clear(); }
            });
        }
    }
    None // A truncated wait prefix is not a realized never-exercise outcome.
}

pub(super) fn sample(base: &Engine, legal: &[i32], g: &NnGuidance<'_>, target: u16, seed: u32, until: Instant, workers: usize) -> Batch {
    let mut result = Batch::default();
    if legal.is_empty() || base.is_finished() || target == 0 || usize::from(target) >= g.vocab.n_drinks || Instant::now() >= until { return result; }
    let bare = NnGuidance { advisor: None, ..*g };
    let policy = PolicyMap::default();
    let timing = ResourceTiming::default();
    let workers = workers.clamp(1, 32);
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(workers);
        for lane in 0..workers {
            let (g, policy, timing) = (&bare, &policy, &timing);
            joins.push(scope.spawn(move || {
                let mut work = Batch::default();
                let mut scratch = Scratch::default();
                for i in PATHS * lane / workers..PATHS * (lane + 1) / workers {
                    if Instant::now() >= until { break; }
                    let tag = 2 * i as u32;
                    if let Some(path) = collect(base, legal, g, target, stream(seed, tag), stream(seed, tag + 1),
                                                policy, timing, until, &mut scratch, &mut work) {
                        work.paths.push(path);
                    }
                }
                work
            }));
        }
        // Path order is fixed by item ID, never the ordering of completed suffixes.
        for join in joins {
            let mut batch = join.join().unwrap();
            result.paths.append(&mut batch.paths);
            result.rollouts += batch.rollouts;
            result.steps += batch.steps;
            result.opportunities += batch.opportunities;
        }
    });
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exercised_suffix_cannot_consume_wait_select_cursor_or_history() {
        let policy = PolicyMap::default();
        LIVE_SELECT.with(|slot| {
            slot.replace(Some(LiveSelectCtx { policy_ptr: &policy, prng: 7, seq: Vec::new(), recorded: vec![vec![2]] }));
            let _outer = LiveSelectGuard;
            {
                let _restore = lookahead::RestoreSampler::suspend();
                assert!(slot.borrow().is_none());
                slot.replace(Some(LiveSelectCtx { policy_ptr: &policy, prng: 7, seq: Vec::new(), recorded: Vec::new() }));
                let _inner = LiveSelectGuard;
                sample_u32(&mut slot.borrow_mut().as_mut().unwrap().prng);
            }
            let outer = slot.borrow();
            let ctx = outer.as_ref().unwrap();
            assert_eq!(ctx.prng, 7);
            assert_eq!(ctx.recorded, [vec![2]]);
        });
    }
}
