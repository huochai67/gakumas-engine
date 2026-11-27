//! A training example prices a choice, not a trajectory. Pick the decision on a
//! synthetic roll-in, then discard its future before evaluating any of the arms.
use super::*;
use super::branch_policy::{Evidence, Program, Trainer};
use crate::nn::PolicyWorkspace;

const ITEMS: usize = 192;
const WORLDS: usize = 6;

#[derive(Default)]
pub(super) struct Learned {
    pub(super) program: Program,
    pub(super) states: u32,
    pub(super) pairs: u32,
    pub(super) rollouts: u32,
    pub(super) steps: u32,
}

#[derive(Default)]
struct Work {
    // Count started work even if a later arm or a deadline invalidates its row.
    // Only jointly complete rows can contribute to the fit.
    rollouts: u32,
    steps: u32,
}


fn target_turn(turn: i32, end: i32, band: usize, draw: u32) -> i32 {
    let n = (i64::from(end) - i64::from(turn)).max(0) as u64 + 1;
    let lo = n * band as u64 / 3;
    let hi = n * (band + 1) as u64 / 3;
    let offset = lo + ((u64::from(draw) * (hi - lo).max(1)) >> 32);
    (i64::from(turn) + offset as i64) as i32
}

#[allow(clippy::too_many_arguments)]
fn roll_in(base: &Engine, root: &[i32], g: &NnGuidance<'_>, item: usize, seed: u32,
        until: Instant, policy: &PolicyMap, timing: &ResourceTiming, actions: &mut Vec<i32>,
        nn: &mut PolicyWorkspace, work: &mut Work) -> Option<Engine> {
    let mut b = afterstate::public_probe(base, stream(seed, 1));
    let target = if item == 0 { base.turn } else {
        target_turn(base.turn, base.limit_turn, item % 3, stream(seed, 2))
    };
    // Sometimes take a later decision in the hand. Both the band and the skip
    // were assigned before play, not chosen from the game's return or draws.
    let mut skip = item != 0 && stream(seed, 3) & 3 == 0;
    let mut exploration = stream(seed, 4);
    b.select_live = true;
    LIVE_SELECT.with(|slot| { slot.replace(Some(LiveSelectCtx {
        policy_ptr: policy, prng: stream(seed, 5), seq: Vec::new(), recorded: Vec::new(),
    })); });
    let _guard = LiveSelectGuard;
    for step in 0..160 {
        if b.is_finished() || Instant::now() >= until { break; }
        if step == 0 {
            actions.clear();
            actions.extend_from_slice(root);
        } else {
            legal_actions_into(&mut b, actions);
        }
        if b.turn >= target && (step != 0 || item == 0) && actions.len() >= 2 && actions.iter().any(|&a| a >= 0) {
            if !skip {
                // Hand/piles, resources, history and current turn survive. No
                // consumer (including Trainer) gets the roll-in's upcoming deal.
                return Some(afterstate::public_probe(&b, stream(seed, 6)));
            }
            skip = false;
        }
        let a = if actions.len() == 1 { actions[0] }
            else if sample_u32(&mut exploration) & 7 == 0 {
                let i = (u64::from(sample_u32(&mut exploration)) * actions.len() as u64) >> 32;
                actions[i as usize]
            } else {
                let bids = g.net.action_scores(g.vocab, &mut b, actions, g.val_weight, g.pol_weight, nn);
                timing.select(&b, actions, bids, TimingStyle::Network)
            };
        b.step(a).ok()?;
        work.steps += 1;
        if b.select_fired {
            b.select_fired = false;
            LIVE_SELECT.with(|slot| {
                if let Some(c) = slot.borrow_mut().as_mut() { c.seq.clear(); c.recorded.clear(); }
            });
        }
    }
    None
}

fn class(a: i32) -> u8 { if a >= 0 { 0 } else if a == -1 { 1 } else { 2 } }

// Indices into this exact legal list. Stable ties agree with Network's first
// maximum. Don't spend a third arm on another slot of an already tested class.
fn menu(legal: &[i32], bids: &[f32], contrast: bool) -> ([usize; 3], usize) {
    let mut arms = [0; 3];
    let mut n = 0;
    while n < if contrast { 3 } else { 2 } {
        let mut best = None;
        for (i, &b) in bids.iter().enumerate() {
            if !b.is_finite() || arms[..n].iter().any(|&j| legal[i] == legal[j]
                    || n == 2 && class(legal[i]) == class(legal[j])) { continue; }
            if best.is_none_or(|j: usize| b > bids[j]) { best = Some(i); }
        }
        let Some(i) = best else { break; };
        arms[n] = i;
        n += 1;
    }
    (arms, n)
}

fn add_row(row: &[Option<LineRank>], edges: &mut [Edge; 2]) -> bool {
    if row.iter().any(Option::is_none) { return false; }
    for (edge, &rival) in edges.iter_mut().zip(&row[1..]) {
        let mut pair = WorldPair::default();
        pair.add(rival.unwrap(), row[0].unwrap());
        edge.push(pair, 1.0);
    }
    true
}

fn fractions(e: Edge) -> Option<(f64, f64)> {
    if e.worlds < 4 { return None; }
    let scale = (e.scale / f64::from(e.worlds)).max(1.0);
    Some((e.mean / scale, e.se() / scale))
}


#[allow(clippy::too_many_arguments)]
fn visit(base: &Engine, root: &[i32], g: &NnGuidance<'_>, item: usize, seed: u32, until: Instant,
        policy: &PolicyMap, timing: &ResourceTiming, actions: &mut Vec<i32>, nn: &mut PolicyWorkspace,
        scratch: &mut Scratch, work: &mut Work) -> Option<[Option<Evidence>; 2]> {
    let mut b = roll_in(base, root, g, item, seed, until, policy, timing, actions, nn, work)?;
    let slope = g.prior?.slope;
    // The roll-in's Select guard is gone before terminal installs its own.
    let bids = g.net.action_scores(g.vocab, &mut b, actions, g.val_weight, g.pol_weight, nn);
    let (arms, n) = menu(actions, bids, stream(seed, 7) & 3 == 0);
    if n < 2 { return None; }
    let mut edges = [Edge::default(); 2];
    for w in 0..WORLDS as u32 {
        if Instant::now() >= until { break; }
        let world = afterstate::public_probe(&b, stream(seed, 8 + 2*w));
        let tape = stream(seed, 9 + 2*w);
        let mut row = [None; 3];
        for (&i, slot) in arms[..n].iter().zip(&mut row) {
            let t = terminal(&world, actions[i], tape, policy, Some(until), Some((g, TimingStyle::Network)),
                timing, Default::default(), scratch);
            work.rollouts += u32::from(t.started);
            work.steps += t.steps;
            *slot = t.rank;
            if slot.is_none() { break; }
        }
        if Instant::now() >= until { break; }
        add_row(&row[..n], &mut edges);
    }
    if edges[0].worlds < 4 { return None; }
    Some(std::array::from_fn(|j| {
        let (gain, se) = fractions(edges[j])?;
        let (a, z) = (arms[j+1], arms[0]);
        Evidence::for_pair(g.vocab, &b, actions[a], actions[z], f64::from(bids[a]) - f64::from(bids[z]), gain, se, slope)
    }))
}

pub(super) fn learn(base: &Engine, legal: &[i32], g: &NnGuidance<'_>, seed: u32, until: Instant, workers: usize) -> Learned {
    let mut result = Learned::default();
    if legal.is_empty() || base.is_finished() || g.prior.is_none() || Instant::now() >= until { return result; }
    let bare = NnGuidance { priority: None, advisor: None, ..*g };
    let policy = PolicyMap::default();
    let timing = ResourceTiming::default();
    let workers = workers.clamp(1, 32);
    let mut trainer = Trainer::default();
    std::thread::scope(|scope| {
        let mut lanes = Vec::with_capacity(workers);
        let mut joins = Vec::with_capacity(workers);
        for lane in 0..workers {
            let (tx, rx) = mpsc::channel();
            lanes.push(rx);
            let (g, policy, timing) = (&bare, &policy, &timing);
            joins.push(scope.spawn(move || {
                let mut actions = Vec::new();
                let mut nn = PolicyWorkspace::default();
                let mut scratch = Scratch::default();
                let mut work = Work::default();
                for item in (lane..ITEMS).step_by(workers) {
                    if Instant::now() >= until { break; }
                    let ex = visit(base, legal, g, item, stream(seed, item as u32), until, policy, timing,
                        &mut actions, &mut nn, &mut scratch, &mut work);
                    tx.send(ex).unwrap();
                }
                work
            }));
        }
        // Lanes run freely, but a fixed item order trains the program even if a
        // different worker finishes first. Only the wall-clock cutoff is variable.
        for item in 0..ITEMS {
            if let Ok(Some(rows)) = lanes[item % workers].recv() {
                result.states += u32::from(rows.iter().any(Option::is_some));
                for row in rows.into_iter().flatten() {
                    trainer.add(row);
                    result.pairs += 1;
                }
            }
        }
        for h in joins {
            let w = h.join().unwrap();
            result.rollouts += w.rollouts;
            result.steps += w.steps;
        }
    });
    result.program = trainer.finish();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_third_arm_does_not_price_the_first_pair() {
        let rank = |score| Some(LineRank { score, ..LineRank::MIN });
        let mut edges = [Edge::default(); 2];
        assert!(!add_row(&[rank(100), rank(1000), None], &mut edges));
        for (i, (other, rival)) in [(10, 20), (220, 200), (10, 20), (220, 200)].into_iter().enumerate() {
            assert!(add_row(&[rank(other), rank(rival), rank(other)], &mut edges));
            if i < 3 { assert!(fractions(edges[0]).is_none()); }
        }
        let (gain, se) = fractions(edges[0]).unwrap();
        assert!((gain + 5.0 / 120.0).abs() < 1e-12);
        assert!((se - 75.0_f64.sqrt() / 120.0).abs() < 1e-12);
        assert_eq!(fractions(edges[1]), Some((0.0, 0.0)));
    }

    #[test]
    fn first_wave_covers_remaining_turn_bands() {
        for band in 0..3 {
            assert_eq!(target_turn(4, 12, band, 0), 4 + 3 * band as i32);
            assert_eq!(target_turn(4, 12, band, u32::MAX), 6 + 3 * band as i32);
            assert_eq!(target_turn(4, 4, band, u32::MAX), 4);
        }
    }
}
