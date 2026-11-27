//! Count public menus, never trajectory returns. The root is a UI action code;
//! ply zero starts at the first decision *after* successfully taking that code.
use super::graph::{self, Key, H};
use super::super::{afterstate::public_probe, legal_actions_into, lookahead::RestoreSampler,
    sample_u32, stream, Engine, LiveSelectCtx, LiveSelectGuard, NnGuidance, PolicyMap, LIVE_SELECT};
use crate::nn::PolicyWorkspace;
use std::collections::HashMap;
use std::time::{Duration, Instant};

const DEALS: usize = 16;
const MAX_PATHS: usize = 192;
const KEEP: usize = 6; // board representatives per ply; the other groups need just a count

pub(super) struct Node {
    pub(super) ply: u8,
    pub(super) k: Key,
    pub(super) visits: u32,
    pub(super) board: Engine,
}

#[derive(Default)]
pub(super) struct Reach {
    pub(super) nodes: Vec<Node>,
    pub(super) visits: u32,
    pub(super) distinct: usize,
    pub(super) steps: u32,
}

struct Index {
    counts: HashMap<(u8, Key), u32>,
    kept: [usize; H as usize],
    probe_tape: u32,
}

impl Index {
    fn visit(&mut self, reach: &mut Reach, ply: u8, k: Key, b: &Engine) {
        reach.visits += 1;
        let count = self.counts.entry((ply, k)).or_default();
        *count += 1;
        if *count > 1 {
            if let Some(node) = reach.nodes.iter_mut().find(|n| n.ply == ply && n.k == k) {
                node.visits = *count;
                return;
            }
        }
        let kept = &mut self.kept[usize::from(ply)];
        let slot = if *kept < KEEP {
            *kept += 1;
            None
        } else {
            // All retained nodes have at least one visit. An initially rare key
            // can still displace one later, with its exact count (no pseudovisits).
            if *count == 1 { return; }
            let (i, weakest) = reach.nodes.iter().enumerate().filter(|(_, n)| n.ply == ply)
                .min_by_key(|(_, n)| n.visits).unwrap();
            if *count <= weakest.visits { return; }
            Some(i)
        };
        let node = Node { ply, k, visits: *count, board: public_probe(b, sample_u32(&mut self.probe_tape)) };
        if let Some(i) = slot { reach.nodes[i] = node; } else { reach.nodes.push(node); }
    }
}

// Legal lists from the engine contain distinct codes. Stable first maximum,
// except for designated exploration steps which use the stable runner-up.
fn roll_action(legal: &[i32], scores: &[f32], explore: bool) -> Option<i32> {
    let mut best = 0;
    let mut second = None;
    for (i, &v) in scores.iter().enumerate() {
        if !v.is_finite() { return None; }
        if i == 0 { continue; }
        if v > scores[best] {
            second = Some(best);
            best = i;
        } else if explore && second.is_none_or(|j: usize| v > scores[j]) {
            second = Some(i);
        }
    }
    Some(legal[if explore { second.unwrap_or(best) } else { best }])
}

pub(super) fn collect(base: &Engine, roots: &[i32], g: &NnGuidance<'_>, seed: u32, until: Instant) -> Reach {
    let mut reach = Reach::default();
    let now = Instant::now();
    if roots.is_empty() || base.is_finished() || base.has_selector() || base.audit || now >= until { return reach; }
    let until = until.min(now + Duration::from_millis(12));
    let deals = DEALS.min(MAX_PATHS / roots.len());
    if deals == 0 { return reach; } // Not a shortlist; don't favor a prefix of its arms.
    reach.nodes.reserve(usize::from(H) * KEEP.min(roots.len() * deals));
    let mut index = Index { counts: HashMap::with_capacity(usize::from(H) * roots.len() * deals),
        kept: [0; H as usize], probe_tape: stream(seed, 0x5f8a_e639) };
    let mut actions = Vec::new();
    let mut nn = PolicyWorkspace::default();
    let policy = PolicyMap::default();
    let _restore = RestoreSampler::suspend();
    'deals: for d in 0..deals {
        if Instant::now() >= until { break; }
        let draw = stream(seed, d as u32 + 1);
        let mut world = Some(public_probe(base, draw));
        let start = d % roots.len();
        for (arm, &root) in roots[start..].iter().chain(&roots[..start]).enumerate() {
            if Instant::now() >= until { break 'deals; }
            let mut b = if arm + 1 == roots.len() { world.take().unwrap() } else { world.as_ref().unwrap().clone() };
            b.select_live = true;
            LIVE_SELECT.with(|slot| { slot.replace(Some(LiveSelectCtx { policy_ptr: &policy,
                prng: stream(draw, 1), seq: Vec::new(), recorded: Vec::new() })); });
            let _guard = LiveSelectGuard;
            let mut exploration = stream(draw, 2);
            let mut action = root;
            let mut ply = 0;
            for _ in 0..160 {
                if Instant::now() >= until { break 'deals; }
                if b.step(action).is_err() { break; }
                reach.steps += 1;
                // Permissive engines record an unmodeled effect even when step
                // succeeds. No menu reached through that effect is evidence.
                if b.unsupported.len() != base.unsupported.len() { break; }
                if b.is_finished() { break; }
                if Instant::now() >= until { break 'deals; }
                if b.select_fired {
                    b.select_fired = false;
                    LIVE_SELECT.with(|slot| {
                        if let Some(c) = slot.borrow_mut().as_mut() { c.seq.clear(); c.recorded.clear(); }
                    });
                }
                legal_actions_into(&mut b, &mut actions);
                if b.unsupported.len() != base.unsupported.len() { break; }
                if actions.len() == 1 { action = actions[0]; continue; }
                index.visit(&mut reach, ply, graph::key(g.vocab, &b, &actions), &b);
                ply += 1;
                if ply == H { break; } // no need to play through the last observed menu
                if Instant::now() >= until { break 'deals; }
                let scores = g.net.action_scores(g.vocab, &mut b, &actions, g.val_weight, g.pol_weight, &mut nn);
                let Some(a) = roll_action(&actions, scores, sample_u32(&mut exploration) & 7 == 0) else { break; };
                action = a;
            }
        }
    }
    // Slots follow first admission; promotion replaces the first weakest slot
    // at that ply. The fitter orders these deterministic slots by frequency.
    reach.distinct = index.counts.len();
    reach
}

#[cfg(test)]
mod tests {
    use super::roll_action;

    #[test]
    fn exploration_uses_stable_second_legal_code_not_its_index() {
        let menu = [3, 0, -4, -1];
        let bids = [0.1, 0.7, 0.9, 0.7];
        assert_eq!(roll_action(&menu, &bids, false), Some(-4));
        assert_eq!(roll_action(&menu, &bids, true), Some(0));
        assert_eq!(roll_action(&menu, &[0.8, 0.8, 0.3, 0.9], true), Some(3));
        assert_eq!(roll_action(&menu, &[0.1, 0.7, f32::NAN, 0.8], true), None);
    }
}
