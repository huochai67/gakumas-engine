//! Amortize a few expensive teacher decisions over many cheap NRPA continuations.
//! The prior lives for one root. Only an executed terminal line, never a teacher bid, can win.
use super::*;

// Remove the common value on this menu; a tiny gap is not a strong vote.
pub(super) fn menu_offsets(bids: &[f32]) -> impl Iterator<Item = f32> + '_ {
    let mut lo = bids[0];
    let mut hi = bids[0];
    let mut total = 0.0;
    for &v in bids { lo = lo.min(v); hi = hi.max(v); total += v; }
    let mean = total / bids.len() as f32;
    let scale = 2.0 / (hi - lo).max(0.25);
    bids.iter().map(move |&v| ((v - mean) * scale).clamp(-2.0, 2.0))
}

fn note<const MENU: bool>(policy: &mut PolicyMap, board: &Engine, actions: &[i32], bids: &[f32], chosen: usize) {
    let context = move_context::<true>(board);
    if !MENU {
        policy.insert(move_key(board, actions[chosen], context), 1.4);
        return;
    }
    for (&a, v) in actions.iter().zip(menu_offsets(bids)) {
        let key = move_key(board, a, context);
        policy.entry(key).and_modify(|w| *w += 0.5 * (v - *w)).or_insert(v);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Prior { Pick, Menu, Race }

/// No student or tree: each trajectory restarts from the root, retaining the
/// highest complete teacher line. Reserve replay time at the calling boundary.
pub(super) fn restarts(root: &Engine, legal: &[i32], nn: &NnGuidance<'_>, tape: u32, until: Instant) -> (BestLine, SearchStats) {
    let mut rng = tape.max(1);
    let mut ws = crate::nn::PolicyWorkspace::default();
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let mut best = BestLine::empty(-1);
    while Instant::now() < until {
        let noisy = stats.rollouts != 0;
        let line = sample_teacher(root, legal, nn, &mut rng, noisy, uniform_teacher_draw, until, &mut stats, &mut ws, |_, _, _, _| {});
        if Instant::now() < until && line.rank > best.rank { best = line; }
    }
    (best, stats)
}

pub(super) fn search(root: &Engine, legal: &[i32], bound: impl NrpaBound,
    tape: u32, nn: &NnGuidance<'_>, kind: Prior) -> (BestLine, SearchStats) {
    search_with_noise(root, legal, bound, tape, nn, kind, uniform_teacher_draw)
}

pub(super) fn search_with_noise(root: &Engine, legal: &[i32], bound: impl NrpaBound,
    tape: u32, nn: &NnGuidance<'_>, kind: Prior, mut challenge: impl FnMut(u32, f32) -> bool) -> (BestLine, SearchStats) {
    let mut rng = tape.max(1);
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let mut best = BestLine::empty(-1);
    let mut picks = PolicyMap::default();
    let mut menu = PolicyMap::default();
    let mut ws = crate::nn::PolicyWorkspace::default();
    for noisy in [false, true] {
        if bound.expired(&stats) { break; }
        let line = sample_teacher(root, legal, nn, &mut rng, noisy, &mut challenge, bound, &mut stats, &mut ws, |b, a, bids, chosen| {
            if kind != Prior::Menu { note::<false>(&mut picks, b, a, bids, chosen); }
            if kind != Prior::Pick { note::<true>(&mut menu, b, a, bids, chosen); }
        });
        if line.rank > best.rank { best = line; }
    }
    let student = |prior: &PolicyMap, tape, parts, stats: &mut SearchStats| {
        let slice = bound.share(stats, parts);
        if slice.remaining(&SearchStats { steps: 0, rollouts: 0 }) == 0 { return BestLine::empty(-1); }
        let (line, s) = search_world_bounded::<true, 1>(root, tape, slice, 2, 12, 0.8, Some(legal), Some(prior));
        stats.steps += s.steps;
        stats.rollouts += s.rollouts;
        line
    };
    let prior = match kind {
        Prior::Pick => &picks,
        Prior::Menu => &menu,
        Prior::Race => {
            // Common pilot tape and equal slices. Specialize on this board's
            // achieved terminal return, never on a recipe ID or held-out score.
            let tape = sample_u32(&mut rng);
            let a = student(&picks, tape, 4, &mut stats);
            let b = student(&menu, tape, 3, &mut stats);
            let (winner, p) = if b.rank > a.rank { (b, &mut menu) } else { (a, &mut picks) };
            if !winner.seq.is_empty() { adapt(p, &winner.seq, 0.8); }
            if winner.rank > best.rank { best = winner; }
            &*p
        }
    };
    if !bound.expired(&stats) {
        let line = student(prior, sample_u32(&mut rng), 1, &mut stats);
        if line.rank > best.rank { best = line; }
    }
    (best, stats)
}
