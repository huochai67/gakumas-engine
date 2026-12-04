//! Offline matched probe: one verified trajectory supplies checkpoints and an already
//! priced command at each. Only the prior fitted from complete sibling menus differs.
use super::*;
use super::work_probe::CreditReport;

pub(super) struct Pilot {
    // The probe emits only a score and first action. A strictly checked suffix need not
    // be copied into a second guide: all subsequent prices still use the original one.
    pub(super) best: Option<(LineRank, i32)>,
    pub(super) report: CreditReport,
}

fn reset_selects(tape: u32) {
    PICKS.with_borrow_mut(|p| { p.actual.clear(); p.hint.clear(); p.rng = tape.max(1); });
}

// Use the same positive logit for the winner in both arms. The menu arm also
// learns smaller positive and negative logits. Relative spread makes the signal
// invariant to score units; a near tie on a large terminal is deliberately weak.
fn fit(prior: &mut PolicyMap, board: &Engine, actions: &[i32], scores: &[i32], menu: bool) -> bool {
    if actions.len() < 2 || scores.len() != actions.len() { return false; }
    let mut winner = 0;
    let mut lo = scores[0];
    let mut sum = 0.0;
    for (i, &score) in scores.iter().enumerate() {
        if score > scores[winner] { winner = i; }
        lo = lo.min(score);
        sum += f64::from(score);
    }
    let hi = f64::from(scores[winner]);
    let lo = f64::from(lo);
    if hi == lo { return true; }
    let mean = sum / scores.len() as f64;
    let scale = 2.0 / (hi - lo).max(0.02 * hi.abs().max(lo.abs()));
    let ctx = move_context::<true>(board);
    for (i, &action) in actions.iter().enumerate() {
        if menu || i == winner {
            let key = move_key(board, action, ctx);
            let target = ((f64::from(scores[i]) - mean) * scale) as f32;
            prior.entry(key).and_modify(|w| *w += 0.5 * (target - *w)).or_insert(target);
        }
    }
    true
}

fn pilot(g: &Guide, legal: &[i32], cap: StepCap, mut tape: u32, menu: bool, prior: &mut PolicyMap,
         stats: &mut SearchStats) -> Pilot {
    let mut best = g.commands.first().map(|c| (g.rank, c.action));
    let mut menus = 0;
    let mut pivots: Vec<_> = (0..g.commands.len()).collect();
    let mut early = pivots.len().div_ceil(3);
    let (mut actions, mut prices, mut scratch, mut suffix) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    while !pivots.is_empty() && !cap.expired(stats) {
        // Sample without replacement. Look for the first genuine choice in the
        // early third before sampling from the whole line. Neither arm picks a
        // new checkpoint based on a sibling's result or on a learned weight.
        let slot = if early == 0 { index(&mut tape, pivots.len()) } else {
            let slot = index(&mut tape, early);
            early -= 1;
            pivots.swap(slot, early);
            early
        };
        let pivot = pivots.swap_remove(slot);
        let b = &g.before[pivot];
        if !legal_menu(&mut b.clone(), &mut actions).1 { continue; }
        if pivot == 0 { actions.retain(|a| legal.contains(a)); }
        let incumbent = g.commands[pivot].action;
        if actions.len() < 2 || !actions.contains(&incumbent) { continue; }
        early = 0;
        let sibling_tape = sample_u32(&mut tape);
        // Adjacent xorshift outputs as seeds would replay the same draws one position apart.
        let select_tape = sibling_tape ^ 0x9ac4_67d3;
        prices.clear();
        for &a in &actions {
            if a == incumbent { prices.push(g.rank.score); continue; }
            if cap.expired(stats) { break; }
            let mut rng = sibling_tape;
            reset_selects(select_tape);
            let Some(rank) = repair_bounded(g, pivot, 1, Some(a), legal, &mut rng, &mut scratch,
                &mut suffix, cap, stats) else { continue; };
            stats.rollouts += 1;
            // Recheck even a losing price, but don't rebuild any checkpoints. The
            // verified prefix already reaches b. Stop mid-replay at the exact cap.
            if Guide::follow_while(b, &suffix, |_| {
                if cap.expired(stats) { return false; }
                stats.steps += 1;
                true
            }) != Some(rank) { continue; }
            prices.push(rank.score);
            if best.is_none_or(|(r, _)| rank > r) {
                best = Some((rank, if pivot == 0 { a } else { g.commands[0].action }));
            }
        }
        if fit(prior, b, &actions, &prices, menu) { menus += 1; }
    }
    Pilot { best, report: CreditReport { menus, pilot_steps: stats.steps,
        pilot_score: best.map_or(g.rank.score, |(r, _)| r.score) } }
}

pub(super) fn search(root: &Engine, guide: &Guide, legal: &[i32], limit: u64, tape: u32, menu: bool)
    -> (BestLine, SearchStats, Pilot) {
    let continuation = (tape ^ 0x26b9_5ed1).max(1);
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let mut prior = PolicyMap::default();
    let pilot = pilot(guide, legal, StepCap(limit / 3), tape.max(1), menu, &mut prior, &mut stats);
    reset_selects(continuation);
    let (line, rest) = search_world_bounded::<true, 1>(root, continuation, StepCap(limit - stats.steps),
        2, 12, 0.8, Some(legal), Some(&prior));
    stats.steps += rest.steps;
    stats.rollouts += rest.rollouts;
    (line, stats, pilot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn credit_pilot_charges_strict_suffix_and_obeys_root_mask() {
        let root = super::super::tests::juice_root();
        let g = Guide::replay(&root, &[-1], vec![RecordedCommand { action: -1, selects: vec![] }]).unwrap();
        for menu in [false, true] {
            // Drinking then passing takes two commands, and two more to check.
            for (legal, cap, steps, rows, score) in [(&[-1][..], 8, 0, 0, 0),
                (&[-1, -2], 3, 3, 0, 0), (&[-1, -2], 4, 4, 1, 75)] {
                let mut stats = SearchStats { steps: 0, rollouts: 0 };
                let mut prior = PolicyMap::default();
                let p = pilot(&g, legal, StepCap(cap), 41, menu, &mut prior, &mut stats);
                assert_eq!((p.report.pilot_steps, p.report.menus, p.report.pilot_score), (steps, rows, score));
                assert_eq!(prior.is_empty(), rows == 0);
                assert_eq!(p.best.unwrap().1, if score == 0 { -1 } else { -2 });
            }
        }
    }

    #[test]
    fn credit_menu_prefers_contrasting_scores_without_upweighting_ties() {
        let b = super::super::tests::juice_root();
        let ctx = move_context::<true>(&b);
        let winner = move_key(&b, -2, ctx);
        let loser = move_key(&b, -1, ctx);
        for menu in [false, true] {
            let mut prior = PolicyMap::default();
            let actions = [-2, -1];
            assert!(!fit(&mut prior, &b, &actions, &[42], menu));
            assert!(fit(&mut prior, &b, &actions, &[42, 42], menu));
            assert!(prior.is_empty());
            assert!(fit(&mut prior, &b, &actions, &[100, 0], menu));
            assert_eq!(prior[&winner], 1.0);
            assert_eq!(prior.get(&loser).copied(), menu.then_some(-1.0));
            let mut rescaled = PolicyMap::default();
            fit(&mut rescaled, &b, &actions, &[10000, 0], menu);
            assert_eq!(rescaled, prior);
        }
    }
}
