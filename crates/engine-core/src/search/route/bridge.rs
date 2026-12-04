//! Two changes can pay together even when the first one lowers the terminal score.
//! Compare this against ordinary incumbent repair with all trial and validation commands charged.
use super::*;

fn scored_at(g: &Guide, turn: i32) -> i32 {
    let i = g.before.partition_point(|b| b.turn < turn);
    g.before.get(i).map_or(g.rank.score, Engine::score_of)
}

// Locate a conversion window damaged by our own simulated first edit. This is a
// search proposal, not a bound: later trials also explore outside that turn.
fn lost_window(parent: &Guide, branch: &Guide, start: usize) -> Option<std::ops::Range<usize>> {
    let mut i = start;
    let mut highest = 0i64;
    let mut window = None;
    while i < branch.before.len() {
        let board = &branch.before[i];
        let t = board.turn;
        let j = i + branch.before[i..].partition_point(|b| b.turn == t);
        let gain = i64::from(branch.before.get(j).map_or(branch.rank.score, Engine::score_of)) - i64::from(board.score_of());
        let loss = i64::from(scored_at(parent, t + 1)) - i64::from(scored_at(parent, t)) - gain;
        if loss > highest { highest = loss; window = Some(i..j); }
        i = j;
    }
    window
}

#[derive(Clone, Copy)]
struct MeasuredDeadline(Instant);

impl NrpaBound for MeasuredDeadline {
    fn expired(self, s: &SearchStats) -> bool { self.0.expired(s) }
    fn remaining(self, s: &SearchStats) -> u64 { self.0.remaining(s) }
    fn share(self, s: &SearchStats, n: u32) -> Self { Self(self.0.share(s, n)) }
    fn count_repair_steps(self) -> bool { true }
}

pub(super) fn repair_clock(until: Instant) -> impl NrpaBound { MeasuredDeadline(until) }

pub(super) fn checked(g: &Guide, pivot: usize, legal: &[i32], suffix: &mut Vec<RecordedCommand>, rank: LineRank,
           bound: impl NrpaBound, stats: &mut SearchStats) -> Option<Guide> {
    let next = g.splice_while(pivot, legal, suffix, rank, || {
        if bound.expired(stats) { return false; }
        if bound.count_repair_steps() { stats.steps += 1; }
        true
    })?;
    // Finishing on the last prepaid command is valid. Finishing after a wall
    // deadline is not, even if the final command started before it.
    (bound.step_cap().is_some() || !bound.expired(stats)).then_some(next)
}

pub(super) fn search(initial: &Arc<Guide>, legal: &[i32], bound: impl NrpaBound, tape: u32, paired: bool)
    -> (Arc<Guide>, SearchStats) {
    let mut best = Arc::clone(initial);
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let mut rng = tape.max(1);
    let mut actions = Vec::with_capacity(12);
    let mut suffix = Vec::with_capacity(40);
    let mut parked = Vec::new();
    let mut idle = 0;
    while !bound.expired(&stats) {
        let before = stats.steps;
        let mut near = None;
        for _ in 0..4 {
            if bound.expired(&stats) { break; }
            let n = best.commands.len();
            let pivot = match index(&mut rng, 5) {
                0 => 0, 1 => index(&mut rng, n.div_ceil(2)), _ => index(&mut rng, n),
            };
            let span = [1, 1, 1, 2, 2, 3, 5, 8][index(&mut rng, 8)];
            let Some(rank) = repair_bounded(&best, pivot, span, None, legal, &mut rng, &mut actions,
                &mut suffix, bound, &mut stats) else { continue; };
            if bound.step_cap().is_none() && bound.expired(&stats) { break; }
            stats.rollouts += 1;
            if rank > best.rank {
                if let Some(g) = checked(&best, pivot, legal, &mut suffix, rank, bound, &mut stats) {
                    best = Arc::new(g);
                    near = None; // all saved pivots belonged to the old guide
                }
            } else if paired && suffix.len() >= 3 && near.is_none_or(|(_, r)| rank > r) {
                near = Some((pivot, rank));
                std::mem::swap(&mut suffix, &mut parked);
            }
        }
        if let Some((pivot, rank)) = near.filter(|_| !bound.expired(&stats)) {
            if let Some(branch) = checked(&best, pivot, legal, &mut parked, rank, bound, &mut stats) {
                let start = pivot + 1;
                let end = branch.before.len();
                // Compare entire turns only; a first change inside the damaged turn
                // should not make the parent's earlier score look recoverable.
                let next_turn = start + branch.before[start..].partition_point(|b| b.turn == branch.before[pivot].turn);
                let scar = lost_window(&best, &branch, next_turn);
                for j in 0..5 {
                    if bound.expired(&stats) { break; }
                    let range = if j < 3 { scar.clone().unwrap_or(start..end) } else { start..end };
                    let cut = if j == 0 { range.start } else { range.start + index(&mut rng, range.len()) };
                    let span = if j % 2 == 0 { 1 } else { 2 + index(&mut rng, 4) };
                    let Some(r) = repair_bounded(&branch, cut, span, None, legal, &mut rng, &mut actions,
                        &mut suffix, bound, &mut stats) else { continue; };
                    if bound.step_cap().is_none() && bound.expired(&stats) { break; }
                    stats.rollouts += 1;
                    if r > best.rank {
                        if let Some(g) = checked(&branch, cut, legal, &mut suffix, r, bound, &mut stats) {
                            best = Arc::new(g);
                            break;
                        }
                    }
                }
            }
        }
        if bound.step_cap().is_some() && stats.steps == before {
            idle += 1;
            if idle == 16 { break; } // no alternate action or Select on even the root
        } else { idle = 0; }
    }
    (best, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incumbent_is_not_displaced_by_an_unverified_or_masked_terminal() {
        let root = super::super::tests::juice_root();
        let start = Arc::new(Guide::replay(&root, &[-1], vec![RecordedCommand { action: -1, selects: Vec::new() }]).unwrap());
        for paired in [false, true] {
            for (limit, allowed, expected) in [(1, &[-1,-2][..], 0), (64, &[-1,-2][..], 75), (64, &[-1][..], 0)] {
                let (g, s) = search(&start, allowed, StepCap(limit), 77, paired);
                assert!(s.steps <= limit);
                assert!(allowed.contains(&g.commands[0].action));
                assert_eq!(g.rank.score, expected);
                assert_eq!(Guide::follow(&root, &g.commands, |_| ()), Some(g.rank));
            }
        }
    }
}
