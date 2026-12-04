//! Offline matched NRPA arms. A terminal gap labels two sampled continuations;
//! it is not a counterfactual price for changing only the divergent command.
use super::*;

const ALPHA: f32 = 0.8;
const STAGE: usize = 20;

// Address leaves, not draws: a longer game cannot advance the next leaf's stream.
fn leaf_seed(tape: u32, leaf: u64) -> u32 {
    let mut x = u64::from(tape).wrapping_add(leaf.wrapping_add(1).wrapping_mul(0x9e3779b97f4a7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((x ^ (x >> 31)) as u32).max(1)
}

// On a deterministic common root, equal chosen *indices* reproduce the same
// prefix (including omitted forced menus). Never resynchronize after a mismatch.
fn first_branch(winner: &BestLine, loser: &BestLine) -> Option<(u64, u64, f32)> {
    if winner.rank == LineRank::MIN || loser.rank == LineRank::MIN || winner.rank.score <= loser.rank.score {
        return None;
    }
    for ((w, wi), (l, li)) in winner.seq.menus().zip(loser.seq.menus()) {
        if w.len() != l.len() || !w.iter().zip(l).all(|(&(a, x), &(b, y))| a == b && x.to_bits() == y.to_bits()) {
            return None;
        }
        if wi == li { continue; }
        // Don't credit a policy key that stands for multiple physical options.
        if w.iter().enumerate().any(|(i, &(key, _))| key >> 63 != 0 || w[..i].iter().any(|o| o.0 == key)) {
            return None;
        }
        let hi = f64::from(winner.rank.score);
        let lo = f64::from(loser.rank.score);
        let scale = hi.abs().max(lo.abs()); // nonzero since hi > lo
        let gap = (hi / scale - lo / scale).min(1.0) as f32;
        return Some((w[wi].0, w[li].0, 0.25 * ALPHA * gap));
    }
    None
}

fn update(policy: &mut PolicyMap, winner: &BestLine, other: &BestLine, contrast: bool) -> bool {
    let branch = first_branch(winner, other);
    if let Some((good, bad, rate)) = branch.filter(|_| contrast) {
        adapt(policy, &winner.seq, ALPHA - rate);
        for (key, delta) in [(good, rate), (bad, -rate)] {
            let w = policy.entry(key).or_insert(0.0);
            *w = (*w + delta).clamp(-12.0, 12.0);
        }
    } else if !winner.seq.is_empty() {
        adapt(policy, &winner.seq, ALPHA);
    }
    branch.is_some()
}

pub(super) fn search(root: &Engine, legal: &[i32], limit: u64, tape: u32, contrast: bool) -> (BestLine, SearchStats, usize) {
    let mut best = BestLine::empty(-1);
    let mut stats = SearchStats { rollouts: 0, steps: 0 };
    if root.is_finished() {
        best.rank = LineRank::of(root);
        return (best, stats, 0);
    }
    if legal.is_empty() { return (best, stats, 0); }
    let mut outer = PolicyMap::default();
    let mut eligible = 0;
    while stats.steps < limit {
        let mut policy = outer.clone();
        let mut incumbent = BestLine::empty(-1);
        for i in 0..STAGE {
            let mut seed = leaf_seed(tape, stats.rollouts);
            let mut candidate = playout_credits::<false>(root, &policy, &mut seed, Some(legal), 1.0, &mut stats, limit);
            if candidate.rank > incumbent.rank { std::mem::swap(&mut candidate, &mut incumbent); }
            if stats.steps == limit || i + 1 == STAGE { break; }
            eligible += update(&mut policy, &incumbent, &candidate, contrast) as usize;
        }
        if incumbent.rank > best.rank { best = incumbent; }
        if stats.steps < limit && !best.seq.is_empty() { adapt(&mut outer, &best.seq, ALPHA); }
    }
    (best, stats, eligible)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(score: i32, menus: &[(&[(u64, f32)], usize)]) -> BestLine {
        let mut line = BestLine::empty(-1);
        line.rank = LineRank { score, stamina: 0, drinks_remaining: 0, neg_turn: 0 };
        for &(options, chosen) in menus {
            line.seq.options.extend_from_slice(options);
            line.seq.finish_menu(chosen);
        }
        line
    }

    #[test]
    fn rejects_ambiguous_prefixes_without_resynchronizing() {
        let action = [(1, 0.0), (2, 0.0)];
        let select = [(1 << 63, 0.0), ((1 << 63) + 1, 0.0)];
        let alias = [(3, 0.0), (3, 0.0)];
        for menu in [&select, &alias] {
            let a = line(10, &[(menu, 0), (&action, 0)]);
            let b = line(5, &[(menu, 1), (&action, 1)]);
            assert!(first_branch(&a, &b).is_none());
        }
        for changed in [[(2, 0.0), (1, 0.0)], [(1, 0.1), (2, 0.0)]] {
            let a = line(10, &[(&action, 0), (&action, 0)]);
            let b = line(5, &[(&changed, 0), (&action, 1)]);
            assert!(first_branch(&a, &b).is_none());
        }
    }

    #[test]
    fn only_real_score_separation_strengthens_the_first_branch() {
        let prefix = [(1 << 63, 0.0), ((1 << 63) + 1, 0.0)];
        let menu = [(4, 0.0), (5, 0.0)];
        let a = line(i32::MAX, &[(&prefix, 1), (&menu, 1)]);
        let mut b = line(i32::MIN, &[(&prefix, 1), (&menu, 0)]);
        let mut ordinary = PolicyMap::default();
        let mut contrast = PolicyMap::default();
        assert!(update(&mut ordinary, &a, &b, false));
        assert!(update(&mut contrast, &a, &b, true));
        assert!(contrast[&5] > ordinary[&5] && contrast[&4] < ordinary[&4]);
        b.rank.score = i32::MAX - 1;
        let (_, _, rate) = first_branch(&a, &b).unwrap();
        assert!(rate > 0.0 && rate < 1e-8);
        b.rank.score = a.rank.score;
        b.rank.stamina = -1;
        assert!(first_branch(&a, &b).is_none());
        b.rank = LineRank::MIN;
        assert!(first_branch(&a, &b).is_none());
    }
}
