//! Compare one versus two learning trajectories from the same-sized frozen-policy batch.
use super::*;

const WIDTH: usize = 8;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    pair: bool,
    quote: shortlist::Quote,
    learned_batches: u64,
    distinct_first_batches: u64,
    complete_rollouts: u64,
    search_ms: f64,
    verify_ms: f64,
}

fn run(root: &Engine, legal: &[i32], limit: u64, mut tape: u32, pair: bool) -> R<Arm> {
    reset_picks(tape);
    let start = Instant::now();
    let mut policy = PolicyMap::default();
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let mut record = BestLine::empty(-1);
    let (mut learned_batches, mut distinct_first_batches, mut complete_rollouts) = (0, 0, 0);
    while stats.steps < limit {
        let start_steps = stats.steps;
        let mut best = BestLine::empty(-1);
        let mut second = BestLine::empty(-1);
        for _ in 0..WIDTH {
            if stats.steps == limit { break; }
            let line = playout_bounded::<false, true>(root, &policy, &mut tape, Some(legal), 1.0,
                &mut stats, limit, |_, _| 0.0, &mut DirectPath);
            if line.rank == LineRank::MIN { continue; }
            complete_rollouts += 1;
            if line.rank > best.rank {
                second = std::mem::replace(&mut best, line);
            } else if line.rank > second.rank {
                second = line;
            }
        }
        if stats.steps == start_steps { return Err("elite batch spent no commands".into()); }
        if second.rank != LineRank::MIN && second.first_action != best.first_action {
            distinct_first_batches += 1;
        }
        // A budget break leaves no later draw to benefit from learning. Otherwise all
        // eight attempts have run; never substitute an incomplete label for a missing elite.
        if stats.steps < limit && best.rank != LineRank::MIN && (!pair || second.rank != LineRank::MIN) {
            adapt(&mut policy, &best.seq, if pair { 0.4 } else { 0.8 });
            if pair { adapt(&mut policy, &second.seq, 0.4); }
            learned_batches += 1;
        }
        if best.rank > record.rank {
            record = BestLine { seq: PolicySequence::default(), ..best };
        }
    }
    let search_ms = start.elapsed().as_secs_f64() * 1000.0;
    let verify = Instant::now();
    let quote = shortlist::price(root, legal, None, record, stats, limit, None)?;
    let verify_ms = verify.elapsed().as_secs_f64() * 1000.0;
    Ok(Arm { pair, quote, learned_batches, distinct_first_batches, complete_rollouts, search_ms, verify_ms })
}

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, pair_first: bool,
               hold: Option<usize>) -> R<[Arm; 2]> {
    if !(1..=32768).contains(&limit) { return Err("elite batch needs 1..=32768 commands per arm".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let first = run(root, &legal, limit, tape, pair_first)?;
    let next = run(root, &legal, limit, tape, !pair_first)?;
    Ok(if pair_first { [next, first] } else { [first, next] })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_end_command_prices_a_partial_batch_without_learning() {
        let root = super::super::super::tests::juice_root();
        let arms = measure(&root, &[-1], 1, 7, true, None).unwrap();
        for arm in arms {
            assert_eq!((arm.complete_rollouts, arm.learned_batches), (1, 0));
        }
    }
}
