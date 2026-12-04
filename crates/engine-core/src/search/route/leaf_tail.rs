//! Offline only. Reprice the last turn of the *same* sampled trajectory; do
//! not use the corrected score to train the policy that samples the next one.
use super::*;
use super::work_probe::{LeafAudit, Sample};

const SAMPLES: usize = 12;
const RAW_LIMIT: u64 = 120;
const TAIL_LIMIT: u64 = 32;
const TAPE_LIMIT: u64 = 4096;

fn eligible(b: &Engine) -> bool {
    !b.is_finished() && b.turn == b.limit_turn && (1..=2).contains(&b.remaining_plays())
        && b.pools.hand.len() >= 2 && b.drinks.iter().all(|d| d.uses <= 0)
}

struct Tail {
    score: i32,
    steps: u64,
    verify: usize,
    replayed: bool,
    proven: bool,
}

impl Tail {
    fn unchanged(score: i32) -> Self { Self { score, steps: 0, verify: 0, replayed: false, proven: false } }
}

// The DFS and its witness replay share one ceiling. A partial forest can give
// a better feasible suffix, but never a proof; a partial replay gives neither.
fn reprice(checkpoint: &Engine, original: i32, allowance: u64) -> R<Tail> {
    let mut tail = Tail::unchanged(original);
    let cap = allowance.min(TAIL_LIMIT);
    if cap < 2 { return Ok(tail); }
    let (line, steps, complete) = endgame::fixed(checkpoint, cap - cap.div_ceil(4), None);
    tail.steps = steps;
    if line.commands.is_empty() || line.commands.len() as u64 > cap - steps { return Ok(tail); }
    if Guide::follow(checkpoint, &line.commands, |_| tail.verify += 1) == Some(line.rank) {
        if complete && line.rank.score < original { return Err("complete leaf forest lost its verified original suffix".into()); }
        tail.score = original.max(line.rank.score);
        tail.replayed = true;
        tail.proven = complete;
    }
    Ok(tail)
}

pub(super) fn audit(root: &Engine, legal: &[i32], limit: u64, mut rng: u32) -> R<Vec<Sample>> {
    if root.turn >= root.limit_turn { return Err("leaf-audit needs a root before the final scheduled turn".into()); }
    if limit < 2 { return Err("leaf-audit needs room to sample and replay at least one command".into()); }
    let mut left = limit.min(TAPE_LIMIT);
    let mut policy = PolicyMap::default();
    let mut best_original = BestLine::empty(-1);
    let mut samples = Vec::with_capacity(SAMPLES);
    for index in 0..SAMPLES {
        if left < 2 { break; }
        let begin = Instant::now();
        let mut stats = SearchStats { rollouts: 0, steps: 0 };
        // Reserve room to re-execute the original, even at a very small cap.
        let line = playout_credits::<false>(root, &policy, &mut rng, Some(legal), 1.0, &mut stats, (left / 2).min(RAW_LIMIT));
        left -= stats.steps;
        let mut base_verify = 0;
        let mut pivot = None;
        let original = (line.rank != LineRank::MIN).then_some(line.rank.score);
        let mut tail = Tail::unchanged(line.rank.score);
        if let Some(score) = original {
            let rank = Guide::follow(root, &line.commands, |b| {
                if pivot.is_none() && eligible(b) { pivot = Some((base_verify, b.clone())); }
                base_verify += 1;
            });
            if rank != Some(line.rank) || !legal.contains(&line.first_action) {
                return Err("sampled original did not strictly reproduce on its public root".into());
            }
            left -= base_verify as u64;
            if let Some((_, checkpoint)) = &pivot {
                tail = reprice(checkpoint, score, left)?;
                left -= tail.steps + tail.verify as u64;
            }
        }
        samples.push(Sample { method: "leaf-audit", score: original.map(|_| tail.score), first: original.map(|_| line.first_action),
            transitions: stats.steps + tail.steps, rollouts: stats.rollouts, verify_commands: base_verify + tail.verify,
            search_ms: begin.elapsed().as_secs_f64() * 1000.0, setup: None, exhaustive: pivot.as_ref().map(|_| tail.proven),
            credit: None, branch_comparisons: None, suffix_fit: None, prefix_reuse: None, exact_teacher: None, refund: None, leaf: Some(LeafAudit { index, original, pivot: pivot.map(|(i, _)| i),
                tail_steps: tail.steps, tail_verify: tail.verify, replayed: tail.replayed }) });
        if line.rank > best_original.rank { best_original = line; }
        if index + 1 < SAMPLES && left >= 2 && !best_original.seq.is_empty() { adapt(&mut policy, &best_original.seq, 0.8); }
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prices_a_different_last_card_without_awarding_a_cutoff_or_spending_a_drink() {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        tables["ProduceCard"] = data!([{"id":"blank"},{"id":"gain","playEffects":[{"produceExamEffectId":"win"}]}]);
        tables["ProduceExamEffect"] = data!([{"id":"win","effectType":"ExamAggressive","effectValue1":90,"effectCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut b = Engine::empty(Arc::new(master), &mut data!({}));
        b.turn = 1; b.limit_turn = 1; b.play_per_turn = 1;
        for id in ["blank", "gain"] { let c = b.add_card(data!({"id":id})); b.pools.hand.push(c); }
        let raw = Guide::follow(&b, &[RecordedCommand { action: -1, selects: Vec::new() }], |_| {}).unwrap().score;
        assert!(eligible(&b));
        let cut = reprice(&b, raw, 1).unwrap();
        assert_eq!(cut.score, raw); assert!(!cut.replayed && !cut.proven);
        let full = reprice(&b, raw, TAIL_LIMIT).unwrap();
        assert_eq!(full.score - raw, 90); assert!(full.replayed && full.proven && full.verify > 0);
        assert!(full.steps + full.verify as u64 <= TAIL_LIMIT);
        b.drinks.push(Drink::new(data!("unused")).unwrap());
        assert!(!eligible(&b));
    }
}
