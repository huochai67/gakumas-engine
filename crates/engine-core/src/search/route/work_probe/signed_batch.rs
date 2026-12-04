//! Does assigning negative credit to the *actual* losing routes improve the best
//! executable route? All labels are terminal scores on this board, not predictions.
use super::*;
use super::frozen_gradient::visit_menu_gradient;

const WIDTH: usize = 8;
const STEP: f32 = 0.8;

#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Method { Signed, Positive, Flat }

fn centered_ranks(scores: &[i32; WIDTH]) -> [i8; WIDTH] {
    let mut rank = [0; WIDTH];
    for i in 1..WIDTH {
        for j in 0..i {
            let sign = match scores[i].cmp(&scores[j]) {
                std::cmp::Ordering::Equal => continue,
                std::cmp::Ordering::Greater => 1,
                std::cmp::Ordering::Less => -1,
            };
            rank[i] += sign;
            rank[j] -= sign;
        }
    }
    rank
}

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Learning {
    batches: u64, all_tied: u64, rewarded: u64, penalized: u64, menus: u64, reversed_key_updates: u64,
}

#[derive(Default)]
struct Gradient {
    // Accumulate the two contributions on the original map before touching a single weight.
    sums: std::collections::HashMap<u64, [f32; 2], std::hash::BuildHasherDefault<IdentityHasher>>,
    probs: Vec<f32>,
}

impl Gradient {
    fn update(&mut self, policy: &mut PolicyMap, scores: &[i32; WIDTH], seqs: &[PolicySequence], method: Method, work: &mut Learning) {
        debug_assert_eq!(seqs.len(), WIDTH);
        let rank = centered_ranks(scores);
        let mass: u32 = rank.iter().map(|r| u32::from(r.unsigned_abs())).sum();
        if mass == 0 { work.all_tied += 1; return; }
        let unit = STEP / mass as f32;
        self.sums.clear();
        for (&r, seq) in rank.iter().zip(seqs) {
            let positive = f32::from(r.max(0)) * unit;
            let (reward, penalty) = match method {
                Method::Signed => (positive, f32::from(r.min(0)) * unit),
                Method::Positive => (2.0 * positive, 0.0),
                Method::Flat => (positive, -STEP / (2 * WIDTH) as f32),
            };
            if reward == 0.0 && penalty == 0.0 { continue; }
            work.rewarded += u64::from(reward > 0.0);
            work.penalized += u64::from(penalty < 0.0);
            for (options, chosen) in seq.menus() {
                visit_menu_gradient(policy, options, chosen, &mut self.probs, |key, d| {
                    let g = self.sums.entry(key).or_default();
                    g[0] += reward * d;
                    g[1] += penalty * d;
                });
                work.menus += 1;
            }
        }
        for (&key, &[reward, penalty]) in &self.sums {
            let w = policy.entry(key).or_insert(0.0);
            let upper = (*w + reward).clamp(-12.0, 12.0);
            let next = (*w + (reward + penalty)).clamp(-12.0, 12.0);
            work.reversed_key_updates += u64::from(upper < *w && *w < next || next < *w && *w < upper);
            *w = next;
        }
        work.batches += 1;
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    method: Method, quote: shortlist::Quote, learning: Learning, complete: u64, search_ms: f64, verify_ms: f64,
}

fn run(root: &Engine, legal: &[i32], limit: u64, mut tape: u32, method: Method) -> R<Arm> {
    let start = Instant::now();
    reset_picks(tape);
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let mut record = BestLine::empty(-1);
    let mut learning = Learning::default();
    let mut complete = 0;
    {
        let mut policy = PolicyMap::default();
        let mut gradient = Gradient::default();
        let mut seqs = Vec::with_capacity(WIDTH);
        let mut scores = [0; WIDTH];
        while stats.steps < limit {
            let before = stats.steps;
            seqs.clear();
            for _ in 0..WIDTH {
                if stats.steps == limit { break; }
                let mut line = playout_bounded::<false, true>(root, &policy, &mut tape, Some(legal), 1.0,
                    &mut stats, limit, |_, _| 0.0, &mut DirectPath);
                if line.rank == LineRank::MIN { continue; }
                scores[seqs.len()] = line.rank.score;
                seqs.push(std::mem::take(&mut line.seq));
                complete += 1;
                if line.rank > record.rank { record = line; }
            }
            if stats.steps == before { return Err("signed batch spent no commands".into()); }
            if seqs.len() == WIDTH && stats.steps < limit { gradient.update(&mut policy, &scores, &seqs, method, &mut learning); }
        }
    }
    let search_ms = start.elapsed().as_secs_f64() * 1000.;
    let audit = Instant::now();
    let quote = shortlist::price(root, legal, None, record, stats, limit, None)?;
    Ok(Arm { method, quote, learning, complete, search_ms, verify_ms: audit.elapsed().as_secs_f64() * 1000. })
}

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, order: u8, hold: Option<usize>) -> R<[Arm; 3]> {
    if !(1..=32768).contains(&limit) { return Err("signed-batch needs 1..=32768 commands per arm".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut DirectPath.start(root), public)?;
    let mut methods = [Method::Signed, Method::Positive, Method::Flat];
    methods.rotate_left(usize::from(order % 3));
    Ok([run(root, &legal, limit, tape, methods[0])?, run(root, &legal, limit, tape, methods[1])?,
        run(root, &legal, limit, tape, methods[2])?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn losers_can_reverse_a_move_the_winners_favor() {
        let seqs = std::array::from_fn::<_, WIDTH, _>(|i| {
            let mut seq = PolicySequence::default();
            seq.options.extend([(1, 0.), (2, 0.)]);
            seq.finish_menu(usize::from(i == 4 || i == 6));
            seq
        });
        for (method, expected) in [(Method::Signed, -0.15), (Method::Positive, 0.10), (Method::Flat, -0.05)] {
            let mut p = PolicyMap::default();
            let mut work = Learning::default();
            Gradient::default().update(&mut p, &[1,2,3,4,5,6,7,8], &seqs, method, &mut work);
            assert!((p[&1] - expected).abs() < 1e-6 && (p[&2] + expected).abs() < 1e-6);
        }
        assert_eq!(centered_ranks(&[10,10,3,3,3,20,20,20]), [0,0,-5,-5,-5,5,5,5]);
    }
}
