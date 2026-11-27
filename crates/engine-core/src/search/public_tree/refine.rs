//! Compare a few close root choices using bounded terminal route optimization on new
//! synthetic deals. A per-deal best line is optimistic; blend its paired margin with
//! the score of the achievable, observation-only continuation. Never cache its suffix.
use super::*;

#[derive(Default)]
pub(super) struct Refinement {
    pub chosen: Option<usize>,
    pub worlds: usize,
    pub rollouts: u64,
}

pub(super) fn price(board: &Engine, action: i32, tape: u32, until: Instant, max_ms: u64) -> (Option<(i32, bool)>, u64) {
    let ms = (until.saturating_duration_since(Instant::now()).as_millis() as u64).min(max_ms);
    if ms == 0 { return (None, 0); }
    match route::improve_route(board, &[action], &[], ms, 1, 2, 8, tape, None) {
        Some(line) => (Some((line.score, line.exhaustive)), line.rollouts),
        None => (None, 0),
    }
}

// Compare the conservative edge of the route estimate, not its best sampled deal.
// One jackpot among otherwise tied futures is not evidence to spend a real resource.
fn mixed_margin(public: f64, priced: Edge, weight: f64) -> f64 {
    let scale = (priced.scale / f64::from(priced.worlds)).max(1.0);
    weight * (priced.mean - priced.se()) / scale + (1.0 - weight) * public
}

#[allow(clippy::too_many_arguments)]
pub(super) fn select(base: &Engine, actions: &[i32], incumbent: usize, bank: &[World], active: &[usize],
        rng: &mut u32, worlds: usize, workers: usize, until: Instant, tx: &mpsc::Sender<Job>, answers: &mpsc::Receiver<Answer>) -> Refinement {
    let mut result = Refinement::default();
    if active.len() < 2 || worlds < 4 || until.saturating_duration_since(Instant::now()) < Duration::from_millis(6) { return result; }
    let limit = if actions.len() >= 5 && workers >= 8 { 3 } else { 2 };
    let mut finalists = [incumbent; 3];
    let mut public_margin = [0.0; 3];
    let mut nf = 1;
    while nf < limit {
        let mut top = f64::NEG_INFINITY;
        for &i in active {
            if finalists[..nf].contains(&i) { continue; }
            let e = edge(bank, i, incumbent);
            if e.worlds < 4 { continue; }
            let scale = (e.scale / f64::from(e.worlds)).max(1.0);
            if e.mean < -e.se() - 0.015 * scale / f64::from(e.worlds).sqrt() { continue; }
            let relative = e.mean / scale;
            if relative > top { finalists[nf] = i; top = relative; }
        }
        if !top.is_finite() { break; }
        public_margin[nf] = top;
        nf += 1;
    }
    if nf < 2 { return result; }
    let target = worlds.min(12);
    let width = (workers / nf).clamp(1, target);
    let waves = target.div_ceil(width);
    let late = base.limit_turn - base.turn <= 2;
    let per_cell = (until.saturating_duration_since(Instant::now()).as_millis() as u64 / waves as u64)
        .clamp(1, if late { 18 } else { 32 });
    let mut strata = DrawStrata::new(base.pools.deck.len());
    let mut priced = [Edge::default(); 3];
    let mut exact = [0usize; 3];
    let mut scores = vec![None; width * nf];
    for start in (0..target).step_by(width) {
        if Instant::now() >= until { break; }
        let n = width.min(target - start);
        for w in 0..n {
            let board = Arc::new(strata.world(base, rng));
            let tape = sample_u32(rng);
            for (j, &arm) in finalists[..nf].iter().enumerate() {
                tx.send(Job::Price { board: Arc::clone(&board), action: actions[arm], tape, until, max_ms: per_cell, slot:w*nf+j }).unwrap();
            }
        }
        for _ in 0..n*nf {
            let Answer::Price(slot, value, rollouts) = answers.recv().unwrap() else { unreachable!() };
            scores[slot] = value;
            result.rollouts += rollouts;
        }
        for row in scores[..n*nf].chunks_exact(nf).filter(|r| r.iter().all(Option::is_some)) {
            let (a, a_exact) = row[0].unwrap();
            for j in 1..nf {
                let (b, b_exact) = row[j].unwrap();
                priced[j].push(WorldPair { n: 1, gain: f64::from(b) - f64::from(a),
                    scale: f64::from(a).abs().max(f64::from(b).abs()), preference: 0 }, 1.0);
                exact[j] += usize::from(a_exact && b_exact);
            }
            result.worlds += 1;
        }
    }
    if result.worlds < 4 { return result; }
    let mut best = 0.0;
    for j in 1..nf {
        let weight = if late && exact[j] == result.worlds { 0.85 } else if late { 0.65 } else { 0.45 };
        let mix = mixed_margin(public_margin[j], priced[j], weight);
        if mix > best { best = mix; result.chosen = Some(finalists[j]); }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_win_on_a_synthetic_deal_cannot_displace_a_supported_root() {
        let edge = |gains: [f64; 4]| {
            let mut e = Edge::default();
            for gain in gains {
                e.push(WorldPair { n: 1, gain, scale: 1000.0, preference: 0 }, 1.0);
            }
            e
        };
        assert!(mixed_margin(-0.01, edge([800., 0., 0., 0.]), 0.65) < 0.);
        assert!(mixed_margin(-0.01, edge([170., 190., 210., 230.]), 0.65) > 0.);
    }
}
