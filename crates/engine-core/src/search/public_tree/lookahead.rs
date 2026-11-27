//! An attainable second decision: after the next hand is actually revealed in an
//! outer simulation, reconsider the reply using *different*, conditionally sampled
//! deals. Only the terminal return on the untouched outer deal prices the root.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind { NextHand, Closing }

#[derive(Default)]
pub(super) struct Work {
    pub forks: u32,
    pub changes: u32,
    pub rollouts: u32,
    pub steps: u32,
}

// A terminal rollout owns one synchronous Select sampler. Preserve the outer
// sampler (including its random stream) across independent inner rollouts.
pub(super) struct RestoreSampler(Option<LiveSelectCtx>);
impl RestoreSampler {
    pub(super) fn suspend() -> Self { Self(LIVE_SELECT.with(|slot| slot.take())) }
}
impl Drop for RestoreSampler {
    fn drop(&mut self) { LIVE_SELECT.with(|slot| { slot.replace(self.0.take()); }); }
}

pub(super) fn menu<const N: usize>(legal: &[i32], scores: &[f32], nominal: i32, width: usize) -> ([i32; N], usize) {
    let mut out = [nominal; N];
    let mut n = 1;
    while n < width.min(N) {
        let mut best = None;
        let mut value = f32::NEG_INFINITY;
        for (&a, &v) in legal.iter().zip(scores) {
            if !out[..n].contains(&a) && v > value { best = Some(a); value = v; }
        }
        let Some(a) = best else { break; };
        out[n] = a;
        n += 1;
    }
    (out, n)
}

fn conservative(e: Edge, z: f64) -> Option<f64> {
    if e.worlds < 4 { return None; }
    let n = f64::from(e.worlds);
    let scale = (e.scale / n).max(1.0);
    Some((e.mean - z * e.se()) / scale - 0.005 / n.sqrt())
}

fn closing_bid(e: Edge, sunk: i32) -> Option<f64> {
    if e.worlds < 2 { return None; }
    let n = f64::from(e.worlds);
    // Sunk points cannot be won or lost by this terminal choice. Keep the
    // confidence penalty in real points and scale its floor by remaining upside.
    let remaining = (e.scale / n - f64::from(sunk)).max(1.0);
    Some(e.mean - 0.65 * e.se() - 0.002 * remaining / n.sqrt())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reply(kind: Kind, b: &Engine, legal: &[i32], scores: &[f32], nominal: i32, mut rng: u32,
        policy: &PolicyMap, until: Instant, g: &NnGuidance<'_>, style: TimingStyle,
        timing: &ResourceTiming, inner: &mut Scratch, work: &mut Work) -> i32 {
    let closing = kind == Kind::Closing;
    let (choices, n) = menu::<6>(legal, scores, nominal, if closing { 6 } else { 3 });
    if n < 2 { return nominal; }
    let _outer = RestoreSampler::suspend();
    // A bounded one-ply improvement, not recursive search. Never use the outer
    // deal, its RNG or the inner maximum as an estimate of the actual return.
    let base = NnGuidance { advisor: None, ..*g };
    let mut edges = [Edge::default(); 5];
    for _ in 0..if closing { 3 } else { 5 } {
        if Instant::now() >= until { break; }
        let world = afterstate::public_probe(b, sample_u32(&mut rng));
        let tape = sample_u32(&mut rng);
        let mut row = [None; 6];
        for (slot, &a) in choices[..n].iter().enumerate() {
            let trial = terminal(&world, a, tape, policy, Some(until), Some((&base, style)), timing, Default::default(), inner);
            work.rollouts += u32::from(trial.started);
            work.steps += trial.steps;
            row[slot] = trial.rank;
        }
        if row[..n].iter().any(Option::is_none) { continue; }
        for j in 1..n {
            let mut p = WorldPair::default();
            p.add(row[j].unwrap(), row[0].unwrap());
            edges[j - 1].push(p, 1.0);
        }
        if closing && edges[..n - 1].iter().all(|e| e.worlds >= 2 && e.m2 == 0.0) { break; }
    }
    let mut best = 0.0;
    let mut choice = nominal;
    for j in 1..n {
        let bid = if closing { closing_bid(edges[j - 1], b.score_of()) } else { conservative(edges[j - 1], 0.70) };
        if let Some(v) = bid {
            if v > best { best = v; choice = choices[j]; }
        }
    }
    work.forks += u32::from(edges[0].worlds >= if closing { 2 } else { 4 });
    work.changes += u32::from(choice != nominal);
    choice
}

#[derive(Default)]
pub(super) struct Result {
    pub chosen: Option<usize>,
    pub worlds: usize,
    pub forks: u64,
    pub changes: u64,
    pub rollouts: u64,
    pub steps: u64,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compare(base: &Engine, actions: &[i32], incumbent: usize, bank: &[World],
        max_worlds: usize, workers: usize, mut rng: u32, until: Instant, portfolio: &portfolio::Portfolio,
        lines: &sequence::Sequences, policy: &Arc<PolicyMap>, tx: &mpsc::Sender<Job>, answers: &mpsc::Receiver<Answer>) -> Result {
    let mut result = Result::default();
    if max_worlds < 6 || until.saturating_duration_since(Instant::now()) < Duration::from_millis(12) { return result; }
    let mut finalists = [incumbent; 3];
    let mut original = [0.0; 3];
    let mut nf = 1;
    let limit = if actions.len() >= 5 && workers >= 12 { 3 } else { 2 };
    while nf < limit {
        let mut top = f64::NEG_INFINITY;
        for i in 0..actions.len() {
            if finalists[..nf].contains(&i) { continue; }
            let e = edge(bank, i, incumbent);
            if e.worlds < 4 { continue; }
            let scale = (e.scale / f64::from(e.worlds)).max(1.0);
            let upper = (e.mean + e.se()) / scale;
            if upper < -0.12 || upper <= top { continue; }
            top = upper;
            finalists[nf] = i;
            original[nf] = e.mean / scale;
        }
        if !top.is_finite() { break; }
        nf += 1;
    }
    if nf < 2 { return result; }
    let target = max_worlds.min(24);
    let width = (workers / nf).clamp(1, target);
    let mut sampler = DrawStrata::new(base.pools.deck.len());
    let mut rows = vec![(None, false); width * nf];
    let mut edges = [Edge::default(); 3];
    let mut responsive = [0u32; 3];
    for start in (0..target).step_by(width) {
        if Instant::now() >= until { break; }
        let n = width.min(target - start);
        for w in 0..n {
            let board = Arc::new(sampler.world(base, &mut rng));
            let tape = sample_u32(&mut rng);
            for (j, &arm) in finalists[..nf].iter().enumerate() {
                tx.send(Job::Roll { board: Arc::clone(&board), action: actions[arm], tape, policy: Arc::clone(policy),
                    style: Some(portfolio.style(actions[arm])), backup: Some(Kind::NextHand),
                    line: lines.line(arm), slot: w * nf + j, until }).unwrap();
            }
        }
        for _ in 0..n * nf {
            let Answer::Roll(slot, t) = answers.recv().unwrap() else { unreachable!() };
            rows[slot] = (t.rank, t.nested.changes != 0);
            result.rollouts += u64::from(t.started) + u64::from(t.nested.rollouts);
            result.steps += u64::from(t.steps) + u64::from(t.nested.steps);
            result.forks += u64::from(t.nested.forks);
            result.changes += u64::from(t.nested.changes);
        }
        for row in rows[..n * nf].chunks_exact(nf) {
            if row.iter().any(|r| r.0.is_none()) { continue; }
            for j in 1..nf {
                let mut p = WorldPair::default();
                p.add(row[j].0.unwrap(), row[0].0.unwrap());
                edges[j].push(p, 1.0);
                responsive[j] += u32::from(row[0].1 || row[j].1);
            }
            result.worlds += 1;
        }
    }
    let mut best = 0.0;
    if result.worlds >= 6 {
        for j in 1..nf {
            if responsive[j] < 2 { continue; }
            let mixed = 0.75 * conservative(edges[j], 0.85).unwrap() + 0.25 * original[j];
            if mixed > best { best = mixed; result.chosen = Some(finalists[j]); }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reply_keeps_the_executable_policy_unless_independent_returns_improve_it() {
        assert_eq!(menu::<3>(&[0, 1, -2, -1], &[0.2, 0.3, 0.7, 0.1], 0, 3), ([0, -2, 1], 3));
        let estimated = |gains: &[f64]| {
            let mut e = Edge::default();
            for &gain in gains { e.push(WorldPair { gain, n: 1, scale: 1000., preference: 0 }, 1.0); }
            conservative(e, 0.70)
        };
        assert!(estimated(&[160., 200., 240.]).is_none());
        assert!(estimated(&[160., 200., 240., 165., 220.]).unwrap() > 0.);
        assert!(estimated(&[700., -100., -100., -100., -100.]).unwrap() < 0.);
        let mut late = Edge::default();
        for _ in 0..2 { late.push(WorldPair { gain: 180., scale: 2_000_300., n: 1, preference: 0 }, 1.0); }
        assert!(closing_bid(late, 2_000_000).unwrap() > 0.0);
    }
}
