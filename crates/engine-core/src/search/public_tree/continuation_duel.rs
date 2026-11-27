//! Reprice a recalled intent against the new incumbent. Only terminal returns
//! from this screen enter the estimate; positive gain favors the recalled arm.
use super::commitment::Suffix;
use super::*;
use std::sync::{atomic::{AtomicUsize, Ordering::Relaxed}, OnceLock};

const WORLDS: usize = 48;
const STYLES: [TimingStyle; 4] = [TimingStyle::Network, TimingStyle::Window, TimingStyle::Network, TimingStyle::Pace];

#[derive(Default)]
pub(super) struct Outcome {
    pub(super) accepted: bool,
    pub(super) agreement: bool,
    pub(super) pairs: u32,
    pub(super) suffix_pairs: u32,
    pub(super) rollouts: u64,
    pub(super) steps: u64,
    pub(super) gain: f64,
    pub(super) se: f64,
}

#[derive(Default)]
struct Row {
    scores: Option<[i32; 2]>, // [new, recalled], both complete or neither
    suffix: bool,
    rollouts: u32,
    steps: u32,
}

impl Row {
    fn record(&mut self, t: &Trial) -> Option<i32> {
        self.rollouts += u32::from(t.started);
        self.steps += t.steps;
        t.rank.filter(|_| t.started && !t.failed).map(|r| r.score)
    }
}

fn measure<'a>(rows: impl Iterator<Item = &'a Row>, sunk: i32, same_root: bool) -> Outcome {
    let mut out = Outcome::default();
    let mut edge = Edge::default();
    for r in rows {
        out.rollouts += u64::from(r.rollouts);
        out.steps += u64::from(r.steps);
        let Some([new, past]) = r.scores else { continue; };
        edge.push(WorldPair {
            gain: f64::from(past) - f64::from(new),
            scale: (f64::from(past.max(new)) - f64::from(sunk)).max(0.),
            n: 1, preference: 0,
        }, 1.);
        out.suffix_pairs += u32::from(r.suffix);
    }
    out.pairs = edge.worlds;
    out.gain = edge.mean;
    if edge.worlds >= 2 {
        out.se = edge.se();
        let remaining = (edge.scale / f64::from(edge.worlds)).max(1.);
        out.accepted = edge.worlds >= 10 && (!same_root || out.suffix_pairs >= 2)
            && out.gain - 0.75 * out.se > 0.0025 * remaining;
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn price(base: &Engine, actions: &[i32], new: (usize, Suffix), past: (usize, Suffix),
        g: &NnGuidance<'_>, seed: u32, workers: usize, until: Instant) -> Outcome {
    let (Some(&a), Some(&b)) = (actions.get(new.0), actions.get(past.0)) else { return Outcome::default(); };
    let same_root = a == b;
    if same_root && new.1 == past.1 { return Outcome { agreement: true, ..Default::default() }; }
    if workers == 0 || Instant::now() >= until || base.is_finished() || !base.unsupported.is_empty() { return Outcome::default(); }

    // If both tails start with the same intent, executing only that shared
    // prefix is not evidence that either distinctive continuation was available.
    let common = if same_root { new.1.common_prefix(past.1) } else { 0 };
    let arms = [(a, new.1), (b, past.1)];
    let timing = if base.drinks.iter().any(|d| d.uses > 0) { ResourceTiming::new(base) } else { ResourceTiming::default() };
    let policy = PolicyMap::default();
    let sunk = base.score_of();
    let rows: [OnceLock<Row>; WORLDS] = std::array::from_fn(|_| OnceLock::new());
    let next = AtomicUsize::new(0);
    let work = || {
        let mut scratch = Scratch::default();
        while Instant::now() < until {
            let i = next.fetch_add(1, Relaxed);
            if i >= WORLDS { break; }
            let tag = 0xc06d_0000 + 2 * i as u32;
            let world = afterstate::public_probe(base, stream(seed, tag));
            let tape = stream(seed, tag + 1);
            let style = STYLES[i % STYLES.len()];
            let mut run = |(root, suffix)| terminal_committed(&world, root, tape, &policy, Some(until),
                Some((g, style)), &timing, suffix, &mut scratch);
            let j = i % 2;
            let mut row = Row::default();
            let first = run(arms[j]);
            if let Some(x) = row.record(&first) {
                let second = run(arms[1 - j]);
                if let Some(y) = row.record(&second) {
                    row.scores = Some(if j == 0 { [x, y] } else { [y, x] });
                    row.suffix = first.prefix_steps.max(second.prefix_steps) > common;
                }
            }
            assert!(rows[i].set(row).is_ok());
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..workers.min(32) {
            if Instant::now() >= until { break; }
            scope.spawn(&work);
        }
        work();
    });
    measure(rows.iter().filter_map(OnceLock::get), sunk, same_root)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_and_uncertainty_apply_to_completed_pairs_only() {
        let mut rows: [Row; 10] = std::array::from_fn(|_| Row {
            scores: Some([1_000, 1_010]), suffix: true, ..Default::default()
        });
        rows[0].scores = None;
        let few = measure(rows.iter(), 0, true);
        assert_eq!((few.pairs, few.suffix_pairs, few.gain), (9, 9, 10.));
        assert!(!few.accepted);
        for r in &mut rows { r.scores = Some([1_000, 1_000]); }
        rows[0].scores = Some([1_000, 1_090]);
        let noisy = measure(rows.iter(), 0, false);
        assert_eq!(noisy.gain, 9.);
        assert!((noisy.se - 9.).abs() < 1e-9);
        assert!(!noisy.accepted);
    }

    #[test]
    fn price_remaining_points_and_require_evidence_for_a_tail_only_change() {
        let sunk = 1_000_000;
        let mut rows: [Row; 10] = std::array::from_fn(|_| Row {
            scores: Some([sunk + 1_000, sunk + 1_010]), ..Default::default()
        });
        assert!(measure(rows.iter(), sunk, false).accepted);
        assert!(!measure(rows.iter(), 0, false).accepted);
        rows[0].suffix = true;
        assert!(!measure(rows.iter(), sunk, true).accepted);
        rows[1].suffix = true;
        let out = measure(rows.iter(), sunk, true);
        assert!(out.accepted);
        assert_eq!((out.suffix_pairs, out.gain, out.se), (2, 10., 0.));
    }
}
