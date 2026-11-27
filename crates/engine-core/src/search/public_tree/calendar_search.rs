//! Search joint drink schedules on two synthetic training banks, then price just
//! the frozen winner on a third. None of these returns is a bid in the root race.
use super::branch_policy::Program;
use super::calendar::{Calendar, Space};
use super::*;
use std::sync::{atomic::{AtomicUsize, Ordering::Relaxed}, LazyLock, OnceLock};

#[derive(Default)]
pub struct Fit {
    pub policy: Option<Program>,
    pub candidates: u32,
    pub train_rows: u32,
    pub train_pairs: u32,
    pub train_changes: u32,
    pub test_worlds: u32,
    pub responsive: u32,
    pub changes: u32,
    pub rollouts: u32,
    pub steps: u32,
    pub relative_gain: f64,
    pub relative_se: f64,
    pub proposal: Vec<(u16, u8, i32, u8, u8)>,
}

const STYLES: [TimingStyle; 3] = [TimingStyle::Network, TimingStyle::Window, TimingStyle::Pace];

struct Row { deal: u32, tape: u32, style: usize }

// Disjoint job tags for each bank. A slow game, an unsuccessful mutation, or
// the winner of the first round cannot advance any other world's deal/tape.
fn bank<const N: usize>(seed: u32, tag: u32) -> [Row; N] {
    std::array::from_fn(|i| Row {
        deal: stream(seed, tag + 2*i as u32), tape: stream(seed, tag + 2*i as u32 + 1),
        style: [0, 1, 0, 2][i % 4],
    })
}

struct Race<'a, 'g> {
    base: &'a Engine,
    legal: &'a [i32],
    guide: &'a NnGuidance<'g>,
    bids: &'a [f32],
    timing: ResourceTiming,
    nominal: [i32; 3],
    policy: PolicyMap,
    workers: usize,
}

struct Arm { program: Option<Program>, roots: [i32; 3] }
struct Outcome { rank: Option<LineRank>, changes: u32, steps: u32, started: bool }
#[derive(Default)]
struct Measured { edge: Edge, responsive: u32, changes: u32 }

impl Measured {
    fn scale(&self) -> f64 { (self.edge.scale / f64::from(self.edge.worlds)).max(1.) }
    fn objective(&self) -> f64 { (self.edge.mean - 0.5 * self.edge.se()) / self.scale() }
    fn qualifies(&self) -> bool {
        self.edge.worlds >= 24 && self.responsive >= 8 && self.edge.mean - 1.2 * self.edge.se() > 0.015 * self.scale()
    }
}

// All contenders must face the same complete games. In particular, a failure
// of the *last* contender invalidates this world for the first contender too.
fn compare(row: &[OnceLock<Outcome>], measures: &mut [Measured]) {
    if !row.iter().all(|r| r.get().is_some_and(|t| t.rank.is_some())) { return; }
    let baseline = row[0].get().unwrap().rank.unwrap();
    for (arm, m) in row[1..].iter().zip(measures) {
        let t = arm.get().unwrap();
        let mut pair = WorldPair::default();
        pair.add(t.rank.unwrap(), baseline);
        m.edge.push(pair, 1.);
        m.responsive += u32::from(t.changes != 0);
        m.changes += t.changes;
    }
}

impl Race<'_, '_> {
    fn run(&self, calendars: &[Calendar], rows: &[Row], until: Instant, fit: &mut Fit) -> Vec<Measured> {
        let mut arms = Vec::with_capacity(calendars.len() + 1);
        arms.push(Arm { program: None, roots: self.nominal });
        arms.extend(calendars.iter().map(|c| Arm {
            roots: self.nominal.map(|a| c.act(self.guide.vocab, self.base, self.legal, self.bids, a)),
            program: Some(Program::scheduled(*c)),
        }));
        let n = arms.len();
        let worlds: Vec<_> = rows.iter().map(|r| LazyLock::new(move || afterstate::public_probe(self.base, r.deal))).collect();
        let jobs: Vec<OnceLock<Outcome>> = (0..rows.len()*n).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        // Dispatch row-major, not a lane per schedule: a time cutoff should
        // leave complete comparisons even when a bank has more arms than CPUs.
        std::thread::scope(|scope| {
            for _ in 0..self.workers.min(jobs.len()) {
                scope.spawn(|| {
                    let mut scratch = Scratch::default();
                    while Instant::now() < until {
                        let j = next.fetch_add(1, Relaxed);
                        if j >= jobs.len() { break; }
                        let (i, arm) = (j/n, &arms[j%n]);
                        let row = &rows[i];
                        let world = LazyLock::force(&worlds[i]);
                        let root = arm.roots[row.style];
                        let guide = NnGuidance { priority: arm.program.as_ref(), ..*self.guide };
                        let t = terminal_strict(world, root, row.tape, &self.policy, Some(until),
                            Some((&guide, STYLES[row.style])), &self.timing, Default::default(), &mut scratch);
                        let out = Outcome { rank: t.rank.filter(|_| !t.failed), started: t.started, steps: t.steps,
                            changes: t.calendar_changes + u32::from(root != self.nominal[row.style]) };
                        assert!(jobs[j].set(out).is_ok());
                    }
                });
            }
        });
        let mut measures: Vec<_> = (0..calendars.len()).map(|_| Measured::default()).collect();
        for row in jobs.chunks_exact(n) {
            for t in row.iter().filter_map(OnceLock::get) {
                fit.rollouts += u32::from(t.started);
                fit.steps += t.steps;
            }
            compare(row, &mut measures);
        }
        measures
    }

    fn train(&self, candidates: &[Calendar], rows: &[Row], until: Instant, fit: &mut Fit, keep: usize) -> Vec<Calendar> {
        if candidates.is_empty() || Instant::now() >= until { return Vec::new(); }
        let measures = self.run(candidates, rows, until, fit);
        let complete = measures[0].edge.worlds;
        fit.train_rows += complete;
        fit.train_pairs += complete * candidates.len() as u32;
        fit.train_changes += measures.iter().map(|m| m.changes).sum::<u32>();
        if complete < 4 { return Vec::new(); }
        let mut order: Vec<_> = measures.iter().enumerate().map(|(i, m)| (i, m.objective())).collect();
        order.sort_unstable_by(|(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
        order.into_iter().take(keep).map(|(i, _)| candidates[i]).collect()
    }
}

pub fn fit(base: &Engine, legal: &[i32], g: &NnGuidance<'_>, seed: u32, budget_ms: u64, workers: usize) -> Fit {
    let start = Instant::now();
    let mut fit = Fit::default();
    if base.turn > 3 || base.limit_turn.saturating_sub(base.turn) < 4 || base.is_finished() || workers == 0 || budget_ms == 0
        || g.advisor.is_some() || g.prior.is_some() || g.priority.is_some() { return fit; }
    let mut drinks = legal.iter().copied().filter(|&a| a < -1);
    let Some(first) = drinks.next() else { return fit; };
    if !drinks.any(|a| a != first) { return fit; }
    let duration = Duration::from_millis(budget_ms.min(340));
    let pilot_until = start + duration.mul_f64(0.30);
    let train_until = start + duration.mul_f64(0.66);
    let until = start + duration;
    let pilot = bank::<8>(seed, 0x100);
    let refine = bank::<12>(seed, 0x200);
    let test = bank::<48>(seed, 0x300);
    let mut proposal_rng = stream(seed, 0x401);
    let mut refine_rng = stream(seed, 0x402);
    let Some(space) = Space::new(g.vocab, base) else { return fit; };
    let initial = space.initial(&mut proposal_rng);
    fit.candidates = initial.len() as u32;
    if initial.is_empty() || Instant::now() >= pilot_until { return fit; }
    let timing = ResourceTiming::new(base);
    let mut ws = crate::nn::PolicyWorkspace::default();
    let bids = g.net.action_scores(g.vocab, &mut afterstate::public_probe(base, stream(seed, 0x403)), legal,
        g.val_weight, g.pol_weight, &mut ws);
    if bids.len() != legal.len() || !bids.iter().all(|v| v.is_finite()) { return fit; }
    let nominal = STYLES.map(|s| timing.select(base, legal, bids, s));
    let race = Race { base, legal, guide: g, bids, nominal, timing, policy: PolicyMap::default(), workers: workers.min(32) };
    let elites = race.train(&initial, &pilot, pilot_until, &mut fit, 4);
    if elites.is_empty() || Instant::now() >= train_until { return fit; }
    let refined = space.refine(&elites, &mut refine_rng);
    fit.candidates += refined.iter().filter(|c| !initial.contains(c)).count() as u32;
    let winners = race.train(&refined, &refine, train_until, &mut fit, 1);
    let Some(&winner) = winners.first() else { return fit; };
    fit.proposal = winner.describe();
    if Instant::now() >= until { return fit; }
    let heldout = race.run(&[winner], &test, until, &mut fit);
    let m = &heldout[0];
    fit.test_worlds = m.edge.worlds;
    fit.changes = m.changes;
    fit.responsive = m.responsive;
    if m.edge.worlds >= 2 {
        fit.relative_gain = m.edge.mean / m.scale();
        fit.relative_se = m.edge.se() / m.scale();
    }
    if m.qualifies() { fit.policy = Some(Program::scheduled(winner)); }
    fit
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_contender_discards_whole_row() {
        let out = |score| OnceLock::from(Outcome { rank: Some(LineRank { score, ..LineRank::MIN }), changes: 1, steps: 1, started: true });
        let row = [out(10), out(20), OnceLock::new()];
        let mut m = [Measured::default(), Measured::default()];
        compare(&row, &mut m);
        assert_eq!((m[0].edge.worlds, m[0].responsive), (0, 0));
    }
    #[test]
    fn heldout_requires_support_response_and_margin_after_uncertainty() {
        let evidence = |n, responsive, one_jackpot| {
            let mut m = Measured { responsive, ..Default::default() };
            for i in 0..n {
                let gain = if one_jackpot { if i == 0 { 1000. } else { 0. } } else { 20. };
                m.edge.push(WorldPair { gain, scale: 1000., n: 1, ..Default::default() }, 1.);
            }
            m
        };
        assert!(!evidence(23, 23, false).qualifies());
        assert!(!evidence(24, 7, false).qualifies());
        assert!(!evidence(24, 24, true).qualifies());
        assert!(evidence(24, 8, false).qualifies());
    }
}
