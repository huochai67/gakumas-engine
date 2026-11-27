//! Pick an executable *continuation* on pilot deals, then discard every pilot
//! score. Evaluation uses disjoint deals: no per-deal choice of the luckiest style.
use super::*;

const STYLES: [TimingStyle; 3] = [TimingStyle::Network, TimingStyle::Window, TimingStyle::Pace];

pub(super) struct Portfolio {
    styles: [TimingStyle; 2], // non-drink and drink first action
    pub worlds: [u32; 2],
    pub trials: u64,
}

impl Default for Portfolio {
    fn default() -> Self { Self { styles: [TimingStyle::Network; 2], worlds: [0; 2], trials: 0 } }
}

impl Portfolio {
    pub fn style(&self, root: i32) -> TimingStyle { self.styles[usize::from(root < -1)] }
    pub fn labels(&self) -> [&'static str; 2] {
        self.styles.map(|s| match s { TimingStyle::Network => "network", TimingStyle::Window => "window", TimingStyle::Pace => "pace" })
    }
}

fn select_style(edges: &[Edge; 2]) -> TimingStyle {
    let mut best = 0.0;
    let mut choice = STYLES[0];
    for (i, &e) in edges.iter().enumerate() {
        if e.worlds < 4 { continue; }
        let n = f64::from(e.worlds);
        let conservative = e.mean - 0.75 * e.se() - 0.01 * (e.scale / n).max(1.0) / n.sqrt();
        if conservative > best { best = conservative; choice = STYLES[i + 1]; }
    }
    choice
}

#[allow(clippy::too_many_arguments)]
pub(super) fn train(base: &Engine, actions: &[i32], by_prior: &[usize], mut rng: u32, max_worlds: usize, workers: usize,
        until: Instant, policy: &Arc<PolicyMap>, jobs: &mpsc::Sender<Job>, answers: &mpsc::Receiver<Answer>, counts: &mut Counts) -> Portfolio {
    // Rotate the two highest-prior first actions in each class. A style for saving
    // a bottle is judged after a non-drink action, not by drinking a different one.
    let mut anchors = [[0; 2]; 2];
    let mut nanchors = [0usize; 2];
    for &i in by_prior {
        let g = usize::from(actions[i] < -1);
        if nanchors[g] < 2 { anchors[g][nanchors[g]] = actions[i]; nanchors[g] += 1; }
    }
    let groups = nanchors.iter().filter(|&&n| n > 0).count();
    let width = (workers / (3 * groups)).clamp(1, max_worlds);
    let mut samples = vec![None; width * 6];
    let mut strat = DrawStrata::new(base.pools.deck.len());
    let mut edges = [[Edge::default(); 2]; 2];
    let mut result = Portfolio::default();
    for start in (0..max_worlds).step_by(width) {
        if Instant::now() >= until { break; }
        let n = width.min(max_worlds - start);
        for w in 0..n {
            let board = Arc::new(strat.world(base, &mut rng));
            let tape = sample_u32(&mut rng);
            for g in 0..2 {
                if nanchors[g] == 0 { continue; }
                let action = anchors[g][(start + w) % nanchors[g]];
                for (k, &style) in STYLES.iter().enumerate() {
                    jobs.send(Job::Roll { board: Arc::clone(&board), action, tape, policy: Arc::clone(policy),
                        slot: w * 6 + g * 3 + k, style: Some(style), backup: None, line: Default::default(), until }).unwrap();
                }
            }
        }
        for _ in 0..n * groups * 3 {
            let Answer::Roll(slot, trial) = answers.recv().unwrap() else { unreachable!() };
            samples[slot] = trial.rank;
            counts.rollouts += u64::from(trial.started);
            result.trials += u64::from(trial.started);
            counts.steps += u64::from(trial.steps);
        }
        for row in samples[..n * 6].chunks_exact(6) {
            for (g, scores) in row.chunks_exact(3).enumerate() {
                let [Some(a), Some(b), Some(c)] = scores else { continue; };
                result.worlds[g] += 1;
                for (edge, &rank) in edges[g].iter_mut().zip([b, c]) {
                    let mut p = WorldPair::default();
                    p.add(rank, *a);
                    edge.push(p, 1.0);
                }
            }
        }
    }
    result.styles = edges.each_ref().map(select_style);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_lucky_timing_does_not_replace_a_reproducible_gain() {
        let arm = |gains: [f64; 4]| {
            let mut e = Edge::default();
            for gain in gains { e.push(WorldPair { gain, scale: 1000., n: 1, preference: 0 }, 1.); }
            e
        };
        assert_eq!(select_style(&[arm([400., -40., -40., -40.]), arm([30., 40., 30., 40.])]), TimingStyle::Pace);
        assert_eq!(select_style(&[arm([0.;4]), arm([-1.;4])]), TimingStyle::Network);
    }
}
