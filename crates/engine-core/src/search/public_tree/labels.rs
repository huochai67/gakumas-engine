//! Offline one-step policy improvement. The input is a freshly hydrated public screen,
//! never the engine playing the episode. A deal is evidence only if every root finished.
use super::*;

#[derive(Default)]
pub struct LabelWorker {
    scratch: Scratch,
    neutral: PolicyMap,
    totals: Vec<f64>,
    row: Vec<Option<i32>>,
}

fn add_complete(totals: &mut [f64], row: &[Option<i32>]) -> bool {
    if row.len() != totals.len() || row.iter().any(Option::is_none) { return false; }
    for (s, x) in totals.iter_mut().zip(row) { *s += f64::from(x.unwrap()); }
    true
}

fn log_means(totals: &[f64], deals: usize) -> Option<Vec<f32>> {
    (deals != 0).then(|| totals.iter().map(|&s| (s / deals as f64).max(1.0).ln() as f32).collect())
}

impl LabelWorker {
    /// Estimate log(E[terminal score | public screen, root]); each arm has exactly
    /// the same deal/tape/continuation style in each contributing comparison.
    pub fn log_returns(&mut self, screen: &Engine, legal: &[i32], worlds: usize,
                       rng: &mut u32, guide: &NnGuidance<'_>) -> Option<Vec<f32>> {
        if legal.is_empty() || screen.is_finished() { return None; }
        let mut strata = DrawStrata::new(screen.pools.deck.len());
        let timing = ResourceTiming::new(screen);
        // Deterministic work bound: worlds * legal.len() * 160 transitions.
        let phase = (sample_u32(rng) % 6) as usize;
        self.totals.clear();
        self.totals.resize(legal.len(), 0.0);
        let mut complete = 0;
        for i in 0..worlds {
            let world = strata.world(screen, rng);
            let tape = sample_u32(rng);
            let style = match (i % 6 + phase) % 6 {
                0 => TimingStyle::Window,
                3 => TimingStyle::Pace,
                _ => TimingStyle::Network,
            };
            self.row.clear();
            for &root in legal {
                let trial = terminal(&world, root, tape, &self.neutral, None, Some((guide, style)),
                                     &timing, Default::default(), &mut self.scratch);
                self.row.push(trial.rank.map(|r| r.score));
            }
            complete += usize::from(add_complete(&mut self.totals, &self.row));
        }
        log_means(&self.totals, complete)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_after_paired_arithmetic_mean() {
        let mut sums = [0.0; 2];
        assert!(!add_complete(&mut sums, &[Some(1000), None]));
        assert_eq!(log_means(&sums, 0), None);
        assert!(add_complete(&mut sums, &[Some(0), Some(2)]));
        assert!(add_complete(&mut sums, &[Some(8), Some(2)]));
        assert_eq!(log_means(&sums, 2).unwrap(), [4.0f32.ln(), 2.0f32.ln()]);
    }
}
