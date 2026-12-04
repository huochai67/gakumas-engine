//! Root-local antithetic search over the frozen teacher's final action features.
use super::*;
use crate::nn::{actor::DIM, PolicyWorkspace};

type Delta = [f32; DIM];
const ZERO: Delta = [0.; DIM];

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Work {
    pairs_started: u64, pairs_valid: u64, restart_pairs: u64, nonzero_parent_pairs: u64,
    valid_complete_trials: u64, baseline_score: Option<i32>,
    parent_updates: u64, inherited_rank_improvements: u64, inherited_score_improvements: u64,
    network_menus: u64, changed_from_v2_selections: u64, third_or_lower_selections: u64,
    trials_with_third_or_lower: u64, forced_commands: u64, rollout_commands: u64,
    replay_commands: u64, recorded_prompts: u64,
}

struct Trials<'a, 'n> {
    root: &'a Engine, legal: &'a [i32], nn: &'a NnGuidance<'n>, until: Instant,
    ws: PolicyWorkspace, menu: Vec<i32>, commands: Vec<RecordedCommand>,
    stats: SearchStats, work: Work, best: BestLine,
}

impl Trials<'_, '_> {
    fn run(&mut self, delta: Option<&Delta>, select_tape: u32) -> Option<LineRank> {
        if Instant::now() >= self.until { return None; }
        reset_picks(select_tape);
        let mut b = DirectPath.start(self.root);
        self.commands.clear();
        self.stats.rollouts += 1;
        let mut saw_third = false;
        while !b.is_finished() {
            if self.commands.len() == 120 || Instant::now() >= self.until { return None; }
            if !legal_menu(&mut b, &mut self.menu).1 { return None; }
            if self.commands.is_empty() { self.menu.retain(|a| self.legal.contains(a)); }
            let (action, bucket) = self.nn.net.probe_readout_pick(self.nn.vocab, &mut b, &self.menu, &mut self.ws, delta)?;
            if self.menu.len() > 1 {
                self.work.network_menus += 1;
                self.work.changed_from_v2_selections += u64::from(bucket != 0);
                if bucket == 2 {
                    self.work.third_or_lower_selections += 1;
                    self.work.trials_with_third_or_lower += u64::from(!saw_third);
                    saw_third = true;
                }
            }
            if Instant::now() >= self.until { return None; }
            self.work.forced_commands += u64::from(self.menu.len() == 1);
            self.stats.steps += 1;
            self.work.rollout_commands += 1;
            b.step(action).ok()?;
            if !b.unsupported.is_empty() { return None; }
            let selects = if b.select_fired {
                b.select_fired = false;
                PICKS.with_borrow_mut(|p| std::mem::take(&mut p.actual))
            } else { Vec::new() };
            self.work.recorded_prompts += selects.len() as u64;
            self.commands.push(RecordedCommand { action, selects });
        }
        if Instant::now() >= self.until { return None; }
        let first_action = self.commands.first()?.action;
        let rank = LineRank::of(&b);
        let checked = Guide::follow_while(self.root, &self.commands, |_| {
            if Instant::now() >= self.until { return false; }
            self.stats.steps += 1;
            self.work.replay_commands += 1;
            true
        });
        if checked != Some(rank) || Instant::now() >= self.until { return None; }
        self.work.valid_complete_trials += 1;
        if rank > self.best.rank {
            self.best.rank = rank;
            self.best.first_action = first_action;
            std::mem::swap(&mut self.commands, &mut self.best.commands);
        }
        Some(rank)
    }
}

// Both neighbors are constructed from the same pre-pair center, even at the box edges.
fn neighbors(center: &Delta, rng: &mut u32, step: f32) -> [Delta; 2] {
    let mut out = [ZERO; 2];
    for (i, &x) in center.iter().enumerate() {
        let eps = if sample_u32(rng) >> 31 == 0 { step } else { -step };
        out[0][i] = (x + eps).clamp(-3. * step, 3. * step);
        out[1][i] = (x - eps).clamp(-3. * step, 3. * step);
    }
    out
}

pub(super) fn search(root: &Engine, legal: &[i32], nn: &NnGuidance<'_>, tape: u32, until: Instant,
        treatment: bool) -> (BestLine, SearchStats, Work) {
    let mut trials = Trials { root, legal, nn, until, ws: Default::default(), menu: Vec::new(), commands: Vec::new(),
        stats: SearchStats { steps: 0, rollouts: 0 }, work: Work::default(), best: BestLine::empty(-1) };
    if let Some(step) = nn.net.probe_readout_step(nn.vocab).filter(|_| !legal.is_empty() && root.unsupported.is_empty() && !root.is_finished()) {
        let mut parent = ZERO;
        let mut parent_rank = trials.run(None, tape).unwrap_or(LineRank::MIN);
        trials.work.baseline_score = (parent_rank != LineRank::MIN).then_some(parent_rank.score);
        let mut noise = (tape ^ 0x75d2_8af3).max(1);
        let mut picks = (tape ^ 0xc8e4_b691).max(1);
        while Instant::now() < until {
            trials.work.pairs_started += 1;
            let restart = trials.work.pairs_started % 4 == 0;
            let center = if treatment && !restart { &parent } else { &ZERO };
            let inherited = center != &ZERO;
            trials.work.restart_pairs += u64::from(restart);
            trials.work.nonzero_parent_pairs += u64::from(inherited);
            let pair = neighbors(center, &mut noise, step);
            let selects = sample_u32(&mut picks);
            let plus = trials.run(Some(&pair[0]), selects);
            let minus = trials.run(Some(&pair[1]), selects);
            let (Some(plus), Some(minus)) = (plus, minus) else { continue; };
            trials.work.pairs_valid += 1;
            let winner = usize::from(minus > plus);
            let next = plus.max(minus);
            if treatment && next > parent_rank {
                trials.work.parent_updates += 1;
                trials.work.inherited_rank_improvements += u64::from(inherited);
                trials.work.inherited_score_improvements += u64::from(inherited && next.score > parent_rank.score);
                parent = pair[winner];
                parent_rank = next;
            }
        }
    }
    (trials.best, trials.stats, trials.work)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_at_box_edge_moves_inward_without_moving_the_other_neighbor() {
        let mut a = 93;
        let mut b = a;
        let step = 0.25;
        let from_zero = neighbors(&ZERO, &mut a, step);
        let from_edge = neighbors(&[3. * step; DIM], &mut b, step);
        for i in 0..DIM {
            assert_eq!(from_zero[0][i], -from_zero[1][i]);
            let outward = usize::from(from_zero[1][i] > 0.);
            assert_eq!(from_edge[outward][i], 3. * step);
            assert_eq!(from_edge[1 - outward][i], 2. * step);
        }
        assert_eq!(a, b);
    }
}
