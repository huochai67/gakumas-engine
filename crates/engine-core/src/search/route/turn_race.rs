//! Race explicit alternatives at the decision we are about to issue. In contrast to a
//! waypoint sampled from a full trajectory, each first action gets its own checkpoint
//! and continuation policy before any score comparison or incumbent adoption.
use super::*;
use std::sync::Mutex;

const ROOTS: usize = 4;
const WIDTH: usize = 8;

pub(super) fn lane(ti: usize, workers: usize) -> bool {
    ti % 8 == 5 && ti / 8 < workers / 8
}

struct Arm {
    board: Engine,
    prefix: Vec<RecordedCommand>,
    best: LineRank,
    policy: PolicyMap,
}

impl Arm {
    // The action comes from this exact board's menu. Freeze all of its ordered
    // Selects too, with the worker's actual hosted rule installed throughout.
    fn after(before: &Engine, prefix: &[RecordedCommand], action: i32) -> Option<Self> {
        let mut board = before.clone();
        board.select_live = true;
        board.select_fired = false;
        let ok = board.step(action).is_ok();
        board.select_live = false;
        let selects = if board.select_fired {
            board.select_fired = false;
            PICKS.with_borrow_mut(|p| std::mem::take(&mut p.actual))
        } else { Vec::new() };
        if !ok { return None; }
        let mut commands = Vec::with_capacity(prefix.len() + 1);
        commands.extend_from_slice(prefix);
        commands.push(RecordedCommand { action, selects });
        Some(Self { board, prefix: commands, best: LineRank::MIN, policy: PolicyMap::default() })
    }
}

// Partial shuffle of a unique native menu, so a wide menu costs at most n draws
// and physically distinct slots are not merged on an approximate state key.
fn draw<'a>(actions: &'a mut [i32], n: usize, rng: &mut u32) -> &'a [i32] {
    let n = n.min(actions.len());
    for i in 0..n {
        let j = i + index(rng, actions.len() - i);
        actions.swap(i, j);
    }
    &actions[..n]
}

enum Mode<'a> {
    Live { deadline: Instant, elite: &'a Mutex<Option<Arc<Guide>>> },
    Fixed { limit: u64, best: &'a mut BestLine },
}

struct Race<'a> {
    root: &'a Engine,
    legal: &'a [i32],
    warm: &'a PolicyMap,
    mode: Mode<'a>,
    rng: &'a mut u32,
    stats: SearchStats,
}

impl Race<'_> {
    fn end_steps(&self) -> u64 {
        match self.mode { Mode::Fixed { limit, .. } => limit, Mode::Live { .. } => u64::MAX }
    }

    fn expired(&self) -> bool {
        matches!(self.mode, Mode::Live { deadline, .. } if Instant::now() >= deadline)
    }

    fn can_step(&self) -> bool { self.stats.steps < self.end_steps() && !self.expired() }

    fn offer(&mut self, arm: &Arm, tail: &[RecordedCommand]) {
        match &mut self.mode {
            Mode::Live { deadline, elite } => offer(self.root, self.legal, &arm.prefix, tail, arm.best, elite, *deadline),
            Mode::Fixed { best, .. } if arm.best > best.rank => {
                best.rank = arm.best;
                best.first_action = arm.prefix[0].action;
                best.commands.clear();
                best.commands.extend_from_slice(&arm.prefix);
                best.commands.extend_from_slice(tail);
            }
            Mode::Fixed { .. } => {}
        }
    }

    fn sample(&mut self, arm: &mut Arm, temp: f32) {
        if self.expired() { return; }
        if arm.board.is_finished() {
            arm.best = LineRank::of(&arm.board);
            self.offer(arm, &[]);
            return;
        }
        let prior = if arm.policy.is_empty() { self.warm } else { &arm.policy };
        let limit = self.end_steps();
        if self.stats.steps >= limit { return; }
        let line = playout_credits::<false>(&arm.board, prior, self.rng, None, temp, &mut self.stats, limit);
        // A capped/failed rollout has rank MIN. The command bound is for the
        // whole path, not a fresh allowance of 120 after each prefix.
        if line.rank <= arm.best || arm.prefix.len() + line.commands.len() > 120 || self.expired() { return; }
        arm.best = line.rank;
        self.offer(arm, &line.commands);
        // Distil only the arm's own record-setting suffix, including its Selects.
        // No copy of the incumbent's policy or a full Guide per contestant.
        arm.policy.clear();
        adapt(&mut arm.policy, &line.seq, 2.8);
    }

    fn open_field(&mut self, roots: &mut [i32], menu: &mut Vec<i32>, field: &mut Vec<Arm>) {
        field.clear();
        for &a in draw(roots, ROOTS, self.rng) {
            if !self.can_step() { return; }
            self.stats.steps += 1;
            if let Some(mut arm) = Arm::after(self.root, &[], a) {
                self.sample(&mut arm, 1.0);
                field.push(arm);
            }
        }
        // Give same-turn siblings their own budgets. A forced sole follow-up
        // would just duplicate the parent's search; don't spend a seat on it.
        for i in 0..field.len() {
            if !self.can_step() || field.len() == WIDTH { break; }
            if field[i].board.turn != self.root.turn || field[i].board.is_finished() { continue; }
            legal_actions_into(&mut field[i].board, menu);
            if menu.len() < 2 { continue; }
            for &a in draw(menu, 2.min(WIDTH - field.len()), self.rng) {
                if !self.can_step() { return; }
                self.stats.steps += 1;
                if let Some(mut arm) = Arm::after(&field[i].board, &field[i].prefix, a) {
                    self.sample(&mut arm, 1.0);
                    field.push(arm);
                }
            }
        }
    }
}

pub(super) fn search(root: &Engine, legal: &[i32], warm: Option<&PolicyMap>, elite: &Mutex<Option<Arc<Guide>>>,
                     rng: &mut u32, deadline: Instant) -> Option<u64> {
    let cold = PolicyMap::default();
    run(root, legal, warm.unwrap_or(&cold), rng, Mode::Live { deadline, elite }).map(|s| s.rollouts)
}

pub(super) fn fixed(root: &Engine, legal: &[i32], limit: u64, tape: u32) -> (BestLine, SearchStats) {
    let mut best = BestLine::empty(-1);
    let mut rng = tape.max(1);
    let stats = run(root, legal, &PolicyMap::default(), &mut rng, Mode::Fixed { limit, best: &mut best });
    (best, stats.unwrap_or(SearchStats { rollouts: 0, steps: 0 }))
}

fn run(root: &Engine, legal: &[i32], warm: &PolicyMap, rng: &mut u32, mode: Mode<'_>) -> Option<SearchStats> {
    if root.is_finished() { return None; }
    let mut roots = Vec::new();
    legal_actions_into(&mut root.clone(), &mut roots);
    roots.retain(|a| legal.contains(a));
    if roots.len() < 3 { return None; } // leave the lane to its normal worker
    let mut race = Race { root, legal, warm, mode, rng, stats: SearchStats { rollouts: 0, steps: 0 } };
    let mut field = Vec::with_capacity(WIDTH);
    let mut active = Vec::with_capacity(WIDTH);
    let mut menu = Vec::with_capacity(12);
    while race.can_step() {
        race.open_field(&mut roots, &mut menu, &mut field);
        active.clear();
        active.extend((0..field.len()).filter(|&i| field[i].best != LineRank::MIN && !field[i].board.is_finished()));
        let mut visits = 2;
        while !active.is_empty() && race.can_step() {
            // Successive halving on attainable peaks, not mean returns. Double the
            // visits per survivor, then reopen the draw rather than train one root forever.
            for j in 0..visits {
                for &i in &active {
                    if !race.can_step() { return Some(race.stats); }
                    race.sample(&mut field[i], [1.0, 0.7, 1.3][j % 3]);
                }
            }
            if active.len() == 1 { break; }
            active.sort_unstable_by_key(|&i| std::cmp::Reverse(field[i].best));
            active.truncate(active.len().div_ceil(2));
            visits *= 2;
        }
    }
    Some(race.stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_roots_and_distinct_second_commands_get_terminal_witnesses() {
        let mut root = super::super::tests::juice_root();
        for _ in 0..2 { root.drinks.push(Drink::new(data!("juice")).unwrap()); }
        let public = [-1, -2, -3]; // -4 is native legal, but only after the first decision.
        let cold = PolicyMap::default();
        let elite = Mutex::new(None);
        let mut rng = 19;
        let mode = Mode::Live { deadline: Instant::now() + Duration::from_secs(1), elite: &elite };
        let mut race = Race { root: &root, legal: &public, warm: &cold, mode, rng: &mut rng,
                              stats: SearchStats { rollouts: 0, steps: 0 } };
        let mut field = Vec::new();
        let mut roots = public;
        race.open_field(&mut roots, &mut Vec::new(), &mut field);
        assert_eq!(field.len(), 7); // three first actions, and two siblings after each drink
        for &a in &public {
            assert_eq!(field.iter().filter(|arm| arm.prefix.len() == 1 && arm.prefix[0].action == a).count(), 1);
        }
        for &a in &[-2, -3] {
            let mut children = field.iter().filter(|arm| arm.prefix.len() == 2 && arm.prefix[0].action == a);
            let first = children.next().unwrap().prefix[1].action;
            assert_ne!(children.next().unwrap().prefix[1].action, first);
            assert!(children.next().is_none());
        }
        assert!(field.iter().all(|arm| arm.best != LineRank::MIN));
        let winner = elite.into_inner().unwrap().unwrap();
        assert_eq!(Guide::replay(&root, &public, winner.commands.clone()).unwrap().rank, winner.rank);
        assert!(root.drinks.iter().all(|d| d.uses == 1));
    }

    #[test]
    fn terminal_prefix_on_last_credit_is_kept() {
        let root = super::super::tests::juice_root();
        let mut best = BestLine::empty(-1);
        let mut rng = 19;
        let cold = PolicyMap::default();
        let mode = Mode::Fixed { limit: 1, best: &mut best };
        let mut race = Race { root: &root, legal: &[-1], warm: &cold, mode, rng: &mut rng,
                              stats: SearchStats { rollouts: 0, steps: 0 } };
        race.open_field(&mut [-1], &mut Vec::new(), &mut Vec::new());
        assert_eq!(race.stats.steps, 1);
        assert_eq!(best.commands.len(), 1);
        assert_ne!(best.rank, LineRank::MIN);
    }
}
