//! Cold, single-worker comparison. A bid gap schedules a trial; only a replayed
//! terminal rank buys a beam seat. Each seat owns the checkpoints for its own line.
use super::*;
use std::rc::Rc;

const WIDTH: usize = 2;
const MAX_COMMANDS: usize = 120;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    method: &'static str,
    score: i32,
    first: i32,
    first_selects: Vec<Vec<usize>>,
    // Search trajectory attempts (not replay). search_ms includes the final audit.
    steps: u64,
    rollouts: u64,
    search_ms: f64,
    verify_commands: usize,
    verify_prompts: usize,
    // Terminal branch rollouts, including those too weak to warrant materialization.
    completed_children: u64,
    // Greatest depth admitted to a beam, and depth of the absolute winner.
    depth: usize,
    winner_depth: usize,
}

// sample_teacher already caps a trajectory at 120; a resumed suffix has less room.
#[derive(Clone, Copy)]
struct SuffixBound { until: Instant, stop_step: u64 }

impl NrpaBound for SuffixBound {
    fn expired(self, stats: &SearchStats) -> bool { stats.steps >= self.stop_step || Instant::now() >= self.until }
    fn remaining(self, stats: &SearchStats) -> u64 {
        if Instant::now() >= self.until { 0 } else { self.stop_step.saturating_sub(stats.steps) }
    }
    fn share(self, stats: &SearchStats, n: u32) -> Self {
        Self { until: self.until.share(stats, n), stop_step: self.remaining(stats) / u64::from(n) }
    }
}

struct Node { guide: Rc<Guide>, from: usize }
struct Fork { pivot: usize, action: i32, gap: f32 }

// The strict comparison in sample_teacher keeps the earliest physical menu entry
// on ties. In particular, two slots for copies of one skill are distinct choices.
fn runner(actions: &[i32], bids: &[f32], played: i32) -> Option<(i32, f32)> {
    let first = actions.iter().position(|&action| action == played)?;
    let mut other = if first == 0 { 1 } else { 0 };
    for (i, &bid) in bids.iter().enumerate() {
        if bid > bids[first] || (i < first && bid == bids[first]) { return None; }
        if i != first && bid > bids[other] { other = i; }
    }
    Some((actions[other], bids[first] - bids[other]))
}

impl Node {
    fn forks(&self, legal: &[i32], until: Instant, actions: &mut Vec<i32>,
             mut propose: impl FnMut(&mut Engine, &[i32], i32) -> Option<(i32, f32)>) -> Vec<Fork> {
        let mut forks = Vec::new();
        for pivot in self.from..self.guide.commands.len() {
            if Instant::now() >= until { break; }
            let mut b = self.guide.before[pivot].clone();
            if !legal_menu(&mut b, actions).1 { continue; }
            if pivot == 0 { actions.retain(|a| legal.contains(a)); }
            if actions.len() > 1 {
                if let Some((action, gap)) = propose(&mut b, actions, self.guide.commands[pivot].action) {
                    forks.push(Fork { pivot, action, gap });
                }
            }
        }
        forks.sort_unstable_by(|a, b| a.gap.total_cmp(&b.gap).then(a.pivot.cmp(&b.pivot)));
        forks
    }

    fn child(&self, fork: &Fork, legal: &[i32], line: &mut BestLine, until: Instant) -> Option<Self> {
        if line.commands.first()?.action != fork.action || fork.pivot + line.commands.len() > MAX_COMMANDS { return None; }
        let guide = self.guide.splice_while(fork.pivot, legal, &mut line.commands, line.rank, || Instant::now() < until)?;
        (Instant::now() < until).then(|| Self { guide: Rc::new(guide), from: fork.pivot + 1 })
    }
}

#[derive(Default)]
struct BranchWork { completed: u64, depth: usize, winner_depth: usize }

type Plan = (LineRank, Vec<RecordedCommand>);

fn discrepancy(root: &Engine, legal: &[i32], nn: &NnGuidance<'_>, tape: u32, until: Instant,
               stats: &mut SearchStats, work: &mut BranchWork) -> Option<Plan> {
    let mut rng = tape.max(1);
    let mut ws = crate::nn::PolicyWorkspace::default();
    let pilot = sample_teacher(root, legal, nn, &mut rng, false, uniform_teacher_draw, until, stats, &mut ws, |_, _, _, _| {});
    if Instant::now() >= until || !legal.contains(&pilot.commands.first()?.action) { return None; }
    let mut before = Vec::with_capacity(pilot.commands.len());
    let rank = Guide::follow_while(root, &pilot.commands, |b| {
        if Instant::now() >= until { return false; }
        before.push(b.clone());
        true
    })?;
    if rank != pilot.rank || Instant::now() >= until { return None; }
    let mut best = Rc::new(Guide { before, rank, commands: pilot.commands });
    let mut beam = vec![Node { guide: Rc::clone(&best), from: 0 }];
    let mut actions = Vec::with_capacity(12);
    let mut depth = 0;
    while !beam.is_empty() && Instant::now() < until {
        depth += 1;
        let mut sites: Vec<_> = beam.iter().map(|node| node.forks(legal, until, &mut actions, |b, a, played| {
            runner(a, teacher_bids(nn, b, a, &mut ws)?, played)
        }).into_iter()).collect();
        let mut next: Vec<Node> = Vec::with_capacity(WIDTH);
        // One attempt per parent per round: a long suffix on the first parent
        // must not consume the whole level before the second gets its first shot.
        loop {
            let mut attempted = false;
            for (parent, sites) in beam.iter().zip(&mut sites) {
                if Instant::now() >= until { break; }
                let Some(fork) = sites.next() else { continue; };
                attempted = true;
                let bound = SuffixBound { until, stop_step: stats.steps + (MAX_COMMANDS - fork.pivot) as u64 };
                let mut line = sample_teacher(&parent.guide.before[fork.pivot], &[fork.action], nn, &mut rng,
                    false, uniform_teacher_draw, bound, stats, &mut ws, |_, _, _, _| {});
                if line.rank == LineRank::MIN || Instant::now() >= until { continue; }
                let seat = next.partition_point(|n| n.guide.rank >= line.rank);
                if seat == WIDTH { work.completed += 1; continue; }
                let Some(child) = parent.child(&fork, legal, &mut line, until) else { continue; };
                work.completed += 1;
                work.depth = depth;
                if child.guide.rank > best.rank {
                    best = Rc::clone(&child.guide);
                    work.winner_depth = depth;
                }
                if next.len() == WIDTH { next.pop(); }
                next.insert(seat, child);
            }
            if !attempted || Instant::now() >= until { break; }
        }
        beam = next;
    }
    drop(beam);
    let guide = Rc::into_inner(best)?;
    Some((guide.rank, guide.commands))
}


pub fn measure(root: &Engine, public: &[i32], ms: u64, tape: u32, order: u8, hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Vec<Arm>> {
    if ms == 0 { return Err("teacher discrepancy needs a positive time budget".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let budget = Duration::from_millis(ms);
    let mut arms = Vec::with_capacity(3);
    for i in 0..3 {
        let start = Instant::now();
        let deadline = start.checked_add(budget).ok_or("teacher discrepancy deadline overflow")?;
        // All searches, including the unmodified menu control, have the same
        // cut-off. The final 5% is reserved, not added, for independent replay.
        let until = deadline - budget / 20;
        reset_picks(tape);
        let mut stats = SearchStats { steps: 0, rollouts: 0 };
        let mut work = BranchWork::default();
        let (method, (rank, mut commands)) = match (usize::from(order) + i) % 3 {
            0 => {
                let (line, s) = teacher_policy::search(root, &legal, until, tape, nn, teacher_policy::Prior::Menu);
                stats = s;
                ("menu", (line.rank, line.commands))
            }
            1 => {
                let (line, s) = teacher_policy::restarts(root, &legal, nn, tape, until);
                stats = s;
                ("noisy", (line.rank, line.commands))
            }
            _ => ("discrepancy", discrepancy(root, &legal, nn, tape, until, &mut stats, &mut work)
                .ok_or("discrepancy pilot did not replay in time")?),
        };
        let first = commands.first().map(|c| c.action).filter(|a| legal.contains(a));
        let verify_commands = commands.len();
        let verify_prompts = commands.iter().map(|c| c.selects.len()).sum();
        let first = first.ok_or_else(|| format!("{method} has no terminal plan with a legal first move"))?;
        if verify_commands > MAX_COMMANDS || Instant::now() >= deadline ||
            Guide::follow_while(root, &commands, |_| Instant::now() < deadline) != Some(rank) || Instant::now() >= deadline {
            return Err(format!("{method} failed its timed original-root terminal/Select replay").into());
        }
        arms.push(Arm { method, score: rank.score, first, first_selects: std::mem::take(&mut commands[0].selects),
            steps: stats.steps, rollouts: stats.rollouts, search_ms: start.elapsed().as_secs_f64() * 1000.0,
            verify_commands, verify_prompts, completed_children: work.completed, depth: work.depth, winner_depth: work.winner_depth });
    }
    Ok(arms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_forks_compose_on_their_own_checkpoints() {
        let mut root = super::super::super::tests::juice_root();
        root.drinks.push(Drink::new(data!("juice")).unwrap());
        let until = Instant::now() + Duration::from_secs(5);
        let cmd = |action| RecordedCommand { action, selects: Vec::new() };
        let legal = [-1, -3]; // Slot -2 is native but not offered at the public root.
        let pilot = Node { guide: Rc::new(Guide::replay(&root, &legal, vec![cmd(-1)]).unwrap()), from: 0 };
        let forks = |node: &Node| node.forks(&legal, until, &mut Vec::new(), |_, actions, played| {
            let bids: Vec<_> = actions.iter().map(|&a| if a == -1 { 1.0 } else { 0.0 }).collect();
            runner(actions, &bids, played)
        });
        let play = |node: &Node, fork: &Fork| {
            let commands = vec![cmd(fork.action), cmd(-1)];
            let rank = Guide::follow(&node.guide.before[fork.pivot], &commands, |_| ()).unwrap();
            node.child(fork, &legal, &mut BestLine { rank, first_action: fork.action, commands, seq: Default::default() }, until).unwrap()
        };
        let sites = forks(&pilot);
        assert_eq!(sites.iter().map(|f| (f.pivot, f.action)).collect::<Vec<_>>(), [(0, -3)]);
        let branch = play(&pilot, &sites[0]);
        let sites = forks(&branch);
        assert_eq!(sites.iter().map(|f| (f.pivot, f.action)).collect::<Vec<_>>(), [(1, -2)]);
        let two = play(&branch, &sites[0]);
        assert_eq!(two.guide.commands.iter().map(|c| c.action).collect::<Vec<_>>(), [-3, -2, -1]);
        assert_eq!(Guide::follow(&root, &two.guide.commands, |_| ()).unwrap().score, 150);
        assert!(forks(&two).is_empty());
        assert_eq!(runner(&[-2, -3, -1], &[1.0, 1.0, 2.0], -1), Some((-2, 1.0)));
        assert_eq!(runner(&[-2, -3, -1], &[2.0, 2.0, 1.0], -3), None);
    }
}
