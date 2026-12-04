//! A cold sequential sweep: a teacher bid buys a trial, not a move. Keep the
//! complete executable suffix as a standing bid while pricing all its siblings.
use super::*;

const HORIZON: usize = 120;

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct SweepWork {
    initial_score: Option<i32>,
    decisions: u64,       // Distinct non-forced cursor sites where a trial actually started.
    trials: u64,          // Forced alternative attempts, excluding the greedy pilot.
    complete_trials: u64, // In-horizon, on-time simulator terminals (including non-improvers).
    accepted: u64,        // One winner per site, never the transient leaders of a tournament.
    accepted_outside_two: u64,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    mode: &'static str,
    score: i32,
    first: i32,
    first_selects: Vec<Vec<usize>>,
    steps: u64, // Teacher trajectory command attempts, excluding deterministic replay.
    rollouts: u64,
    search_ms: f64,
    verify_commands: usize,
    verify_prompts: usize,
    #[serde(flatten)]
    sweep: SweepWork,
}

// sample_teacher starts a fresh trajectory from each checkpoint. Its local
// 120-command cap alone would let a resumed trial overspend the whole horizon.
#[derive(Clone, Copy)]
struct SuffixBudget { until: Instant, cap: StepCap }

impl NrpaBound for SuffixBudget {
    fn expired(self, s: &SearchStats) -> bool { self.cap.expired(s) || self.until.expired(s) }
    fn remaining(self, s: &SearchStats) -> u64 { if self.until.expired(s) { 0 } else { self.cap.remaining(s) } }
    fn share(self, s: &SearchStats, n: u32) -> Self { Self { until: self.until.share(s, n), cap: self.cap.share(s, n) } }
}

fn branch_tape(tape: u32, depth: usize, action: i32) -> u32 {
    let mut seed = tape ^ (depth as u32).wrapping_mul(0x9e37_79b9) ^ (action as u32).wrapping_mul(0x85eb_ca6b);
    sample_u32(&mut seed)
}

fn reproduces(board: &Engine, commands: &[RecordedCommand], rank: LineRank, room: usize, until: Instant) -> bool {
    rank != LineRank::MIN && !commands.is_empty() && commands.len() <= room && Instant::now() < until
        && Guide::follow_while(board, commands, |_| Instant::now() < until) == Some(rank) && Instant::now() < until
}

// teacher_bids guarantees finite bids. Numeric comparison, rather than total_cmp,
// also treats signed zeros as a tie, just like sample_teacher's strict `>`.
fn ranked_indices(bids: &[f32], indices: &mut Vec<usize>) {
    indices.clear();
    indices.extend(0..bids.len());
    indices.sort_unstable_by(|&i, &j| bids[j].partial_cmp(&bids[i]).unwrap().then(i.cmp(&j)));
}

// The ranking, checkpoint and incumbent action on entry stay fixed for the
// entire tournament. A provisional improvement changes only the price to beat.
fn compete(board: &Engine, depth: usize, incumbent: &mut BestLine, ranked: impl Iterator<Item = i32>,
           until: Instant, work: &mut SweepWork, mut finish: impl FnMut(i32) -> BestLine) {
    let standing = incumbent.commands[depth].action;
    let room = HORIZON - depth;
    let mut price = incumbent.rank;
    let mut winner = None;
    let before = work.trials;
    for (place, action) in ranked.enumerate() {
        if Instant::now() >= until { break; }
        if action == standing { continue; }
        work.trials += 1;
        let line = finish(action);
        if Instant::now() >= until { break; }
        if line.rank == LineRank::MIN || line.commands.first().is_none_or(|c| c.action != action) || line.commands.len() > room { continue; }
        work.complete_trials += 1;
        if line.rank > price && reproduces(board, &line.commands, line.rank, room, until) {
            price = line.rank;
            winner = Some((place, line.commands));
        }
    }
    work.decisions += u64::from(work.trials != before);
    if let Some((place, mut suffix)) = winner {
        incumbent.rank = price;
        if depth == 0 {
            incumbent.first_action = suffix[0].action;
            incumbent.commands = suffix;
        } else {
            incumbent.commands.truncate(depth);
            incumbent.commands.append(&mut suffix);
        }
        work.accepted += 1;
        work.accepted_outside_two += u64::from(place >= 2);
    }
}

#[allow(clippy::too_many_arguments)]
fn sweep(root: &Engine, legal: &[i32], nn: &NnGuidance<'_>, tape: u32, width: usize, until: Instant,
         stats: &mut SearchStats, work: &mut SweepWork) -> R<BestLine> {
    let mut rng = tape.max(1);
    let mut ws = crate::nn::PolicyWorkspace::default();
    let mut best = sample_teacher(root, legal, nn, &mut rng, false, uniform_teacher_draw, until, stats, &mut ws, |_, _, _, _| {});
    if best.commands.first().is_none_or(|c| !legal.contains(&c.action)) || !reproduces(root, &best.commands, best.rank, HORIZON, until) {
        return Err("fortified greedy pilot did not replay in time".into());
    }
    work.initial_score = Some(best.rank.score);
    let mut board = root.clone();
    board.select_live = false;
    let (mut actions, mut indices) = (Vec::with_capacity(12), Vec::with_capacity(12));
    let mut depth = 0;
    while depth < best.commands.len() && Instant::now() < until {
        if !legal_menu(&mut board, &mut actions).1 { return Err("incomplete fortified cursor menu".into()); }
        if depth == 0 { actions.retain(|a| legal.contains(a)); }
        if !actions.contains(&best.commands[depth].action) { return Err("fortified cursor lost its verified action".into()); }
        if actions.len() > 1 {
            let bids = teacher_bids(nn, &mut board, &actions, &mut ws).ok_or("invalid fortified cursor bids")?;
            ranked_indices(bids, &mut indices);
            compete(&board, depth, &mut best, indices.iter().take(width).map(|&i| actions[i]), until, work, |a| {
                let mut rng = branch_tape(tape, depth, a);
                reset_picks(rng);
                let cap = StepCap(stats.steps + (HORIZON - depth) as u64);
                sample_teacher(&board, &[a], nn, &mut rng, false, uniform_teacher_draw, SuffixBudget { until, cap }, stats, &mut ws, |_, _, _, _| {})
            });
        }
        if Instant::now() >= until { break; }
        // This exact action AND its ordered Selects passed strict replay on this
        // checkpoint. Commit once, not once per provisional winner.
        let next = &best.commands[depth];
        board.step_with_selects(next.action, next.selects.clone())?;
        depth += 1;
    }
    Ok(best)
}

// A team needs the single candidate, not the two control runs or a second
// clock. Its ordinary discovery admission builds and verifies the full Guide.
pub(in crate::search::route) fn narrow_seed(root: &Engine, legal: &[i32], nn: &NnGuidance<'_>, tape: u32, until: Instant) -> (BestLine, SearchStats) {
    reset_picks(tape);
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let line = sweep(root, legal, nn, tape, 2, until, &mut stats, &mut SweepWork::default())
        .unwrap_or_else(|_| BestLine::empty(-1));
    (line, stats)
}

pub fn measure(root: &Engine, public: &[i32], ms: u64, tape: u32, order: u8, hold: Option<usize>, nn: &NnGuidance<'_>) -> R<[Arm; 3]> {
    if ms == 0 { return Err("fortified needs a positive time budget".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let budget = Duration::from_millis(ms);
    let run = |mode| -> R<Arm> {
        let start = Instant::now();
        let deadline = start.checked_add(budget).ok_or("fortified deadline overflow")?;
        let until = deadline - budget / 20;
        reset_picks(tape);
        let mut work = SweepWork::default();
        let (mut line, stats) = if mode == "noisy" {
            teacher_policy::restarts(root, &legal, nn, tape, until)
        } else {
            let mut stats = SearchStats { steps: 0, rollouts: 0 };
            let width = if mode == "topTwo" { 2 } else { usize::MAX };
            (sweep(root, &legal, nn, tape, width, until, &mut stats, &mut work)?, stats)
        };
        let first = line.commands.first().map(|c| c.action).filter(|a| legal.contains(a))
            .ok_or_else(|| format!("{mode} lacks a terminal plan with a public first move"))?;
        let verify_commands = line.commands.len();
        let verify_prompts = line.commands.iter().map(|c| c.selects.len()).sum();
        if !reproduces(root, &line.commands, line.rank, HORIZON, deadline) {
            return Err(format!("{mode} failed its timed original-root terminal/Select replay"));
        }
        let finish = Instant::now();
        if finish >= deadline { return Err(format!("{mode} exceeded its final verification deadline")); }
        Ok(Arm { mode, score: line.rank.score, first, first_selects: std::mem::take(&mut line.commands[0].selects),
            steps: stats.steps, rollouts: stats.rollouts, search_ms: (finish - start).as_secs_f64() * 1000.0,
            verify_commands, verify_prompts, sweep: work })
    };
    let mut modes = ["noisy", "topTwo", "full"];
    modes.rotate_left(usize::from(order % 3));
    Ok([run(modes[0])?, run(modes[1])?, run(modes[2])?])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terminal(board: &Engine, actions: &[i32]) -> BestLine {
        let commands: Vec<_> = actions.iter().map(|&action| RecordedCommand { action, selects: Vec::new() }).collect();
        let rank = Guide::follow(board, &commands, |_| ()).unwrap();
        BestLine { rank, first_action: actions[0], commands, seq: Default::default() }
    }

    #[test]
    fn third_ranked_setup_beats_an_improving_sibling_and_carries_its_conversion() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"small","produceDrinkEffectIds":["gain"]},
            {"id":"convert","produceDrinkEffectIds":["pay"]},{"id":"block","produceDrinkEffectIds":["give"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamAggressive","effectValue1":1,"effectCount":1},
            {"id":"pay","effectType":"ExamLessonDependBlock","effectValue1":1000,"effectValue2":1000,"effectCount":1},
            {"id":"give","effectType":"ExamBlockFix","effectValue1":40,"effectCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let root = Engine::new(Arc::new(master), data!({"startTurn":1,"limitTurn":1,"skipInitialTurnStart":true,
            "stamina":20,"maxStamina":20,"drinks":["small","convert","block"]})).unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        let legal = checked_menu(&mut root.clone(), &[-4, -1, -2]).unwrap(); // convert is masked only here
        assert_eq!(legal, [-2, -4, -1]);
        let mut indices = Vec::new();
        ranked_indices(&[-0.0, 0.0, 1.0], &mut indices);
        let ranked = || indices.iter().map(|&i| legal[i]);
        let trial = |a| match a {
            -2 => terminal(&root, &[-2, -1]),
            -4 => terminal(&root, &[-4, -3, -1]),
            _ => panic!("resampled standing bid or unoffered physical slot"),
        };
        let mut top = terminal(&root, &[-1]);
        let mut full = terminal(&root, &[-1]);
        let initial = top.rank.score;
        let mut w = SweepWork::default();
        compete(&root, 0, &mut top, ranked().take(2), until, &mut w, trial);
        assert!(top.rank.score > initial);
        assert_eq!((top.first_action, w.accepted, w.accepted_outside_two), (-2, 1, 0));
        let mut w = SweepWork::default();
        compete(&root, 0, &mut full, ranked(), until, &mut w, trial);
        assert!(full.rank.score > top.rank.score);
        assert_eq!((full.first_action, w.trials, w.complete_trials, w.accepted, w.accepted_outside_two), (-4, 2, 2, 1, 1));
        let mut cursor = root.clone();
        let first = &full.commands[0];
        cursor.step_with_selects(first.action, first.selects.clone()).unwrap();
        // A new greedy pass would throw away the unspent block. The carried
        // conversion still owns its verified bid even when it is not top two.
        compete(&cursor, 1, &mut full, [-1, -2].into_iter(), until, &mut w, |a| {
            if a == -1 { terminal(&cursor, &[-1]) } else { terminal(&cursor, &[-2, -1]) }
        });
        assert_eq!((w.decisions, w.trials, w.accepted, w.accepted_outside_two), (2, 4, 1, 1));
        assert_eq!(full.commands.iter().map(|c| c.action).collect::<Vec<_>>(), [-4, -3, -1]);
        assert_eq!(Guide::follow(&root, &full.commands, |_| ()), Some(full.rank));
    }

    #[test]
    fn neither_stale_selects_nor_a_partial_or_out_of_budget_terminal_can_buy_a_move() {
        let root = super::super::super::tests::juice_root();
        let good = terminal(&root, &[-2, -1]);
        let until = Instant::now() + Duration::from_secs(5);
        assert!(!reproduces(&root, &good.commands, good.rank, 1, until));
        assert!(!reproduces(&root, &good.commands[..1], good.rank, 2, until));
        assert!(!reproduces(&root, &good.commands, good.rank, 2, Instant::now()));
        let mut bad = good;
        bad.commands[0].selects.push(vec![0]);
        let mut incumbent = terminal(&root, &[-1]);
        let mut work = SweepWork::default();
        let mut once = Some(bad);
        compete(&root, 0, &mut incumbent, [-2, -1].into_iter(), until, &mut work, |_| once.take().unwrap());
        assert_eq!((incumbent.first_action, work.accepted), (-1, 0));
    }
}
