//! Compare BF's strict incumbent repair against one extra, separated physical edit.
use super::*;

struct Edit {
    turn: i32,
    rng: u32,
    applied: bool,
}

impl Edit {
    fn plan(pivot_turn: i32, limit_turn: i32, trial_tape: u32) -> Option<Self> {
        let earliest = pivot_turn.checked_add(2)?;
        if earliest > limit_turn { return None; }
        let mut rng = (trial_tape ^ 0x4d27_ab61).max(1);
        let turn = earliest + index(&mut rng, (limit_turn - earliest + 1) as usize) as i32;
        Some(Self { turn, rng, applied: false })
    }

    fn replace(&mut self, board: &mut Engine, guided: i32, scratch: &mut Vec<i32>) -> Option<i32> {
        if self.applied || board.turn != self.turn { return None; }
        legal_actions_into(board, scratch);
        scratch.retain(|&a| a != guided);
        if scratch.is_empty() { return None; }
        self.applied = true;
        Some(scratch[index(&mut self.rng, scratch.len())])
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Quote {
    first: i32, root_selects: Vec<Vec<usize>>, rank: [i32; 4], score: i32,
    verify_commands: usize, verify_prompts: usize,
}

impl Quote {
    fn from_verified(g: &Guide) -> Self {
        let c = &g.commands[0];
        let r = g.rank;
        Self { first: c.action, root_selects: c.selects.clone(), rank: [r.score, r.drinks_remaining, r.stamina, r.neg_turn],
            score: r.score, verify_commands: g.commands.len(), verify_prompts: g.commands.iter().map(|c| c.selects.len()).sum() }
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Arm {
    double: bool,
    #[serde(flatten)] quote: Quote,
    steps: u64, rollouts: u64, trials: usize, eligible_trials: usize, second_edits: usize, edited_terminals: usize,
    improvements: usize, edited_score_improvements: usize, search_ms: f64, verify_ms: f64,
}

fn arm<const DOUBLE: bool>(root: &Engine, legal: &[i32], initial: &Guide, limit: u64, tape: u32) -> R<Arm> {
    let start = Instant::now();
    let cap = StepCap(limit);
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let (mut actions, mut suffix) = (Vec::with_capacity(12), Vec::with_capacity(40));
    let mut winner = None;
    let mut clock = (tape ^ 0x991d_1c31).max(1);
    let (mut idle, mut trials, mut eligible_trials, mut second_edits, mut edited_terminals) = (0, 0, 0, 0, 0);
    let (mut improvements, mut edited_score_improvements) = (0, 0);
    while !cap.expired(&stats) && idle < 16 {
        let best = winner.as_ref().unwrap_or(initial);
        let (pivot, span, mut rng) = repair_trial(&mut clock, best.commands.len());
        let before = stats.steps;
        // Zero-based odd trials only. Planning consumes neither the BF scheduler,
        // its move draws, nor the trial's freshly reset live Select stream.
        let mut plan = if DOUBLE && trials % 2 == 1 { Edit::plan(best.before[pivot].turn, root.limit_turn, rng) } else { None };
        let rank = if let Some(edit) = &mut plan {
            eligible_trials += 1;
            repair_window_rebound(best, pivot, span, None, legal, &mut rng, &mut actions, &mut suffix, cap, &mut stats,
                |_, _| None, |b, a, menu| edit.replace(b, a, menu))
        } else {
            repair_bounded(best, pivot, span, None, legal, &mut rng, &mut actions, &mut suffix, cap, &mut stats)
        };
        trials += 1;
        let edited = plan.is_some_and(|e| e.applied);
        second_edits += usize::from(edited);
        if let Some(rank) = rank {
            stats.rollouts += 1;
            edited_terminals += usize::from(edited);
            if rank > best.rank {
                if let Some(g) = bridge::checked(best, pivot, legal, &mut suffix, rank, cap, &mut stats) {
                    edited_score_improvements += usize::from(edited && rank.score > best.rank.score);
                    improvements += 1;
                    winner = Some(g);
                }
            }
        }
        idle = if before == stats.steps { idle + 1 } else { 0 };
    }
    let search_ms = start.elapsed().as_secs_f64() * 1000.0;
    if stats.steps != limit { return Err("separated repair did not spend the full repair cap".into()); }
    let verify = Instant::now();
    let best = winner.as_ref().unwrap_or(initial);
    if !legal.contains(&best.commands[0].action) || Guide::follow(root, &best.commands, |_| ()) != Some(best.rank) {
        return Err("separated repair failed original-root verification".into());
    }
    let quote = Quote::from_verified(best);
    let verify_ms = verify.elapsed().as_secs_f64() * 1000.0;
    Ok(Arm { double: DOUBLE, quote, steps: stats.steps, rollouts: stats.rollouts, trials, eligible_trials, second_edits,
        edited_terminals, improvements, edited_score_improvements, search_ms, verify_ms })
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample { pilot: Quote, pilot_rollouts: u64, pilot_ms: f64, pilot_verify_ms: f64, arms: [Arm; 2] }

pub fn measure(root: &Engine, public: &[i32], ms: u64, limit: u64, tape: u32, double_first: bool,
               hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Sample> {
    if ms != 400 || limit != 8192 { return Err("separated-repair requires a 400ms pilot and 8192 repair commands per arm".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let start = Instant::now();
    let route = improve_route_with_auto_hold(root, &legal, &[], ms, team::THREADS, team::LEVEL, team::INNER,
        tape, Some(nn), hold).ok_or("base team produced no route")?;
    let pilot_ms = start.elapsed().as_secs_f64() * 1000.0;
    let verify = Instant::now();
    let guide = Guide::replay(root, &legal, route.commands).filter(|g| g.rank.score == route.score)
        .ok_or("base team pilot failed original-root verification")?;
    let pilot = Quote::from_verified(&guide);
    let pilot_verify_ms = verify.elapsed().as_secs_f64() * 1000.0;
    let plain = || arm::<false>(root, &legal, &guide, limit, tape);
    let double = || arm::<true>(root, &legal, &guide, limit, tape);
    let arms = if double_first { [double()?, plain()?] } else { [plain()?, double()?] };
    Ok(Sample { pilot, pilot_rollouts: route.rollouts, pilot_ms, pilot_verify_ms, arms })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separated_edit_waits_for_target_and_a_physical_sibling_then_fires_once() {
        let mut board = super::super::super::tests::juice_root();
        let mut menu = Vec::new();
        assert!(Edit::plan(board.turn, board.turn + 1, 21).is_none());
        let mut edit = Edit::plan(board.turn, board.turn + 2, 21).unwrap();
        board.turn += 1;
        assert_eq!(edit.replace(&mut board, -1, &mut menu), None);
        board.turn += 1;
        let drinks = std::mem::take(&mut board.drinks);
        assert_eq!(edit.replace(&mut board, -1, &mut menu), None);
        board.drinks = drinks;
        assert_eq!(edit.replace(&mut board, -1, &mut menu), Some(-2));
        assert_eq!(edit.replace(&mut board, -1, &mut menu), None);
    }
}
