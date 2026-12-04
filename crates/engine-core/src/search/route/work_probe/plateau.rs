//! Explore a different path on the same terminal plateau without ever offering a
//! tie to the caller. Both searches start at one guide from the actual timed team.
use super::*;
use std::hash::{DefaultHasher, Hash, Hasher};

// Only a tabu filter. A collision can suppress a neutral proposal, never certify
// a board, a price or even the legality of a move. Include prompt boundaries.
fn stamp(prefix: &[RecordedCommand], suffix: &[RecordedCommand]) -> u64 {
    let mut h = DefaultHasher::new();
    (prefix.len() + suffix.len()).hash(&mut h);
    for c in prefix.iter().chain(suffix) {
        c.action.hash(&mut h);
        c.selects.hash(&mut h);
    }
    h.finish()
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Arm {
    walk: bool, first: i32, score: i32, steps: u64, rollouts: u64, trials: usize,
    equal_ranks: u64, neutral_adoptions: usize, neutral_check_steps: u64,
    improvements: usize, from_neutral: usize, search_ms: f64,
    verify_commands: usize, verify_prompts: usize,
}

fn repair_arm<const WALK: bool>(root: &Engine, legal: &[i32], initial: &Guide, limit: u64, tape: u32) -> R<Arm> {
    let start = Instant::now();
    let cap = StepCap(limit);
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let (mut actions, mut suffix) = (Vec::with_capacity(12), Vec::with_capacity(40));
    let (mut winner, mut neutral) = (None, None);
    let mut recent = [None; 8];
    if WALK { recent[0] = Some(stamp(&[], &initial.commands)); }
    let mut at = 1;
    let (mut stalled, mut idle, mut trials) = (0_u64, 0, 0);
    let (mut equal_ranks, mut neutral_adoptions, mut neutral_check_steps, mut improvements, mut from_neutral) = (0, 0, 0, 0, 0);
    let mut clock = (tape ^ 0x991d_1c31).max(1);
    while !cap.expired(&stats) && idle < 16 {
        let g = neutral.as_ref().or(winner.as_ref()).unwrap_or(initial);
        let (pivot, span, mut rng) = repair_trial(&mut clock, g.commands.len());
        let before = stats.steps;
        let roll = repair_bounded(g, pivot, span, None, legal, &mut rng, &mut actions, &mut suffix, cap, &mut stats);
        trials += 1;
        if let Some(rank) = roll {
            stats.rollouts += 1;
            stalled += 1;
            let equal = rank == g.rank;
            equal_ranks += u64::from(equal);
            let candidate_stamp = (WALK && equal && stalled >= 8).then(|| stamp(&g.commands[..pivot], &suffix));
            if rank > g.rank || candidate_stamp.is_some_and(|s| !recent.contains(&Some(s))) {
                let verify_at = stats.steps;
                let checked = bridge::checked(g, pivot, legal, &mut suffix, rank, cap, &mut stats);
                if equal { neutral_check_steps += stats.steps - verify_at; }
                if let Some(next) = checked {
                    if WALK {
                        recent[at] = Some(candidate_stamp.unwrap_or_else(|| stamp(&[], &next.commands)));
                        at = (at + 1) % recent.len();
                    }
                    if equal {
                        neutral = Some(next);
                        neutral_adoptions += 1;
                    } else {
                        from_neutral += usize::from(neutral.is_some());
                        neutral = None;
                        winner = Some(next);
                        improvements += 1;
                    }
                    stalled = 0;
                }
            }
        }
        idle = if before == stats.steps { idle + 1 } else { 0 };
    }
    let search_ms = start.elapsed().as_secs_f64() * 1000.0;
    let result = winner.as_ref().unwrap_or(initial);
    let first = result.commands[0].action;
    if !legal.contains(&first) || result.rank < initial.rank || Guide::follow(root, &result.commands, |_| ()) != Some(result.rank) {
        return Err("plateau result did not verify at the original public root".into());
    }
    Ok(Arm { walk: WALK, first, score: result.rank.score, steps: stats.steps, rollouts: stats.rollouts, trials,
        equal_ranks, neutral_adoptions, neutral_check_steps, improvements, from_neutral, search_ms,
        verify_commands: result.commands.len(), verify_prompts: result.commands.iter().map(|c| c.selects.len()).sum() })
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample {
    pilot_first: i32, pilot_score: i32, pilot_rollouts: u64, pilot_ms: f64, pilot_verify_ms: f64,
    pilot_verify_commands: usize, pilot_verify_prompts: usize, arms: [Arm; 2],
}

pub fn measure(root: &Engine, public: &[i32], ms: u64, limit: u64, tape: u32, walk_first: bool,
               hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Sample> {
    if !(48..=1500).contains(&ms) || !(1..=32768).contains(&limit) { return Err("plateau-walk needs 48..=1500 pilot ms and 1..=32768 repair commands per arm".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let start = Instant::now();
    let route = improve_route_with_auto_hold(root, &legal, &[], ms, team::THREADS, team::LEVEL, team::INNER,
        tape, Some(nn), hold).ok_or("base team produced no route")?;
    let pilot_ms = start.elapsed().as_secs_f64() * 1000.0;
    let verify = Instant::now();
    let guide = Guide::replay(root, &legal, route.commands).filter(|g| g.rank.score == route.score).ok_or("base team's quote did not verify")?;
    let pilot_verify_ms = verify.elapsed().as_secs_f64() * 1000.0;
    let plain = || repair_arm::<false>(root, &legal, &guide, limit, tape);
    let walk = || repair_arm::<true>(root, &legal, &guide, limit, tape);
    let arms = if walk_first { [walk()?, plain()?] } else { [plain()?, walk()?] };
    if arms.iter().any(|a| a.steps != limit) { return Err("plateau comparison did not spend the full repair budget".into()); }
    Ok(Sample { pilot_first: guide.commands[0].action, pilot_score: guide.rank.score, pilot_rollouts: route.rollouts,
        pilot_ms, pilot_verify_ms, pilot_verify_commands: guide.commands.len(),
        pilot_verify_prompts: guide.commands.iter().map(|c| c.selects.len()).sum(), arms })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_drink_permutation_never_displaces_the_quoted_first_move() {
        let mut root = super::super::super::tests::juice_root();
        root.drinks.push(Drink::new(data!("juice")).unwrap());
        let legal = [-1, -2, -3];
        let guide = Guide::replay(&root, &legal, [-2,-3,-1].map(|action| RecordedCommand { action, selects: Vec::new() }).to_vec()).unwrap();
        let arm = repair_arm::<true>(&root, &legal, &guide, 512, 77).unwrap();
        assert!(arm.neutral_adoptions > 0 && arm.neutral_check_steps > 0);
        assert_eq!((arm.score, arm.first, arm.improvements), (150, -2, 0));
    }
}
