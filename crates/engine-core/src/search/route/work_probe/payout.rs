//! A single existing waypoint worker, starting from the same verified suffix in all three arms.
//! Only its setup/conversion boundary moves; no change to the competition team.
use super::*;
use std::sync::Mutex;

const LANE: usize = 15;
pub const PILOT_MS: u64 = 400;
pub const LANE_MS: u64 = 200;

// Attribute a gain including the terminal command to the turn that issued it, not
// the subsequent board's turn. A large score already in the bank is not new gain.
fn payout_turn(g: &Guide) -> Option<i32> {
    let start = i64::from(g.before.first()?.score_of());
    let gain = i64::from(g.rank.score) - start;
    if gain <= 0 { return None; }
    for (i, b) in g.before.iter().enumerate() {
        let after = g.before.get(i + 1).map_or(g.rank.score, Engine::score_of);
        if 2 * (i64::from(after) - start) >= gain { return Some(b.turn); }
    }
    None
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Arm {
    method: &'static str, cut_turn: i32, payout_turn: Option<i32>, first_import: Option<usize>, imports: usize,
    score: i32, warm_first: i32, warm_selects: Vec<Vec<usize>>, steps: u64, rollouts: u64, search_ms: f64,
    verify_commands: usize, verify_prompts: usize,
}

#[derive(Clone, Copy)]
enum Boundary { Scheduled, Late, Payout }

fn price(root: &Engine, prefix: &[RecordedCommand], parent: &Arc<Guide>, legal: &[i32], tape: u32, boundary: Boundary) -> R<Arm> {
    let warm = &parent.before[0];
    let start = Instant::now();
    let scheduled = waypoints::calendar_turn(warm, LANE);
    let (method, cut_turn, payout_turn) = match boundary {
        Boundary::Scheduled => ("scheduled", scheduled, None),
        Boundary::Late => ("late", warm.limit_turn - 1, None),
        Boundary::Payout => {
            let t = payout_turn(parent);
            ("payout", t.map_or(scheduled, |t| (t - 1).clamp(warm.turn + 1, warm.limit_turn - 1)), t)
        }
    };
    let mut rng = tape.wrapping_add((LANE as u32 + 1).wrapping_mul(0x9e37_79b9));
    reset_picks(sample_u32(&mut rng));
    let slot = Mutex::new(Some(Arc::clone(parent)));
    let (mut first_import, mut imports) = (None, 0);
    let stats = waypoints::search_at(warm, legal, &slot, &mut rng, LANE, cut_turn, start + Duration::from_millis(LANE_MS), |n| {
        first_import.get_or_insert(n);
        imports += 1;
    });
    let search_ms = start.elapsed().as_secs_f64() * 1000.0;
    let best = slot.into_inner().unwrap().ok_or("waypoint lost the verified incumbent")?;
    let first = best.commands.first().filter(|c| legal.contains(&c.action)).ok_or("waypoint missed its warm menu")?;
    if best.rank < parent.rank || prefix.len() + best.commands.len() > 120
        || Guide::follow(warm, &best.commands, |_| ()) != Some(best.rank)
        || Guide::follow_while(root, prefix.iter().chain(&best.commands), |_| true) != Some(best.rank) {
        return Err("waypoint failed child or original-root terminal check".into());
    }
    Ok(Arm { method, cut_turn, payout_turn, first_import, imports, score: best.rank.score,
        warm_first: first.action, warm_selects: first.selects.clone(), steps: stats.steps, rollouts: stats.rollouts,
        search_ms, verify_commands: prefix.len() + 2 * best.commands.len(),
        verify_prompts: prompts(prefix) + 2 * prompts(&best.commands) })
}

fn prompts(commands: &[RecordedCommand]) -> usize { commands.iter().map(|c| c.selects.len()).sum() }

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample {
    tape: u8, parent_score: i32, pilot_ms: f64, pilot_rollouts: u64,
    parent_verify_commands: usize, parent_verify_prompts: usize, prefix_commands: usize,
    warm_turn: i32, warm_limit: i32, warm_legal: usize, warm_score: i32, parent_first: i32, parent_selects: Vec<Vec<usize>>,
    arms: [Arm; 3],
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, order: u8, hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Sample> {
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let start = Instant::now();
    let pilot = improve_route_with_auto_hold(root, &legal, &[], PILOT_MS, team::THREADS, team::LEVEL, team::INNER, tape,
        Some(nn), hold).ok_or("no cold waypoint pilot")?;
    let pilot_ms = start.elapsed().as_secs_f64() * 1000.0;
    let Guide { mut before, mut commands, rank } = Guide::replay(root, &legal, pilot.commands)
        .filter(|g| g.rank.score == pilot.score).ok_or("cold waypoint pilot failed original-root verification")?;
    let mut menu = Vec::new();
    let pivot = turn_budget::checkpoint(&mut before, root.turn, &mut menu)?;
    let parent = Arc::new(Guide { before: before.split_off(pivot), commands: commands.split_off(pivot), rank });
    drop(before);
    let warm = &parent.before[0];
    if warm.limit_turn - warm.turn < 3 || !menu.contains(&parent.commands[0].action)
        || Guide::follow(warm, &parent.commands, |_| ()) != Some(rank) {
        return Err("ineligible warm waypoint or carried suffix lost its original rank".into());
    }
    let arm = |b| price(root, &commands, &parent, &menu, tape ^ 0x9e37_79b9, b);
    use Boundary::*;
    let arms = if order % 2 == 0 { [arm(Scheduled)?, arm(Late)?, arm(Payout)?] } else { [arm(Payout)?, arm(Late)?, arm(Scheduled)?] };
    Ok(Sample { tape: order, parent_score: rank.score, pilot_ms, pilot_rollouts: pilot.rollouts,
        parent_verify_commands: pivot + 2 * parent.commands.len(), parent_verify_prompts: prompts(&commands) + 2 * prompts(&parent.commands),
        prefix_commands: pivot, warm_turn: warm.turn, warm_limit: warm.limit_turn, warm_legal: menu.len(), warm_score: warm.score_of(),
        parent_first: parent.commands[0].action, parent_selects: parent.commands[0].selects.clone(), arms })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn terminal_drink_is_attributed_to_its_issuing_turn_not_banked_points() {
        let mut b = super::super::super::tests::juice_root();
        b.judge_parameter = 1000;
        b.limit_turn = 7;
        b.limit_border = 1075;
        let cmds = |actions: &[i32]| actions.iter().map(|&action| RecordedCommand { action, selects: vec![] }).collect();
        let delayed = Guide::replay(&b, &[-1, -2], cmds(&[-1, -1, -1, -2])).unwrap();
        assert_eq!((delayed.rank.score, payout_turn(&delayed)), (1075, Some(4)));
        let unchanged = Guide::replay(&b, &[-1, -2], cmds(&[-1; 7])).unwrap();
        assert_eq!((unchanged.rank.score, payout_turn(&unchanged)), (1000, None));
    }
}
