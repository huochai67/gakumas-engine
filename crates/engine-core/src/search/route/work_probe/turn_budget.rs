//! Reallocate a fixed two-decision search budget. Each arm advances only along its own
//! verified cold witness; no observed later board or action enters its warm solve.
use super::*;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    shifted: bool,
    cold_limit_ms: u64, warm_limit_ms: u64,
    cold_search_ms: f64, warm_search_ms: f64, verify_ms: f64, prep_ms: f64, wall_ms: f64,
    cold_rank: [i32; 4], composite_rank: [i32; 4],
    cold_first: i32, cold_selects: Vec<Vec<usize>>, warm_first: i32, warm_selects: Vec<Vec<usize>>,
    prefix_commands: usize, prefix_prompts: usize, second_turn: i32, second_legal: usize,
    cold_rollouts: u64, warm_rollouts: u64,
    cold_commands: usize, cold_prompts: usize, composite_commands: usize, composite_prompts: usize,
    verify_commands: usize, verify_prompts: usize,
}

pub(super) fn checkpoint(before: &mut [Engine], first_turn: i32, menu: &mut Vec<i32>) -> R<usize> {
    for (i, b) in before.iter_mut().enumerate() {
        if b.turn <= first_turn { continue; }
        if !legal_menu(b, menu).1 { return Err("incomplete later-turn native menu".into()); }
        if menu.len() >= 3 { return Ok(i); } // native menu emits each command once
    }
    Err("cold route has no later decision with three native legal alternatives".into())
}

fn rank_array(r: LineRank) -> [i32; 4] { [r.score, r.drinks_remaining, r.stamina, r.neg_turn] }
fn prompts(line: &[RecordedCommand]) -> usize { line.iter().map(|c| c.selects.len()).sum() }
fn ms(d: Duration) -> f64 { d.as_secs_f64() * 1000.0 }

fn run(root: &Engine, public: &[i32], tape: u32, warm_tape: u32, shifted: bool,
       hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Arm> {
    let begin = Instant::now();
    let legal = checked_menu(&mut root.clone(), public)?;
    let (cold_limit_ms, warm_limit_ms) = if shifted { (1250, 1000) } else { (1500, 750) };
    let mut prep = begin.elapsed();
    let timer = Instant::now();
    let cold = improve_route_with_auto_hold(root, &legal, &[], cold_limit_ms, team::THREADS, team::LEVEL, team::INNER,
        tape, Some(nn), hold).ok_or("cold search has no terminal witness")?;
    let cold_search_ms = ms(timer.elapsed());
    let timer = Instant::now();
    let Guide { mut before, mut commands, rank } = Guide::replay(root, &legal, cold.commands)
        .ok_or("cold route failed original-root replay")?;
    if rank.score < 0 || rank.score != cold.score { return Err("cold price mismatch or negative score".into()); }
    let mut verify = timer.elapsed();
    let timer = Instant::now();
    let mut menu = Vec::new();
    let pivot = checkpoint(&mut before, root.turn, &mut menu)?;
    // The chosen checkpoint is the actual strict replay state after these prefix commands.
    let child = before.swap_remove(pivot);
    drop(before);
    let (prefix, carry) = commands.split_at(pivot);
    let cold_commands = commands.len();
    let prefix_prompts = prompts(prefix);
    let carry_prompts = prompts(carry);
    let cold_prompts = prefix_prompts + carry_prompts;
    prep += timer.elapsed();
    let timer = Instant::now();
    if !menu.contains(&carry[0].action) || Guide::follow_while(&child, carry, |_| true) != Some(rank) {
        return Err("cached suffix lost legality, ordered Selects or cold terminal rank".into());
    }
    verify += timer.elapsed();
    let timer = Instant::now();
    let warm = improve_route_with_auto_hold(&child, &menu, carry, warm_limit_ms, team::THREADS, team::LEVEL, team::INNER,
        warm_tape, Some(nn), hold).ok_or("warm search lost its incumbent")?;
    let warm_search_ms = ms(timer.elapsed());
    let timer = Instant::now();
    let mut winner = warm.commands;
    if pivot + winner.len() > 120 { return Err("joined route exceeds the root command horizon".into()); }
    let warm_first = winner.first().map(|c| c.action).filter(|a| menu.contains(a)).ok_or("warm root action is not legal")?;
    let warm_rank = Guide::follow_while(&child, &winner, |_| true).ok_or("warm route failed child replay")?;
    let composite = Guide::follow_while(root, prefix.iter().chain(&winner), |_| true)
        .ok_or("joined route failed original-root replay")?;
    if composite != warm_rank || composite.score != warm.score || composite < rank {
        return Err("joined route lost the cold rank or disagreed with warm price".into());
    }
    verify += timer.elapsed();
    let warm_prompts = prompts(&winner);
    let composite_commands = pivot + winner.len();
    let composite_prompts = prefix_prompts + warm_prompts;
    // Work outside the solver: cold, cached suffix, warm suffix and joined root witness.
    let verify_commands = cold_commands + carry.len() + winner.len() + composite_commands;
    let verify_prompts = cold_prompts + carry_prompts + warm_prompts + composite_prompts;
    Ok(Arm { shifted, cold_limit_ms, warm_limit_ms, cold_search_ms, warm_search_ms,
        verify_ms: ms(verify), prep_ms: ms(prep), wall_ms: ms(begin.elapsed()),
        cold_rank: rank_array(rank), composite_rank: rank_array(composite),
        cold_first: commands[0].action, cold_selects: std::mem::take(&mut commands[0].selects),
        warm_first, warm_selects: std::mem::take(&mut winner[0].selects),
        prefix_commands: pivot, prefix_prompts, second_turn: child.turn, second_legal: menu.len(),
        cold_rollouts: cold.rollouts, warm_rollouts: warm.rollouts, cold_commands, cold_prompts,
        composite_commands, composite_prompts, verify_commands, verify_prompts })
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, shifted_first: bool, hold: Option<usize>,
               nn: &NnGuidance<'_>) -> R<[Arm; 2]> {
    let _hold = AutoDeckHoldGuard::set(hold);
    // Domain separation on the public planner tape only, never derived from either prefix.
    let warm_tape = tape ^ 0x9e37_79b9;
    let arm = |shifted| run(root, public, tape, warm_tape, shifted, hold, nn);
    Ok([arm(shifted_first)?, arm(!shifted_first)?])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn same_turn_and_forced_later_decisions_do_not_qualify() {
        let mut wide = crate::search::route::tests::juice_root();
        wide.drinks.push(wide.drinks[0].clone()); // two drinks plus pass
        let mut narrow = wide.clone();
        narrow.turn += 1;
        narrow.drinks.clear();
        let mut later = wide.clone();
        later.turn = narrow.turn;
        let first = wide.turn;
        let mut states = [wide, narrow, later];
        let mut menu = Vec::new();
        assert!(checkpoint(&mut states[..2], first, &mut menu).is_err());
        assert_eq!(checkpoint(&mut states, first, &mut menu).unwrap(), 2);
        assert_eq!(menu, [-2, -3, -1]);
    }
}
