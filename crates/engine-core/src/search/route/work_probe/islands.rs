//! Keep all timed lanes, roles and random streams. Change only which verified
//! incumbent a lane may adopt. No cross-island price until every worker joins.
use super::*;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Winner {
    group: usize, rollouts: u64, score: i32, drinks: i32, stamina: i32, neg_turn: i32,
    first: i32, commands: usize, prompts: usize, verify_ms: f64,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample {
    groups: usize, first: i32, score: i32, rollouts: u64, wall_ms: f64,
    verify_ms: f64, verify_commands: usize, verify_prompts: usize, winners: Vec<Winner>,
}

fn arm<const GROUPS: usize>(root: &Engine, legal: &[i32], ms: u64, tape: u32, hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Sample> {
    let mut winners = Vec::with_capacity(GROUPS);
    let mut highest = None;
    let mut verified = true;
    let retire = |group, g: &Guide, rollouts| {
        let check = Instant::now();
        let first = g.commands[0].action;
        verified &= rollouts > 0 && legal.contains(&first) && Guide::follow(root, &g.commands, |_| ()) == Some(g.rank);
        let verify_ms = check.elapsed().as_secs_f64() * 1000.0;
        if highest.is_none_or(|(rank, _)| g.rank > rank) { highest = Some((g.rank, first)); }
        winners.push(Winner { group, rollouts, first, score: g.rank.score, drinks: g.rank.drinks_remaining,
            stamina: g.rank.stamina, neg_turn: g.rank.neg_turn, commands: g.commands.len(),
            prompts: g.commands.iter().map(|c| c.selects.len()).sum(), verify_ms });
    };
    let start = Instant::now();
    let route = improve_lanes::<GROUPS>(root, legal, &[], ms, team::THREADS, team::LEVEL, team::INNER,
        tape, Some(nn), hold, ColdLanes::Base, |_, _, _, _, _, _| {}, retire, #[cfg(feature = "route-ledger")] None)
        .ok_or("island team found no terminal")?;
    let wall_ms = start.elapsed().as_secs_f64() * 1000.0; // Includes checking every island after the join.
    let check = Instant::now();
    let Some(first) = route.commands.first().map(|c| c.action) else { return Err("empty island winner".into()); };
    let rank = Guide::follow(root, &route.commands, |_| ()).ok_or("unreplayable island winner")?;
    if !verified || winners.len() != GROUPS || highest != Some((rank, first)) || route.score != rank.score
        || route.rollouts != winners.iter().map(|w| w.rollouts).sum::<u64>() {
        return Err("not every island provided its own priced terminal, or the winning quote did not match".into());
    }
    Ok(Sample { groups: GROUPS, first, score: rank.score, rollouts: route.rollouts, wall_ms,
        verify_ms: check.elapsed().as_secs_f64() * 1000.0, verify_commands: route.commands.len(),
        verify_prompts: route.commands.iter().map(|c| c.selects.len()).sum(), winners })
}

pub fn measure(root: &Engine, public: &[i32], ms: u64, tape: u32, split_first: bool,
               hold: Option<usize>, nn: &NnGuidance<'_>) -> R<[Sample; 2]> {
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    if !(48..=1500).contains(&ms) || legal.len() < 3 || root.limit_turn - root.turn < 4 {
        return Err("elite-islands needs 48..=1500ms, three legal root moves and four remaining turns".into());
    }
    let base = || arm::<1>(root, &legal, ms, tape, hold, nn);
    let split = || arm::<2>(root, &legal, ms, tape, hold, nn);
    if split_first { Ok([split()?, base()?]) } else { Ok([base()?, split()?]) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn retirement_preserves_a_shared_incumbent_and_returns_the_stronger_whole_guide() {
        let b = super::super::super::tests::juice_root();
        let priced = |actions: &[i32]| Arc::new(Guide::replay(&b, &[-1,-2], actions.iter()
            .map(|&action| RecordedCommand { action, selects: Vec::new() }).collect()).unwrap());
        let common = priced(&[-1]);
        let out = retire_elites([Mutex::new(Some(common.clone())), Mutex::new(Some(common))], [2,3], |_, _, _| {}).unwrap();
        assert_eq!((out.score, out.commands[0].action, out.rollouts), (0, -1, 5));
        let out = retire_elites([Mutex::new(Some(priced(&[-1]))), Mutex::new(Some(priced(&[-2,-1])))], [6,7], |_, _, _| {}).unwrap();
        assert_eq!(out.commands.iter().map(|c| c.action).collect::<Vec<_>>(), [-2,-1]);
        assert_eq!(Guide::follow(&b, &out.commands, |_| ()).unwrap().score, out.score);
        assert_eq!((out.score, out.rollouts), (75, 13));
    }
}
