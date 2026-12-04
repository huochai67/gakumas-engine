//! A second verified pilot may propose a card or drink during a mutation. It
//! supplies neither a price nor Select answers; only the new terminal can win.
use super::*;

const PILOTS: usize = 4;

struct Donor<'a> { guide: &'a Guide, cursor: usize }

impl Donor<'_> {
    fn pick(&mut self, board: &mut Engine, menu: &[i32]) -> Option<i32> {
        let g = self.guide;
        while self.cursor < g.before.len() && g.before[self.cursor].turn < board.turn { self.cursor += 1; }
        for i in self.cursor..g.commands.len() {
            if g.before[i].turn != board.turn { break; }
            if g.commands[i].action == -1 { continue; }
            if let Some(a) = g.rebind_with(i, board, |_, a| menu.contains(&a)) {
                self.cursor = i + 1;
                return Some(a);
            }
        }
        None
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Pilot {
    lane: usize,
    first: i32,
    score: i32,
    steps: u64,
    rollouts: u64,
    verify_commands: usize,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Arm {
    crossover: bool,
    first: i32,
    score: i32,
    steps: u64,
    rollouts: u64,
    trials: usize,
    improvements: usize,
    donated_commands: usize,
    search_ms: f64,
    verify_commands: usize,
    verify_prompts: usize,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample { pilots: Vec<Pilot>, pilot_ms: f64, arms: [Arm; 2] }

fn run<const CROSS: bool>(root: &Engine, legal: &[i32], guides: &[(Guide, Pilot)], limit: u64, tape: u32) -> R<Arm> {
    let start = Instant::now();
    let cap = StepCap(limit);
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let mut improved = None;
    let mut clock = (tape ^ 0x991d_1c31).max(1);
    let (mut actions, mut suffix) = (Vec::with_capacity(12), Vec::with_capacity(40));
    let (mut trials, mut idle, mut improvements, mut donated_commands) = (0, 0, 0, 0);
    while !cap.expired(&stats) && idle < 16 {
        let best = improved.as_ref().unwrap_or(&guides[0].0);
        let (pivot, span, mut rng) = repair_trial(&mut clock, best.commands.len());
        let before = stats.steps;
        let rank = if CROSS {
            let guide = &guides[1 + trials % (PILOTS - 1)].0;
            let mut donor = Donor { guide, cursor: guide.before.partition_point(|b| b.turn < best.before[pivot].turn) };
            repair_window(best, pivot, span, None, legal, &mut rng, &mut actions, &mut suffix, cap, &mut stats,
                |b, menu| { let a = donor.pick(b, menu); donated_commands += usize::from(a.is_some()); a })
        } else {
            repair_bounded(best, pivot, span, None, legal, &mut rng, &mut actions, &mut suffix, cap, &mut stats)
        };
        trials += 1;
        if let Some(rank) = rank {
            stats.rollouts += 1;
            if rank > best.rank {
                if let Some(g) = bridge::checked(best, pivot, legal, &mut suffix, rank, cap, &mut stats) {
                    improved = Some(g);
                    improvements += 1;
                }
            }
        }
        idle = if before == stats.steps { idle + 1 } else { 0 };
    }
    let search_ms = start.elapsed().as_secs_f64() * 1000.0;
    let winner = improved.as_ref().unwrap_or(&guides[0].0);
    let first = winner.commands.first().map(|c| c.action).filter(|a| legal.contains(a)).ok_or("repair left the public menu")?;
    if Guide::follow(root, &winner.commands, |_| ()) != Some(winner.rank) { return Err("repair failed original-root verification".into()); }
    Ok(Arm { crossover: CROSS, first, score: winner.rank.score, steps: stats.steps, rollouts: stats.rollouts,
        trials, improvements, donated_commands, search_ms, verify_commands: winner.commands.len(),
        verify_prompts: winner.commands.iter().map(|c| c.selects.len()).sum() })
}

pub fn measure(root: &Engine, public: &[i32], warm: u64, limit: u64, tape: u32, cross_first: bool,
               hold: Option<usize>) -> R<Sample> {
    if !(4..=32768).contains(&warm) || !(1..=32768).contains(&limit) { return Err("guide-cross needs 4..=32768 pilot and 1..=32768 repair commands".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let start = Instant::now();
    let mut guides = Vec::with_capacity(PILOTS);
    for lane in 0..PILOTS {
        let tape = tape.wrapping_add((lane as u32 + 1).wrapping_mul(0x85eb_ca6b));
        reset_picks(tape);
        let per_lane = warm / PILOTS as u64 + u64::from((lane as u64) < warm % PILOTS as u64);
        let (line, stats) = fixed_fine(root, &legal, per_lane, tape, None);
        let g = Guide::replay(root, &legal, line.commands).filter(|g| g.rank == line.rank && stats.steps == per_lane)
            .ok_or_else(|| format!("pilot {lane} lacks a verified terminal at full work"))?;
        let p = Pilot { lane, first: g.commands[0].action, score: g.rank.score, steps: stats.steps,
            rollouts: stats.rollouts, verify_commands: g.commands.len() };
        guides.push((g, p));
    }
    guides.sort_unstable_by(|(a, pa), (b, pb)| b.rank.cmp(&a.rank).then_with(|| pa.lane.cmp(&pb.lane)));
    let pilot_ms = start.elapsed().as_secs_f64() * 1000.0;
    let plain = || run::<false>(root, &legal, &guides, limit, tape);
    let cross = || run::<true>(root, &legal, &guides, limit, tape);
    let arms = if cross_first { [cross()?, plain()?] } else { [plain()?, cross()?] };
    Ok(Sample { pilots: guides.into_iter().map(|(_, p)| p).collect(), pilot_ms, arms })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn donor_respects_changed_slots_public_mask_and_turn() {
        let mut root = super::super::super::tests::juice_root();
        let a = root.add_card(data!({"id":"a"}));
        let b = root.add_card(data!({"id":"b"}));
        root.pools.hand.extend([a,b]);
        let g = Guide { before: vec![root.clone(), root.clone()], rank: LineRank::MIN,
            commands: vec![RecordedCommand { action: -1, selects: vec![] }, RecordedCommand { action: 0, selects: vec![vec![1]] }] };
        root.pools.hand.swap(0, 1);
        let mut donor = Donor { guide: &g, cursor: 0 };
        assert_eq!(donor.pick(&mut root, &[-1,0]), None);
        assert_eq!(donor.pick(&mut root, &[0,1]), Some(1));
        assert_eq!(donor.pick(&mut root, &[0,1]), None);
        root.turn += 1;
        assert_eq!(Donor { guide: &g, cursor: 0 }.pick(&mut root, &[0,1]), None);
    }
}
