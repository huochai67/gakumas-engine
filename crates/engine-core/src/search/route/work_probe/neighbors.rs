//! Within-root fine NRPA: borrow a learned preference at adjacent turns, not a
//! terminal value. Clipped or forced updates that changed nothing donate nothing.
use super::*;

const TURN_BIT: u64 = 1 << 57;

struct Neighbors { horizon: i32, writes: u64 }

impl Neighbors {
    fn phase(&self, t: i32) -> u8 {
        if self.horizon - t <= 1 { 2 } else if t <= self.horizon / 2 { 0 } else { 1 }
    }

    fn share(&mut self, policy: &mut PolicyMap, code: u64, change: f32) {
        if code >> 63 != 0 || change == 0.0 { return; } // Select has a different key layout.
        let turn = (code >> 57) as i32;
        // A saturated fine key past a long horizon cannot identify a particular turn.
        let last = if self.horizon > 63 { 62 } else { self.horizon };
        if !(1..=last).contains(&turn) { return; }
        let current = self.phase(turn);
        for t in [turn - 1, turn + 1] {
            if !(1..=last).contains(&t) || self.phase(t) != current { continue; }
            let neighbor = (code & (TURN_BIT - 1)) | ((t as u64) << 57);
            let v = policy.entry(neighbor).or_insert(0.0);
            let new = (*v + 0.5 * change).clamp(-12.0, 12.0);
            self.writes += u64::from(new != *v);
            *v = new;
        }
    }
}

impl RolloutPath for Neighbors {
    type Position = Engine;
    fn start(&mut self, root: &Engine) -> Engine { DirectPath.start(root) }
    fn board<'a>(&'a self, b: &'a Engine) -> &'a Engine { b }
    fn step(&mut self, b: &mut Engine, a: i32) -> R<Vec<Vec<usize>>> { DirectPath.step(b, a) }
    fn choose<const PHASE: bool>(&mut self, b: &mut Engine, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, rng: &mut u32, temperature: f32, extra: &impl Fn(&Engine, i32) -> f32) -> Option<i32> {
        DirectPath.choose::<PHASE>(b, actions, filter, policy, rng, temperature, extra)
    }
    fn learn(&mut self, policy: &mut PolicyMap, seq: &PolicySequence, alpha: f32) {
        adapt_menus_with(policy, seq.menus(), alpha, |p, code, delta| self.share(p, code, delta));
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    neighbors: bool,
    first: i32,
    score: i32,
    transitions: u64,
    rollouts: u64,
    neighbor_writes: u64,
    search_ms: f64,
    verify_commands: usize,
    verify_prompts: usize,
}

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, neighbors_first: bool,
               hold: Option<usize>) -> R<[Arm; 2]> {
    if !(1..=32768).contains(&limit) { return Err("time-neighbors needs 1..=32768 commands per arm".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let run = |enabled| {
        reset_picks(tape);
        let mut path = Neighbors { horizon: root.limit_turn, writes: 0 };
        let start = Instant::now();
        let (line, stats) = if enabled { fixed_fine_path(root, &legal, limit, tape, None, &mut path) }
            else { fixed_fine(root, &legal, limit, tape, None) };
        let search_ms = start.elapsed().as_secs_f64() * 1000.0;
        let first = line.commands.first().map(|c| c.action).filter(|a| *a == line.first_action && legal.contains(a));
        if stats.steps != limit || first.is_none() || Guide::follow(root, &line.commands, |_| ()) != Some(line.rank) {
            return Err("time-neighbors work or strict terminal verification failed");
        }
        Ok(Arm { neighbors: enabled, first: line.first_action, score: line.rank.score, transitions: stats.steps,
            rollouts: stats.rollouts, neighbor_writes: path.writes, search_ms, verify_commands: line.commands.len(),
            verify_prompts: line.commands.iter().map(|c| c.selects.len()).sum() })
    };
    Ok([run(neighbors_first)?, run(!neighbors_first)?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighboring_menu_learns_opposing_moves_but_no_select_or_phase_crossing() {
        let key = |turn, a| turn * TURN_BIT + (3 << 54) + (1 << 51) + a;
        let chosen = key(4, 7);
        let other = key(4, 8);
        let select = key(4, 9) | (1 << 63);
        let mut seq = PolicySequence::default();
        seq.options.extend([(chosen, 0.0), (other, 0.0)]);
        seq.finish_menu(0);
        seq.options.extend([(select, 0.0), (select + 1, 0.0)]);
        seq.finish_menu(1);
        let mut ordinary = PolicyMap::default();
        adapt(&mut ordinary, &seq, 1.0);
        let mut p = PolicyMap::default();
        let mut learner = Neighbors { horizon: 8, writes: 0 };
        learner.learn(&mut p, &seq, 1.0);
        for (&k, &v) in &ordinary { assert_eq!(p[&k], v); }
        assert_eq!(p[&key(3, 7)], 0.5 * ordinary[&chosen]);
        assert_eq!(p[&key(3, 8)], 0.5 * ordinary[&other]);
        assert!(!p.contains_key(&key(5, 7)) && !p.contains_key(&(select - TURN_BIT)));
        assert_eq!(learner.writes, 2);
    }
}
