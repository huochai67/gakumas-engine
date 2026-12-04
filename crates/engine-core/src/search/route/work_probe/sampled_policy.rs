//! A pilot's winning terminal was sampled from a particular nested policy. Keep only
//! its logits for actions on the verified suffix, not its root preference or Selects.
use super::*;
use super::choice_budget::{Advice, Pilot};

type Command = (i32, Vec<Vec<usize>>);
fn command(c: RecordedCommand) -> Command { (c.action, c.selects) }
fn rank(r: LineRank) -> [i32; 4] { [r.score, r.drinks_remaining, r.stamina, r.neg_turn] }

struct Capture {
    skip_root: bool, best: LineRank, weights: PolicyMap, records: usize,
    suffix_menus: usize, shifted_menus: usize, elapsed: Duration,
}

impl Capture {
    fn new(skip_root: bool) -> Self {
        Self { skip_root, best: LineRank::MIN, weights: PolicyMap::default(), records: 0,
            suffix_menus: 0, shifted_menus: 0, elapsed: Duration::ZERO }
    }
}

impl RolloutPath for Capture {
    type Position = Engine;
    fn start(&mut self, root: &Engine) -> Engine { DirectPath.start(root) }
    fn board<'a>(&'a self, b: &'a Engine) -> &'a Engine { b }
    fn step(&mut self, b: &mut Engine, a: i32) -> R<Vec<Vec<usize>>> { DirectPath.step(b, a) }
    fn choose<const PHASE: bool>(&mut self, b: &mut Engine, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, rng: &mut u32, temp: f32, extra: &impl Fn(&Engine, i32) -> f32) -> Option<i32> {
        DirectPath.choose::<PHASE>(b, actions, filter, policy, rng, temp, extra)
    }
    fn terminal(&mut self, line: &BestLine, policy: &PolicyMap) {
        // Every nesting level retains the first strict winner; a later tie cannot donate labels.
        if line.rank <= self.best { return; }
        let start = Instant::now();
        self.best = line.rank;
        self.records += 1;
        self.suffix_menus = 0;
        self.shifted_menus = 0;
        self.weights.clear();
        for (arms, _) in line.seq.menus().filter(|(arms, _)| arms[0].0 >> 63 == 0).skip(usize::from(self.skip_root)) {
            self.suffix_menus += 1;
            let mut range = (f32::INFINITY, f32::NEG_INFINITY);
            for &(key, _) in arms {
                let delta = 0.5 * policy.get(&key).copied().unwrap_or_default().clamp(-4.0, 4.0);
                if delta != 0.0 { self.weights.insert(key, delta); }
                range = (range.0.min(delta), range.1.max(delta));
            }
            self.shifted_menus += usize::from(range.1 > range.0);
        }
        self.elapsed += start.elapsed();
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Arm {
    sampled: bool, improved: bool, rank: [i32; 4], challenger_rank: Option<[i32; 4]>,
    challenger_second: Option<Command>, steps: u64, rollouts: u64, search_ms: f64,
    verify_commands: usize, verify_prompts: usize, verify_ms: f64,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample {
    first: Command, pilot_second: Option<Command>, pilot_rank: [i32; 4], pilot_steps: u64,
    pilot_verify_commands: usize, pilot_ms: f64, capture_ms: f64, overlay_ms: f64,
    records: usize, learned_keys: usize, suffix_menus: usize, shifted_menus: usize, arms: [Arm; 2],
}

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, sampled_first: bool, hold: Option<usize>) -> R<Sample> {
    if !(2..=32768).contains(&limit) { return Err("sampled-policy needs 2..=32768 commands".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    reset_picks(tape);
    let start = Instant::now();
    let mut capture = Capture::new(legal.len() > 1);
    let (line, stats) = fixed_fine_path(root, &legal, limit / 2, tape, None, &mut capture);
    if line.rank != capture.best || stats.steps != limit / 2 { return Err("sampled-policy pilot did not match its leaf record".into()); }
    let learned_keys = capture.weights.len();
    let shifted = capture.shifted_menus;
    let pilot = Pilot::from_line(root, &legal, line, stats, limit, start, true, |picks, _, _| {
        let begin = Instant::now();
        let mut menu = capture.weights;
        for (&key, &weight) in &picks { *menu.entry(key).or_default() += weight; }
        Advice { picks, menu, fits: shifted, extra_ms: begin.elapsed().as_secs_f64() * 1000.0 }
    })?;
    let priors = pilot.advice.as_ref().unwrap();
    let run = |sampled| -> R<Arm> {
        reset_picks(tape);
        let start = Instant::now();
        let (line, work) = pilot.challenge(root, &legal, limit, tape, true, Some(if sampled { &priors.menu } else { &priors.picks }));
        let search_ms = start.elapsed().as_secs_f64() * 1000.0;
        let check = Instant::now();
        let mut commands = 0;
        let mut prompts = 0;
        let challenger = (line.rank != LineRank::MIN).then_some(line.rank);
        if work.steps > limit || (pilot.second.is_some() && work.steps != limit) { return Err("sampled-policy work mismatch".into()); }
        if let Some(target) = challenger {
            let path = std::iter::once(&pilot.first).chain(&line.commands).inspect(|c| prompts += c.selects.len());
            if line.commands.first().is_none_or(|c| c.action != line.first_action) ||
                Guide::follow_while(root, path, |_| { commands += 1; true }) != Some(target) {
                return Err("sampled-policy composite did not replay to its quoted rank".into());
            }
        }
        Ok(Arm { sampled, improved: line.rank > pilot.rank, rank: rank(line.rank.max(pilot.rank)),
            challenger_rank: challenger.map(rank), challenger_second: line.commands.into_iter().next().map(command),
            steps: work.steps, rollouts: work.rollouts, search_ms, verify_commands: commands, verify_prompts: prompts,
            verify_ms: check.elapsed().as_secs_f64() * 1000.0 })
    };
    let a = run(sampled_first)?;
    let b = run(!sampled_first)?;
    Ok(Sample { first: command(pilot.first), pilot_second: pilot.second.map(command), pilot_rank: rank(pilot.rank),
        pilot_steps: pilot.setup.transitions, pilot_verify_commands: pilot.setup.verify_commands, pilot_ms: pilot.setup.ms,
        capture_ms: capture.elapsed.as_secs_f64() * 1000.0, overlay_ms: priors.extra_ms, records: capture.records,
        learned_keys, suffix_menus: capture.suffix_menus, shifted_menus: shifted, arms: if sampled_first { [b, a] } else { [a, b] } })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tied_leaf_cannot_replace_the_winning_suffix_with_its_root_or_prompt_bias() {
        let mut line = BestLine::empty(0);
        line.rank.score = 10;
        let select = 1 << 63;
        for pair in [[1, 2], [select, select | 1], [2, 3]] {
            line.seq.options.extend(pair.map(|k| (k, 0.0)));
            line.seq.finish_menu(0);
        }
        let policy = [(1, 3.), (select, 2.), (2, -6.)].into_iter().collect();
        let mut c = Capture::new(true);
        c.terminal(&line, &policy);
        c.terminal(&line, &PolicyMap::default());
        assert_eq!(c.weights, [(2, -2.)].into_iter().collect());
        assert_eq!((c.records, c.suffix_menus, c.shifted_menus), (1, 1, 1));
    }
}
