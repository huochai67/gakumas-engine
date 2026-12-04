//! Offline comparison of online menu updates with one frozen-policy sequence update.
use super::*;

#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "camelCase")]
enum Mode { Forward, Reverse, Frozen }

fn reverse(policy: &mut PolicyMap, seq: &PolicySequence, alpha: f32) {
    adapt_menus(policy, seq.ends.iter().enumerate().rev().map(|(i, &(end, chosen))| {
        let start = if i == 0 { 0 } else { seq.ends[i - 1].0 };
        (&seq.options[start..end], chosen)
    }), alpha);
}

#[derive(Default)]
struct Frozen {
    probs: Vec<f32>,
    // Gradient and index of the first menu mentioning each physical option's key.
    touched: std::collections::HashMap<u64, (f32, usize), std::hash::BuildHasherDefault<IdentityHasher>>,
    learning_menus: u64,
    repeat_menus: u64,
}

// Derivative of the sampled physical button's log probability, using the
// map that actually generated the menu. Equal keys retain each copy's mass.
pub(super) fn visit_menu_gradient(policy: &PolicyMap, options: &[(u64, f32)], chosen: usize, probs: &mut Vec<f32>,
                                  mut visit: impl FnMut(u64, f32)) {
    probs.clear();
    let mut max = f32::NEG_INFINITY;
    for &(key, bias) in options {
        let w = policy.get(&key).copied().unwrap_or(0.0) + bias;
        if w > max { max = w; }
        probs.push(w);
    }
    let mut sum = 0.0;
    for w in &mut *probs {
        *w = (*w - max).clamp(-20.0, 0.0).exp();
        sum += *w;
    }
    let inv = 1.0 / sum;
    for (i, (&(key, _), &p)) in options.iter().zip(&*probs).enumerate() {
        visit(key, (if i == chosen { 1.0 } else { 0.0 }) - p * inv);
    }
}

impl Frozen {
    fn update(&mut self, policy: &mut PolicyMap, seq: &PolicySequence, alpha: f32) {
        self.touched.clear();
        for (index, (options, chosen)) in seq.menus().enumerate() {
            let mut repeated = false;
            visit_menu_gradient(policy, options, chosen, &mut self.probs, |key, d| {
                let (gradient, first) = self.touched.entry(key).or_insert((0.0, index));
                repeated |= *first < index;
                *gradient += d;
            });
            self.learning_menus += 1;
            self.repeat_menus += u64::from(repeated);
        }
        for (&key, &(gradient, _)) in &self.touched {
            let w = policy.entry(key).or_insert(0.0);
            *w = (*w + alpha * gradient).clamp(-12.0, 12.0);
        }
    }
}

enum Learner { Reverse, Frozen(Frozen) }
impl RolloutPath for Learner {
    type Position = Engine;
    fn start(&mut self, root: &Engine) -> Engine { DirectPath.start(root) }
    fn board<'a>(&'a self, pos: &'a Engine) -> &'a Engine { pos }
    fn choose<const PHASE: bool>(&mut self, b: &mut Engine, menu: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, prng: &mut u32, temp: f32, extra: &impl Fn(&Engine, i32) -> f32) -> Option<i32> {
        DirectPath.choose::<PHASE>(b, menu, filter, policy, prng, temp, extra)
    }
    fn step(&mut self, b: &mut Engine, a: i32) -> R<Vec<Vec<usize>>> { DirectPath.step(b, a) }
    fn learn(&mut self, policy: &mut PolicyMap, seq: &PolicySequence, alpha: f32) {
        match self { Self::Reverse => reverse(policy, seq, alpha), Self::Frozen(s) => s.update(policy, seq, alpha) }
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    mode: Mode, first: i32, first_selects: Vec<Vec<usize>>, rank: [i32; 4], steps: u64, rollouts: u64,
    search_ms: f64, verify_commands: usize, verify_prompts: usize,
    // Across all learn calls, counting repeat keys only within the same call. Zero for online arms.
    learning_menus: u64, repeat_menus: u64,
}

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, order: u8, hold: Option<usize>) -> R<[Arm; 3]> {
    if !(1..=32768).contains(&limit) { return Err("frozen-gradient requires 1..=32768 commands per arm".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let run = |mode| -> R<Arm> {
        reset_picks(tape);
        let start = Instant::now();
        let ((line, stats), learning_menus, repeat_menus) = match mode {
            Mode::Forward => (search_world_path::<true,1>(root, tape, StepCap(limit), 2, 10, 0.8, Some(&legal), None, &mut DirectPath), 0, 0),
            Mode::Reverse | Mode::Frozen => {
                let mut path = match mode { Mode::Frozen => Learner::Frozen(Frozen::default()), _ => Learner::Reverse };
                let out = search_world_path::<true,1>(root, tape, StepCap(limit), 2, 10, 0.8, Some(&legal), None, &mut path);
                match path { Learner::Frozen(s) => (out, s.learning_menus, s.repeat_menus), Learner::Reverse => (out, 0, 0) }
            }
        };
        let search_ms = start.elapsed().as_secs_f64() * 1000.;
        let r = line.rank;
        let c = line.commands.first().filter(|c| c.action == line.first_action && legal.contains(&c.action)).ok_or("missing legal first command")?;
        if stats.steps != limit || Guide::follow(root, &line.commands, |_| ()) != Some(r) { return Err("frozen-gradient work or terminal witness differs".into()); }
        Ok(Arm { mode, first:c.action, first_selects:c.selects.clone(), rank:[r.score, r.drinks_remaining, r.stamina, r.neg_turn],
            steps:stats.steps, rollouts:stats.rollouts, search_ms, verify_commands:line.commands.len(),
            verify_prompts:line.commands.iter().map(|c| c.selects.len()).sum(), learning_menus, repeat_menus })
    };
    let mut modes = [Mode::Forward, Mode::Reverse, Mode::Frozen];
    modes.rotate_left(usize::from(order % 3));
    Ok([run(modes[0])?, run(modes[1])?, run(modes[2])?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_counts_physical_options_against_one_pre_policy() {
        let mut seq = PolicySequence::default();
        let a = 1 << 63;
        let b = a + 1;
        seq.options.extend([(a, 0.0), (a, 0.0), (b, 0.0)]);
        seq.finish_menu(2);
        seq.options.extend([(a, 0.0), (b, 0.0)]);
        seq.finish_menu(0);
        let mut frozen = PolicyMap::default();
        frozen.insert(a, 2.0f32.ln());
        let mut forward = frozen.clone();
        let mut backward = frozen.clone();
        let mut s = Frozen::default();
        s.update(&mut frozen, &seq, 0.8);
        // Initial softmax masses: [2/5, 2/5, 1/5], then [2/3, 1/3].
        let da = 0.8 * (-4.0 / 5.0 + 1.0 / 3.0);
        assert!((frozen[&a] - (2.0f32.ln() + da)).abs() < 1e-6);
        assert!((frozen[&b] + da).abs() < 1e-6);
        assert_eq!((s.learning_menus, s.repeat_menus), (2, 1));
        DirectPath.learn(&mut forward, &seq, 0.8);
        reverse(&mut backward, &seq, 0.8);
        assert!((forward[&a] - backward[&a]).abs() > 1e-4);
    }
}
