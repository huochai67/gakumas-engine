//! Matched continuation samples on hypothetical deals. Only the planner's action
//! draws change across methods; game transitions, root picks and live Select policy do not.
use super::*;

mod prompt_cross;
pub use prompt_cross::crossed_prompt_probe;

const WORLDS: [u32; 3] = [24, 25, 26];
const TRIALS: usize = 16;
const MAX_COMMANDS: usize = 120; // includes the forced opening

#[derive(Clone, Copy)]
enum Method { Cdf, Private, Physical }
const METHODS: [Method; 3] = [Method::Cdf, Method::Private, Method::Physical];

// SplitMix64 finalizer: address a draw directly, rather than consuming the game
// generator or requiring two arms to traverse their menus in the same order.
#[inline]
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn trial_key(planner: u32, trial: usize) -> u64 {
    mix((u64::from(planner) << 32) | trial as u64)
}

fn event_key(trial: u64, turn: i32, ordinal: u32) -> u64 {
    mix(trial ^ ((u64::from(turn as u32) << 32) | u64::from(ordinal)))
}

fn planner_seed(key: u64) -> u32 {
    (mix(key) as u32).max(1) // zero is a sentinel in the sequential planner RNG
}

// Even tokens >= 2 are arena handles, odd tokens are persistent bottle slots,
// and zero is End. An arena handle is only portable when it existed at the root
// and still names that same card ID. Growth of that physical copy is fine.
fn token(root: &Engine, b: &Engine, a: i32) -> (u64, bool) {
    match a {
        -1 => (0, true),
        a if a < -1 => (1 + 2 * (-2_i64 - i64::from(a)) as u64, true),
        a => {
            let cid = b.pools.hand[a as usize];
            let same = root.cards.get(cid).is_some_and(|r| {
                Arc::ptr_eq(r, &b.cards[cid]) || r.id() == b.card(cid).id()
            });
            (2 + 2 * cid as u64, same)
        }
    }
}

struct RaceKeys { matched: u64, local: u64 }
impl RaceKeys {
    fn new(method: Method, event: u64, arm: usize) -> Self {
        let salt = |arm: usize| mix(event.wrapping_add((arm as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let private = salt(arm);
        let matched = if matches!(method, Method::Physical) { salt(0) } else { private };
        Self { matched, local: mix(private ^ 0x1dc3_3562_8c2b_ebad) }
    }

    fn draw(&self, (id, portable): (u64, bool)) -> f64 {
        let domain = if portable { self.matched } else { self.local };
        let bits = mix(domain.wrapping_add(id)) >> 12;
        // Midpoints of 2^52 bins are all exactly representable and strictly in (0,1).
        (bits as f64 + 0.5) * (1.0 / ((1u64 << 52) as f64))
    }
}

#[derive(Default)]
struct Scratch { actions: Vec<i32>, weights: Vec<f32>, suffix: Vec<RecordedCommand> }

struct Intervention<'a> {
    world: &'a Deal,
    child: &'a Engine,
    root: &'a RecordedCommand,
    arm: usize,
}

impl Intervention<'_> {
    fn simulate(&self, method: Method, trial: usize, scratch: &mut Scratch, work: &mut Work) -> Option<i32> {
        scratch.suffix.clear();
        if self.child.is_finished() { return Some(self.child.score_of()); }
        let mut b = self.child.clone();
        b.select_live = true;
        let neutral = PolicyMap::default();
        LIVE_SELECT.with_borrow_mut(|s| *s = Some(LiveSelectCtx::new(&neutral, 1, None)));
        let _guard = LiveSelectGuard;
        let trial = trial_key(self.world.discover, trial);
        let mut cdf = planner_seed(trial ^ 0x421d_d387_08cb_4c61);
        let mut ordinal = u32::from(b.turn == self.world.board.turn);
        while scratch.suffix.len() + 1 < MAX_COMMANDS {
            let turn = b.turn;
            let event = event_key(trial, turn, ordinal);
            let (has_card, complete) = legal_menu(&mut b, &mut scratch.actions);
            if !complete || !b.unsupported.is_empty() { return None; }
            let action = match method {
                Method::Cdf => {
                    scratch.weights.clear();
                    let mut max = f32::NEG_INFINITY;
                    for &a in &scratch.actions {
                        let w = move_bias(&b, a, has_card);
                        scratch.weights.push(w);
                        max = max.max(w);
                    }
                    scratch.actions[sample_logits(&mut scratch.weights, max, &mut cdf)]
                }
                Method::Private | Method::Physical => {
                    let keys = RaceKeys::new(method, event, self.arm);
                    let mut winner = None;
                    for &a in &scratch.actions {
                        let tok = token(&self.world.board, &b, a);
                        // Exponential clock of rate exp(native move_bias). Native biases
                        // have range < 20, so sample_logits' underflow clamp is inactive.
                        let clock = -keys.draw(tok).ln() * (-f64::from(move_bias(&b, a, has_card))).exp();
                        let rank = (clock, tok.0);
                        if winner.is_none_or(|(best, _)| rank < best) { winner = Some((rank, a)); }
                    }
                    winner?.1
                }
            };
            // A separate neutral Select stream for this semantic command menu. A
            // command with multiple prompts records their answers in encounter order.
            LIVE_SELECT.with_borrow_mut(|s| s.as_mut().unwrap().prng = planner_seed(event ^ 0xf216_acb8_3441_f333));
            work.steps += 1;
            b.step(action).ok()?;
            if !b.unsupported.is_empty() { return None; }
            scratch.suffix.push(RecordedCommand { action, selects: recorded_selects(&mut b) });
            if b.is_finished() { return Some(b.score_of()); }
            ordinal = if b.turn == turn { ordinal + 1 } else { 0 };
        }
        None // a score at the command limit is not a terminal witness
    }

    fn certify(&self, score: i32, scratch: &mut Scratch, work: &mut Work) -> (Option<i32>, usize) {
        let length = 1 + scratch.suffix.len();
        let commands = std::iter::once(self.root.clone()).chain(scratch.suffix.drain(..));
        let actual = audit(&self.world.board, commands, work);
        if actual == Some(score) { (actual, length) } else { (None, 0) }
    }
}

#[derive(Default)]
struct Lane { work: Work, search: Duration, verify: Duration, scratch: Scratch, rows: Vec<Cell> }
impl Lane {
    fn row(&mut self, method: Method, index: u32, arm: usize, intervention: Option<&Intervention<'_>>) {
        let start = Instant::now();
        let mut verify = Duration::ZERO;
        let mut scores = [None; TRIALS];
        let mut lengths = [0usize; TRIALS];
        let mut first_selects: &[Vec<usize>] = &[];
        if let Some(x) = intervention {
            first_selects = &x.root.selects;
            for trial in 0..TRIALS {
                let Some(score) = x.simulate(method, trial, &mut self.scratch, &mut self.work) else { continue; };
                let check = Instant::now();
                (scores[trial], lengths[trial]) = x.certify(score, &mut self.scratch, &mut self.work);
                verify += check.elapsed();
            }
        }
        self.rows.push(data!({"world":index,"arm":arm,"firstSelects":first_selects,"scores":scores,"lengths":lengths}));
        self.search += start.elapsed() - verify;
        self.verify += verify;
    }
}

/// Offline only. `actions` contains all original wire arms in their original order.
/// Each method is charged one shared force per (world, arm), not one per trial.
/// Runtimes charge each method the shared root setup once and exclude strict replay.
pub fn coupled_probe(base: &Engine, actions: &[i32], worlds: usize, tape: u32) -> R<Cell> {
    let start = Instant::now();
    if worlds != WORLDS.len() { return Err("physical draw probe requires exactly three worlds".into()); }
    validate(base, actions, worlds, 0)?;
    let _guard = AutoDeckHoldGuard::set(None);
    let mut shared = Work::default();
    let mut lanes: [Lane; 3] = Default::default();
    let mut setup = start.elapsed();
    for (w, index) in WORLDS.into_iter().enumerate() {
        let start = Instant::now();
        let world = deal(base, tape, index);
        setup += start.elapsed();
        for (arm, &action) in actions.iter().enumerate() {
            let start = Instant::now();
            let forced = force(&world.board, action, world.select, 1, &mut shared);
            let x = forced.as_ref().map(|(child, root)| Intervention { world: &world, child, root, arm });
            setup += start.elapsed();
            // Rotate the first method to avoid systematically warming the same lane's data.
            for k in 0..METHODS.len() {
                let i = (w + arm + k) % METHODS.len();
                lanes[i].row(METHODS[i], index, arm, x.as_ref());
            }
        }
    }
    let methods = lanes.into_iter().zip(["cdf", "private", "physical"]).map(|(lane, name)| {
        data!({"name":name,"steps":shared.steps + lane.work.steps,"verifyCommands":lane.work.verify,
            "verifyPrompts":lane.work.verify_prompts,"searchMs":(setup + lane.search).as_secs_f64() * 1000.0,
            "verifyMs":lane.verify.as_secs_f64() * 1000.0,"rows":Cell::array(lane.rows)})
    }).collect();
    Ok(data!({"actions":actions,"worlds":WORLDS,"trialsPerAction":TRIALS,"methods":Cell::array(methods)}))
}

/// Offline DS trial-zero integrity receipt and a bounded fine-key price from the
/// same forced child. Both logical step totals include the shared force attempt.
pub fn paired_fidelity_probe(base: &Engine, actions: &[i32], worlds: usize, tape: u32) -> R<Cell> {
    const HIGH_CREDITS: u64 = 2048;
    if worlds != WORLDS.len() { return Err("paired fidelity probe requires exactly three worlds".into()); }
    validate(base, actions, worlds, HIGH_CREDITS)?;
    let _guard = AutoDeckHoldGuard::set(None);
    let mut shared = Work::default();
    let mut pilot = Work::default();
    let mut high = Work::default();
    let mut scratch = Scratch::default();
    let mut rows = Vec::with_capacity(worlds * actions.len());
    for index in WORLDS {
        let world = deal(base, tape, index);
        for (arm, &action) in actions.iter().enumerate() {
            let forced = force(&world.board, action, world.select, 1, &mut shared);
            let (first_selects, (pilot_score, pilot_length), high_score) = match forced {
                Some((child, root)) => {
                    let x = Intervention { world: &world, child: &child, root: &root, arm };
                    let receipt = x.simulate(Method::Cdf, 0, &mut scratch, &mut pilot)
                        .map_or((None, 0), |s| x.certify(s, &mut scratch, &mut pilot));
                    let first_selects = data!(root.selects);
                    let price = tail::<false>(&world.board, &child, std::iter::once(root),
                        HIGH_CREDITS - 1, world.confirm, None, &mut high);
                    (first_selects, receipt, price.map(|q| q.score))
                }
                None => (data!([]), (None, 0), None),
            };
            rows.push(data!({"world":index,"arm":arm,"firstSelects":first_selects,
                "pilotScore":pilot_score,"pilotLength":pilot_length,"highScore":high_score}));
        }
    }
    Ok(data!({"actions":actions,"worlds":WORLDS,"highCreditsPerCell":HIGH_CREDITS,"rows":Cell::array(rows),
        "sharedForces":shared.steps,"highSteps":shared.steps + high.steps,"highVerifyCommands":high.verify,
        "highVerifyPrompts":high.verify_prompts,"pilotSteps":shared.steps + pilot.steps,
        "pilotVerifyCommands":pilot.verify,"pilotVerifyPrompts":pilot.verify_prompts}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coupled_cards_follow_physical_twins_not_hand_slots() {
        let mut root = score_drink_test_root();
        let left = root.add_card(data!({"id":"twin"}));
        let right = root.add_card(data!({"id":"twin"}));
        root.pools.hand = vec![left, right];
        let mut other = root.clone();
        other.pools.hand.swap(0, 1);
        let created = other.add_card(data!({"id":"twin"}));
        other.pools.hand.push(created);
        let event = event_key(trial_key(41, 3), 2, 0);
        let private = |arm| RaceKeys::new(Method::Private, event, arm);
        let physical = |arm| RaceKeys::new(Method::Physical, event, arm);
        let first = token(&root, &root, 0);
        assert_eq!(first, token(&root, &other, 1));
        assert_ne!(physical(0).draw(first), physical(0).draw(token(&root, &other, 0)));
        for a in [0, 1, 2, -2, -1] {
            let tok = token(&root, &other, a);
            assert_eq!(physical(0).draw(tok), private(0).draw(tok));
            assert_ne!(private(1).draw(tok), private(0).draw(tok));
            assert_eq!(physical(1).draw(tok) == physical(0).draw(tok), a != 2);
        }
        for other_event in [event_key(trial_key(41, 4), 2, 0), event_key(trial_key(41, 3), 3, 0),
            event_key(trial_key(41, 3), 2, 1)] {
            assert_ne!(RaceKeys::new(Method::Physical, other_event, 0).draw(first), physical(0).draw(first));
        }
    }

    #[test]
    fn coupled_replays_each_terminal_even_when_the_forced_root_ends_it() {
        let root = score_drink_test_root();
        let result = coupled_probe(&root, &[-1, -2], 3, 7).unwrap();
        for i in 0..3 {
            let lane = &result["methods"][i];
            assert_eq!(lane["steps"], data!(3 * (2 + TRIALS)));
            assert_eq!(lane["verifyCommands"], data!(3 * 3 * TRIALS));
            assert_eq!(lane["verifyPrompts"], data!(0));
            for w in 0..3 {
                for (a, score) in [0, 75].into_iter().enumerate() {
                    let row = &lane["rows"][2*w + a];
                    assert_eq!(row["firstSelects"], data!([]));
                    assert_eq!(row["scores"], data!(vec![score; TRIALS]));
                    assert_eq!(row["lengths"], data!(vec![a+1; TRIALS]));
                }
            }
        }
    }

    #[test]
    fn paired_fidelity_counts_one_force_and_replays_both_terminal_witnesses() {
        let result = paired_fidelity_probe(&score_drink_test_root(), &[-1, -2], 3, 7).unwrap();
        assert_eq!(result["sharedForces"], data!(6));
        assert_eq!(result["pilotSteps"], data!(9));
        assert_eq!(result["pilotVerifyCommands"], data!(9));
        assert_eq!(result["highVerifyCommands"], data!(9));
        assert_eq!(result["pilotVerifyPrompts"], data!(0));
        assert_eq!(result["highVerifyPrompts"], data!(0));
        assert_eq!(result["highCreditsPerCell"], data!(2048));
        let high_steps = result["highSteps"].as_u64().unwrap();
        // One end arm takes only its force; each drink arm has at most 2047 suffix steps.
        assert!((9..=3 * (1 + 2048)).contains(&high_steps));
        for (w, index) in WORLDS.into_iter().enumerate() {
            for (arm, score) in [0, 75].into_iter().enumerate() {
                assert_eq!(result["rows"][2*w + arm], data!({"world":index,"arm":arm,"firstSelects":[],
                    "pilotScore":score,"pilotLength":arm+1,"highScore":score}));
            }
        }
    }
}
