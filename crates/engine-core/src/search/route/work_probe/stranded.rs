//! One cold Base pilot, then two independent, timed climbs from its exact guide.
//! The teacher may replace the ordinary draw at one unbound suffix menu per trial.
use super::*;

pub const PILOT_MS: u64 = 400;
pub const LANE_MS: u64 = 200;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Quote {
    first: i32, root_selects: Vec<Vec<usize>>, rank: [i32; 4], score: i32,
    verify_commands: usize, verify_prompts: usize,
}

impl Quote {
    fn verified(g: &Guide) -> Self {
        let c = &g.commands[0];
        let r = g.rank;
        Self { first: c.action, root_selects: c.selects.clone(), rank: [r.score, r.drinks_remaining, r.stamina, r.neg_turn],
            score: r.score, verify_commands: g.commands.len(), verify_prompts: g.commands.iter().map(|c| c.selects.len()).sum() }
    }
}

// Strict > keeps the first physical menu entry on a tie. A non-finite bid
// cannot win; a missing/misaligned vector cannot nominate an action at all.
fn highest(actions: &[i32], bids: &[f32]) -> Option<i32> {
    if actions.len() != bids.len() { return None; }
    let (mut max, mut action) = (f32::NEG_INFINITY, None);
    for (&a, &bid) in actions.iter().zip(bids) {
        if bid.is_finite() && bid > max { max = bid; action = Some(a); }
    }
    action
}

#[derive(Default)]
struct Trial { menus: u64, finite: bool, diverged: bool }

impl Trial {
    fn pick(&mut self, drawn: i32, bid: impl FnOnce() -> Option<i32>) -> i32 {
        self.menus += 1;
        if self.menus == 1 {
            if let Some(a) = bid() {
                self.finite = true;
                self.diverged = a != drawn;
                return a;
            }
        }
        drawn
    }
}

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Work {
    trials: u64, steps: u64, rollouts: u64, splice_steps: u64,
    stranded_menus: u64, eligible_trials: u64, teacher_calls: u64, finite_picks: u64, divergences: u64,
    eligible_terminals: u64, divergent_terminals: u64,
    improvements: u64, score_improvements: u64, divergent_score_improvements: u64,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Arm {
    method: &'static str,
    #[serde(flatten)] quote: Quote,
    #[serde(flatten)] work: Work,
    search_ms: f64, verify_ms: f64,
}

fn ms(d: Duration) -> f64 { d.as_secs_f64() * 1e3 }

// Verify on admission, not after the buzzer: the last admitted guide can be
// reported even if the clock runs out while replaying a stronger proposal.
fn root_check(root: &Engine, legal: &[i32], g: &Guide, until: Instant, elapsed: &mut Duration) -> bool {
    let start = Instant::now();
    let ok = g.commands.first().is_some_and(|c| legal.contains(&c.action)) &&
        Guide::follow_while(root, &g.commands, |_| Instant::now() < until) == Some(g.rank);
    let end = Instant::now();
    *elapsed += end - start;
    ok && end < until
}

fn arm<const TEACHER: bool>(root: &Engine, legal: &[i32], initial: &Guide, tape: u32, nn: &NnGuidance<'_>) -> R<Arm> {
    let start = Instant::now();
    let until = start + Duration::from_millis(LANE_MS);
    let mut verify = Duration::ZERO;
    reset_picks(tape);
    if !root_check(root, legal, initial, until, &mut verify) { return Err("stranded-repair arm did not certify its pilot in time".into()); }
    let mut work = Work::default();
    let quote = {
        let (mut actions, mut suffix) = (Vec::with_capacity(12), Vec::with_capacity(40));
        let mut winner = None;
        let mut stats = SearchStats { steps: 0, rollouts: 0 };
        let mut clock = (tape ^ 0x991d_1c31).max(1);
        let mut ws = crate::nn::PolicyWorkspace::default();
        while Instant::now() < until {
            let best = winner.as_ref().unwrap_or(initial);
            let (pivot, span, mut rng) = repair_trial(&mut clock, best.commands.len());
            let mut trial = Trial::default();
            let rank = repair_with_stranding::<true>(best, pivot, span, None, legal, &mut rng, &mut actions, &mut suffix,
                until, &mut stats, |_, _| None, |_, _, _| None, |b, menu, drawn| trial.pick(drawn, || {
                    if !TEACHER { return None; }
                    // Public feature extraction can call cost/condition predicates.
                    // Do not advance the repaired board's RNG or its live Selects.
                    let mut observation = b.clone();
                    observation.select_live = false;
                    highest(menu, raw_teacher_bids(nn, &mut observation, menu, &mut ws))
                }));
            work.trials += 1;
            work.stranded_menus += trial.menus;
            work.eligible_trials += u64::from(trial.menus > 0);
            work.teacher_calls += u64::from(TEACHER && trial.menus > 0);
            work.finite_picks += u64::from(trial.finite);
            work.divergences += u64::from(trial.diverged);
            if Instant::now() >= until { break; }
            let Some(rank) = rank else { continue; };
            work.rollouts += 1;
            work.eligible_terminals += u64::from(trial.menus > 0);
            work.divergent_terminals += u64::from(trial.diverged);
            if rank <= best.rank { continue; }
            let Some(next) = best.splice_while(pivot, legal, &mut suffix, rank, || {
                if Instant::now() >= until { return false; }
                work.splice_steps += 1;
                true
            }) else { continue; };
            if !root_check(root, legal, &next, until, &mut verify) {
                if Instant::now() >= until { break; }
                return Err("stranded-repair splice disagrees with original-root rank or ordered Selects".into());
            }
            if Instant::now() >= until { break; }
            work.improvements += 1;
            work.score_improvements += u64::from(rank.score > best.rank.score);
            work.divergent_score_improvements += u64::from(trial.diverged && rank.score > best.rank.score);
            winner = Some(next);
        }
        work.steps = stats.steps;
        Quote::verified(winner.as_ref().unwrap_or(initial))
    };
    Ok(Arm { method: if TEACHER { "candidate" } else { "control" }, quote, work,
        search_ms: ms(start.elapsed()), verify_ms: ms(verify) })
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample {
    tape: u8, pilot: Quote, pilot_rollouts: u64, pilot_ms: f64, pilot_verify_ms: f64, arms: [Arm; 2],
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, order: u8, hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Sample> {
    let _hold = AutoDeckHoldGuard::set(hold);
    let start = Instant::now();
    let legal = checked_menu(&mut root.clone(), public)?;
    reset_picks(tape);
    let mut retired = None;
    let route = improve_lanes::<1>(root, &legal, &[], PILOT_MS, team::THREADS, team::LEVEL, team::INNER, tape, Some(nn),
        hold, ColdLanes::Base, |_, _, _, _, _, _| {}, |_, g, _| retired = Some(g.rank), #[cfg(feature = "route-ledger")] None)
        .ok_or("stranded-repair Base pilot produced no terminal")?;
    let pilot_ms = ms(start.elapsed());
    let check = Instant::now();
    reset_picks(tape);
    let guide = Guide::replay(root, &legal, route.commands).filter(|g| Some(g.rank) == retired && g.rank.score == route.score)
        .ok_or("stranded-repair Base pilot did not reproduce its full terminal rank")?;
    let pilot = Quote::verified(&guide);
    let pilot_verify_ms = ms(check.elapsed());
    let control = || arm::<false>(root, &legal, &guide, tape, nn);
    let candidate = || arm::<true>(root, &legal, &guide, tape, nn);
    let arms = if order % 2 == 0 { [control()?, candidate()?] } else { [candidate()?, control()?] };
    Ok(Sample { tape: order, pilot, pilot_rollouts: route.rollouts, pilot_ms, pilot_verify_ms, arms })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebound_and_forced_menus_cannot_use_the_first_stranded_bid() {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        tables["ProduceCard"] = data!([{"id":"blank"}]);
        tables["ProduceDrink"] = data!([{"id":"extra","produceDrinkEffectIds":["again"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"again","effectType":"ExamPlayableValueAdd","effectCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1; root.limit_turn = 1; root.play_per_turn = 1; root.auto_end_turn = true;
        let c = root.add_card(data!({"id":"blank"})); root.pools.hand.push(c);
        root.drinks.push(Drink::new(data!("extra")).unwrap());
        for extra_choices in [false, true] {
            if extra_choices { for _ in 0..2 { root.drinks.push(Drink::new(data!("extra")).unwrap()); } }
            let legal = [0, -2];
            let g = Guide::replay(&root, &legal, vec![RecordedCommand { action: 0, selects: Vec::new() }]).unwrap();
            let mut trial = Trial::default();
            let mut bids = 0;
            let mut suffix = Vec::new();
            // Buy an extra play instead of the parent's final card. That card
            // must still rebind, then only the remaining bottles and pass are legal.
            let rank = repair_with_stranding::<true>(&g, 0, 1, Some(-2), &legal, &mut 7, &mut Vec::new(), &mut suffix,
                StepCap(16), &mut SearchStats { steps: 0, rollouts: 0 }, |_, _| None, |_, _, _| None,
                |_, menu, drawn| trial.pick(drawn, || { bids += 1; Some(menu[0]) })).unwrap();
            assert_eq!([suffix[0].action, suffix[1].action], [-2, 0]);
            assert_eq!(Guide::follow(&root, &suffix, |_| ()), Some(rank));
            assert_eq!((bids, trial.menus), if extra_choices { (1, 2) } else { (0, 0) });
        }
    }

    #[test]
    fn no_finite_bid_leaves_the_draw_and_spends_the_only_attempt() {
        let actions = [-3, -2, -1];
        assert_eq!(highest(&actions, &[f32::NAN, -1.0, -1.0]), Some(-2));
        let mut trial = Trial::default();
        assert_eq!(trial.pick(-3, || highest(&actions, &[f32::INFINITY, f32::NAN, f32::NEG_INFINITY])), -3);
        assert_eq!(trial.pick(-2, || panic!("second bid")), -2);
        assert!(!trial.finite && !trial.diverged);
    }

    #[test]
    fn original_root_audit_rejects_equal_score_with_wrong_rank_or_extra_prompt() {
        let root = super::super::super::tests::juice_root();
        let mut g = Guide::replay(&root, &[-1], vec![RecordedCommand { action: -1, selects: Vec::new() }]).unwrap();
        let until = Instant::now() + Duration::from_secs(1);
        let mut elapsed = Duration::ZERO;
        assert!(root_check(&root, &[-1], &g, until, &mut elapsed));
        g.rank.stamina += 1;
        assert!(!root_check(&root, &[-1], &g, until, &mut elapsed));
        g.rank.stamina -= 1;
        g.commands[0].selects.push(vec![]);
        assert!(!root_check(&root, &[-1], &g, until, &mut elapsed));
    }
}
