//! One synchronous counterfactual step per legal action, on a common synthetic deal.
//! Callers supply a *publicly hydrated* engine and an independent planner tape.
//!
//! GKAF0001 columns, in order within each range:
//! - 0–4: base bid minus best, successful probe, Plan1/2/3.
//! - 5–9: turn fraction, turns left, current/next permil relative to remaining peak, log score.
//! - 10–18: stamina fraction, block, plays left, hand size, drink uses, power points, stance,
//!   parameter multiplier, largest hand lesson-value growth.
//! - 19–27: pass/drink/card, explicit added lesson value/hits, total lesson value/hit growth
//!   (including intrinsic fields), resolved stamina cost fraction, resolved non-stamina cost.
//! - 28–37: score gain (absolute and relative log scales), stamina/block/plays/limit-turn/turn/
//!   hand-size deltas, change in largest hand lesson value/hit growth.
//! - 38–47: review/concentration/enthusiastic/power/stance-step/stance-type/multiplier/
//!   good-condition turns/zeal deltas, finished. Columns 28–47 are zero on a failed probe.
use crate::nn::PolicyWorkspace;
use crate::search::{sample_u32, NnGuidance};
use crate::{n, s, tail, Card, Cell, Engine};
use std::cmp::Ordering;

pub const DIM: usize = 48;

#[derive(Default)]
pub struct Features {
    pub rows: Vec<[f32; DIM]>,
    policy: PolicyWorkspace,
}

// Growth operands are small canonical wire objects. Compare borrowed fields, not
// allocation addresses, GUIDs, generated handles, or an earlier draw order.
fn cmp_cells(a: &[Cell], b: &[Cell]) -> Ordering {
    a.iter().zip(b).map(|(a,b)| cmp_cell(a,b)).find(|&c| c != Ordering::Equal)
        .unwrap_or_else(|| a.len().cmp(&b.len()))
}
fn cmp_cell(a: &Cell, b: &Cell) -> Ordering {
    use Cell::*;
    let kind = |v: &Cell| match v { Null => 0, Bool(_) => 1, Number(_) => 2, String(_) => 3, Array(_) => 4, Object(_) => 5 };
    match (a,b) {
        (Bool(a), Bool(b)) => a.cmp(b),
        (Number(a), Number(b)) => a.as_f64().unwrap_or(0.).total_cmp(&b.as_f64().unwrap_or(0.))
            .then_with(|| a.as_u64().cmp(&b.as_u64())).then_with(|| a.as_i64().cmp(&b.as_i64())),
        (String(a), String(b)) => a.cmp(b),
        (Array(a), Array(b)) => cmp_cells(a,b),
        (Object(a), Object(b)) => a.iter().zip(b.iter()).map(|((k,x),(l,y))| k.cmp(l).then_with(|| cmp_cell(x,y)))
            .find(|&c| c != Ordering::Equal).unwrap_or_else(|| a.len().cmp(&b.len())),
        _ => kind(a).cmp(&kind(b)),
    }
}
fn face_cmp(a: &Card, b: &Card) -> Ordering {
    let form = |c: &Card| (c.upgrade_count(), c.customize_count(), c.customize_path(false), c.base_upgrade_count(),
        c.effect_levels(), c.stamina_cost(), c.lesson_value_add(), c.lesson_hit_add());
    a.id().cmp(b.id()).then_with(|| form(a).cmp(&form(b)))
        .then_with(|| cmp_cells(a.captured_ids().unwrap_or_default(), b.captured_ids().unwrap_or_default()))
        .then_with(|| cmp_cells(a.dynamic_ids(), b.dynamic_ids()))
        .then_with(|| cmp_cells(a.added_grows(), b.added_grows()))
        .then_with(|| a.move_effect_used_turn().cmp(&b.move_effect_used_turn()))
        .then_with(|| a.growth_enchant().cmp(b.growth_enchant()))
        .then_with(|| a.encore_registered().cmp(&b.encore_registered()))
        .then_with(|| a.has_support_upgrades().cmp(&b.has_support_upgrades()))
        .then_with(|| cmp_cells(a.entry_ids(), b.entry_ids()))
}

fn public_copy_cmp(root: &Engine, a: crate::C, b: crate::C) -> Ordering {
    face_cmp(root.card(a), root.card(b)).then_with(|| {
        // Two identical faces can have different public play/registration histories.
        let provenance = |h| (
            root.played.iter().position(|p| p.card == h),
            root.enchantments.iter().position(|e| e.rule().card == Some(h)),
        );
        provenance(a).cmp(&provenance(b))
    })
}

fn redeal_pool(root: &Engine, pool: &mut [crate::C], tape: &mut u32) {
    pool.sort_unstable_by(|&a, &b| public_copy_cmp(root, a, b));
    for i in (1..pool.len()).rev() {
        let j = ((u64::from(sample_u32(tape)) * (i + 1) as u64) >> 32) as usize;
        pool.swap(i,j);
    }
}

pub(super) fn public_probe(root: &Engine, mut tape: u32) -> Engine {
    let mut world = root.clone();
    world.future_deck.clear();
    world.select_live = false;
    world.select_fired = false;
    redeal_pool(root, &mut world.pools.deck, &mut tape);
    world.rng = sample_u32(&mut tape);
    world
}

fn growth(c: &Card) -> [f32; 2] {
    let mut g = [0.; 2];
    for m in c.added_grows() {
        let v = n(&m["value"]) as f32;
        match tail(s(&m["growType"])) {
            "LessonAdd" => g[0] += v, "LessonReduce" => g[0] -= v,
            "LessonCountAdd" => g[1] += v, "LessonCountReduce" => g[1] -= v,
            _ => (),
        }
    }
    g
}
fn squish(x: f32, scale: f32) -> f32 { x.signum() * (x.abs() / scale).ln_1p() }
fn bit(x: bool) -> f32 { u8::from(x) as f32 }

// Quantities whose pre/post differences form the action consequences. No future
// return, bootstrap value, deck prefix, or subsequent policy choice is used.
struct State {
    score: i32, stamina: f32, block: f32, plays: f32, limit: f32, turn: f32,
    hand: f32, hand_value: f32, hand_hits: f32, review: f32, concentration: f32,
    enthusiastic: f32, power: f32, stance_step: f32, stance: f32, multiplier: f32,
    good: f32, zeal: f32,
}
impl State {
    fn of(b: &Engine) -> Self {
        let mut hand_value = 0f32;
        let mut hand_hits = 0f32;
        for &h in &b.pools.hand {
            let c = b.card(h);
            let [value,hits] = growth(c);
            hand_value = hand_value.max(value + c.lesson_value_add() as f32);
            hand_hits = hand_hits.max(hits + c.lesson_hit_add() as f32);
        }
        Self { score: b.score_of(), stamina: b.stamina as f32, block: b.block as f32,
            plays: b.remaining_plays() as f32, limit: b.limit_turn as f32, turn: b.turn as f32,
            hand: b.pools.hand.len() as f32, hand_value, hand_hits, review: b.status_value("review") as f32,
            concentration: b.status_value("concentration") as f32, enthusiastic: b.status_value("enthusiastic") as f32,
            power: b.full_power_point as f32, stance_step: b.stance.step as f32, stance: b.stance.ty as f32,
            multiplier: b.parameter_multiplier(), good: b.status_turns("parameterBuff") as f32,
            zeal: b.status_value("zeal") as f32 }
    }
}

impl Features {
    /// `baseline` is the existing weighted GKNet action score, in `legal` order.
    pub fn encode(&mut self, root: &Engine, legal: &[i32], baseline: &[f32], tape: u32) {
        let world = public_probe(root, tape);
        Self::fill(&mut self.rows, &world, legal, baseline);
    }

    /// Offline equivalent: one streaming base-policy pass for the entire group.
    pub fn encode_with_guide(&mut self, root: &Engine, legal: &[i32], guide: &NnGuidance<'_>, tape: u32) {
        let mut world = public_probe(root, tape);
        let tape_start = world.rng;
        let scores = guide.net.action_scores(guide.vocab, &mut world, legal, guide.val_weight, guide.pol_weight, &mut self.policy);
        // Resolving a random cost-fix predicate while encoding cards can consume draws.
        world.rng = tape_start;
        Self::fill(&mut self.rows, &world, legal, scores);
    }

    fn fill(rows: &mut Vec<[f32; DIM]>, world: &Engine, legal: &[i32], baseline: &[f32]) {
        assert_eq!(baseline.len(), legal.len());
        rows.clear();
        rows.reserve(legal.len());
        if legal.is_empty() { return; }
        let prior = State::of(world);
        let current = world.permil_for_turn(world.turn).max(1);
        let next = world.permil_for_turn(world.turn.saturating_add(1).min(world.limit_turn)).max(1);
        // Beyond the finite public schedule, the last multiplier repeats.
        let peak = (world.turn.max(1)..=world.limit_turn.min(world.config.turn_permils.len() as i32))
            .map(|t| world.permil_for_turn(t)).max().unwrap_or(current).max(current);
        let capacity = world.max_stamina.max(1) as f32;
        let plan = world.config.plan_type.as_ref();
        let mut common = [0.; DIM];
        common[2..19].copy_from_slice(&[bit(plan == "Plan1"), bit(plan == "Plan2"), bit(plan == "Plan3"),
            prior.turn / prior.limit.max(1.), (prior.limit-prior.turn).max(0.) / 12., current as f32 / peak as f32,
            next as f32 / peak as f32, squish(prior.score as f32,1.) / 14., prior.stamina / capacity, squish(prior.block,10.),
            prior.plays / 3., prior.hand / 5., world.drinks.iter().map(|d| d.uses.max(0) as f32).sum::<f32>() / 4.,
            prior.power / 10., prior.stance / 4., squish(prior.multiplier,1000.), squish(prior.hand_value,10.)]);
        let best = baseline.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
        for (&a,&base) in legal.iter().zip(baseline) {
            let mut row = common;
            row[0] = if best.is_finite() && base.is_finite() { (base - best).max(f32::MIN) } else { 0. };
            row[19..22].copy_from_slice(&[bit(a == -1), bit(a < -1), bit(a >= 0)]);
            let mut board = world.clone();
            if let Some(&h) = usize::try_from(a).ok().and_then(|i| board.pools.hand.get(i)) {
                let c = board.card(h);
                let [value,hits] = growth(c);
                row[22..26].copy_from_slice(&[squish(value,10.), squish(hits,1.),
                    squish(value + c.lesson_value_add() as f32,10.), squish(hits + c.lesson_hit_add() as f32,1.)]);
                if let Ok(cost) = board.card_stats(h) {
                    row[26] = cost.stamina as f32 / capacity;
                    row[27] = squish((cost.review as f32) + (cost.concentration as f32) + (cost.good as f32)
                        + (cost.excellent as f32) + (cost.full_power as f32) + (cost.aggressive as f32),5.);
                }
                board.rng = world.rng; // Feature inspection cannot advance this arm's experiment.
            }
            // Strict empty prompt prefix: don't borrow or overwrite an outer rollout's
            // TLS sampler, and don't price a partially executed action after a prompt/error.
            if board.step_with_selects(a, Vec::new()).is_ok() {
                let post = State::of(&board);
                let gain = (i64::from(post.score) - i64::from(prior.score)) as f32;
                row[1] = 1.;
                row[28..].copy_from_slice(&[squish(gain,100.) / 6., squish(gain,(prior.score as f32).abs().max(100.)),
                    (post.stamina-prior.stamina) / capacity, squish(post.block-prior.block,10.),
                    (post.plays-prior.plays) / 3., post.limit-prior.limit, post.turn-prior.turn, (post.hand-prior.hand) / 5.,
                    squish(post.hand_value-prior.hand_value,10.), squish(post.hand_hits-prior.hand_hits,1.),
                    squish(post.review-prior.review,5.), squish(post.concentration-prior.concentration,5.),
                    squish(post.enthusiastic-prior.enthusiastic,5.), (post.power-prior.power) / 10.,
                    (post.stance_step-prior.stance_step) / 2., (post.stance-prior.stance) / 4.,
                    squish(post.multiplier-prior.multiplier,1000.), (post.good-prior.good) / 5.,
                    squish(post.zeal-prior.zeal,5.), bit(board.is_finished())]);
            }
            rows.push(row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, Drink, Master};
    use std::sync::Arc;

    fn board() -> Engine {
        let mut tables = data!({});
        for &t in crate::master_pack::REQUIRED_TABLES { tables[t] = data!([]); }
        tables["ProduceDrink"] = data!([
            {"id":"draw","produceDrinkEffectIds":["draw1"]}, {"id":"choose","produceDrinkEffectIds":["draw1","choose1"]}
        ]);
        tables["ProduceExamEffect"] = data!([
            {"id":"draw1","effectType":"ExamCardDraw","effectValue1":1,"effectCount":1},
            {"id":"choose1","effectType":"ExamCardMove","produceCardSearchId":"fromHand","pickRangeType":"Select",
             "pickCountMin":1,"pickCountMax":1,"movePositionType":"ProduceCardMovePositionType_Grave","effectCount":1}
        ]);
        tables["ProduceCardSearch"] = data!([{"id":"fromHand","cardPositionType":"ProduceCardPositionType_Hand"}]);
        tables["ProduceCard"] = data!([{"id":"a","upgradeCount":0}]);
        let master = Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap();
        let mut b = Engine::empty(Arc::new(master), &mut data!({}));
        b.turn = 1; b.limit_turn = 2; b.play_per_turn = 1; b.max_stamina = 50; b.stamina = 50;
        b.drinks.push(Drink::new(data!("draw")).unwrap());
        b
    }

    #[test]
    fn probe_uses_an_independent_deal_of_the_public_faces() {
        let mut b = board();
        for v in [300,100,200] {
            let h = b.add_card(data!({"id":"a","addedGrows":[{"growType":"LessonAdd","value":v}]}));
            b.pools.deck.push(h);
        }
        let mut f = Features::default();
        f.encode(&b, &[-2], &[0.], 17);
        assert_eq!(f.rows[0][1], 1.);
        assert!(f.rows[0][36] > 0.); // A real draw, with measurable copy-specific growth.
        let expected = f.rows.clone();
        b.pools.deck.rotate_left(1);
        b.future_deck.push(vec![b.pools.deck[0]; 4]);
        b.rng = 0xdeadbeef;
        b.select_live = true;
        f.encode(&b, &[-2], &[0.], 17);
        assert_eq!(f.rows, expected);

        let mut rebuilt = board();
        for v in [200,300,100] { // Different public hydration/handle assignment.
            let h = rebuilt.add_card(data!({"id":"a","addedGrows":[{"growType":"LessonAdd","value":v}]}));
            rebuilt.pools.deck.push(h);
        }
        f.encode(&rebuilt, &[-2], &[0.], 17);
        assert_eq!(f.rows, expected);
        b.pools.deck.clear(); // Only the forbidden refill would now produce a card.
        f.encode(&b, &[-2], &[0.], 17);
        assert_eq!((f.rows[0][1], f.rows[0][35]), (1., 0.));
    }

    #[test]
    fn missing_select_discards_the_preceding_draw() {
        let mut b = board();
        let h = b.add_card(data!({"id":"a","lessonValueAdd":30}));
        b.pools.deck.push(h);
        b.drinks.push(Drink::new(data!("choose")).unwrap());
        b.select_live = true;
        let mut f = Features::default();
        f.encode(&b, &[-3,-2], &[0.,0.], 90);
        assert_eq!(f.rows[0][1], 0.);
        assert!(f.rows[0][28..].iter().all(|&v| v == 0.));
        assert_eq!(f.rows[1][1], 1.);
        assert!(f.rows[1][35] > 0.);
    }

    #[test]
    fn equal_faces_and_grow_counts_keep_actual_numeric_operands() {
        let mut b = board();
        for (v,hits) in [(3,1),(30,3)] {
            let h = b.add_card(data!({"id":"a","addedGrows":[
                {"growType":"ProduceCardGrowEffectType_LessonAdd","value":v}, {"growType":"LessonCountAdd","value":hits}]}));
            b.pools.hand.push(h);
        }
        let mut f = Features::default();
        f.encode(&b, &[0,1,-8], &[0.1,0.1,0.], 17);
        assert!(f.rows[1][22] > f.rows[0][22] && f.rows[1][23] > f.rows[0][23]);
        assert_eq!(f.rows[2][1], 0.);
        assert!(f.rows[2][28..].iter().all(|&v| v == 0.));
    }
}
