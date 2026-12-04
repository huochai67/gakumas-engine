use crate::{arr, n, s, tail, Card, Cell, Engine, Master};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TimingStyle { Network, Window, Pace }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Use {
    Unknown, Setup, ExtraTurn, Score, ReviewScore, Boost(i32), Excellent(i32),
    Repeat, ExtraPlay, Draw, Create, Redraw, FreePlay, Heal, Block,
}

struct DrinkPlan {
    kind: Use,
    // Only for Repeat: the Master forms admitted by its card-search predicate.
    // Not a list of cards in the player's deck. Newly generated cards work too.
    targets: Vec<(Arc<str>, i32)>,
    mixed: bool,
}

fn field<'a>(row: &'a Cell, lower: &str, upper: &str) -> &'a Cell {
    row.get(lower).filter(|v| !v.is_null()).unwrap_or_else(|| &row[upper])
}

fn compile(master: &Master, drink: &crate::Drink) -> DrinkPlan {
    use Use::*;
    let mut plan = DrinkPlan { kind: Unknown, targets: Vec::new(), mixed: false };
    if drink.uses <= 0 { return plan; }
    let id = drink.id();
    let mut primary = None;
    let mut side = None;
    let mut repeat = None;
    let mut seen = 0;
    for e in master.consumable_effect_views(id, true) {
        seen += 1;
        let row = e.as_row();
        let turns = n(field(row, "effectTurn", "EffectTurn"));
        let value = n(field(row, "effectValue1", "EffectValue1"));
        let hand = || tail(s(field(row, "movePositionType", "MovePositionType"))) == "Hand";
        let kind = match tail(e.ty()) {
            "ExamReview" | "ExamLessonBuff" | "ExamFullPowerPoint" if value > 0 => Setup,
            // Only recognize permanent subscriptions to simple accumulation effects.
            // Registration alone doesn't tell us what a future trigger actually does.
            "ExamStatusEnchant" if turns < 0 => {
                let enchant = master.enchant(s(field(row, "produceExamStatusEnchantId", "ProduceExamStatusEnchantId")));
                let children = arr(&enchant["produceExamEffectIds"]);
                if children.is_empty() || !children.iter().all(|c| master.effect_view(s(c)).is_some_and(|v| {
                    matches!(tail(v.ty()), "ExamLessonBuff" | "ExamReview" | "ExamCardPlayAggressive" | "ExamFullPowerPoint")
                        && n(field(v.as_row(), "effectValue1", "EffectValue1")) > 0
                })) { return plan; }
                Setup
            }
            "ExamExtraTurn" => ExtraTurn,
            "ExamLesson" if value > 0 => Score,
            "ExamLessonDependExamReview" if value > 0 => ReviewScore,
            "ExamLessonValueMultiple" if value > 0 && turns > 0 => Boost(turns),
            "ExamParameterBuff" => Boost(if turns == 0 { 3 } else { turns.max(1) }),
            "ExamParameterBuffMultiplePerTurn" => Excellent(if turns == 0 { 3 } else { turns.max(1) }),
            "ExamCardSearchEffectPlayCountBuff" if value > 0 && turns == 1 => {
                let search = master.search_view(s(field(row, "produceCardSearchId", "ProduceCardSearchId")));
                let rule = search.row;
                // A dynamic growth/initial/customization predicate cannot be cached by form.
                if repeat.is_some() || rule.is_null() || crate::b(&rule["isCustomized"])
                    || !arr(&rule["effectGroupIds"]).is_empty()
                    || !matches!(tail(s(&rule["examEffectType"])), "" | "Unknown")
                    || tail(s(&rule["cardStatusType"])) == "Initial" { return plan; }
                repeat = Some(search);
                Repeat
            }
            "ExamPlayableValueAdd" => ExtraPlay,
            "ExamCardDraw" => Draw,
            "ExamCardCreateSearch" if hand() => Create,
            "ExamHandGraveCountCardDraw" if value == 0 => Redraw,
            "ExamForcePlayCardSearch" if value == 0 => FreePlay,
            "ExamStaminaRecoverFix" | "ExamStaminaRecoverAdd" if value > 0 => Heal,
            "ExamBlock" | "ExamBlockFix" if value > 0 => Block,
            "ExamStaminaReduceFix" | "ExamStaminaConsumptionAdd" | "ExamStaminaConsumptionDown" => {
                plan.mixed = true;
                continue;
            }
            _ => return plan,
        };
        let target = if matches!(kind, Heal | Block) { &mut side } else { &mut primary };
        if target.is_some_and(|other| other != kind) { return plan; }
        *target = Some(kind);
    }
    // Master omits unresolved references from the executor's span. Do not silently
    // equate a partially resolved drink with its first recognizable component.
    if seen != arr(&master.row("ProduceDrink", id)["produceDrinkEffectIds"]).len() { return plan; }
    plan.kind = primary.or(side).unwrap_or(Unknown);
    plan.mixed |= primary.is_some() && side.is_some();
    if let Some(search) = repeat {
        for row in master.table("ProduceCard") {
            if let Cell::String(id) = &row["id"] {
                let up = n(&row["upgradeCount"]);
                let card = Card::fresh(Arc::clone(id), up);
                if search.matches(master, &card) == Ok(true) {
                    plan.targets.push((Arc::clone(id), up));
                }
            }
        }
        plan.targets.sort_unstable();
    }
    plan
}

#[derive(Default)]
pub(super) struct ResourceTiming {
    slots: Vec<DrinkPlan>,
    // Max public attribute multiplier on or after each scheduled turn of this root.
    peaks: Vec<i32>,
    floor: i32,
    start: i32,
    stock: usize,
}

fn metered(kind: Use) -> bool { !matches!(kind, Use::Unknown | Use::Setup | Use::Heal | Use::Block) }

impl ResourceTiming {
    pub(super) fn new(base: &Engine) -> Self {
        let slots: Vec<_> = base.drinks.iter().map(|d| compile(&base.master, d)).collect();
        let stock = slots.iter().filter(|p| metered(p.kind)).count();
        let mut peaks = Vec::new();
        let mut floor = 1000;
        if stock != 0 && !base.config.turn_permils.is_empty() {
            // Beyond the public schedule the engine repeats its last entry.
            let end = base.limit_turn.min(base.config.turn_permils.len() as i32).max(base.turn);
            peaks.extend((base.turn..=end).map(|t| base.permil_for_turn(t)));
            floor = peaks.iter().copied().min().unwrap_or(1000);
            let mut peak = 0;
            for v in peaks.iter_mut().rev() { peak = peak.max(*v); *v = peak; }
        }
        Self { slots, peaks, floor, start: base.turn, stock }
    }

    pub(super) fn select(&self, b: &Engine, legal: &[i32], scores: &[f32], style: TimingStyle) -> i32 {
        debug_assert!(!legal.is_empty() && legal.len() == scores.len());
        let mut best = f32::NEG_INFINITY;
        let mut choice = legal[0];
        if style == TimingStyle::Network || !legal.iter().any(|&a| a < -1) {
            for (&a, &v) in legal.iter().zip(scores) {
                if v > best { best = v; choice = a; }
            }
            return choice;
        }

        let left = b.limit_turn.saturating_sub(b.turn).max(0);
        let offset = b.turn.saturating_sub(self.start).max(0) as usize;
        let cards = legal.iter().filter(|&&a| a >= 0).count();
        let plays = b.remaining_plays().max(0) as usize;
        let hand = b.pools.hand.len();
        let slot = |a: i32| self.slots.get((-2_i64 - i64::from(a)) as usize);
        let due = if style == TimingStyle::Pace {
            let remaining = legal.iter().filter(|&&a| a < -1 && slot(a).is_some_and(|p| metered(p.kind))).count();
            // With N slots and T turns, release the kth slot near turn k*T/N.
            // Recalculate after each use: a due turn isn't a signal to empty the bag.
            (offset + 1) * self.stock >= (self.stock.saturating_sub(remaining) + 1) * (offset + left as usize + 1)
        } else {
            let current = b.permil_for_turn(b.turn);
            let peak = self.peaks.get(offset).copied().unwrap_or(current);
            current >= peak && current > self.floor
                || current as f32 * b.parameter_multiplier() > peak as f32 * 1000.
        };
        // These are small preferences in the continuation's weighted policy units,
        // never a bonus to the return of a trajectory or a mask on engine actions.
        for (&a, &v) in legal.iter().zip(scores) {
            let mut bid = 0.0;
            if a < -1 {
                if let Some(p) = slot(a) {
                    use Use::*;
                    let release = due || left == 0;
                    let timed = |ready: bool, release: bool| if !ready { -1.0 } else if release { 1.0 } else { -0.5 };
                    bid = match p.kind {
                        Unknown => 0.0,
                        Setup => if left > 0 { 0.5 } else { 0.0 },
                        ExtraTurn => timed(true, left == 0 || (style == TimingStyle::Pace && due)),
                        Score => timed(!b.has("slump"), release),
                        ReviewScore => timed(b.status_value("review") > 0 && !b.has("slump"), release),
                        Boost(span) | Excellent(span) => {
                            let ready = cards > 0 && (p.kind != Excellent(span) || b.has("parameterBuff"));
                            timed(ready, due || left < span)
                        }
                        Repeat => {
                            let target = legal.iter().filter(|&&i| i >= 0).any(|&i| {
                                let c = b.card(b.pools.hand[i as usize]);
                                p.targets.binary_search_by(|(id, up)| (id.as_ref(), *up).cmp(&(c.id(), c.upgrade_count()))).is_ok()
                            });
                            timed(target, release)
                        }
                        ExtraPlay => {
                            if plays == 0 && hand > 0 { 1.0 } // Try to unlock, not a claim the card is payable.
                            else { timed(cards > plays, release) }
                        }
                        Draw | Create | Redraw => {
                            let source = p.kind == Create || !b.pools.deck.is_empty()
                                || (b.config.grave_recycle && !b.pools.grave.is_empty());
                            let room = if p.kind == Redraw { hand != 0 } else { hand < b.config.settings.hand_limit.max(0) as usize };
                            if plays > cards && source && room { 1.0 } // A chance at spending an otherwise idle play.
                            else if p.kind == Redraw && cards > 0 { -1.0 } // Don't discard an actionable hand on schedule.
                            else { timed(plays != 0 && source && room, release) }
                        }
                        FreePlay => timed(true, release || cards == 0),
                        Heal => if b.stamina >= b.max_stamina || b.has("staminaRecoverRestriction") { -1.0 }
                            else if cards == 0 && plays > 0 && hand > 0 { 1.0 } else { 0.0 },
                        Block => if b.has("blockRestriction") { -1.0 } else { 0.0 },
                    };
                    if p.mixed { bid *= 0.5; }
                }
            }
            let value = v + 0.25 * bid;
            if value > best { best = value; choice = a; }
        }
        choice
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, Drink};

    fn board() -> Engine {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([
            {"id":"x","produceDrinkEffectIds":["a"]}, {"id":"y","produceDrinkEffectIds":["b"]},
            {"id":"z","produceDrinkEffectIds":["a","missing"]}, {"id":"w","produceDrinkEffectIds":["c"]},
            {"id":"v","produceDrinkEffectIds":["d"]}, {"id":"r","produceDrinkEffectIds":["repeat"]}
        ]);
        tables["ProduceExamEffect"] = data!([
            {"id":"a","effectType":"ProduceExamEffectType_ExamLessonBuff","effectValue1":2},
            {"id":"b","effectType":"ExamLesson","effectValue1":10},
            {"id":"c","effectType":"ExamPlayableValueAdd","effectCount":1},
            {"id":"d","effectType":"ExamCardDraw","effectValue1":1},
            {"id":"repeat","effectType":"ExamCardSearchEffectPlayCountBuff","effectValue1":1,"effectTurn":1,"produceCardSearchId":"filter"}
        ]);
        tables["ProduceCardSearch"] = data!([{"id":"filter","cardCategories":["ProduceCardCategory_ActiveSkill"]}]);
        tables["ProduceCard"] = data!([
            {"id":"first","category":"ProduceCardCategory_MentalSkill"}, {"id":"second","category":"ProduceCardCategory_ActiveSkill"}
        ]);
        let master = Master::from_pack(data!({"version":2,"rules":{"handLimit":4},"tables":tables})).unwrap();
        let mut b = Engine::empty(Arc::new(master), &mut data!({"turnPermils":[1000,1000,1000,1000,2000,1000]}));
        b.turn = 1; b.limit_turn = 6; b.play_per_turn = 1;
        for id in ["x","y","z","w","v"] { b.drinks.push(Drink::new(data!(id)).unwrap()); }
        b
    }

    #[test]
    fn repeat_window_requires_a_matching_playable_face_on_screen() {
        let mut b = board();
        b.drinks.push(Drink::new(data!("r")).unwrap());
        let p = ResourceTiming::new(&b);
        b.turn = 5;
        let first = b.add_card(data!({"id":"first"}));
        let second = b.add_card(data!({"id":"second"}));
        b.pools.hand.extend([first, second]);
        assert_eq!(p.select(&b, &[0,-7,-1], &[0.0;3], TimingStyle::Window), 0);
        assert_eq!(p.select(&b, &[1,-7,-1], &[0.0;3], TimingStyle::Window), -7);
    }

    #[test]
    fn preserves_unknown_and_stable_network_but_releases_at_public_peak_or_expiry() {
        let mut b = board();
        let p = ResourceTiming::new(&b);
        assert_eq!(p.select(&b, &[-1,-2,-3], &[0.0;3], TimingStyle::Network), -1);
        assert_eq!(p.select(&b, &[-1,-2,-3], &[0.0;3], TimingStyle::Window), -2);
        assert_eq!(p.select(&b, &[-1,-4], &[0.0,0.01], TimingStyle::Window), -4);
        assert_eq!(p.select(&b, &[-1,-3], &[0.0,0.01], TimingStyle::Window), -1);
        for turn in [5, 6] {
            b.turn = turn;
            assert_eq!(p.select(&b, &[-1,-3], &[0.01,0.0], TimingStyle::Window), -3);
        }
    }

    #[test]
    fn pace_spends_one_due_slot_and_saves_the_next() {
        let mut b = board();
        let p = ResourceTiming::new(&b); // Three timed resources across six turns.
        b.turn = 2;
        let legal = [-1,-3,-5,-6];
        assert_eq!(p.select(&b, &legal, &[0.0;4], TimingStyle::Window), -1);
        assert_eq!(p.select(&b, &legal, &[0.0;4], TimingStyle::Pace), -3);
        assert_eq!(p.select(&b, &[-1,-3,-5], &[0.0;3], TimingStyle::Pace), -1);
        // An idle play can be salvaged by drawing, but not by adding more play budget.
        let c = b.add_card(data!({"id":"unseen"}));
        b.pools.deck.push(c);
        assert_eq!(p.select(&b, &[-1,-5,-6], &[0.0;3], TimingStyle::Pace), -6);
        b.pools.deck.clear();
        assert_eq!(p.select(&b, &[-1,-5,-6], &[0.0;3], TimingStyle::Pace), -1);
    }
}
