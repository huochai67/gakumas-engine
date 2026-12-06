//! A wire enchant carries remaining charges, not its source card. Retain only a
//! witnessed grant: the player played the source face and its subscription appeared.
//! Physical handles are always resolved anew in the current public multiset.
use crate::{n, s, tail, Engine, C};
use std::sync::Arc;

#[derive(Clone)]
struct Grant {
    enchant: Box<str>,
    card: Box<str>,
    unique: bool,
    subscribed: bool,
    limit: i32,
    granted: i32,
    turn: i32,
    charges: i32,
    spent: i32,
}

#[derive(Clone, Default)]
pub struct ObservedEncores { grants: Vec<Grant> }

fn only<T>(mut xs: impl Iterator<Item = T>) -> Option<T> {
    let x = xs.next()?;
    xs.next().is_none().then_some(x)
}

fn owner(b: &Engine, face: &str) -> Option<C> {
    let p = &b.pools;
    only(p.hand.iter().chain(&p.deck).chain(&p.grave).chain(&p.hold).chain(&p.lost)
        .copied().filter(|&c| b.card(c).id() == face))
}

fn slot(b: &Engine, id: &str) -> Option<usize> {
    only(b.enchantments.iter().enumerate().filter_map(|(i, e)| (e.enchant_id() == id).then_some(i)))
}

impl ObservedEncores {
    fn witness(&mut self, before: &Engine, action: i32, now: &Engine) {
        let Some(&c) = usize::try_from(action).ok().and_then(|i| before.pools.hand.get(i)) else { return; };
        let card = before.card(c);
        if card.encore_registered() { return; }
        for e in before.master.card_effect_views(card.id(), card.upgrade_count()) {
            if tail(e.ty()) != "ExamStatusEnchantEncore" { continue; }
            let row = e.as_row();
            let id = s(&row["produceExamStatusEnchantId"]);
            if id.is_empty() || self.grants.iter().any(|g| &*g.enchant == id)
                || before.enchantments.iter().any(|e| e.enchant_id() == id) { continue; }
            let Some(left) = slot(now, id).and_then(|i| now.enchantments[i].remaining_uses()) else { continue; };
            self.grants.push(Grant { enchant: id.into(), card: card.id().into(),
                unique: owner(before, card.id()) == Some(c), subscribed: true,
                limit: n(&row["effectValue1"]), granted: before.turn, turn: now.turn, charges: left, spent: 0 });
        }
    }

    /// Call on each ordinary screen after grafting counters and before cloning for
    /// rollouts. A missing shadow after a Select does not undo a visible charge drop.
    pub fn reconcile(&mut self, now: &mut Engine, last: Option<(&Engine, i32)>) -> usize {
        if let Some((before, action)) = last { self.witness(before, action, now); }
        let mut bound = 0;
        for g in &mut self.grants {
            let c = if g.unique { owner(now, &g.card) } else { None };
            g.unique &= c.is_some(); // Don't later identify an ambiguous or vanished physical copy.
            if let Some(c) = c { now.card_mut(c).set_encore_registered(true); }
            if !g.subscribed { continue; } // The owner stays marked even after spending its last charge.
            let Some((i, left)) = slot(now, &g.enchant).and_then(|i| Some((i, now.enchantments[i].remaining_uses()?))) else {
                g.subscribed = false;
                continue;
            };
            if left > g.charges { g.subscribed = false; continue; } // A replacement, not the witnessed grant.
            g.spent = if g.turn == now.turn { g.spent.saturating_add(g.charges - left) } else { 0 };
            g.charges = left;
            g.turn = now.turn;
            let en = &mut now.enchantments[i];
            let rule = Arc::make_mut(en.rule.as_mut().expect("matched a live enchant"));
            rule.encore = true;
            rule.card = c;
            rule.card_provided = c.is_some();
            rule.per_turn_limit = g.limit;
            en.registered_turn = g.granted;
            if g.spent > 0 {
                let prior = if en.fired_turn == now.turn { en.fired_this_turn } else { 0 };
                en.fired_turn = now.turn;
                en.fired_this_turn = prior.max(g.spent);
            }
            bound += usize::from(c.is_some());
        }
        bound
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, Master};

    fn root() -> Engine {
        let mut t = data!({});
        for &k in crate::master_pack::REQUIRED_TABLES { t[k] = data!([]); }
        t["ProduceCard"] = data!([{"id":"owner","playEffects":[{"produceExamEffectId":"points"},{"produceExamEffectId":"subscribe"}]}, {"id":"other"}]);
        t["ProduceExamEffect"] = data!([
            {"id":"points","effectType":"ExamLesson","effectValue1":25,"effectCount":1},
            {"id":"subscribe","effectType":"ExamStatusEnchantEncore","produceExamStatusEnchantId":"enc","effectCount":3,"effectValue1":1,"effectTurn":-1},
            {"id":"replay","effectType":"ExamForcePlayCardSearch","produceCardSearchId":"self"}]);
        t["ProduceExamStatusEnchant"] = data!([{"id":"enc","produceExamTriggerId":"gate","produceExamEffectIds":["replay"]}]);
        t["ProduceExamTrigger"] = data!([{"id":"gate","phaseTypes":["ProduceExamPhaseType_ExamPlayTurnCountInterval"],"phaseValues":[1]}]);
        t["ProduceCardSearch"] = data!([{"id":"self","cardPositionType":"ProduceCardPositionType_Target","isSelf":true}]);
        let m = Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap();
        let mut b = Engine::empty(Arc::new(m), &mut data!({}));
        b.turn = 1; b.limit_turn = 4; b.stamina = 30; b.max_stamina = 30;
        let c = b.add_card(data!({"id":"owner"})); b.pools.hand.push(c);
        b
    }

    fn screen(before: &Engine, charges: i32, duplicate: bool) -> Engine {
        let mut b = Engine::empty(Arc::clone(&before.master), &mut data!({}));
        b.turn = 2; b.limit_turn = 4; b.stamina = 30; b.max_stamina = 30;
        let other = b.add_card(data!({"id":"other"})); b.pools.hand.push(other);
        let c = b.add_card(data!({"id":"owner"})); b.pools.lost.push(c);
        if duplicate { let second = b.add_card(data!({"id":"owner"})); b.pools.grave.push(second); }
        b.register_enchant("enc", &data!({"charges":charges})).unwrap();
        b
    }

    #[test]
    fn replay_uses_the_new_owner_handle_once_and_honors_revealed_charge_spend() {
        let pre = root();
        let mut ledger = ObservedEncores::default();
        let mut b = screen(&pre, 3, false);
        ledger.reconcile(&mut b, Some((&pre, 0)));
        b.tick_triggers("ProduceExamPhaseType_ExamPlayTurnCountInterval", &crate::Cell::Null).unwrap();
        let paid = b.score_of();
        assert!(paid > 0);
        assert_eq!(b.enchantments.len(), 1); // forced owner did not buy a second subscription
        let mut later = screen(&pre, 2, false); // no usable shadow, same turn
        ledger.reconcile(&mut later, None);
        later.tick_triggers("ProduceExamPhaseType_ExamPlayTurnCountInterval", &crate::Cell::Null).unwrap();
        assert_eq!(later.score_of(), 0);
        assert_eq!(later.enchantments[0].remaining_uses(), Some(2));
        later.turn += 1;
        later.tick_triggers("ProduceExamPhaseType_ExamPlayTurnCountInterval", &crate::Cell::Null).unwrap();
        assert_eq!(later.score_of(), paid);
    }

    #[test]
    fn ambiguous_owner_does_not_force_the_triggering_card() {
        let pre = root();
        let mut b = screen(&pre, 2, true);
        ObservedEncores::default().reconcile(&mut b, Some((&pre, 0)));
        b.x.playing = Some(b.pools.hand[0]);
        b.activate_enchant(0).unwrap();
        assert!(b.x.pending_force_plays.is_empty());
        assert_eq!(b.pools.hand.len(), 1);
    }
}
