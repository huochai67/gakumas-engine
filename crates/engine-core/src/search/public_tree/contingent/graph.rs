//! A sparse policy for the first four non-forced decisions after the root action.
//! Positions merge within resource/multiplier bands and by a multiset fingerprint
//! of the accessible faces. Inaccessible card identities, sunk score, histories,
//! scheduled effects and hidden draw order are not part of the abstraction.
use crate::{n, nn::NnVocab, tail, Card, Cell, Engine};
use std::collections::{hash_map::DefaultHasher, BTreeMap};
use std::hash::{Hash, Hasher};

pub(in crate::search::public_tree) const H: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::search::public_tree) enum Move {
    Pass,
    Drink(u16),
    Card { id: u16, upgrade: i32, form: u64 },
}

fn fingerprint(x: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    x.hash(&mut h);
    h.finish()
}

// Project only visible modifier operands, not the card's serialized state. Growth
// sources can represent options by a master ID or an inline public effect row.
fn operand(g: &Cell) -> u64 {
    if let Some(id) = g.as_str() { return fingerprint(id); }
    let field = |a: &str, b: &str| g[a].as_str().or_else(|| g[b].as_str()).unwrap_or("");
    fingerprint((field("growEffectId", "id"), tail(field("growType", "effectType")),
        n(&g["value"]), field("effectId", "playProduceExamEffectId")))
}

pub(in crate::search::public_tree) fn form(c: &Card) -> u64 {
    let modifiers = |mods: &[Cell]| mods.iter().fold(0u64, |sum, g| sum.wrapping_add(operand(g)));
    // Dynamic screen grows have already been materialized as added_grows by
    // hydration. Hashing both the source JSON and its operands would double count.
    fingerprint((c.customize_count(), c.customize_path(false), c.effect_levels(), c.stamina_cost(),
        c.lesson_value_add(), c.lesson_hit_add(), c.captured_ids().map(modifiers), modifiers(c.added_grows())))
}

pub(in crate::search::public_tree) fn movement(v: &NnVocab, b: &Engine, a: i32) -> Option<Move> {
    match a {
        -1 => Some(Move::Pass),
        0.. => {
            let c = b.card(*b.pools.hand.get(a as usize)?);
            let id = v.card_idx(c.id());
            (id != 0).then(|| Move::Card { id, upgrade: c.upgrade_count(), form: form(c) })
        }
        _ => {
            let id = v.drink_idx(b.drinks.get((-2_i64 - i64::from(a)) as usize)?.id());
            (id != 0).then_some(Move::Drink(id))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::search::public_tree) struct Key {
    turn: u8, left: u8, plays: u8, stance: [u8; 2], resources: [u8; 2], gauges: [u8; 6],
    multiplier: u16, hand_size: u8, deck_band: u8, menu_size: u16, menu: u64, portable: bool,
}

fn byte(x: i32) -> u8 { x.clamp(0, 255) as u8 }
// Zero, 1, 2–3, 4–7, etc. Keep zero distinct even on very small gauges.
fn band(x: i32) -> u8 { (u32::BITS - (x.max(0) as u32).leading_zeros()) as u8 }

fn position(b: &Engine, menu_size: usize, menu: u64, portable: bool) -> Key {
    let multiplier = b.permil_for_turn(b.turn) as f32 * b.parameter_multiplier();
    Key {
        turn: byte(b.turn), left: byte(b.limit_turn.saturating_sub(b.turn)), plays: byte(b.remaining_plays()),
        stance: [byte(b.stance.ty), byte(b.stance.step)], resources: [band(b.stamina), band(b.block)],
        gauges: [band(b.full_power_point), band(b.status_value("review")), band(b.status_value("concentration")),
            band(b.status_value("enthusiastic")), band(b.status_value("zeal")), byte(b.status_turns("parameterBuff"))],
        multiplier: (multiplier / 50_000.) as u16, hand_size: b.pools.hand.len().min(255) as u8,
        deck_band: band(b.pools.deck.len().min(i32::MAX as usize) as i32),
        menu_size: menu_size.min(u16::MAX as usize) as u16, menu, portable,
    }
}

fn observe(v: &NnVocab, b: &Engine, legal: &[i32], mut remember: impl FnMut(usize, Move)) -> Key {
    let mut menu = 0u64;
    let mut portable = true;
    for (i, &a) in legal.iter().enumerate() {
        if let Some(m) = movement(v, b, a) {
            // Unlike XOR, repeated equal faces contribute their multiplicity.
            menu = menu.wrapping_add(fingerprint(m));
            remember(i, m);
        } else {
            portable = false;
        }
    }
    position(b, legal.len(), menu, portable)
}

pub(in crate::search::public_tree) fn key(v: &NnVocab, b: &Engine, legal: &[i32]) -> Key {
    observe(v, b, legal, |_, _| {})
}

#[derive(Default, Clone)]
pub(in crate::search::public_tree) struct Table {
    layers: [BTreeMap<Key, Move>; H as usize],
}

impl Table {
    pub(in crate::search::public_tree) fn insert(&mut self, ply: u8, k: Key, action: Move) -> bool {
        if !k.portable { return false; }
        let Some(layer) = self.layers.get_mut(ply as usize) else { return false; };
        layer.insert(k, action).is_none()
    }
    pub(in crate::search::public_tree) fn is_empty(&self) -> bool { self.layers.iter().all(BTreeMap::is_empty) }
    pub(in crate::search::public_tree) fn choose(&self, ply: u8, v: &NnVocab, b: &Engine, legal: &[i32]) -> Option<i32> {
        let layer = self.layers.get(ply as usize)?;
        if layer.is_empty() { return None; }
        // A regular screen fits here; larger menus still resolve completely. Never
        // allocate or cache a handle, and decode each ordinary legal face only once.
        let mut faces = [Move::Pass; 12];
        let k = observe(v, b, legal, |i, m| { if let Some(slot) = faces.get_mut(i) { *slot = m; } });
        let wanted = layer.get(&k)?;
        let mut matches = legal.iter().enumerate().filter_map(|(i, &a)| {
            let m = faces.get(i).copied().or_else(|| movement(v, b, a))?;
            (m == *wanted).then_some(a)
        });
        let a = matches.next()?;
        matches.next().is_none().then_some(a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, Drink, Master};
    use std::sync::Arc;

    fn board() -> (NnVocab, Engine) {
        let mut t = data!({});
        for &k in crate::master_pack::REQUIRED_TABLES { t[k] = data!([]); }
        t["ProduceCard"] = data!([{"id":"a","upgradeCount":0},{"id":"b","upgradeCount":0}]);
        t["ProduceDrink"] = data!([{"id":"tea"}]);
        let m = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap());
        let v = NnVocab::from_master(&m);
        let mut b = Engine::empty(m, &mut data!({}));
        b.turn = 3; b.limit_turn = 5; b.play_per_turn = 1;
        for value in [1, 20] {
            let c = b.add_card(data!({"id":"a","addedGrows":[{"growType":"LessonAdd","value":value}]}));
            b.pools.hand.push(c);
        }
        for id in ["a", "b"] { let c = b.add_card(data!({"id":id})); b.pools.deck.push(c); }
        b.drinks.push(Drink::new(data!("tea")).unwrap());
        (v, b)
    }

    #[test]
    fn decision_follows_visible_growth_not_hand_slot_or_hidden_deal() {
        let (v, mut b) = board();
        let before = [-2, -1, 0, 1];
        let k = key(&v, &b, &before);
        let mut t = Table::default();
        t.insert(0, k, movement(&v, &b, 1).unwrap());
        b.pools.deck.reverse(); b.rng = 91; b.future_deck.push(b.pools.deck.clone());
        b.pools.hand.reverse(); b.judge_parameter += 100;
        let after = [1, 0, -2, -1];
        assert_eq!(key(&v, &b, &after), k);
        assert_eq!(t.choose(0, &v, &b, &after), Some(0));
        assert_eq!(t.choose(1, &v, &b, &after), None);
        assert_eq!(t.choose(H, &v, &b, &after), None);
    }

    #[test]
    fn equal_sized_menus_and_public_stages_are_distinct() {
        let (v, mut b) = board();
        let legal = [-1, 0];
        let k = key(&v, &b, &legal);
        assert_ne!(k, key(&v, &b, &[-1, 1])); // same ID, different growth value
        assert_ne!(k, key(&v, &b, &[-1, -2]));
        b.stance.step += 1;
        assert_ne!(k, key(&v, &b, &legal));
        b.stance.step -= 1; b.turn += 1;
        assert_ne!(k, key(&v, &b, &legal));
    }

    #[test]
    fn missing_ambiguous_and_unknown_moves_abstain() {
        let (v, mut b) = board();
        let wanted = movement(&v, &b, 0).unwrap();
        let mut t = Table::default();
        let missing = [-1, 1];
        t.insert(0, key(&v, &b, &missing), wanted);
        assert_eq!(t.choose(0, &v, &b, &missing), None);
        let copy = b.add_card(data!({"id":"a","addedGrows":[{"growType":"LessonAdd","value":1}]}));
        b.pools.hand.push(copy);
        let ambiguous = [2, -1, 0];
        t.insert(0, key(&v, &b, &ambiguous), wanted);
        assert_eq!(t.choose(0, &v, &b, &ambiguous), None);
        let unknown = b.add_card(data!({"id":"not-in-vocabulary"}));
        b.pools.hand.push(unknown);
        assert_eq!(movement(&v, &b, 3), None);
        let menu = [0, 3, -1];
        t.insert(0, key(&v, &b, &menu), wanted);
        assert_eq!(t.choose(0, &v, &b, &menu), None);
    }
}
