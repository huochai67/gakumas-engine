//! Fixed-size witness for a single exam-start Shortage / RandomPool / DeckRandom creation.
//! Compile weights and Initial flags once from the engine's Master, not from a list of card IDs.
use super::{advance, next_rand, Jump};
use engine_core::{arr, n, refs, s, Cell, Engine};
use serde_json::Value;
use std::collections::HashMap;

const MAX_CARDS: usize = 64;
const MAX_TICKETS: usize = 256;
const ABSENT: u8 = MAX_CARDS as u8;
const INITIAL: u8 = 128;

pub(in crate::seedlock) struct Topup {
    originals: [u8; MAX_CARDS],
    raw_len: usize,
    // The lottery restores original ticket rank before inserting. For contiguous runs
    // of an ID the public count differences therefore determine insertion ordinals.
    generated: Vec<u8>,
    hand: Vec<u8>,
    names: Vec<Box<str>>,
    original_prefix: Vec<u8>,
    has_initial: bool,
    tickets: Vec<u8>,
    wanted: [u8; MAX_CARDS + 1],
    search_keys: Jump,
    insertions: Jump,
}

// Accept only phases whose effects cannot change the hand/ID constraints or advance
// the pre-lottery RNG. An unknown mutation is not a reason to try the raw-deck kernel.
fn shortage(template: &Engine) -> Option<&Cell> {
    let master = &template.master;
    let mut found = None;
    for slot in template.enchantments.iter().filter(|e| !e.is_null()) {
        let row = master.enchant(slot.enchant_id());
        let tr = master.trigger(s(&row["produceExamTriggerId"]));
        if tr.is_null() { return None; }
        let phases = arr(&tr["phaseTypes"]);
        let exam = phases.iter().any(|p| s(p).rsplit('_').next() == Some("ExamStartExam"));
        let dealt = phases.iter().any(|p| matches!(s(p).rsplit('_').next(),
            Some("ExamStartTurn" | "ExamTurnTimer" | "StartExamPlay")));
        if !exam && !dealt { continue; }
        if !arr(&row["produceCardGrowEffectIds"]).is_empty()
            || exam && (!arr(&tr["fieldStatusTypes"]).is_empty() || !arr(&tr["fieldStatusProduceCardSearchIds"]).is_empty()
                || !s(&tr["produceCardSearchId"]).is_empty()) {
            return None;
        }
        for eid in refs(&row["produceExamEffectIds"], "produceExamEffectId") {
            let e = master.effect(eid);
            let search = master.search(s(&e["produceCardSearchId"]));
            if !s(&e["chainProduceExamEffectId"]).is_empty() || !arr(&e["chainProduceExamEffectIds"]).is_empty() {
                return None;
            }
            match s(&e["effectType"]) {
                "ProduceExamEffectType_ExamCardCreateSearch" if exam && !dealt && found.is_none()
                    && s(&e["pickCountType"]).ends_with("_Shortage")
                    && s(&e["pickRangeType"]).ends_with("_Random")
                    && s(&e["movePositionType"]).ends_with("_DeckRandom")
                    && s(&search["orderType"]).ends_with("_Random")
                    && s(&search["cardPositionType"]).ends_with("_RandomPool")
                    && n(&search["limitCount"]) == 0 => found = Some(e),
                // The first-turn batch can pay a scalar or decline it (attribute/status
                // gate). Neither outcome changes the deal. During an enchant, the core
                // suppresses nested status-change and stamina-reduction notifications.
                "ProduceExamEffectType_ExamLessonBuff" | "ProduceExamEffectType_ExamParameterBuff"
                    | "ProduceExamEffectType_ExamReview" | "ProduceExamEffectType_ExamCardPlayAggressive" => (),
                "ProduceExamEffectType_ExamParameterBuffMultiplePerTurn" | "ProduceExamEffectType_ExamBlock"
                    | "ProduceExamEffectType_ExamStaminaReduceFix"
                    // Extra play pays into playableValueAdd, not a card draw. An
                    // attribute-gated grant or miss after the deal preserves its order.
                    | "ProduceExamEffectType_ExamPlayableValueAdd" if dealt && !exam => (),
                "ProduceExamEffectType_ExamAddGrowEffect" if s(&e["pickRangeType"]).ends_with("_All")
                    && !s(&search["orderType"]).ends_with("_Random")
                    && !s(&e["pickCountType"]).ends_with("_Shortage")
                    && refs(&e["produceCardGrowEffectIds"], "id").iter().all(|id| {
                        matches!(s(&master.grow(id)["growType"]).rsplit('_').next(),
                            Some("LessonAdd" | "LessonReduce" | "LessonCountAdd" | "LessonCountReduce" | "BlockAdd" | "BlockReduce"))
                    }) => (),
                // In this final entry batch the engine admits all triggers before any payout:
                // registering a subscription cannot deal a second hand in this batch.
                "ProduceExamEffectType_ExamStatusEnchant" | "ProduceExamEffectType_ExamLessonValueMultiple"
                    | "ProduceExamEffectType_ExamStaminaRecoverMultiple" if dealt && !exam => (),
                _ => return None,
            }
        }
    }
    found
}

impl Topup {
    pub(in crate::seedlock) fn compile(template: &Engine, obs: &Value) -> Option<std::sync::Arc<Self>> {
        let hand = obs["hand"].as_array()?;
        let deck = obs["deck"].as_array()?;
        let raw_len = template.pools.deck.len();
        let total = hand.len() + deck.len();
        if total > MAX_CARDS || raw_len == 0 || raw_len >= total
            || hand.len() != total.min(template.draw_per_turn.max(1) as usize)
            || ["grave", "hold", "lost"].iter().any(|&k| obs[k].as_array().is_some_and(|a| !a.is_empty())) {
            return None;
        }
        let effect = shortage(template)?;
        let mut scratch = template.clone();
        let reference = s(&effect["pickCountReferenceProduceCardSearchId"]);
        let reference_row = template.master.search(reference);
        if reference_row.is_null() || s(&reference_row["orderType"]).ends_with("_Random")
            || !s(&reference_row["cardPositionType"]).ends_with("_Deck") { return None; }
        let count = scratch.search_count(reference).ok()?;
        let take = total - raw_len;
        if n(&effect["pickCountMin"]) != n(&effect["pickCountMax"])
            || n(&effect["pickCountMin"]) - count != take as i32 { return None; }
        let mut search = template.master.search(s(&effect["produceCardSearchId"])).clone();
        let pool = search["produceCardRandomPoolId"].as_str().filter(|s| !s.is_empty())
            .unwrap_or_else(|| s(&search["produceCardPoolId"]));
        // Bound materialization before invoking candidates_for on an arbitrary Master.
        let ratios = arr(&template.master.row("ProduceCardPool", pool)["produceCardRatios"]);
        if ratios.iter().map(|r| i64::from(n(&r["ratio"]).max(0))).sum::<i64>() > MAX_TICKETS as i64 {
            return None;
        }
        // Use core's actual plan/whitelist/search predicates and ticket multiplicities,
        // but request enrollment order, not a random permutation of those tickets.
        search["orderType"] = "ProduceCardOrderType_Unknown".into();
        let hits = scratch.candidates_for(&search).ok()?;
        if hits.len() < take || hits.len() > MAX_TICKETS { return None; }
        let mut codes = HashMap::new();
        let mut names = Vec::new();
        let mut wanted = [0u8; MAX_CARDS + 1];
        let mut seen_hand = Vec::with_capacity(hand.len());
        for (i, face) in hand.iter().chain(deck).enumerate() {
            let id = face["id"].as_str().filter(|s| !s.is_empty())?;
            let next = codes.len() as u8;
            let code = *codes.entry(id).or_insert_with(|| { names.push(Box::from(id)); next });
            wanted[code as usize] += 1;
            if i < hand.len() { seen_hand.push(code); }
        }
        let mut originals = [0; MAX_CARDS];
        let mut present = [false; MAX_CARDS];
        for (slot, &ch) in originals.iter_mut().zip(&template.pools.deck) {
            let code = *codes.get(template.card(ch).id())?;
            present[code as usize] = true;
            wanted[code as usize] = wanted[code as usize].checked_sub(1)?;
            *slot = code | if template.is_initial_card(ch).ok()? { INITIAL } else { 0 };
        }
        let mut generated = Vec::with_capacity(take);
        let mut tickets = Vec::with_capacity(hits.len());
        let mut admitted = [false; MAX_CARDS];
        let mut previous = None;
        for ch in hits {
            let code = codes.get(scratch.card(ch).id()).copied().unwrap_or(ABSENT);
            tickets.push(code);
            if code == ABSENT || wanted[code as usize] == 0 { continue; }
            let card = code | if scratch.is_initial_card(ch).ok()? { INITIAL } else { 0 };
            if previous != Some(card) {
                if std::mem::replace(&mut admitted[code as usize], true) { return None; }
                generated.extend(std::iter::repeat_n(card, wanted[code as usize] as usize));
                previous = Some(card);
            }
        }
        if generated.len() != take { return None; }
        // Insertion does not reorder originals. Remove generated cards from the
        // Initial-first deal and the remaining hand is a prefix of the original-only
        // deal. Do not attribute an ambiguous overlapping ID to either population.
        let original_prefix = seen_hand.iter().copied()
            .take_while(|&c| !present[c as usize] || wanted[c as usize] == 0)
            .filter(|&c| present[c as usize]).collect();
        let n = tickets.len();
        let has_initial = originals[..raw_len].iter().chain(&generated).any(|&c| c & INITIAL != 0);
        Some(std::sync::Arc::new(Self { originals, raw_len, generated, hand: seen_hand, names, original_prefix, has_initial, tickets, wanted,
            search_keys: Jump::new(n), insertions: Jump::new(3 * n + 1) }))
    }

    // Only use the unambiguous original-only prefix. Initial cards are
    // dealt in reverse and can come from any position. Every ordinary card
    // in that prefix must have been in its first prefix.len() shuffled slots.
    pub(super) fn tail_filter(&self) -> Option<super::TailFilter> {
        Self::original_filter(&self.originals[..self.raw_len], &self.original_prefix)
    }

    fn original_filter(originals: &[u8], prefix: &[u8]) -> Option<super::TailFilter> {
        let initial = originals.iter().filter(|&&c| c & INITIAL != 0).count();
        let mut required = 0u64;
        for &id in prefix.iter().skip(initial) {
            let mut positions = originals.iter().enumerate().filter(|&(_, &c)| c == id);
            if let Some((i, _)) = positions.next() {
                if positions.next().is_none() { required |= 1u64 << i; }
            }
        }
        super::TailFilter::new(originals.len(), prefix.len(), required)
    }

    fn prefix(&self, deck: &[u8], hand: &[u8]) -> bool {
        if !self.has_initial { return deck.starts_with(hand); }
        let order = deck.iter().rev().filter(|&&c| c & INITIAL != 0)
            .chain(deck.iter().filter(|&&c| c & INITIAL == 0));
        hand.iter().zip(order).all(|(&want, &card)| want == (card & !INITIAL))
    }

    #[inline]
    fn shuffle(&self, rng: &mut u32) -> [u8; MAX_CARDS] {
        let mut deck = self.originals;
        for i in (1..self.raw_len).rev() {
            let j = next_rand(rng, (i + 1) as u32) as usize;
            deck.swap(i, j);
        }
        deck
    }

    #[inline]
    fn insert(&self, deck: &mut [u8; MAX_CARDS], rng: u32) {
        let mut insert_rng = self.insertions.state(rng);
        let mut places = [0u16; MAX_CARDS];
        let places = &mut places[..self.generated.len()];
        for (ordinal, key) in places.iter_mut().enumerate() {
            *key = (next_rand(&mut insert_rng, self.raw_len as u32) as u16) << 6 | ordinal as u16;
        }
        places.sort_unstable();
        for (added, &key) in places.iter().enumerate() {
            let pos = (key >> 6) as usize;
            deck.copy_within(pos..self.raw_len + added, pos + 1);
            deck[pos] = self.generated[(key & 63) as usize];
        }
    }

    pub(in crate::seedlock) fn code(&self, id: &str) -> Option<u16> {
        self.names.iter().position(|name| name.as_ref() == id).map(|i| i as u16)
    }

    // For the deal index only; callers pass an already discovered opening candidate.
    // The true command may tutor from the middle instead of drawing this queue.
    pub(in crate::seedlock) fn remaining_queue(&self, mut rng: u32) -> ([u16; MAX_CARDS], usize) {
        let mut deck = self.shuffle(&mut rng);
        self.insert(&mut deck, rng);
        let deck = &deck[..self.raw_len + self.generated.len()];
        let iter = deck.iter().rev().filter(|&&c| c & INITIAL != 0)
            .chain(deck.iter().filter(|&&c| c & INITIAL == 0)).skip(self.hand.len());
        let mut queue = [0; MAX_CARDS];
        for (dst, &card) in queue.iter_mut().zip(iter) { *dst = u16::from(card & !INITIAL); }
        (queue, deck.len() - self.hand.len())
    }

    pub(super) fn matches(&self, mut rng: u32) -> bool {
        let mut deck = self.shuffle(&mut rng);
        if !self.prefix(&deck[..self.raw_len], &self.original_prefix) { return false; }
        self.insert(&mut deck, rng);
        if !self.prefix(&deck[..self.raw_len + self.generated.len()], &self.hand) { return false; }

        // pick_impl(Random, Random): discard N keys, order N tickets by N keys,
        // consume one count draw (even when min==max), then take the lowest K new
        // keys. next_key XORs the sign bit before signed comparison, i.e. unsigned
        // order on the old RNG state. Nonzero xorshift keys never tie within N.
        let mut keys = [0u64; MAX_TICKETS];
        let keys = &mut keys[..self.tickets.len()];
        let mut rng = self.search_keys.state(rng);
        for (i, key) in keys.iter_mut().enumerate() {
            *key = (u64::from(rng) << 8) | i as u64;
            advance(&mut rng);
        }
        let take = self.generated.len();
        if take == 1 {
            // The winning pick key votes for a *rank* in the first permutation,
            // not a ticket ordinal. Select that rank without sorting all tickets.
            advance(&mut rng);
            let mut rank = 0;
            let mut lowest = rng;
            for i in 1..keys.len() {
                advance(&mut rng);
                if rng < lowest { lowest = rng; rank = i; }
            }
            let ticket = (*keys.select_nth_unstable(rank).1 & 255) as usize;
            return self.wanted[self.tickets[ticket] as usize] != 0;
        }
        keys.sort_unstable();
        advance(&mut rng);
        for key in keys.iter_mut() {
            *key = (u64::from(rng) << 8) | (*key & 255);
            advance(&mut rng);
        }
        if take < keys.len() { keys.select_nth_unstable(take); }
        let mut left = self.wanted;
        keys[..take].iter().all(|&key| {
            let count = &mut left[self.tickets[(key & 255) as usize] as usize];
            if *count == 0 { false } else { *count -= 1; true }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seedlock::scan::instantiate_seed_engine;
    use engine_core::{data, Master};
    use serde_json::json;
    use std::sync::Arc;

    #[test]
    fn only_unique_regular_originals_constrain_the_shuffle_tail() {
        // A generated namesake can make the original prefix shorter than
        // the observed hand. Never extend it using the remaining faces.
        let stock = [INITIAL | 1, 2, 2, 3, INITIAL | 3, 4, 5];
        let f = super::Topup::original_filter(&stock, &[3, 1, 2, 3]).unwrap();
        assert_eq!((f.prefix, f.deck_len, f.required), (4, 7, 1 << 3));
        assert!(super::Topup::original_filter(&stock, &[3, 1, 2]).is_none());
        assert!(super::Topup::original_filter(&stock, &[1]).is_none());
        assert!(super::Topup::original_filter(&[0, 0, 1, 1], &[0, 1]).is_none());
    }

    #[test]
    fn expanded_lottery_and_initial_deal_match_core() {
        for take in [1, 5] { check_lottery(take); }
    }

    fn check_lottery(take: usize) {
        let mut t = data!({});
        for &key in engine_core::master_pack::REQUIRED_TABLES { t[key] = data!([]); }
        t["ProduceCardSearch"] = data!([
            {"id":"deck","cardPositionType":"ProduceCardPositionType_Deck"},
            {"id":"all","cardPositionType":"ProduceCardPositionType_DeckAll"},
            {"id":"random_deck","cardPositionType":"ProduceCardPositionType_Deck","orderType":"ProduceCardOrderType_Random"},
            {"id":"lottery","cardPositionType":"ProduceCardPositionType_RandomPool",
             "orderType":"ProduceCardOrderType_Random","produceCardRandomPoolId":"fill"}
        ]);
        t["ProduceCardPool"] = data!([{"id":"fill","produceCardRatios":[
            {"id":"shared","ratio":4},{"id":"new","ratio":6},{"id":"initial","ratio":3},{"id":"other_plan","ratio":11}
        ]}]);
        // At the ticket bound, a repeated ID in non-contiguous ticket runs
        // still has exactly one physical winner in a one-card shortage.
        if take == 1 {
            t["ProduceCardPool"][0]["produceCardRatios"] = data!([
                {"id":"new","ratio":128},{"id":"initial","ratio":1},{"id":"shared","ratio":64},{"id":"new","ratio":63}
            ]);
        }
        t["ProduceCard"] = data!([
            {"id":"shared","planType":"ProducePlanType_Plan1"},
            {"id":"unique","planType":"ProducePlanType_Plan1"},
            {"id":"new","planType":"ProducePlanType_Common"},
            {"id":"initial","planType":"ProducePlanType_Plan1","isInitial":true},
            {"id":"other_plan","planType":"ProducePlanType_Plan2"}
        ]);
        t["ProduceCardGrowEffect"] = data!([
            {"id":"amount","effectType":"ProduceCardGrowEffectType_LessonAdd","value":6},
            {"id":"first","effectType":"ProduceCardGrowEffectType_InitialAdd"}
        ]);
        t["ProduceExamTrigger"] = data!([{"id":"start","phaseTypes":["ProduceExamPhaseType_ExamStartExam"]},
            {"id":"turn","phaseTypes":["ProduceExamPhaseType_ExamStartTurn"],
             "lessonType":"ProduceStepLessonType_LessonVocal"}]);
        t["ProduceExamEffect"] = data!([{"id":"create","effectType":"ExamCardCreateSearch",
            "pickCountType":"ProducePickCountType_Shortage","pickRangeType":"ProducePickRangeType_Random",
            "pickCountMin":3 + take,"pickCountMax":3 + take,"pickCountReferenceProduceCardSearchId":"deck",
            "produceCardSearchId":"lottery","movePositionType":"ProduceCardMovePositionType_DeckRandom"},
            {"id":"grow","effectType":"ExamAddGrowEffect","pickRangeType":"ProducePickRangeType_All",
             "produceCardSearchId":"all","produceCardGrowEffectIds":["amount"]},
            {"id":"change_initial","effectType":"ExamAddGrowEffect","pickRangeType":"ProducePickRangeType_All",
             "produceCardSearchId":"all","produceCardGrowEffectIds":["first"]},
            {"id":"burn","effectType":"ExamAddGrowEffect","pickRangeType":"ProducePickRangeType_All",
             "produceCardSearchId":"random_deck","produceCardGrowEffectIds":["amount"]},
            {"id":"extra_play","effectType":"ExamPlayableValueAdd","effectCount":1},
            {"id":"concentration","effectType":"ExamLessonBuff","effectValue1":6},
            {"id":"review","effectType":"ExamReview","effectValue1":3},
            {"id":"drive","effectType":"ExamCardPlayAggressive","effectValue1":3},
            {"id":"good","effectType":"ExamParameterBuff","effectTurn":6},
            {"id":"cost","effectType":"ExamStaminaReduceFix","effectValue1":2},
            {"id":"excellent","effectType":"ExamParameterBuffMultiplePerTurn","effectTurn":4},
            {"id":"shield","effectType":"ExamBlock","effectValue1":10},
            {"id":"move","effectType":"ExamCardMove"}]);
        let mut top = t["ProduceExamEffect"][0].clone();
        top["id"] = "create_top".into();
        top["movePositionType"] = "ProduceCardMovePositionType_DeckTop".into();
        t["ProduceExamEffect"].as_array_mut().unwrap().push(top);
        t["ProduceExamStatusEnchant"] = data!([
            {"id":"setup","produceExamTriggerId":"start","produceExamEffectIds":["grow","grow","concentration","good","review","drive"]},
            {"id":"refill","produceExamTriggerId":"start","produceExamEffectIds":["create"]},
            {"id":"refill_top","produceExamTriggerId":"start","produceExamEffectIds":["create_top"]},
            {"id":"dealt","produceExamTriggerId":"turn","produceExamEffectIds":["concentration","cost","excellent","shield","extra_play"]},
            {"id":"initial_mutation","produceExamTriggerId":"start","produceExamEffectIds":["change_initial"]},
            {"id":"rng_mutation","produceExamTriggerId":"start","produceExamEffectIds":["burn"]},
            {"id":"mutation","produceExamTriggerId":"start","produceExamEffectIds":["move"]}
        ]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap();
        let mut template = Engine::new(Arc::new(master), data!({"planType":"Plan1","startTurn":1,
            "drawPerTurn":3,"deck":[{"id":"unique"},{"id":"initial"},{"id":"shared"}],
            "turnTargets":["vocal"],"skipInitialTurnStart":true})).unwrap();
        template.register_enchant("setup", &Cell::Null).unwrap().unwrap();
        let before_refill = template.clone();
        template.register_enchant("refill", &Cell::Null).unwrap().unwrap();
        template.register_enchant("dealt", &Cell::Null).unwrap().unwrap();
        let observations: Vec<_> = (1u32..=192).map(|i| {
            let rng = i.wrapping_mul(0x9e37_79b9);
            let engine = instantiate_seed_engine(&template, rng, 0).unwrap();
            assert_eq!(engine.status_value("playableValueAdd"), 1);
            let hand: Vec<_> = engine.pools.hand.iter().map(|&c| json!({"id":engine.card(c).id()})).collect();
            // The public deck is a multiset, not draw order.
            let mut deck: Vec<_> = engine.pools.deck.iter().map(|&c| engine.card(c).id()).collect();
            deck.sort_unstable();
            let deck: Vec<_> = deck.iter().map(|id| json!({"id":id})).collect();
            let queue: Vec<_> = engine.pools.deck.iter().map(|&c| engine.card(c).id().to_owned()).collect();
            (rng, json!({"hand":hand,"deck":deck}), queue)
        }).collect();
        for (anchor, obs, _) in observations.iter().step_by(7) {
            let topup = Topup::compile(&template, obs).unwrap();
            assert!(topup.matches(*anchor));
            for (rng, other, expected) in &observations {
                let hit = topup.matches(*rng);
                assert_eq!(hit, obs == other);
                if hit {
                    let (queue, len) = topup.remaining_queue(*rng);
                    assert_eq!(expected.iter().map(|id| topup.code(id).unwrap()).collect::<Vec<_>>(), queue[..len]);
                }
            }
        }
        for unsupported in ["mutation", "initial_mutation", "rng_mutation"] {
            let mut changed = before_refill.clone();
            changed.register_enchant(unsupported, &Cell::Null).unwrap().unwrap();
            changed.register_enchant("refill", &Cell::Null).unwrap().unwrap();
            assert!(Topup::compile(&changed, &observations[0].1).is_none(), "{unsupported}");
        }
        let mut changed = before_refill;
        changed.register_enchant("refill_top", &Cell::Null).unwrap().unwrap();
        assert!(Topup::compile(&changed, &observations[0].1).is_none());
    }
}
