//! uiobs spells charge-limited cost and repeat modifiers separately from scalar
//! statuses. A remaining use belongs to its card-search predicate, not to any card.
use engine_core::{data, n, s, Cell, Engine, Master, Status};
use serde_json::Value;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq)]
enum Kind { Cost, Repeat }
impl Kind {
    fn status(self) -> &'static str { match self { Self::Cost => "cardCostFix", Self::Repeat => "effectPlayCountBuff" } }
}
struct Rule { kind: Kind, search: Arc<str>, value: i32, count: i32, duration: i32 }
pub(crate) struct ChargeCatalog(Vec<Rule>);

fn hosted_clock(obs: &Value) -> Option<bool> {
    match obs.get("v") {
        None => Some(false),
        Some(v) if v == "uiobs.v2" => Some(true),
        _ => None,
    }
}

struct Clock { grant: i32, first_ticks: bool, initial: i32, wire: i32 }

fn repeat_clock(st: &Status, turn: i32, hosted: bool) -> Option<Clock> {
    if !(1..900).contains(&st.turns()) { return None; }
    let (grant, first_ticks) = st.grant_clock()?;
    if !(0..=turn).contains(&grant) { return None; }
    let age = turn - grant;
    let skipped = i32::from(!first_ticks);
    let initial = st.turns().checked_add((age - skipped).max(0))?;
    let wire = if hosted { super::scalar_clock::boundaries(st, turn) } else { st.turns() };
    Some(Clock { grant, first_ticks, initial, wire })
}

/// Replay diagnostic: project only finite, scoped repeat charges. A scalar
/// fallback has no target/uses and cannot predict a row on the next screen.
pub(super) fn finite_forecast(board: &Engine, obs: &Value) -> Option<Value> {
    let hosted = hosted_clock(obs)?;
    if obs["exam"]["turn"].as_i64()? != i64::from(board.turn) { return None; }
    let mut rows = Vec::new();
    for st in board.statuses.iter().filter(|st| st.is_kind(Kind::Repeat.status())
        && st.turns() < 900 && !st.search_id().is_empty() && st.uses() > st.used()) {
        let left = st.uses().checked_sub(st.used())?;
        rows.push(serde_json::json!([st.search_id(), st.value(), left, repeat_clock(st, board.turn, hosted)?.wire]));
    }
    Some(Value::Array(rows))
}

impl ChargeCatalog {
    pub(crate) fn new(master: &Master) -> Self {
        let mut rules = Vec::new();
        for e in master.table("ProduceExamEffect") {
            let field = |lo: &str, hi: &str| if e[lo].is_null() { &e[hi] } else { &e[lo] };
            let ty = s(field("effectType", "EffectType"));
            let kind = match ty.strip_prefix("ProduceExamEffectType_").unwrap_or(ty) {
                "ExamSearchPlayCardStaminaConsumptionChange" => Kind::Cost,
                "ExamCardSearchEffectPlayCountBuff" => Kind::Repeat,
                _ => continue,
            };
            let Cell::String(search) = field("produceCardSearchId", "ProduceCardSearchId") else { continue };
            if master.search(search).is_null() { continue; }
            let raw_count = n(field("effectCount", "EffectCount"));
            let duration = n(field("effectTurn", "EffectTurn"));
            rules.push(Rule { kind, search: Arc::clone(search), value: n(field("effectValue1", "EffectValue1")),
                count: if raw_count == 0 { 1 } else { raw_count },
                duration: if kind == Kind::Repeat && duration == 0 { 1 } else { duration } });
        }
        Self(rules)
    }

    fn decode(&self, row: &Value, kind: Kind, turn: i32, donor: Option<(&Status, bool)>) -> Option<Status> {
        let a = row.as_array()?;
        let wire = match (kind, a.as_slice()) {
            (Kind::Cost, [_, _, _]) => -1,
            (Kind::Repeat, [_, _, _, duration]) => i32::try_from(duration.as_i64()?).ok()?,
            _ => return None,
        };
        let search = a[0].as_str()?;
        let value = i32::try_from(a[1].as_i64()?).ok()?;
        let left = i32::try_from(a[2].as_i64()?).ok()?;
        if left <= 0 || search.is_empty() { return None; }
        let mut rules = self.0.iter().filter(|r| r.kind == kind && r.value == value && r.search.as_ref() == search);
        if let Some((st, _)) = donor {
            if st.search_id() != search || st.value() != value || st.used() < 0
                || st.uses().checked_sub(st.used()) != Some(left) { return None; }
        }
        let key = kind.status();
        let (rule, turns, grant, first_ticks, uses, used) = if wire == -1 {
            // A three-field cost cannot distinguish two rules with different clocks.
            if kind == Kind::Cost && rules.clone().any(|r| r.duration >= 0) { return None; }
            if donor.is_some_and(|(st, _)| st.turns() < 900) { return None; }
            (rules.find(|r| r.duration < 0)?, 999, turn, false, left, 0)
        } else {
            let (st, hosted) = donor?;
            let clock = repeat_clock(st, turn, hosted)?;
            if wire != clock.wire { return None; }
            let rule = rules.find(|r| (1..900).contains(&r.duration) && r.duration == clock.initial && r.count == st.uses())?;
            (rule, st.turns(), clock.grant, clock.first_ticks, st.uses(), st.used())
        };
        // Rebuild only the scoped modifier; no opaque shadow status attributes.
        Some(Status::from_cell(&data!({"id":key,"kind":key,"value":value,"turns":turns,
            "grantedTurn":grant,"turnStartGrant":first_ticks,"uses":uses,"used":used,"searchId":Cell::String(rule.search.clone())})))
    }

    fn restore(&self, b: &mut Engine, rows: &[Value], kind: Kind, witness: Option<(&Engine, bool)>) -> usize {
        // Do not destroy the scalar fallback or touch half of a malformed list.
        let mut rows_iter = rows.iter();
        let mut donors = witness.into_iter().flat_map(|(board, hosted)| board.statuses.iter()
            .filter(move |st| st.is_kind(kind.status())).map(move |st| (st, hosted)));
        let mut status = |row: &Value| {
            let donor = if witness.is_some() { Some(donors.next()?) } else { None };
            self.decode(row, kind, b.turn, donor)
        };
        let first = match rows_iter.next() {
            Some(row) => match status(row) { Some(st) => Some(st), None => return 0 },
            None => None,
        };
        let mut rest = Vec::with_capacity(rows_iter.len());
        for row in rows_iter { if let Some(st) = status(row) { rest.push(st); } else { return 0; } }
        if donors.next().is_some() { return 0; }
        let key = kind.status();
        if !rows.is_empty() || b.has(key) { b.statuses.retain(|st| !st.is_kind(key)); }
        if let Some(st) = first { b.statuses.push(st); }
        for st in rest { b.statuses.push(st); }
        rows.len()
    }

    pub(super) fn apply(&self, b: &mut Engine, obs: &Value, previous: Option<&Engine>) -> usize {
        let costs = obs["costs"].as_array().map_or(0, |rows| self.restore(b, rows, Kind::Cost, None));
        let Some(rows) = obs["pcount"].as_array() else { return costs };
        let witness = if rows.iter().any(|row| row.get(3).and_then(Value::as_i64) != Some(-1)) {
            let (Some(donor), Some(hosted)) = (previous, hosted_clock(obs)) else { return costs };
            // Past submitted command only. Align the public turn and action
            // counters, not a hypothetical draw order or subsequent choice.
            if donor.turn != b.turn || donor.turn <= 0 || obs["exam"]["turn"].as_i64() != Some(i64::from(b.turn))
                || obs["num"]["plays"].as_i64() != Some(i64::from(donor.play_count))
                || obs["num"]["stamina"].as_i64() != Some(i64::from(donor.stamina))
                || obs["num"]["block"].as_i64() != Some(i64::from(donor.block)) { return costs; }
            Some((donor, hosted))
        } else {
            None
        };
        costs + self.restore(b, rows, Kind::Repeat, witness)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::master_pack::REQUIRED_TABLES;
    use serde_json::json;

    fn board() -> (ChargeCatalog, Engine) {
        let mut t = data!({});
        for &name in REQUIRED_TABLES { t[name] = data!([]); }
        t["ProduceCard"] = data!([{"id":"active","category":"ProduceCardCategory_ActiveSkill","stamina":5,
            "playEffects":[{"produceExamEffectId":"points"}]},
            {"id":"mental","category":"ProduceCardCategory_MentalSkill","stamina":4}]);
        t["ProduceCardSearch"] = data!([{"id":"act","cardCategories":["ProduceCardCategory_ActiveSkill"]}]);
        t["ProduceDrink"] = data!([{"id":"once","produceDrinkEffectIds":["one"]},{"id":"forever","produceDrinkEffectIds":["r"]}]);
        t["ProduceExamEffect"] = data!([{"id":"c","effectType":"ExamSearchPlayCardStaminaConsumptionChange","produceCardSearchId":"act","effectValue1":0,"effectCount":2,"effectTurn":-1},
            {"id":"points","effectType":"ExamLesson","effectValue1":10,"effectCount":1},
            {"id":"r","effectType":"ExamCardSearchEffectPlayCountBuff","produceCardSearchId":"act","effectValue1":1,"effectCount":1,"effectTurn":-1},
            {"id":"one","effectType":"ExamCardSearchEffectPlayCountBuff","produceCardSearchId":"act","effectValue1":1,"effectCount":1,"effectTurn":1},
            {"id":"two","effectType":"ExamCardSearchEffectPlayCountBuff","produceCardSearchId":"act","effectValue1":2,"effectCount":2,"effectTurn":2}]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap());
        let catalog = ChargeCatalog::new(&master);
        let mut b = Engine::new(master, data!({"startTurn":1,"limitTurn":4,"skipInitialTurnStart":true,
            "stamina":20,"maxStamina":20,"initialHand":[{"id":"active"},{"id":"mental"}]})).unwrap();
        b.auto_end_turn = false;
        (catalog, b)
    }

    fn screen(e: &Engine, rows: Value) -> Value {
        json!({"v":"uiobs.v2","exam":{"turn":e.turn},"num":{"stamina":e.stamina,"plays":e.play_count,"block":e.block},"pcount":rows})
    }

    #[test]
    fn a_visible_coupon_and_repeat_apply_only_to_a_matching_card_and_run_out() {
        let (catalog, mut b) = board();
        let (a, m) = (b.pools.hand[0], b.pools.hand[1]);
        assert_eq!(catalog.apply(&mut b,&json!({"costs":[["act",0,1]],"pcount":[["act",1,1,-1]]}),None),2);
        assert_eq!(b.card_stats(a).unwrap().stamina,0);
        assert_eq!(b.card_stats(m).unwrap().stamina,4);
        assert_eq!(b.take_effect_play_count_buff(m).unwrap(),1);
        assert_eq!(b.take_effect_play_count_buff(a).unwrap(),2);
        assert_eq!(b.take_effect_play_count_buff(a).unwrap(),1);
        catalog.apply(&mut b,&json!({"costs":[["act",0,1],["unknown",0,1]]}),None);
        assert_eq!(b.card_stats(a).unwrap().stamina,0);
        b.step(0).unwrap();
        assert_eq!(b.card_stats(a).unwrap().stamina,5);
        catalog.apply(&mut b,&json!({"costs":[]}),None);
        assert!(!b.has("cardCostFix"));
    }

    #[test]
    fn own_duplicate_grants_repeat_only_the_eligible_play_and_consume_in_order() {
        let (catalog, clean) = board();
        let mut donor = clean.clone();
        donor.use_drink("once").unwrap();
        let row = json!(["act",1,1,2]);
        let mut first = clean.clone();
        assert_eq!(catalog.apply(&mut first, &screen(&donor,json!([row])), Some(&donor)), 1);
        first.use_drink("once").unwrap();
        let mut second = clean.clone();
        assert_eq!(catalog.apply(&mut second, &screen(&first,json!([row,row])), Some(&first)), 2);
        let mental = second.pools.hand[1];
        assert_eq!(second.take_effect_play_count_buff(mental).unwrap(), 1);
        let mut plain = clean.clone();
        plain.step(0).unwrap();
        second.step(0).unwrap();
        assert!(plain.score_of() > 0);
        assert_eq!(second.score_of(), 2 * plain.score_of());
        let after = screen(&second,json!([row]));
        assert_eq!(finite_forecast(&second,&after).unwrap(), after["pcount"]);
        assert_eq!(catalog.apply(&mut plain, &after, Some(&second)), 1);
        let active = clean.pools.hand[0];
        assert_eq!(plain.take_effect_play_count_buff(active).unwrap(), 2);
        assert_eq!(plain.take_effect_play_count_buff(active).unwrap(), 1);
    }

    #[test]
    fn hosted_counts_effective_boundaries_local_counts_native_and_neither_restarts_the_clock() {
        let (catalog, clean) = board();
        let mut donor = clean.clone();
        donor.use_drink("once").unwrap();
        let mut local = screen(&donor,json!([["act",1,1,1]]));
        let mut b = clean.clone();
        // The same row is impossible on a fresh hosted mid-turn grant.
        assert_eq!(catalog.apply(&mut b,&local,Some(&donor)), 0);
        local.as_object_mut().unwrap().remove("v");
        assert_eq!(catalog.apply(&mut b,&local,Some(&donor)), 1);
        b.end_turn(&Cell::Null).unwrap();
        assert_eq!(b.turn, clean.turn + 1);
        let aged = screen(&b,json!([["act",1,1,1]]));
        assert_eq!(finite_forecast(&b,&aged).unwrap(), aged["pcount"]);
        let mut refreshed = b.clone();
        refreshed.statuses.retain(|st| !st.is_kind(Kind::Repeat.status()));
        assert_eq!(catalog.apply(&mut refreshed,&aged,Some(&b)), 1);
        refreshed.end_turn(&Cell::Null).unwrap();
        assert!(!refreshed.has(Kind::Repeat.status()));

        let mut early = clean.clone();
        early.apply_status_enchant("",1,1,Kind::Repeat.status(),&data!({"uses":1,"searchId":"act","turnStartGrant":true})).unwrap();
        let mut early_public = clean;
        assert_eq!(catalog.apply(&mut early_public,&screen(&early,json!([["act",1,1,1]])),Some(&early)), 1);
        early_public.end_turn(&Cell::Null).unwrap();
        assert!(!early_public.has(Kind::Repeat.status()));
    }

    #[test]
    fn mixed_list_requires_an_exact_ordered_witness_and_known_master_rule() {
        let (catalog, clean) = board();
        let mut donor = clean.clone();
        donor.use_drink("once").unwrap();
        donor.use_drink("forever").unwrap();
        let (finite, permanent) = (json!(["act",1,1,2]), json!(["act",1,1,-1]));
        let obs = screen(&donor,json!([finite,permanent]));
        let mut b = clean.clone();
        assert_eq!(catalog.apply(&mut b,&obs,None), 0);
        for rows in [json!([permanent,finite]), json!([finite]), json!([finite,finite,permanent]),
            json!([finite,["unknown",1,1,-1]]), json!([["act",2,1,2],permanent]), json!([["act",1,2,2],permanent])] {
            assert_eq!(catalog.apply(&mut b,&screen(&donor,rows),Some(&donor)), 0);
            assert!(!b.has(Kind::Repeat.status()));
        }
        for (key, field) in [("exam","turn"),("num","plays"),("num","stamina"),("num","block")] {
            let mut stale = obs.clone();
            stale[key][field] = json!(-1);
            assert_eq!(catalog.apply(&mut b,&stale,Some(&donor)), 0);
        }
        assert_eq!(catalog.apply(&mut b,&obs,Some(&donor)), 2);
        let active = b.pools.hand[0];
        assert_eq!(b.take_effect_play_count_buff(active).unwrap(), 2);
        assert_eq!(finite_forecast(&b,&obs).unwrap(), json!([]));
        assert_eq!(b.take_effect_play_count_buff(active).unwrap(), 2);

        // Plausible public row and shadow agree; neither can invent a Master grant.
        let mut unsupported = clean.clone();
        unsupported.apply_status_enchant("",1,3,Kind::Repeat.status(),&data!({"uses":2,"searchId":"act"})).unwrap();
        assert_eq!(catalog.apply(&mut b,&screen(&unsupported,json!([["act",1,2,4]])),Some(&unsupported)), 0);
        assert!(!b.has(Kind::Repeat.status()));
    }

    #[test]
    fn partially_used_finite_row_keeps_its_original_quota_and_clock() {
        let (catalog, mut b) = board();
        let mut donor = b.clone();
        donor.apply_status_enchant("",2,2,Kind::Repeat.status(),&data!({"uses":2,"searchId":"act"})).unwrap();
        let active = donor.pools.hand[0];
        assert_eq!(donor.take_effect_play_count_buff(active).unwrap(), 3);
        let obs = screen(&donor,json!([["act",2,1,3]]));
        assert_eq!(catalog.apply(&mut b,&obs,Some(&donor)), 1);
        let mut next = b.clone();
        next.statuses.retain(|st| !st.is_kind(Kind::Repeat.status()));
        assert_eq!(catalog.apply(&mut next,&obs,Some(&b)), 1);
        assert_eq!(next.take_effect_play_count_buff(active).unwrap(), 3);
        assert_eq!(next.take_effect_play_count_buff(active).unwrap(), 1);
    }
}
