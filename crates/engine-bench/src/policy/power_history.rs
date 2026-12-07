//! For a balance B and signed cumulative gains S, S − B only changes on a
//! debit. Never carry a simulated S (even if its end balance matched).
use engine_core::{Cell, Engine, Master};
use serde_json::Value;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Screen {
    i: Option<u64>, turn: i32, plays: i32, balance: i32, drinks: usize, select: bool,
    full: Option<bool>,
}

fn integer(v: &Value) -> Option<i32> {
    i32::try_from(v.as_i64()?).ok().filter(|&n| n >= 0)
}

impl Screen {
    fn read(obs: &Value) -> Option<Self> {
        if obs.get("v").is_some_and(|v| v != "uiobs.v2") { return None; }
        let i = match obs.get("i") { Some(i) => Some(i.as_u64()?), None if obs.get("v").is_none() => None, None => return None };
        let turn = integer(&obs["exam"]["turn"]).filter(|&t| t > 0)?;
        let plays = integer(&obs["num"]["plays"])?;
        let hand = obs["hand"].as_array()?;
        let drinks = obs["drinks"].as_array()?;
        let legal = obs["legal"].as_array()?;
        let select = legal.first()?.get(0)?.as_str()? == "select";
        for action in legal {
            match action.as_array()?.as_slice() {
                [op] if !select && op == "end" => (),
                [op, slot] if !select && op == "play" && slot.as_u64()? < hand.len() as u64 => (),
                [op, slot] if !select && op == "drink" && slot.as_u64()? < drinks.len() as u64 => (),
                [op, picks] if select && op == "select" && picks.as_array()?.iter().all(Value::is_u64) => (),
                _ => return None,
            }
        }
        if obs.get("select").is_some_and(|v| !v.is_null() && (!select || !v.is_object())) { return None; }
        let mut balance = None;
        for row in obs["status"].as_array()? {
            let [kind, value, turns] = row.as_array()?.as_slice() else { return None };
            let name = kind.as_str().filter(|v| !v.is_empty())?;
            value.as_f64()?;
            let turns = turns.as_i64()?;
            if name == "full_power_point" {
                if turns != -1 || balance.is_some() { return None; }
                balance = Some(integer(value)?);
            }
        }
        // Omitted or unknown stance must not disable the older physical-card
        // receipt, but cannot certify a natural entry. LocalJudge emits null
        // for neutral; hosted uiobs.v2 explicitly spells it [null, 0].
        let full = match obs.get("stance") {
            Some(Value::Null) if obs.get("v").is_none() => Some(false),
            Some(Value::Array(a)) => match a.as_slice() {
                [Value::Null, step] if step.as_i64() == Some(0) => Some(false),
                [name, step] => match (name.as_str(), step.as_i64()) {
                    (Some("FullPower"), Some(1)) => Some(true),
                    (Some("Concentration" | "Preservation"), Some(1 | 2)) |
                    (Some("OverPreservation" | "Leisurely"), Some(1)) => Some(false),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        };
        Some(Self { i, turn, plays, balance: balance.unwrap_or(0), drinks: drinks.len(), select, full })
    }

    fn follows(self, prev: Self) -> bool {
        (self.turn == prev.turn || prev.turn.checked_add(1) == Some(self.turn))
            && match (prev.i, self.i) { (Some(a), Some(b)) => a.checked_add(1) == Some(b), (None, None) => true, _ => false }
    }
}

fn field<'a>(row: &'a Cell, lo: &str, hi: &str) -> &'a Cell {
    row.get(lo).filter(|v| !v.is_null()).unwrap_or(&row[hi])
}
fn grow_safe(master: &Master, id: &str) -> bool {
    let g = master.grow(id);
    let Some(ty) = g["growType"].as_str() else { return false };
    match ty.strip_prefix("ProduceCardGrowEffectType_").unwrap_or(ty) {
        "FullPowerPointReduce" => g["value"].as_i64().is_some_and(|v| v <= 0),
        "FullPowerPointAdd" => g["value"].as_i64().is_some_and(|v| v >= 0),
        _ => true,
    }
}

// Check the *sign*, not whether anything actually fires. A forced play, timer
// or conditional program may execute any number of these gains, in any order.
// Grow *definitions* include signed reductions; it matters whether the pack
// can issue one (or one already exists on a visible physical card).
fn gains_nonnegative(master: &Master) -> bool {
    for table in ["ProduceExamEffect", "ProduceItemEffect", "ProduceExamStatusEnchant", "ProduceCardStatusEnchant", "ProduceCardCustomize"] {
        for row in master.table(table) {
            if matches!(table, "ProduceExamEffect" | "ProduceItemEffect") {
                let Some(ty) = field(row,"effectType","EffectType").as_str() else { return false };
                match ty.rsplit('_').next().unwrap_or(ty) {
                    "ExamFullPowerPoint" => if !field(row,"effectValue1","EffectValue1").as_i64().is_some_and(|n| n >= 0) { return false; },
                    // A zero status operand can fall back to the enchant's
                    // amount; don't assume that fallback is nonnegative.
                    "ExamFullPowerPointAdditive" | "ExamFullPowerPointAdditiveFix" => if !field(row,"effectValue1","EffectValue1").as_i64().is_some_and(|n| n > 0) { return false; },
                    _ => (),
                }
            }
            let ids = field(row, "produceCardGrowEffectIds", "ProduceCardGrowEffectIds");
            if !ids.is_null() && !ids.as_array().is_some_and(|v| v.iter().all(|g| g.as_str().is_some_and(|id| grow_safe(master,id)))) { return false; }
        }
    }
    true
}

// LocalJudge's self-enchant grows can omit an ID entirely. A local quote
// is therefore unsafe if one of those grants could hide a price reduction.
fn no_hidden_discount(master: &Master) -> bool {
    ["ProduceExamStatusEnchant", "ProduceCardStatusEnchant"].iter().all(|table| {
        master.table(table).iter().all(|row| {
            let ids = field(row, "produceCardGrowEffectIds", "ProduceCardGrowEffectIds");
            ids.is_null() || ids.as_array().is_some_and(|gs| gs.iter().all(|g| {
                let Some(id) = g.as_str() else { return false };
                let grow = master.grow(id);
                let Some(ty) = grow["growType"].as_str() else { return false };
                match ty.strip_prefix("ProduceCardGrowEffectType_").unwrap_or(ty) {
                    "CostFullPowerPointAdd" => grow["value"].as_i64().is_some_and(|v| v >= 0),
                    "CostFullPowerPointReduce" => grow["value"].as_i64().is_some_and(|v| v <= 0),
                    _ => true,
                }
            }))
        })
    })
}

fn public_gains_nonnegative(master: &Master, obs: &Value) -> bool {
    // The initial modifier terms must remain nonnegative even if individual
    // stacks expire separately. Inspect every source pool as a multiset.
    if obs["status"].as_array().unwrap().iter().any(|r| matches!(r[0].as_str(), Some("full_power_point_add" | "full_power_point_gain_permil")) && r[1].as_f64().is_none_or(|v| v < 0.0)) { return false; }
    if !obs["ench"].as_array().is_some_and(|rows| rows.iter().all(|r| {
        r[0].as_str().is_some_and(|id| !master.enchant(id).is_null())
    })) { return false; }
    if obs.get("timers").is_some_and(|rows| !rows.as_array().is_some_and(|rows| rows.iter().all(|r| {
        r[1].as_str().is_some_and(|id| !master.effect(id).is_null())
    }))) { return false; }
    ["hand", "hold", "grave", "lost", "deck"].iter().all(|k| obs[*k].as_array().is_some_and(|pool| pool.iter().all(|card| {
        let Some(id) = card["id"].as_str() else { return false };
        let up = match card.get("u") { None => 0, Some(u) => match integer(u) { Some(up) => up, None => return false } };
        master.card_can_upgrade(id,up).is_some()
            && card.get("g").is_none_or(|g| g.as_array().is_some_and(|gs| gs.iter().all(|gid| gid.as_str().is_some_and(|id| grow_safe(master,id)))))
            && card.get("c").is_none_or(|c| c.as_array().is_some_and(|paths| paths.iter().all(|p| {
                p.as_array().is_some_and(|a| a.len() == 2)
                    && p[0].as_str().is_some_and(|id| !master.row("ProduceCardCustomize",id).is_null())
                    && integer(&p[1]).is_some_and(|n| n > 0)
            })))
    })))
}

// Quote only a known, exact physical form on this ordinary hand. In particular
// master.card() alone falls back to another upgrade, hydration drops unknown
// grows, and some customization paths are ambiguous after a temporary upgrade.
fn play_fee(b: &mut Engine, obs: &Value, slot: usize, s: Screen) -> i32 {
    let raw = &obs["hand"][slot];
    let Some(id) = raw["id"].as_str() else { return 0 };
    let up = match raw.get("u") { None => 0, Some(v) => match integer(v) { Some(up) => up, None => return 0 } };
    let Some(&c) = b.pools.hand.get(slot) else { return 0 };
    if b.card(c).id() != id || b.card(c).upgrade_count() != up || b.card(c).customize_count() != 0
        || raw.get("c").is_some_and(|v| !v.as_array().is_some_and(Vec::is_empty))
        || b.master.card_can_upgrade(id,up).is_none() { return 0; }
    let row = b.master.card(id,up);
    if row["costType"].as_str() != Some("ExamCostType_ExamFullPowerPoint") { return 0; }
    if let Some(gs) = raw.get("g") {
        let Some(gs) = gs.as_array() else { return 0 };
        for g in gs {
            let Some(gid) = g.as_str() else { return 0 };
            let Some(ty) = b.master.grow(gid)["growType"].as_str() else { return 0 };
            // Local UI serializes both dynamic IDs and materialized grows;
            // multiplicities of cost changes need not identify distinct grants.
            if obs.get("v").is_none() && ty.contains("CostFullPowerPoint") { return 0; }
        }
    }
    // This non-stamina base cost never invokes a random cost-fix card search.
    // A block decrease doesn't run hooks, but a stamina decrease can dispatch
    // effects BEFORE the FPP debit. Don't quote that payment as unconditional.
    if integer(&obs["num"]["block"]) != Some(b.block) || integer(&obs["num"]["stamina"]) != Some(b.stamina) { return 0; }
    let Ok(cost) = b.card_stats(c) else { return 0 };
    let surcharge = i32::from(b.stance.ty == 1 && b.stance.step >= 2);
    if b.stamina > 0 && cost.stamina - cost.blockable.min(b.block) > surcharge { return 0; }
    cost.full_power.clamp(0, s.balance) // bound an observed debit, not permission for a future play
}

// Public benchmark scene hooks are compiled from named pack references.
// A wire timer, however, can name even an otherwise unreferenced effect.
fn no_free_timer(master: &Master, obs: &Value) -> bool {
    let Some(rows) = obs.get("timers") else { return obs.get("v").is_none() && obs["i"].is_u64() };
    rows.as_array().is_some_and(|rows| rows.iter().all(|row| {
        let Some([turns, id, flag]) = row.as_array().map(Vec::as_slice) else { return false };
        let Some(id) = id.as_str().filter(|id| !id.is_empty()) else { return false };
        let r = master.effect(id);
        let ty = r["effectType"].as_str().filter(|s| !s.is_empty()).or_else(|| r["EffectType"].as_str());
        turns.as_u64().is_some_and(|v| v > 0) && flag.as_u64() == Some(0)
            && ty.is_some_and(|ty| !ty.is_empty() && ty.strip_prefix("ProduceExamEffectType_").unwrap_or(ty) != "ExamFullPower")
    }))
}

#[derive(Clone, Copy)]
enum Parent { End, Drink, Play }
#[derive(Clone)]
struct Pending {
    source: Screen, parent: Parent, fee: i32, nonnegative: bool,
    can_enter: bool,
    // Hosted played[] lists the submitted plays this turn (not all forced
    // children). Its length before the command is not necessarily num.plays.
    receipt: Option<(usize, Arc<str>, i32)>,
}
impl Pending {
    fn completed(&self, now: Screen, obs: &Value) -> bool {
        let before = self.source;
        let next_turn = before.turn.checked_add(1) == Some(now.turn);
        match self.parent {
            Parent::End => next_turn,
            Parent::Drink => (before.turn == now.turn || next_turn) && now.drinks.checked_add(1) == Some(before.drinks),
            Parent::Play => next_turn || (before.turn == now.turn && now.plays > before.plays
                && self.receipt.as_ref().is_none_or(|(at,id,up)| {
                    let played = &obs["played"][*at];
                    played["id"].as_str() == Some(&**id)
                        && played.get("u").map_or(Some(0), integer) == Some(*up)
                })),
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct PowerHistory {
    debits: i32,
    last: Option<Screen>, pending: Option<Pending>,
    // Avoid auditing the pack again on each turn; do not carry one pack's
    // certificate across a change of rule source.
    master: Option<Arc<Master>>,
    entry_price: i32,
    nonnegative_pack: Option<bool>, safe_local_price: Option<bool>,
}

impl PowerHistory {
    fn forget(&mut self) { self.debits = 0; self.pending = None; }

    pub(super) fn observe(&mut self, obs: &Value) {
        let Some(now) = Screen::read(obs) else { self.last = None; self.forget(); return };
        let prev = self.last.replace(now);
        if prev == Some(now) { return; }
        let Some(p) = self.pending.as_ref() else { self.forget(); return };
        if !prev.is_some_and(|s| now.follows(s)) || !(now.turn == p.source.turn || p.source.turn.checked_add(1) == Some(now.turn)) { self.forget(); return; }
        if now.select { return; } // an interruption is neither a payment nor its receipt
        if !p.completed(now,obs) { self.forget(); return; }
        let loss = p.source.balance - now.balance;
        let mut fees = p.fee;
        if p.can_enter && now.full == Some(true) && now.turn != p.source.turn
            && self.master.as_deref().is_some_and(|m| m.excludes_free_full_power_entry() && no_free_timer(m, obs)) {
            // This is a separate debit *after* the parent's physical cost.
            // Even simultaneous gains cannot cancel either debit in S − B.
            fees = fees.saturating_add(self.entry_price);
        }
        let loss = if loss > fees && p.nonnegative && self.master.as_deref().is_some_and(|m| public_gains_nonnegative(m,obs)) { loss } else { 0 };
        self.debits = self.debits.saturating_add(fees.max(loss));
        self.pending = None;
    }

    pub(super) fn record(&mut self, base: &mut Engine, obs: &Value, action: &Value) {
        self.observe(obs);
        let Some(s) = self.last else { return };
        if !obs["legal"].as_array().unwrap().contains(action) { self.forget(); return; }
        if s.select { return; }
        if base.turn != s.turn || base.full_power_point != s.balance || base.play_count != s.plays { self.forget(); return; }
        let entry_price = base.setting("fullPowerAutoEntry");
        if self.entry_price != entry_price || !self.master.as_ref().is_some_and(|m| Arc::ptr_eq(m,&base.master)) {
            self.forget();
            self.master = Some(Arc::clone(&base.master));
            self.entry_price = entry_price;
            self.nonnegative_pack = None;
            self.safe_local_price = None;
        }
        let (parent, fee) = match action[0].as_str() {
            Some("play") => {
                let quote = s.balance > 0 && (obs.get("v").is_some() ||
                    *self.safe_local_price.get_or_insert_with(|| no_hidden_discount(&base.master)));
                (Parent::Play, if quote { play_fee(base, obs, action[1].as_u64().unwrap() as usize, s) } else { 0 })
            }
            Some("drink") => (Parent::Drink, 0),
            Some("end") => (Parent::End, 0),
            _ => { self.forget(); return; }
        };
        let nonnegative = s.balance > fee && *self.nonnegative_pack.get_or_insert_with(|| gains_nonnegative(&base.master))
            && public_gains_nonnegative(&base.master, obs);
        let receipt = if fee > 0 && obs.get("v").is_some() {
            let Some(played) = obs["played"].as_array() else { self.forget(); return };
            let slot = action[1].as_u64().unwrap() as usize;
            let c = base.card(base.pools.hand[slot]);
            let up = c.upgrade_count();
            let Cell::String(id) = &base.master.card(c.id(),up)["id"] else { self.forget(); return };
            Some((played.len(), Arc::clone(id), up))
        } else { None };
        let can_enter = entry_price > 0 && s.full == Some(false) && base.stance.ty != 3
            && no_free_timer(&base.master, obs);
        self.pending = Some(Pending { source: s, parent, fee, nonnegative, receipt, can_enter });
    }

    pub(super) fn apply(&self, b: &mut Engine, obs: &Value) -> i32 {
        if self.debits == 0 { return 0; }
        let Some(s) = Screen::read(obs) else { return 0 };
        if self.last != Some(s) || s.select || b.turn != s.turn || b.full_power_point != s.balance
            || self.entry_price != b.setting("fullPowerAutoEntry")
            || !self.master.as_ref().is_some_and(|m| Arc::ptr_eq(m,&b.master)) { return 0; }
        let bound = s.balance.saturating_add(self.debits);
        let added = bound.saturating_sub(b.full_power_point_sum).max(0);
        b.full_power_point_sum = b.full_power_point_sum.max(bound);
        added
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{data, master_pack::REQUIRED_TABLES};
    use serde_json::json;
    use engine_core::search::hydrate_obs_engine;

    fn board(stamina_cost: i32, signed_gain: bool) -> Engine {
        board_with(stamina_cost, signed_gain, |_| {})
    }

    fn board_with(stamina_cost: i32, signed_gain: bool, tweak: impl FnOnce(&mut Cell)) -> Engine {
        let mut t = data!({});
        for &table in REQUIRED_TABLES { t[table] = data!([]); }
        t["ProduceCard"] = data!([{"id":"spell","upgradeCount":0,"costType":"ExamCostType_ExamFullPowerPoint","costValue":4,
            "stamina":stamina_cost,"playEffects":[{"produceExamEffectId":"gain"}]}]);
        t["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamFullPowerPoint","effectValue1":if signed_gain { -3 } else { 9 }}]);
        t["ProduceCardGrowEffect"] = data!([{"id":"price","effectType":"ProduceCardGrowEffectType_CostFullPowerPointAdd","value":1},
            {"id":"negative","effectType":"ProduceCardGrowEffectType_FullPowerPointReduce","value":6}]);
        tweak(&mut t);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{"fullPowerAutoEntry":10,"fullPowerConsumeOnLeave":10},"tables":t})).unwrap());
        let mut b = Engine::new(master, data!({"startTurn":2,"skipInitialTurnStart":true,"limitTurn":8,
            "stamina":20,"maxStamina":20,"initialHand":[{"id":"spell"}]})).unwrap();
        b.full_power_point = 14;
        b.play_count = 0;
        b.full_power_point_sum = 14;
        b
    }

    fn screen(i: u64, n: i32, balance: i32) -> Value {
        json!({"v":"uiobs.v2","i":i,"exam":{"turn":2},"num":{"plays":n,"block":0,"stamina":20},
            "status":[["full_power_point",balance,-1]],"drinks":[],"hand":[{"id":"spell","u":0}],
            "played":vec![json!({"id":"spell","u":0});n as usize],
            "grave":[],"lost":[],"hold":[],"deck":[],"ench":[],"timers":[],"legal":[["play",0],["end"]]})
    }

    fn entry_screens() -> (Value, Value) {
        let mut before = screen(4, 0, 14);
        before["stance"] = json!(["Concentration", 2]);
        let mut after = screen(5, 0, 12);
        after["exam"]["turn"] = 3.into();
        after["stance"] = json!(["FullPower", 1]);
        (before, after)
    }

    fn direct_def(t: &mut Cell) {
        t["ProduceExamEffect"].as_array_mut().unwrap().push(data!({"id":"enter","effectType":"ExamFullPower"}));
    }

    #[test]
    fn paid_entry_and_physical_play_are_distinct_even_if_new_gains_mask_both() {
        let mut b = board_with(0, false, direct_def); // unattached definition
        let (before, mut after) = entry_screens();
        let mut h = PowerHistory::default();
        h.record(&mut b, &before, &json!(["play",0]));
        let mut select = before.clone();
        select["i"] = 5.into();
        select["legal"] = json!([["select",[]]]);
        h.observe(&select);
        after["i"] = 6.into();
        h.observe(&after);
        h.observe(&after);
        b.turn = 3;
        b.full_power_point = 12;
        assert_eq!(h.apply(&mut b, &after), 12);
        assert_eq!(b.full_power_point_sum, 26); // 12 on screen + 4 play + 10 boundary
    }

    #[test]
    fn free_entry_anywhere_in_pack_or_timer_is_not_a_paid_transition() {
        let (before, after) = entry_screens();
        for route in 0..7 {
            let mut b = board_with(0, false, |t| {
                direct_def(t);
                match route {
                    0 => t["ProduceCard"][0]["playEffects"] = data!([{"produceExamEffectId":"enter"}]),
                    1 => t["ProduceExamEffect"][0]["chainProduceExamEffectIds"] = data!(["enter"]),
                    2 => t["ProduceExamGimmickEffectGroup"] = data!([{"produceExamEffectId":"enter"}]),
                    3 => t["ProduceItemEffect"] = data!([{"id":"embedded","EffectType":"ExamFullPower"}]),
                    _ => (),
                }
            });
            let (mut prev, mut next) = (before.clone(), after.clone());
            match route {
                4 => prev["timers"] = json!([[1,"enter",0]]),
                5 => next["timers"] = json!([[1,"unknown",0]]),
                6 => { prev.as_object_mut().unwrap().remove("timers"); },
                _ => (),
            }
            let mut h = PowerHistory::default();
            h.record(&mut b, &prev, &json!(["play",0]));
            h.observe(&next);
            assert_eq!(h.debits, 4, "route {route}"); // standalone physical fee survives
        }
    }

    #[test]
    fn boundaries_need_a_known_nonfull_origin_and_actual_entry_not_a_balance_drop() {
        for (source, turn, target, want) in [
            (json!([null,0]),3,json!(["FullPower",1]),10),
            (json!(["FullPower",1]),3,json!(["FullPower",1]),2),
            (Value::Null,3,json!(["FullPower",1]),2), // not the hosted neutral encoding
            (json!(["unrecognized",1]),3,json!(["FullPower",1]),2),
            (json!(["Preservation",1]),3,json!(["FullPower",2]),2),
            (json!(["Preservation",1]),2,json!(["FullPower",1]),0), // an unfinished end
        ] {
            let mut b = board(0,false);
            let (mut prev, mut next) = entry_screens();
            prev["stance"] = source;
            next["stance"] = target;
            next["exam"]["turn"] = turn.into();
            let mut h = PowerHistory::default();
            h.record(&mut b, &prev, &json!(["end"]));
            h.observe(&next);
            assert_eq!(h.debits,want);
        }
    }

    #[test]
    fn boundary_loss_requires_the_recorded_end_and_play_receipts_must_match() {
        let mut b = board(0,false);
        let before = screen(4,0,14);
        let mut next = screen(5,0,4);
        next["exam"]["turn"] = 3.into();
        let mut h = PowerHistory::default();
        h.observe(&before);
        h.observe(&next);
        assert_eq!(h.debits,0);
        h.record(&mut b,&before,&json!(["end"]));
        h.observe(&next);
        assert_eq!(h.debits,10);
        let mut stale = screen(5,1,19);
        stale["played"][0]["id"] = "different".into();
        h.record(&mut b,&before,&json!(["play",0]));
        h.observe(&stale);
        assert_eq!(h.debits,0);
    }

    #[test]
    fn simultaneous_gain_preserves_spend_not_a_shadow_counter() {
        let mut b = board(0, false);
        let mut h = PowerHistory::default();
        b.full_power_point_sum = 400; // a speculative graft is not admissible history
        let before = screen(10,0,14);
        h.record(&mut b, &before, &json!(["play",0]));
        let now = screen(11,2,19); // may include forced plays; certify only the submitted fee
        h.observe(&now);
        h.observe(&now);
        b.full_power_point = 19;
        assert_eq!(h.apply(&mut b,&now), 0);
        assert_eq!(b.full_power_point_sum,400);
        b.full_power_point_sum = 19;
        assert_eq!(h.apply(&mut b,&now),4);
        assert_eq!((b.full_power_point,b.full_power_point_sum),(19,23));
        assert_eq!(h.apply(&mut b,&now),0);
    }

    #[test]
    fn only_a_nonnegative_gain_domain_allows_the_larger_observed_loss() {
        for (signed, want) in [(false,7),(true,4)] {
            let mut h = PowerHistory::default();
            let mut b = board(0,signed);
            h.record(&mut b,&screen(0,0,14),&json!(["play",0]));
            h.observe(&screen(1,1,7));
            assert_eq!(h.debits,want); // max(7,4), not 7+4; signed inputs certify only 4
        }
        let mut h = PowerHistory::default();
        let mut b = board(0,false);
        let mut before = screen(0,0,14);
        before["hold"] = json!([{"id":"spell","g":["negative"]}]);
        h.record(&mut b,&before,&json!(["play",0]));
        h.observe(&screen(1,1,7));
        assert_eq!(h.debits,4); // never assume another physical card can't be played
    }

    #[test]
    fn charges_the_visible_physical_price_and_not_ambiguous_local_multiplicity() {
        let master = Arc::clone(&board(0,false).master);
        let mut b = hydrate_obs_engine(master, data!({"startTurn":2,"skipInitialTurnStart":true,
            "limitTurn":8,"stamina":20,"maxStamina":20,"fullPowerPoint":14,
            "initialHand":[{"id":"spell","dynamicGrowEffectIds":["price","price"]}]})).unwrap();
        let mut before = screen(10,0,14);
        before["hand"][0]["g"] = json!(["price","price"]);
        let mut h = PowerHistory::default();
        h.record(&mut b,&before,&json!(["play",0]));
        h.observe(&screen(11,1,19));
        assert_eq!(h.debits,6);
        let mut after = screen(11,1,19);
        for s in [&mut before,&mut after] { s.as_object_mut().unwrap().remove("v"); }
        h = PowerHistory::default();
        h.record(&mut b,&before,&json!(["play",0]));
        h.observe(&after);
        assert_eq!(h.debits,0);
    }

    #[test]
    fn partial_wallet_and_stamina_triggers() {
        let mut b = board(0,false);
        b.full_power_point = 2;
        let mut h = PowerHistory::default();
        h.record(&mut b,&screen(5,0,2),&json!(["play",0]));
        h.observe(&screen(6,1,9));
        assert_eq!(h.debits,2);
        let mut b = board(3,false);
        h = PowerHistory::default();
        h.record(&mut b,&screen(0,0,14),&json!(["play",0]));
        h.observe(&screen(1,1,19));
        assert_eq!(h.debits,0);
        let mut before = screen(0,0,14);
        b.block = 3;
        before["num"]["block"] = 3.into();
        h.record(&mut b,&before,&json!(["play",0]));
        h.observe(&screen(1,1,19));
        assert_eq!(h.debits,4); // block alone doesn't dispatch a pre-payment phase
    }

    #[test]
    fn explicit_select_chain_and_repeated_screen_are_one_payment_with_or_without_indices() {
        for indexed in [false,true] {
            let make = |i,plays,fpp| {
                let mut s = screen(i,plays,fpp);
                if !indexed { s.as_object_mut().unwrap().remove("i"); s.as_object_mut().unwrap().remove("v"); }
                s
            };
            let mut b = board(0,false);
            let mut h = PowerHistory::default();
            let before = make(4,0,14);
            h.observe(&before);
            h.record(&mut b,&before,&json!(["play",0]));
            h.observe(&before); // no receipt
            let mut nested = make(5,0,14);
            nested["legal"] = json!([["select",[0]]]);
            h.observe(&nested);
            h.record(&mut b,&nested,&json!(["select",[0]]));
            h.observe(&nested);
            let after = make(6,1,19);
            h.observe(&after);
            h.observe(&after);
            assert_eq!(h.debits,4);
        }
    }

    #[test]
    fn rejects_gaps_unwitnessed_plays_missing_choices_and_unknown_costs() {
        let mut b = board(0,false);
        for mut after in [screen(3,1,19),screen(1,0,19),screen(1,1,19)] {
            if after["i"] == 1 && after["num"]["plays"] == 1 { after["exam"]["turn"] = 4.into(); }
            let mut h = PowerHistory::default();
            h.record(&mut b,&screen(0,0,14),&json!(["play",0]));
            h.observe(&after);
            assert_eq!(h.debits,0);
        }
        for (key, value) in [("c",json!([["unbound",1]])),("g",json!(["unknown"])),("u",json!(99))] {
            let mut before = screen(0,0,14);
            before["hand"][0][key] = value;
            let mut h = PowerHistory::default();
            h.record(&mut b,&before,&json!(["play",0]));
            h.observe(&screen(1,1,19));
            assert_eq!(h.debits,0);
        }
        let before = screen(0,0,14);
        let mut h = PowerHistory::default();
        h.record(&mut b,&before,&json!(["play",1])); // not on its menu
        h.observe(&screen(1,1,19));
        assert_eq!(h.debits,0);
        for patch in [json!({"status":null}),json!({"i":null}),json!({"status":[["full_power_point",14,-1],["full_power_point",9,-1]]}),
            json!({"legal":[["select",[0]],["end"]]}),json!({"legal":[["play",99]]})] {
            let mut h = PowerHistory::default();
            h.record(&mut b,&before,&json!(["play",0]));
            let mut after = screen(1,1,19);
            after.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
            h.observe(&after);
            h.observe(&screen(2,2,25));
            assert_eq!(h.debits,0);
        }
    }
}
