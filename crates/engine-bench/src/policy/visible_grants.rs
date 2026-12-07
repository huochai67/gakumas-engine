//! A current scalar on screen is not proof of a current-turn grant. Follow a
//! direct drink command across its public inventory and status transitions.
use engine_core::{Cell, Engine, Master};
use serde_json::Value;

const WIRE: &str = "lesson_parameter_multiple";
const KIND: &str = "lessonParameterMultiple";
const INDEFINITE: i32 = 900;

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
struct Row { permille: i32, turns: i32 }

// Match hydration's fractional / already-permille encodings, without rounding
// an off-grid observation into an exact grant. Hosted fractions are Unity f32.
fn permille(raw: f64) -> Option<i32> {
    let fractional = raw.abs() < 50.;
    let scaled = if fractional { raw * 1000. } else { raw };
    let rounded = scaled.round();
    if !(i32::MIN as f64..=i32::MAX as f64).contains(&rounded) { return None; }
    if fractional {
        if raw as f32 != rounded as f32 / 1000. { return None; }
    } else if raw != rounded { return None; }
    Some(rounded as i32)
}

fn rows(obs: &Value) -> Option<Vec<Row>> {
    let mut found = Vec::new();
    for wire in obs["status"].as_array()? {
        let [name, value, turns] = wire.as_array()?.as_slice() else { return None };
        let name = name.as_str().filter(|s| !s.is_empty())?;
        let value = value.as_f64()?;
        let turns = i32::try_from(turns.as_i64()?).ok()?;
        if name == WIRE {
            // Hosted permanent rows can count down from i32::MAX. Keep that
            // exact observation for sibling comparison; only the board caps it.
            if turns != -1 && turns <= 0 { return None; }
            found.push(Row { permille: permille(value)?, turns });
        }
    }
    found.sort_unstable();
    Some(found)
}

pub(super) fn finite_screen(obs: &Value) -> Option<Vec<[i32; 2]>> {
    Some(rows(obs)?.into_iter().filter(|r| (1..INDEFINITE).contains(&r.turns))
        .map(|r| [r.permille, r.turns]).collect())
}

fn direct_grant(master: &Master, id: &str) -> Option<Row> {
    let effects = master.drink_effects(id);
    if effects.len() != master.row("ProduceDrink", id)["produceDrinkEffectIds"].as_array()?.len() { return None; }
    let mut grant = None;
    for e in effects {
        let field = |lo: &str, hi: &str| e.get(lo).filter(|v| !v.is_null()).unwrap_or(&e[hi]);
        let ty = field("effectType", "EffectType").as_str()?;
        if ty.strip_prefix("ProduceExamEffectType_").unwrap_or(ty) != "ExamLessonValueMultiple" { continue; }
        // Never follow subscriptions, chains or card-specific trigger gates.
        let empty = |v: &Cell| v.is_null() || v.as_str() == Some("");
        if grant.is_some() || !empty(&e["_produceExamTriggerId"])
            || !empty(field("produceExamTriggerId", "ProduceExamTriggerId"))
            || !empty(field("chainProduceExamEffectId", "ChainProduceExamEffectId")) { return None; }
        let children = field("chainProduceExamEffectIds", "ChainProduceExamEffectIds");
        if !children.is_null() && !children.as_array().is_some_and(|v| v.is_empty()) { return None; }
        let permille = i32::try_from(field("effectValue1", "EffectValue1").as_i64()?).ok()?;
        let turns = i32::try_from(field("effectTurn", "EffectTurn").as_i64()?).ok()?;
        if !(1..INDEFINITE).contains(&turns) { return None; }
        grant = Some(Row { permille, turns });
    }
    grant
}

// Both the local public judge (unversioned) and hosted uiobs.v2 use these
// menus. Select is an interruption, not the drink's ordinary after-screen.
fn screen(obs: &Value) -> Option<(i32, bool)> {
    if obs.get("v").is_some_and(|v| v.as_str() != Some("uiobs.v2")) { return None; }
    let turn = i32::try_from(obs["exam"]["turn"].as_i64()?).ok().filter(|&t| t > 0)?;
    let legal = obs["legal"].as_array()?;
    let select = legal.first()?.get(0)?.as_str()? == "select";
    for action in legal {
        match action.as_array()?.as_slice() {
            [op] if !select && op == "end" => (),
            [op, slot] if !select && (op == "play" || op == "drink") && slot.is_u64() => (),
            [op, picks] if select && op == "select" && picks.as_array()?.iter().all(Value::is_u64) => (),
            _ => return None,
        }
    }
    if obs.get("select").is_some_and(|v| !v.is_null() && (!select || !v.is_object())) { return None; }
    Some((turn, select))
}

#[derive(Clone, Copy)]
struct Grant { turn: i32, row: Row }

#[derive(Clone)]
struct Pending {
    grant: Grant,
    before: Vec<Row>,
    // Exact post-consumption multiset: omit only the chosen visible slot.
    remaining_drinks: Vec<String>,
}

fn drinks(obs: &Value) -> Option<&[Value]> {
    let list = obs["drinks"].as_array()?;
    list.iter().all(|d| d.as_str().is_some_and(|id| !id.is_empty())).then_some(list.as_slice())
}

impl Pending {
    fn record(master: &Master, obs: &Value, slot: usize, turn: i32) -> Option<Self> {
        let inventory = drinks(obs)?;
        let row = direct_grant(master, inventory.get(slot)?.as_str()?)?;
        let before = rows(obs)?;
        if before.contains(&row) { return None; }
        let remaining_drinks = inventory.iter().enumerate().filter(|(i, _)| *i != slot)
            .map(|(_, d)| d.as_str().unwrap().to_owned()).collect();
        Some(Self { grant: Grant { turn, row }, before, remaining_drinks })
    }

    fn witnessed(&self, now: &[Row], inventory: &[Value]) -> bool {
        let wanted = self.grant.row;
        if now.len() != self.before.len() + 1 || !now.iter().filter(|&&r| r != wanted).eq(&self.before) { return false; }
        let expected = &self.remaining_drinks;
        inventory.len() == expected.len() && expected.iter().enumerate().all(|(i, id)| {
            expected[..i].contains(id) || expected[i..].iter().filter(|&d| d == id).count()
                == inventory.iter().filter(|d| d.as_str() == Some(id.as_str())).count()
        })
    }
}

#[derive(Default, Clone)]
pub(super) struct Grants { pending: Option<Pending>, live: Vec<Grant> }

impl Grants {
    pub(super) fn active(&self) -> bool { self.pending.is_some() || !self.live.is_empty() }

    fn keep_turn(&mut self, turn: i32) {
        if self.pending.as_ref().is_some_and(|p| p.grant.turn != turn) { self.pending = None; }
        self.live.retain(|g| g.turn == turn);
    }

    pub(super) fn record(&mut self, master: &Master, obs: &Value, action: &Value) {
        let op = action.get(0).and_then(Value::as_str);
        if !self.active() && op != Some("drink") { return; }
        let Some((turn, select)) = screen(obs) else { *self = Self::default(); return };
        self.keep_turn(turn);
        if !obs["legal"].as_array().unwrap().contains(action) { *self = Self::default(); return; }
        if select { return; }
        self.pending = if op == Some("drink") {
            action[1].as_u64().and_then(|i| usize::try_from(i).ok()).and_then(|i| Pending::record(master, obs, i, turn))
        } else { None };
    }

    pub(super) fn observe(&mut self, obs: &Value) {
        if !self.active() { return; }
        let Some((turn, select)) = screen(obs) else { *self = Self::default(); return };
        self.keep_turn(turn);
        if select || !self.active() { return; }
        let (Some(inventory), Some(now)) = (drinks(obs), rows(obs)) else { *self = Self::default(); return };
        self.live.retain(|g| now.iter().filter(|&&r| r == g.row).take(2).count() == 1);
        if let Some(p) = self.pending.take() {
            if p.witnessed(&now, inventory) { self.live.push(p.grant); }
        }
    }

    pub(super) fn apply(&self, b: &mut Engine) -> usize {
        let mut changed = 0;
        let turn = b.turn;
        for g in self.live.iter().filter(|g| g.turn == turn) {
            let mut matches = b.statuses.iter().enumerate().filter(|(_, s)| {
                s.is_kind(KIND) && s.value() == g.row.permille && s.turns() == g.row.turns
            });
            if let Some((i, _)) = matches.next() {
                if matches.next().is_none() { changed += usize::from(b.statuses[i].mark_observed_midturn(g.turn)); }
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{data, master_pack::REQUIRED_TABLES, Status};
    use serde_json::json;
    use std::sync::Arc;

    fn board() -> Engine {
        let mut t = data!({});
        for &table in REQUIRED_TABLES { t[table] = data!([]); }
        t["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["wrapper","side"]},
            {"id":"water","produceDrinkEffectIds":["side"]},{"id":"conditional","produceDrinkEffectIds":["gated"]}]);
        t["ProduceDrinkEffect"] = data!([{"id":"wrapper","produceExamEffectId":"fresh"}]);
        t["ProduceExamEffect"] = data!([{"id":"fresh","effectType":"ExamLessonValueMultiple","effectValue1":100,"effectTurn":5},
            {"id":"side","effectType":"ExamStaminaRecoverFix","effectValue1":2},
            {"id":"gated","effectType":"ExamLessonValueMultiple","effectValue1":100,"effectTurn":5,"produceExamTriggerId":"cond"}]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap());
        Engine::new(master, data!({"startTurn":2,"skipInitialTurnStart":true})).unwrap()
    }

    fn before() -> Value {
        json!({"v":"uiobs.v2","exam":{"turn":2},"drinks":["juice","water","juice"],
            "status":[[WIRE,0.1,-1],[WIRE,0.1,3]],"legal":[["drink",0],["drink",1],["end"]]})
    }
    fn after() -> Value {
        let mut o = before();
        o["drinks"] = json!(["juice","water"]);
        o["status"] = json!([[WIRE,0.1,3],[WIRE,0.10000000149011612,5],[WIRE,0.1,-1]]);
        o
    }
    fn hydrated(turns: i32) -> Status {
        Status::from_cell(&data!({"id":KIND,"kind":KIND,"value":100,"turns":turns,"grantedTurn":1,"turnStartGrant":true}))
    }

    #[test]
    fn fresh_drink_skips_only_its_first_tick_next_to_permanent_and_inherited_siblings() {
        let mut b = board();
        let mut grants = Grants::default();
        let mut source = before();
        source["status"][0][2] = 2_147_483_645_i32.into();
        grants.record(&b.master, &source, &json!(["drink",0]));
        let mut nested = source;
        nested["legal"] = json!([["select",[0]]]);
        grants.observe(&nested);
        grants.record(&b.master, &nested, &json!(["select",[0]]));
        let mut now = after();
        now["status"][2][2] = 2_147_483_645_i32.into();
        grants.observe(&now);
        grants.observe(&now);
        assert_eq!(finite_screen(&now), Some(vec![[100,3],[100,5]]));
        b.statuses.extend([hydrated(999), hydrated(3), hydrated(5)]);
        assert_eq!(grants.apply(&mut b), 1);
        assert_eq!(grants.apply(&mut b), 0);
        b.tick_statuses();
        assert_eq!(b.statuses.iter().map(Status::turns).collect::<Vec<_>>(), [998,2,5]);
        b.turn += 1;
        assert_eq!(grants.apply(&mut b), 0);
        b.tick_statuses();
        assert_eq!(b.statuses[2].turns(), 4);
    }

    #[test]
    fn cannot_bind_without_exact_inventory_and_single_new_unchanged_grant() {
        let b = board();
        let source = before();
        let now = after();
        for (field, bad) in [("drinks",json!(["juice","juice"])),("drinks",Value::Null),
            ("exam",json!({"turn":3})),("status",json!([[WIRE,0.1,-1],[WIRE,0.1,2],[WIRE,0.1,5]])),
            ("status",json!([[WIRE,0.1,-1],[WIRE,0.1,5]])),("status",json!([[WIRE,0.1,3],[WIRE,0.1,-1],[WIRE,0.1,5],[WIRE,0.1,5]])),
            ("status",json!([[WIRE,0.1,-1],[WIRE,0.1,3],[WIRE,0.1004,5]])), ("status",Value::Null),
            ("status",json!([[WIRE,0.1,3],[WIRE,0.1,-1],[WIRE,0.1,5],[WIRE,0.1]]))] {
            let mut grants = Grants::default();
            grants.record(&b.master, &source, &json!(["drink",0]));
            let mut invalid = now.clone(); invalid[field] = bad;
            grants.observe(&invalid);
            grants.observe(&now);
            assert!(!grants.active(), "{invalid}");
        }
        for id in ["water","conditional","unknown"] {
            let mut invalid = source.clone(); invalid["drinks"][0] = id.into();
            let mut grants = Grants::default();
            grants.record(&b.master, &invalid, &json!(["drink",0]));
            grants.observe(&now);
            assert!(!grants.active());
        }
        let mut dup = source.clone(); dup["status"] = now["status"].clone();
        let mut grants = Grants::default();
        grants.record(&b.master, &dup, &json!(["drink",0]));
        assert!(!grants.active());
    }

    #[test]
    fn ambiguity_or_disappearance_retires_origin_and_hydration_must_match_uniquely() {
        let mut b = board();
        b.statuses.extend([hydrated(5), hydrated(5)]);
        for bad in [json!([[WIRE,0.1,5],[WIRE,0.1,5]]),json!([]),json!([[WIRE,0.1,null]])] {
            let mut grants = Grants::default();
            grants.record(&b.master, &before(), &json!(["drink",0]));
            grants.observe(&after());
            assert!(grants.active());
            assert_eq!(grants.apply(&mut b), 0);
            let mut lost = after(); lost["status"] = bad;
            grants.observe(&lost);
            grants.observe(&after());
            assert!(!grants.active());
        }
    }
}
