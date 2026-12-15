//! Strict blind-play local Judge for `gakumas-bench`.
//!
//! Enforces strict information isolation:
//!   - `public_obs()` sorts `obs.deck` canonically so the policy NEVER sees true deck order.
//!   - `obs` never contains RNG state, seed, or private engine handles.
//!   - Every policy action is checked against `obs.legal`; illegal actions are rejected.
//!   - Interactive `Select` prompts are handled via `SELECT_REQUIRED` replay-from-parent.
pub mod open_route;

use crate::problem::{build_local_judge_engine, BenchMasterIndex, BenchProblem, ProblemRuntimeMeta};
use engine_core::{arr, n, s, Cell, Engine, R};
use serde_json::{Map, Value};

#[derive(Clone)]
struct PendingSelect {
    parent_engine: Engine,
    action_code: i32,
    collected: Vec<Vec<usize>>,
    min: usize,
    max: usize,
    candidates: Vec<Value>,
}

pub struct LocalJudge {
    engine: Engine,
    meta: ProblemRuntimeMeta,
    pub loadout: Value,
    step_index: usize,
    pending: Option<PendingSelect>,
}

fn stance_name(ty: i32) -> Option<&'static str> {
    match ty {
        1 => Some("Concentration"),
        2 => Some("Preservation"),
        3 => Some("FullPower"),
        4 => Some("OverPreservation"),
        _ => None,
    }
}

fn engine_status_to_uobs(kind: &str) -> Option<(&'static str, bool)> {
    // Returns (uobs_name, is_permil_float)
    match kind {
        "concentration" => Some(("lesson_buff", false)),
        "review" => Some(("review", false)),
        "enthusiastic" => Some(("aggressive", false)),
        "zeal" => Some(("enthusiastic", false)),
        "antiDebuff" => Some(("anti_debuff", false)),
        "parameterBuff" => Some(("parameter_buff", false)),
        "parameterBuffPerTurn" => Some(("parameter_buff_multiple", false)),
        "stanceLock" => Some(("stance_lock", false)),
        "lessonDebuff" => Some(("lesson_debuff", false)),
        "staminaConsumptionDown" => Some(("stamina_consumption_down", false)),
        "staminaConsumptionAdd" => Some(("stamina_consumption_add", false)),
        "staminaConsumptionDownFix" => Some(("stamina_consumption_down_fix", false)),
        "staminaConsumptionAddFix" => Some(("stamina_consumption_add_fix", false)),
        "blockRestriction" => Some(("block_restriction", false)),
        "blockAddDown" => Some(("block_add_down", false)),
        "blockAddDownFix" => Some(("block_add_down_fix", false)),
        "staminaRecoverRestriction" => Some(("stamina_recover_restriction", false)),
        "staminaRecoverAdd" => Some(("stamina_recover_add", false)),
        "buffConsumptionAdd" => Some(("buff_consumption_add", false)),
        "slump" => Some(("slump", false)),
        "parameterDebuff" => Some(("gimmick_parameter_debuff", false)),
        "drawDown" => Some(("card_draw_down", false)),
        "lessonParameterMultiple" => Some(("lesson_parameter_multiple", true)),
        "lessonMultipleDown" => Some(("lesson_parameter_multiple_down", true)),
        "lessonBuffMultiple" => Some(("lesson_buff_multiple", true)),
        "reviewMultiple" => Some(("review_multiple", true)),
        "reviewCountAdd" => Some(("review_count_add", false)),
        "fullPowerLessonAdditive" => Some(("full_power_lesson_multiple_add", true)),
        "concentrationLessonAdditive" => Some(("concentration_lesson_multiple_add", true)),
        "fullPowerPointAddFix" => Some(("full_power_point_add", false)),
        "enthusiasticAddFix" => Some(("enthusiastic_add", false)),
        "pride" => Some(("lesson_parameter_depend", false)),
        "lessonBuffAdditive" => Some(("lesson_buff_gain_multiple", true)),
        "parameterBuffAdditive" => Some(("parameter_buff_gain_multiple", true)),
        "aggressiveAddMultiple" => Some(("aggressive_gain_multiple", true)),
        "reviewAdditive" => Some(("review_gain_multiple", true)),
        "lessonBuffAddFix" => Some(("lesson_buff_gain_fix", false)),
        "aggressiveAddFix" => Some(("aggressive_gain_fix", false)),
        "parameterBuffAddFix" => Some(("parameter_buff_gain_fix", false)),
        "enthusiasticMultiple" => Some(("enthusiastic_gain_permil", true)),
        "fullPowerPointAdditive" => Some(("full_power_point_gain_permil", true)),
        "effectPlayCountBuff" => Some(("effect_play_count_buff", false)),
        "uplifting" => Some(("uplifting", false)),
        "reviewAddFix" => Some(("review_gain_fix", false)),
        "buffConsumptionDown" => Some(("buff_consumption_down", false)),
        "staminaConsumptionAddDown" => Some(("stamina_consumption_add_down", false)),
        "staminaConsumptionDownAdd" => Some(("stamina_consumption_down_add", false)),
        "staminaReduceChange" => Some(("stamina_reduce_change", false)),
        "blockAddDownRestriction" => Some(("block_add_down_restriction", false)),
        "stanceLockConcentration" => Some(("stance_lock_concentration", false)),
        "stanceLockFullPower" => Some(("stance_lock_full_power", false)),
        "stanceLockPreservation" => Some(("stance_lock_preservation", false)),
        "metamorphoseBefore" => Some(("metamorphose_before", false)),
        "metamorphoseAfter" => Some(("metamorphose_after", false)),
        "itemFireLimitAdd" => Some(("item_fire_limit_add", false)),
        _ => None,
    }
}

fn card_cell_to_uobs(c: &Cell) -> Value {
    let id = s(&c["id"]);
    let u = n(&c["upgradeCount"]);
    let customizes: Vec<Value> = arr(&c["_benchCustomizes"])
        .iter()
        .map(|pair| {
            let a = arr(pair);
            serde_json::json!([s(a.first().unwrap_or(&Cell::Null)), n(a.get(1).unwrap_or(&Cell::Null))])
        })
        .collect();
    let mut grows: Vec<Value> = Vec::new();
    for g in arr(&c["dynamicGrowEffectIds"]) {
        if let Some(st) = g.as_str() {
            grows.push(Value::String(st.to_owned()));
        }
    }
    for g in arr(&c["addedGrows"]) {
        let gid = s(&g["growEffectId"]);
        if !gid.is_empty() {
            grows.push(Value::String(gid.to_owned()));
        }
    }
    let mut m = Map::new();
    m.insert("id".into(), Value::String(id.to_owned()));
    if u != 0 {
        m.insert("u".into(), Value::from(u));
    }
    if !customizes.is_empty() {
        m.insert("c".into(), Value::Array(customizes));
    }
    if !grows.is_empty() {
        m.insert("g".into(), Value::Array(grows));
    }
    Value::Object(m)
}

fn card_sort_key(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_default()
}

pub(crate) const SELECT_MENU_LIMIT: usize = 64;

fn gen_combinations(n_items: usize, min_k: usize, max_k: usize, cap: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let max_k = max_k.min(n_items);
    let min_k = min_k.min(max_k);
    fn dfs(start: usize, n: usize, target: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>, cap: usize) {
        if out.len() >= cap {
            return;
        }
        if cur.len() == target {
            out.push(cur.clone());
            return;
        }
        for i in start..n {
            if n - i < target - cur.len() {
                break;
            }
            cur.push(i);
            dfs(i + 1, n, target, cur, out, cap);
            cur.pop();
            if out.len() >= cap {
                return;
            }
        }
    }
    for k in (min_k..=max_k).rev() {
        let mut cur = Vec::with_capacity(k);
        dfs(0, n_items, k, &mut cur, &mut out, cap);
    }
    if out.is_empty() {
        out.push(Vec::new());
    }
    out
}

impl LocalJudge {
    pub fn new(idx: &BenchMasterIndex, problem: &BenchProblem, seed: u32) -> R<Self> {
        let (engine, meta) = build_local_judge_engine(idx, problem, seed)?;
        Ok(Self {
            engine,
            meta,
            loadout: problem.loadout.clone(),
            step_index: 0,
            pending: None,
        })
    }

    pub fn is_finished(&self) -> bool {
        self.pending.is_none() && self.engine.is_finished()
    }

    pub fn score(&self) -> i32 {
        self.engine.score_of()
    }

    #[cfg(test)]
    pub(crate) fn engine_ref(&self) -> &Engine {
        &self.engine
    }

    /// Build a strictly public UIObs v1 observation (no seed, no RNG, sorted deck order!).
    pub fn public_obs(&mut self) -> Value {
        let snap = self.engine.snapshot(true);
        let pool_uobs = |name: &str, sort: bool| -> Vec<Value> {
            let mut list: Vec<Value> = arr(&snap["pools"][name])
                .iter()
                .map(card_cell_to_uobs)
                .collect();
            if sort {
                list.sort_by_key(card_sort_key);
            }
            list
        };

        let mut drinks_expanded = Vec::new();
        for d in &self.engine.drinks {
            for _ in 0..d.uses.max(0) {
                drinks_expanded.push(Value::String(d.id().to_owned()));
            }
        }

        let mut statuses: Vec<Value> = Vec::new();
        if self.engine.full_power_point > 0 {
            statuses.push(serde_json::json!(["full_power_point", self.engine.full_power_point, -1]));
        }
        let mut costs = Vec::new();
        let mut pcount = Vec::new();
        for st in self.engine.statuses.iter() {
            if !st.search_id().is_empty() && st.uses_truthy() {
                let left = st.uses() - st.used();
                if left > 0 {
                    if st.is_kind("cardCostFix") && st.turns() >= 900 {
                        costs.push(serde_json::json!([st.search_id(), st.value(), left]));
                    } else if st.is_kind("effectPlayCountBuff") {
                        let duration = if st.turns() >= 900 { -1 } else { st.turns() };
                        pcount.push(serde_json::json!([st.search_id(), st.value(), left, duration]));
                    }
                }
            }
            if let Some((name, is_permil)) = engine_status_to_uobs(st.kind()) {
                let turns = st.turns();
                let wire_turns = if turns >= 999 || (name == "anti_debuff" && turns >= 900) { -1 } else { turns };
                let wire_val = if name == "anti_debuff" {
                    let stock = st.debuff_blocks();
                    if stock == 0 { continue; }
                    if let Some(row) = statuses.iter_mut().find(|r| r[0] == name && r[2] == wire_turns) {
                        row[1] = (row[1].as_i64().unwrap() + stock).into();
                        continue;
                    }
                    Value::from(stock)
                } else if is_permil {
                    Value::from(st.value() as f64 / 1000.0)
                } else { Value::from(st.value()) };
                statuses.push(serde_json::json!([name, wire_val, wire_turns]));
            }
        }
        if self.engine.gimmick_zeal > 0 {
            statuses.push(serde_json::json!(["enthusiastic", self.engine.gimmick_zeal, -1]));
        }

        let cur_turn = self.engine.turn;
        let ench: Vec<Value> = self
            .engine
            .enchantments
            .iter()
            .filter(|e| !e.enchant_id().is_empty())
            .map(|e| {
                let rem_uses = e.remaining_uses().unwrap_or(-1);
                let rem_turns = e
                    .expires_turn()
                    .map(|exp| (exp - cur_turn + 1).max(0))
                    .unwrap_or(-1);
                serde_json::json!([e.enchant_id(), rem_uses, rem_turns])
            })
            .collect();

        let stance = stance_name(self.engine.stance.ty)
            .map(|name| serde_json::json!([name, self.engine.stance.step]))
            .unwrap_or(Value::Null);

        let (legal, select_obj) = if let Some(p) = &self.pending {
            let combos = gen_combinations(p.candidates.len(), p.min, p.max, SELECT_MENU_LIMIT);
            let leg: Vec<Value> = combos
                .into_iter()
                .map(|c| serde_json::json!(["select", c]))
                .collect();
            let sel = serde_json::json!({
                "min": p.min,
                "max": p.max,
                "cards": p.candidates,
            });
            (leg, Some(sel))
        } else {
            let mut leg = Vec::new();
            for i in 0..self.engine.pools.hand.len() {
                if self.engine.can_play_card(i).unwrap_or(false) {
                    leg.push(serde_json::json!(["play", i]));
                }
            }
            for (di, _) in drinks_expanded.iter().enumerate() {
                leg.push(serde_json::json!(["drink", di]));
            }
            leg.push(serde_json::json!(["end"]));
            (leg, None)
        };

        let mut obs = serde_json::json!({
            "i": self.step_index,
            "exam": {
                "produce": self.meta.produce_id,
                "idol": self.meta.idol_card_id,
                "plan": self.meta.plan_num,
                "step": self.meta.obs_step,
                "turn": self.engine.turn,
                "limit": self.engine.limit_turn,
                "types": self.meta.turn_types_int,
                "permil": self.meta.permils,
            },
            "num": {
                "score": self.engine.score_of(),
                "stamina": self.engine.stamina,
                "max_stamina": self.engine.max_stamina,
                "block": self.engine.block,
                "plays": self.engine.play_count,
                "playable": self.engine.remaining_plays(),
            },
            "stance": stance,
            "hand": pool_uobs("hand", false),
            "deck": pool_uobs("deck", true), // SORTED! Zero deck-order leakage!
            "grave": pool_uobs("grave", false),
            "hold": pool_uobs("hold", false),
            "lost": pool_uobs("lost", false),
            "drinks": drinks_expanded,
            "status": statuses,
            "ench": ench,
            "costs": costs,
            "pcount": pcount,
            "legal": legal,
        });
        if let Some(sel) = select_obj {
            obs.as_object_mut().unwrap().insert("select".into(), sel);
        }
        obs
    }

    fn native_code(&self, op: &str, args: &[Value]) -> R<i32> {
        match op {
            "end" => Ok(-1),
            "play" => Ok(args.get(1).and_then(Value::as_u64).ok_or("play missing index")? as i32),
            "drink" => {
                let ui = args.get(1).and_then(Value::as_u64).ok_or("drink missing slot")? as usize;
                let mut copy = ui;
                for (slot, d) in self.engine.drinks.iter().enumerate() {
                    let uses = d.uses.max(0) as usize;
                    if copy < uses { return Ok(-2 - slot as i32); }
                    copy -= uses;
                }
                Err(format!("illegal drink slot {ui}"))
            }
            other => Err(format!("illegal action op `{other}`")),
        }
    }

    /// Apply a policy action (`["play", idx]`, `["drink", idx]`, `["end"]`, or `["select", [...]]`).
    pub fn step(&mut self, action: &Value) -> R<()> {
        let arr_a = action.as_array().ok_or("action must be an array")?;
        let op = arr_a.first().and_then(Value::as_str).ok_or("missing action op")?;

        if let Some(mut pend) = self.pending.take() {
            if op != "select" {
                self.pending = Some(pend);
                return Err(format!("expected `select` action, got `{op}`"));
            }
            let picks: Vec<usize> = arr_a
                .get(1)
                .and_then(Value::as_array)
                .ok_or("select action missing index array")?
                .iter()
                .map(|v| v.as_u64().map(|x| x as usize).ok_or("invalid select index"))
                .collect::<Result<Vec<_>, _>>()?;
            pend.collected.push(picks);
            let mut trial = pend.parent_engine.clone();
            match trial.step_with_selects(pend.action_code, pend.collected.clone()) {
                Ok(()) => {
                    self.engine = trial;
                    self.step_index += 1;
                    return Ok(());
                }
                Err(e) if e.starts_with("SELECT_REQUIRED ") => {
                    let next = parse_select_required(&e, pend.parent_engine, pend.action_code, pend.collected)?;
                    self.pending = Some(next);
                    self.step_index += 1;
                    return Ok(());
                }
                Err(e) => {
                    return Err(format!("select replay failed: {e}"));
                }
            }
        }

        let action_code = self.native_code(op, arr_a)?;

        let parent = self.engine.clone();
        let mut trial = self.engine.clone();
        match trial.step_with_selects(action_code, Vec::new()) {
            Ok(()) => {
                self.engine = trial;
                self.step_index += 1;
                Ok(())
            }
            Err(e) if e.starts_with("SELECT_REQUIRED ") => {
                let next = parse_select_required(&e, parent, action_code, Vec::new())?;
                self.pending = Some(next);
                self.step_index += 1;
                Ok(())
            }
            Err(e) => Err(format!("action {action} failed: {e}")),
        }
    }
}

fn parse_select_required(
    err: &str,
    parent_engine: Engine,
    action_code: i32,
    collected: Vec<Vec<usize>>,
) -> R<PendingSelect> {
    let json_str = err
        .strip_prefix("SELECT_REQUIRED ")
        .ok_or("not a SELECT_REQUIRED error")?;
    let cell: Cell = serde_json::from_str(json_str)
        .map_err(|e| format!("parse SELECT_REQUIRED payload: {e}"))?;
    let min = n(&cell["min"]).max(0) as usize;
    let max = n(&cell["max"]).max(min as i32) as usize;
    let candidates: Vec<Value> = arr(&cell["candidates"]).iter().map(card_cell_to_uobs).collect();
    Ok(PendingSelect {
        parent_engine,
        action_code,
        collected,
        min,
        max,
        candidates,
    })
}

#[cfg(test)]
mod immunity_tests {
    use super::*;
    use crate::policy::{hydrate_with_shadow, ObsTracker};
    use crate::seedlock::correct_public_gauges;
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master, Status};
    use serde_json::json;
    use std::sync::Arc;

    #[test]
    fn two_public_immunities_block_two_penalties_not_one_or_three() {
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap()));
        let mut e = engine_core::search::hydrate_obs_engine(Arc::clone(&idx.master), data!({})).unwrap();
        e.statuses.push(Status::from_cell(&data!({"id":"first","kind":"antiDebuff","value":0,"turns":997})));
        e.statuses.push(Status::from_cell(&data!({"id":"second","kind":"antiDebuff","value":0,"turns":999,"uses":1,"used":1})));
        let mut judge = LocalJudge { engine:e, loadout:json!({}), step_index:0, pending:None,
            meta:ProblemRuntimeMeta { produce_id:String::new(), idol_card_id:String::new(), plan_num:1,
                obs_step:"mid1".into(), turn_types_int:vec![1], permils:[1000;3] } };
        let mut obs = judge.public_obs();
        assert_eq!(obs["status"], json!([["anti_debuff",2,-1]]));
        for hosted in [false, true] {
            if hosted { obs["v"] = json!("uiobs.v2"); }
            let (mut public, _, _) = hydrate_with_shadow(&idx, &obs, &judge.loadout, &ObsTracker::default()).unwrap();
            assert_eq!(public.status_value("antiDebuff"), 0);
            let mut known = judge.engine.clone();
            assert!(!correct_public_gauges(&mut known, &public, hosted));
            assert_eq!(known.count_statuses("antiDebuff"), 2); // agreeing inventory keeps the two physical grants
            let mut stale = known.clone();
            stale.statuses.remove(0);
            assert!(correct_public_gauges(&mut stale, &public, hosted));
            assert_eq!(stale.statuses[0].to_cell()["id"].as_str(), Some("second"));
            for b in [&mut known, &mut public, &mut stale] {
                for stock in [1, 0] {
                    b.apply_status_enchant("penalty", 1, 2, "staminaConsumptionAdd", &Cell::Null).unwrap();
                    assert_eq!(b.debuff_blocks(), stock);
                    assert!(!b.has("staminaConsumptionAdd"));
                }
                b.apply_status_enchant("penalty", 1, 2, "staminaConsumptionAdd", &Cell::Null).unwrap();
                assert_eq!(b.status_turns("staminaConsumptionAdd"), 2);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn simulated_select_limits_match_the_advertised_menu_including_optional_sizes() {
    use engine_core::sim::select::in_menu;
    for n in 0..=17 {
        for hi in 0..=n.min(4) {
            for lo in 0..=hi {
                let full = gen_combinations(n, lo, hi, usize::MAX);
                let offered = gen_combinations(n, lo, hi, SELECT_MENU_LIMIT);
                let predicted: Vec<_> = full.into_iter()
                    .filter(|pick| in_menu(n, hi, pick, SELECT_MENU_LIMIT as u16)).collect();
                assert_eq!(offered, predicted);
            }
        }
    }
    assert!(!in_menu(16, 2, &[8, 12], SELECT_MENU_LIMIT as u16));
    assert!(in_menu(16, 2, &[8, 12], 0));
}

#[cfg(test)]
#[test]
fn native_explicit_subsets_are_not_constrained_by_the_local_judge_menu() {
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
    use serde_json::json;
    let mut tables = data!({});
    for &key in REQUIRED_TABLES { tables[key] = data!([]); }
    tables["ProduceDrink"] = data!([{"id":"save","produceDrinkEffectIds":["pick"]}]);
    tables["ProduceExamEffect"] = data!([{"id":"pick","effectType":"ExamCardMove","produceCardSearchId":"deck",
        "pickRangeType":"Select","pickCountMin":0,"pickCountMax":2,"movePositionType":"ProduceCardMovePositionType_Hold"}]);
    tables["ProduceCardSearch"] = data!([{"id":"deck","cardPositionType":"ProduceCardPositionType_Deck"}]);
    tables["ProduceCard"] = data!([{"id":"a","upgradeCount":0}]);
    let master = Master::from_pack(data!({"version":2,"tables":tables,
        "rules":{"holdLimit":2,"handLimit":5,"turnStartDistribute":3}})).unwrap();
    let idx = BenchMasterIndex::build(std::sync::Arc::new(master));
    let deck = vec!["a"; 22];
    let problem = BenchProblem {
        id:"pick".into(), name:String::new(), core:false, plan:"PLAN3".into(),
        stage:String::new(), turns:9, seeds:Vec::new(), raw:Value::Null,
        loadout:json!({"deck_cards":deck,"parameters":[100,100,100],"drink_ids":["save"]}),
    };
    let mut native = crate::problem::build_problem_engine(&idx, &problem, 21).unwrap().0;
    let mut local = LocalJudge::new(&idx, &problem, 21).unwrap();
    assert_eq!(native.pools.deck, local.engine.pools.deck);
    native.step_with_selects(-2, vec![vec![13,14]]).unwrap();
    assert_eq!(native.pools.hold.len(), 2);
    let mut priced = local.engine.clone();
    assert!(priced.step_with_selects(-2, vec![vec![13,14]]).is_err());
    // Public DrawStrata boards, including the no-candidate fallback, must
    // respect the local cut without imposing it on hosted observations.
    let mut obs = local.public_obs();
    for hosted in [false, true] {
        if hosted { obs["v"] = json!("uiobs.v2"); }
        let (mut public, _, _) = crate::policy::hydrate_with_shadow(
            &idx, &obs, &problem.loadout, &Default::default(),
        ).unwrap();
        let mut allowed = public.clone();
        allowed.step_with_selects(-2, vec![vec![0, 1]]).unwrap();
        assert_eq!(allowed.pools.hold.len(), 2);
        assert_eq!(public.step_with_selects(-2, vec![vec![13, 14]]).is_ok(), hosted);
    }
    local.step(&json!(["drink",0])).unwrap();
    let obs = local.public_obs();
    let menu = obs["legal"].as_array().unwrap();
    assert_eq!(menu.len(), SELECT_MENU_LIMIT);
    assert!(!menu.contains(&json!(["select",[13,14]])));
    local.step(&menu[0]).unwrap();
    assert_eq!(local.engine.pools.hold.len(), 2);
}
