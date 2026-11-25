//! Pure-Rust blind-play GNRPA + PIMC policy.
//!
//! Strictly consumes ONLY `publicObs` (UIObs v1) and public `loadout`.
//! Has zero access to true deck order, RNG seed, or judge internals.
use crate::problem::{round_to_step_enum, BenchMasterIndex};
use engine_core::{n, s, Cell, Engine, R};
use engine_corpus::capture::compile_gimmick_group;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PimcConfig {
    pub mode: String, // "hybrid" | "vote" | "eval"
    pub budget_ms: u64,
    pub worlds: usize,
    pub threads: usize,
    pub level: u8,
    pub inner_iter: usize,
}

impl Default for PimcConfig {
    fn default() -> Self {
        Self {
            mode: "hybrid".into(),
            budget_ms: 300,
            worlds: 16,
            threads: 16,
            level: 2,
            inner_iter: 20,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ObsTracker {
    pub total_consume_stamina: i32,
    pub stance_change_count: i32,
    pub full_power_point_sum: i32,
    prev_stamina: Option<i32>,
    prev_stance: Option<String>,
}

impl ObsTracker {
    pub fn observe(&mut self, obs: &Value) {
        if let Some(stam) = obs.pointer("/num/stamina").and_then(Value::as_i64) {
            let s = stam as i32;
            if let Some(prev) = self.prev_stamina {
                if s < prev {
                    self.total_consume_stamina += prev - s;
                }
            }
            self.prev_stamina = Some(s);
        }
        let cur_stance = obs
            .get("stance")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .map(str::to_owned);
        if let Some(ref st) = cur_stance {
            if self.prev_stance.as_deref() != Some(st.as_str()) {
                self.stance_change_count += 1;
            }
        }
        self.prev_stance = cur_stance;
        if let Some(arr) = obs.get("status").and_then(Value::as_array) {
            for row in arr {
                if row.get(0).and_then(Value::as_str) == Some("full_power_point") {
                    if let Some(v) = row.get(1).and_then(Value::as_i64) {
                        self.full_power_point_sum = self.full_power_point_sum.max(v as i32);
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Decision {
    pub action: Value,
    pub meta: Value,
    pub elapsed_ms: f64,
    pub rollouts: u64,
    pub early_stop: bool,
}

fn stance_id(name: &str) -> i32 {
    match name {
        "Concentration" => 1,
        "Preservation" | "Leisurely" => 2,
        "FullPower" => 3,
        "OverPreservation" => 4,
        _ => 0,
    }
}

struct StatusSpec {
    kind: &'static str,
    duration_kind: bool,
    permil_float: bool,
}

fn status_spec(uobs_name: &str) -> Option<StatusSpec> {
    let s = |kind, duration_kind, permil_float| {
        Some(StatusSpec {
            kind,
            duration_kind,
            permil_float,
        })
    };
    match uobs_name {
        "lesson_buff" => s("concentration", false, false),
        "review" => s("review", false, false),
        "aggressive" => s("enthusiastic", false, false),
        "enthusiastic" => s("zeal", false, false),
        "anti_debuff" => s("antiDebuff", false, false),
        "parameter_buff" => s("parameterBuff", true, false),
        "parameter_buff_multiple" => s("parameterBuffPerTurn", true, false),
        "stance_lock" => s("stanceLock", true, false),
        "lesson_debuff" => s("lessonDebuff", false, false),
        "stamina_consumption_down" => s("staminaConsumptionDown", true, false),
        "stamina_consumption_add" => s("staminaConsumptionAdd", true, false),
        "stamina_consumption_down_fix" => s("staminaConsumptionDownFix", false, false),
        "stamina_consumption_add_fix" => s("staminaConsumptionAddFix", false, false),
        "block_restriction" => s("blockRestriction", true, false),
        "block_add_down" => s("blockAddDown", true, false),
        "block_add_down_fix" => s("blockAddDownFix", false, false),
        "stamina_recover_restriction" => s("staminaRecoverRestriction", true, false),
        "stamina_recover_add" => s("staminaRecoverAdd", false, false),
        "buff_consumption_add" => s("buffConsumptionAdd", true, false),
        "slump" => s("slump", true, false),
        "gimmick_parameter_debuff" => s("parameterDebuff", true, false),
        "card_draw_down" => s("drawDown", true, false),
        "lesson_parameter_multiple" => s("lessonParameterMultiple", false, true),
        "lesson_parameter_multiple_down" => s("lessonMultipleDown", false, true),
        "lesson_buff_multiple" => s("lessonBuffMultiple", false, true),
        "review_multiple" => s("reviewMultiple", false, true),
        "review_count_add" => s("reviewCountAdd", false, false),
        "full_power_lesson_multiple_add" => s("fullPowerLessonAdditive", false, true),
        "concentration_lesson_multiple_add" => s("concentrationLessonAdditive", false, true),
        "full_power_point_add" => s("fullPowerPointAddFix", false, false),
        "enthusiastic_add" => s("enthusiasticAddFix", false, false),
        "lesson_parameter_depend" => s("pride", true, false),
        "lesson_buff_gain_multiple" => s("lessonBuffAdditive", false, true),
        "parameter_buff_gain_multiple" => s("parameterBuffAdditive", false, true),
        "aggressive_gain_multiple" => s("aggressiveAddMultiple", false, true),
        "review_gain_multiple" => s("reviewAdditive", false, true),
        "lesson_buff_gain_fix" => s("lessonBuffAddFix", false, false),
        "aggressive_gain_fix" => s("aggressiveAddFix", false, false),
        "parameter_buff_gain_fix" => s("parameterBuffAddFix", false, false),
        "enthusiastic_gain_permil" => s("enthusiasticMultiple", false, true),
        "full_power_point_gain_permil" => s("fullPowerPointAdditive", false, true),
        _ => None,
    }
}

fn convert_uobs_card(idx: &BenchMasterIndex, raw: &Value) -> Value {
    let id = raw.get("id").and_then(Value::as_str).unwrap_or("");
    let u = raw.get("u").and_then(Value::as_i64).unwrap_or(0) as i32;
    let mut custs = Vec::new();
    if let Some(arr) = raw.get("c").and_then(Value::as_array) {
        for entry in arr {
            if let Some(pair) = entry.as_array() {
                let cid = pair.first().and_then(Value::as_str).unwrap_or("").to_owned();
                let cnt = pair.get(1).and_then(Value::as_i64).unwrap_or(1) as i32;
                if !cid.is_empty() {
                    custs.push((cid, cnt));
                }
            } else if let Some(obj) = entry.as_object() {
                let cid = obj.get("id").and_then(Value::as_str).unwrap_or("").to_owned();
                let cnt = obj
                    .get("customize_count")
                    .or_else(|| obj.get("count"))
                    .and_then(Value::as_i64)
                    .unwrap_or(1) as i32;
                if !cid.is_empty() {
                    custs.push((cid, cnt));
                }
            }
        }
    }
    let (customize_count, grow_ids) = idx.card_grows_for_customizes(&custs);
    let mut dyn_grows = Vec::new();
    if let Some(g_arr) = raw.get("g").and_then(Value::as_array) {
        for g in g_arr {
            if let Some(st) = g.as_str() {
                dyn_grows.push(Value::String(st.to_owned()));
            } else if let Some(st) = g.get("id").and_then(Value::as_str) {
                dyn_grows.push(Value::String(st.to_owned()));
            }
        }
    }
    let row = idx.master.card(id, u);
    let name = if row.is_null() {
        id.to_owned()
    } else {
        let nm = s(&row["name"]);
        if nm.is_empty() { id.to_owned() } else { nm.to_owned() }
    };
    serde_json::json!({
        "id": id,
        "name": name,
        "upgradeCount": u,
        "customizeCount": customize_count,
        "customizeGrowEffectIds": grow_ids,
        "dynamicGrowEffectIds": dyn_grows,
        "fixedDeckOrder": 0,
    })
}

fn build_board_spec(
    idx: &BenchMasterIndex,
    obs: &Value,
    loadout: &Value,
    tracked: &ObsTracker,
) -> (Value, Vec<i32>, HashMap<i32, Value>) {
    let ex = obs.get("exam").unwrap_or(&Value::Null);
    let nm = obs.get("num").unwrap_or(&Value::Null);

    let prod_id = ex
        .get("produce")
        .and_then(Value::as_str)
        .or_else(|| loadout.get("produce_id").and_then(Value::as_str))
        .unwrap_or("produce-008");
    let idol_id = ex
        .get("idol")
        .and_then(Value::as_str)
        .or_else(|| loadout.get("idol_card_id").and_then(Value::as_str))
        .unwrap_or("");
    let idol = idx.idol_by_id.get(idol_id);
    let plan_type = idol
        .and_then(|r| r["planType"].as_str())
        .map(|x| x.strip_prefix("ProducePlanType_").unwrap_or(x).to_owned())
        .unwrap_or_else(|| match ex.get("plan").and_then(Value::as_i64) {
            Some(1) => "Plan1".into(),
            Some(2) => "Plan2".into(),
            Some(3) => "Plan3".into(),
            _ => String::new(),
        });

    let setting_id = idx
        .produce_by_id
        .get(prod_id)
        .and_then(|r| r["examSettingId"].as_str())
        .unwrap_or("p_exam_setting-1");
    let setting_row = idx.setting_by_id.get(setting_id);
    let mut rules_map = Map::new();
    let mut draw_per_turn = 3i32;
    let mut turn_end_rec = 2i32;
    let mut hand_limit = 5i32;
    if let Some(sr) = setting_row {
        if let Some(fields) = sr.as_object() {
            for (k, v) in fields.iter() {
                if let Cell::Number(num) = v {
                    if let Some(i) = num.as_i64() {
                        rules_map.insert(k.to_owned(), Value::from(i));
                    } else if let Some(f) = num.as_f64() {
                        rules_map.insert(k.to_owned(), Value::from(f));
                    }
                } else if let Cell::Bool(bv) = v {
                    rules_map.insert(k.to_owned(), Value::Bool(*bv));
                }
            }
        }
        let d = n(&sr["turnStartDistribute"]);
        if d > 0 { draw_per_turn = d; }
        if !sr["examTurnEndRecoveryStamina"].is_null() {
            turn_end_rec = n(&sr["examTurnEndRecoveryStamina"]);
        }
        let hl = n(&sr["handLimit"]);
        if hl > 0 { hand_limit = hl; }
    }

    let step_str = ex
        .get("step")
        .and_then(Value::as_str)
        .or_else(|| loadout.get("round").and_then(Value::as_str))
        .unwrap_or("mid1");
    let step_enum = round_to_step_enum(step_str);
    let step_sel = loadout.get("step_select_number").and_then(Value::as_i64).map(|x| x as i32);
    let aud = idx.resolve_audition(prod_id, idol_id, step_enum, step_sel);
    let limit_border = aud.map(|r| n(&r["forceEndScore"]).max(0)).unwrap_or(0);
    let gimmick_id = aud.and_then(|r| r["produceExamGimmickEffectGroupId"].as_str()).unwrap_or("");
    let turn_gimmicks = compile_gimmick_group(&idx.master, gimmick_id);

    let turn = ex.get("turn").and_then(Value::as_i64).unwrap_or(1).max(1) as i32;
    let limit_turn = (ex.get("limit").and_then(Value::as_i64).unwrap_or(12) as i32).max(turn);
    let raw_types: Vec<String> = ex
        .get("types")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|v| match v.as_i64().unwrap_or(1) {
                    1 => "vocal".into(),
                    2 => "dance".into(),
                    _ => "visual".into(),
                })
                .collect()
        })
        .unwrap_or_default();
    let mut turn_targets = raw_types.clone();
    let last_t = raw_types.last().cloned().unwrap_or_else(|| "vocal".into());
    while turn_targets.len() < limit_turn as usize {
        turn_targets.push(last_t.clone());
    }
    let p_arr = ex.get("permil").and_then(Value::as_array);
    let b_vo = p_arr.and_then(|a| a.first()).and_then(Value::as_i64).unwrap_or(10000) as i32;
    let b_da = p_arr.and_then(|a| a.get(1)).and_then(Value::as_i64).unwrap_or(10000) as i32;
    let b_vi = p_arr.and_then(|a| a.get(2)).and_then(Value::as_i64).unwrap_or(10000) as i32;
    let turn_permils: Vec<i32> = turn_targets
        .iter()
        .map(|t| match t.as_str() {
            "vocal" => b_vo,
            "dance" => b_da,
            "visual" => b_vi,
            _ => 10000,
        })
        .collect();

    let support_cards: Vec<Value> = loadout
        .get("support_cards")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|raw| {
                    let (sid, permil) = if let Some(st) = raw.as_str() {
                        let (a, b) = st.split_once(':').unwrap_or((st, "0"));
                        (a.to_owned(), b.parse::<i32>().unwrap_or(0))
                    } else {
                        (
                            raw.get("support_card_id").and_then(Value::as_str).unwrap_or("").to_owned(),
                            raw.get("permil").and_then(Value::as_i64).unwrap_or(0) as i32,
                        )
                    };
                    let row = idx.support_by_id.get(&sid);
                    let search_id = row.and_then(|r| r["upgradeProduceCardSearchId"].as_str()).filter(|x| !x.is_empty());
                    let filter = row
                        .and_then(|r| r["produceCardUpgradeLessonParameterType"].as_str())
                        .map(|x| x.strip_prefix("ProduceParameterType_").unwrap_or(x).to_ascii_lowercase())
                        .filter(|x| !x.is_empty() && x != "unknown");
                    serde_json::json!({
                        "supportCardId": sid,
                        "produceCardUpgradePermil": permil,
                        "cardSearchId": search_id,
                        "filterParameterType": filter,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let stance_arr = obs.get("stance").and_then(Value::as_array);
    let stance_type = stance_arr
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .map(stance_id)
        .unwrap_or(0);
    let stance_step = if stance_type != 0 {
        stance_arr.and_then(|a| a.get(1)).and_then(Value::as_i64).unwrap_or(1).max(1) as i32
    } else {
        1
    };

    let mut fpp = 0i32;
    let mut raw_statuses: Vec<Value> = Vec::new();
    let mut param_buff_idx: Option<usize> = None;
    if let Some(st_list) = obs.get("status").and_then(Value::as_array) {
        for st in st_list {
            let Some(name) = st.get(0).and_then(Value::as_str) else { continue; };
            let raw_val = st.get(1).and_then(Value::as_f64).unwrap_or(0.0);
            let raw_turns = st.get(2).and_then(Value::as_i64);
            if name == "full_power_point" {
                fpp += raw_val.round() as i32;
                continue;
            }
            if name == "extra_turn" {
                continue;
            }
            let Some(spec) = status_spec(name) else { continue; };
            let turns = match raw_turns {
                None => 999,
                Some(t) if t < 0 || t > 999 => 999,
                Some(t) => t as i32,
            };
            let val = if spec.permil_float {
                if raw_val.abs() < 50.0 {
                    (raw_val * 1000.0).round() as i32
                } else {
                    raw_val.round() as i32
                }
            } else {
                raw_val.round() as i32
            };
            if spec.kind == "parameterBuff" && turns > 0 {
                if let Some(p_i) = param_buff_idx {
                    if let Some(cur_t) = raw_statuses[p_i].get("turns").and_then(Value::as_i64) {
                        raw_statuses[p_i]["turns"] = Value::from(cur_t as i32 + turns);
                    }
                } else {
                    param_buff_idx = Some(raw_statuses.len());
                    raw_statuses.push(serde_json::json!({
                        "id": "parameterBuff",
                        "kind": "parameterBuff",
                        "value": val.max(1),
                        "turns": turns,
                        "grantedTurn": turn - 1,
                        "turnStartGrant": true,
                    }));
                }
            } else {
                raw_statuses.push(serde_json::json!({
                    "id": spec.kind,
                    "kind": spec.kind,
                    "value": if spec.duration_kind { if val == 0 { 1 } else { val } } else { val },
                    "turns": turns,
                    "grantedTurn": turn - 1,
                    "turnStartGrant": true,
                }));
            }
        }
    }

    let mut active_enchants = Vec::new();
    if let Some(el) = obs.get("ench").and_then(Value::as_array) {
        for row in el {
            let Some(eid) = row.get(0).and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                continue;
            };
            let rem_uses = row.get(1).and_then(Value::as_i64).filter(|&u| u >= 0).map(|u| u as i32);
            let rem_turns = row
                .get(2)
                .and_then(Value::as_i64)
                .filter(|&t| (0..=999).contains(&t))
                .map(|t| t as i32)
                .unwrap_or(0);
            let from_item = eid.contains("pitem")
                || eid.contains("p_item")
                || eid.contains("hif_memory");
            active_enchants.push(serde_json::json!({
                "id": eid,
                "fromItem": from_item,
                "charges": rem_uses,
                "remTurns": rem_turns,
            }));
        }
    }

    let obs_drinks: Vec<String> = obs
        .get("drinks")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
        .unwrap_or_default();
    let mut dedup_ids: Vec<String> = Vec::new();
    let mut obs_slot_to_dedup: Vec<usize> = Vec::with_capacity(obs_drinks.len());
    for did in &obs_drinks {
        let u = if let Some(pos) = dedup_ids.iter().position(|x| x == did) {
            pos
        } else {
            dedup_ids.push(did.clone());
            dedup_ids.len() - 1
        };
        obs_slot_to_dedup.push(u);
    }

    let map_pool = |key: &str| -> Vec<Value> {
        obs.get(key)
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|c| convert_uobs_card(idx, c)).collect())
            .unwrap_or_default()
    };

    let plays = nm.get("plays").and_then(Value::as_i64).unwrap_or(0) as i32;
    let playable = nm.get("playable").and_then(Value::as_i64).unwrap_or(0) as i32;
    let board = serde_json::json!({
        "planType": if plan_type.is_empty() { Value::Null } else { Value::String(plan_type) },
        "rules": Value::Object(rules_map),
        "randomState": 1,
        "limitTurn": limit_turn,
        "limitBorder": limit_border,
        "drawPerTurn": draw_per_turn,
        "playPerTurn": 1,
        "turnEndStaminaRecovery": turn_end_rec,
        "handLimit": hand_limit,
        "stamina": nm.get("stamina").and_then(Value::as_i64).unwrap_or(0) as i32,
        "maxStamina": nm.get("max_stamina").and_then(Value::as_i64).unwrap_or(39) as i32,
        "initialHand": map_pool("hand"),
        "deck": map_pool("deck"),
        "grave": map_pool("grave"),
        "hold": map_pool("hold"),
        "lost": map_pool("lost"),
        "drinks": obs_drinks,
        "supportCards": support_cards,
        "turnTargets": turn_targets,
        "turnPermils": turn_permils,
        "attributePermils": { "vocal": b_vo, "dance": b_da, "visual": b_vi },
        "turnGimmicks": turn_gimmicks,
        "startTurn": turn,
        "skipInitialTurnStart": true,
        "statusEffects": [],
        "stance": { "type": stance_type, "step": stance_step },
        "stanceChangeCount": tracked.stance_change_count,
        "strict": false,
        "block": nm.get("block").and_then(Value::as_i64).unwrap_or(0) as i32,
        "judgeParameter": nm.get("score").and_then(Value::as_i64).unwrap_or(0) as i32,
        "playCount": plays,
        "basePlaysSpent": if plays > 0 && playable == 0 { 1 } else { 0 },
        "totalConsumeStamina": tracked.total_consume_stamina,
        "fullPowerPoint": fpp,
        "fullPowerPointSum": fpp.max(tracked.full_power_point_sum),
        "wantPlayableTotal": plays + playable,
        "rawStatuses": raw_statuses,
        "activeEnchants": active_enchants,
    });

    let mut legal_int = Vec::new();
    let mut seen_int = HashSet::new();
    let mut int_to_obs = HashMap::new();
    if let Some(leg) = obs.get("legal").and_then(Value::as_array) {
        for a in leg {
            let Some(op) = a.get(0).and_then(Value::as_str) else { continue; };
            let code = match op {
                "end" => -1i32,
                "play" => a.get(1).and_then(Value::as_i64).unwrap_or(0) as i32,
                "drink" => {
                    let slot = a.get(1).and_then(Value::as_i64).unwrap_or(0) as usize;
                    let dedup = obs_slot_to_dedup.get(slot).copied().unwrap_or(slot);
                    -2 - (dedup as i32)
                }
                _ => continue,
            };
            if seen_int.insert(code) {
                legal_int.push(code);
                int_to_obs.insert(code, a.clone());
            }
        }
    }
    (board, legal_int, int_to_obs)
}

fn decide_select(idx: &BenchMasterIndex, obs: &Value, legal: &[Value]) -> Value {
    let pool = obs
        .pointer("/select/cards")
        .and_then(Value::as_array)
        .or_else(|| obs.get("hand").and_then(Value::as_array));
    let mut best = legal[0].clone();
    let mut best_score = f64::NEG_INFINITY;
    for a in legal {
        let picks = a.get(1).and_then(Value::as_array);
        let mut sc = picks.map_or(0.0, |p| p.len() as f64 * 0.2);
        if let (Some(picks), Some(pool)) = (picks, pool) {
            for pi in picks {
                let Some(card) = pi.as_u64().and_then(|i| pool.get(i as usize)) else { continue; };
                let cid = card.get("id").and_then(Value::as_str).unwrap_or("");
                let up = card.get("u").and_then(Value::as_i64).unwrap_or(0) as i32;
                let cust = card.get("c").and_then(Value::as_array).map_or(0, Vec::len);
                let row = idx.master.card(cid, up);
                let rarity = s(&row["rarity"]);
                let r_pts = if rarity.contains("Ssr") || rarity.contains("Legend") {
                    4.0
                } else if rarity.contains("Sr") {
                    2.5
                } else if rarity.contains("R") {
                    1.5
                } else {
                    0.5
                };
                let is_trouble = s(&row["category"]).contains("Trouble");
                sc += if is_trouble {
                    -5.0
                } else {
                    r_pts + up as f64 * 1.2 + cust as f64 * 0.8
                };
            }
        }
        if sc > best_score {
            best_score = sc;
            best = a.clone();
        }
    }
    best
}

/// Choose one legal action strictly from `obs` + `loadout` using Rust GNRPA+PIMC.
pub fn decide_action(
    idx: &BenchMasterIndex,
    obs: &Value,
    loadout: &Value,
    tracked: &ObsTracker,
    world_rng: &mut u32,
    cfg: &PimcConfig,
) -> R<Decision> {
    let t0 = Instant::now();
    let legal = obs
        .get("legal")
        .and_then(Value::as_array)
        .ok_or("obs missing legal actions")?;
    if legal.is_empty() {
        return Err("empty obs.legal".into());
    }
    if legal.len() == 1 {
        return Ok(Decision {
            action: legal[0].clone(),
            meta: serde_json::json!({ "mode": "forced" }),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            rollouts: 0,
            early_stop: true,
        });
    }
    if legal[0].get(0).and_then(Value::as_str) == Some("select") {
        let act = decide_select(idx, obs, legal);
        return Ok(Decision {
            action: act,
            meta: serde_json::json!({ "mode": "select-eval", "legal": legal.len() }),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            rollouts: 0,
            early_stop: false,
        });
    }

    let deck_len = obs.get("deck").and_then(Value::as_array).map_or(0, Vec::len);
    let grave_len = obs.get("grave").and_then(Value::as_array).map_or(0, Vec::len);
    let deterministic = deck_len <= 1 && grave_len == 0;
    let w_count = if deterministic { 1 } else { cfg.worlds.max(1) };
    let mut world_seeds = Vec::with_capacity(w_count);
    for _ in 0..w_count {
        let mut s = *world_rng;
        if s == 0 { s = 0x574f_524c; }
        let _ = Engine::next_rand_u32(&mut s, 1);
        *world_rng = s;
        world_seeds.push(s);
    }

    let (board_val, legal_int, int_to_obs) = build_board_spec(idx, obs, loadout, tracked);
    if legal_int.is_empty() {
        return Ok(Decision {
            action: legal[0].clone(),
            meta: serde_json::json!({ "mode": "fallback-empty-legal" }),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            rollouts: 0,
            early_stop: false,
        });
    }

    let req_val = serde_json::json!({
        "board": board_val,
        "worldSeeds": world_seeds,
        "legalActions": legal_int,
        "budgetMs": cfg.budget_ms,
        "threads": cfg.threads,
        "mode": cfg.mode,
        "level": cfg.level,
        "innerIter": cfg.inner_iter,
    });
    let req_bytes = serde_json::to_vec(&req_val).map_err(|e| format!("encode pimc req: {e}"))?;
    let req_cell: Cell =
        serde_json::from_slice(&req_bytes).map_err(|e| format!("decode pimc req: {e}"))?;
    let res_cell = engine_core::search::pimc_search(Arc::clone(&idx.master), req_cell)?;
    let chosen_code = n(&res_cell["action"]);
    let action = int_to_obs
        .get(&chosen_code)
        .cloned()
        .unwrap_or_else(|| legal[0].clone());
    let rollouts = res_cell["rollouts"].as_u64().unwrap_or(0);
    let early_stop = res_cell["earlyStop"].as_bool().unwrap_or(false);
    let meta: Value = serde_json::to_value(&res_cell).unwrap_or(Value::Null);
    Ok(Decision {
        action,
        meta,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        rollouts,
        early_stop,
    })
}
