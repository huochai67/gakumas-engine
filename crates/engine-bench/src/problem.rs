//! `gakumas-bench` problem set loader (`hif-problems.json`, `nia-problems.json`, `hajime-problems.json`),
//! case list loader (`dev.json`, `core.json`), and Master metadata index for audition setup & UIObs conversion.
use crate::policy::visible_charges::ChargeCatalog;
use crate::policy::visible_timers::TimerCatalog;
use engine_core::{arr, data, n, s, Cell, Engine, Master, R};
use engine_corpus::capture::compile_gimmick_group;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchCase {
    pub id: String,
    pub slot: usize,
    pub seed: u32,
    #[serde(default)]
    pub plan: String,
    #[serde(default)]
    pub stage: String,
}

#[derive(Debug, Clone)]
pub struct BenchProblem {
    pub id: String,
    pub name: String,
    pub core: bool,
    pub plan: String,
    pub stage: String,
    pub turns: i32,
    pub seeds: Vec<u32>,
    pub loadout: Value,
    pub raw: Value,
}

pub struct BenchMasterIndex {
    pub master: Arc<Master>,
    pub(crate) visible_timers: TimerCatalog,
    pub(crate) visible_charges: ChargeCatalog,
    pub produce_by_id: HashMap<String, Cell>,
    pub setting_by_id: HashMap<String, Cell>,
    pub idol_by_id: HashMap<String, Cell>,
    pub support_by_id: HashMap<String, Cell>,
    pub mem_by_id: HashMap<String, Cell>,
    pub pskill_by_id: HashMap<String, Cell>,
    pub peffect_by_id: HashMap<String, Cell>,
    pub aud_rows: Vec<Cell>,
    pub npc_count_by_group: HashMap<String, usize>,
    pub cust_by_key: HashMap<String, Vec<String>>,
}

impl BenchMasterIndex {
    pub fn build(master: Arc<Master>) -> Self {
        let index_by_id = |table: &str| -> HashMap<String, Cell> {
            master
                .table(table)
                .iter()
                .filter_map(|r| {
                    let id = s(&r["id"]);
                    (!id.is_empty()).then(|| (id.to_owned(), r.clone()))
                })
                .collect()
        };
        let mut cust_by_key = HashMap::new();
        for r in master.table("ProduceCardCustomize") {
            let id = s(&r["id"]);
            let cnt = n(&r["customizeCount"]);
            let grows: Vec<String> = arr(&r["produceCardGrowEffectIds"])
                .iter()
                .filter_map(|v| v.as_str().filter(|x| !x.is_empty()).map(str::to_owned))
                .collect();
            cust_by_key.insert(format!("{id}#{cnt}"), grows);
        }
        let mut npc_count_by_group: HashMap<String, usize> = HashMap::new();
        for r in master.table("ProduceExamBattleNpcGroup") {
            let gid = s(&r["id"]);
            if !gid.is_empty() {
                *npc_count_by_group.entry(gid.to_owned()).or_insert(0) += 1;
            }
        }
        Self {
            visible_timers: TimerCatalog::new(&master),
            visible_charges: ChargeCatalog::new(&master),
            produce_by_id: index_by_id("Produce"),
            setting_by_id: index_by_id("ExamSetting"),
            idol_by_id: index_by_id("IdolCard"),
            support_by_id: index_by_id("SupportCard"),
            mem_by_id: index_by_id("MemoryAbility"),
            pskill_by_id: index_by_id("ProduceSkill"),
            peffect_by_id: index_by_id("ProduceEffect"),
            aud_rows: master.table("ProduceStepAuditionDifficulty").to_vec(),
            npc_count_by_group,
            cust_by_key,
            master,
        }
    }

    /// Exact NPC rival count for `(prod_id, idol_id, round)` when `ProduceExamBattleNpcGroup`
    /// is present in the loaded Master pack.
    pub fn audition_rival_count(
        &self,
        prod_id: &str,
        idol_id: &str,
        round: &str,
        step_select_number: Option<i32>,
    ) -> Option<usize> {
        if self.npc_count_by_group.is_empty() || prod_id.is_empty() {
            return None;
        }
        let step_type = round_to_step_enum(round);
        let row = self.resolve_audition(prod_id, idol_id, step_type, step_select_number)?;
        let gid = s(&row["produceExamBattleNpcGroupId"]);
        self.npc_count_by_group.get(gid).copied().filter(|&n| n > 0)
    }

    pub fn resolve_audition(&self, prod_id: &str, idol_id: &str, step_type: &str, step_select_number: Option<i32>) -> Option<&Cell> {
        fn pick_best<'a>(cands: &[&'a Cell], step_select_number: Option<i32>) -> Option<&'a Cell> {
            if cands.is_empty() {
                return None;
            }
            if let Some(num) = step_select_number {
                if let Some(&hit) = cands.iter().find(|r| n(&r["number"]) == num) {
                    return Some(hit);
                }
            }
            cands.last().copied()
        }
        // 1. Exact idol-card audition row (`p_step_audition_difficulty-{idol_card_id}`, used by produce-008!)
        if !idol_id.is_empty() {
            let want_idol = format!("p_step_audition_difficulty-{idol_id}");
            let idol_cands: Vec<&Cell> = self
                .aud_rows
                .iter()
                .filter(|r| {
                    s(&r["produceId"]) == prod_id
                        && s(&r["stepType"]) == step_type
                        && s(&r["id"]) == want_idol
                })
                .collect();
            if let Some(hit) = pick_best(&idol_cands, step_select_number) {
                return Some(hit);
            }
        }
        // 2. Character-level audition row (`p_step_audition_difficulty-{char_id}`, used by produce-007 / Hajime / NIA)
        let char_id = self
            .idol_by_id
            .get(idol_id)
            .and_then(|r| r["characterId"].as_str())
            .unwrap_or("shro");
        let want_char = format!("p_step_audition_difficulty-{char_id}");
        let char_cands: Vec<&Cell> = self
            .aud_rows
            .iter()
            .filter(|r| {
                s(&r["produceId"]) == prod_id
                    && s(&r["stepType"]) == step_type
                    && s(&r["id"]) == want_char
            })
            .collect();
        if let Some(hit) = pick_best(&char_cands, step_select_number) {
            return Some(hit);
        }
        self.aud_rows
            .iter()
            .find(|r| s(&r["produceId"]) == prod_id && s(&r["stepType"]) == step_type)
    }

    pub fn card_grows_for_customizes(&self, customizes: &[(String, i32)]) -> (i32, Vec<String>) {
        let mut count = 0i32;
        let mut grows = Vec::new();
        for (cid, cnt) in customizes {
            count += *cnt;
            // The selected tier is a complete variant for this path, not a delta
            // to add on top of all earlier tiers. Distinct paths still stack.
            if let Some(gs) = self.cust_by_key.get(&format!("{cid}#{cnt}")) {
                grows.extend(gs.iter().cloned());
            }
        }
        (count, grows)
    }
}

pub fn round_to_step_enum(round: &str) -> &'static str {
    match round {
        "mid1" | "AUDITION_MID1" => "ProduceStepType_AuditionMid1",
        "mid2" | "AUDITION_MID2" => "ProduceStepType_AuditionMid2",
        "final" | "AUDITION_FINAL" => "ProduceStepType_AuditionFinal",
        _ => "ProduceStepType_AuditionMid1",
    }
}

pub fn round_to_obs_step(round: &str) -> &'static str {
    match round {
        "mid1" => "AUDITION_MID1",
        "mid2" => "AUDITION_MID2",
        "final" => "AUDITION_FINAL",
        _ => "AUDITION_MID1",
    }
}

pub fn load_problems(path: &Path) -> R<Vec<BenchProblem>> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
    let list = if let Some(arr) = val.as_array() {
        arr
    } else if let Some(arr) = val.get("problems").and_then(Value::as_array) {
        arr
    } else {
        return Err(format!("{} must be a JSON array or {{problems:[...]}}", path.display()));
    };
    let mut out = Vec::with_capacity(list.len());
    for item in list {
        let id = item.get("id").and_then(Value::as_str).unwrap_or("").to_owned();
        if id.is_empty() {
            continue;
        }
        let name = item.get("name").and_then(Value::as_str).unwrap_or(&id).to_owned();
        let core = item.get("core").and_then(Value::as_bool).unwrap_or(false);
        let scene = item.get("scene").unwrap_or(&Value::Null);
        let plan = scene.get("plan").and_then(Value::as_str).unwrap_or("?").to_owned();
        let stage = scene.get("stage").and_then(Value::as_str).unwrap_or("?").to_owned();
        let turns = scene
            .get("turns")
            .and_then(Value::as_i64)
            .or_else(|| item.pointer("/archive/meta/turns").and_then(Value::as_i64))
            .unwrap_or(12) as i32;
        let seeds: Vec<u32> = item
            .get("seeds")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect())
            .unwrap_or_default();
        let loadout = item
            .pointer("/archive/loadout")
            .cloned()
            .unwrap_or(Value::Null);
        out.push(BenchProblem {
            id,
            name,
            core,
            plan,
            stage,
            turns,
            seeds,
            loadout,
            raw: item.clone(),
        });
    }
    Ok(out)
}

pub fn load_cases(path: &Path) -> R<Vec<BenchCase>> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("parse cases {}: {e}", path.display()))
}

pub fn generate_cases(problems: &[BenchProblem], core_only: bool, seeds_per_problem: usize) -> Vec<BenchCase> {
    let mut out = Vec::new();
    for p in problems {
        if core_only && !p.core {
            continue;
        }
        for slot in 0..seeds_per_problem {
            let seed = p
                .seeds
                .get(slot)
                .copied()
                .unwrap_or_else(|| deterministic_seed(&p.id, slot));
            out.push(BenchCase {
                id: p.id.clone(),
                slot,
                seed,
                plan: p.plan.clone(),
                stage: p.stage.clone(),
            });
        }
    }
    out
}

fn deterministic_seed(id: &str, slot: usize) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in id.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h ^= (slot as u32).wrapping_mul(0x9e37_79b9);
    if h == 0 { 1 } else { h }
}

pub fn parse_loadout_card(idx: &BenchMasterIndex, raw: &Value) -> Value {
    let (id, upgrade_count, customizes): (String, i32, Vec<(String, i32)>) = if let Some(s_val) = raw.as_str() {
        let mut parts = s_val.split('/');
        let first = parts.next().unwrap_or("");
        let (id, up) = match first.split_once('+') {
            Some((a, b)) => (a.to_owned(), b.parse::<i32>().unwrap_or(0)),
            None => (first.to_owned(), 0),
        };
        let mut custs = Vec::new();
        for seg in parts {
            let (cid, cnt) = match seg.split_once('*') {
                Some((a, b)) => (a.to_owned(), b.parse::<i32>().unwrap_or(1)),
                None => (seg.to_owned(), 1),
            };
            if !cid.is_empty() {
                custs.push((cid, cnt));
            }
        }
        (id, up, custs)
    } else {
        let id = raw
            .get("produce_card_id")
            .or_else(|| raw.get("id"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let up = raw
            .get("current_upgrade_count")
            .or_else(|| raw.get("u"))
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let mut custs = Vec::new();
        if let Some(arr) = raw.get("customizes").or_else(|| raw.get("c")).and_then(Value::as_array) {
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
        (id, up, custs)
    };
    let (customize_count, grow_ids) = idx.card_grows_for_customizes(&customizes);
    let row = idx.master.card(&id, upgrade_count);
    let name = if row.is_null() {
        id.clone()
    } else {
        let nm = s(&row["name"]);
        if nm.is_empty() { id.clone() } else { nm.to_owned() }
    };
    let cust_pairs: Vec<Value> = customizes
        .iter()
        .map(|(cid, cnt)| serde_json::json!([cid, cnt]))
        .collect();
    serde_json::json!({
        "id": id,
        "name": name,
        "upgradeCount": upgrade_count,
        "customizeCount": customize_count,
        "customizeGrowEffectIds": grow_ids,
        "dynamicGrowEffectIds": [],
        "fixedDeckOrder": 0,
        "_benchCustomizes": cust_pairs,
    })
}

fn triple_i32(val: Option<&Value>, def: i32) -> [i32; 3] {
    let Some(v) = val else {
        return [def, def, def];
    };
    if let Some(arr) = v.as_array() {
        return [
            arr.first().and_then(Value::as_i64).unwrap_or(def as i64) as i32,
            arr.get(1).and_then(Value::as_i64).unwrap_or(def as i64) as i32,
            arr.get(2).and_then(Value::as_i64).unwrap_or(def as i64) as i32,
        ];
    }
    [
        v.get("1").and_then(Value::as_i64).unwrap_or(def as i64) as i32,
        v.get("2").and_then(Value::as_i64).unwrap_or(def as i64) as i32,
        v.get("3").and_then(Value::as_i64).unwrap_or(def as i64) as i32,
    ]
}

/// The same prompt must admit the same picks on the judge, a public
/// reconstruction, and a replayed deal. Native callers have no UI menu.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RuleProfile {
    Native,
    Local,
    Hosted,
}

impl RuleProfile {
    pub(crate) fn public(online: bool, obs: &Value) -> Self {
        if online || obs["v"] == "uiobs.v2" { Self::Hosted } else { Self::Local }
    }

    pub(crate) fn apply(self, opts: &mut Value) {
        match self {
            Self::Native => {}
            Self::Local => opts["selectMenuLimit"] = crate::judge::SELECT_MENU_LIMIT.into(),
            Self::Hosted => {
                opts["hostedAudition"] = true.into();
                opts["extendLastTurnTarget"] = true.into();
            }
        }
    }
}

/// Build an initialized `Engine` for a `gakumas-bench` problem & seed (matches `hif-core-worker.cjs`).
pub fn build_problem_engine(idx: &BenchMasterIndex, problem: &BenchProblem, seed: u32) -> R<(Engine, ProblemRuntimeMeta)> {
    build_with_rules(idx, problem, seed, RuleProfile::Native)
}

/// A LocalJudge advertises only the first combinations in its public menu.
/// Use the same bound when pricing a route that will be played by this judge.
pub(crate) fn build_local_judge_engine(
    idx: &BenchMasterIndex, problem: &BenchProblem, seed: u32,
) -> R<(Engine, ProblemRuntimeMeta)> {
    build_with_rules(idx, problem, seed, RuleProfile::Local)
}

fn build_with_rules(
    idx: &BenchMasterIndex, problem: &BenchProblem, seed: u32, rules: RuleProfile,
) -> R<(Engine, ProblemRuntimeMeta)> {
    let lo = &problem.loadout;
    let prod_id = lo.get("produce_id").and_then(Value::as_str).unwrap_or("produce-008");
    let idol_id = lo.get("idol_card_id").and_then(Value::as_str).unwrap_or("");
    let round = lo.get("round").and_then(Value::as_str).unwrap_or("mid1");
    let step_select = lo.get("step_select_number").and_then(Value::as_i64).map(|x| x as i32);

    let idol = idx.idol_by_id.get(idol_id);
    let plan_type = idol
        .and_then(|r| r["planType"].as_str())
        .map(|s| s.strip_prefix("ProducePlanType_").unwrap_or(s).to_owned())
        .unwrap_or_else(|| match problem.plan.as_str() {
            "PLAN1" => "Plan1".into(),
            "PLAN2" => "Plan2".into(),
            "PLAN3" => "Plan3".into(),
            _ => String::new(),
        });
    let plan_num = match plan_type.as_str() {
        "Plan1" => 1,
        "Plan2" => 2,
        "Plan3" => 3,
        _ => 0,
    };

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

    let step_enum = round_to_step_enum(round);
    let aud = idx.resolve_audition(prod_id, idol_id, step_enum, step_select);
    let limit_turn = problem.turns.max(1);
    let limit_border = aud.map(|r| n(&r["forceEndScore"]).max(0)).unwrap_or(0);
    let gimmick_id = aud.and_then(|r| r["produceExamGimmickEffectGroupId"].as_str()).unwrap_or("");
    let turn_gimmicks = compile_gimmick_group(&idx.master, gimmick_id);

    let [p_vo, p_da, p_vi] = triple_i32(lo.get("parameters"), 100);
    let [b_vo, b_da, b_vi] = triple_i32(lo.get("score_bonus_permils"), 10000);

    // Shuffle pre-deck using native xorshift32 (seed, burn 7) + turn schedule via audit_prepare.
    let raw_deck: Vec<Value> = lo
        .get("deck_cards")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(|c| parse_loadout_card(idx, c)).collect())
        .unwrap_or_default();

    let mut rng_state = if seed == 0 { 1 } else { seed };
    for _ in 0..7 {
        let _ = Engine::next_rand_u32(&mut rng_state, 1);
    }
    let deck_orders: Vec<Cell> = vec![data!(0); raw_deck.len()];
    let prep = engine_core::audit_setup::audit_prepare(&data!({
        "limitTurn": limit_turn,
        "seed": seed,
        "randomState": rng_state,
        "deckOrder": Cell::array(deck_orders),
        "weights": { "vocal": p_vo, "dance": p_da, "visual": p_vi },
    }))?;
    let order: Vec<usize> = arr(&prep["order"]).iter().map(|v| n(v) as usize).collect();
    let post_state = prep["randomState"].as_u64().unwrap_or(1) as u32;
    let shuffled: Vec<Value> = order.into_iter().map(|i| raw_deck[i].clone()).collect();
    let turn_targets: Vec<String> = arr(&prep["turnTargets"])
        .iter()
        .map(|v| s(v).to_owned())
        .collect();
    let turn_permils: Vec<i32> = turn_targets
        .iter()
        .map(|t| match t.as_str() {
            "vocal" => b_vo,
            "dance" => b_da,
            "visual" => b_vi,
            _ => 10000,
        })
        .collect();

    // Items, main_item_enchant_ids, lesson_start_enchant_ids, memory_ability_ids
    let mut items: Vec<Value> = Vec::new();
    if let Some(pids) = lo.get("produce_item_ids").and_then(Value::as_array) {
        for pidv in pids {
            let Some(pid) = pidv.as_str() else { continue; };
            let effs: Vec<Value> = idx
                .master
                .item_effects(pid)
                .iter()
                .filter(|e| s(&e["effectType"]).ends_with("ExamStatusEnchant"))
                .filter_map(|e| {
                    let eid = s(&e["produceExamStatusEnchantId"]);
                    (!eid.is_empty()).then(|| serde_json::json!({ "id": eid }))
                })
                .collect();
            if !effs.is_empty() {
                items.push(serde_json::json!({ "id": pid, "effects": effs }));
            }
        }
    }
    for (bucket, field) in [
        ("__main_item__", "main_item_enchant_ids"),
        ("__lesson_start__", "lesson_start_enchant_ids"),
    ] {
        if let Some(eids) = lo.get(field).and_then(Value::as_array) {
            let effs: Vec<Value> = eids
                .iter()
                .filter_map(|v| v.as_str().filter(|x| !x.is_empty()).map(|id| serde_json::json!({ "id": id })))
                .collect();
            if !effs.is_empty() {
                items.push(serde_json::json!({ "id": bucket, "effects": effs }));
            }
        }
    }
    if let Some(mids) = lo.get("memory_ability_ids").and_then(Value::as_array) {
        let mut mem_effs = Vec::new();
        for midv in mids {
            let Some(mid) = midv.as_str() else { continue; };
            let Some(ma) = idx.mem_by_id.get(mid) else { continue; };
            let sk_id = s(&ma["skillId"]);
            let Some(sk) = idx.pskill_by_id.get(sk_id) else { continue; };
            for k in ["produceEffectId1", "produceEffectId2", "produceEffectId3"] {
                let pe_id = s(&sk[k]);
                if pe_id.is_empty() { continue; }
                if let Some(pe) = idx.peffect_by_id.get(pe_id) {
                    let eid = s(&pe["produceExamStatusEnchantId"]);
                    if !eid.is_empty() {
                        mem_effs.push(serde_json::json!({ "id": eid }));
                    }
                }
            }
        }
        if !mem_effs.is_empty() {
            items.push(serde_json::json!({ "id": "__memory__", "effects": mem_effs }));
        }
    }

    let support_cards: Vec<Value> = lo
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

    let stamina = lo.get("starting_stamina").and_then(Value::as_i64).unwrap_or(30) as i32;
    let max_stamina = lo.get("max_stamina").and_then(Value::as_i64).unwrap_or(stamina as i64) as i32;
    let drinks = lo.get("drink_ids").cloned().unwrap_or_else(|| Value::Array(vec![]));

    let research_whitelist = lo
        .get("research_card_ids")
        .cloned()
        .unwrap_or_else(|| Value::Array(vec![]));
    let mut opts = serde_json::json!({
        "planType": if plan_type.is_empty() { Value::Null } else { Value::String(plan_type.clone()) },
        "planIgnoreProduceCardWhiteList": research_whitelist,
        "rules": Value::Object(rules_map),
        "randomState": post_state,
        "limitTurn": limit_turn,
        "limitBorder": limit_border,
        "drawPerTurn": draw_per_turn,
        "playPerTurn": 1,
        "turnEndStaminaRecovery": turn_end_rec,
        "handLimit": hand_limit,
        "stamina": stamina,
        "maxStamina": max_stamina,
        "initialHand": [],
        "deck": shuffled,
        "items": items,
        "drinks": drinks,
        "supportCards": support_cards,
        "turnTargets": turn_targets,
        "turnPermils": turn_permils,
        "attributePermils": { "vocal": b_vo, "dance": b_da, "visual": b_vi },
        "turnGimmicks": turn_gimmicks,
        "startTurn": 1,
        "skipInitialTurnStart": false,
        "strict": true,
    });
    rules.apply(&mut opts);
    let bytes = serde_json::to_vec(&opts).map_err(|e| format!("encode engine opts: {e}"))?;
    let mut engine = Engine::from_json(Arc::clone(&idx.master), &bytes)?;
    engine.fire_opening_audition_entry()?;

    let turn_types_int: Vec<i32> = turn_targets
        .iter()
        .map(|t| match t.as_str() {
            "vocal" => 1,
            "dance" => 2,
            _ => 3,
        })
        .collect();
    let meta = ProblemRuntimeMeta {
        produce_id: prod_id.to_owned(),
        idol_card_id: idol_id.to_owned(),
        plan_num,
        obs_step: round_to_obs_step(round).to_owned(),
        turn_types_int,
        permils: [b_vo, b_da, b_vi],
    };
    Ok((engine, meta))
}

/// Build a pre-entry unshuffled template `Engine` strictly from public `loadout` + Turn-1 `obs`
/// (ZERO access to seed or judge internals). Used by `SeedTracker` to instantiate candidate seeds
/// in microseconds without re-parsing Master JSON.
pub fn build_loadout_template_engine(
    idx: &BenchMasterIndex,
    loadout: &Value,
    obs: &Value,
    online_hosted: bool,
) -> R<(Engine, Vec<Value>, [i32; 3], i32, i32)> {
    let ex = obs.get("exam").unwrap_or(&Value::Null);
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
    let round = loadout
        .get("round")
        .and_then(Value::as_str)
        .or_else(|| ex.get("step").and_then(Value::as_str))
        .unwrap_or("mid1");
    let step_select = loadout.get("step_select_number").and_then(Value::as_i64).map(|x| x as i32);

    let idol = idx.idol_by_id.get(idol_id);
    let plan_type = idol
        .and_then(|r| r["planType"].as_str())
        .map(|s| s.strip_prefix("ProducePlanType_").unwrap_or(s).to_owned())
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

    let step_enum = round_to_step_enum(round);
    let aud = idx.resolve_audition(prod_id, idol_id, step_enum, step_select);
    let limit_turn = ex.get("limit").and_then(Value::as_i64).unwrap_or(12).max(1) as i32;
    let limit_border = aud.map(|r| n(&r["forceEndScore"]).max(0)).unwrap_or(0);
    let gimmick_id = aud.and_then(|r| r["produceExamGimmickEffectGroupId"].as_str()).unwrap_or("");
    let turn_gimmicks = compile_gimmick_group(&idx.master, gimmick_id);

    let params = triple_i32(loadout.get("parameters"), 100);
    let p_arr = ex.get("permil").and_then(Value::as_array);
    let [def_vo, def_da, def_vi] = triple_i32(loadout.get("score_bonus_permils"), 10000);
    let b_vo = p_arr.and_then(|a| a.first()).and_then(Value::as_i64).map(|x| x as i32).unwrap_or(def_vo);
    let b_da = p_arr.and_then(|a| a.get(1)).and_then(Value::as_i64).map(|x| x as i32).unwrap_or(def_da);
    let b_vi = p_arr.and_then(|a| a.get(2)).and_then(Value::as_i64).map(|x| x as i32).unwrap_or(def_vi);

    let raw_deck: Vec<Value> = loadout
        .get("deck_cards")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(|c| parse_loadout_card(idx, c)).collect())
        .unwrap_or_default();

    let turn_targets: Vec<String> = ex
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
    let turn_permils: Vec<i32> = turn_targets
        .iter()
        .map(|t| match t.as_str() {
            "vocal" => b_vo,
            "dance" => b_da,
            "visual" => b_vi,
            _ => 10000,
        })
        .collect();

    // Hosted registers the main item first; LocalJudge registers it after the
    // produce items. Order matters when one effect creates cards and another grows them.
    let mut items = Vec::new();
    let mut main_item = loadout.get("main_item_enchant_ids").and_then(Value::as_array).and_then(|eids| {
        let effs: Vec<Value> = eids
            .iter()
            .filter_map(|v| v.as_str().filter(|x| !x.is_empty()).map(|id| serde_json::json!({ "id": id })))
            .collect();
        (!effs.is_empty()).then(|| serde_json::json!({ "id": "__main_item__", "effects": effs }))
    });
    let rules = RuleProfile::public(online_hosted, obs);
    if rules == RuleProfile::Hosted { items.extend(main_item.take()); }
    if let Some(pids) = loadout.get("produce_item_ids").and_then(Value::as_array) {
        for pidv in pids {
            let Some(pid) = pidv.as_str() else { continue; };
            let effs: Vec<Value> = idx
                .master
                .item_effects(pid)
                .into_iter()
                .filter_map(|e| {
                    if !s(&e["effectType"]).ends_with("ExamStatusEnchant") {
                        return None;
                    }
                    let eid = s(&e["produceExamStatusEnchantId"]);
                    (!eid.is_empty()).then(|| serde_json::json!({ "id": eid }))
                })
                .collect();
            if !effs.is_empty() {
                items.push(serde_json::json!({ "id": pid, "effects": effs }));
            }
        }
    }
    items.extend(main_item);
    if let Some(eids) = loadout.get("lesson_start_enchant_ids").and_then(Value::as_array) {
        let effs: Vec<Value> = eids
            .iter()
            .filter_map(|v| v.as_str().filter(|x| !x.is_empty()).map(|id| serde_json::json!({ "id": id })))
            .collect();
        if !effs.is_empty() {
            items.push(serde_json::json!({ "id": "__lesson_start__", "effects": effs }));
        }
    }
    if let Some(mids) = loadout.get("memory_ability_ids").and_then(Value::as_array) {
        let mut mem_effs = Vec::new();
        for midv in mids {
            let Some(mid) = midv.as_str() else { continue; };
            let Some(ma) = idx.mem_by_id.get(mid) else { continue; };
            let sk_id = s(&ma["skillId"]);
            let Some(sk) = idx.pskill_by_id.get(sk_id) else { continue; };
            for k in ["produceEffectId1", "produceEffectId2", "produceEffectId3"] {
                let pe_id = s(&sk[k]);
                if pe_id.is_empty() { continue; }
                if let Some(pe) = idx.peffect_by_id.get(pe_id) {
                    let eid = s(&pe["produceExamStatusEnchantId"]);
                    if !eid.is_empty() {
                        mem_effs.push(serde_json::json!({ "id": eid }));
                    }
                }
            }
        }
        if !mem_effs.is_empty() {
            items.push(serde_json::json!({ "id": "__memory__", "effects": mem_effs }));
        }
    }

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

    let stamina = loadout.get("starting_stamina").and_then(Value::as_i64).unwrap_or(30) as i32;
    let max_stamina = loadout.get("max_stamina").and_then(Value::as_i64).unwrap_or(stamina as i64) as i32;
    let drinks = loadout.get("drink_ids").cloned().unwrap_or_else(|| Value::Array(vec![]));

    let research_whitelist = loadout
        .get("research_card_ids")
        .cloned()
        .unwrap_or_else(|| Value::Array(vec![]));
    let mut opts = serde_json::json!({
        "planType": if plan_type.is_empty() { Value::Null } else { Value::String(plan_type) },
        "planIgnoreProduceCardWhiteList": research_whitelist,
        "rules": Value::Object(rules_map),
        "randomState": 1,
        "limitTurn": limit_turn,
        "limitBorder": limit_border,
        "drawPerTurn": draw_per_turn,
        "playPerTurn": 1,
        "turnEndStaminaRecovery": turn_end_rec,
        "handLimit": hand_limit,
        "stamina": stamina,
        "maxStamina": max_stamina,
        "initialHand": [],
        "deck": raw_deck,
        "items": items,
        "drinks": drinks,
        "supportCards": support_cards,
        "turnTargets": turn_targets,
        "turnPermils": turn_permils,
        "attributePermils": { "vocal": b_vo, "dance": b_da, "visual": b_vi },
        "turnGimmicks": turn_gimmicks,
        "startTurn": 1,
        "skipInitialTurnStart": false,
        "strict": true,
    });
    rules.apply(&mut opts);
    let bytes = serde_json::to_vec(&opts).map_err(|e| format!("encode template opts: {e}"))?;
    let engine = Engine::from_json(Arc::clone(&idx.master), &bytes)?;
    Ok((engine, raw_deck, params, limit_turn, draw_per_turn))
}

#[derive(Debug, Clone)]
pub struct ProblemRuntimeMeta {
    pub produce_id: String,
    pub idol_card_id: String,
    pub plan_num: i32,
    pub obs_step: String,
    pub turn_types_int: Vec<i32>,
    pub permils: [i32; 3],
}
