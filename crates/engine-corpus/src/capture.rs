//! Capture parsing, strict evidence validation, opening extraction, and replay preparation.
use crate::audit_json::CheckpointFields;
use crate::history::{decode_history_actions, HistoryAction};
use crate::pack::CaptureBundle;
use engine_core::{arr, b, data, n, refs, s, Cell, Master, R};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

const POOLS: [&str; 5] = ["hand", "deck", "grave", "lost", "hold"];
const REPLAY_SCALARS: [&str; 14] = [
    "currentTurn",
    "randomState",
    "block",
    "stamina",
    "judgeParameter",
    "judgeParameterVocal",
    "judgeParameterDance",
    "judgeParameterVisual",
    "review",
    "concentration",
    "enthusiastic",
    "fullPowerPoint",
    "fullPowerPointSum",
    "playableValueAdd",
];

#[derive(Debug, Clone)]
pub struct ExamRecord {
    pub exam_id: Option<String>,
    pub identity_native: bool,
    pub input: Value,
    pub exam: Value,
    pub result: Option<Value>,
    pub result_source_exam_id: Option<String>,
    pub logs: Vec<Value>,
    pub checkpoints: Vec<Value>,
    pub setup_by_seq: HashMap<String, Value>,
    pub setup_states: Vec<u32>,
    pub setup_state_conflict: bool,
}

#[derive(Debug, Clone)]
pub struct PlayHint {
    pub id: String,
    pub guid: String,
    pub upgrade_count: i32,
    pub customize_count: i32,
    pub fixed_deck_order: i32,
    pub customize_grows: Option<Vec<String>>,
    pub play_command_type: String,
}

#[derive(Debug, Clone)]
pub struct TurnActionLog {
    pub turn: i32,
    pub bonus_permil: i32,
    pub plays: Vec<PlayEntry>,
    pub drinks: Vec<DrinkEntry>,
    pub turn_start_move_targets: Vec<MoveTarget>,
    pub play_move_targets: Vec<Vec<MoveTarget>>,
}

#[derive(Debug, Clone)]
pub struct PlayEntry {
    pub id: String,
    pub upgrade: Option<i32>,
    pub move_targets: Vec<MoveTarget>,
}

#[derive(Debug, Clone)]
pub struct DrinkEntry {
    pub before_card_index: usize,
    pub drink_id: String,
    pub move_targets: Vec<MoveTarget>,
}

#[derive(Debug, Clone)]
pub struct MoveTarget {
    pub id: String,
    pub subscription: i32,
}

pub fn parse_events_jsonl(bytes: &[u8]) -> R<Vec<Value>> {
    parse_lines(bytes, serde_json::from_str)
}

pub(crate) fn parse_lines<'a>(
    bytes: &'a [u8], mut parse: impl FnMut(&'a str) -> serde_json::Result<Value>,
) -> R<Vec<Value>> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("events.jsonl utf-8: {e}"))?;
    let mut events = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v = parse(trimmed)
            .map_err(|e| format!("events.jsonl line {}: {e}", idx + 1))?;
        events.push(v);
    }
    Ok(events)
}

fn explicit_identity(v: &Value) -> bool {
    v.as_object()
        .is_some_and(|m| m.contains_key("examId") || m.contains_key("sequenceId"))
}

fn str_field<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

fn opt_str<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str).filter(|s| !s.is_empty())
}

fn i32_field(v: &Value, key: &str) -> i32 {
    v.get(key).and_then(Value::as_i64).unwrap_or(0) as i32
}

fn opt_i64(v: &Value, key: &str) -> Option<i64> {
    v.get(key).and_then(Value::as_i64)
}

fn u32_field(v: &Value, key: &str) -> u32 {
    v.get(key).and_then(Value::as_u64).unwrap_or(0) as u32
}

pub fn exams_of(events: &[Value]) -> Vec<ExamRecord> {
    collect_exams(events, Value::clone)
}

pub(crate) fn take_exams(events: Vec<Value>) -> Vec<ExamRecord> {
    collect_exams(events, |event| event)
}

fn collect_exams<E, I>(events: E, own: impl Fn(I) -> Value) -> Vec<ExamRecord>
where
    E: AsRef<[Value]> + IntoIterator<Item = I>,
    I: std::borrow::Borrow<Value>,
{
    let mut rows: Vec<ExamRecord> = Vec::new();
    let mut key_to_idx: HashMap<String, usize> = HashMap::new();
    let mut by_exam_id: HashMap<String, usize> = HashMap::new();
    let mut by_seq_id: HashMap<String, Option<usize>> = HashMap::new();

    for ev in events.as_ref() {
        if str_field(ev, "kind") != "examInput" {
            continue;
        }
        let ex = ev.get("exam").cloned().unwrap_or(Value::Null);
        let explicit = explicit_identity(ev);
        let exam_id = opt_str(ev, "examId").map(str::to_owned);
        let key = if explicit {
            if let Some(id) = &exam_id {
                format!("id:{id}")
            } else {
                format!("unresolved:{}", i32_field(ev, "seq"))
            }
        } else {
            format!("legacy:{}|{}", str_field(&ex, "characterId"), u32_field(&ex, "seed"))
        };
        if !key_to_idx.contains_key(&key) {
            let idx = rows.len();
            key_to_idx.insert(key, idx);
            if let Some(id) = &exam_id {
                by_exam_id.insert(id.clone(), idx);
            }
            rows.push(ExamRecord {
                exam_id,
                identity_native: explicit,
                input: ev.clone(),
                exam: ex,
                result: None,
                result_source_exam_id: None,
                logs: Vec::new(),
                checkpoints: Vec::new(),
                setup_by_seq: HashMap::new(),
                setup_states: Vec::new(),
                setup_state_conflict: false,
            });
        }
    }

    for ev in events.as_ref() {
        if str_field(ev, "kind") != "setUpExam" {
            continue;
        }
        let idx = if explicit_identity(ev) {
            opt_str(ev, "examId").and_then(|id| by_exam_id.get(id).copied())
        } else {
            let ch = str_field(ev, "characterId");
            let lt = i32_field(ev, "limitTurn");
            let sd = u32_field(ev, "seed");
            rows.iter().position(|r| {
                !r.identity_native
                    && str_field(&r.exam, "characterId") == ch
                    && i32_field(&r.exam, "limitTurn") == lt
                    && u32_field(&r.exam, "seed") == sd
            })
        };
        let Some(idx) = idx else {
            continue;
        };
        if let Some(state) = ev.get("randomStateSeq").and_then(Value::as_u64) {
            let st = state as u32;
            if !rows[idx].setup_states.contains(&st) {
                rows[idx].setup_states.push(st);
            }
        }
        if let Some(seq_id) = opt_str(ev, "sequenceId") {
            match by_seq_id.get(seq_id) {
                Some(Some(prev)) if *prev != idx => {
                    by_seq_id.insert(seq_id.to_owned(), None);
                    continue;
                }
                Some(None) => continue,
                _ => {
                    by_seq_id.insert(seq_id.to_owned(), Some(idx));
                }
            }
            rows[idx]
                .setup_by_seq
                .entry(seq_id.to_owned())
                .or_insert_with(|| ev.clone());
        }
    }

    for row in &mut rows {
        row.setup_state_conflict = row.setup_states.len() > 1;
        if let Some(&st) = row.setup_states.first() {
            if let Some(obj) = row.exam.as_object_mut() {
                obj.insert("randomStateSeq".to_owned(), Value::from(st));
            }
        }
    }

    let native_row = |ev: &Value,
                      by_exam_id: &HashMap<String, usize>,
                      by_seq_id: &HashMap<String, Option<usize>>|
     -> Option<usize> {
        let e_id = opt_str(ev, "examId");
        let s_id = opt_str(ev, "sequenceId");
        let by_i = e_id.and_then(|id| by_exam_id.get(id).copied());
        let by_s = s_id.and_then(|id| by_seq_id.get(id).copied().flatten());
        if (e_id.is_some() && by_i.is_none()) || (s_id.is_some() && by_s.is_none()) {
            return None;
        }
        if let (Some(a), Some(b)) = (by_i, by_s) {
            if a != b {
                return None;
            }
        }
        by_i.or(by_s)
    };

    for event in events {
        let ev = event.borrow();
        match str_field(ev, "kind") {
            "examCheckpoint" => {
                if let Some(idx) = native_row(ev, &by_exam_id, &by_seq_id) {
                    rows[idx].checkpoints.push(own(event));
                }
            }
            "battleResults" => {
                if let Some(matches) = ev.get("matches").and_then(Value::as_array) {
                    for m in matches {
                        for key in ["userCharacters", "rivalCharacters"] {
                            let Some(chars) = m.get(key).and_then(Value::as_array) else {
                                continue;
                            };
                            for res in chars {
                                if !res.is_object() {
                                    continue;
                                }
                                let has_native = opt_str(res, "examId").is_some()
                                    || opt_str(res, "sequenceId").is_some()
                                    || res.get("identityCaptured") == Some(&Value::Bool(false));
                                if has_native {
                                    if let Some(idx) = native_row(res, &by_exam_id, &by_seq_id) {
                                        rows[idx].result = Some(res.clone());
                                        rows[idx].result_source_exam_id = opt_str(res, "examId")
                                            .map(str::to_owned)
                                            .or_else(|| rows[idx].exam_id.clone());
                                    }
                                } else {
                                    let seed = u32_field(res, "seed");
                                    let ch = opt_str(res, "characterId");
                                    let cands: Vec<usize> = rows
                                        .iter()
                                        .enumerate()
                                        .filter(|(_, r)| {
                                            u32_field(&r.exam, "seed") == seed
                                                && ch.is_none_or(|c| {
                                                    str_field(&r.exam, "characterId") == c
                                                })
                                        })
                                        .map(|(i, _)| i)
                                        .collect();
                                    if cands.len() == 1 {
                                        let idx = cands[0];
                                        rows[idx].result = Some(res.clone());
                                        rows[idx].result_source_exam_id = rows[idx].exam_id.clone();
                                    }
                                }
                            }
                        }
                    }
                }
            }
            "battleLog" => {
                if explicit_identity(ev) {
                    if let Some(idx) = native_row(ev, &by_exam_id, &by_seq_id) {
                        rows[idx].logs.push(own(event));
                    }
                }
            }
            _ => {}
        }
    }

    link_native_replay_results(&mut rows);
    rows
}

fn replay_equivalent_key(row: &ExamRecord) -> Option<String> {
    if !row.identity_native || row.setup_state_conflict || row.setup_states.len() != 1 {
        return None;
    }
    let e = &row.exam;
    let p = row.input.get("player").unwrap_or(&Value::Null);
    let deck: Vec<Value> = e
        .get("deck")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|c| {
                    serde_json::json!([
                        str_field(c, "id"),
                        i32_field(c, "upgradeCount"),
                        i32_field(c, "customizeCount"),
                        i32_field(c, "fixedDeckOrder"),
                        c.get("customizePath").cloned().unwrap_or(Value::Null),
                        c.get("customizeGrowEffectIds")
                            .filter(|v| v.is_array())
                            .cloned()
                            .unwrap_or(Value::Null),
                        c.get("dynamicGrowEffectIds")
                            .filter(|v| v.is_array())
                            .cloned()
                            .unwrap_or(Value::Null),
                    ])
                })
                .collect()
        })
        .unwrap_or_default();
    let tuple = serde_json::json!([
        row.setup_states[0],
        u32_field(e, "seed"),
        str_field(e, "examType"),
        str_field(e, "settingId"),
        str_field(e, "gimmickId"),
        i32_field(e, "limitTurn"),
        i32_field(e, "clearBorder"),
        i32_field(e, "originClearBorder"),
        i32_field(e, "limitBorder"),
        i32_field(e, "produceTargetParameter"),
        i32_field(e, "startJudgeParameter"),
        i32_field(e, "vocalBonusPermil"),
        i32_field(e, "danceBonusPermil"),
        i32_field(e, "visualBonusPermil"),
        i32_field(e, "vocalConfigParameter"),
        i32_field(e, "danceConfigParameter"),
        i32_field(e, "visualConfigParameter"),
        str_field(e, "stepType"),
        str_field(e, "characterId"),
        str_field(e, "idolCardId"),
        str_field(e, "planType"),
        i32_field(e, "stamina"),
        i32_field(e, "maxStamina"),
        i32_field(e, "block"),
        i32_field(e, "deckCount"),
        u32_field(p, "seed"),
        str_field(p, "characterId"),
        str_field(p, "idolCardId"),
        str_field(p, "idolCardSkinId"),
        str_field(p, "planType"),
        str_field(p, "mainEffectType"),
        str_field(p, "displayMainEffectType"),
        str_field(p, "potentialRank"),
        str_field(p, "levelLimitRank"),
        p.get("isPrimaStella").and_then(Value::as_bool).unwrap_or(false),
        i32_field(p, "vocalBonusPermil"),
        i32_field(p, "danceBonusPermil"),
        i32_field(p, "visualBonusPermil"),
        deck,
    ]);
    serde_json::to_string(&tuple).ok()
}

fn link_native_replay_results(rows: &mut [ExamRecord]) {
    if rows.len() < 2 {
        return;
    }
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, row) in rows.iter().enumerate() {
        if let Some(k) = replay_equivalent_key(row) {
            groups.entry(k).or_default().push(i);
        }
    }
    for group in groups.values() {
        if group.len() != 2 {
            continue;
        }
        let sources: Vec<usize> = group
            .iter()
            .copied()
            .filter(|&i| rows[i].result.is_some() && rows[i].logs.is_empty())
            .collect();
        let targets: Vec<usize> = group
            .iter()
            .copied()
            .filter(|&i| rows[i].result.is_none() && !rows[i].logs.is_empty())
            .collect();
        if sources.len() == 1 && targets.len() == 1 {
            let src = sources[0];
            let dst = targets[0];
            rows[dst].result = rows[src].result.clone();
            rows[dst].result_source_exam_id = rows[src]
                .result_source_exam_id
                .clone()
                .or_else(|| rows[src].exam_id.clone());
        }
    }
}

fn log_richness(log: &Value) -> (usize, usize, usize, usize) {
    let cells = log.get("cells").and_then(Value::as_array);
    let cell_len = cells.map_or(0, Vec::len);
    let mut plays = 0usize;
    let mut details = 0usize;
    if let Some(cs) = cells {
        for c in cs {
            plays += c
                .get("playCardList")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            if let Some(ds) = c.get("details").and_then(Value::as_array) {
                for d in ds {
                    details += d
                        .get("lines")
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len);
                }
            }
        }
    }
    let bytes = serde_json::to_string(log).map_or(0, |s| s.len());
    (cell_len, plays, details, bytes)
}

pub fn collapse_battle_logs(logs: &[Value]) -> Vec<Value> {
    selected_battle_logs(logs).into_iter().cloned().collect()
}

pub(crate) fn selected_battle_logs(logs: &[Value]) -> Vec<&Value> {
    if logs.len() < 2 {
        return logs.iter().collect();
    }
    let mut groups: HashMap<String, (usize, &Value, (usize, usize, usize, usize))> = HashMap::new();
    for (idx, log) in logs.iter().enumerate() {
        let key = if let Some(s) = opt_str(log, "sequenceId") {
            format!("sequence:{s}")
        } else if let Some(e) = opt_str(log, "examId") {
            format!("exam:{e}")
        } else {
            format!("event:{idx}")
        };
        let rich = log_richness(log);
        match groups.get(&key) {
            None => {
                groups.insert(key, (idx, log, rich));
            }
            Some((_, prev, prev_rich)) => {
                let replace = rich > *prev_rich
                    || (rich == *prev_rich && i32_field(log, "seq") > i32_field(prev, "seq"));
                if replace {
                    groups.insert(key, (idx, log, rich));
                }
            }
        }
    }
    let mut out: Vec<_> = groups.into_values().collect();
    out.sort_by_key(|(idx, _, _)| *idx);
    out.into_iter().map(|(_, log, _)| log).collect()
}

pub fn replay_stance(ty: Option<&str>, step: Option<i64>) -> Option<(i32, i32)> {
    let text = ty?.to_ascii_lowercase();
    let kind = if text.contains("overpreservation") || text.contains("over_preservation") {
        4
    } else if text.contains("fullpower") || text.contains("full_power") {
        3
    } else if text.contains("concentration") {
        1
    } else if text.contains("preservation") {
        2
    } else if text == "unknown" || text.contains("none") || text.ends_with("_0") {
        0
    } else {
        return None;
    };
    let s = step.unwrap_or(1).max(1) as i32;
    Some((kind, s))
}

fn engine_deck_card(c: &Value, fallback: Option<&Value>) -> Value {
    let up = opt_i64(c, "upgradeCount")
        .or_else(|| opt_i64(c, "upgrade"))
        .unwrap_or(0) as i32;
    let cust = opt_i64(c, "customizeCount").unwrap_or(0) as i32;
    let fixed = opt_i64(c, "fixedDeckOrder").unwrap_or(0) as i32;
    let pick_arr = |field: &str| -> Option<Value> {
        let a = c.get(field).and_then(Value::as_array);
        let fb = fallback.and_then(|f| f.get(field)).and_then(Value::as_array);
        if let Some(arr) = a {
            if !arr.is_empty() || fb.is_none() {
                return Some(Value::Array(arr.clone()));
            }
        }
        fb.map(|arr| Value::Array(arr.clone()))
    };
    let mut map = Map::new();
    map.insert("id".into(), Value::String(str_field(c, "id").to_owned()));
    map.insert("upgradeCount".into(), Value::from(up));
    map.insert("customizeCount".into(), Value::from(cust));
    map.insert("fixedDeckOrder".into(), Value::from(fixed));
    if let Some(g) = opt_str(c, "guid") {
        map.insert("guid".into(), Value::String(g.to_owned()));
    }
    if let Some(p) = c
        .get("customizePath")
        .filter(|v| !v.is_null())
        .or_else(|| fallback.and_then(|f| f.get("customizePath")).filter(|v| !v.is_null()))
    {
        map.insert("customizePath".into(), p.clone());
    }
    if let Some(g) = pick_arr("customizeGrowEffectIds") {
        map.insert("customizeGrowEffectIds".into(), g);
    }
    if let Some(g) = pick_arr("dynamicGrowEffectIds") {
        map.insert("dynamicGrowEffectIds".into(), g);
    }
    if let Some(eg) = c.get("effectGroupIdList").filter(|v| v.is_array()) {
        map.insert("effectGroupIdList".into(), eg.clone());
    }
    Value::Object(map)
}

fn card_instance_key(c: &Value) -> String {
    format!(
        "{}|{}|{}|{}",
        str_field(c, "guid"),
        str_field(c, "id"),
        i32_field(c, "upgradeCount"),
        i32_field(c, "fixedDeckOrder")
    )
}

fn card_base_key(c: &Value) -> String {
    format!(
        "{}|{}|{}|{}",
        str_field(c, "id"),
        i32_field(c, "upgradeCount"),
        i32_field(c, "customizeCount"),
        i32_field(c, "fixedDeckOrder")
    )
}

pub fn post_pop_play_states(exam: &ExamRecord, sequence_id: &str) -> HashMap<String, Value> {
    let mut cps: Vec<&Value> = exam
        .checkpoints
        .iter()
        .filter(|c| {
            str_field(c, "sequenceId") == sequence_id
                && str_field(c, "phase") == "play-command-post-pop"
                && matches!(
                    str_field(c, "statePhase"),
                    "Main" | "MainStart" | "TurnStartDraw" | "TurnStartAfter" | "TurnEnd"
                )
                && !str_field(c, "commandType").is_empty()
                && i32_field(c, "currentTurn") > 0
        })
        .collect();
    cps.sort_by_key(|c| i32_field(c, "seq"));

    let mut out = HashMap::new();
    let mut ordinal_by_turn: HashMap<i32, usize> = HashMap::new();
    for i in 0..cps.len() {
        let first = cps[i];
        if !matches!(str_field(first, "commandType"), "UseHand" | "UsePool") {
            continue;
        }
        let mut end = i + 1;
        while end < cps.len()
            && !matches!(str_field(cps[end], "commandType"), "UseHand" | "UsePool")
        {
            end += 1;
        }
        let turn = i32_field(first, "currentTurn");
        let card_id = first
            .get("commandCard")
            .and_then(|cc| opt_str(cc, "id"));
        let card_guid = first
            .get("commandCard")
            .and_then(|cc| opt_str(cc, "guid"));
        let cands: Vec<&Value> = cps[i + 1..end]
            .iter()
            .copied()
            .filter(|c| {
                i32_field(c, "currentTurn") == turn
                    && card_id.is_none_or(|id| {
                        c.get("commandCard")
                            .is_some_and(|cc| str_field(cc, "id") == id)
                    })
                    && card_guid.is_none_or(|g| {
                        c.get("commandCard")
                            .is_some_and(|cc| str_field(cc, "guid") == g)
                    })
            })
            .collect();
        let ord = *ordinal_by_turn.entry(turn).or_insert(0);
        *ordinal_by_turn.get_mut(&turn).unwrap() += 1;
        if let Some(&fin) = cands.last() {
            let mut val = fin.clone();
            if str_field(fin, "commandType") == "PlayEffect" {
                let pe_count = cands
                    .iter()
                    .filter(|c| str_field(c, "commandType") == "PlayEffect")
                    .count();
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("playEffectIndex".into(), Value::from(pe_count - 1));
                }
            }
            out.insert(format!("{turn}:{ord}"), val);
        }
    }
    out
}

pub fn checkpoint_play_hints(exam: &ExamRecord, sequence_id: &str) -> HashMap<String, PlayHint> {
    let mut cps: Vec<&Value> = exam
        .checkpoints
        .iter()
        .filter(|c| {
            str_field(c, "sequenceId") == sequence_id
                && str_field(c, "phase") == "command-consumed-callback-pre-pop"
                && matches!(str_field(c, "commandType"), "UseHand" | "UsePool")
                && i32_field(c, "currentTurn") > 0
        })
        .collect();
    cps.sort_by_key(|c| i32_field(c, "seq"));

    let mut out = HashMap::new();
    let mut ordinal_by_turn: HashMap<i32, usize> = HashMap::new();
    for cp in cps {
        let turn = i32_field(cp, "currentTurn");
        let ord = *ordinal_by_turn.entry(turn).or_insert(0);
        *ordinal_by_turn.get_mut(&turn).unwrap() += 1;
        if let Some(cc) = cp.get("commandCard").filter(|v| v.is_object()) {
            let grows = cc
                .get("customizeGrowEffectIds")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                });
            out.insert(
                format!("{turn}:{ord}"),
                PlayHint {
                    id: str_field(cc, "id").to_owned(),
                    guid: str_field(cc, "guid").to_owned(),
                    upgrade_count: i32_field(cc, "upgradeCount"),
                    customize_count: i32_field(cc, "customizeCount"),
                    fixed_deck_order: i32_field(cc, "fixedDeckOrder"),
                    customize_grows: grows,
                    play_command_type: str_field(cp, "commandType").to_owned(),
                },
            );
        }
    }
    out
}

pub fn initial_used_support_cards(exam: &ExamRecord, sequence_id: &str) -> Vec<String> {
    let start_seq = exam
        .checkpoints
        .iter()
        .find(|c| {
            str_field(c, "sequenceId") == sequence_id
                && str_field(c, "statePhase") == "MainStart"
                && i32_field(c, "currentTurn") == 1
        })
        .and_then(|c| opt_i64(c, "seq"));
    let Some(start_seq) = start_seq else {
        return Vec::new();
    };
    let mut ids = Vec::new();
    let mut seen = HashSet::new();
    for c in &exam.checkpoints {
        if str_field(c, "sequenceId") != sequence_id
            || i32_field(c, "currentTurn") != 1
            || str_field(c, "commandType") != "SupportCardUpgrade"
        {
            continue;
        }
        if opt_i64(c, "seq").is_some_and(|sq| sq > start_seq) {
            continue;
        }
        if let Some(arr) = c.get("supportCardIds").and_then(Value::as_array) {
            for v in arr {
                if let Some(id) = v.as_str().filter(|s| !s.is_empty()) {
                    if seen.insert(id.to_owned()) {
                        ids.push(id.to_owned());
                    }
                }
            }
        }
    }
    ids
}

pub fn native_created_identity_input(exam: &ExamRecord, sequence_id: &str) -> R<Vec<Value>> {
    native_created_with(exam, sequence_id, &CheckpointFields::PLAIN)
}

pub(crate) fn native_created_with(
    exam: &ExamRecord, sequence_id: &str, fields: &CheckpointFields,
) -> R<Vec<Value>> {
    let mut source = HashSet::new();
    if let Some(deck) = exam.exam.get("deck").and_then(Value::as_array) {
        for c in deck {
            if let Some(g) = opt_str(c, "guid") {
                source.insert(g);
            }
        }
    }
    let mut cps: Vec<&Value> = exam
        .checkpoints
        .iter()
        .filter(|c| str_field(c, "sequenceId") == sequence_id)
        .collect();
    cps.sort_by_key(|c| i32_field(c, "seq"));

    let start = cps
        .iter()
        .copied()
        .find(|c| str_field(c, "statePhase") == "MainStart" && i32_field(c, "currentTurn") == 1);
    let start_seq = start.and_then(|c| opt_i64(c, "seq")).unwrap_or(-1);
    if let Some(st) = start {
        for pool in POOLS {
            if let Some(cards) = fields.get(st, pool).and_then(Value::as_array) {
                for c in cards {
                    if let Some(g) = opt_str(c, "guid") {
                        source.insert(g);
                    }
                }
            }
        }
    }

    let mut seen = HashMap::new();
    let mut created = Vec::new();
    let mut previous: [Option<&Value>; POOLS.len()] = [None; POOLS.len()];
    for cp in cps {
        let seq = opt_i64(cp, "seq").unwrap_or(-1);
        if seq <= start_seq {
            continue;
        }
        for (i, pool) in POOLS.iter().enumerate() {
            let Some(value) = fields.get(cp, pool) else { continue };
            // Membership and identity were already checked at this pool's first observation.
            if previous[i].is_some_and(|prior| std::ptr::eq(prior, value)) {
                continue;
            }
            previous[i] = Some(value);
            let Some(cards) = value.as_array() else {
                continue;
            };
            for c in cards {
                let Some(guid) = opt_str(c, "guid") else {
                    continue;
                };
                if source.contains(guid) {
                    continue;
                }
                let id = str_field(c, "id");
                if let Some(prev_id) = seen.get(guid) {
                    if *prev_id != id {
                        return Err(format!(
                            "native-created identity conflict on GUID {guid}: {prev_id} vs {id}"
                        ));
                    }
                    continue;
                }
                created.push(serde_json::json!({
                    "id": id,
                    "upgradeCount": i32_field(c, "upgradeCount"),
                    "guid": guid,
                    "firstSeq": opt_i64(cp, "seq"),
                }));
                seen.insert(guid, id);
            }
        }
    }
    Ok(created)
}

pub fn replay_start_state(exam: &ExamRecord, sequence_id: &str) -> R<Option<Value>> {
    replay_start_with(exam, sequence_id, &CheckpointFields::PLAIN)
}

pub(crate) fn replay_start_with(
    exam: &ExamRecord, sequence_id: &str, fields: &CheckpointFields,
) -> R<Option<Value>> {
    let Some(cp) = exam.checkpoints.iter().find(|c| {
        str_field(c, "sequenceId") == sequence_id
            && str_field(c, "statePhase") == "MainStart"
            && i32_field(c, "currentTurn") == 1
    }) else {
        return Ok(None);
    };
    if POOLS.iter().any(|p| !fields.get(cp, p).is_some_and(Value::is_array)) {
        return Ok(None);
    }
    let cp_seq = i32_field(cp, "seq");
    let mut opening: Vec<&Value> = exam
        .checkpoints
        .iter()
        .filter(|c| str_field(c, "sequenceId") == sequence_id && i32_field(c, "seq") <= cp_seq)
        .collect();
    opening.sort_by_key(|c| i32_field(c, "seq"));

    let first_turn_start_seq = opening
        .iter()
        .find(|c| str_field(c, "statePhase") == "TurnStart")
        .map(|c| i32_field(c, "seq"));
    let initial = opening
        .iter()
        .rev()
        .find(|c| {
            str_field(c, "phase") == "post-setup"
                && str_field(c, "statePhase") == "ExamStandBy"
                && i32_field(c, "currentTurn") == 0
                && first_turn_start_seq.is_none_or(|ts| i32_field(c, "seq") < ts)
        })
        .copied();
    let initial_cards: Option<Vec<Value>> = initial.and_then(|init| {
        if POOLS.iter().all(|p| fields.get(init, p).is_some_and(Value::is_array)) {
            let mut all = Vec::new();
            for p in POOLS {
                if let Some(a) = fields.get(init, p).and_then(Value::as_array) {
                    all.extend(a.iter().cloned());
                }
            }
            Some(all)
        } else {
            None
        }
    });

    let mut total_consume_stamina: Option<i32> = None;
    if let Some(init) = initial {
        if let Some(mut stam) = opt_i64(init, "stamina") {
            let init_seq = i32_field(init, "seq");
            let mut sum = 0i64;
            for frame in &opening {
                if i32_field(frame, "seq") <= init_seq {
                    continue;
                }
                let next_s = opt_i64(frame, "stamina").ok_or_else(|| {
                    format!(
                        "missing opening stamina chronology at checkpoint {}",
                        i32_field(frame, "seq")
                    )
                })?;
                if stam > next_s {
                    sum += stam - next_s;
                }
                stam = next_s;
            }
            total_consume_stamina = Some(sum as i32);
        }
    }

    // Reversible support upgrade layers before MainStart.
    struct SupportLayer {
        levels: i32,
        last_upgrade: i32,
        support_ids: Vec<String>,
    }
    let mut support_upgrades: HashMap<String, SupportLayer> = HashMap::new();
    for i in 0..opening.len() {
        let before = opening[i];
        if let Some(hand) = fields.get(before, "hand").and_then(Value::as_array) {
            support_upgrades.retain(|guid, layer| {
                if let Some(cur) = hand.iter().find(|c| str_field(c, "guid") == guid) {
                    let up = i32_field(cur, "upgradeCount");
                    if up < layer.last_upgrade {
                        false
                    } else {
                        layer.last_upgrade = up;
                        true
                    }
                } else {
                    false
                }
            });
        }
        let Some(after) = opening.get(i + 1) else {
            continue;
        };
        if str_field(before, "phase") != "command-consumed-callback-pre-pop"
            || str_field(before, "commandType") != "SupportCardUpgrade"
        {
            continue;
        }
        let Some(target_guids) = before.get("targetCardGuids").and_then(Value::as_array) else {
            continue;
        };
        let Some(support_ids_val) = before.get("supportCardIds").and_then(Value::as_array) else {
            continue;
        };
        if support_ids_val.is_empty() {
            continue;
        }
        let Some(b_hand) = fields.get(before, "hand").and_then(Value::as_array) else {
            continue;
        };
        let Some(a_hand) = fields.get(after, "hand").and_then(Value::as_array) else {
            continue;
        };
        let s_ids: Vec<String> = support_ids_val
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        let mut uniq = HashSet::new();
        for gv in target_guids {
            let Some(guid) = gv.as_str() else {
                continue;
            };
            if !uniq.insert(guid) {
                continue;
            }
            let prior: Vec<&Value> = b_hand
                .iter()
                .filter(|c| str_field(c, "guid") == guid)
                .collect();
            let next: Vec<&Value> = a_hand
                .iter()
                .filter(|c| str_field(c, "guid") == guid)
                .collect();
            if prior.len() != 1
                || next.len() != 1
                || str_field(prior[0], "id") != str_field(next[0], "id")
            {
                continue;
            }
            let levels = i32_field(next[0], "upgradeCount") - i32_field(prior[0], "upgradeCount");
            if levels <= 0 {
                continue;
            }
            support_upgrades.insert(
                guid.to_owned(),
                SupportLayer {
                    levels,
                    last_upgrade: i32_field(next[0], "upgradeCount"),
                    support_ids: s_ids.clone(),
                },
            );
        }
    }

    // Build examInput grow metadata fallback lookup.
    let mut captured_cards: HashMap<String, &Value> = HashMap::new();
    let mut captured_by_base: HashMap<String, Vec<&Value>> = HashMap::new();
    let mut seen_base_sigs: HashMap<String, HashSet<String>> = HashMap::new();
    if let Some(deck) = exam.exam.get("deck").and_then(Value::as_array) {
        for c in deck {
            if !c.get("customizeGrowEffectIds").is_some_and(Value::is_array)
                && !c.get("dynamicGrowEffectIds").is_some_and(Value::is_array)
            {
                continue;
            }
            captured_cards.insert(card_instance_key(c), c);
            let has_c = c
                .get("customizeGrowEffectIds")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());
            let has_d = c
                .get("dynamicGrowEffectIds")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());
            if !has_c && !has_d {
                continue;
            }
            let base = card_base_key(c);
            let sig = serde_json::json!([
                c.get("customizeGrowEffectIds").cloned().unwrap_or_else(|| Value::Array(vec![])),
                c.get("dynamicGrowEffectIds").cloned().unwrap_or_else(|| Value::Array(vec![])),
            ])
            .to_string();
            if seen_base_sigs.entry(base.clone()).or_default().insert(sig) {
                captured_by_base.entry(base).or_default().push(c);
            }
        }
    }

    let map_pool = |pool_name: &str| -> Vec<Value> {
        fields.get(cp, pool_name)
            .and_then(Value::as_array)
            .map(|xs| {
                xs.iter()
                    .map(|c| {
                        let exact = captured_cards.get(&card_instance_key(c)).copied();
                        let fallback = exact.or_else(|| {
                            captured_by_base
                                .get(&card_base_key(c))
                                .filter(|b| b.len() == 1)
                                .map(|b| b[0])
                        });
                        let mut res = engine_deck_card(c, fallback);
                        if pool_name == "hand" {
                            if let Some(guid) = opt_str(c, "guid") {
                                if let Some(layer) = support_upgrades.get(guid) {
                                    let up = i32_field(c, "upgradeCount");
                                    if layer.levels <= up {
                                        if let Some(obj) = res.as_object_mut() {
                                            obj.insert(
                                                "baseUpgradeCount".into(),
                                                Value::from(up - layer.levels),
                                            );
                                            obj.insert(
                                                "supportUpgradeIds".into(),
                                                serde_json::json!(layer.support_ids),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        res
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    // Pre-MainStart card arrival direct-gain interval counts.
    let mut phase_counts: HashMap<i64, HashMap<&'static str, i32>> = HashMap::new();
    for i in 0..opening.len().saturating_sub(1) {
        let before = opening[i];
        let after = opening[i + 1];
        if str_field(before, "phase") != "play-command-post-pop"
            || str_field(before, "commandType") != "PlayEffect"
            || before
                .get("commandCard")
                .and_then(|cc| opt_str(cc, "guid"))
                .is_none()
        {
            continue;
        }
        let Some(statuses) = fields.get(before, "statusEffects").and_then(Value::as_array) else {
            continue;
        };
        for (field, phase) in [
            ("enthusiastic", "ProduceExamPhaseType_ExamAggressiveUpInterval"),
            ("review", "ProduceExamPhaseType_ExamReviewUpInterval"),
        ] {
            let (Some(bv), Some(av)) = (opt_i64(before, field), opt_i64(after, field)) else {
                continue;
            };
            if av <= bv {
                continue;
            }
            for st in statuses {
                let uid = opt_i64(st, "uid").unwrap_or(0);
                if uid <= 0 || opt_str(st, "triggerId").is_none() {
                    continue;
                }
                if st.get("isCountLimited").and_then(Value::as_bool).unwrap_or(false)
                    && i32_field(st, "uses") <= 0
                {
                    continue;
                }
                *phase_counts.entry(uid).or_default().entry(phase).or_insert(0) += 1;
            }
        }
    }

    let status_effects = fields.get(cp, "statusEffects").and_then(Value::as_array).map(|arr| {
        Value::Array(
            arr.iter()
                .map(|st| {
                    let uid = opt_i64(st, "uid").unwrap_or(0);
                    if let Some(counts) = phase_counts.get(&uid) {
                        let mut clone = st.clone();
                        if let Some(obj) = clone.as_object_mut() {
                            obj.insert(
                                "initialPhaseCounts".into(),
                                serde_json::to_value(counts).unwrap(),
                            );
                        }
                        clone
                    } else {
                        st.clone()
                    }
                })
                .collect(),
        )
    });

    // Opening stance change counts.
    let stance_change_count = if let Some(total) = opt_i64(cp, "stanceChangeCount") {
        let total = total as i32;
        let (mut conc, mut pres, mut fp, mut over, mut card_driven) = (0, 0, 0, 0, 0);
        let mut observed = 0i32;
        let mut observed_zero = false;
        for frame in &opening {
            let Some(cnt) = opt_i64(frame, "stanceChangeCount") else {
                continue;
            };
            let cnt = cnt as i32;
            if cnt == 0 {
                observed_zero = true;
            }
            if cnt == observed {
                continue;
            }
            let st = replay_stance(opt_str(frame, "idolStatusType"), opt_i64(frame, "idolStatusStepCount"));
            let Some((st_ty, _)) = st else {
                return Err(format!(
                    "unresolved opening stance entry at checkpoint {}",
                    i32_field(frame, "seq")
                ));
            };
            if cnt != observed + 1 || cnt > total || st_ty == 0 || (st_ty == 4 && !observed_zero) {
                return Err(format!(
                    "unresolved opening stance entry at checkpoint {}",
                    i32_field(frame, "seq")
                ));
            }
            match st_ty {
                1 => conc += 1,
                2 => pres += 1,
                3 => fp += 1,
                _ => {
                    over += 1;
                    pres += 1;
                }
            }
            if frame.get("playingCard").is_some_and(|v| !v.is_null() && *v != Value::Bool(false)) {
                card_driven += 1;
            }
            observed = cnt;
        }
        if observed != total {
            return Err("missing opening stance entry chronology".into());
        }
        Some(serde_json::json!({
            "total": total,
            "concentration": conc,
            "preservation": pres,
            "fullPower": fp,
            "overPreservation": over,
            "cardDriven": card_driven,
        }))
    } else {
        None
    };

    let stance = replay_stance(opt_str(cp, "idolStatusType"), opt_i64(cp, "idolStatusStepCount"))
        .map(|(ty, step)| serde_json::json!({ "type": ty, "step": step }));

    let mut obj = Map::new();
    obj.insert("sequenceId".into(), Value::String(sequence_id.to_owned()));
    if let Some(sq) = opt_i64(cp, "seq") {
        obj.insert("seq".into(), Value::from(sq));
    }
    if let Some(ic) = initial_cards {
        obj.insert("initialCards".into(), Value::Array(ic));
    }
    for p in POOLS {
        obj.insert(p.into(), Value::Array(map_pool(p)));
    }
    for k in [
        "randomState",
        "stamina",
        "maxStamina",
        "block",
        "judgeParameter",
        "judgeParameterVocal",
        "judgeParameterDance",
        "judgeParameterVisual",
        "enthusiastic",
        "review",
        "concentration",
        "fullPowerPoint",
        "playableValueAdd",
        "fullPowerPointSum",
    ] {
        if let Some(v) = opt_i64(cp, k) {
            obj.insert(k.into(), Value::from(v));
        }
    }
    if let Some(tcs) = total_consume_stamina {
        obj.insert("totalConsumeStamina".into(), Value::from(tcs));
    }
    if let Some(se) = status_effects {
        obj.insert("statusEffects".into(), se);
    }
    if let Some(st) = stance {
        obj.insert("stance".into(), st);
    }
    if let Some(scc) = stance_change_count {
        obj.insert("stanceChangeCount".into(), scc);
    }
    Ok(Some(Value::Object(obj)))
}

pub fn replay_start_state_needed(
    start: &Value,
    shuffled: &[Value],
    post_state: u32,
    init_stamina: i32,
    init_max_stamina: i32,
) -> bool {
    for p in ["grave", "lost", "hold"] {
        if start.get(p).and_then(Value::as_array).is_some_and(|a| !a.is_empty()) {
            return true;
        }
    }
    if start
        .get("randomState")
        .and_then(Value::as_u64)
        .is_some_and(|r| (r as u32) != post_state)
    {
        return true;
    }
    for k in [
        "judgeParameter",
        "judgeParameterVocal",
        "judgeParameterDance",
        "judgeParameterVisual",
        "enthusiastic",
        "review",
        "concentration",
        "fullPowerPoint",
        "playableValueAdd",
        "fullPowerPointSum",
        "totalConsumeStamina",
    ] {
        if i32_field(start, k) != 0 {
            return true;
        }
    }
    if opt_i64(start, "stamina").is_some_and(|v| v as i32 != init_stamina) {
        return true;
    }
    if opt_i64(start, "maxStamina").is_some_and(|v| v as i32 != init_max_stamina) {
        return true;
    }
    if start
        .get("statusEffects")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
    {
        return true;
    }
    if start.get("stance").is_some_and(|s| i32_field(s, "type") != 0) {
        return true;
    }
    if start
        .get("stanceChangeCount")
        .is_some_and(|s| i32_field(s, "total") != 0)
    {
        return true;
    }
    let mut actual: Vec<&Value> = Vec::new();
    if let Some(h) = start.get("hand").and_then(Value::as_array) {
        actual.extend(h.iter());
    }
    if let Some(d) = start.get("deck").and_then(Value::as_array) {
        actual.extend(d.iter());
    }
    if actual.len() != shuffled.len().min(actual.len()) || actual.len() != shuffled.len() {
        return true;
    }
    let card_eq_key = |c: &Value| {
        serde_json::json!({
            "id": str_field(c, "id"),
            "upgradeCount": i32_field(c, "upgradeCount"),
            "customizeCount": i32_field(c, "customizeCount"),
            "fixedDeckOrder": i32_field(c, "fixedDeckOrder"),
            "customizePath": c.get("customizePath").cloned().unwrap_or(Value::Null),
            "customizeGrowEffectIds": c.get("customizeGrowEffectIds").cloned().unwrap_or_else(|| Value::Array(vec![])),
            "dynamicGrowEffectIds": c.get("dynamicGrowEffectIds").cloned().unwrap_or_else(|| Value::Array(vec![])),
        })
    };
    actual
        .iter()
        .zip(shuffled.iter())
        .any(|(a, b)| card_eq_key(a) != card_eq_key(b))
}

fn short_enum(v: &str) -> &str {
    if let Some(rest) = v.strip_prefix("ProduceExam") {
        if let Some((_, tail)) = rest.split_once('_') {
            return tail;
        }
    }
    v
}

pub fn compile_gimmick_group(master: &Master, gimmick_id: &str) -> Vec<Value> {
    if gimmick_id.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for row in master.table("ProduceExamGimmickEffectGroup") {
        let id = s(&row["id"]);
        if id != gimmick_id {
            continue;
        }
        let start_turn = n(&row["startTurn"]);
        let cond_type = short_enum(s(&row["fieldStatusType"]));
        let cond_val = n(&row["fieldStatusValue"]);
        let check_type = short_enum(s(&row["fieldStatusCheckType"]));
        let search_id = s(&row["fieldStatusProduceCardSearchId"]);

        let condition = if !cond_type.is_empty() && cond_type != "Unknown" {
            let presence = matches!(
                cond_type,
                "NoBlock"
                    | "NoStance"
                    | "ParameterBuff"
                    | "StaminaConsumptionDown"
                    | "ConcentrationUp"
                    | "PreservationUp"
                    | "FullPowerUp"
                    | "OverPreservationUp"
                    | "PlayCardLesson"
                    | "PlayCardSkill"
            );
            let v = if presence { cond_val.max(1) } else { cond_val };
            let mut cond_obj = serde_json::json!({
                "kind": cond_type,
                "value": v,
                "check": check_type,
            });
            if !search_id.is_empty() {
                cond_obj
                    .as_object_mut()
                    .unwrap()
                    .insert("searchId".into(), Value::String(search_id.to_string()));
            }
            Some(cond_obj)
        } else {
            None
        };

        let eff_id = s(&row["produceExamEffectId"]);
        if eff_id.is_empty() || master.effect(eff_id).is_null() {
            continue;
        }
        out.push(serde_json::json!({
            "when": "turnStart",
            "turn": start_turn,
            "condition": condition,
            "actions": [{ "op": "effect", "id": eff_id }],
            "uses": Value::Null,
            "note": format!("gimmick {eff_id} (t{start_turn})"),
        }));
    }
    out
}

pub fn item_entry_grow_ids(master: &Master, item_id: &str) -> Vec<String> {
    if item_id.is_empty() {
        return Vec::new();
    }
    let mut enchants: Vec<String> = Vec::new();
    let add_pe = |pe_id: &str, enchants: &mut Vec<String>| {
        if pe_id.is_empty() {
            return;
        }
        let pe = master.row("ProduceEffect", pe_id);
        if pe.is_null() {
            return;
        }
        let pet = s(&pe["produceEffectType"]);
        if matches!(
            pet,
            "ExamStatusEnchant"
                | "ProduceEffectType_ExamStatusEnchant"
                | "ExamPermanentAuditionStatusEnchant"
                | "ProduceEffectType_ExamPermanentAuditionStatusEnchant"
        ) {
            let id = s(&pe["produceExamStatusEnchantId"]);
            if !id.is_empty() {
                enchants.push(id.to_owned());
            }
        }
    };

    let ie = master.row("ProduceItemEffect", item_id);
    let effects: Vec<&Cell> = if !ie.is_null() {
        vec![ie]
    } else {
        master.item_effects(item_id).iter().collect()
    };
    for eff in &effects {
        let et = s(&eff["effectType"]);
        if et.contains("ExamStatusEnchant") {
            let id = s(&eff["produceExamStatusEnchantId"]);
            if !id.is_empty() {
                enchants.push(id.to_owned());
            }
        } else if et.contains("ProduceEffect") {
            add_pe(s(&eff["produceEffectId"]), &mut enchants);
        }
    }
    if effects.is_empty() {
        let custom = master.row("ProduceCustomizeItem", item_id);
        if !custom.is_null() {
            for pe_id in refs(&custom["produceEffectIds"], "id") {
                add_pe(pe_id, &mut enchants);
            }
        }
    }

    let mut out = Vec::new();
    for eid in enchants {
        let row = master.enchant(&eid);
        if row.is_null() {
            continue;
        }
        for eff_id in refs(&row["produceExamEffectIds"], "produceExamEffectId") {
            let eff = master.effect(eff_id);
            if eff.is_null() || !s(&eff["effectType"]).contains("ExamAddGrowEffect") {
                continue;
            }
            for gid in refs(&eff["produceCardGrowEffectIds"], "id") {
                if !out.iter().any(|x| x == gid) {
                    out.push(gid.to_owned());
                }
            }
        }
    }
    out
}

pub fn entry_grows_from_log(log: &Value, master: &Master) -> Value {
    let mut entry_grow_lines: HashMap<String, HashMap<(String, i32), i32>> = HashMap::new();
    let mut opening_prefix = true;
    if let Some(cells) = log.get("cells").and_then(Value::as_array) {
        for cell in cells {
            let ct = str_field(cell, "cellType");
            let turn = opt_i64(cell, "currentTurn")
                .or_else(|| opt_i64(cell, "turn"))
                .unwrap_or(0) as i32;
            if ct == "Turn" || ct == "Card" || turn > 0 {
                opening_prefix = false;
            }
            if !opening_prefix || turn != 0 || !matches!(ct, "Item" | "CustomItem" | "ItemEnchant")
            {
                continue;
            }
            let tid = str_field(cell, "triggerId");
            if tid.is_empty() {
                continue;
            }
            if let Some(details) = cell.get("details").and_then(Value::as_array) {
                for d in details {
                    let Some(lines) = d.get("lines").and_then(Value::as_array) else {
                        continue;
                    };
                    for l in lines {
                        if str_field(l, "detailLineType") == "CardGrow" {
                            let target_id = str_field(l, "targetId");
                            if !target_id.is_empty() {
                                let sub = i32_field(l, "targetSubscriptionNumber");
                                *entry_grow_lines
                                    .entry(tid.to_owned())
                                    .or_default()
                                    .entry((target_id.to_owned(), sub))
                                    .or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut map = Map::new();
    for (item_id, by_copy) in entry_grow_lines {
        let grow_ids = item_entry_grow_ids(master, &item_id);
        if grow_ids.is_empty() {
            continue;
        }
        let mut passes = 0;
        let mut targets = Vec::new();
        for ((cid, sub), cnt) in by_copy {
            if cnt > passes {
                passes = cnt;
            }
            targets.push(serde_json::json!({
                "id": cid,
                "subscriptionNumber": sub,
                "passes": cnt,
            }));
        }
        map.insert(
            item_id,
            serde_json::json!({
                "growIds": grow_ids,
                "passes": passes,
                "targets": targets,
            }),
        );
    }
    Value::Object(map)
}

pub fn turns_of_log(log: &Value) -> Vec<TurnActionLog> {
    let mut turns: Vec<TurnActionLog> = Vec::new();
    let Some(cells) = log.get("cells").and_then(Value::as_array) else {
        return turns;
    };

    for cell in cells {
        let ct = str_field(cell, "cellType");
        if ct == "Turn" {
            let turn = i32_field(cell, "turn");
            let bonus_permil = i32_field(cell, "bonusPermil");
            let mut plays = Vec::new();
            let play_ids = cell
                .get("playCardList")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let play_ups = cell
                .get("playCardUpgradeList")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for (i, idv) in play_ids.iter().enumerate() {
                if let Some(id) = idv.as_str() {
                    plays.push(PlayEntry {
                        id: id.to_owned(),
                        upgrade: play_ups.get(i).and_then(Value::as_i64).map(|x| x as i32),
                        move_targets: Vec::new(),
                    });
                }
            }
            let mut turn_start_move_targets = Vec::new();
            if let Some(details) = cell.get("details").and_then(Value::as_array) {
                for d in details {
                    if let Some(lines) = d.get("lines").and_then(Value::as_array) {
                        for l in lines {
                            if str_field(l, "detailLineType") == "CardAdd" {
                                let tid = str_field(l, "targetId");
                                if !tid.is_empty() {
                                    turn_start_move_targets.push(MoveTarget {
                                        id: tid.to_owned(),
                                        subscription: i32_field(l, "targetSubscriptionNumber"),
                                    });
                                }
                            }
                        }
                    }
                }
            }
            turns.push(TurnActionLog {
                turn,
                bonus_permil,
                plays,
                drinks: Vec::new(),
                turn_start_move_targets,
                play_move_targets: Vec::new(),
            });
            continue;
        }
        let Some(cur) = turns.last_mut() else {
            continue;
        };
        if ct == "Card" {
            let mut targets = Vec::new();
            if let Some(details) = cell.get("details").and_then(Value::as_array) {
                for d in details {
                    if let Some(lines) = d.get("lines").and_then(Value::as_array) {
                        for l in lines {
                            if str_field(l, "detailLineType") == "CardAdd" {
                                let tid = str_field(l, "targetId");
                                let to = str_field(l, "targetMovePosition");
                                let from = str_field(l, "cardFromPosition");
                                if !tid.is_empty()
                                    && to != "Hold"
                                    && from != "Playing"
                                    && !(from == "Hold" && to == "Grave")
                                {
                                    targets.push(MoveTarget {
                                        id: tid.to_owned(),
                                        subscription: i32_field(l, "targetSubscriptionNumber"),
                                    });
                                }
                            }
                        }
                    }
                }
            }
            // If this is a pending terminal Card cell omitted from Turn.playCardList, append it!
            let ord = cur.play_move_targets.len();
            if ord >= cur.plays.len() {
                if let Some(tid) = opt_str(cell, "triggerId") {
                    cur.plays.push(PlayEntry {
                        id: tid.to_owned(),
                        upgrade: opt_i64(cell, "triggerSubscriptionNumber").map(|x| x as i32),
                        move_targets: Vec::new(),
                    });
                }
            }
            cur.play_move_targets.push(targets);
        } else if ct == "Drink" {
            let mut targets = Vec::new();
            if let Some(details) = cell.get("details").and_then(Value::as_array) {
                for d in details {
                    if let Some(lines) = d.get("lines").and_then(Value::as_array) {
                        for l in lines {
                            if str_field(l, "detailLineType") == "CardAdd" {
                                let tid = str_field(l, "targetId");
                                let to = str_field(l, "targetMovePosition");
                                if !tid.is_empty()
                                    && (to.eq_ignore_ascii_case("Hold")
                                        || to.eq_ignore_ascii_case("Hand"))
                                {
                                    targets.push(MoveTarget {
                                        id: tid.to_owned(),
                                        subscription: i32_field(l, "targetSubscriptionNumber"),
                                    });
                                }
                            }
                        }
                    }
                }
            }
            let drink_id = opt_str(cell, "triggerId")
                .or_else(|| opt_str(cell, "drinkId"))
                .unwrap_or("")
                .to_owned();
            cur.drinks.push(DrinkEntry {
                before_card_index: cur.play_move_targets.len(),
                drink_id,
                move_targets: targets,
            });
        } else if ct == "MoveCard" && cur.play_move_targets.is_empty() {
            // Turn-start MoveCard before first card play (e.g. Hold release / draw).
            if let Some(details) = cell.get("details").and_then(Value::as_array) {
                for d in details {
                    if let Some(lines) = d.get("lines").and_then(Value::as_array) {
                        for l in lines {
                            if str_field(l, "detailLineType") == "CardAdd" {
                                let tid = str_field(l, "targetId");
                                if !tid.is_empty() {
                                    cur.turn_start_move_targets.push(MoveTarget {
                                        id: tid.to_owned(),
                                        subscription: i32_field(l, "targetSubscriptionNumber"),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    turns
}

pub fn load_bundle_history_actions(
    bundle: &CaptureBundle,
    exam: &Value,
) -> R<Option<Vec<HistoryAction>>> {
    let Some(src_bytes) = bundle.file("source.json") else {
        return Ok(None);
    };
    let source: Value =
        serde_json::from_slice(src_bytes).map_err(|e| format!("parse source.json: {e}"))?;
    let Some(hist_name) = opt_str(&source, "historyFile") else {
        return Ok(None);
    };
    let Some(hist_bytes) = bundle.file(hist_name) else {
        return Err(format!("missing history file `{hist_name}` in bundle"));
    };
    let audition_idx = source
        .get("auditionIndex")
        .and_then(Value::as_u64)
        .ok_or("source.json missing auditionIndex")? as usize;
    let limit_turn = i32_field(exam, "limitTurn");
    let seed = u32_field(exam, "seed");
    let char_id = str_field(exam, "characterId");
    Ok(Some(decode_history_actions(
        hist_bytes,
        audition_idx,
        limit_turn,
        seed,
        char_id,
    )?))
}

pub fn check_replay_evidence(
    exam: &ExamRecord,
    log: &Value,
    post_pop: &HashMap<String, Value>,
) -> Vec<String> {
    check_evidence_with(exam, log, post_pop, &CheckpointFields::PLAIN)
}

pub(crate) fn check_evidence_with(
    exam: &ExamRecord, log: &Value, post_pop: &HashMap<String, Value>, fields: &CheckpointFields,
) -> Vec<String> {
    let mut missing = Vec::new();
    let seq_id = str_field(log, "sequenceId");
    if !exam.identity_native || exam.exam_id.is_none() {
        missing.push("native examInput identity".into());
    }
    if seq_id.is_empty() {
        missing.push("battleLog.sequenceId".into());
    }
    if exam.setup_state_conflict {
        missing.push("conflicting SetUpExam RNG states".into());
    }
    if let Some(setup) = exam.setup_by_seq.get(seq_id) {
        if opt_i64(setup, "randomStateSeq").is_none() {
            missing.push("SetUpExam.randomStateSeq".into());
        }
    } else {
        missing.push("sequence SetUpExam".into());
    }
    let start = exam.checkpoints.iter().find(|c| {
        str_field(c, "sequenceId") == seq_id
            && str_field(c, "statePhase") == "MainStart"
            && i32_field(c, "currentTurn") == 1
    });
    if let Some(st) = start {
        for f in REPLAY_SCALARS {
            if opt_i64(st, f).is_none() {
                missing.push(format!("MainStart.{f}"));
            }
        }
        for p in POOLS {
            if !fields.get(st, p).is_some_and(Value::is_array) {
                missing.push(format!("MainStart.{p}"));
            }
        }
    } else {
        missing.push("sequence MainStart checkpoint".into());
    }
    if let Some(res) = &exam.result {
        for f in ["score", "vocal", "dance", "visual"] {
            if opt_i64(res, f).is_none() {
                missing.push(format!("battleResults.{f}"));
            }
        }
    } else {
        missing.push("battleResults truth".into());
    }
    let uses = exam
        .checkpoints
        .iter()
        .filter(|c| {
            str_field(c, "sequenceId") == seq_id
                && str_field(c, "phase") == "play-command-post-pop"
                && matches!(
                    str_field(c, "statePhase"),
                    "Main" | "MainStart" | "TurnStartDraw" | "TurnStartAfter" | "TurnEnd"
                )
                && matches!(str_field(c, "commandType"), "UseHand" | "UsePool")
                && i32_field(c, "currentTurn") > 0
        })
        .count();
    if uses == 0 {
        missing.push("post-pop card-use checkpoints".into());
    } else if post_pop.len() != uses {
        missing.push(format!(
            "final post-pop checkpoints ({}/{uses})",
            post_pop.len()
        ));
    }
    missing
}

/// Build a clean, leak-free solver Opening JSON (`Cell`) from a capture bundle.
/// Contains NO battleResults, NO battleLog plays, and NO post-pop answer states.
pub fn extract_clean_opening(bundle: &CaptureBundle, master: &Master) -> R<Cell> {
    let ev_bytes = bundle
        .file("events.jsonl")
        .ok_or_else(|| format!("capture {} missing events.jsonl", bundle.id))?;
    let events = parse_events_jsonl(ev_bytes)?;
    let exams = exams_of(&events);
    let exam_rec = exams
        .iter()
        .find(|r| !r.logs.is_empty() && !r.setup_states.is_empty())
        .or_else(|| exams.first())
        .ok_or_else(|| format!("capture {} has no examInput", bundle.id))?;

    let seq_id = exam_rec
        .logs
        .first()
        .and_then(|l| opt_str(l, "sequenceId"))
        .or_else(|| exam_rec.setup_by_seq.keys().next().map(String::as_str))
        .unwrap_or("");

    let ex = &exam_rec.exam;
    let deck = ex
        .get("deck")
        .and_then(Value::as_array)
        .ok_or("examInput missing deck")?;
    let deck_orders: Vec<Cell> = deck.iter().map(|c| data!(i32_field(c, "fixedDeckOrder"))).collect();
    let random_state = exam_rec
        .setup_states
        .first()
        .copied()
        .ok_or("missing SetUpExam randomStateSeq")?;
    let limit_turn = i32_field(ex, "limitTurn");
    let seed = u32_field(ex, "seed");
    let need_schedule = ex
        .get("turnTypeList")
        .and_then(Value::as_array)
        .is_none_or(|a| a.len() < limit_turn as usize);
    let weights = if need_schedule {
        data!({
            "vocal": i32_field(ex, "vocalConfigParameter"),
            "dance": i32_field(ex, "danceConfigParameter"),
            "visual": i32_field(ex, "visualConfigParameter"),
        })
    } else {
        Cell::Null
    };
    let prep = engine_core::audit_setup::audit_prepare(&data!({
        "limitTurn": limit_turn,
        "seed": seed,
        "randomState": random_state,
        "deckOrder": Cell::array(deck_orders),
        "weights": weights,
    }))?;
    let order: Vec<usize> = arr(&prep["order"])
        .iter()
        .map(|v| n(v) as usize)
        .collect();
    let post_state = n(&prep["randomState"]) as u32;
    let shuffled: Vec<Value> = order.iter().map(|&i| engine_deck_card(&deck[i], None)).collect();
    let turn_targets: Vec<String> = if need_schedule {
        arr(&prep["turnTargets"])
            .iter()
            .map(|v| s(v).to_owned())
            .collect()
    } else {
        ex.get("turnTypeList")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .take(limit_turn as usize)
            .map(|v| v.as_str().unwrap_or("vocal").to_ascii_lowercase())
            .collect()
    };

    let start_cand = replay_start_state(exam_rec, seq_id)?;
    let start = start_cand.filter(|st| {
        replay_start_state_needed(
            st,
            &shuffled,
            post_state,
            i32_field(ex, "stamina"),
            i32_field(ex, "maxStamina"),
        )
    });

    let setting = master.row("ExamSetting", "p_exam_setting-1");
    let turn_end_rec = if setting["examTurnEndRecoveryStamina"].is_null() {
        2
    } else {
        n(&setting["examTurnEndRecoveryStamina"])
    };
    let attr_permils = serde_json::json!({
        "vocal": i32_field(ex, "vocalBonusPermil"),
        "dance": i32_field(ex, "danceBonusPermil"),
        "visual": i32_field(ex, "visualBonusPermil"),
    });
    let turn_permils: Vec<i32> = turn_targets
        .iter()
        .map(|t| match t.as_str() {
            "vocal" => i32_field(ex, "vocalBonusPermil"),
            "dance" => i32_field(ex, "danceBonusPermil"),
            "visual" => i32_field(ex, "visualBonusPermil"),
            _ => 1000,
        })
        .collect();
    let turn_gimmicks = compile_gimmick_group(master, str_field(ex, "gimmickId"));
    let entry_grows = exam_rec
        .logs
        .first()
        .map(|l| entry_grows_from_log(l, master))
        .unwrap_or_else(|| Value::Object(Map::new()));

    let mut opening = serde_json::json!({
        "planType": ex.get("planType").cloned().unwrap_or(Value::Null),
        "planIgnoreProduceCardWhiteList": ex.get("planIgnoreProduceCardWhiteList").cloned().unwrap_or(Value::Null),
        "produceCardBlackList": ex.get("produceCardBlackList").cloned().unwrap_or(Value::Null),
        "strict": true,
        "randomState": start.as_ref().and_then(|s| s.get("randomState")).and_then(Value::as_u64).unwrap_or(post_state as u64),
        "limitTurn": limit_turn,
        "limitBorder": i32_field(ex, "limitBorder"),
        "drawPerTurn": 3,
        "stamina": start.as_ref().and_then(|s| opt_i64(s, "stamina")).unwrap_or(i32_field(ex, "stamina") as i64),
        "maxStamina": start.as_ref().and_then(|s| opt_i64(s, "maxStamina")).unwrap_or(i32_field(ex, "maxStamina") as i64),
        "block": i32_field(ex, "block"),
        "playPerTurn": 1,
        "supportCards": ex.get("supportCards").cloned().unwrap_or_else(|| Value::Array(vec![])),
        "drinks": ex.get("drinks").cloned().unwrap_or_else(|| Value::Array(vec![])),
        "initialUsedSupportCards": initial_used_support_cards(exam_rec, seq_id),
        "autoEndTurn": true,
        "turnEndStaminaRecovery": turn_end_rec,
        "startTurn": 1,
        "parameterRouting": "turn",
        "turnTargets": turn_targets,
        "turnPermils": turn_permils,
        "attributePermils": attr_permils,
        "turnGimmicks": turn_gimmicks,
        "rules": { "handLimit": 5, "blockResetAtTurnEnd": false, "aggressiveResetAtTurnEnd": false },
        "items": ex.get("pItems").cloned().unwrap_or_else(|| Value::Array(vec![])),
        "entryGrows": entry_grows,
    });

    let obj = opening.as_object_mut().unwrap();
    if let Some(st) = start {
        obj.insert("skipInitialTurnStart".into(), Value::Bool(true));
        obj.insert("start".into(), st);
    } else {
        obj.insert("skipInitialTurnStart".into(), Value::Bool(false));
        obj.insert(
            "initialHand".into(),
            Value::Array(shuffled.iter().take(3).cloned().collect()),
        );
        obj.insert(
            "deck".into(),
            Value::Array(shuffled.iter().skip(3).cloned().collect()),
        );
    }
    let bytes = serde_json::to_vec(&opening).map_err(|e| format!("encode opening: {e}"))?;
    let cell: Cell = serde_json::from_slice(&bytes).map_err(|e| format!("cell opening: {e}"))?;
    let _ = b(&cell["strict"]);
    Ok(cell)
}
