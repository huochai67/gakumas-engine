//! Pure-Rust strict native audit engine.
//!
//! Replays every battle session directly in-process on `SimCore<AuditObserver, HistoryReplaySelect>`,
//! verifying after EVERY play:
//!   - exact 5 card pools (`hand`, `deck`, `grave`, `lost`, `hold`) with GUID/id/upgrade/customize/fixedDeckOrder
//!   - exact 32-bit PRNG state (`randomState`)
//!   - exact 17 scalars (turn, block, stamina, score + vocal/dance/visual, review, concentration,
//!     enthusiastic, fullPowerPoint, fullPowerPointSum, playableValueAdd, stance type/step, stanceChangeCount)
//!   - exact played card GUID and forced/UsePool origin
//! And at exam end:
//!   - exact `battleResults` total score and per-attribute `vocal/dance/visual` split
//!   - zero unsupported rules, zero missing native-created identities, valid history tail.
use crate::audit_json::{self, CheckpointFields};
use crate::capture::*;
use crate::history::HistoryAction;
use crate::pack::{list_capture_dirs, read_capture_dir, CaptureBundle, GkcArchive};
use crossbeam_channel::bounded;
use engine_core::sim::{
    AuditCardSnap, AuditFrame, AuditObserver, AuditProbe, HistoryReplaySelect, SimCore,
};
use engine_core::{arr, data, n, s, Cell, Master, R};
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::thread;

#[derive(Debug, Clone, Serialize)]
pub struct FailureDetail {
    pub exam: String,
    pub limit: i32,
    pub seed: u32,
    pub verdict: String,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CaptureAuditResult {
    pub id: String,
    pub status: String,
    pub clean: usize,
    pub attempted: usize,
    pub failed: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<FailureDetail>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CorpusAuditReport {
    pub total_captures: usize,
    pub total_clean: usize,
    pub total_attempted: usize,
    pub total_failed: usize,
    pub elapsed_ms: u64,
    pub verdict: String,
    pub failures: Vec<CaptureAuditResult>,
}

fn str_v<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

fn i32_v(v: &Value, key: &str) -> i32 {
    v.get(key).and_then(Value::as_i64).unwrap_or(0) as i32
}

fn u32_v(v: &Value, key: &str) -> u32 {
    v.get(key).and_then(Value::as_u64).unwrap_or(0) as u32
}

type CardKey<'a> = (&'a str, &'a str, i32, i32, i32);

#[inline]
fn post_pop_card_key_native<'a>(c: &'a Value) -> CardKey<'a> {
    (
        str_v(c, "id"),
        c.get("guid").and_then(Value::as_str).unwrap_or(""),
        i32_v(c, "upgradeCount"),
        i32_v(c, "customizeCount"),
        i32_v(c, "fixedDeckOrder"),
    )
}

#[inline]
fn post_pop_card_key_snap<'a>(master: &'a Master, c: &'a AuditCardSnap) -> CardKey<'a> {
    (
        c.id(master),
        c.guid.as_deref().unwrap_or(""),
        c.up as i32,
        c.cust_count as i32,
        c.fixed_deck_order,
    )
}

fn fmt_card_key(k: CardKey<'_>) -> String {
    format!("{}|{}|{}|{}|{}", k.0, k.1, k.2, k.3, k.4)
}

fn compare_post_pop(
    master: &Master,
    after_state: &AuditFrame,
    effect_states: &[Option<AuditFrame>],
    checkpoint: &Value,
    fields: &CheckpointFields,
) -> Vec<String> {
    let state: &AuditFrame = if str_v(checkpoint, "commandType") == "PlayEffect" {
        if let Some(pe_idx) = checkpoint.get("playEffectIndex").and_then(Value::as_u64) {
            match effect_states.get(pe_idx as usize) {
                Some(Some(st)) => st,
                _ => return vec![format!("missing playEffect:{pe_idx} state")],
            }
        } else {
            after_state
        }
    } else {
        after_state
    };

    let mut diffs = Vec::new();
    let stance = replay_stance(
        checkpoint.get("idolStatusType").and_then(Value::as_str),
        checkpoint.get("idolStatusStepCount").and_then(Value::as_i64),
    );
    let check_i = |diffs: &mut Vec<String>, field: &str, native: i32, engine: i32| {
        if native != engine {
            diffs.push(format!("{field}: native={native} != engine={engine}"));
        }
    };
    check_i(&mut diffs, "turn", i32_v(checkpoint, "currentTurn"), state.turn);
    let n_rng = u32_v(checkpoint, "randomState");
    let e_rng = state.rng;
    if n_rng != e_rng {
        diffs.push(format!("randomState: native={n_rng} != engine={e_rng}"));
    }
    check_i(&mut diffs, "block", i32_v(checkpoint, "block"), state.block);
    check_i(&mut diffs, "stamina", i32_v(checkpoint, "stamina"), state.stamina);
    check_i(&mut diffs, "score", i32_v(checkpoint, "judgeParameter"), state.score);
    check_i(&mut diffs, "vocal", i32_v(checkpoint, "judgeParameterVocal"), state.score_by_attr[0]);
    check_i(&mut diffs, "dance", i32_v(checkpoint, "judgeParameterDance"), state.score_by_attr[1]);
    check_i(&mut diffs, "visual", i32_v(checkpoint, "judgeParameterVisual"), state.score_by_attr[2]);
    check_i(&mut diffs, "review", i32_v(checkpoint, "review"), state.review);
    check_i(&mut diffs, "concentration", i32_v(checkpoint, "concentration"), state.concentration);
    check_i(&mut diffs, "enthusiastic", i32_v(checkpoint, "enthusiastic"), state.enthusiastic);
    check_i(&mut diffs, "fullPowerPoint", i32_v(checkpoint, "fullPowerPoint"), state.full_power_point);
    check_i(&mut diffs, "fullPowerPointSum", i32_v(checkpoint, "fullPowerPointSum"), state.full_power_point_sum);
    check_i(&mut diffs, "playableValueAdd", i32_v(checkpoint, "playableValueAdd"), state.playable_value_add);
    if let Some((st_ty, st_step)) = stance {
        check_i(&mut diffs, "stance.type", st_ty, state.stance_ty as i32);
        check_i(&mut diffs, "stance.step", st_step, state.stance_step as i32);
    } else {
        diffs.push("missing native idolStatusType".into());
    }
    check_i(
        &mut diffs,
        "stanceChangeCount",
        i32_v(checkpoint, "stanceChangeCount"),
        state.stance_change_total as i32,
    );

    let mut n_keys: Vec<CardKey<'_>> = Vec::with_capacity(32);
    let mut e_keys: Vec<CardKey<'_>> = Vec::with_capacity(32);
    for (pi, pool_name) in ["hand", "deck", "grave", "lost", "hold"].iter().enumerate() {
        n_keys.clear();
        if let Some(a) = fields.get(checkpoint, pool_name).and_then(Value::as_array) {
            n_keys.extend(a.iter().map(post_pop_card_key_native));
        }
        e_keys.clear();
        e_keys.extend(
            state.pools[pi]
                .iter()
                .map(|c| post_pop_card_key_snap(master, c)),
        );
        if *pool_name != "deck" {
            n_keys.sort_unstable();
            e_keys.sort_unstable();
        }
        if n_keys != e_keys {
            let sample = n_keys
                .iter()
                .zip(e_keys.iter())
                .find(|(a, b)| a != b)
                .map(|(&a, &b)| format!(" first diff native={} vs engine={}", fmt_card_key(a), fmt_card_key(b)))
                .unwrap_or_default();
            diffs.push(format!(
                "pool.{pool_name} mismatch (native len={}, engine len={}){sample}",
                n_keys.len(),
                e_keys.len()
            ));
        }
    }
    diffs
}

fn unissued_history_tail_ok(
    exam: &ExamRecord,
    seq_id: &str,
    actions: &[HistoryAction],
    cursor: usize,
    finished: bool,
) -> bool {
    if cursor == actions.len() {
        return true;
    }
    if !finished || cursor > actions.len() || !matches!(actions[cursor].action_type, 1 | 2 | 3) {
        return false;
    }
    let cmd_type = |c: &Value| match str_v(c, "commandType") {
        "UseHand" => Some(1),
        "UseDrink" => Some(2),
        "TurnEnd" => Some(3),
        _ => None,
    };
    let mut issued: Vec<&Value> = exam
        .checkpoints
        .iter()
        .filter(|c| {
            str_field_eq(c, "sequenceId", seq_id)
                && str_field_eq(c, "phase", "command-consumed-callback-pre-pop")
                && cmd_type(c).is_some()
        })
        .collect();
    issued.sort_by_key(|c| i32_v(c, "seq"));
    let consumed: Vec<&HistoryAction> = actions[..cursor]
        .iter()
        .filter(|a| matches!(a.action_type, 1 | 2 | 3))
        .collect();
    if issued.is_empty() || issued.len() != consumed.len() {
        return false;
    }
    let last_seq = i32_v(issued.last().unwrap(), "seq");
    let has_terminal = exam.checkpoints.iter().any(|c| {
        str_field_eq(c, "sequenceId", seq_id)
            && str_field_eq(c, "phase", "exam-end-complete")
            && str_field_eq(c, "statePhase", "ExamEnd")
            && i32_v(c, "seq") > last_seq
    });
    if !has_terminal {
        return false;
    }
    issued.iter().zip(consumed.iter()).all(|(c, a)| {
        cmd_type(c) == Some(a.action_type)
            && (str_v(c, "commandType") != "UseHand"
                || (a.indexes.len() == 1 && a.indexes[0] as i32 == i32_v(c, "playIndex")))
    })
}

fn str_field_eq(v: &Value, key: &str, expected: &str) -> bool {
    v.get(key).and_then(Value::as_str) == Some(expected)
}

fn value_to_cell(v: &Value) -> Cell {
    match v {
        Value::Null => Cell::Null,
        Value::Bool(b) => Cell::Bool(*b),
        Value::Number(num) => Cell::Number(num.clone()),
        Value::String(s) => Cell::from(s.as_str()),
        Value::Array(arr) => Cell::array(arr.iter().map(value_to_cell).collect()),
        Value::Object(map) => {
            let mut obj = data!({});
            if let Some(fields) = obj.as_object_mut() {
                for (k, val) in map {
                    fields.insert(k.clone(), value_to_cell(val));
                }
            }
            obj
        }
    }
}

fn to_cell(v: &Value) -> R<Cell> {
    Ok(value_to_cell(v))
}

fn move_targets_to_cell(targets: &[MoveTarget]) -> Cell {
    Cell::array(
        targets
            .iter()
            .map(|t| data!({ "id": t.id.as_str(), "subscription": t.subscription }))
            .collect(),
    )
}

fn card_matches_hint(
    sim: &SimCore<AuditObserver, HistoryReplaySelect>,
    handle: u16,
    hint: &PlayHint,
) -> bool {
    if sim.card_id_of(handle) != hint.id
        || sim.card_up_of(handle) != hint.upgrade_count
        || sim.card_cust_of(handle) != hint.customize_count
    {
        return false;
    }
    if !hint.guid.is_empty() && sim.observer().guid_of(handle).unwrap_or("") != hint.guid {
        return false;
    }
    if sim.observer().fixed_deck_order_of(handle) != hint.fixed_deck_order {
        return false;
    }
    true
}

fn audit_one_log(
    bundle: &CaptureBundle,
    replay_modes: &HashMap<String, bool>,
    fields: &CheckpointFields,
    exam_rec: &ExamRecord,
    log: &Value,
    master: &Arc<Master>,
) -> Result<(), Vec<String>> {
    let seq_id = str_v(log, "sequenceId");
    let post_pop = post_pop_play_states(exam_rec, seq_id);
    let missing = check_evidence_with(exam_rec, log, &post_pop, fields);
    if !missing.is_empty() {
        return Err(vec![format!("incomplete evidence: {}", missing.join("; "))]);
    }

    let turns = turns_of_log(log);
    if turns.is_empty() {
        return Err(vec!["battle log has no Turn cells".into()]);
    }
    let ex = &exam_rec.exam;
    let deck = ex
        .get("deck")
        .and_then(Value::as_array)
        .ok_or_else(|| vec!["examInput missing deck".into()])?;
    let limit_turn = i32_v(ex, "limitTurn");
    let seed = u32_v(ex, "seed");
    let random_state_seq = exam_rec.setup_states[0];

    let need_schedule = ex
        .get("turnTypeList")
        .and_then(Value::as_array)
        .is_none_or(|a| a.len() < limit_turn as usize);
    let deck_orders: Vec<Cell> = deck.iter().map(|c| data!(i32_v(c, "fixedDeckOrder"))).collect();
    let weights = if need_schedule {
        data!({
            "vocal": i32_v(ex, "vocalConfigParameter"),
            "dance": i32_v(ex, "danceConfigParameter"),
            "visual": i32_v(ex, "visualConfigParameter"),
        })
    } else {
        Cell::Null
    };
    let prep = engine_core::audit_setup::audit_prepare(&data!({
        "limitTurn": limit_turn,
        "seed": seed,
        "randomState": random_state_seq,
        "deckOrder": Cell::array(deck_orders),
        "weights": weights,
    }))
    .map_err(|e| vec![format!("prepare failed: {e}")])?;

    let order: Vec<usize> = arr(&prep["order"])
        .iter()
        .map(|v| n(v) as usize)
        .collect();
    let post_state = prep["randomState"].as_u64().unwrap_or(0) as u32;
    let shuffled: Vec<Value> = order
        .iter()
        .map(|&i| {
            let c = &deck[i];
            let mut m = Map::new();
            m.insert("id".into(), Value::String(str_v(c, "id").to_owned()));
            m.insert("upgradeCount".into(), Value::from(i32_v(c, "upgradeCount")));
            m.insert("customizeCount".into(), Value::from(i32_v(c, "customizeCount")));
            m.insert("fixedDeckOrder".into(), Value::from(i32_v(c, "fixedDeckOrder")));
            if let Some(g) = c.get("guid").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                m.insert("guid".into(), Value::String(g.to_owned()));
            }
            if let Some(v) = c.get("customizePath").filter(|v| !v.is_null()) {
                m.insert("customizePath".into(), v.clone());
            }
            if let Some(v) = c.get("customizeGrowEffectIds").filter(|v| v.is_array()) {
                m.insert("customizeGrowEffectIds".into(), v.clone());
            }
            if let Some(v) = c.get("dynamicGrowEffectIds").filter(|v| v.is_array()) {
                m.insert("dynamicGrowEffectIds".into(), v.clone());
            }
            if let Some(v) = c.get("effectGroupIdList").filter(|v| v.is_array()) {
                m.insert("effectGroupIdList".into(), v.clone());
            }
            Value::Object(m)
        })
        .collect();

    let configured_targets: Vec<String> = if need_schedule {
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
    let turn_targets: Vec<String> = turns
        .iter()
        .map(|t| {
            let idx = (t.turn.max(1) as usize - 1).min(configured_targets.len().saturating_sub(1));
            configured_targets
                .get(idx)
                .cloned()
                .unwrap_or_else(|| "vocal".into())
        })
        .collect();
    let turn_permils: Vec<i32> = turns.iter().map(|t| t.bonus_permil).collect();

    let start_cand = replay_start_with(exam_rec, seq_id, fields).map_err(|e| vec![e])?;
    let start = start_cand.as_ref().filter(|st| {
        replay_start_state_needed(
            st,
            &shuffled,
            post_state,
            i32_v(ex, "stamina"),
            i32_v(ex, "maxStamina"),
        )
    });
    let play_hints = checkpoint_play_hints(exam_rec, seq_id);
    let native_created = native_created_with(exam_rec, seq_id, fields).map_err(|e| vec![e])?;
    let entry_grows = entry_grows_from_log(log, master);
    let turn_gimmicks = compile_gimmick_group(master, str_v(ex, "gimmickId"));
    let history_actions = load_bundle_history_actions(bundle, ex).map_err(|e| vec![e])?;
    let mut history_cursor = 0usize;
    if start_cand.is_some() {
        if let Some(actions) = &history_actions {
            while actions.get(history_cursor).is_some_and(|a| a.action_type == 4) {
                history_cursor += 1;
            }
        }
    }

    let mut choices_by_play = Map::new();
    for t in &turns {
        for (ord, targets) in t.play_move_targets.iter().enumerate() {
            let list: Vec<Value> = targets
                .iter()
                .map(|mt| serde_json::json!({ "id": mt.id, "subscription": mt.subscription }))
                .collect();
            choices_by_play.insert(format!("{}:{ord}", t.turn), Value::Array(list));
        }
    }

    let replay_mode = replay_modes.get(seq_id).copied();
    let exam_type = str_v(ex, "examType");
    let auto_select_context = if replay_mode == Some(false)
        && matches!(exam_type, "Contest" | "Competition")
    {
        serde_json::json!({
            "examType": exam_type,
            "planType": ex.get("planType").cloned().unwrap_or(Value::Null),
            "mainEffectType": exam_rec.input.get("player").and_then(|p| p.get("mainEffectType")).cloned().unwrap_or(Value::Null),
        })
    } else {
        Value::Null
    };

    let setting = master.row("ExamSetting", "p_exam_setting-1");
    let turn_end_rec = if setting["examTurnEndRecoveryStamina"].is_null() {
        2
    } else {
        n(&setting["examTurnEndRecoveryStamina"])
    };

    let history_json = history_actions.as_ref().map(|acts| {
        Value::Array(
            acts.iter()
                .map(|a| serde_json::json!({ "type": a.action_type, "indexes": a.indexes }))
                .collect(),
        )
    });

    let mut opts = serde_json::json!({
        "audit": true,
        "strict": true,
        "planType": ex.get("planType").cloned().unwrap_or(Value::Null),
        "planIgnoreProduceCardWhiteList": ex.get("planIgnoreProduceCardWhiteList").cloned().unwrap_or(Value::Null),
        "produceCardBlackList": ex.get("produceCardBlackList").cloned().unwrap_or(Value::Null),
        "nativeCreatedCards": native_created,
        "randomState": start.and_then(|s| s.get("randomState")).and_then(Value::as_u64).unwrap_or(post_state as u64),
        "limitTurn": limit_turn,
        "limitBorder": i32_v(ex, "limitBorder"),
        "drawPerTurn": 3,
        "stamina": start.and_then(|s| s.get("stamina")).and_then(Value::as_i64).unwrap_or(i32_v(ex, "stamina") as i64),
        "maxStamina": start.and_then(|s| s.get("maxStamina")).and_then(Value::as_i64).unwrap_or(i32_v(ex, "maxStamina") as i64),
        "block": i32_v(ex, "block"),
        "playPerTurn": 1,
        "supportCards": ex.get("supportCards").cloned().unwrap_or_else(|| Value::Array(vec![])),
        "drinks": ex.get("drinks").cloned().unwrap_or_else(|| Value::Array(vec![])),
        "initialUsedSupportCards": initial_used_support_cards(exam_rec, seq_id),
        "autoEndTurn": false,
        "turnEndStaminaRecovery": turn_end_rec,
        "startTurn": 1,
        "parameterRouting": "turn",
        "turnTargets": turn_targets,
        "turnPermils": turn_permils,
        "attributePermils": {
            "vocal": i32_v(ex, "vocalBonusPermil"),
            "dance": i32_v(ex, "danceBonusPermil"),
            "visual": i32_v(ex, "visualBonusPermil"),
        },
        "turnGimmicks": turn_gimmicks,
        "rules": { "handLimit": 5, "blockResetAtTurnEnd": false, "aggressiveResetAtTurnEnd": false },
        "items": ex.get("pItems").cloned().unwrap_or_else(|| Value::Array(vec![])),
        "entryGrows": entry_grows,
        "autoSelectContext": auto_select_context,
        "historyActions": history_json.unwrap_or(Value::Null),
        "historyCursor": history_cursor,
        "choicesByPlay": Value::Object(choices_by_play),
        "mainStartSeen": start_cand.is_some(),
        "skipInitialTurnStart": start.is_some(),
    });
    let obj = opts.as_object_mut().unwrap();
    if let Some(st) = start {
        obj.insert("start".into(), st.clone());
    } else {
        obj.insert("start".into(), Value::Null);
        obj.insert(
            "initialHand".into(),
            Value::Array(shuffled.iter().take(3).cloned().collect()),
        );
        obj.insert(
            "deck".into(),
            Value::Array(shuffled.iter().skip(3).cloned().collect()),
        );
    }

    let opts_cell = to_cell(&opts).map_err(|e| vec![e])?;
    let mut engine = SimCore::<AuditObserver, HistoryReplaySelect>::from_opening_cell(
        Arc::clone(master),
        opts_cell,
    )
    .map_err(|e| vec![format!("SimCore::from_opening_cell failed: {e}")])?;
    if !engine.observer().unsupported.is_empty() {
        return Err(vec![format!(
            "unsupported rules: {:?}",
            engine.observer().unsupported
        )]);
    }

    let has_history = history_actions.is_some();
    let explicit_turn_ends: HashSet<i32> = exam_rec
        .checkpoints
        .iter()
        .filter(|c| {
            str_v(c, "sequenceId") == seq_id
                && str_v(c, "commandType") == "TurnEnd"
                && c.get("currentTurn").is_some_and(Value::is_i64)
        })
        .map(|c| i32_v(c, "currentTurn"))
        .collect();
    let turn_start_targets: HashMap<i32, &[MoveTarget]> = turns
        .iter()
        .map(|t| (t.turn, t.turn_start_move_targets.as_slice()))
        .collect();

    let mut play_probes: HashMap<(i32, usize), AuditProbe> = HashMap::new();
    fn collect_probes(
        engine: &mut SimCore<AuditObserver, HistoryReplaySelect>,
        play_probes: &mut HashMap<(i32, usize), AuditProbe>,
    ) -> R<()> {
        for p in engine.observer_mut().take_probes() {
            let key = (p.after.turn, p.after.played_turn_ordinal);
            if play_probes.contains_key(&key) {
                return Err(format!("duplicate native play probe {}:{}", key.0, key.1));
            }
            play_probes.insert(key, p);
        }
        Ok(())
    }

    let mut post_pop_compared = 0usize;
    let mut failures: Vec<String> = Vec::new();
    let empty_mt = Cell::array(Vec::new());

    for t in &turns {
        let mut next_drink = 0usize;
        let run_drinks = |until_card: usize,
                          next_drink: &mut usize,
                          engine: &mut SimCore<AuditObserver, HistoryReplaySelect>,
                          play_probes: &mut HashMap<(i32, usize), AuditProbe>|
         -> R<()> {
            while *next_drink < t.drinks.len() && t.drinks[*next_drink].before_card_index <= until_card
            {
                let d = &t.drinks[*next_drink];
                *next_drink += 1;
                let mt = (!d.move_targets.is_empty()).then(|| move_targets_to_cell(&d.move_targets));
                engine.drink_audit(&d.drink_id, mt.as_ref(), has_history.then_some(2))?;
                collect_probes(engine, play_probes)?;
            }
            Ok(())
        };

        for (play_ord, p) in t.plays.iter().enumerate() {
            if let Err(e) = run_drinks(play_ord, &mut next_drink, &mut engine, &mut play_probes)
            {
                return Err(vec![format!("T{} drink: {e}", t.turn)]);
            }
            let play_key_str = format!("{}:{play_ord}", t.turn);
            let play_key = (t.turn, play_ord);
            let hint = play_hints.get(&play_key_str);
            let want_up = hint.map(|h| h.upgrade_count).or(p.upgrade);
            let Some(cp) = post_pop.get(&play_key_str) else {
                return Err(vec![format!("T{} play {} missing post-pop checkpoint", t.turn, play_ord + 1)]);
            };

            if !play_probes.contains_key(&play_key)
                && str_v(cp, "statePhase") == "TurnEnd"
                && engine.turn() == t.turn
                && !engine.is_finished()
            {
                let automatic = !explicit_turn_ends.contains(&t.turn);
                let hold_rel = turn_start_targets
                    .get(&(t.turn + 1))
                    .copied()
                    .unwrap_or_default();
                let hold_cell = move_targets_to_cell(hold_rel);
                engine
                    .end_turn_audit(
                        automatic,
                        Some(&empty_mt),
                        Some(&hold_cell),
                        (has_history && !automatic).then_some(3),
                    )
                    .map_err(|e| vec![format!("T{} turn boundary: {e}", t.turn)])?;
                collect_probes(&mut engine, &mut play_probes).map_err(|e| vec![e])?;
            }

            if !play_probes.contains_key(&play_key) {
                if hint.is_some_and(|h| h.play_command_type == "UsePool") {
                    return Err(vec![format!(
                        "T{} forced {}: no native UsePool probe",
                        t.turn, p.id
                    )]);
                }
                let hn = engine.hand_len();
                let idx = (0..hn)
                    .find(|&i| {
                        let h = engine.hand_card_handle(i);
                        engine.card_id_of(h) == p.id
                            && want_up.is_none_or(|u| engine.card_up_of(h) == u)
                            && hint.is_none_or(|hi| card_matches_hint(&engine, h, hi))
                    })
                    .or_else(|| {
                        if hint.is_none() {
                            (0..hn).find(|&i| {
                                let h = engine.hand_card_handle(i);
                                engine.card_id_of(h) == p.id
                                    && want_up.is_none_or(|u| engine.card_up_of(h) == u)
                            })
                        } else {
                            None
                        }
                    })
                    .or_else(|| {
                        hint.filter(|h| !h.guid.is_empty()).and_then(|hi| {
                            (0..hn).find(|&i| {
                                let h = engine.hand_card_handle(i);
                                engine.card_id_of(h) == p.id
                                    && engine.observer().guid_of(h) == Some(hi.guid.as_str())
                                    && want_up.is_none_or(|u| engine.card_up_of(h) == u)
                            })
                        })
                    });
                let Some(idx) = idx else {
                    return Err(vec![format!(
                        "T{} {}#{:?} not in modeled hand",
                        t.turn, p.id, want_up
                    )]);
                };
                engine
                    .play_audit(idx, true, has_history.then_some(1))
                    .map_err(|e| vec![format!("T{} {}: {e}", t.turn, p.id)])?;
                collect_probes(&mut engine, &mut play_probes).map_err(|e| vec![e])?;
            }

            let Some(probe) = play_probes.remove(&play_key) else {
                return Err(vec![format!(
                    "T{} {}: modeled play probe unavailable",
                    t.turn, p.id
                )]);
            };
            if let Some(hi) = hint {
                if probe.played_forced != (hi.play_command_type == "UsePool") {
                    return Err(vec![format!(
                        "T{} {}: play origin mismatch (forced={}, expected {})",
                        t.turn, p.id, probe.played_forced, hi.play_command_type
                    )]);
                }
                let pguid = probe.played_guid.as_deref().unwrap_or("");
                if !hi.guid.is_empty() && pguid != hi.guid {
                    return Err(vec![format!(
                        "T{} {}: played GUID {} != {}",
                        t.turn, p.id, pguid, hi.guid
                    )]);
                }
            }
            let diffs = compare_post_pop(master, &probe.after, &probe.effect_states, cp, fields);
            post_pop_compared += 1;
            if !diffs.is_empty() {
                failures.push(format!("T{} play {}: {}", t.turn, play_ord + 1, diffs.join(", ")));
            }
        }

        if let Err(e) = run_drinks(t.plays.len(), &mut next_drink, &mut engine, &mut play_probes)
        {
            return Err(vec![format!("T{} tail drink: {e}", t.turn)]);
        }
        if !engine.is_finished() && engine.turn() == t.turn {
            let automatic = !explicit_turn_ends.contains(&t.turn);
            let hold_rel = turn_start_targets
                .get(&(t.turn + 1))
                .copied()
                .unwrap_or_default();
            let hold_cell = move_targets_to_cell(hold_rel);
            engine
                .end_turn_audit(
                    automatic,
                    Some(&empty_mt),
                    Some(&hold_cell),
                    (has_history && !automatic).then_some(3),
                )
                .map_err(|e| vec![format!("T{} endTurn: {e}", t.turn)])?;
            collect_probes(&mut engine, &mut play_probes).map_err(|e| vec![e])?;
        }
    }

    engine.finalize_audit();

    if !engine.observer().unsupported.is_empty() {
        failures.push(format!(
            "unsupported rules: {:?}",
            engine.observer().unsupported
        ));
    }
    if !engine.observer().native_created_applied
        || !engine.observer().native_created_missing.is_empty()
    {
        failures.push("native-created identity missing or unapplied".into());
    }
    if post_pop_compared != post_pop.len() {
        failures.push(format!(
            "post-pop coverage {post_pop_compared}/{}",
            post_pop.len()
        ));
    }
    if let Some(actions) = &history_actions {
        let cursor = engine.selector().history_cursor.max(0) as usize;
        if !unissued_history_tail_ok(exam_rec, seq_id, actions, cursor, engine.is_finished()) {
            failures.push(format!(
                "history action tail mismatch (cursor={cursor}/{})",
                actions.len()
            ));
        }
    }

    let res = exam_rec.result.as_ref().unwrap();
    let game_total = i32_v(res, "score");
    let game_v = i32_v(res, "vocal");
    let game_d = i32_v(res, "dance");
    let game_vi = i32_v(res, "visual");
    if engine.score_of() != game_total {
        failures.push(format!(
            "total score: model={} != game={game_total}",
            engine.score_of()
        ));
    }
    let sba = engine.score_by_attr();
    if sba[0] != game_v || sba[1] != game_d || sba[2] != game_vi {
        failures.push(format!(
            "per-attr score: model=v{}/d{}/vi{} != game=v{game_v}/d{game_d}/vi{game_vi}",
            sba[0], sba[1], sba[2]
        ));
    }

    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures)
    }
}

pub fn audit_bundle(bundle: &CaptureBundle, master: &Arc<Master>) -> CaptureAuditResult {
    let ev_bytes = match bundle.file("events.jsonl") {
        Some(b) => b,
        None => {
            return CaptureAuditResult {
                id: bundle.id.clone(),
                status: "FAIL".into(),
                clean: 0,
                attempted: 1,
                failed: 1,
                failures: vec![FailureDetail {
                    exam: "-".into(),
                    limit: 0,
                    seed: 0,
                    verdict: "STOP".into(),
                    reasons: vec!["missing events.jsonl".into()],
                }],
            };
        }
    };
    let (events, fields) = match audit_json::parse(ev_bytes) {
        Ok(e) => e,
        Err(err) => {
            return CaptureAuditResult {
                id: bundle.id.clone(),
                status: "FAIL".into(),
                clean: 0,
                attempted: 1,
                failed: 1,
                failures: vec![FailureDetail {
                    exam: "-".into(),
                    limit: 0,
                    seed: 0,
                    verdict: "STOP".into(),
                    reasons: vec![err],
                }],
            };
        }
    };
    let mut replay_modes = HashMap::new();
    for ev in &events {
        let seq = str_v(ev, "sequenceId");
        if let Some(mode) = ev.get("isReplay").and_then(Value::as_bool) {
            if !replay_modes.contains_key(seq) {
                replay_modes.insert(seq.to_owned(), mode);
            }
        }
    }
    let exams = take_exams(events);
    if exams.is_empty() {
        return CaptureAuditResult {
            id: bundle.id.clone(),
            status: "FAIL".into(),
            clean: 0,
            attempted: 1,
            failed: 1,
            failures: vec![FailureDetail {
                exam: "-".into(),
                limit: 0,
                seed: 0,
                verdict: "STOP".into(),
                reasons: vec!["empty capture (no examInput)".into()],
            }],
        };
    }

    let mut clean = 0usize;
    let mut attempted = 0usize;
    let mut failures = Vec::new();
    for ex in &exams {
        let logs = selected_battle_logs(&ex.logs);
        if logs.is_empty() {
            // Match batch/replay pairs where batch row carries result only and replay row carries log:
            if ex.result.is_some() && exams.iter().any(|o| !o.logs.is_empty() && o.result_source_exam_id == ex.exam_id) {
                continue;
            }
            attempted += 1;
            failures.push(FailureDetail {
                exam: str_v(&ex.exam, "characterId").to_owned(),
                limit: i32_v(&ex.exam, "limitTurn"),
                seed: u32_v(&ex.exam, "seed"),
                verdict: "STOP".into(),
                reasons: vec!["capture carries no battleLog for this exam".into()],
            });
            continue;
        }
        for log in logs {
            attempted += 1;
            match audit_one_log(bundle, &replay_modes, &fields, ex, log, master) {
                Ok(()) => clean += 1,
                Err(reasons) => failures.push(FailureDetail {
                    exam: str_v(&ex.exam, "characterId").to_owned(),
                    limit: i32_v(&ex.exam, "limitTurn"),
                    seed: u32_v(&ex.exam, "seed"),
                    verdict: "FAIL".into(),
                    reasons,
                }),
            }
        }
    }
    let failed = failures.len();
    let status = if clean > 0 && failed == 0 && clean == attempted {
        "PASS"
    } else {
        "FAIL"
    };
    CaptureAuditResult {
        id: bundle.id.clone(),
        status: status.into(),
        clean,
        attempted,
        failed,
        failures,
    }
}

/// Audit an entire `.gkc` archive using a single sequential I/O reader + `workers` parallel CPU threads.
pub fn audit_archive(
    archive: &GkcArchive,
    master: &Arc<Master>,
    workers: usize,
    limit: Option<usize>,
) -> R<(CorpusAuditReport, Vec<CaptureAuditResult>)> {
    let t0 = std::time::Instant::now();
    let filter: Option<Vec<usize>> = limit.map(|n| (0..n.min(archive.entries.len())).collect());
    let results = archive.par_for_each(workers, filter.as_deref(), |_entry, bundle| {
        audit_bundle(&bundle, master)
    })?;
    Ok((summarize_results(&results, t0.elapsed().as_millis() as u64), results))
}

/// Audit a raw directory using 1 dedicated sequential reader thread + `workers` parallel CPU threads
/// (prevents HDD seek thrashing!).
pub fn audit_directory(
    src_root: &Path,
    master: &Arc<Master>,
    workers: usize,
    limit: Option<usize>,
) -> R<(CorpusAuditReport, Vec<CaptureAuditResult>)> {
    let t0 = std::time::Instant::now();
    let mut dirs = list_capture_dirs(src_root)?;
    if let Some(lim) = limit {
        dirs.truncate(lim);
    }
    if dirs.is_empty() {
        return Err(format!("no captures in {}", src_root.display()));
    }
    let total = dirs.len();
    let workers = if workers == 0 {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
    } else {
        workers
    }
    .clamp(1, total);

    let (tx, rx) = bounded::<(usize, R<CaptureBundle>)>(workers * 3);
    let results: Vec<std::sync::Mutex<Option<CaptureAuditResult>>> =
        (0..total).map(|_| std::sync::Mutex::new(None)).collect();
    let results_ref = &results;

    thread::scope(|s| {
        s.spawn(move || {
            for (i, dir) in dirs.into_iter().enumerate() {
                let res = read_capture_dir(&dir);
                if tx.send((i, res)).is_err() {
                    break;
                }
            }
        });
        for _ in 0..workers {
            let rx = rx.clone();
            let master = Arc::clone(master);
            s.spawn(move || {
                for (i, item) in rx {
                    let res = match item {
                        Ok(bundle) => audit_bundle(&bundle, &master),
                        Err(e) => CaptureAuditResult {
                            id: format!("#{i}"),
                            status: "FAIL".into(),
                            clean: 0,
                            attempted: 1,
                            failed: 1,
                            failures: vec![FailureDetail {
                                exam: "-".into(),
                                limit: 0,
                                seed: 0,
                                verdict: "STOP".into(),
                                reasons: vec![e],
                            }],
                        },
                    };
                    *results_ref[i].lock().unwrap() = Some(res);
                }
            });
        }
        drop(rx);
    });

    let flat: Vec<CaptureAuditResult> = results
        .into_iter()
        .filter_map(|m| m.into_inner().unwrap())
        .collect();
    Ok((summarize_results(&flat, t0.elapsed().as_millis() as u64), flat))
}

fn summarize_results(results: &[CaptureAuditResult], elapsed_ms: u64) -> CorpusAuditReport {
    let total_captures = results.len();
    let total_clean: usize = results.iter().map(|r| r.clean).sum();
    let total_attempted: usize = results.iter().map(|r| r.attempted).sum();
    let total_failed: usize = results.iter().map(|r| r.failed).sum();
    let failures: Vec<CaptureAuditResult> = results
        .iter()
        .filter(|r| r.failed > 0 || r.status != "PASS")
        .cloned()
        .collect();
    let pass = total_clean > 0 && total_clean == total_attempted && total_failed == 0 && failures.is_empty();
    CorpusAuditReport {
        total_captures,
        total_clean,
        total_attempted,
        total_failed,
        elapsed_ms,
        verdict: if pass { "PASS" } else { "FAIL" }.into(),
        failures,
    }
}
