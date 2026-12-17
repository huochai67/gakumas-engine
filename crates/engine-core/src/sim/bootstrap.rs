//! Direct opening bootstrap (`SimCore::from_opening_cell`) and typed audit/select command entrypoints.
//! Hydrates directly into `SimCore<O, S>` without constructing or executing the legacy `Engine`.
use super::exec::{FastErr, ParamOpts, SmallU16, EVT_NONE};
use super::master::*;
use super::observer::{AuditObserver, SimObserver};
use super::overflow::OverflowState;
use super::select::{ExplicitQueueSelect, HistoryReplaySelect, SelectDriver};
use super::state::*;
use crate::config::Config;
use crate::context::MoveTargets;
use crate::replay::{ChoicesByPlay, History};
use crate::status::Kind as StatusKind;
use crate::{arr, b, data, n, refs, s, tail, take_field, Cell, Master, StanceCounts, R};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

fn default_i(v: &Cell, fallback: i32) -> i32 {
    if v.is_null() {
        fallback
    } else {
        n(v)
    }
}

fn nonzero(v: i32, fallback: i32) -> i32 {
    if v == 0 {
        fallback
    } else {
        v
    }
}

fn item_id(item: &Cell) -> &str {
    item.as_str().unwrap_or_else(|| s(&item["id"]))
}

fn inherit(o: &mut Cell, key: &str, value: &Cell) {
    if o[key].is_null() && !value.is_null() {
        o[key] = value.clone();
    }
}

fn extract_pool(cards: &mut Cell, key: &str) -> Vec<Cell> {
    take_field(cards, key).into_array().unwrap_or_default()
}

fn snapshot_options(opts: &mut Cell, board: &Cell, contest: bool) {
    for key in [
        "randomState",
        "stamina",
        "maxStamina",
        "stance",
        "stanceChangeCount",
        "totalConsumeStamina",
        "statusEffects",
    ] {
        inherit(opts, key, &board[key]);
    }
    if contest {
        inherit(opts, "skipInitialTurnStart", &data!(true));
    } else {
        for key in [
            "planType",
            "planIgnoreProduceCardWhiteList",
            "produceCardBlackList",
            "futureDeck",
            "limitTurn",
            "limitBorder",
            "turnEndStaminaRecovery",
            "playPerTurn",
            "items",
            "drinks",
            "supportCards",
            "initialUsedSupportCards",
            "itemTriggerIds",
            "nativeCreatedCards",
            "entryGrows",
            "initialCards",
            "skipInitialTurnStart",
        ] {
            inherit(opts, key, &board[key]);
        }
    }
    if opts["preStatuses"].is_null() {
        let mut gauges = Vec::new();
        for (kind, turns) in [
            ("enthusiastic", 999),
            ("review", 999),
            ("concentration", 999),
            ("playableValueAdd", 1),
        ] {
            if n(&board[kind]) != 0 {
                gauges.push(data!({"kind":kind, "value":n(&board[kind]), "turns":turns}));
            }
        }
        opts["preStatuses"] = Cell::array(gauges);
    }
    inherit(opts, "startTurn", &board["currentTurn"]);
    if opts["startTurn"].is_null() && opts["baseline"]["CurrentTurn"].is_null() {
        opts["startTurn"] = data!(1);
    }
}

type Timer = (&'static str, i32);

fn timer_of(row: &Cell) -> Option<Timer> {
    let phase = match s(&row["effectType"]) {
        "ProduceExamEffectType_ExamEffectTimer" => "turnStart",
        "ProduceExamEffectType_ExamEffectTimerEndTurn" => "turnEnd",
        _ => return None,
    };
    Some((phase, n(&row["effectValue1"])))
}

fn timer_payload(row: &Cell) -> Vec<&str> {
    let mut ids = refs(&row["chainProduceExamEffectIds"], "id");
    if let Some(id) = row["chainProduceExamEffectId"]
        .as_str()
        .filter(|s| !s.is_empty())
    {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

fn pending_timer(se: &Cell) -> bool {
    se["className"] == "TriggerEffectStatusEffect"
        && !b(&se["triggerId"])
        && !arr(&se["effects"]).is_empty()
}

fn pending_ids(se: &Cell) -> Vec<&str> {
    arr(&se["effects"])
        .iter()
        .filter_map(|e| e["id"].as_str().filter(|s| !s.is_empty()))
        .collect()
}

#[derive(Default)]
struct TimerEvidence {
    pending: usize,
    spent: i32,
    master_timers: HashSet<Timer>,
    item_timers: HashSet<Timer>,
}

fn positive_id_num(v: &str) -> Option<i32> {
    if v.starts_with('0') || !v.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    v.parse().ok()
}

#[derive(Default)]
struct CapturedTriggerInputs<'a> {
    phase: &'a str,
    value: i32,
    field_type: &'a str,
    field_value: i32,
    search_id: &'a str,
}

impl<'a> CapturedTriggerInputs<'a> {
    fn from_row(row: &'a Cell) -> Self {
        Self {
            phase: s(&row["phaseTypes"][0]),
            value: n(&row["phaseValues"][0]),
            field_type: s(&row["fieldStatusTypes"][0]),
            field_value: n(&row["fieldStatusValues"][0]),
            search_id: s(&row["produceCardSearchId"]),
        }
    }

    fn captured(id: &str) -> Self {
        if let Some(value) = id
            .strip_prefix("e_trigger-exam_review_up_interval-")
            .and_then(|v| v.strip_suffix("-exam_review"))
            .and_then(positive_id_num)
        {
            return Self {
                phase: "ProduceExamPhaseType_ExamReviewUpInterval",
                value,
                ..Self::default()
            };
        }
        if let Some((interval, threshold)) = id
            .strip_prefix("e_trigger-exam_play_turn_count_interval-")
            .and_then(|v| v.strip_suffix("-p_card_search-target"))
            .and_then(|v| v.split_once("-full_power_point_get_sum_up-"))
        {
            if threshold.bytes().all(|b| b.is_ascii_digit()) {
                if let (Some(value), Ok(field_value)) =
                    (positive_id_num(interval), threshold.parse())
                {
                    return Self {
                        phase: "ProduceExamPhaseType_ExamPlayTurnCountInterval",
                        value,
                        field_type: "ProduceExamFieldStatusType_FullPowerPointGetSumUp",
                        field_value,
                        search_id: "p_card_search-target",
                    };
                }
            }
        }
        Self::default()
    }
}

fn resolve_enchant_effect(master: &Master, id: &str, native: &[Cell]) -> Option<Cell> {
    if let Some(row) = native.iter().find(|row| row["id"] == id) {
        if tail(s(&row["effectType"])) == "ExamReviewCountAdd" {
            let mut resolved = row.clone();
            resolved["effectType"] = "ProduceExamEffectType_ExamReviewCountAdd".into();
            return Some(resolved);
        }
    }
    let (search, suffix) = id
        .strip_prefix("e_effect-exam_add_grow_effect-")?
        .split_once("-all-0_0-")?;
    if !search.starts_with("p_card_search-")
        || master.search(search).is_null()
        || !suffix.starts_with("g_effect-")
    {
        return None;
    }
    let mut start = 0;
    let mut grows = Vec::new();
    for (end, _) in suffix.match_indices("-g_effect-") {
        grows.push(&suffix[start..end]);
        start = end + 1;
    }
    if grows.is_empty() {
        return None;
    }
    grows.push(&suffix[start..]);
    let mut base = None;
    let prefix = &id[..id.len() - suffix.len()];
    for gid in &grows {
        let part = master.effect(&format!("{prefix}{gid}"));
        let ids = arr(&part["produceCardGrowEffectIds"]);
        if part["effectType"] != "ProduceExamEffectType_ExamAddGrowEffect"
            || part["produceCardSearchId"] != search
            || crate::tail(s(&part["pickRangeType"])) != "All"
            || n(&part["pickCountMin"]) != 0
            || n(&part["pickCountMax"]) != 0
            || ids.len() != 1
            || s(&ids[0]) != *gid
            || master.grow(gid).is_null()
        {
            return None;
        }
        base.get_or_insert(part);
    }
    let mut eff = base?.clone();
    eff["id"] = id.into();
    eff["produceCardGrowEffectIds"] = data!(grows);
    Some(eff)
}

fn opening_item_effect_counts(master: &Master, items: &Cell, status_effects: &Cell) -> Vec<Cell> {
    let Some(statuses) = status_effects.as_array() else {
        return Vec::new();
    };
    let mut groups: Vec<(String, Vec<&str>, Cell)> = Vec::new();
    for item in arr(items) {
        let iid = item_id(item);
        for e in master.item_effects(iid) {
            let count = n(&e["effectCount"]);
            if !s(&e["effectType"]).ends_with("ExamStatusEnchant") || count <= 0 {
                continue;
            }
            let row = master.enchant(s(&e["produceExamStatusEnchantId"]));
            if row.is_null() {
                continue;
            }
            let trig_id = s(&row["produceExamTriggerId"]);
            let ids = refs(&row["produceExamEffectIds"], "produceExamEffectId");
            if let Some((_, _, group)) = groups
                .iter_mut()
                .find(|(t, eff, _)| t == trig_id && *eff == ids)
            {
                let cur = n(&group["count"]);
                group["count"] = data!(cur + count);
            } else {
                let effects: Vec<_> = ids
                    .iter()
                    .map(|id| master.effect(id))
                    .filter(|e| !e.is_null())
                    .collect();
                let group = data!({
                    "trigger": master.trigger(trig_id),
                    "count": count,
                    "remaining": 0,
                    "nativeCount": 0,
                    "effects": effects
                });
                groups.push((trig_id.to_owned(), ids, group));
            }
        }
    }
    for st in statuses {
        let trig = s(&st["triggerId"]);
        for (t, ids, group) in &mut groups {
            if t == trig
                && arr(&st["effects"])
                    .iter()
                    .map(|e| s(&e["id"]))
                    .eq(ids.iter().copied())
            {
                let rem = n(&group["remaining"]);
                let nc = n(&group["nativeCount"]);
                group["remaining"] = data!(rem + n(&st["uses"]).max(0));
                group["nativeCount"] = data!(nc + 1);
                break;
            }
        }
    }
    groups.into_iter().map(|(_, _, g)| g).collect()
}

fn normalized_grow(master: &Master, input: &Cell) -> Cell {
    if let Some(id) = input.as_str() {
        return master.grow(id).clone();
    }
    let id = ["id", "growEffectId"]
        .into_iter()
        .map(|k| s(&input[k]))
        .find(|v| !v.is_empty())
        .unwrap_or("");
    let ty = ["effectType", "growType"]
        .into_iter()
        .map(|k| s(&input[k]))
        .find(|v| !v.is_empty())
        .unwrap_or("");
    if id.is_empty() && ty.is_empty() {
        return Cell::Null;
    }
    crate::master::grow_modifier(input)
}

fn resolve_card_custom_modifiers(
    master: &Master,
    grow_pins: &Cell,
    row: &Cell,
    id: &str,
    up: i32,
    cust_count: i32,
) -> R<(Vec<Cell>, bool)> {
    if let Some(captured) = row["customizeGrowEffectIds"].as_array() {
        if captured.is_empty() {
            return Ok((Vec::new(), false));
        }
        let captured_ids: Vec<&str> = captured.iter().map(s).collect();
        let resolved = master.rebind_grows(id, up, cust_count, &captured_ids)?;
        let mut mods = Vec::new();
        if let Some(ids) = resolved {
            for gid in ids {
                let m = master.grow(gid);
                if m.is_null() {
                    return Err(format!("unresolved captured grow {gid} on {id}"));
                }
                mods.push(m.clone());
            }
        } else {
            for gid in captured {
                let m = normalized_grow(master, gid);
                if m.is_null() {
                    return Err(format!("unresolved captured grow {gid} on {id}"));
                }
                mods.push(m);
            }
        }
        return Ok((mods, false));
    }
    if cust_count == 0 || master.card(id, up).is_null() {
        return Ok((Vec::new(), false));
    }
    if let Some(pin) = grow_pins
        .as_object()
        .filter(|pins| !pins.is_empty())
        .and_then(|pins| pins.get(&format!("{id}#{up}#{cust_count}")))
        .and_then(Cell::as_array)
    {
        let mut mods = Vec::with_capacity(pin.len());
        for g in pin {
            let m = normalized_grow(master, g);
            if m.is_null() {
                return Err(format!("unresolved pinned grow {g} on {id}"));
            }
            mods.push(m);
        }
        return Ok((mods, false));
    }
    let path = row["customizePath"].as_i64().map(|v| v as i32);
    let custom = master.customization(id, up, cust_count, path);
    if cust_count > 0 && b(&custom["ambiguous"]) {
        return Ok((Vec::new(), true));
    }
    Ok((arr(&custom["modifiers"]).to_vec(), false))
}

#[derive(Default)]
struct OpeningCardInfo {
    guid: Option<Arc<str>>,
    dynamic_ids: Vec<Arc<str>>,
    entry_ids: Vec<Arc<str>>,
    growth_enchant_override: Option<u16>,
    growth_progress: Option<(u16, crate::card::GrowthCounters)>,
    has_explicit_lesson_val: bool,
    has_explicit_lesson_hit: bool,
}

struct BootstrapCtx<'a> {
    master: &'a Arc<Master>,
    fm: &'a FastMaster,
    cfg: &'a Config,
    card_info: Vec<OpeningCardInfo>,
    setup_dynamic_grows_from_initial: bool,
}

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
    pub(crate) fn fast_err_to_string(&mut self, err: FastErr) -> String {
        if let Some(msg) = self.take_last_error() {
            return msg;
        }
        match err {
            FastErr::ScoreLimit => "SCORE_LIMIT".to_owned(),
            FastErr::Illegal => "illegal action".to_owned(),
            FastErr::Unsupported => self
                .unmodeled()
                .last()
                .cloned()
                .unwrap_or_else(|| "unsupported rule".to_owned()),
            FastErr::SelectRequired => "SELECT_REQUIRED".to_owned(),
            FastErr::InvalidSelect => "invalid Select".to_owned(),
            FastErr::HistoryMismatch => "native replay action mismatch".to_owned(),
            FastErr::MissingIdentity => "missing native created-card identity".to_owned(),
        }
    }

    /// Construct `SimCore<O, S>` directly from an opening JSON/`Cell` without executing legacy `Engine`.
    pub fn from_opening_cell(master: Arc<Master>, opts: Cell) -> R<Self> {
        Self::boot_from_cell::<false>(master, opts).map(|(core, ..)| core)
    }

    pub(super) fn boot_from_cell<const TEMPLATE: bool>(
        master: Arc<Master>,
        mut opts: Cell,
    ) -> R<(Self, Config, Cell, Cell)> {
        if !opts.is_object() {
            return Err("engine options must be an object".into());
        }
        let contest = opts.get("start").is_some();
        let mut start = take_field(&mut opts, "start");
        let mut capture = take_field(&mut opts, "capture");
        if !capture.is_null() && contest {
            return Err("provide a capture or a contest start, not both".into());
        }
        if !start.is_null() || !capture.is_null() {
            let board = if contest { &mut start } else { &mut capture };
            snapshot_options(&mut opts, board, contest);
            if opts["deck"].is_null() || opts["initialHand"].is_null() {
                let ui_hand = if !contest {
                    take_field(&mut board["uiPools"], "hand")
                } else {
                    Cell::Null
                };
                let pools = if contest { board } else { &mut board["pools"] };
                if opts["deck"].is_null() {
                    opts["deck"] = take_field(pools, "deck");
                }
                if opts["initialHand"].is_null() {
                    opts["initialHand"] = if arr(&ui_hand).is_empty() {
                        take_field(pools, "hand")
                    } else {
                        ui_hand
                    };
                }
            }
        }
        if contest && opts["startTurn"].is_null() && opts["baseline"]["CurrentTurn"].is_null() {
            opts["startTurn"] = data!(1);
        }
        let skip = b(&opts["skipInitialTurnStart"]);
        let has_initial_state = b(&opts["initialState"]);
        let hand_rows = extract_pool(&mut opts, "initialHand");
        let deck_rows = extract_pool(&mut opts, "deck");
        let future_rows = extract_pool(&mut opts, "futureDeck");
        let statuses = take_field(&mut opts, "statusEffects");
        let pre = take_field(&mut opts, "preStatuses");
        let items = take_field(&mut opts, "items");
        let entry = take_field(&mut opts, "entryGrows");
        let initial = take_field(&mut opts, "initialCards");
        let drink_rows = extract_pool(&mut opts, "drinks");
        let native = take_field(&mut opts, "nativeCreatedCards");
        let strict = b(&opts["strict"]);
        let require_identity = strict && !native.is_null();
        let used_supports = extract_pool(&mut opts, "initialUsedSupportCards");
        let base = take_field(&mut opts, "baseline");
        if opts.get("judgeWeights").is_none() {
            inherit(&mut opts, "judgeWeights", &base["judgeWeights"]);
        }
        inherit(&mut opts, "turnTargets", &base["turnTargets"]);

        let cfg = Config::new(&master.rules, &mut opts);
        let fm_ref = master.fast();
        let fm_ptr = fm_ref as *const FastMaster;
        let mut round = FastRound::from_config(&cfg, strict, &master, fm_ref);
        let mut overflow: Option<Box<OverflowState>> = None;

        // Deduplicate and compile drinks
        let mut drinks_inline = [FastDrink::default(); MAX_DRINKS];
        let mut n_drinks_total = 0usize;
        for row in drink_rows {
            let drink = crate::Drink::new(row)?;
            let id = drink.id();
            if let Some(pos) = round.drink_ids.iter().position(|d| d.as_ref() == id) {
                if pos < MAX_DRINKS {
                    drinks_inline[pos].uses += 1;
                } else {
                    let ov = overflow.get_or_insert_with(|| Box::new(OverflowState::default()));
                    let d = &mut ov.extra_drinks[pos - MAX_DRINKS];
                    d.uses += 1;
                }
            } else {
                let uses = drink.uses;
                let span = fm_ref.drink_effects_map.get(id).copied().unwrap_or((0, 0));
                let h = drink.id_hash();
                let timing = master.drink_timing_class(id);
                round.drink_ids.push(Arc::from(id));
                if n_drinks_total < MAX_DRINKS {
                    drinks_inline[n_drinks_total] = FastDrink { uses };
                    round.drink_spans[n_drinks_total] = span;
                    round.drink_hashes[n_drinks_total] = h;
                    round.drink_timing[n_drinks_total] = timing;
                } else {
                    overflow
                        .get_or_insert_with(|| Box::new(OverflowState::default()))
                        .extra_drinks
                        .push(FastDrink { uses });
                    round.extra_drink_spans.push(span);
                    round.extra_drink_hashes.push(h);
                    round.extra_drink_timing.push(timing);
                }
                n_drinks_total += 1;
            }
        }

        let ng = round.gimmicks.len();
        if ng > 16 {
            let extra = ng - 16;
            let ov = overflow.get_or_insert_with(|| Box::new(OverflowState::default()));
            ov.extra_gimmick_done = vec![false; extra];
            ov.extra_gimmick_turn_fired = vec![false; extra];
            ov.extra_gimmick_uses = vec![-1i8; extra];
        }
        let mut turn_used_supports = 0u16;
        for (i, sc) in cfg.support_cards.iter().enumerate() {
            if i < round.supports.len()
                && round.supports[i].id_idx < 16
                && used_supports.contains(&sc["supportCardId"])
            {
                turn_used_supports |= 1u16 << round.supports[i].id_idx;
            }
        }

        let rng = n(&opts["randomState"]) as u32;
        let mut limit_turn = nonzero(n(&opts["limitTurn"]), 12);
        if opts["limitTurn"].is_null() {
            limit_turn = default_i(&base["LimitTurn"], limit_turn);
        }
        let turn_start_limit_turn = limit_turn as i16;
        let limit_border = n(&opts["limitBorder"]).max(0);
        let draw_per_turn = nonzero(n(&opts["drawPerTurn"]), cfg.settings.turn_start_distribute);
        let play_per_turn = default_i(&opts["playPerTurn"], 1);
        let auto_end_turn = opts["autoEndTurn"].as_bool() != Some(false);
        let mut max_stamina = default_i(&opts["maxStamina"], 39);
        let stamina = default_i(&base["Stamina"], default_i(&opts["stamina"], max_stamina));
        max_stamina = default_i(&base["MaxStamina"], max_stamina);
        let turn = default_i(&opts["startTurn"], n(&base["CurrentTurn"]));
        let block = n(&base["Block"]);
        let judge_parameter = n(&base["JudgeParameter"]);
        let total_consume_stamina = n(&opts["totalConsumeStamina"]);
        let p = &opts["parameter"];
        let param = [n(&p["vocal"]), n(&p["dance"]), n(&p["visual"])];
        let stance_ty = n(&opts["stance"]["type"]) as i8;
        let stance_step = default_i(&opts["stance"]["step"], 1) as i8;
        let sc = StanceCounts::load(&opts["stanceChangeCount"], stance_ty as i32);

        let st = FastState {
            turn,
            limit_turn,
            limit_border,
            play_count: 0,
            play_per_turn,
            draw_per_turn,
            max_stamina,
            stamina,
            block,
            judge_parameter,
            turn_score: 0,
            full_power_point: 0,
            full_power_point_sum: 0,
            total_consume_stamina,
            block_consumption_sum: 0,
            review_consumption_sum: 0,
            concentration_consumption_sum: 0,
            gimmick_enthusiastic: 0,
            gimmick_zeal: 0,
            base_plays_spent: 0,
            boundary_card_score: 0,
            rng,
            stance_ty,
            stance_step,
            auto_end_turn,
            unsupported: false,
            strict_select_replay: false,
            stance_counts: [
                sc.get("concentration") as i16,
                sc.get("preservation") as i16,
                sc.get("fullPower") as i16,
                sc.get("overPreservation") as i16,
                sc.get("total") as i16,
                sc.get("cardDriven") as i16,
            ],
            param,
            score_by_attr: [0; 3],
            played_len: 0,
            last_played_card: NONE8,
            n_drinks: n_drinks_total.min(MAX_DRINKS) as u8,
            drinks: drinks_inline,
            concentration: 0,
            review: 0,
            review_grant_turn: -1,
            aggressive: 0,
            playable_add: 0,
            playable_add_tick: false,
            playable_add_grant: -1,
            layer_mask: 0,
            n_layers: 0,
            hand_len: 0,
            deck_len: 0,
            grave_len: 0,
            lost_len: 0,
            hold_len: 0,
            hand: [0; 16],
            hold: [0; 16],
            deck: [0; MAX_CARDS],
            grave: [0; MAX_CARDS],
            lost: [0; MAX_CARDS],
            gimmick_done: 0,
            gimmick_turn_fired: 0,
            gimmick_uses: [-1; 16],
            turn_used_supports,
            active_enchant: NONE16,
            playing: NONE8,
            effect_source_card: NONE8,
            deferred_aggressive: 0,
            batch_aggressive: 0,
            batch_depth: 0,
            defer_score_limit: false,
            aggressive_pending: false,
            in_aggressive_dispatch: false,
            in_play_card: false,
            in_turn_boundary: false,
            in_turn_end: false,
            in_turn_start: false,
            in_turn_start_seq: false,
            in_gimmick: false,
            in_scheduled: false,
            in_status_change: false,
            using_drink: false,
            auto_ended: false,
            non_lesson_source: false,
            effect_stamina_reduced: false,
            resolving_play_triggers: false,
            suppress_boundary_fp_exit: false,
            turn_start_stance_trans: false,
            scheduled_src: 0,
            turn_start_limit_turn,
            fp_payout_paid_turn: -1,
            pending_conc: i32::MIN,
            effect_stance_ty: -1,
            effect_stance_step: 0,
            eg_block: i32::MIN,
            eg_conc: i32::MIN,
            eg_aggr: i32::MIN,
            eg_fpp: i32::MIN,
            eg_review: i32::MIN,
            pre_pay_stamina: i32::MIN,
            pending_arrivals_len: 0,
            pending_arrivals: [0; 16],
            phase_queue_len: 0,
            phase_queue: [0; MAX_ENCHANTS],
            deferred_after_len: 0,
            deferred_after: [(0, NONE16); 16],
            force_play_len: 0,
            force_plays: [(0, 0); 16],
            pending_grows_len: 0,
            pending_grows: [(0, 0, false); 16],
            phase_masks: [0; PHASE_COUNT],
            watch_present: 0,
            n_enchants: 0,
            n_sched: 0,
            n_cards: 0,
            sched: [FastSched::default(); MAX_SCHED],
            layers: [FastLayer::default(); MAX_LAYERS],
            enchants: [FastEnchant::default(); MAX_ENCHANTS],
            cards: [FastCard::default(); MAX_CARDS],
        };

        let mut observer = O::default();
        observer.init_opening(&native, require_identity);
        let mut selector = S::default();
        selector.init_opening(&opts);

        let mut core = Self {
            master: Arc::clone(&master),
            fm: fm_ptr,
            round: Arc::new(round),
            select_rec: std::ptr::null_mut(),
            overflow,
            observer,
            selector,
            st,
        };

        if cfg.settings.hand_limit > 16 || cfg.settings.hold_limit > 16 {
            core.promote_pools_to_overflow();
        }

        let mut bctx = BootstrapCtx {
            master: &master,
            fm: fm_ref,
            cfg: &cfg,
            card_info: Vec::with_capacity(hand_rows.len() + deck_rows.len() + 8),
            setup_dynamic_grows_from_initial: false,
        };

        // Add initialHand, deck, and futureDeck cards
        for row in &hand_rows {
            let c = core.boot_add_card(row, &mut bctx)?;
            core.boot_push_pile(0, c);
        }
        for row in &deck_rows {
            let c = core.boot_add_card(row, &mut bctx)?;
            core.boot_push_pile(1, c);
        }
        for layer in future_rows {
            if let Some(rows) = layer.into_array() {
                let mut ids = Vec::with_capacity(rows.len());
                for row in &rows {
                    ids.push(core.boot_add_card(row, &mut bctx)?);
                }
                core.ensure_overflow().future_deck.push(ids);
            }
        }

        // Hydrate baseline Statuses
        for st_row in arr(&base["Statuses"]) {
            let kind = s(&st_row["kind"]);
            core.boot_apply_status_snapshot(
                kind,
                n(&st_row["value"]),
                nonzero(n(&st_row["turns"]), 999),
                n(&st_row["uses"]),
                s(&st_row["searchId"]),
            )?;
        }

        // Hydrate passives (items / observed live statusEffects) and statuses/timers
        core.boot_hydrate_passives(&items, &statuses, skip, &bctx)?;
        core.boot_hydrate_statuses(&items, &statuses, &bctx)?;
        // A fresh audition has subscriptions but no cards yet. Using
        // skipInitialTurnStart here would mark StartPlay grants as spent.
        if TEMPLATE {
            return Ok((core, cfg, items, entry));
        }

        // Arm card growth for hand + deck
        let init_cards: Vec<u16> = {
            let p = core.copy_piles_u16();
            p[0].iter().chain(&p[1]).copied().collect()
        };
        for c in init_cards {
            core.boot_arm_card_growth_one(c, &bctx)?;
        }

        // Pre-statuses replace matching status kind
        for st_row in arr(&pre) {
            let kind = s(&st_row["kind"]);
            if kind.is_empty() {
                continue;
            }
            core.boot_replace_pre_status(
                kind,
                n(&st_row["value"]),
                default_i(&st_row["turns"], 999),
                st_row["grantedTurn"].as_i64().map(|v| v as i16),
            )?;
        }

        if skip {
            let turn_i8 = core.st.turn as i8;
            let ne = core.enchant_count();
            for i in 0..ne {
                let (is_sp, no_ps) = {
                    let enc = core.enchant_ref(i);
                    let def = if (enc.flags & ENC_IS_OPENING) != 0 {
                        &core.round.opening_enchants[enc.def_idx as usize]
                    } else {
                        &core.fm().enchants[enc.def_idx as usize]
                    };
                    (
                        def.phase == PhaseKind::StartPlay && (enc.flags & ENC_DEAD) == 0,
                        def.play_search_idx == NONE16,
                    )
                };
                if is_sp && no_ps {
                    core.enchant_mut(i).last_start_turn = turn_i8;
                }
            }
        } else {
            if core.st.turn == 1 {
                if let Err(e) = core.apply_turn_gimmicks_inner(0, None, 0) {
                    return Err(core.fast_err_to_string(e));
                }
            }
            if !has_initial_state && core.hand_len() > 0 && !core.round.supports.is_empty() {
                let hand: Vec<u16> = core.copy_piles_u16()[0].clone();
                if let Err(e) = core.check_support_upgrades(&hand) {
                    return Err(core.fast_err_to_string(e));
                }
            }
        }

        if contest {
            if !start.is_null() {
                if start["initialCards"].is_null() {
                    start["initialCards"] = initial;
                }
                if start["statusEffects"].is_null() {
                    start["statusEffects"] = statuses;
                }
            }
            core.boot_apply_opening(&start, &entry, &items, &mut bctx)?;
        } else if !capture.is_null() {
            core.boot_restore_snapshot(&capture, &capture["pools"], false, &mut bctx)?;
            core.boot_apply_entry_item_grows::<false>(&entry, &mut bctx)?;
            core.boot_apply_setup_dynamic_grows(&initial, &mut bctx)?;
            if skip {
                core.boot_apply_opening_item_grows(&items, &statuses, &mut bctx)?;
                core.boot_mark_arrivals_used();
            }
        }
        // Arm card growth for any cards restored into grave/lost/hold by start/capture snapshots
        for c in core.boot_live_cards() {
            core.boot_arm_card_growth_one(c, &bctx)?;
        }

        Ok((core, cfg, items, entry))
    }

    pub(super) fn boot_audition<'a>(
        &mut self,
        cfg: &Config,
        deck: impl ExactSizeIterator<Item = &'a Cell>,
        items: &Cell,
        entry_grows: &Cell,
    ) -> R {
        let master = Arc::clone(&self.master);
        let mut ctx = BootstrapCtx {
            master: &master,
            fm: master.fast(),
            cfg,
            card_info: Vec::with_capacity(deck.len()),
            setup_dynamic_grows_from_initial: false,
        };
        for row in deck {
            let c = self.boot_add_card(row, &mut ctx)?;
            self.boot_push_pile(1, c);
            self.boot_arm_card_growth_one(c, &ctx)?;
        }
        self.st.block = cfg.block;
        self.boot_apply_entry_item_grows::<true>(entry_grows, &mut ctx)?;
        for item in arr(items) {
            // Explicit enchant lists are complete, including virtual buckets.
            if !item["effects"].is_array() {
                self.apply_item(item_id(item), item, true)
                    .map_err(|e| self.fast_err_to_string(e))?;
            }
        }
        self.apply_turn_gimmicks_inner(0, None, 0)
            .and_then(|_| self.fire_opening_audition_entry())
            .map_err(|e| self.fast_err_to_string(e))
    }

    fn boot_arm_card_growth_one(&mut self, c: u16, bctx: &BootstrapCtx<'_>) -> R {
        let info = bctx.card_info.get(c as usize);
        let idx = self.enchant_count();
        if let Some(ov_eidx) = info.and_then(|info| info.growth_enchant_override) {
            if self.card_ref(c).growth_enchant != ov_eidx {
                if let Err(e) = self.register_enchant_for_card(ov_eidx, c) {
                    return Err(self.fast_err_to_string(e));
                }
                self.enchant_mut(idx).flags &= !ENC_PENDING;
                self.card_mut(c).growth_enchant = ov_eidx;
            }
        } else {
            self.arm_card_growth_one(c).map_err(|e| self.fast_err_to_string(e))?;
        }
        // The final sweep visits hand/deck again. Only initialize newly armed slots.
        if let Some((id, progress)) = info.and_then(|info| info.growth_progress) {
            if self.enchant_count() > idx && self.card_ref(c).growth_enchant == id {
                let turn = self.st.turn;
                let enchant = self.enchant_mut(idx);
                if let Some(count) = progress.phase {
                    enchant.count = count;
                    enchant.count_turn = turn as i8;
                }
                if enchant.charges >= 0 {
                    enchant.charges = (enchant.charges - progress.spent).max(0);
                }
            }
        }
        Ok(())
    }

    fn boot_push_pile(&mut self, pile: usize, c: u16) {
        let need_ov = self.has_pool_overflow()
            || c >= NONE8 as u16
            || match pile {
                0 => (self.st.hand_len as usize) >= self.st.hand.len(),
                1 => (self.st.deck_len as usize) >= MAX_CARDS,
                2 => (self.st.grave_len as usize) >= MAX_CARDS,
                3 => (self.st.lost_len as usize) >= MAX_CARDS,
                _ => (self.st.hold_len as usize) >= self.st.hold.len(),
            };
        if need_ov {
            let p = self.promote_pools_to_overflow();
            match pile {
                0 => p.hand.push(c),
                1 => p.deck.push(c),
                2 => p.grave.push(c),
                3 => p.lost.push(c),
                _ => p.hold.push(c),
            }
        } else {
            let cb = c as u8;
            match pile {
                0 => {
                    let n = self.st.hand_len as usize;
                    self.st.hand[n] = cb;
                    self.st.hand_len = (n + 1) as u8;
                }
                1 => {
                    let n = self.st.deck_len as usize;
                    self.st.deck[n] = cb;
                    self.st.deck_len = (n + 1) as u8;
                }
                2 => {
                    let n = self.st.grave_len as usize;
                    self.st.grave[n] = cb;
                    self.st.grave_len = (n + 1) as u8;
                }
                3 => {
                    let n = self.st.lost_len as usize;
                    self.st.lost[n] = cb;
                    self.st.lost_len = (n + 1) as u8;
                }
                _ => {
                    let n = self.st.hold_len as usize;
                    self.st.hold[n] = cb;
                    self.st.hold_len = (n + 1) as u8;
                }
            }
        }
    }

    fn boot_clear_pile(&mut self, pile: usize) {
        if let Some(p) = self.overflow.as_deref_mut().and_then(|o| o.pools.as_mut()) {
            match pile {
                0 => p.hand.clear(),
                1 => p.deck.clear(),
                2 => p.grave.clear(),
                3 => p.lost.clear(),
                _ => p.hold.clear(),
            }
        } else {
            match pile {
                0 => self.st.hand_len = 0,
                1 => self.st.deck_len = 0,
                2 => self.st.grave_len = 0,
                3 => self.st.lost_len = 0,
                _ => self.st.hold_len = 0,
            }
        }
    }

    fn boot_add_card(&mut self, row: &Cell, bctx: &mut BootstrapCtx<'_>) -> R<u16> {
        let id = s(&row["id"]);
        let up = n(&row["upgradeCount"]);
        let cust_count = n(&row["customizeCount"]);
        let fixed_deck_order = n(&row["fixedDeckOrder"]);
        let guid: Option<Arc<str>> = b(&row["guid"]).then(|| Arc::from(s(&row["guid"])));
        let dynamic_ids: Vec<Arc<str>> = arr(&row["dynamicGrowEffectIds"])
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(Arc::from))
            .collect();

        let fidx = bctx
            .master
            .form_index_of(id, up)
            .ok_or_else(|| format!("unknown card form {id}#{up}"))?;

        let mut fc = FastCard {
            form_idx: fidx as u16,
            base_up: if row["baseUpgradeCount"].is_null() {
                -1
            } else {
                n(&row["baseUpgradeCount"]) as i8
            },
            up: up as i8,
            effect_levels: n(&row["effectUpgradeLevels"]) as i8,
            cust_count: cust_count as i8,
            move_used_turn: if row["_moveEffectUsedTurn"].is_null() {
                -1
            } else {
                n(&row["_moveEffectUsedTurn"]) as i8
            },
            flags: 0,
            lesson_val_add: n(&row["lessonValueAdd"]) as i16,
            lesson_hit_add: n(&row["lessonHitAdd"]) as i8,
            ..FastCard::default()
        };
        if b(&row["_holdReleaseOnRecycle"]) {
            fc.flags |= CARD_HOLD_RELEASE;
        }
        if b(&row["_examEncoreRegistered"]) {
            fc.flags |= CARD_ENCORE_REG;
        }
        if b(&row["upgradedInExam"]) {
            fc.flags |= CARD_UPGRADED;
        }
        if !arr(&row["supportUpgradeIds"]).is_empty() {
            fc.flags |= CARD_HAS_SUPPORT;
        }
        let ge = s(&row["_growthEnchantId"]);
        if !ge.is_empty() {
            fc.growth_enchant = bctx.fm.enchant_by_id.get(ge).copied().unwrap_or(NONE16);
        }

        let (custom_mods, ambiguous) = resolve_card_custom_modifiers(
            bctx.master,
            &bctx.cfg.grow_pins,
            row,
            id,
            up,
            cust_count,
        )?;
        let added_mods = arr(&row["addedGrows"]);
        let captured_ids = arr(&row["customizeGrowEffectIds"]);

        let card_idx = (self.st.n_cards as usize)
            + self
                .overflow
                .as_deref()
                .map_or(0, |o| o.extra_cards.len());

        // Plain cards can share the template's compiled round unchanged.
        if bctx.cfg.exam_rules.rank_move_targets && !custom_mods.is_empty() {
            let round = Arc::make_mut(&mut self.round);
            if round.card_custom_raw.len() <= card_idx {
                round.card_custom_raw.resize(card_idx + 1, Cell::Null);
            }
            round.card_custom_raw[card_idx] = Cell::array(custom_mods.clone());
        }

        let mut growth_enchant_override: Option<u16> = None;
        fc.added_grow_count = added_mods.len().min(GROW_COUNT_MASK as usize) as u8;
        let old_key = s(&row["_customLessonModifierKey"]);
        if !ambiguous && (!custom_mods.is_empty() || !old_key.is_empty()) {
            Arc::make_mut(&mut self.round).bind_intrinsic_lesson(&mut fc, &custom_mods, old_key,
                n(&row["_customLessonValueAdd"]), n(&row["_customLessonHitAdd"]));
        }
        if (!ambiguous && !custom_mods.is_empty())
            || !added_mods.is_empty()
            || !dynamic_ids.is_empty()
            || !captured_ids.is_empty()
        {
            let round = Arc::make_mut(&mut self.round);
            fc.flags |= CARD_HAS_CUST_MOD;
            let mut has_rewrite = false;
            let mut has_add_only = false;
            let empty_slice: &[Cell] = &[];
            let cmods: &[Cell] = if ambiguous { empty_slice } else { &custom_mods };
            for (mods, is_custom) in [(cmods, true), (added_mods, false)] {
                for m in mods {
                    let gk = GrowKind::parse(s(&m["growType"]));
                    let val = n(&m["value"]);
                    match gk {
                        GrowKind::LessonAdd if !is_custom => {
                            fc.granted_lesson_value = fc.granted_lesson_value.saturating_add(val as i16);
                        }
                        GrowKind::LessonReduce
                        | GrowKind::LessonCountReduce
                        | GrowKind::ReviewReduce
                        | GrowKind::AggressiveReduce
                        | GrowKind::LessonBuffReduce
                        | GrowKind::FullPowerPointReduce => {
                            let gid_str = s(&m["growEffectId"]);
                            if let Some(&gidx) = bctx.fm.grow_by_id.get(gid_str) {
                                self.overflow
                                    .get_or_insert_with(|| Box::new(OverflowState::default()))
                                    .post_play_grows
                                    .push((card_idx as u16, gidx));
                            }
                        }
                        GrowKind::LessonCountAdd if !is_custom => {
                            fc.granted_lesson_hits = fc.granted_lesson_hits.saturating_add(val as i8);
                        }
                        GrowKind::CostReduce => {
                            if is_custom {
                                fc.cost_custom_delta =
                                    fc.cost_custom_delta.saturating_sub(val as i16);
                            } else {
                                fc.cost_stam_delta = fc.cost_stam_delta.saturating_sub(val as i8);
                            }
                        }
                        GrowKind::CostAdd => {
                            if is_custom {
                                fc.cost_custom_delta =
                                    fc.cost_custom_delta.saturating_add(val as i16);
                            } else {
                                fc.cost_stam_delta = fc.cost_stam_delta.saturating_add(val as i8);
                            }
                        }
                        GrowKind::CostPenetrateReduce => {
                            if is_custom {
                                fc.cost_pen_custom_reduce =
                                    fc.cost_pen_custom_reduce.saturating_add(val as i16);
                            } else {
                                fc.cost_pen_reduce = fc.cost_pen_reduce.saturating_add(val as i8);
                            }
                        }
                        GrowKind::CostPenetrateAdd => {
                            if is_custom {
                                fc.cost_pen_custom_reduce =
                                    fc.cost_pen_custom_reduce.saturating_sub(val as i16);
                            } else {
                                fc.cost_pen_reduce = fc.cost_pen_reduce.saturating_sub(val as i8);
                            }
                        }
                        GrowKind::CostReviewReduce => {
                            fc.cost_review_reduce = fc.cost_review_reduce.saturating_add(val as i8)
                        }
                        GrowKind::CostReviewAdd => {
                            fc.cost_review_reduce = fc.cost_review_reduce.saturating_sub(val as i8)
                        }
                        GrowKind::CostLessonBuffReduce => {
                            fc.cost_conc_reduce = fc.cost_conc_reduce.saturating_add(val as i8)
                        }
                        GrowKind::CostLessonBuffAdd => {
                            fc.cost_conc_reduce = fc.cost_conc_reduce.saturating_sub(val as i8)
                        }
                        GrowKind::CostAggressiveReduce => {
                            fc.cost_aggr_reduce = fc.cost_aggr_reduce.saturating_add(val as i8)
                        }
                        GrowKind::CostAggressiveAdd => {
                            fc.cost_aggr_reduce = fc.cost_aggr_reduce.saturating_sub(val as i8)
                        }
                        GrowKind::CostParameterBuffReduce => {
                            fc.cost_good_reduce = fc.cost_good_reduce.saturating_add(val as i8)
                        }
                        GrowKind::CostParameterBuffAdd => {
                            fc.cost_good_reduce = fc.cost_good_reduce.saturating_sub(val as i8)
                        }
                        GrowKind::CostParameterBuffPerTurnReduce => {
                            fc.cost_excl_reduce = fc.cost_excl_reduce.saturating_add(val as i8)
                        }
                        GrowKind::CostFullPowerPointReduce => {
                            fc.cost_fpp_delta = fc.cost_fpp_delta.saturating_sub(val as i8)
                        }
                        GrowKind::CostFullPowerPointAdd => {
                            fc.cost_fpp_delta = fc.cost_fpp_delta.saturating_add(val as i8)
                        }
                        GrowKind::BlockAdd => {
                            fc.block_add = fc.block_add.saturating_add(val as i16)
                        }
                        GrowKind::ReviewAdd => {
                            fc.review_add = fc.review_add.saturating_add(val as i16)
                        }
                        GrowKind::AggressiveAdd => {
                            fc.aggr_add = fc.aggr_add.saturating_add(val as i16)
                        }
                        GrowKind::LessonBuffAdd => {
                            fc.conc_add = fc.conc_add.saturating_add(val as i16)
                        }
                        GrowKind::FullPowerPointAdd => {
                            fc.fpp_add = fc.fpp_add.saturating_add(val as i16)
                        }
                        GrowKind::LessonDependBlockAdd => {
                            fc.dep_block_add = fc.dep_block_add.saturating_add(val as i16)
                        }
                        GrowKind::LessonDependReviewAdd => {
                            fc.dep_review_add = fc.dep_review_add.saturating_add(val as i16)
                        }
                        GrowKind::LessonDependAggressiveAdd => {
                            fc.dep_aggr_add = fc.dep_aggr_add.saturating_add(val as i16)
                        }
                        GrowKind::Duration(target, sign) => {
                            fc.duration_profile = round.extend_duration(fc.duration_profile, target.modifier(sign, val));
                        }
                        GrowKind::PlayTriggerChange => {
                            let tid = s(&m["triggerId"]);
                            if let Some(ti) = bctx.master.trigger_index(tid) {
                                fc.play_trigger_override = ti as u16;
                            }
                        }
                        GrowKind::PlayMovePositionChange => {
                            let mp = MovePos::parse(s(&m["movePositionType"]));
                            if mp != MovePos::Default {
                                fc.play_move_override = mp;
                            }
                        }
                        GrowKind::EffectChange | GrowKind::PlayEffectTriggerChange => {
                            has_rewrite = true;
                        }
                        GrowKind::EffectAdd => {
                            has_add_only = true;
                        }
                        GrowKind::InitialAdd => {
                            fc.flags |= CARD_INITIAL_GROW;
                        }
                        GrowKind::CardStatusEnchantChange => {
                            let eid = s(&m["statusEnchantId"]);
                            if !eid.is_empty()
                                && !arr(&bctx.master.enchant(eid)["produceCardGrowEffectIds"])
                                    .is_empty()
                            {
                                if let Some(&eidx) = bctx.fm.enchant_by_id.get(eid) {
                                    growth_enchant_override = Some(eidx);
                                }
                            }
                        }
                        GrowKind::LessonAdd | GrowKind::LessonCountAdd | GrowKind::StatusEnchantAdd
                        | GrowKind::BlockReduce | GrowKind::Other => {}
                    }
                }
            }
            if has_rewrite || has_add_only {
                let start_idx = round.custom_play_rules.len();
                for mods in [cmods, added_mods] {
                    for m in mods {
                        let gk = GrowKind::parse(s(&m["growType"]));
                        match gk {
                            GrowKind::EffectChange => {
                                let new_eid = s(&m["effectId"]);
                                if let Some(new_ei) = bctx.master.effect_index(new_eid) {
                                    for t in arr(&m["targetEffectIds"]) {
                                        if let Some(old_ei) = bctx.master.effect_index(s(t)) {
                                            round.custom_play_rules.push(FastCustomRule {
                                                kind: 1,
                                                target_idx: old_ei as u16,
                                                effect_idx: new_ei as u16,
                                                trigger_idx: NONE16,
                                            });
                                        }
                                    }
                                }
                            }
                            GrowKind::PlayEffectTriggerChange => {
                                let new_tid = s(&m["triggerId"]);
                                let new_ti = bctx
                                    .master
                                    .trigger_index(new_tid)
                                    .map_or(NONE16, |x| x as u16);
                                let targets = arr(&m["targetTriggerIds"]);
                                if targets.is_empty() {
                                    round.custom_play_rules.push(FastCustomRule {
                                        kind: 2,
                                        target_idx: NONE16,
                                        effect_idx: NONE16,
                                        trigger_idx: new_ti,
                                    });
                                } else {
                                    for t in targets {
                                        if let Some(old_ti) = bctx.master.trigger_index(s(t)) {
                                            round.custom_play_rules.push(FastCustomRule {
                                                kind: 2,
                                                target_idx: old_ti as u16,
                                                effect_idx: NONE16,
                                                trigger_idx: new_ti,
                                            });
                                        }
                                    }
                                }
                            }
                            GrowKind::EffectAdd => {
                                let add_eid = s(&m["effectId"]);
                                if let Some(add_ei) = bctx.master.effect_index(add_eid) {
                                    round.custom_play_rules.push(FastCustomRule {
                                        kind: 0,
                                        target_idx: NONE16,
                                        effect_idx: add_ei as u16,
                                        trigger_idx: NONE16,
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let rlen = round.custom_play_rules.len() - start_idx;
                if rlen > 0 && start_idx <= u16::MAX as usize && rlen <= u8::MAX as usize {
                    fc.custom_plays_start = start_idx as u16;
                    fc.custom_plays_len = rlen as u8;
                    fc.flags |= CARD_HAS_CUSTOM_PLAYS;
                }
            }

            // Record search-visible grow IDs (captured + dynamic)
            let g_start = round.card_search_grows.len() as u32;
            for gid_cell in captured_ids.iter() {
                let gstr = s(gid_cell);
                if let Some(&gidx) = bctx.fm.grow_by_id.get(gstr) {
                    if bctx.fm.grows[gidx as usize].kind == GrowKind::InitialAdd {
                        fc.flags |= CARD_INITIAL_GROW;
                    }
                    round.card_search_grows.push(gidx);
                }
            }
            for gstr in &dynamic_ids {
                if let Some(&gidx) = bctx.fm.grow_by_id.get(gstr.as_ref()) {
                    if bctx.fm.grows[gidx as usize].kind == GrowKind::InitialAdd {
                        fc.flags |= CARD_INITIAL_GROW;
                    }
                    round.card_search_grows.push(gidx);
                }
            }
            let g_len = (round.card_search_grows.len() as u32 - g_start) as u16;
            if g_len > 0 {
                let slot = round.card_search_grows_spans.len();
                if slot < NONE8 as usize {
                    round.card_search_grows_spans.push((g_start, g_len));
                    fc.grown_slot = slot as u8;
                    fc.flags |= CARD_HAS_SEARCH_GROW;
                }
            }
            if has_rewrite
                || has_add_only
                || growth_enchant_override.is_some()
                || fc.play_trigger_override != NONE16
                || fc.play_move_override != MovePos::Default
            {
                if fc.grown_slot == NONE8 {
                    let slot = round.card_search_grows_spans.len();
                    if slot < NONE8 as usize {
                        round.card_search_grows_spans.push((0, 0));
                        fc.grown_slot = slot as u8;
                    }
                }
                if fc.grown_slot != NONE8 {
                    let gs = fc.grown_slot;
                    round.custom_up_variants.push(CustomUpVariant {
                        grown_slot: gs,
                        up: up as i8,
                        rules_start: fc.custom_plays_start,
                        rules_len: fc.custom_plays_len,
                        growth_enchant: growth_enchant_override.unwrap_or(NONE16),
                        play_trigger: fc.play_trigger_override,
                        play_move: fc.play_move_override,
                    });
                    for alt_up in 0..=3 {
                        if alt_up == up || bctx.master.form_index_of(id, alt_up).is_none() {
                            continue;
                        }
                        if let Ok((alt_mods, _)) = resolve_card_custom_modifiers(
                            bctx.master,
                            &bctx.cfg.grow_pins,
                            row,
                            id,
                            alt_up,
                            cust_count,
                        ) {
                            let var = round.compile_custom_variant(
                                bctx.master,
                                bctx.fm,
                                gs,
                                alt_up as i8,
                                &alt_mods,
                                added_mods,
                            );
                            round.custom_up_variants.push(var);
                        }
                    }
                }
            }
        }

        let handle = self.alloc_card(fc);
        if O::ENABLED {
            self.observer.set_opening_card_meta(
                handle,
                guid.clone(),
                fixed_deck_order,
                dynamic_ids.clone(),
            );
        }
        if bctx.card_info.len() <= handle as usize {
            bctx.card_info
                .resize_with(handle as usize + 1, OpeningCardInfo::default);
        }
        bctx.card_info[handle as usize] = OpeningCardInfo {
            guid,
            dynamic_ids,
            entry_ids: Vec::new(),
            growth_enchant_override,
            growth_progress: row["growthProgress"]["id"].as_str().and_then(|id| {
                let idx = *bctx.fm.enchant_by_id.get(id)?;
                Some((idx, crate::card::GrowthCounters::read(&row["growthProgress"], id)))
            }),
            has_explicit_lesson_val: !row["lessonValueAdd"].is_null(),
            has_explicit_lesson_hit: !row["lessonHitAdd"].is_null(),
        };
        Ok(handle)
    }

    fn boot_apply_status_snapshot(
        &mut self,
        kind_str: &str,
        value: i32,
        turns: i32,
        uses: i32,
        search_id: &str,
    ) -> R {
        let Some(kind) = StatusKind::parse(kind_str) else {
            return Ok(());
        };
        let duration = if turns > 0 || (turns == 0 && kind == StatusKind::parameterBuff) {
            turns
        } else {
            999
        };
        let grant_turn = (self.st.turn - 1) as i16;
        match kind {
            StatusKind::concentration => {
                self.st.concentration += value;
            }
            StatusKind::review => {
                self.st.review += value;
                if value > 0 {
                    self.st.review_grant_turn = grant_turn;
                }
            }
            StatusKind::enthusiastic => {
                self.st.aggressive += value;
            }
            StatusKind::playableValueAdd => {
                self.st.playable_add = self.st.playable_add.saturating_add(value as i16);
                self.st.playable_add_grant = grant_turn;
                self.st.playable_add_tick = true;
            }
            _ => {
                let mut flags = 0u8;
                if uses != 0 {
                    flags |= LAYER_USES_TRUTHY;
                }
                let search_idx = if search_id.is_empty() {
                    NONE16
                } else {
                    self.master.search_index(search_id).map_or(NONE16, |i| i as u16)
                };
                let fl = FastLayer {
                    kind: kind as u8,
                    flags,
                    search_idx,
                    value,
                    turns: duration.min(i16::MAX as i32) as i16,
                    grant_turn,
                    uses: uses as i16,
                    used: 0,
                };
                if let Err(e) = self.push_layer(fl) {
                    return Err(self.fast_err_to_string(e));
                }
            }
        }
        Ok(())
    }

    fn boot_replace_pre_status(
        &mut self,
        kind_str: &str,
        value: i32,
        turns: i32,
        granted_turn: Option<i16>,
    ) -> R {
        let Some(kind) = StatusKind::parse(kind_str) else {
            return Ok(());
        };
        match kind {
            StatusKind::concentration => {
                self.st.concentration = value;
            }
            StatusKind::review => {
                self.st.review = value;
                if value > 0 {
                    self.st.review_grant_turn = granted_turn.unwrap_or(0);
                }
            }
            StatusKind::enthusiastic => {
                self.st.aggressive = value;
            }
            StatusKind::playableValueAdd => {
                self.st.playable_add = value as i16;
                self.st.playable_add_tick = false;
                self.st.playable_add_grant = granted_turn.unwrap_or(0);
            }
            _ => {
                let ku = kind as u8;
                let mut w = 0usize;
                for r in 0..self.st.n_layers as usize {
                    if self.st.layers[r].kind != ku {
                        self.st.layers[w] = self.st.layers[r];
                        w += 1;
                    }
                }
                self.st.n_layers = w as u8;
                if let Some(ov) = self.overflow.as_deref_mut() {
                    ov.extra_layers.retain(|l| l.kind != ku);
                }
                let fl = FastLayer {
                    kind: ku,
                    flags: 0,
                    search_idx: NONE16,
                    value,
                    turns: turns.min(i16::MAX as i32) as i16,
                    grant_turn: granted_turn.unwrap_or(0),
                    uses: 0,
                    used: 0,
                };
                if let Err(e) = self.push_layer(fl) {
                    return Err(self.fast_err_to_string(e));
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn boot_register_opening_enchant(
        &mut self,
        id: &str,
        live_trigger: Option<&str>,
        effect_ids: &[Cell],
        captured_effects: &[Cell],
        from_item: bool,
        encore: bool,
        charges: Option<i32>,
        effect_turn: i32,
        per_turn_limit: i32,
        limit_count_in_turn_remain: Option<i32>,
        initial_phase_counts: Option<&Cell>,
        bctx: &BootstrapCtx<'_>,
    ) -> R<Option<usize>> {
        if id.is_empty() {
            return Ok(None);
        }
        let from_live = live_trigger.is_some();
        let row = if from_live {
            &Cell::Null
        } else {
            bctx.master.enchant(id)
        };
        if row.is_null() && !from_live {
            return Ok(None);
        }
        let tid = live_trigger.unwrap_or_else(|| s(&row["produceExamTriggerId"]));
        let tr = bctx.master.trigger(tid);
        let inputs = if tr.is_null() && from_live {
            CapturedTriggerInputs::captured(tid)
        } else {
            CapturedTriggerInputs::from_row(tr)
        };
        let ph = PhaseKind::parse(inputs.phase);
        let reg = if from_item
            && arr(&tr["phaseTypes"]).iter().any(|p| {
                let pn = tail(s(p));
                matches!(pn, "ExamTurnInterval" | "ExamEndTurnInterval")
            })
        {
            0
        } else {
            self.st.turn
        };

        let watch_str = [
            ("exam_card_play_aggressive", "card_play_aggressive"),
            ("exam_parameter_buff", "parameter_buff"),
            ("exam_lesson_buff", "lesson_buff"),
            ("exam_review", "review"),
            ("exam_block", "block"),
            ("exam_full_power_point", "full_power_point"),
        ]
        .iter()
        .find(|(needle, _)| tid.contains(needle))
        .map_or("", |(_, w)| *w);
        let lower = tid.to_ascii_lowercase();
        let attr = lower
            .match_indices("lesson_")
            .find_map(|(i, _)| {
                ["vocal", "dance", "visual"]
                    .into_iter()
                    .find(|a| lower[i + 7..].starts_with(a))
            })
            .unwrap_or("");

        let sid = inputs.search_id;
        let sr = bctx.master.search(sid);
        let play_search_idx = bctx.master.search_index(sid).map_or(NONE16, |x| x as u16);
        let play_search_is_self = sid.is_empty() || sr.is_null() || b(&sr["isSelf"]);

        let round = Arc::make_mut(&mut self.round);
        let eff_start = round.opening_enchant_effects.len() as u32;
        let mut bind_one = |eid: &str| {
            if let Some(ei) = bctx.master.effect_index(eid) {
                round.opening_enchant_effects.push(ei as u16);
            } else if let Some(resolved_row) =
                resolve_enchant_effect(bctx.master, eid, captured_effects)
            {
                let eidx = round.compile_inline_effect(&resolved_row, bctx.master, bctx.fm);
                round.opening_enchant_effects.push(eidx);
            } else {
                let eidx = round.push_unmodeled_inline_effect(format!("enchant {id} references unknown effect {eid}"));
                round.opening_enchant_effects.push(eidx);
            }
        };
        if effect_ids.is_empty() {
            for eid in refs(&row["produceExamEffectIds"], "produceExamEffectId") {
                bind_one(eid);
            }
        } else {
            for eid in effect_ids {
                bind_one(s(eid));
            }
        }
        let eff_len = (round.opening_enchant_effects.len() as u32 - eff_start) as u16;

        let cl_start = round.opening_enchant_clauses.len() as u32;
        if !tr.is_null() {
            let fts = arr(&tr["fieldStatusTypes"]);
            for (i, ty) in fts.iter().enumerate() {
                let kind_str = tail(s(ty));
                let v = &tr["fieldStatusValues"][i];
                let presence = matches!(
                    kind_str,
                    "NoStance"
                        | "NoBlock"
                        | "ConcentrationUp"
                        | "PreservationUp"
                        | "FullPowerUp"
                        | "OverPreservationUp"
                        | "ParameterBuff"
                        | "StaminaConsumptionDown"
                        | "PlayCardLesson"
                        | "PlayCardSkill"
                );
                let need = if v.is_null() || presence && n(v) == 0 {
                    1
                } else {
                    n(v)
                };
                let fsid = s(&tr["fieldStatusProduceCardSearchIds"][i]);
                let sidx = if fsid.is_empty() {
                    NONE16
                } else {
                    bctx.master.search_index(fsid).map_or(NONE16, |x| x as u16)
                };
                round.opening_enchant_clauses.push(FastClause {
                    kind: parse_clause_kind(kind_str),
                    need,
                    negated: s(&tr["fieldStatusCheckTypes"][i]).ends_with("_Not"),
                    less: kind_str.ends_with("LessMultiple") || kind_str == "RemainingTurn",
                    search_idx: sidx,
                });
            }
        } else if !inputs.field_type.is_empty() {
            let kind_str = tail(inputs.field_type);
            let presence = matches!(
                kind_str,
                "NoStance"
                    | "NoBlock"
                    | "ConcentrationUp"
                    | "PreservationUp"
                    | "FullPowerUp"
                    | "OverPreservationUp"
                    | "ParameterBuff"
                    | "StaminaConsumptionDown"
                    | "PlayCardLesson"
                    | "PlayCardSkill"
            );
            let need = if presence && inputs.field_value == 0 {
                1
            } else {
                inputs.field_value
            };
            round.opening_enchant_clauses.push(FastClause {
                kind: parse_clause_kind(kind_str),
                need,
                negated: false,
                less: kind_str.ends_with("LessMultiple") || kind_str == "RemainingTurn",
                search_idx: NONE16,
            });
        }
        let cl_len = (round.opening_enchant_clauses.len() as u32 - cl_start) as u16;

        let grows_start = round.opening_enchant_grows.len() as u32;
        for gid in refs(&row["produceCardGrowEffectIds"], "id") {
            if let Some(&gidx) = bctx.fm.grow_by_id.get(gid) {
                round.opening_enchant_grows.push(gidx);
            }
        }
        let grows_len = (round.opening_enchant_grows.len() as u32 - grows_start) as u16;

        let wk = WatchKind::parse(watch_str);
        let open_idx = round.opening_enchants.len() as u16;
        round.opening_enchant_ids.push(Arc::from(id));
        round.opening_enchants.push(FastEnchantDef {
            trigger_idx: NONE16,
            phase: ph,
            value: inputs.value,
            play_search_idx,
            play_search_is_self,
            lesson_attr: attr_code(s(&tr["lessonType"])),
            watch: wk,
            watch_attr: attr_code(attr),
            effects_start: eff_start,
            effects_len: eff_len,
            grows_start,
            grows_len,
            default_charges: -1,
            per_turn_limit: per_turn_limit.clamp(0, i8::MAX as i32) as i8,
            clauses_start: cl_start,
            clauses_len: cl_len,
        });

        let final_charges = charges
            .or_else(|| {
                let c = n(&row["triggerCount"]);
                (c > 0).then_some(c)
            })
            .map_or(-1, |v| v as i16);

        let mut init_count = 0i16;
        let mut count_turn = -1i8;
        if let Some(ipc) = initial_phase_counts {
            let count_cell = &ipc[inputs.phase];
            if count_cell.as_u64().is_some() {
                init_count = n(count_cell) as i16;
                count_turn = self.st.turn as i8;
            }
        }

        let mut fired_turn = -1i16;
        let mut fired_this_turn = 0i8;
        if per_turn_limit > 0 {
            if let Some(remain) = limit_count_in_turn_remain {
                let spent = (per_turn_limit - remain.max(0)).max(0);
                if spent > 0 {
                    fired_turn = self.st.turn as i16;
                    fired_this_turn = spent.min(i8::MAX as i32) as i8;
                }
            }
        }

        let expires_turn = if effect_turn > 0 {
            let offset = i32::from(from_live);
            (self.st.turn + effect_turn - offset).min(i16::MAX as i32) as i16
        } else {
            i16::MAX
        };

        let mut flags = ENC_IS_OPENING;
        if from_item {
            flags |= ENC_FROM_ITEM;
        }
        if encore {
            flags |= ENC_ENCORE;
        }
        let fe = FastEnchant {
            def_idx: open_idx,
            phase: ph as u8,
            flags,
            owner_card: NONE8,
            per_turn_limit: per_turn_limit.clamp(0, i8::MAX as i32) as i8,
            charges: final_charges,
            count: init_count,
            reg_turn: reg as i16,
            fired_turn,
            fired_this_turn,
            count_turn,
            last_start_turn: -1,
            expires_turn,
            fire_turns_mask: 0,
        };

        let idx = self.enchant_count();
        if idx < MAX_ENCHANTS
            && self
                .overflow
                .as_deref()
                .is_none_or(|o| o.extra_enchants.is_empty())
        {
            self.st.enchants[idx] = fe;
            if (ph as usize) < PHASE_COUNT {
                self.st.phase_masks[ph as usize] |= 1u64 << idx;
            }
            self.st.n_enchants = (idx + 1) as u8;
        } else {
            let ov = self.ensure_overflow();
            if (ph as usize) < PHASE_COUNT {
                ov.extra_phase_present |= 1u32 << (ph as u32);
            }
            ov.extra_enchants.push(fe);
        }
        if wk != WatchKind::None
            && (ph == PhaseKind::ExamReviewUpInterval
                || ph == PhaseKind::ExamStatusChange
                || ph == PhaseKind::Other)
        {
            self.st.watch_present |= 1u8 << (wk as u8);
        }
        Ok(Some(idx))
    }

    fn boot_hydrate_passives(
        &mut self,
        items: &Cell,
        statuses: &Cell,
        skip: bool,
        bctx: &BootstrapCtx<'_>,
    ) -> R {
        let observed = (skip && statuses.is_array())
            || arr(statuses).iter().any(|se| b(&se["triggerId"]));
        let mut triggers: HashSet<&str> = HashSet::new();
        if observed {
            triggers.extend(bctx.cfg.item_triggers.iter().map(AsRef::as_ref));
        }
        for item in arr(items) {
            let owner = item_id(item);
            let mut grant = |id: &str, uses: Option<i32>| -> R {
                if id.is_empty() {
                    return Ok(());
                }
                if observed {
                    if let Some(tr) = bctx.master.enchant(id)["produceExamTriggerId"].as_str() {
                        triggers.insert(tr);
                    }
                } else {
                    let count = match uses {
                        Some(count) => count,
                        None => bctx.master.listed_item_enchant_uses(owner, id)?,
                    };
                    self.boot_register_opening_enchant(
                        id,
                        None,
                        &[],
                        &[],
                        true,
                        false,
                        (count != 0).then_some(count),
                        0,
                        0,
                        None,
                        None,
                        bctx,
                    )?;
                }
                Ok(())
            };
            if let Some(effects) = item["effects"].as_array() {
                for effect in effects {
                    let uses = effect["uses"].as_i64().map(|v| v as i32);
                    grant(s(&effect["id"]), uses)?;
                }
            } else {
                for (id, uses) in bctx.master.item_enchant_grants(owner) {
                    grant(id, Some(uses))?;
                }
            }
        }
        if observed {
            for se in arr(statuses) {
                let from_item = se["fromItem"]
                    .as_bool()
                    .unwrap_or_else(|| triggers.contains(s(&se["triggerId"])));
                let id = s(&se["triggerId"]);
                if id.is_empty() {
                    continue;
                }
                let captured_effects = arr(&se["effects"]);
                let effect_ids: Vec<Cell> = captured_effects
                    .iter()
                    .map(|e| &e["id"])
                    .filter(|id| !s(id).is_empty())
                    .cloned()
                    .collect();
                let per_turn_limit = b(&se["isCountInTurnLimited"])
                    .then(|| n(&se["limitCountInTurn"]).max(0))
                    .unwrap_or(0);
                let effect_turn = b(&se["isTurnLimited"])
                    .then(|| n(&se["turn"]).max(0))
                    .unwrap_or(0);
                let limit_remain = se["limitCountInTurnRemain"].as_i64().map(|v| v as i32);
                self.boot_register_opening_enchant(
                    id,
                    Some(id),
                    &effect_ids,
                    captured_effects,
                    from_item,
                    b(&se["isEncoreEnchant"]),
                    b(&se["isCountLimited"]).then(|| n(&se["uses"])),
                    effect_turn,
                    per_turn_limit,
                    limit_remain,
                    Some(&se["initialPhaseCounts"]),
                    bctx,
                )?;
            }
        }
        Ok(())
    }

    fn boot_hydrate_statuses(
        &mut self,
        items: &Cell,
        statuses: &Cell,
        bctx: &BootstrapCtx<'_>,
    ) -> R {
        let mut timers: HashMap<Vec<&str>, TimerEvidence> = HashMap::new();
        for se in arr(statuses).iter().filter(|se| pending_timer(se)) {
            timers.entry(pending_ids(se)).or_default().pending += 1;
        }
        if !timers.is_empty() {
            for effect in bctx.master.table("ProduceExamEffect") {
                if let Some(t) = timer_of(effect) {
                    if let Some(evidence) = timers.get_mut(&timer_payload(effect)) {
                        evidence.master_timers.insert(t);
                    }
                }
            }
            if self.st.turn == 1 {
                for group in opening_item_effect_counts(bctx.master, items, statuses) {
                    let spent = n(&group["count"]) - n(&group["remaining"]);
                    if !b(&group["nativeCount"]) || spent <= 0 {
                        continue;
                    }
                    for eff in arr(&group["effects"]) {
                        if let Some(t) = timer_of(eff) {
                            let ids = timer_payload(eff);
                            if let Some((_, evidence)) = timers
                                .iter_mut()
                                .find(|(k, _)| k.as_slice() == ids.as_slice())
                            {
                                evidence.spent += spent;
                                evidence.item_timers.insert(t);
                            }
                        }
                    }
                }
            }
        }
        for se in arr(statuses) {
            let turn = n(&se["turn"]);
            let uses = default_i(&se["uses"], n(&se["iconValue"]));
            let val = default_i(&se["value"], uses);
            let raw_ty = s(&se["type"]);
            let ty = raw_ty.rsplit_once('_').map_or(raw_ty, |(_, t)| t);
            let (kind, value) = match ty {
                "LessonParameterMultiple" => ("lessonParameterMultiple", val),
                "LessonParameterMultipleDown" => ("lessonMultipleDown", val),
                "ParameterBuff" => ("parameterBuff", val),
                "ParameterBuffMultiplePerTurn" => ("parameterBuffPerTurn", 0),
                "AntiDebuff" => {
                    self.boot_apply_status_snapshot(
                        "antiDebuff",
                        0,
                        nonzero(turn, 999),
                        default_i(&se["uses"], nonzero(n(&se["iconValue"]), 1)),
                        "",
                    )?;
                    continue;
                }
                "PlayCountBuff" => {
                    self.boot_apply_status_snapshot(
                        "effectPlayCountBuff",
                        val.max(1),
                        nonzero(turn, 1),
                        default_i(&se["uses"], 1),
                        s(&se["searchId"]),
                    )?;
                    continue;
                }
                "SearchPlayCardCostChange" => {
                    self.boot_apply_status_snapshot(
                        "cardCostFix",
                        val,
                        nonzero(turn, 999),
                        default_i(&se["uses"], 1),
                        s(&se["searchId"]),
                    )?;
                    continue;
                }
                "SearchPlayCardLimitLesson"
                | "SearchPlayCardLimitPower"
                | "SearchPlayCardLimitSkill" => {
                    self.boot_apply_status_snapshot(
                        "cardPlayLimit",
                        0,
                        nonzero(turn, 1),
                        0,
                        s(&se["searchId"]),
                    )?;
                    continue;
                }
                "EnthusiasticMultiple" => ("enthusiasticMultiple", val),
                "LessonParameterBuffMultiple" | "LessonBuffMultiple" => ("lessonBuffMultiple", val),
                "ReviewMultiple" | "ReviewValueMultiple" => ("reviewMultiple", val),
                "ReviewAdditiveFix" => ("reviewAddFix", val),
                "ReviewCountAdd" => ("reviewCountAdd", val),
                "AggressiveAdditiveFix" => ("aggressiveAddFix", val),
                "FullPowerLessonMultipleAdditive" => ("fullPowerLessonAdditive", val),
                "ConcentrationLessonMultipleAdditive" => ("concentrationLessonAdditive", val),
                "ParameterDebuff" => ("parameterDebuff", 0),
                "LessonDebuff" => ("lessonDebuff", val),
                "Uplifting" => ("uplifting", val),
                "LessonParameterMultipleDependReviewOrAggressive" => ("pride", nonzero(turn, 5)),
                "FullPowerPointAdditive" => ("fullPowerPointAdditive", val),
                "FullPowerPointAdditiveFix" => ("fullPowerPointAddFix", val),
                "LessonBuffAdditive" => ("lessonBuffAdditive", val),
                "LessonBuffAdditiveFix" => ("lessonBuffAddFix", val),
                "ReviewAdditive" => ("reviewAdditive", val),
                "AggressiveAdditive" => ("aggressiveAddMultiple", val),
                "EnthusiasticAdditive" => ("enthusiasticAddFix", val),
                "BuffConsumptionAdd" => ("buffConsumptionAdd", val),
                "BuffConsumptionDown" => ("buffConsumptionDown", val),
                "StaminaConsumptionAdd" => ("staminaConsumptionAdd", val),
                "Panic" => ("panic", 0),
                "StaminaConsumptionAddFix" => ("staminaConsumptionAddFix", val),
                "StaminaConsumptionAddDown" => ("staminaConsumptionAddDown", 0),
                "StaminaConsumptionDown" => ("staminaConsumptionDown", val),
                "StaminaConsumptionDownFix" => ("staminaConsumptionDownFix", val),
                "StaminaConsumptionDownAdd" => ("staminaConsumptionDownAdd", 0),
                "StaminaRecoverRestriction" => ("staminaRecoverRestriction", 0),
                "StaminaReduceChange" => ("staminaReduceChange", val),
                "ParameterBuffAdditive" => ("parameterBuffAdditive", val),
                "ParameterBuffAdditiveFix" => ("parameterBuffAddFix", val),
                "BlockAddDown" => ("blockAddDown", val),
                "BlockAddDownFix" => ("blockAddDownFix", val),
                "BlockAddDownRestriction" => ("blockAddDownRestriction", 0),
                "StartTurnCardDrawDown" => ("drawDown", val),
                "BlockRestriction" => ("blockRestriction", val),
                "Slump" => ("slump", 0),
                "StanceLock" => ("stanceLock", 0),
                "StanceLockConcentration" => ("stanceLockConcentration", val.max(1)),
                "StanceLockFullPower" => ("stanceLockFullPower", val.max(1)),
                "StanceLockPreservation" => ("stanceLockPreservation", val.max(1)),
                _ if se["className"] == "EnthusiasticStatusEffect" => ("zeal", val),
                _ if se["className"] == "MetamorphoseStatusEffect" && turn > 0 => {
                    ("metamorphoseBefore", 0)
                }
                _ if se["className"] == "MetamorphoseStatusEffect" && turn == -1 => {
                    ("metamorphoseAfter", 0)
                }
                _ if pending_timer(se) => {
                    let ids = pending_ids(se);
                    let evidence = &timers[&ids];
                    let direct_timer = arr(&se["fromExamEffectIds"])
                        .iter()
                        .filter_map(|v| v.as_str().filter(|s| !s.is_empty()))
                        .find_map(|fid| crate::bootstrap::timer(bctx.master.effect(fid)));
                    let exact_item = evidence.spent as usize == evidence.pending
                        && evidence.item_timers.len() == 1;
                    let turn_count = n(&se["turnCount"]);
                    let chosen: Option<Timer> = if let Some(t) = direct_timer {
                        Some(t)
                    } else {
                        let choices = if exact_item {
                            &evidence.item_timers
                        } else {
                            &evidence.master_timers
                        };
                        if choices.len() == 1 {
                            choices.iter().next().copied()
                        } else if !self.round.strict {
                            choices
                                .iter()
                                .copied()
                                .filter(|&(ph, delay)| {
                                    let rem = delay - turn_count;
                                    rem > 0 || (rem == 0 && ph == "turnEnd")
                                })
                                .min_by_key(|&(ph, delay)| {
                                    (
                                        delay - turn_count,
                                        if ph == "turnStart" {
                                            0u8
                                        } else if ph == "turnEnd" {
                                            1
                                        } else {
                                            2
                                        },
                                        ph,
                                        delay,
                                    )
                                })
                        } else {
                            return Err(format!(
                                "unresolved native timer snapshot: {}",
                                ids.join(",")
                            ));
                        }
                    };
                    let Some((phase, delay)) = chosen else {
                        continue;
                    };
                    let remaining = delay - turn_count;
                    if remaining < 0 || (remaining == 0 && phase != "turnEnd") {
                        if self.round.strict {
                            return Err(format!("expired native timer snapshot: {}", ids.join(",")));
                        }
                        continue;
                    }
                    let src = if exact_item || se["fromItem"] == true {
                        1
                    } else {
                        0
                    };
                    let phase_code = if phase == "turnEnd" { 1 } else { 0 };
                    let at_turn = self.st.turn + remaining;
                    for id in ids {
                        let index = bctx.master.effect_index(id).ok_or_else(|| {
                            format!("native timer effect missing from master: {id}")
                        })?;
                        self.push_sched(FastSched {
                            at_turn,
                            phase: phase_code,
                            src,
                            effect_idx: index as u16,
                        });
                    }
                    continue;
                }
                _ => continue,
            };
            self.boot_apply_status_snapshot(kind, value, turn, 0, "")?;
        }
        Ok(())
    }

    fn boot_restore_snapshot(
        &mut self,
        board: &Cell,
        pools: &Cell,
        contest: bool,
        bctx: &mut BootstrapCtx<'_>,
    ) -> R {
        for (pile_idx, name) in [(2, "grave"), (3, "lost"), (4, "hold")] {
            let rows = arr(&pools[name]);
            if !contest && rows.is_empty() {
                continue;
            }
            self.boot_clear_pile(pile_idx);
            for row in rows {
                let c = self.boot_add_card(row, bctx)?;
                self.boot_push_pile(pile_idx, c);
            }
        }
        self.st.block = default_i(
            &board["block"],
            if contest {
                bctx.cfg.block
            } else {
                self.st.block
            },
        );
        self.st.full_power_point = default_i(&board["fullPowerPoint"], self.st.full_power_point);
        self.st.full_power_point_sum =
            default_i(&board["fullPowerPointSum"], self.st.full_power_point_sum);
        self.st.judge_parameter = default_i(&board["judgeParameter"], self.st.judge_parameter);
        if [
            "judgeParameterVocal",
            "judgeParameterDance",
            "judgeParameterVisual",
        ]
        .iter()
        .any(|&k| !board[k].is_null())
        {
            self.st.score_by_attr = [
                n(&board["judgeParameterVocal"]),
                n(&board["judgeParameterDance"]),
                n(&board["judgeParameterVisual"]),
            ];
            self.st.turn_score =
                self.st.score_by_attr[0] + self.st.score_by_attr[1] + self.st.score_by_attr[2];
        } else if !board["judgeParameter"].is_null() {
            self.st.turn_score = self.st.judge_parameter;
        }
        Ok(())
    }

    fn boot_live_cards(&self) -> Vec<u16> {
        let p = self.copy_piles_u16();
        let mut out = Vec::with_capacity(
            p[0].len() + p[1].len() + p[2].len() + p[3].len() + p[4].len(),
        );
        for pile in &p {
            out.extend_from_slice(pile);
        }
        out
    }

    fn boot_apply_grow_modifier(&mut self, m: &Cell, c: u16, bctx: &BootstrapCtx<'_>) -> R {
        let raw = s(&m["growType"]);
        let ty = raw.strip_prefix("ProduceCardGrowEffectType_").unwrap_or(raw);
        let v = n(&m["value"]);
        let signed = if ty.ends_with("Reduce") { -v } else { v };
        let res = match ty {
            "AggressiveAdd" | "AggressiveReduce" => self.add_aggressive(signed),
            "ReviewAdd" | "ReviewReduce" => self.add_review(signed, false),
            "BlockAdd" | "BlockReduce" => {
                let amt = self.calc_add_block(signed, 1.0);
                self.add_block(amt)
            }
            "LessonAdd" | "LessonReduce" => {
                let cm = self.card_mut(c);
                cm.lesson_val_add = cm.lesson_val_add.saturating_add(signed as i16);
                Ok(())
            }
            "LessonCountAdd" | "LessonCountReduce" => {
                let cm = self.card_mut(c);
                cm.lesson_hit_add = cm.lesson_hit_add.saturating_add(signed as i8);
                Ok(())
            }
            "FullPowerPointAdd" | "FullPowerPointReduce" => self.add_fpp(signed),
            "LessonBuffAdd" | "LessonBuffReduce" => self.add_concentration(signed),
            "LessonDependBlockAdd"
            | "LessonDependExamReviewAdd"
            | "LessonDependExamCardPlayAggressiveAdd" => {
                let gauge = match ty {
                    "LessonDependBlockAdd" => self.st.block,
                    "LessonDependExamReviewAdd" => self.st.review,
                    _ => self.st.aggressive,
                };
                let gain = ((gauge as f32) * (v as f32 / 1000.0) - 1e-4).ceil() as i32;
                if gain > 0 {
                    self.add_parameter(gain, ParamOpts::default())
                } else {
                    Ok(())
                }
            }
            "EffectAdd" => {
                if let Some(ei) = bctx.master.effect_index(s(&m["effectId"])) {
                    self.apply_effect_idx(ei as u16, c)
                } else {
                    Ok(())
                }
            }
            "PlayTriggerChange"
            | "PlayEffectTriggerChange"
            | "PlayMovePositionTypeChange"
            | "InitialAdd"
            | "CardStatusEnchantChange"
            | "EffectChange"
            | "CostReduce"
            | "CostReviewReduce"
            | "CostPenetrateReduce"
            | "CostAdd"
            | "CostPenetrateAdd"
            | "CostReviewAdd"
            | "CostLessonBuffAdd"
            | "CostLessonBuffReduce"
            | "CostAggressiveAdd"
            | "CostAggressiveReduce"
            | "CostFullPowerPointAdd"
            | "CostFullPowerPointReduce"
            | "CostParameterBuffAdd"
            | "CostParameterBuffReduce"
            | "CostParameterBuffMultiplePerTurnReduce" => Ok(()),
            _ => {
                let name = if !raw.is_empty() {
                    raw
                } else {
                    let g = s(&m["growEffectId"]);
                    if g.is_empty() { "unknown-grow" } else { g }
                };
                self.record_unmodeled(name)
            }
        };
        res.map_err(|e| self.fast_err_to_string(e))
    }

    fn boot_apply_entry_item_grows<const BEFORE_DEAL: bool>(
        &mut self,
        entry_grows: &Cell,
        bctx: &mut BootstrapCtx<'_>,
    ) -> R {
        let Some(entries) = entry_grows.as_object() else {
            return Ok(());
        };
        for (item, entry) in entries {
            let ids = arr(&entry["growIds"]);
            if ids.is_empty() {
                continue;
            }
            let mut mods = Vec::with_capacity(ids.len());
            for id in ids {
                let gstr = s(id);
                let m = bctx.master.grow(gstr);
                if m.is_null() {
                    let msg = format!("unresolved entry grow {id}");
                    if let Err(e) = self.record_unmodeled(&msg) {
                        return Err(self.fast_err_to_string(e));
                    }
                    continue;
                }
                mods.push((Arc::<str>::from(gstr), m));
            }
            let mut lines = Vec::<(&str, i32)>::new();
            for target in arr(&entry["targets"]) {
                let id = s(&target["id"]);
                if id.is_empty() {
                    continue;
                }
                let passes = n(&target["passes"]).max(1);
                if let Some((_, v)) = lines.iter_mut().find(|(k, _)| *k == id) {
                    *v += passes;
                } else {
                    lines.push((id, passes));
                }
            }
            let live = self.boot_live_cards();
            for (id, lines) in lines {
                let pool: Vec<u16> = live
                    .iter()
                    .copied()
                    .filter(|&c| self.card_id_of(c) == id)
                    .collect();
                let copies = (pool.len() as i32).max(1);
                if lines % copies != 0 {
                    return Err(format!(
                        "ambiguous opening item growth: {item} grants {lines} lines across {copies} copies of {id}"
                    ));
                }
                for c in pool {
                    for _ in 0..lines / copies {
                        for (gid, m) in &mods {
                            if BEFORE_DEAL {
                                // Snapshots already have a hand. Fresh grants of
                                // InitialAdd must participate in the native deal.
                                if GrowKind::parse(s(&m["growType"])) == GrowKind::InitialAdd {
                                    self.card_mut(c).flags |= CARD_INITIAL_GROW;
                                    continue;
                                }
                            } else if let Some(info) = bctx.card_info.get_mut(c as usize) {
                                if !info.entry_ids.contains(gid) {
                                    info.entry_ids.push(Arc::clone(gid));
                                }
                            }
                            self.boot_apply_grow_modifier(m, c, bctx)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn boot_apply_setup_dynamic_grows(
        &mut self,
        initial_cards: &Cell,
        bctx: &mut BootstrapCtx<'_>,
    ) -> R {
        let initial: Option<HashMap<&str, &Cell>> = initial_cards.as_array().map(|cards| {
            cards
                .iter()
                .filter_map(|c| c["guid"].as_str().map(|g| (g, c)))
                .collect()
        });
        bctx.setup_dynamic_grows_from_initial = initial.is_some();
        let pool = self.boot_live_cards();
        let mut seen = HashSet::new();
        for c in pool {
            if !seen.insert(c) {
                continue;
            }
            let info = &bctx.card_info[c as usize];
            let dynamic_owned: Vec<Arc<str>>;
            let source: &[Arc<str>] = match &initial {
                None => &info.dynamic_ids,
                Some(by_guid) => match info.guid.as_deref().and_then(|g| by_guid.get(g)) {
                    Some(src) => {
                        dynamic_owned = arr(&src["dynamicGrowEffectIds"])
                            .iter()
                            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(Arc::from))
                            .collect();
                        &dynamic_owned
                    }
                    None if info.dynamic_ids.is_empty() => continue,
                    None => {
                        let label = info
                            .guid
                            .as_deref()
                            .unwrap_or_else(|| self.card_id_of(c));
                        return Err(format!("initial growth provenance missing card: {label}"));
                    }
                },
            };
            let has_lesson_val =
                info.has_explicit_lesson_val || self.card_ref(c).lesson_val_add != 0;
            let has_lesson_hit =
                info.has_explicit_lesson_hit || self.card_ref(c).lesson_hit_add != 0;
            let mut value: Option<i32> = None;
            let mut hits: Option<i32> = None;
            for gid in source {
                if info.entry_ids.contains(gid) {
                    continue;
                }
                let m = bctx.master.grow(gid.as_ref());
                if m.is_null() {
                    if !self.round.strict {
                        continue;
                    }
                    return Err(format!("unresolved setup grow {gid}"));
                }
                let raw = s(&m["growType"]);
                let ty = raw.strip_prefix("ProduceCardGrowEffectType_").unwrap_or(raw);
                match ty {
                    "LessonAdd" if !has_lesson_val => {
                        value = Some(value.unwrap_or(0) + n(&m["value"]));
                    }
                    "LessonReduce" if !has_lesson_val => {
                        value = Some(value.unwrap_or(0) - n(&m["value"]));
                    }
                    "LessonCountAdd" if !has_lesson_hit => {
                        hits = Some(hits.unwrap_or(0) + n(&m["value"]));
                    }
                    "LessonCountReduce" if !has_lesson_hit => {
                        hits = Some(hits.unwrap_or(0) - n(&m["value"]));
                    }
                    _ => continue,
                }
            }
            if let Some(v) = value {
                let cm = self.card_mut(c);
                cm.lesson_val_add = cm.lesson_val_add.saturating_add(v as i16);
            }
            if let Some(h) = hits {
                let cm = self.card_mut(c);
                cm.lesson_hit_add = cm.lesson_hit_add.saturating_add(h as i8);
            }
        }
        Ok(())
    }

    fn boot_opening_grant(
        &mut self,
        e: &Cell,
        timer: bool,
        bctx: &mut BootstrapCtx<'_>,
    ) -> R {
        if crate::tail(s(&e["pickRangeType"])) != "All" {
            return Err(format!(
                "opening {} growth needs uncaptured selection: {}",
                if timer { "timer" } else { "item" },
                s(&e["id"])
            ));
        }
        let sid = s(&e["produceCardSearchId"]);
        let Some(sidx) = bctx.master.search_index(sid) else {
            return Ok(());
        };
        let mut cands = SmallU16::new();
        let nc = match self.collect_search_candidates(sidx as u16, false, &mut cands) {
            Ok(n) => n,
            Err(err) => return Err(self.fast_err_to_string(err)),
        };
        for gid_str in refs(&e["produceCardGrowEffectIds"], "id") {
            let Some(&gidx) = bctx.fm.grow_by_id.get(gid_str) else {
                if let Err(err) = self.record_unmodeled(&format!("unresolved grow {gid_str}")) {
                    return Err(self.fast_err_to_string(err));
                }
                continue;
            };
            let gid_arc = Arc::<str>::from(gid_str);
            for i in 0..nc {
                let c = cands.as_slice()[i];
                if let Err(err) = self.apply_grow_to_card(c, gidx) {
                    return Err(self.fast_err_to_string(err));
                }
                if !timer {
                    if let Some(info) = bctx.card_info.get_mut(c as usize) {
                        if !info.entry_ids.contains(&gid_arc) {
                            info.entry_ids.push(Arc::clone(&gid_arc));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn boot_apply_opening_item_grows(
        &mut self,
        items: &Cell,
        status_effects: &Cell,
        bctx: &mut BootstrapCtx<'_>,
    ) -> R {
        if self.st.turn != 1 {
            return Ok(());
        }
        let phase = |tr: &Cell, name: &str| arr(&tr["phaseTypes"]).iter().any(|v| s(v) == name);
        for group in opening_item_effect_counts(bctx.master, items, status_effects) {
            if phase(&group["trigger"], "ProduceExamPhaseType_ExamStartExam") {
                continue;
            }
            for _ in n(&group["remaining"])..n(&group["count"]) {
                for e in arr(&group["effects"])
                    .iter()
                    .filter(|e| s(&e["effectType"]) == "ProduceExamEffectType_ExamAddGrowEffect")
                {
                    self.boot_opening_grant(e, false, bctx)?;
                }
            }
        }
        for st in arr(status_effects) {
            let id = s(&st["triggerId"]);
            let tr = bctx.master.trigger(id);
            if !phase(tr, "ProduceExamPhaseType_ExamTurnTimer")
                || tr["phaseValues"][0].as_i64() != Some(1)
                || n(&st["turnCount"]) < 1
            {
                continue;
            }
            for e in arr(&st["effects"])
                .iter()
                .map(|e| bctx.master.effect(s(&e["id"])))
                .filter(|e| s(&e["effectType"]) == "ProduceExamEffectType_ExamAddGrowEffect")
            {
                if !arr(&tr["fieldStatusTypes"]).is_empty()
                    || b(&tr["produceCardSearchId"])
                    || (b(&tr["lessonType"]) && !s(&tr["lessonType"]).ends_with("Unknown"))
                {
                    return Err(format!(
                        "opening timer growth needs initial trigger evidence: {id}"
                    ));
                }
                if !bctx.setup_dynamic_grows_from_initial {
                    return Err(format!(
                        "opening timer growth needs initial card provenance: {id}"
                    ));
                }
                self.boot_opening_grant(e, true, bctx)?;
            }
        }
        Ok(())
    }

    fn boot_mark_arrivals_used(&mut self) {
        let turn = self.st.turn as i8;
        let piles = self.copy_piles_u16();
        for (pile, trig_code) in [
            (&piles[0], crate::master::MOVE_TRIG_HAND),
            (&piles[4], crate::master::MOVE_TRIG_HOLD),
        ] {
            for &c in pile {
                let fi = self.card_ref(c).form_idx as usize;
                let form = self.fm().forms[fi];
                if form.move_trigger_type == trig_code && form.moves_len > 0 {
                    let ms = form.moves_start as usize;
                    let ml = form.moves_len as usize;
                    let no_move_trigs = self.fm().move_links[ms..ms + ml]
                        .iter()
                        .all(|l| l.trigger_idx == NONE16);
                    if no_move_trigs {
                        self.card_mut(c).move_used_turn = turn;
                    }
                }
            }
        }
    }

    fn boot_apply_opening(
        &mut self,
        start: &Cell,
        entry_grows: &Cell,
        items: &Cell,
        bctx: &mut BootstrapCtx<'_>,
    ) -> R {
        if start.is_null() {
            self.st.block = bctx.cfg.block;
            for item in arr(items) {
                self.apply_item(item_id(item), item, true).map_err(|e| self.fast_err_to_string(e))?;
            }
            for ph in [
                PhaseKind::StartExamPlay,
                PhaseKind::ExamStartTurn,
                PhaseKind::ExamTurnTimer,
                PhaseKind::ExamTurnInterval,
            ] {
                if let Err(e) = self.fire_phase(ph, EVT_NONE) {
                    return Err(self.fast_err_to_string(e));
                }
            }
        } else {
            self.boot_restore_snapshot(start, start, true, bctx)?;
            self.boot_apply_entry_item_grows::<false>(entry_grows, bctx)?;
            self.boot_apply_setup_dynamic_grows(&start["initialCards"], bctx)?;
            self.boot_apply_opening_item_grows(items, &start["statusEffects"], bctx)?;
        }
        if !start.is_null() || bctx.cfg.main_start_seen {
            self.boot_mark_arrivals_used();
        }
        Ok(())
    }
}

// ============================================================================
// Typed audit command interface for `SimCore<AuditObserver, HistoryReplaySelect>`
// ============================================================================

impl SimCore<AuditObserver, HistoryReplaySelect> {
    pub fn play_audit(&mut self, index: usize, recorded: bool, history_type: Option<i32>) -> R {
        self.observer.probes.clear();
        if let Some(ht) = history_type {
            if let Err(e) = self.selector.consume_command_history(ht) {
                return Err(self.fast_err_to_string(e));
            }
        }
        match self.play_card_inner(index, false, false, recorded) {
            Ok(()) | Err(FastErr::ScoreLimit) => Ok(()),
            Err(e) => Err(self.fast_err_to_string(e)),
        }
    }

    pub fn drink_audit(
        &mut self,
        id: &str,
        move_targets: Option<&Cell>,
        history_type: Option<i32>,
    ) -> R {
        self.observer.probes.clear();
        if let Some(mt) = move_targets {
            self.selector.move_targets = MoveTargets::capture(mt);
        }
        if let Some(ht) = history_type {
            if let Err(e) = self.selector.consume_command_history(ht) {
                return Err(self.fast_err_to_string(e));
            }
        }
        match self.use_drink_id(id) {
            Ok(()) | Err(FastErr::ScoreLimit) => Ok(()),
            Err(e) => Err(self.fast_err_to_string(e)),
        }
    }

    pub fn end_turn_audit(
        &mut self,
        automatic: bool,
        move_targets: Option<&Cell>,
        hold_release_targets: Option<&Cell>,
        history_type: Option<i32>,
    ) -> R {
        self.observer.probes.clear();
        if let Some(mt) = move_targets {
            self.selector.move_targets = MoveTargets::capture(mt);
        }
        if let Some(hrt) = hold_release_targets {
            self.selector.hold_release_targets = MoveTargets::capture(hrt);
        }
        if let Some(ht) = history_type {
            if let Err(e) = self.selector.consume_command_history(ht) {
                return Err(self.fast_err_to_string(e));
            }
        }
        match self.end_turn(automatic, !automatic) {
            Ok(()) | Err(FastErr::ScoreLimit) => Ok(()),
            Err(e) => Err(self.fast_err_to_string(e)),
        }
    }

    pub fn finalize_audit(&mut self) -> bool {
        self.observer.finalize_native_created_identity()
    }

    pub fn apply_audit_command(&mut self, command: &Cell) -> R {
        self.observer.probes.clear();
        if let Some(v) = command.get("moveTargets") {
            self.selector.move_targets = MoveTargets::capture(v);
        }
        if let Some(v) = command.get("holdReleaseTargets") {
            self.selector.hold_release_targets = MoveTargets::capture(v);
        }
        if let Some(v) = command.get("choicesByPlay") {
            self.selector.choices_by_play = ChoicesByPlay::capture(v);
        }
        if let Some(v) = command.get("historyActions") {
            self.selector.history_actions = History::capture(v);
        }
        if let Some(v) = command.get("historyCursor") {
            self.selector.history_cursor = n(v);
        }
        if b(&command["resetBoundaryScore"]) {
            self.st.boundary_card_score = 0;
        }
        if self.selector.recorded() {
            if let Some(ty) = command["historyType"].as_i64() {
                if let Err(e) = self.selector.consume_command_history(ty as i32) {
                    return Err(self.fast_err_to_string(e));
                }
            }
        }
        match s(&command["op"]) {
            "play" => {
                let index = command["index"]
                    .as_u64()
                    .ok_or("play needs a hand index")? as usize;
                if b(&command["free"]) || b(&command["forced"]) {
                    return Err("forced plays are engine-internal".into());
                }
                let recorded = b(&command["recorded"]);
                match self.play_card_inner(index, false, false, recorded) {
                    Ok(()) | Err(FastErr::ScoreLimit) => Ok(()),
                    Err(e) => Err(self.fast_err_to_string(e)),
                }
            }
            "end" => {
                let automatic = b(&command["automatic"]);
                match self.end_turn(automatic, command["automatic"].as_bool() == Some(false)) {
                    Ok(()) | Err(FastErr::ScoreLimit) => Ok(()),
                    Err(e) => Err(self.fast_err_to_string(e)),
                }
            }
            "drink" => self.use_drink_id(s(&command["id"])).map_err(|e| self.fast_err_to_string(e)),
            "item" => self.use_item_wire(s(&command["id"]), command).map_err(|e| self.fast_err_to_string(e)),
            "finalize" => {
                self.observer.finalize_native_created_identity();
                Ok(())
            }
            other => Err(format!("invalid audit command: {other}")),
        }
    }
}

// ============================================================================
// Explicit Select validation entrypoint for `SimCore<O, ExplicitQueueSelect>`
// ============================================================================

impl<O: SimObserver> SimCore<O, ExplicitQueueSelect> {
    pub fn step_with_selects(&mut self, action: i32, selects: Vec<Vec<usize>>) -> R {
        self.selector.set_choices(selects);
        match self.step(action) {
            Ok(()) | Err(FastErr::ScoreLimit) => Ok(()),
            Err(e) => Err(self.fast_err_to_string(e)),
        }
    }
}
