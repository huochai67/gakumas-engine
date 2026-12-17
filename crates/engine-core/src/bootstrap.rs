use crate::master_views::EnchantOptions;
use crate::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

// A native MainStart and a live exam_state both describe an already running board.
// They differ in pool layout and in whether the first-turn command prefix ran.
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

impl Engine {
    /// Hydrate a normalized opening directly from the v1 JSON wire format.
    pub fn from_json(master: Arc<Master>, bytes: &[u8]) -> R<Self> {
        let opts = serde_json::from_slice(bytes).map_err(|e| format!("invalid JSON: {e}"))?;
        Self::new(master, opts)
    }

    pub fn new(master: Arc<Master>, mut opts: Cell) -> R<Self> {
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
        let hand = extract_pool(&mut opts, "initialHand");
        let deck = extract_pool(&mut opts, "deck");
        let future = extract_pool(&mut opts, "futureDeck");
        let statuses = take_field(&mut opts, "statusEffects");
        let pre = take_field(&mut opts, "preStatuses");
        let items = take_field(&mut opts, "items");
        let entry = take_field(&mut opts, "entryGrows");
        let initial = take_field(&mut opts, "initialCards");
        let drinks = extract_pool(&mut opts, "drinks");
        let native = take_field(&mut opts, "nativeCreatedCards");
        let require_identity = b(&opts["strict"]) && !native.is_null();
        let used_supports = extract_pool(&mut opts, "initialUsedSupportCards");
        let base = take_field(&mut opts, "baseline");
        if opts.get("judgeWeights").is_none() {
            inherit(&mut opts, "judgeWeights", &base["judgeWeights"]);
        }
        inherit(&mut opts, "turnTargets", &base["turnTargets"]);
        let mut e = Self::empty(master, &mut opts);
        let opt = &opts;
        e.x.next_uid = 1;
        e.x.require_native_created_identity = require_identity;
        e.x.native_created_applied = arr(&native).is_empty();
        e.x.native_created_cards = Arc::new(native.into_array().unwrap_or_default());
        e.x.turn_used_support_cards = used_supports;
        e.strict = b(&opt["strict"]);
        e.rng = n(&opt["randomState"]) as u32;
        e.limit_turn = nonzero(n(&opt["limitTurn"]), 12);
        if opt["limitTurn"].is_null() {
            e.limit_turn = default_i(&base["LimitTurn"], e.limit_turn);
        }
        e.x.turn_start_limit_turn = Some(e.limit_turn);
        e.limit_border = n(&opt["limitBorder"]).max(0);
        e.draw_per_turn = nonzero(
            n(&opt["drawPerTurn"]),
            e.config.settings.turn_start_distribute,
        );
        e.play_per_turn = default_i(&opt["playPerTurn"], 1);
        e.auto_end_turn = opt["autoEndTurn"].as_bool() != Some(false);
        e.max_stamina = default_i(&opt["maxStamina"], 39);
        e.stamina = default_i(&base["Stamina"], default_i(&opt["stamina"], e.max_stamina));
        e.max_stamina = default_i(&base["MaxStamina"], e.max_stamina);
        e.turn = default_i(&opt["startTurn"], n(&base["CurrentTurn"]));
        e.block = n(&base["Block"]);
        e.judge_parameter = n(&base["JudgeParameter"]);
        e.total_consume_stamina = n(&opt["totalConsumeStamina"]);
        let p = &opt["parameter"];
        e.parameter = Attr {
            vocal: n(&p["vocal"]),
            dance: n(&p["dance"]),
            visual: n(&p["visual"]),
        };
        e.stance = Stance {
            ty: n(&opt["stance"]["type"]),
            step: default_i(&opt["stance"]["step"], 1),
        };
        e.stance_change_count = StanceCounts::load(&opt["stanceChangeCount"], e.stance.ty);
        for row in hand {
            let c = e.add_card(row);
            e.pools.hand.push(c);
        }
        for row in deck {
            let c = e.add_card(row);
            e.pools.deck.push(c);
        }
        for layer in future {
            if let Some(rows) = layer.into_array() {
                let ids = rows.into_iter().map(|row| e.add_card(row)).collect();
                e.future_deck.push(ids);
            }
        }
        for row in drinks {
            let id = item_id(&row);
            if let Some(d) = e.drinks.iter_mut().find(|d| d.id() == id) {
                d.uses += 1;
            } else {
                let mut d = Drink::new(row)?;
                d.timing_class = e.master.drink_timing_class(d.id());
                e.drinks.push(d);
            }
        }
        let snap = data!({"snapshot":true,"tickOnGrant":true});
        for st in arr(&base["Statuses"]) {
            let kind = s(&st["kind"]);
            let id = st["id"].as_str().filter(|s| !s.is_empty()).unwrap_or(kind);
            let mut opts = snap.clone();
            if !st["uses"].is_null() {
                opts["uses"] = st["uses"].clone();
            }
            if !s(&st["searchId"]).is_empty() {
                opts["searchId"] = st["searchId"].clone();
            }
            e.apply_status_enchant(
                id,
                n(&st["value"]),
                nonzero(n(&st["turns"]), 999),
                kind,
                &opts,
            )?;
        }
        e.hydrate_passives(&items, &statuses, skip)?;
        e.hydrate_statuses(&items, &statuses, &snap)?;
        let mut cards = Vec::with_capacity(e.pools.hand.len() + e.pools.deck.len());
        cards.extend_from_slice(&e.pools.hand);
        cards.extend_from_slice(&e.pools.deck);
        e.arm_card_growth(&cards)?;
        for st in arr(&pre) {
            let kind = s(&st["kind"]);
            if kind.is_empty() {
                continue;
            }
            e.statuses.retain(|r| !r.is_kind(kind));
            let id = st["id"].as_str().filter(|s| !s.is_empty()).unwrap_or(kind);
            e.statuses.push(Status::new(
                id,
                kind,
                n(&st["value"]),
                default_i(&st["turns"], 999),
                st["grantedTurn"].as_i64(),
            ));
        }
        if skip {
            let turn = e.turn;
            for ench in &mut e.enchantments {
                if ench.rule().phase.as_ref() == "ProduceExamPhaseType_StartPlay"
                    && ench.rule().play_search_id.is_empty()
                {
                    ench.last_start_play_turn = Some(turn);
                }
            }
        } else {
            if e.turn == 1 && !e.config.turn_gimmicks.is_empty() {
                e.apply_turn_gimmicks("turnStart", e.turn, None)?;
            }
            if !has_initial_state && !e.pools.hand.is_empty() && !e.config.support_cards.is_empty()
            {
                let hand = e.pools.hand.clone();
                e.check_support_card_upgrades(&hand)?;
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
            e.apply_opening(&start, &entry, &items)?;
        } else if !capture.is_null() {
            e.restore_snapshot(&capture, &capture["pools"], false);
            // These piles were added after the initial hand/deck were armed.
            // Their card-owned triggers also observe plays before the next draw.
            cards.clear();
            cards.extend_from_slice(&e.pools.grave);
            cards.extend_from_slice(&e.pools.lost);
            cards.extend_from_slice(&e.pools.hold);
            e.arm_card_growth(&cards)?;
            e.apply_entry_item_grows(&entry)?;
            e.apply_setup_dynamic_grows(&initial)?;
            if skip {
                e.apply_opening_item_grows(&items, &statuses)?;
                e.mark_arrivals_used();
            }
            e.stamp_cards();
        }
        // A lossless wire board can be observed even if its rules cannot be
        // imported. Forks share the prepared core (or the precise import error).
        e.prepare_wire_sim();
        Ok(e)
    }

    fn hydrate_passives(&mut self, items: &Cell, statuses: &Cell, skip: bool) -> R {
        let master = Arc::clone(&self.master);
        let config = Arc::clone(&self.config);
        let observed = (skip && statuses.is_array()) || arr(statuses).iter().any(|se| b(&se["triggerId"]));
        let mut triggers: HashSet<&str> = HashSet::new();
        if observed {
            triggers.extend(config.item_triggers.iter().map(AsRef::as_ref));
        }
        for item in arr(items) {
            let owner = item_id(item);
            let mut grant = |id: &str, uses: Option<i32>| -> R {
                if id.is_empty() {
                    return Ok(());
                }
                if observed {
                    // The live snapshot, including an empty one, owns remaining uses.
                    if let Some(tr) = master.enchant(id)["produceExamTriggerId"].as_str() {
                        triggers.insert(tr);
                    }
                } else {
                    let count = match uses {
                        Some(count) => count,
                        None => master.listed_item_enchant_uses(owner, id)?,
                    };
                    let opts = EnchantOptions {
                        from_item: true,
                        charges: (count != 0).then_some(count),
                        ..Default::default()
                    };
                    if let Some(i) = self.register_subscription(id, opts)? {
                        self.enchantments[i].pending = false;
                    }
                }
                Ok(())
            };
            if let Some(effects) = item["effects"].as_array() {
                for effect in effects {
                    let uses = effect["uses"].as_i64().map(|v| v as i32);
                    grant(s(&effect["id"]), uses)?;
                }
            } else {
                for (id, uses) in master.item_enchant_grants(owner) {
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
                let effect_ids: Vec<_> = captured_effects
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
                // `live_trigger: Some(id)` tells `register_subscription` that `effect_turn` is
                // remaining turns inclusive of `self.turn` (`expires_turn = cur_turn + effect_turn - 1`).
                let opts = EnchantOptions {
                    live_trigger: Some(id),
                    effect_ids: &effect_ids,
                    captured_effects,
                    from_item,
                    encore: b(&se["isEncoreEnchant"]),
                    charges: b(&se["isCountLimited"]).then(|| n(&se["uses"])),
                    effect_turn,
                    per_turn_limit,
                    ..Default::default()
                };
                if let Some(i) = self.register_subscription(id, opts)? {
                    let cur_turn = self.turn;
                    let ench = &mut self.enchantments[i];
                    ench.pending = false;
                    let count = &se["initialPhaseCounts"][ench.rule().phase.as_ref()];
                    if count.as_u64().is_some() {
                        ench.count = n(count);
                        ench.count_turn = Some(cur_turn);
                    }
                    if per_turn_limit > 0 && se["limitCountInTurnRemain"].as_i64().is_some() {
                        let remain = n(&se["limitCountInTurnRemain"]).max(0);
                        let spent = (per_turn_limit - remain).max(0);
                        if spent > 0 {
                            ench.fired_turn = cur_turn;
                            ench.fired_this_turn = spent;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn restore_snapshot(&mut self, board: &Cell, pools: &Cell, contest: bool) {
        for name in ["grave", "lost", "hold"] {
            if !contest && arr(&pools[name]).is_empty() {
                continue;
            }
            let layer = arr(&pools[name])
                .iter()
                .map(|row| self.add_card(row.clone()))
                .collect();
            *self.pools.get_mut(name) = layer;
        }
        self.block = default_i(
            &board["block"],
            if contest {
                self.config.block
            } else {
                self.block
            },
        );
        self.full_power_point = default_i(&board["fullPowerPoint"], self.full_power_point);
        self.full_power_point_sum =
            default_i(&board["fullPowerPointSum"], self.full_power_point_sum);
        self.judge_parameter = default_i(&board["judgeParameter"], self.judge_parameter);
        if [
            "judgeParameterVocal",
            "judgeParameterDance",
            "judgeParameterVisual",
        ]
        .iter()
        .any(|&k| !board[k].is_null())
        {
            self.score_by_attr = Attr {
                vocal: n(&board["judgeParameterVocal"]),
                dance: n(&board["judgeParameterDance"]),
                visual: n(&board["judgeParameterVisual"]),
            };
            self.turn_score =
                self.score_by_attr.vocal + self.score_by_attr.dance + self.score_by_attr.visual;
        } else if !board["judgeParameter"].is_null() {
            self.turn_score = self.judge_parameter;
        }
    }

    fn mark_arrivals_used(&mut self) {
        for (name, trigger) in [
            ("hand", "Hand"),
            ("hold", "Hold"),
        ] {
            for i in 0..self.pools.get(name).len() {
                let c = self.pools.get(name)[i];
                let card = self.card(c);
                let row = self.master.card(card.id(), card.upgrade_count());
                if tail(s(&row["moveEffectTriggerType"])) == trigger
                    && !refs(&row["moveProduceExamEffectIds"], "produceExamEffectId").is_empty()
                    && refs(&row["moveProduceExamTriggerIds"], "produceExamTriggerId").is_empty()
                {
                    let turn = self.turn;
                    self.card_mut(c).set_move_effect_used_turn(turn);
                }
            }
        }
    }

    pub fn apply_opening(&mut self, start: &Cell, entry_grows: &Cell, items: &Cell) -> R {
        if start.is_null() {
            self.block = self.config.block;
            // Subscriptions were registered before the first gimmick/support pass. Execute
            // only direct item payloads here; re-registering subscriptions fires them twice.
            let master = Arc::clone(&self.master);
            for item in arr(items) {
                for effect in master.consumable_effect_views(item_id(item), false) {
                    if !s(&effect.as_row()["effectType"]).contains("ExamStatusEnchant") {
                        self.apply_effect_cell(effect.as_row(), None)?;
                    }
                }
            }
            self.fire_exam_start_enchants()?;
            self.fire_turn_start_enchants(&Cell::Null)?;
        } else {
            self.restore_snapshot(start, start, true);
            self.apply_entry_item_grows(entry_grows)?;
            self.apply_setup_dynamic_grows(&start["initialCards"])?;
            self.apply_opening_item_grows(items, &start["statusEffects"])?;
        }
        if !start.is_null() || self.config.main_start_seen {
            self.mark_arrivals_used();
        }
        Ok(())
    }
}

// The capture stores a timer's payload and elapsed count, not its delay or its
// provenance. Resolve the entire ordered payload; one effect ID is not a key.
type Timer = (&'static str, i32);

pub(crate) fn timer(row: &Cell) -> Option<Timer> {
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

impl Engine {
    fn hydrate_statuses(&mut self, items: &Cell, statuses: &Cell, snap: &Cell) -> R {
        let master = Arc::clone(&self.master);
        let mut timers: HashMap<Vec<&str>, TimerEvidence> = HashMap::new();
        for se in arr(statuses).iter().filter(|se| pending_timer(se)) {
            timers.entry(pending_ids(se)).or_default().pending += 1;
        }
        if !timers.is_empty() {
            for effect in master.table("ProduceExamEffect") {
                if let Some(t) = timer(effect) {
                    if let Some(evidence) = timers.get_mut(&timer_payload(effect)) {
                        evidence.master_timers.insert(t);
                    }
                }
            }
            if self.turn == 1 {
                for group in self.opening_item_effect_counts(items, statuses) {
                    let spent = n(&group["count"]) - n(&group["remaining"]);
                    if !b(&group["nativeCount"]) || spent <= 0 {
                        continue;
                    }
                    for eff in arr(&group["effects"]) {
                        if let Some(t) = timer(eff) {
                            // The item group owns its resolved master rows only for this loop.
                            // Compare the ID slices rather than borrowing any of its IDs into the index.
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
                    self.apply_status_enchant(
                        "",
                        0,
                        nonzero(turn, 999),
                        "antiDebuff",
                        &data!({
                            "snapshot": true,
                            "tickOnGrant": true,
                            "uses": default_i(&se["uses"], nonzero(n(&se["iconValue"]), 1))
                        }),
                    )?;
                    continue;
                }
                "PlayCountBuff" => {
                    let search_id = s(&se["searchId"]);
                    let mut opts = data!({
                        "snapshot": true,
                        "tickOnGrant": true,
                        "uses": default_i(&se["uses"], 1),
                    });
                    if !search_id.is_empty() {
                        opts["searchId"] = data!(search_id);
                    }
                    self.apply_status_enchant(
                        "",
                        val.max(1),
                        nonzero(turn, 1),
                        "effectPlayCountBuff",
                        &opts,
                    )?;
                    continue;
                }
                "SearchPlayCardCostChange" => {
                    let search_id = s(&se["searchId"]);
                    let mut opts = data!({
                        "snapshot": true,
                        "tickOnGrant": true,
                        "uses": default_i(&se["uses"], 1),
                    });
                    if !search_id.is_empty() {
                        opts["searchId"] = data!(search_id);
                    }
                    self.apply_status_enchant(
                        "",
                        val,
                        nonzero(turn, 999),
                        "cardCostFix",
                        &opts,
                    )?;
                    continue;
                }
                "SearchPlayCardLimitLesson"
                | "SearchPlayCardLimitPower"
                | "SearchPlayCardLimitSkill" => {
                    let search_id = s(&se["searchId"]);
                    let mut opts = snap.clone();
                    if !search_id.is_empty() {
                        opts["searchId"] = data!(search_id);
                    }
                    self.apply_status_enchant(
                        "",
                        0,
                        nonzero(turn, 1),
                        "cardPlayLimit",
                        &opts,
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
                    // Prefer exact source timer effect ID (`fromExamEffectIds`) exported from live
                    // `TriggerEffectStatusEffect.FromExamEffectList` when available.
                    let direct_timer = arr(&se["fromExamEffectIds"])
                        .iter()
                        .filter_map(|v| v.as_str().filter(|s| !s.is_empty()))
                        .find_map(|fid| timer(master.effect(fid)));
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
                        } else if !self.strict {
                            // Live non-strict snapshot: pick the earliest non-expired matching timer
                            // instead of failing the entire open-info solve into blind fallback.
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
                        if self.strict {
                            return Err(format!("expired native timer snapshot: {}", ids.join(",")));
                        }
                        continue;
                    }
                    let source = (exact_item || se["fromItem"] == true).then_some("item");
                    for id in ids {
                        let index = master.effect_index(id).ok_or_else(|| {
                            format!("native timer effect missing from master: {id}")
                        })?;
                        self.schedule_master(remaining, index, source, phase)?;
                    }
                    continue;
                }
                _ => continue,
            };
            self.apply_status_enchant("", value, turn, kind, snap)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aliases() -> Arc<Master> {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceItem"] = data!([
            {"id":"short","produceItemEffectIds":["two"]},
            {"id":"long","produceItemEffectIds":["three"]}
        ]);
        tables["ProduceItemEffect"] = data!([
            {"id":"two","effectType":"ExamStatusEnchant","produceExamStatusEnchantId":"shared","effectCount":2},
            {"id":"three","effectType":"ExamStatusEnchant","produceExamStatusEnchantId":"shared","effectCount":3}
        ]);
        tables["ProduceExamStatusEnchant"] = data!([{"id":"shared","produceExamTriggerId":"end","produceExamEffectIds":["shield"]}]);
        tables["ProduceExamTrigger"] = data!([{"id":"end","phaseTypes":["ProduceExamPhaseType_ExamEndTurn"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"shield","effectType":"ExamBlock","effectValue1":3}]);
        Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap())
    }

    fn shields(mut board: Engine) -> [i32; 4] {
        std::array::from_fn(|i| {
            board.turn = i as i32 + 1;
            board.tick_triggers("ProduceExamPhaseType_ExamEndTurn", &Cell::Null).unwrap();
            board.block
        })
    }

    #[test]
    fn captured_grave_card_grows_before_it_is_redrawn() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceCard"] = data!([
            {"id":"play","upgradeCount":0,"category":"ActiveSkill","playEffects":[]},
            {"id":"grow","upgradeCount":0,"category":"ActiveSkill","produceCardStatusEnchantId":"grow_once","playEffects":[]}
        ]);
        tables["ProduceCardStatusEnchant"] = data!([
            {"id":"grow_once","produceExamTriggerId":"on_play","produceCardGrowEffectIds":["add"],"triggerCount":1}
        ]);
        tables["ProduceExamTrigger"] = data!([
            {"id":"on_play","phaseTypes":["ProduceExamPhaseType_ExamPlayCountInterval"],"phaseValues":[1]}
        ]);
        tables["ProduceCardGrowEffect"] = data!([
            {"id":"add","effectType":"ProduceCardGrowEffectType_LessonAdd","value":15}
        ]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let mut board = Engine::new(master, data!({
            "skipInitialTurnStart":true,"startTurn":2,"limitTurn":4,"autoEndTurn":false,
            "capture":{"pools":{"hand":[{"id":"play"}],"grave":[{"id":"grow"}]}}
        })).unwrap();
        let owner = board.pools.grave[0];
        board.step(0).unwrap();
        let card = board.card_at(owner);
        let added: i32 = card.added_grows().iter().map(|g| n(&g["value"])).sum();
        assert_eq!(card.lesson_value_add() + added, 15);
    }

    #[test]
    fn shared_enchant_exhausts_each_granting_items_own_uses() {
        let master = aliases();
        for (items, expected) in [
            (data!([{"id":"short","effects":[{"id":"shared"}]}]), [3, 6, 6, 6]),
            (data!(["long"]), [3, 6, 9, 9]),
            (data!([{"id":"two","effects":[{"id":"shared"}]}, "long"]), [6, 12, 15, 15]),
        ] {
            let board = Engine::new(Arc::clone(&master), data!({"items":items})).unwrap();
            assert_eq!(shields(board), expected);
        }
    }

    #[test]
    fn anonymous_alias_requires_evidence_and_does_not_rearm_a_snapshot() {
        let master = aliases();
        let items = data!([{"id":"anonymous","effects":[{"id":"shared"}]}]);
        assert!(Engine::new(Arc::clone(&master), data!({"items":&items})).is_err());
        for (statuses, expected) in [
            (data!([{"triggerId":"end","effects":[{"id":"shield"}],"isCountLimited":true,"uses":1}]), [3; 4]),
            (data!([]), [0; 4]),
        ] {
            let board = Engine::new(Arc::clone(&master), data!({"items":&items,"skipInitialTurnStart":true,"statusEffects":statuses})).unwrap();
            assert_eq!(shields(board), expected);
        }
    }
}
