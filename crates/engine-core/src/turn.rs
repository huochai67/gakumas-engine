use crate::context::ForcePlay;
use crate::effects::{EffectView, RootEffect};
use crate::enchants::{Gate, LiveGate, PhaseEvent};
use crate::growth::{duration_grow_turns, is_duration_grow_modifier};
use crate::*;

const POOLS: [&str; 5] = ["hand", "deck", "grave", "lost", "hold"];
const CARD_AFTER: &str = "ProduceExamPhaseType_ExamCardPlayAfter";
const STAMINA_REDUCE: &str = "ProduceExamPhaseType_ExamStaminaReduce";

fn grow_kind(m: &Cell) -> &str {
    let ty = s(&m["growType"]);
    ty.strip_prefix("ProduceCardGrowEffectType_").unwrap_or(ty)
}
fn effect_kind(e: &Cell) -> &str {
    let ty = s(&e["effectType"]);
    ty.strip_prefix("ProduceExamEffectType_").unwrap_or(ty)
}
fn includes(v: &Cell, key: &Cell) -> bool {
    arr(v).contains(key)
}

// These modifiers change an operand on *each* matching root, before its single native
// rounding/consumption. They are not additional effect executions after the root list.
#[derive(Default)]
struct RootGrows {
    review_dep: i32,
    block_dep: i32,
    aggressive_dep: i32,
    block: i32,
    review: i32,
    aggressive: i32,
    concentration: i32,
    full_power: i32,
    merged_review_dep: bool,
    merged_block_dep: bool,
}
impl RootGrows {
    fn collect(&mut self, m: &Cell, custom: bool) {
        let value = n(&m["value"]);
        match grow_kind(m) {
            "LessonDependExamReviewAdd" if custom => self.review_dep += value,
            "LessonDependBlockAdd" if custom => self.block_dep += value,
            "LessonDependExamCardPlayAggressiveAdd" => self.aggressive_dep += value,
            "BlockAdd" => self.block += value,
            "ReviewAdd" => self.review += value,
            "AggressiveAdd" => self.aggressive += value,
            "LessonBuffAdd" => self.concentration += value,
            "FullPowerPointAdd" => self.full_power += value,
            _ => (),
        }
    }
    fn skip_payout(&self, m: &Cell, custom: bool) -> bool {
        match grow_kind(m) {
            "LessonAdd"
            | "LessonCountAdd"
            | "ReviewAdd"
            | "BlockAdd"
            | "FullPowerPointAdd"
            | "LessonDependExamCardPlayAggressiveAdd" => true,
            "AggressiveAdd" => self.aggressive != 0,
            "LessonBuffAdd" => self.concentration != 0,
            "LessonDependExamReviewAdd" => custom && self.merged_review_dep,
            "LessonDependBlockAdd" => custom && self.merged_block_dep,
            "EffectAdd" if custom => true,
            _ => is_duration_grow_modifier(m),
        }
    }
}

// Keep immutable master roots borrowed; materialize a row only if one of its operands changes.
fn grown_roots<'a>(
    master: &'a Master,
    roots: impl Iterator<Item = EffectView<'a>>,
    custom: &[Cell],
    added: &[Cell],
    ambiguous: bool,
    grow: &mut RootGrows,
) -> Vec<RootEffect<'a>> {
    native_span!(GrownRoots);
    if custom.is_empty() && added.is_empty() {
        return roots.map(RootEffect::Master).collect();
    }
    let intrinsic = if ambiguous { &[][..] } else { custom };
    let mut durations = Vec::new();
    for (mods, is_custom) in [(intrinsic, true), (added, false)] {
        for m in mods {
            grow.collect(m, is_custom);
            if is_duration_grow_modifier(m) {
                durations.push(m);
            }
        }
    }
    let mut has_effect_change = false;
    let mut has_effect_add = false;
    let mut has_trigger_change = false;
    for m in custom {
        match grow_kind(m) {
            "EffectChange" => has_effect_change = true,
            "EffectAdd" => has_effect_add = true,
            "PlayEffectTriggerChange" => has_trigger_change = true,
            _ => {}
        }
    }
    let (min, max) = roots.size_hint();
    let mut list = Vec::with_capacity(max.unwrap_or(min));
    for view in roots {
        let e = view.as_row();
        let mut row = RootEffect::Master(view);
        if has_effect_change {
            if let Some(m) = custom.iter().find(|m| {
                grow_kind(m) == "EffectChange"
                    && b(&m["effectId"])
                    && includes(&m["targetEffectIds"], &e["id"])
            }) {
                if let Some(replacement) = master.effect_view(s(&m["effectId"])) {
                    row = RootEffect::Master(replacement);
                    let trigger = &e["_produceExamTriggerId"];
                    if b(trigger) && trigger != &row["_produceExamTriggerId"] {
                        row.to_mut()["_produceExamTriggerId"] = trigger.clone();
                    }
                }
            }
        }
        list.push(row);
    }
    if has_effect_add {
        for m in custom
            .iter()
            .filter(|m| grow_kind(m) == "EffectAdd" && b(&m["effectId"]))
        {
            if let Some(view) = master.effect_view(s(&m["effectId"])) {
                list.push(RootEffect::Master(view));
            }
        }
    }
    let (mut has_aggressive, mut has_concentration) = (false, false);
    let any_delta = grow.review_dep != 0
        || grow.block_dep != 0
        || grow.aggressive_dep != 0
        || grow.block != 0
        || grow.review != 0
        || grow.aggressive != 0
        || grow.concentration != 0
        || grow.full_power != 0;
    if has_trigger_change || any_delta {
        for row in &mut list {
            if has_trigger_change {
                if let Some(m) = custom.iter().find(|m| {
                    grow_kind(m) == "PlayEffectTriggerChange"
                        && b(&m["triggerId"])
                        && includes(&m["targetTriggerIds"], &row["_produceExamTriggerId"])
                }) {
                    if m["triggerId"] != row["_produceExamTriggerId"] {
                        row.to_mut()["_produceExamTriggerId"] = m["triggerId"].clone();
                    }
                }
            }
            if any_delta {
                let delta = match effect_kind(row) {
                    "ExamLessonDependExamReview" => {
                        grow.merged_review_dep = grow.review_dep != 0;
                        grow.review_dep
                    }
                    "ExamLessonDependBlock" => {
                        grow.merged_block_dep = grow.block_dep != 0;
                        grow.block_dep
                    }
                    "ExamLessonDependExamCardPlayAggressive" => grow.aggressive_dep,
                    "ExamBlock" => grow.block,
                    "ExamReview" => grow.review,
                    "ExamCardPlayAggressive" => {
                        has_aggressive = true;
                        grow.aggressive
                    }
                    "ExamLessonBuff" => {
                        has_concentration = true;
                        grow.concentration
                    }
                    "ExamFullPowerPoint" => grow.full_power,
                    _ => 0,
                };
                if delta != 0 {
                    let value = n(&row["effectValue1"]) + delta;
                    row.to_mut()["effectValue1"] = data!(value);
                }
            }
        }
    }
    for (had, value, key, ty) in [
        (
            has_aggressive,
            grow.aggressive,
            "aggressive_add",
            "ProduceExamEffectType_ExamCardPlayAggressive",
        ),
        (
            has_concentration,
            grow.concentration,
            "lesson_buff_add",
            "ProduceExamEffectType_ExamLessonBuff",
        ),
    ] {
        if !had && value != 0 {
            list.push(RootEffect::owned(
                data!({"produceExamEffectId":format!("g_effect-{key}-{value}"),"effectType":ty,
                "effectValue1":value,"effectValue2":0,"effectCount":0,"effectTurn":0}),
            ));
        }
    }
    if !durations.is_empty() {
        for row in &mut list {
            if let Some(turns) = duration_grow_turns(row, &durations) {
                row.to_mut()["effectTurn"] = turns.into();
            }
        }
    }
    list
}

impl Engine {
    fn payment_error(&self, stats: &CardCosts, manual_hp: Option<i32>) -> Option<&'static str> {
        if stats.review > self.status_value("review") {
            return Some("not enough review");
        }
        if stats.concentration > self.status_value("concentration") {
            return Some("not enough concentration");
        }
        if stats.good > self.status_turns("parameterBuff") {
            return Some("not enough good condition");
        }
        if stats.excellent > self.status_turns("parameterBuffPerTurn") {
            return Some("not enough excellent condition");
        }
        // Hosted manual menus require the resolved price up front. The debit
        // functions clamp for triggered/forced effects; that is not permission
        // for a planner to choose an unaffordable card on a future turn.
        if manual_hp.is_some() && self.config.hosted_audition {
            if stats.full_power > self.full_power_point { return Some("not enough full power"); }
            if stats.aggressive > 0 && stats.aggressive > self.status_value("enthusiastic") {
                return Some("not enough aggressive");
            }
        }
        if manual_hp.is_some_and(|required| required > self.stamina) {
            return Some("not enough stamina");
        }
        None
    }

    pub fn can_play_card(&mut self, index: usize) -> R<bool> {
        // A CardSearchCountUp predicate may enumerate a random-order search.
        // Inspecting a candidate must not advance its parent's future draw stream.
        let rng = self.rng;
        let size = self.cards.len();
        let result = self.check_card_admission(index);
        self.rng = rng;
        self.cards.truncate(size);
        result
    }

    fn check_card_admission(&mut self, index: usize) -> R<bool> {
        let Some(&card) = self.pools.hand.get(index) else {
            return Ok(false);
        };
        if self.is_finished()
            || self.play_count >= self.playable_this_turn()
            || self.is_card_play_restricted(card)?
        {
            return Ok(false);
        }
        let custom = self.custom_operands(card)?;
        let (stats, required) = self.card_stats_with(card, &custom)?;
        if self.payment_error(&stats, Some(required)).is_some() {
            return Ok(false);
        }
        self.play_condition_with(card, &custom)
    }

    // A temporary support upgrade reverts on departure. Keep its played form separate
    // from the physical card for search gates, including after-play groups deferred to a UsePool.
    fn save_search_card(&mut self, card: C) -> C {
        if self.card(card).base_upgrade_count().is_none() {
            return card;
        }
        let copy = self.cards[card].clone();
        if let Some(c) = self.x.spare_search_cards.pop() {
            self.cards[c] = copy;
            c
        } else {
            let c = self.cards.len();
            self.cards.push(copy);
            c
        }
    }
    fn release_search_card(&mut self, card: C, search_card: C) {
        if search_card != card {
            thread_local! {
                static TLS_VACANT: Arc<Card> = Arc::new(Card::default());
            }
            self.cards[search_card] = TLS_VACANT.with(Arc::clone);
            self.x.spare_search_cards.push(search_card);
        }
    }

    pub fn play_card(&mut self, index: usize, opts: &Cell) -> R {
        self.play_card_inner(
            index,
            b(&opts["free"]),
            b(&opts["forced"]),
            b(&opts["recorded"]),
        )
    }

    pub(crate) fn arm_pooled_growth(&mut self) -> R {
        if self.x.growth_armed {
            return Ok(());
        }
        // Arming does not move cards; preserve native subscription order without copying the pools.
        for pool in POOLS {
            for i in 0..self.pools.get(pool).len() {
                let c = self.pools.get(pool)[i];
                self.arm_card_growth(&[c])?;
            }
        }
        self.x.growth_armed = true;
        Ok(())
    }

    pub(crate) fn play_card_inner(
        &mut self,
        index: usize,
        free: bool,
        forced: bool,
        recorded: bool,
    ) -> R {
        native_span!(Play);
        if self.is_finished() {
            return Err("exam already finished".into());
        }
        let card = *self
            .pools
            .hand
            .get(index)
            .ok_or_else(|| format!("no card at hand index {index}"))?;
        let interactive = !recorded && !forced;
        if interactive && self.is_card_play_restricted(card)? {
            return Err(format!("card {} is restricted", self.card(card).id()));
        }
        if self.audit {
            self.play_input();
        }
        self.arm_pooled_growth()?;
        if interactive && self.play_count >= self.playable_this_turn() {
            return Err("play limit reached this turn".into());
        }
        // A cost-fix search may consume RNG, but does not change the card's
        // customization. Re-resolve after payment, when enchants can run.
        let custom = self.custom_operands(card)?;
        let (mut stats, mut required) = self.card_stats_with(card, &custom)?;
        if free {
            (stats, required) = (CardCosts::default(), 0);
        }
        if !recorded {
            if let Some(reason) = self.payment_error(&stats, (!forced).then_some(required)) {
                return Err(format!("{}: {reason}", self.card(card).id()));
            }
        }
        let usable = self.play_condition_with(card, &custom)?;
        drop(custom);
        if interactive && !usable {
            return Err(format!("{}: use condition not met", self.card(card).id()));
        }

        let top_level = !self.x.in_play_card;
        let score_before = if top_level && self.x.in_turn_boundary {
            self.score_of()
        } else {
            0
        };
        self.x.in_play_card = true;
        self.x.auto_ended = false;
        let gate = LiveGate::capture(self);
        let search_card = self.save_search_card(card);
        let audit_before = if self.audit {
            self.snapshot(false)
        } else {
            Cell::Null
        };
        let log_at = self.audit_log.len();
        let ordinal = if self.audit {
            self.played
                .iter()
                .rev()
                .take_while(|p| p.turn == self.turn)
                .count()
        } else {
            0
        };
        let mut post_pop = Cell::Null;
        let mut effect_states = (self.audit && self.limit_border > 0).then(Vec::new);
        let saved_limit = self.x.defer_score_limit;
        self.x.defer_score_limit = true;
        let command = self.play_command(
            card,
            search_card,
            &stats,
            free,
            forced,
            usable,
            &gate,
            saved_limit,
            &mut post_pop,
            effect_states.as_mut(),
        );
        self.x.defer_score_limit = saved_limit;
        self.x.effect_stance = None;
        self.x.effect_gate_block = None;
        self.x.effect_gate_review = None;
        self.x.effect_gate_full_power_point = None;
        self.x.effect_gate_enthusiastic = None;
        self.x.effect_gate_concentration = None;
        self.x.pre_payment_stamina = None;
        if let Err(error) = command {
            if error != SCORE_LIMIT {
                if top_level {
                    self.x.in_play_card = false;
                }
                return Err(error);
            }
            if self.audit && post_pop.is_null() {
                post_pop = self.x.terminal_effect_state.take();
            }
        }
        self.x.terminal_effect_state = Cell::Null;
        if self.audit {
            if post_pop.is_null() {
                return Err("completed play has no post-pop or terminal effect frame".into());
            }
            let probe = data!({
                "turn": self.turn,
                "ordinal": ordinal,
                "playedGuid": self.card(card).guid_cell(),
                "stats": stats.audit(),
                "before": audit_before,
                "after": post_pop,
                "afterEffects": self.snapshot(false),
                "effects": Cell::array(self.audit_log[log_at..].to_vec()),
                "effectStates": Cell::array(effect_states.unwrap_or_default())
            });
            self.probes.push(probe);
        }
        if top_level {
            let result = self.drain_command_force_plays();
            self.x.in_play_card = false;
            if let Err(error) = result {
                if error != SCORE_LIMIT {
                    return Err(error);
                }
            }
        }
        if !self.is_finished()
            && self.auto_end_turn
            && !forced
            && self.play_count >= self.playable_this_turn()
        {
            self.end_turn_inner(true, false)?;
            self.x.auto_ended = true;
        }
        if top_level && self.x.in_turn_boundary {
            self.boundary_card_score += self.score_of() - score_before;
        }
        if !top_level && self.is_finished() {
            return Err(SCORE_LIMIT.into());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn play_command(
        &mut self,
        card: C,
        search_card: C,
        stats: &CardCosts,
        free: bool,
        forced: bool,
        usable: bool,
        gate: &LiveGate,
        saved_limit: bool,
        post_pop: &mut Cell,
        effect_states: Option<&mut Vec<Cell>>,
    ) -> R {
        if let Some(slot) = stats.fixed_by.filter(|_| !free) {
            let st = self
                .statuses
                .get_mut(slot)
                .ok_or("invalid cost fix status index")?;
            st.add_used(1);
        }
        let from_block = stats.blockable.min(self.block);
        let from_stamina = stats.stamina - from_block;
        if from_block > 0 {
            self.add_block(-from_block)?;
        }
        self.x.pre_payment_stamina = Some(self.stamina);
        let surcharge = (!free && gate.stance.ty == 1 && gate.stance.step >= 2) as i32;
        let paid = self.stamina.min((from_stamina - surcharge).max(0));
        self.stamina = (self.stamina - from_stamina).max(0);
        self.total_consume_stamina += from_stamina;
        let event = PhaseEvent {
            card: Some(card),
            ..PhaseEvent::default()
        };
        if paid > 0 {
            self.fire_phase(
                &[STAMINA_REDUCE, "ProduceExamPhaseType_ExamStaminaReduceCard"],
                event,
            )?;
        }
        for (cost, kind) in [
            (stats.review, "review"),
            (stats.concentration, "concentration"),
        ] {
            if cost > 0 {
                let before = self.status_value(kind);
                let spent = before.min(cost);
                self.set_status_value(kind, before - spent, None);
                if kind == "review" {
                    self.review_consumption_sum += spent;
                } else {
                    self.concentration_consumption_sum += spent;
                }
            }
        }
        let fpp = stats.full_power;
        if fpp > 0 {
            self.consume_full_power_point(fpp);
        }
        let aggressive = stats.aggressive;
        if aggressive > 0 {
            self.consume_aggressive(aggressive);
        }
        for (cost, kind) in [
            (stats.good, "parameterBuff"),
            (stats.excellent, "parameterBuffPerTurn"),
        ] {
            if cost > 0 {
                self.reduce_status_turns(kind, cost);
            }
        }
        // Payment callbacks may move any hand card, including this one. The paid
        // play still resolves; a callback-selected destination is kept by the
        // post-play placement below rather than removing or placing it twice.
        if let Some(index) = self.pools.hand.iter().position(|&c| c == card) {
            self.pools.hand.remove(index);
        }
        self.play_count += 1;
        let played_at = self.played.len();
        self.played.push(Played {
            turn: self.turn,
            card,
            upgrade_count: self.card(card).upgrade_count(),
            stamina_cost: stats.stamina,
            review_cost: stats.review,
            free,
            forced,
        });
        self.x.playing = Some(card);
        let mut consume_queue = Vec::new();
        if stats.pays_buff() && !self.enchantments.phase_slots("ExamBuffConsume").is_empty() {
            let paid_gate = LiveGate::capture(self);
            self.fire_phase(
                &["ProduceExamPhaseType_ExamBuffConsume"],
                PhaseEvent {
                    gate: Some(Gate::Live(&paid_gate)),
                    queue: true,
                    ..event
                },
            )?;
            consume_queue = std::mem::take(&mut self.x.phase_queue);
        }
        let master = self.pin_master();
        let card_ref = self.card(card);
        let form_idx = master.form_of(card_ref);
        let row = form_idx.map_or(&Cell::Null, |fi| master.form_row(fi));
        let resolved = form_idx.map_or(&Cell::Null, |fi| master.form_effects_at(fi));
        if row.is_null() || b(&resolved["error"]) {
            return Err(format!(
                "cannot resolve card {}: {}",
                self.played[played_at].key(self),
                resolved["error"]
            ));
        }
        if self.strict && !arr(&resolved["unresolved"]).is_empty() {
            return Err(format!(
                "unresolved play effect on {}: {}",
                self.played[played_at].key(self),
                resolved["unresolved"]
            ));
        }
        let custom = self.custom_operands(card)?;
        if b(&custom["ambiguous"]) {
            let warning = data!({"card":self.played[played_at].key(self),"customizeCount":self.card(card).customize_count(),"candidates":custom["candidates"]});
            self.x.customization_warnings.push(warning);
        }
        self.apply_intrinsic_custom_lesson_modifiers(card, &custom);
        if [
            "ExamCardPlay",
            "ExamPlayTurnCountInterval",
            "ExamPlayCountInterval",
        ]
        .iter()
        .any(|p| !self.enchantments.phase_slots(p).is_empty())
        {
            let play_event = PhaseEvent {
                gate: Some(Gate::Live(gate)),
                ..event
            };
            self.fire_phase(&["ProduceExamPhaseType_ExamCardPlay"], play_event)?;
            self.tick_phase("ProduceExamPhaseType_ExamPlayTurnCountInterval", play_event)?;
            self.tick_phase("ProduceExamPhaseType_ExamPlayCountInterval", play_event)?;
        }
        self.x.pre_payment_stamina = None;
        self.x.effect_stance = Some(self.stance);
        self.x.effect_gate_block = Some(self.block);
        self.x.effect_gate_review = Some(self.status_value("review"));
        self.x.effect_gate_full_power_point = Some(self.full_power_point);
        self.x.effect_gate_enthusiastic = Some(self.status_value("enthusiastic"));
        self.x.effect_gate_concentration = Some(self.status_value("concentration"));
        let pending_consume_payload = consume_queue
            .iter()
            .any(|&i| !self.enchantments[i].rule().effects.is_empty());
        let custom_mods = arr(&custom["modifiers"]);
        if usable {
            let form =
                (!self.card(card).added_grows().is_empty()).then(|| Arc::clone(&self.cards[card]));
            let added = form.as_ref().map_or(&[][..], |c| c.added_grows());
            let ambiguous = b(&custom["ambiguous"]);
            let mut grows = RootGrows::default();
            let repeats = self.take_effect_play_count_buff(card)?;
            let roots = master.card_effect_views_at(form_idx);
            if custom_mods.is_empty() && added.is_empty() {
                self.execute_card_roots(card, gate, roots, repeats, effect_states)?;
            } else {
                let roots = grown_roots(&master, roots, custom_mods, added, ambiguous, &mut grows);
                self.execute_card_roots(
                    card,
                    gate,
                    roots.iter().map(RootEffect::view),
                    repeats,
                    effect_states,
                )?;
            }
            self.x.defer_score_limit = saved_limit || pending_consume_payload;
            self.check_score_limit()?;
            self.flush_concentration();
            for (mods, intrinsic) in [
                (if ambiguous { &[][..] } else { custom_mods }, true),
                (added, false),
            ] {
                for m in mods {
                    if !grows.skip_payout(m, intrinsic) {
                        self.apply_grow_modifier(m, card)?;
                    }
                }
            }
            self.flush_aggressive_hooks()?;
        } else {
            self.x.condition_blocked += 1;
        }
        self.x.defer_score_limit = saved_limit || pending_consume_payload;
        self.x.deferred_aggressive = 0;
        self.arm_card_growth(&[card])?;
        self.fire_phase(
            &[CARD_AFTER],
            PhaseEvent {
                from_card: Some(true),
                ..event
            },
        )?;
        for (c, modifier) in std::mem::take(&mut self.x.pending_grows) {
            self.card_mut(c).push_added_grow(modifier);
        }
        if !self
            .enchantments
            .phase_slots("ExamPlayCountIntervalAfter")
            .is_empty()
        {
            self.tick_phase(
                "ProduceExamPhaseType_ExamPlayCountIntervalAfter",
                PhaseEvent {
                    search: Some(search_card),
                    gate: Some(Gate::Live(gate)),
                    queue: true,
                    ..event
                },
            )?;
        }
        let after_intervals = std::mem::take(&mut self.x.phase_queue);
        if !POOLS.iter().any(|p| self.pools.get(p).contains(&card)) {
            let swap = custom_mods.iter().find(|m| {
                grow_kind(m) == "PlayMovePositionTypeChange" && b(&m["movePositionType"])
            });
            let default = if b(&row["isEndTurnLost"]) {
                "ProduceCardMovePositionType_Lost"
            } else {
                "ProduceCardMovePositionType_Grave"
            };
            let dest = swap
                .map(|m| s(&m["movePositionType"]))
                .or_else(|| {
                    row["playMovePositionType"]
                        .as_str()
                        .filter(|v| !v.is_empty())
                })
                .unwrap_or(default);
            self.move_card(card, dest, None)?;
        }
        self.x.playing = None;
        if !forced && !free {
            if self.status_value("playableValueAdd") > 0 {
                self.spend_playable_value_add(1);
            } else {
                self.base_plays_spent += 1;
            }
        }
        self.x.last_played_card = Some(card);
        if self.audit {
            *post_pop = self.snapshot(true);
        }
        self.x.resolving_play_triggers = true;
        let after = (|| -> R {
            if self.x.pending_force_plays.is_empty() {
                for (prior, search) in std::mem::take(&mut self.x.deferred_play_after) {
                    self.fire_noncard_after(prior, search)?;
                }
                self.fire_noncard_after(card, search_card)?;
            } else {
                self.x.deferred_play_after.push((card, search_card));
            }
            self.resolve_enchant_queue(&consume_queue, true)
        })();
        self.x.resolving_play_triggers = false;
        after?;
        self.resolve_enchant_queue(&after_intervals, false)?;
        self.x.defer_score_limit = saved_limit;
        self.check_score_limit()
    }

    fn execute_card_roots<'a, I>(
        &mut self,
        card: C,
        gate: &LiveGate,
        roots: I,
        repeats: i32,
        mut effect_states: Option<&mut Vec<Cell>>,
    ) -> R
    where
        I: Iterator<Item = EffectView<'a>> + Clone,
    {
        let master = self.pin_master();
        for _ in 0..repeats {
            for root in roots.clone() {
                let encore = effect_kind(root.as_row()) == "ExamStatusEnchantEncore";
                if encore && self.card(card).encore_registered() {
                    continue;
                }
                if let Some(trigger_id) = root.as_row()["_produceExamTriggerId"]
                    .as_str()
                    .filter(|v| !v.is_empty())
                {
                    if let Some(tidx) = master.trigger_index(trigger_id) {
                        if !self.check_compiled_trigger(tidx, Gate::Live(gate))? {
                            continue;
                        }
                    }
                }
                self.apply_effect(root, Some(card), effect_states.as_deref_mut())?;
                if encore {
                    self.card_mut(card).set_encore_registered(true);
                }
            }
        }
        Ok(())
    }
    fn fire_noncard_after(&mut self, card: C, search: C) -> R {
        let result = self.fire_phase(
            &[CARD_AFTER],
            PhaseEvent {
                card: Some(card),
                search: Some(search),
                from_card: Some(false),
                ..PhaseEvent::default()
            },
        );
        self.release_search_card(card, search);
        result
    }
    fn resolve_enchant_queue(&mut self, queue: &[usize], spend: bool) -> R {
        for &i in queue {
            if spend {
                self.enchantments[i].spend_charge();
            }
            self.activate_enchant(i)?;
        }
        Ok(())
    }
    fn drain_command_force_plays(&mut self) -> R {
        while !self.is_finished() {
            let Some(request) = self.x.pending_force_plays.pop_front() else {
                break;
            };
            self.force_play_card(request.card, request.free)?;
        }
        Ok(())
    }
    pub fn force_play_search(
        &mut self,
        search: &str,
        free: bool,
        source: Option<C>,
        effect: &Cell,
    ) -> R {
        let master = self.pin_master();
        let search_view = master.search_view(search);
        let row = search_view.row;
        let position = s(&row["cardPositionType"]);
        let target = if position.contains("Target") || position.contains("Self") {
            match source {
                Some(c) if search_view.matches(&master, self.card(c))? => Some(c),
                _ => None,
            }
        } else {
            None
        };
        if let Some(c) = target {
            return self.enqueue_or_play(c, free);
        }
        // An observed Encore with an unresolved physical owner cannot replay
        // the currently triggering card in its place. Ordinary Target is unchanged.
        if b(&row["isSelf"]) && self.active_enchant().rule().encore { return Ok(()); }
        let all = s(&effect["pickRangeType"]).ends_with("PickRangeType_All");
        for c in self.pick_cards(search, if all { 0 } else { 1 }, effect)? {
            self.enqueue_or_play(c, free)?;
        }
        Ok(())
    }
    fn enqueue_or_play(&mut self, card: C, free: bool) -> R {
        let command_owned = self.x.in_play_card || self.x.in_turn_end;
        if command_owned
            || self.x.playing.is_some()
            || self.x.resolving_play_triggers
            || self.x.in_turn_start_sequence
        {
            self.x.pending_force_plays.push_back(ForcePlay {
                card,
                free,
                command_owned,
            });
            Ok(())
        } else {
            self.force_play_card(card, free)
        }
    }
    pub fn force_play_card(&mut self, card: C, free: bool) -> R {
        let index = if let Some(i) = self.pools.hand.iter().position(|&c| c == card) {
            i
        } else {
            let Some((p, i)) = POOLS[1..].iter().find_map(|&p| {
                self.pools
                    .get(p)
                    .iter()
                    .position(|&c| c == card)
                    .map(|i| (p, i))
            }) else {
                return Ok(());
            };
            self.pools.get_mut(p).remove(i);
            self.pools.hand.push(card);
            self.pools.hand.len() - 1
        };
        let prior = self.x.active_enchant.take();
        let res = self.play_card_inner(index, free, true, false);
        self.x.active_enchant = prior;
        res
    }

    pub fn end_turn(&mut self, opts: &Cell) -> R {
        let automatic = &opts["automatic"];
        self.end_turn_inner(b(automatic), automatic.as_bool() == Some(false))
    }

    pub(crate) fn end_turn_inner(&mut self, automatic: bool, explicit_manual: bool) -> R {
        native_span!(Boundary);
        if self.is_finished() {
            return Ok(());
        }
        if self.x.auto_ended {
            self.x.auto_ended = false;
            if !explicit_manual {
                return Ok(());
            }
        }
        self.x.in_turn_boundary = true;
        self.boundary_card_score = 0;
        let result = self.end_turn_body(automatic);
        self.x.in_turn_boundary = false;
        self.x.in_turn_end = false;
        match result {
            Err(e) if e == SCORE_LIMIT => Ok(()),
            other => other,
        }
    }
    fn full_power_entry_locked(&self) -> bool {
        self.statuses
            .iter()
            .any(|st| st.is_kind("stanceLock") && st.turns() > 0)
            || self.status_value("stanceLockFullPower") > 0
    }
    fn end_turn_body(&mut self, automatic: bool) -> R {
        if !automatic && !self.has("staminaRecoverRestriction") {
            self.stamina = self
                .max_stamina
                .min(self.stamina + self.config.turn_end_recovery);
        }
        self.x.in_turn_end = true;
        let end_timers = self.take_scheduled_effects("turnEnd");
        self.fire_phase_enchants(
            &[
                "ProduceExamPhaseType_ExamEndTurn",
                "ProduceExamPhaseType_ExamEndTurnInterval",
            ],
            &Cell::Null,
        )?;
        self.fire_scheduled_effects(&end_timers)?;
        self.apply_turn_gimmicks("turnEnd", self.turn, None)?;
        self.drain_command_force_plays()?;
        let review_score = self.review_payout_amount();
        if review_score > 0 {
            for _ in 0..(1 + self.status_value("reviewCountAdd")) {
                self.add_score(review_score)?;
            }
        }
        self.tick_statuses();
        if !automatic {
            self.fire_phase_enchants(&["ProduceExamPhaseType_ExamTurnSkip"], &Cell::Null)?;
        }
        if self.turn >= self.limit_turn {
            self.turn += 1;
            return Ok(());
        }
        if self.config.reset_block {
            self.block = 0;
        }
        if self.config.reset_aggressive {
            for st in &mut self.statuses {
                if st.is_kind("enthusiastic") {
                    st.set_value(0);
                }
            }
            self.x.deferred_aggressive = 0;
        }
        let full = self.stance.ty == 3;
        let threshold = self.config.settings.full_power_auto_entry;
        let reenters =
            full && !self.full_power_entry_locked() && self.full_power_point >= threshold;
        if full {
            self.x.suppress_boundary_full_power_exit_phase = true;
            let res = self.set_stance(0, 1);
            self.x.suppress_boundary_full_power_exit_phase = false;
            res?;
        }
        self.gimmick_zeal = 0;
        self.gimmick_enthusiastic = self.status_value("zeal");
        self.x.in_turn_end = false;
        self.turn += 1;
        self.x.turn_start_limit_turn = Some(self.limit_turn);
        if self.turn <= self.limit_turn
            && self
                .statuses
                .iter()
                .rev()
                .find(|st| st.is_kind("review") && st.value() > 0)
                .is_some_and(|st| st.granted_turn() < self.turn - 1)
        {
            self.set_status_value("review", self.status_value("review") - 1, None);
            self.consume_review(1);
        }
        self.play_count = 0;
        self.base_plays_spent = 0;
        let mut hand = std::mem::take(&mut self.pools.hand);
        for c in hand.drain(..) {
            self.move_card(c, "ProduceCardMovePositionType_Grave", None)?;
        }
        if self.pools.hand.is_empty() {
            self.pools.hand = hand;
        }
        self.rearm_per_turn_gimmicks();
        self.x.turn_used_support_cards.clear();
        self.x.in_turn_start = true;
        let transition = (|| -> R<bool> {
            let mut release = false;
            if !self.full_power_entry_locked()
                && (reenters || (!full && self.full_power_point >= threshold))
            {
                if !full {
                    self.consume_full_power_point(threshold);
                }
                self.x.turn_start_stance_transition = true;
                let res = self.set_stance(3, 1);
                self.x.turn_start_stance_transition = false;
                release = res?;
            }
            let gates = self.turn_start_gimmick_conditions();
            if full {
                self.fire_phase_enchants(
                    &["ProduceExamPhaseType_ExamStanceChangeFromFullPower"],
                    &Cell::Null,
                )?;
            }
            self.apply_turn_gimmicks("turnStart", self.turn, Some(&gates))?;
            Ok(release)
        })();
        self.x.in_turn_start = false;
        let release = transition?;
        let due = self.take_scheduled_effects("turnStart");
        self.x.in_turn_start_sequence = true;
        let early = self.fire_turn_start_enchants(&data!({"deferPostDraw":true}));
        self.x.in_turn_start_sequence = false;
        early?;
        self.drain_pending_force_plays()?;
        let queue = PhaseEvent {
            queue: true,
            ..PhaseEvent::default()
        };
        self.fire_phase(&["ProduceExamPhaseType_ExamTurnTimer"], queue)?;
        let timers = std::mem::take(&mut self.x.phase_queue);
        self.fire_phase(&["ProduceExamPhaseType_ExamTurnInterval"], queue)?;
        let intervals = std::mem::take(&mut self.x.phase_queue);
        // TurnDraw, return from Hold, StartPlay, timers and intervals form a single
        // queued batch. Neither score completion nor a new UsePool cuts into the middle.
        let deferred_limit = self.x.defer_score_limit;
        self.x.defer_score_limit = true;
        self.x.in_turn_start_sequence = true;
        let draw_batch = (|| -> R {
            if !self.config.no_draw {
                self.draw(
                    (self.draw_per_turn - self.status_value("drawDown")).max(0),
                    &data!({"isTurnStartDraw":true}),
                )?;
            }
            if release {
                let held = self.release_held_cards_after_turn_start()?;
                if !held.is_empty() {
                    self.check_support_card_upgrades(&held)?;
                }
            }
            let saved = self.x.move_targets.take();
            self.x.move_targets = self.x.hold_release_targets.clone();
            let result = self.drain_pending_hand_moves();
            self.x.move_targets = saved;
            result?;
            self.tick_phase("ProduceExamPhaseType_StartPlay", queue)?;
            let start = std::mem::take(&mut self.x.phase_queue);
            self.resolve_enchant_queue(&start, false)?;
            self.resolve_enchant_queue(&timers, true)?;
            self.fire_scheduled_effects(&due)?;
            self.resolve_enchant_queue(&intervals, true)
        })();
        self.x.in_turn_start_sequence = false;
        self.x.defer_score_limit = deferred_limit;
        draw_batch?;
        self.check_score_limit()?;
        self.drain_pending_force_plays()
    }
}

#[cfg(test)]
#[test]
fn hosted_manual_wallet_admission_matches_payment_not_a_clamped_debit() {
    let mut tables = data!({});
    for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceCard"] = data!([
        {"id":"power","upgradeCount":0,"costType":"ExamCostType_ExamFullPowerPoint","costValue":3},
        {"id":"motivation","upgradeCount":0,"costType":"ExamCostType_ExamCardPlayAggressive","costValue":3}
    ]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    for (id, reduction) in [("power", "CostFullPowerPointReduce"), ("motivation", "CostAggressiveReduce")] {
        for discounted in [false, true] {
            let mut card = data!({"id":id});
            if discounted { card["addedGrows"] = data!([{"growType":reduction,"value":1}]); }
            let mut e = Engine::new(Arc::clone(&master), data!({"hostedAudition":true,"skipInitialTurnStart":true,
                "startTurn":1,"limitTurn":3,"stamina":20,"maxStamina":20,"initialHand":[card]})).unwrap();
            e.full_power_point = 2;
            e.set_status_value("enthusiastic", 2, None);
            assert_eq!(e.can_play_card(0).unwrap(), discounted);
            if !discounted {
                let mut forced = e.clone();
                forced.play_card(0, &data!({"forced":true})).unwrap();
                assert!(e.play_card(0, &Cell::Null).is_err());
                assert_eq!(e.pools.hand.len(), 1);
                e.full_power_point = 3;
                e.set_status_value("enthusiastic", 3, None);
            }
            assert!(e.can_play_card(0).unwrap());
            e.play_card(0, &Cell::Null).unwrap();
            assert_eq!(if id == "power" { e.full_power_point } else { e.status_value("enthusiastic") }, 0);
        }
    }
}

#[cfg(test)]
#[test]
fn hosted_manual_coupon_checks_the_listed_wallet_then_waives_the_debit() {
    let mut tables = data!({});
    for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceCard"] = data!([{"id":"shieldable","stamina":5},{"id":"direct","forceStamina":5}]);
    tables["ProduceCardSearch"] = data!([{"id":"all"}]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    for (id, block, minimum) in [("shieldable", 3, 2), ("direct", 20, 5)] {
        for hosted in [false, true] {
            let mut b = Engine::new(Arc::clone(&master), data!({"hostedAudition":hosted,"skipInitialTurnStart":true,
                "startTurn":1,"limitTurn":3,"stamina":10,"maxStamina":10,"initialHand":[{"id":id},{"id":id}]})).unwrap();
            b.auto_end_turn = false;
            b.block = block;
            b.stamina = minimum - 1;
            b.statuses.push(Status::from_cell(&data!({"kind":"cardCostFix","searchId":"all","turns":999,"uses":1,"value":0})));
            assert_eq!(b.card_stats(b.pools.hand[0]).unwrap().stamina, 0);
            assert_eq!(b.can_play_card(0).unwrap(), !hosted);
            if hosted {
                assert!(b.play_card(0, &Cell::Null).is_err());
                assert_eq!(b.pools.hand.len(), 2);
                b.stamina = minimum;
            }
            assert!(b.can_play_card(0).unwrap());
            let hp = b.stamina;
            b.play_card(0, &Cell::Null).unwrap();
            assert_eq!((b.stamina, b.block), (hp, block));
            assert_eq!(b.card_stats(b.pools.hand[0]).unwrap().stamina, 5);
        }
    }
}

#[cfg(test)]
#[test]
fn hosted_manual_stance_surcharge_is_not_an_extra_admission_threshold() {
    let mut tables = data!({});
    for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceCard"] = data!([{"id":"move","stamina":2}]);
    let m = Master::from_pack(data!({"version":2,"rules":{"examConcentrationStaminaMultiplePermil2":2000},"tables":tables})).unwrap();
    let mut b = Engine::new(Arc::new(m), data!({"hostedAudition":true,"skipInitialTurnStart":true,
        "startTurn":1,"limitTurn":3,"stamina":3,"maxStamina":10,"initialHand":[{"id":"move"}]})).unwrap();
    b.auto_end_turn = false;
    b.stance.ty = 1;
    b.stance.step = 2;
    assert_eq!(b.card_stats(b.pools.hand[0]).unwrap().stamina, 5);
    assert!(!b.can_play_card(0).unwrap());
    b.stamina = 4;
    assert!(b.can_play_card(0).unwrap());
    b.play_card(0, &Cell::Null).unwrap();
    assert_eq!(b.stamina, 0);
}

#[cfg(test)]
#[test]
fn unresolved_middle_effect_preserves_neighbor_trigger_and_strict_error() {
    let mut tables = data!({});
    for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceCard"] = data!([{"id":"combo","upgradeCount":0,"playEffects":[
        {"produceExamEffectId":"three"},{"produceExamEffectId":"missing"},{"produceExamEffectId":"three","produceExamTriggerId":"empty-shield"}]},
        {"id":"plain","upgradeCount":0,"playEffects":[{"produceExamEffectId":"three"},{"produceExamEffectId":"three"}]}]);
    tables["ProduceExamEffect"] = data!([{"id":"three","effectType":"ExamAggressive","effectValue1":3,"effectCount":1}]);
    tables["ProduceExamTrigger"] = data!([{"id":"empty-shield","fieldStatusTypes":["NoBlock"],"fieldStatusValues":[1]}]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    let run = |id: &str, block: i32, strict| {
        let mut b = Engine::new(master.clone(), data!({"startTurn":1,"limitTurn":3,"skipInitialTurnStart":true,
            "stamina":20,"maxStamina":20,"initialHand":[{"id":id,"upgradeCount":3}]})).unwrap();
        b.auto_end_turn = false; b.block = block; b.strict = strict;
        b.play_card(0, &Cell::Null).map(|()| b.score_of())
    };
    assert_eq!(run("combo", 0, false), Ok(6));
    assert_eq!(run("combo", 5, false), Ok(3));
    assert!(run("combo", 0, true).unwrap_err().contains("missing"));
    assert_eq!(run("plain", 5, true), Ok(6));
}

#[cfg(test)]
fn payment_move_case(target: Option<&str>, last: bool) {
    use crate::enchant_state::{EffectBinding, Enchant, EnchantEffect, EnchantRule};

    let mut tables = data!({});
    for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceCard"] = data!([
        {"id":"prior"}, {"id":"after"},
        {"id":"paid","stamina":2,"playEffects":[{"produceExamEffectId":"score"}]}
    ]);
    tables["ProduceExamEffect"] = data!([{"id":"score","effectType":"ExamAggressive","effectValue1":3,"effectCount":1}]);
    tables["ProduceCardSearch"] = data!([{"id":"move","cardPositionType":"Hand","produceCardIds":[target.unwrap_or("prior")]}]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    let hand = if last { data!([{"id":"prior"},{"id":"paid"}]) }
        else { data!([{"id":"prior"},{"id":"paid"},{"id":"after"}]) };
    let mut board = Engine::new(master, data!({"startTurn":1,"limitTurn":3,"skipInitialTurnStart":true,
        "stamina":20,"maxStamina":20,"initialHand":hand})).unwrap();
    board.auto_end_turn = false;
    let before = board.pools.hand.clone();
    let played = before[1];
    if target.is_some() {
        board.enchantments.push(Enchant::new(EnchantRule {
            phase: "ProduceExamPhaseType_ExamStaminaReduceCard".into(),
            effects: vec![EnchantEffect::Bound(EffectBinding::inline(data!({
                "effectType":"ExamCardMove","produceCardSearchId":"move",
                "pickRangeType":"All","movePositionType":"ProduceCardMovePositionType_Lost"
            })))].into_boxed_slice(),
            ..EnchantRule::default()
        }, 1, Some(1)));
    }
    board.play_card(1, &Cell::Null).unwrap();
    assert_eq!((board.stamina, board.total_consume_stamina), (18, 2));
    assert_eq!((board.play_count, board.played.len(), board.score_of()), (1, 1, 3));
    assert_eq!(board.played[0].card, played);
    let moved = target.map(|id| *before.iter().find(|&&c| board.card(c).id() == id).unwrap());
    let remaining: Vec<_> = before.iter().copied().filter(|&c| c != played && Some(c) != moved).collect();
    assert_eq!(board.pools.hand, remaining);
    assert_eq!(board.pools.lost, moved.into_iter().collect::<Vec<_>>());
    assert_eq!(board.pools.grave, if moved == Some(played) { vec![] } else { vec![played] });
    for c in before {
        assert_eq!(POOLS.iter().flat_map(|p| board.pools.get(p)).filter(|&&entry| entry == c).count(), 1);
    }
}

#[cfg(test)]
#[test]
fn payment_callback_moving_preceding_card_keeps_played_identity() {
    payment_move_case(Some("prior"), false);
}

#[cfg(test)]
#[test]
fn payment_callback_moving_preceding_card_allows_original_last_card() {
    payment_move_case(Some("prior"), true);
}

#[cfg(test)]
#[test]
fn payment_callback_moving_played_card_preserves_destination() {
    payment_move_case(Some("paid"), false);
}

#[cfg(test)]
#[test]
fn paid_play_without_movement_keeps_normal_placement() {
    payment_move_case(None, false);
}
