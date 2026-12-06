use crate::*;
use std::sync::Arc;

use crate::enchant_state::{
    phase_name, EffectBinding, EnchantEffect, EnchantRule, Scheduled, ScheduledPhase,
    TriggerClause, EMPTY_ENCHANT,
};
fn phase(e: &Enchant) -> &str {
    phase_name(&e.rule().phase)
}
fn opt_card(v: &Cell) -> Option<C> {
    v.as_u64().map(|i| i as C)
}
fn int_or(v: &Cell, default: i32) -> i32 {
    if v.is_null() {
        default
    } else {
        n(v)
    }
}
fn first<'a>(a: &'a Cell, b: &'a Cell) -> &'a Cell {
    if a.is_null() {
        b
    } else {
        a
    }
}
fn text_or<'a>(a: &'a Cell, b: &'a Cell) -> &'a str {
    a.as_str().filter(|s| !s.is_empty()).unwrap_or_else(|| s(b))
}
fn turn_allowed(e: &Enchant, turn: i32) -> bool {
    e.rule()
        .fire_turns
        .as_deref()
        .is_none_or(|turns| turns.contains(&turn))
}
fn budget(e: &Enchant, turn: i32) -> bool {
    e.charges.is_none_or(|left| left > 0) && !at_turn_limit(e, turn)
}
fn at_turn_limit(e: &Enchant, turn: i32) -> bool {
    let limit = e.rule().per_turn_limit;
    limit > 0 && e.fired_turn == turn && e.fired_this_turn >= limit
}
fn cycle(e: &mut Enchant, add: i32) -> i32 {
    e.count += add;
    e.count
}
fn first_str<'a>(v: &'a Cell, key: &str) -> &'a str {
    s(&v[key][0])
}
fn positive_id_num(v: &str) -> Option<i32> {
    if v.starts_with('0') || !v.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    v.parse().ok()
}
// Two captured triggers postdate some packs. Derive only these fully known
// signatures; an unknown id takes the same empty-trigger path as a missing row.
#[derive(Default)]
struct TriggerInputs<'a> {
    phase: &'a str,
    value: i32,
    field_type: &'a str,
    field_value: i32,
    search_id: &'a str,
}
impl<'a> TriggerInputs<'a> {
    fn from_row(row: &'a Cell) -> Self {
        Self {
            phase: first_str(row, "phaseTypes"),
            value: n(&row["phaseValues"][0]),
            field_type: first_str(row, "fieldStatusTypes"),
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

// Project once for subscriptions; one-shot card/use gates borrow the same view.
fn clauses(row: &Cell) -> impl Iterator<Item = TriggerClause<&str>> {
    arr(&row["fieldStatusTypes"])
        .iter()
        .enumerate()
        .map(move |(i, ty)| {
            let kind = tail(s(ty));
            let v = &row["fieldStatusValues"][i];
            let presence = matches!(
                kind,
                "NoStance"
                    | "NoBlock"
                    | "ConcentrationUp"
                    | "PreservationUp"
                    | "FullPowerUp"
                    | "OverPreservationUp"
                    | "ParameterBuff"
                    | "StaminaConsumptionDown"
            );
            let need = if v.is_null() || presence && n(v) == 0 {
                1
            } else {
                n(v)
            };
            TriggerClause {
                kind,
                need,
                negated: s(&row["fieldStatusCheckTypes"][i]).ends_with("_Not"),
                search_id: s(&row["fieldStatusProduceCardSearchIds"][i]),
            }
        })
}

// Capture once, before payment or an interval search changes the board.
pub(crate) struct LiveGate {
    pub(crate) stance: Stance,
    block: i32,
    stamina: i32,
    review: i32,
    concentration: i32,
    enthusiastic: i32,
    full_power_point: i32,
    parameter_buff: i32,
    parameter_buff_per_turn: i32,
}
impl LiveGate {
    pub(crate) fn capture(e: &Engine) -> Self {
        Self {
            stance: e.stance,
            block: e.block,
            stamina: e.stamina,
            review: e.val_k(StatusKind::review),
            concentration: e.val_k(StatusKind::concentration),
            enthusiastic: e.val_k(StatusKind::enthusiastic),
            full_power_point: e.full_power_point,
            parameter_buff: e.turns_k(StatusKind::parameterBuff),
            parameter_buff_per_turn: e.turns_k(StatusKind::parameterBuffPerTurn),
        }
    }
}
#[derive(Clone, Copy)]
pub(crate) enum Gate<'a> {
    Captured(&'a Cell),
    Live(&'a LiveGate),
}
impl Gate<'_> {
    fn scalar(self, key: &str) -> Option<i32> {
        match self {
            Gate::Captured(g) => g.get(key).filter(|v| !v.is_null()).map(n),
            Gate::Live(g) => Some(match key {
                "block" => g.block,
                "stamina" => g.stamina,
                "review" => g.review,
                "concentration" => g.concentration,
                "enthusiastic" => g.enthusiastic,
                "fullPowerPoint" => g.full_power_point,
                "parameterBuff" => g.parameter_buff,
                "parameterBuffPerTurn" => g.parameter_buff_per_turn,
                _ => return None,
            }),
        }
    }
    fn stance(self, e: &Engine) -> Stance {
        match self {
            Gate::Live(g) => g.stance,
            Gate::Captured(g) => {
                let st = &g["stance"];
                if st.is_null() {
                    return e.x.effect_stance.unwrap_or(e.stance);
                }
                Stance {
                    ty: int_or(&st["type"], e.stance.ty),
                    step: int_or(&st["step"], e.stance.step),
                }
            }
        }
    }
}

// JSON is accepted at public boundaries; internal event dispatch never builds a map.
#[derive(Clone, Copy, Default)]
pub(crate) struct PhaseEvent<'a> {
    pub card: Option<C>,
    pub search: Option<C>,
    pub from_card: Option<bool>,
    pub gate: Option<Gate<'a>>,
    pub queue: bool,
    pub ignore_turns: Option<bool>,
    pub ignore_after: bool,
}
impl<'a> From<&'a Cell> for PhaseEvent<'a> {
    fn from(v: &'a Cell) -> Self {
        Self {
            card: opt_card(&v["card"]),
            search: opt_card(&v["searchCard"]),
            from_card: v["cardSourced"].as_bool(),
            gate: v
                .get("gateFields")
                .filter(|g| !g.is_null())
                .map(Gate::Captured),
            queue: b(&v["queue"]),
            ignore_turns: v["ignoreFireTurns"].as_bool(),
            ignore_after: b(&v["ignoreFireTurns"]),
        }
    }
}

/// Wire callers project irregular capture shapes only once. In-engine grants
/// construct these options directly and never build a temporary record.
#[derive(Default)]
pub(crate) struct EnchantOptions<'a> {
    pub live_trigger: Option<&'a str>,
    pub card: Option<C>,
    pub card_provided: bool,
    pub from_item: bool,
    pub from_drink: bool,
    pub encore: bool,
    pub charges: Option<i32>,
    pub effect_turn: i32,
    pub per_turn_limit: i32,
    pub fire_turns: Option<&'a [Cell]>,
    pub fire_order: Option<&'a Cell>,
    pub effect_ids: &'a [Cell],
    pub captured_effects: &'a [Cell],
}
impl<'a> From<&'a Cell> for EnchantOptions<'a> {
    fn from(v: &'a Cell) -> Self {
        Self {
            live_trigger: b(&v["triggerId"]).then(|| s(&v["triggerId"])),
            card: opt_card(&v["card"]),
            card_provided: !v["card"].is_null(),
            from_item: b(&v["fromItem"]),
            from_drink: b(&v["fromDrink"]),
            encore: b(&v["encore"]),
            charges: (!v["charges"].is_null()).then(|| n(&v["charges"])),
            effect_turn: n(&v["effectTurn"]),
            per_turn_limit: n(&v["perTurnLimit"]),
            fire_turns: (!v["fireTurns"].is_null()).then(|| arr(&v["fireTurns"])),
            fire_order: v.get("fireOrder"),
            effect_ids: arr(&v["effectIds"]),
            captured_effects: arr(&v["effects"]),
        }
    }
}

impl Engine {
    pub fn active_enchant(&self) -> &Enchant {
        self.x
            .active_enchant
            .and_then(|i| self.enchantments.get(i))
            .unwrap_or(&EMPTY_ENCHANT)
    }

    fn last_play_category(&self, category: &str) -> bool {
        let Some(c) = self.x.last_played_card else {
            return false;
        };
        let c = self.card(c);
        s(&self.master.card(c.id(), c.upgrade_count())["category"]).contains(category)
    }

    pub fn field_status_value(&self, kind: &str, gates: Option<&Cell>) -> Option<f64> {
        self.field_status_with_gate(kind, Gate::Captured(gates.unwrap_or(&Cell::Null)))
    }
    fn field_status_with_gate(&self, kind: &str, gate: Gate<'_>) -> Option<f64> {
        let cached = |key, fallback| gate.scalar(key).or(fallback);
        let have = match kind {
            "BlockUp" => cached("block", self.x.effect_gate_block).unwrap_or(self.block),
            "NoBlock" => {
                (cached("block", self.x.effect_gate_block).unwrap_or(self.block) == 0) as i32
            }
            "CardPlayAggressiveUp" => cached("enthusiastic", self.x.effect_gate_enthusiastic)
                .unwrap_or_else(|| self.val_k(StatusKind::enthusiastic)),
            "LessonBuff" | "LessonBuffUp" => {
                cached("concentration", self.x.effect_gate_concentration)
                    .unwrap_or_else(|| self.val_k(StatusKind::concentration))
            }
            "ParameterBuffUp" | "ParameterBuff" => gate
                .scalar("parameterBuff")
                .unwrap_or_else(|| self.turns_k(StatusKind::parameterBuff)),
            "StaminaConsumptionDown" => (self.turns_k(StatusKind::staminaConsumptionDown) > 0) as i32,
            "Review" => self.val_k(StatusKind::review),
            "Stamina" => self.stamina,
            "NoStance" => (gate.stance(self).ty == 0) as i32,
            "ConcentrationUp" | "PreservationUp" | "FullPowerUp" | "OverPreservationUp" => {
                let Stance { ty, step } = gate.stance(self);
                let matches = match kind {
                    "ConcentrationUp" => ty == 1,
                    "PreservationUp" => ty == 2 || ty == 4,
                    "FullPowerUp" => ty == 3,
                    _ => ty == 4,
                };
                if !matches {
                    0
                } else if step == 0 {
                    1
                } else {
                    step
                }
            }
            "ReviewUp" => cached("review", self.x.effect_gate_review)
                .unwrap_or_else(|| self.val_k(StatusKind::review)),
            "FullPowerPointUp" => cached("fullPowerPoint", self.x.effect_gate_full_power_point)
                .unwrap_or(self.full_power_point),
            "FullPowerPointGetSumUp" => self.full_power_point_sum,
            "ParameterBuffMultiplePerTurnUp" => gate
                .scalar("parameterBuffPerTurn")
                .unwrap_or_else(|| self.turns_k(StatusKind::parameterBuffPerTurn)),
            "TurnProgressUp" => self.turn,
            "RemainingTurn" => {
                let limit = if self.x.in_turn_start || self.x.in_turn_start_sequence {
                    self.x.turn_start_limit_turn.unwrap_or(self.limit_turn)
                } else {
                    self.limit_turn
                };
                limit - self.turn + 1
            }
            "StanceChangeCountUp" => self.stance_change_count.get("total"),
            "ConcentrationChangeCountUp" => self.stance_change_count.get("concentration"),
            "PreservationChangeCountUp" => self.stance_change_count.get("preservation"),
            "FullPowerChangeCountUp" => self.stance_change_count.get("fullPower"),
            "DebuffCountUp" => self
                .statuses
                .iter()
                .filter(|r| self.is_debuff_status(r.kind()))
                .count() as i32,
            "StaminaLessMultiple" | "StaminaUpMultiple" => {
                let st = cached("stamina", self.x.pre_payment_stamina).unwrap_or(self.stamina);
                return Some(if self.max_stamina > 0 {
                    f64::from(st) * 1000.0 / f64::from(self.max_stamina)
                } else {
                    0.0
                });
            }
            "ConditionThresholdMultiple" => self.score_of(),
            _ => return None,
        };
        Some(f64::from(have))
    }

    // Unknown is intentionally distinct from false: the use-gate path treats an
    // unknown operand as open; an enchant gate can still use its own evaluator.
    fn check_clauses<'a>(
        &mut self,
        rules: impl Iterator<Item = TriggerClause<&'a str>>,
        gate: Gate<'_>,
    ) -> R<Option<bool>> {
        native_span!(Trigger);
        let mut met = true;
        for TriggerClause {
            kind,
            need,
            negated,
            search_id,
        } in rules
        {
            let need = f64::from(need);
            let have = if kind == "CardSearchCountUp" {
                let master = self.pin_master();
                let search = master.search_view(search_id);
                if search.row.is_null() {
                    0.0
                } else {
                    self.candidates_in(search)?.len() as f64
                }
            } else if let Some(have) = self.field_status_with_gate(kind, gate) {
                have
            } else {
                return Ok(None);
            };
            met &= if negated {
                if need > 0.0 {
                    have < need
                } else {
                    have <= 0.0
                }
            } else if kind == "RemainingTurn"
                || kind.ends_with("LessMultiple")
                || kind.ends_with("Less")
            {
                have <= need
            } else {
                have >= need
            };
        }
        Ok(Some(met))
    }
    pub(crate) fn check_compiled_trigger(&mut self, trigger_idx: usize, gate: Gate<'_>) -> R<bool> {
        use crate::master::ClauseKind;
        native_span!(Trigger);
        let len = self.master.trigger_clauses(trigger_idx).len();
        let mut met = true;
        for i in 0..len {
            let cl = self.master.trigger_clauses(trigger_idx)[i];
            let need = f64::from(cl.need);
            let have = match cl.kind {
                ClauseKind::CardSearchCountUp => {
                    if let Some(sidx) = cl.search_idx {
                        let master = self.pin_master();
                        let search = master.search_view_at(sidx);
                        self.candidates_in(search)?.len() as f64
                    } else {
                        0.0
                    }
                }
                ClauseKind::Unknown => return Ok(true),
                _ => {
                    let kind_str = match cl.kind {
                        ClauseKind::BlockUp => "BlockUp",
                        ClauseKind::NoBlock => "NoBlock",
                        ClauseKind::CardPlayAggressiveUp => "CardPlayAggressiveUp",
                        ClauseKind::LessonBuff => "LessonBuff",
                        ClauseKind::ParameterBuff => "ParameterBuff",
                        ClauseKind::StaminaConsumptionDown => "StaminaConsumptionDown",
                        ClauseKind::Review => "Review",
                        ClauseKind::Stamina => "Stamina",
                        ClauseKind::NoStance => "NoStance",
                        ClauseKind::ConcentrationUp => "ConcentrationUp",
                        ClauseKind::PreservationUp => "PreservationUp",
                        ClauseKind::FullPowerUp => "FullPowerUp",
                        ClauseKind::OverPreservationUp => "OverPreservationUp",
                        ClauseKind::ReviewUp => "ReviewUp",
                        ClauseKind::FullPowerPointUp => "FullPowerPointUp",
                        ClauseKind::FullPowerPointGetSumUp => "FullPowerPointGetSumUp",
                        ClauseKind::ParameterBuffMultiplePerTurnUp => "ParameterBuffMultiplePerTurnUp",
                        ClauseKind::TurnProgressUp => "TurnProgressUp",
                        ClauseKind::RemainingTurn => "RemainingTurn",
                        ClauseKind::StanceChangeCountUp => "StanceChangeCountUp",
                        ClauseKind::ConcentrationChangeCountUp => "ConcentrationChangeCountUp",
                        ClauseKind::PreservationChangeCountUp => "PreservationChangeCountUp",
                        ClauseKind::FullPowerChangeCountUp => "FullPowerChangeCountUp",
                        ClauseKind::DebuffCountUp => "DebuffCountUp",
                        ClauseKind::StaminaLessMultiple => "StaminaLessMultiple",
                        ClauseKind::StaminaUpMultiple => "StaminaUpMultiple",
                        ClauseKind::ConditionThresholdMultiple => "ConditionThresholdMultiple",
                        ClauseKind::PlayCardLesson => "PlayCardLesson",
                        ClauseKind::PlayCardSkill => "PlayCardSkill",
                        ClauseKind::CardSearchCountUp | ClauseKind::Unknown => unreachable!(),
                    };
                    match self.field_status_with_gate(kind_str, gate) {
                        Some(v) => v,
                        None => return Ok(true),
                    }
                }
            };
            met &= if cl.negated {
                if need > 0.0 {
                    have < need
                } else {
                    have <= 0.0
                }
            } else if cl.less {
                have <= need
            } else {
                have >= need
            };
        }
        Ok(met)
    }
    pub fn trigger_condition_met(&mut self, row: &Cell, gates: Option<&Cell>) -> R<bool> {
        self.trigger_at(row, Gate::Captured(gates.unwrap_or(&Cell::Null)))
    }
    pub(crate) fn trigger_at(&mut self, row: &Cell, gate: Gate<'_>) -> R<bool> {
        Ok(self.check_clauses(clauses(row), gate)?.unwrap_or(true))
    }
    pub fn play_condition(&mut self, card: C) -> R<bool> {
        let mods = self.custom_operands(card)?;
        self.play_condition_with(card, &mods)
    }
    pub(crate) fn play_condition_with(&mut self, card: C, mods: &Cell) -> R<bool> {
        let mod_list = arr(&mods["modifiers"]);
        let swapped = if mod_list.is_empty() {
            None
        } else {
            mod_list
                .iter()
                .find(|m| s(&m["growType"]).ends_with("PlayTriggerChange"))
                .map(|m| s(&m["triggerId"]))
                .filter(|id| !id.is_empty())
        };
        let trigger_idx = if let Some(id) = swapped {
            self.master.trigger_index(id)
        } else {
            let c = self.card(card);
            self.master.play_trigger_of(c)
        };
        let Some(idx) = trigger_idx else {
            return Ok(true);
        };
        self.check_compiled_trigger(idx, Gate::Captured(&Cell::Null))
    }

    pub fn register_enchant(&mut self, id: &str, opts: &Cell) -> R<Option<usize>> {
        self.register_subscription(id, opts.into())
    }
    pub(crate) fn register_subscription(
        &mut self,
        id: &str,
        opts: EnchantOptions<'_>,
    ) -> R<Option<usize>> {
        if id.is_empty() {
            return Ok(None);
        }
        let master = &self.master;
        let from_live = opts.live_trigger.is_some();
        let row = if from_live {
            &Cell::Null
        } else {
            master.enchant(id)
        };
        if row.is_null() && !from_live {
            return Ok(None);
        }
        let tid = opts
            .live_trigger
            .unwrap_or_else(|| s(&row["produceExamTriggerId"]));
        let tr = master.trigger(tid);
        let inputs = if tr.is_null() && from_live {
            TriggerInputs::captured(tid)
        } else {
            TriggerInputs::from_row(tr)
        };
        let from_item = opts.from_item;
        let reg = if from_item
            && arr(&tr["phaseTypes"])
                .iter()
                .any(|p| matches!(phase_name(s(p)), "ExamTurnInterval" | "ExamEndTurnInterval"))
        {
            0
        } else {
            self.turn
        };
        let watch = [
            ("exam_card_play_aggressive", "card_play_aggressive"),
            ("exam_parameter_buff", "parameter_buff"),
            ("exam_lesson_buff", "lesson_buff"),
            ("exam_review", "review"),
            ("exam_block", "block"),
            ("exam_full_power_point", "full_power_point"),
        ]
        .iter()
        .find(|(needle, _)| tid.contains(needle))
        .map_or("", |(_, watch)| *watch);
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
        let sr = master.search(sid);
        let duration = opts.effect_turn;
        let expires = (duration > 0).then(|| {
            self.turn + duration
                - (!self.x.in_turn_end
                    && (self.x.in_turn_boundary
                        || self.x.in_turn_start
                        || self.x.turn_start_stance_transition)) as i32
        });
        let charges = opts.charges.or_else(|| {
            let c = n(&row["triggerCount"]);
            (c > 0).then_some(c)
        });
        let bind = |id: &str| {
            if let Some(index) = master.effect_index(id) {
                EnchantEffect::Bound(EffectBinding::Master(index))
            } else if let Some(row) =
                Self::resolve_enchant_effect(master, id, opts.captured_effects)
            {
                EnchantEffect::Bound(EffectBinding::inline(row))
            } else {
                EnchantEffect::Unknown(id.into())
            }
        };
        let supplied = opts.effect_ids;
        let effects = if supplied.is_empty() {
            refs(&row["produceExamEffectIds"], "produceExamEffectId")
                .into_iter()
                .map(bind)
                .collect()
        } else {
            supplied.iter().map(|id| bind(s(id))).collect()
        };
        let fire_turns = opts.fire_turns.map(|turns| {
            turns
                .iter()
                .filter_map(|v| v.as_i64().and_then(|n| i32::try_from(n).ok()))
                .collect()
        });
        let mut fire_order = Vec::new();
        if let Some(table) = opts.fire_order.and_then(Cell::as_object) {
            for (key, rank) in table.iter() {
                let key: &str = key.as_ref();
                let Ok(turn) = key.parse::<i32>() else {
                    continue;
                };
                if !rank.is_null()
                    && !matches!(
                        key.as_bytes(),
                        [b'+', ..] | [b'0', _, ..] | [b'-', b'0', ..]
                    )
                {
                    fire_order.push((turn, n(rank)));
                }
            }
            fire_order.sort_unstable_by_key(|&(t, _)| t);
        }
        let field_sid = first_str(tr, "fieldStatusProduceCardSearchIds");
        let e = EnchantRule {
            id: id.into(),
            trigger_id: tid.into(),
            phase: inputs.phase.into(),
            attribute: attr,
            value: inputs.value,
            from_item,
            from_drink: opts.from_drink,
            effects,
            grow_effect_ids: refs(&row["produceCardGrowEffectIds"], "id")
                .into_iter()
                .map(Into::into)
                .collect(),
            card: opts.card,
            card_provided: opts.card_provided,
            encore: opts.encore,
            per_turn_limit: opts.per_turn_limit,
            watch,
            lesson: s(&tr["lessonType"]).into(),
            field_status_type: tail(inputs.field_type).into(),
            field_status_value: inputs.field_value,
            field_status_search_id: field_sid.into(),
            field_status_search_idx: self.master.search_index(field_sid),
            play_search_id: sid.into(),
            play_search_idx: self.master.search_index(sid),
            play_search_is_self: sid.is_empty() || sr.is_null() || b(&sr["isSelf"]),
            expires_turn: expires,
            fire_turns,
            fire_order: fire_order.into_boxed_slice(),
            clauses: (!tr.is_null()).then(|| clauses(tr).map(TriggerClause::into_owned).collect()),
            has_negation: arr(&tr["fieldStatusCheckTypes"])
                .iter()
                .any(|t| s(t).ends_with("_Not")),
        };
        let index = self.enchantments.len();
        self.enchantments.push(Enchant::new(e, reg, charges));
        Ok(Some(index))
    }

    fn enchant_condition_holds(
        &mut self,
        i: usize,
        event: PhaseEvent<'_>,
        ignore_turns: bool,
    ) -> R<bool> {
        let e = &self.enchantments[i];
        if e.rule().expires_turn.is_some_and(|end| self.turn > end)
            || (!ignore_turns && !turn_allowed(e, self.turn))
            || at_turn_limit(e, self.turn)
        {
            return Ok(false);
        }
        if let Some(sidx) = e.rule().play_search_idx {
            let Some(card) = event.search.or(event.card).or(self.x.playing) else {
                return Ok(false);
            };
            if !self.matches_search_idx(card, sidx)? {
                return Ok(false);
            }
        } else if !e.rule().play_search_id.is_empty() {
            let card = event.search.or(event.card).or(self.x.playing);
            let Some(card) = card else {
                return Ok(false);
            };
            let desc = Arc::clone(e.shared_rule().unwrap());
            if !self.matches_search(card, &desc.play_search_id)? {
                return Ok(false);
            }
        }
        let e = &self.enchantments[i];
        let lesson = tail(e.rule().lesson.as_ref());
        let want = lesson.strip_prefix("Lesson").unwrap_or(lesson);
        if !want.is_empty() && !want.eq_ignore_ascii_case("unknown") {
            // Native scoring can cycle past the schedule; a lesson trigger cannot,
            // unless the exam explicitly keeps its closing subject for extra turns.
            if self.turn <= 0
                || (!self.config.extend_last_target && self.turn as usize > self.config.turn_targets.len())
                || !self.current_target_parameter().is_some_and(|t| want.eq_ignore_ascii_case(t))
            {
                return Ok(false);
            }
        }
        if let Some(rule) = e
            .shared_rule()
            .filter(|r| r.clauses.is_some() && (event.gate.is_some() || r.has_negation))
            .cloned()
        {
            let tests = rule.clauses.as_deref().unwrap();
            if let Some(gate) = event.gate {
                if let Some(met) =
                    self.check_clauses(tests.iter().map(TriggerClause::view), gate)?
                {
                    return Ok(met);
                }
            }
            if rule.has_negation {
                return Ok(self
                    .check_clauses(
                        tests.iter().map(TriggerClause::view),
                        Gate::Captured(&Cell::Null),
                    )?
                    .unwrap_or(true));
            }
        }
        let e = &self.enchantments[i];
        let kind = e.rule().field_status_type.as_ref();
        let need = e.rule().field_status_value;
        let threshold = need.max(1);
        Ok(match kind {
            "NoBlock" => self.block == 0,
            "BlockUp" => self.block >= need,
            "CardSearchCountUp" => {
                let master = self.pin_master();
                let search = master.search_view(e.rule().field_status_search_id.as_ref());
                !search.row.is_null() && self.candidates_in(search)?.len() as i32 >= need
            }
            "RemainingTurn" => {
                self.field_status_value(kind, None).unwrap_or_default() <= f64::from(need)
            }
            "FullPowerUp" => self.stance.ty == 3,
            "ParameterBuffMultiplePerTurnUp" => {
                self.status_turns("parameterBuffPerTurn") >= if need == 0 { 1 } else { need }
            }
            "StanceChangeCountUp" => self.stance_change_count.get("total") >= threshold,
            "ConcentrationChangeCountUp" => {
                self.stance_change_count.get("concentration") >= threshold
            }
            "PreservationChangeCountUp" => {
                self.stance_change_count.get("preservation") >= threshold
            }
            "FullPowerChangeCountUp" => self.stance_change_count.get("fullPower") >= threshold,
            "OverPreservationChangeCountUp" => {
                self.stance_change_count.get("overPreservation") >= threshold
            }
            "ReviewUp" => self.status_value("review") >= threshold,
            "LessonBuffUp" => self.status_value("concentration") >= threshold,
            "ParameterBuff" | "ParameterBuffUp" => self.status_turns("parameterBuff") >= threshold,
            "StaminaConsumptionDown" => self.status_turns("staminaConsumptionDown") > 0,
            "CardPlayAggressiveUp" => self.status_value("enthusiastic") >= threshold,
            "ConcentrationUp" | "PreservationUp" => {
                let genre = if kind == "ConcentrationUp" {
                    self.stance.ty == 1
                } else {
                    matches!(self.stance.ty, 2 | 4)
                };
                genre
                    && (if self.stance.step == 0 {
                        1
                    } else {
                        self.stance.step
                    }) >= threshold
            }
            "FullPowerPointUp" => self.full_power_point >= threshold,
            "StaminaUpMultiple" => {
                i64::from(self.x.pre_payment_stamina.unwrap_or(self.stamina)) * 1000
                    >= i64::from(self.max_stamina) * i64::from(need)
            }
            "StaminaLessMultiple" => {
                i64::from(self.stamina) * 1000 <= i64::from(self.max_stamina) * i64::from(need)
            }
            "FullPowerPointGetSumUp" => self.full_power_point_sum >= threshold,
            "PlayCardSkill" => self.last_play_category("MentalSkill"),
            "PlayCardLesson" => self.last_play_category("ActiveSkill"),
            _ => true,
        })
    }

    pub fn fire_status_change_triggers(&mut self, kind: &str, delta: i32) -> R {
        if self.x.in_status_change
            || self.x.active_enchant.is_some()
            || self.x.in_gimmick
            || matches!(self.x.scheduled_source.as_deref(), Some("item" | "gimmick"))
        {
            return Ok(());
        }
        self.x.in_status_change = true;
        let result = (|| {
            let mut next = 0;
            while let Some(i) = self.enchantments.next_phase_slot(
                "ExamReviewUpInterval",
                Some("ExamStatusChange"),
                next,
            ) {
                next = i + 1;
                let e = &self.enchantments[i];
                let interval = phase(e) == "ExamReviewUpInterval";
                if (!interval && phase(e) != "ExamStatusChange")
                    || e.rule().watch != kind
                    || !budget(e, self.turn)
                {
                    continue;
                }
                let value = e.rule().value;
                if interval {
                    if delta <= 0 || value <= 0 || cycle(&mut self.enchantments[i], 1) % value != 0
                    {
                        continue;
                    }
                } else if value != 0 && delta < value {
                    continue;
                }
                if !self.enchant_condition_holds(i, PhaseEvent::default(), false)? {
                    continue;
                }
                self.enchantments[i].spend_charge();
                self.activate_enchant(i)?;
            }
            Ok(())
        })();
        self.x.in_status_change = false;
        result
    }

    fn attribute_admitted(&self, i: usize) -> bool {
        let attr = self.enchantments[i].rule().attribute;
        attr.is_empty() || self.current_target_parameter() == Some(attr)
    }

    pub fn fire_phase_enchants(&mut self, phases: &[&str], extra: &Cell) -> R {
        self.fire_phase(phases, extra.into())
    }
    pub(crate) fn fire_phase(&mut self, phases: &[&str], event: PhaseEvent<'_>) -> R {
        native_span!(Dispatch);
        // Capture the candidate list, then admit the whole batch before any payout.
        let mut candidates = self.enchantments.candidates_buf(phases);
        if candidates.is_empty() {
            return Ok(());
        }
        if candidates
            .iter()
            .any(|&i| !self.enchantments[i].rule().fire_order.is_empty())
        {
            candidates.sort_by_key(|&i| {
                let order = self.enchantments[i].rule().order_at(self.turn);
                (order.is_none(), order.unwrap_or_default())
            });
        }
        let mut len = 0;
        for j in 0..candidates.len() {
            let i = candidates[j];
            let e = &self.enchantments[i];
            let ph = phase(e);
            if ph == "ExamCardMoveLost" && self.x.active_enchant.is_some() {
                continue;
            }
            let owner = e.rule().card;
            let card = event.card;
            if let Some(from_card) = event.from_card {
                if from_card != (owner.is_some() && !e.rule().encore) {
                    continue;
                }
            }
            if let Some(card) = card {
                if let Some(sidx) = e.rule().play_search_idx {
                    if !self.matches_search_idx(event.search.unwrap_or(card), sidx)? {
                        continue;
                    }
                } else if !e.rule().play_search_id.is_empty() {
                    let desc = Arc::clone(e.shared_rule().unwrap());
                    if !self.matches_search(event.search.unwrap_or(card), &desc.play_search_id)? {
                        continue;
                    }
                }
            }
            let e = &self.enchantments[i];
            let ph = phase(e);
            let value = e.rule().value;
            let boundary = matches!(ph, "ExamTurnInterval" | "ExamEndTurnInterval");
            let age = self.turn - e.registered_turn;
            if boundary && (value == 0 || age <= 0 || age % value != 0) {
                continue;
            }
            if ph == "ExamTurnTimer" && self.turn != value {
                continue;
            }
            if !self.enchant_condition_holds(i, event, false)? || !self.attribute_admitted(i) {
                continue;
            }
            let e = &self.enchantments[i];
            if !budget(e, self.turn) {
                continue;
            }
            if owner.is_some()
                && !e.rule().encore
                && !boundary
                && !matches!(phase(e), "ExamCardPlay" | "ExamStanceChangeFromFullPower")
                && e.rule().play_search_is_self
                && owner != card
            {
                continue;
            }
            candidates[len] = i;
            len += 1;
        }
        candidates.truncate(len);
        if event.queue {
            self.x.phase_queue.extend_from_slice(&candidates);
            return Ok(());
        }
        self.activate_batch(&candidates, true)
    }

    fn activate_batch(&mut self, batch: &[usize], spend: bool) -> R {
        if batch.is_empty() {
            return Ok(());
        }
        let deferred = std::mem::replace(&mut self.x.defer_score_limit, true);
        let result = batch.iter().try_for_each(|&i| {
            if spend {
                self.enchantments[i].spend_charge();
            }
            self.activate_enchant(i)
        });
        self.x.defer_score_limit = deferred;
        result?;
        self.check_score_limit()
    }

    pub fn fire_stance_enchants(&mut self, ty: i32, prev: i32, entry: bool) -> R {
        if self.x.active_enchant.is_some() || self.x.scheduled_source.as_deref() == Some("item") {
            return Ok(());
        }
        let typed = match ty {
            1 => "ExamStanceChangeConcentration",
            2 | 4 => "ExamStanceChangePreservation",
            3 => "ExamStanceChangeFullPower",
            _ => "",
        };
        let mut next = 0;
        while let Some(i) = self.enchantments.next_phase_slot(
            typed,
            entry.then_some("ExamStanceChangeCountInterval"),
            next,
        ) {
            next = i + 1;
            let e = &self.enchantments[i];
            let ph = phase(e);
            let interval = ph == "ExamStanceChangeCountInterval";
            let owner = e.rule().card;
            if owner.is_some() && self.turn == 0
                || !((entry && interval) || (!typed.is_empty() && ph == typed))
            {
                continue;
            }
            let value = e.rule().value;
            if ty != 3 && ph == typed {
                let step = if ty == 4 { 3 } else { self.stance.step };
                let same = prev == ty || matches!(ty, 2 | 4) && matches!(prev, 2 | 4);
                if if value > 0 { value != step } else { same } {
                    continue;
                }
            }
            if !self.enchant_condition_holds(i, PhaseEvent::default(), false)?
                || !self.attribute_admitted(i)
            {
                continue;
            }
            if value > 1
                && interval
                && cycle(
                    &mut self.enchantments[i],
                    if owner.is_some() { 2 } else { 1 },
                ) % value
                    != 0
            {
                continue;
            }
            if !budget(&self.enchantments[i], self.turn) {
                continue;
            }
            self.enchantments[i].spend_charge();
            self.activate_enchant(i)?;
        }
        Ok(())
    }

    pub fn fire_exam_start_enchants(&mut self) -> R {
        self.fire_phase_enchants(&["ProduceExamPhaseType_StartExamPlay"], &Cell::Null)
    }
    pub fn fire_turn_start_enchants(&mut self, opts: &Cell) -> R {
        self.fire_phase_enchants(&["ProduceExamPhaseType_ExamStartTurn"], &Cell::Null)?;
        if !b(&opts["deferPostDraw"]) {
            self.fire_phase_enchants(&["ProduceExamPhaseType_ExamTurnTimer"], &Cell::Null)?;
            self.fire_phase_enchants(&["ProduceExamPhaseType_ExamTurnInterval"], &Cell::Null)?;
        }
        Ok(())
    }

    pub fn tick_triggers(&mut self, phase_id: &str, opts: &Cell) -> R {
        self.tick_phase(phase_id, opts.into())
    }
    pub(crate) fn tick_phase(&mut self, phase_id: &str, event: PhaseEvent<'_>) -> R {
        native_span!(Dispatch);
        let ph = phase_name(phase_id);
        if ph == "ExamAggressiveUpInterval"
            && (self.x.in_gimmick
                || matches!(self.x.scheduled_source.as_deref(), Some("item" | "gimmick")))
        {
            return Ok(());
        }
        let after = ph == "ExamPlayCountIntervalAfter";
        let start = ph == "StartPlay";
        let mut batch = crate::enchant_state::CandBuf::new();
        let mut next = 0;
        while let Some(i) = self.enchantments.next_single_phase_slot(phase_id, next) {
            next = i + 1;
            let e = &self.enchantments[i];
            if e.is_null() || e.rule().phase.as_ref() != phase_id || !budget(e, self.turn) {
                continue;
            }
            let value = e.rule().value;
            if ph == "ExamPlayTurnCountInterval" {
                let e = &mut self.enchantments[i];
                if e.count_turn != Some(self.turn) {
                    e.count_turn = Some(self.turn);
                    e.count = 0;
                }
                let count = cycle(e, 1);
                if value > 0 && count % value != 0 {
                    continue;
                }
                if !self.enchant_condition_holds(i, event, false)? {
                    continue;
                }
                self.enchantments[i].spend_charge();
                self.activate_enchant(i)?;
                continue;
            }
            if start {
                if !e.rule().from_item && !e.rule().from_drink && e.registered_turn == self.turn {
                    continue;
                }
                if event.card.or(self.x.playing).is_none() && !e.rule().play_search_id.is_empty() {
                    continue;
                }
                if e.last_start_play_turn == Some(self.turn) {
                    continue;
                }
                self.enchantments[i].last_start_play_turn = Some(self.turn);
            }
            if after && self.enchantments[i].pending {
                self.enchantments[i].pending = false;
                continue;
            }
            let interval = value > 1
                || matches!(
                    ph,
                    "ExamPlayCountInterval"
                        | "ExamPlayCountIntervalAfter"
                        | "ExamAggressiveUpInterval"
                );
            let ignore_turns = event.ignore_turns.unwrap_or(interval);
            if self.enchant_condition_holds(i, event, ignore_turns)? {
                cycle(&mut self.enchantments[i], 1);
            } else if !after {
                continue;
            }
            let count = self.enchantments[i].count;
            if count <= 0 || count % value.max(1) != 0 {
                continue;
            }
            if after {
                let live = LiveGate::capture(self);
                if !self.enchant_condition_holds(
                    i,
                    PhaseEvent {
                        gate: Some(Gate::Live(&live)),
                        ..event
                    },
                    event.ignore_after,
                )? {
                    continue;
                }
            }
            if !turn_allowed(&self.enchantments[i], self.turn)
                || !budget(&self.enchantments[i], self.turn)
            {
                continue;
            }
            self.enchantments[i].spend_charge();
            if event.queue {
                self.x.phase_queue.push(i);
            } else if start {
                batch.push(i);
            } else {
                self.activate_enchant(i)?;
            }
        }
        self.activate_batch(&batch, false)
    }

    // Missing newer passives may be reconstructed only from complete captured
    // scalar operands or a checked composition of existing master rows.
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
                || part["pickRangeType"] != "ProducePickRangeType_All"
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

    fn grant_self_grows(&mut self, ids: &[Box<str>], card: C) -> R {
        let master = self.pin_master();
        let pending = self.x.playing == Some(card);
        for gid in ids {
            let gid = gid.as_ref();
            let grow = master.row("ProduceCardGrowEffect", gid);
            if grow.is_null() {
                self.x.unsupported_grows.push(gid.into());
                continue;
            }
            if self.config.hosted_audition {
                self.card_mut(card).record_grow_grant(&grow["id"]);
            }
            let m = data!({"growType":grow["effectType"],"value":n(&grow["value"]),"effectId":""});
            if pending {
                self.x.pending_grows.push((card, m));
            } else {
                self.card_mut(card).push_added_grow(m);
            }
        }
        Ok(())
    }

    pub fn activate_enchant(&mut self, i: usize) -> R {
        native_span!(Activate);
        let Some(e) = self.enchantments.get_mut(i).filter(|e| !e.is_null()) else {
            return Ok(());
        };
        if e.fired_turn != self.turn {
            e.fired_turn = self.turn;
            e.fired_this_turn = 0;
        }
        e.fired_this_turn += 1;
        let rule = Arc::clone(e.shared_rule().unwrap());
        let card = rule.card;
        let deferred = std::mem::replace(&mut self.x.defer_score_limit, true);
        let prior = self.x.active_enchant.replace(i);
        let master = self.pin_master();
        let result: R = (|| {
            for eff in &rule.effects {
                if self.enchantments[i].is_null() {
                    // A nested grow may tombstone its source subscription. Its
                    // remaining lookups then project to an empty effect/source id.
                    if let Some(view) = master.effect_view("") {
                        self.apply_effect(view, card, None)?;
                    } else {
                        self.unmodeled("enchant  references unknown effect ")?;
                    }
                    continue;
                }
                match eff {
                    EnchantEffect::Bound(binding) => {
                        self.apply_effect(binding.view(&master), card, None)?
                    }
                    EnchantEffect::Unknown(id) => self.unmodeled(&format!(
                        "enchant {} references unknown effect {id}",
                        rule.id
                    ))?,
                }
            }
            Ok(())
        })();
        self.x.defer_score_limit = deferred;
        self.x.active_enchant = prior;
        result?;
        if let Some(card) = card {
            if !self.enchantments[i].is_null() && !rule.grow_effect_ids.is_empty() {
                self.grant_self_grows(&rule.grow_effect_ids, card)?;
            }
        }
        self.check_score_limit()
    }

    pub fn run_chain(&mut self, chain: &[Cell]) -> R {
        let master = self.pin_master();
        let card = self.x.effect_source_card;
        for id in chain {
            if let Some(view) = master.effect_view(s(id)) {
                self.apply_effect(view, card, None)?;
            } else {
                self.unmodeled(&format!("chain references unknown effect {id}"))?;
            }
        }
        Ok(())
    }

    pub(crate) fn apply_effect<'a>(
        &mut self,
        eff: impl Into<crate::effects::EffectView<'a>>,
        card: Option<C>,
        effect_states: Option<&mut Vec<Cell>>,
    ) -> R {
        native_span!(Effect);
        let eff = eff.into();
        let id = eff.id();
        let ty = eff.ty();
        if self.audit {
            self.x.current_effect_id.clear();
            self.x.current_effect_id.push_str(id);
        }
        if !eff.supported() {
            return self.unmodeled(&format!("unsupported effect type {ty} (effect {id})"));
        }
        let prior_card = std::mem::replace(&mut self.x.effect_source_card, card);
        let non_lesson = eff.non_lesson_source();
        let prior_type = std::mem::replace(&mut self.x.non_lesson_source, non_lesson);
        let prior_reduced = std::mem::replace(&mut self.x.effect_stamina_reduced, false);
        let mut probe = (self.audit && self.limit_border > 0).then(|| self.snapshot(true));
        let result = self.execute_view(eff, card).and_then(|_| {
            if self.x.effect_stamina_reduced
                && self.x.active_enchant.is_none()
                && !self.x.in_gimmick
                && !matches!(self.x.scheduled_source.as_deref(), Some("item" | "gimmick"))
            {
                self.fire_phase(
                    &["ProduceExamPhaseType_ExamStaminaReduce"],
                    PhaseEvent {
                        card,
                        ..PhaseEvent::default()
                    },
                )?;
            }
            Ok(())
        });
        let set_terminal = self.x.defer_score_limit && result.is_ok();
        let result = result.and_then(|_| self.check_score_limit());
        let cap = result.as_ref().err().is_some_and(|s| s == SCORE_LIMIT);
        if let Some(states) = effect_states {
            if (set_terminal || cap) && probe.is_some() {
                states.push(probe.as_ref().unwrap().clone());
            } else {
                states.push(probe.take().unwrap_or(Cell::Null));
            }
        }
        if set_terminal || cap && self.x.terminal_effect_state.is_null() {
            if let Some(pre) = probe {
                self.x.terminal_effect_state = pre;
            }
        }
        self.x.effect_source_card = prior_card;
        self.x.non_lesson_source = prior_type;
        self.x.effect_stamina_reduced = prior_reduced;
        result
    }

    // Items/drinks share executors, but their granted enchant lifetimes and
    // budgets differ. Drinking defers the score cap through the whole command.
    fn consume_effects(&mut self, id: &str, drink: bool, opts: &Cell) -> R {
        let master = self.pin_master();
        for view in master.consumable_effect_views(id, drink) {
            let e = view.as_row();
            let ty = view.ty();
            if ty.contains("ExamStatusEnchant") {
                let enchant = text_or(
                    &e["produceExamStatusEnchantId"],
                    &e["ProduceExamStatusEnchantId"],
                );
                if enchant.is_empty() {
                    continue;
                }
                let count = first(&e["effectCount"], &e["EffectCount"]);
                let charges = if count.is_null() {
                    None
                } else {
                    let left = n(count)
                        + if drink {
                            0
                        } else {
                            self.status_value("itemFireLimitAdd")
                        };
                    (left != 0).then_some(left)
                };
                self.register_subscription(
                    enchant,
                    EnchantOptions {
                        from_item: !drink,
                        from_drink: drink,
                        charges,
                        effect_turn: if drink {
                            n(first(&e["effectTurn"], &e["EffectTurn"]))
                        } else {
                            0
                        },
                        fire_turns: b(&opts["fireTurns"]).then(|| arr(&opts["fireTurns"])),
                        ..EnchantOptions::default()
                    },
                )?;
            } else if view.supported() {
                self.apply_effect(view, None, None)?;
            } else {
                if drink {
                    self.x
                        .unsupported_drinks
                        .push(data!({"drink":id,"type":ty}));
                } else {
                    self.x.unsupported_items.push(data!({"item":id,"type":ty}));
                }
            }
        }
        Ok(())
    }
    pub fn use_item(&mut self, id: &str, opts: &Cell) -> R {
        if self.master.row("ProduceItem", id).is_null() {
            return Err(format!("item {id} not in master data"));
        }
        self.consume_effects(id, false, opts)
    }
    pub fn use_drink(&mut self, id: &str) -> R {
        // ID-only replay commands consume the first live copy. Indexed commands
        // already identify a particular bottle and must not look it up again.
        let carried = self.drinks.iter().position(|d| d.uses > 0 && d.matches_id(id));
        self.consume_drink(id, carried)
    }

    pub(crate) fn consume_drink(&mut self, id: &str, carried: Option<usize>) -> R {
        if self.is_finished() {
            return Err("exam already finished".into());
        }
        if self.master.row("ProduceDrink", id).is_null() {
            return Err(format!("drink {id} not in master data"));
        }
        if let Some(i) = carried {
            if self.drinks[i].uses <= 0 {
                return Err(format!("drink {id} already used"));
            }
        } else if !self.drinks.is_empty() {
            return Err(if self.drinks.iter().any(|d| d.matches_id(id)) {
                format!("drink {id} already used")
            } else {
                format!("drink {id} is not in this run's inventory")
            });
        }
        let deferred = std::mem::replace(&mut self.x.defer_score_limit, true);
        self.x.using_drink = true;
        let result = self.consume_effects(id, true, &Cell::Null);
        self.x.defer_score_limit = deferred;
        let result = result.and_then(|_| self.check_score_limit());
        self.x.using_drink = false;
        if let Err(e) = result {
            if e != SCORE_LIMIT {
                return Err(e);
            }
        }
        if let Some(i) = carried {
            self.drinks[i].uses = (self.drinks[i].uses - 1).max(0);
        }
        Ok(())
    }

    pub fn extend_enthusiastic_turns(&mut self, turns: i32) -> R {
        if self.gimmick_zeal > 0 {
            self.apply_status_enchant(
                "zeal",
                self.gimmick_zeal,
                1,
                "zeal",
                &data!({"tickOnGrant":true}),
            )?;
            self.gimmick_zeal = 0;
        }
        self.extend_status_enchant("zeal", turns);
        Ok(())
    }

    fn inherited_timer_source(&self) -> Option<Arc<str>> {
        if self.x.active_enchant.is_some() {
            Some(if self.active_enchant().rule().from_item {
                "item"
            } else {
                "enchant"
            })
        } else if let Some(parent) = self.x.scheduled_source.as_ref().filter(|s| !s.is_empty()) {
            return Some(Arc::clone(parent));
        } else if self.x.in_gimmick {
            Some("gimmick")
        } else if self.x.using_drink {
            Some("drink")
        } else {
            self.x.playing.map(|_| "card")
        }
        .map(Arc::from)
    }
    fn push_timer(
        &mut self,
        turns: i32,
        effect: EffectBinding,
        source: Option<Arc<str>>,
        phase: &str,
    ) {
        self.scheduled.push(Scheduled {
            at: self.turn + turns,
            phase: ScheduledPhase::new(phase),
            effect,
            source,
        });
    }
    pub fn schedule(&mut self, turns: i32, eff: &Cell, source: &Cell, phase: &str) -> R {
        let source = if b(source) {
            match source {
                Cell::String(s) => Some(Arc::clone(s)),
                _ => None,
            }
        } else {
            self.inherited_timer_source()
        };
        self.push_timer(turns, EffectBinding::inline(eff.clone()), source, phase);
        Ok(())
    }
    pub(crate) fn schedule_master(
        &mut self,
        turns: i32,
        index: usize,
        source: Option<&str>,
        phase: &str,
    ) -> R {
        let source = source
            .filter(|s| !s.is_empty())
            .map(Arc::from)
            .or_else(|| self.inherited_timer_source());
        self.push_timer(turns, EffectBinding::Master(index), source, phase);
        Ok(())
    }
    pub fn take_scheduled_effects(&mut self, phase: &str) -> Vec<Scheduled> {
        self.scheduled
            .extract_if(.., |r| r.phase.name() == phase && r.at <= self.turn)
            .collect()
    }
    pub fn fire_scheduled_effects(&mut self, due: &[Scheduled]) -> R {
        if due.is_empty() {
            return Ok(());
        }
        let deferred = std::mem::replace(&mut self.x.defer_score_limit, true);
        self.x.in_scheduled = true;
        let master = self.pin_master();
        let result = due.iter().try_for_each(|r| {
            self.x.scheduled_source = r.source.clone();
            self.apply_effect(r.effect.view(&master), self.x.playing, None)
        });
        self.x.defer_score_limit = deferred;
        self.x.scheduled_source = None;
        self.x.in_scheduled = false;
        result?;
        self.check_score_limit()
    }

    // Like the JS Maps keyed by the hook object, these counters belong to
    // the branch, not the immutable config shared with every solver fork.
    fn set_hook_slot<T: Default + Clone>(slots: &mut Vec<T>, i: usize, value: T) {
        if slots.len() <= i {
            slots.resize(i + 1, T::default());
        }
        slots[i] = value;
    }
    pub fn rearm_per_turn_gimmicks(&mut self) {
        self.x.gimmick_turn_fired.fill(false);
        let config = self.pin_config();
        for (i, g) in config.turn_gimmicks.iter().enumerate() {
            if b(&g["rearmPerTurn"]) {
                Self::set_hook_slot(
                    &mut self.x.gimmick_uses,
                    i,
                    (!g["uses"].is_null()).then(|| n(&g["uses"])),
                );
            }
        }
    }
    fn gimmick_condition(&self, i: usize, g: &Cell) -> bool {
        let uses = self
            .x
            .gimmick_uses
            .get(i)
            .copied()
            .flatten()
            .or_else(|| (!g["uses"].is_null()).then(|| n(&g["uses"])));
        if uses.is_some_and(|left| left <= 0) {
            return false;
        }
        if let Some(attr) = g["attribute"].as_str().filter(|a| !a.is_empty()) {
            if self.current_target_parameter() != Some(attr) {
                return false;
            }
        }
        let c = &g["condition"];
        let kind = tail(s(&c["kind"]));
        let value = match kind {
            "CardPlayAggressiveUp" => self.status_value("enthusiastic"),
            "BlockUp" => self.block,
            "ReviewUp" => self.status_value("review"),
            "ConcentrationUp" => {
                if self.stance.ty == 1 {
                    self.stance.step
                } else {
                    0
                }
            }
            "LessonBuffUp" => self.status_value("concentration"),
            "ParameterBuff" | "ParameterBuffUp" => self.status_turns("parameterBuff"),
            "PreservationUp" => {
                if matches!(self.stance.ty, 2 | 4) {
                    self.stance.step
                } else {
                    0
                }
            }
            "FullPowerUp" => {
                if self.stance.ty == 3 {
                    self.stance.step
                } else {
                    0
                }
            }
            "OverPreservationUp" => {
                if self.stance.ty == 4 {
                    self.stance.step
                } else {
                    0
                }
            }
            "StaminaConsumptionDown" => self.status_turns("staminaConsumptionDown"),
            "FullPowerPointGetSumUp" => self.full_power_point_sum,
            "ConditionThresholdMultiple" | "ConditionThresholdMultipleDown" => self.score_of(),
            "PlayCardLesson" => self.last_play_category("ActiveSkill") as i32,
            "PlayCardSkill" => self.last_play_category("MentalSkill") as i32,
            "DebuffCountUp"
            | "StanceChangeCountUp"
            | "ConcentrationChangeCountUp"
            | "PreservationChangeCountUp"
            | "FullPowerChangeCountUp" => {
                self.field_status_value(kind, None).unwrap_or_default() as i32
            }
            "StaminaLessMultiple" | "StaminaUpMultiple" => 0, // ratio is compared without truncation below
            _ => return true, // compileGimmickGroup attaches no predicate for unrecognized fields
        };
        let ratio = matches!(kind, "StaminaLessMultiple" | "StaminaUpMultiple");
        let have = if ratio {
            f64::from(self.stamina)
                / f64::from(if self.max_stamina == 0 {
                    1
                } else {
                    self.max_stamina
                })
                * 1000.0
        } else {
            f64::from(value)
        };
        let presence = matches!(
            kind,
            "ParameterBuff"
                | "StaminaConsumptionDown"
                | "ConcentrationUp"
                | "PreservationUp"
                | "FullPowerUp"
                | "OverPreservationUp"
                | "PlayCardLesson"
                | "PlayCardSkill"
        );
        let need = n(&c["value"]);
        let need = f64::from(if presence { need.max(1) } else { need });
        match tail(s(&c["check"])) {
            "Not" => have < need,
            "Lower" => have <= need,
            _ if kind.ends_with("Down") && !presence
                || !kind.contains("Lesson") && kind.contains("Less") =>
            {
                have <= need
            }
            _ => have >= need,
        }
    }
    pub fn turn_start_gimmick_conditions(&self) -> Vec<Option<bool>> {
        let mut conditions = Vec::new();
        for (i, g) in self.config.turn_gimmicks.iter().enumerate() {
            let when = g["when"]
                .as_str()
                .filter(|p| !p.is_empty())
                .unwrap_or("turnStart");
            if when == "turnStart"
                && (!g["condition"].is_null()
                    || b(&g["passive"])
                    || !g["uses"].is_null()
                    || b(&g["attribute"]))
            {
                conditions.resize(i + 1, None);
                conditions[i] = Some(self.gimmick_condition(i, g));
            }
        }
        conditions
    }
    fn execute_hook(&mut self, i: usize, g: &Cell, phase: &str) -> R {
        let uses = self
            .x
            .gimmick_uses
            .get(i)
            .copied()
            .flatten()
            .or_else(|| (!g["uses"].is_null()).then(|| n(&g["uses"])));
        if let Some(left) = uses {
            if left <= 0 {
                return Ok(());
            }
            Self::set_hook_slot(&mut self.x.gimmick_uses, i, Some(left - 1));
        }
        let master = self.pin_master();
        if arr(&g["actions"]).is_empty() {
            return self.unmodeled("turn gimmick has no serialized actions");
        }
        for a in arr(&g["actions"]) {
            let v = n(&a["value"]);
            match s(&a["op"]) {
                "effect" => {
                    let row = first(&a["effect"], master.effect(s(&a["id"])));
                    if row.is_null() {
                        self.unmodeled(&format!(
                            "turn gimmick references unknown effect {}",
                            a["id"]
                        ))?;
                    } else {
                        self.apply_effect(row, None, None)?;
                    }
                }
                "status" => self.apply_status_enchant(
                    s(&a["kind"]),
                    v,
                    n(&a["turns"]),
                    s(&a["kind"]),
                    &Cell::Null,
                )?,
                "enthusiastic" => {
                    self.add_enthusiastic(v, &Cell::Null)?;
                }
                "block" => {
                    self.add_block(v)?;
                }
                "scaledBlock" => {
                    self.add_block(self.calculate_add_block(v, 1.0))?;
                }
                "blockPercentParameter" => {
                    self.add_block_percent_parameter(v)?;
                }
                "extraTurn" => {
                    self.add_extra_turn(v);
                }
                "review" => {
                    self.add_review(v, &Cell::Null)?;
                }
                "staminaReduce" => self.stamina = (self.stamina - v).max(0),
                "staminaRecover" => self.stamina = (self.stamina + v).min(self.max_stamina),
                op => self.unmodeled(&format!("unknown turn gimmick action {op}"))?,
            }
        }
        if b(&g["passive"]) && phase != "onAggressive" {
            let depth = self.x.passive_depth;
            self.x.passive_depth = depth + 1;
            let result = if depth < 8 {
                self.apply_turn_gimmicks("onAggressive", self.turn, None)
            } else {
                Ok(())
            };
            self.x.passive_depth = depth;
            result?;
        }
        Ok(())
    }
    pub fn apply_turn_gimmicks(
        &mut self,
        phase: &str,
        turn: i32,
        conditions: Option<&[Option<bool>]>,
    ) -> R {
        let config = self.pin_config();
        for (i, g) in config.turn_gimmicks.iter().enumerate() {
            let when = g["when"]
                .as_str()
                .filter(|p| !p.is_empty())
                .unwrap_or("turnStart");
            if when != phase || n(&g["turn"]) > turn {
                continue;
            }
            let once = b(&g["once"]);
            if once && self.x.gimmick_done.get(i).copied().unwrap_or(false)
                || !once && !b(&g["every"]) && n(&g["turn"]) != turn
                || b(&g["perTurn"]) && self.x.gimmick_turn_fired.get(i).copied().unwrap_or(false)
            {
                continue;
            }
            if !conditions
                .and_then(|c| c.get(i).copied().flatten())
                .unwrap_or_else(|| self.gimmick_condition(i, g))
            {
                continue;
            }
            Self::set_hook_slot(&mut self.x.gimmick_done, i, true);
            if b(&g["perTurn"]) {
                Self::set_hook_slot(&mut self.x.gimmick_turn_fired, i, true);
            }
            let before = self.status_value("enthusiastic");
            self.x.in_gimmick = true;
            let result = self.run_aggressive_batch(|e| e.execute_hook(i, g, phase));
            self.x.in_gimmick = false;
            result?;
            let gain = self.status_value("enthusiastic") - before;
            self.x.gimmick_aggressive += gain;
            self.gimmick_enthusiastic += gain;
        }
        Ok(())
    }
}
