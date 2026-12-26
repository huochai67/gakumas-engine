//! Stateful full-information Open-GNRPA session and Master-backed board hydration.
//!
//! Designed for live/full-visibility consumers (e.g., in-process memory bridge, replay, FFI)
//! that know `randomState` and the ordered `deck`. Solves the entire remaining exam/lesson in
//! one shot with a configurable [`SearchObjective`], materializes
//! a verified `(actions, selects)` queue by locally replaying the solved sequence on a cloned
//! `Engine`, and replays subsequent steps in 0ms while auto-replanning on any state drift.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::search::{complete_score_parts, validate_score_parts, RecordedCommand, SearchObjective, SolveOptions};
use crate::sim::master::attr_code;
use crate::{b, n, s, Cell, Engine, Master, R};

/// In-exam dynamic grow effect entry with runtime type and merged value
/// (`ExamCardData.GrowEffectExamStartAfterList`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenGrowEffect {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub effect_type: String,
    #[serde(default)]
    pub value: i32,
}

/// Native counters for one physical card, independent of its merged grow values.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenGrowthProgress {
    pub id: String,
    pub phase_count: Option<u16>,
    pub spend_count: Option<u16>,
}

/// Single card entry in an [`OpenBoardSnapshot`] zone (`hand`, `deck`, `grave`, `lost`, `hold`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenCard {
    pub id: String,
    #[serde(default)]
    pub guid: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub upgrade_count: i32,
    #[serde(default)]
    pub base_upgrade_count: Option<i32>,
    #[serde(default)]
    pub effect_upgrade_levels: i32,
    #[serde(default)]
    pub is_move_effect_used_in_turn: bool,
    #[serde(default)]
    pub customize_count: i32,
    #[serde(default)]
    pub customize_grow_effect_ids: Vec<String>,
    /// In-exam dynamic grow effect IDs accumulated during the exam (`ExamCardData.GrowEffectExamStartAfterList`).
    #[serde(default)]
    pub dynamic_grow_effect_ids: Vec<String>,
    /// In-exam dynamic grow effect entries with runtime type and merged value (`ExamCardData.GrowEffectExamStartAfterList`).
    #[serde(default)]
    pub dynamic_grow_effects: Vec<OpenGrowEffect>,
    #[serde(default)]
    pub support_upgrade_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub growth_progress: Option<OpenGrowthProgress>,
    #[serde(default)]
    pub lesson_value_add: i32,
    #[serde(default)]
    pub lesson_hit_add: i32,
    #[serde(default)]
    pub fixed_deck_order: i32,
    /// Optional live UI playability hint (used to build `root_filter` on `hand`).
    #[serde(default)]
    pub playable: Option<bool>,
}

/// Live drink slot in an [`OpenBoardSnapshot`].
/// Pass an empty `drinks` vec to forbid drink usage (zero branching overhead).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenDrink {
    pub id: String,
    #[serde(default = "default_true")]
    pub can_use: bool,
}

fn default_true() -> bool {
    true
}

/// Live P-item entry (items whose `fire_limit > 0 && fire_count >= fire_limit` are skipped).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenItem {
    pub id: String,
    #[serde(default)]
    pub fire_count: i32,
    #[serde(default)]
    pub fire_limit: i32,
}

/// Live support-card upgrade-trigger entry.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenSupportCard {
    pub support_card_id: String,
    #[serde(default)]
    pub permil: i32,
    #[serde(default)]
    pub card_search_id: Option<String>,
    #[serde(default)]
    pub filter_parameter_type: Option<String>,
}

/// Basic stacked counters (`好調`/`好印象`/`やる気`/`熱意`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenStatusCounters {
    #[serde(default)]
    pub lesson_buff: i32,
    #[serde(default)]
    pub review: i32,
    #[serde(default)]
    pub aggressive: i32,
    #[serde(default)]
    pub enthusiastic: i32,
}

/// Complete live/full-information board snapshot for open-information GNRPA search.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenBoardSnapshot {
    #[serde(default)]
    pub setting_id: String,
    #[serde(default)]
    pub produce_id: String,
    #[serde(default)]
    pub idol_card_id: String,
    #[serde(default)]
    pub step_type: String,
    #[serde(default)]
    pub status_type: String,
    #[serde(default)]
    pub plan_type: String,
    #[serde(default = "default_one")]
    pub current_turn: i32,
    #[serde(default = "default_limit_turn")]
    pub limit_turn: i32,
    /// Game-rule early-finish cap (lessons / SP lessons). Keep `0` for exams!
    #[serde(default)]
    pub limit_border: i32,
    #[serde(default = "default_u32_one")]
    pub random_state: u32,
    #[serde(default = "default_stamina")]
    pub stamina: i32,
    #[serde(default = "default_stamina")]
    pub max_stamina: i32,
    #[serde(default)]
    pub block: i32,
    #[serde(default)]
    pub score: i32,
    #[serde(default)]
    pub score_vocal: i32,
    #[serde(default)]
    pub score_dance: i32,
    #[serde(default)]
    pub score_visual: i32,
    #[serde(default)]
    pub full_power_point: i32,
    #[serde(default)]
    pub full_power_point_sum: i32,
    #[serde(default)]
    pub total_consume_stamina: i32,
    #[serde(default)]
    pub stance_type: String,
    #[serde(default = "default_one")]
    pub stance_step: i32,
    #[serde(default)]
    pub stance_change_count: i32,
    #[serde(default)]
    pub stance_concentration_count: i32,
    #[serde(default)]
    pub stance_preservation_count: i32,
    #[serde(default)]
    pub stance_full_power_count: i32,
    #[serde(default)]
    pub vocal_bonus_permil: i32,
    #[serde(default)]
    pub dance_bonus_permil: i32,
    #[serde(default)]
    pub visual_bonus_permil: i32,
    #[serde(default)]
    pub vocal_config_parameter: i32,
    #[serde(default)]
    pub dance_config_parameter: i32,
    #[serde(default)]
    pub visual_config_parameter: i32,
    /// Per-turn attribute names (`"vocal"` / `"dance"` / `"visual"`). Empty implies a lesson.
    #[serde(default)]
    pub turn_targets: Vec<String>,
    #[serde(default)]
    pub turn_card_play_count: i32,
    #[serde(default)]
    pub playable_value_add_count: i32,
    #[serde(default)]
    pub is_turn_card_play_end: bool,
    #[serde(default)]
    pub hand: Vec<OpenCard>,
    #[serde(default)]
    pub deck: Vec<OpenCard>,
    #[serde(default)]
    pub grave: Vec<OpenCard>,
    #[serde(default)]
    pub lost: Vec<OpenCard>,
    #[serde(default)]
    pub hold: Vec<OpenCard>,
    /// Live drink slots. Omit or leave empty to disallow drink actions during search.
    #[serde(default)]
    pub drinks: Vec<OpenDrink>,
    #[serde(default)]
    pub items: Vec<OpenItem>,
    #[serde(default)]
    pub support_cards: Vec<OpenSupportCard>,
    #[serde(default)]
    pub turn_used_support_cards: Vec<String>,
    #[serde(default)]
    pub gimmick_ids: Vec<String>,
    #[serde(default)]
    pub status_values: OpenStatusCounters,
    /// Raw live `statusEffects` entries (supports native `triggerId`/`effects` hydration as well
    /// as fallback `baseline.Statuses` mapping).
    #[serde(default)]
    pub status_effects: Vec<Value>,
    /// True when `status_effects` came from an authoritative live status capture
    /// (even if empty); false when native status capture was unavailable.
    #[serde(default)]
    pub status_effects_captured: bool,
}

fn default_one() -> i32 {
    1
}
fn default_limit_turn() -> i32 {
    12
}
fn default_stamina() -> i32 {
    30
}
fn default_u32_one() -> u32 {
    1
}

/// Decoded high-level action in live UI coordinate space.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum OpenAction {
    Play { index: usize },
    Drink { slot: usize },
    EndTurn,
    Select { indices: Vec<usize> },
}

impl OpenAction {
    /// Wire-compatible array format used by pilot / bench (`["play", i]`, `["drink", slot]`, `["end"]`, `["select", [...]]`).
    pub fn to_wire_json(&self) -> Value {
        match self {
            Self::Play { index } => json!(["play", *index]),
            Self::Drink { slot } => json!(["drink", *slot]),
            Self::EndTurn => json!(["end"]),
            Self::Select { indices } => json!(["select", indices]),
        }
    }
}

/// Provenance of a step decision produced by [`OpenGnrpaSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OpenDecisionSource {
    PlanSolve,
    PlanCache,
    PlanSelect,
    PlanReplan,
}

impl OpenDecisionSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PlanSolve => "open-gnrpa:plan-solve",
            Self::PlanCache => "open-gnrpa:plan-cache",
            Self::PlanSelect => "open-gnrpa:plan-select",
            Self::PlanReplan => "open-gnrpa:plan-replan",
        }
    }
}

/// Result of one [`OpenGnrpaSession::step`] or [`OpenGnrpaSession::step_select`] invocation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenDecision {
    pub action: OpenAction,
    pub source: OpenDecisionSource,
    pub expected_score: Option<i32>,
    pub expected_stamina: Option<i32>,
    pub target_score: Option<i32>,
    pub target_achieved: Option<bool>,
    pub drinks_used: i32,
    pub elapsed_ms: f64,
    pub rollouts: u64,
    pub remaining_planned_moves: usize,
    pub drift_reason: Option<String>,
    pub raw: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "camelCase")]
struct CardSignature {
    id: String,
    upgrade_count: i32,
    customize_count: i32,
    customize_grow_effect_ids: Vec<String>,
    dynamic_grow_effect_ids: Vec<String>,
    lesson_value_add: i32,
    lesson_hit_add: i32,
    has_non_lesson_deltas: bool,
    non_lesson_grow_deltas: Vec<(String, i32)>,
    is_move_effect_used_in_turn: bool,
}

fn short_grow_type(raw: &str) -> &str {
    raw.strip_prefix("ProduceCardGrowEffectType_").unwrap_or(raw)
}

fn non_lesson_grow_family(gt_short: &str) -> Option<(&'static str, i32)> {
    match gt_short {
        "CostAdd" => Some(("cost", 1)),
        "CostReduce" => Some(("cost", -1)),
        "CostPenetrateAdd" => Some(("cost_penetrate", 1)),
        "CostPenetrateReduce" => Some(("cost_penetrate", -1)),
        "BlockAdd" => Some(("block", 1)),
        "BlockReduce" => Some(("block", -1)),
        "CostFullPowerPointAdd" => Some(("cost_fpp", 1)),
        "CostFullPowerPointReduce" => Some(("cost_fpp", -1)),
        "FullPowerPointAdd" => Some(("fpp", 1)),
        "FullPowerPointReduce" => Some(("fpp", -1)),
        "ReviewAdd" => Some(("review", 1)),
        "ReviewReduce" => Some(("review", -1)),
        "AggressiveAdd" => Some(("aggressive", 1)),
        "AggressiveReduce" => Some(("aggressive", -1)),
        "LessonBuffAdd" => Some(("lesson_buff", 1)),
        "LessonBuffReduce" => Some(("lesson_buff", -1)),
        _ => None,
    }
}

fn is_mergeable_non_lesson_grow_id(id: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "g_effect-cost_add-",
        "g_effect-cost_reduce-",
        "g_effect-cost_penetrate_add-",
        "g_effect-cost_penetrate_reduce-",
        "g_effect-block_add-",
        "g_effect-block_reduce-",
        "g_effect-cost_full_power_point_add-",
        "g_effect-cost_full_power_point_reduce-",
        "g_effect-full_power_point_add-",
        "g_effect-full_power_point_reduce-",
        "g_effect-review_add-",
        "g_effect-review_reduce-",
        "g_effect-aggressive_add-",
        "g_effect-aggressive_reduce-",
        "g_effect-lesson_buff_add-",
        "g_effect-lesson_buff_reduce-",
    ];
    PREFIXES.iter().any(|p| id.starts_with(p))
}

fn finalize_non_lesson_deltas(mut acc: Vec<(&'static str, i32)>) -> Vec<(String, i32)> {
    acc.sort_by_key(|(k, _)| *k);
    let mut out: Vec<(String, i32)> = Vec::new();
    for (k, v) in acc {
        if let Some(last) = out.last_mut() {
            if last.0 == k {
                last.1 += v;
                continue;
            }
        }
        out.push((k.to_string(), v));
    }
    out.retain(|(_, v)| *v != 0);
    out
}

fn normalize_dynamic_grow_ids(
    ids: &[String],
    norm_lesson_val: bool,
    norm_lesson_hit: bool,
    norm_non_lesson: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        if norm_lesson_val
            && (id.starts_with("g_effect-lesson_add-") || id.starts_with("g_effect-lesson_reduce-"))
        {
            continue;
        }
        if norm_lesson_hit
            && (id.starts_with("g_effect-lesson_count_add-")
                || id.starts_with("g_effect-lesson_count_reduce-"))
        {
            continue;
        }
        if norm_non_lesson && is_mergeable_non_lesson_grow_id(id) {
            continue;
        }
        out.push(id.clone());
    }
    out.sort();
    out
}

impl CardSignature {
    fn matches(&self, other: &Self) -> bool {
        if self.id != other.id
            || self.upgrade_count != other.upgrade_count
            || self.customize_count != other.customize_count
            || self.customize_grow_effect_ids != other.customize_grow_effect_ids
            || self.is_move_effect_used_in_turn != other.is_move_effect_used_in_turn
        {
            return false;
        }
        if self.has_non_lesson_deltas
            && other.has_non_lesson_deltas
            && self.non_lesson_grow_deltas != other.non_lesson_grow_deltas
        {
            return false;
        }
        let norm_lesson_val =
            self.lesson_value_add != 0 && self.lesson_value_add == other.lesson_value_add;
        let norm_lesson_hit =
            self.lesson_hit_add != 0 && self.lesson_hit_add == other.lesson_hit_add;
        let norm_non_lesson = self.has_non_lesson_deltas
            && other.has_non_lesson_deltas
            && self.non_lesson_grow_deltas == other.non_lesson_grow_deltas;
        let dyn_match = if self.dynamic_grow_effect_ids == other.dynamic_grow_effect_ids {
            true
        } else if norm_lesson_val || norm_lesson_hit || norm_non_lesson {
            normalize_dynamic_grow_ids(
                &self.dynamic_grow_effect_ids,
                norm_lesson_val,
                norm_lesson_hit,
                norm_non_lesson,
            ) == normalize_dynamic_grow_ids(
                &other.dynamic_grow_effect_ids,
                norm_lesson_val,
                norm_lesson_hit,
                norm_non_lesson,
            )
        } else {
            false
        };
        if !dyn_match {
            return false;
        }
        let has_dyn = !self.dynamic_grow_effect_ids.is_empty();
        let lesson_val_ok = self.lesson_value_add == other.lesson_value_add
            || (has_dyn && (self.lesson_value_add == 0 || other.lesson_value_add == 0));
        let lesson_hit_ok = self.lesson_hit_add == other.lesson_hit_add
            || (has_dyn && (self.lesson_hit_add == 0 || other.lesson_hit_add == 0));
        lesson_val_ok && lesson_hit_ok
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct CardIdentity {
    guid: Option<String>,
    sig: CardSignature,
}

impl CardIdentity {
    fn from_open_card(c: &OpenCard) -> Self {
        let mut customize_grow_effect_ids = c.customize_grow_effect_ids.clone();
        customize_grow_effect_ids.sort();
        let mut dynamic_grow_effect_ids = if !c.dynamic_grow_effect_ids.is_empty() {
            c.dynamic_grow_effect_ids.clone()
        } else {
            c.dynamic_grow_effects
                .iter()
                .filter(|g| !g.id.is_empty())
                .map(|g| g.id.clone())
                .collect()
        };
        dynamic_grow_effect_ids.sort();
        let mut lesson_value_add = c.lesson_value_add;
        let mut lesson_hit_add = c.lesson_hit_add;
        let derive_val = lesson_value_add == 0;
        let derive_hit = lesson_hit_add == 0;
        let has_non_lesson_deltas =
            !c.dynamic_grow_effects.is_empty() || c.dynamic_grow_effect_ids.is_empty();
        let mut non_lesson_acc = Vec::new();
        for g in &c.dynamic_grow_effects {
            let gt = short_grow_type(&g.effect_type);
            match gt {
                "LessonAdd" if derive_val => lesson_value_add += g.value,
                "LessonReduce" if derive_val => lesson_value_add -= g.value,
                "LessonCountAdd" if derive_hit => lesson_hit_add += g.value,
                "LessonCountReduce" if derive_hit => lesson_hit_add -= g.value,
                _ => {
                    if let Some((fam, sign)) = non_lesson_grow_family(gt) {
                        non_lesson_acc.push((fam, g.value * sign));
                    }
                }
            }
        }
        let non_lesson_grow_deltas = finalize_non_lesson_deltas(non_lesson_acc);
        Self {
            guid: c.guid.as_deref().filter(|g| !g.is_empty()).map(str::to_owned),
            sig: CardSignature {
                id: c.id.clone(),
                upgrade_count: c.upgrade_count,
                customize_count: c.customize_count,
                customize_grow_effect_ids,
                dynamic_grow_effect_ids,
                lesson_value_add,
                lesson_hit_add,
                has_non_lesson_deltas,
                non_lesson_grow_deltas,
                is_move_effect_used_in_turn: c.is_move_effect_used_in_turn,
            },
        }
    }

    fn from_engine_card(card: &crate::Card, current_turn: i32) -> Self {
        let mut customize_grow_effect_ids: Vec<String> = card
            .captured_ids()
            .unwrap_or(&[])
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        customize_grow_effect_ids.sort();
        let mut dynamic_grow_effect_ids: Vec<String> = card
            .visible_grow_ids()
            .map(str::to_owned)
            .collect();
        dynamic_grow_effect_ids.sort();
        let mut extra_lesson_val = 0i32;
        let mut extra_lesson_hit = 0i32;
        let mut non_lesson_acc = Vec::new();
        for m in card.added_grows() {
            let gt = short_grow_type(s(&m["growType"]));
            let val = n(&m["value"]);
            if let Some((fam, sign)) = non_lesson_grow_family(gt) {
                non_lesson_acc.push((fam, val * sign));
            }
            if b(&m["_fromDynamic"]) {
                continue;
            }
            match gt {
                "LessonAdd" => extra_lesson_val += val,
                "LessonReduce" => extra_lesson_val -= val,
                "LessonCountAdd" => extra_lesson_hit += val,
                "LessonCountReduce" => extra_lesson_hit -= val,
                _ => {}
            }
        }
        let non_lesson_grow_deltas = finalize_non_lesson_deltas(non_lesson_acc);
        Self {
            guid: card.guid_str().filter(|g| !g.is_empty()).map(str::to_owned),
            sig: CardSignature {
                id: card.id().to_string(),
                upgrade_count: card.upgrade_count(),
                customize_count: card.customize_count(),
                customize_grow_effect_ids,
                dynamic_grow_effect_ids,
                lesson_value_add: card.lesson_value_add() + extra_lesson_val,
                lesson_hit_add: card.lesson_hit_add() + extra_lesson_hit,
                has_non_lesson_deltas: true,
                non_lesson_grow_deltas,
                is_move_effect_used_in_turn: card.move_effect_used_turn() == Some(current_turn as i64),
            },
        }
    }

    fn from_cell(cell: &Cell, current_turn: i32) -> Self {
        let guid = cell["guid"].as_str().filter(|g| !g.is_empty()).map(str::to_owned);
        let mut customize_grow_effect_ids: Vec<String> = cell["customizeGrowEffectIds"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        customize_grow_effect_ids.sort();
        let mut dynamic_grow_effect_ids: Vec<String> =
            if let Some(vis) = cell["visibleGrowIds"].as_array() {
                vis.iter()
                    .filter_map(|v| v.as_str().filter(|id| !id.is_empty()).map(str::to_owned))
                    .collect()
            } else {
                let mut ids: Vec<String> = cell["dynamicGrowEffectIds"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().filter(|id| !id.is_empty()).map(str::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                if let Some(added) = cell["addedGrows"].as_array() {
                    for m in added {
                        if b(&m["_fromDynamic"]) {
                            continue;
                        }
                        if let Some(gid) = m["growEffectId"].as_str().filter(|id| !id.is_empty()) {
                            ids.push(gid.to_owned());
                        }
                    }
                }
                ids
            };
        dynamic_grow_effect_ids.sort();
        let mut extra_lesson_val = 0i32;
        let mut extra_lesson_hit = 0i32;
        let mut non_lesson_acc = Vec::new();
        if let Some(added) = cell["addedGrows"].as_array() {
            for m in added {
                let gt = short_grow_type(s(&m["growType"]));
                let val = n(&m["value"]);
                if let Some((fam, sign)) = non_lesson_grow_family(gt) {
                    non_lesson_acc.push((fam, val * sign));
                }
                if b(&m["_fromDynamic"]) {
                    continue;
                }
                match gt {
                    "LessonAdd" => extra_lesson_val += val,
                    "LessonReduce" => extra_lesson_val -= val,
                    "LessonCountAdd" => extra_lesson_hit += val,
                    "LessonCountReduce" => extra_lesson_hit -= val,
                    _ => {}
                }
            }
        }
        let non_lesson_grow_deltas = finalize_non_lesson_deltas(non_lesson_acc);
        let is_move_effect_used_in_turn = cell["_moveEffectUsedTurn"]
            .as_i64()
            .is_some_and(|t| t == current_turn as i64);
        Self {
            guid,
            sig: CardSignature {
                id: s(&cell["id"]).to_string(),
                upgrade_count: n(&cell["upgradeCount"]),
                customize_count: n(&cell["customizeCount"]),
                customize_grow_effect_ids,
                dynamic_grow_effect_ids,
                lesson_value_add: n(&cell["lessonValueAdd"]) + extra_lesson_val,
                lesson_hit_add: n(&cell["lessonHitAdd"]) + extra_lesson_hit,
                has_non_lesson_deltas: true,
                non_lesson_grow_deltas,
                is_move_effect_used_in_turn,
            },
        }
    }

    fn matches(&self, other: &Self) -> bool {
        if let (Some(a), Some(b)) = (self.guid.as_deref(), other.guid.as_deref()) {
            if a != b {
                return false;
            }
        }
        self.sig.matches(&other.sig)
    }
}

#[derive(Clone, Debug)]
struct PlannedSelect {
    indices: Vec<usize>,
    selected_candidates: Vec<CardIdentity>,
}

#[derive(Clone, Debug)]
struct PlannedMove {
    expected_turn: i32,
    expected_rng: u32,
    expected_hand: Vec<(String, i32)>,
    expected_hand_identities: Vec<CardIdentity>,
    expected_score_now: i32,
    expected_score_parts_now: [i32; 3],
    expected_stamina_now: i32,
    expected_remaining_plays: i32,
    expected_conc: i32,
    expected_good_turns: i32,
    expected_excellent_turns: i32,
    expected_lesson_mult: i32,
    action_card_id: Option<String>,
    action_code: i32,
    drink_id: Option<String>,
    selects: VecDeque<PlannedSelect>,
}

#[derive(Debug)]
struct SplitSchedule {
    limit_turn: i32,
    targets: Vec<u8>,
}

impl SplitSchedule {
    fn matches(&self, snap: &OpenBoardSnapshot) -> bool {
        let start = snap.current_turn.max(1) as usize - 1;
        let end = self.targets.len().max(snap.turn_targets.len()).max(start + 1);
        self.limit_turn == snap.limit_turn
            && (start..end.min(snap.limit_turn.max(1) as usize)).all(|i| {
                self.targets.get(i).or_else(|| self.targets.last()) == Some(&snap.split_target(i))
            })
    }
}

/// Stateful full-information Open-GNRPA session: solves once for the entire remaining exam/lesson,
/// replays verified actions and secondary selections in 0ms, and replans on state drift,
/// objective changes or a larger search budget.
#[derive(Debug)]
pub struct OpenGnrpaSession {
    panic_deal: Option<PanicDeal>,
    plan: VecDeque<PlannedMove>,
    pending_selects: VecDeque<PlannedSelect>,
    expected_score: Option<i32>,
    expected_score_parts: Option<[i32; 3]>,
    split_schedule: Option<SplitSchedule>,
    expected_stamina: Option<i32>,
    target_score: Option<i32>,
    target_achieved: Option<bool>,
    drinks_used: i32,
    last_objective: Option<SearchObjective>,
    last_budget_ms: Option<u64>,
    last_has_drinks: Option<bool>,
}

impl Default for OpenGnrpaSession {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenGnrpaSession {
    pub fn new() -> Self {
        Self {
            panic_deal: None,
            plan: VecDeque::new(),
            pending_selects: VecDeque::new(),
            expected_score: None,
            expected_score_parts: None,
            split_schedule: None,
            expected_stamina: None,
            target_score: None,
            target_achieved: None,
            drinks_used: 0,
            last_objective: None,
            last_budget_ms: None,
            last_has_drinks: None,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Clear cached actions and pending selects (forces a fresh solve on next `step`).
    pub fn invalidate(&mut self) {
        self.plan.clear();
        self.pending_selects.clear();
        self.expected_score = None;
        self.expected_score_parts = None;
        self.split_schedule = None;
    }

    pub fn remaining_planned_moves(&self) -> usize {
        self.plan.len()
    }

    pub fn pending_select_count(&self) -> usize {
        self.pending_selects.len()
    }

    /// Inspect the next queued step's `(expected_turn, expected_hand)` without consuming it.
    pub fn peek_next_expected(&self) -> Option<(i32, &[(String, i32)])> {
        self.plan
            .front()
            .map(|m| (m.expected_turn, m.expected_hand.as_slice()))
    }

    /// Inspect the next queued step's `(expected_turn, expected_score_now, expected_stamina_now, expected_remaining_plays)`.
    pub fn peek_next_expected_state(&self) -> Option<(i32, i32, i32, i32)> {
        self.plan.front().map(|m| {
            (
                m.expected_turn,
                m.expected_score_now,
                m.expected_stamina_now,
                m.expected_remaining_plays,
            )
        })
    }

    /// Consume the next pre-planned card-selection modal choice in 0ms, if valid for
    /// `(n_cards, min_k, max_k)`. Returns `None` (and invalidates stale plan) when unplanned.
    pub fn step_select(
        &mut self,
        n_cards: usize,
        min_k: usize,
        max_k: usize,
    ) -> Option<OpenDecision> {
        let Some(planned) = self.pending_selects.pop_front() else {
            self.invalidate();
            return None;
        };
        let picked = planned.indices;
        let valid = picked.len() >= min_k && picked.len() <= max_k && {
            let mut seen = HashSet::with_capacity(picked.len());
            picked.iter().all(|&idx| idx < n_cards && seen.insert(idx))
        };
        if !valid {
            self.invalidate();
            return None;
        }
        Some(self.build_select_decision(picked))
    }

    /// Consume the next pre-planned card-selection modal choice, validating and remapping
    /// planned candidate identities (GUID first, then full gameplay signature) against the live
    /// `candidates` slice. Invalidates and returns `None` on mismatch.
    pub fn step_select_with_candidates(
        &mut self,
        candidates: &[OpenCard],
        min_k: usize,
        max_k: usize,
    ) -> Option<OpenDecision> {
        let Some(planned) = self.pending_selects.pop_front() else {
            self.invalidate();
            return None;
        };
        if planned.selected_candidates.is_empty() {
            // Fallback when candidate identities were not captured (e.g. non-card select):
            // validate bounds only.
            let picked = planned.indices;
            let valid = picked.len() >= min_k && picked.len() <= max_k && {
                let mut seen = HashSet::with_capacity(picked.len());
                picked.iter().all(|&idx| idx < candidates.len() && seen.insert(idx))
            };
            if !valid {
                self.invalidate();
                return None;
            }
            return Some(self.build_select_decision(picked));
        }
        let live_ids: Vec<CardIdentity> = candidates
            .iter()
            .map(CardIdentity::from_open_card)
            .collect();
        let mut used = vec![false; live_ids.len()];
        let mut remapped = vec![0usize; planned.selected_candidates.len()];
        // Match guided entries before unguided entries so an unguided copy cannot greedily
        // steal a guided copy's live slot.
        let order = planned
            .selected_candidates
            .iter()
            .enumerate()
            .filter(|(_, w)| w.guid.is_some())
            .chain(
                planned
                    .selected_candidates
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| w.guid.is_none()),
            );
        for (slot_idx, want) in order {
            // 1. Exact GUID match (with gameplay signature check) first.
            let found = if let Some(want_guid) = &want.guid {
                live_ids
                    .iter()
                    .enumerate()
                    .find(|(i, live)| {
                        !used[*i]
                            && live.guid.as_deref() == Some(want_guid.as_str())
                            && want.sig.matches(&live.sig)
                    })
                    .map(|(i, _)| i)
            } else {
                None
            }
            .or_else(|| {
                // 2. Fallback to full gameplay signature match when GUID is absent on either side.
                if want.guid.is_none() {
                    live_ids
                        .iter()
                        .enumerate()
                        .find(|(i, live)| !used[*i] && live.guid.is_none() && want.matches(live))
                        .map(|(i, _)| i)
                        .or_else(|| {
                            live_ids
                                .iter()
                                .enumerate()
                                .find(|(i, live)| !used[*i] && want.matches(live))
                                .map(|(i, _)| i)
                        })
                } else {
                    live_ids
                        .iter()
                        .enumerate()
                        .find(|(i, live)| !used[*i] && want.matches(live))
                        .map(|(i, _)| i)
                }
            });
            let Some(live_idx) = found else {
                self.invalidate();
                return None;
            };
            used[live_idx] = true;
            remapped[slot_idx] = live_idx;
        }
        if remapped.len() < min_k || remapped.len() > max_k {
            self.invalidate();
            return None;
        }
        Some(self.build_select_decision(remapped))
    }

    fn with_split_report(&self, mut raw: Value) -> Value {
        if let (Some(parts), Some(objective)) = (self.expected_score_parts, self.last_objective) {
            raw["expectedScoreParts"] = json!(parts);
            raw["splitDistancePermil"] = json!(objective.split_distance_permil(parts));
        }
        raw
    }

    fn build_select_decision(&self, indices: Vec<usize>) -> OpenDecision {
        let meta = json!({
            "mode": "plan-select",
            "planScore": self.expected_score,
            "expectedStamina": self.expected_stamina,
            "targetScore": self.target_score,
            "targetAchieved": self.target_achieved,
            "remainingPlannedMoves": self.plan.len(),
            "remainingSelects": self.pending_selects.len(),
        });
        OpenDecision {
            action: OpenAction::Select { indices },
            source: OpenDecisionSource::PlanSelect,
            expected_score: self.expected_score,
            expected_stamina: self.expected_stamina,
            target_score: self.target_score,
            target_achieved: self.target_achieved,
            drinks_used: self.drinks_used,
            elapsed_ms: 0.0,
            rollouts: 0,
            remaining_planned_moves: self.plan.len(),
            drift_reason: None,
            raw: self.with_split_report(meta),
        }
    }

    /// Return the next action for `snap`:
    /// - Replay matching plans in 0ms at the same or a smaller budget.
    /// - Raising the budget requests a fresh search, repricing the queued suffix on the new root.
    /// - On drift, solve from `snap` + `master` without trusting any cached score.
    pub fn step(
        &mut self,
        master: &Arc<Master>,
        snap: &OpenBoardSnapshot,
        opts: &SolveOptions,
    ) -> R<OpenDecision> {
        let mut drift_reason: Option<String> = None;
        let mut hand_drift = None;
        let mut incumbent = VecDeque::new();
        let has_drinks = snap.drinks.iter().any(|d| !d.id.is_empty());
        let split = matches!(opts.objective, SearchObjective::ScoreSplit { .. });
        if split {
            if let Err(err) = snap.validate_score_split() {
                self.invalidate();
                return Err(err);
            }
        }
        // Keep the original slot identities even on plan-cache hits. A replan
        // later in this turn can see a shorter hand and a different RNG state.
        if self.panic_deal.as_ref().is_some_and(|d| d.turn != snap.current_turn) {
            self.panic_deal = None;
        }
        if self.panic_deal.is_none() {
            self.panic_deal = PanicDeal::observe(snap);
        }

        if self.last_objective.is_some_and(|prev| prev != opts.objective) {
            drift_reason = Some("objective changed".into());
            self.invalidate();
        } else if self.split_schedule.as_ref().is_some_and(|schedule| !schedule.matches(snap)) {
            drift_reason = Some("score split turn targets changed".into());
            self.invalidate();
        } else if let Some(prev_has_drinks) = self.last_has_drinks {
            // Only replan on a genuine drink-policy change:
            // - Drinks newly appeared where previously absent/forbidden (`!prev && has_drinks`), OR
            // - Drinks disappeared while the cached plan still contains future Drink actions.
            // Do NOT invalidate when the plan itself naturally consumed the player's last drink!
            let plan_needs_drink = self.plan.iter().any(|m| m.action_code <= -2);
            if (!prev_has_drinks && has_drinks) || (prev_has_drinks && !has_drinks && plan_needs_drink) {
                drift_reason = Some("drink availability changed".into());
                self.invalidate();
            } else if prev_has_drinks && !has_drinks {
                self.last_has_drinks = Some(false);
            }
        }

        // The live game can pause before the simulator's automatic EndTurn.
        // Check the quote before either EndTurn shortcut, including when the
        // last card exhausted the plan. A fresh solve accounts for turn-end gains.
        if let Some(terminal) = self.expected_score_parts {
            let planned = self.plan.front().map_or(terminal, |next| next.expected_score_parts_now);
            let live = snap.score_parts();
            if live != planned {
                drift_reason = Some(format!("score_parts_drift (planned={planned:?} live={live:?})"));
                self.invalidate();
            }
        }

        // Fast-path: 0ms replay from cached optimal plan.
        if let Some(next) = self.plan.front() {
            // Auto-end turn bridge: the simulator has `autoEndTurn = true`, so after playing the
            // last card of turn T it immediately advances its queue to turn T+1. In the live game,
            // when drinks are held or no hand card is playable (Unity may leave `isTurnCardPlayEnd`
            // false until Turn End is pressed), the game pauses on turn T awaiting Turn End.
            // Emit EndTurn in 0ms WITHOUT popping or invalidating the cached T+1 plan!
            let all_hand_unplayable =
                !snap.hand.is_empty() && snap.hand.iter().all(|c| c.playable == Some(false));
            if (snap.is_turn_card_play_end || all_hand_unplayable)
                && next.expected_turn == snap.current_turn + 1
            {
                let meta = json!({
                    "mode": "plan-cache-end-turn",
                    "planScore": self.expected_score,
                    "expectedStamina": self.expected_stamina,
                    "targetScore": self.target_score,
                    "targetAchieved": self.target_achieved,
                    "drinksUsed": self.drinks_used,
                    "remainingPlannedMoves": self.plan.len(),
                });
                return Ok(OpenDecision {
                    action: OpenAction::EndTurn,
                    source: OpenDecisionSource::PlanCache,
                    expected_score: self.expected_score,
                    expected_stamina: self.expected_stamina,
                    target_score: self.target_score,
                    target_achieved: self.target_achieved,
                    drinks_used: self.drinks_used,
                    elapsed_ms: 0.0,
                    rollouts: 0,
                    remaining_planned_moves: self.plan.len(),
                    drift_reason: None,
                    raw: self.with_split_report(meta),
                });
            }

            let live_sig = snap.hand_signature();
            let live_identities: Vec<CardIdentity> = snap
                .hand
                .iter()
                .map(CardIdentity::from_open_card)
                .collect();
            let live_remaining_plays = snap.live_remaining_plays();
            let turn_ok = next.expected_turn == snap.current_turn;
            let score_ok = snap.score == next.expected_score_now;
            let stamina_ok = snap.stamina == next.expected_stamina_now;
            let plays_ok = live_remaining_plays == next.expected_remaining_plays;
            let exact_hand_ok = next.expected_hand_identities.len() == live_identities.len()
                && next
                    .expected_hand_identities
                    .iter()
                    .zip(live_identities.iter())
                    .all(|(p, l)| p.matches(l));
            let permuted_hand_ok = !exact_hand_ok
                && next.selects.is_empty()
                && same_hand_identity_multiset(&next.expected_hand_identities, &live_identities);
            let hand_ok = exact_hand_ok || permuted_hand_ok;
            if !turn_ok {
                drift_reason = Some(format!(
                    "turn mismatch (planned={} live={})",
                    next.expected_turn, snap.current_turn
                ));
            } else if !score_ok {
                drift_reason = Some(format!(
                    "score_drift (planned={} live={})",
                    next.expected_score_now, snap.score
                ));
            } else if !stamina_ok {
                drift_reason = Some(format!(
                    "stamina_drift (planned={} live={})",
                    next.expected_stamina_now, snap.stamina
                ));
            } else if !plays_ok {
                drift_reason = Some(format!(
                    "plays_drift (planned={} live={})",
                    next.expected_remaining_plays, live_remaining_plays
                ));
            } else if hand_ok && self.last_budget_ms.is_some_and(|ms| opts.budget_ms.max(10) > ms) {
                drift_reason = Some("search budget increased".into());
                if exact_hand_ok {
                    incumbent = std::mem::take(&mut self.plan);
                }
            } else if hand_ok {
                let resolved = if exact_hand_ok {
                    resolve_planned_action(next, snap)
                } else {
                    resolve_permuted_planned_action(next, snap, &live_identities)
                };
                if let Some(action) = resolved {
                    if is_action_playable_in_snapshot(&action, snap) {
                        let popped = self.plan.pop_front().unwrap();
                        self.pending_selects = popped.selects;
                        let score_diff = snap.score - popped.expected_score_now;
                        let stamina_diff = snap.stamina - popped.expected_stamina_now;
                        let meta = json!({
                            "mode": "plan-cache",
                            "planScore": self.expected_score,
                            "expectedStamina": self.expected_stamina,
                            "plannedScore": popped.expected_score_now,
                            "plannedStamina": popped.expected_stamina_now,
                            "scoreDiff": score_diff,
                            "staminaDiff": stamina_diff,
                            "plannedConc": popped.expected_conc,
                            "plannedGood": popped.expected_good_turns,
                            "plannedExcellent": popped.expected_excellent_turns,
                            "plannedLessonMult": popped.expected_lesson_mult,
                            "actionCardId": popped.action_card_id,
                            "targetScore": self.target_score,
                            "targetAchieved": self.target_achieved,
                            "drinksUsed": self.drinks_used,
                            "remainingPlannedMoves": self.plan.len(),
                        });
                        return Ok(OpenDecision {
                            action,
                            source: OpenDecisionSource::PlanCache,
                            expected_score: self.expected_score,
                            expected_stamina: self.expected_stamina,
                            target_score: self.target_score,
                            target_achieved: self.target_achieved,
                            drinks_used: self.drinks_used,
                            elapsed_ms: 0.0,
                            rollouts: 0,
                            remaining_planned_moves: self.plan.len(),
                            drift_reason: None,
                            raw: self.with_split_report(meta),
                        });
                    } else {
                        drift_reason = Some(format!("cached action {:?} not playable", action));
                    }
                } else {
                    drift_reason = Some(format!(
                        "ambiguous or missing target for cached move (action_code={} drink={:?})",
                        next.action_code, next.drink_id
                    ));
                }
            } else {
                let fmt_hand = |h: &[(String, i32)]| -> String {
                    h.iter()
                        .map(|(id, u)| format!("{id}+{u}"))
                        .collect::<Vec<_>>()
                        .join(",")
                };
                drift_reason = Some(format!(
                    "hand mismatch (planned=[{}] live=[{}])",
                    fmt_hand(&next.expected_hand),
                    fmt_hand(&live_sig),
                ));
                // Capture the old plan before invalidation. The new solve starts from
                // live state, so its own first move cannot explain this mismatch.
                hand_drift = Some(json!({
                    "planned": next.expected_hand_identities,
                    "live": live_identities,
                    "plannedRandomState": next.expected_rng,
                    "randomState": snap.random_state,
                    "stepType": snap.step_type,
                    "statusType": snap.status_type,
                    "turnTargets": snap.turn_targets,
                    "supportCards": snap.support_cards,
                    "turnUsedSupportCardIds": snap.turn_used_support_cards,
                    "supportUpgradeIds": snap.hand.iter().map(|c| &c.support_upgrade_ids).collect::<Vec<_>>(),
                    "growthProgress": snap.hand.iter().map(|c| &c.growth_progress).collect::<Vec<_>>(),
                    "deckCount": snap.deck.len(),
                    "graveCount": snap.grave.len(),
                }));
            }
            self.invalidate();
        } else {
            self.pending_selects.clear();
            // On the final turn after playing the last card, if our plan already finished and no
            // usable drinks remain, emit EndTurn in 0ms instead of replanning an already-over turn.
            if snap.is_turn_card_play_end
                && self.expected_score.is_some()
                && snap.current_turn >= snap.limit_turn
                && !snap.drinks.iter().any(|d| !d.id.is_empty() && d.can_use)
            {
                let meta = json!({
                    "mode": "plan-cache-final-end",
                    "planScore": self.expected_score,
                    "expectedStamina": self.expected_stamina,
                    "targetScore": self.target_score,
                    "targetAchieved": self.target_achieved,
                    "drinksUsed": self.drinks_used,
                    "remainingPlannedMoves": 0,
                });
                return Ok(OpenDecision {
                    action: OpenAction::EndTurn,
                    source: OpenDecisionSource::PlanCache,
                    expected_score: self.expected_score,
                    expected_stamina: self.expected_stamina,
                    target_score: self.target_score,
                    target_achieved: self.target_achieved,
                    drinks_used: self.drinks_used,
                    elapsed_ms: 0.0,
                    rollouts: 0,
                    remaining_planned_moves: 0,
                    drift_reason: None,
                    raw: self.with_split_report(meta),
                });
            }
        }

        // One-shot full-board solve.
        let t0 = Instant::now();
        let (board, drink_slot_map, cell) =
            solve_snapshot(master, snap, opts, incumbent, self.panic_deal.as_ref())?;
        let mut raw: Value = serde_json::to_value(&cell)
            .map_err(|e| format!("failed to serialize solve result: {e}"))?;
        let expected_score = raw
            .get("score")
            .and_then(Value::as_i64)
            .filter(|&v| v > i32::MIN as i64)
            .map(|v| v as i32);
        let actions_empty = raw
            .get("actions")
            .and_then(Value::as_array)
            .is_none_or(|a| a.is_empty());
        if expected_score.is_none() || actions_empty {
            self.invalidate();
            return Err("open search failed: no valid action sequence found".into());
        }
        let (mut plan, terminal_parts) = build_planned_queue(&board, &raw);
        let expected_score_parts = if split {
            if terminal_parts.is_none() {
                self.invalidate();
                return Err("open search failed: split route did not replay to its terminal score".into());
            }
            terminal_parts
        } else {
            None
        };
        let first_planned = plan.pop_front();

        let action = if let Some(ref fm) = first_planned {
            resolve_planned_action(fm, snap)
                .unwrap_or_else(|| decode_action_code(fm.action_code, &drink_slot_map))
        } else {
            let first_code = raw
                .get("actions")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_i64)
                .ok_or_else(|| {
                    self.invalidate();
                    "open search failed: missing first action".to_string()
                })? as i32;
            decode_action_code(first_code, &drink_slot_map)
        };

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let expected_stamina = raw
            .get("stamina")
            .and_then(Value::as_i64)
            .filter(|&v| v > i32::MIN as i64)
            .map(|v| v as i32);
        let target_score = opts.objective.target();
        let target_achieved = raw.get("targetAchieved").and_then(Value::as_bool);
        let drinks_used = raw.get("drinksUsed").and_then(Value::as_i64).unwrap_or(0) as i32;
        let rollouts = raw.get("rollouts").and_then(Value::as_u64).unwrap_or(0);

        if let (Some(obj), Some(ref fm)) = (raw.as_object_mut(), &first_planned) {
            obj.insert("plannedScore".into(), Value::from(fm.expected_score_now));
            obj.insert("plannedStamina".into(), Value::from(fm.expected_stamina_now));
            obj.insert("scoreDiff".into(), Value::from(snap.score - fm.expected_score_now));
            obj.insert("staminaDiff".into(), Value::from(snap.stamina - fm.expected_stamina_now));
            obj.insert("plannedConc".into(), Value::from(fm.expected_conc));
            obj.insert("plannedGood".into(), Value::from(fm.expected_good_turns));
            obj.insert("plannedExcellent".into(), Value::from(fm.expected_excellent_turns));
            obj.insert("plannedLessonMult".into(), Value::from(fm.expected_lesson_mult));
            if let Some(ref cid) = fm.action_card_id {
                obj.insert("actionCardId".into(), Value::String(cid.clone()));
            }
        }

        let source = if let Some(ref reason) = drift_reason {
            if let Some(obj) = raw.as_object_mut() {
                obj.insert("driftReason".into(), Value::String(reason.clone()));
                if let Some(details) = hand_drift {
                    obj.insert("handDrift".into(), details);
                }
            }
            OpenDecisionSource::PlanReplan
        } else {
            OpenDecisionSource::PlanSolve
        };

        self.plan = plan;
        self.pending_selects = first_planned.map(|fm| fm.selects).unwrap_or_default();
        self.expected_score = expected_score;
        self.expected_score_parts = expected_score_parts;
        self.split_schedule = split.then(|| SplitSchedule {
            limit_turn: snap.limit_turn,
            targets: (0..snap.turn_targets.len().max(1)).map(|i| snap.split_target(i)).collect(),
        });
        self.expected_stamina = expected_stamina;
        self.target_score = target_score;
        self.target_achieved = target_achieved;
        self.drinks_used = drinks_used;
        self.last_objective = Some(opts.objective);
        self.last_budget_ms = Some(opts.budget_ms.max(10));
        self.last_has_drinks = Some(has_drinks);

        Ok(OpenDecision {
            action,
            source,
            expected_score,
            expected_stamina,
            target_score,
            target_achieved,
            drinks_used,
            elapsed_ms,
            rollouts,
            remaining_planned_moves: self.plan.len(),
            drift_reason,
            raw: self.with_split_report(raw),
        })
    }
}

/// Stateless helper: hydrate `Engine` from `snap` + `master` and run one-shot open-info GNRPA.
pub fn solve_open_snapshot(
    master: &Arc<Master>,
    snap: &OpenBoardSnapshot,
    opts: &SolveOptions,
) -> R<(Engine, Vec<usize>, Cell)> {
    if matches!(opts.objective, SearchObjective::ScoreSplit { .. }) {
        snap.validate_score_split()?;
    }
    solve_snapshot(master, snap, opts, VecDeque::new(), PanicDeal::observe(snap).as_ref())
}

fn solve_snapshot(
    master: &Arc<Master>,
    snap: &OpenBoardSnapshot,
    opts: &SolveOptions,
    incumbent: VecDeque<PlannedMove>,
    deal: Option<&PanicDeal>,
) -> R<(Engine, Vec<usize>, Cell)> {
    let (board, drink_slot_map) = snap.build_engine_with_deal(master, deal)?;
    if board.is_finished() {
        return Err("exam already finished".into());
    }
    let root_filter = snap.build_root_filter(&drink_slot_map);
    let root = crate::sim::FastEngine::try_from_engine_diag(&board)?;
    let commands = incumbent
        .into_iter()
        .map(|m| {
            // Hydration can compact drink slots after an earlier charge was consumed.
            let action = if let Some(id) = m.drink_id {
                let slot = drink_slot_map.iter().position(|&i| snap.drinks[i].id == id)?;
                -2 - slot as i32
            } else {
                m.action_code
            };
            Some(RecordedCommand {
                action,
                selects: m.selects.into_iter().map(|s| s.indices).collect(),
            })
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default();
    let cell = super::solve_open_sim(&root, *opts, Some(&root_filter), commands);
    if let Some(error) = cell["error"].as_str() {
        return Err(error.to_owned());
    }
    Ok((board, drink_slot_map, cell))
}

#[derive(Debug)]
struct PanicDeal {
    turn: i32,
    after: u32,
    slots: Vec<Option<String>>,
}

impl PanicDeal {
    fn observe(snap: &OpenBoardSnapshot) -> Option<Self> {
        // Opening cards are dealt before the first turn-start enchant.
        if snap.current_turn <= 1 || snap.turn_card_play_count != 0 || snap.is_turn_card_play_end
            || !snap.status_effects.iter().any(|s| {
                short_enum(s["type"].as_str().unwrap_or("")) == "Panic"
            })
        {
            return None;
        }
        Some(Self {
            turn: snap.current_turn,
            after: snap.random_state,
            slots: snap.hand.iter().map(|c| c.guid.clone()).collect(),
        })
    }

    fn restore(&self, engine: &mut Engine, snap: &OpenBoardSnapshot) -> R {
        let candidates = &engine.config.settings.panic_stamina;
        if candidates.is_empty() {
            return Err("ExamPanic missing produceExamPanicStaminaCandidates".into());
        }
        let costs = crate::sim::exec::panic_deal_costs(self.after, self.slots.len(), candidates);
        if engine.pools.hand.len() != snap.hand.len() {
            return Err("ExamPanic hand changed during hydration".into());
        }
        let original = snap.turn_card_play_count == 0 && self.after == snap.random_state
            && snap.hand.iter().map(|c| &c.guid).eq(&self.slots);
        for (i, card) in snap.hand.iter().enumerate() {
            let slot = if original {
                i
            } else if let Some(guid) = card.guid.as_deref().filter(|g| !g.is_empty()) {
                let Some(slot) = self.slots.iter().position(|s| s.as_deref() == Some(guid)) else {
                    continue; // drawn after the initial deal
                };
                slot
            } else {
                continue;
            };
            let handle = u16::try_from(engine.pools.hand[i]).map_err(|_| "ExamPanic card handle overflow")?;
            engine.panic_costs.push((handle, costs[slot]));
        }
        Ok(())
    }
}

impl OpenBoardSnapshot {
    fn score_parts(&self) -> [i32; 3] {
        [self.score_vocal, self.score_dance, self.score_visual]
    }

    fn resolved_target<'a>(&self, target: &'a str) -> &'a str {
        if self.is_lesson() && !self.step_type.contains("Audition")
            && (target.is_empty() || target.eq_ignore_ascii_case("unknown"))
        {
            return infer_lesson_attr(&self.step_type, &self.status_type).unwrap_or(target);
        }
        target
    }

    fn split_target(&self, index: usize) -> u8 {
        let target = self.turn_targets.get(index).or_else(|| self.turn_targets.last());
        attr_code(self.resolved_target(target.map_or("", String::as_str)))
    }

    /// Check the live total before hydration can replace it with the sum of
    /// captured parts. Extra turns inherit the final scheduled attribute.
    pub fn validate_score_split(&self) -> R {
        validate_score_parts(self.score, self.score_parts())?;
        let start = self.current_turn.max(1) as usize - 1;
        let end = self.turn_targets.len().max(start + 1).min(self.limit_turn.max(1) as usize);
        for i in start..end {
            if self.split_target(i) == 0 {
                return Err(format!("score split requires a known attribute for turn {}", i + 1));
            }
        }
        Ok(())
    }

    pub fn hand_signature(&self) -> Vec<(String, i32)> {
        self.hand
            .iter()
            .map(|c| (c.id.clone(), c.upgrade_count))
            .collect()
    }

    pub fn is_lesson(&self) -> bool {
        self.vocal_bonus_permil == 0
            && self.dance_bonus_permil == 0
            && self.visual_bonus_permil == 0
    }

    pub fn live_remaining_plays(&self) -> i32 {
        if self.is_turn_card_play_end {
            0
        } else {
            1 + self.playable_value_add_count.max(0)
        }
    }

    /// Build a live root-move filter restricting root moves to playable hand cards, usable drinks,
    /// and `EndTurn` (`-1`).
    pub fn build_root_filter(&self, drink_slot_map: &[usize]) -> Vec<i32> {
        let mut codes = Vec::new();
        if !self.is_turn_card_play_end {
            for (i, c) in self.hand.iter().enumerate() {
                if c.playable != Some(false) {
                    codes.push(i as i32);
                }
            }
        }
        for (eng_idx, &live_slot) in drink_slot_map.iter().enumerate() {
            if self
                .drinks
                .get(live_slot)
                .map(|d| d.can_use)
                .unwrap_or(true)
            {
                codes.push(-2 - eng_idx as i32);
            }
        }
        codes.push(-1);
        codes
    }

    /// Hydrate an exact deterministic [`Engine`] from this snapshot using `master`, also returning
    /// `drink_slot_map[engine_drink_idx] -> live_drink_slot_idx` (accounting for engine drink merging).
    pub fn build_engine(&self, master: &Arc<Master>) -> R<(Engine, Vec<usize>)> {
        self.build_engine_with_deal(master, PanicDeal::observe(self).as_ref())
    }

    fn build_engine_with_deal(&self, master: &Arc<Master>, deal: Option<&PanicDeal>) -> R<(Engine, Vec<usize>)> {
        let (board_json, drink_slot_map) = self.to_board_json(master);
        let bytes = serde_json::to_vec(&board_json)
            .map_err(|e| format!("failed to serialize board json: {e}"))?;
        let mut engine = Engine::from_json(Arc::clone(master), &bytes)?;
        if let Some(deal) = deal.filter(|_| engine.has("panic")) {
            deal.restore(&mut engine, self)?;
        }
        let live_plays = if self.is_turn_card_play_end {
            self.turn_card_play_count.max(engine.play_per_turn)
        } else {
            self.turn_card_play_count.max(0)
        };
        if live_plays > 0 || self.is_turn_card_play_end {
            engine.play_count = live_plays;
            // Unity consumes `playableValueAdd` extra plays BEFORE the base play, and sets
            // `isTurnCardPlayEnd = true` once the base play is exhausted. So while
            // `!is_turn_card_play_end`, the base play is still unspent (`base_plays_spent = 0`),
            // giving `remaining_plays = play_per_turn + playable_value_add_count`.
            engine.base_plays_spent = if self.is_turn_card_play_end {
                engine.play_per_turn
            } else {
                0
            };
            engine.sim = None;
            engine.prepare_wire_sim();
        }
        Ok((engine, drink_slot_map))
    }

    /// Construct the JSON document consumed by [`Engine::from_json`].
    pub fn to_board_json(&self, master: &Master) -> (Value, Vec<usize>) {
        let setting_id = if self.setting_id.is_empty() {
            "p_exam_setting-1"
        } else {
            self.setting_id.as_str()
        };
        let setting_row = master.row("ExamSetting", setting_id);
        let mut rules_map = Map::new();
        let mut draw_per_turn = 3i32;
        let mut turn_end_rec = 2i32;
        let mut hand_limit = 5i32;
        if !setting_row.is_null() {
            if let Some(fields) = setting_row.as_object() {
                for (k, v) in fields.iter() {
                    if let Cell::Number(num) = v {
                        if let Some(i) = num.as_i64() {
                            rules_map.insert(k.to_owned(), Value::from(i));
                        } else if let Some(f) = num.as_f64() {
                            rules_map.insert(k.to_owned(), Value::from(f));
                        }
                    } else if let Cell::Bool(bv) = v {
                        rules_map.insert(k.to_owned(), Value::Bool(*bv));
                    } else if k == "produceExamPanicStaminaCandidates" {
                        rules_map.insert(k.to_owned(), json!(v));
                    }
                }
            }
            let d = n(&setting_row["turnStartDistribute"]);
            if d > 0 {
                draw_per_turn = d;
            }
            if !setting_row["examTurnEndRecoveryStamina"].is_null() {
                turn_end_rec = n(&setting_row["examTurnEndRecoveryStamina"]);
            }
            let hl = n(&setting_row["handLimit"]);
            if hl > 0 {
                hand_limit = hl;
            }
        }

        let turn = self.current_turn.max(1);
        let limit = self.limit_turn.max(1);
        let limit_border = self.limit_border.max(0);
        let is_lesson = self.is_lesson();
        let (b_vo, b_da, b_vi) = if is_lesson {
            (1000, 1000, 1000)
        } else {
            (
                self.vocal_bonus_permil.max(1000),
                self.dance_bonus_permil.max(1000),
                self.visual_bonus_permil.max(1000),
            )
        };

        // A lesson may expose a non-empty schedule of Unknown placeholders.
        // Attribute 0 skips filtered supports entirely, including their RNG draws.
        let turn_targets = if self.turn_targets.is_empty() {
            let attr = infer_lesson_attr(&self.step_type, &self.status_type);
            vec![attr.unwrap_or("vocal"); limit as usize]
        } else {
            self.turn_targets.iter().map(|target| self.resolved_target(target)).collect()
        };
        let turn_permils: Vec<i32> = turn_targets
            .iter()
            .map(|&t| match t {
                "vocal" => b_vo,
                "dance" => b_da,
                "visual" => b_vi,
                _ => 1000,
            })
            .collect();

        let hand: Vec<Value> = self.hand.iter().map(|c| card_to_engine_json(c, turn, master)).collect();
        let deck: Vec<Value> = self.deck.iter().map(|c| card_to_engine_json(c, turn, master)).collect();
        let grave: Vec<Value> = self.grave.iter().map(|c| card_to_engine_json(c, turn, master)).collect();
        let lost: Vec<Value> = self.lost.iter().map(|c| card_to_engine_json(c, turn, master)).collect();
        let hold: Vec<Value> = self.hold.iter().map(|c| card_to_engine_json(c, turn, master)).collect();

        // Engine merges identical drink IDs into a single entry with `uses += 1`; track first live slot per ID.
        let mut drinks: Vec<Value> = Vec::new();
        let mut unique_drink_ids: Vec<&str> = Vec::new();
        let mut drink_slot_map: Vec<usize> = Vec::new();
        for (slot, d) in self.drinks.iter().enumerate() {
            if d.id.is_empty() {
                continue;
            }
            drinks.push(json!(d.id));
            if let Some(pos) = unique_drink_ids.iter().position(|&u| u == d.id.as_str()) {
                if d.can_use && !self.drinks[drink_slot_map[pos]].can_use {
                    drink_slot_map[pos] = slot;
                }
            } else {
                unique_drink_ids.push(d.id.as_str());
                drink_slot_map.push(slot);
            }
        }

        // Resolve P-item passives via Master (skipping exhausted items and preserving remaining uses).
        let mut items: Vec<Value> = Vec::new();
        for it in &self.items {
            if it.id.is_empty() {
                continue;
            }
            if it.fire_limit > 0 && it.fire_count >= it.fire_limit {
                continue;
            }
            let remaining_uses = (it.fire_limit > 0 && it.fire_count > 0)
                .then(|| (it.fire_limit - it.fire_count).max(0));
            let effs: Vec<Value> = master
                .item_effects(&it.id)
                .iter()
                .filter(|e| s(&e["effectType"]).ends_with("ExamStatusEnchant"))
                .filter_map(|e| {
                    let eid = s(&e["produceExamStatusEnchantId"]);
                    if eid.is_empty() {
                        return None;
                    }
                    let mut entry = json!({ "id": eid });
                    if let Some(rem) = remaining_uses {
                        entry
                            .as_object_mut()
                            .unwrap()
                            .insert("uses".into(), Value::from(rem));
                    }
                    Some(entry)
                })
                .collect();
            if !effs.is_empty() {
                items.push(json!({ "id": it.id, "effects": effs }));
            }
        }

        // Resolve support-card upgrade triggers (prefer live ExamSupportCardData fields, fallback to Master).
        let support_cards: Vec<Value> = self
            .support_cards
            .iter()
            .filter(|sc| !sc.support_card_id.is_empty())
            .map(|sc| {
                let row = master.row("SupportCard", &sc.support_card_id);
                let search_id = sc
                    .card_search_id
                    .as_deref()
                    .filter(|x| !x.is_empty())
                    .or_else(|| {
                        (!row.is_null())
                            .then(|| s(&row["upgradeProduceCardSearchId"]))
                            .filter(|x| !x.is_empty())
                    });
                let normalize_param = |raw: &str| -> Option<String> {
                    let s = raw
                        .strip_prefix("ProduceParameterType_")
                        .unwrap_or(raw)
                        .to_ascii_lowercase();
                    (!s.is_empty() && s != "unknown" && s != "none").then_some(s)
                };
                let filter = sc
                    .filter_parameter_type
                    .as_deref()
                    .and_then(normalize_param)
                    .or_else(|| {
                        (!row.is_null())
                            .then(|| s(&row["produceCardUpgradeLessonParameterType"]))
                            .and_then(normalize_param)
                    });
                json!({
                    "supportCardId": sc.support_card_id,
                    "produceCardUpgradePermil": sc.permil,
                    "cardSearchId": search_id,
                    "filterParameterType": filter,
                })
            })
            .collect();

        let has_enthusiastic_se = self.status_effects.iter().any(|se| {
            se.get("className")
                .and_then(Value::as_str)
                .map(|c| c == "EnthusiasticStatusEffect")
                .unwrap_or(false)
        });

        let mut pre_statuses = Vec::new();
        let push_s = |dst: &mut Vec<Value>, val: i32, kind: &str, turns: i32| {
            if val > 0 {
                dst.push(json!({ "kind": kind, "value": val, "turns": turns }));
            }
        };
        push_s(&mut pre_statuses, self.status_values.lesson_buff, "concentration", 999);
        push_s(&mut pre_statuses, self.status_values.review, "review", 999);
        push_s(&mut pre_statuses, self.status_values.aggressive, "enthusiastic", 999);
        // Only fall back to preStatuses for `zeal` when `statusEffects` does not already carry
        // the exact finite-duration `EnthusiasticStatusEffect` entry.
        if !has_enthusiastic_se {
            push_s(&mut pre_statuses, self.status_values.enthusiastic, "zeal", 999);
        }
        // `engine-core` computes remaining_plays = (play_per_turn - base_plays_spent) + playableValueAdd.
        // In Unity, `GetPlayableValueAddCount()` is the CURRENT remaining extra-play charges (it
        // decrements as extra plays are consumed before the final base play), and
        // `isTurnCardPlayEnd` becomes true only once all plays (extra + base) are exhausted.
        let extra_add = if self.is_turn_card_play_end {
            0
        } else {
            self.playable_value_add_count.max(0)
        };
        if extra_add > 0 {
            let mut st = json!({
                "kind": "playableValueAdd",
                "value": extra_add,
                "turns": 1,
            });
            let is_passing_turn_start = self.status_effects.iter().find_map(|se| {
                let is_pva = se
                    .get("className")
                    .and_then(Value::as_str)
                    .is_some_and(|c| c == "PlayableValueAddStatusEffect")
                    || se
                        .get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|t| t.ends_with("PlayableValueAdd"));
                if is_pva {
                    se.get("isPassingTurnStart").and_then(Value::as_bool)
                } else {
                    None
                }
            });
            let granted_this_turn = match is_passing_turn_start {
                Some(passing) => !passing,
                None => self.turn_card_play_count > 0,
            };
            if granted_this_turn {
                st.as_object_mut()
                    .unwrap()
                    .insert("grantedTurn".into(), Value::from(turn));
            }
            pre_statuses.push(st);
        }

        let plan_type = if self.plan_type.is_empty() || self.plan_type == "Unknown" {
            Value::Null
        } else {
            Value::String(
                self.plan_type
                    .strip_prefix("ProducePlanType_")
                    .unwrap_or(&self.plan_type)
                    .to_string(),
            )
        };

        let rng_state = self.random_state.max(1);
        let max_stamina = self.max_stamina.max(self.stamina).max(1);
        let stance_ty = map_stance_type_num(&self.stance_type);
        let stance_step = self.stance_step.max(1);
        let stance_json = json!({ "type": stance_ty, "step": stance_step });
        let stance_counts_json = json!({
            "total": self.stance_change_count,
            "concentration": self.stance_concentration_count,
            "preservation": self.stance_preservation_count,
            "fullPower": self.stance_full_power_count,
        });

        let mut capture = json!({
            "currentTurn": turn,
            "stamina": self.stamina,
            "maxStamina": max_stamina,
            "block": self.block,
            "judgeParameter": self.score,
            "fullPowerPoint": self.full_power_point,
            "fullPowerPointSum": self.full_power_point_sum.max(self.full_power_point),
            "stance": stance_json,
            "stanceChangeCount": stance_counts_json,
            "totalConsumeStamina": self.total_consume_stamina.max(0),
            "pools": {
                "hand": hand,
                "deck": deck,
                "grave": grave,
                "lost": lost,
                "hold": hold,
            },
        });
        if self.score_vocal > 0 || self.score_dance > 0 || self.score_visual > 0 {
            let obj = capture.as_object_mut().unwrap();
            obj.insert("judgeParameterVocal".into(), Value::from(self.score_vocal));
            obj.insert("judgeParameterDance".into(), Value::from(self.score_dance));
            obj.insert("judgeParameterVisual".into(), Value::from(self.score_visual));
        }

        let turn_gimmicks = build_turn_gimmicks(master, self, is_lesson);

        let has_native_triggers = self.status_effects.iter().any(|se| {
            se.get("triggerId")
                .and_then(Value::as_str)
                .map(|x| !x.is_empty())
                .unwrap_or(false)
                || se
                    .get("className")
                    .and_then(Value::as_str)
                    .map(|c| c == "TriggerEffectStatusEffect")
                    .unwrap_or(false)
        });

        let mut board_json = json!({
            "planType": plan_type,
            "rules": Value::Object(rules_map),
            "randomState": rng_state,
            "limitTurn": limit,
            "limitBorder": limit_border,
            "drawPerTurn": draw_per_turn,
            "playPerTurn": 1,
            "turnEndStaminaRecovery": turn_end_rec,
            "handLimit": hand_limit,
            "stamina": self.stamina,
            "maxStamina": max_stamina,
            "totalConsumeStamina": self.total_consume_stamina.max(0),
            "stance": stance_json,
            "stanceChangeCount": stance_counts_json,
            "parameter": {
                "vocal": self.vocal_config_parameter,
                "dance": self.dance_config_parameter,
                "visual": self.visual_config_parameter,
            },
            "drinks": drinks,
            "items": items,
            "supportCards": support_cards,
            "initialUsedSupportCards": self.turn_used_support_cards,
            "preStatuses": pre_statuses,
            "turnTargets": turn_targets,
            "extendLastTurnTarget": true,
            "turnPermils": turn_permils,
            "turnGimmicks": turn_gimmicks,
            "attributePermils": { "vocal": b_vo, "dance": b_da, "visual": b_vi },
            "startTurn": turn,
            "skipInitialTurnStart": true,
            "capture": capture,
            "strict": false,
        });
        if self.status_effects_captured || has_native_triggers {
            board_json
                .as_object_mut()
                .unwrap()
                .insert("statusEffects".into(), Value::Array(self.status_effects.clone()));
        } else {
            let baseline_statuses = build_baseline_statuses(&self.status_effects);
            board_json.as_object_mut().unwrap().insert(
                "baseline".into(),
                json!({ "Statuses": baseline_statuses }),
            );
        }

        (board_json, drink_slot_map)
    }
}

fn card_to_engine_json(c: &OpenCard, current_turn: i32, master: &Master) -> Value {
    let dynamic_ids: Vec<String> = if !c.dynamic_grow_effect_ids.is_empty() {
        c.dynamic_grow_effect_ids.clone()
    } else {
        c.dynamic_grow_effects
            .iter()
            .filter(|g| !g.id.is_empty())
            .map(|g| g.id.clone())
            .collect()
    };
    let mut lesson_val = c.lesson_value_add;
    let mut lesson_hit = c.lesson_hit_add;
    let mut has_explicit_lesson_val = lesson_val != 0;
    let mut has_explicit_lesson_hit = lesson_hit != 0;
    let mut added_grows: Vec<Value> = Vec::new();

    if !c.dynamic_grow_effects.is_empty() {
        let had_lesson_val = lesson_val != 0;
        let had_lesson_hit = lesson_hit != 0;
        for g in &c.dynamic_grow_effects {
            let master_row = if !g.id.is_empty() {
                master.grow(&g.id)
            } else {
                &Cell::Null
            };
            let grow_type = if !g.effect_type.is_empty() {
                g.effect_type.as_str()
            } else if !master_row.is_null() {
                s(&master_row["growType"])
            } else {
                ""
            };
            if grow_type.is_empty() {
                continue;
            }
            let gt_short = short_grow_type(grow_type);
            let eff_val = if g.value != 0 || master_row.is_null() || !g.effect_type.is_empty() {
                g.value
            } else {
                n(&master_row["value"])
            };
            if gt_short == "LessonAdd" {
                if !had_lesson_val {
                    lesson_val += eff_val;
                }
                has_explicit_lesson_val = true;
                continue;
            }
            if gt_short == "LessonReduce" {
                if !had_lesson_val {
                    lesson_val -= eff_val;
                }
                has_explicit_lesson_val = true;
                continue;
            }
            if gt_short == "LessonCountAdd" {
                if !had_lesson_hit {
                    lesson_hit += eff_val;
                }
                has_explicit_lesson_hit = true;
                continue;
            }
            if gt_short == "LessonCountReduce" {
                if !had_lesson_hit {
                    lesson_hit -= eff_val;
                }
                has_explicit_lesson_hit = true;
                continue;
            }
            let mut entry = if !master_row.is_null() {
                serde_json::to_value(master_row).unwrap_or_else(|_| json!({}))
            } else {
                json!({})
            };
            if let Some(map) = entry.as_object_mut() {
                if !g.id.is_empty() {
                    map.insert("growEffectId".into(), Value::String(g.id.clone()));
                }
                map.insert("growType".into(), Value::String(grow_type.to_string()));
                map.insert("value".into(), Value::from(eff_val));
                map.insert("_fromDynamic".into(), Value::Bool(true));
            }
            added_grows.push(entry);
        }
    } else if !c.dynamic_grow_effect_ids.is_empty() {
        for gid in &c.dynamic_grow_effect_ids {
            let master_row = master.grow(gid);
            if master_row.is_null() {
                continue;
            }
            let gt_short = short_grow_type(s(&master_row["growType"]));
            if matches!(
                gt_short,
                "LessonAdd" | "LessonReduce" | "LessonCountAdd" | "LessonCountReduce"
            ) {
                continue;
            }
            let mut entry = serde_json::to_value(master_row).unwrap_or_else(|_| json!({}));
            if let Some(map) = entry.as_object_mut() {
                map.insert("_fromDynamic".into(), Value::Bool(true));
            }
            added_grows.push(entry);
        }
    }

    let mut obj = json!({
        "id": c.id,
        "name": c.name.as_deref().unwrap_or(&c.id),
        "upgradeCount": c.upgrade_count,
        "customizeCount": c.customize_count,
        "customizeGrowEffectIds": c.customize_grow_effect_ids,
        "dynamicGrowEffectIds": dynamic_ids,
        "fixedDeckOrder": c.fixed_deck_order,
    });
    let m = obj.as_object_mut().unwrap();
    if !added_grows.is_empty() {
        m.insert("addedGrows".into(), Value::Array(added_grows));
    }
    if let Some(guid) = &c.guid {
        if !guid.is_empty() {
            m.insert("guid".into(), Value::String(guid.clone()));
        }
    }
    if let Some(base_up) = c.base_upgrade_count {
        m.insert("baseUpgradeCount".into(), Value::from(base_up));
    }
    if c.effect_upgrade_levels > 0 {
        m.insert(
            "effectUpgradeLevels".into(),
            Value::from(c.effect_upgrade_levels),
        );
        m.insert("upgradedInExam".into(), Value::Bool(true));
    }
    if c.is_move_effect_used_in_turn {
        m.insert("_moveEffectUsedTurn".into(), Value::from(current_turn));
    }
    if !c.support_upgrade_ids.is_empty() {
        m.insert("supportUpgradeIds".into(), json!(c.support_upgrade_ids));
    }
    if let Some(progress) = &c.growth_progress {
        m.insert("growthProgress".into(), json!(progress));
    }
    if has_explicit_lesson_val {
        m.insert("lessonValueAdd".into(), Value::from(lesson_val));
    }
    if has_explicit_lesson_hit {
        m.insert("lessonHitAdd".into(), Value::from(lesson_hit));
    }
    obj
}

fn short_enum(raw: &str) -> &str {
    raw.rsplit('_').next().unwrap_or(raw)
}

fn infer_lesson_attr(step_type: &str, status_type: &str) -> Option<&'static str> {
    if step_type.contains("Dance") {
        Some("dance")
    } else if step_type.contains("Visual") {
        Some("visual")
    } else if step_type.contains("Vocal") {
        Some("vocal")
    } else {
        ["vocal", "dance", "visual"]
            .into_iter()
            .find(|attr| status_type.eq_ignore_ascii_case(attr))
    }
}

fn map_stance_type_num(st: &str) -> i32 {
    if st.contains("OverPreservation") {
        4
    } else if st.contains("Concentration") {
        1
    } else if st.contains("Preservation") {
        2
    } else if st.contains("FullPower") {
        3
    } else {
        0
    }
}

fn resolve_audition_row<'a>(
    master: &'a Master,
    prod_id: &str,
    idol_id: &str,
    step_enum: &str,
) -> Option<&'a Cell> {
    if prod_id.is_empty() {
        return None;
    }
    let rows = master.table("ProduceStepAuditionDifficulty");
    if rows.is_empty() {
        return None;
    }
    if !idol_id.is_empty() {
        let want_idol = format!("p_step_audition_difficulty-{idol_id}");
        if let Some(hit) = rows.iter().rev().find(|r| {
            s(&r["produceId"]) == prod_id
                && s(&r["stepType"]) == step_enum
                && s(&r["id"]) == want_idol
        }) {
            return Some(hit);
        }
    }
    let idol_row = if !idol_id.is_empty() {
        master.row("IdolCard", idol_id)
    } else {
        &Cell::Null
    };
    let char_id = if !idol_row.is_null() {
        let cid = s(&idol_row["characterId"]);
        if cid.is_empty() { "shro" } else { cid }
    } else {
        "shro"
    };
    let want_char = format!("p_step_audition_difficulty-{char_id}");
    if let Some(hit) = rows.iter().rev().find(|r| {
        s(&r["produceId"]) == prod_id
            && s(&r["stepType"]) == step_enum
            && s(&r["id"]) == want_char
    }) {
        return Some(hit);
    }
    rows.iter()
        .find(|r| s(&r["produceId"]) == prod_id && s(&r["stepType"]) == step_enum)
}

fn compile_gimmick_group_from_master(master: &Master, gimmick_id: &str) -> Vec<Value> {
    if gimmick_id.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for row in master.table("ProduceExamGimmickEffectGroup") {
        if s(&row["id"]) != gimmick_id {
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
            let mut cond_obj = json!({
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
        out.push(json!({
            "when": "turnStart",
            "turn": start_turn,
            "condition": condition,
            "actions": [{ "op": "effect", "id": eff_id }],
        }));
    }
    out
}

fn build_turn_gimmicks(master: &Master, snap: &OpenBoardSnapshot, is_lesson: bool) -> Vec<Value> {
    let mut group_ids: Vec<String> = Vec::new();
    for gid in &snap.gimmick_ids {
        if !gid.is_empty() && !group_ids.iter().any(|x| x == gid) {
            group_ids.push(gid.clone());
        }
    }
    if group_ids.is_empty() && !is_lesson {
        let step_enum = if snap.step_type.contains("Final") {
            "ProduceStepType_AuditionFinal"
        } else if snap.step_type.contains("Mid2") {
            "ProduceStepType_AuditionMid2"
        } else {
            "ProduceStepType_AuditionMid1"
        };
        if let Some(aud) = resolve_audition_row(master, &snap.produce_id, &snap.idol_card_id, step_enum) {
            let gid = s(&aud["produceExamGimmickEffectGroupId"]);
            if !gid.is_empty() {
                group_ids.push(gid.to_string());
            }
        }
    }
    let mut out = Vec::new();
    for gid in group_ids {
        out.extend(compile_gimmick_group_from_master(master, &gid));
    }
    out
}

fn build_baseline_statuses(status_effects: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for se in status_effects {
        let raw_ty = se.get("type").and_then(Value::as_str).unwrap_or("");
        let ty = short_enum(raw_ty);
        let cls = se.get("className").and_then(Value::as_str).unwrap_or("");
        let turn = se.get("turn").and_then(Value::as_i64).unwrap_or(0);
        let turn_limited = se
            .get("isTurnLimited")
            .and_then(Value::as_bool)
            .unwrap_or(turn > 0);
        let turns = if turn_limited && turn > 0 { turn } else { 999 };
        let icon = se.get("iconValue").and_then(Value::as_i64).unwrap_or(0);
        let uses = se.get("uses").and_then(Value::as_i64).unwrap_or(icon);
        let val = se.get("value").and_then(Value::as_i64).unwrap_or(uses);
        let search_id = se.get("searchId").and_then(Value::as_str).unwrap_or("");

        match ty {
            "PlayCountBuff" => {
                let mut entry = json!({
                    "id": "effectPlayCountBuff",
                    "kind": "effectPlayCountBuff",
                    "value": val.max(1),
                    "turns": if turn > 0 { turn } else if turn < 0 { 999 } else { 1 },
                    "uses": se.get("uses").and_then(Value::as_i64).unwrap_or(1),
                });
                if !search_id.is_empty() {
                    entry
                        .as_object_mut()
                        .unwrap()
                        .insert("searchId".into(), Value::String(search_id.to_string()));
                }
                out.push(entry);
                continue;
            }
            "SearchPlayCardCostChange" => {
                let mut entry = json!({
                    "id": "cardCostFix",
                    "kind": "cardCostFix",
                    "value": val,
                    "turns": if turn > 0 { turn } else { 999 },
                    "uses": se.get("uses").and_then(Value::as_i64).unwrap_or(1),
                });
                if !search_id.is_empty() {
                    entry
                        .as_object_mut()
                        .unwrap()
                        .insert("searchId".into(), Value::String(search_id.to_string()));
                }
                out.push(entry);
                continue;
            }
            "SearchPlayCardLimitLesson"
            | "SearchPlayCardLimitPower"
            | "SearchPlayCardLimitSkill" => {
                let mut entry = json!({
                    "id": "cardPlayLimit",
                    "kind": "cardPlayLimit",
                    "value": 0,
                    "turns": if turn > 0 { turn } else if turn < 0 { 999 } else { 1 },
                });
                if !search_id.is_empty() {
                    entry
                        .as_object_mut()
                        .unwrap()
                        .insert("searchId".into(), Value::String(search_id.to_string()));
                }
                out.push(entry);
                continue;
            }
            _ => {}
        }

        let mapped: Option<(&str, i64)> = match ty {
            "LessonParameterMultiple" => Some(("lessonParameterMultiple", val.max(1))),
            "LessonParameterMultipleDown" => Some(("lessonMultipleDown", val.max(1))),
            "ParameterBuff" => Some(("parameterBuff", val)),
            "ParameterBuffMultiplePerTurn" => Some(("parameterBuffPerTurn", 0)),
            "AntiDebuff" => Some(("antiDebuff", uses.max(1))),
            "EnthusiasticMultiple" => Some(("enthusiasticMultiple", val)),
            "LessonParameterBuffMultiple" | "LessonBuffMultiple" => Some(("lessonBuffMultiple", val)),
            "ReviewMultiple" | "ReviewValueMultiple" => Some(("reviewMultiple", val)),
            "ReviewAdditiveFix" => Some(("reviewAddFix", val)),
            "ReviewCountAdd" => Some(("reviewCountAdd", val)),
            "AggressiveAdditiveFix" => Some(("aggressiveAddFix", val)),
            "FullPowerLessonMultipleAdditive" => Some(("fullPowerLessonAdditive", val)),
            "ConcentrationLessonMultipleAdditive" => Some(("concentrationLessonAdditive", val)),
            "ParameterDebuff" => Some(("parameterDebuff", 0)),
            "LessonDebuff" => Some(("lessonDebuff", val)),
            "Uplifting" => Some(("uplifting", val)),
            "LessonParameterMultipleDependReviewOrAggressive" => {
                Some(("pride", if turn == 0 { 5 } else { turn }))
            }
            "FullPowerPointAdditive" => Some(("fullPowerPointAdditive", val)),
            "FullPowerPointAdditiveFix" => Some(("fullPowerPointAddFix", val)),
            "LessonBuffAdditive" => Some(("lessonBuffAdditive", val)),
            "LessonBuffAdditiveFix" => Some(("lessonBuffAddFix", val)),
            "ReviewAdditive" => Some(("reviewAdditive", val)),
            "AggressiveAdditive" => Some(("aggressiveAddMultiple", val)),
            "EnthusiasticAdditive" => Some(("enthusiasticAddFix", val)),
            "BuffConsumptionAdd" => Some(("buffConsumptionAdd", val)),
            "BuffConsumptionDown" => Some(("buffConsumptionDown", val)),
            "StaminaConsumptionAdd" => Some(("staminaConsumptionAdd", val)),
            "Panic" => Some(("panic", 0)),
            "StaminaConsumptionAddFix" => Some(("staminaConsumptionAddFix", val)),
            "StaminaConsumptionAddDown" => Some(("staminaConsumptionAddDown", 0)),
            "StaminaConsumptionDown" => Some(("staminaConsumptionDown", val)),
            "StaminaConsumptionDownFix" => Some(("staminaConsumptionDownFix", val)),
            "StaminaConsumptionDownAdd" => Some(("staminaConsumptionDownAdd", 0)),
            "StaminaRecoverRestriction" => Some(("staminaRecoverRestriction", 0)),
            "StaminaReduceChange" => Some(("staminaReduceChange", val)),
            "ParameterBuffAdditive" => Some(("parameterBuffAdditive", val)),
            "ParameterBuffAdditiveFix" => Some(("parameterBuffAddFix", val)),
            "BlockAddDown" => Some(("blockAddDown", val)),
            "BlockAddDownFix" => Some(("blockAddDownFix", val)),
            "BlockAddDownRestriction" => Some(("blockAddDownRestriction", 0)),
            "StartTurnCardDrawDown" => Some(("drawDown", val)),
            "BlockRestriction" => Some(("blockRestriction", val)),
            "Slump" => Some(("slump", 0)),
            "StanceLock" => Some(("stanceLock", 0)),
            "StanceLockConcentration" => Some(("stanceLockConcentration", val.max(1))),
            "StanceLockFullPower" => Some(("stanceLockFullPower", val.max(1))),
            "StanceLockPreservation" => Some(("stanceLockPreservation", val.max(1))),
            _ if cls == "EnthusiasticStatusEffect" => Some(("zeal", val.max(1))),
            _ if cls == "MetamorphoseStatusEffect" && turn > 0 => Some(("metamorphoseBefore", 0)),
            _ if cls == "MetamorphoseStatusEffect" && turn == -1 => Some(("metamorphoseAfter", 0)),
            _ => None,
        };
        if let Some((kind, value)) = mapped {
            let mut entry = json!({
                "id": kind,
                "kind": kind,
                "value": value,
                "turns": turns,
            });
            if kind == "antiDebuff" {
                entry
                    .as_object_mut()
                    .unwrap()
                    .insert("uses".into(), Value::from(value));
            }
            out.push(entry);
        }
    }
    out
}

fn decode_action_code(code: i32, drink_slot_map: &[usize]) -> OpenAction {
    if code == -1 {
        OpenAction::EndTurn
    } else if code >= 0 {
        OpenAction::Play {
            index: code as usize,
        }
    } else {
        let eng_idx = (-2 - code) as usize;
        let live_slot = drink_slot_map.get(eng_idx).copied().unwrap_or(eng_idx);
        OpenAction::Drink { slot: live_slot }
    }
}

fn same_hand_identity_multiset(planned: &[CardIdentity], live: &[CardIdentity]) -> bool {
    if planned.len() != live.len() {
        return false;
    }
    let mut used = vec![false; live.len()];
    // Match guided planned entries before unguided entries so an unguided copy cannot greedily
    // steal a guided copy's live slot.
    let order = planned
        .iter()
        .filter(|p| p.guid.is_some())
        .chain(planned.iter().filter(|p| p.guid.is_none()));
    for p in order {
        let found = if let Some(g) = &p.guid {
            live.iter()
                .enumerate()
                .find(|(i, l)| {
                    !used[*i] && l.guid.as_deref() == Some(g.as_str()) && p.sig.matches(&l.sig)
                })
                .map(|(i, _)| i)
        } else {
            None
        }
        .or_else(|| {
            if p.guid.is_none() {
                live.iter()
                    .enumerate()
                    .find(|(i, l)| !used[*i] && l.guid.is_none() && p.matches(l))
                    .map(|(i, _)| i)
                    .or_else(|| {
                        live.iter()
                            .enumerate()
                            .find(|(i, l)| !used[*i] && p.matches(l))
                            .map(|(i, _)| i)
                    })
            } else {
                live.iter()
                    .enumerate()
                    .find(|(i, l)| !used[*i] && p.matches(l))
                    .map(|(i, _)| i)
            }
        });
        let Some(idx) = found else {
            return false;
        };
        used[idx] = true;
    }
    true
}

fn resolve_permuted_planned_action(
    pm: &PlannedMove,
    snap: &OpenBoardSnapshot,
    live_identities: &[CardIdentity],
) -> Option<OpenAction> {
    if pm.action_code < 0 {
        return resolve_planned_action(pm, snap);
    }
    let want = pm.expected_hand_identities.get(pm.action_code as usize)?;
    // 1. If planned card has a GUID and live hand has any card with that GUID, require unique GUID+sig match.
    if let Some(want_guid) = &want.guid {
        let guid_matches: Vec<usize> = live_identities
            .iter()
            .enumerate()
            .filter(|(_, l)| l.guid.as_deref() == Some(want_guid.as_str()) && want.sig.matches(&l.sig))
            .map(|(i, _)| i)
            .collect();
        if guid_matches.len() == 1 {
            return Some(OpenAction::Play {
                index: guid_matches[0],
            });
        }
        if guid_matches.len() > 1 {
            return None;
        }
        // If live cards carry GUIDs but none matched our GUID, refuse to guess.
        if live_identities.iter().any(|l| l.guid.is_some()) {
            return None;
        }
    }
    // 2. Match by full gameplay-equivalent signature.
    let matched = live_identities
        .iter()
        .enumerate()
        .find(|(i, l)| {
            want.matches(l) && snap.hand.get(*i).is_some_and(|c| c.playable != Some(false))
        })
        .or_else(|| live_identities.iter().enumerate().find(|(_, l)| want.matches(l)))
        .map(|(i, _)| i)?;
    Some(OpenAction::Play { index: matched })
}

fn resolve_planned_action(pm: &PlannedMove, snap: &OpenBoardSnapshot) -> Option<OpenAction> {
    if pm.action_code == -1 {
        Some(OpenAction::EndTurn)
    } else if pm.action_code >= 0 {
        Some(OpenAction::Play {
            index: pm.action_code as usize,
        })
    } else if let Some(want_id) = &pm.drink_id {
        snap.drinks
            .iter()
            .enumerate()
            .find(|(_, d)| !d.id.is_empty() && d.id == *want_id && d.can_use)
            .map(|(slot, _)| OpenAction::Drink { slot })
    } else {
        None
    }
}

fn is_action_playable_in_snapshot(action: &OpenAction, snap: &OpenBoardSnapshot) -> bool {
    match action {
        OpenAction::EndTurn => true,
        OpenAction::Play { index } => {
            !snap.is_turn_card_play_end
                && snap
                    .hand
                    .get(*index)
                    .map(|c| c.playable != Some(false))
                    .unwrap_or(false)
        }
        OpenAction::Drink { slot } => snap
            .drinks
            .get(*slot)
            .map(|d| !d.id.is_empty() && d.can_use)
            .unwrap_or(false),
        OpenAction::Select { .. } => true,
    }
}

fn build_planned_queue(board: &Engine, raw: &Value) -> (VecDeque<PlannedMove>, Option<[i32; 3]>) {
    let mut queue = VecDeque::new();
    let Some(actions) = raw.get("actions").and_then(Value::as_array) else {
        return (queue, None);
    };
    let selects_all = raw.get("selects").and_then(Value::as_array);
    let mut sim = board.clone();

    for (k, act_v) in actions.iter().enumerate() {
        let Some(code_i64) = act_v.as_i64() else {
            break;
        };
        let code = code_i64 as i32;
        let expected_turn = sim.turn;
        let expected_score_now = sim.score_of();
        let expected_stamina_now = sim.stamina;
        let expected_remaining_plays = sim.remaining_plays();
        let expected_conc = sim.status_value("concentration");
        let expected_good_turns = sim.status_turns("parameterBuff");
        let expected_excellent_turns = sim.status_turns("parameterBuffPerTurn");
        let expected_lesson_mult = sim.status_value("lessonParameterMultiple");
        let expected_hand: Vec<(String, i32)> = sim
            .pools
            .hand
            .iter()
            .map(|&c| {
                let card = sim.card(c);
                (card.id().to_string(), card.upgrade_count())
            })
            .collect();
        let expected_hand_identities: Vec<CardIdentity> = sim
            .pools
            .hand
            .iter()
            .map(|&c| CardIdentity::from_engine_card(sim.card(c), expected_turn))
            .collect();
        let action_card_id = if code >= 0 {
            expected_hand
                .get(code as usize)
                .map(|(id, up)| format!("{id}+{up}"))
        } else {
            None
        };
        let drink_id = if code <= -2 {
            let eng_idx = (-2 - code) as usize;
            sim.drinks.get(eng_idx).map(|d| d.id().to_string())
        } else {
            None
        };
        let sels_vec: Vec<Vec<usize>> = selects_all
            .and_then(|arr| arr.get(k))
            .and_then(Value::as_array)
            .map(|per_step| {
                per_step
                    .iter()
                    .filter_map(|sel| {
                        sel.as_array().map(|idxs| {
                            idxs.iter()
                                .filter_map(|v| v.as_u64().map(|u| u as usize))
                                .collect()
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut planned_selects = VecDeque::with_capacity(sels_vec.len());
        for (sel_idx, indices) in sels_vec.iter().enumerate() {
            let mut selected_candidates = Vec::new();
            let mut probe = sim.clone();
            let prefix = sels_vec[..sel_idx].to_vec();
            if let Err(err) = probe.step_with_selects(code, prefix) {
                if let Some(payload) = err.strip_prefix("SELECT_REQUIRED ") {
                    if let Ok(menu) = serde_json::from_str::<Cell>(payload) {
                        if let Some(cands) = menu["candidates"].as_array() {
                            for &idx in indices {
                                if let Some(cand_cell) = cands.get(idx) {
                                    selected_candidates
                                        .push(CardIdentity::from_cell(cand_cell, expected_turn));
                                }
                            }
                        }
                    }
                }
            }
            planned_selects.push_back(PlannedSelect {
                indices: indices.clone(),
                selected_candidates,
            });
        }

        queue.push_back(PlannedMove {
            expected_turn,
            expected_rng: sim.rng,
            expected_hand,
            expected_hand_identities,
            expected_score_now,
            expected_score_parts_now: [sim.score_by_attr.vocal, sim.score_by_attr.dance, sim.score_by_attr.visual],
            expected_stamina_now,
            expected_remaining_plays,
            expected_conc,
            expected_good_turns,
            expected_excellent_turns,
            expected_lesson_mult,
            action_card_id,
            action_code: code,
            drink_id,
            selects: planned_selects,
        });
        if sim.step_with_selects(code, sels_vec).is_err() {
            return (queue, None);
        }
        if sim.is_finished() {
            let parts = sim.score_by_attr;
            let parts = [parts.vocal, parts.dance, parts.visual];
            let verified = queue.len() == actions.len()
                && sim.unsupported.len() == board.unsupported.len()
                && complete_score_parts(sim.score_of(), parts)
                && raw["score"].as_i64() == Some(i64::from(sim.score_of()));
            return (queue, verified.then_some(parts));
        }
    }
    (queue, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_master() -> Arc<Master> {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamEffect"] = data!([
            { "id": "eff_score_10", "effectType": "ExamLesson", "effectValue1": 10, "effectCount": 1 },
            { "id": "eff_score_30", "effectType": "ExamLesson", "effectValue1": 30, "effectCount": 1 }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "card_cheap_score",
                "upgradeCount": 0,
                "category": "ProduceCardCategory_ActiveSkill",
                "stamina": 1,
                "playEffects": [{ "produceExamEffectId": "eff_score_10" }]
            },
            {
                "id": "card_heavy_score",
                "upgradeCount": 0,
                "category": "ProduceCardCategory_ActiveSkill",
                "stamina": 6,
                "playEffects": [{ "produceExamEffectId": "eff_score_30" }]
            }
        ]);
        tables["ProduceDrink"] = data!([
            {
                "id": "drink_big",
                "produceDrinkEffectIds": ["deff_big"]
            }
        ]);
        tables["ProduceDrinkEffect"] = data!([
            { "id": "deff_big", "produceExamEffectId": "eff_score_30" }
        ]);
        tables["ExamSetting"] = data!([
            {
                "id": "p_exam_setting-1",
                "produceExamPanicStaminaCandidates": [1,2,3,4,5,6,7,7,8,8,9,9,10,11,12,13,14,15],
                "turnStartDistribute": 2,
                "examTurnEndRecoveryStamina": 2,
                "handLimit": 5
            }
        ]);
        Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": { "fullPowerAutoEntry": 10 },
                "tables": tables
            }))
            .unwrap(),
        )
    }

    #[test]
    fn panic_deal_survives_a_midturn_replan_without_resampling() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, false);
        snap.current_turn = 2;
        snap.random_state = 3031685243;
        snap.status_effects_captured = true;
        snap.status_effects = vec![json!({"type":"Panic","turn":4,"isTurnLimited":true}),
            json!({"type":"StaminaConsumptionDownFix","turn":4,"value":4})];
        snap.hand = ["x","y","z"].map(|guid| OpenCard {
            guid: Some(guid.to_owned()), ..make_card("card_cheap_score")
        }).to_vec();
        let deal = PanicDeal::observe(&snap).unwrap();
        let (mut board, _) = snap.build_engine(&master).unwrap();
        let hand = board.pools.hand.clone();
        // Captured costs 7/6/1 before the fixed discount of 4.
        assert_eq!(hand.iter().map(|&c| board.card_stats(c).unwrap().stamina)
            .collect::<Vec<_>>(), [3, 2, 0]);
        assert_eq!(board.rng, snap.random_state);
        snap.turn_card_play_count = 1;
        snap.hand.remove(0);
        snap.hand.swap(0, 1);
        snap.random_state = 1;
        assert!(PanicDeal::observe(&snap).is_none());
        let (mut board, _) = snap.build_engine_with_deal(&master, Some(&deal)).unwrap();
        let hand = board.pools.hand.clone();
        assert_eq!(board.card_stats(hand[0]).unwrap().stamina, 0);
        assert_eq!(board.card_stats(hand[1]).unwrap().stamina, 2);
        assert_eq!(board.rng, 1);
    }

    fn make_card(id: &str) -> OpenCard {
        OpenCard {
            id: id.to_string(),
            playable: Some(true),
            ..Default::default()
        }
    }

    fn sample_exam_snapshot(limit_border: i32, with_drink: bool) -> OpenBoardSnapshot {
        // 3 turns, 100% (10000 permil) scoring, starting stamina 20 / max 30.
        // Hand has [card_heavy_score (+30 score, -6 stamina), card_cheap_score (+10 score, -1 stamina)].
        // Deck has 4 more card_heavy_score so every turn has expensive playable cards.
        // Turn-end rest recovery is +2 stamina when skipping a turn!
        let mut snap = OpenBoardSnapshot {
            setting_id: "p_exam_setting-1".into(),
            current_turn: 1,
            limit_turn: 3,
            limit_border,
            random_state: 12345,
            stamina: 20,
            max_stamina: 30,
            vocal_bonus_permil: 1000,
            dance_bonus_permil: 1000,
            visual_bonus_permil: 1000,
            turn_targets: vec!["vocal".into(), "vocal".into(), "vocal".into()],
            hand: vec![make_card("card_heavy_score"), make_card("card_cheap_score")],
            deck: vec![
                make_card("card_heavy_score"),
                make_card("card_cheap_score"),
                make_card("card_heavy_score"),
                make_card("card_cheap_score"),
            ],
            ..Default::default()
        };
        if with_drink {
            snap.drinks.push(OpenDrink {
                id: "drink_big".into(),
                can_use: true,
            });
        }
        snap
    }

    #[test]
    fn score_split_rejects_incomplete_inputs_and_terminal_quotes() {
        use crate::search::{gnrpa_solve_board_with_options, gnrpa_solve_sim_with_options, solve_open_route};
        use crate::sim::{gnrpa_solve_fast_engine_with_objective, FastEngine};

        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, false);
        snap.limit_turn = 1;
        snap.score = 30;
        let opts = SolveOptions {
            objective: SearchObjective::ScoreSplit {
                target: 30, min_percent: [25, 0, 0], max_percent: [100; 3], prefer_stamina: false,
            },
            budget_ms: 40,
            ..Default::default()
        };
        let mut session = OpenGnrpaSession::new();
        let check_invalid = |snap: &OpenBoardSnapshot, expected: &str| {
            let (board, _) = snap.build_engine(&master).unwrap();
            let fast = FastEngine::try_from_engine(&board).unwrap();
            for result in [
                gnrpa_solve_board_with_options(&board, opts, None),
                gnrpa_solve_sim_with_options(&fast, opts, None),
            ] {
                assert!(result["error"].as_str().unwrap().contains(expected));
                assert_eq!(result["score"], i32::MIN);
                assert!(result["actions"].as_array().unwrap().is_empty());
                assert_eq!(result["rollouts"], 0);
            }
            assert!(solve_open_route(&board, opts, &[0, -1], vec![], None).is_none());
            assert!(gnrpa_solve_fast_engine_with_objective(
                &fast, 40, 1, 1, 8, 1, None, opts.objective,
            ).is_none());
            assert!(solve_open_snapshot(&master, snap, &opts).err().unwrap().contains(expected));
            let (_, parts) = build_planned_queue(&board, &json!({"actions": [0], "score": 60}));
            assert_eq!(parts, None);
        };

        // The historical total is known, but none of it is attributed.
        check_invalid(&snap, "totaling 30");
        let (mut json, _) = snap.to_board_json(&master);
        for key in ["judgeParameterVocal", "judgeParameterDance", "judgeParameterVisual"] {
            json["capture"][key] = json!(0);
        }
        let board = Engine::from_json(master.clone(), &serde_json::to_vec(&json).unwrap()).unwrap();
        let rejected = gnrpa_solve_board_with_options(&board, opts, None);
        assert_eq!(rejected["score"], i32::MIN);
        assert!(rejected["error"].as_str().unwrap().contains("no attributed points"));

        snap.score_dance = 20;
        assert!(session.step(&master, &snap, &opts).unwrap_err().contains("totaling 30"));
        snap.score_dance = 31;
        snap.score_visual = -1;
        assert!(snap.validate_score_split().is_err());

        // This turn's +30 would raise the total without raising any part.
        snap.score_dance = 30;
        snap.score_visual = 0;
        snap.turn_targets = vec!["unknown".into()];
        check_invalid(&snap, "attribute for turn 1");
        assert!(session.step(&master, &snap, &opts).unwrap_err().contains("attribute for turn 1"));
        let ordinary = SolveOptions { objective: SearchObjective::MaxScore, ..opts };
        assert_eq!(session.step(&master, &snap, &ordinary).unwrap().expected_score, Some(60));
    }

    #[test]
    fn score_split_reprices_final_end_turn_on_same_total_drift() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, false);
        snap.limit_turn = 1;
        snap.score = 30;
        snap.score_vocal = 30;
        let opts = SolveOptions {
            objective: SearchObjective::ScoreSplit {
                target: 30, min_percent: [100, 0, 0], max_percent: [100; 3], prefer_stamina: false,
            },
            budget_ms: 40,
            ..Default::default()
        };
        let mut session = OpenGnrpaSession::new();
        let first = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(first.raw["expectedScoreParts"], json!([60, 0, 0]));
        assert_eq!(first.remaining_planned_moves, 0);
        snap.is_turn_card_play_end = true;
        snap.turn_card_play_count = 1;
        snap.hand.remove(0);
        snap.stamina = 14;
        snap.score = 60;
        snap.score_vocal = 60;
        let cached = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(cached.raw["mode"], "plan-cache-final-end");
        assert_eq!(cached.raw["splitDistancePermil"], 0);

        snap.score_vocal = 10;
        snap.score_dance = 50;
        let updated = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(updated.action, OpenAction::EndTurn);
        assert_eq!(updated.source, OpenDecisionSource::PlanReplan);
        assert_eq!(updated.raw["expectedScoreParts"], json!([10, 50, 0]));
        assert_eq!(updated.raw["splitDistancePermil"], 834);

        snap.score_dance = 0;
        assert!(session.step(&master, &snap, &opts).is_err());
        assert!(session.expected_score_parts.is_none());
    }

    #[test]
    fn score_split_checks_remaining_targets_and_replans_when_they_change() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, false);
        snap.limit_turn = 2;
        snap.turn_targets = vec!["vocal".into(), "unknown".into()];
        let opts = SolveOptions {
            objective: SearchObjective::ScoreSplit {
                target: 30, min_percent: [100, 0, 0], max_percent: [100; 3], prefer_stamina: false,
            },
            budget_ms: 50,
            ..Default::default()
        };
        let mut session = OpenGnrpaSession::new();
        assert!(session.step(&master, &snap, &opts).unwrap_err().contains("attribute for turn 2"));
        snap.turn_targets[1] = "dance".into();
        let first = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(first.expected_score, Some(30));
        assert_eq!(first.action, OpenAction::Play { index: 0 });

        snap.current_turn = 2;
        snap.stamina = 14;
        snap.score = 30;
        snap.score_vocal = 30;
        snap.deck.truncate(2);
        // A shortened schedule extends the last known attribute.
        snap.turn_targets.truncate(1);
        let second = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(second.source, OpenDecisionSource::PlanReplan);
        assert_eq!(second.action, OpenAction::Play { index: 0 });
        assert_eq!(second.raw["expectedScoreParts"], json!([60, 0, 0]));

        snap.turn_targets = vec!["unknown".into(), "vocal".into()];
        assert!(solve_open_snapshot(&master, &snap, &opts).is_ok());
    }

    #[test]
    fn score_split_prefers_the_requested_tiebreak_after_reaching_the_range() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, false);
        snap.limit_turn = 1;
        snap.score = 30;
        snap.score_dance = 30;
        let mut session = OpenGnrpaSession::new();
        for (prefer_stamina, index, vocal, stamina) in [(true, 1, 10, 19), (false, 0, 30, 14)] {
            let opts = SolveOptions {
                objective: SearchObjective::ScoreSplit {
                    target: 30,
                    min_percent: [25, 0, 0],
                    max_percent: [100; 3],
                    prefer_stamina,
                },
                budget_ms: 40,
                threads: 2,
                ..Default::default()
            };
            let decision = session.step(&master, &snap, &opts).unwrap();
            assert_eq!(decision.action, OpenAction::Play { index });
            assert_eq!(decision.expected_score, Some(30 + vocal));
            assert_eq!(decision.expected_stamina, Some(stamina));
            assert_eq!(decision.target_achieved, Some(true));
            assert_eq!(decision.raw["expectedScoreParts"], json!([vocal, 30, 0]));
            assert_eq!(decision.raw["splitDistancePermil"], 0);
            assert_eq!(decision.raw["provenOptimal"], false);
            if !prefer_stamina {
                assert_eq!(decision.drift_reason.as_deref(), Some("objective changed"));
            }

            let (board, _) = snap.build_engine(&master).unwrap();
            let fast = crate::sim::FastEngine::try_from_engine(&board).unwrap();
            let (rank, actions, _, _, _) = crate::sim::gnrpa_solve_fast_engine_with_objective(
                &fast, 20, 2, 1, 8, 1, None, opts.objective,
            ).unwrap();
            assert_eq!(actions, [index as i32]);
            assert_eq!(rank.score, 30 + vocal);
            assert_eq!(rank.split_distance_permil, 0);
            assert_eq!(rank.stamina, stamina);
        }
    }

    #[test]
    fn score_split_replays_terminal_parts_and_replans_on_same_score_drift() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, false);
        snap.turn_targets = ["vocal", "dance", "visual"].map(str::to_owned).to_vec();
        let opts = SolveOptions {
            objective: SearchObjective::ScoreSplit {
                target: 90,
                min_percent: [50, 0, 0],
                max_percent: [100; 3],
                prefer_stamina: false,
            },
            budget_ms: 60,
            ..Default::default()
        };
        let mut session = OpenGnrpaSession::new();
        // Only three heavy cards can reach 90, even though skipping the last
        // one would meet the Vo range. A 1/3 share truncates to 333 permil.
        let first = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(first.expected_score, Some(90));
        assert_eq!(first.raw["expectedScoreParts"], json!([30, 30, 30]));
        assert_eq!(first.raw["splitDistancePermil"], 167);
        session.pending_selects.push_back(PlannedSelect {
            indices: vec![0],
            selected_candidates: vec![],
        });
        let select = session.step_select(1, 1, 1).unwrap();
        assert_eq!(select.raw["expectedScoreParts"], first.raw["expectedScoreParts"]);
        assert_eq!(select.raw["splitDistancePermil"], 167);

        snap.current_turn = 2;
        snap.stamina = 14;
        snap.score = 30;
        snap.score_vocal = 30;
        snap.deck.truncate(2);
        let second = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(second.source, OpenDecisionSource::PlanCache);
        assert_eq!(second.raw["expectedScoreParts"], first.raw["expectedScoreParts"]);
        assert_eq!(second.raw["splitDistancePermil"], 167);

        snap.current_turn = 3;
        snap.stamina = 8;
        snap.score = 60;
        snap.score_vocal = 15;
        snap.score_dance = 45;
        snap.deck.clear();
        let third = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(third.source, OpenDecisionSource::PlanReplan);
        assert!(third.drift_reason.as_deref().unwrap().contains("score_parts_drift"));
        assert_eq!(third.raw["expectedScoreParts"], json!([15, 45, 30]));
        assert_eq!(third.raw["splitDistancePermil"], 334);
    }

    #[test]
    fn target_score_minimizes_stamina_and_rests_after_reaching_target() {
        let master = synthetic_master();
        let snap = sample_exam_snapshot(0, false);

        // MaxScore plays heavy (+30) cards every turn -> score 90, stamina drops to 20 - 18 = 2.
        let max_opts = SolveOptions {
            budget_ms: 80,
            threads: 2,
            objective: SearchObjective::MaxScore,
            ..Default::default()
        };
        let mut s_max = OpenGnrpaSession::new();
        let d_max = s_max.step(&master, &snap, &max_opts).unwrap();
        assert_eq!(d_max.action, OpenAction::Play { index: 0 });
        assert_eq!(d_max.expected_score, Some(90));
        assert_eq!(d_max.expected_stamina, Some(2));
        assert_eq!(d_max.raw["provenOptimal"], true);

        // TargetScore(10): play cheap (+10, -1 stam -> 19), then SKIP turns 2 & 3 (+2 +2 -> 23)!
        let target_opts = SolveOptions {
            budget_ms: 120,
            threads: 2,
            objective: SearchObjective::target_score(10),
            ..Default::default()
        };
        let mut s_tgt = OpenGnrpaSession::new();
        let d_tgt = s_tgt.step(&master, &snap, &target_opts).unwrap();
        assert_eq!(d_tgt.target_score, Some(10));
        assert_eq!(d_tgt.target_achieved, Some(true));
        assert!(
            d_tgt.expected_score.unwrap_or(0) >= 10,
            "must reach target score: {:?}",
            d_tgt
        );
        assert!(
            d_tgt.expected_stamina.unwrap_or(0) >= 23,
            "should play 1-stamina card and skip remaining turns to recover stamina (>=23), got {:?}",
            d_tgt
        );
    }

    #[test]
    fn max_score_respects_lesson_limit_border_and_saves_stamina() {
        let master = synthetic_master();
        let opts = SolveOptions {
            budget_ms: 80,
            threads: 2,
            objective: SearchObjective::MaxScore,
            ..Default::default()
        };

        // 1-turn lesson with limitBorder = 10:
        // card_heavy_score hits 30 (>=10) with -6 stamina (ending 14),
        // card_cheap_score hits 10 (>=10) with -1 stamina (ending 19).
        // With limitBorder truncation fixed, cheap card MUST beat heavy overshoot!
        let mut snap_1t = sample_exam_snapshot(10, false);
        snap_1t.limit_turn = 1;
        let mut sess_1t = OpenGnrpaSession::new();
        let d_1t = sess_1t.step(&master, &snap_1t, &opts).unwrap();
        assert_eq!(
            d_1t.action,
            OpenAction::Play { index: 1 },
            "cheap card hitting limitBorder=10 with stamina 19 must beat heavy overshoot with stamina 14: {:?}",
            d_1t
        );
        assert_eq!(d_1t.expected_stamina, Some(19));

        // 3-turn lesson with limitBorder = 10:
        // Solver even discovers resting turns 1-2 (+2 +2 stamina) and clearing on turn 3 (-1) -> stamina 23!
        let snap_3t = sample_exam_snapshot(10, false);
        let mut sess_3t = OpenGnrpaSession::new();
        let d_3t = sess_3t.step(&master, &snap_3t, &opts).unwrap();
        assert_eq!(d_3t.action, OpenAction::EndTurn);
        assert_eq!(d_3t.expected_score, Some(10));
        assert_eq!(d_3t.expected_stamina, Some(23));
    }

    #[test]
    fn target_score_unachievable_maximizes_score_and_session_caches_and_replans() {
        let master = synthetic_master();
        let snap = sample_exam_snapshot(0, false);

        // Unachievable target (500): should fall back to maximizing score (90).
        let opts_unachievable = SolveOptions {
            budget_ms: 80,
            threads: 2,
            objective: SearchObjective::target_score(500),
            ..Default::default()
        };
        let mut sess = OpenGnrpaSession::new();
        let d1 = sess.step(&master, &snap, &opts_unachievable).unwrap();
        assert_eq!(d1.source, OpenDecisionSource::PlanSolve);
        assert_eq!(d1.target_achieved, Some(false));
        assert_eq!(d1.expected_score, Some(90));

        // Objective switch forces clean replan!
        let opts_easy = SolveOptions {
            budget_ms: 120,
            threads: 2,
            objective: SearchObjective::target_score(10),
            ..Default::default()
        };
        let d2 = sess.step(&master, &snap, &opts_easy).unwrap();
        assert_eq!(d2.source, OpenDecisionSource::PlanReplan);
        assert_eq!(d2.target_achieved, Some(true));
        assert!(d2.remaining_planned_moves >= 1);

        // Advance engine by the chosen first move and verify 0ms PlanCache hit on next turn.
        let (mut eng, _) = snap.build_engine(&master).unwrap();
        let code = match d2.action {
            OpenAction::Play { index } => index as i32,
            OpenAction::EndTurn => -1,
            OpenAction::Drink { slot } => -2 - slot as i32,
            OpenAction::Select { .. } => unreachable!(),
        };
        eng.step(code).unwrap();
        if eng.turn == 1 {
            // If we played a card on turn 1, end turn so turn advances to 2 (or check cached EndTurn).
            let mut snap_after_play = snap.clone();
            snap_after_play.current_turn = eng.turn;
            snap_after_play.turn_card_play_count = eng.play_count;
            snap_after_play.hand = eng
                .pools
                .hand
                .iter()
                .map(|&c| make_card(eng.card(c).id()))
                .collect();
            let d3 = sess.step(&master, &snap_after_play, &opts_easy).unwrap();
            assert_eq!(d3.source, OpenDecisionSource::PlanCache);
            assert_eq!(d3.elapsed_ms, 0.0);
        }
    }

    #[test]
    fn target_score_preserves_drinks_when_drinks_are_provided() {
        let master = synthetic_master();
        let snap = sample_exam_snapshot(0, true);
        let opts = SolveOptions {
            budget_ms: 120,
            threads: 2,
            objective: SearchObjective::target_score(10),
            ..Default::default()
        };
        let mut sess = OpenGnrpaSession::new();
        let d = sess.step(&master, &snap, &opts).unwrap();
        assert_eq!(d.target_achieved, Some(true));
        assert_eq!(d.drinks_used, 0, "should not consume drink when target is reachable without it");
    }

    #[test]
    fn auto_end_bridge_emits_zero_ms_end_turn_without_replanning() {
        let master = synthetic_master();
        // Board where Turn 1 plays card 0; then live game pauses at Turn 1 with `is_turn_card_play_end = true`
        // (e.g. holding a drink or awaiting explicit Turn End click) before advancing to Turn 2.
        let snap = sample_exam_snapshot(0, false);
        let opts = SolveOptions {
            budget_ms: 80,
            threads: 2,
            objective: SearchObjective::MaxScore,
            ..Default::default()
        };
        let mut sess = OpenGnrpaSession::new();
        let d1 = sess.step(&master, &snap, &opts).unwrap();
        assert_eq!(d1.source, OpenDecisionSource::PlanSolve);
        assert_eq!(d1.action, OpenAction::Play { index: 0 });
        let rem_after_t1 = sess.remaining_planned_moves();
        assert!(rem_after_t1 >= 1);

        // Live game is still on Turn 1 with `is_turn_card_play_end = true` waiting for explicit EndTurn:
        let mut snap_t1_end = snap.clone();
        snap_t1_end.is_turn_card_play_end = true;
        snap_t1_end.turn_card_play_count = 1;
        snap_t1_end.hand.remove(0);
        let d_bridge = sess.step(&master, &snap_t1_end, &opts).unwrap();
        assert_eq!(d_bridge.action, OpenAction::EndTurn);
        assert_eq!(d_bridge.source, OpenDecisionSource::PlanCache);
        assert_eq!(d_bridge.elapsed_ms, 0.0);
        assert_eq!(
            sess.remaining_planned_moves(),
            rem_after_t1,
            "bridge EndTurn must NOT consume or invalidate Turn 2's cached move"
        );

        // Now live game advances to Turn 2 matching the engine's predicted hand -> 0ms PlanCache hit!
        let (exp_turn, exp_hand) = sess.peek_next_expected().unwrap();
        assert_eq!(exp_turn, 2);
        let mut snap_t2 = snap.clone();
        snap_t2.current_turn = exp_turn;
        snap_t2.score = 30;
        snap_t2.stamina = 14;
        snap_t2.hand = exp_hand.iter().map(|(id, _)| make_card(id)).collect();
        let d2 = sess.step(&master, &snap_t2, &opts).unwrap();
        assert_eq!(d2.source, OpenDecisionSource::PlanCache);
        assert_eq!(d2.elapsed_ms, 0.0);
    }

    #[test]
    fn increasing_budget_reprices_cached_suffix_then_resumes_free_replay() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, false);
        let mut session = OpenGnrpaSession::new();
        let mut opts = SolveOptions {
            objective: SearchObjective::target_score(500),
            budget_ms: 20,
            ..Default::default()
        };
        let first = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(first.expected_score, Some(90));
        snap.current_turn = 2;
        snap.stamina = 14;
        snap.score = 30;
        snap.deck.truncate(2);
        opts.budget_ms = 40;
        let second = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(second.source, OpenDecisionSource::PlanReplan);
        assert_eq!(second.drift_reason.as_deref(), Some("search budget increased"));
        assert!(second.rollouts > 0);
        assert_eq!(second.expected_score, Some(90));
        snap.current_turn = 3;
        snap.stamina = 8;
        snap.score = 60;
        snap.deck.clear();
        opts.budget_ms = 20;
        let last = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(last.source, OpenDecisionSource::PlanCache);
        assert_eq!(last.action, OpenAction::Play { index: 0 });
        assert_eq!(last.elapsed_ms, 0.0);
    }

    #[test]
    fn mid_exam_capture_preserves_stance_dynamic_grows_and_play_count() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamEffect"] = data!([
            { "id": "eff_score_10", "effectType": "ExamLesson", "effectValue1": 10, "effectCount": 1 }
        ]);
        tables["ProduceCardGrowEffect"] = data!([
            { "id": "grow_add_20", "growType": "ProduceCardGrowEffectType_LessonAdd", "value": 20 }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "card_base",
                "upgradeCount": 0,
                "category": "ProduceCardCategory_ActiveSkill",
                "stamina": 1,
                "playEffects": [{ "produceExamEffectId": "eff_score_10" }]
            }
        ]);
        tables["ExamSetting"] = data!([
            {
                "id": "p_exam_setting-1",
                "turnStartDistribute": 1,
                "examTurnEndRecoveryStamina": 2,
                "handLimit": 5,
                "examConcentrationLessonValueMultiplePermil1": 2000
            }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": {
                    "fullPowerAutoEntry": 10,
                    "examConcentrationLessonValueMultiplePermil1": 2000
                },
                "tables": tables
            }))
            .unwrap(),
        );

        let mut card = make_card("card_base");
        card.dynamic_grow_effect_ids = vec!["grow_add_20".into()];

        let snap = OpenBoardSnapshot {
            setting_id: "p_exam_setting-1".into(),
            current_turn: 2,
            limit_turn: 2,
            random_state: 42,
            stamina: 10,
            max_stamina: 20,
            stance_type: "Concentration".into(),
            stance_step: 1,
            vocal_bonus_permil: 1000,
            dance_bonus_permil: 1000,
            visual_bonus_permil: 1000,
            turn_targets: vec!["vocal".into(), "vocal".into()],
            hand: vec![card],
            ..Default::default()
        };

        let (mut eng, _) = snap.build_engine(&master).unwrap();
        assert_eq!(eng.stance.ty, 1, "Concentration stance must be restored at top level");
        eng.step(0).unwrap();
        // Base 10 + dynamic grow +20 = 30, multiplied by Concentration 2.0x = 60!
        assert_eq!(eng.score_of(), 60);

        // Verify mid-turn play_count preservation leaves 0 remaining plays so FastEngine legal_actions only offers EndTurn!
        let mut snap_played = snap.clone();
        snap_played.is_turn_card_play_end = true;
        snap_played.turn_card_play_count = 1;
        let (eng_played, _) = snap_played.build_engine(&master).unwrap();
        assert_eq!(eng_played.play_count, 1);
        assert_eq!(eng_played.remaining_plays(), 0);
        let mut fast_played = crate::sim::FastEngine::try_from_engine(&eng_played).unwrap();
        let mut acts = Vec::new();
        fast_played.legal_actions(|a| acts.push(a), None);
        assert_eq!(acts, vec![-1], "only EndTurn should be legal when turn play ended");

        // Chained extra-play cards: played 2 cards already, 1 extra play still active, is_turn_card_play_end=false.
        // Unity consumes extra plays before the final base play, so 1 base + 1 extra = 2 plays remain.
        let mut snap_chain = snap.clone();
        snap_chain.is_turn_card_play_end = false;
        snap_chain.turn_card_play_count = 2;
        snap_chain.playable_value_add_count = 1;
        assert!(
            is_action_playable_in_snapshot(&OpenAction::Play { index: 0 }, &snap_chain),
            "chained extra-play card must remain playable while is_turn_card_play_end is false"
        );
        let (eng_chain, _) = snap_chain.build_engine(&master).unwrap();
        assert_eq!(eng_chain.remaining_plays(), 2);

        // After extra plays drop to 0 while `!is_turn_card_play_end`, the 1 base play still remains.
        snap_chain.playable_value_add_count = 0;
        let (eng_base_only, _) = snap_chain.build_engine(&master).unwrap();
        assert_eq!(eng_base_only.remaining_plays(), 1);
    }

    #[test]
    fn unprefixed_unknown_search_filters_and_move_lost_trigger_work() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        // Mirror live `.gkmp` short enum names ("Unknown", "Target", "Hand", "All", "DeckFirst", "Lost").
        tables["ProduceCardSearch"] = data!([
            {
                "id": "p_card_search-target",
                "cardPositionType": "Target",
                "cardStatusType": "Unknown",
                "staminaMinMaxType": "Unknown",
                "costType": "Unknown",
                "examEffectType": "Unknown",
                "planType": "Unknown",
                "orderType": "Unknown"
            },
            {
                "id": "p_card_search-hand",
                "cardPositionType": "Hand",
                "cardStatusType": "Unknown",
                "staminaMinMaxType": "Unknown",
                "costType": "Unknown",
                "examEffectType": "Unknown",
                "planType": "Unknown",
                "orderType": "Unknown"
            }
        ]);
        tables["ProduceExamTrigger"] = data!([
            {
                "id": "e_trigger-exam_card_move_lost-p_card_search-target-_",
                "phaseTypes": ["ProduceExamPhaseType_ExamCardMoveLost"],
                "produceCardSearchId": "p_card_search-target"
            }
        ]);
        tables["ProduceExamEffect"] = data!([
            {
                "id": "eff_create_trouble_top",
                "effectType": "ProduceExamEffectType_ExamCardCreateId",
                "targetProduceCardId": "card_trouble",
                "movePositionType": "DeckFirst",
                "pickCountMin": 1,
                "pickCountMax": 1
            },
            {
                "id": "eff_upgrade_hand",
                "effectType": "ProduceExamEffectType_ExamCardUpgrade",
                "produceCardSearchId": "p_card_search-hand",
                "pickRangeType": "All"
            }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "card_tea",
                "upgradeCount": 0,
                "category": "MentalSkill",
                "stamina": 0,
                "playMovePositionType": "Lost",
                "playEffects": [{ "produceExamEffectId": "eff_upgrade_hand" }]
            },
            {
                "id": "card_basic",
                "upgradeCount": 0,
                "category": "MentalSkill",
                "stamina": 0,
                "playMovePositionType": "Grave",
                "playEffects": []
            },
            {
                "id": "card_basic",
                "upgradeCount": 1,
                "category": "MentalSkill",
                "stamina": 0,
                "playMovePositionType": "Grave",
                "playEffects": []
            },
            {
                "id": "card_trouble",
                "upgradeCount": 0,
                "category": "Trouble",
                "stamina": 0,
                "playMovePositionType": "Grave",
                "playEffects": []
            }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 2, "examTurnEndRecoveryStamina": 2, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({ "version": 2, "rules": { "fullPowerAutoEntry": 10 }, "tables": tables })).unwrap(),
        );

        let snap = OpenBoardSnapshot {
            setting_id: "p_exam_setting-1".into(),
            current_turn: 1,
            limit_turn: 3,
            random_state: 77,
            stamina: 20,
            max_stamina: 30,
            vocal_bonus_permil: 1000,
            dance_bonus_permil: 1000,
            visual_bonus_permil: 1000,
            turn_targets: vec!["vocal".into(); 3],
            playable_value_add_count: 1,
            hand: vec![make_card("card_tea"), make_card("card_basic")],
            deck: vec![make_card("card_basic"), make_card("card_basic")],
            status_effects: vec![json!({
                "className": "TriggerEffectStatusEffect",
                "triggerId": "e_trigger-exam_card_move_lost-p_card_search-target-_",
                "effects": [{ "id": "eff_create_trouble_top" }],
                "fromItem": true,
                "isCountLimited": false,
                "uses": -1
            })],
            ..Default::default()
        };

        let (mut eng, _) = snap.build_engine(&master).unwrap();
        eng.step(0).unwrap();
        // 1) `card_tea` upgraded `card_basic` in hand from +0 -> +1 despite `cardStatusType: "Unknown"` and `pickRangeType: "All"`.
        assert_eq!(eng.pools.hand.len(), 1);
        let remaining = eng.card(eng.pools.hand[0]);
        assert_eq!(remaining.id(), "card_basic");
        assert_eq!(remaining.upgrade_count(), 1);
        // 2) `card_tea` moved to Lost, firing `ExamCardMoveLost` and creating `card_trouble` at top of deck!
        assert_eq!(eng.pools.lost.len(), 1);
        assert_eq!(eng.card(eng.pools.deck[0]).id(), "card_trouble");
    }

    #[test]
    fn play_turn_count_interval_only_counts_matching_search_cards() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceCardSearch"] = data!([
            {
                "id": "p_card_search-mental_skill-target",
                "cardPositionType": "Target",
                "cardCategories": ["MentalSkill"],
                "cardStatusType": "Unknown",
                "staminaMinMaxType": "Unknown"
            }
        ]);
        tables["ProduceExamTrigger"] = data!([
            {
                "id": "e_trigger-exam_play_turn_count_interval-2-p_card_search-mental_skill-target",
                "phaseTypes": ["ProduceExamPhaseType_ExamPlayTurnCountInterval"],
                "phaseValues": [2],
                "produceCardSearchId": "p_card_search-mental_skill-target"
            }
        ]);
        tables["ProduceExamEffect"] = data!([
            {
                "id": "eff_mult_1000",
                "effectType": "ProduceExamEffectType_ExamLessonValueMultiple",
                "effectValue1": 1000,
                "effectTurn": 1
            }
        ]);
        tables["ProduceCard"] = data!([
            { "id": "card_men", "upgradeCount": 0, "category": "MentalSkill", "stamina": 0, "playMovePositionType": "Grave", "playEffects": [] },
            { "id": "card_act", "upgradeCount": 0, "category": "ActiveSkill", "stamina": 0, "playMovePositionType": "Grave", "playEffects": [] }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 2, "examTurnEndRecoveryStamina": 2, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({ "version": 2, "rules": { "fullPowerAutoEntry": 10 }, "tables": tables })).unwrap(),
        );

        // Sequence: Mental, Mental (fires #1 -> +1000), Active (must NOT count!), Mental (Mental #3 -> must NOT fire!)
        let snap = OpenBoardSnapshot {
            setting_id: "p_exam_setting-1".into(),
            current_turn: 1,
            limit_turn: 3,
            random_state: 11,
            stamina: 20,
            max_stamina: 30,
            vocal_bonus_permil: 1000,
            dance_bonus_permil: 1000,
            visual_bonus_permil: 1000,
            turn_targets: vec!["vocal".into(); 3],
            playable_value_add_count: 4,
            hand: vec![
                make_card("card_men"),
                make_card("card_men"),
                make_card("card_act"),
                make_card("card_men"),
            ],
            deck: vec![make_card("card_act"), make_card("card_act")],
            status_effects: vec![json!({
                "className": "TriggerEffectStatusEffect",
                "triggerId": "e_trigger-exam_play_turn_count_interval-2-p_card_search-mental_skill-target",
                "effects": [{ "id": "eff_mult_1000" }],
                "fromItem": true,
                "isCountLimited": false,
                "uses": -1
            })],
            ..Default::default()
        };

        let (mut eng, _) = snap.build_engine(&master).unwrap();
        eng.step(0).unwrap(); // Mental #1
        assert_eq!(eng.status_value("lessonParameterMultiple"), 0);
        eng.step(0).unwrap(); // Mental #2 -> fires!
        assert_eq!(eng.status_value("lessonParameterMultiple"), 1000);
        eng.step(0).unwrap(); // Active -> ignored by mental_skill filter
        assert_eq!(eng.status_value("lessonParameterMultiple"), 1000);
        eng.step(0).unwrap(); // Mental #3 -> must NOT fire a 2nd time!
        assert_eq!(eng.status_value("lessonParameterMultiple"), 1000);
    }

    #[test]
    fn non_strict_open_snapshot_resolves_pending_timers_without_crashing() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamEffect"] = data!([
            { "id": "eff_draw_1", "effectType": "ExamCardDraw", "effectValue1": 1, "effectCount": 1 },
            { "id": "eff_timer_1t", "effectType": "ProduceExamEffectType_ExamEffectTimer", "effectValue1": 1, "chainProduceExamEffectId": "eff_draw_1" },
            { "id": "eff_timer_2t", "effectType": "ProduceExamEffectType_ExamEffectTimer", "effectValue1": 2, "chainProduceExamEffectId": "eff_draw_1" }
        ]);
        tables["ProduceCard"] = data!([
            { "id": "card_blank", "upgradeCount": 0, "category": "ProduceCardCategory_ActiveSkill", "stamina": 0, "playEffects": [] }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 1, "examTurnEndRecoveryStamina": 2, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({ "version": 2, "rules": { "fullPowerAutoEntry": 10 }, "tables": tables })).unwrap(),
        );

        // Ambiguous pending timer WITHOUT fromExamEffectIds -> non-strict OpenBoardSnapshot must NOT crash!
        let mut snap = OpenBoardSnapshot {
            setting_id: "p_exam_setting-1".into(),
            current_turn: 2,
            limit_turn: 4,
            random_state: 99,
            stamina: 20,
            max_stamina: 30,
            vocal_bonus_permil: 1000,
            dance_bonus_permil: 1000,
            visual_bonus_permil: 1000,
            turn_targets: vec!["vocal".into(); 4],
            hand: vec![make_card("card_blank")],
            deck: vec![make_card("card_blank"), make_card("card_blank")],
            status_effects: vec![
                json!({
                    "className": "TriggerEffectStatusEffect",
                    "triggerId": "e_trigger-start_play",
                    "effects": [{ "id": "eff_draw_1" }],
                    "fromItem": true,
                    "isCountLimited": false,
                    "uses": -1
                }),
                json!({
                    "className": "TriggerEffectStatusEffect",
                    "triggerId": "",
                    "effects": [{ "id": "eff_draw_1" }],
                    "turnCount": 0,
                    "fromItem": false,
                    "isCountLimited": true,
                    "uses": 1
                }),
            ],
            ..Default::default()
        };
        assert!(snap.build_engine(&master).is_ok());

        // With explicit `fromExamEffectIds`, exact 2-turn delay is selected cleanly!
        snap.status_effects[1]["fromExamEffectIds"] = json!(["eff_timer_2t"]);
        assert!(snap.build_engine(&master).is_ok());
    }

    #[test]
    fn consuming_last_drink_as_planned_does_not_trigger_false_replan() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, true);
        snap.limit_turn = 2;
        let opts = SolveOptions {
            budget_ms: 80,
            threads: 2,
            objective: SearchObjective::MaxScore,
            ..Default::default()
        };
        let mut sess = OpenGnrpaSession::new();
        let d1 = sess.step(&master, &snap, &opts).unwrap();
        assert_eq!(d1.source, OpenDecisionSource::PlanSolve);
        assert!(matches!(d1.action, OpenAction::Drink { slot: 0 }));

        // Live game now has NO drinks left because we just drank slot 0 as planned!
        let mut snap_after_drink = snap.clone();
        snap_after_drink.drinks.clear();
        snap_after_drink.score += 30;
        let d2 = sess.step(&master, &snap_after_drink, &opts).unwrap();
        assert_eq!(
            d2.source,
            OpenDecisionSource::PlanCache,
            "drinking the last planned drink must NOT trigger drink-availability replan: {:?}",
            d2
        );
        assert_eq!(d2.drift_reason, None);
    }

    #[test]
    fn permuted_hand_replays_from_cache_with_remapped_index() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, true);
        snap.limit_turn = 2;
        let opts = SolveOptions {
            budget_ms: 80,
            threads: 2,
            objective: SearchObjective::MaxScore,
            ..Default::default()
        };
        let mut sess = OpenGnrpaSession::new();
        let d1 = sess.step(&master, &snap, &opts).unwrap();
        assert!(matches!(d1.action, OpenAction::Drink { slot: 0 }));

        // Swap hand[0] (card_heavy_score) and hand[1] (card_cheap_score) in live snapshot!
        let mut swapped = snap.clone();
        swapped.drinks.clear();
        swapped.score += 30;
        swapped.hand.swap(0, 1);
        let d2 = sess.step(&master, &swapped, &opts).unwrap();
        assert_eq!(
            d2.source,
            OpenDecisionSource::PlanCache,
            "permuted identical hand must replay from cache in 0ms: {:?}",
            d2
        );
        // card_heavy_score is now at index 1!
        assert_eq!(d2.action, OpenAction::Play { index: 1 });
    }

    #[test]
    fn live_support_cards_and_card_runtime_fields_serialize_into_board_json() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, false);
        snap.hand[0].effect_upgrade_levels = 1;
        snap.hand[0].is_move_effect_used_in_turn = true;
        snap.support_cards.push(OpenSupportCard {
            support_card_id: "s_card-00-001".into(),
            permil: 500,
            card_search_id: Some("p_card_search-active".into()),
            filter_parameter_type: Some("ProduceParameterType_Vocal".into()),
        });
        snap.turn_used_support_cards.push("s_card-00-001".into());

        let (board_json, _) = snap.to_board_json(&master);
        assert_eq!(board_json["supportCards"][0]["supportCardId"], "s_card-00-001");
        assert_eq!(board_json["supportCards"][0]["produceCardUpgradePermil"], 500);
        assert_eq!(board_json["supportCards"][0]["cardSearchId"], "p_card_search-active");
        assert_eq!(board_json["supportCards"][0]["filterParameterType"], "vocal");
        assert_eq!(board_json["initialUsedSupportCards"], json!(["s_card-00-001"]));
        assert_eq!(board_json["capture"]["pools"]["hand"][0]["effectUpgradeLevels"], 1);
        assert_eq!(board_json["capture"]["pools"]["hand"][0]["upgradedInExam"], true);
        assert_eq!(board_json["capture"]["pools"]["hand"][0]["_moveEffectUsedTurn"], 1);
    }

    #[test]
    fn lesson_placeholders_roll_supports_without_overriding_explicit_targets() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceCard"] = data!([
            {"id":"skill", "upgradeCount":1, "category":"MentalSkill", "playEffects":[]},
            {"id":"skill", "upgradeCount":2, "category":"MentalSkill", "playEffects":[]}
        ]);
        let master = Arc::new(Master::from_pack(data!({
            "version": 2,
            "rules": {"handLimit": 5, "fullPowerAutoEntry": 10},
            "tables": tables
        })).unwrap());
        let card = OpenCard { upgrade_count: 1, ..make_card("skill") };
        let mut snap = OpenBoardSnapshot {
            step_type: "LegendLessonVisualSp".into(),
            current_turn: 1,
            limit_turn: 3,
            stamina: 20,
            max_stamina: 30,
            random_state: 1,
            hand: vec![card.clone()],
            deck: vec![card; 6],
            turn_targets: vec!["unknown".into(), "Unknown".into(), "dance".into()],
            support_cards: vec![OpenSupportCard {
                support_card_id: "visual_support".into(),
                filter_parameter_type: Some("Visual".into()),
                permil: 1000,
                ..Default::default()
            }],
            ..Default::default()
        };
        let (mut board, _) = snap.build_engine(&master).unwrap();
        board.step(-1).unwrap();
        let mut rng = snap.random_state;
        Engine::next_rand_u32(&mut rng, 1000);
        assert_eq!(board.rng, rng);
        assert_eq!(board.card_at(board.pools.hand[0]).upgrade_count(), 2);
        board.step(-1).unwrap();
        assert_eq!(board.rng, rng, "explicit dance turn must not roll Visual");
        assert_eq!(board.card_at(board.pools.hand[0]).upgrade_count(), 1);

        snap.step_type = "AuditionFinal".into();
        snap.status_type = "Visual".into();
        let (mut exam, _) = snap.build_engine(&master).unwrap();
        exam.step(-1).unwrap();
        assert_eq!(exam.rng, snap.random_state, "do not infer an audition schedule");
    }

    #[test]
    fn hand_drift_reports_pre_replan_rng_and_hidden_growth() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, false);
        let (board, _) = snap.build_engine(&master).unwrap();
        let mut session = OpenGnrpaSession::new();
        session.plan = build_planned_queue(&board, &json!({"actions":[0]})).0;
        snap.hand[0].lesson_value_add = 15;
        snap.random_state = 7;
        let decision = session.step(&master, &snap, &SolveOptions {
            budget_ms: 80,
            ..Default::default()
        }).unwrap();
        assert_eq!(decision.source, OpenDecisionSource::PlanReplan);
        let drift = &decision.raw["handDrift"];
        assert_eq!(drift["plannedRandomState"], board.rng);
        assert_eq!(drift["randomState"], 7);
        assert_eq!(drift["planned"][0]["sig"]["lessonValueAdd"], 0);
        assert_eq!(drift["live"][0]["sig"]["lessonValueAdd"], 15);
    }

    #[test]
    fn lesson_zero_bonus_uses_1x_multiplier_not_10x() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, false);
        snap.vocal_bonus_permil = 0;
        snap.dance_bonus_permil = 0;
        snap.visual_bonus_permil = 0;
        snap.turn_targets.clear();
        snap.limit_turn = 1;

        let (board_json, _) = snap.to_board_json(&master);
        assert_eq!(board_json["attributePermils"]["vocal"], 1000);
        assert_eq!(board_json["attributePermils"]["dance"], 1000);
        assert_eq!(board_json["attributePermils"]["visual"], 1000);
        assert_eq!(board_json["extendLastTurnTarget"], true);

        let (mut eng, _) = snap.build_engine(&master).unwrap();
        eng.step(0).unwrap(); // card_heavy_score (+30 at 1x = 30, not 300)
        assert_eq!(eng.score_of(), 30);
    }

    #[test]
    fn finished_board_returns_err_never_end_turn() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(10, false);
        snap.score = 10; // already reached limit_border -> engine is finished
        let opts = SolveOptions {
            budget_ms: 40,
            threads: 1,
            objective: SearchObjective::MaxScore,
            ..Default::default()
        };
        let mut session = OpenGnrpaSession::new();
        let res = session.step(&master, &snap, &opts);
        assert!(res.is_err(), "finished board must return Err, not EndTurn");
    }

    #[test]
    fn score_drift_triggers_replan_instead_of_stale_cache() {
        let master = synthetic_master();
        let snap = sample_exam_snapshot(0, false);
        let opts = SolveOptions {
            budget_ms: 80,
            threads: 2,
            objective: SearchObjective::target_score(10),
            ..Default::default()
        };
        let mut session = OpenGnrpaSession::new();
        let d1 = session.step(&master, &snap, &opts).unwrap();
        assert_eq!(d1.source, OpenDecisionSource::PlanSolve);
        assert!(session.remaining_planned_moves() >= 1);

        // Simulate turn 2 with unexpected score=0 (drift from planned >=10).
        let mut drifted = snap.clone();
        drifted.current_turn = 2;
        drifted.score = 0;
        drifted.stamina = 19;
        let d2 = session.step(&master, &drifted, &opts).unwrap();
        assert_eq!(d2.source, OpenDecisionSource::PlanReplan);
        assert!(
            d2.drift_reason
                .as_deref()
                .is_some_and(|r| r.contains("score_drift")),
            "expected score_drift, got {:?}",
            d2.drift_reason
        );
    }

    #[test]
    fn dynamic_grow_cost_reduce_is_materialized_on_hydration() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamEffect"] = data!([
            { "id": "eff_score_10", "effectType": "ExamLesson", "effectValue1": 10, "effectCount": 1 }
        ]);
        tables["ProduceCardGrowEffect"] = data!([
            {
                "id": "g_cost_reduce_2",
                "effectType": "CostReduce",
                "value": 2
            }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "card_cost_5",
                "upgradeCount": 0,
                "category": "ProduceCardCategory_ActiveSkill",
                "stamina": 5,
                "playEffects": [{ "produceExamEffectId": "eff_score_10" }]
            }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 2, "examTurnEndRecoveryStamina": 2, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": { "fullPowerAutoEntry": 10 },
                "tables": tables
            }))
            .unwrap(),
        );
        let mut card = make_card("card_cost_5");
        card.dynamic_grow_effect_ids = vec!["g_cost_reduce_2".into()];
        let mut snap = sample_exam_snapshot(0, false);
        snap.stamina = 10;
        snap.limit_turn = 1;
        snap.hand = vec![card];
        snap.deck.clear();

        let (mut eng, _) = snap.build_engine(&master).unwrap();
        eng.step(0).unwrap();
        // Base cost 5 - 2 = 3 -> stamina 10 - 3 = 7.
        assert_eq!(eng.stamina, 7);
    }

    #[test]
    fn hand_copy_disambiguation_tracks_guid_and_grows_on_permutation() {
        let mut a = make_card("card_heavy_score");
        a.guid = Some("guid-a".into());
        a.dynamic_grow_effect_ids = vec!["g_a".into()];
        let mut b = make_card("card_heavy_score");
        b.guid = Some("guid-b".into());
        b.dynamic_grow_effect_ids = vec!["g_b".into()];

        let pm = PlannedMove {
            expected_turn: 1,
            expected_rng: 12345,
            expected_hand: vec![
                ("card_heavy_score".into(), 0),
                ("card_heavy_score".into(), 0),
            ],
            expected_hand_identities: vec![
                CardIdentity::from_open_card(&a),
                CardIdentity::from_open_card(&b),
            ],
            expected_score_now: 0,
            expected_score_parts_now: [0; 3],
            expected_stamina_now: 20,
            expected_remaining_plays: 1,
            expected_conc: 0,
            expected_good_turns: 0,
            expected_excellent_turns: 0,
            expected_lesson_mult: 0,
            action_card_id: Some("card_heavy_score+0".into()),
            action_code: 0, // planned to play copy A
            drink_id: None,
            selects: VecDeque::new(),
        };

        // Live hand swaps [B, A] -> must remap to index 1 (copy A).
        let mut snap = sample_exam_snapshot(0, false);
        snap.hand = vec![b.clone(), a.clone()];
        let live_ids: Vec<CardIdentity> = snap
            .hand
            .iter()
            .map(CardIdentity::from_open_card)
            .collect();
        assert!(same_hand_identity_multiset(
            &pm.expected_hand_identities,
            &live_ids
        ));
        assert_eq!(
            resolve_permuted_planned_action(&pm, &snap, &live_ids),
            Some(OpenAction::Play { index: 1 })
        );
    }

    #[test]
    fn step_select_with_candidates_remaps_swapped_and_rejects_mismatch() {
        let mut a = make_card("card_cheap_score");
        a.guid = Some("guid-a".into());
        let mut b = make_card("card_heavy_score");
        b.guid = Some("guid-b".into());
        let mut c = make_card("card_other");
        c.guid = Some("guid-c".into());

        let mut session = OpenGnrpaSession::new();
        session.pending_selects.push_back(PlannedSelect {
            indices: vec![0],
            selected_candidates: vec![CardIdentity::from_open_card(&a)],
        });
        // Swapped live modal [B, A] -> remaps to [1].
        let dec = session
            .step_select_with_candidates(&[b.clone(), a.clone()], 1, 1)
            .expect("should remap swapped candidate");
        assert_eq!(dec.action, OpenAction::Select { indices: vec![1] });

        // Mismatched live modal [B, C] -> invalidates and returns None.
        session.pending_selects.push_back(PlannedSelect {
            indices: vec![0],
            selected_candidates: vec![CardIdentity::from_open_card(&a)],
        });
        assert!(session.step_select_with_candidates(&[b, c], 1, 1).is_none());
    }

    #[test]
    fn status_effects_captured_empty_and_baseline_antidebuff_uses_and_empty_drink_slots() {
        let master = synthetic_master();
        let mut snap = sample_exam_snapshot(0, false);
        snap.status_effects_captured = true;
        snap.status_effects.clear();
        snap.drinks = vec![
            OpenDrink {
                id: "".into(),
                can_use: false,
            },
            OpenDrink {
                id: "drink_big".into(),
                can_use: true,
            },
        ];
        let (board_json, drink_slot_map) = snap.to_board_json(&master);
        assert_eq!(board_json["statusEffects"], json!([]));
        assert_eq!(drink_slot_map, vec![1]);
        assert_eq!(decode_action_code(-2, &drink_slot_map), OpenAction::Drink { slot: 1 });

        let baseline = build_baseline_statuses(&[json!({
            "type": "ProduceExamStatusType_AntiDebuff",
            "iconValue": 3,
            "turn": 0,
            "isTurnLimited": false
        })]);
        assert_eq!(baseline.len(), 1);
        assert_eq!(baseline[0]["kind"], "antiDebuff");
        assert_eq!(baseline[0]["value"], 3);
        assert_eq!(baseline[0]["uses"], 3);
    }

    #[test]
    fn replan_restores_per_copy_growth_intervals_and_exhausted_full_power() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceCard"] = data!([
            {"id":"play","upgradeCount":0,"category":"ActiveSkill","playEffects":[]},
            {"id":"interval","upgradeCount":0,"category":"ActiveSkill","produceCardStatusEnchantId":"every_two","playEffects":[]},
            {"id":"stance","upgradeCount":0,"category":"ActiveSkill","produceCardStatusEnchantId":"once","playEffects":[]}
        ]);
        tables["ProduceCardStatusEnchant"] = data!([
            {"id":"every_two","produceExamTriggerId":"two","produceCardGrowEffectIds":["add"],"triggerCount":3},
            {"id":"once","produceExamTriggerId":"full","produceCardGrowEffectIds":["add"],"triggerCount":1}
        ]);
        tables["ProduceExamTrigger"] = data!([
            {"id":"two","phaseTypes":["ProduceExamPhaseType_ExamPlayCountInterval"],"phaseValues":[2]},
            {"id":"full","phaseTypes":["ProduceExamPhaseType_ExamStanceChangeFullPower"]}
        ]);
        tables["ProduceCardGrowEffect"] = data!([
            {"id":"add","effectType":"ProduceCardGrowEffectType_LessonAdd","value":15}
        ]);
        let master = Arc::new(Master::from_pack(data!({
            "version":2,"rules":{"fullPowerAutoEntry":10,"handLimit":5},"tables":tables
        })).unwrap());
        let grown = |card: &str, id: &str, count, spent| OpenCard {
            growth_progress: Some(OpenGrowthProgress {
                id: id.into(), phase_count: Some(count), spend_count: Some(spent),
            }),
            lesson_value_add: 18,
            ..make_card(card)
        };
        let snap = OpenBoardSnapshot {
            current_turn: 6, limit_turn: 10, stamina: 30, max_stamina: 32,
            playable_value_add_count: 1,
            hand: vec![make_card("play"), grown("interval", "every_two", 3, 1)],
            grave: vec![grown("interval", "every_two", 5, 3)],
            deck: vec![grown("stance", "once", 0, 1), grown("interval", "wrong", 1, 3)],
            ..Default::default()
        };
        let (mut eng, _) = snap.build_engine(&master).unwrap();
        let board = serde_json::from_value(snap.to_board_json(&master).0).unwrap();
        let mut sim: crate::sim::SimCore =
            crate::sim::SimCore::from_opening_cell(Arc::clone(&master), board).unwrap();
        // Hand, then deck, then grave. A stale enchant ID must not override a new rule.
        for (i, (count, left)) in [(3, 2), (0, 0), (0, 3), (5, 0)].into_iter().enumerate() {
            assert_eq!(eng.enchantments[i].count, count);
            assert_eq!(eng.enchantments[i].remaining_uses(), Some(left));
            assert_eq!(sim.st.enchants[i].count as i32, count);
            assert_eq!(sim.st.enchants[i].charges as i32, left);
        }
        let hand = eng.pools.hand[1];
        let grave = eng.pools.grave[0];
        eng.step(0).unwrap();
        sim.play_card_inner(0, false, false, false).unwrap();
        assert_eq!(CardIdentity::from_engine_card(eng.card(hand), 6).sig.lesson_value_add, 33);
        assert_eq!(CardIdentity::from_engine_card(eng.card(grave), 6).sig.lesson_value_add, 18);
        assert_eq!(sim.st.enchants[0].charges, 1);
        assert_eq!(sim.st.enchants[3].charges, 0);
    }

    #[test]
    fn engine_and_simcore_hydrate_passive_limits_and_count_turn_identically() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamEffect"] = data!([
            { "id": "eff_bonus", "effectType": "ExamLesson", "effectValue1": 5, "effectCount": 1 }
        ]);
        tables["ProduceExamTrigger"] = data!([
            {
                "id": "trig_interval_2",
                "phaseTypes": ["ProduceExamPhaseType_ExamPlayTurnCountInterval"],
                "phaseValues": [2]
            }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 2, "examTurnEndRecoveryStamina": 2, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": { "fullPowerAutoEntry": 10 },
                "tables": tables
            }))
            .unwrap(),
        );
        let board = data!({
            "startTurn": 3,
            "limitTurn": 6,
            "skipInitialTurnStart": true,
            "strict": false,
            "statusEffects": [
                {
                    "triggerId": "trig_interval_2",
                    "effects": [{ "id": "eff_bonus" }],
                    "fromItem": true,
                    "isEncoreEnchant": true,
                    "isCountLimited": true,
                    "uses": 2,
                    "isTurnLimited": true,
                    "turn": 3,
                    "isCountInTurnLimited": true,
                    "limitCountInTurn": 2,
                    "limitCountInTurnRemain": 1,
                    "initialPhaseCounts": { "ProduceExamPhaseType_ExamPlayTurnCountInterval": 1 }
                }
            ]
        });
        let eng = Engine::new(Arc::clone(&master), board.clone()).unwrap();
        let sim: crate::sim::SimCore =
            crate::sim::SimCore::from_opening_cell(Arc::clone(&master), board).unwrap();
        assert_eq!(eng.enchantments.len(), 1);
        assert_eq!(eng.enchantments[0].count, 1);
        assert_eq!(eng.enchantments[0].count_turn, Some(3));
        assert_eq!(eng.enchantments[0].fired_turn, 3);
        assert_eq!(eng.enchantments[0].fired_this_turn, 1);
        assert_eq!(eng.enchantments[0].rule().per_turn_limit, 2);
        assert!(eng.enchantments[0].rule().encore);
        assert_eq!(eng.enchantments[0].rule().expires_turn, Some(5));

        assert_eq!(sim.st.n_enchants, 1);
        let fe = sim.st.enchants[0];
        assert_eq!(fe.count, 1);
        assert_eq!(fe.count_turn, 3);
        assert_eq!(fe.fired_turn, 3);
        assert_eq!(fe.fired_this_turn, 1);
        assert_eq!(fe.per_turn_limit, 2);
        assert_ne!(fe.flags & crate::sim::state::ENC_ENCORE, 0);
        assert_eq!(fe.expires_turn, 5);
    }

    #[test]
    fn gimmick_card_search_count_up_not_gates_tower_stage_27_buff() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceCardSearch"] = data!([
            {
                "id": "ssr_lost",
                "cardPositionType": "ProduceCardPositionType_Lost",
                "cardRarities": ["ProduceCardRarity_Ssr"]
            }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "card_ssr",
                "upgradeCount": 0,
                "name": "SSR Card",
                "rarity": "ProduceCardRarity_Ssr",
                "category": "ProduceCardCategory_ActiveSkill",
                "playEffects": [{ "produceExamEffectId": "eff_hit" }]
            }
        ]);
        tables["ProduceExamEffect"] = data!([
            {
                "id": "eff_hit",
                "effectType": "ProduceExamEffectType_ExamLesson",
                "effectValue1": 100,
                "effectCount": 1
            },
            {
                "id": "eff_t12_buff",
                "effectType": "ProduceExamEffectType_ExamLessonValueMultiple",
                "effectValue1": 750,
                "effectTurn": 1
            }
        ]);
        tables["ProduceExamGimmickEffectGroup"] = data!([
            {
                "id": "gimmick_tower_27",
                "startTurn": 12,
                "fieldStatusType": "ProduceExamFieldStatusType_CardSearchCountUp",
                "fieldStatusValue": 6,
                "fieldStatusCheckType": "ProduceExamTriggerCheckType_Not",
                "fieldStatusProduceCardSearchId": "ssr_lost",
                "produceExamEffectId": "eff_t12_buff"
            }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 1, "examTurnEndRecoveryStamina": 0, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": { "fullPowerAutoEntry": 10, "handLimit": 5 },
                "tables": tables
            }))
            .unwrap(),
        );

        let compiled = compile_gimmick_group_from_master(&master, "gimmick_tower_27");
        assert_eq!(compiled.len(), 1);
        assert_eq!(compiled[0]["condition"]["searchId"], "ssr_lost");
        assert_eq!(compiled[0]["condition"]["kind"], "CardSearchCountUp");
        assert_eq!(compiled[0]["condition"]["value"], 6);
        assert_eq!(compiled[0]["condition"]["check"], "Not");

        let run_case = |lost_count: usize| -> (i32, i32) {
            let lost: Vec<Value> = (0..lost_count)
                .map(|i| json!({ "id": "card_ssr", "guid": format!("lost_{i}") }))
                .collect();
            let board_val = json!({
                "startTurn": 11,
                "limitTurn": 12,
                "drawPerTurn": 1,
                "playPerTurn": 1,
                "handLimit": 5,
                "randomState": 1,
                "skipInitialTurnStart": true,
                "strict": false,
                "stamina": 20,
                "maxStamina": 20,
                "turnTargets": vec!["vocal"; 12],
                "turnPermils": vec![1000; 12],
                "attributePermils": { "vocal": 1000, "dance": 1000, "visual": 1000 },
                "turnGimmicks": compiled,
                "capture": {
                    "currentTurn": 11,
                    "stamina": 20,
                    "maxStamina": 20,
                    "pools": {
                        "hand": [],
                        "deck": [{ "id": "card_ssr", "guid": "deck_0" }],
                        "grave": [],
                        "lost": lost,
                        "hold": []
                    }
                }
            });
            let board: Cell = serde_json::from_value(board_val).unwrap();
            let mut sim: crate::sim::SimCore = crate::sim::SimCore::from_opening_cell(Arc::clone(&master), board).unwrap();
            sim.end_turn(false, true).unwrap();
            assert_eq!(sim.st.turn, 12);
            let mult = sim.nn_layer_val(crate::status::Kind::lessonParameterMultiple);
            let before = sim.score_of();
            sim.play_card_inner(0, false, false, false).unwrap();
            (mult, sim.score_of() - before)
        };
        // 6 SSR cards in lost -> Not(count >= 6) is FALSE -> gimmick must NOT fire.
        let (mult6, score6) = run_case(6);
        assert_eq!(mult6, 0);
        assert_eq!(score6, 100);

        // 5 SSR cards in lost -> Not(count >= 6) is TRUE -> gimmick fires (+750 permil = 1.75x).
        let (mult5, score5) = run_case(5);
        assert_eq!(mult5, 750);
        assert_eq!(score5, 175);
    }

    #[test]
    fn gimmick_parameter_buff_multiple_per_turn_up_gates_on_active_status() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamEffect"] = data!([
            {
                "id": "eff_cond_buff",
                "effectType": "ProduceExamEffectType_ExamLessonValueMultiple",
                "effectValue1": 500,
                "effectTurn": 1
            }
        ]);
        tables["ProduceExamGimmickEffectGroup"] = data!([
            {
                "id": "gimmick_pbpt",
                "startTurn": 2,
                "fieldStatusType": "ProduceExamFieldStatusType_ParameterBuffMultiplePerTurnUp",
                "fieldStatusValue": 1,
                "fieldStatusCheckType": "ProduceExamTriggerCheckType_Unknown",
                "produceExamEffectId": "eff_cond_buff"
            }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 0, "examTurnEndRecoveryStamina": 0, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": { "fullPowerAutoEntry": 10 },
                "tables": tables
            }))
            .unwrap(),
        );

        let compiled = compile_gimmick_group_from_master(&master, "gimmick_pbpt");
        let run_case = |has_pbpt: bool| -> i32 {
            let se = if has_pbpt {
                json!([{ "type": "ParameterBuffMultiplePerTurn", "turn": 3, "iconValue": 3 }])
            } else {
                json!([])
            };
            let board_val = json!({
                "startTurn": 1,
                "limitTurn": 3,
                "skipInitialTurnStart": true,
                "strict": false,
                "turnTargets": ["vocal", "vocal", "vocal"],
                "turnPermils": [1000, 1000, 1000],
                "turnGimmicks": compiled,
                "statusEffects": se,
                "capture": { "currentTurn": 1, "stamina": 20, "maxStamina": 20, "pools": {} }
            });
            let board: Cell = serde_json::from_value(board_val).unwrap();
            let mut sim: crate::sim::SimCore = crate::sim::SimCore::from_opening_cell(Arc::clone(&master), board).unwrap();
            sim.end_turn(false, true).unwrap();
            assert_eq!(sim.st.turn, 2);
            sim.nn_layer_val(crate::status::Kind::lessonParameterMultiple)
        };
        assert_eq!(run_case(false), 0);
        assert_eq!(run_case(true), 500);
    }

    #[test]
    fn engine_and_simcore_hydrate_value_buffs_and_search_scoped_effects_identically() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceCardSearch"] = data!([
            {
                "id": "search_active",
                "cardCategories": ["ProduceCardCategory_ActiveSkill"]
            }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "card_act",
                "upgradeCount": 0,
                "name": "Act Hit",
                "category": "ProduceCardCategory_ActiveSkill",
                "playEffects": [{ "produceExamEffectId": "eff_hit" }]
            },
            {
                "id": "card_fp",
                "upgradeCount": 0,
                "name": "Enter Full Power",
                "category": "ProduceCardCategory_MentalSkill",
                "playEffects": [{ "produceExamEffectId": "eff_fp" }]
            }
        ]);
        tables["ProduceExamEffect"] = data!([
            {
                "id": "eff_hit",
                "effectType": "ProduceExamEffectType_ExamLesson",
                "effectValue1": 100,
                "effectCount": 1
            },
            {
                "id": "eff_fp",
                "effectType": "ProduceExamEffectType_ExamFullPower"
            }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 0, "examTurnEndRecoveryStamina": 0, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": {
                    "fullPowerAutoEntry": 10,
                    "examFullPowerLessonValueMultiplePermil": 2000,
                    "examGimmickParameterDebuffPermil": 500,
                    "preservationReleaseEnthusiastic1": 8
                },
                "tables": tables
            }))
            .unwrap(),
        );

        let status_effects = data!([
            {
                "type": "EnthusiasticMultiple",
                "className": "EnthusiasticMultipleStatusEffect",
                "value": 1500,
                "iconValue": 3,
                "turn": 3
            },
            {
                "type": "FullPowerLessonMultipleAdditive",
                "value": 500,
                "iconValue": 2,
                "turn": 2
            },
            {
                "type": "ParameterDebuff",
                "turn": 2,
                "iconValue": 2
            },
            {
                "type": "PlayCountBuff",
                "className": "PlayCountBuffStatusEffect",
                "value": 1,
                "uses": 1,
                "turn": 1,
                "searchId": "search_active"
            },
            {
                "type": "Unknown",
                "className": "EnthusiasticStatusEffect",
                "value": 12,
                "iconValue": 2,
                "turn": 2
            }
        ]);

        let board = data!({
            "startTurn": 3,
            "limitTurn": 6,
            "playPerTurn": 2,
            "skipInitialTurnStart": true,
            "strict": false,
            "stamina": 20,
            "maxStamina": 20,
            "stance": { "type": 2, "step": 1 },
            "turnTargets": ["vocal", "vocal", "vocal", "vocal", "vocal", "vocal"],
            "turnPermils": [1000, 1000, 1000, 1000, 1000, 1000],
            "attributePermils": { "vocal": 1000, "dance": 1000, "visual": 1000 },
            "statusEffects": status_effects,
            "capture": {
                "currentTurn": 3,
                "stamina": 20,
                "maxStamina": 20,
                "stance": { "type": 2, "step": 1 },
                "pools": {
                    "hand": [
                        { "id": "card_fp", "guid": "c0" },
                        { "id": "card_act", "guid": "c1" }
                    ],
                    "deck": [],
                    "grave": [],
                    "lost": [],
                    "hold": []
                }
            }
        });

        let mut eng = Engine::new(Arc::clone(&master), board.clone()).unwrap();
        let mut sim: crate::sim::SimCore = crate::sim::SimCore::from_opening_cell(Arc::clone(&master), board).unwrap();

        // Verify hydrated status values directly on both Engine and SimCore.
        assert_eq!(sim.nn_layer_val(crate::status::Kind::enthusiasticMultiple), 1500);
        assert_eq!(sim.nn_layer_val(crate::status::Kind::fullPowerLessonAdditive), 500);
        assert!(sim.nn_has_layer(crate::status::Kind::parameterDebuff));
        assert_eq!(sim.nn_layer_val(crate::status::Kind::effectPlayCountBuff), 1);
        assert_eq!(sim.nn_layer_val(crate::status::Kind::zeal), 12);

        assert_eq!(eng.status_value("enthusiasticMultiple"), 1500);
        assert_eq!(eng.status_value("fullPowerLessonAdditive"), 500);
        assert!(eng.has("parameterDebuff"));
        assert_eq!(eng.status_value("effectPlayCountBuff"), 1);
        assert_eq!(eng.status_value("zeal"), 12);

        // Play card_fp (MentalSkill: should NOT consume search_active PlayCountBuff;
        // releases Preservation(1) into FullPower(1), gaining ceil(8 * (1 + 1.5)) = 20 gimmick_zeal).
        // Then play card_act (ActiveSkill: consumes PlayCountBuff -> hits twice;
        // each hit: base = 100 + 12 (zeal) + 20 (gimmick_zeal) = 132,
        // parameterDebuff = 0.5x, fullPower stance = 2.0 + 0.5 (fullPowerLessonAdditive) = 2.5x ->
        // ceil(132 * 0.5 * 2.5) = 165 per hit -> 330 total).
        eng.step(0).unwrap();
        sim.play_card_inner(0, false, false, false).unwrap();
        assert_eq!(sim.st.gimmick_zeal, 20);
        assert_eq!(eng.gimmick_zeal, 20);
        assert!(sim.nn_has_layer(crate::status::Kind::effectPlayCountBuff));

        eng.step(0).unwrap();
        sim.play_card_inner(0, false, false, false).unwrap();
        assert!(!sim.nn_has_layer(crate::status::Kind::effectPlayCountBuff));
        assert_eq!(sim.score_of(), 330);
        assert_eq!(eng.score_of(), 330);
    }

    #[test]
    fn hydrated_stance_specific_locks_block_stance_changes_in_engine_and_simcore() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamEffect"] = data!([
            { "id": "eff_conc", "effectType": "ProduceExamEffectType_ExamConcentration", "effectValue1": 1 },
            { "id": "eff_pres", "effectType": "ProduceExamEffectType_ExamPreservation", "effectValue1": 1 },
            { "id": "eff_fp", "effectType": "ProduceExamEffectType_ExamFullPower" }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "card_conc",
                "upgradeCount": 0,
                "name": "To Conc",
                "category": "ProduceCardCategory_MentalSkill",
                "playEffects": [{ "produceExamEffectId": "eff_conc" }]
            },
            {
                "id": "card_pres",
                "upgradeCount": 0,
                "name": "To Pres",
                "category": "ProduceCardCategory_MentalSkill",
                "playEffects": [{ "produceExamEffectId": "eff_pres" }]
            },
            {
                "id": "card_fp",
                "upgradeCount": 0,
                "name": "To FP",
                "category": "ProduceCardCategory_MentalSkill",
                "playEffects": [{ "produceExamEffectId": "eff_fp" }]
            }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 0, "examTurnEndRecoveryStamina": 0, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": { "fullPowerAutoEntry": 10 },
                "tables": tables
            }))
            .unwrap(),
        );

        let cases = [
            ("StanceLockConcentration", "stanceLockConcentration", "card_conc", "card_pres", 2),
            ("StanceLockFullPower", "stanceLockFullPower", "card_fp", "card_conc", 1),
            ("StanceLockPreservation", "stanceLockPreservation", "card_pres", "card_conc", 1),
        ];
        for (se_type, expected_kind, blocked_card, allowed_card, allowed_ty) in cases {
            // Baseline projection must also emit value >= 1 (even when live iconValue/value is 0).
            let baseline = build_baseline_statuses(&[json!({
                "type": se_type,
                "turn": 2,
                "iconValue": 0
            })]);
            assert_eq!(baseline.len(), 1);
            assert_eq!(baseline[0]["kind"], expected_kind);
            assert!(baseline[0]["value"].as_i64().unwrap() >= 1);

            let board = data!({
                "startTurn": 1,
                "limitTurn": 3,
                "playPerTurn": 2,
                "skipInitialTurnStart": true,
                "strict": false,
                "turnTargets": ["vocal", "vocal", "vocal"],
                "turnPermils": [1000, 1000, 1000],
                "statusEffects": [
                    { "type": se_type, "turn": 2, "iconValue": 0 }
                ],
                "capture": {
                    "currentTurn": 1,
                    "stamina": 20,
                    "maxStamina": 20,
                    "pools": {
                        "hand": [
                            { "id": blocked_card, "upgradeCount": 0 },
                            { "id": allowed_card, "upgradeCount": 0 }
                        ]
                    }
                }
            });
            let mut eng = Engine::new(Arc::clone(&master), board.clone()).unwrap();
            let mut sim: crate::sim::SimCore =
                crate::sim::SimCore::from_opening_cell(Arc::clone(&master), board).unwrap();

            // Playing the locked stance card must be blocked (stance stays 0).
            eng.step(0).unwrap();
            sim.play_card_inner(0, false, false, false).unwrap();
            assert_eq!(eng.stance.ty, 0, "Engine must block {se_type}");
            assert_eq!(sim.st.stance_ty, 0, "SimCore must block {se_type}");

            // Playing an unlocked stance card must still succeed.
            eng.step(0).unwrap();
            sim.play_card_inner(0, false, false, false).unwrap();
            assert_eq!(eng.stance.ty, allowed_ty, "Engine must allow non-locked stance for {se_type}");
            assert_eq!(sim.st.stance_ty as i32, allowed_ty, "SimCore must allow non-locked stance for {se_type}");
        }
    }

    #[test]
    fn hydrated_live_passive_turn_1_fires_on_current_turn_and_expires_next_turn() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamTrigger"] = data!([
            {
                "id": "trig_card_play",
                "phaseTypes": ["ProduceExamPhaseType_ExamCardPlay"]
            }
        ]);
        tables["ProduceExamEffect"] = data!([
            {
                "id": "eff_bonus_50",
                "effectType": "ProduceExamEffectType_ExamLessonFix",
                "effectValue1": 50
            }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "card_noop",
                "upgradeCount": 0,
                "name": "Noop",
                "category": "ProduceCardCategory_MentalSkill",
                "playEffects": []
            }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 1, "examTurnEndRecoveryStamina": 0, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": { "fullPowerAutoEntry": 10, "handLimit": 5 },
                "tables": tables
            }))
            .unwrap(),
        );

        let board = data!({
            "startTurn": 3,
            "limitTurn": 5,
            "drawPerTurn": 1,
            "skipInitialTurnStart": true,
            "strict": false,
            "autoEndTurn": false,
            "turnTargets": ["vocal", "vocal", "vocal", "vocal", "vocal"],
            "turnPermils": [1000, 1000, 1000, 1000, 1000],
            "statusEffects": [
                {
                    "triggerId": "trig_card_play",
                    "effects": [{ "id": "eff_bonus_50" }],
                    "fromItem": false,
                    "isTurnLimited": true,
                    "turn": 1
                }
            ],
            "capture": {
                "currentTurn": 3,
                "stamina": 20,
                "maxStamina": 20,
                "pools": {
                    "hand": [{ "id": "card_noop", "upgradeCount": 0 }],
                    "deck": [{ "id": "card_noop", "upgradeCount": 0 }]
                }
            }
        });
        let mut eng = Engine::new(Arc::clone(&master), board.clone()).unwrap();
        let mut sim: crate::sim::SimCore =
            crate::sim::SimCore::from_opening_cell(Arc::clone(&master), board).unwrap();

        assert_eq!(eng.enchantments[0].rule().expires_turn, Some(3));
        assert_eq!(sim.st.enchants[0].expires_turn, 3);

        // Turn 3: passive with remaining turn=1 MUST fire.
        eng.step(0).unwrap();
        sim.play_card_inner(0, false, false, false).unwrap();
        assert_eq!(eng.score_of(), 50);
        assert_eq!(sim.score_of(), 50);

        // Advance to Turn 4: passive MUST have expired and NOT fire.
        eng.step(-1).unwrap();
        sim.end_turn(false, true).unwrap();
        assert_eq!(eng.turn, 4);
        assert_eq!(sim.st.turn, 4);

        eng.step(0).unwrap();
        sim.play_card_inner(0, false, false, false).unwrap();
        assert_eq!(eng.score_of(), 50);
        assert_eq!(sim.score_of(), 50);
    }

    #[test]
    fn dynamic_grow_lesson_add_replay_no_spurious_drift_no_double_count_and_skips_unknown() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamEffect"] = data!([
            {
                "id": "eff_hit_20",
                "effectType": "ProduceExamEffectType_ExamLesson",
                "effectValue1": 20,
                "effectCount": 1
            },
            {
                "id": "eff_grant_grow",
                "effectType": "ProduceExamEffectType_ExamAddGrowEffect",
                "produceCardGrowEffectIds": ["g_effect-lesson_add-18"]
            }
        ]);
        tables["ProduceCardGrowEffect"] = data!([
            {
                "id": "g_effect-lesson_add-18",
                "effectType": "ProduceCardGrowEffectType_LessonAdd",
                "value": 18
            },
            {
                "id": "g_effect-lesson_hit-1",
                "effectType": "ProduceCardGrowEffectType_LessonCountAdd",
                "value": 1
            },
            {
                "id": "g_cost_down",
                "effectType": "ProduceCardGrowEffectType_CostReduce",
                "value": 2
            }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "card_hit",
                "upgradeCount": 0,
                "name": "Hit 20",
                "category": "ProduceCardCategory_ActiveSkill",
                "stamina": 4,
                "playEffects": [{ "produceExamEffectId": "eff_hit_20" }]
            },
            {
                "id": "card_cheap",
                "upgradeCount": 0,
                "name": "Cheap Hit",
                "category": "ProduceCardCategory_ActiveSkill",
                "stamina": 4,
                "playEffects": [{ "produceExamEffectId": "eff_hit_20" }]
            }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 0, "examTurnEndRecoveryStamina": 0, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": { "fullPowerAutoEntry": 10 },
                "tables": tables
            }))
            .unwrap(),
        );

        // (a) Non-strict hydration skips unrecognized grow IDs without erroring.
        let mut snap_unknown = sample_exam_snapshot(0, false);
        snap_unknown.limit_turn = 1;
        snap_unknown.stamina = 20;
        snap_unknown.max_stamina = 20;
        snap_unknown.deck.clear();
        let mut card_unknown = make_card("card_hit");
        card_unknown.dynamic_grow_effect_ids = vec![
            "g_effect-lesson_add-18".into(),
            "g_unknown_live_only".into(),
        ];
        card_unknown.lesson_value_add = 0;
        snap_unknown.hand = vec![card_unknown];
        let (mut eng_u, _) = snap_unknown.build_engine(&master).unwrap();
        let (board_u_val, _) = snap_unknown.to_board_json(&master);
        let board_u: Cell = serde_json::from_value(board_u_val).unwrap();
        let mut sim_u: crate::sim::SimCore =
            crate::sim::SimCore::from_opening_cell(Arc::clone(&master), board_u).unwrap();
        eng_u.step(0).unwrap();
        sim_u.play_card_inner(0, false, false, false).unwrap();
        assert_eq!(eng_u.score_of(), 38);
        assert_eq!(sim_u.score_of(), 38);

        // (b) Explicit non-zero lessonValueAdd / lessonHitAdd is NOT double-counted with LessonAdd / LessonCountAdd.
        let mut snap_explicit = sample_exam_snapshot(0, false);
        snap_explicit.limit_turn = 1;
        snap_explicit.stamina = 20;
        snap_explicit.max_stamina = 20;
        snap_explicit.deck.clear();
        let mut card_explicit = make_card("card_hit");
        card_explicit.dynamic_grow_effect_ids = vec![
            "g_effect-lesson_add-18".into(),
            "g_effect-lesson_hit-1".into(),
        ];
        card_explicit.lesson_value_add = 18;
        card_explicit.lesson_hit_add = 1;
        snap_explicit.hand = vec![card_explicit];
        let (mut eng_e, _) = snap_explicit.build_engine(&master).unwrap();
        let (board_e_val, _) = snap_explicit.to_board_json(&master);
        let board_e: Cell = serde_json::from_value(board_e_val).unwrap();
        let mut sim_e: crate::sim::SimCore =
            crate::sim::SimCore::from_opening_cell(Arc::clone(&master), board_e).unwrap();
        assert_eq!(eng_e.card(eng_e.pools.hand[0]).lesson_value_add(), 18);
        assert_eq!(eng_e.card(eng_e.pools.hand[0]).lesson_hit_add(), 1);
        eng_e.step(0).unwrap();
        sim_e.play_card_inner(0, false, false, false).unwrap();
        // (20 + 18) * (1 + 1) = 76 (NOT (20 + 36) * 3 = 168).
        assert_eq!(eng_e.score_of(), 76);
        assert_eq!(sim_e.score_of(), 76);

        // (c) Cached replay with live `lesson_value_add == 0` + `dynamic_grow_effect_ids: [LessonAdd]`
        // AND a materialized non-LessonAdd grow (`g_cost_down`) must NOT trigger a spurious hand mismatch.
        let mut card1 = make_card("card_hit");
        card1.guid = Some("guid-hit".into());
        card1.dynamic_grow_effect_ids = vec!["g_effect-lesson_add-18".into()];
        card1.lesson_value_add = 0;

        let mut card2 = make_card("card_cheap");
        card2.guid = Some("guid-cheap".into());
        card2.dynamic_grow_effect_ids = vec!["g_cost_down".into()];
        card2.lesson_value_add = 0;

        let mut snap1 = sample_exam_snapshot(0, false);
        snap1.limit_turn = 1;
        snap1.stamina = 20;
        snap1.max_stamina = 20;
        snap1.playable_value_add_count = 1; // 2 plays this turn
        snap1.hand = vec![card1.clone(), card2.clone()];
        snap1.deck.clear();

        // Verify materialized `g_cost_down` is NOT duplicated in `visible_grow_ids()`.
        let (eng_check, _) = snap1.build_engine(&master).unwrap();
        let id_card1 = CardIdentity::from_engine_card(eng_check.card(eng_check.pools.hand[0]), 1);
        let id_card2 = CardIdentity::from_engine_card(eng_check.card(eng_check.pools.hand[1]), 1);
        assert_eq!(id_card1.sig.lesson_value_add, 18);
        assert!(id_card1.matches(&CardIdentity::from_open_card(&card1)));
        assert_eq!(id_card2.sig.dynamic_grow_effect_ids, vec!["g_cost_down".to_string()]);
        assert!(id_card2.matches(&CardIdentity::from_open_card(&card2)));

        // Verify `CardIdentity::from_cell` surfaces runtime `addedGrows` without duplicating `_fromDynamic`.
        let mut cell_card2 = eng_check.card(eng_check.pools.hand[1]).to_cell();
        assert_eq!(
            CardIdentity::from_cell(&cell_card2, 1).sig.dynamic_grow_effect_ids,
            vec!["g_cost_down".to_string()]
        );
        cell_card2["addedGrows"]
            .as_array_mut()
            .unwrap()
            .push(data!({ "growEffectId": "g_effect-lesson_add-18", "growType": "LessonAdd", "value": 18 }));
        assert_eq!(
            CardIdentity::from_cell(&cell_card2, 1).sig.dynamic_grow_effect_ids,
            vec!["g_cost_down".to_string(), "g_effect-lesson_add-18".to_string()]
        );

        // Full OpenGnrpaSession cached replay across two plays on the same turn.
        let mut session = OpenGnrpaSession::new();
        let opts = SolveOptions {
            level: 1,
            inner_iter: 8,
            ..SolveOptions::default()
        };
        let dec1 = session.step(&master, &snap1, &opts).unwrap();
        assert_eq!(dec1.source, OpenDecisionSource::PlanSolve);
        let OpenAction::Play { index: played_idx } = dec1.action else {
            panic!("expected Play on move 1, got {:?}", dec1.action);
        };

        // Build live post-move-1 snapshot keeping `lesson_value_add == 0` (live Unity payload shape).
        let mut snap2 = snap1.clone();
        snap2.hand.remove(played_idx);
        snap2.turn_card_play_count = 1;
        snap2.playable_value_add_count = 0;
        if played_idx == 0 {
            snap2.score += 38;
            snap2.stamina -= 4;
        } else {
            snap2.score += 20;
            snap2.stamina -= 2; // cost 4 - 2 (g_cost_down)
        }
        let dec2 = session.step(&master, &snap2, &opts).unwrap();
        assert_eq!(
            dec2.source,
            OpenDecisionSource::PlanCache,
            "cached replay must not drift on lesson_value_add=0 + LessonAdd dynamic grow (drift={:?})",
            dec2.drift_reason
        );
        assert_eq!(dec2.drift_reason, None);
        assert_eq!(dec2.action, OpenAction::Play { index: 0 });
    }

    #[test]
    fn empty_drink_slot_duplicate_drink_mixed_can_use_and_guided_matching() {
        let master = synthetic_master();

        // 1. Empty drink slot JSON `{"id": ""}` deserializes with default `can_use: true`,
        //    yet must NEVER be considered playable or block final-turn PlanCache EndTurn.
        let empty_drink: OpenDrink = serde_json::from_value(json!({ "id": "" })).unwrap();
        assert!(empty_drink.can_use);
        let mut snap = sample_exam_snapshot(0, false);
        snap.current_turn = 2;
        snap.limit_turn = 2;
        snap.is_turn_card_play_end = true;
        snap.drinks = vec![empty_drink];
        assert!(!is_action_playable_in_snapshot(&OpenAction::Drink { slot: 0 }, &snap));

        let mut session = OpenGnrpaSession::new();
        session.expected_score = Some(100);
        let dec = session
            .step(&master, &snap, &SolveOptions::default())
            .unwrap();
        assert_eq!(dec.action, OpenAction::EndTurn);
        assert_eq!(dec.source, OpenDecisionSource::PlanCache);
        assert_eq!(dec.raw["mode"], "plan-cache-final-end");

        // 2. Duplicate drink IDs with `[can_use: false, can_use: true]` must map to slot 1.
        let mut snap_dup = sample_exam_snapshot(0, false);
        snap_dup.drinks = vec![
            OpenDrink {
                id: "drink_big".into(),
                can_use: false,
            },
            OpenDrink {
                id: "drink_big".into(),
                can_use: true,
            },
        ];
        let (_, drink_slot_map) = snap_dup.to_board_json(&master);
        assert_eq!(drink_slot_map, vec![1]);
        assert_eq!(
            decode_action_code(-2, &drink_slot_map),
            OpenAction::Drink { slot: 1 }
        );
        assert!(is_action_playable_in_snapshot(&OpenAction::Drink { slot: 1 }, &snap_dup));
        assert!(!is_action_playable_in_snapshot(&OpenAction::Drink { slot: 0 }, &snap_dup));

        // 3. Unguided planned entry must not greedily steal a guided copy's live slot.
        let unguided = make_card("card_heavy_score");
        let mut g1 = make_card("card_heavy_score");
        g1.guid = Some("guid-1".into());
        let mut g2 = make_card("card_heavy_score");
        g2.guid = Some("guid-2".into());

        let planned = vec![
            CardIdentity::from_open_card(&unguided),
            CardIdentity::from_open_card(&g1),
        ];
        let live = vec![
            CardIdentity::from_open_card(&g1),
            CardIdentity::from_open_card(&g2),
        ];
        assert!(same_hand_identity_multiset(&planned, &live));

        let mut sel_session = OpenGnrpaSession::new();
        sel_session.pending_selects.push_back(PlannedSelect {
            indices: vec![0, 1],
            selected_candidates: planned,
        });
        let sel_dec = sel_session
            .step_select_with_candidates(&[g1, g2], 2, 2)
            .expect("guided candidate must not be stolen by unguided planned entry");
        assert_eq!(sel_dec.action, OpenAction::Select { indices: vec![1, 0] });
    }

    #[test]
    fn materialized_dynamic_grow_then_mid_plan_add_grow_matches_unity_merged_signature() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceCardSearch"] = data!([
            {
                "id": "search_hand",
                "cardPositionType": "ProduceCardPositionType_Hand"
            }
        ]);
        tables["ProduceExamEffect"] = data!([
            {
                "id": "eff_hit_20",
                "effectType": "ProduceExamEffectType_ExamLesson",
                "effectValue1": 20,
                "effectCount": 1
            },
            {
                "id": "eff_toughness",
                "effectType": "ProduceExamEffectType_ExamAddGrowEffect",
                "produceCardSearchId": "search_hand",
                "pickRangeType": "ProducePickRangeType_All",
                "produceCardGrowEffectIds": ["g_effect-lesson_add-14", "g_effect-cost_add-1"]
            }
        ]);
        tables["ProduceCardGrowEffect"] = data!([
            {
                "id": "g_effect-lesson_add-1",
                "effectType": "ProduceCardGrowEffectType_LessonAdd",
                "value": 1
            },
            {
                "id": "g_effect-lesson_add-14",
                "effectType": "ProduceCardGrowEffectType_LessonAdd",
                "value": 14
            },
            {
                "id": "g_effect-cost_add-1",
                "effectType": "ProduceCardGrowEffectType_CostAdd",
                "value": 1
            },
            {
                "id": "g_cost_down",
                "effectType": "ProduceCardGrowEffectType_CostReduce",
                "value": 2
            }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "card_tough",
                "upgradeCount": 0,
                "name": "Toughness",
                "category": "ProduceCardCategory_ActiveSkill",
                "stamina": 1,
                "playEffects": [{ "produceExamEffectId": "eff_toughness" }]
            },
            {
                "id": "card_target",
                "upgradeCount": 0,
                "name": "Target Hit",
                "category": "ProduceCardCategory_ActiveSkill",
                "stamina": 4,
                "playEffects": [{ "produceExamEffectId": "eff_hit_20" }]
            }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 0, "examTurnEndRecoveryStamina": 0, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": { "fullPowerAutoEntry": 10 },
                "tables": tables
            }))
            .unwrap(),
        );

        let mut card_tough = make_card("card_tough");
        card_tough.guid = Some("guid-tough".into());

        let mut card_target = make_card("card_target");
        card_target.guid = Some("guid-target".into());
        card_target.dynamic_grow_effect_ids = vec![
            "g_effect-lesson_add-1".into(),
            "g_cost_down".into(),
        ];
        card_target.dynamic_grow_effects = vec![
            OpenGrowEffect {
                id: "g_effect-lesson_add-1".into(),
                effect_type: "ProduceCardGrowEffectType_LessonAdd".into(),
                value: 23,
            },
            OpenGrowEffect {
                id: "g_cost_down".into(),
                effect_type: "ProduceCardGrowEffectType_CostReduce".into(),
                value: 2,
            },
        ];
        card_target.lesson_value_add = 23;

        let mut snap1 = sample_exam_snapshot(0, false);
        snap1.limit_turn = 1;
        snap1.stamina = 20;
        snap1.max_stamina = 20;
        snap1.playable_value_add_count = 1; // 2 plays this turn
        snap1.hand = vec![card_tough.clone(), card_target.clone()];
        snap1.deck.clear();

        let (mut eng, _) = snap1.build_engine(&master).unwrap();
        // Play `card_tough`: grants `g_effect-lesson_add-14` + `g_effect-cost_add-1` to `card_target`.
        eng.step(0).unwrap();
        let target_after = eng.card(eng.pools.hand[0]);
        let mut vis: Vec<&str> = target_after.visible_grow_ids().collect();
        vis.sort();
        assert_eq!(
            vis,
            vec![
                "g_cost_down",
                "g_effect-cost_add-1",
                "g_effect-lesson_add-1",
                "g_effect-lesson_add-14",
            ]
        );

        let eng_id = CardIdentity::from_engine_card(target_after, 1);
        assert_eq!(eng_id.sig.lesson_value_add, 37);

        // Live Unity merges `g_effect-lesson_add-14` into `g_effect-lesson_add-1` (Value = 23 + 14 = 37).
        let mut live_merged = card_target.clone();
        live_merged.dynamic_grow_effect_ids = vec![
            "g_effect-lesson_add-1".into(),
            "g_cost_down".into(),
            "g_effect-cost_add-1".into(),
        ];
        live_merged.dynamic_grow_effects = vec![
            OpenGrowEffect {
                id: "g_effect-lesson_add-1".into(),
                effect_type: "ProduceCardGrowEffectType_LessonAdd".into(),
                value: 37,
            },
            OpenGrowEffect {
                id: "g_cost_down".into(),
                effect_type: "ProduceCardGrowEffectType_CostReduce".into(),
                value: 2,
            },
            OpenGrowEffect {
                id: "g_effect-cost_add-1".into(),
                effect_type: "ProduceCardGrowEffectType_CostAdd".into(),
                value: 1,
            },
        ];
        live_merged.lesson_value_add = 37;
        assert!(
            eng_id.matches(&CardIdentity::from_open_card(&live_merged)),
            "engine card with appended lesson_add-14 must match Unity merged lesson_add-1 when lesson_value_add matches"
        );

        // Different lesson_value_add must NOT falsely match.
        let mut live_wrong_val = live_merged.clone();
        live_wrong_val.lesson_value_add = 36;
        assert!(!eng_id.matches(&CardIdentity::from_open_card(&live_wrong_val)));

        // Playing `card_target` deals 20 + 37 = 57 score and spends 4 - 2 + 1 = 3 stamina (20 - 1 - 3 = 16).
        eng.step(0).unwrap();
        assert_eq!(eng.score_of(), 57);
        assert_eq!(eng.stamina, 16);

        // Full OpenGnrpaSession cached replay across `card_tough` -> `card_target` must hit PlanCache with 0 drift.
        let mut session = OpenGnrpaSession::new();
        let opts = SolveOptions {
            level: 1,
            inner_iter: 16,
            ..SolveOptions::default()
        };
        let dec1 = session.step(&master, &snap1, &opts).unwrap();
        assert_eq!(dec1.source, OpenDecisionSource::PlanSolve);
        assert_eq!(dec1.action, OpenAction::Play { index: 0 });

        let mut snap2 = snap1.clone();
        snap2.hand = vec![live_merged];
        snap2.grave = vec![card_tough];
        snap2.stamina = 19;
        snap2.turn_card_play_count = 1;
        snap2.playable_value_add_count = 0;
        let dec2 = session.step(&master, &snap2, &opts).unwrap();
        assert_eq!(
            dec2.source,
            OpenDecisionSource::PlanCache,
            "expected PlanCache on Unity merged grow replay, got drift={:?}",
            dec2.drift_reason
        );
        assert_eq!(dec2.drift_reason, None);
        assert_eq!(dec2.action, OpenAction::Play { index: 0 });
    }

    #[test]
    fn merged_open_grow_effects_hydrate_exact_values_and_enforce_fpp_cost() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamEffect"] = data!([
            {
                "id": "eff_hit_10",
                "effectType": "ProduceExamEffectType_ExamLesson",
                "effectValue1": 10,
                "effectCount": 1
            },
            {
                "id": "eff_block_5",
                "effectType": "ProduceExamEffectType_ExamBlock",
                "effectValue1": 5,
                "effectCount": 1
            }
        ]);
        tables["ProduceCardGrowEffect"] = data!([
            {
                "id": "g_effect-lesson_add-1",
                "effectType": "ProduceCardGrowEffectType_LessonAdd",
                "value": 1
            },
            {
                "id": "g_effect-cost_add-1",
                "effectType": "ProduceCardGrowEffectType_CostAdd",
                "value": 1
            },
            {
                "id": "g_effect-block_add-1",
                "effectType": "ProduceCardGrowEffectType_BlockAdd",
                "value": 1
            },
            {
                "id": "g_effect-cost_fpp_reduce-1",
                "effectType": "ProduceCardGrowEffectType_CostFullPowerPointReduce",
                "value": 1
            }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "card_strike_block",
                "upgradeCount": 0,
                "category": "ProduceCardCategory_ActiveSkill",
                "stamina": 2,
                "playEffects": [
                    { "produceExamEffectId": "eff_hit_10" },
                    { "produceExamEffectId": "eff_block_5" }
                ]
            },
            {
                "id": "card_fp_cost",
                "upgradeCount": 0,
                "category": "ProduceCardCategory_ActiveSkill",
                "costType": "ExamCostType_ExamFullPowerPoint",
                "costValue": 4,
                "playEffects": [{ "produceExamEffectId": "eff_hit_10" }]
            }
        ]);
        tables["ExamSetting"] = data!([
            { "id": "p_exam_setting-1", "turnStartDistribute": 0, "examTurnEndRecoveryStamina": 0, "handLimit": 5 }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": { "fullPowerAutoEntry": 10 },
                "tables": tables
            }))
            .unwrap(),
        );

        // 1. Merged OpenGrowEffect values override placeholder Master IDs (+1) for LessonAdd, CostAdd, and BlockAdd.
        let mut card = make_card("card_strike_block");
        card.dynamic_grow_effect_ids = vec![
            "g_effect-lesson_add-1".into(),
            "g_effect-cost_add-1".into(),
            "g_effect-block_add-1".into(),
        ];
        card.dynamic_grow_effects = vec![
            OpenGrowEffect {
                id: "g_effect-lesson_add-1".into(),
                effect_type: "LessonAdd".into(),
                value: 23,
            },
            OpenGrowEffect {
                id: "g_effect-cost_add-1".into(),
                effect_type: "CostAdd".into(),
                value: 3,
            },
            OpenGrowEffect {
                id: "g_effect-block_add-1".into(),
                effect_type: "BlockAdd".into(),
                value: 9,
            },
        ];
        card.lesson_value_add = 0; // derived from `dynamic_grow_effects` (23, not Master's 1)

        let mut snap = sample_exam_snapshot(0, false);
        snap.limit_turn = 1;
        snap.stamina = 20;
        snap.max_stamina = 20;
        snap.hand = vec![card];
        snap.deck.clear();

        let (mut eng, _) = snap.build_engine(&master).unwrap();
        let (board_val, _) = snap.to_board_json(&master);
        let board_cell: Cell = serde_json::from_value(board_val).unwrap();
        let mut sim: crate::sim::SimCore =
            crate::sim::SimCore::from_opening_cell(Arc::clone(&master), board_cell).unwrap();
        eng.step(0).unwrap();
        sim.play_card_inner(0, false, false, false).unwrap();
        assert_eq!(eng.score_of(), 33);
        assert_eq!(sim.score_of(), 33);
        assert_eq!(eng.block, 14);
        assert_eq!(sim.st.block, 14);
        assert_eq!(eng.stamina, 15); // 20 - (2 + 3)
        assert_eq!(sim.st.stamina, 15);

        // 2. Non-hosted open board enforces FullPower point affordability and applies merged CostFullPowerPointReduce.
        let mut fp_card = make_card("card_fp_cost");
        let mut snap_fp = sample_exam_snapshot(0, false);
        snap_fp.limit_turn = 1;
        snap_fp.stamina = 20;
        snap_fp.max_stamina = 20;
        snap_fp.full_power_point = 2;
        snap_fp.hand = vec![fp_card.clone()];
        snap_fp.deck.clear();

        let (mut eng_fp_unaffordable, _) = snap_fp.build_engine(&master).unwrap();
        assert!(
            !eng_fp_unaffordable.can_play_card(0).unwrap(),
            "FP-cost card (cost 4) must not be playable with 2 FP on non-hosted open board"
        );
        assert!(eng_fp_unaffordable.step(0).is_err());

        fp_card.dynamic_grow_effects = vec![OpenGrowEffect {
            id: "g_effect-cost_fpp_reduce-1".into(),
            effect_type: "CostFullPowerPointReduce".into(),
            value: 2,
        }];
        snap_fp.hand = vec![fp_card];
        let (mut eng_fp_ok, _) = snap_fp.build_engine(&master).unwrap();
        assert!(eng_fp_ok.can_play_card(0).unwrap());
        eng_fp_ok.step(0).unwrap();
        assert_eq!(eng_fp_ok.full_power_point, 0);
    }

    #[test]
    fn mid_turn_playable_value_add_survives_end_turn_while_turn_start_expires() {
        let master = synthetic_master();

        // Mid-turn grant (e.g. T10 after playing cards, add=1): survives EndTurn T10->T11, expires after T11.
        let mut snap_mid = sample_exam_snapshot(0, false);
        snap_mid.current_turn = 1;
        snap_mid.limit_turn = 3;
        snap_mid.turn_card_play_count = 3;
        snap_mid.playable_value_add_count = 1;
        snap_mid.is_turn_card_play_end = false;

        let (mut eng_mid, _) = snap_mid.build_engine(&master).unwrap();
        assert_eq!(eng_mid.remaining_plays(), 2);
        eng_mid.step(-1).unwrap(); // EndTurn T1 -> T2
        assert_eq!(eng_mid.turn, 2);
        assert_eq!(
            eng_mid.remaining_plays(),
            2,
            "mid-turn playableValueAdd must survive into the next turn"
        );
        eng_mid.step(-1).unwrap(); // EndTurn T2 -> T3
        assert_eq!(eng_mid.turn, 3);
        assert_eq!(
            eng_mid.remaining_plays(),
            1,
            "carried-over playableValueAdd must expire after the following turn"
        );

        // Turn-start grant (plays=0, add=1): expires at EndTurn T1->T2.
        let mut snap_start = snap_mid.clone();
        snap_start.turn_card_play_count = 0;
        let (mut eng_start, _) = snap_start.build_engine(&master).unwrap();
        assert_eq!(eng_start.remaining_plays(), 2);
        eng_start.step(-1).unwrap(); // EndTurn T1 -> T2
        assert_eq!(eng_start.turn, 2);
        assert_eq!(
            eng_start.remaining_plays(),
            1,
            "turn-start playableValueAdd must expire at end of its turn"
        );
    }

    #[test]
    fn lesson_reduce_and_net_zero_cancel_are_not_double_counted_or_overwritten() {
        use crate::{data, master_pack::REQUIRED_TABLES};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamEffect"] = data!([
            { "id": "eff_lesson", "effectType": "ExamLesson", "effectValue1": 10, "effectCount": 1 }
        ]);
        tables["ProduceCard"] = data!([
            {
                "id": "c_active",
                "upgradeCount": 0,
                "category": "ProduceCardCategory_ActiveSkill",
                "stamina": 0,
                "playEffects": [{ "produceExamEffectId": "eff_lesson" }]
            }
        ]);
        tables["ProduceCardGrowEffect"] = data!([
            {
                "id": "g_effect-lesson_add-5",
                "effectType": "ProduceCardGrowEffectType_LessonAdd",
                "value": 5
            },
            {
                "id": "g_effect-lesson_reduce-5",
                "effectType": "ProduceCardGrowEffectType_LessonReduce",
                "value": 5
            }
        ]);
        tables["ExamSetting"] = data!([
            {
                "id": "p_exam_setting-1",
                "turnStartDistribute": 2,
                "examTurnEndRecoveryStamina": 2,
                "handLimit": 5
            }
        ]);
        let master = Arc::new(
            Master::from_pack(data!({
                "version": 2,
                "rules": { "fullPowerAutoEntry": 10 },
                "tables": tables
            }))
            .unwrap(),
        );

        // Case 1: LessonReduce alone -> lessonValueAdd == -5, NOT pushed into addedGrows.
        let mut card_reduce = make_card("c_active");
        card_reduce.guid = Some("guid-reduce".into());
        card_reduce.dynamic_grow_effect_ids = vec!["g_effect-lesson_reduce-5".into()];
        card_reduce.dynamic_grow_effects = vec![OpenGrowEffect {
            id: "g_effect-lesson_reduce-5".into(),
            effect_type: "ProduceCardGrowEffectType_LessonReduce".into(),
            value: 5,
        }];
        let j_reduce = card_to_engine_json(&card_reduce, 1, &master);
        assert_eq!(j_reduce["lessonValueAdd"], json!(-5));
        assert!(
            j_reduce.get("addedGrows").is_none(),
            "LessonReduce must not be pushed into addedGrows: {j_reduce}"
        );

        // Case 2: Net-zero LessonAdd(5) + LessonReduce(5) -> explicit lessonValueAdd: 0,
        // and Engine bootstrap must NOT overwrite 0 with Master's grow values.
        let mut card_zero = make_card("c_active");
        card_zero.guid = Some("guid-zero".into());
        card_zero.dynamic_grow_effect_ids = vec![
            "g_effect-lesson_add-5".into(),
            "g_effect-lesson_reduce-5".into(),
        ];
        card_zero.dynamic_grow_effects = vec![
            OpenGrowEffect {
                id: "g_effect-lesson_add-5".into(),
                effect_type: "ProduceCardGrowEffectType_LessonAdd".into(),
                value: 5,
            },
            OpenGrowEffect {
                id: "g_effect-lesson_reduce-5".into(),
                effect_type: "ProduceCardGrowEffectType_LessonReduce".into(),
                value: 5,
            },
        ];
        let j_zero = card_to_engine_json(&card_zero, 1, &master);
        assert_eq!(j_zero["lessonValueAdd"], json!(0));
        assert!(j_zero.get("addedGrows").is_none());

        let mut snap = sample_exam_snapshot(0, false);
        snap.hand = vec![card_reduce.clone(), card_zero.clone()];
        snap.deck.clear();
        let (eng, _) = snap.build_engine(&master).unwrap();
        assert_eq!(eng.card(eng.pools.hand[0]).lesson_value_add(), -5);
        assert_eq!(eng.card(eng.pools.hand[1]).lesson_value_add(), 0);
    }

    #[test]
    fn playable_value_add_respects_is_passing_turn_start_over_play_count_heuristic() {
        let master = synthetic_master();

        // Case 1: isPassingTurnStart = true, turn_card_play_count = 1 -> expires at EndTurn.
        let mut snap_expiring = sample_exam_snapshot(0, false);
        snap_expiring.current_turn = 1;
        snap_expiring.limit_turn = 3;
        snap_expiring.turn_card_play_count = 1;
        snap_expiring.playable_value_add_count = 1;
        snap_expiring.is_turn_card_play_end = false;
        snap_expiring.status_effects = vec![json!({
            "className": "PlayableValueAddStatusEffect",
            "type": "ProduceExamStatusEnchantType_PlayableValueAdd",
            "value": 1,
            "turn": 1,
            "isPassingTurnStart": true
        })];
        let (mut eng_exp, _) = snap_expiring.build_engine(&master).unwrap();
        assert_eq!(eng_exp.remaining_plays(), 2);
        eng_exp.step(-1).unwrap();
        assert_eq!(eng_exp.turn, 2);
        assert_eq!(
            eng_exp.remaining_plays(),
            1,
            "isPassingTurnStart=true must expire at EndTurn even when turn_card_play_count > 0"
        );

        // Case 2: isPassingTurnStart = false, turn_card_play_count = 0 -> survives EndTurn.
        let mut snap_surviving = snap_expiring.clone();
        snap_surviving.turn_card_play_count = 0;
        snap_surviving.status_effects = vec![json!({
            "className": "PlayableValueAddStatusEffect",
            "type": "ProduceExamStatusEnchantType_PlayableValueAdd",
            "value": 1,
            "turn": 1,
            "isPassingTurnStart": false
        })];
        let (mut eng_surv, _) = snap_surviving.build_engine(&master).unwrap();
        assert_eq!(eng_surv.remaining_plays(), 2);
        eng_surv.step(-1).unwrap();
        assert_eq!(eng_surv.turn, 2);
        assert_eq!(
            eng_surv.remaining_plays(),
            2,
            "isPassingTurnStart=false must survive EndTurn even when turn_card_play_count == 0"
        );
    }

    #[test]
    fn card_signature_matches_self_grant_lesson_add_and_catches_diverged_merged_cost_add() {
        // Self-grant: [] vs ["g_effect-lesson_add-5"] with equal lesson_value_add = 5 -> matches.
        let mut live_self = make_card("c_active");
        live_self.lesson_value_add = 5;
        let mut engine_self = make_card("c_active");
        engine_self.lesson_value_add = 5;
        engine_self.dynamic_grow_effect_ids = vec!["g_effect-lesson_add-5".into()];
        engine_self.dynamic_grow_effects = vec![OpenGrowEffect {
            id: "g_effect-lesson_add-5".into(),
            effect_type: "ProduceCardGrowEffectType_LessonAdd".into(),
            value: 5,
        }];
        let id_live_self = CardIdentity::from_open_card(&live_self);
        let id_eng_self = CardIdentity::from_open_card(&engine_self);
        assert!(
            id_live_self.matches(&id_eng_self),
            "self-grant lesson_value_add=5 with [] must match [g_effect-lesson_add-5]"
        );

        // Diverged merged CostAdd: same dynamic_grow_effect_ids ["g_effect-cost_add-1"]
        // but different effective values (1 vs 2) -> must NOT match.
        let mut live_cost = make_card("c_active");
        live_cost.dynamic_grow_effect_ids = vec!["g_effect-cost_add-1".into()];
        live_cost.dynamic_grow_effects = vec![OpenGrowEffect {
            id: "g_effect-cost_add-1".into(),
            effect_type: "ProduceCardGrowEffectType_CostAdd".into(),
            value: 2,
        }];
        let mut eng_cost = make_card("c_active");
        eng_cost.dynamic_grow_effect_ids = vec!["g_effect-cost_add-1".into()];
        eng_cost.dynamic_grow_effects = vec![OpenGrowEffect {
            id: "g_effect-cost_add-1".into(),
            effect_type: "ProduceCardGrowEffectType_CostAdd".into(),
            value: 1,
        }];
        let id_live_cost = CardIdentity::from_open_card(&live_cost);
        let id_eng_cost = CardIdentity::from_open_card(&eng_cost);
        assert!(
            !id_live_cost.matches(&id_eng_cost),
            "diverged merged CostAdd (2 vs 1) with same ID must not match"
        );
    }
}
