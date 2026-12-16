//! Owned, offline inputs. The game adapter never lends a Unity handle to a worker.
pub use engine_contest_model::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Request {
    pub mode: String,
    pub snapshot: PvpSnapshot,
    /// Separate pre-match capture for a paired verification. Never a score source.
    pub preview: Option<PvpSnapshot>,
    #[serde(default = "default_seed")]
    pub seed: u32,
    #[serde(default = "default_samples")]
    pub samples: usize,
    pub rival: Option<String>,
    #[serde(default = "default_threads")]
    pub threads: usize,
    #[serde(default = "default_budget")]
    pub budget_ms: u64,
    #[serde(default = "default_limit")]
    pub candidate_limit: usize,
    pub rules: Option<PvpRules>,
}
fn default_seed() -> u32 {
    1
}
fn default_samples() -> usize {
    128
}
fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(12))
}
fn default_budget() -> u64 {
    60_000
}
fn default_limit() -> usize {
    64
}

/// Only pre-deal information is accepted by the player simulator. A history's
/// recorded commands, ranks and scores have no representation in this type.
#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "camelCase")]
pub struct Actor {
    pub character_id: String,
    pub idol_card_id: String,
    pub plan_type: String,
    pub exam_effect_type: String,
    pub cards: Vec<PvpMemoryCard>,
    pub item_ids: Vec<String>,
    pub max_stamina: i32,
    pub vocal_bonus_permil: i32,
    pub dance_bonus_permil: i32,
    pub visual_bonus_permil: i32,
}

#[derive(Debug, Default, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ActorResult {
    pub character_id: String,
    pub idol_card_id: String,
    pub seed: u32,
    pub score: i32,
    pub vocal_score: i32,
    pub dance_score: i32,
    pub visual_score: i32,
    pub turns: Vec<Decision>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Decision {
    pub turn: i32,
    pub action: i32,
    pub card_id: String,
    pub hand: Vec<String>,
    pub score: i32,
    pub evaluation: Option<i32>,
    pub searched_nodes: u32,
}

#[derive(Debug, Default, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Settlement {
    pub user_battle_score: i32,
    pub rival_battle_score: i32,
    pub user_win_bonus: i32,
    pub rival_win_bonus: i32,
    pub user_total_score: i32,
    pub rival_total_score: i32,
    pub is_win: bool,
}
