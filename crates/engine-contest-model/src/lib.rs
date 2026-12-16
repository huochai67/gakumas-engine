//! Contest snapshots shared by offline consumers and the live bridge protocol.
//! A live transport may extend each rival with its own dispatch preconditions.
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpSnapshot<Rival = PvpRival> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rules: Option<PvpRules>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub own: Option<PvpUnit>,
    #[serde(default)]
    pub rivals: Vec<Rival>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub battle: Option<PvpBattle>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpRival {
    pub slot: String,
    #[serde(default)]
    pub name: String,
    pub power: i64,
    pub earned_rate: Option<i32>,
    pub is_npc: Option<bool>,
    pub teams: Option<Vec<PvpTeam>>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpUnit {
    pub power: i64,
    pub conversions: Vec<PvpConversion>,
    pub teams: Vec<PvpTeam>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub memories: Vec<PvpMemory>,
    #[serde(default)]
    pub allow_same_character: bool,
    pub support_bonus_permyriad: Option<i32>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpTeam {
    pub stage: i32,
    pub slots: Vec<Option<PvpSlot>>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpSlot {
    pub main: PvpMemory,
    pub sub: Option<PvpMemory>,
    /// Native merge of this pair, before common cards and stage items.
    pub memory_cards: Vec<PvpMemoryCard>,
    pub memory_item_ids: Vec<String>,
    pub is_default: Option<bool>,
    /// None on our side; empty rival overrides are authoritative.
    pub conversions: Option<Vec<PvpConversion>>,
    pub power: i32,
    pub support_bonus_permyriad: i32,
    pub exam_effect_type: String,
    pub vocal: i32,
    pub dance: i32,
    pub visual: i32,
    pub stamina: i32,
    /// Preview rates, before final battle rounding.
    pub vocal_bonus_permil: i32,
    pub dance_bonus_permil: i32,
    pub visual_bonus_permil: i32,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpMemory {
    #[serde(default)]
    pub memory_id: String,
    /// Single-memory strategy, not the resolved strategy of a combined slot.
    #[serde(default)]
    pub exam_effect_type: String,
    pub character_id: String,
    pub idol_card_id: String,
    pub plan_type: String,
    pub power: i32,
    pub idol_card_level_limit_rank: i32,
    pub idol_card_potential_rank: i32,
    pub is_prima_stella: bool,
    pub vocal: i32,
    pub dance: i32,
    pub visual: i32,
    pub stamina: i32,
    pub cards: Vec<PvpCard>,
    pub item_ids: Vec<String>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpConversion {
    pub before_produce_card_id: String,
    pub after_produce_card_id: String,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpCard {
    #[serde(flatten)]
    pub form: PvpMemoryCard,
    pub customizes: Vec<PvpCustomize>,
    pub free_customizes: Vec<PvpCustomize>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "camelCase")]
pub struct PvpMemoryCard {
    pub id: String,
    pub upgrade_count: i32,
    pub customize_count: i32,
    pub customize_grow_effect_ids: Vec<String>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpCustomize {
    pub id: String,
    pub customize_count: i32,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpRules {
    pub app_version: String,
    pub master_hash: String,
    pub config_id: String,
    pub exam_setting_id: String,
    pub exam_battle_first_rank_bonus_permil: i32,
    pub search_version: String,
    pub common_decks: Vec<PvpCommonDeck>,
    pub stages: Vec<PvpStage>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpCommonDeck {
    pub plan_type: String,
    pub cards: Vec<PvpCard>,
    pub search_turns: i32,
    pub search_commands: i32,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpStage {
    pub stage: i32,
    pub unlocked_slots: i32,
    pub plan_type: String,
    pub turn: i32,
    pub vocal: i32,
    pub dance: i32,
    pub visual: i32,
    pub score_config_id: String,
    pub score_table: Vec<PvpScorePoint>,
    pub penalty_min_permil: Option<i32>,
    pub penalty_max_permil: Option<i32>,
    pub item_ids: Vec<String>,
    pub gimmick_id: String,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpScorePoint {
    pub parameter: i32,
    pub vocal_permil: i32,
    pub dance_permil: i32,
    pub visual_permil: i32,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpBattle {
    pub app_version: String,
    pub master_version: String,
    pub master_hash: String,
    pub exam_setting_id: String,
    pub vocal: i32,
    pub dance: i32,
    pub visual: i32,
    pub is_valid_version: bool,
    pub is_history: bool,
    pub is_rehearsal: bool,
    pub is_win: bool,
    pub stages: Vec<PvpBattleStage>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpBattleStage {
    pub stage: i32,
    pub limit_turn: i32,
    pub vocal: i32,
    pub dance: i32,
    pub visual: i32,
    pub gimmick_id: String,
    pub own: Vec<Option<PvpPlayer>>,
    pub rival: Vec<Option<PvpPlayer>>,
    pub user_battle_score: i32,
    pub rival_battle_score: i32,
    pub user_win_bonus: i32,
    pub rival_win_bonus: i32,
    pub user_total_score: i32,
    pub rival_total_score: i32,
    pub is_win: bool,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PvpPlayer {
    pub character_id: String,
    pub idol_card_id: String,
    pub plan_type: String,
    pub exam_effect_type: String,
    #[serde(default)]
    pub power: i32,
    #[serde(default)]
    pub vocal: i32,
    #[serde(default)]
    pub dance: i32,
    #[serde(default)]
    pub visual: i32,
    pub seed: i64,
    pub max_stamina: i32,
    pub vocal_bonus_permil: i32,
    pub dance_bonus_permil: i32,
    pub visual_bonus_permil: i32,
    pub cards: Vec<PvpCard>,
    pub item_ids: Vec<String>,
    pub customize_item_ids: Vec<String>,
    pub selections: Option<Vec<i32>>,
    pub rank: i32,
    pub score: i32,
    pub vocal_score: i32,
    pub dance_score: i32,
    pub visual_score: i32,
}
