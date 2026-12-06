use crate::effects::{EffectProgram, EffectView};
use crate::growth::BaseCosts;
use crate::pools::{CardFilter, SearchView};
use crate::*;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{LazyLock, OnceLock, RwLock};

#[cfg(feature = "form-profile")]
pub(crate) mod form_profile;
#[path = "rule_types.rs"]
mod rule_types;
use rule_types::{GrowCatalog, Profile};

struct Table {
    rows: Box<[Cell]>,
    by_id: HashMap<Arc<str>, usize>,
}
pub(crate) const MOVE_TRIG_NONE: u8 = 0;
pub(crate) const MOVE_TRIG_HAND: u8 = 1;
pub(crate) const MOVE_TRIG_GRAVE: u8 = 2;
pub(crate) const MOVE_TRIG_LOST: u8 = 3;
pub(crate) const MOVE_TRIG_HOLD: u8 = 4;
pub(crate) const MOVE_TRIG_DECK: u8 = 5;

#[inline]
pub(crate) fn parse_move_trigger_type(s: &str) -> u8 {
    let tail = s.strip_prefix("ProduceCardMoveEffectTriggerType_").unwrap_or(s);
    match tail {
        "Hand" => MOVE_TRIG_HAND,
        "Grave" => MOVE_TRIG_GRAVE,
        "Lost" => MOVE_TRIG_LOST,
        "Hold" => MOVE_TRIG_HOLD,
        "Deck" => MOVE_TRIG_DECK,
        _ => MOVE_TRIG_NONE,
    }
}

struct Form {
    row: usize,
    upgrade_count: i32,
    costs: Option<BaseCosts>,
    play_trigger: Option<usize>,
    custom: usize,
    plays: Range<usize>,
    move_trigger_type: u8,
    move_entries: Range<usize>,
    can_upgrade: bool,
    effects: OnceLock<Cell>,
    // The ordered captured operands can include structured grow rows, not just IDs.
    // Use the borrowed slice on hits: no JSON key formatting or effect-tree clones.
    captured: RwLock<HashMap<i32, HashMap<Box<[Cell]>, Arc<Cell>>>>,
}

#[derive(Clone, Copy)]
pub(crate) enum ClauseKind {
    BlockUp,
    NoBlock,
    CardPlayAggressiveUp,
    LessonBuff,
    ParameterBuff,
    StaminaConsumptionDown,
    Review,
    Stamina,
    NoStance,
    ConcentrationUp,
    PreservationUp,
    FullPowerUp,
    OverPreservationUp,
    ReviewUp,
    FullPowerPointUp,
    FullPowerPointGetSumUp,
    ParameterBuffMultiplePerTurnUp,
    TurnProgressUp,
    RemainingTurn,
    StanceChangeCountUp,
    ConcentrationChangeCountUp,
    PreservationChangeCountUp,
    FullPowerChangeCountUp,
    DebuffCountUp,
    StaminaLessMultiple,
    StaminaUpMultiple,
    ConditionThresholdMultiple,
    CardSearchCountUp,
    PlayCardLesson,
    PlayCardSkill,
    Unknown,
}

#[derive(Clone, Copy)]
pub(crate) struct CompiledClause {
    pub(crate) kind: ClauseKind,
    pub(crate) need: i32,
    pub(crate) negated: bool,
    pub(crate) less: bool,
    pub(crate) search_idx: Option<usize>,
}

fn compile_trigger_clauses(row: &Cell, search_by_id: &HashMap<Arc<str>, usize>) -> Box<[CompiledClause]> {
    arr(&row["fieldStatusTypes"])
        .iter()
        .enumerate()
        .map(|(i, ty)| {
            let kind_str = tail(s(ty));
            let v = &row["fieldStatusValues"][i];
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
            let need = if v.is_null() || (presence && n(v) == 0) {
                1
            } else {
                n(v)
            };
            let kind = match kind_str {
                "BlockUp" => ClauseKind::BlockUp,
                "NoBlock" => ClauseKind::NoBlock,
                "CardPlayAggressiveUp" => ClauseKind::CardPlayAggressiveUp,
                "LessonBuff" | "LessonBuffUp" => ClauseKind::LessonBuff,
                "ParameterBuffUp" | "ParameterBuff" => ClauseKind::ParameterBuff,
                "StaminaConsumptionDown" => ClauseKind::StaminaConsumptionDown,
                "Review" => ClauseKind::Review,
                "Stamina" => ClauseKind::Stamina,
                "NoStance" => ClauseKind::NoStance,
                "ConcentrationUp" => ClauseKind::ConcentrationUp,
                "PreservationUp" => ClauseKind::PreservationUp,
                "FullPowerUp" => ClauseKind::FullPowerUp,
                "OverPreservationUp" => ClauseKind::OverPreservationUp,
                "ReviewUp" => ClauseKind::ReviewUp,
                "FullPowerPointUp" => ClauseKind::FullPowerPointUp,
                "FullPowerPointGetSumUp" => ClauseKind::FullPowerPointGetSumUp,
                "ParameterBuffMultiplePerTurnUp" => ClauseKind::ParameterBuffMultiplePerTurnUp,
                "TurnProgressUp" => ClauseKind::TurnProgressUp,
                "RemainingTurn" => ClauseKind::RemainingTurn,
                "StanceChangeCountUp" => ClauseKind::StanceChangeCountUp,
                "ConcentrationChangeCountUp" => ClauseKind::ConcentrationChangeCountUp,
                "PreservationChangeCountUp" => ClauseKind::PreservationChangeCountUp,
                "FullPowerChangeCountUp" => ClauseKind::FullPowerChangeCountUp,
                "DebuffCountUp" => ClauseKind::DebuffCountUp,
                "StaminaLessMultiple" => ClauseKind::StaminaLessMultiple,
                "StaminaUpMultiple" => ClauseKind::StaminaUpMultiple,
                "ConditionThresholdMultiple" => ClauseKind::ConditionThresholdMultiple,
                "CardSearchCountUp" => ClauseKind::CardSearchCountUp,
                "PlayCardLesson" => ClauseKind::PlayCardLesson,
                "PlayCardSkill" => ClauseKind::PlayCardSkill,
                _ => ClauseKind::Unknown,
            };
            let negated = s(&row["fieldStatusCheckTypes"][i]).ends_with("_Not");
            let less = kind_str == "RemainingTurn"
                || kind_str.ends_with("LessMultiple")
                || kind_str.ends_with("Less");
            let search_id = s(&row["fieldStatusProduceCardSearchIds"][i]);
            let search_idx = if matches!(kind, ClauseKind::CardSearchCountUp) && !search_id.is_empty() {
                search_by_id.get(search_id).copied()
            } else {
                None
            };
            CompiledClause {
                kind,
                need,
                negated,
                less,
                search_idx,
            }
        })
        .collect()
}
struct Forms {
    first: i32,
    levels: Vec<(i32, usize)>,
    // Include profiles from shadowed duplicate form rows, as captured upgrades
    // can originate from any source row for this card ID.
    source_profiles: Vec<usize>,
}
impl Forms {
    fn exact(&self, up: i32) -> Option<usize> {
        self.levels
            .binary_search_by_key(&up, |&(level, _)| level)
            .ok()
            .map(|i| self.levels[i].1)
    }
}
// Raw slice access is retained for callers inspecting wire metadata. Execution
// walks the linked indices and does not materialize that slice.
struct EffectList {
    indices: Box<[usize]>,
    rows: OnceLock<Box<[Cell]>>,
}
impl EffectList {
    fn rows(&self, table: &Table) -> &[Cell] {
        self.rows.get_or_init(|| {
            self.indices
                .iter()
                .map(|&i| table.rows[i].clone())
                .collect()
        })
    }
}
fn index_effect_lists(
    table: &Table,
    key: &str,
    link: impl Fn(&str) -> Option<usize>,
) -> HashMap<String, EffectList> {
    table
        .rows
        .iter()
        .map(|row| {
            let indices = refs(&row[key], "id")
                .into_iter()
                .filter_map(&link)
                .collect();
            (
                s(&row["id"]).to_owned(),
                EffectList {
                    indices,
                    rows: OnceLock::new(),
                },
            )
        })
        .collect()
}

fn item_enchant_grant(row: &Cell) -> Option<(&Arc<str>, i32)> {
    if !s(&row["effectType"]).ends_with("ExamStatusEnchant") {
        return None;
    }
    let id = match &row["produceExamStatusEnchantId"] {
        Cell::String(id) if !id.is_empty() => id,
        _ => match &row["ProduceExamStatusEnchant"]["__ref"] {
            Cell::String(id) if !id.is_empty() => id,
            _ => return None,
        },
    };
    Some((id, n(&row["effectCount"])))
}

/// Immutable, versioned rule pack. Indices and derived forms are shared by all branches.
pub struct Master {
    tables: HashMap<String, Table>,
    card_table: Table,
    effect_table: Table,
    programs: Box<[EffectProgram]>,
    search_table: Table,
    search_filters: Box<[CardFilter]>,
    search_form_bits: Box<[OnceLock<Box<[u64]>>]>,
    trigger_table: Table,
    trigger_clauses: Box<[Box<[CompiledClause]>]>,
    item_table: Table,
    item_programs: Box<[EffectProgram]>,
    // Dense execution spans omit missing references. The source plays remain
    // available for the exact diagnostic when a span is shorter than its source.
    play_indices: Box<[usize]>,
    move_entries: Box<[(usize, Option<usize>)]>,
    cards: HashMap<String, Forms>,
    forms: Box<[Form]>,
    profiles: Vec<Profile>,
    grows: GrowCatalog,
    item_effects: HashMap<String, EffectList>,
    drink_effects: HashMap<String, EffectList>,
    // None means that the enchant ID alone does not identify a use limit.
    item_uses_by_enchant: HashMap<Arc<str>, Option<i32>>,
    pub(crate) rules: Cell,
    pub(crate) cache_id: u64,
    empty_custom: Cell,
    pub(crate) selection: OnceLock<crate::selection::SelectionTables>,
    boundary_only_full_power: OnceLock<bool>,
    fast: OnceLock<crate::fast::master::FastMaster>,
}

pub(crate) fn grow_modifier(row: &Cell) -> Cell {
    static EMPTY_TEXT: LazyLock<Cell> = LazyLock::new(|| Cell::from(""));
    static EMPTY_IDS: LazyLock<Cell> = LazyLock::new(|| Cell::array(Vec::new()));
    let field = |keys: &[&str]| {
        keys.iter()
            .map(|&key| &row[key])
            .find(|v| !s(v).is_empty())
            .unwrap_or(&EMPTY_TEXT)
    };
    let targets = |raw: &str, normalized: &str| {
        let ids = if row[raw].is_array() {
            &row[raw]
        } else {
            &row[normalized]
        };
        let list = match ids.as_array() {
            Some(a) if a.iter().all(|v| !s(v).is_empty()) => return ids.clone(),
            Some(a) => a.as_slice(),
            None => std::slice::from_ref(ids),
        };
        // Same precedence as refs(ids, "id"), retaining the selected source atoms.
        let selected: Vec<_> = list
            .iter()
            .filter_map(|v| {
                if !s(v).is_empty() {
                    Some(v)
                } else if !s(&v["id"]).is_empty() {
                    Some(&v["id"])
                } else if !s(&v["__ref"]).is_empty() {
                    Some(&v["__ref"])
                } else {
                    None
                }
            })
            .cloned()
            .collect();
        if selected.is_empty() {
            EMPTY_IDS.clone()
        } else {
            Cell::array(selected)
        }
    };
    data!({"growEffectId":field(&["id","growEffectId"]),"growType":field(&["effectType","growType"]),
        "value":n(&row["value"]),"effectId":field(&["playProduceExamEffectId","effectId"]),
        "targetEffectIds":targets("targetPlayProduceExamEffectIds", "targetEffectIds"),
        "statusEnchantId":field(&["produceCardStatusEnchantId","statusEnchantId"]),
        "triggerId":field(&["playProduceExamTriggerId","playEffectProduceExamTriggerId","triggerId"]),
        "targetTriggerIds":targets("targetPlayEffectProduceExamTriggerIds", "targetTriggerIds"),
        "movePositionType":field(&["playMovePositionType","movePositionType"])})
}

impl Master {
    /// Open from a `.gkmp` binary pack, raw JSON pack file, or directly from a master directory.
    pub fn open(path: &std::path::Path) -> R<Self> {
        if path.is_dir() {
            let (bytes, _) = crate::master_pack::build_pack_bytes(path, 3)?;
            return Self::from_bytes(&bytes);
        }
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }
    /// Load either a `.gkmp` binary pack (starts with `GKMP`) or raw UTF-8 JSON pack.
    pub fn from_bytes(bytes: &[u8]) -> R<Self> {
        if bytes.starts_with(crate::master_pack::MASTER_PACK_MAGIC) {
            let raw = crate::master_pack::decode_pack_bytes(bytes)?;
            return Self::from_json(&raw);
        }
        Self::from_json(bytes)
    }
    pub fn from_json(bytes: &[u8]) -> R<Self> {
        Self::from_pack(
            serde_json::from_slice(bytes).map_err(|e| format!("invalid rule pack: {e}"))?,
        )
    }
    pub fn from_pack(mut pack: Cell) -> R<Self> {
        let ver = n(&pack["version"]);
        if (ver != 1 && ver != crate::master_pack::MASTER_PACK_VERSION as i32)
            || !pack["rules"].is_object()
        {
            return Err("expected version 1 or 2 master pack with default rules".into());
        }
        let Cell::Object(data) = pack["tables"].take() else {
            return Err("missing master tables".into());
        };
        let mut tables = HashMap::with_capacity(data.len());
        for (name, rows) in data {
            let Some(mut rows) = rows.into_array() else {
                return Err(format!("master table {name} must be an array"));
            };
            let mut by_id = HashMap::with_capacity(rows.len());
            for (i, row) in rows.iter_mut().enumerate() {
                if name == "ProduceExamEffect" {
                    if let Some(kind) = row["effectType"]
                        .as_str()
                        .filter(|v| !v.is_empty() && !v.starts_with("ProduceExamEffectType_"))
                    {
                        row["effectType"] = format!("ProduceExamEffectType_{kind}").into();
                    }
                }
                if let Cell::String(id) = &row["id"] {
                    by_id.insert(Arc::clone(id), i);
                }
            }
            tables.insert(
                name,
                Table {
                    rows: rows.into_boxed_slice(),
                    by_id,
                },
            );
        }
        for key in [
            "ExamSetting",
            "ProduceCard",
            "ProduceExamEffect",
            "ProduceExamTrigger",
            "ProduceExamStatusEnchant",
            "ProduceCardStatusEnchant",
            "ProduceCardGrowEffect",
            "ProduceCardCustomize",
            "ProduceCardSearch",
            "ProduceCardPool",
            "ProduceItem",
            "ProduceItemEffect",
            "ProduceDrink",
            "ProduceDrinkEffect",
            "ProduceExamGimmickEffectGroup",
            "EffectGroup",
            "ProduceEffect",
            "ProduceExamAutoCardSelectEvaluation",
            "ProduceExamAutoTriggerEvaluation",
            "ProduceExamAutoPlayProduceCardEvaluation",
        ] {
            if !tables.contains_key(key) {
                return Err(format!("missing master table {key}"));
            }
        }
        let card_table = tables.remove("ProduceCard").unwrap();
        let effect_table = tables.remove("ProduceExamEffect").unwrap();
        let item_table = tables.remove("ProduceItemEffect").unwrap();
        let search_table = tables.remove("ProduceCardSearch").unwrap();
        let search_filters: Box<[CardFilter]> = search_table.rows.iter().map(CardFilter::compile).collect();
        let search_form_bits: Box<[OnceLock<Box<[u64]>>]> =
            (0..search_table.rows.len()).map(|_| OnceLock::new()).collect();
        let trigger_table = tables.remove("ProduceExamTrigger").unwrap();
        let trigger_clauses = trigger_table
            .rows
            .iter()
            .map(|r| compile_trigger_clauses(r, &search_table.by_id))
            .collect();
        let (grows, path_by_id) = GrowCatalog::import(
            &tables["ProduceCardGrowEffect"].rows,
            &tables["ProduceCardCustomize"].rows,
        );
        let programs = effect_table
            .rows
            .iter()
            .map(EffectProgram::compile)
            .collect();
        let item_programs = item_table.rows.iter().map(EffectProgram::compile).collect();
        let item_effects =
            index_effect_lists(&tables["ProduceItem"], "produceItemEffectIds", |id| {
                item_table.by_id.get(id).copied()
            });
        let drinks = &tables["ProduceDrinkEffect"];
        let drink_effects =
            index_effect_lists(&tables["ProduceDrink"], "produceDrinkEffectIds", |id| {
                let exam_id = drinks
                    .by_id
                    .get(id)
                    .and_then(|&i| drinks.rows[i]["produceExamEffectId"].as_str())
                    .filter(|id| !id.is_empty())
                    .unwrap_or(id);
                effect_table.by_id.get(exam_id).copied()
            });
        let mut groups = HashMap::<Vec<usize>, usize>::new();
        let mut profiles = Vec::new();
        let mut cards = HashMap::<String, Forms>::new();
        let mut forms = Vec::with_capacity(card_table.rows.len());
        let mut play_indices = Vec::new();
        let mut move_entries = Vec::new();
        for (i, row) in card_table.rows.iter().enumerate() {
            let id = s(&row["id"]);
            let up = n(&row["upgradeCount"]);
            let paths: Vec<_> = refs(&row["produceCardCustomizeIds"], "id")
                .into_iter()
                .map(|id| path_by_id.get(id).copied().unwrap_or(0))
                .collect();
            let custom = *groups.entry(paths).or_insert_with_key(|paths| {
                let i = profiles.len();
                profiles.push(grows.profile(paths));
                i
            });
            let start = play_indices.len();
            play_indices.extend(arr(&row["playEffects"]).iter().filter_map(|p| {
                effect_table
                    .by_id
                    .get(s(&p["produceExamEffectId"]))
                    .copied()
            }));
            let play_trigger = {
                let tid = s(&row["playProduceExamTriggerId"]);
                if tid.is_empty() {
                    None
                } else {
                    trigger_table.by_id.get(tid).copied()
                }
            };
            let move_trigger_type = parse_move_trigger_type(s(&row["moveEffectTriggerType"]));
            let move_start = move_entries.len();
            if move_trigger_type != MOVE_TRIG_NONE {
                for (mi, mid) in refs(&row["moveProduceExamEffectIds"], "produceExamEffectId")
                    .into_iter()
                    .enumerate()
                {
                    let Some(&eidx) = effect_table.by_id.get(mid) else {
                        continue;
                    };
                    let rf = &row["moveProduceExamTriggerIds"][mi];
                    let tid = rf.as_str().unwrap_or_else(|| {
                        ["produceExamTriggerId", "__ref", "id"]
                            .into_iter()
                            .find_map(|key| rf[key].as_str().filter(|s| !s.is_empty()))
                            .unwrap_or("")
                    });
                    let tidx = if tid.is_empty() {
                        None
                    } else {
                        trigger_table.by_id.get(tid).copied()
                    };
                    move_entries.push((eidx, tidx));
                }
            }
            forms.push(Form {
                row: i,
                upgrade_count: up,
                costs: BaseCosts::compile(row),
                play_trigger,
                plays: start..play_indices.len(),
                move_trigger_type,
                move_entries: move_start..move_entries.len(),
                can_upgrade: false,
                custom,
                effects: OnceLock::new(),
                captured: RwLock::default(),
            });
            let family = cards.entry(id.to_owned()).or_insert_with(|| Forms {
                first: up,
                levels: Vec::new(),
                source_profiles: Vec::new(),
            });
            match family.levels.binary_search_by_key(&up, |&(n, _)| n) {
                Ok(pos) => family.levels[pos].1 = i,
                Err(pos) => family.levels.insert(pos, (up, i)),
            }
            if !family.source_profiles.contains(&custom) {
                family.source_profiles.push(custom);
            }
        }
        for family in cards.values() {
            for &(up, fidx) in &family.levels {
                forms[fidx].can_upgrade = family.exact(up + 1).is_some();
            }
        }
        let mut item_uses_by_enchant = HashMap::new();
        for (id, uses) in item_table.rows.iter().filter_map(item_enchant_grant) {
            item_uses_by_enchant.entry(Arc::clone(id))
                .and_modify(|common| { if *common != Some(uses) { *common = None; } })
                .or_insert(Some(uses));
        }
        static NEXT_MASTER_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let cache_id = NEXT_MASTER_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            card_table,
            effect_table,
            programs,
            search_table,
            search_filters,
            search_form_bits,
            trigger_table,
            trigger_clauses,
            play_indices: play_indices.into_boxed_slice(),
            move_entries: move_entries.into_boxed_slice(),
            forms: forms.into_boxed_slice(),
            cards,
            profiles,
            grows,
            item_uses_by_enchant,
            item_effects,
            drink_effects,
            item_table,
            item_programs,
            tables,
            rules: pack["rules"].take(),
            cache_id,
            empty_custom: data!({"effects":[],"candidates":[],"modifiers":[],"ambiguous":false}),
            selection: OnceLock::new(),
            boundary_only_full_power: OnceLock::new(),
            fast: OnceLock::new(),
        })
    }
    fn named_table(&self, name: &str) -> Option<&Table> {
        match name {
            "ProduceCard" => Some(&self.card_table),
            "ProduceExamEffect" => Some(&self.effect_table),
            "ProduceCardSearch" => Some(&self.search_table),
            "ProduceExamTrigger" => Some(&self.trigger_table),
            "ProduceItemEffect" => Some(&self.item_table),
            _ => self.tables.get(name),
        }
    }
    pub fn table(&self, table: &str) -> &[Cell] {
        self.named_table(table)
            .map(|t| t.rows.as_ref())
            .unwrap_or_default()
    }
    /// Can a program originating in this pack enter FullPower without the
    /// turn-boundary transition? An unreferenced effect definition is not an
    /// executable root. Callers must separately exclude externally bound
    /// timers and arbitrary inline scene actions.
    pub fn excludes_free_full_power_entry(&self) -> bool {
        fn direct(v: &Cell) -> bool {
            matches!(v.as_str(), Some("ExamFullPower" | "ProduceExamEffectType_ExamFullPower"))
        }
        fn mentions(v: &Cell, ids: &[&str]) -> bool {
            match v {
                Cell::String(s) => ids.contains(&s.as_ref()),
                Cell::Array(a) => a.iter().any(|x| mentions(x, ids)),
                Cell::Object(o) => o.iter().any(|(k, x)| {
                    (matches!(k, "effectType" | "EffectType") && direct(x)) || mentions(x, ids)
                }),
                _ => false,
            }
        }
        *self.boundary_only_full_power.get_or_init(|| {
            let definition = |r: &Cell| direct(&r["effectType"]) || direct(&r["EffectType"]);
            let mut ids = Vec::new();
            for row in self.effect_table.rows.iter().filter(|r| definition(r)) {
                let Some(id) = row["id"].as_str().filter(|s| !s.is_empty()) else { return false };
                ids.push(id);
            }
            let effects_safe = self.effect_table.rows.iter().all(|row| {
                if !definition(row) { return !mentions(row, &ids); }
                row.as_object().is_some_and(|o| o.iter().all(|(k, v)| {
                    matches!(k, "id" | "effectType" | "EffectType") || !mentions(v, &ids)
                }))
            });
            effects_safe && [&self.card_table, &self.item_table, &self.search_table, &self.trigger_table].into_iter().chain(self.tables.values())
                .all(|table| table.rows.iter().all(|row| !mentions(row, &ids)))
        })
    }
    pub fn row(&self, table: &str, id: &str) -> &Cell {
        self.named_table(table)
            .and_then(|t| t.by_id.get(id).map(|i| &t.rows[*i]))
            .unwrap_or(&Cell::Null)
    }
    pub(crate) fn captured_grows(
        &self,
        id: &str,
        up: i32,
        count: i32,
        ids: &[Cell],
        build: impl FnOnce() -> R<Cell>,
    ) -> R<Arc<Cell>> {
        let Some(form) = self.form(id, up) else {
            return build().map(Arc::new);
        };
        if let Some(hit) = form
            .captured
            .read()
            .unwrap()
            .get(&count)
            .and_then(|v| v.get(ids))
        {
            return Ok(Arc::clone(hit));
        }
        // A miss only blocks readers of this form; the builder reads immutable master rows.
        let mut slots = form.captured.write().unwrap();
        let variants = slots.entry(count).or_default();
        if let Some(hit) = variants.get(ids) {
            return Ok(Arc::clone(hit));
        }
        let value = Arc::new(build()?);
        variants.insert(ids.into(), Arc::clone(&value));
        Ok(value)
    }
    #[inline]
    pub(crate) fn form_index_of(&self, id: &str, up: i32) -> Option<usize> {
        self.form_index(id, up)
    }
    #[inline]
    fn form_index(&self, id: &str, up: i32) -> Option<usize> {
        let forms = self.cards.get(id)?;
        forms.exact(up).or_else(|| forms.exact(forms.first))
    }
    #[inline(always)]
    pub(crate) fn form_of(&self, card: &Card) -> Option<usize> {
        if let Some(i) = card.cached_form(self.cache_id) {
            return Some(i);
        }
        self.form_index(card.id(), card.upgrade_count())
    }
    #[inline]
    fn form(&self, id: &str, up: i32) -> Option<&Form> {
        let index = self.form_index(id, up);
        #[cfg(feature = "form-profile")]
        crate::native_profile::form_request(index, up);
        index.map(|i| &self.forms[i])
    }
    pub fn card(&self, id: &str, up: i32) -> &Cell {
        self.form(id, up)
            .map(|f| &self.card_table.rows[f.row])
            .unwrap_or(&Cell::Null)
    }
    #[inline]
    pub(crate) fn card_of(&self, card: &Card) -> &Cell {
        self.form_of(card)
            .map(|i| &self.card_table.rows[self.forms[i].row])
            .unwrap_or(&Cell::Null)
    }
    #[inline]
    pub(crate) fn base_costs(&self, card: &Card) -> BaseCosts {
        self.form_of(card)
            .and_then(|i| self.forms[i].costs)
            .unwrap_or_else(|| BaseCosts::missing(card))
    }
    #[inline]
    pub(crate) fn play_trigger_of(&self, card: &Card) -> Option<usize> {
        self.form_of(card).and_then(|i| self.forms[i].play_trigger)
    }
    #[inline]
    pub(crate) fn move_trigger_of(&self, card: &Card) -> (u8, &[(usize, Option<usize>)]) {
        match self.form_of(card) {
            Some(i) => {
                let f = &self.forms[i];
                (f.move_trigger_type, &self.move_entries[f.move_entries.clone()])
            }
            None => (MOVE_TRIG_NONE, &[]),
        }
    }
    #[inline]
    pub(crate) fn card_can_upgrade_of(&self, card: &Card) -> Option<bool> {
        self.form_of(card).map(|i| self.forms[i].can_upgrade)
    }
    #[inline]
    pub(crate) fn search_index(&self, id: &str) -> Option<usize> {
        self.search_table.by_id.get(id).copied()
    }
    #[inline]
    pub(crate) fn search_filter_bits(&self, search_idx: usize) -> u16 {
        self.search_filters[search_idx].bits()
    }
    #[inline]
    pub(crate) fn fast(&self) -> &crate::fast::master::FastMaster {
        self.fast.get_or_init(|| crate::fast::master::FastMaster::compile(self))
    }
    #[inline]
    pub(crate) fn search_form_matches(&self, search_idx: usize, form_idx: usize) -> bool {
        let bits = self.search_form_bits[search_idx].get_or_init(|| {
            let n = self.forms.len();
            let mut words = vec![0u64; (n + 63) / 64].into_boxed_slice();
            let sv = self.search_view_at(search_idx);
            for (fi, f) in self.forms.iter().enumerate() {
                let row = &self.card_table.rows[f.row];
                let id = s(&row["id"]);
                let up = crate::n(&row["upgradeCount"]);
                if crate::pools::matches_form_pure(self, sv, id, up) {
                    words[fi >> 6] |= 1u64 << (fi & 63);
                }
            }
            words
        });
        (bits[form_idx >> 6] & (1u64 << (form_idx & 63))) != 0
    }
    #[inline]
    pub(crate) fn form_upgrade_at(&self, form_idx: usize) -> i32 {
        self.forms[form_idx].upgrade_count
    }
    #[inline]
    pub(crate) fn form_row(&self, form_idx: usize) -> &Cell {
        &self.card_table.rows[self.forms[form_idx].row]
    }
    #[inline]
    pub(crate) fn form_effects_at(&self, form_idx: usize) -> &Cell {
        self.resolved(&self.forms[form_idx])
    }
    #[inline]
    pub(crate) fn card_effect_views_at<'a>(
        &'a self,
        form_idx: Option<usize>,
    ) -> impl ExactSizeIterator<Item = EffectView<'a>> + Clone + 'a {
        let (rows, indices) = form_idx.map_or((&[][..], &[][..]), |fi| {
            let form = &self.forms[fi];
            (
                arr(&self.resolved(form)["effects"]),
                &self.play_indices[form.plays.clone()],
            )
        });
        rows.iter()
            .zip(indices)
            .map(move |(row, &i)| self.programs[i].bind(row))
    }
    #[inline]
    pub(crate) fn trigger_index(&self, id: &str) -> Option<usize> {
        self.trigger_table.by_id.get(id).copied()
    }
    #[inline]
    pub(crate) fn trigger_clauses(&self, idx: usize) -> &[CompiledClause] {
        &self.trigger_clauses[idx]
    }
    #[inline]
    pub(crate) fn search_view_at(&self, idx: usize) -> SearchView<'_> {
        self.search_filters[idx].bind(&self.search_table.rows[idx])
    }
    #[inline]
    pub(crate) fn search_id_arc(&self, idx: usize) -> Option<Arc<str>> {
        match &self.search_table.rows.get(idx)?["id"] {
            Cell::String(s) if !s.is_empty() => Some(Arc::clone(s)),
            _ => None,
        }
    }
    #[inline]
    pub(crate) fn search_row_index(&self, row: &Cell) -> Option<usize> {
        let len = self.search_table.rows.len();
        if len == 0 {
            return None;
        }
        let base = self.search_table.rows.as_ptr() as usize;
        let ptr = row as *const Cell as usize;
        let stride = std::mem::size_of::<Cell>();
        let diff = ptr.checked_sub(base)?;
        if diff < len * stride && diff % stride == 0 {
            Some(diff / stride)
        } else {
            None
        }
    }
    pub fn card_can_upgrade(&self, id: &str, up: i32) -> Option<bool> {
        let forms = self.cards.get(id)?;
        forms.exact(up).map(|_| forms.exact(up + 1).is_some())
    }
    fn resolved<'a>(&'a self, form: &'a Form) -> &'a Cell {
        form.effects.get_or_init(|| {
            let row = &self.card_table.rows[form.row];
            let plays = arr(&row["playEffects"]);
            let indices = &self.play_indices[form.plays.clone()];
            let mut effects = Vec::with_capacity(indices.len());
            let mut unresolved = Vec::new();
            for (k, play) in plays.iter().enumerate() {
                let index = if indices.len() == plays.len() {
                    Some(indices[k])
                } else {
                    self.effect_index(s(&play["produceExamEffectId"]))
                };
                let Some(index) = index else {
                    let id = s(&play["produceExamEffectId"]);
                    unresolved.push(if play.is_null() {
                        "<missing play effect payload>"
                    } else if id.is_empty() {
                        "<missing play effect id>"
                    } else {
                        id
                    });
                    continue;
                };
                let mut effect = self.effect_table.rows[index].clone();
                let trigger = s(&play["produceExamTriggerId"]);
                if !trigger.is_empty() {
                    effect["_produceExamTriggerId"] = play["produceExamTriggerId"].clone();
                }
                effects.push(effect);
            }
            let mut resolved = data!({
                "unresolved": unresolved,
                "moveEffectIds": refs(&row["moveProduceExamEffectIds"], "produceExamEffectId"),
            });
            resolved["effects"] = Cell::array(effects);
            resolved
        })
    }
    pub fn card_effects(&self, id: &str, up: i32) -> &Cell {
        self.form(id, up)
            .map(|f| self.resolved(f))
            .unwrap_or(&Cell::Null)
    }
    pub(crate) fn card_effect_views<'a>(
        &'a self,
        id: &str,
        up: i32,
    ) -> impl ExactSizeIterator<Item = EffectView<'a>> + Clone + 'a {
        let (rows, indices) = self.form(id, up).map_or((&[][..], &[][..]), |form| {
            (
                arr(&self.resolved(form)["effects"]),
                &self.play_indices[form.plays.clone()],
            )
        });
        rows.iter()
            .zip(indices)
            .map(move |(row, &i)| self.programs[i].bind(row))
    }
    pub(crate) fn effect_index(&self, id: &str) -> Option<usize> {
        self.effect_table.by_id.get(id).copied()
    }
    #[inline]
    pub(crate) fn effects_len(&self) -> usize {
        self.effect_table.rows.len()
    }
    pub(crate) fn effect_at(&self, index: usize) -> EffectView<'_> {
        self.programs[index].bind(&self.effect_table.rows[index])
    }
    pub(crate) fn effect_view(&self, id: &str) -> Option<EffectView<'_>> {
        self.effect_index(id).map(|i| self.effect_at(i))
    }
    pub fn effect(&self, id: &str) -> &Cell {
        self.effect_index(id)
            .map(|i| &self.effect_table.rows[i])
            .unwrap_or(&Cell::Null)
    }
    pub fn enchant(&self, id: &str) -> &Cell {
        let r = self.row("ProduceExamStatusEnchant", id);
        if r.is_null() {
            self.row("ProduceCardStatusEnchant", id)
        } else {
            r
        }
    }
    pub fn trigger(&self, id: &str) -> &Cell {
        self.trigger_table
            .by_id
            .get(id)
            .map(|&i| &self.trigger_table.rows[i])
            .unwrap_or(&Cell::Null)
    }
    pub fn search(&self, id: &str) -> &Cell {
        self.row("ProduceCardSearch", id)
    }
    pub(crate) fn search_view(&self, id: &str) -> SearchView<'_> {
        self.search_table.by_id.get(id).map_or(CardFilter::ANY.bind(&Cell::Null), |&i| {
            self.search_filters[i].bind(&self.search_table.rows[i])
        })
    }
    pub fn grow(&self, id: &str) -> &Cell {
        self.grows.get(id)
    }
    pub fn item_effects(&self, id: &str) -> &[Cell] {
        self.item_effects
            .get(id)
            .map(|l| l.rows(&self.item_table))
            .unwrap_or_default()
    }
    pub fn drink_effects(&self, id: &str) -> &[Cell] {
        self.drink_effects
            .get(id)
            .map(|l| l.rows(&self.effect_table))
            .unwrap_or_default()
    }
    pub(crate) fn consumable_effect_views<'a>(
        &'a self,
        id: &str,
        drink: bool,
    ) -> impl Iterator<Item = EffectView<'a>> + 'a {
        let (table, programs, list) = if drink {
            (
                &self.effect_table,
                &self.programs,
                self.drink_effects.get(id),
            )
        } else {
            (
                &self.item_table,
                &self.item_programs,
                self.item_effects.get(id),
            )
        };
        let indices = list.map(|l| l.indices.as_ref()).unwrap_or_default();
        indices
            .iter()
            .map(move |&i| programs[i].bind(&table.rows[i]))
    }
    pub(crate) fn drink_timing_class(&self, id: &str) -> u8 {
        let mut has_setup = false;
        let mut has_finite_mult = false;
        let mut has_encore = false;
        for ef in self.consumable_effect_views(id, true) {
            let row = ef.as_row();
            let turns = n(&row["effectTurn"]);
            let val = n(&row["effectValue1"]);
            match tail(ef.ty()) {
                "ExamReview" | "ExamLessonBuff" | "ExamFullPowerPoint" if val > 0 => has_setup = true,
                "ExamStatusEnchant" if turns < 0 => has_setup = true,
                "ExamLessonValueMultiple" if turns > 0 => has_finite_mult = true,
                "ExamCardSearchEffectPlayCountBuff" | "ExamParameterBuffMultiplePerTurn" => has_encore = true,
                _ => {}
            }
        }
        if has_setup { 0 } else if has_finite_mult { 1 } else if has_encore { 2 } else { 0 }
    }
    pub(crate) fn item_enchant_grants(&self, item: &str) -> impl Iterator<Item = (&str, i32)> {
        let indices = self.item_effects.get(item).map(|list| list.indices.as_ref()).unwrap_or_default();
        indices.iter().filter_map(|&i| {
            item_enchant_grant(&self.item_table.rows[i]).map(|(id, uses)| (id.as_ref(), uses))
        })
    }

    pub(crate) fn listed_item_enchant_uses(&self, item: &str, enchant: &str) -> R<i32> {
        match self.item_uses_by_enchant.get(enchant) {
            None => return Ok(0), // No item override; registration uses the enchant's own triggerCount.
            Some(Some(uses)) => return Ok(*uses),
            Some(None) => {}
        }
        let mut matches = self.item_enchant_grants(item)
            .filter_map(|(id, uses)| (id == enchant).then_some(uses));
        if let Some(first) = matches.next() {
            if matches.all(|uses| uses == first) {
                return Ok(first);
            }
        } else if let Some((id, uses)) = item_enchant_grant(self.row("ProduceItemEffect", item)) {
            if id.as_ref() == enchant {
                return Ok(uses);
            }
        }
        Err(format!("ambiguous item use limit for {enchant} from {item}"))
    }
    pub(crate) fn rebind_grows<'a>(
        &'a self,
        id: &str,
        up: i32,
        count: i32,
        captured: &[&str],
    ) -> R<Option<Vec<&'a str>>> {
        let Some(form) = self.form(id, up) else {
            return Ok(None);
        };
        let sources = self.cards[id]
            .source_profiles
            .iter()
            .map(|&i| &self.profiles[i]);
        self.grows
            .rebind(sources, &self.profiles[form.custom], count, captured)
            .map_err(|()| format!("ambiguous upgraded customization: {id}"))
    }
    pub fn customization(&self, id: &str, up: i32, count: i32, path: Option<i32>) -> &Cell {
        if count == 0 {
            return &self.empty_custom;
        }
        let Some(f) = self.form(id, up) else {
            return &Cell::Null;
        };
        self.grows
            .customization(&self.profiles[f.custom], count, path)
    }
}
