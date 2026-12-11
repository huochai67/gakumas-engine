//! Read-only Master table views, compiled filter/cost descriptors, and subscription rule
//! constructors shared by `Master`, `enchant_state`, `bootstrap`, and `wire`.
//!
//! Contains ZERO simulation/rule execution logic; all rule execution lives exclusively in `SimCore`.
use crate::enchant_state::{phase_name, TriggerClause};
use crate::{arr, b, data, n, s, tail, Card, Cell, Master, C, R};
use std::sync::Arc;

// ============================================================================
// 1. EffectProgram / EffectView (read-only Master ProduceExamEffect metadata)
// ============================================================================

pub(crate) fn text_field<'a>(row: &'a Cell, lower: &str, upper: &str) -> &'a Cell {
    let value = &row[lower];
    if s(value).is_empty() {
        &row[upper]
    } else {
        value
    }
}

pub(crate) struct EffectProgram {
    id: Option<Arc<str>>,
    ty: Option<Arc<str>>,
    non_lesson_source: bool,
}

impl EffectProgram {
    pub(crate) fn compile(row: &Cell) -> Self {
        fn atom(v: &Cell) -> Option<Arc<str>> {
            if let Cell::String(text) = v {
                Some(Arc::clone(text))
            } else {
                None
            }
        }
        let ty_cell = text_field(row, "effectType", "EffectType");
        let ty_str = s(ty_cell);
        let stripped = ty_str.strip_prefix("ProduceExamEffectType_").unwrap_or(ty_str);
        let is_lesson_val = matches!(
            stripped,
            "ExamLesson"
                | "ExamMultipleLessonBuffLesson"
                | "ExamLessonAddBlock"
                | "ExamLessonFullPowerPoint"
                | "ExamLessonPerSearchCount"
                | "ExamLessonAddMultipleParameterBuff"
                | "ExamLessonDependPlayCardCountSum"
                | "ExamMultipleEnthusiasticLesson"
                | "ExamMultipleConcentrationLesson"
                | "ExamMultipleFullPowerLesson"
        );
        Self {
            id: atom(text_field(row, "id", "Id")),
            ty: atom(ty_cell),
            non_lesson_source: !ty_str.is_empty() && !is_lesson_val,
        }
    }

    pub(crate) fn bind<'a>(&'a self, row: &'a Cell) -> EffectView<'a> {
        EffectView {
            row,
            id: self.id.as_deref().unwrap_or(""),
            ty: self.ty.as_deref().unwrap_or(""),
            non_lesson_source: self.non_lesson_source,
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) struct EffectView<'a> {
    row: &'a Cell,
    id: &'a str,
    ty: &'a str,
    non_lesson_source: bool,
}

impl<'a> EffectView<'a> {
    pub(crate) fn as_row(self) -> &'a Cell {
        self.row
    }
    pub(crate) fn id(self) -> &'a str {
        self.id
    }
    #[allow(dead_code)]
    pub(crate) fn ty(self) -> &'a str {
        self.ty
    }
    #[allow(dead_code)]
    pub(crate) fn non_lesson_source(self) -> bool {
        self.non_lesson_source
    }
}

// ============================================================================
// 2. BaseCosts / CardCosts / grow helpers (read-only Master ProduceCard metadata)
// ============================================================================

#[inline]
pub(crate) fn grow_type(m: &Cell) -> &str {
    let ty = s(&m["growType"]);
    ty.strip_prefix("ProduceCardGrowEffectType_").unwrap_or(ty)
}

#[inline]
pub(crate) fn pays_stamina(ty: &str) -> bool {
    ty.is_empty() || ty.contains("ExamStamina") || ty.contains("ExamCostType_Unknown")
}

#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct BaseCosts {
    pub cost: i32,
    pub review: i32,
    pub concentration: i32,
    pub full_power: i32,
    pub aggressive: i32,
    pub good: i32,
    pub excellent: i32,
    pub is_stamina: bool,
    pub penetrate: bool,
}

impl BaseCosts {
    pub(crate) fn compile(row: &Cell) -> Option<Self> {
        if row.is_null() {
            return None;
        }
        let forced = n(&row["forceStamina"]);
        let ty = s(&row["costType"]);
        let v = n(&row["costValue"]);
        let gauge = |k: &str| if ty.contains(k) { v } else { 0 };
        Some(Self {
            cost: if forced > 0 { forced } else { n(&row["stamina"]) },
            review: gauge("ExamReview"),
            concentration: gauge("ExamLessonBuff"),
            full_power: gauge("ExamFullPowerPoint"),
            aggressive: gauge("ExamCardPlayAggressive"),
            good: if ty.ends_with("ExamParameterBuff") { v } else { 0 },
            excellent: gauge("ExamParameterBuffMultiplePerTurn"),
            is_stamina: pays_stamina(ty),
            penetrate: forced > 0,
        })
    }
}

/// Resolved costs of a physical card on the current board.
#[derive(Clone, Copy, Debug, Default)]
pub struct CardCosts {
    pub stamina: i32,
    pub blockable: i32,
    pub force: i32,
    pub review: i32,
    pub concentration: i32,
    pub full_power: i32,
    pub aggressive: i32,
    pub good: i32,
    pub excellent: i32,
    pub fixed_by: Option<usize>,
}

impl CardCosts {
    pub(crate) fn audit(self) -> Cell {
        data!({
            "staminaCost": self.stamina, "blockableCost": self.blockable, "forceCost": self.force,
            "reviewCost": self.review, "concentrationCost": self.concentration, "fppCost": self.full_power,
            "aggressiveCost": self.aggressive, "parameterBuffCost": self.good,
            "parameterBuffPerTurnCost": self.excellent
        })
    }
}

// ============================================================================
// 3. CardFilter / SearchView / matches_form_pure (read-only ProduceCardSearch)
// ============================================================================

pub(crate) fn has_text(value: &str, part: &str) -> bool {
    value
        .as_bytes()
        .windows(part.len())
        .any(|v| v.eq_ignore_ascii_case(part.as_bytes()))
}

fn norm(value: &str) -> impl DoubleEndedIterator<Item = u8> + '_ {
    value
        .bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|v| v.to_ascii_uppercase())
}

fn norm_ends(value: &str, suffix: &[u8]) -> bool {
    norm(value)
        .rev()
        .take(suffix.len())
        .eq(suffix.iter().rev().copied())
}

fn scalar(v: &Cell) -> std::borrow::Cow<'_, str> {
    use std::borrow::Cow;
    match v {
        Cell::String(v) => Cow::Borrowed(v),
        Cell::Number(v) => Cow::Owned(v.to_string()),
        Cell::Bool(v) => Cow::Borrowed(if *v { "true" } else { "false" }),
        _ => Cow::Borrowed(""),
    }
}

fn norm_eq(a: &Cell, b: &Cell) -> bool {
    if a == b {
        return true;
    }
    if let (Some(a), Some(b)) = (a.as_str(), b.as_str()) {
        return norm(a).eq(norm(b));
    }
    norm(&scalar(a)).eq(norm(&scalar(b)))
}

fn unset(v: &Cell) -> bool {
    !b(v) || has_text(s(v), "Unknown")
}

pub(crate) fn initial_card_check(
    master: &Master,
    id: &str,
    up: i32,
    physical: Option<&Card>,
) -> R<bool> {
    let row = master.card(id, up);
    if row.is_null() {
        return Err(format!("opening card {id} not in master data"));
    }
    if b(&row["isInitial"]) {
        return Ok(true);
    }
    let Some(card) = physical else {
        return Ok(false);
    };
    let is_initial = |g: &Cell| {
        let v = if b(&g["growType"]) {
            s(&g["growType"])
        } else {
            s(&g["effectType"])
        };
        v == "InitialAdd" || v.ends_with("_InitialAdd")
    };
    if card.added_grows().iter().any(is_initial)
        || card
            .dynamic_ids()
            .iter()
            .any(|id| is_initial(master.grow(s(id))))
    {
        return Ok(true);
    }
    if let Some(ids) = card.captured_ids() {
        return Ok(ids.iter().any(|id| is_initial(master.grow(s(id)))));
    }
    let count = card.customize_count();
    if count == 0 {
        return Ok(false);
    }
    let custom = master.customization(id, up, count, card.customize_path(true));
    if b(&custom["ambiguous"]) {
        return Err(format!(
            "ambiguous opening customization for {id}; supply a MainStart capture or grow IDs"
        ));
    }
    Ok(arr(&custom["modifiers"]).iter().any(is_initial))
}

#[derive(Clone, Copy)]
pub(crate) struct CardFilter(u16);

impl CardFilter {
    pub(crate) const ANY: Self = Self(0);
    const TAG: u16 = 1 << 0;
    const IDS: u16 = 1 << 1;
    const UPGRADES: u16 = 1 << 2;
    const PLAN: u16 = 1 << 3;
    const CATEGORIES: u16 = 1 << 4;
    const COST: u16 = 1 << 5;
    const STATUS: u16 = 1 << 6;
    const EFFECT: u16 = 1 << 7;
    const GROUPS: u16 = 1 << 8;
    const RARITIES: u16 = 1 << 9;
    const CUSTOMIZED: u16 = 1 << 10;
    const DIRECT_POS: u16 = 1 << 11;
    const MATCH_MASK: u16 = (1 << 11) - 1;

    pub(crate) fn compile(row: &Cell) -> Self {
        let specified = |field: &Cell, unknown: &[u8]| {
            let v = scalar(field);
            !v.is_empty()
                && !norm(&v).eq(b"UNKNOWN".iter().copied())
                && !norm(&v).eq(unknown.iter().copied())
        };
        let mut bits = 0;
        for (bit, present) in [
            (Self::TAG, !s(&row["cardSearchTag"]).trim().is_empty()),
            (Self::IDS, !arr(&row["produceCardIds"]).is_empty()),
            (Self::UPGRADES, !arr(&row["upgradeCounts"]).is_empty()),
            (Self::PLAN, !unset(&row["planType"])),
            (Self::CATEGORIES, !arr(&row["cardCategories"]).is_empty()),
            (
                Self::COST,
                specified(&row["staminaMinMaxType"], b"CONDITIONMINMAXTYPEUNKNOWN"),
            ),
            (
                Self::STATUS,
                specified(&row["cardStatusType"], b"PRODUCECARDSEARCHSTATUSTYPEUNKNOWN"),
            ),
            (Self::EFFECT, !unset(&row["examEffectType"])),
            (Self::GROUPS, !arr(&row["effectGroupIds"]).is_empty()),
            (Self::RARITIES, !arr(&row["cardRarities"]).is_empty()),
            (Self::CUSTOMIZED, b(&row["isCustomized"])),
            (Self::DIRECT_POS, {
                let pos = s(&row["cardPositionType"]);
                ["Target", "Self", "Playing"]
                    .iter()
                    .any(|v| has_text(pos, v))
            }),
        ] {
            if present {
                bits |= bit;
            }
        }
        Self(bits)
    }

    pub(crate) fn bind(self, row: &Cell) -> SearchView<'_> {
        SearchView { row, filter: self }
    }

    fn has(self, bit: u16) -> bool {
        self.0 & bit != 0
    }

    #[inline]
    pub(crate) fn bits(self) -> u16 {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SearchView<'a> {
    pub(crate) row: &'a Cell,
    filter: CardFilter,
}

impl<'a> SearchView<'a> {
    pub(crate) fn raw(row: &'a Cell) -> Self {
        CardFilter::compile(row).bind(row)
    }

    pub(crate) fn matches_card(self, master: &Master, card: &Card) -> R<bool> {
        matches_form_uncached(master, self, card.id(), card.upgrade_count(), Some(card))
    }

    pub(crate) fn matches_ticket(self, master: &Master, id: &str, upgrade: i32) -> R<bool> {
        matches_form_uncached(master, self, id, upgrade, None)
    }
}

pub(crate) fn matches_form_pure(
    master: &Master,
    search: SearchView<'_>,
    id: &str,
    upgrade: i32,
) -> bool {
    let SearchView { row, filter } = search;
    let pure_filter = CardFilter(filter.0 & !CardFilter::CUSTOMIZED);
    matches_form_uncached(
        master,
        SearchView {
            row,
            filter: pure_filter,
        },
        id,
        upgrade,
        None,
    )
    .unwrap_or(false)
}

pub(crate) fn matches_form_static(
    master: &Master,
    search: SearchView<'_>,
    id: &str,
    upgrade: i32,
) -> bool {
    let SearchView { row, filter } = search;
    let m = master.card(id, upgrade);
    if m.is_null() {
        return true;
    }
    if filter.has(CardFilter::TAG) && !norm_eq(&row["cardSearchTag"], &m["searchTag"]) {
        return false;
    }
    if filter.has(CardFilter::IDS) && !arr(&row["produceCardIds"]).contains(&m["id"]) {
        return false;
    }
    if filter.has(CardFilter::PLAN) && !norm_eq(&row["planType"], &m["planType"]) {
        return false;
    }
    if filter.has(CardFilter::CATEGORIES)
        && !arr(&row["cardCategories"])
            .iter()
            .any(|v| norm_eq(v, &m["category"]))
    {
        return false;
    }
    if filter.has(CardFilter::COST) {
        let mm = scalar(&row["staminaMinMaxType"]);
        if !norm_eq(&row["costType"], &m["costType"]) {
            return false;
        }
        let cost = n(&m[if unset(&row["costType"]) {
            "stamina"
        } else {
            "costValue"
        }]);
        let min = n(&row["staminaMin"]);
        let max = n(&row["staminaMax"]);
        if norm_ends(&mm, b"MINMAX") {
            if cost < min || cost > max {
                return false;
            }
        } else if norm_ends(&mm, b"MIN") && cost < min || norm_ends(&mm, b"MAX") && cost > max {
            return false;
        }
    }
    !filter.has(CardFilter::RARITIES)
        || arr(&row["cardRarities"])
            .iter()
            .any(|r| norm_eq(r, &m["rarity"]))
}

fn matches_form_uncached(
    master: &Master,
    search: SearchView<'_>,
    id: &str,
    upgrade: i32,
    physical: Option<&Card>,
) -> R<bool> {
    let SearchView { row, filter } = search;
    if (filter.0 & CardFilter::MATCH_MASK) == 0 {
        return Ok(true);
    }
    if filter.has(CardFilter::CUSTOMIZED) && !physical.is_some_and(|c| c.customize_count() > 0) {
        return Ok(false);
    }
    let m = master.card(id, upgrade);
    if m.is_null() {
        return Ok(true);
    }
    if filter.has(CardFilter::TAG) && !norm_eq(&row["cardSearchTag"], &m["searchTag"]) {
        return Ok(false);
    }
    if filter.has(CardFilter::IDS) && !arr(&row["produceCardIds"]).contains(&m["id"])
        || filter.has(CardFilter::UPGRADES)
            && !arr(&row["upgradeCounts"])
                .iter()
                .any(|v| v.as_i64() == Some(i64::from(upgrade)))
    {
        return Ok(false);
    }
    if filter.has(CardFilter::PLAN) && !norm_eq(&row["planType"], &m["planType"]) {
        return Ok(false);
    }
    if filter.has(CardFilter::CATEGORIES)
        && !arr(&row["cardCategories"])
            .iter()
            .any(|v| norm_eq(v, &m["category"]))
    {
        return Ok(false);
    }
    if filter.has(CardFilter::COST) {
        let mm = scalar(&row["staminaMinMaxType"]);
        if !norm_eq(&row["costType"], &m["costType"]) {
            return Ok(false);
        }
        let cost = n(&m[if unset(&row["costType"]) {
            "stamina"
        } else {
            "costValue"
        }]);
        let min = n(&row["staminaMin"]);
        let max = n(&row["staminaMax"]);
        if norm_ends(&mm, b"MINMAX") {
            if cost < min || cost > max {
                return Ok(false);
            }
        } else if norm_ends(&mm, b"MIN") && cost < min || norm_ends(&mm, b"MAX") && cost > max {
            return Ok(false);
        }
    }
    if filter.has(CardFilter::STATUS) {
        let status = scalar(&row["cardStatusType"]);
        let pm = scalar(&m["playMovePositionType"]);
        let ok = if norm_ends(&status, b"LOSTPLAY") {
            norm_ends(&pm, b"LOST") || norm_ends(&pm, b"6")
        } else if norm_ends(&status, b"GRAVEPLAY") {
            norm_ends(&pm, b"GRAVE") || norm_ends(&pm, b"5")
        } else if norm_ends(&status, b"INITIAL") {
            initial_card_check(master, id, upgrade, physical)?
        } else {
            norm_ends(&status, b"RESTRICT") && b(&m["isRestrict"])
        };
        if !ok {
            return Ok(false);
        }
    }
    let mut need_ty = filter.has(CardFilter::EFFECT);
    let mut need_group = filter.has(CardFilter::GROUPS);
    if need_ty || need_group {
        let groups = arr(&row["effectGroupIds"]);
        let group_matches = |v: &Cell| {
            arr(&v["effectGroupIds"])
                .iter()
                .any(|eg| groups.iter().any(|g| norm_eq(eg, g)))
        };
        let mut check = |eff: &Cell, need_group: &mut bool| {
            if eff.is_null() {
                return;
            }
            if need_ty && norm_eq(&eff["effectType"], &row["examEffectType"]) {
                need_ty = false;
            }
            if *need_group && group_matches(eff) {
                *need_group = false;
            }
        };
        for pe in arr(&m["playEffects"]) {
            check(
                master.effect(s(&pe["produceExamEffectId"])),
                &mut need_group,
            );
        }
        for gid in physical.into_iter().flat_map(|c| {
            c.captured_ids()
                .unwrap_or_default()
                .iter()
                .chain(c.dynamic_ids())
        }) {
            let g = master.row("ProduceCardGrowEffect", s(gid));
            if need_group && group_matches(g) {
                need_group = false;
            }
            if b(&g["playProduceExamEffectId"]) {
                check(
                    master.effect(s(&g["playProduceExamEffectId"])),
                    &mut need_group,
                );
            }
        }
        if need_ty || need_group {
            return Ok(false);
        }
    }
    Ok((!filter.has(CardFilter::RARITIES)
        || arr(&row["cardRarities"])
            .iter()
            .any(|r| norm_eq(r, &m["rarity"])))
        && (!filter.has(CardFilter::CUSTOMIZED)
            || physical.is_some_and(|c| c.customize_count() > 0)))
}

// ============================================================================
// 4. EnchantOptions / TriggerInputs / clauses (subscription registration helpers)
// ============================================================================

fn positive_id_num(v: &str) -> Option<i32> {
    if v.starts_with('0') || !v.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    v.parse().ok()
}

#[derive(Default)]
pub(crate) struct TriggerInputs<'a> {
    pub phase: &'a str,
    pub value: i32,
    pub field_type: &'a str,
    pub field_value: i32,
    pub search_id: &'a str,
}

impl<'a> TriggerInputs<'a> {
    pub(crate) fn from_row(row: &'a Cell) -> Self {
        Self {
            phase: s(&row["phaseTypes"][0]),
            value: n(&row["phaseValues"][0]),
            field_type: s(&row["fieldStatusTypes"][0]),
            field_value: n(&row["fieldStatusValues"][0]),
            search_id: s(&row["produceCardSearchId"]),
        }
    }

    pub(crate) fn captured(id: &str) -> Self {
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

pub(crate) fn clauses(row: &Cell) -> impl Iterator<Item = TriggerClause<&str>> {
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
            card: v["card"].as_u64().map(|i| i as C),
            card_provided: !v["card"].is_null(),
            from_item: b(&v["fromItem"]),
            from_drink: b(&v["fromDrink"]),
            encore: b(&v["encore"]),
            charges: (!v["charges"].is_null()).then(|| n(&v["charges"])),
            effect_turn: n(&v["effectTurn"]),
            per_turn_limit: n(&v["perTurnLimit"]),
            fire_turns: v["fireTurns"].as_array().map(Vec::as_slice),
            fire_order: v.get("fireOrder"),
            effect_ids: arr(&v["effectIds"]),
            captured_effects: arr(&v["capturedEffects"]),
        }
    }
}

pub(crate) fn resolve_enchant_effect(master: &Master, id: &str, native: &[Cell]) -> Option<Cell> {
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
            || tail(s(&part["pickRangeType"])) != "All"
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

#[allow(dead_code)]
pub(crate) fn is_interval_phase(p: &str) -> bool {
    matches!(phase_name(p), "ExamTurnInterval" | "ExamEndTurnInterval")
}

#[cfg(test)]
mod filter_tests {
    use super::*;

    fn test_master(searches: Cell) -> Master {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceCardSearch"] = searches;
        tables["ProduceCard"] = data!([
            {"id":"x","upgradeCount":0,"searchTag":"a-b","planType":"Free","category":"act",
             "costType":"hp","costValue":4,"playMovePositionType":"Lost","rarity":2},
            {"id":"x","upgradeCount":2,"searchTag":"a-b","planType":"Free","category":"act",
             "costType":"hp","costValue":4,"playMovePositionType":"Lost","rarity":2}
        ]);
        tables["ProduceCardCustomize"] = data!([
            {"id":"c1","produceCardId":"x","customizeCountMax":1,"produceCardGrowEffectId":"grow"},
            {"id":"c2","produceCardId":"x","customizeCountMax":1,"produceCardGrowEffectId":"grow"}
        ]);
        tables["ProduceExamEffect"] = data!([{"id":"effect","effectType":"ProduceExamEffectType_ExamBlock"}]);
        tables["ProduceCardGrowEffect"] = data!([{"id":"grow","effectType":"InitialAdd",
            "effectGroupIds":["new-group"],"playProduceExamEffectId":"effect"}]);
        Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap()
    }

    #[test]
    fn edited_search_uses_its_own_fields_and_requested_upgrade() {
        let m = test_master(data!([{"id":"allow"},{"id":"limit","produceCardIds":["x"],"upgradeCounts":[2],
            "cardSearchTag":"A B","planType":"free","cardCategories":["ACT"],"staminaMinMaxType":"MinMax",
            "costType":"hp","staminaMin":4,"staminaMax":4,"cardStatusType":"LostPlay","cardRarities":["2"]}]));
        let card = Card::from_cell(data!({"id":"x","upgradeCount":2}));
        assert_eq!(m.search_view("limit").matches_card(&m, &card), Ok(true));
        assert_eq!(m.search_view("limit").matches_card(&m, &Card::fresh("x".into(), 0)), Ok(false));
        assert_eq!(m.search_view("limit").matches_card(&m, &Card::fresh("missing".into(), 0)), Ok(true));
        for (key, value) in [
            ("cardSearchTag", data!("C")), ("produceCardIds", data!(["y"])), ("upgradeCounts", data!(["2"])),
            ("planType", data!("sense")), ("cardCategories", data!(["other"])), ("cardStatusType", data!("GravePlay")),
            ("cardRarities", data!([3])), ("isCustomized", data!(true)),
        ] {
            let mut edited = m.search("allow").clone();
            edited[key] = value;
            assert_eq!(SearchView::raw(&edited).matches_card(&m, &card), Ok(false), "{key}");
        }
        let mut costly = m.search("limit").clone();
        costly["staminaMin"] = 5.into();
        assert_eq!(SearchView::raw(&costly).matches_card(&m, &card), Ok(false));
        costly["staminaMinMaxType"] = "ConditionMinMaxType_Unknown".into();
        assert_eq!(SearchView::raw(&costly).matches_card(&m, &card), Ok(true));
    }

    #[test]
    fn tickets_and_physical_copies_disagree_after_growth() {
        let m = test_master(data!([{"id":"extra","effectGroupIds":["NEW GROUP"],"examEffectType":"ProduceExamEffectType_ExamBlock"},
            {"id":"initial","cardStatusType":"Initial"},{"id":"excluded","produceCardIds":["y"],"cardStatusType":"Initial"}]));
        for id in ["extra", "initial"] {
            let view = m.search_view(id);
            assert_eq!(view.matches_ticket(&m, "x", 0), Ok(false));
            assert_eq!(view.matches_card(&m, &Card::fresh("x".into(), 0)), Ok(false));
            for field in ["customizeGrowEffectIds", "dynamicGrowEffectIds"] {
                let mut copy = data!({"id":"x","customizeCount":1});
                copy[field] = data!(["grow"]);
                let card = Card::from_cell(copy);
                assert_eq!(view.matches_card(&m, &card), Ok(true));
                assert_eq!(SearchView::raw(view.row).matches_card(&m, &card), Ok(true));
            }
        }
        let unresolved = Card::from_cell(data!({"id":"x","customizeCount":1}));
        assert!(m.search_view("initial").matches_card(&m, &unresolved).unwrap_err().contains("ambiguous"));
        assert_eq!(m.search_view("excluded").matches_card(&m, &unresolved), Ok(false));
    }

    #[test]
    fn added_initial_growth_does_not_poison_form_cache_or_tickets() {
        for grown_first in [false, true] {
            std::thread::spawn(move || {
                let m = test_master(data!([
                    {"id":"initial","cardStatusType":"Initial"},
                    {"id":"ordinary","produceCardIds":["x"]}
                ]));
                let plain = Card::fresh("x".into(), 0);
                let grown = Card::from_cell(data!({"id":"x","addedGrows":[{"growType":"InitialAdd"}]}));
                let copies = if grown_first { [(&grown, true), (&plain, false)] }
                    else { [(&plain, false), (&grown, true)] };
                for _ in 0..2 {
                    for (card, expected) in copies {
                        assert_eq!(m.search_view("initial").matches_card(&m, card), Ok(expected));
                        assert_eq!(m.search_view("initial").matches_ticket(&m, "x", 0), Ok(false));
                        assert_eq!(m.search_view("ordinary").matches_card(&m, card), Ok(true));
                        assert_eq!(m.search_view("ordinary").matches_ticket(&m, "x", 0), Ok(true));
                    }
                }
            }).join().unwrap();
        }
    }
}
