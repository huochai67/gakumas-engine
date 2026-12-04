use crate::*;
use std::collections::{HashMap, HashSet};

fn grow_type(m: &Cell) -> &str {
    let ty = s(&m["growType"]);
    ty.strip_prefix("ProduceCardGrowEffectType_").unwrap_or(ty)
}
fn text<'a>(row: &'a Cell, keys: &[&str]) -> &'a str {
    keys.iter()
        .map(|k| s(&row[*k]))
        .find(|s| !s.is_empty())
        .unwrap_or("")
}
fn add(row: &mut Cell, key: &str, value: i32) {
    row[key] = data!(n(&row[key]) + value);
}
fn duration_target(ty: &str) -> Option<&'static str> {
    Some(match ty {
        "ParameterBuffTurnAdd" | "ParameterBuffTurnReduce" => {
            "ProduceExamEffectType_ExamParameterBuff"
        }
        "ParameterBuffMultiplePerTurnAdd" | "ParameterBuffMultiplePerTurnReduce" => {
            "ProduceExamEffectType_ExamParameterBuffMultiplePerTurn"
        }
        "StaminaConsumptionDownTurnAdd" | "StaminaConsumptionDownTurnReduce" => {
            "ProduceExamEffectType_ExamStaminaConsumptionDown"
        }
        "StaminaConsumptionAddTurnAdd" | "StaminaConsumptionAddTurnReduce" => {
            "ProduceExamEffectType_ExamStaminaConsumptionAdd"
        }
        _ => return None,
    })
}
pub(crate) fn is_duration_grow_modifier(m: &Cell) -> bool {
    duration_target(grow_type(m)).is_some()
}
pub(crate) fn duration_grow_turns(effect: &Cell, mods: &[&Cell]) -> Option<i32> {
    let kind = s(&effect["effectType"]);
    let base = &effect["effectTurn"];
    let mut turns = None;
    for &m in mods {
        let ty = grow_type(m);
        if duration_target(ty) == Some(kind) {
            let delta = n(&m["value"]);
            let old = turns.unwrap_or_else(|| n(base));
            turns = Some(
                (old + if ty.ends_with("Reduce") {
                    -delta
                } else {
                    delta
                })
                .max(1),
            );
        }
    }
    turns.filter(|&v| base.as_i64() != Some(i64::from(v)))
}

/// Only the immutable form operands are shared by rollouts. A physical copy's
/// grows, both clamps, and all board-dependent adjustments still run per quote.
#[derive(Clone, Copy, Default)]
pub(crate) struct BaseCosts {
    cost: i32,
    review: i32,
    concentration: i32,
    full_power: i32,
    aggressive: i32,
    good: i32,
    excellent: i32,
    is_stamina: bool,
    penetrate: bool,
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
    pub(crate) fn missing(card: &Card) -> Self {
        Self {
            cost: card.stamina_cost(),
            is_stamina: true,
            penetrate: true,
            ..Self::default()
        }
    }
}

/// Resolved costs of this physical card on the current board. Buff costs are
/// separate wallets; the stance surcharge bypasses block.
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
    pub(crate) fn pays_buff(self) -> bool {
        self.review > 0
            || self.concentration > 0
            || self.full_power > 0
            || self.aggressive > 0
            || self.good > 0
            || self.excellent > 0
    }
    pub(crate) fn audit(self) -> Cell {
        data!({"staminaCost":self.stamina,"blockableCost":self.blockable,"forceCost":self.force,
            "reviewCost":self.review,"concentrationCost":self.concentration,"fppCost":self.full_power,
            "aggressiveCost":self.aggressive,"parameterBuffCost":self.good,"parameterBuffPerTurnCost":self.excellent})
    }
}

use std::cell::RefCell;
use std::rc::Rc;

struct CapturedCacheEntry {
    master_id: u64,
    up: i32,
    count: i32,
    card_id: Arc<str>,
    key: Arc<Vec<Cell>>,
    val: Rc<Cell>,
}

const CAPTURED_CACHE_SIZE: usize = 64;
thread_local! {
    static CAPTURED_CACHE: RefCell<Box<[Option<CapturedCacheEntry>]>> =
        RefCell::new((0..CAPTURED_CACHE_SIZE).map(|_| None).collect::<Vec<_>>().into_boxed_slice());
}

pub(crate) enum Operands {
    Empty,
    Local(Rc<Cell>),
    Owned(Cell),
}
impl std::ops::Deref for Operands {
    type Target = Cell;
    fn deref(&self) -> &Cell {
        match self {
            Self::Empty => &Cell::Null,
            Self::Local(v) => v,
            Self::Owned(v) => v,
        }
    }
}

impl Engine {
    fn normalized_grow(&self, input: &Cell) -> Cell {
        if let Some(id) = input.as_str() {
            return self.master.grow(id).clone();
        }
        let id = text(input, &["id", "growEffectId"]);
        let ty = text(input, &["effectType", "growType"]);
        if id.is_empty() && ty.is_empty() {
            return Cell::Null;
        }
        crate::master::grow_modifier(input)
    }
    // Most copies have no customization. Internal consumers need only operands,
    // not an allocated object describing an empty captured/uncaptured selection.
    pub(crate) fn custom_operands(&self, c: C) -> R<Operands> {
        native_span!(Custom);
        let card = self.card(c);
        match card.captured_arc() {
            Some(ids) if ids.is_empty() => Ok(Operands::Empty),
            Some(ids) => self.captured_modifiers_local(card, ids).map(Operands::Local),
            None if card.customize_count() == 0 => Ok(Operands::Empty),
            None => self.uncaptured_modifiers(card, false).map(Operands::Owned),
        }
    }
    fn captured_modifiers_local(&self, card: &Card, captured: &Arc<Vec<Cell>>) -> R<Rc<Cell>> {
        let master_id = self.master.cache_id;
        let up = card.upgrade_count();
        let count = card.customize_count();
        let id = card.id();
        let ptr = Arc::as_ptr(captured) as usize;
        let slot = (master_id
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (ptr as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ card.id_hash()
            ^ ((up as u64) << 8)
            ^ (count as u64)) as usize
            & (CAPTURED_CACHE_SIZE - 1);
        let hit = CAPTURED_CACHE.with(|cache| {
            let borrow = cache.borrow();
            borrow[slot].as_ref().and_then(|e| {
                (e.master_id == master_id
                    && e.up == up
                    && e.count == count
                    && Arc::ptr_eq(&e.key, captured)
                    && e.card_id.as_ref() == id)
                    .then(|| Rc::clone(&e.val))
            })
        });
        if let Some(val) = hit {
            return Ok(val);
        }
        let shared = self.captured_modifiers(card, captured.as_slice())?;
        let local = Rc::new((*shared).clone());
        let id_arc = card
            .id_arc()
            .cloned()
            .unwrap_or_else(|| Arc::from(id));
        CAPTURED_CACHE.with(|cache| {
            cache.borrow_mut()[slot] = Some(CapturedCacheEntry {
                master_id,
                up,
                count,
                card_id: id_arc,
                key: Arc::clone(captured),
                val: Rc::clone(&local),
            });
        });
        Ok(local)
    }
    fn captured_modifiers(&self, card: &Card, captured: &[Cell]) -> R<Arc<Cell>> {
        let id = card.id();
        let up = card.upgrade_count();
        let count = card.customize_count();
        self.master.captured_grows(id, up, count, captured, || {
            let captured_ids: Vec<_> = captured.iter().map(s).collect();
            let resolved = self.master.rebind_grows(id, up, count, &captured_ids)?;
            let mut mods = Vec::new();
            if let Some(ids) = resolved {
                for gid in ids {
                    let m = self.master.grow(gid);
                    if m.is_null() {
                        return Err(format!("unresolved captured grow {gid} on {id}"));
                    }
                    mods.push(m.clone());
                }
            } else {
                for gid in captured {
                    let m = self.normalized_grow(gid);
                    if m.is_null() {
                        return Err(format!("unresolved captured grow {gid} on {id}"));
                    }
                    mods.push(m);
                }
            }
            Ok(data!({"modifiers":Cell::array(mods),"ambiguous":false,"pinned":true,"source":"capture"}))
        })
    }
    pub fn custom_modifiers(&self, c: C) -> R<Cell> {
        let card = self.card(c);
        if let Some(ids) = card.captured_ids() {
            if ids.is_empty() {
                return Ok(
                    data!({"modifiers":[],"ambiguous":false,"pinned":true,"source":"capture"}),
                );
            }
            return Ok(self.captured_modifiers(card, ids)?.as_ref().clone());
        }
        self.uncaptured_modifiers(card, true)
    }
    fn uncaptured_modifiers(&self, card: &Card, describe: bool) -> R<Cell> {
        let id = card.id();
        let up = card.upgrade_count();
        let count = card.customize_count();
        if count == 0 || self.master.card(id, up).is_null() {
            if !describe {
                return Ok(Cell::Null);
            }
            return Ok(data!({"modifiers":[],"ambiguous":false,"pinned":false}));
        }
        let pin = self
            .config
            .grow_pins
            .as_object()
            .filter(|pins| !pins.is_empty())
            .and_then(|pins| pins.get(&format!("{id}#{up}#{count}")))
            .and_then(Cell::as_array);
        if let Some(pin) = pin {
            let mut mods = Vec::with_capacity(pin.len());
            for g in pin {
                let m = self.normalized_grow(g);
                if m.is_null() {
                    return Err(format!("unresolved pinned grow {g} on {id}"));
                }
                mods.push(m);
            }
            return Ok(data!({"modifiers":Cell::array(mods),"ambiguous":false,"pinned":true}));
        }
        let custom = self
            .master
            .customization(id, up, count, card.customize_path(false));
        if count > 0 && b(&custom["ambiguous"]) {
            return Ok(
                data!({"modifiers":[],"ambiguous":true,"pinned":false,"candidates":arr(&custom["modifiers"]).len()}),
            );
        }
        // A live play only reads modifiers/ambiguity. Ordinary presets can use the
        // already compiled, shared master row instead of copying every modifier.
        if !describe && !b(&custom["ambiguous"]) {
            return Ok(custom.clone());
        }
        Ok(data!({"modifiers":arr(&custom["modifiers"]),"ambiguous":false,"pinned":false}))
    }
    pub fn arm_card_growth(&mut self, cards: &[C]) -> R {
        for &c in cards {
            let card = self.card(c);
            let check = card.expected_growth_key();
            if card.growth_key() == Some(check as i64) {
                continue;
            }
            let up = card.upgrade_count();
            self.card_mut(c).set_growth_key(check);
            let custom = self.custom_operands(c)?;
            let card = &self.cards[c];
            let row = self.master.card(card.id(), up);
            let swap = arr(&custom["modifiers"])
                .iter()
                .find(|m| grow_type(m) == "CardStatusEnchantChange")
                .map(|m| &m["statusEnchantId"])
                .filter(|id| !s(id).is_empty());
            let Cell::String(eid) = swap.unwrap_or(&row["produceCardStatusEnchantId"]) else {
                continue;
            };
            let old = card.growth_enchant();
            if eid.is_empty() || eid.as_ref() == old {
                continue;
            }
            let erow = self.master.enchant(eid);
            if arr(&erow["produceCardGrowEffectIds"]).is_empty() {
                continue;
            }
            let eid = Arc::clone(eid);
            let old_count = n(&self.master.enchant(old)["triggerCount"]);
            let mut prior = Enchant::default();
            if !old.is_empty() {
                for e in &mut self.enchantments {
                    if !e.is_null() && e.rule().card == Some(c) && e.rule().id.as_ref() == old {
                        let removed = e.take();
                        if prior.is_null() {
                            prior = removed;
                        }
                    }
                }
            }
            if let Some(i) = self.register_subscription(
                &eid,
                crate::enchants::EnchantOptions {
                    card: Some(c),
                    card_provided: true,
                    ..Default::default()
                },
            )? {
                let ench = &mut self.enchantments[i];
                ench.inherit_progress(&prior, old_count);
                ench.pending = false;
            }
            self.card_mut(c).set_growth_enchant(eid);
        }
        Ok(())
    }
    pub fn take_effect_play_count_buff(&mut self, c: C) -> R<i32> {
        for i in 0..self.statuses.len() {
            let st = &self.statuses[i];
            if !st.is_kind("effectPlayCountBuff") {
                continue;
            }
            let search = st.search_id().to_owned();
            if !self.matches_search(c, &search)? {
                continue;
            }
            let st = &mut self.statuses[i];
            let repeats = 1 + st.value().max(0);
            st.add_used(1);
            self.statuses.retain(|st| {
                !st.is_kind("effectPlayCountBuff")
                    || !((st.has_turns() && st.turns() <= 0)
                        || st.uses_truthy() && st.used() >= st.uses())
            });
            return Ok(repeats);
        }
        Ok(1)
    }
    pub fn apply_intrinsic_custom_lesson_modifiers(&mut self, c: C, custom: &Cell) {
        if b(&custom["ambiguous"]) {
            return;
        }
        let card = self.card(c);
        let mut key = String::new();
        let (mut value, mut hits) = (0, 0);
        for m in arr(&custom["modifiers"]) {
            let v = n(&m["value"]);
            match grow_type(m) {
                "LessonAdd" => value += v,
                "LessonCountAdd" => hits += v,
                _ => continue,
            }
            use std::fmt::Write;
            if !key.is_empty() {
                key.push('|');
            }
            write!(
                &mut key,
                "{}:{}:{}",
                s(&m["growType"]),
                v,
                text(m, &["effectId", "growEffectId"])
            )
            .unwrap();
        }
        if card.custom_lesson_key().unwrap_or("") == key {
            return;
        }
        self.card_mut(c).set_custom_lesson(key, value, hits);
    }
    pub fn apply_grow_modifier(&mut self, m: &Cell, c: C) -> R {
        let ty = grow_type(m);
        let v = n(&m["value"]);
        let signed = if ty.ends_with("Reduce") { -v } else { v };
        match ty {
            "AggressiveAdd" | "AggressiveReduce" => self.add_aggressive(signed)?,
            "ReviewAdd" | "ReviewReduce" => self.add_review(signed, &Cell::Null)?,
            "BlockAdd" | "BlockReduce" => self.add_block(self.calculate_add_block(signed, 1.0))?,
            "LessonAdd" | "LessonReduce" => self.card_mut(c).add_lesson_value(signed),
            "LessonCountAdd" | "LessonCountReduce" => self.card_mut(c).add_lesson_hits(signed),
            "FullPowerPointAdd" | "FullPowerPointReduce" => self.add_full_power_point(signed)?,
            "LessonBuffAdd" | "LessonBuffReduce" => self.add_concentration(signed)?,
            "LessonDependBlockAdd"
            | "LessonDependExamReviewAdd"
            | "LessonDependExamCardPlayAggressiveAdd" => {
                let gauge = match ty {
                    "LessonDependBlockAdd" => self.block,
                    "LessonDependExamReviewAdd" => self.status_value("review"),
                    _ => self.status_value("enthusiastic"),
                };
                let gain = ((gauge as f32) * (v as f32 / 1000.) - 1e-4).ceil() as i32;
                if gain > 0 {
                    self.add_parameter(gain, None, &Cell::Null)?;
                }
            }
            "EffectAdd" => {
                let master = self.pin_master();
                if let Some(effect) = master.effect_view(s(&m["effectId"])) {
                    self.apply_effect(effect, Some(c), None)?;
                }
            }
            // Rewrites and costs were consumed by the play/deal paths, not extra payouts here.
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
            | "CostParameterBuffMultiplePerTurnReduce" => (),
            _ => {
                let name = text(m, &["growType", "growEffectId"]);
                self.unmodeled(if name.is_empty() {
                    "unknown-grow"
                } else {
                    name
                })?;
            }
        }
        Ok(())
    }
    fn live_grow_cards(&self) -> impl Iterator<Item = C> + '_ {
        self.pools
            .hand
            .iter()
            .chain(&self.pools.deck)
            .chain(&self.pools.grave)
            .chain(&self.pools.lost)
            .chain(&self.pools.hold)
            .copied()
    }
    pub fn apply_entry_item_grows(&mut self, entry_grows: &Cell) -> R {
        let Some(entries) = entry_grows.as_object() else {
            return Ok(());
        };
        let master = self.pin_master();
        for (item, entry) in entries {
            let ids = arr(&entry["growIds"]);
            if ids.is_empty() {
                continue;
            }
            let mut mods = Vec::with_capacity(ids.len());
            for id in ids {
                let m = master.grow(s(id));
                if m.is_null() {
                    self.unmodeled(&format!("unresolved entry grow {id}"))?;
                    continue;
                }
                mods.push((s(id), m));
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
            for (id, lines) in lines {
                let pool: Vec<C> = self
                    .live_grow_cards()
                    .filter(|&c| self.card(c).id() == id)
                    .collect();
                let copies = (pool.len() as i32).max(1);
                if lines % copies != 0 {
                    return Err(format!("ambiguous opening item growth: {item} grants {lines} lines across {copies} copies of {id}"));
                }
                for c in pool {
                    for _ in 0..lines / copies {
                        for &(gid, m) in &mods {
                            self.card_mut(c).mark_entry(gid);
                            self.apply_grow_modifier(m, c)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
    pub fn opening_item_effect_counts(&self, items: &Cell, status_effects: &Cell) -> Vec<Cell> {
        let Some(statuses) = status_effects.as_array() else {
            return Vec::new();
        };
        // Stable encounter order matters when grants touch the same copy.
        let mut groups: Vec<(String, Vec<&str>, Cell)> = Vec::new();
        for item in arr(items) {
            let item_id = item.as_str().unwrap_or_else(|| s(&item["id"]));
            for e in self.master.item_effects(item_id) {
                let count = n(&e["effectCount"]);
                if !s(&e["effectType"]).ends_with("ExamStatusEnchant") || count <= 0 {
                    continue;
                }
                let row = self.master.enchant(s(&e["produceExamStatusEnchantId"]));
                if row.is_null() {
                    continue;
                }
                let trig_id = s(&row["produceExamTriggerId"]);
                let ids = refs(&row["produceExamEffectIds"], "produceExamEffectId");
                if let Some((_, _, group)) = groups
                    .iter_mut()
                    .find(|(t, eff, _)| t == trig_id && *eff == ids)
                {
                    add(group, "count", count);
                } else {
                    let effects: Vec<_> = ids
                        .iter()
                        .map(|id| self.master.effect(id))
                        .filter(|e| !e.is_null())
                        .collect();
                    let group = data!({"trigger":self.master.trigger(trig_id),"count":count,"remaining":0,"nativeCount":0,"effects":effects});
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
                    add(group, "remaining", n(&st["uses"]).max(0));
                    add(group, "nativeCount", 1);
                    break;
                }
            }
        }
        groups.into_iter().map(|(_, _, g)| g).collect()
    }
    fn opening_grant(&mut self, e: &Cell, timer: bool) -> R {
        if s(&e["pickRangeType"]) != "ProducePickRangeType_All" {
            return Err(format!(
                "opening {} growth needs uncaptured selection: {}",
                if timer { "timer" } else { "item" },
                s(&e["id"])
            ));
        }
        let gids = data!(refs(&e["produceCardGrowEffectIds"], "id"));
        self.add_grow_effects(s(&e["produceCardSearchId"]), &gids, &Cell::Null, !timer)
    }
    pub fn apply_opening_item_grows(&mut self, items: &Cell, status_effects: &Cell) -> R {
        if self.turn != 1 {
            return Ok(());
        }
        let phase = |tr: &Cell, name: &str| arr(&tr["phaseTypes"]).iter().any(|v| s(v) == name);
        for group in self.opening_item_effect_counts(items, status_effects) {
            if phase(&group["trigger"], "ProduceExamPhaseType_ExamStartExam") {
                continue;
            }
            for _ in n(&group["remaining"])..n(&group["count"]) {
                for e in arr(&group["effects"])
                    .iter()
                    .filter(|e| s(&e["effectType"]) == "ProduceExamEffectType_ExamAddGrowEffect")
                {
                    self.opening_grant(e, false)?;
                }
            }
        }
        let master = self.pin_master();
        for st in arr(status_effects) {
            let id = s(&st["triggerId"]);
            let tr = master.trigger(id);
            if !phase(tr, "ProduceExamPhaseType_ExamTurnTimer")
                || tr["phaseValues"][0].as_i64() != Some(1)
                || n(&st["turnCount"]) < 1
            {
                continue;
            }
            for e in arr(&st["effects"])
                .iter()
                .map(|e| master.effect(s(&e["id"])))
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
                if !self.x.setup_dynamic_grows_from_initial {
                    return Err(format!(
                        "opening timer growth needs initial card provenance: {id}"
                    ));
                }
                self.opening_grant(e, true)?;
            }
        }
        Ok(())
    }
    pub fn apply_setup_dynamic_grows(&mut self, initial_cards: &Cell) -> R {
        let initial: Option<HashMap<_, _>> = initial_cards
            .as_array()
            .map(|cards| cards.iter().map(|c| (&c["guid"], c)).collect());
        self.x.setup_dynamic_grows_from_initial = initial.is_some();
        let pool: Vec<_> = self.live_grow_cards().collect();
        let mut seen = HashSet::new();
        let master = self.pin_master();
        for c in pool {
            if !seen.insert(c) {
                continue;
            }
            let card = self.card(c);
            let source = match &initial {
                None => card.dynamic_ids(),
                Some(by_guid) => match by_guid.get(&card.guid_cell()) {
                    Some(src) => arr(&src["dynamicGrowEffectIds"]),
                    None if card.dynamic_ids().is_empty() => continue,
                    None => {
                        return Err(format!(
                            "initial growth provenance missing card: {}",
                            card.guid_or_id()
                        ))
                    }
                },
            };
            let entry = card.entry_ids();
            let mut value = None;
            let mut hits = None;
            for gid in source {
                if entry.contains(gid) {
                    continue;
                }
                let m = master.grow(s(gid));
                if m.is_null() {
                    return Err(format!("unresolved setup grow {gid}"));
                }
                let target = match grow_type(m) {
                    "LessonAdd" => &mut value,
                    "LessonCountAdd" => &mut hits,
                    _ => continue,
                };
                *target = Some(target.unwrap_or(0) + n(&m["value"]));
            }
            if let Some(v) = value {
                self.card_mut(c).add_lesson_value(v);
            }
            if let Some(h) = hits {
                self.card_mut(c).add_lesson_hits(h);
            }
        }
        Ok(())
    }
    pub fn add_grow_effects(
        &mut self,
        search: &str,
        ids: &Cell,
        effect_row: &Cell,
        snapshot: bool,
    ) -> R {
        let master = self.pin_master();
        let pool = if effect_row.is_null() {
            self.candidates_in(master.search_view(search))?
        } else {
            self.pick_cards(search, 0, effect_row)?
        };
        for gid in arr(ids) {
            let id = s(gid);
            let g = master.grow(id);
            if g.is_null() {
                self.unmodeled(&format!("unresolved grow {id}"))?;
                continue;
            }
            let ty = grow_type(g);
            let operand = data!({"growEffectId":id,"growType":g["growType"],"value":n(&g["value"]),"effectId":""});
            // Lesson/count and cost grants label even cards with no applicable operand.
            // Block grants rewrite an existing shield effect: without that target the
            // server shows neither a label nor a payout.
            let needs_block_target = matches!(ty, "BlockAdd" | "BlockReduce");
            for &c in &pool {
                if self.config.hosted_audition && !needs_block_target {
                    self.card_mut(c).record_grow_grant(gid);
                }
                let card = self.card(c);
                let cid = card.id();
                let up = card.upgrade_count();
                let row = master.card(cid, up);
                if matches!(
                    ty,
                    "CostAdd" | "CostReduce" | "CostPenetrateAdd" | "CostPenetrateReduce"
                ) {
                    let cost = s(&row["costType"]);
                    if row.is_null()
                        || !pays_stamina(cost)
                        || (n(&row["forceStamina"]) > 0) != ty.starts_with("CostPenetrate")
                    {
                        continue;
                    }
                }
                if matches!(
                    ty,
                    "LessonAdd"
                        | "LessonReduce"
                        | "LessonCountAdd"
                        | "LessonCountReduce"
                        | "BlockAdd"
                        | "BlockReduce"
                ) {
                    let accepts = |eff: &Cell| {
                        let et = s(&eff["effectType"]);
                        match ty {
                            "BlockAdd" | "BlockReduce" => et == "ProduceExamEffectType_ExamBlock",
                            "LessonAdd" | "LessonReduce" => self.is_lesson_value_effect(et),
                            _ => et.starts_with("ProduceExamEffectType_ExamLesson"),
                        }
                    };
                    let custom = self.custom_operands(c)?;
                    let extra = arr(&custom["modifiers"])
                        .iter()
                        .filter(|m| grow_type(m) == "EffectAdd")
                        .any(|m| accepts(master.effect(s(&m["effectId"]))));
                    let groups = arr(&row["effectGroupIds"]);
                    let own = if matches!(ty, "LessonCountAdd" | "LessonCountReduce")
                        && !groups.is_empty()
                    {
                        groups.iter().any(|v| s(v).contains("exam_lesson-"))
                    } else {
                        arr(&master.card_effects(cid, up)["effects"])
                            .iter()
                            .any(accepts)
                    };
                    if !extra && !own {
                        continue;
                    }
                }
                if self.config.hosted_audition && needs_block_target {
                    self.card_mut(c).record_grow_grant(gid);
                }
                if self.x.playing == Some(c) {
                    self.x.pending_grows.push((c, operand.clone()));
                } else {
                    let card = self.card_mut(c);
                    card.push_added_grow(operand.clone());
                    if snapshot {
                        card.mark_entry(id);
                    }
                }
            }
        }
        Ok(())
    }
    pub fn stamina_cost_factor(&self, value: f32) -> f32 {
        let mut f = value;
        let rules = &self.config.settings;
        let high = self.stance.step >= 2;
        let stance_permil = match self.stance.ty {
            1 => Some(if high {
                rules.concentration_stamina_multiple_permil2
            } else {
                rules.concentration_stamina_multiple_permil1
            }),
            2 => Some(if high {
                rules.preservation_stamina_multiple_permil2
            } else {
                rules.preservation_stamina_multiple_permil1
            }),
            4 => Some(rules.over_preservation_stamina_multiple_permil),
            _ => None,
        };
        if let Some(permil) = stance_permil {
            f *= permil as f32 / 1000.;
        }
        if self.has("staminaConsumptionDown") {
            let permil = if self.has("staminaConsumptionDownAdd") {
                rules.stamina_consumption_down_add_permil
            } else {
                rules.stamina_consumption_down_permil
            };
            f *= (1000. - permil as f32) / 1000.;
        }
        if self.has("staminaConsumptionAdd") {
            let permil = if self.has("staminaConsumptionAddDown") {
                rules.stamina_consumption_add_down_permil
            } else {
                rules.stamina_consumption_add_permil
            };
            f *= (1000. + permil as f32) / 1000.;
        }
        f
    }
    pub fn buff_cost_factor(&self) -> f32 {
        let mut f = 1.;
        if self.has("buffConsumptionDown") {
            f *= (1000. - self.config.settings.buff_consumption_down_permil as f32) / 1000.;
        }
        if self.has("buffConsumptionAdd") {
            f *= (1000. + self.config.settings.buff_consumption_add_permil as f32) / 1000.;
        }
        f
    }
    pub fn score_value_of(&self, c: C) -> i32 {
        let card = self.card(c);
        arr(&self.master.card_effects(card.id(), card.upgrade_count())["effects"])
            .iter()
            .find(|e| s(&e["effectType"]).contains("ExamAggressive"))
            .map_or(0, |e| {
                n(&e["effectValue1"])
                    * match n(&e["effectCount"]) {
                        0 => 1,
                        v => v,
                    }
            })
    }
    /// Observe a cost without spending the random draws a real coupon lookup may require.
    pub fn card_stats(&mut self, c: C) -> R<CardCosts> {
        let custom = self.custom_operands(c)?;
        let rng = self.rng;
        let result = self.card_stats_with(c, &custom);
        self.rng = rng;
        result.map(|(debit, _)| debit)
    }
    /// Debit and minimum HP needed to *choose* this card on the current board.
    /// Hosted checks the listed price against HP/block before a payment coupon or stance surcharge.
    /// Resolve matching coupons even for a menu probe: a random-order search can advance the
    /// stream observed by the subsequent play condition. `can_play_card` restores it afterwards.
    pub(crate) fn card_stats_with(&mut self, c: C, custom: &Cell) -> R<(CardCosts, i32)> {
        native_span!(Cost);
        let card = self.card(c);
        let BaseCosts {
            mut cost,
            mut review,
            mut concentration,
            mut full_power,
            mut aggressive,
            mut good,
            mut excellent,
            is_stamina,
            penetrate,
        } = self.master.base_costs(card);
        // The intrinsic base is clamped first, independently of later exam-time grants.
        for mods in [arr(&custom["modifiers"]), card.added_grows()] {
            for m in mods {
                let ty = grow_type(m);
                let v = n(&m["value"]);
                let delta = if ty.ends_with("Reduce") { -v } else { v };
                match ty {
                    "CostReduce" | "CostAdd" if is_stamina && !penetrate => cost += delta,
                    "CostPenetrateReduce" | "CostPenetrateAdd" if is_stamina && penetrate => {
                        cost += delta
                    }
                    "CostReviewReduce" | "CostReviewAdd" => review += delta,
                    "CostLessonBuffReduce" | "CostLessonBuffAdd" => concentration += delta,
                    "CostFullPowerPointReduce" | "CostFullPowerPointAdd" => full_power += delta,
                    "CostAggressiveReduce" | "CostAggressiveAdd" => aggressive += delta,
                    "CostParameterBuffReduce" | "CostParameterBuffAdd" => good += delta,
                    "CostParameterBuffMultiplePerTurnReduce" => excellent += delta,
                    _ => (),
                }
            }
            cost = cost.max(0);
        }
        let listed = self.stamina_cost_factor(cost as f32).ceil() as i32;
        let surcharge = (self.stance.ty == 1 && self.stance.step >= 2) as i32;
        let mut fixed = None;
        let hosted = self.config.hosted_audition;
        if is_stamina && self.has("cardCostFix") {
            let n_st = self.statuses.len();
            for i in 0..n_st {
                let st = &self.statuses[i];
                if !st.is_kind("cardCostFix") || (st.uses_truthy() && st.used() >= st.uses()) {
                    continue;
                }
                let sid = st.search_id().to_owned();
                if self.matches_search(c, &sid)? {
                    fixed = Some(i);
                    break;
                }
            }
        }
        let add = self.status_value("staminaConsumptionAddFix");
        let down = self.status_value("staminaConsumptionDownFix");
        let threshold = self.status_value("staminaReduceChange");
        let adjusted = |value: i32| {
            let amount = (value + add - down).max(0);
            if threshold > 0 && amount <= threshold { self.config.settings.stamina_reduce_change } else { amount }
        };
        let listed = adjusted(listed);
        let cost = fixed.map_or(listed, |i| adjusted(self.statuses[i].value().max(0)));
        let menu = if hosted { listed } else { cost };
        let hp_to_play = if penetrate { menu } else { (menu - self.block).max(0) }
            + if hosted { 0 } else { surcharge };
        let bf = self.buff_cost_factor();
        let scale = |v: i32| (v.max(0) as f32 * bf).ceil() as i32;
        Ok((CardCosts {
            stamina: cost + surcharge,
            blockable: if penetrate { 0 } else { cost },
            force: if penetrate { cost } else { surcharge },
            review: scale(review),
            concentration: scale(concentration),
            full_power: scale(full_power),
            aggressive: scale(aggressive),
            good: scale(good),
            excellent: scale(excellent),
            fixed_by: fixed,
        }, hp_to_play))
    }
}
fn pays_stamina(ty: &str) -> bool {
    ty.is_empty() || ty.contains("ExamStamina") || ty.contains("ExamCostType_Unknown")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosted_labels_keep_inert_grants_interleaved_without_paying_them() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceCard"] = data!([{"id":"setup","upgradeCount":0}]);
        tables["ProduceCardGrowEffect"] = data!([
            {"id":"lesson","effectType":"LessonAdd","value":9},
            {"id":"shield","effectType":"BlockAdd","value":6},
            {"id":"agg","effectType":"AggressiveAdd","value":4}
        ]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        for hosted in [false, true] {
            let mut e = Engine::empty(master.clone(), &mut data!({"hostedAudition":hosted}));
            let c = e.add_card(data!({"id":"setup","dynamicGrowEffectIds":["old"]}));
            e.pools.deck.push(c);
            let parent = e.clone();
            e.add_grow_effects("", &data!(["lesson","agg","shield","lesson"]), &Cell::Null, false).unwrap();
            let card = e.card(c);
            assert_eq!(card.visible_grow_ids().collect::<Vec<_>>(), if hosted {
                vec!["old","lesson","agg","lesson"]
            } else { vec!["old","agg"] });
            assert_eq!(card.added_grows().iter().map(|m| s(&m["growEffectId"])).collect::<Vec<_>>(), ["agg"]);
            assert!(parent.card(c).visible_grow_ids().eq(["old"]));
        }
    }
    #[test]
    fn imported_and_late_price_grants_apply_after_the_intrinsic_clamp_only_on_their_copy() {
        let mut t = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { t[name] = data!([]); }
        t["ProduceCard"] = data!([{"id":"fee","upgradeCount":0,"stamina":4}]);
        let m = Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap();
        let mut parent = Engine::empty(Arc::new(m), &mut data!({}));
        let mut added = vec![data!({"growType":"LessonAdd","value":9});31];
        added[0] = data!({"growType":"ProduceCardGrowEffectType_CostAdd","value":2});
        added[29] = data!({"growType":"CostReviewAdd","value":7});
        let mut card = data!({"id":"fee"});
        card["addedGrows"] = Cell::array(added);
        let c = parent.add_card(card);
        let mut child = parent.clone();
        child.card_mut(c).push_added_grow(data!({"growType":"CostReduce","value":1}));
        child.card_mut(c).push_added_grow(data!({"growType":"CostAdd","value":5}));
        let custom = data!({"modifiers":[{"growType":"CostReduce","value":99}]});
        let (a, ha) = parent.card_stats_with(c,&custom).unwrap();
        let (b, hb) = child.card_stats_with(c,&custom).unwrap();
        assert_eq!((a.stamina,a.review,ha),(2,7,2));
        assert_eq!((b.stamina,b.review,hb),(6,7,6));
    }
    #[test]
    fn duration_grows_clamp_each_step_and_rewrite_nonnumeric_turns() {
        let ty = "ProduceExamEffectType_ExamParameterBuff";
        let down = data!({"growType":"ParameterBuffTurnReduce", "value":5});
        let up = data!({"growType":"ParameterBuffTurnAdd", "value":2});
        let base = data!({"effectType":ty, "effectTurn":3});
        assert_eq!(duration_grow_turns(&base, &[&down, &up]), None);
        let captured = data!({"effectType":ty, "effectTurn":"3"});
        assert_eq!(duration_grow_turns(&captured, &[&down, &up]), Some(3));
        assert_eq!(duration_grow_turns(&captured, &[&up, &down]), Some(1));
        assert_eq!(duration_grow_turns(&captured, &[]), None);
    }
}
