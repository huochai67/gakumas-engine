use crate::{b, n, Cell, Fields};
use std::sync::Arc;

// Physical state has native storage. Only unknown metadata and noncanonical wire values
// (e.g. a string-valued upgradeCount) need a residual record. The masks distinguish
// missing/null/zero and let a write discard an exceptional spelling without scanning keys.
trait WireField: Default {
    fn decode(value: Cell) -> (Self, Option<Cell>);
    fn encode(&self) -> Cell;
}
impl WireField for i32 {
    fn decode(value: Cell) -> (Self, Option<Cell>) {
        let x = n(&value);
        let exact = value.as_i64() == Some(i64::from(x));
        (x, (!exact).then_some(value))
    }
    fn encode(&self) -> Cell {
        (*self).into()
    }
}
impl WireField for bool {
    fn decode(value: Cell) -> (Self, Option<Cell>) {
        match value {
            Cell::Bool(x) => (x, None),
            v => (b(&v), Some(v)),
        }
    }
    fn encode(&self) -> Cell {
        (*self).into()
    }
}
impl WireField for Option<Arc<str>> {
    fn decode(value: Cell) -> (Self, Option<Cell>) {
        match value {
            Cell::String(x) => (Some(x), None),
            v => (None, Some(v)),
        }
    }
    fn encode(&self) -> Cell {
        self.as_ref()
            .map_or(Cell::Null, |v| Cell::String(v.clone()))
    }
}
impl WireField for Option<Arc<Vec<Cell>>> {
    fn decode(value: Cell) -> (Self, Option<Cell>) {
        match value {
            Cell::Array(x) => (Some(x), None),
            v => (None, Some(v)),
        }
    }
    fn encode(&self) -> Cell {
        self.as_ref().map_or(Cell::Null, |v| Cell::Array(v.clone()))
    }
}
type Text = Option<Arc<str>>;
type List = Option<Arc<Vec<Cell>>>;

pub(crate) const CARD_FLAG_TRB: u8 = 1;
pub(crate) const CARD_FLAG_ACT: u8 = 2;
pub(crate) const CARD_FLAG_MEN: u8 = 4;

#[inline]
fn compute_id_meta(id: &str) -> (u64, u8) {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in id.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let mut flags = 0u8;
    if id.contains("-trb-") || id.contains("-acc-") {
        flags |= CARD_FLAG_TRB;
    }
    if id.contains("-act-") {
        flags |= CARD_FLAG_ACT;
    }
    if id.contains("-men-") {
        flags |= CARD_FLAG_MEN;
    }
    (h, flags)
}

macro_rules! card_fields {
    ($($key:ident $field:ident : $ty:ty = $wire:literal),+ $(,)?) => {
        #[derive(Clone, Copy)]
        enum Key { $($key,)+ }
        impl Key {
            fn bit(self) -> u32 { 1 << (self as u8) }
            fn name(self) -> &'static str { match self { $(Self::$key => $wire,)+ } }
        }
        #[derive(Default, Clone, Debug)]
        pub struct Card {
            $($field: $ty,)+
            present: u32,
            exceptional: u32,
            object: bool,
            id_flags: u8,
            id_hash: u64,
            form_master: u64,
            form_idx: u32,
            residual: Cell,
            // Hosted names the grant on every selected copy, even if it has no matching operand.
            // This is evidence, not part of the native card payload or the payout loop.
            granted: List,
        }
        impl Card {
            pub fn from_cell(value: Cell) -> Self {
                let Cell::Object(mut fields) = value else {
                    return Self { residual: value, ..Self::default() };
                };
                let mut card = Self { object: true, ..Self::default() };
                if fields.is_empty() { return card; }
                let mut rest = Vec::new();
                for (name, slot) in fields.iter_mut() {
                    let value = slot.take();
                    let unusual = match name {
                        $($wire => {
                            let key = Key::$key.bit();
                            card.present |= key;
                            let (v, remainder) = <$ty>::decode(value);
                            card.$field = v;
                            if remainder.is_some() { card.exceptional |= key; }
                            remainder
                        },)+
                        _ => Some(value),
                    };
                    if let Some(v) = unusual { rest.push((name, v)); }
                }
                if !rest.is_empty() { card.residual = Cell::Object(Fields::from_entries(&mut rest)); }
                let (h, fl) = compute_id_meta(card.id.as_deref().unwrap_or(""));
                card.id_hash = h;
                card.id_flags = fl;
                card
            }
            pub fn to_cell(&self) -> Cell {
                if !self.object { return self.residual.clone(); }
                let canonical = self.present & !self.exceptional;
                let extra = self.residual.as_object();
                if canonical == 0 {
                    return Cell::Object(extra.cloned().unwrap_or_default());
                }
                let mut out = Vec::with_capacity(canonical.count_ones() as usize + extra.map_or(0, Fields::len));
                if let Some(extra) = extra { out.extend(extra.iter().map(|(k, v)| (k, v.clone()))); }
                $(if canonical & Key::$key.bit() != 0 {
                    out.push(($wire, self.$field.encode()));
                })+
                Cell::Object(Fields::from_entries(&mut out))
            }
        }
    }
}
card_fields! {
    Id id: Text = "id", Guid guid: Text = "guid", Name name: Text = "name",
    UpgradeCount upgrade_count: i32 = "upgradeCount", CustomizeCount customize_count: i32 = "customizeCount",
    Path path: i32 = "customizePath", BaseUp base_up: i32 = "baseUpgradeCount",
    EffectLevels effect_levels: i32 = "effectUpgradeLevels", Stamina stamina: i32 = "staminaCost",
    Uid uid: i32 = "_uid", MoveTurn move_turn: i32 = "_moveEffectUsedTurn",
    LessonValue lesson_value: i32 = "lessonValueAdd", LessonHits lesson_hits: i32 = "lessonHitAdd",
    CustomValue custom_value: i32 = "_customLessonValueAdd", CustomHits custom_hits: i32 = "_customLessonHitAdd",
    CustomKey custom_key: Text = "_customLessonModifierKey", GrowthKey growth_key: i32 = "_growthCheckKey",
    GrowthEnchant growth_enchant: Text = "_growthEnchantId", Encore encore: bool = "_examEncoreRegistered",
    HoldRelease hold_release: bool = "_holdReleaseOnRecycle", Upgraded upgraded: bool = "upgradedInExam",
    Added added: List = "addedGrows", Captured captured: List = "customizeGrowEffectIds",
    Dynamic dynamic: List = "dynamicGrowEffectIds", Entry entry: List = "_appliedEntryGrowIds",
    Supports supports: List = "supportUpgradeIds", Fresh fresh: bool = "fresh", Custom custom: bool = "custom",
}

/// Snapshot-only counters: never infer charges from summed lesson bonuses.
#[derive(Default, Clone, Copy)]
pub(crate) struct GrowthCounters {
    pub phase: Option<i16>,
    pub spent: i16,
}

impl GrowthCounters {
    pub fn read(progress: &Cell, enchant_id: &str) -> Self {
        if enchant_id.is_empty() || progress["id"].as_str() != Some(enchant_id) {
            return Self::default();
        }
        let counter = |key: &str| progress[key].as_u64().and_then(|v| i16::try_from(v).ok());
        Self {
            phase: counter("phaseCount"),
            spent: counter("spendCount").unwrap_or(0),
        }
    }
}

impl Card {
    pub(crate) fn initial_growth_counters(&self, enchant_id: &str) -> GrowthCounters {
        GrowthCounters::read(&self.residual["growthProgress"], enchant_id)
    }

    /// Sound gameplay equivalence for exact-tail symmetry pruning: ignores only
    /// per-copy identity/label metadata (`uid`, `guid`, `name`), requiring every
    /// physical card modifier, upgrade, grow, cost, and residual field to match.
    #[allow(dead_code)]
    pub(crate) fn is_equivalent_for_play(&self, other: &Card) -> bool {
        if self.id_hash != other.id_hash
            || self.upgrade_count != other.upgrade_count
            || self.id_flags != other.id_flags
        {
            return false;
        }
        let ignore = Key::Uid.bit() | Key::Guid.bit() | Key::Name.bit();
        (self.present & !ignore) == (other.present & !ignore)
            && (self.exceptional & !ignore) == (other.exceptional & !ignore)
            && self.object == other.object
            && self.id == other.id
            && self.customize_count == other.customize_count
            && self.path == other.path
            && self.base_up == other.base_up
            && self.effect_levels == other.effect_levels
            && self.stamina == other.stamina
            && self.move_turn == other.move_turn
            && self.lesson_value == other.lesson_value
            && self.lesson_hits == other.lesson_hits
            && self.custom_value == other.custom_value
            && self.custom_hits == other.custom_hits
            && self.custom_key == other.custom_key
            && self.growth_key == other.growth_key
            && self.growth_enchant == other.growth_enchant
            && self.encore == other.encore
            && self.hold_release == other.hold_release
            && self.upgraded == other.upgraded
            && self.added == other.added
            && self.captured == other.captured
            && self.dynamic == other.dynamic
            && self.entry == other.entry
            && self.supports == other.supports
            && self.fresh == other.fresh
            && self.custom == other.custom
            && self.residual == other.residual
    }
    /// Sound 64-bit gameplay fingerprint matching `is_equivalent_for_play` (conservative on
    /// dynamic `Vec<Cell>` lists via `Arc` pointer identity so false merges are impossible).
    #[allow(dead_code)]
    pub(crate) fn exact_gameplay_hash(&self) -> Option<u64> {
        if !self.object || self.exceptional != 0 || !self.residual.is_null() {
            return None;
        }
        #[inline(always)]
        fn mix(mut h: u64, v: u64) -> u64 {
            h ^= v.wrapping_add(0x9e37_79b9_7f4a_7c15);
            h = h.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
            h ^ (h >> 31)
        }
        let ignore = Key::Uid.bit() | Key::Guid.bit() | Key::Name.bit();
        let mut h = mix(self.id_hash, (self.present & !ignore) as u64);
        h = mix(h, ((self.upgrade_count as u32 as u64) << 32) | (self.customize_count as u32 as u64));
        h = mix(h, ((self.path as u32 as u64) << 32) | (self.base_up as u32 as u64));
        h = mix(h, ((self.effect_levels as u32 as u64) << 32) | (self.stamina as u32 as u64));
        h = mix(h, ((self.move_turn as u32 as u64) << 32) | (self.lesson_value as u32 as u64));
        h = mix(h, ((self.lesson_hits as u32 as u64) << 32) | (self.custom_value as u32 as u64));
        h = mix(h, ((self.custom_hits as u32 as u64) << 32) | (self.growth_key as u32 as u64));
        let flags = (self.id_flags as u64)
            | ((self.encore as u64) << 8)
            | ((self.hold_release as u64) << 9)
            | ((self.upgraded as u64) << 10)
            | ((self.fresh as u64) << 11)
            | ((self.custom as u64) << 12);
        h = mix(h, flags);
        if let Some(ref s) = self.custom_key {
            for &b in s.as_bytes() { h = mix(h, b as u64); }
        }
        if let Some(ref s) = self.growth_enchant {
            for &b in s.as_bytes() { h = mix(h, (b as u64) ^ 0x5a00); }
        }
        for opt in [&self.added, &self.captured, &self.dynamic, &self.entry, &self.supports] {
            let tag = match opt {
                Some(arc) if !arc.is_empty() => Arc::as_ptr(arc) as usize as u64,
                _ => 0,
            };
            h = mix(h, tag);
        }
        Some(h)
    }
    pub fn guid_str(&self) -> Option<&str> {
        self.guid.as_deref()
    }
    pub fn fixed_deck_order(&self) -> i32 {
        n(&self.residual["fixedDeckOrder"])
    }
    /// Public loadout customization pairs, retained verbatim on the physical copy.
    pub fn bench_customizes(&self) -> &[Cell] {
        crate::arr(&self.residual["_benchCustomizes"])
    }
    fn has(&self, key: Key) -> bool {
        self.present & key.bit() != 0
    }
    fn exception(&self, key: Key) -> Option<&Cell> {
        (self.exceptional & key.bit() != 0).then(|| &self.residual[key.name()])
    }
    fn nonnull(&self, key: Key) -> bool {
        self.has(key) && !self.exception(key).is_some_and(Cell::is_null)
    }
    fn exact_i64(&self, key: Key, value: i32) -> Option<i64> {
        if !self.has(key) {
            None
        } else if let Some(raw) = self.exception(key) {
            raw.as_i64()
        } else {
            Some(i64::from(value))
        }
    }
    fn wire<T: WireField>(&self, key: Key, value: &T) -> Cell {
        self.exception(key)
            .cloned()
            .unwrap_or_else(|| value.encode())
    }
    fn clear_exception(&mut self, key: Key) {
        if self.exceptional & key.bit() != 0 {
            self.residual.as_object_mut().unwrap().remove(key.name());
            self.exceptional &= !key.bit();
        }
    }
    fn mark(&mut self, key: Key) {
        self.clear_exception(key);
        if !self.object {
            // A null input can become a record. Other malformed card inputs used to
            // fail at the first property write; never silently manufacture a card.
            let shape = match self.residual {
                Cell::Null => None,
                Cell::Bool(_) => Some("boolean"),
                Cell::Number(_) => Some("number"),
                Cell::String(_) => Some("string"),
                Cell::Array(_) => Some("array"),
                Cell::Object(_) => unreachable!(),
            };
            if let Some(shape) = shape {
                panic!("cannot access key {:?} in JSON {shape}", key.name());
            }
            self.object = true;
        }
        self.present |= key.bit();
    }
    fn forget(&mut self, key: Key) {
        self.clear_exception(key);
        self.present &= !key.bit();
    }
    pub fn audit_cell(&self) -> Cell {
        let mut out = [const { ("", Cell::Null) }; 8];
        let mut used = 0;
        macro_rules! emit {
            ($key:ident, $v:expr) => {{
                let key = Key::$key;
                if self.has(key) {
                    out[used] = (key.name(), self.wire(key, &$v));
                    used += 1;
                }
            }};
        }
        emit!(Id, self.id);
        emit!(Guid, self.guid);
        emit!(UpgradeCount, self.upgrade_count);
        emit!(CustomizeCount, self.customize_count);
        emit!(Captured, self.captured);
        emit!(Uid, self.uid);
        if let Some(extra) = self.residual.as_object() {
            for k in ["upgrade", "fixedDeckOrder"] {
                if let Some(v) = extra.get(k) {
                    out[used] = (k, v.clone());
                    used += 1;
                }
            }
        }
        Cell::Object(Fields::from_entries(&mut out[..used]))
    }
    #[inline]
    pub fn id(&self) -> &str {
        self.id.as_deref().unwrap_or("")
    }
    #[inline]
    pub(crate) fn id_hash(&self) -> u64 {
        self.id_hash
    }
    #[inline]
    pub(crate) fn is_trouble(&self) -> bool {
        self.id_flags & CARD_FLAG_TRB != 0
    }
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.id_flags & CARD_FLAG_ACT != 0
    }
    #[inline]
    pub(crate) fn is_mental(&self) -> bool {
        self.id_flags & CARD_FLAG_MEN != 0
    }
    pub fn guid_cell(&self) -> Cell {
        self.wire(Key::Guid, &self.guid)
    }
    pub(crate) fn guid_or_id(&self) -> &str {
        self.guid
            .as_deref()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| self.id())
    }
    pub fn upgrade_count(&self) -> i32 {
        self.upgrade_count
    }
    pub fn customize_count(&self) -> i32 {
        self.customize_count
    }
    pub(crate) fn customize_path(&self, initial: bool) -> Option<i32> {
        (self.nonnull(Key::Path)
            && !(initial && self.exception(Key::Path).and_then(Cell::as_str) == Some("")))
        .then_some(self.path)
    }
    pub(crate) fn base_upgrade_count(&self) -> Option<i32> {
        self.nonnull(Key::BaseUp).then_some(self.base_up)
    }
    pub(crate) fn effect_levels(&self) -> i32 {
        self.effect_levels
    }
    pub(crate) fn set_base_upgrade_count(&mut self, v: i32) {
        self.mark(Key::BaseUp);
        self.base_up = v;
    }
    pub(crate) fn set_upgrade_count(&mut self, v: i32) {
        self.mark(Key::UpgradeCount);
        self.upgrade_count = v;
        self.form_master = 0;
    }
    pub(crate) fn set_customize_count(&mut self, v: i32) {
        self.mark(Key::CustomizeCount);
        self.customize_count = v;
    }
    pub(crate) fn set_effect_levels(&mut self, v: i32) {
        self.mark(Key::EffectLevels);
        self.effect_levels = v;
    }
    pub(crate) fn set_guid(&mut self, value: Cell) {
        self.guid = self.set_text_wire(Key::Guid, value);
    }

    fn set_text_wire(&mut self, key: Key, value: Cell) -> Text {
        self.mark(key);
        let (text, raw) = Text::decode(value);
        if let Some(raw) = raw {
            self.exceptional |= key.bit();
            self.residual[key.name()] = raw;
        }
        text
    }
    pub(crate) fn set_fixed_deck_order(&mut self, v: i32) {
        self.residual["fixedDeckOrder"] = crate::data!(v);
    }
    pub(crate) fn uid_val(&self) -> i32 {
        self.uid
    }
    pub(crate) fn set_hold_release(&mut self, v: bool) {
        if v {
            self.mark(Key::HoldRelease);
            self.hold_release = true;
        } else {
            self.clear_hold_release();
        }
    }
    pub(crate) fn set_dynamic_ids(&mut self, ids: Vec<Cell>) {
        if !ids.is_empty() {
            self.mark(Key::Dynamic);
            self.dynamic = Some(Arc::new(ids));
        }
    }
    #[inline(always)]
    pub(crate) fn cached_form(&self, master_id: u64) -> Option<usize> {
        if self.form_master == master_id && self.form_idx != u32::MAX {
            Some(self.form_idx as usize)
        } else {
            None
        }
    }
    #[inline]
    pub(crate) fn bind_form(&mut self, master: &crate::Master) {
        self.form_master = master.cache_id;
        self.form_idx = master
            .form_index_of(self.id(), self.upgrade_count)
            .map_or(u32::MAX, |i| i as u32);
    }
    pub(crate) fn support_normalized(&self) -> bool {
        self.exact_i64(Key::UpgradeCount, self.upgrade_count) == Some(i64::from(self.upgrade_count))
            && self.exact_i64(Key::EffectLevels, self.effect_levels) == Some(0)
            && !self.has(Key::BaseUp) && !self.has(Key::Supports)
    }
    pub(crate) fn clear_support_upgrades(&mut self, up: i32) {
        self.set_upgrade_count(up);
        self.mark(Key::EffectLevels);
        self.effect_levels = 0;
        self.forget(Key::BaseUp);
        self.base_up = 0;
        self.forget(Key::Supports);
        self.supports = None;
    }
    pub(crate) fn has_support_upgrades(&self) -> bool {
        self.supports.as_ref().is_some_and(|v| !v.is_empty())
    }
    pub(crate) fn set_support_upgrades(&mut self, ids: Vec<Cell>) {
        if ids.is_empty() {
            self.forget(Key::Supports);
            self.supports = None;
        } else {
            self.mark(Key::Supports);
            self.supports = Some(Arc::new(ids));
        }
    }
    pub(crate) fn has_uid(&self) -> bool {
        self.nonnull(Key::Uid)
    }
    pub(crate) fn set_uid(&mut self, uid: i32) {
        self.mark(Key::Uid);
        self.uid = uid;
    }
    pub(crate) fn move_effect_used_turn(&self) -> Option<i64> {
        self.exact_i64(Key::MoveTurn, self.move_turn)
    }
    pub(crate) fn set_move_effect_used_turn(&mut self, v: i32) {
        self.mark(Key::MoveTurn);
        self.move_turn = v;
    }
    pub(crate) fn has_hold_release(&self) -> bool {
        self.has(Key::HoldRelease)
    }
    pub(crate) fn clear_hold_release(&mut self) {
        self.forget(Key::HoldRelease);
        self.hold_release = false;
    }
    pub(crate) fn encore_registered(&self) -> bool {
        self.encore
    }
    pub(crate) fn set_encore_registered(&mut self, v: bool) {
        self.mark(Key::Encore);
        self.encore = v;
    }
    pub fn added_grows(&self) -> &[Cell] {
        self.added.as_deref().map_or(&[], Vec::as_slice)
    }
    pub fn visible_grow_ids(&self) -> impl Iterator<Item = &str> {
        let granted = self.granted.as_deref();
        let effective = if granted.is_none() { self.added_grows() } else { &[] };
        self.dynamic_ids().iter().chain(granted.into_iter().flatten()).filter_map(Cell::as_str)
            .chain(
                effective
                    .iter()
                    .filter(|m| !crate::b(&m["_fromDynamic"]))
                    .filter_map(|m| m["growEffectId"].as_str())
                    .filter(|id| !id.is_empty()),
            )
    }
    pub(crate) fn record_grow_grant(&mut self, id: &Cell) {
        if self.granted.is_none() && !self.added_grows().is_empty() {
            let prior = self.added_grows().iter()
                .filter(|m| !crate::b(&m["_fromDynamic"]))
                .map(|m| &m["growEffectId"])
                .filter(|id| id.as_str().is_some_and(|s| !s.is_empty())).cloned().collect();
            self.granted = Some(Arc::new(prior));
        }
        push_list(&mut self.granted, id.clone());
    }
    pub(crate) fn captured_ids(&self) -> Option<&[Cell]> {
        self.captured.as_deref().map(Vec::as_slice)
    }
    pub fn dynamic_ids(&self) -> &[Cell] {
        self.dynamic.as_deref().map_or(&[], Vec::as_slice)
    }
    pub(crate) fn entry_ids(&self) -> &[Cell] {
        self.entry.as_deref().map_or(&[], Vec::as_slice)
    }
    pub(crate) fn push_added_grow(&mut self, m: Cell) {
        self.mark(Key::Added);
        push_list(&mut self.added, m);
    }
    pub(crate) fn mark_entry(&mut self, id: &str) {
        if !self.entry_ids().iter().any(|v| crate::s(v) == id) {
            self.mark(Key::Entry);
            push_list(&mut self.entry, Cell::from(id));
        }
    }
    pub(crate) fn expected_growth_key(&self) -> i32 {
        (self.upgrade_count() << 8) | self.captured_ids().map_or(0x7f, |a| a.len() as i32)
    }
    pub(crate) fn growth_key(&self) -> Option<i64> {
        self.exact_i64(Key::GrowthKey, self.growth_key)
    }
    pub(crate) fn set_growth_key(&mut self, v: i32) {
        self.mark(Key::GrowthKey);
        self.growth_key = v;
    }
    pub(crate) fn growth_enchant(&self) -> &str {
        self.growth_enchant.as_deref().unwrap_or("")
    }
    pub(crate) fn set_growth_enchant(&mut self, id: Arc<str>) {
        self.mark(Key::GrowthEnchant);
        self.growth_enchant = Some(id);
    }
    pub(crate) fn custom_lesson_key(&self) -> Option<&str> {
        self.custom_key.as_deref()
    }
    pub(crate) fn custom_lesson_amounts(&self) -> (i32, i32) {
        (self.custom_value, self.custom_hits)
    }
    pub(crate) fn set_custom_lesson(&mut self, key: Arc<str>, value: i32, hits: i32) {
        self.add_lesson_value(value - self.custom_value);
        self.add_lesson_hits(hits - self.custom_hits);
        self.mark(Key::CustomValue);
        self.custom_value = value;
        self.mark(Key::CustomHits);
        self.custom_hits = hits;
        self.mark(Key::CustomKey);
        self.custom_key = Some(key);
    }
    pub(crate) fn lesson_value_add(&self) -> i32 {
        self.lesson_value
    }
    pub(crate) fn lesson_hit_add(&self) -> i32 {
        self.lesson_hits
    }
    pub(crate) fn has_lesson_value_add(&self) -> bool {
        self.nonnull(Key::LessonValue)
    }
    pub(crate) fn has_lesson_hit_add(&self) -> bool {
        self.nonnull(Key::LessonHits)
    }
    pub(crate) fn add_lesson_value(&mut self, n: i32) {
        self.mark(Key::LessonValue);
        self.lesson_value += n;
    }
    pub(crate) fn add_lesson_hits(&mut self, n: i32) {
        self.mark(Key::LessonHits);
        self.lesson_hits += n;
    }
    pub(crate) fn fresh(id: Arc<str>, up: i32) -> Self {
        let (id_hash, id_flags) = compute_id_meta(&id);
        Self {
            object: true,
            id: Some(id),
            upgrade_count: up,
            fresh: true,
            id_hash,
            id_flags,
            present: Key::Id.bit()
                | Key::UpgradeCount.bit()
                | Key::Fresh.bit()
                | Key::CustomizeCount.bit(),
            ..Self::default()
        }
    }

    pub(crate) fn created(id: Arc<str>, up: i32, row: &Cell) -> Self {
        let (id_hash, id_flags) = compute_id_meta(&id);
        let name = match &row["name"] {
            Cell::String(n) if !n.is_empty() => Arc::clone(n),
            _ => Arc::clone(&id),
        };
        Self {
            object: true,
            id: Some(id), name: Some(name), custom: true,
            upgrade_count: up, stamina: row_stamina(row), id_hash, id_flags,
            present: Key::Id.bit() | Key::Name.bit() | Key::Custom.bit()
                | Key::UpgradeCount.bit() | Key::Stamina.bit(),
            ..Self::default()
        }
    }

    pub(crate) fn fill_copy_defaults(&mut self, row: &Cell) {
        if !self.exception(Key::Name).map_or_else(
            || self.name.as_deref().is_some_and(|name| !name.is_empty()), b,
        ) {
            let name = if b(&row["name"]) {
                row["name"].clone()
            } else {
                self.wire(Key::Id, &self.id)
            };
            self.name = self.set_text_wire(Key::Name, name);
        }
        if !self.nonnull(Key::Stamina) {
            self.mark(Key::Stamina);
            self.stamina = row_stamina(row);
        }
    }

    pub(crate) fn duplicate(&self) -> Self {
        let mut copy = self.clone();
        for key in [Key::Uid, Key::MoveTurn, Key::HoldRelease, Key::Guid] {
            copy.forget(key);
        }
        copy.uid = 0;
        copy.move_turn = 0;
        copy.hold_release = false;
        copy.guid = None;
        copy.set_upgrade_count(self.upgrade_count);
        copy
    }
}
fn push_list(list: &mut List, value: Cell) {
    Arc::make_mut(list.get_or_insert_with(|| Arc::new(Vec::new()))).push(value);
}

fn row_stamina(row: &Cell) -> i32 {
    let value = n(&row["stamina"]);
    if value == 0 { n(&row["forceStamina"]) } else { value }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;
    #[test]
    fn roundtrip_preserves_wire_types_and_missing_keys() {
        let raw = data!({"id":"a", "guid":false, "upgrade":"+", "upgradeCount":"02", "fixedDeckOrder":null,
            "customizeGrowEffectIds":null, "growIds":["original"], "customizePath":"", "addedGrows":false, "extra":{"nested":9}});
        let mut card = Card::from_cell(raw.clone());
        assert_eq!(card.to_cell(), raw);
        assert_eq!(card.upgrade_count(), 2);
        assert_eq!(card.customize_path(true), None);
        assert_eq!(card.customize_path(false), Some(0));
        assert_eq!(
            card.audit_cell(),
            data!({"id":"a", "guid":false,"upgrade":"+","upgradeCount":"02","fixedDeckOrder":null,"customizeGrowEffectIds":null})
        );
        card.push_added_grow(data!({"value":2}));
        card.set_upgrade_count(2);
        let mut expected = raw;
        expected["addedGrows"] = data!([{"value":2}]);
        expected["upgradeCount"] = 2.into();
        assert_eq!(card.to_cell(), expected);
        assert_eq!(Card::default().to_cell(), Cell::Null);
    }
    #[test]
    #[should_panic(expected = "cannot access key \"_uid\" in JSON string")]
    fn a_scalar_card_is_not_silently_replaced_on_write() {
        Card::from_cell(Cell::from("not a card")).set_uid(1);
    }
    #[test]
    fn growing_or_copying_a_fork_leaves_its_parent_intact() {
        let raw = data!({"id":"a","guid":"g","_uid":3,"_moveEffectUsedTurn":1,"_holdReleaseOnRecycle":true,
            "upgradeCount":1,"baseUpgradeCount":0,"addedGrows":[{"value":2}],"supportUpgradeIds":["s"],"meta":[1,2]});
        let original = Arc::new(Card::from_cell(raw.clone()));
        let mut fork = original.clone();
        let card = Arc::make_mut(&mut fork);
        assert!(Arc::ptr_eq(
            card.added.as_ref().unwrap(),
            original.added.as_ref().unwrap()
        ));
        card.push_added_grow(data!({"value":4}));
        card.clear_support_upgrades(0);
        let copy = card.duplicate();
        assert_eq!(copy.added_grows().len(), 2);
        assert!(!copy.has_uid());
        assert!(copy.to_cell().get("guid").is_none());
        assert_eq!(card.guid_cell(), data!("g"));
        assert_eq!(original.to_cell(), raw);
    }
}
