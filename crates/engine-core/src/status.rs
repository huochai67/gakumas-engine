use crate::{b, n, Cell, Fields};
use std::{
    ops::{Deref, DerefMut},
    slice,
    sync::{Arc, OnceLock},
};

// Known names are stored as a byte on the live board. Unknown names remain
// distinct and lossless, including the empty string versus a missing kind.
macro_rules! status_kinds {
    ($($name:ident),+ $(,)?) => {
        #[allow(non_camel_case_types)]
        #[repr(u8)]
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub(crate) enum Kind { $($name,)+ End }
        impl Kind {
            #[inline]
            pub(crate) fn parse(name: &str) -> Option<Self> {
                match name { $(stringify!($name) => Some(Self::$name),)+ _ => None }
            }
            #[inline]
            pub(crate) fn name(self) -> &'static str {
                match self { $(Self::$name => stringify!($name),)+ Self::End => unreachable!() }
            }
            #[inline]
            pub(crate) fn from_u8(v: u8) -> Option<Self> {
                if v < Self::End as u8 {
                    // SAFETY: `Kind` is `#[repr(u8)]` contiguous 0..End.
                    Some(unsafe { std::mem::transmute::<u8, Self>(v) })
                } else {
                    None
                }
            }
            #[inline(always)]
            pub(crate) const fn bit(self) -> u64 {
                1u64 << (self as u8)
            }
            #[inline]
            pub(crate) const fn is_debuff(self) -> bool {
                matches!(
                    self,
                    Self::staminaConsumptionAdd
                        | Self::staminaConsumptionAddFix
                        | Self::blockRestriction
                        | Self::blockAddDown
                        | Self::blockAddDownFix
                        | Self::staminaRecoverRestriction
                        | Self::lessonDebuff
                        | Self::parameterDebuff
                        | Self::slump
                        | Self::lessonMultipleDown
                        | Self::stanceLock
                        | Self::cardPlayLimit
                        | Self::drawDown
                        | Self::buffConsumptionAdd
                        | Self::stanceLockConcentration
                        | Self::stanceLockFullPower
                        | Self::stanceLockPreservation
                )
            }
        }
    }
}
status_kinds!(
    aggressiveAddFix,
    aggressiveAddMultiple,
    antiDebuff,
    blockAddDown,
    blockAddDownFix,
    blockAddDownRestriction,
    blockRestriction,
    buffConsumptionAdd,
    buffConsumptionDown,
    cardCostFix,
    cardPlayLimit,
    concentration,
    concentrationLessonAdditive,
    drawDown,
    effectPlayCountBuff,
    enthusiastic,
    enthusiasticAddFix,
    enthusiasticMultiple,
    fullPower,
    fullPowerLessonAdditive,
    fullPowerPointAddFix,
    fullPowerPointAdditive,
    itemFireLimitAdd,
    lessonBuffAddFix,
    lessonBuffAdditive,
    lessonBuffMultiple,
    lessonDebuff,
    lessonMultipleDown,
    lessonParameterMultiple,
    metamorphoseAfter,
    metamorphoseBefore,
    parameterBuff,
    parameterBuffAddFix,
    parameterBuffAdditive,
    parameterBuffPerTurn,
    parameterDebuff,
    playableValueAdd,
    preservation,
    pride,
    review,
    reviewAddFix,
    reviewAdditive,
    reviewCountAdd,
    reviewMultiple,
    slump,
    staminaConsumptionAdd,
    staminaConsumptionAddDown,
    staminaConsumptionAddFix,
    staminaConsumptionDown,
    staminaConsumptionDownAdd,
    staminaConsumptionDownFix,
    staminaRecoverRestriction,
    staminaReduceChange,
    stanceLock,
    stanceLockConcentration,
    stanceLockFullPower,
    stanceLockPreservation,
    uplifting,
    zeal,
);

#[derive(Clone, Default)]
enum Name {
    #[default]
    Absent,
    Known(Kind),
    Other(Arc<str>),
}

impl Name {
    fn new(s: &str) -> Self {
        Kind::parse(s).map_or_else(|| Self::Other(Arc::from(s)), Self::Known)
    }
    fn read(cell: &Cell) -> Self {
        match cell {
            Cell::String(s) => Kind::parse(s).map_or_else(|| Self::Other(s.clone()), Self::Known),
            _ => Self::Absent,
        }
    }
    fn text(&self) -> Option<&str> {
        match self {
            Self::Absent => None,
            Self::Known(k) => Some(k.name()),
            Self::Other(s) => Some(s),
        }
    }
    fn cell(&self) -> Cell {
        match self {
            Self::Known(k) => {
                static WIRE_NAMES: [OnceLock<Arc<str>>; Kind::End as usize] =
                    [const { OnceLock::new() }; Kind::End as usize];
                Cell::String(
                    WIRE_NAMES[*k as usize]
                        .get_or_init(|| Arc::from(k.name()))
                        .clone(),
                )
            }
            Self::Other(s) => Cell::String(s.clone()),
            Self::Absent => Cell::Null,
        }
    }
}

// Presence is independent of the native projection: e.g. a null turns field
// counts as present to growth expiry, but not to reduce_status_turns. Only a
// noncanonical input representation or unrecognized field needs wire storage.
macro_rules! status_fields {
    ($($slot:ident => $key:literal),+) => {
        #[derive(Copy, Clone)]
        enum Slot { $($slot),+ }
        impl Slot {
            const ALL: &'static [Self] = &[$(Self::$slot),+];
            fn parse(k: &str) -> Option<Self> {
                match k { $($key => Some(Self::$slot),)+ _ => None }
            }
            fn key(self) -> &'static str { match self { $(Self::$slot => $key),+ } }
            const fn bit(self) -> u16 { 1 << self as u8 }
        }
    };
}
status_fields!(Id => "id", Kind => "kind", Value => "value", Turns => "turns",
    Uses => "uses", Used => "used", GrantedTurn => "grantedTurn", SearchId => "searchId",
    ItemGrant => "itemGrant", TurnStartGrant => "turnStartGrant", TickOnGrant => "tickOnGrant",
    Snapshot => "snapshot");

#[derive(Clone)]
enum Extra {
    Attrs(Fields),
    NonObject(Arc<Cell>),
}

#[derive(Clone, Default)]
enum SearchId {
    #[default]
    Null,
    Text(Arc<str>),
    // A nonstring selector still compares by its exact wire value when grants merge.
    Other(Cell),
}

#[derive(Clone, Default)]
pub struct Status {
    id: Name,
    kind: Name,
    search_id: SearchId,
    extra: Option<Extra>,
    granted_turn: i64,
    uses: i64,
    value: i32,
    turns: i32,
    used: i32,
    present: u16,
    irregular: u16,
    truth: u16,
    turns_non_null: bool,
}

impl Status {
    const BASE: u16 = Slot::Id.bit() | Slot::Kind.bit() | Slot::Value.bit() | Slot::Turns.bit();

    #[inline]
    pub(crate) fn new_k(kind: Kind, value: i32, turns: i32, granted_turn: Option<i64>) -> Self {
        let mut present = Self::BASE;
        if granted_turn.is_some() {
            present |= Slot::GrantedTurn.bit()
        }
        Self {
            id: Name::Known(kind),
            kind: Name::Known(kind),
            value,
            turns,
            granted_turn: granted_turn.unwrap_or(0),
            present,
            turns_non_null: true,
            ..Self::default()
        }
    }
    #[inline(always)]
    pub(crate) fn is_k(&self, k: Kind) -> bool {
        matches!(self.kind, Name::Known(x) if x == k)
    }
    #[inline]
    pub(crate) fn mark_item_grant(&mut self) {
        self.canonical(Slot::ItemGrant);
        self.set_flag(Slot::ItemGrant, true);
    }
    pub fn new(id: &str, kind: &str, value: i32, turns: i32, granted_turn: Option<i64>) -> Self {
        let kind_name = Name::new(kind);
        let id = if id == kind {
            kind_name.clone()
        } else {
            Name::new(id)
        };
        let mut present = Self::BASE;
        if granted_turn.is_some() {
            present |= Slot::GrantedTurn.bit()
        }
        Self {
            id,
            kind: kind_name,
            value,
            turns,
            granted_turn: granted_turn.unwrap_or(0),
            present,
            turns_non_null: true,
            ..Self::default()
        }
    }
    pub fn from_cell(c: &Cell) -> Self {
        let mut status = Self::default();
        if c.is_object() {
            status.overlay(c);
        } else {
            status.extra = Some(Extra::NonObject(Arc::new(c.clone())));
        }
        status
    }
    fn attrs_mut(&mut self) -> &mut Fields {
        if let Some(Extra::NonObject(v)) = &self.extra {
            assert!(v.is_null(), "cannot assign a status field to a non-object");
            self.extra = None;
        }
        let Extra::Attrs(fields) = self
            .extra
            .get_or_insert_with(|| Extra::Attrs(Fields::new()))
        else {
            unreachable!()
        };
        fields
    }
    fn canonical(&mut self, slot: Slot) {
        let bit = slot.bit();
        if self.irregular & bit != 0 {
            let fields = self.attrs_mut();
            fields.remove(slot.key());
            if fields.is_empty() {
                self.extra = None
            }
            self.irregular &= !bit;
        } else if self.present == 0 {
            // As with indexing a wire input, null may become an object; other
            // scalar/array rows cannot acquire object fields implicitly.
            if let Some(Extra::NonObject(v)) = &self.extra {
                assert!(v.is_null(), "cannot assign a status field to a non-object");
                self.extra = None;
            }
        }
        self.present |= bit;
    }
    fn set_flag(&mut self, slot: Slot, v: bool) {
        if v {
            self.truth |= slot.bit()
        } else {
            self.truth &= !slot.bit()
        }
    }
    pub(crate) fn overlay(&mut self, c: &Cell) {
        let Some(fields) = c.as_object() else { return };
        for (key, v) in fields.iter() {
            let Some(slot) = Slot::parse(key) else {
                *self.attrs_mut().entry(key) = v.clone();
                continue;
            };
            let exact = match slot {
                Slot::Id | Slot::Kind => {
                    let name = Name::read(v);
                    let exact = !matches!(name, Name::Absent);
                    if matches!(slot, Slot::Kind) {
                        self.kind = name
                    } else {
                        self.id = name
                    }
                    exact
                }
                Slot::Value | Slot::Turns | Slot::Used => {
                    let i = n(v);
                    match slot {
                        Slot::Value => self.value = i,
                        Slot::Turns => {
                            self.turns = i;
                            self.turns_non_null = !v.is_null();
                        }
                        _ => self.used = i,
                    }
                    v.as_i64() == Some(i64::from(i))
                }
                Slot::Uses | Slot::GrantedTurn => {
                    let wide = v.as_i64();
                    let i = wide.unwrap_or_else(|| i64::from(n(v)));
                    if matches!(slot, Slot::Uses) {
                        self.uses = i;
                        self.set_flag(slot, b(v));
                    } else {
                        self.granted_turn = i
                    }
                    wide.is_some()
                }
                Slot::SearchId => {
                    self.search_id = match v {
                        Cell::Null => SearchId::Null,
                        Cell::String(s) => SearchId::Text(s.clone()),
                        other => SearchId::Other(other.clone()),
                    };
                    true
                }
                Slot::ItemGrant | Slot::TurnStartGrant | Slot::TickOnGrant | Slot::Snapshot => {
                    self.set_flag(slot, b(v));
                    v.as_bool().is_some()
                }
            };
            if exact {
                self.canonical(slot);
            } else {
                *self.attrs_mut().entry(key) = v.clone();
                self.present |= slot.bit();
                self.irregular |= slot.bit();
            }
        }
    }
    pub fn to_cell(&self) -> Cell {
        if self.extra.is_none() {
            if self.present == Self::BASE {
                return crate::data!({"id":self.id.cell(),"kind":self.kind.cell(),
                    "value":self.value,"turns":self.turns});
            }
            if self.present == Self::BASE | Slot::GrantedTurn.bit() {
                return crate::data!({"id":self.id.cell(),"kind":self.kind.cell(),
                    "value":self.value,"turns":self.turns,"grantedTurn":self.granted_turn});
            }
        }
        let extras = match &self.extra {
            Some(Extra::NonObject(c)) => return (**c).clone(),
            Some(Extra::Attrs(fields)) => Some(fields),
            None => None,
        };
        let mut pairs = [const { ("", Cell::Null) }; Slot::ALL.len()];
        let mut len = 0;
        let native = self.present & !self.irregular;
        for &slot in Slot::ALL {
            if native & slot.bit() == 0 {
                continue;
            }
            let v = match slot {
                Slot::Id => self.id.cell(),
                Slot::Kind => self.kind.cell(),
                Slot::Value => self.value.into(),
                Slot::Turns => self.turns.into(),
                Slot::Used => self.used.into(),
                Slot::Uses => self.uses.into(),
                Slot::GrantedTurn => self.granted_turn.into(),
                Slot::SearchId => match &self.search_id {
                    SearchId::Null => Cell::Null,
                    SearchId::Text(s) => Cell::String(s.clone()),
                    SearchId::Other(v) => v.clone(),
                },
                _ => Cell::Bool(self.truth & slot.bit() != 0),
            };
            pairs[len] = (slot.key(), v);
            len += 1;
        }
        if let Some(extras) = extras {
            if len == 0 {
                return Cell::Object(extras.clone());
            }
            let mut all = Vec::with_capacity(len + extras.len());
            all.extend(pairs.into_iter().take(len));
            all.extend(extras.iter().map(|(key, v)| (key, v.clone())));
            Cell::Object(Fields::from_entries(&mut all))
        } else {
            Cell::Object(Fields::from_entries(&mut pairs[..len]))
        }
    }
    pub fn kind(&self) -> &str {
        self.kind.text().unwrap_or("")
    }
    pub fn is_kind(&self, k: &str) -> bool {
        self.kind.text() == Some(k)
    }
    pub fn value(&self) -> i32 {
        self.value
    }
    pub fn turns(&self) -> i32 {
        self.turns
    }
    pub fn has_turns(&self) -> bool {
        self.present & Slot::Turns.bit() != 0
    }
    pub fn granted_turn(&self) -> i32 {
        self.granted_turn as i32
    }
    pub fn used(&self) -> i32 {
        self.used
    }
    pub fn uses(&self) -> i32 {
        self.uses as i32
    }
    pub fn uses_truthy(&self) -> bool {
        self.truth & Slot::Uses.bit() != 0
    }
    pub fn search_id(&self) -> &str {
        if let SearchId::Text(s) = &self.search_id {
            s
        } else {
            ""
        }
    }
    pub(crate) fn matches_search_id(&self, v: &Cell) -> bool {
        match &self.search_id {
            SearchId::Null => v.is_null(),
            SearchId::Text(s) => Some(s.as_ref()) == v.as_str(),
            SearchId::Other(raw) => raw == v,
        }
    }
    pub(crate) fn turns_non_null(&self) -> bool {
        self.turns_non_null
    }
    pub(crate) fn granted_turn_i64(&self) -> Option<i64> {
        ((self.present & !self.irregular) & Slot::GrantedTurn.bit() != 0)
            .then_some(self.granted_turn)
    }
    pub(crate) fn uses_i64(&self) -> Option<i64> {
        ((self.present & !self.irregular) & Slot::Uses.bit() != 0).then_some(self.uses)
    }
    /// Unlike repeat/cost modifiers, immunity decrements `uses` itself. A
    /// native immunity row with no explicit count blocks exactly once.
    pub fn debuff_blocks(&self) -> i64 {
        if self.is_k(Kind::antiDebuff) { self.uses_i64().unwrap_or(1) } else { 0 }
    }
    pub(crate) fn ticks_on_grant(&self) -> bool {
        self.truth & (Slot::TurnStartGrant.bit() | Slot::ItemGrant.bit()) != 0
    }
    /// Native grant date and whether the first end-of-turn *does* decrement
    /// duration. Public countdowns need both; a missing date is not turn zero.
    pub fn grant_clock(&self) -> Option<(i32, bool)> {
        Some((self.granted_turn_i64()?.try_into().ok()?, self.ticks_on_grant()))
    }
    pub fn set_value(&mut self, v: i32) {
        self.canonical(Slot::Value);
        self.value = v
    }
    pub(crate) fn set_turns(&mut self, v: i32) {
        self.canonical(Slot::Turns);
        self.turns = v;
        self.turns_non_null = true;
    }
    pub fn set_uses(&mut self, v: i64) {
        self.canonical(Slot::Uses);
        self.uses = v;
        self.set_flag(Slot::Uses, v != 0);
    }
    pub fn add_used(&mut self, v: i32) {
        self.canonical(Slot::Used);
        self.used += v
    }
    pub(crate) fn mark_turn_start(&mut self) {
        self.canonical(Slot::TurnStartGrant);
        self.set_flag(Slot::TurnStartGrant, true);
    }
    pub(crate) fn set_used(&mut self, v: i32) {
        self.canonical(Slot::Used);
        self.used = v;
    }
    pub(crate) fn set_granted_turn_i64(&mut self, v: i64) {
        self.canonical(Slot::GrantedTurn);
        self.granted_turn = v;
    }
    pub(crate) fn from_fast_layer(
        kind: Kind,
        value: i32,
        turns: i32,
        grant_turn: i32,
        tick_on_grant: bool,
        uses: i32,
        used: i32,
        uses_truthy: bool,
        search_id: Option<Arc<str>>,
    ) -> Self {
        let mut s = Self::new_k(
            kind,
            value,
            turns,
            (grant_turn > 0).then_some(i64::from(grant_turn)),
        );
        if tick_on_grant {
            s.mark_turn_start();
        }
        if uses != 0 || uses_truthy {
            s.set_uses(i64::from(uses));
        }
        if used != 0 {
            s.set_used(used);
        }
        if let Some(sid) = search_id {
            s.canonical(Slot::SearchId);
            s.search_id = SearchId::Text(sid);
        }
        s
    }
    /// Public reconstruction only: an individually witnessed direct grant does
    /// not spend a turn immediately. Never change its amount, duration, or uses.
    pub fn mark_observed_midturn(&mut self, turn: i32) -> bool {
        if self.truth & Slot::ItemGrant.bit() != 0
            || (self.granted_turn == i64::from(turn) && !self.ticks_on_grant()) { return false; }
        self.canonical(Slot::GrantedTurn);
        self.granted_turn = i64::from(turn);
        self.canonical(Slot::TurnStartGrant);
        self.set_flag(Slot::TurnStartGrant, false);
        true
    }
    pub(crate) fn metamorphose(&mut self) {
        self.canonical(Slot::Kind);
        self.kind = Name::Known(Kind::metamorphoseAfter);
        self.set_turns(999);
    }
}

#[derive(Clone, Copy)]
struct Totals {
    value: i32,
    turns: i32,
    multiple: f32,
    live_multiple: f32,
    count: u16,
    value_overflow: bool,
    turns_overflow: bool,
}
const EMPTY: Totals = Totals {
    value: 0,
    turns: 0,
    multiple: 1.0,
    live_multiple: 1.0,
    count: 0,
    value_overflow: false,
    turns_overflow: false,
};
type Index = [Totals; Kind::End as usize];
const MASK_VALID: u64 = 1u64 << 63;

// An untouched fork shares both the rows and their lazily built totals. A
// writer copies only the rows, never the old index or any sparse field payloads.
struct StatusStore {
    rows: Vec<Status>,
    present_mask: u64,
    index: OnceLock<Index>,
}
impl Default for StatusStore {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            present_mask: MASK_VALID,
            index: OnceLock::new(),
        }
    }
}
impl Clone for StatusStore {
    fn clone(&self) -> Self {
        Self {
            rows: self.rows.clone(),
            present_mask: self.present_mask,
            index: self
                .index
                .get()
                .copied()
                .map(OnceLock::from)
                .unwrap_or_default(),
        }
    }
}

#[derive(Clone, Default)]
pub struct StatusList(Arc<StatusStore>);

impl StatusList {
    #[inline]
    fn recompute_kind_mask(rows: &[Status], kind: Kind) -> Totals {
        let mut t = EMPTY;
        for row in rows {
            if let Name::Known(k) = row.kind {
                if k == kind {
                    let value = row.value;
                    let turns = row.turns;
                    t.count = t.count.saturating_add(1);
                    let (v, vo) = t.value.overflowing_add(value);
                    let (d, dt) = t.turns.overflowing_add(turns);
                    t.value = v;
                    t.turns = d;
                    t.value_overflow |= vo;
                    t.turns_overflow |= dt;
                    let p = value as f32 / 1000.0;
                    t.multiple += p;
                    if turns > 0 {
                        t.live_multiple += p;
                    }
                }
            }
        }
        t
    }
    #[inline]
    fn sync_kind_in_store(store: &mut StatusStore, kind: Kind) {
        if let Some(index) = store.index.get_mut() {
            let t = Self::recompute_kind_mask(&store.rows, kind);
            let present = t.count != 0;
            index[kind as usize] = t;
            if store.present_mask & MASK_VALID != 0 {
                if present {
                    store.present_mask |= kind.bit();
                } else {
                    store.present_mask &= !kind.bit();
                }
            }
        } else if store.present_mask & MASK_VALID != 0 {
            let present = store.rows.iter().any(|r| r.is_k(kind));
            if present {
                store.present_mask |= kind.bit();
            } else {
                store.present_mask &= !kind.bit();
            }
        }
    }
    #[inline]
    pub(crate) fn update_k<R>(&mut self, kind: Kind, f: impl FnOnce(&mut Vec<Status>) -> R) -> R {
        let store = Arc::make_mut(&mut self.0);
        let out = f(&mut store.rows);
        Self::sync_kind_in_store(store, kind);
        out
    }
    pub(crate) fn update_kind<R>(&mut self, key: &str, f: impl FnOnce(&mut Vec<Status>) -> R) -> R {
        if let Some(kind) = Kind::parse(key) {
            self.update_k(kind, f)
        } else {
            f(self.deref_mut())
        }
    }
    #[inline]
    pub(crate) fn update_first_k(
        &mut self,
        kind: Kind,
        pred: impl FnMut(&Status) -> bool,
        edit: impl FnOnce(&mut Status),
    ) -> bool {
        if !self.has_k(kind) {
            return false;
        }
        let Some(i) = self.0.rows.iter().position(pred) else {
            return false;
        };
        self.update_k(kind, |rows| edit(&mut rows[i]));
        true
    }
    #[inline]
    pub(crate) fn update_last_k(
        &mut self,
        kind: Kind,
        pred: impl FnMut(&Status) -> bool,
        edit: impl FnOnce(&mut Status),
    ) -> bool {
        if !self.has_k(kind) {
            return false;
        }
        let Some(i) = self.0.rows.iter().rposition(pred) else {
            return false;
        };
        self.update_k(kind, |rows| edit(&mut rows[i]));
        true
    }
    pub(crate) fn update_first_of_kind(
        &mut self,
        key: &str,
        pred: impl FnMut(&Status) -> bool,
        edit: impl FnOnce(&mut Status),
    ) -> bool {
        let Some(i) = self.0.rows.iter().position(pred) else {
            return false;
        };
        self.update_kind(key, |rows| edit(&mut rows[i]));
        true
    }
    pub(crate) fn update_last_of_kind(
        &mut self,
        key: &str,
        pred: impl FnMut(&Status) -> bool,
        edit: impl FnOnce(&mut Status),
    ) -> bool {
        let Some(i) = self.0.rows.iter().rposition(pred) else {
            return false;
        };
        self.update_kind(key, |rows| edit(&mut rows[i]));
        true
    }
    pub(crate) fn retain_kind(&mut self, key: &str, mut keep: impl FnMut(&Status) -> bool) {
        let Some(first) = self.0.rows.iter().position(|s| !keep(s)) else {
            return;
        };
        let mut i = 0;
        self.update_kind(key, |rows| {
            rows.retain(|s| {
                let retain = i < first || (i > first && keep(s));
                i += 1;
                retain
            });
        });
    }
    pub(crate) fn tick_and_retain(&mut self, turn: i32) {
        let ticks = |x: &Status| x.ticks_on_grant() || x.granted_turn() != turn;
        let morphs = |x: &Status| x.is_k(Kind::metamorphoseBefore) && x.turns() <= 0;
        let any_change = self.0.rows.iter().any(|x| ticks(x) || morphs(x) || x.turns() <= 0);
        if !any_change {
            return;
        }
        let store = Arc::make_mut(&mut self.0);
        for x in &mut store.rows {
            if ticks(x) {
                x.set_turns(x.turns() - 1);
            }
            if morphs(x) {
                x.metamorphose();
            }
        }
        store.rows.retain(|x| x.turns() > 0);
        let mut mask = MASK_VALID;
        for row in &store.rows {
            if let Name::Known(k) = row.kind {
                mask |= k.bit();
            }
        }
        store.present_mask = mask;
        store.index.take();
    }
    pub(crate) fn reset_from(&mut self, src: &Self) {
        if Arc::ptr_eq(&self.0, &src.0) {
            return;
        }
        if let Some(store) = Arc::get_mut(&mut self.0) {
            store.rows.clone_from(&src.0.rows);
            store.present_mask = src.0.present_mask;
            match (store.index.get_mut(), src.0.index.get()) {
                (Some(dst), Some(s)) => *dst = *s,
                (None, Some(s)) => {
                    let _ = store.index.set(*s);
                }
                (Some(_), None) => {
                    store.index.take();
                }
                (None, None) => {}
            }
        } else {
            self.0 = Arc::clone(&src.0);
        }
    }
    pub(crate) fn detach_for_thread(&self) -> Self {
        Self(Arc::new((*self.0).clone()))
    }
    pub fn push(&mut self, row: Status) {
        let store = Arc::make_mut(&mut self.0);
        if let Name::Known(kind) = row.kind {
            if store.present_mask & MASK_VALID != 0 {
                store.present_mask |= kind.bit();
            }
            if let Some(index) = store.index.get_mut() {
                let t = &mut index[kind as usize];
                let value = row.value;
                let turns = row.turns;
                t.count = t.count.saturating_add(1);
                let (v, vo) = t.value.overflowing_add(value);
                let (d, dt) = t.turns.overflowing_add(turns);
                t.value = v;
                t.turns = d;
                t.value_overflow |= vo;
                t.turns_overflow |= dt;
                let p = value as f32 / 1000.0;
                t.multiple += p;
                if turns > 0 {
                    t.live_multiple += p;
                }
            }
        }
        store.rows.push(row);
    }
    pub fn to_cell(&self) -> Cell {
        Cell::array(self.iter().map(Status::to_cell).collect())
    }
    /// Sound 128-bit fingerprint of the status list: order-preserving WITHIN each `Kind`
    /// (preserving `f32` multiple summation & finite charge consumption order) and order-independent
    /// ACROSS distinct `Kind`s so commuting plays/drinks that add different buff types merge cleanly.
    #[allow(dead_code)]
    pub(crate) fn exact_hash(&self) -> Option<(u64, u64)> {
        #[inline(always)]
        fn mix1(h: u64, v: u64) -> u64 {
            (h ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15)).rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb)
        }
        #[inline(always)]
        fn mix2(h: u64, v: u64) -> u64 {
            (h ^ v.wrapping_add(0x517c_c1b7_2722_0a95)).rotate_left(31).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        }
        let mut per_kind = [(0u64, 0u64); Kind::End as usize];
        let mut active_mask = 0u64;
        let mut other_h1 = 0x243f_6a88_85a3_08d3u64;
        let mut other_h2 = 0x1319_8a2e_0370_7344u64;
        let mut other_n = 0u64;

        for row in self.iter() {
            if row.extra.is_some() || row.irregular != 0 {
                return None;
            }
            let sid_h = match &row.search_id {
                SearchId::Null => 0u64,
                SearchId::Text(s) => {
                    let mut sh = 0xcbf29ce484222325u64;
                    for &b in s.as_bytes() { sh = (sh ^ b as u64).wrapping_mul(0x100000001b3); }
                    sh
                }
                SearchId::Other(_) => return None,
            };
            let name_h = |nm: &Name| -> u64 {
                match nm {
                    Name::Absent => 0,
                    Name::Known(k) => (*k as u64) + 1,
                    Name::Other(s) => {
                        let mut sh = 0x8422_2325_cbf2_9ce4u64;
                        for &b in s.as_bytes() { sh = (sh ^ b as u64).wrapping_mul(0x100000001b3); }
                        sh | (1u64 << 63)
                    }
                }
            };
            let a = name_h(&row.id);
            let b = name_h(&row.kind);
            let c = ((row.value as u32 as u64) << 32) | (row.turns as u32 as u64);
            let d = ((row.used as u32 as u64) << 32)
                | ((row.present as u64) << 16)
                | (row.truth as u64)
                | ((row.turns_non_null as u64) << 63);

            let (slot1, slot2) = match row.kind {
                Name::Known(k) => {
                    let ki = k as usize;
                    if active_mask & (1u64 << ki) == 0 {
                        active_mask |= 1u64 << ki;
                        per_kind[ki] = (0x9e37_79b9_7f4a_7c15u64 ^ (ki as u64), 0x517c_c1b7_2722_0a95u64 ^ (ki as u64));
                    }
                    let s = &mut per_kind[ki];
                    (&mut s.0, &mut s.1)
                }
                _ => {
                    other_n += 1;
                    (&mut other_h1, &mut other_h2)
                }
            };
            for v in [a, b, c, d, row.uses as u64, row.granted_turn as u64, sid_h] {
                *slot1 = mix1(*slot1, v);
                *slot2 = mix2(*slot2, v);
            }
        }
        let mut h1 = mix1(0x243f_6a88_85a3_08d3u64, active_mask);
        let mut h2 = mix2(0x1319_8a2e_0370_7344u64, active_mask);
        let mut m = active_mask;
        while m != 0 {
            let ki = m.trailing_zeros() as usize;
            m &= m - 1;
            let (k1, k2) = per_kind[ki];
            h1 = mix1(h1, k1);
            h2 = mix2(h2, k2);
        }
        if other_n > 0 {
            h1 = mix1(mix1(h1, other_n), other_h1);
            h2 = mix2(mix2(h2, other_n), other_h2);
        }
        Some((h1, h2))
    }
    #[cfg(test)]
    pub(crate) fn find_mut(&mut self, f: impl FnMut(&Status) -> bool) -> Option<&mut Status> {
        let i = self.iter().position(f)?;
        Some(&mut self[i])
    }
    pub(crate) fn through_last_mut(&mut self, f: impl FnMut(&Status) -> bool) -> &mut [Status] {
        match self.iter().rposition(f) {
            Some(i) => &mut self[..=i],
            None => &mut [],
        }
    }
    pub fn retain(&mut self, mut keep: impl FnMut(&Status) -> bool) {
        let Some(first) = self.iter().position(|s| !keep(s)) else {
            return;
        };
        let mut i = 0;
        self.deref_mut().retain(|s| {
            let retain = i < first || (i > first && keep(s));
            i += 1;
            retain
        });
    }
    #[inline]
    fn totals_k(&self, kind: Kind) -> &Totals {
        let index = self.0.index.get_or_init(|| {
            native_span!(StatusRebuild);
            let mut index = [EMPTY; Kind::End as usize];
            for row in self.iter() {
                let Name::Known(kind) = row.kind else {
                    continue;
                };
                let t = &mut index[kind as usize];
                let value = row.value;
                let turns = row.turns;
                t.count = t.count.saturating_add(1);
                let (v, vo) = t.value.overflowing_add(value);
                let (d, dt) = t.turns.overflowing_add(turns);
                t.value = v;
                t.turns = d;
                t.value_overflow |= vo;
                t.turns_overflow |= dt;
                let p = value as f32 / 1000.0;
                t.multiple += p;
                if turns > 0 {
                    t.live_multiple += p;
                }
            }
            index
        });
        &index[kind as usize]
    }
    fn matching<'a>(&'a self, key: &'a str) -> impl Iterator<Item = &'a Status> + 'a {
        self.iter().filter(move |row| row.is_kind(key))
    }
    fn matching_k(&self, kind: Kind) -> impl Iterator<Item = &Status> + '_ {
        self.iter().filter(move |row| row.is_k(kind))
    }
    #[inline(always)]
    pub(crate) fn has_k(&self, kind: Kind) -> bool {
        let m = self.0.present_mask;
        if m & MASK_VALID != 0 {
            (m & kind.bit()) != 0
        } else {
            self.totals_k(kind).count != 0
        }
    }
    #[inline(always)]
    pub(crate) fn count_k(&self, kind: Kind) -> i32 {
        let m = self.0.present_mask;
        if m & MASK_VALID != 0 && (m & kind.bit()) == 0 {
            return 0;
        }
        self.totals_k(kind).count as i32
    }
    #[inline(always)]
    pub(crate) fn value_k(&self, kind: Kind) -> i32 {
        let m = self.0.present_mask;
        if m & MASK_VALID != 0 && (m & kind.bit()) == 0 {
            return 0;
        }
        let t = self.totals_k(kind);
        if !t.value_overflow {
            t.value
        } else {
            self.matching_k(kind).map(Status::value).sum()
        }
    }
    #[inline(always)]
    pub(crate) fn turns_k(&self, kind: Kind) -> i32 {
        let m = self.0.present_mask;
        if m & MASK_VALID != 0 && (m & kind.bit()) == 0 {
            return 0;
        }
        let t = self.totals_k(kind);
        if !t.turns_overflow {
            t.turns
        } else {
            self.matching_k(kind).map(Status::turns).sum()
        }
    }
    #[inline(always)]
    pub(crate) fn multiple_k(&self, kind: Kind, live: bool) -> f32 {
        let m = self.0.present_mask;
        if m & MASK_VALID != 0 && (m & kind.bit()) == 0 {
            return 1.0;
        }
        let t = self.totals_k(kind);
        if live { t.live_multiple } else { t.multiple }
    }
    pub(crate) fn count(&self, key: &str) -> i32 {
        if let Some(k) = Kind::parse(key) {
            return self.count_k(k);
        }
        self.matching(key).count() as i32
    }
    pub(crate) fn has(&self, key: &str) -> bool {
        if let Some(k) = Kind::parse(key) {
            return self.has_k(k);
        }
        self.matching(key).next().is_some()
    }
    pub(crate) fn value(&self, key: &str) -> i32 {
        if let Some(k) = Kind::parse(key) {
            return self.value_k(k);
        }
        self.matching(key).map(Status::value).sum()
    }
    pub(crate) fn turns(&self, key: &str) -> i32 {
        if let Some(k) = Kind::parse(key) {
            return self.turns_k(k);
        }
        self.matching(key).map(Status::turns).sum()
    }
    pub(crate) fn multiple(&self, key: &str, live: bool) -> f32 {
        if let Some(k) = Kind::parse(key) {
            return self.multiple_k(k, live);
        }
        self.matching(key)
            .filter(|row| !live || row.turns > 0)
            .fold(1.0, |m, row| m + row.value as f32 / 1000.0)
    }
}

impl Deref for StatusList {
    type Target = Vec<Status>;
    fn deref(&self) -> &Vec<Status> {
        &self.0.rows
    }
}
impl DerefMut for StatusList {
    fn deref_mut(&mut self) -> &mut Vec<Status> {
        let store = Arc::make_mut(&mut self.0);
        store.present_mask = 0;
        store.index.take();
        &mut store.rows
    }
}
impl<'a> IntoIterator for &'a StatusList {
    type Item = &'a Status;
    type IntoIter = slice::Iter<'a, Status>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<'a> IntoIterator for &'a mut StatusList {
    type Item = &'a mut Status;
    type IntoIter = slice::IterMut<'a, Status>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    #[test]
    fn irregular_fields_survive_until_their_own_native_write() {
        let wire = data!({"id":null,"kind":"futureStatus","value":4294967298_i64,"turns":null,
            "uses":"0","searchId":{"nested":[true]},"grantedTurn":4.5,"other":[null,"x"]});
        let mut status = Status::from_cell(&wire);
        assert_eq!(status.to_cell(), wire);
        assert_eq!(status.value(), 2);
        assert!(status.has_turns() && !status.turns_non_null() && status.uses_truthy());
        assert_eq!(status.uses_i64(), None);
        assert_eq!(status.granted_turn(), 4);
        assert_eq!(status.granted_turn_i64(), None);
        assert!(status.matches_search_id(&wire["searchId"]));
        status.set_value(2);
        status.set_turns(0);
        status.set_uses(0);
        let mut expected = wire;
        expected["turns"] = 0.into();
        expected["value"] = 2.into();
        expected["uses"] = 0.into();
        assert_eq!(status.to_cell(), expected);
        assert!(status.turns_non_null() && !status.uses_truthy());
        let absent = Status::from_cell(&data!({}));
        assert!(!absent.has_turns() && !absent.is_kind(""));
        assert_eq!(absent.to_cell(), data!({}));
    }

    #[test]
    fn zero_and_expired_rows_still_exist_but_forked_replacements_do_not_leak() {
        let mut list = StatusList::default();
        list.push(Status::new("source", "review", 0, 0, None));
        list.push(Status::new("custom", "", 17, 1, None));
        assert!(list.has("review") && list.has(""));
        assert_eq!((list.value("review"), list.turns("review"), list.count("review")), (0, 0, 1));
        assert_eq!(list.multiple("zeal", true), 1.0);
        let mut fork = list.clone();
        fork[0] = Status::new("source", "zeal", 400, 0, None);
        assert!(!fork.has("review") && fork.has("zeal") && !list.has("zeal"));
        assert_eq!((fork.value("zeal"), fork.multiple("zeal", true), fork.value("")), (400, 1.0, 17));
        fork.retain(|s| !s.is_kind(""));
        assert!(list.has("") && !fork.has(""));
    }

    #[test]
    fn fork_shares_index_until_a_real_write_and_preserves_addition_order() {
        let mut list = StatusList::default();
        let mut multiple = 1.0_f32;
        let mut live = 1.0_f32;
        for (v, t) in [(i32::MAX, 0), (1, 1), (-i32::MAX, 2), (0, 0)] {
            list.push(Status::new("review", "review", v, t, None));
            let p = v as f32 / 1000.0;
            multiple += p;
            if t > 0 {
                live += p
            }
        }
        assert_eq!(list.multiple("review", false).to_bits(), multiple.to_bits());
        assert_eq!(list.multiple("review", true).to_bits(), live.to_bits());
        let mut fork = list.clone();
        fork.retain(|s| s.is_kind("review"));
        assert!(fork.find_mut(|s| s.is_kind("missing")).is_none());
        assert!(Arc::ptr_eq(&list.0, &fork.0));
        fork.retain(|s| s.value() != i32::MAX);
        assert_eq!(fork.count("review"), 3);
        assert_eq!(list.count("review"), 4);
        assert_eq!(list[0].value(), i32::MAX);
    }
}
