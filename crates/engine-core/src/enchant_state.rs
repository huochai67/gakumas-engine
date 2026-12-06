mod observed;
pub use observed::ObservedEncores;

use crate::effects::{EffectProgram, EffectView};
use crate::{Cell, Master, C};
use std::{
    collections::HashMap,
    ops::{Index, IndexMut},
    slice,
    sync::{Arc, LazyLock},
};

/// A subscription binds master rows by pack-local index. A captured or composed
/// operand that has no master row is resolved once, at registration, not per fire.
pub(crate) struct InlineEffect {
    pub(crate) row: Cell,
    program: EffectProgram,
}

#[derive(Clone)]
pub(crate) enum EffectBinding {
    Master(usize),
    Inline(Arc<InlineEffect>),
}
impl EffectBinding {
    pub fn inline(row: Cell) -> Self {
        let program = EffectProgram::compile(&row);
        Self::Inline(Arc::new(InlineEffect { row, program }))
    }
    pub fn view<'a>(&'a self, master: &'a Master) -> EffectView<'a> {
        match self {
            Self::Master(index) => master.effect_at(*index),
            Self::Inline(e) => e.program.bind(&e.row),
        }
    }
}

#[derive(Clone)]
pub(crate) enum EnchantEffect {
    Bound(EffectBinding),
    Unknown(Box<str>),
}

#[derive(Clone)]
pub(crate) struct TriggerClause<S> {
    pub kind: S,
    pub search_id: S,
    pub need: i32,
    pub negated: bool,
}

impl TriggerClause<&str> {
    pub fn into_owned(self) -> TriggerClause<Box<str>> {
        TriggerClause {
            kind: self.kind.into(),
            search_id: self.search_id.into(),
            need: self.need,
            negated: self.negated,
        }
    }
}
impl TriggerClause<Box<str>> {
    pub fn view(&self) -> TriggerClause<&str> {
        TriggerClause {
            kind: &self.kind,
            search_id: &self.search_id,
            need: self.need,
            negated: self.negated,
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct EnchantRule {
    pub id: Box<str>,
    pub trigger_id: Box<str>,
    pub phase: Box<str>,
    pub attribute: &'static str,
    pub value: i32,
    pub from_item: bool,
    pub from_drink: bool,
    pub effects: Box<[EnchantEffect]>,
    pub grow_effect_ids: Box<[Box<str>]>,
    pub card: Option<C>,
    pub card_provided: bool,
    pub encore: bool,
    pub per_turn_limit: i32,
    pub watch: &'static str,
    pub lesson: Box<str>,
    pub field_status_type: Box<str>,
    pub field_status_value: i32,
    pub field_status_search_id: Box<str>,
    pub field_status_search_idx: Option<usize>,
    pub clauses: Option<Box<[TriggerClause<Box<str>>]>>,
    pub has_negation: bool,
    pub play_search_id: Box<str>,
    pub play_search_idx: Option<usize>,
    pub play_search_is_self: bool,
    pub expires_turn: Option<i32>,
    pub fire_turns: Option<Box<[i32]>>,
    // Sorted by turn. Noncanonical map keys could never match turn.to_string().
    pub fire_order: Box<[(i32, i32)]>,
}

impl EnchantRule {
    pub fn order_at(&self, turn: i32) -> Option<i32> {
        self.fire_order
            .binary_search_by_key(&turn, |&(t, _)| t)
            .ok()
            .map(|i| self.fire_order[i].1)
    }
}

static EMPTY_RULE: LazyLock<EnchantRule> = LazyLock::new(EnchantRule::default);

#[derive(Clone, Default)]
pub struct Enchant {
    rule: Option<Arc<EnchantRule>>,
    pub(crate) count: i32,
    pub(crate) charges: Option<i32>,
    pub(crate) pending: bool,
    pub(crate) registered_turn: i32,
    pub(crate) fired_turn: i32,
    pub(crate) fired_this_turn: i32,
    pub(crate) count_turn: Option<i32>,
    pub(crate) last_start_play_turn: Option<i32>,
}

pub(crate) static EMPTY_ENCHANT: LazyLock<Enchant> = LazyLock::new(Enchant::default);

#[derive(Clone)]
pub(crate) enum ScheduledPhase {
    Start,
    End,
    Other(Arc<str>),
}
impl ScheduledPhase {
    pub fn new(id: &str) -> Self {
        match id {
            "" | "turnStart" => Self::Start,
            "turnEnd" => Self::End,
            id => Self::Other(Arc::from(id)),
        }
    }
    pub fn name(&self) -> &str {
        match self {
            Self::Start => "turnStart",
            Self::End => "turnEnd",
            Self::Other(id) => id,
        }
    }
}

/// The source is an open vocabulary: unknown captured strings propagate to
/// nested timers exactly like the built-in item/card/drink/gimmick names.
#[derive(Clone)]
pub struct Scheduled {
    pub(crate) at: i32,
    pub(crate) phase: ScheduledPhase,
    pub(crate) effect: EffectBinding,
    pub(crate) source: Option<Arc<str>>,
}

impl Scheduled {
    /// Only a named, master-bound turn-start payload has this projection.
    /// Inline effects and other phases retain their own simulation semantics.
    pub fn start_master_payload<'a>(&self, master: &'a Master) -> Option<(i32, &'a str)> {
        match (&self.phase, &self.effect) {
            (ScheduledPhase::Start, EffectBinding::Master(index)) => {
                Some((self.at, master.effect_at(*index).id()))
            }
            _ => None,
        }
    }

    /// Change only the firing turn, keeping the effect binding, phase and source.
    pub fn reschedule_at(&mut self, turn: i32) {
        self.at = turn;
    }
    #[allow(dead_code)]
    pub(crate) fn exact_hash(&self) -> Option<u64> {
        let idx = match self.effect {
            EffectBinding::Master(i) => i as u64,
            EffectBinding::Inline(_) => return None,
        };
        let mut h = (self.at as u32 as u64) ^ (idx.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for &b in self.phase.name().as_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        if let Some(ref src) = self.source {
            for &b in src.as_bytes() {
                h = (h ^ (b as u64) ^ 0x5500).wrapping_mul(0x100000001b3);
            }
        }
        Some(h)
    }
}

impl Enchant {
    pub fn enchant_id(&self) -> &str {
        self.rule.as_deref().map_or("", |r| r.id.as_ref())
    }
    pub fn remaining_uses(&self) -> Option<i32> {
        self.charges
    }
    pub fn expires_turn(&self) -> Option<i32> {
        self.rule.as_deref().and_then(|r| r.expires_turn)
    }
    pub fn carry_progress_from(&mut self, prev: &Self) {
        self.count = prev.count;
        self.count_turn = prev.count_turn;
        self.registered_turn = prev.registered_turn;
        self.fired_turn = prev.fired_turn;
        self.fired_this_turn = prev.fired_this_turn;
    }
    pub(crate) fn new(rule: EnchantRule, registered_turn: i32, charges: Option<i32>) -> Self {
        Self {
            rule: Some(Arc::new(rule)),
            charges,
            registered_turn,
            pending: true,
            ..Self::default()
        }
    }
    pub fn is_null(&self) -> bool {
        self.rule.is_none()
    }
    // Growth replacements leave holes. Queues and active effects retain their
    // original indices; a later registration must not reuse a removed slot.
    pub fn take(&mut self) -> Self {
        std::mem::take(self)
    }
    pub(crate) fn rule(&self) -> &EnchantRule {
        self.rule.as_deref().unwrap_or(&EMPTY_RULE)
    }
    pub(crate) fn shared_rule(&self) -> Option<&Arc<EnchantRule>> {
        self.rule.as_ref()
    }
    pub(crate) fn spend_charge(&mut self) {
        if let Some(left) = &mut self.charges {
            *left -= 1;
        }
    }
    pub(crate) fn inherit_progress(&mut self, prior: &Self, old_limit: i32) {
        if prior.is_null() || prior.rule().trigger_id != self.rule().trigger_id {
            return;
        }
        self.count = prior.count;
        self.registered_turn = prior.registered_turn;
        self.fired_turn = prior.fired_turn;
        self.fired_this_turn = prior.fired_this_turn;
        if let (Some(left), Some(new_left)) = (prior.charges, &mut self.charges) {
            *new_left = (*new_left - (old_limit - left).max(0)).max(0);
        }
    }
}

const KNOWN_PHASE_COUNT: usize = 25;

#[derive(Clone)]
pub struct Enchantments {
    slots: Arc<Vec<Enchant>>,
    // Separate from mutable slots: firing doesn't detach this index. Removed
    // slots stay in their original list and are rejected by the phase check.
    phases: Arc<HashMap<Arc<str>, Vec<usize>>>,
    known_mask: u64,
    phase_masks: [u64; KNOWN_PHASE_COUNT],
    overflow_64: bool,
}
impl Default for Enchantments {
    fn default() -> Self {
        Self {
            slots: Arc::default(),
            phases: Arc::default(),
            known_mask: 0,
            phase_masks: [0u64; KNOWN_PHASE_COUNT],
            overflow_64: false,
        }
    }
}

const PHASE_PREFIX: &str = "ProduceExamPhaseType_";
#[inline]
pub(crate) fn phase_name(id: &str) -> &str {
    id.strip_prefix(PHASE_PREFIX).unwrap_or(id)
}

#[inline]
fn known_phase_idx(name: &str) -> Option<usize> {
    Some(match name {
        "ExamCardPlay" => 0,
        "ExamCardPlayAfter" => 1,
        "ExamStartTurn" => 2,
        "ExamEndTurn" => 3,
        "ExamTurnInterval" => 4,
        "ExamEndTurnInterval" => 5,
        "ExamTurnTimer" => 6,
        "ExamTurnSkip" => 7,
        "ExamCardMoveLost" => 8,
        "ExamStaminaReduce" => 9,
        "ExamStaminaReduceCard" => 10,
        "ExamBuffConsume" => 11,
        "ExamPlayCountInterval" => 12,
        "ExamPlayCountIntervalAfter" => 13,
        "ExamPlayTurnCountInterval" => 14,
        "ExamStanceChangeFromFullPower" => 15,
        "ExamStanceChangeConcentration" => 16,
        "ExamStanceChangePreservation" => 17,
        "ExamStanceChangeFullPower" => 18,
        "ExamStanceChangeCountInterval" => 19,
        "ExamReviewUpInterval" => 20,
        "ExamAggressiveUpInterval" => 21,
        "ExamStartExam" => 22,
        "StartPlay" => 23,
        "StartExamPlay" => 24,
        _ => return None,
    })
}

#[inline]
fn known_phase_bit(name: &str) -> u64 {
    known_phase_idx(name).map_or(1u64 << 63, |i| 1u64 << i)
}

/// Inline stack buffer for `fire_phase` candidate indices (zero heap alloc for <= 16).
pub(crate) enum CandBuf {
    Stack([usize; 16], usize),
    Heap(Vec<usize>),
}
impl CandBuf {
    #[inline]
    pub(crate) fn new() -> Self {
        Self::Stack([0; 16], 0)
    }
    #[inline]
    pub(crate) fn push(&mut self, v: usize) {
        match self {
            Self::Stack(arr, len) => {
                if *len < 16 {
                    arr[*len] = v;
                    *len += 1;
                } else {
                    let mut vec = Vec::with_capacity(32);
                    vec.extend_from_slice(arr);
                    vec.push(v);
                    *self = Self::Heap(vec);
                }
            }
            Self::Heap(vec) => vec.push(v),
        }
    }
    #[inline]
    pub(crate) fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Stack(_, len) => {
                if new_len < *len {
                    *len = new_len;
                }
            }
            Self::Heap(vec) => vec.truncate(new_len),
        }
    }
    #[inline]
    pub(crate) fn dedup_sorted(&mut self) {
        match self {
            Self::Stack(arr, len) => {
                let n = *len;
                if n <= 1 {
                    return;
                }
                arr[..n].sort_unstable();
                let mut w = 1;
                for r in 1..n {
                    if arr[r] != arr[w - 1] {
                        arr[w] = arr[r];
                        w += 1;
                    }
                }
                *len = w;
            }
            Self::Heap(vec) => {
                vec.sort_unstable();
                vec.dedup();
            }
        }
    }
}
impl std::ops::Deref for CandBuf {
    type Target = [usize];
    #[inline]
    fn deref(&self) -> &[usize] {
        match self {
            Self::Stack(arr, len) => &arr[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}
impl std::ops::DerefMut for CandBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [usize] {
        match self {
            Self::Stack(arr, len) => &mut arr[..*len],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

impl Enchantments {
    pub(crate) fn detach_for_thread(&self) -> Self {
        let slots: Vec<Enchant> = self
            .slots
            .iter()
            .map(|e| {
                let mut copy = e.clone();
                if let Some(ref r) = copy.rule {
                    copy.rule = Some(Arc::new((**r).clone()));
                }
                copy
            })
            .collect();
        let phases: HashMap<Arc<str>, Vec<usize>> = self
            .phases
            .iter()
            .map(|(k, v)| (Arc::from(k.as_ref()), v.clone()))
            .collect();
        Self {
            slots: Arc::new(slots),
            phases: Arc::new(phases),
            known_mask: self.known_mask,
            phase_masks: self.phase_masks,
            overflow_64: self.overflow_64,
        }
    }
    pub(crate) fn reset_from(&mut self, src: &Self) {
        if !Arc::ptr_eq(&self.slots, &src.slots) {
            if let Some(dst) = Arc::get_mut(&mut self.slots) {
                dst.clone_from(&src.slots);
            } else {
                self.slots = Arc::clone(&src.slots);
            }
        }
        if !Arc::ptr_eq(&self.phases, &src.phases) {
            self.phases = Arc::clone(&src.phases);
        }
        self.known_mask = src.known_mask;
        self.phase_masks = src.phase_masks;
        self.overflow_64 = src.overflow_64;
    }
    pub fn len(&self) -> usize {
        self.slots.len()
    }
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
    pub fn iter(&self) -> slice::Iter<'_, Enchant> {
        self.slots.iter()
    }
    pub fn get(&self, i: usize) -> Option<&Enchant> {
        self.slots.get(i)
    }
    pub fn get_mut(&mut self, i: usize) -> Option<&mut Enchant> {
        Arc::make_mut(&mut self.slots).get_mut(i)
    }
    pub(crate) fn push(&mut self, e: Enchant) {
        let phase = phase_name(&e.rule().phase);
        let idx = self.slots.len();
        if let Some(ki) = known_phase_idx(phase) {
            self.known_mask |= 1u64 << ki;
            if idx < 64 {
                self.phase_masks[ki] |= 1u64 << idx;
            } else {
                self.overflow_64 = true;
            }
        } else {
            self.known_mask |= 1u64 << 63;
        }
        let phases = Arc::make_mut(&mut self.phases);
        if let Some(indices) = phases.get_mut(phase) {
            indices.push(idx);
        } else {
            phases.insert(Arc::from(phase), vec![idx]);
        }
        Arc::make_mut(&mut self.slots).push(e);
    }
    #[inline]
    pub(crate) fn phase_slots(&self, phase: &str) -> &[usize] {
        let p = phase_name(phase);
        if (self.known_mask & known_phase_bit(p)) == 0 {
            return &[];
        }
        self.phases.get(p).map_or(&[], Vec::as_slice)
    }
    #[inline]
    pub(crate) fn next_single_phase_slot(&self, phase: &str, start: usize) -> Option<usize> {
        let p = phase_name(phase);
        if !self.overflow_64 {
            if let Some(ki) = known_phase_idx(p) {
                let m = self.phase_masks[ki];
                if m == 0 || start >= 64 {
                    return None;
                }
                let shifted = m & (!0u64 << start);
                return (shifted != 0).then(|| shifted.trailing_zeros() as usize);
            }
        }
        let slots = self.phase_slots(p);
        slots.get(slots.partition_point(|&i| i < start)).copied()
    }
    // Live dispatch, unlike batch admission, can see slots appended by an
    // earlier activation. Merge the two ordered buckets without holding a
    // borrow across the callback or copying them into a snapshot.
    pub(crate) fn next_phase_slot(&self, a: &str, b: Option<&str>, start: usize) -> Option<usize> {
        let next = |p: &str| {
            if p.is_empty() {
                return None;
            }
            self.next_single_phase_slot(p, start)
        };
        match (next(a), b.and_then(next)) {
            (Some(i), Some(j)) => Some(i.min(j)),
            (one, None) | (None, one) => one,
        }
    }
    pub(crate) fn candidates_buf(&self, phases: &[&str]) -> CandBuf {
        let mut result = CandBuf::new();
        if phases.contains(&"") {
            for (i, e) in self.iter().enumerate() {
                if phases.contains(&e.rule().phase.as_ref()) {
                    result.push(i);
                }
            }
            return result;
        }
        if !self.overflow_64 {
            let mut combined = 0u64;
            let mut all_known = true;
            for &p in phases {
                if let Some(ki) = known_phase_idx(phase_name(p)) {
                    combined |= self.phase_masks[ki];
                } else {
                    all_known = false;
                    break;
                }
            }
            if all_known {
                while combined != 0 {
                    let i = combined.trailing_zeros() as usize;
                    combined &= combined - 1;
                    let ph = self[i].rule().phase.as_ref();
                    if phases.len() == 1 {
                        if ph == phases[0] {
                            result.push(i);
                        }
                    } else if phases.contains(&ph) {
                        result.push(i);
                    }
                }
                return result;
            }
        }
        for &p in phases {
            for &i in self.phase_slots(p) {
                if self[i].rule().phase.as_ref() == p {
                    result.push(i);
                }
            }
        }
        if phases.len() > 1 {
            result.dedup_sorted();
        }
        result
    }
    #[cfg(test)]
    pub(crate) fn candidates(&self, phases: &[&str]) -> Vec<usize> {
        self.candidates_buf(phases).to_vec()
    }
}
impl Index<usize> for Enchantments {
    type Output = Enchant;
    fn index(&self, i: usize) -> &Enchant {
        &self.slots[i]
    }
}
impl IndexMut<usize> for Enchantments {
    fn index_mut(&mut self, i: usize) -> &mut Enchant {
        &mut Arc::make_mut(&mut self.slots)[i]
    }
}
impl<'a> IntoIterator for &'a Enchantments {
    type Item = &'a Enchant;
    type IntoIter = slice::Iter<'a, Enchant>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<'a> IntoIterator for &'a mut Enchantments {
    type Item = &'a mut Enchant;
    type IntoIter = slice::IterMut<'a, Enchant>;
    fn into_iter(self) -> Self::IntoIter {
        Arc::make_mut(&mut self.slots).iter_mut()
    }
}

impl Enchantments {
    /// Sound 128-bit fingerprint of all enchant slots (rules + mutable latches/charges).
    /// Returns `None` if any live enchant contains inline/unknown effects whose identity cannot
    /// be cheaply verified by master index.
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
        let mut h1 = 0x6a09_e667_f3bc_c908u64;
        let mut h2 = 0xbb67_ae85_84ca_a73bu64;
        h1 = mix1(h1, self.slots.len() as u64);
        h2 = mix2(h2, self.slots.len() as u64);
        for e in self.slots.iter() {
            let Some(ref r) = e.rule else {
                h1 = mix1(h1, 0);
                h2 = mix2(h2, 0);
                continue;
            };
            let mut rh = 0xcbf29ce484222325u64;
            for &b in r.id.as_bytes() { rh = (rh ^ b as u64).wrapping_mul(0x100000001b3); }
            for &b in r.trigger_id.as_bytes() { rh = (rh ^ b as u64).wrapping_mul(0x100000001b3); }
            for &b in r.phase.as_bytes() { rh = (rh ^ b as u64).wrapping_mul(0x100000001b3); }
            for ef in r.effects.iter() {
                match ef {
                    EnchantEffect::Bound(EffectBinding::Master(idx)) => {
                        rh = (rh ^ (*idx as u64)).wrapping_mul(0x100000001b3);
                    }
                    EnchantEffect::Bound(EffectBinding::Inline(arc)) => {
                        rh = (rh ^ (Arc::as_ptr(arc) as usize as u64)).wrapping_mul(0x100000001b3);
                    }
                    EnchantEffect::Unknown(_) => return None,
                }
            }
            let rmeta = ((r.value as u32 as u64) << 32)
                | ((r.per_turn_limit as u32 as u64) & 0xffff_ffff);
            let rmeta2 = ((r.expires_turn.unwrap_or(i32::MIN) as u32 as u64) << 32)
                | (r.card.map_or(u32::MAX, |c| c as u32) as u64)
                | ((r.encore as u64) << 63)
                | ((r.from_item as u64) << 62)
                | ((r.from_drink as u64) << 61)
                | ((r.card_provided as u64) << 60)
                | ((r.play_search_is_self as u64) << 59);
            let mut_a = ((e.count as u32 as u64) << 32) | (e.charges.unwrap_or(i32::MIN) as u32 as u64);
            let mut_b = ((e.registered_turn as u32 as u64) << 32) | (e.fired_turn as u32 as u64);
            let mut_c = ((e.fired_this_turn as u32 as u64) << 32)
                | ((e.count_turn.unwrap_or(i32::MIN) as u32 as u64) & 0xffff)
                | (((e.last_start_play_turn.unwrap_or(i32::MIN) as u32 as u64) & 0x7fff) << 16)
                | ((e.pending as u64) << 31);
            for v in [rh, rmeta, rmeta2, mut_a, mut_b, mut_c] {
                h1 = mix1(h1, v);
                h2 = mix2(h2, v);
            }
        }
        Some((h1, h2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(phase: &str) -> Enchant {
        Enchant::new(
            EnchantRule {
                phase: phase.into(),
                ..EnchantRule::default()
            },
            1,
            Some(2),
        )
    }

    #[test]
    fn forks_share_rules_but_not_latches_or_tombstones() {
        let mut root = Enchantments::default();
        root.push(slot("ProduceExamPhaseType_A"));
        root.push(slot("ProduceExamPhaseType_B"));
        let mut fork = root.clone();
        fork[0].pending = false;
        fork[0].count = 3;
        fork[0].spend_charge();
        assert!(Arc::ptr_eq(
            root[0].shared_rule().unwrap(),
            fork[0].shared_rule().unwrap()
        ));
        assert!(root[0].pending);
        assert_eq!(root[0].count, 0);
        assert_eq!(root[0].charges, Some(2));
        fork[1].take();
        fork.push(slot("ProduceExamPhaseType_B"));
        assert_eq!(fork.candidates(&["ProduceExamPhaseType_B"]), [2]);
        assert_eq!(root.candidates(&["ProduceExamPhaseType_B"]), [1]);
        assert!(fork[1].is_null());
    }

    #[test]
    fn live_iteration_sees_appends_while_batch_order_is_frozen() {
        let mut board = Enchantments::default();
        board.push(slot("ProduceExamPhaseType_B"));
        board.push(slot("A"));
        let batch = board.candidates(&["A", "ProduceExamPhaseType_B", "A"]);
        assert_eq!(board.next_phase_slot("A", Some("B"), 0), Some(0));
        board.push(slot("ProduceExamPhaseType_A"));
        assert_eq!(batch, [0, 1]);
        assert_eq!(board.next_phase_slot("A", Some("B"), 1), Some(1));
        assert_eq!(board.next_phase_slot("A", Some("B"), 2), Some(2));
        assert_eq!(board.candidates(&["A"]), [1]);
    }
}
