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
    row: Cell,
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
    pub clauses: Option<Box<[TriggerClause<Box<str>>]>>,
    pub has_negation: bool,
    pub play_search_id: Box<str>,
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

#[derive(Clone, Default)]
pub struct Enchantments {
    slots: Arc<Vec<Enchant>>,
    // Separate from mutable slots: firing doesn't detach this index. Removed
    // slots stay in their original list and are rejected by the phase check.
    phases: Arc<HashMap<Arc<str>, Vec<usize>>>,
}

const PHASE_PREFIX: &str = "ProduceExamPhaseType_";
pub(crate) fn phase_name(id: &str) -> &str {
    id.strip_prefix(PHASE_PREFIX).unwrap_or(id)
}

impl Enchantments {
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
        let phases = Arc::make_mut(&mut self.phases);
        if let Some(indices) = phases.get_mut(phase) {
            indices.push(self.slots.len());
        } else {
            phases.insert(Arc::from(phase), vec![self.slots.len()]);
        }
        Arc::make_mut(&mut self.slots).push(e);
    }
    pub(crate) fn phase_slots(&self, phase: &str) -> &[usize] {
        self.phases
            .get(phase_name(phase))
            .map_or(&[], Vec::as_slice)
    }
    // Live dispatch, unlike batch admission, can see slots appended by an
    // earlier activation. Merge the two ordered buckets without holding a
    // borrow across the callback or copying them into a snapshot.
    pub(crate) fn next_phase_slot(&self, a: &str, b: Option<&str>, start: usize) -> Option<usize> {
        let next = |p: &str| {
            let slots = self.phase_slots(p);
            slots.get(slots.partition_point(|&i| i < start)).copied()
        };
        match (next(a), b.and_then(next)) {
            (Some(i), Some(j)) => Some(i.min(j)),
            (one, None) | (None, one) => one,
        }
    }
    pub(crate) fn candidates(&self, phases: &[&str]) -> Vec<usize> {
        // A tombstone's string projection is empty. Preserve that behavior
        // even for an explicit empty phase, without indexing dead entries.
        if phases.contains(&"") {
            return self
                .iter()
                .enumerate()
                .filter_map(|(i, e)| phases.contains(&e.rule().phase.as_ref()).then_some(i))
                .collect();
        }
        let mut result = Vec::new();
        for &p in phases {
            result.extend(
                self.phase_slots(p)
                    .iter()
                    .copied()
                    .filter(|&i| self[i].rule().phase.as_ref() == p),
            );
        }
        if phases.len() > 1 {
            result.sort_unstable();
            result.dedup();
        }
        result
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
