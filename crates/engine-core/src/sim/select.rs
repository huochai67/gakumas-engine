//! Zero-cost `SelectDriver` trait and 5 concrete selection strategies:
//! - `AutoSelect` (ZST): deterministic heuristic for bare-metal rollouts / GNRPA.
//! - `HistoryReplaySelect`: native audit replay (`History` action type 4 + `ChoicesByPlay` / `MoveTargets` / `holdReleaseTargets`).
//! - `ExplicitQueueSelect`: strict caller-supplied Select queue (`SELECT_REQUIRED`, bounds/duplicate validation, unused-select check).
//! - `LiveSamplingSelect`: live rollout sampling hook (`select_fired`, policy-guided Select sampling).
//! - `EndgameCaptureSelect`: captures pending Select menus directly on the worker board for exact DFS branching.
use super::exec::FastErr;
use crate::context::MoveTargets;
use crate::replay::{ChoicesByPlay, History};
use crate::{data, Cell};
use std::sync::Arc;

/// Lightweight candidate metadata passed to `SelectDriver::select_indexes` (avoids `Cell` construction
/// on hot paths; `ExplicitQueueSelect` formats `SELECT_REQUIRED` candidates only on error).
#[derive(Clone, Copy, Debug)]
pub struct SelectCand {
    pub handle: u16, // NONE16 for fresh-pool candidates
    pub form_idx: u16,
    pub id_hash: u64,
    pub up: i8,
    pub cust_count: i8,
    pub is_trouble: bool,
}

/// A suspended prompt keeps its candidate order and physical handles until
/// the consumer serializes it. A wire session can then resolve grown cards,
/// residual fields and duplicate physical copies; bare search has only forms.
#[derive(Clone, Debug)]
pub(crate) struct PendingPrompt {
    ordinal: usize,
    min: i32,
    max: i32,
    cards: Vec<(SelectCand, Arc<str>)>,
}

impl PendingPrompt {
    fn capture(ordinal: usize, min: i32, max: i32, cands: &[SelectCand], ids: &[Arc<str>]) -> Self {
        let cards = cands.iter().map(|c| {
            (*c, ids.get(c.form_idx as usize).cloned().unwrap_or_default())
        }).collect();
        Self { ordinal, min, max, cards }
    }

    pub(crate) fn format_with(self, mut card: impl FnMut(SelectCand, Arc<str>) -> Cell) -> String {
        let candidates = Cell::array(self.cards.into_iter().map(|(c, id)| card(c, id)).collect());
        format!("SELECT_REQUIRED {}", data!({
            "ordinal": self.ordinal, "candidates": candidates, "min": self.min, "max": self.max
        }))
    }

    fn format_forms(self) -> String {
        self.format_with(|c, id| data!({
            "id": Cell::String(id), "upgradeCount": i32::from(c.up), "customizeCount": i32::from(c.cust_count)
        }))
    }
}

/// Lightweight per-prompt metadata passed to `SelectDriver::select_indexes` (zero allocations).
#[derive(Clone, Copy, Debug)]
pub struct SelectMeta {
    pub turn: i32,
    pub effect_tag: u64,
    pub is_deck_hold: bool,
    pub is_hand_hold: bool,
    pub is_deck_tutor: bool,
    pub destructive: bool,
}

impl SelectMeta {
    // In hosted play the same priority order resolves these transfers.
    // Local and interactive games still receive a normal choice.
    pub(crate) fn hosted_ranked(self) -> bool {
        self.is_deck_hold || self.is_deck_tutor || self.is_hand_hold
    }
}

/// Captured pending Select prompt for `EndgameCaptureSelect`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapturedSelect {
    Menu { len: usize, min: usize, max: usize },
    Fixed(Vec<usize>),
}

/// Outcome of `SelectDriver::select_indexes`.
pub enum SelectOutcome {
    /// Driver did not intercept; fall through to default / `move_targets` selection.
    Fallthrough,
    /// Driver selected exact candidate indices (already validated & sorted).
    Picked(Vec<usize>),
}

/// Zero-cost Select strategy trait.
/// For `AutoSelect` (ZST), `HAS_HOOK == false`, `HAS_MOVE_TARGETS == false`, and `SavedTargets = ()`
/// (no `Drop`, zero stack bytes, zero runtime overhead).
pub trait SelectDriver: Clone + Default {
    const HAS_HOOK: bool = false;
    const HAS_MOVE_TARGETS: bool = false;
    type SavedTargets;

    /// Observe gameplay RNG draws, including speculative legality checks that rewind them.
    #[inline(always)]
    fn on_rng_draw(&mut self) {}

    #[inline(always)]
    fn init_opening(&mut self, _opts: &Cell) {}

    /// Whether the select hook is currently active on this instance.
    #[inline(always)]
    fn has_active_hook(&self) -> bool {
        false
    }

    /// True ONLY for native `HistoryReplaySelect` when `history_actions.recorded()` is true.
    /// Native history carries authoritative indexes and does NOT apply Shortage bounds at Select time.
    #[inline(always)]
    fn is_recorded_history(&self) -> bool {
        false
    }

    /// Cursor for wire snapshots captured before the facade's command projection.
    #[inline(always)]
    fn native_history_cursor(&self) -> Option<i32> {
        None
    }

    /// Called at the start of `play_card` to arm per-play `choicesByPlay` move targets (audit mode).
    #[inline(always)]
    fn on_play_input(&mut self, _turn: i32, _ordinal: usize) {}

    /// Swap `hold_release_targets` into `move_targets` before draining turn-start pending hand arrivals.
    #[inline(always)]
    fn swap_in_hold_release_targets(&mut self) -> Self::SavedTargets {
        unreachable!("only called when S::HAS_MOVE_TARGETS")
    }

    #[inline(always)]
    fn restore_move_targets(&mut self, _saved: Self::SavedTargets) {}

    /// True if `move_targets` is `Some(...)` (even if empty).
    #[inline(always)]
    fn move_targets_present(&self) -> bool {
        false
    }

    #[inline(always)]
    fn move_targets_len(&self) -> usize {
        0
    }

    #[inline(always)]
    fn move_target_at(&self, _index: usize) -> (&str, i32) {
        ("", 0)
    }

    #[inline(always)]
    fn consume_move_targets(&mut self, _n: usize) {}

    /// Select candidate indices from `cands` for a `pickRangeType = Select` effect.
    #[inline(always)]
    fn select_indexes(
        &mut self,
        _cands: &[SelectCand],
        _min: i32,
        _max: i32,
        _meta: SelectMeta,
        _form_ids: &[Arc<str>],
    ) -> Result<SelectOutcome, FastErr> {
        Ok(SelectOutcome::Fallthrough)
    }

    /// Consume a non-Select history action (`1=UseHand, 2=UseDrink, 3=TurnEnd`).
    #[inline(always)]
    fn consume_command_history(&mut self, _expected: i32) -> Result<(), FastErr> {
        Ok(())
    }

    /// Verify all caller-supplied choices were consumed after a command completes.
    #[inline(always)]
    fn verify_choices(&mut self) -> Result<(), FastErr> {
        Ok(())
    }

    #[inline(always)]
    fn take_error(&mut self) -> Option<String> {
        None
    }
}

/// Hosted transfers prefer higher upgrades. Ties appear to follow newest
/// generated card first, then initial loadout order, even for trouble cards.
/// Fill all available slots even when the last choice is a trouble card.
/// Keep menu order within the chosen subset. The next screen can still
/// invalidate the forecast, especially on ties between generated copies.
pub fn pick_auto_deck_hold(
    cands: &[SelectCand],
    _min_u: usize,
    max_u: usize,
    init_len: usize,
) -> Vec<usize> {
    if max_u == 0 || cands.is_empty() {
        return Vec::new();
    }
    if cands.len() == max_u {
        return (0..max_u).collect();
    }
    let mut order: Vec<usize> = (0..cands.len()).collect();
    order.sort_by_key(|&i| {
        let c = cands[i];
        let is_init = (c.handle as usize) < init_len;
        let order = if is_init { c.handle } else { u16::MAX - c.handle };
        (std::cmp::Reverse(c.up), is_init, order)
    });
    order.truncate(max_u);
    order.sort_unstable();
    order
}

/// Is an otherwise valid ordered subset in a truncated public Select menu?
/// LocalJudge lists larger subsets first, lexicographically within a size.
/// Count only enough preceding combinations to decide whether the limit is
/// reached. A zero limit leaves native and hosted protocols unrestricted.
pub fn in_menu(n: usize, hi: usize, picks: &[usize], limit: u16) -> bool {
    menu_admits(n, hi, picks.iter().copied(), limit)
}

pub(super) fn menu_admits(n: usize, hi: usize, picks: impl ExactSizeIterator<Item = usize>, limit: u16) -> bool {
    if limit == 0 { return true; }
    let len = picks.len();
    if len > hi || hi > n { return false; }
    let mut remaining = u64::from(limit);
    let mut skip = |size: usize, take: usize| {
        // SimCore has u16 card handles. Stop while the accumulator still
        // fits in u16, before multiplication by the next pool length.
        let mut count = 1_u64;
        for j in 1..=take.min(size - take) {
            count = count.saturating_mul((size - j + 1) as u64) / j as u64;
            if count >= remaining { return false; }
        }
        if count >= remaining { return false; }
        remaining -= count;
        true
    };
    for k in (len+1..=hi).rev() {
        if !skip(n, k) { return false; }
    }
    let mut start = 0;
    for (j, i) in picks.enumerate() {
        if i < start || i >= n || n - i < len - j { return false; }
        for earlier in start..i {
            if !skip(n - earlier - 1, len - j - 1) { return false; }
        }
        start = i + 1;
    }
    true
}


fn validate_choice(
    choice: &[usize],
    pool_len: usize,
    min_count: usize,
    max_count: usize,
    ordinal: usize,
) -> Result<(), String> {
    if choice.len() < min_count
        || choice.len() > max_count
        || choice
            .iter()
            .enumerate()
            .any(|(i, k)| *k >= pool_len || choice[..i].contains(k))
    {
        return Err(format!(
            "invalid Select {ordinal}: {choice:?}, {min_count}..={max_count} of {pool_len}"
        ));
    }
    Ok(())
}

// ============================================================================
// 1. AutoSelect (ZST, zero-cost default for FastEngine / GNRPA)
// ============================================================================

#[derive(Clone, Copy, Default, Debug)]
pub struct AutoSelect;

impl SelectDriver for AutoSelect {
    const HAS_HOOK: bool = false;
    const HAS_MOVE_TARGETS: bool = false;
    type SavedTargets = ();

    #[inline(always)]
    fn swap_in_hold_release_targets(&mut self) -> () {}
}

// ============================================================================
// 2. HistoryReplaySelect (native audit replay)
// ============================================================================

/// Opaque saved move-targets token for `HistoryReplaySelect`.
#[derive(Clone, Default)]
pub struct SavedMoveTargets(pub(crate) Option<MoveTargets>);

#[derive(Clone, Default)]
pub struct HistoryReplaySelect {
    pub(crate) history_actions: History,
    pub history_cursor: i32,
    pub history_ended: bool,
    pub(crate) choices_by_play: ChoicesByPlay,
    pub(crate) move_targets: Option<MoveTargets>,
    pub(crate) hold_release_targets: Option<MoveTargets>,
    pub(crate) explicit: ExplicitQueueSelect,
    pub last_error: Option<String>,
}

impl HistoryReplaySelect {
    pub fn set_history_actions_cell(&mut self, v: &Cell) {
        self.history_actions = History::capture(v);
    }

    pub fn set_choices_by_play_cell(&mut self, v: &Cell) {
        self.choices_by_play = ChoicesByPlay::capture(v);
    }

    pub fn set_move_targets_cell(&mut self, v: &Cell) {
        self.move_targets = MoveTargets::capture(v);
    }

    pub fn set_hold_release_targets_cell(&mut self, v: &Cell) {
        self.hold_release_targets = MoveTargets::capture(v);
    }

    pub fn recorded(&self) -> bool {
        self.history_actions.recorded()
    }

    pub fn consume_history(&mut self, expected: i32) -> Result<&[usize], String> {
        let cursor = self.history_cursor as usize;
        let row = self.history_actions.get_row(cursor);
        if !self.history_ended {
            if let Some((Some(n), indexes)) = row {
                if n == i64::from(expected) {
                    self.history_cursor = self.history_cursor.wrapping_add(1);
                    return Ok(indexes);
                }
            }
        }
        self.history_ended = true;
        if expected == 4 {
            return Ok(&[]);
        }
        let actual = self.history_actions.tag_display(cursor);
        Err(format!(
            "native replay action {cursor}: expected {expected}, got {actual}"
        ))
    }
}

impl SelectDriver for HistoryReplaySelect {
    const HAS_HOOK: bool = true;
    const HAS_MOVE_TARGETS: bool = true;
    type SavedTargets = SavedMoveTargets;

    fn init_opening(&mut self, opts: &Cell) {
        self.history_actions = History::capture(&opts["historyActions"]);
        self.history_cursor = crate::n(&opts["historyCursor"]);
        self.choices_by_play = ChoicesByPlay::capture(&opts["choicesByPlay"]);
        self.move_targets = MoveTargets::capture(&opts["moveTargets"]);
        self.hold_release_targets = MoveTargets::capture(&opts["holdReleaseTargets"]);
    }

    #[inline(always)]
    fn has_active_hook(&self) -> bool {
        self.recorded() || self.explicit.has_active_hook()
    }

    #[inline(always)]
    fn is_recorded_history(&self) -> bool {
        self.history_actions.recorded()
    }

    fn native_history_cursor(&self) -> Option<i32> {
        Some(self.history_cursor)
    }

    #[inline]
    fn on_play_input(&mut self, turn: i32, ordinal: usize) {
        if self.choices_by_play.enabled() {
            self.move_targets = self.choices_by_play.targets(turn, ordinal);
        }
    }

    #[inline]
    fn swap_in_hold_release_targets(&mut self) -> SavedMoveTargets {
        let saved = self.move_targets.take();
        self.move_targets = self.hold_release_targets.clone();
        SavedMoveTargets(saved)
    }

    #[inline]
    fn restore_move_targets(&mut self, saved: SavedMoveTargets) {
        self.move_targets = saved.0;
    }

    #[inline(always)]
    fn move_targets_present(&self) -> bool {
        self.move_targets.is_some()
    }

    #[inline(always)]
    fn move_targets_len(&self) -> usize {
        self.move_targets
            .as_ref()
            .map_or(0, |m| m.as_slice().len())
    }

    #[inline(always)]
    fn move_target_at(&self, index: usize) -> (&str, i32) {
        let mt = &self.move_targets.as_ref().unwrap().as_slice()[index];
        (mt.id.as_ref(), mt.subscription)
    }

    #[inline(always)]
    fn consume_move_targets(&mut self, n: usize) {
        if let Some(mt) = self.move_targets.as_mut() {
            mt.consume(n);
        }
    }

    fn select_indexes(
        &mut self,
        cands: &[SelectCand],
        min: i32,
        max: i32,
        meta: SelectMeta,
        form_ids: &[Arc<str>],
    ) -> Result<SelectOutcome, FastErr> {
        if !self.history_actions.recorded() {
            return self.explicit.select_indexes(cands, min, max, meta, form_ids);
        }
        let ordinal = self.history_cursor as usize;
        let choice = match self.consume_history(4) {
            Ok(c) => c.to_vec(),
            Err(e) => {
                self.last_error = Some(e);
                return Err(FastErr::HistoryMismatch);
            }
        };
        if let Err(e) = validate_choice(&choice, cands.len(), 0, cands.len(), ordinal) {
            self.last_error = Some(e);
            return Err(FastErr::InvalidSelect);
        }
        let mut sorted = choice;
        sorted.sort_unstable();
        Ok(SelectOutcome::Picked(sorted))
    }

    fn consume_command_history(&mut self, expected: i32) -> Result<(), FastErr> {
        if !self.history_actions.recorded() {
            return Ok(());
        }
        match self.consume_history(expected) {
            Ok(_) => Ok(()),
            Err(e) => {
                self.last_error = Some(e);
                Err(FastErr::HistoryMismatch)
            }
        }
    }

    fn verify_choices(&mut self) -> Result<(), FastErr> {
        // A nonempty caller queue remains unused if authoritative native history
        // supplied all the picks.
        self.explicit.verify_choices()
    }

    fn take_error(&mut self) -> Option<String> {
        self.last_error.take().or_else(|| self.explicit.take_error())
    }
}

// ============================================================================
// 3. ExplicitQueueSelect (strict caller-supplied Select validation & tests)
// ============================================================================

#[derive(Clone, Default, Debug)]
pub struct ExplicitQueueSelect {
    pub choices: Option<Vec<Vec<usize>>>,
    pub cursor: usize,
    pub auto_deck_hold_init_len: Option<usize>,
    pub verify_hosted_hold: bool,
    pub last_error: Option<String>,
    pending: Option<PendingPrompt>,
}

impl ExplicitQueueSelect {
    /// Enumerate all interpretations of a missing single answer without
    /// projecting the candidate faces to JSON. Excludes follow-up prompts.
    pub fn pending_single_count(&self) -> Option<usize> {
        let p = self.pending.as_ref()?;
        (p.ordinal == 0 && p.min == 1 && p.max == 1).then_some(p.cards.len())
    }

    pub fn new(choices: Vec<Vec<usize>>) -> Self {
        Self {
            choices: Some(choices),
            cursor: 0,
            auto_deck_hold_init_len: None,
            verify_hosted_hold: false,
            last_error: None,
            pending: None,
        }
    }

    pub fn set_choices(&mut self, choices: Vec<Vec<usize>>) {
        self.choices = Some(choices);
        self.cursor = 0;
        self.last_error = None;
        self.pending = None;
    }
}

impl SelectDriver for ExplicitQueueSelect {
    const HAS_HOOK: bool = true;
    const HAS_MOVE_TARGETS: bool = false;
    type SavedTargets = ();

    #[inline(always)]
    fn has_active_hook(&self) -> bool {
        self.choices.is_some()
    }

    #[inline(always)]
    fn swap_in_hold_release_targets(&mut self) -> () {}

    fn select_indexes(
        &mut self,
        cands: &[SelectCand],
        min: i32,
        max: i32,
        meta: SelectMeta,
        form_ids: &[Arc<str>],
    ) -> Result<SelectOutcome, FastErr> {
        let Some(choices) = self.choices.as_ref() else {
            return Ok(SelectOutcome::Fallthrough);
        };
        let max_count = (max.max(0) as usize).min(cands.len());
        let min_count = (min.max(0) as usize).min(max_count);
        let ordinal = self.cursor;
        let Some(choice) = choices.get(self.cursor) else {
            if !self.verify_hosted_hold {
                if let Some(init_len) = self.auto_deck_hold_init_len.filter(|_| meta.hosted_ranked()) {
                    let pick = pick_auto_deck_hold(cands, min_count, max_count, init_len);
                    if let Err(e) = validate_choice(&pick, cands.len(), min_count, max_count, ordinal) {
                        self.last_error = Some(e);
                        return Err(FastErr::InvalidSelect);
                    }
                    return Ok(SelectOutcome::Picked(pick));
                }
            }
            self.pending = Some(PendingPrompt::capture(ordinal, min, max, cands, form_ids));
            return Err(FastErr::SelectRequired);
        };
        if let Err(e) = validate_choice(choice, cands.len(), min_count, max_count, ordinal) {
            self.last_error = Some(e);
            return Err(FastErr::InvalidSelect);
        }
        let mut sorted = choice.clone();
        sorted.sort_unstable();
        if self.verify_hosted_hold {
            if let Some(init_len) = self.auto_deck_hold_init_len.filter(|_| meta.hosted_ranked()) {
                let expected = pick_auto_deck_hold(cands, min_count, max_count, init_len);
                if sorted != expected {
                    self.last_error = Some(format!(
                        "stale hosted deck Select {ordinal}: got {sorted:?}, expected {expected:?}"
                    ));
                    return Err(FastErr::InvalidSelect);
                }
            }
        }
        self.cursor += 1;
        Ok(SelectOutcome::Picked(sorted))
    }

    fn verify_choices(&mut self) -> Result<(), FastErr> {
        if let Some(choices) = self.choices.take() {
            if self.cursor != choices.len() {
                self.last_error = Some(format!("used {}/{} Selects", self.cursor, choices.len()));
                return Err(FastErr::InvalidSelect);
            }
        }
        Ok(())
    }

    fn take_error(&mut self) -> Option<String> {
        self.last_error.take().or_else(|| self.pending.take().map(PendingPrompt::format_forms))
    }
}

// ============================================================================
// 4. LiveSamplingSelect (policy-guided rollout sampling; wired in Phase 3)
// ============================================================================

/// Function pointer signature for custom live Select sampling.
pub type LiveSelectFn = fn(
    ctx: *mut (),
    cands: &[SelectCand],
    min: usize,
    max: usize,
    meta: SelectMeta,
    auto_deck_hold_init_len: Option<usize>,
) -> Vec<usize>;

#[derive(Clone, Copy)]
pub struct LiveSamplingSelect {
    pub active: bool,
    pub select_fired: bool,
    pub auto_deck_hold_init_len: Option<usize>,
    pub sampler: Option<LiveSelectFn>,
    pub ctx: *mut (),
}

unsafe impl Send for LiveSamplingSelect {}
unsafe impl Sync for LiveSamplingSelect {}

impl Default for LiveSamplingSelect {
    fn default() -> Self {
        Self {
            active: false,
            select_fired: false,
            auto_deck_hold_init_len: None,
            sampler: None,
            ctx: std::ptr::null_mut(),
        }
    }
}

impl SelectDriver for LiveSamplingSelect {
    const HAS_HOOK: bool = true;
    const HAS_MOVE_TARGETS: bool = false;
    type SavedTargets = ();

    #[inline(always)]
    fn has_active_hook(&self) -> bool {
        self.active
    }

    #[inline(always)]
    fn swap_in_hold_release_targets(&mut self) -> () {}

    fn select_indexes(
        &mut self,
        cands: &[SelectCand],
        min: i32,
        max: i32,
        meta: SelectMeta,
        _form_ids: &[Arc<str>],
    ) -> Result<SelectOutcome, FastErr> {
        if !self.active {
            return Ok(SelectOutcome::Fallthrough);
        }
        self.select_fired = true;
        let max_count = (max.max(0) as usize).min(cands.len());
        let min_count = (min.max(0) as usize).min(max_count);
        let mut choice = if let Some(f) = self.sampler {
            f(self.ctx, cands, min_count, max_count, meta, self.auto_deck_hold_init_len)
        } else if let Some(init_len) = self.auto_deck_hold_init_len.filter(|_| meta.hosted_ranked()) {
            pick_auto_deck_hold(cands, min_count, max_count, init_len)
        } else {
            (0..max_count).collect()
        };
        if validate_choice(&choice, cands.len(), min_count, max_count, 0).is_err() {
            return Err(FastErr::InvalidSelect);
        }
        choice.sort_unstable();
        Ok(SelectOutcome::Picked(choice))
    }
}

// ============================================================================
// 5. EndgameCaptureSelect (exact DFS branching; wired in Phase 3)
// ============================================================================

#[derive(Clone, Default, Debug)]
pub struct EndgameCaptureSelect {
    pub choices: Vec<Vec<usize>>,
    pub cursor: usize,
    pub armed: bool,
    pub(crate) used_rng: bool,
    pub captured: Option<CapturedSelect>,
    pub auto_deck_hold_init_len: Option<usize>,
}

impl EndgameCaptureSelect {
    pub fn new(auto_deck_hold_init_len: Option<usize>) -> Self {
        Self {
            choices: Vec::new(),
            cursor: 0,
            armed: false,
            used_rng: false,
            captured: None,
            auto_deck_hold_init_len,
        }
    }

    pub fn arm(&mut self, choices: Vec<Vec<usize>>) {
        self.choices = choices;
        self.cursor = 0;
        self.armed = true;
        self.captured = None;
    }

    /// Arm from a borrowed slice, reusing `self.choices` capacity (zero heap allocation when `choices.is_empty()`!).
    #[inline]
    pub fn arm_slice(&mut self, choices: &[Vec<usize>]) {
        self.choices.clear();
        for c in choices {
            self.choices.push(c.clone());
        }
        self.cursor = 0;
        self.armed = true;
        self.captured = None;
    }

    #[inline]
    pub fn disarm(&mut self) {
        self.armed = false;
        self.cursor = 0;
        self.captured = None;
    }

    #[inline]
    pub fn take_captured(&mut self) -> Option<CapturedSelect> {
        self.captured.take()
    }
}

impl SelectDriver for EndgameCaptureSelect {
    const HAS_HOOK: bool = true;
    const HAS_MOVE_TARGETS: bool = false;
    type SavedTargets = ();

    #[inline(always)]
    fn on_rng_draw(&mut self) {
        self.used_rng = true;
    }

    #[inline(always)]
    fn has_active_hook(&self) -> bool {
        self.armed
    }

    #[inline(always)]
    fn swap_in_hold_release_targets(&mut self) -> () {}

    fn select_indexes(
        &mut self,
        cands: &[SelectCand],
        min: i32,
        max: i32,
        meta: SelectMeta,
        _form_ids: &[Arc<str>],
    ) -> Result<SelectOutcome, FastErr> {
        if !self.armed {
            return Ok(SelectOutcome::Fallthrough);
        }
        let max_count = (max.max(0) as usize).min(cands.len());
        let min_count = (min.max(0) as usize).min(max_count);
        if let Some(choice) = self.choices.get(self.cursor) {
            if validate_choice(choice, cands.len(), min_count, max_count, self.cursor).is_err() {
                return Err(FastErr::InvalidSelect);
            }
            let mut sorted = choice.clone();
            sorted.sort_unstable();
            self.cursor += 1;
            return Ok(SelectOutcome::Picked(sorted));
        }
        self.captured = Some(
            if let Some(init_len) = self.auto_deck_hold_init_len.filter(|_| meta.hosted_ranked()) {
                CapturedSelect::Fixed(pick_auto_deck_hold(cands, min_count, max_count, init_len))
            } else {
                CapturedSelect::Menu {
                    len: cands.len(),
                    min: min_count,
                    max: max_count,
                }
            },
        );
        Err(FastErr::SelectRequired)
    }

    fn verify_choices(&mut self) -> Result<(), FastErr> {
        if self.armed && self.cursor != self.choices.len() {
            return Err(FastErr::InvalidSelect);
        }
        Ok(())
    }
}

// ============================================================================
// 6. WireSelectMode (single cold enum driver for Engine / wire sessions)
// ============================================================================

/// Select facts from a completed silent hosted command.
#[derive(Clone, Copy, Default, Debug)]
pub struct HostedPicks {
    pub ranked_hold: bool,
    pub ranked_tutor: bool,
    pub forced: bool,
    pub prompts: usize,
    /// The entire issued transcript agreed with independently chosen answers.
    pub matched_issued: bool,
}

/// Silent hosted replay driver for [`crate::Engine::replay_hosted_command`].
#[derive(Clone, Default, Debug)]
pub struct SilentHostedSelect {
    pub deck_len: usize,
    pub remaining: Option<Vec<Vec<usize>>>,
    pub rem_cursor: usize,
    pub facts: HostedPicks,
    pub(crate) audit_hand: bool,
    pub last_error: Option<String>,
    pending: Option<PendingPrompt>,
}

impl SilentHostedSelect {
    pub fn new(deck_len: usize, issued: Option<Vec<Vec<usize>>>) -> Self {
        Self {
            deck_len,
            remaining: issued,
            rem_cursor: 0,
            facts: HostedPicks::default(),
            audit_hand: false,
            last_error: None,
            pending: None,
        }
    }

    pub fn finish_facts(&self) -> HostedPicks {
        let matched = self.facts.prompts != 0
            && self
                .remaining
                .as_ref()
                .is_some_and(|v| self.rem_cursor == v.len());
        HostedPicks {
            matched_issued: matched,
            ..self.facts
        }
    }
}

/// Cold enum-dispatched `SelectDriver` for `Engine` / wire sessions.
/// Keeps `SimCore<AuditObserver, WireSelectMode>` to a single cold monomorphization.
#[derive(Clone, Default)]
pub enum WireSelectMode {
    #[default]
    Auto,
    History(HistoryReplaySelect),
    Explicit(ExplicitQueueSelect),
    SilentHosted(SilentHostedSelect),
}

impl WireSelectMode {
    pub(crate) fn take_pending_prompt(&mut self) -> Option<PendingPrompt> {
        match self {
            Self::Auto => None,
            Self::Explicit(e) => e.pending.take(),
            Self::History(h) => h.explicit.pending.take(),
            Self::SilentHosted(sh) => sh.pending.take(),
        }
    }

    pub fn as_history_mut(&mut self) -> &mut HistoryReplaySelect {
        if !matches!(self, Self::History(_)) {
            *self = Self::History(HistoryReplaySelect::default());
        }
        match self {
            Self::History(h) => h,
            _ => unreachable!(),
        }
    }

    pub fn as_history(&self) -> Option<&HistoryReplaySelect> {
        match self {
            Self::History(h) => Some(h),
            _ => None,
        }
    }
}

impl SelectDriver for WireSelectMode {
    const HAS_HOOK: bool = true;
    const HAS_MOVE_TARGETS: bool = true;
    type SavedTargets = SavedMoveTargets;

    fn init_opening(&mut self, opts: &Cell) {
        let has_hist = !opts["historyActions"].is_null()
            || !opts["choicesByPlay"].is_null()
            || !opts["moveTargets"].is_null()
            || !opts["holdReleaseTargets"].is_null();
        if has_hist {
            let mut h = HistoryReplaySelect::default();
            h.init_opening(opts);
            *self = Self::History(h);
        }
    }

    #[inline]
    fn has_active_hook(&self) -> bool {
        match self {
            Self::Auto => false,
            Self::History(h) => h.has_active_hook(),
            Self::Explicit(e) => e.has_active_hook(),
            Self::SilentHosted(_) => true,
        }
    }

    #[inline]
    fn is_recorded_history(&self) -> bool {
        match self {
            Self::History(h) => h.is_recorded_history(),
            _ => false,
        }
    }

    fn native_history_cursor(&self) -> Option<i32> {
        self.as_history().map(|h| h.history_cursor)
    }

    #[inline]
    fn on_play_input(&mut self, turn: i32, ordinal: usize) {
        if let Self::History(h) = self {
            h.on_play_input(turn, ordinal);
        }
    }

    #[inline]
    fn swap_in_hold_release_targets(&mut self) -> SavedMoveTargets {
        match self {
            Self::History(h) => h.swap_in_hold_release_targets(),
            _ => SavedMoveTargets(None),
        }
    }

    #[inline]
    fn restore_move_targets(&mut self, saved: SavedMoveTargets) {
        if let Self::History(h) = self {
            h.restore_move_targets(saved);
        }
    }

    #[inline]
    fn move_targets_present(&self) -> bool {
        match self {
            Self::History(h) => h.move_targets_present(),
            _ => false,
        }
    }

    #[inline]
    fn move_targets_len(&self) -> usize {
        match self {
            Self::History(h) => h.move_targets_len(),
            _ => 0,
        }
    }

    #[inline]
    fn move_target_at(&self, index: usize) -> (&str, i32) {
        match self {
            Self::History(h) => h.move_target_at(index),
            _ => ("", 0),
        }
    }

    #[inline]
    fn consume_move_targets(&mut self, n: usize) {
        if let Self::History(h) = self {
            h.consume_move_targets(n);
        }
    }

    fn select_indexes(
        &mut self,
        cands: &[SelectCand],
        min: i32,
        max: i32,
        meta: SelectMeta,
        form_ids: &[Arc<str>],
    ) -> Result<SelectOutcome, FastErr> {
        match self {
            Self::Auto => Ok(SelectOutcome::Fallthrough),
            Self::History(h) => h.select_indexes(cands, min, max, meta, form_ids),
            Self::Explicit(e) => e.select_indexes(cands, min, max, meta, form_ids),
            Self::SilentHosted(sh) => {
                let hi = (max.max(0) as usize).min(cands.len());
                let lo = (min.max(0) as usize).min(hi);
                let fixed: Option<&[usize]> = if hi == 0 {
                    Some(&[])
                } else if lo == 1 && cands.len() == 1 {
                    Some(&[0])
                } else {
                    None
                };
                let pick = if let Some(answer) = fixed {
                    sh.facts.forced = true;
                    answer.to_vec()
                } else if meta.hosted_ranked() && !(sh.audit_hand && (meta.is_hand_hold || meta.is_deck_tutor)) {
                    sh.facts.ranked_hold |= meta.is_deck_hold || meta.is_hand_hold;
                    sh.facts.ranked_tutor |= meta.is_deck_tutor;
                    pick_auto_deck_hold(cands, lo, hi, sh.deck_len)
                } else {
                    sh.pending = Some(PendingPrompt::capture(sh.facts.prompts, min, max, cands, form_ids));
                    return Err(FastErr::SelectRequired);
                };
                sh.facts.prompts += 1;
                if let Some(ref rem) = sh.remaining {
                    if rem.get(sh.rem_cursor).map(Vec::as_slice) != Some(pick.as_slice()) {
                        sh.remaining = None;
                    } else {
                        sh.rem_cursor += 1;
                    }
                }
                Ok(SelectOutcome::Picked(pick))
            }
        }
    }

    fn consume_command_history(&mut self, expected: i32) -> Result<(), FastErr> {
        match self {
            Self::History(h) => h.consume_command_history(expected),
            _ => Ok(()),
        }
    }

    fn verify_choices(&mut self) -> Result<(), FastErr> {
        match self {
            Self::Explicit(e) => e.verify_choices(),
            Self::History(h) => h.verify_choices(),
            _ => Ok(()),
        }
    }

    fn take_error(&mut self) -> Option<String> {
        match self {
            Self::Auto => None,
            Self::History(h) => h.take_error(),
            Self::Explicit(e) => e.take_error(),
            Self::SilentHosted(sh) => sh.last_error.take().or_else(|| sh.pending.take().map(PendingPrompt::format_forms)),
        }
    }
}
