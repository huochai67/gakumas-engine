//! Cold-path overflow storage for `FastEngine` / `SimCore`.
//!
//! 99.99% of normal games keep `FastEngine::overflow == None` (zero heap allocation,
//! L1-resident `FastState` <= 7 KiB). Whenever any inline capacity is exceeded (e.g.
//! >64 cards, `handLimit > 16`, >48 layers/enchants, >16 scheduled timers/queues,
//! >8 drinks, `future_deck`, runtime dynamic `EffectAdd`/`EffectChange`, or unmodeled
//! rule logs), execution seamlessly spills into `OverflowState` without rejecting or
//! truncating the board.
use super::master::{FastCustomRule, NONE16};
use super::state::{FastCard, FastDrink, FastEnchant, FastLayer, FastSched};

#[derive(Clone, Default)]
pub(crate) struct OverflowPools {
    pub hand: Vec<u16>,
    pub hold: Vec<u16>,
    pub deck: Vec<u16>,
    pub grave: Vec<u16>,
    pub lost: Vec<u16>,
}

#[derive(Clone)]
pub(crate) struct OverflowState {
    /// Cards with handle >= `MAX_CARDS` (index `c - MAX_CARDS`).
    pub extra_cards: Vec<FastCard>,
    /// When `Some`, ALL 5 pools live here as the single source of truth (handles are `u16`).
    pub pools: Option<OverflowPools>,
    /// Status layers beyond `MAX_LAYERS` (48).
    pub extra_layers: Vec<FastLayer>,
    /// Enchantments beyond `MAX_ENCHANTS` (48).
    pub extra_enchants: Vec<FastEnchant>,
    /// Full `u16` owner card handle for enchants whose owner >= 254 (`(enchant_idx, card_handle)`).
    pub enchant_owners_ov: Vec<(usize, u16)>,
    /// Bitmask of `PhaseKind` values present in `extra_enchants`.
    pub extra_phase_present: u32,
    /// Scheduled timers beyond `MAX_SCHED` (16).
    pub extra_sched: Vec<FastSched>,
    /// Drinks beyond `MAX_DRINKS` (8).
    pub extra_drinks: Vec<FastDrink>,
    /// Gimmick state beyond index 16.
    pub extra_gimmick_uses: Vec<i8>,
    pub extra_gimmick_done: Vec<bool>,
    pub extra_gimmick_turn_fired: Vec<bool>,
    /// Layered `future_deck` draw piles (each sub-deck is shuffled on refill when `deck` empties).
    pub future_deck: Vec<Vec<u16>>,
    /// Per-physical-card costs rolled at turn start, only allocated for Panic.
    pub panic_costs: Vec<(u16, i32)>,
    /// Overflow transient queues.
    pub extra_phase_queue: Vec<u16>,
    pub extra_pending_arrivals: Vec<u16>,
    pub extra_deferred_after: Vec<(u16, u16)>,
    pub extra_force_plays: Vec<(u16, u8)>,
    pub extra_pending_grows: Vec<(u16, u16, bool)>,
    /// Runtime dynamic play rules added via `ExamAddGrowEffect` (`EffectAdd`/`EffectChange`/`PlayEffectTriggerChange`).
    pub dyn_play_rules: Vec<(u16, FastCustomRule)>,
    /// Runtime dynamic search grow IDs added to a card handle (`(card_handle, grow_idx)`).
    pub dyn_search_grows: Vec<(u16, u16)>,
    /// Post-root payout grows (`*Reduce` kinds that `Engine` executes in `apply_grow_modifier` after root effects).
    pub post_play_grows: Vec<(u16, u16)>,
    /// Static search grow spans for cards when `grown_slot >= 255` (`(card_handle, start, len)`).
    pub grown_slot_ov: Vec<(u16, u32, u16)>,
    /// Extended `u16` transient card handles when handle >= 254 (`NONE16` when unused).
    pub playing_ov: u16,
    pub last_played_ov: u16,
    pub effect_source_ov: u16,
    /// Unmodeled rule messages recorded during execution (strict mode returns error, non-strict continues).
    pub unmodeled: Vec<String>,
}

impl Default for OverflowState {
    fn default() -> Self {
        Self {
            extra_cards: Vec::new(),
            pools: None,
            extra_layers: Vec::new(),
            extra_enchants: Vec::new(),
            enchant_owners_ov: Vec::new(),
            extra_phase_present: 0,
            extra_sched: Vec::new(),
            extra_drinks: Vec::new(),
            extra_gimmick_uses: Vec::new(),
            extra_gimmick_done: Vec::new(),
            extra_gimmick_turn_fired: Vec::new(),
            future_deck: Vec::new(),
            panic_costs: Vec::new(),
            extra_phase_queue: Vec::new(),
            extra_pending_arrivals: Vec::new(),
            extra_deferred_after: Vec::new(),
            extra_force_plays: Vec::new(),
            extra_pending_grows: Vec::new(),
            dyn_play_rules: Vec::new(),
            dyn_search_grows: Vec::new(),
            post_play_grows: Vec::new(),
            grown_slot_ov: Vec::new(),
            playing_ov: NONE16,
            last_played_ov: NONE16,
            effect_source_ov: NONE16,
            unmodeled: Vec::new(),
        }
    }
}
