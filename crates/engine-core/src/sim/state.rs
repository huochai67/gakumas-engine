//! Compact, zero-allocation, flat `FastState` & `FastEngine` (~5 KB total, ~1.5 KB active copy).
use super::master::*;
use super::observer::{AuditCardSnap, AuditFrame, NoopObserver, SimObserver};
use super::overflow::{OverflowPools, OverflowState};
use super::select::{AutoSelect, SelectDriver};
use crate::enchant_state::{EffectBinding, EnchantEffect};
use crate::master::ClauseKind;
use crate::status::Kind as StatusKind;
use crate::{arr, b, n, s, Engine, Master};
use std::sync::Arc;

pub(crate) const MAX_CARDS: usize = 64;
pub(crate) const MAX_LAYERS: usize = 48;
pub(crate) const MAX_ENCHANTS: usize = 48;
pub(crate) const MAX_SCHED: usize = 16;
pub(crate) const MAX_DRINKS: usize = 8;

pub(crate) const CARD_HOLD_RELEASE: u8 = 1 << 0;
pub(crate) const CARD_UPGRADED: u8 = 1 << 1;
pub(crate) const CARD_ENCORE_REG: u8 = 1 << 2;
pub(crate) const CARD_HAS_SUPPORT: u8 = 1 << 3;
pub(crate) const CARD_HAS_CUSTOM_PLAYS: u8 = 1 << 4;
pub(crate) const CARD_HAS_CUST_MOD: u8 = 1 << 5;
pub(crate) const CARD_INITIAL_GROW: u8 = 1 << 6;
pub(crate) const CARD_HAS_SEARCH_GROW: u8 = 1 << 7;
pub(crate) const GROW_COUNT_MASK: u8 = 0x7F;
pub(crate) const GROW_CUSTOM_LESSON_UNAPPLIED: u8 = 0x80;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct FastCard {
    pub form_idx: u16,
    pub base_up: i8,      // -1 if unset
    pub up: i8,
    pub effect_levels: i8,
    pub cust_count: i8,
    pub move_used_turn: i8, // -1 if unused
    pub flags: u8,
    pub lesson_val_add: i16,
    pub lesson_hit_add: i8,
    // Permanent addedGrows affect payouts but never materialize as visible lesson fields.
    pub granted_lesson_value: i16,
    pub granted_lesson_hits: i8,
    pub intrinsic_lesson: u16,
    pub cost_custom_delta: i16,
    pub cost_pen_custom_reduce: i16,
    pub cost_stam_delta: i8, // negative = reduce, positive = add
    pub cost_pen_reduce: i8,
    pub cost_review_reduce: i8,
    pub cost_conc_reduce: i8,
    pub cost_aggr_reduce: i8,
    pub cost_good_reduce: i8,
    pub cost_excl_reduce: i8,
    pub cost_fpp_delta: i8,
    pub block_add: i16,
    pub review_add: i16,
    pub aggr_add: i16,
    pub conc_add: i16,
    pub fpp_add: i16,
    pub dep_block_add: i16,
    pub dep_review_add: i16,
    pub dep_aggr_add: i16,
    pub duration_profile: u32,
    pub play_trigger_override: u16,
    pub play_move_override: MovePos,
    pub custom_plays_start: u16,
    pub custom_plays_len: u8,
    pub support_len: u8,
    pub support_ids: [u8; 4],
    pub growth_enchant: u16, // NONE16 if none
    pub grown_slot: u8,      // index into FastRound::grown_cards, NONE8 if none
    pub added_grow_count: u8, // mirrors Card::added_grows().len() (fills 1B trailing padding)
}

impl Default for FastCard {
    fn default() -> Self {
        Self {
            form_idx: NONE16,
            base_up: -1,
            up: 0,
            effect_levels: 0,
            cust_count: 0,
            move_used_turn: -1,
            flags: 0,
            lesson_val_add: 0,
            lesson_hit_add: 0,
            granted_lesson_value: 0,
            granted_lesson_hits: 0,
            intrinsic_lesson: NONE16,
            cost_custom_delta: 0,
            cost_pen_custom_reduce: 0,
            cost_stam_delta: 0,
            cost_pen_reduce: 0,
            cost_review_reduce: 0,
            cost_conc_reduce: 0,
            cost_aggr_reduce: 0,
            cost_good_reduce: 0,
            cost_excl_reduce: 0,
            cost_fpp_delta: 0,
            block_add: 0,
            review_add: 0,
            aggr_add: 0,
            conc_add: 0,
            fpp_add: 0,
            dep_block_add: 0,
            dep_review_add: 0,
            dep_aggr_add: 0,
            duration_profile: 0,
            play_trigger_override: NONE16,
            play_move_override: MovePos::Default,
            custom_plays_start: 0,
            custom_plays_len: 0,
            support_len: 0,
            support_ids: [0; 4],
            growth_enchant: NONE16,
            grown_slot: NONE8,
            added_grow_count: 0,
        }
    }
}

pub(crate) const LAYER_TICK_ON_GRANT: u8 = 1 << 0; // turnStartGrant | itemGrant
pub(crate) const LAYER_USES_TRUTHY: u8 = 1 << 1;

#[derive(Clone, Copy, Default)]
pub(crate) struct FastLayer {
    pub kind: u8, // StatusKind as u8
    pub flags: u8,
    pub search_idx: u16,
    pub value: i32,
    pub turns: i16,
    pub grant_turn: i16,
    pub uses: i16,
    pub used: i16,
}

pub(crate) const ENC_FROM_ITEM: u8 = 1 << 0;
pub(crate) const ENC_FROM_DRINK: u8 = 1 << 1;
pub(crate) const ENC_ENCORE: u8 = 1 << 2;
pub(crate) const ENC_PENDING: u8 = 1 << 3;
pub(crate) const ENC_IS_OPENING: u8 = 1 << 4; // def_idx indexes FastRound::opening_enchants instead of FastMaster::enchants
pub(crate) const ENC_CARD_PROVIDED: u8 = 1 << 5;
pub(crate) const ENC_DEAD: u8 = 1 << 6;

#[derive(Clone, Copy)]
pub(crate) struct FastEnchant {
    pub def_idx: u16,
    pub phase: u8,
    pub flags: u8,
    pub owner_card: u8, // NONE8 if none
    pub per_turn_limit: i8,
    pub charges: i16, // -1 = unlimited
    pub count: i16,
    pub reg_turn: i16,
    pub fired_turn: i16,
    pub fired_this_turn: i8,
    pub count_turn: i8,      // -1 if unset
    pub last_start_turn: i8, // -1 if unset
    pub expires_turn: i16,   // i16::MAX if never
    pub fire_turns_mask: u32, // 0 = all turns allowed
}

impl Default for FastEnchant {
    fn default() -> Self {
        Self {
            def_idx: NONE16,
            phase: PhaseKind::Other as u8,
            flags: ENC_DEAD,
            owner_card: NONE8,
            per_turn_limit: 0,
            charges: -1,
            count: 0,
            reg_turn: 0,
            fired_turn: -1,
            fired_this_turn: 0,
            count_turn: -1,
            last_start_turn: -1,
            expires_turn: i16::MAX,
            fire_turns_mask: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct FastSched {
    pub at_turn: i32,
    pub phase: u8, // 0=turnStart, 1=turnEnd
    pub src: u8,   // same encoding as scheduled_src
    pub effect_idx: u16,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct FastDrink {
    pub uses: i32,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct FastGate {
    pub stance_ty: i8,
    pub stance_step: i8,
    pub block: i32,
    pub stamina: i32,
    pub review: i32,
    pub concentration: i32,
    pub enthusiastic: i32,
    pub full_power_point: i32,
    pub parameter_buff: i32,
    pub parameter_buff_per_turn: i32,
}

/// Flat, zero-heap simulation state. All hot gauges live directly in scalars;
/// timed/multi-layer buffs live in a tiny contiguous `[FastLayer; 48]` buffer.
#[repr(C)]
#[derive(Clone)]
pub(crate) struct FastState {
    // --- Core scalars ---
    pub turn: i32,
    pub limit_turn: i32,
    pub limit_border: i32,
    pub play_count: i32,
    pub play_per_turn: i32,
    pub draw_per_turn: i32,
    pub max_stamina: i32,
    pub stamina: i32,
    pub block: i32,
    pub judge_parameter: i32,
    pub turn_score: i32,
    pub full_power_point: i32,
    pub full_power_point_sum: i32,
    pub total_consume_stamina: i32,
    pub block_consumption_sum: i32,
    pub review_consumption_sum: i32,
    pub concentration_consumption_sum: i32,
    pub gimmick_enthusiastic: i32,
    pub gimmick_zeal: i32,
    pub base_plays_spent: i32,
    pub boundary_card_score: i32,
    pub rng: u32,
    pub stance_ty: i8,
    pub stance_step: i8,
    pub auto_end_turn: bool,
    pub unsupported: bool,
    pub strict_select_replay: bool,
    pub stance_counts: [i16; 6], // conc, pres, fp, overPres, total, cardDriven
    pub param: [i32; 3],
    pub score_by_attr: [i32; 3],
    pub played_len: u16,
    pub last_played_card: u8,
    pub n_drinks: u8,
    pub drinks: [FastDrink; MAX_DRINKS],

    // --- Direct scalar gauges (fast-path mirrors for zero-scan reads!) ---
    pub concentration: i32,
    pub review: i32,
    pub review_grant_turn: i16,
    pub aggressive: i32, // enthusiastic
    pub playable_add: i16,
    pub playable_add_tick: bool,
    pub playable_add_grant: i16,

    // --- Status presence bitmask (bit k = at least one layer of Kind k) ---
    pub layer_mask: u64,
    pub n_layers: u8,

    // --- Pools (inline byte arrays, card handle = u8) ---
    pub hand_len: u8,
    pub deck_len: u8,
    pub grave_len: u8,
    pub lost_len: u8,
    pub hold_len: u8,
    pub hand: [u8; 16],
    pub hold: [u8; 16],
    pub deck: [u8; MAX_CARDS],
    pub grave: [u8; MAX_CARDS],
    pub lost: [u8; MAX_CARDS],

    // --- Gimmicks & turn support tracking ---
    pub gimmick_done: u16,
    pub gimmick_turn_fired: u16,
    pub gimmick_uses: [i8; 16],
    pub turn_used_supports: u16,

    // --- Execution context flags & transient scratch ---
    pub active_enchant: u16, // NONE16 if none
    pub playing: u8,        // NONE8 if none
    pub effect_source_card: u8,
    pub deferred_aggressive: i32,
    pub batch_aggressive: i32,
    pub batch_depth: i8,
    pub defer_score_limit: bool,
    pub aggressive_pending: bool,
    pub in_aggressive_dispatch: bool,
    pub in_play_card: bool,
    pub in_turn_boundary: bool,
    pub in_turn_end: bool,
    pub in_turn_start: bool,
    pub in_turn_start_seq: bool,
    pub in_gimmick: bool,
    pub in_scheduled: bool,
    pub in_status_change: bool,
    pub using_drink: bool,
    pub auto_ended: bool,
    pub non_lesson_source: bool,
    pub effect_stamina_reduced: bool,
    pub resolving_play_triggers: bool,
    pub suppress_boundary_fp_exit: bool,
    pub turn_start_stance_trans: bool,
    pub scheduled_src: u8, // 0=none, 1=item, 2=gimmick, 3=drink, 4=card, 5=enchant
    pub turn_start_limit_turn: i16, // -1 if none
    pub fp_payout_paid_turn: i16,   // -1 if none
    pub pending_conc: i32,          // i32::MIN if none
    pub effect_stance_ty: i8,       // -1 if none
    pub effect_stance_step: i8,
    pub eg_block: i32,              // i32::MIN if none
    pub eg_conc: i32,
    pub eg_aggr: i32,
    pub eg_fpp: i32,
    pub eg_review: i32,
    pub pre_pay_stamina: i32,
    pub pending_arrivals_len: u8,
    pub pending_arrivals: [u8; 16],
    pub phase_queue_len: u8,
    pub phase_queue: [u8; MAX_ENCHANTS],
    pub deferred_after_len: u8,
    pub deferred_after: [(u8, u16); 16],
    pub force_play_len: u8,
    pub force_plays: [(u8, u8); 16], // (card, flags: bit0=free, bit1=cmd_owned)
    pub pending_grows_len: u8,
    pub pending_grows: [(u8, u16, bool); 16],

    // --- Enchant phase bitmasks & active counts ---
    pub phase_masks: [u64; PHASE_COUNT],
    pub watch_present: u8,
    pub n_enchants: u8,
    pub n_sched: u8,
    pub n_cards: u8,

    // --- Variable-length tails (copied only up to n_* in copy_active_from!) ---
    pub sched: [FastSched; MAX_SCHED],
    pub layers: [FastLayer; MAX_LAYERS],
    pub enchants: [FastEnchant; MAX_ENCHANTS],
    pub cards: [FastCard; MAX_CARDS],
}

impl FastState {
    /// Copies only active prefixes of the large tail arrays (~1.5 KB instead of ~6 KB)!
    #[inline]
    pub(crate) fn copy_active_from(&mut self, src: &Self) {
        // Copy fixed header up to `sched` in one contiguous memcpy!
        let header_bytes = std::mem::offset_of!(Self, sched);
        unsafe {
            std::ptr::copy_nonoverlapping(
                src as *const Self as *const u8,
                self as *mut Self as *mut u8,
                header_bytes,
            );
        }
        let ns = src.n_sched as usize;
        if ns > 0 {
            self.sched[..ns].copy_from_slice(&src.sched[..ns]);
        }
        let nl = src.n_layers as usize;
        if nl > 0 {
            self.layers[..nl].copy_from_slice(&src.layers[..nl]);
        }
        let ne = src.n_enchants as usize;
        if ne > 0 {
            self.enchants[..ne].copy_from_slice(&src.enchants[..ne]);
        }
        let nc = src.n_cards as usize;
        if nc > 0 {
            self.cards[..nc].copy_from_slice(&src.cards[..nc]);
        }
    }
}

/// High-speed compiled exam simulator backed by `FastMaster` + `FastRound` + flat `FastState`.
/// Parameterized by zero-cost `SimObserver` (`NoopObserver` / `AuditObserver`) and `SelectDriver`
/// (`AutoSelect` / `HistoryReplaySelect` / `ExplicitQueueSelect` / `LiveSamplingSelect` / `EndgameCaptureSelect`).
pub struct SimCore<O: SimObserver = NoopObserver, S: SelectDriver = AutoSelect> {
    pub(crate) master: Arc<Master>,
    pub(crate) fm: *const FastMaster,
    pub(crate) round: Arc<FastRound>,
    pub(crate) select_rec: *mut Vec<Vec<usize>>,
    pub(crate) overflow: Option<Box<OverflowState>>,
    pub(crate) observer: O,
    pub(crate) selector: S,
    pub(crate) st: FastState,
}

/// Zero-overhead bare-metal rollout/GNRPA engine (`NoopObserver` + `AutoSelect` — both ZST).
pub type FastEngine = SimCore<NoopObserver, AutoSelect>;

// SAFETY: `fm` points into `master`'s `OnceLock<FastMaster>` which is immutable and lives as long as `master: Arc<Master>`.
// `select_rec` is always null except for the duration of a single `&mut self` `step_recording_selects` call.
unsafe impl<O: SimObserver + Send, S: SelectDriver + Send> Send for SimCore<O, S> {}
unsafe impl<O: SimObserver + Sync, S: SelectDriver + Sync> Sync for SimCore<O, S> {}

impl<O: SimObserver, S: SelectDriver> Clone for SimCore<O, S> {
    #[inline]
    fn clone(&self) -> Self {
        self.fork_with(self.observer.clone(), self.selector.clone())
    }
}

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
    #[inline(always)]
    pub(crate) fn fm(&self) -> &FastMaster {
        unsafe { &*self.fm }
    }

    #[cold]
    #[inline(never)]
    fn reset_overflow_from(&mut self, src: &Self) {
        self.overflow = src.overflow.clone();
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn ensure_overflow(&mut self) -> &mut OverflowState {
        self.overflow.get_or_insert_with(|| Box::new(OverflowState::default()))
    }

    #[inline(always)]
    pub(crate) fn has_pool_overflow(&self) -> bool {
        self.overflow.as_deref().is_some_and(|o| o.pools.is_some())
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn promote_pools_to_overflow(&mut self) -> &mut OverflowPools {
        let hand_len = self.st.hand_len as usize;
        let hold_len = self.st.hold_len as usize;
        let deck_len = self.st.deck_len as usize;
        let grave_len = self.st.grave_len as usize;
        let lost_len = self.st.lost_len as usize;
        let hand_arr = self.st.hand;
        let hold_arr = self.st.hold;
        let deck_arr = self.st.deck;
        let grave_arr = self.st.grave;
        let lost_arr = self.st.lost;
        let ov = self.ensure_overflow();
        ov.pools.get_or_insert_with(|| OverflowPools {
            hand: hand_arr[..hand_len].iter().map(|&c| c as u16).collect(),
            hold: hold_arr[..hold_len].iter().map(|&c| c as u16).collect(),
            deck: deck_arr[..deck_len].iter().map(|&c| c as u16).collect(),
            grave: grave_arr[..grave_len].iter().map(|&c| c as u16).collect(),
            lost: lost_arr[..lost_len].iter().map(|&c| c as u16).collect(),
        })
    }

    #[inline(always)]
    pub(crate) fn card_ref(&self, c: u16) -> &FastCard {
        let idx = c as usize;
        if idx < MAX_CARDS {
            &self.st.cards[idx]
        } else {
            self.card_ref_overflow(idx)
        }
    }

    #[cold]
    #[inline(never)]
    fn card_ref_overflow(&self, idx: usize) -> &FastCard {
        &self.overflow.as_deref().unwrap().extra_cards[idx - MAX_CARDS]
    }

    #[inline(always)]
    pub(crate) fn card_mut(&mut self, c: u16) -> &mut FastCard {
        let idx = c as usize;
        if idx < MAX_CARDS {
            &mut self.st.cards[idx]
        } else {
            self.card_mut_overflow(idx)
        }
    }

    #[cold]
    #[inline(never)]
    fn card_mut_overflow(&mut self, idx: usize) -> &mut FastCard {
        &mut self.overflow.as_deref_mut().unwrap().extra_cards[idx - MAX_CARDS]
    }

    #[inline]
    pub(crate) fn alloc_card(&mut self, fc: FastCard) -> u16 {
        let nc = self.st.n_cards as usize;
        let idx = if nc < MAX_CARDS && self.overflow.is_none() {
            self.st.cards[nc] = fc;
            self.st.n_cards = (nc + 1) as u8;
            nc as u16
        } else if nc < MAX_CARDS && self.overflow.as_deref().unwrap().extra_cards.is_empty() {
            self.st.cards[nc] = fc;
            self.st.n_cards = (nc + 1) as u8;
            nc as u16
        } else {
            self.alloc_card_overflow(fc)
        };
        if O::ENABLED {
            self.observer.on_card_alloc(idx);
        }
        idx
    }

    #[cold]
    #[inline(never)]
    fn alloc_card_overflow(&mut self, fc: FastCard) -> u16 {
        let ov = self.ensure_overflow();
        let idx = MAX_CARDS + ov.extra_cards.len();
        ov.extra_cards.push(fc);
        if idx >= NONE8 as usize && self.overflow.as_deref().is_none_or(|o| o.pools.is_none()) {
            self.promote_pools_to_overflow();
        }
        idx as u16
    }

    #[inline(always)]
    pub(crate) fn playing_card(&self) -> u16 {
        let b = self.st.playing;
        if b != NONE8 {
            b as u16
        } else if self.overflow.is_none() {
            NONE16
        } else {
            self.playing_card_ov()
        }
    }

    #[cold]
    #[inline(never)]
    fn playing_card_ov(&self) -> u16 {
        self.overflow.as_deref().unwrap().playing_ov
    }

    #[inline(always)]
    pub(crate) fn set_playing_card(&mut self, c: u16) {
        if self.overflow.is_none() && (c == NONE16 || c < NONE8 as u16) {
            self.st.playing = if c == NONE16 { NONE8 } else { c as u8 };
        } else {
            self.set_playing_card_ov(c);
        }
    }

    #[cold]
    #[inline(never)]
    fn set_playing_card_ov(&mut self, c: u16) {
        if c == NONE16 {
            self.st.playing = NONE8;
            if let Some(ov) = self.overflow.as_deref_mut() {
                ov.playing_ov = NONE16;
            }
        } else if c < NONE8 as u16 {
            self.st.playing = c as u8;
            if let Some(ov) = self.overflow.as_deref_mut() {
                ov.playing_ov = NONE16;
            }
        } else {
            self.st.playing = NONE8;
            self.ensure_overflow().playing_ov = c;
        }
    }

    #[inline(always)]
    pub(crate) fn last_played(&self) -> u16 {
        let b = self.st.last_played_card;
        if b != NONE8 {
            b as u16
        } else if self.overflow.is_none() {
            NONE16
        } else {
            self.last_played_ov()
        }
    }

    #[cold]
    #[inline(never)]
    fn last_played_ov(&self) -> u16 {
        self.overflow.as_deref().unwrap().last_played_ov
    }

    #[inline(always)]
    pub(crate) fn set_last_played(&mut self, c: u16) {
        if self.overflow.is_none() && (c == NONE16 || c < NONE8 as u16) {
            self.st.last_played_card = if c == NONE16 { NONE8 } else { c as u8 };
        } else {
            self.set_last_played_ov(c);
        }
    }

    #[cold]
    #[inline(never)]
    fn set_last_played_ov(&mut self, c: u16) {
        if c == NONE16 {
            self.st.last_played_card = NONE8;
            if let Some(ov) = self.overflow.as_deref_mut() {
                ov.last_played_ov = NONE16;
            }
        } else if c < NONE8 as u16 {
            self.st.last_played_card = c as u8;
            if let Some(ov) = self.overflow.as_deref_mut() {
                ov.last_played_ov = NONE16;
            }
        } else {
            self.st.last_played_card = NONE8;
            self.ensure_overflow().last_played_ov = c;
        }
    }

    #[inline(always)]
    pub(crate) fn effect_source(&self) -> u16 {
        let b = self.st.effect_source_card;
        if b != NONE8 {
            b as u16
        } else if self.overflow.is_none() {
            NONE16
        } else {
            self.effect_source_ov()
        }
    }

    #[cold]
    #[inline(never)]
    fn effect_source_ov(&self) -> u16 {
        self.overflow.as_deref().unwrap().effect_source_ov
    }

    #[inline(always)]
    pub(crate) fn set_effect_source(&mut self, c: u16) {
        if self.overflow.is_none() && (c == NONE16 || c < NONE8 as u16) {
            self.st.effect_source_card = if c == NONE16 { NONE8 } else { c as u8 };
        } else {
            self.set_effect_source_ov(c);
        }
    }

    #[cold]
    #[inline(never)]
    fn set_effect_source_ov(&mut self, c: u16) {
        if c == NONE16 {
            self.st.effect_source_card = NONE8;
            if let Some(ov) = self.overflow.as_deref_mut() {
                ov.effect_source_ov = NONE16;
            }
        } else if c < NONE8 as u16 {
            self.st.effect_source_card = c as u8;
            if let Some(ov) = self.overflow.as_deref_mut() {
                ov.effect_source_ov = NONE16;
            }
        } else {
            self.st.effect_source_card = NONE8;
            self.ensure_overflow().effect_source_ov = c;
        }
    }

    #[inline(always)]
    pub(crate) fn enchant_count(&self) -> usize {
        let base = self.st.n_enchants as usize;
        if self.overflow.is_none() {
            base
        } else {
            base + self.overflow.as_deref().unwrap().extra_enchants.len()
        }
    }

    #[inline(always)]
    pub(crate) fn enchant_ref(&self, idx: usize) -> &FastEnchant {
        if idx < MAX_ENCHANTS {
            &self.st.enchants[idx]
        } else {
            self.enchant_ref_overflow(idx)
        }
    }

    #[cold]
    #[inline(never)]
    fn enchant_ref_overflow(&self, idx: usize) -> &FastEnchant {
        &self.overflow.as_deref().unwrap().extra_enchants[idx - MAX_ENCHANTS]
    }

    #[inline(always)]
    pub(crate) fn enchant_mut(&mut self, idx: usize) -> &mut FastEnchant {
        if idx < MAX_ENCHANTS {
            &mut self.st.enchants[idx]
        } else {
            self.enchant_mut_overflow(idx)
        }
    }

    #[cold]
    #[inline(never)]
    fn enchant_mut_overflow(&mut self, idx: usize) -> &mut FastEnchant {
        &mut self.overflow.as_deref_mut().unwrap().extra_enchants[idx - MAX_ENCHANTS]
    }

    #[inline(always)]
    pub(crate) fn enchant_owner(&self, idx: usize) -> u16 {
        let o = self.enchant_ref(idx).owner_card;
        if o != NONE8 {
            o as u16
        } else if self.overflow.is_none() {
            NONE16
        } else {
            self.enchant_owner_ov(idx)
        }
    }

    #[cold]
    #[inline(never)]
    fn enchant_owner_ov(&self, idx: usize) -> u16 {
        self.overflow
            .as_deref()
            .unwrap()
            .enchant_owners_ov
            .iter()
            .find(|&&(i, _)| i == idx)
            .map_or(NONE16, |&(_, c)| c)
    }

    #[inline(always)]
    pub(crate) fn layer_count(&self) -> usize {
        let base = self.st.n_layers as usize;
        if self.overflow.is_none() {
            base
        } else {
            base + self.overflow.as_deref().unwrap().extra_layers.len()
        }
    }

    #[inline(always)]
    pub(crate) fn layer_ref(&self, idx: usize) -> &FastLayer {
        if idx < MAX_LAYERS {
            &self.st.layers[idx]
        } else {
            self.layer_ref_overflow(idx)
        }
    }

    #[cold]
    #[inline(never)]
    fn layer_ref_overflow(&self, idx: usize) -> &FastLayer {
        &self.overflow.as_deref().unwrap().extra_layers[idx - MAX_LAYERS]
    }

    #[inline(always)]
    pub(crate) fn layer_mut(&mut self, idx: usize) -> &mut FastLayer {
        if idx < MAX_LAYERS {
            &mut self.st.layers[idx]
        } else {
            self.layer_mut_overflow(idx)
        }
    }

    #[cold]
    #[inline(never)]
    fn layer_mut_overflow(&mut self, idx: usize) -> &mut FastLayer {
        &mut self.overflow.as_deref_mut().unwrap().extra_layers[idx - MAX_LAYERS]
    }

    /// Zero-allocation in-place reset of simulation state ONLY (preserves `self.observer` and `self.selector` buffers).
    #[inline]
    pub fn reset_state_from(&mut self, src: &Self) {
        if !Arc::ptr_eq(&self.master, &src.master) {
            self.master = Arc::clone(&src.master);
            self.fm = src.fm;
        }
        if !Arc::ptr_eq(&self.round, &src.round) {
            self.round = Arc::clone(&src.round);
        }
        if self.overflow.is_some() || src.overflow.is_some() {
            self.reset_overflow_from(src);
        }
        self.st.copy_active_from(&src.st);
    }

    /// Zero-allocation in-place reset from a sibling/root `FastEngine` (~80–140 ns, zero atomics!).
    #[inline]
    pub fn reset_from(&mut self, src: &Self) {
        self.reset_state_from(src);
        if O::ENABLED {
            self.observer = src.observer.clone();
        }
        if S::HAS_HOOK || S::HAS_MOVE_TARGETS {
            self.selector = src.selector.clone();
        }
    }

    #[inline(always)]
    pub fn drinks_remaining(&self) -> i32 {
        let mut tot = 0i32;
        let nd = self.drinks_len();
        for i in 0..nd {
            tot += self.drink_uses(i).max(0);
        }
        tot
    }

    #[inline(always)]
    pub fn drink_hash_and_uses(&self, slot: usize) -> (u64, i32) {
        let h = if slot < MAX_DRINKS {
            self.round.drink_hashes[slot]
        } else {
            self.round.extra_drink_hashes.get(slot - MAX_DRINKS).copied().unwrap_or(0)
        };
        (h, self.drink_uses(slot))
    }

    #[inline(always)]
    pub fn unmodeled_len(&self) -> usize {
        self.overflow.as_deref().map_or(0, |o| o.unmodeled.len())
    }

    pub fn clear_future_deck_and_set_rng(&mut self, rng: u32) {
        self.st.rng = rng;
        if let Some(ov) = self.overflow.as_deref_mut() {
            ov.future_deck.clear();
        }
    }

    /// Fisher-Yates shuffle the deck using exact audition PRNG (`next_rand` multiply-high xorshift32)
    /// and store the resulting RNG word in `self.st.rng`. Used by `seedlock` bare-metal candidate scanning.
    #[inline]
    pub fn shuffle_deck_with_rng(&mut self, mut rng: u32) {
        #[inline(always)]
        fn next_rand(state: &mut u32, bound: u32) -> usize {
            let r = ((*state as u64 * bound as u64) >> 32) as usize;
            *state ^= *state << 13;
            *state ^= *state >> 17;
            *state ^= *state << 5;
            r
        }
        if let Some(pools) = self.overflow.as_deref_mut().and_then(|o| o.pools.as_mut()) {
            let n = pools.deck.len();
            for i in (1..n).rev() {
                let j = next_rand(&mut rng, (i + 1) as u32);
                pools.deck.swap(i, j);
            }
        } else {
            let n = self.st.deck_len as usize;
            for i in (1..n).rev() {
                let j = next_rand(&mut rng, (i + 1) as u32);
                self.st.deck.swap(i, j);
            }
        }
        self.st.rng = rng;
    }

    /// Replace deck ordering (same length), clear `future_deck`, and set `rng`.
    /// Used by `DrawStrata::world_sim` for zero-Engine-clone stratified world sampling.
    pub fn set_deck_order_and_rng(&mut self, deck: &[u16], rng: u32) {
        self.st.rng = rng;
        if let Some(ov) = self.overflow.as_deref_mut() {
            ov.future_deck.clear();
            if let Some(pools) = ov.pools.as_mut() {
                pools.deck.clear();
                pools.deck.extend_from_slice(deck);
                return;
            }
        }
        debug_assert_eq!(self.st.deck_len as usize, deck.len());
        for (dst, &c) in self.st.deck[..deck.len()].iter_mut().zip(deck) {
            *dst = c as u8;
        }
    }

    /// Clone simulation state into a `SimCore` with a different `SelectDriver` (e.g., `AutoSelect` -> `EndgameCaptureSelect`).
    pub fn clone_with_selector<S2: SelectDriver>(&self, selector: S2) -> SimCore<O, S2> {
        self.fork_with(self.observer.clone(), selector)
    }

    fn fork_with<O2: SimObserver, S2: SelectDriver>(&self, observer: O2, selector: S2) -> SimCore<O2, S2> {
        SimCore {
            master: Arc::clone(&self.master),
            fm: self.fm,
            round: Arc::clone(&self.round),
            select_rec: std::ptr::null_mut(),
            overflow: self.overflow.clone(),
            observer,
            selector,
            st: self.st.clone(),
        }
    }

    /// Soundly compare two physical cards for action deduplication at a decision node.
    #[inline]
    pub fn cards_equivalent_for_play(&self, a: u16, b: u16) -> bool {
        if a == b {
            return true;
        }
        let ca = self.card_ref(a);
        let cb = self.card_ref(b);
        if ca != cb {
            return false;
        }
        if let Some(ov) = self.overflow.as_deref() {
            if !ov.dyn_search_grows.is_empty()
                || !ov.dyn_play_rules.is_empty()
                || !ov.post_play_grows.is_empty()
                || !ov.grown_slot_ov.is_empty()
            {
                return false;
            }
        }
        // If either card is bound as the physical owner of an active enchant, they are not interchangeable.
        let ne = self.enchant_count();
        for i in 0..ne {
            let e = self.enchant_ref(i);
            if (e.flags & ENC_DEAD) == 0 {
                let ow = self.enchant_owner(i);
                if ow == a || ow == b {
                    return false;
                }
            }
        }
        true
    }

    /// Structural fingerprint for exact endgame pruning. Additive score may dominate only
    /// if rules cannot read it. In score-sensitive rounds (or with custom opening clauses)
    /// keep distinct scores distinct. Nonstandard/pending states bypass the TT entirely.
    /// Hosted Hold breaks ties by physical handle, even for otherwise identical cards.
    pub fn exact_tt_key(&self, track_card_handles: bool) -> Option<(u64, u64)> {
        if self.overflow.is_some()
            || self.st.limit_border > 0
            || self.round.judge_weights.is_some()
            || self.st.unsupported
            || self.st.turn_used_supports != 0
            || self.st.deferred_after_len != 0
            || self.st.force_play_len != 0
            || self.st.pending_grows_len != 0
            || self.st.pending_arrivals_len != 0
        {
            return None;
        }

        #[inline(always)]
        fn mix1(h: u64, v: u64) -> u64 {
            (h ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15))
                .rotate_left(27)
                .wrapping_mul(0x94d0_49bb_1331_11eb)
        }
        #[inline(always)]
        fn mix2(h: u64, v: u64) -> u64 {
            (h ^ v.wrapping_add(0x517c_c1b7_2722_0a95))
                .rotate_left(31)
                .wrapping_mul(0xbf58_476d_1ce4_e5b9)
        }
        #[inline(always)]
        fn pair(a: i32, c: i32) -> u64 {
            ((a as u32 as u64) << 32) | (c as u32 as u64)
        }
        let card_hash = |c: &FastCard| -> u64 {
            let mut h = 0x243f_6a88_85a3_08d3u64;
            h = mix1(
                h,
                (c.form_idx as u64)
                    | ((c.base_up as u8 as u64) << 16)
                    | ((c.up as u8 as u64) << 24)
                    | ((c.effect_levels as u8 as u64) << 32)
                    | ((c.cust_count as u8 as u64) << 40)
                    | ((c.move_used_turn as u8 as u64) << 48)
                    | ((c.flags as u64) << 56),
            );
            h = mix1(
                h,
                (c.lesson_val_add as u16 as u64)
                    | ((c.lesson_hit_add as u8 as u64) << 16)
                    | ((c.cost_custom_delta as u16 as u64) << 24)
                    | ((c.cost_pen_custom_reduce as u16 as u64) << 40)
                    | ((c.cost_stam_delta as u8 as u64) << 56),
            );
            h = mix1(
                h,
                (c.cost_pen_reduce as u8 as u64)
                    | ((c.cost_review_reduce as u8 as u64) << 8)
                    | ((c.cost_conc_reduce as u8 as u64) << 16)
                    | ((c.cost_aggr_reduce as u8 as u64) << 24)
                    | ((c.cost_good_reduce as u8 as u64) << 32)
                    | ((c.cost_excl_reduce as u8 as u64) << 40)
                    | ((c.cost_fpp_delta as u8 as u64) << 48),
            );
            h = mix1(
                h,
                (c.block_add as u16 as u64)
                    | ((c.review_add as u16 as u64) << 16)
                    | ((c.aggr_add as u16 as u64) << 32)
                    | ((c.conc_add as u16 as u64) << 48),
            );
            h = mix1(
                h,
                (c.fpp_add as u16 as u64)
                    | ((c.dep_block_add as u16 as u64) << 16)
                    | ((c.dep_review_add as u16 as u64) << 32)
                    | ((c.dep_aggr_add as u16 as u64) << 48),
            );
            h = mix1(
                h,
                ((c.play_trigger_override as u64) << 24)
                    | ((c.play_move_override as u8 as u64) << 40)
                    | ((c.custom_plays_len as u64) << 48)
                    | ((c.support_len as u64) << 56),
            );
            let sup = u32::from_le_bytes(c.support_ids) as u64;
            h = mix1(h, u64::from(c.granted_lesson_value as u16)
                | (u64::from(c.granted_lesson_hits as u8) << 16)
                | (u64::from(c.intrinsic_lesson) << 24) | ((sup >> 16) << 40));
            h = mix1(
                h,
                (c.custom_plays_start as u64)
                    | ((c.growth_enchant as u64) << 16)
                    | ((c.grown_slot as u64) << 32)
                    | ((c.added_grow_count as u64) << 40)
                    | (sup << 48),
            );
            if c.duration_profile != 0 {
                for (delta, floor) in self.round.duration_profiles[c.duration_profile as usize - 1] {
                    h = mix1(mix1(h, delta as u64), floor as u64);
                }
            }
            h
        };

        let st = &self.st;
        let mut h1 = 0x428a_2f98_d728_ae22u64;
        let mut h2 = 0x7137_4491_23ef_65cdu64;
        let mut feed = |v: u64| {
            h1 = mix1(h1, v);
            h2 = mix2(h2, v);
        };

        if self.round.has_score_predicate || !self.round.opening_enchant_clauses.is_empty() {
            feed(self.score_of() as u32 as u64);
        }
        feed(pair(st.turn, st.limit_turn));
        feed(pair(st.play_count, st.play_per_turn));
        feed(pair(st.draw_per_turn, st.max_stamina));
        feed(pair(st.stamina, st.block));
        feed(pair(st.full_power_point, st.full_power_point_sum));
        feed(pair(st.total_consume_stamina, st.block_consumption_sum));
        feed(pair(st.review_consumption_sum, st.concentration_consumption_sum));
        feed(pair(st.gimmick_enthusiastic, st.gimmick_zeal));
        feed(pair(st.base_plays_spent, st.rng as i32));
        feed(pair(st.stance_ty as i32, st.stance_step as i32));
        feed(pair(st.stance_counts[0] as i32, st.stance_counts[1] as i32));
        feed(pair(st.stance_counts[2] as i32, st.stance_counts[3] as i32));
        feed(pair(st.stance_counts[4] as i32, st.stance_counts[5] as i32));
        feed(pair(st.param[0], st.param[1]));
        feed(pair(st.param[2], st.played_len as i32));
        feed(pair(st.concentration, st.review));
        feed(pair(st.aggressive, st.review_grant_turn as i32));
        feed(pair(
            (st.playable_add as i32) | ((st.playable_add_tick as i32) << 16),
            st.playable_add_grant as i32,
        ));
        feed(
            (st.turn_start_stance_trans as u64)
                | ((st.turn_start_limit_turn as u16 as u64) << 8)
                | ((st.fp_payout_paid_turn as u16 as u64) << 24)
                | ((st.gimmick_done as u64) << 40)
                | ((st.gimmick_turn_fired as u64) << 56),
        );
        feed((st.gimmick_turn_fired as u64) | ((st.gimmick_done as u64) << 16));
        let ng = self.round.gimmicks.len().min(16);
        if ng > 0 {
            let mut g_lo = 0u64;
            let mut g_hi = 0u64;
            for i in 0..ng {
                let b = st.gimmick_uses[i] as u8 as u64;
                if i < 8 {
                    g_lo |= b << (i * 8);
                } else {
                    g_hi |= b << ((i - 8) * 8);
                }
            }
            feed(g_lo);
            if ng > 8 {
                feed(g_hi);
            }
        }

        if st.last_played_card != NONE8 {
            feed(card_hash(&st.cards[st.last_played_card as usize]) ^ 0x1111_2222_3333_4444);
        } else {
            feed(0);
        }

        let nd = st.n_drinks as usize;
        feed(nd as u64);
        for i in 0..nd {
            feed(self.round.drink_hashes[i] ^ ((st.drinks[i].uses as u32 as u64) << 1));
        }

        let ne = st.n_enchants as usize;
        let include_handles = track_card_handles || st.enchants[..ne].iter().any(|e| {
            (e.flags & ENC_DEAD) == 0 && e.owner_card != NONE8
        });

        let pools: [&[u8]; 5] = [
            &st.hand[..st.hand_len as usize],
            &st.deck[..st.deck_len as usize],
            &st.grave[..st.grave_len as usize],
            &st.lost[..st.lost_len as usize],
            &st.hold[..st.hold_len as usize],
        ];
        for (pi, pool) in pools.iter().enumerate() {
            feed(((pi as u64) << 32) | (pool.len() as u64));
            for &cid in *pool {
                let ch = card_hash(&st.cards[cid as usize]);
                if include_handles {
                    feed(ch ^ ((cid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                } else {
                    feed(ch);
                }
            }
        }

        let nl = st.n_layers as usize;
        feed(((nl as u64) << 32) ^ st.layer_mask ^ 0x5555_aaaa);
        for i in 0..nl {
            let l = &st.layers[i];
            feed(
                (l.kind as u64)
                    | ((l.flags as u64) << 8)
                    | ((l.search_idx as u64) << 16)
                    | ((l.value as u32 as u64) << 32),
            );
            feed(
                (l.turns as u16 as u64)
                    | ((l.grant_turn as u16 as u64) << 16)
                    | ((l.uses as u16 as u64) << 32)
                    | ((l.used as u16 as u64) << 48),
            );
        }

        feed((ne as u64) ^ 0x3333_cccc);
        for i in 0..ne {
            let e = &st.enchants[i];
            if (e.flags & ENC_DEAD) != 0 {
                feed(0xdead_0000 | (i as u64));
                continue;
            }
            feed(
                (e.def_idx as u64)
                    | ((e.phase as u64) << 16)
                    | ((e.flags as u64) << 24)
                    | ((e.owner_card as u64) << 32)
                    | ((e.per_turn_limit as u8 as u64) << 40)
                    | ((e.charges as u16 as u64) << 48),
            );
            feed(
                (e.count as u16 as u64)
                    | ((e.reg_turn as u16 as u64) << 16)
                    | ((e.fired_turn as u16 as u64) << 32)
                    | ((e.fired_this_turn as u8 as u64) << 48)
                    | ((e.count_turn as u8 as u64) << 56),
            );
            feed(
                (e.last_start_turn as u8 as u64)
                    | ((e.expires_turn as u16 as u64) << 8)
                    | ((e.fire_turns_mask as u64) << 24),
            );
        }

        let ns = st.n_sched as usize;
        feed((ns as u64) ^ 0x9999);
        for i in 0..ns {
            let sc = &st.sched[i];
            feed(
                (sc.at_turn as u32 as u64)
                    | ((sc.phase as u64) << 32)
                    | ((sc.src as u64) << 40)
                    | ((sc.effect_idx as u64) << 48),
            );
        }
        Some((h1, h2))
    }

    #[inline(always)]
    pub fn observer(&self) -> &O {
        &self.observer
    }

    #[inline(always)]
    pub fn observer_mut(&mut self) -> &mut O {
        &mut self.observer
    }

    #[inline(always)]
    pub fn selector(&self) -> &S {
        &self.selector
    }

    #[inline(always)]
    pub fn selector_mut(&mut self) -> &mut S {
        &mut self.selector
    }

    #[inline(always)]
    pub fn score_by_attr(&self) -> [i32; 3] {
        self.st.score_by_attr
    }

    #[inline(always)]
    pub fn drink_id(&self, slot: usize) -> &str {
        self.round.drink_ids.get(slot).map_or("", |s| s.as_ref())
    }

    #[inline]
    pub fn hand_card_handle(&self, idx: usize) -> u16 {
        self.hand_card_at(idx)
    }

    #[inline]
    pub fn hand_card_cust(&self, idx: usize) -> i32 {
        let c = self.hand_card_at(idx);
        self.card_ref(c).cust_count as i32
    }

    #[inline]
    pub fn card_id_of(&self, c: u16) -> &str {
        self.fm().form_id_str(self.card_ref(c).form_idx)
    }

    #[inline]
    pub fn card_up_of(&self, c: u16) -> i32 {
        self.card_ref(c).up as i32
    }

    #[inline]
    pub fn card_cust_of(&self, c: u16) -> i32 {
        self.card_ref(c).cust_count as i32
    }

    pub fn take_last_error(&mut self) -> Option<String> {
        self.selector
            .take_error()
            .or_else(|| self.observer.take_error())
    }

    pub(crate) fn copy_piles_u16(&self) -> [Vec<u16>; 5] {
        if let Some(p) = self.overflow.as_deref().and_then(|o| o.pools.as_ref()) {
            [
                p.hand.clone(),
                p.deck.clone(),
                p.grave.clone(),
                p.lost.clone(),
                p.hold.clone(),
            ]
        } else {
            [
                self.st.hand[..self.st.hand_len as usize]
                    .iter()
                    .map(|&c| c as u16)
                    .collect(),
                self.st.deck[..self.st.deck_len as usize]
                    .iter()
                    .map(|&c| c as u16)
                    .collect(),
                self.st.grave[..self.st.grave_len as usize]
                    .iter()
                    .map(|&c| c as u16)
                    .collect(),
                self.st.lost[..self.st.lost_len as usize]
                    .iter()
                    .map(|&c| c as u16)
                    .collect(),
                self.st.hold[..self.st.hold_len as usize]
                    .iter()
                    .map(|&c| c as u16)
                    .collect(),
            ]
        }
    }

    #[inline(always)]
    pub fn hand_len(&self) -> usize {
        if self.overflow.is_none() {
            self.st.hand_len as usize
        } else {
            self.hand_len_ov()
        }
    }

    #[cold]
    #[inline(never)]
    fn hand_len_ov(&self) -> usize {
        if let Some(p) = self.overflow.as_deref().and_then(|o| o.pools.as_ref()) {
            p.hand.len()
        } else {
            self.st.hand_len as usize
        }
    }

    #[inline(always)]
    pub fn drinks_len(&self) -> usize {
        let base = self.st.n_drinks as usize;
        if self.overflow.is_none() {
            base
        } else {
            base + self.overflow.as_deref().unwrap().extra_drinks.len()
        }
    }

    #[inline(always)]
    pub fn drink_uses(&self, slot: usize) -> i32 {
        if slot < self.st.n_drinks as usize {
            self.st.drinks[slot].uses
        } else if self.overflow.is_none() {
            0
        } else {
            self.drink_uses_ov(slot)
        }
    }

    #[cold]
    #[inline(never)]
    fn drink_uses_ov(&self, slot: usize) -> i32 {
        self.overflow
            .as_deref()
            .and_then(|ov| ov.extra_drinks.get(slot.wrapping_sub(MAX_DRINKS)))
            .map_or(0, |d| d.uses)
    }

    #[inline(always)]
    pub(crate) fn hand_card_at(&self, idx: usize) -> u16 {
        if self.overflow.is_none() {
            self.st.hand[idx] as u16
        } else {
            self.hand_card_at_ov(idx)
        }
    }

    #[cold]
    #[inline(never)]
    fn hand_card_at_ov(&self, idx: usize) -> u16 {
        if let Some(p) = self.overflow.as_deref().and_then(|o| o.pools.as_ref()) {
            p.hand[idx]
        } else {
            self.st.hand[idx] as u16
        }
    }

    #[inline(always)]
    pub fn has_overflow(&self) -> bool {
        self.overflow.is_some()
    }

    #[inline(always)]
    pub fn block(&self) -> i32 { self.st.block }
    #[inline(always)]
    pub fn stance(&self) -> (i8, i8) { (self.st.stance_ty, self.st.stance_step) }
    #[inline(always)]
    pub fn review(&self) -> i32 { self.st.review }
    #[inline(always)]
    pub fn concentration(&self) -> i32 { self.st.concentration }
    #[inline(always)]
    pub fn aggressive(&self) -> i32 { self.st.aggressive }
    #[inline(always)]
    pub fn full_power_point(&self) -> i32 { self.st.full_power_point }
    #[inline(always)]
    pub fn rng(&self) -> u32 { self.st.rng }
    #[inline(always)]
    pub fn deck_len(&self) -> usize {
        if let Some(p) = self.overflow.as_deref().and_then(|o| o.pools.as_ref()) {
            p.deck.len()
        } else {
            self.st.deck_len as usize
        }
    }
    #[inline(always)]
    pub fn grave_len(&self) -> usize {
        if let Some(p) = self.overflow.as_deref().and_then(|o| o.pools.as_ref()) {
            p.grave.len()
        } else {
            self.st.grave_len as usize
        }
    }
    #[inline(always)]
    pub fn lost_len(&self) -> usize {
        if let Some(p) = self.overflow.as_deref().and_then(|o| o.pools.as_ref()) {
            p.lost.len()
        } else {
            self.st.lost_len as usize
        }
    }
    #[inline(always)]
    pub fn hold_len(&self) -> usize {
        if let Some(p) = self.overflow.as_deref().and_then(|o| o.pools.as_ref()) {
            p.hold.len()
        } else {
            self.st.hold_len as usize
        }
    }
    #[inline(always)]
    pub fn state_size() -> usize { std::mem::size_of::<FastState>() }
    #[inline(always)]
    pub fn active_copy_bytes(&self) -> usize {
        let base = std::mem::offset_of!(FastState, sched);
        base + (self.st.n_sched as usize) * std::mem::size_of::<FastSched>()
            + (self.st.n_layers as usize) * std::mem::size_of::<FastLayer>()
            + (self.st.n_enchants as usize) * std::mem::size_of::<FastEnchant>()
            + (self.st.n_cards as usize) * std::mem::size_of::<FastCard>()
    }
    pub fn debug_layers(&self) -> String {
        let mut out = Vec::new();
        for i in 0..self.layer_count() {
            let l = *self.layer_ref(i);
            let k: StatusKind = unsafe { std::mem::transmute(l.kind) };
            out.push(format!("{}={}(t={})", k.name(), l.value, l.turns));
        }
        out.join(", ")
    }
    pub fn param_buff_turns(&self) -> i32 {
        let ku = StatusKind::parameterBuff as u8;
        let mut sum = 0;
        for i in 0..self.layer_count() {
            let l = self.layer_ref(i);
            if l.kind == ku { sum += l.turns as i32; }
        }
        sum
    }
    pub fn hand_card_id(&self, idx: usize) -> &str {
        let c = self.hand_card_at(idx);
        let fi = self.card_ref(c).form_idx as usize;
        s(&self.master.form_row(fi)["id"])
    }
    pub fn hand_card_up(&self, idx: usize) -> i32 {
        let c = self.hand_card_at(idx);
        self.card_ref(c).up as i32
    }
    pub fn debug_enchants(&self) -> String {
        let mut out = Vec::new();
        for i in 0..self.enchant_count() {
            let e = *self.enchant_ref(i);
            if (e.flags & ENC_DEAD) == 0 {
                out.push(format!("p{}[c={},f={}]", e.phase, e.charges, e.fired_this_turn));
            }
        }
        out.join(", ")
    }
    pub fn unmodeled(&self) -> &[String] {
        self.overflow.as_deref().map_or(&[], |o| o.unmodeled.as_slice())
    }

    #[inline(always)]
    pub fn turn(&self) -> i32 {
        self.st.turn
    }

    #[inline(always)]
    pub fn limit_turn(&self) -> i32 {
        self.st.limit_turn
    }

    #[inline(always)]
    pub fn stamina(&self) -> i32 {
        self.st.stamina
    }

    #[inline(always)]
    pub fn is_unsupported(&self) -> bool {
        self.st.unsupported
    }

    #[inline(always)]
    pub fn set_strict_select_replay(&mut self, v: bool) {
        self.st.strict_select_replay = v;
    }

    /// Fork a command-boundary state with fresh observation/selection drivers.
    pub fn try_from_engine(e: &Engine) -> Option<Self> {
        Self::try_from_engine_diag(e).ok()
    }

    pub fn try_from_engine_diag(e: &Engine) -> Result<Self, String> {
        Self::try_from_engine_with(e, O::default(), S::default())
    }

    pub fn try_from_engine_with(e: &Engine, observer: O, selector: S) -> Result<Self, String> {
        if !O::ENABLED && e.audit && (e.x.history_actions.recorded() || e.x.choices_by_play.enabled()
            || e.x.move_targets.is_some() || e.x.hold_release_targets.is_some()) {
            return Err("recorded replay requires its original driver".into());
        }
        if e.has_selector() && !S::HAS_HOOK { return Err("selector".into()); }
        if !O::ENABLED && (!e.x.native_created_cards.is_empty() || e.x.require_native_created_identity) {
            return Err("native_created_cards".into());
        }
        if let Some(core) = e.cached_wire_sim() {
            return Ok(core.fork_with(observer, selector));
        }
        let fm_ref = e.master.fast();
        let fm_ptr = fm_ref as *const FastMaster;
        let mut round = FastRound::from_config(&e.config, e.strict, &e.master, fm_ref);
        let mut overflow: Option<Box<OverflowState>> = None;

        // Prepare drinks (first 8 inline, extra in overflow)
        let mut drinks = [FastDrink::default(); MAX_DRINKS];
        for (i, d) in e.drinks.iter().enumerate() {
            let fd = FastDrink { uses: d.uses };
            let span = fm_ref.drink_effects_map.get(d.id()).copied().unwrap_or((0, 0));
            round.drink_ids.push(Arc::from(d.id()));
            if i < MAX_DRINKS {
                drinks[i] = fd;
                round.drink_spans[i] = span;
                round.drink_hashes[i] = d.id_hash();
                round.drink_timing[i] = d.timing_class;
            } else {
                overflow.get_or_insert_with(|| Box::new(OverflowState::default())).extra_drinks.push(fd);
                round.extra_drink_spans.push(span);
                round.extra_drink_hashes.push(d.id_hash());
                round.extra_drink_timing.push(d.timing_class);
            }
        }

        let mut gimmick_done = 0u16;
        let mut gimmick_turn_fired = 0u16;
        let mut gimmick_uses = [-1i8; 16];
        let ng = round.gimmicks.len();
        if ng > 16 {
            let extra = ng - 16;
            let ov = overflow.get_or_insert_with(|| Box::new(OverflowState::default()));
            ov.extra_gimmick_done = vec![false; extra];
            ov.extra_gimmick_turn_fired = vec![false; extra];
            ov.extra_gimmick_uses = vec![-1i8; extra];
        }
        for (i, &v) in e.x.gimmick_done.iter().enumerate() {
            if i < 16 {
                if v { gimmick_done |= 1u16 << i; }
            } else if i < ng {
                overflow.as_deref_mut().unwrap().extra_gimmick_done[i - 16] = v;
            }
        }
        for (i, &v) in e.x.gimmick_turn_fired.iter().enumerate() {
            if i < 16 {
                if v { gimmick_turn_fired |= 1u16 << i; }
            } else if i < ng {
                overflow.as_deref_mut().unwrap().extra_gimmick_turn_fired[i - 16] = v;
            }
        }
        for (i, &v) in e.x.gimmick_uses.iter().enumerate() {
            if let Some(u) = v {
                let u8v = u.clamp(0, 127) as i8;
                if i < 16 {
                    gimmick_uses[i] = u8v;
                } else if i < ng {
                    overflow.as_deref_mut().unwrap().extra_gimmick_uses[i - 16] = u8v;
                }
            }
        }
        let mut turn_used_supports = 0u16;
        for (i, sc) in e.config.support_cards.iter().enumerate() {
            if i < round.supports.len()
                && round.supports[i].id_idx < 16
                && e.x.turn_used_support_cards.contains(&sc["supportCardId"])
            {
                turn_used_supports |= 1u16 << round.supports[i].id_idx;
            }
        }

        let need_pool_ov = e.pools.hand.len() > 16
            || e.pools.hold.len() > 16
            || e.config.settings.hand_limit > 16
            || e.config.settings.hold_limit > 16
            || e.pools.deck.len() > MAX_CARDS
            || e.pools.grave.len() > MAX_CARDS
            || e.pools.lost.len() > MAX_CARDS
            || e.cards.len() >= NONE8 as usize;

        let last_played_u8 = match e.x.last_played_card {
            Some(c) if c < NONE8 as usize => c as u8,
            Some(c) => {
                overflow.get_or_insert_with(|| Box::new(OverflowState::default())).last_played_ov = c as u16;
                NONE8
            }
            None => NONE8,
        };

        // Initialize FastState
        let mut st = FastState {
            turn: e.turn,
            limit_turn: e.limit_turn,
            limit_border: e.limit_border,
            play_count: e.play_count,
            play_per_turn: e.play_per_turn,
            draw_per_turn: e.draw_per_turn,
            max_stamina: e.max_stamina,
            stamina: e.stamina,
            block: e.block,
            judge_parameter: e.judge_parameter,
            turn_score: e.turn_score,
            full_power_point: e.full_power_point,
            full_power_point_sum: e.full_power_point_sum,
            total_consume_stamina: e.total_consume_stamina,
            block_consumption_sum: e.block_consumption_sum,
            review_consumption_sum: e.review_consumption_sum,
            concentration_consumption_sum: e.concentration_consumption_sum,
            gimmick_enthusiastic: e.gimmick_enthusiastic,
            gimmick_zeal: e.gimmick_zeal,
            base_plays_spent: e.base_plays_spent,
            boundary_card_score: e.boundary_card_score,
            rng: e.rng,
            stance_ty: e.stance.ty as i8,
            stance_step: e.stance.step as i8,
            auto_end_turn: e.auto_end_turn,
            unsupported: false,
            strict_select_replay: false,
            stance_counts: [
                e.stance_change_count.get("concentration") as i16,
                e.stance_change_count.get("preservation") as i16,
                e.stance_change_count.get("fullPower") as i16,
                e.stance_change_count.get("overPreservation") as i16,
                e.stance_change_count.get("total") as i16,
                e.stance_change_count.get("cardDriven") as i16,
            ],
            param: [e.parameter.vocal, e.parameter.dance, e.parameter.visual],
            score_by_attr: [e.score_by_attr.vocal, e.score_by_attr.dance, e.score_by_attr.visual],
            played_len: e.played.len() as u16,
            last_played_card: last_played_u8,
            n_drinks: e.drinks.len().min(MAX_DRINKS) as u8,
            drinks,
            concentration: 0,
            review: 0,
            review_grant_turn: -1,
            aggressive: 0,
            playable_add: 0,
            playable_add_tick: false,
            playable_add_grant: -1,
            layer_mask: 0,
            n_layers: 0,
            hand_len: if need_pool_ov { 0 } else { e.pools.hand.len() as u8 },
            deck_len: if need_pool_ov { 0 } else { e.pools.deck.len() as u8 },
            grave_len: if need_pool_ov { 0 } else { e.pools.grave.len() as u8 },
            lost_len: if need_pool_ov { 0 } else { e.pools.lost.len() as u8 },
            hold_len: if need_pool_ov { 0 } else { e.pools.hold.len() as u8 },
            hand: [0; 16],
            hold: [0; 16],
            deck: [0; MAX_CARDS],
            grave: [0; MAX_CARDS],
            lost: [0; MAX_CARDS],
            gimmick_done,
            gimmick_turn_fired,
            gimmick_uses,
            turn_used_supports,
            active_enchant: NONE16,
            playing: NONE8,
            effect_source_card: NONE8,
            deferred_aggressive: e.x.deferred_aggressive,
            batch_aggressive: 0,
            batch_depth: 0,
            defer_score_limit: false,
            aggressive_pending: false,
            in_aggressive_dispatch: false,
            in_play_card: false,
            in_turn_boundary: false,
            in_turn_end: false,
            in_turn_start: false,
            in_turn_start_seq: false,
            in_gimmick: false,
            in_scheduled: false,
            in_status_change: false,
            using_drink: false,
            auto_ended: e.x.auto_ended,
            non_lesson_source: false,
            effect_stamina_reduced: false,
            resolving_play_triggers: false,
            suppress_boundary_fp_exit: false,
            turn_start_stance_trans: false,
            scheduled_src: 0,
            turn_start_limit_turn: e.x.turn_start_limit_turn.map_or(-1, |t| t as i16),
            fp_payout_paid_turn: e.x.full_power_payout_additive_paid_turn.map_or(-1, |t| t as i16),
            pending_conc: i32::MIN,
            effect_stance_ty: -1,
            effect_stance_step: 0,
            eg_block: i32::MIN,
            eg_conc: i32::MIN,
            eg_aggr: i32::MIN,
            eg_fpp: i32::MIN,
            eg_review: i32::MIN,
            pre_pay_stamina: i32::MIN,
            pending_arrivals_len: 0,
            pending_arrivals: [0; 16],
            phase_queue_len: 0,
            phase_queue: [0; MAX_ENCHANTS],
            deferred_after_len: 0,
            deferred_after: [(0, NONE16); 16],
            force_play_len: 0,
            force_plays: [(0, 0); 16],
            pending_grows_len: 0,
            pending_grows: [(0, 0, false); 16],
            phase_masks: [0; PHASE_COUNT],
            watch_present: 0,
            n_enchants: 0,
            n_sched: 0,
            n_cards: e.cards.len().min(MAX_CARDS) as u8,
            sched: [FastSched::default(); MAX_SCHED],
            layers: [FastLayer::default(); MAX_LAYERS],
            enchants: [FastEnchant::default(); MAX_ENCHANTS],
            cards: [FastCard::default(); MAX_CARDS],
        };

        if need_pool_ov {
            let ov = overflow.get_or_insert_with(|| Box::new(OverflowState::default()));
            ov.pools = Some(OverflowPools {
                hand: e.pools.hand.iter().map(|&c| c as u16).collect(),
                hold: e.pools.hold.iter().map(|&c| c as u16).collect(),
                deck: e.pools.deck.iter().map(|&c| c as u16).collect(),
                grave: e.pools.grave.iter().map(|&c| c as u16).collect(),
                lost: e.pools.lost.iter().map(|&c| c as u16).collect(),
            });
        } else {
            for (i, &c) in e.pools.hand.iter().enumerate() { st.hand[i] = c as u8; }
            for (i, &c) in e.pools.hold.iter().enumerate() { st.hold[i] = c as u8; }
            for (i, &c) in e.pools.deck.iter().enumerate() { st.deck[i] = c as u8; }
            for (i, &c) in e.pools.grave.iter().enumerate() { st.grave[i] = c as u8; }
            for (i, &c) in e.pools.lost.iter().enumerate() { st.lost[i] = c as u8; }
        }

        if !e.panic_costs.is_empty() {
            let ov = overflow.get_or_insert_with(|| Box::new(OverflowState::default()));
            ov.panic_costs.clone_from(&e.panic_costs);
        }
        if !e.future_deck.is_empty() {
            let ov = overflow.get_or_insert_with(|| Box::new(OverflowState::default()));
            ov.future_deck = e
                .future_deck
                .iter()
                .map(|layer| layer.iter().map(|&c| c as u16).collect())
                .collect();
        }
        for fp in &e.x.pending_force_plays {
            let fl = (fp.free as u8) | ((fp.command_owned as u8) << 1);
            let fn_len = st.force_play_len as usize;
            if fn_len < st.force_plays.len() && fp.card < NONE8 as usize {
                st.force_plays[fn_len] = (fp.card as u8, fl);
                st.force_play_len = (fn_len + 1) as u8;
            } else {
                overflow
                    .get_or_insert_with(|| Box::new(OverflowState::default()))
                    .extra_force_plays
                    .push((fp.card as u16, fl));
            }
        }
        for (card, cell) in &e.x.pending_grows {
            let id = s(&cell["growEffectId"]);
            let self_grant = id.is_empty();
            let grow = if self_grant {
                e.master.table("ProduceCardGrowEffect").iter().position(|row|
                    row["effectType"] == cell["growType"] && n(&row["value"]) == n(&cell["value"])
                ).map(|i| i as u16)
            } else { fm_ref.grow_by_id.get(id).copied() };
            if let Some(gidx) = grow {
                let pn = st.pending_grows_len as usize;
                if pn < st.pending_grows.len() && *card < NONE8 as usize {
                    st.pending_grows[pn] = (*card as u8, gidx, self_grant);
                    st.pending_grows_len = (pn + 1) as u8;
                } else {
                    overflow
                        .get_or_insert_with(|| Box::new(OverflowState::default()))
                        .extra_pending_grows
                        .push((*card as u16, gidx, self_grant));
                }
            }
        }

        // Import physical cards + pre-resolve static customizes into FastCard & FastRound::custom_play_links!
        for (ci, card_arc) in e.cards.iter().enumerate() {
            let card = card_arc.as_ref();
            if card.id().is_empty() && e.x.spare_search_cards.contains(&ci) {
                if ci < MAX_CARDS {
                    st.cards[ci] = FastCard::default();
                } else {
                    overflow.get_or_insert_with(|| Box::new(OverflowState::default())).extra_cards.push(FastCard::default());
                }
                continue;
            }
            let fidx = e.master.form_of(card).ok_or_else(|| format!("card form {}", card.id()))?;
            let mut fc = FastCard {
                form_idx: fidx as u16,
                base_up: card.base_upgrade_count().map_or(-1, |v| v as i8),
                up: card.upgrade_count() as i8,
                effect_levels: card.effect_levels() as i8,
                cust_count: card.customize_count() as i8,
                move_used_turn: card.move_effect_used_turn().map_or(-1, |v| v as i8),
                flags: 0,
                lesson_val_add: card.lesson_value_add() as i16,
                lesson_hit_add: card.lesson_hit_add() as i8,
                ..FastCard::default()
            };
            if card.has_hold_release() { fc.flags |= CARD_HOLD_RELEASE; }
            if card.has_support_upgrades() { fc.flags |= CARD_HAS_SUPPORT; }
            if card.encore_registered() { fc.flags |= CARD_ENCORE_REG; }
            let ge = card.growth_enchant();
            if !ge.is_empty() {
                fc.growth_enchant = fm_ref.enchant_by_id.get(ge).copied().unwrap_or(NONE16);
            }

            let custom = e.custom_operands(ci)?;
            if b(&custom["ambiguous"]) {
                return Err(format!("ambiguous custom {}", card.id()));
            }
            let custom_mods = arr(&custom["modifiers"]);
            let added_mods = card.added_grows();
            fc.added_grow_count = added_mods.len().min(GROW_COUNT_MASK as usize) as u8;
            let (old_value, old_hits) = card.custom_lesson_amounts();
            round.bind_intrinsic_lesson(&mut fc, custom_mods, card.custom_lesson_key().unwrap_or(""), old_value, old_hits);
            if !custom_mods.is_empty() || !added_mods.is_empty() || !card.dynamic_ids().is_empty() || card.captured_ids().is_some_and(|a| !a.is_empty()) {
                fc.flags |= CARD_HAS_CUST_MOD;
                let mut has_rewrite = false;
                let mut has_add_only = false;
                for (mods, is_custom) in [(custom_mods, true), (added_mods, false)] {
                    for m in mods {
                        let raw_gt = s(&m["growType"]);
                        let gk = GrowKind::parse(raw_gt);
                        let val = n(&m["value"]);
                        match gk {
                            GrowKind::LessonAdd if !is_custom => {
                                fc.granted_lesson_value = fc.granted_lesson_value.saturating_add(val as i16);
                            }
                            GrowKind::LessonReduce
                            | GrowKind::LessonCountReduce
                            | GrowKind::ReviewReduce
                            | GrowKind::AggressiveReduce
                            | GrowKind::LessonBuffReduce
                            | GrowKind::FullPowerPointReduce => {
                                let gid_str = s(&m["growEffectId"]);
                                if let Some(&gidx) = fm_ref.grow_by_id.get(gid_str) {
                                    overflow
                                        .get_or_insert_with(|| Box::new(OverflowState::default()))
                                        .post_play_grows
                                        .push((ci as u16, gidx));
                                }
                            }
                            GrowKind::LessonCountAdd if !is_custom => {
                                fc.granted_lesson_hits = fc.granted_lesson_hits.saturating_add(val as i8);
                            }
                            GrowKind::CostReduce => {
                                if is_custom {
                                    fc.cost_custom_delta = fc.cost_custom_delta.saturating_sub(val as i16);
                                } else {
                                    fc.cost_stam_delta = fc.cost_stam_delta.saturating_sub(val as i8);
                                }
                            }
                            GrowKind::CostAdd => {
                                if is_custom {
                                    fc.cost_custom_delta = fc.cost_custom_delta.saturating_add(val as i16);
                                } else {
                                    fc.cost_stam_delta = fc.cost_stam_delta.saturating_add(val as i8);
                                }
                            }
                            GrowKind::CostPenetrateReduce => {
                                if is_custom {
                                    fc.cost_pen_custom_reduce = fc.cost_pen_custom_reduce.saturating_add(val as i16);
                                } else {
                                    fc.cost_pen_reduce = fc.cost_pen_reduce.saturating_add(val as i8);
                                }
                            }
                            GrowKind::CostPenetrateAdd => {
                                if is_custom {
                                    fc.cost_pen_custom_reduce = fc.cost_pen_custom_reduce.saturating_sub(val as i16);
                                } else {
                                    fc.cost_pen_reduce = fc.cost_pen_reduce.saturating_sub(val as i8);
                                }
                            }
                            GrowKind::CostReviewReduce => fc.cost_review_reduce = fc.cost_review_reduce.saturating_add(val as i8),
                            GrowKind::CostReviewAdd => fc.cost_review_reduce = fc.cost_review_reduce.saturating_sub(val as i8),
                            GrowKind::CostLessonBuffReduce => fc.cost_conc_reduce = fc.cost_conc_reduce.saturating_add(val as i8),
                            GrowKind::CostLessonBuffAdd => fc.cost_conc_reduce = fc.cost_conc_reduce.saturating_sub(val as i8),
                            GrowKind::CostAggressiveReduce => fc.cost_aggr_reduce = fc.cost_aggr_reduce.saturating_add(val as i8),
                            GrowKind::CostAggressiveAdd => fc.cost_aggr_reduce = fc.cost_aggr_reduce.saturating_sub(val as i8),
                            GrowKind::CostParameterBuffReduce => fc.cost_good_reduce = fc.cost_good_reduce.saturating_add(val as i8),
                            GrowKind::CostParameterBuffAdd => fc.cost_good_reduce = fc.cost_good_reduce.saturating_sub(val as i8),
                            GrowKind::CostParameterBuffPerTurnReduce => fc.cost_excl_reduce = fc.cost_excl_reduce.saturating_add(val as i8),
                            GrowKind::CostFullPowerPointReduce => fc.cost_fpp_delta = fc.cost_fpp_delta.saturating_sub(val as i8),
                            GrowKind::CostFullPowerPointAdd => fc.cost_fpp_delta = fc.cost_fpp_delta.saturating_add(val as i8),
                            GrowKind::BlockAdd => fc.block_add += val as i16,
                            // Engine::apply_grow_modifier calls calculate_add_block(-v, 1.0) which returns 0 for v > 0
                            GrowKind::BlockReduce => {}
                            GrowKind::ReviewAdd => fc.review_add += val as i16,
                            GrowKind::AggressiveAdd => fc.aggr_add += val as i16,
                            GrowKind::LessonBuffAdd => fc.conc_add += val as i16,
                            GrowKind::FullPowerPointAdd => fc.fpp_add += val as i16,
                            GrowKind::LessonDependBlockAdd => {
                                if is_custom { fc.dep_block_add += val as i16; }
                            }
                            GrowKind::LessonDependReviewAdd => {
                                if is_custom { fc.dep_review_add += val as i16; }
                            }
                            GrowKind::LessonDependAggressiveAdd => fc.dep_aggr_add += val as i16,
                            GrowKind::Duration(target, sign) => {
                                fc.duration_profile = round.extend_duration(fc.duration_profile, target.modifier(sign, val));
                            }
                            GrowKind::PlayTriggerChange => {
                                let tid = s(&m["triggerId"]);
                                if !tid.is_empty() {
                                    fc.play_trigger_override = e.master.trigger_index(tid).ok_or_else(|| format!("trig {tid}"))? as u16;
                                }
                            }
                            GrowKind::PlayMovePositionChange => {
                                fc.play_move_override = MovePos::parse(s(&m["movePositionType"]));
                            }
                            GrowKind::InitialAdd => fc.flags |= CARD_INITIAL_GROW,
                            GrowKind::EffectAdd => {
                                has_add_only = true;
                            }
                            GrowKind::EffectChange | GrowKind::PlayEffectTriggerChange => {
                                has_rewrite = true;
                            }
                            GrowKind::CardStatusEnchantChange => {
                                let se_id = s(&m["statusEnchantId"]);
                                if !se_id.is_empty() {
                                    fc.growth_enchant = fm_ref.enchant_by_id.get(se_id).copied().unwrap_or(NONE16);
                                }
                            }
                            GrowKind::LessonAdd | GrowKind::LessonCountAdd | GrowKind::StatusEnchantAdd => {}
                            GrowKind::Other => {
                                let ty = raw_gt.strip_prefix("ProduceCardGrowEffectType_").unwrap_or(raw_gt);
                                if ty.starts_with("Cost") {
                                    return Err(format!("unsupported cost grow {raw_gt}"));
                                }
                            }
                        }
                    }
                }
                if has_rewrite || has_add_only {
                    let start = round.custom_play_rules.len();
                    for m in custom_mods.iter().chain(added_mods.iter()) {
                        let gk = GrowKind::parse(s(&m["growType"]));
                        match gk {
                            GrowKind::EffectChange if !s(&m["effectId"]).is_empty() => {
                                let new_eidx = e.master.effect_index(s(&m["effectId"])).ok_or_else(|| "eff_change".to_string())? as u16;
                                for v in arr(&m["targetEffectIds"]) {
                                    if let Some(tidx) = e.master.effect_index(s(v)) {
                                        round.custom_play_rules.push(FastCustomRule {
                                            kind: 1,
                                            target_idx: tidx as u16,
                                            effect_idx: new_eidx,
                                            trigger_idx: NONE16,
                                        });
                                    }
                                }
                            }
                            GrowKind::PlayEffectTriggerChange if !s(&m["triggerId"]).is_empty() => {
                                let new_tidx = e.master.trigger_index(s(&m["triggerId"])).ok_or_else(|| "trig_change".to_string())? as u16;
                                let tlist = arr(&m["targetTriggerIds"]);
                                if tlist.is_empty() {
                                    round.custom_play_rules.push(FastCustomRule {
                                        kind: 2,
                                        target_idx: NONE16,
                                        effect_idx: NONE16,
                                        trigger_idx: new_tidx,
                                    });
                                } else {
                                    for v in tlist {
                                        if let Some(tidx) = e.master.trigger_index(s(v)) {
                                            round.custom_play_rules.push(FastCustomRule {
                                                kind: 2,
                                                target_idx: tidx as u16,
                                                effect_idx: NONE16,
                                                trigger_idx: new_tidx,
                                            });
                                        }
                                    }
                                }
                            }
                            GrowKind::EffectAdd if !s(&m["effectId"]).is_empty() => {
                                let eidx = e.master.effect_index(s(&m["effectId"])).ok_or_else(|| "eff_add".to_string())? as u16;
                                let tidx = if !s(&m["triggerId"]).is_empty() {
                                    e.master.trigger_index(s(&m["triggerId"])).ok_or_else(|| "trig_add".to_string())? as u16
                                } else {
                                    NONE16
                                };
                                round.custom_play_rules.push(FastCustomRule {
                                    kind: 0,
                                    target_idx: NONE16,
                                    effect_idx: eidx,
                                    trigger_idx: tidx,
                                });
                            }
                            _ => {}
                        }
                    }
                    fc.custom_plays_start = start as u16;
                    fc.custom_plays_len = (round.custom_play_rules.len() - start) as u8;
                    if fc.custom_plays_len > 0 {
                        fc.flags |= CARD_HAS_CUSTOM_PLAYS;
                    }
                }
                // Compile native integer search grow IDs (replaces Arc<Card> fallback completely!)
                let sg_start = round.card_search_grows.len() as u32;
                for gid in card
                    .captured_ids()
                    .unwrap_or_default()
                    .iter()
                    .chain(card.dynamic_ids().iter())
                {
                    if let Some(&gi) = fm_ref.grow_by_id.get(s(gid)) {
                        round.card_search_grows.push(gi);
                    }
                }
                let sg_len = (round.card_search_grows.len() as u32 - sg_start) as u16;
                if sg_len > 0 || (fc.flags & CARD_INITIAL_GROW) != 0 {
                    fc.flags |= CARD_HAS_SEARCH_GROW;
                    if sg_len > 0 {
                        let slot = round.card_search_grows_spans.len();
                        if slot < NONE8 as usize {
                            round.card_search_grows_spans.push((sg_start, sg_len));
                            fc.grown_slot = slot as u8;
                        } else {
                            overflow
                                .get_or_insert_with(|| Box::new(OverflowState::default()))
                                .grown_slot_ov
                                .push((ci as u16, sg_start, sg_len));
                        }
                    }
                }
                if has_rewrite
                    || has_add_only
                    || fc.play_trigger_override != NONE16
                    || fc.play_move_override != MovePos::Default
                    || custom_mods.iter().any(|m| GrowKind::parse(s(&m["growType"])) == GrowKind::CardStatusEnchantChange)
                {
                    if fc.grown_slot == NONE8 {
                        let slot = round.card_search_grows_spans.len();
                        if slot < NONE8 as usize {
                            round.card_search_grows_spans.push((0, 0));
                            fc.grown_slot = slot as u8;
                        }
                    }
                    if fc.grown_slot != NONE8 {
                        let gs = fc.grown_slot;
                        let opening_ench = custom_mods
                            .iter()
                            .rev()
                            .find(|m| GrowKind::parse(s(&m["growType"])) == GrowKind::CardStatusEnchantChange)
                            .and_then(|m| {
                                let eid = s(&m["statusEnchantId"]);
                                (!eid.is_empty() && !arr(&e.master.enchant(eid)["produceCardGrowEffectIds"]).is_empty())
                                    .then(|| fm_ref.enchant_by_id.get(eid).copied())
                                    .flatten()
                            })
                            .unwrap_or(NONE16);
                        round.custom_up_variants.push(CustomUpVariant {
                            grown_slot: gs,
                            up: card.upgrade_count() as i8,
                            rules_start: fc.custom_plays_start,
                            rules_len: fc.custom_plays_len,
                            growth_enchant: opening_ench,
                            play_trigger: fc.play_trigger_override,
                            play_move: fc.play_move_override,
                        });
                        let captured_strs: Vec<&str> = card
                            .captured_ids()
                            .unwrap_or_default()
                            .iter()
                            .map(s)
                            .collect();
                        for alt_up in 0..=3 {
                            if alt_up == card.upgrade_count()
                                || e.master.form_index_of(card.id(), alt_up).is_none()
                            {
                                continue;
                            }
                            let alt_mods: Vec<crate::Cell> = if !captured_strs.is_empty() {
                                if let Ok(Some(ids)) = e.master.rebind_grows(
                                    card.id(),
                                    alt_up,
                                    card.customize_count(),
                                    &captured_strs,
                                ) {
                                    ids.into_iter().map(|gid| e.master.grow(gid).clone()).collect()
                                } else {
                                    custom_mods.to_vec()
                                }
                            } else if card.customize_count() > 0 {
                                let cust = e.master.customization(
                                    card.id(),
                                    alt_up,
                                    card.customize_count(),
                                    card.customize_path(false),
                                );
                                arr(&cust["modifiers"]).to_vec()
                            } else {
                                Vec::new()
                            };
                            let var = round.compile_custom_variant(
                                &e.master,
                                fm_ref,
                                gs,
                                alt_up as i8,
                                &alt_mods,
                                added_mods,
                            );
                            round.custom_up_variants.push(var);
                        }
                    }
                }
            }
            if ci < MAX_CARDS {
                st.cards[ci] = fc;
            } else {
                overflow.get_or_insert_with(|| Box::new(OverflowState::default())).extra_cards.push(fc);
            }
        }

        // Import statuses
        for row in e.statuses.iter() {
            let Some(kind) = StatusKind::parse(row.kind()) else {
                continue;
            };
            match kind {
                StatusKind::concentration => {
                    st.concentration += row.value();
                }
                StatusKind::review => {
                    st.review += row.value();
                    if row.value() > 0 {
                        st.review_grant_turn = row.granted_turn() as i16;
                    }
                }
                StatusKind::enthusiastic => {
                    st.aggressive += row.value();
                }
                StatusKind::playableValueAdd => {
                    st.playable_add += row.value() as i16;
                    if row.ticks_on_grant() { st.playable_add_tick = true; }
                    st.playable_add_grant = row.granted_turn() as i16;
                }
                _ => {
                    let sidx = if row.search_id().is_empty() {
                        NONE16
                    } else {
                        e.master.search_index(row.search_id()).map_or(NONE16, |x| x as u16)
                    };
                    let mut flags = 0u8;
                    if row.ticks_on_grant() { flags |= LAYER_TICK_ON_GRANT; }
                    if row.uses_truthy() { flags |= LAYER_USES_TRUTHY; }
                    let fl = FastLayer {
                        kind: kind as u8,
                        flags,
                        search_idx: sidx,
                        value: row.value(),
                        turns: row.turns() as i16,
                        grant_turn: row.granted_turn() as i16,
                        uses: row.uses() as i16,
                        used: row.used() as i16,
                    };
                    if (st.n_layers as usize) < MAX_LAYERS {
                        st.layers[st.n_layers as usize] = fl;
                        st.n_layers += 1;
                    } else {
                        overflow.get_or_insert_with(|| Box::new(OverflowState::default())).extra_layers.push(fl);
                    }
                    st.layer_mask |= kind.bit();
                }
            }
        }

        // Import enchantments (first 48 inline, extra in overflow)
        for (ei, enc) in e.enchantments.iter().enumerate() {
            let fe = if enc.is_null() {
                FastEnchant::default()
            } else {
                let r = enc.rule();
                let ph = PhaseKind::parse(&r.phase);
                let eff_start = round.opening_enchant_effects.len() as u32;
                for ef in r.effects.iter() {
                    match ef {
                        EnchantEffect::Bound(EffectBinding::Master(idx)) => {
                            round.opening_enchant_effects.push(*idx as u16);
                        }
                        EnchantEffect::Bound(EffectBinding::Inline(row)) => {
                            let eidx = round.compile_inline_effect(&row.row, &e.master, fm_ref);
                            round.opening_enchant_effects.push(eidx);
                        }
                        EnchantEffect::Unknown(id) => {
                            let eidx = round.push_unmodeled_inline_effect(format!("enchant {} references unknown effect {id}", r.id));
                            round.opening_enchant_effects.push(eidx);
                        }
                    }
                }
                let eff_len = (round.opening_enchant_effects.len() as u32 - eff_start) as u16;
                let cl_start = round.opening_enchant_clauses.len() as u32;
                if let Some(cl_list) = &r.clauses {
                    for cl in cl_list.iter() {
                        let kind = parse_clause_kind(&cl.kind);
                        let sidx = if cl.search_id.is_empty() {
                            NONE16
                        } else {
                            e.master.search_index(&cl.search_id).map_or(NONE16, |x| x as u16)
                        };
                        let need = if matches!(kind, ClauseKind::PlayCardLesson | ClauseKind::PlayCardSkill) && cl.need == 0 {
                            1
                        } else {
                            cl.need
                        };
                        round.opening_enchant_clauses.push(FastClause {
                            kind,
                            need,
                            negated: cl.negated,
                            less: cl.kind.ends_with("LessMultiple") || cl.kind.as_ref() == "RemainingTurn",
                            search_idx: sidx,
                        });
                    }
                } else if !r.field_status_type.is_empty() {
                    let kind = parse_clause_kind(&r.field_status_type);
                    let sidx = r.field_status_search_idx.map_or(NONE16, |x| x as u16);
                    let need = if matches!(
                        kind,
                        ClauseKind::NoStance
                            | ClauseKind::NoBlock
                            | ClauseKind::ConcentrationUp
                            | ClauseKind::PreservationUp
                            | ClauseKind::FullPowerUp
                            | ClauseKind::OverPreservationUp
                            | ClauseKind::ParameterBuff
                            | ClauseKind::StaminaConsumptionDown
                            | ClauseKind::PlayCardLesson
                            | ClauseKind::PlayCardSkill
                    ) && r.field_status_value == 0
                    {
                        1
                    } else {
                        r.field_status_value
                    };
                    round.opening_enchant_clauses.push(FastClause {
                        kind,
                        need,
                        negated: false,
                        less: r.field_status_type.ends_with("LessMultiple") || r.field_status_type.as_ref() == "RemainingTurn",
                        search_idx: sidx,
                    });
                }
                let cl_len = (round.opening_enchant_clauses.len() as u32 - cl_start) as u16;
                let grows_start = round.opening_enchant_grows.len() as u32;
                for gid in r.grow_effect_ids.iter() {
                    if let Some(&gidx) = fm_ref.grow_by_id.get(gid.as_ref()) {
                        round.opening_enchant_grows.push(gidx);
                    }
                }
                let grows_len = (round.opening_enchant_grows.len() as u32 - grows_start) as u16;
                let open_idx = round.opening_enchants.len() as u16;
                round.opening_enchant_ids.push(Arc::from(r.id.as_ref()));
                round.opening_enchants.push(FastEnchantDef {
                    trigger_idx: NONE16,
                    phase: ph,
                    value: r.value,
                    play_search_idx: r.play_search_idx.map_or(NONE16, |x| x as u16),
                    play_search_is_self: r.play_search_is_self,
                    lesson_attr: attr_code(&r.lesson),
                    watch: WatchKind::parse(r.watch),
                    watch_attr: attr_code(r.attribute),
                    effects_start: eff_start,
                    effects_len: eff_len,
                    grows_start,
                    grows_len,
                    default_charges: -1,
                    per_turn_limit: r.per_turn_limit as i8,
                    clauses_start: cl_start,
                    clauses_len: cl_len,
                });
                let mut ft_mask = 0u32;
                if let Some(ft) = &r.fire_turns {
                    for &t in ft.iter() {
                        if t >= 0 && t < 32 {
                            ft_mask |= 1u32 << t;
                        }
                    }
                }
                let mut flags = ENC_IS_OPENING;
                if r.from_item { flags |= ENC_FROM_ITEM; }
                if r.from_drink { flags |= ENC_FROM_DRINK; }
                if r.encore { flags |= ENC_ENCORE; }
                if enc.pending { flags |= ENC_PENDING; }
                if r.card_provided { flags |= ENC_CARD_PROVIDED; }
                let owner_u8 = match r.card {
                    Some(c) if c < NONE8 as usize => c as u8,
                    Some(c) => {
                        overflow
                            .get_or_insert_with(|| Box::new(OverflowState::default()))
                            .enchant_owners_ov
                            .push((ei, c as u16));
                        NONE8
                    }
                    None => NONE8,
                };
                let wk = WatchKind::parse(r.watch);
                if wk != WatchKind::None
                    && (ph == PhaseKind::ExamReviewUpInterval
                        || ph == PhaseKind::ExamStatusChange
                        || ph == PhaseKind::Other)
                {
                    st.watch_present |= 1u8 << (wk as u8);
                }
                FastEnchant {
                    def_idx: open_idx,
                    phase: ph as u8,
                    flags,
                    owner_card: owner_u8,
                    per_turn_limit: r.per_turn_limit as i8,
                    charges: enc.charges.map_or(-1, |v| v as i16),
                    count: enc.count as i16,
                    reg_turn: enc.registered_turn as i16,
                    fired_turn: enc.fired_turn as i16,
                    fired_this_turn: enc.fired_this_turn as i8,
                    count_turn: enc.count_turn.map_or(-1, |v| v as i8),
                    last_start_turn: enc.last_start_play_turn.map_or(-1, |v| v as i8),
                    expires_turn: r.expires_turn.map_or(i16::MAX, |v| v as i16),
                    fire_turns_mask: ft_mask,
                }
            };
            if ei < MAX_ENCHANTS {
                st.enchants[ei] = fe;
                if (fe.flags & ENC_DEAD) == 0 && (fe.phase as usize) < PHASE_COUNT {
                    st.phase_masks[fe.phase as usize] |= 1u64 << ei;
                }
                st.n_enchants = (ei + 1) as u8;
            } else {
                let ov = overflow.get_or_insert_with(|| Box::new(OverflowState::default()));
                if (fe.flags & ENC_DEAD) == 0 && (fe.phase as usize) < PHASE_COUNT {
                    ov.extra_phase_present |= 1u32 << (fe.phase as u32);
                }
                ov.extra_enchants.push(fe);
            }
        }

        // Import scheduled timers (first 16 inline, extra in overflow)
        for (si, sc) in e.scheduled.iter().enumerate() {
            let eidx = match &sc.effect {
                EffectBinding::Master(i) => *i as u16,
                EffectBinding::Inline(row) => round.compile_inline_effect(&row.row, &e.master, fm_ref),
            };
            let phase = match sc.phase.name() {
                "" | "turnStart" => 0,
                "turnEnd" => 1,
                _ => 0,
            };
            let src = match sc.source.as_deref() {
                Some("item") => 1,
                Some("gimmick") => 2,
                Some("drink") => 3,
                Some("card") => 4,
                Some("enchant") => 5,
                _ => 0,
            };
            let fsc = FastSched {
                at_turn: sc.at,
                phase,
                src,
                effect_idx: eidx,
            };
            if si < MAX_SCHED {
                st.sched[si] = fsc;
                st.n_sched = (si + 1) as u8;
            } else {
                overflow.get_or_insert_with(|| Box::new(OverflowState::default())).extra_sched.push(fsc);
            }
        }

        if !e.unsupported.is_empty() {
            overflow
                .get_or_insert_with(|| Box::new(OverflowState::default()))
                .unmodeled = e.unsupported.clone();
        }

        Ok(Self {
            master: Arc::clone(&e.master),
            fm: fm_ptr,
            round: Arc::new(round),
            select_rec: std::ptr::null_mut(),
            overflow,
            observer,
            selector,
            st,
        })
    }
}

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
    /// Capture a lightweight typed `AuditFrame` directly from `SimCore<O, S>`.
    #[cold]
    #[inline(never)]
    pub fn capture_audit_frame(&self) -> AuditFrame {
        let snap_pile = |cards: &[u16]| -> Vec<AuditCardSnap> {
            cards
                .iter()
                .map(|&c| {
                    let fc = self.card_ref(c);
                    let (guid, fixed_deck_order) = self.observer.card_audit_info(c);
                    AuditCardSnap {
                        form_idx: fc.form_idx,
                        guid,
                        up: fc.up,
                        cust_count: fc.cust_count,
                        fixed_deck_order,
                    }
                })
                .collect()
        };
        let piles = self.copy_piles_u16();
        let (played_turn_ordinal, played_forced) = self.observer.played_tail_info(self.st.turn);
        AuditFrame {
            turn: self.st.turn,
            rng: self.st.rng,
            block: self.st.block,
            stamina: self.st.stamina,
            score: self.score_of(),
            score_by_attr: self.st.score_by_attr,
            review: self.st.review,
            concentration: self.st.concentration,
            enthusiastic: self.st.aggressive,
            full_power_point: self.st.full_power_point,
            full_power_point_sum: self.st.full_power_point_sum,
            playable_value_add: self.st.playable_add as i32,
            stance_ty: self.st.stance_ty,
            stance_step: self.st.stance_step,
            stance_change_total: self.st.stance_counts[4],
            played_turn_ordinal,
            wire: O::wire_snapshot(self, true),
            played_forced,
            pools: [
                snap_pile(&piles[0]),
                snap_pile(&piles[1]),
                snap_pile(&piles[2]),
                snap_pile(&piles[3]),
                snap_pile(&piles[4]),
            ],
        }
    }
}

pub(crate) fn parse_clause_kind(kind_str: &str) -> ClauseKind {
    match kind_str {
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
    }
}
