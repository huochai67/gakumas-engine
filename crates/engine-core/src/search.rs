//! Lightweight in-process multi-threaded GNRPA + PIMC search (both open-info and blind-play).
//! Supports live Select sampling inside rollouts (strictly recorded for independent replay)
//! and cap-aware secondary ranking (save drinks -> keep stamina -> fewer turns).
mod belief;
mod drink_timing;
pub(crate) mod endgame;
pub mod ismcts;
pub mod open;
pub mod route;
pub(crate) mod strata;

/// Optimization objective for exam and lesson search.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum SearchObjective {
    /// Maximize terminal score (clamped at `limit_border` when `limit_border > 0`);
    /// ties are broken by remaining drinks > remaining stamina > fewer turns > raw score.
    #[default]
    MaxScore,
    /// First reach at least `target` score (`score >= target`).
    /// - If unachievable: maximize score (then remaining drinks > stamina > fewer turns).
    /// - Once achieved: maximize remaining drinks > remaining stamina > fewer turns > overflow score.
    ///   When drinks are omitted from the board, `drinks_remaining == 0`, directly maximizing ending stamina.
    TargetScore { target: i32 },
}

impl SearchObjective {
    #[inline]
    pub const fn target_score(target: i32) -> Self {
        Self::TargetScore { target }
    }

    #[inline]
    pub const fn target(self) -> Option<i32> {
        match self {
            Self::MaxScore => None,
            Self::TargetScore { target } => Some(target),
        }
    }

    #[inline]
    pub const fn is_max_score(self) -> bool {
        matches!(self, Self::MaxScore)
    }

    #[inline]
    pub const fn is_achieved(self, score: i32) -> bool {
        match self {
            Self::MaxScore => false,
            Self::TargetScore { target } => score >= target,
        }
    }
}

/// Unified solver options for open-information GNRPA search.
#[derive(Clone, Copy, Debug)]
pub struct SolveOptions {
    pub budget_ms: u64,
    pub threads: usize,
    pub level: u8,
    pub inner_iter: usize,
    pub seed: u32,
    pub objective: SearchObjective,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            budget_ms: 350,
            threads: 1,
            level: 2,
            inner_iter: 20,
            seed: 1,
            objective: SearchObjective::MaxScore,
        }
    }
}

thread_local! {
    static ACTIVE_OBJECTIVE: std::cell::Cell<SearchObjective> =
        const { std::cell::Cell::new(SearchObjective::MaxScore) };
}

#[inline]
fn active_objective() -> SearchObjective {
    ACTIVE_OBJECTIVE.with(std::cell::Cell::get)
}

struct ObjectiveGuard(SearchObjective);

impl ObjectiveGuard {
    fn enter(obj: SearchObjective) -> Self {
        let prev = ACTIVE_OBJECTIVE.with(|slot| slot.replace(obj));
        Self(prev)
    }
}

impl Drop for ObjectiveGuard {
    fn drop(&mut self) {
        ACTIVE_OBJECTIVE.with(|slot| slot.set(self.0));
    }
}

const TARGET_MET_MIX: u64 = 0x0000_d1b5_4a32_d192;

use crate::*;
use crate::sim::{
    ExplicitQueueSelect, LiveSamplingSelect, NoopObserver, SelectCand, SelectMeta, SimCore,
};
use std::cell::RefCell;

pub(crate) type LiveSim = SimCore<NoopObserver, LiveSamplingSelect>;
pub(crate) type StrictSim = SimCore<NoopObserver, ExplicitQueueSelect>;

#[inline]
fn live_selector(active: bool) -> LiveSamplingSelect {
    LiveSamplingSelect {
        active,
        select_fired: false,
        auto_deck_hold_init_len: AUTO_DECK_HOLD_INIT_LEN.with(std::cell::Cell::get),
        sampler: Some(sample_select_live_sim),
        ctx: std::ptr::null_mut(),
    }
}

#[inline]
fn to_live_sim(e: &Engine) -> Option<LiveSim> {
    LiveSim::try_from_engine_with(e, NoopObserver, live_selector(false)).ok()
}

#[inline]
fn to_strict_sim(sim: &LiveSim, hosted_verify: bool) -> StrictSim {
    let mut sel = ExplicitQueueSelect::default();
    if hosted_verify {
        sel.auto_deck_hold_init_len = AUTO_DECK_HOLD_INIT_LEN.with(std::cell::Cell::get);
        sel.verify_hosted_hold = true;
    }
    sim.clone_with_selector(sel)
}
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Default)]
struct IdentityHasher(u64);
impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x100000001b3) ^ (b as u64);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        // Fibonacci mixing distributes turn/flag bits into top 7 bits for SwissTable SIMD H2 tags.
        self.0 = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}
type PolicyMap = HashMap<u64, f32, BuildHasherDefault<IdentityHasher>>;

const fn fnv1a_const(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x100000001b3);
        i += 1;
    }
    h
}

const END_ACTION_TAG: u64 = fnv1a_const(0xcbf29ce484222325 ^ 0x1111_2222_3333_4444, b"__END__");

#[inline]
fn stance_code_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(e: &SimCore<O, S>) -> u64 {
    match (e.stance_ty(), e.stance_step()) {
        (0, _) => 0,
        (1, s) if s <= 1 => 1,
        (1, _) => 2,
        (2, s) if s <= 1 => 3,
        (2, _) => 4,
        (3, _) => 5,
        (4, _) => 6,
        _ => 7,
    }
}

#[inline]
fn move_code_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(e: &SimCore<O, S>, action: i32) -> u64 {
    move_key_sim(e, action, move_context_sim::<false, O, S>(e))
}

#[inline]
fn move_context_sim<const PHASE: bool, O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(e: &SimCore<O, S>) -> u64 {
    let (time, slot) = if PHASE {
        let left = e.limit_turn() - e.turn();
        let phase = if left <= 1 { 2 } else if e.turn() <= e.limit_turn() / 2 { 0 } else { 1 };
        (phase, e.remaining_plays().clamp(0, 2))
    } else {
        (e.turn().clamp(0, 63), e.play_count().clamp(0, 7))
    };
    ((time as u64) << 57)
        | (stance_code_sim(e) << 54)
        | ((slot as u64) << 51)
        | ((e.nn_has_layer(crate::status::Kind::effectPlayCountBuff) as u64) << 50)
        | (((e.full_power_point() >= 7) as u64) << 49)
}

#[inline]
fn move_key_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(e: &SimCore<O, S>, action: i32, context: u64) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    let mut tag = if action == -1 {
        END_ACTION_TAG
    } else if action >= 0 {
        if let Some((_, id_hash, up, cust, _)) = e.hand_card_info(action as usize) {
            id_hash
                ^ ((up.clamp(0, 15) as u64) << 44)
                ^ ((cust.clamp(0, 15) as u64) << 40)
        } else {
            FNV_OFFSET ^ (action as u64)
        }
    } else {
        let slot = (-2_i64 - action as i64) as usize;
        if slot < e.drinks_len() {
            e.drink_id_hash(slot)
        } else {
            FNV_OFFSET ^ 0x9999_aaaa_bbbb_cccc
        }
    };
    if active_objective().is_achieved(e.score_of()) {
        tag ^= TARGET_MET_MIX;
    }
    (tag & 0x0001_ffff_ffff_ffff) | context
}

#[inline]
fn move_bias_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(e: &SimCore<O, S>, action: i32, has_playable_card: bool) -> f32 {
    use crate::sim::master::{FORM_IS_ACT, FORM_IS_MEN, FORM_IS_TRB};
    if active_objective().is_achieved(e.score_of()) {
        if action == -1 {
            return 0.85;
        }
        if action <= -2 {
            return -2.2;
        }
        let Some((_, _, _, _, flags)) = e.hand_card_info(action as usize) else {
            return 0.0;
        };
        if (flags & FORM_IS_TRB) != 0 {
            return -1.8;
        }
        if (flags & FORM_IS_MEN) != 0 {
            return 0.15;
        }
        if (flags & FORM_IS_ACT) != 0 {
            return -0.35;
        }
        return 0.0;
    }
    if action == -1 {
        if has_playable_card { -2.8 } else { 0.0 }
    } else if action <= -2 {
        let rem = e.limit_turn() - e.turn();
        if rem > 2 { -0.5 } else { 0.15 }
    } else {
        let Some((_, _, _, _, flags)) = e.hand_card_info(action as usize) else {
            return 0.0;
        };
        if (flags & FORM_IS_TRB) != 0 {
            return -1.8;
        }
        if e.turn() + 1 >= e.limit_turn() {
            if (flags & FORM_IS_ACT) != 0 { return 0.45; }
            if (flags & FORM_IS_MEN) != 0 { return -0.25; }
        } else if e.turn() * 2 <= e.limit_turn() && (flags & FORM_IS_MEN) != 0 {
            return 0.25;
        }
        0.0
    }
}

#[inline]
fn select_candidate_code_sim(turn: i32, effect_tag: u64, c: SelectCand) -> u64 {
    let t = (turn.clamp(0, 63) as u64) << 57;
    let h = (effect_tag ^ c.id_hash.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ ((c.up.clamp(0, 15) as u64) << 44)
        ^ ((c.cust_count.clamp(0, 15) as u64) << 40);
    (h & 0x01ff_ffff_ffff_ffff) | (1u64 << 63) | t
}

#[inline]
fn select_stop_code_sim(turn: i32, effect_tag: u64, picked_so_far: usize) -> u64 {
    let t = (turn.clamp(0, 63) as u64) << 57;
    let h = effect_tag ^ 0x5709_5709_0000_0000 ^ (picked_so_far as u64);
    (h & 0x01ff_ffff_ffff_ffff) | (1u64 << 63) | t
}

#[inline]
fn legal_actions_into_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(
    e: &mut SimCore<O, S>,
    out: &mut Vec<i32>,
) -> bool {
    legal_menu_sim(e, out).0
}

#[inline]
#[allow(dead_code)]
fn move_code(e: &Engine, action: i32) -> u64 {
    move_key(e, action, move_context::<false>(e))
}

#[inline]
#[allow(dead_code)]
fn stance_code(e: &Engine) -> u64 {
    // Distinguish all 8 meaningful stance states (incl. step 1 vs step 2 for Concentration
    // and Preservation!) in the exact same 3 bits.
    match (e.stance.ty, e.stance.step) {
        (0, _) => 0,
        (1, s) if s <= 1 => 1, // Concentration 1
        (1, _) => 2,           // Concentration 2
        (2, s) if s <= 1 => 3, // Preservation 1
        (2, _) => 4,           // Preservation 2
        (3, _) => 5,           // FullPower
        (4, _) => 6,           // OverPreservation
        _ => 7,
    }
}

// Keep the learned weights separate: the fine policy can memorize a particular
// turn; the phase policy transfers a setup/conversion preference to other draws.
#[inline]
#[allow(dead_code)]
fn move_context<const PHASE: bool>(e: &Engine) -> u64 {
    let (time, slot) = if PHASE {
        let left = e.limit_turn - e.turn;
        let phase = if left <= 1 { 2 } else if e.turn <= e.limit_turn / 2 { 0 } else { 1 };
        (phase, e.remaining_plays().clamp(0, 2))
    } else { (e.turn.clamp(0, 63), e.play_count.clamp(0, 7)) };
    ((time as u64) << 57) | (stance_code(e) << 54)
        | ((slot as u64) << 51) | ((e.has("effectPlayCountBuff") as u64) << 50)
        | (((e.full_power_point >= 7) as u64) << 49)
}

#[inline]
#[allow(dead_code)]
fn move_key(e: &Engine, action: i32, context: u64) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    let tag = if action == -1 {
        END_ACTION_TAG
    } else if action >= 0 {
        let idx = action as usize;
        if let Some(&cid) = e.pools.hand.get(idx) {
            let card = e.card(cid);
            card.id_hash()
                ^ ((card.upgrade_count().clamp(0, 15) as u64) << 44)
                ^ ((card.customize_count().clamp(0, 15) as u64) << 40)
        } else {
            FNV_OFFSET ^ (action as u64)
        }
    } else {
        let slot = (-2_i64 - action as i64) as usize;
        e.drinks.get(slot).map_or(FNV_OFFSET ^ 0x9999_aaaa_bbbb_cccc, Drink::id_hash)
    };
    (tag & 0x0001_ffff_ffff_ffff) | context
}

#[inline]
fn move_bias(e: &Engine, action: i32, has_playable_card: bool) -> f32 {
    if action == -1 {
        if has_playable_card {
            -2.8
        } else {
            0.0
        }
    } else if action <= -2 {
        let rem = e.limit_turn - e.turn;
        if rem > 2 {
            -0.5
        } else {
            0.15
        }
    } else {
        let Some(&cid) = e.pools.hand.get(action as usize) else {
            return 0.0;
        };
        let card = e.card(cid);
        if card.is_trouble() {
            return -1.8;
        }
        if e.turn + 1 >= e.limit_turn {
            if card.is_active() {
                return 0.45;
            }
            if card.is_mental() {
                return -0.25;
            }
        } else if e.turn * 2 <= e.limit_turn && card.is_mental() {
            return 0.25;
        }
        0.0
    }
}

/// Rank an already-legal public menu using the rollout policy's static preference.
/// Performs no simulation or sampling; ties retain menu order.
pub fn heuristic_choose_action(base: &Engine, legal_actions: &[i32]) -> Option<i32> {
    let (&first, rest) = legal_actions.split_first()?;
    let has_card = legal_actions.iter().any(|&action| action >= 0);
    let mut best = first;
    let mut best_bias = move_bias(base, first, has_card);
    for &action in rest {
        let bias = move_bias(base, action, has_card);
        if bias > best_bias {
            best = action;
            best_bias = bias;
        }
    }
    Some(best)
}

#[inline]
#[allow(dead_code)]
fn legal_actions_into(e: &mut Engine, out: &mut Vec<i32>) -> bool {
    legal_menu(e, out).0
}

/// The rollout policy needs to know whether there is a card; an exhaustive
/// search also needs to know whether a failed predicate hid any legal move.
#[inline]
fn legal_menu_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(
    e: &mut crate::sim::SimCore<O, S>,
    out: &mut Vec<i32>,
) -> (bool, bool) {
    out.clear();
    let u0 = e.unmodeled_len();
    let has_card = e.legal_actions(|a| out.push(a), None);
    (has_card, e.unmodeled_len() == u0)
}

#[allow(dead_code)]
fn legal_menu(e: &mut Engine, out: &mut Vec<i32>) -> (bool, bool) {
    out.clear();
    let mut complete = true;
    let mut has_card = false;
    if !e.is_finished() && e.play_count < e.playable_this_turn() {
        let hand_len = e.pools.hand.len();
        for i in 0..hand_len {
            match e.can_play_card(i) {
                Ok(true) => { out.push(i as i32); has_card = true; }
                Ok(false) => (),
                Err(_) => complete = false,
            }
        }
    }
    for (di, d) in e.drinks.iter().enumerate() {
        if d.uses > 0 {
            out.push(-2 - di as i32);
        }
    }
    out.push(-1);
    (has_card, complete)
}

/// Lexicographic line quality honoring the active `SearchObjective`:
/// - `MaxScore`: effective score (clamped to `limit_border` when > 0), then save drinks -> keep stamina -> fewer turns -> raw score.
/// - `TargetScore(t)`: achieving `score >= t` dominates; once achieved, save drinks -> keep stamina -> fewer turns -> overflow score.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct LineRank {
    achieved: bool,
    eff_score: i32,
    drinks_remaining: i32,
    stamina: i32,
    neg_turn: i32,
    score: i32,
}

impl LineRank {
    const MIN: Self = Self {
        achieved: false,
        eff_score: i32::MIN,
        drinks_remaining: i32::MIN,
        stamina: i32::MIN,
        neg_turn: i32::MIN,
        score: i32::MIN,
    };

    #[inline]
    fn from_metrics(
        score: i32,
        limit_border: i32,
        drinks_remaining: i32,
        stamina: i32,
        neg_turn: i32,
        objective: SearchObjective,
    ) -> Self {
        match objective {
            SearchObjective::MaxScore => {
                let capped = limit_border > 0 && score >= limit_border;
                let eff_score = if limit_border > 0 {
                    score.min(limit_border)
                } else {
                    score
                };
                Self {
                    achieved: capped,
                    eff_score,
                    drinks_remaining,
                    stamina,
                    neg_turn,
                    score,
                }
            }
            SearchObjective::TargetScore { target } => {
                let achieved = score >= target;
                let eff_score = if achieved { 0 } else { score };
                Self {
                    achieved,
                    eff_score,
                    drinks_remaining,
                    stamina,
                    neg_turn,
                    score,
                }
            }
        }
    }

    #[inline]
    fn of_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(
        e: &crate::sim::SimCore<O, S>,
    ) -> Self {
        Self::from_metrics(
            e.score_of(),
            e.limit_border(),
            e.drinks_remaining(),
            e.stamina(),
            -e.turn(),
            active_objective(),
        )
    }

    #[cfg(test)]
    #[inline]
    fn of(e: &Engine) -> Self {
        let score = e.score_of();
        let drinks_remaining: i32 = e.drinks.iter().map(|d| d.uses.max(0)).sum();
        Self::from_metrics(
            score,
            e.limit_border,
            drinks_remaining,
            e.stamina,
            -e.turn,
            active_objective(),
        )
    }
}

// Action and Select menus share one chronological option buffer; a forced
// decision adds neither options nor a boundary.
#[derive(Clone, Default)]
struct PolicySequence {
    options: Vec<(u64, f32)>,
    ends: Vec<(usize, usize)>, // exclusive option end, chosen index within the menu
}

impl PolicySequence {
    fn is_empty(&self) -> bool { self.ends.is_empty() }

    fn finish_menu(&mut self, chosen: usize) {
        self.ends.push((self.options.len(), chosen));
    }

    fn menus(&self) -> impl Iterator<Item = (&[(u64, f32)], usize)> {
        let mut start = 0;
        self.ends.iter().map(move |&(end, chosen)| {
            let options = &self.options[start..end];
            start = end;
            (options, chosen)
        })
    }
}

#[derive(Clone)]
pub struct RecordedCommand {
    pub action: i32,
    pub selects: Vec<Vec<usize>>,
}

#[derive(Clone)]
struct BestLine {
    rank: LineRank,
    first_action: i32,
    commands: Vec<RecordedCommand>,
    seq: PolicySequence,
}

impl BestLine {
    fn empty(default_action: i32) -> Self {
        Self {
            rank: LineRank::MIN,
            first_action: default_action,
            commands: Vec::new(),
            seq: PolicySequence::default(),
        }
    }
}

struct SearchStats {
    rollouts: u64,
    steps: u64,
}

#[inline]
fn sample_u32(rng: &mut u32) -> u32 {
    let mut x = *rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    if x == 0 {
        x = 0x9e37_79b9;
    }
    *rng = x;
    x
}

#[inline]
fn sample_f32(rng: &mut u32) -> f32 {
    (sample_u32(rng) >> 8) as f32 * (1.0 / 16_777_216.0)
}

#[inline(always)]
fn fast_exp_neg(x: f32) -> f32 {
    if x <= -16.0 {
        return 0.0;
    }
    let t = x * 1.44269504_f32;
    let k = t.floor() as i32;
    let f = t - k as f32;
    // Minimax cubic approximation to 2^f on [0, 1], exact at endpoints, max rel err < 5e-4.
    let poly = 1.0 + f * (0.6930321 + f * (0.2413797 + f * 0.0655882));
    f32::from_bits(((127 + k) as u32) << 23) * poly
}

const FAST_POL_CAP: usize = 2048;
const FAST_POL_MASK: usize = FAST_POL_CAP - 1;
const FAST_POL_MAX_LEN: usize = 1536;

/// Zero-allocation open-addressing policy table with O(len) sparse clear & copy.
pub(crate) struct PortfolioFastPolicy {
    keys: [u64; FAST_POL_CAP],
    vals: [f32; FAST_POL_CAP],
    used: [u16; FAST_POL_MAX_LEN],
    len: usize,
}

impl PortfolioFastPolicy {
    pub(crate) fn new_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        // Safe zero-initialization: keys=0 (empty), vals=0.0, used=0, len=0.
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        let n = self.len;
        if n == 0 {
            return;
        }
        if n <= 384 {
            for idx in 0..n {
                let slot = unsafe { *self.used.get_unchecked(idx) as usize };
                unsafe { *self.keys.get_unchecked_mut(slot) = 0; }
            }
        } else {
            self.keys.fill(0);
        }
        self.len = 0;
    }

    #[inline(always)]
    pub(crate) fn copy_from(&mut self, other: &Self) {
        let m = other.len;
        if m == 0 {
            self.clear();
            return;
        }
        if m <= 384 {
            self.clear();
            for idx in 0..m {
                let slot = unsafe { *other.used.get_unchecked(idx) as usize };
                unsafe {
                    *self.keys.get_unchecked_mut(slot) = *other.keys.get_unchecked(slot);
                    *self.vals.get_unchecked_mut(slot) = *other.vals.get_unchecked(slot);
                    *self.used.get_unchecked_mut(idx) = slot as u16;
                }
            }
            self.len = m;
            return;
        }
        self.keys.copy_from_slice(&other.keys);
        self.vals.copy_from_slice(&other.vals);
        self.used[..m].copy_from_slice(&other.used[..m]);
        self.len = m;
    }

    #[inline(always)]
    fn hash_slot(key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 53) as usize & FAST_POL_MASK
    }

    #[inline(always)]
    pub(crate) fn get(&self, raw_key: u64) -> f32 {
        if self.len == 0 {
            return 0.0;
        }
        let key = raw_key | 1;
        let mut i = Self::hash_slot(key);
        loop {
            let k = unsafe { *self.keys.get_unchecked(i) };
            if k == key {
                return unsafe { *self.vals.get_unchecked(i) };
            }
            if k == 0 {
                return 0.0;
            }
            i = (i + 1) & FAST_POL_MASK;
        }
    }

    #[inline(always)]
    pub(crate) fn add(&mut self, raw_key: u64, delta: f32) {
        let key = raw_key | 1;
        let mut i = Self::hash_slot(key);
        loop {
            let k = unsafe { *self.keys.get_unchecked(i) };
            if k == key {
                unsafe {
                    let v = self.vals.get_unchecked_mut(i);
                    *v = (*v + delta).clamp(-12.0, 12.0);
                }
                return;
            }
            if k == 0 {
                let n = self.len;
                if n < FAST_POL_MAX_LEN {
                    unsafe {
                        *self.keys.get_unchecked_mut(i) = key;
                        *self.vals.get_unchecked_mut(i) = delta.clamp(-12.0, 12.0);
                        *self.used.get_unchecked_mut(n) = i as u16;
                    }
                    self.len = n + 1;
                }
                return;
            }
            i = (i + 1) & FAST_POL_MASK;
        }
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub(crate) fn set_max(&mut self, raw_key: u64, val: f32) {
        let key = raw_key | 1;
        let clamped = val.clamp(-12.0, 12.0);
        let mut i = Self::hash_slot(key);
        loop {
            let k = unsafe { *self.keys.get_unchecked(i) };
            if k == key {
                unsafe {
                    let v = self.vals.get_unchecked_mut(i);
                    if clamped > *v {
                        *v = clamped;
                    }
                }
                return;
            }
            if k == 0 {
                let n = self.len;
                if n < FAST_POL_MAX_LEN {
                    unsafe {
                        *self.keys.get_unchecked_mut(i) = key;
                        *self.vals.get_unchecked_mut(i) = clamped;
                        *self.used.get_unchecked_mut(n) = i as u16;
                    }
                    self.len = n + 1;
                }
                return;
            }
            i = (i + 1) & FAST_POL_MASK;
        }
    }

    fn load_from_map(&mut self, map: &PolicyMap) {
        self.clear();
        for (&k, &v) in map {
            if v != 0.0 {
                self.add(k, v);
            }
        }
    }
}

fn adapt_fast(policy: &mut PortfolioFastPolicy, seq: &PolicySequence, alpha: f32) {
    let mut stack_probs = [0.0f32; 32];
    let mut heap_probs = Vec::new();
    for (options, chosen) in seq.menus() {
        let n = options.len();
        let probs: &mut [f32] = if n <= 32 {
            &mut stack_probs[..n]
        } else {
            heap_probs.resize(n, 0.0);
            &mut heap_probs[..n]
        };
        let mut max_w = f32::NEG_INFINITY;
        for (slot, &(code, bias)) in probs.iter_mut().zip(options.iter()) {
            let w = policy.get(code) + bias;
            if w > max_w {
                max_w = w;
            }
            *slot = w;
        }
        let mut sum = 0.0f32;
        for w in probs.iter_mut() {
            let e = fast_exp_neg(*w - max_w);
            *w = e;
            sum += e;
        }
        if sum <= 0.0 {
            continue;
        }
        let inv = 1.0 / sum;
        for (i, (&(code, _), &prob)) in options.iter().zip(probs.iter()).enumerate() {
            let delta = if i == chosen {
                alpha * (1.0 - prob * inv)
            } else {
                -alpha * (prob * inv)
            };
            policy.add(code, delta);
        }
    }
}

// Called only for genuine menus. Keep the summation and subtraction order
// identical for actions and Selects, including the last-index fallback.
#[inline]
fn sample_logits(weights: &mut [f32], max_w: f32, rng: &mut u32) -> usize {
    let mut total = 0.0;
    for w in weights.iter_mut() {
        *w = fast_exp_neg(*w - max_w);
        total += *w;
    }
    let mut pick = sample_f32(rng) * total;
    for (i, &p) in weights.iter().enumerate() {
        pick -= p;
        if pick <= 0.0 { return i; }
    }
    weights.len() - 1
}

#[derive(Clone, Copy)]
enum PolicyRef {
    Map(*const PolicyMap),
    Fast(*const PortfolioFastPolicy),
}

impl PolicyRef {
    #[inline(always)]
    unsafe fn get(self, code: u64) -> f32 {
        match self {
            Self::Map(p) => (*p).get(&code).copied().unwrap_or(0.0),
            Self::Fast(p) => (*p).get(code),
        }
    }
}

struct LiveSelectCtx {
    policy_ref: PolicyRef,
    prng: u32,
    seq: Option<PolicySequence>, // absent for callers that only consume replay picks
    weights: Vec<f32>,
    indexes: Vec<usize>,
    recorded: Vec<Vec<usize>>,
}

thread_local! {
    static LIVE_SELECT: RefCell<Option<LiveSelectCtx>> = const { RefCell::new(None) };
    static LIVE_SELECT_POOL: RefCell<(Vec<f32>, Vec<usize>, Vec<Vec<usize>>)> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    static PLAYOUT_ACTIONS: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
    static AUTO_DECK_HOLD_INIT_LEN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

impl LiveSelectCtx {
    fn new(policy: &PolicyMap, prng: u32, seq: Option<PolicySequence>) -> Self {
        Self::from_ref(PolicyRef::Map(policy), prng, seq)
    }

    fn new_fast(policy: &PortfolioFastPolicy, prng: u32, seq: Option<PolicySequence>) -> Self {
        Self::from_ref(PolicyRef::Fast(policy), prng, seq)
    }

    #[inline]
    fn from_ref(policy_ref: PolicyRef, prng: u32, seq: Option<PolicySequence>) -> Self {
        let (mut weights, mut indexes, mut recorded) = LIVE_SELECT_POOL.with_borrow_mut(|p| {
            (std::mem::take(&mut p.0), std::mem::take(&mut p.1), std::mem::take(&mut p.2))
        });
        weights.clear();
        indexes.clear();
        recorded.clear();
        Self { policy_ref, prng, seq, weights, indexes, recorded }
    }
}

pub(super) struct AutoDeckHoldGuard(Option<usize>);
impl AutoDeckHoldGuard {
    pub(super) fn set(init_len: Option<usize>) -> Self {
        let prev = AUTO_DECK_HOLD_INIT_LEN.with(|c| c.replace(init_len));
        Self(prev)
    }
}
impl Drop for AutoDeckHoldGuard {
    fn drop(&mut self) {
        AUTO_DECK_HOLD_INIT_LEN.with(|c| c.set(self.0));
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct HostedPicks {
    pub ranked_hold: bool,
    pub forced: bool,
    pub prompts: usize,
    /// The entire issued transcript agreed with independently chosen answers.
    pub matched_issued: bool,
}

/// Replay a completed command with no explicit Select. Do not consult a later
/// observation or choose among multiple answers except for the known hold rule.
pub fn replay_hosted_command(e: &mut Engine, action: i32, initial_deck_len: usize,
                             issued: Option<Vec<Vec<usize>>>) -> R<HostedPicks> {
    crate::wire::exec_replay_hosted_via_sim(e, action, initial_deck_len, issued)
}

struct LiveSelectGuard;
impl Drop for LiveSelectGuard {
    fn drop(&mut self) {
        if let Some(ctx) = LIVE_SELECT.with(|slot| slot.borrow_mut().take()) {
            LIVE_SELECT_POOL.with_borrow_mut(|p| {
                if ctx.weights.capacity() > p.0.capacity() { p.0 = ctx.weights; }
                if ctx.indexes.capacity() > p.1.capacity() { p.1 = ctx.indexes; }
                if ctx.recorded.capacity() > p.2.capacity() { p.2 = ctx.recorded; }
            });
        }
    }
}

/// Live Select sampler for `LiveSim = SimCore<NoopObserver, LiveSamplingSelect>`.
/// Zero `Cell`/string overhead: operates directly on integer `SelectCand` + `SelectMeta`.
fn sample_select_live_sim(
    _ctx: *mut (),
    candidates: &[SelectCand],
    min_u: usize,
    max_u: usize,
    meta: SelectMeta,
    auto_deck_hold_init_len: Option<usize>,
) -> Vec<usize> {
    let k = candidates.len();
    if let Some(init_len) = auto_deck_hold_init_len.filter(|_| meta.is_deck_hold) {
        let picked = crate::sim::pick_auto_deck_hold(candidates, min_u, max_u, init_len);
        let mut recorded_in_live = false;
        LIVE_SELECT.with(|slot| {
            if let Some(ctx) = slot.borrow_mut().as_mut() {
                ctx.recorded.push(picked.clone());
                recorded_in_live = true;
            }
        });
        if !recorded_in_live {
            route::record_fixed_select(&picked);
        }
        return picked;
    }

    LIVE_SELECT.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(ctx) = borrow.as_mut() else {
            return route::select(k, min_u, max_u);
        };

        if max_u == 0 {
            ctx.recorded.push(Vec::new());
            return Vec::new();
        }
        if min_u == k {
            let all: Vec<usize> = (0..k).collect();
            ctx.recorded.push(all.clone());
            return all;
        }

        // SAFETY: policy_ref points to the immutable policy alive on the calling
        // playout stack frame for the exact synchronous duration of `playout`.
        let policy_ref = ctx.policy_ref;
        let etag = meta.effect_tag;
        let destructive = meta.destructive;

        let mut prior_bias = [0.0f32; 32];
        if k > 1 {
            let limit_k = k.min(32);
            for (i, &c) in candidates.iter().take(limit_k).enumerate() {
                let quality = if c.is_trouble {
                    -1.0
                } else {
                    (c.up.clamp(0, 3) as f32) * 0.25 + (c.cust_count.clamp(0, 3) as f32) * 0.2
                };
                prior_bias[i] = if destructive { -quality } else { quality };
            }
        }

        let mut used = [false; 64];
        let mut picked = Vec::with_capacity(max_u);
        let weights = &mut ctx.weights;
        let indexes = &mut ctx.indexes;

        for pick_no in 0..max_u {
            weights.clear();
            indexes.clear();
            let mut max_w = f32::NEG_INFINITY;
            let mut offer = |index, code, bias| {
                let w = unsafe { policy_ref.get(code) } + bias;
                if w > max_w { max_w = w; }
                if let Some(seq) = &mut ctx.seq { seq.options.push((code, bias)); }
                weights.push(w);
                indexes.push(index);
            };

            for (i, &c) in candidates.iter().enumerate() {
                if used.get(i).copied().unwrap_or_else(|| picked.contains(&i)) {
                    continue;
                }
                let code = select_candidate_code_sim(meta.turn, etag, c);
                let bias = if i < 32 { prior_bias[i] } else { 0.0 };
                offer(i, code, bias);
            }
            if pick_no >= min_u {
                let code = select_stop_code_sim(meta.turn, etag, pick_no);
                let bias = if destructive { 0.2 } else { -0.35 };
                offer(k, code, bias);
            }
            let chosen = sample_logits(weights, max_w, &mut ctx.prng);
            if let Some(seq) = &mut ctx.seq { seq.finish_menu(chosen); }
            let idx = indexes[chosen];
            if idx == k { break; }
            if idx < used.len() { used[idx] = true; }
            picked.push(idx);
        }
        picked.sort_unstable();
        ctx.recorded.push(picked.clone());
        picked
    })
}

fn playout_with_temp<const PHASE: bool>(
    root: &LiveSim,
    policy: &PolicyMap,
    prng: &mut u32,
    root_filter: Option<&[i32]>,
    inv_temp: f32,
    stats: &mut SearchStats,
) -> BestLine {
    playout_with_bias::<PHASE>(root, policy, prng, root_filter, inv_temp, stats, |_, _| 0.0)
}

fn playout_with_bias<const PHASE: bool>(
    root: &LiveSim, policy: &PolicyMap, prng: &mut u32, root_filter: Option<&[i32]>,
    inv_temp: f32, stats: &mut SearchStats, extra: impl Fn(&LiveSim, i32) -> f32,
) -> BestLine {
    playout_bounded::<PHASE, false>(root, policy, prng, root_filter, inv_temp, stats, 0, extra, &mut DirectPath)
}

fn action_menu(b: &mut LiveSim, actions: &mut Vec<i32>, filter: Option<&[i32]>) -> bool {
    if let Some(allowed) = filter {
        actions.clear();
        actions.extend_from_slice(allowed);
        allowed.iter().any(|&a| a >= 0)
    } else {
        legal_actions_into_sim(b, actions)
    }
}

fn action_options<'a, const PHASE: bool>(
    b: &'a LiveSim, actions: &'a [i32], has_card: bool, extra: &'a impl Fn(&LiveSim, i32) -> f32,
) -> impl Iterator<Item = (u64, f32)> + 'a {
    let context = move_context_sim::<PHASE, _, _>(b);
    actions.iter().map(move |&a| (move_key_sim(b, a, context), move_bias_sim(b, a, has_card) + extra(b, a)))
}

fn draw_action<I: Iterator<Item = (u64, f32)>>(
    actions: &[i32], options: impl FnOnce() -> I, policy: &PolicyMap,
    prng: &mut u32, inv_temp: f32,
) -> Option<i32> {
    match actions {
        [] => None,
        [only] => {
            sample_u32(prng); // same tape as a one-element categorical draw
            Some(*only)
        }
        _ => Some(LIVE_SELECT.with_borrow_mut(|slot| {
            let ctx = slot.as_mut().unwrap();
            let seq = ctx.seq.as_mut().unwrap();
            let weights = &mut ctx.weights;
            weights.clear();
            let mut max_w = f32::NEG_INFINITY;
            for (code, bias) in options() {
                let w = (policy.get(&code).copied().unwrap_or(0.0) + bias) * inv_temp;
                max_w = max_w.max(w);
                seq.options.push((code, bias));
                weights.push(w);
            }
            let chosen = sample_logits(weights, max_w, prng);
            seq.finish_menu(chosen);
            actions[chosen]
        })),
    }
}

fn choose_direct<const PHASE: bool>(
    b: &mut LiveSim, actions: &mut Vec<i32>, filter: Option<&[i32]>, policy: &PolicyMap,
    prng: &mut u32, inv_temp: f32, extra: &impl Fn(&LiveSim, i32) -> f32,
) -> Option<i32> {
    let has_card = action_menu(b, actions, filter);
    draw_action(actions, || action_options::<PHASE>(b, actions, has_card, extra), policy, prng, inv_temp)
}

fn recorded_selects(b: &mut LiveSim) -> Vec<Vec<usize>> {
    if b.selector.select_fired {
        b.selector.select_fired = false;
        LIVE_SELECT.with_borrow_mut(|s| std::mem::take(&mut s.as_mut().unwrap().recorded))
    } else {
        Vec::new()
    }
}

// Monomorphized: an ordinary rollout has exactly one owned board, no trie
// allocations, cursor tags, or indirect calls in the sampling loop.
trait RolloutPath {
    type Position;
    fn start(&mut self, root: &LiveSim) -> Self::Position;
    fn board<'a>(&'a self, pos: &'a Self::Position) -> &'a LiveSim;
    fn finished(&self, pos: &Self::Position) -> bool { self.board(pos).is_finished() }
    fn choose<const PHASE: bool>(
        &mut self, pos: &mut Self::Position, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, prng: &mut u32, inv_temp: f32, extra: &impl Fn(&LiveSim, i32) -> f32,
    ) -> Option<i32>;
    fn step(&mut self, pos: &mut Self::Position, act: i32) -> Result<Vec<Vec<usize>>, crate::sim::FastErr>;
    fn learn(&mut self, policy: &mut PolicyMap, seq: &PolicySequence, alpha: f32) { adapt(policy, seq, alpha); }
    fn terminal(&mut self, _line: &BestLine, _policy: &PolicyMap) {}
}

thread_local! {
    static PLAYOUT_BOARD: RefCell<Option<LiveSim>> = const { RefCell::new(None) };
}

struct PlayoutBoard(Option<LiveSim>);

impl PlayoutBoard {
    #[inline]
    fn acquire(root: &LiveSim) -> Self {
        let mut b = PLAYOUT_BOARD.with_borrow_mut(Option::take).map_or_else(
            || root.clone(),
            |mut recycled| {
                recycled.reset_state_from(root);
                recycled
            },
        );
        b.selector = live_selector(true);
        Self(Some(b))
    }
}

impl std::ops::Deref for PlayoutBoard {
    type Target = LiveSim;
    #[inline]
    fn deref(&self) -> &LiveSim {
        self.0.as_ref().unwrap()
    }
}

impl std::ops::DerefMut for PlayoutBoard {
    #[inline]
    fn deref_mut(&mut self) -> &mut LiveSim {
        self.0.as_mut().unwrap()
    }
}

impl Drop for PlayoutBoard {
    #[inline]
    fn drop(&mut self) {
        if let Some(b) = self.0.take() {
            PLAYOUT_BOARD.with_borrow_mut(|slot| {
                if slot.is_none() {
                    *slot = Some(b);
                }
            });
        }
    }
}

struct DirectPath;
impl RolloutPath for DirectPath {
    type Position = PlayoutBoard;
    fn start(&mut self, root: &LiveSim) -> PlayoutBoard {
        PlayoutBoard::acquire(root)
    }
    fn board<'a>(&'a self, pos: &'a PlayoutBoard) -> &'a LiveSim { pos }
    fn choose<const PHASE: bool>(
        &mut self, b: &mut PlayoutBoard, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, prng: &mut u32, inv_temp: f32, extra: &impl Fn(&LiveSim, i32) -> f32,
    ) -> Option<i32> {
        choose_direct::<PHASE>(b, actions, filter, policy, prng, inv_temp, extra)
    }
    fn step(&mut self, b: &mut PlayoutBoard, act: i32) -> Result<Vec<Vec<usize>>, crate::sim::FastErr> {
        b.step(act)?;
        Ok(recorded_selects(b))
    }
}

fn playout_bounded<const PHASE: bool, const METERED: bool>(
    root: &LiveSim, policy: &PolicyMap, prng: &mut u32, root_filter: Option<&[i32]>,
    inv_temp: f32, stats: &mut SearchStats, end_steps: u64, extra: impl Fn(&LiveSim, i32) -> f32,
    path: &mut impl RolloutPath,
) -> BestLine {
    let max_depth = if METERED { end_steps.saturating_sub(stats.steps).min(120) as usize } else { 120 };
    if METERED && max_depth == 0 && !root.is_finished() { return BestLine::empty(-1); }
    stats.rollouts += 1;
    let mut pos = path.start(root);
    let mut actions = PLAYOUT_ACTIONS.with_borrow_mut(std::mem::take);
    actions.clear();
    let mut commands = Vec::with_capacity(40);
    let mut first_action = -1;
    let mut depth = 0usize;

    // The sampler owns the sequence throughout this rollout. Each step records
    // its action menu before b.step synchronously appends any Select menus.
    let init_seed = sample_u32(prng);
    LIVE_SELECT.with(|slot| {
        *slot.borrow_mut() = Some(LiveSelectCtx::new(policy, init_seed, Some(PolicySequence {
            options: Vec::with_capacity(192),
            ends: Vec::with_capacity(48),
        })));
    });
    let _guard = LiveSelectGuard;

    while !path.finished(&pos) && depth < max_depth {
        let filter = if depth == 0 { root_filter } else { None };
        let Some(act) = path.choose::<PHASE>(&mut pos, &mut actions, filter, policy, prng, inv_temp, &extra)
            else { break; };
        if depth == 0 { first_action = act; }
        stats.steps += 1;
        match path.step(&mut pos, act) {
            Ok(selects) => commands.push(RecordedCommand { action: act, selects }),
            // A failing command may have already mutated the board. Even if
            // that board now looks terminal, it is not a witness.
            Err(_) => {
                PLAYOUT_ACTIONS.with_borrow_mut(|buf| if actions.capacity() > buf.capacity() { *buf = actions; });
                return BestLine::empty(-1);
            }
        }
        depth += 1;
    }
    PLAYOUT_ACTIONS.with_borrow_mut(|buf| if actions.capacity() > buf.capacity() { *buf = actions; });
    let b = path.board(&pos);
    if !path.finished(&pos) || b.unmodeled_len() != root.unmodeled_len() {
        return BestLine::empty(-1);
    }
    let line = BestLine {
        rank: LineRank::of_sim(b),
        first_action,
        commands,
        seq: LIVE_SELECT.with_borrow_mut(|s| s.as_mut().unwrap().seq.take().unwrap()),
    };
    path.terminal(&line, policy);
    line
}

fn adapt(policy: &mut PolicyMap, seq: &PolicySequence, alpha: f32) {
    adapt_menus(policy, seq.menus(), alpha);
}

fn adapt_menus<'a>(policy: &mut PolicyMap, menus: impl Iterator<Item = (&'a [(u64, f32)], usize)>, alpha: f32) {
    adapt_menus_with(policy, menus, alpha, |_, _, _| {});
}

fn adapt_menus_with<'a>(policy: &mut PolicyMap, menus: impl Iterator<Item = (&'a [(u64, f32)], usize)>, alpha: f32,
                        mut share: impl FnMut(&mut PolicyMap, u64, f32)) {
    let mut stack_probs = [0.0f32; 32];
    let mut heap_probs = Vec::new();
    for (options, chosen) in menus {
        let n = options.len();
        let probs: &mut [f32] = if n <= 32 {
            &mut stack_probs[..n]
        } else {
            heap_probs.resize(n, 0.0);
            &mut heap_probs[..n]
        };
        let mut max_w = f32::NEG_INFINITY;
        for (slot, &(code, bias)) in probs.iter_mut().zip(options.iter()) {
            let w = policy.get(&code).copied().unwrap_or(0.0) + bias;
            if w > max_w {
                max_w = w;
            }
            *slot = w;
        }
        let mut sum = 0.0f32;
        for w in probs.iter_mut() {
            let e = fast_exp_neg(*w - max_w);
            *w = e;
            sum += e;
        }
        if sum <= 0.0 {
            continue;
        }
        let inv = 1.0 / sum;
        for (i, (&(code, _), &prob)) in options.iter().zip(probs.iter()).enumerate() {
            let p = prob * inv;
            let entry = policy.entry(code).or_insert(0.0);
            let old = *entry;
            *entry -= alpha * p;
            if i == chosen {
                *entry += alpha;
            }
            *entry = entry.clamp(-12.0, 12.0);
            let change = *entry - old;
            share(policy, code, change);
        }
    }
}

// Only the fixed-work instantiation limits an individual playout. Wall-clock
// workers still read the clock between leaves/iterations, never per command.
trait NrpaBound: Copy {
    fn expired(self, stats: &SearchStats) -> bool;
    fn remaining(self, stats: &SearchStats) -> u64;
    fn step_cap(self) -> Option<u64> { None }
    fn count_repair_steps(self) -> bool { self.step_cap().is_some() }
}

impl NrpaBound for Instant {
    fn expired(self, _: &SearchStats) -> bool { Instant::now() >= self }
    fn remaining(self, _: &SearchStats) -> u64 {
        self.saturating_duration_since(Instant::now()).as_nanos().min(u128::from(u64::MAX)) as u64
    }
}

#[allow(dead_code)]
fn nrpa_alpha<const PHASE: bool>(
    level: u8, policy: &PolicyMap, root: &LiveSim, prng: &mut u32, deadline: Instant,
    n_iter: usize, alpha: f32, root_filter: Option<&[i32]>, stats: &mut SearchStats,
) -> BestLine {
    nrpa_batches::<PHASE, 1>(level, policy, root, prng, deadline, n_iter, alpha, root_filter, stats, &mut DirectPath)
}

fn nrpa_batches<const PHASE: bool, const BATCH: usize>(
    level: u8,
    policy: &PolicyMap,
    root: &LiveSim,
    prng: &mut u32,
    bound: impl NrpaBound,
    n_iter: usize,
    alpha: f32,
    root_filter: Option<&[i32]>,
    stats: &mut SearchStats,
    path: &mut impl RolloutPath,
) -> BestLine {
    if level == 0 {
        let mut sample = |stats: &mut SearchStats| match bound.step_cap() {
            Some(cap) => playout_bounded::<PHASE, true>(root, policy, prng, root_filter, 1.0, stats, cap, |_, _| 0.0, path),
            None => playout_bounded::<PHASE, false>(root, policy, prng, root_filter, 1.0, stats, 0, |_, _| 0.0, path),
        };
        if BATCH == 1 {
            return sample(stats);
        }
        // All siblings see the same immutable policy. A rollout that exceeds the
        // command cap is not a sample of the terminal objective.
        let mut best = BestLine::empty(-1);
        let mut complete = 0;
        let mut attempts = 0;
        while complete < BATCH && !bound.expired(stats) {
            let line = sample(stats);
            attempts += 1;
            if line.rank != LineRank::MIN {
                complete += 1;
                if line.rank > best.rank { best = line; }
            } else if complete == 0 && attempts == BATCH {
                // A whole probe without any terminal witness: give the rest of
                // this slice back to repair rather than train on a truncated tail.
                break;
            }
        }
        return best;
    }
    let mut local_policy = policy.clone();
    let mut best = BestLine::empty(-1);
    let iters = n_iter.max(1);
    for i in 0..iters {
        if (i > 0 || bound.step_cap().is_some()) && bound.expired(stats) {
            break;
        }
        let cand = nrpa_batches::<PHASE, BATCH>(
            level - 1,
            &local_policy,
            root,
            prng,
            bound,
            n_iter,
            alpha,
            root_filter,
            stats,
            path,
        );
        if BATCH > 1 && cand.rank == LineRank::MIN { break; }
        if cand.rank > best.rank {
            best = cand;
        }
        // An interrupted last batch can still contain a terminal record; return
        // it, but don't train on a short batch (or update a policy about to die).
        if (BATCH > 1 || bound.step_cap().is_some()) && (i + 1 == iters || bound.expired(stats)) { break; }
        if !best.seq.is_empty() {
            path.learn(&mut local_policy, &best.seq, alpha);
        }
    }
    best
}

#[inline]
fn move_context_mode<const CTX: u8>(e: &LiveSim) -> u64 {
    match CTX {
        0 => {
            ((e.turn().clamp(0, 63) as u64) << 57)
                | (stance_code_sim(e) << 54)
                | ((e.play_count().clamp(0, 7) as u64) << 51)
                | ((e.nn_has_layer(crate::status::Kind::effectPlayCountBuff) as u64) << 50)
                | (((e.full_power_point() >= 7) as u64) << 49)
        }
        1 => {
            ((e.turn().clamp(0, 63) as u64) << 57)
                | (stance_code_sim(e) << 54)
                | ((e.remaining_plays().clamp(0, 2) as u64) << 51)
                | ((e.nn_has_layer(crate::status::Kind::effectPlayCountBuff) as u64) << 50)
                | (((e.full_power_point() >= 7) as u64) << 49)
        }
        2 => {
            ((e.turn().clamp(0, 63) as u64) << 57)
                | (stance_code_sim(e) << 54)
        }
        _ => move_context_sim::<true, _, _>(e),
    }
}

#[derive(Clone, Copy)]
struct NrpaLaneCfg {
    pub level: u8,
    pub n_iter: usize,
    pub stab: usize,
    pub alpha: f32,
    pub ctx_mode: u8,
    pub bias_scale: f32,
    pub drink_hold_bias: f32,
}

#[allow(clippy::too_many_arguments, dead_code)]
fn playout_portfolio<const CTX: u8>(
    root: &LiveSim,
    policy: &PolicyMap,
    prng: &mut u32,
    root_filter: Option<&[i32]>,
    bias_scale: f32,
    drink_hold_bias: f32,
    stats: &mut SearchStats,
) -> BestLine {
    stats.rollouts += 1;
    let mut b = PlayoutBoard::acquire(root);
    let mut actions = PLAYOUT_ACTIONS.with_borrow_mut(std::mem::take);
    actions.clear();
    let mut commands = Vec::with_capacity(44);
    let mut first_action = -1;
    let mut depth = 0usize;

    let init_seed = sample_u32(prng);
    LIVE_SELECT.with(|slot| {
        *slot.borrow_mut() = Some(LiveSelectCtx::new(
            policy,
            init_seed,
            Some(PolicySequence {
                options: Vec::with_capacity(192),
                ends: Vec::with_capacity(48),
            }),
        ));
    });
    let _guard = LiveSelectGuard;

    while !b.is_finished() && depth < 120 {
        let filter = if depth == 0 { root_filter } else { None };
        let has_card = action_menu(&mut b, &mut actions, filter);
        let act = match actions.as_slice() {
            [] => break,
            [only] => {
                sample_u32(prng);
                *only
            }
            _ => LIVE_SELECT.with_borrow_mut(|slot| {
                let ctx = slot.as_mut().unwrap();
                let seq = ctx.seq.as_mut().unwrap();
                let weights = &mut ctx.weights;
                weights.clear();
                let mut max_w = f32::NEG_INFINITY;
                let mctx = move_context_mode::<CTX>(&b);
                if bias_scale == 0.0 && drink_hold_bias == 0.0 {
                    for &a in &actions {
                        let code = move_key_sim(&b, a, mctx);
                        let w = policy.get(&code).copied().unwrap_or(0.0);
                        if w > max_w { max_w = w; }
                        seq.options.push((code, 0.0));
                        weights.push(w);
                    }
                } else {
                    let rem = b.limit_turn() - b.turn();
                    let d_bias = if drink_hold_bias != 0.0 {
                        if rem > 4 { drink_hold_bias } else if rem <= 2 { 0.8 } else { 0.0 }
                    } else { 0.0 };
                    for &a in &actions {
                        let code = move_key_sim(&b, a, mctx);
                        let mut bias = if bias_scale != 0.0 {
                            move_bias_sim(&b, a, has_card) * bias_scale
                        } else { 0.0 };
                        if a < -1 && d_bias != 0.0 {
                            bias += d_bias;
                        }
                        let w = policy.get(&code).copied().unwrap_or(0.0) + bias;
                        if w > max_w { max_w = w; }
                        seq.options.push((code, bias));
                        weights.push(w);
                    }
                }
                let chosen = sample_logits(weights, max_w, prng);
                seq.finish_menu(chosen);
                actions[chosen]
            }),
        };
        if depth == 0 { first_action = act; }
        stats.steps += 1;
        if b.step(act).is_err() {
            PLAYOUT_ACTIONS.with_borrow_mut(|buf| if actions.capacity() > buf.capacity() { *buf = actions; });
            return BestLine::empty(-1);
        }
        let selects = recorded_selects(&mut b);
        commands.push(RecordedCommand { action: act, selects });
        depth += 1;
    }
    PLAYOUT_ACTIONS.with_borrow_mut(|buf| if actions.capacity() > buf.capacity() { *buf = actions; });
    if !b.is_finished() || b.unmodeled_len() != root.unmodeled_len() {
        return BestLine::empty(-1);
    }
    BestLine {
        rank: LineRank::of_sim(&b),
        first_action,
        commands,
        seq: LIVE_SELECT.with_borrow_mut(|s| s.as_mut().unwrap().seq.take().unwrap()),
    }
}

struct FastPlayoutScratch {
    work: LiveSim,
    actions: Vec<i32>,
    commands: Vec<RecordedCommand>,
    seq: PolicySequence,
}

impl FastPlayoutScratch {
    fn new(root: &LiveSim) -> Self {
        Self {
            work: root.clone(),
            actions: Vec::with_capacity(24),
            commands: Vec::with_capacity(64),
            seq: PolicySequence {
                options: Vec::with_capacity(256),
                ends: Vec::with_capacity(64),
            },
        }
    }
}

impl BestLine {
    fn copy_from_line(&mut self, other: &Self) {
        self.rank = other.rank;
        self.first_action = other.first_action;
        self.commands.clone_from(&other.commands);
        self.seq.options.clone_from(&other.seq.options);
        self.seq.ends.clone_from(&other.seq.ends);
    }

    fn copy_from_scratch(&mut self, rank: LineRank, first_action: i32, scratch: &FastPlayoutScratch) {
        self.rank = rank;
        self.first_action = first_action;
        self.commands.clone_from(&scratch.commands);
        self.seq.options.clone_from(&scratch.seq.options);
        self.seq.ends.clone_from(&scratch.seq.ends);
    }
}

#[allow(clippy::too_many_arguments)]
fn playout_fast_with_extra<const CTX: u8>(
    root: &LiveSim,
    policy: &PortfolioFastPolicy,
    prng: &mut u32,
    root_filter: Option<&[i32]>,
    bias_scale: f32,
    extra: impl Fn(&LiveSim, i32) -> f32,
    stats: &mut SearchStats,
    scratch: &mut FastPlayoutScratch,
) -> Option<(LineRank, i32)> {
    stats.rollouts += 1;
    scratch.work.reset_state_from(root);
    scratch.work.selector = live_selector(true);
    scratch.actions.clear();
    scratch.commands.clear();
    scratch.seq.options.clear();
    scratch.seq.ends.clear();

    let init_seed = sample_u32(prng);
    let seq_in = std::mem::take(&mut scratch.seq);
    LIVE_SELECT.with(|slot| {
        *slot.borrow_mut() = Some(LiveSelectCtx::new_fast(policy, init_seed, Some(seq_in)));
    });
    let _guard = LiveSelectGuard;

    let mut first_action = -1;
    let mut depth = 0usize;
    let mut ok_terminal = true;

    while !scratch.work.is_finished() && depth < 120 {
        let filter = if depth == 0 { root_filter } else { None };
        let has_card = action_menu(&mut scratch.work, &mut scratch.actions, filter);
        let act = match scratch.actions.as_slice() {
            [] => break,
            [only] => {
                sample_u32(prng);
                *only
            }
            acts => LIVE_SELECT.with_borrow_mut(|slot| {
                let ctx = slot.as_mut().unwrap();
                let seq = ctx.seq.as_mut().unwrap();
                let mctx = move_context_mode::<CTX>(&scratch.work);
                let n = acts.len();
                let mut stack_w = [0.0f32; 32];
                let weights: &mut [f32] = if n <= 32 {
                    &mut stack_w[..n]
                } else {
                    ctx.weights.resize(n, 0.0);
                    &mut ctx.weights[..n]
                };
                let mut max_w = f32::NEG_INFINITY;
                for (slot_w, &a) in weights.iter_mut().zip(acts.iter()) {
                    let code = move_key_sim(&scratch.work, a, mctx);
                    let mut bias = if bias_scale != 0.0 {
                        move_bias_sim(&scratch.work, a, has_card) * bias_scale
                    } else {
                        0.0
                    };
                    bias += extra(&scratch.work, a);
                    let w = policy.get(code) + bias;
                    if w > max_w {
                        max_w = w;
                    }
                    seq.options.push((code, bias));
                    *slot_w = w;
                }
                let chosen = sample_logits(weights, max_w, prng);
                seq.finish_menu(chosen);
                acts[chosen]
            }),
        };
        if depth == 0 {
            first_action = act;
        }
        stats.steps += 1;
        if scratch.work.step(act).is_err() {
            ok_terminal = false;
            break;
        }
        let selects = recorded_selects(&mut scratch.work);
        scratch.commands.push(RecordedCommand { action: act, selects });
        depth += 1;
    }

    if let Some(seq_out) = LIVE_SELECT.with_borrow_mut(|s| s.as_mut().and_then(|c| c.seq.take())) {
        scratch.seq = seq_out;
    }

    if !ok_terminal || !scratch.work.is_finished() || scratch.work.unmodeled_len() != root.unmodeled_len() {
        return None;
    }
    Some((LineRank::of_sim(&scratch.work), first_action))
}

#[allow(clippy::too_many_arguments)]
fn playout_portfolio_fast<const CTX: u8>(
    root: &LiveSim,
    policy: &PortfolioFastPolicy,
    prng: &mut u32,
    root_filter: Option<&[i32]>,
    bias_scale: f32,
    drink_hold_bias: f32,
    stats: &mut SearchStats,
    scratch: &mut FastPlayoutScratch,
) -> Option<(LineRank, i32)> {
    stats.rollouts += 1;
    scratch.work.reset_state_from(root);
    scratch.work.selector = live_selector(true);
    scratch.actions.clear();
    scratch.commands.clear();
    scratch.seq.options.clear();
    scratch.seq.ends.clear();

    let init_seed = sample_u32(prng);
    let seq_in = std::mem::take(&mut scratch.seq);
    LIVE_SELECT.with(|slot| {
        *slot.borrow_mut() = Some(LiveSelectCtx::new_fast(policy, init_seed, Some(seq_in)));
    });
    let _guard = LiveSelectGuard;

    let mut first_action = -1;
    let mut depth = 0usize;
    let mut ok_terminal = true;

    while !scratch.work.is_finished() && depth < 120 {
        let filter = if depth == 0 { root_filter } else { None };
        let has_card = action_menu(&mut scratch.work, &mut scratch.actions, filter);
        let act = match scratch.actions.as_slice() {
            [] => break,
            [only] => {
                sample_u32(prng);
                *only
            }
            acts => LIVE_SELECT.with_borrow_mut(|slot| {
                let ctx = slot.as_mut().unwrap();
                let seq = ctx.seq.as_mut().unwrap();
                let mctx = move_context_mode::<CTX>(&scratch.work);
                let n = acts.len();
                let mut stack_w = [0.0f32; 32];
                let weights: &mut [f32] = if n <= 32 {
                    &mut stack_w[..n]
                } else {
                    ctx.weights.resize(n, 0.0);
                    &mut ctx.weights[..n]
                };
                let mut max_w = f32::NEG_INFINITY;
                if bias_scale == 0.0 && drink_hold_bias == 0.0 {
                    for (slot_w, &a) in weights.iter_mut().zip(acts.iter()) {
                        let code = move_key_sim(&scratch.work, a, mctx);
                        let w = policy.get(code);
                        if w > max_w { max_w = w; }
                        seq.options.push((code, 0.0));
                        *slot_w = w;
                    }
                } else {
                    let rem = scratch.work.limit_turn() - scratch.work.turn();
                    let d_bias = if drink_hold_bias != 0.0 {
                        if rem > 4 { drink_hold_bias } else if rem <= 2 { 0.8 } else { 0.0 }
                    } else { 0.0 };
                    for (slot_w, &a) in weights.iter_mut().zip(acts.iter()) {
                        let code = move_key_sim(&scratch.work, a, mctx);
                        let mut bias = if bias_scale != 0.0 {
                            move_bias_sim(&scratch.work, a, has_card) * bias_scale
                        } else { 0.0 };
                        if a < -1 && d_bias != 0.0 {
                            bias += d_bias;
                        }
                        let w = policy.get(code) + bias;
                        if w > max_w { max_w = w; }
                        seq.options.push((code, bias));
                        *slot_w = w;
                    }
                }
                let chosen = sample_logits(weights, max_w, prng);
                seq.finish_menu(chosen);
                acts[chosen]
            }),
        };
        if depth == 0 { first_action = act; }
        stats.steps += 1;
        if scratch.work.step(act).is_err() {
            ok_terminal = false;
            break;
        }
        let selects = recorded_selects(&mut scratch.work);
        scratch.commands.push(RecordedCommand { action: act, selects });
        depth += 1;
    }

    // Always reclaim `seq` buffer to preserve heap capacity across rollouts.
    if let Some(seq_out) = LIVE_SELECT.with_borrow_mut(|s| s.as_mut().and_then(|c| c.seq.take())) {
        scratch.seq = seq_out;
    }

    if !ok_terminal || !scratch.work.is_finished() || scratch.work.unmodeled_len() != root.unmodeled_len() {
        return None;
    }
    Some((LineRank::of_sim(&scratch.work), first_action))
}

struct NrpaFastArena {
    policies: Vec<Box<PortfolioFastPolicy>>,
    level_bests: Vec<BestLine>,
    scratch: FastPlayoutScratch,
}

impl NrpaFastArena {
    fn new(root: &LiveSim, max_level: u8) -> Self {
        let levels = max_level as usize;
        let policies = (0..=levels + 1).map(|_| PortfolioFastPolicy::new_boxed()).collect();
        let level_bests = (0..=levels).map(|_| BestLine::empty(-1)).collect();
        Self {
            policies,
            level_bests,
            scratch: FastPlayoutScratch::new(root),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn nrpa_portfolio_rec_fast<const CTX: u8>(
    level: u8,
    root: &LiveSim,
    prng: &mut u32,
    deadline: Instant,
    n_iter: usize,
    stab: usize,
    alpha: f32,
    bias_scale: f32,
    drink_hold_bias: f32,
    root_filter: Option<&[i32]>,
    stats: &mut SearchStats,
    global_best_score: &std::sync::atomic::AtomicI32,
    on_best: &mut impl FnMut(&BestLine),
    arena: &mut NrpaFastArena,
) {
    let lv = level as usize;
    arena.level_bests[lv].rank = LineRank::MIN;
    if level == 0 {
        let s = stab.max(1);
        for k in 0..s {
            if k > 0 && Instant::now() >= deadline {
                break;
            }
            let pol_ptr: *const PortfolioFastPolicy = &*arena.policies[1];
            // SAFETY: `arena.policies[1]` is immutable during `playout_portfolio_fast`
            // and disjoint from `arena.scratch`.
            let res = playout_portfolio_fast::<CTX>(
                root,
                unsafe { &*pol_ptr },
                prng,
                root_filter,
                bias_scale,
                drink_hold_bias,
                stats,
                &mut arena.scratch,
            );
            if let Some((rank, first_action)) = res {
                if rank > arena.level_bests[0].rank {
                    arena.level_bests[0].copy_from_scratch(rank, first_action, &arena.scratch);
                    if rank.score > global_best_score.load(std::sync::atomic::Ordering::Relaxed) {
                        on_best(&arena.level_bests[0]);
                    }
                }
            }
        }
        return;
    }
    // Copy parent policy (`policies[lv + 1]`) into this level's local policy (`policies[lv]`).
    {
        let (left, right) = arena.policies.split_at_mut(lv + 1);
        left[lv].copy_from(&right[0]);
    }
    let iters = n_iter.max(1);
    for i in 0..iters {
        if i > 0 && Instant::now() >= deadline {
            break;
        }
        nrpa_portfolio_rec_fast::<CTX>(
            level - 1,
            root,
            prng,
            deadline,
            n_iter,
            stab,
            alpha,
            bias_scale,
            drink_hold_bias,
            root_filter,
            stats,
            global_best_score,
            on_best,
            arena,
        );
        if arena.level_bests[lv - 1].rank > arena.level_bests[lv].rank {
            let (low, high) = arena.level_bests.split_at_mut(lv);
            high[0].copy_from_line(&low[lv - 1]);
        }
        if i + 1 < iters && !arena.level_bests[lv].seq.is_empty() && Instant::now() < deadline {
            adapt_fast(&mut arena.policies[lv], &arena.level_bests[lv].seq, alpha);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn search_nrpa_portfolio_fast_opt(
    root: &LiveSim,
    root_filter: Option<&[i32]>,
    deadline: Instant,
    prng_seed: u32,
    cfg: NrpaLaneCfg,
    warm_policy: Option<&PolicyMap>,
    warm_fast: Option<&PortfolioFastPolicy>,
    global_best_score: &std::sync::atomic::AtomicI32,
    mut on_best: impl FnMut(&BestLine),
) -> (BestLine, SearchStats) {
    let mut prng = if prng_seed == 0 { 0x6d2b_79f5 } else { prng_seed };
    let mut stats = SearchStats { rollouts: 0, steps: 0 };
    let max_level = cfg.level;
    let lv = max_level as usize;
    let mut arena = NrpaFastArena::new(root, max_level);
    if let Some(wf) = warm_fast {
        arena.policies[lv + 1].copy_from(wf);
    } else if let Some(wp) = warm_policy {
        arena.policies[lv + 1].load_from_map(wp);
    }
    let mut global_best = BestLine::empty(root_filter.and_then(|f| f.first().copied()).unwrap_or(-1));
    let mut round = 0usize;
    while Instant::now() < deadline || round == 0 {
        match cfg.ctx_mode {
            0 => nrpa_portfolio_rec_fast::<0>(
                max_level, root, &mut prng, deadline, cfg.n_iter, cfg.stab,
                cfg.alpha, cfg.bias_scale, cfg.drink_hold_bias, root_filter, &mut stats,
                global_best_score, &mut on_best, &mut arena,
            ),
            1 => nrpa_portfolio_rec_fast::<1>(
                max_level, root, &mut prng, deadline, cfg.n_iter, cfg.stab,
                cfg.alpha, cfg.bias_scale, cfg.drink_hold_bias, root_filter, &mut stats,
                global_best_score, &mut on_best, &mut arena,
            ),
            2 => nrpa_portfolio_rec_fast::<2>(
                max_level, root, &mut prng, deadline, cfg.n_iter, cfg.stab,
                cfg.alpha, cfg.bias_scale, cfg.drink_hold_bias, root_filter, &mut stats,
                global_best_score, &mut on_best, &mut arena,
            ),
            _ => nrpa_portfolio_rec_fast::<4>(
                max_level, root, &mut prng, deadline, cfg.n_iter, cfg.stab,
                cfg.alpha, cfg.bias_scale, cfg.drink_hold_bias, root_filter, &mut stats,
                global_best_score, &mut on_best, &mut arena,
            ),
        }
        if arena.level_bests[lv].rank > global_best.rank {
            global_best.copy_from_line(&arena.level_bests[lv]);
        }
        round += 1;
        if Instant::now() >= deadline {
            break;
        }
        // Alternate fresh cold (or donor-warmed) restarts and soft-warmed restarts from this lane's best
        if round % 2 == 1 && !global_best.seq.is_empty() {
            arena.policies[lv + 1].clear();
            adapt_fast(&mut arena.policies[lv + 1], &global_best.seq, cfg.alpha * 0.6);
        } else if let Some(wf) = warm_fast {
            arena.policies[lv + 1].copy_from(wf);
        } else {
            arena.policies[lv + 1].clear();
        }
    }
    (global_best, stats)
}

#[allow(clippy::too_many_arguments)]
fn search_nrpa_portfolio_lane(
    root: &LiveSim,
    legal: &[i32],
    deadline: Instant,
    prng_seed: u32,
    cfg: NrpaLaneCfg,
    warm_policy: Option<&PolicyMap>,
    global_best_score: &std::sync::atomic::AtomicI32,
    on_best: impl FnMut(&BestLine),
) -> (BestLine, SearchStats) {
    search_nrpa_portfolio_fast_opt(
        root, Some(legal), deadline, prng_seed, cfg, warm_policy, None, global_best_score, on_best,
    )
}

fn search_world_gnrpa_cfg<const PHASE: bool>(
    world: &LiveSim,
    prng_seed: u32,
    deadline: Instant,
    level: u8,
    inner_iter: usize,
    alpha: f32,
    root_filter: Option<&[i32]>,
    warm_policy: Option<&PolicyMap>,
) -> (BestLine, SearchStats) {
    search_world_gnrpa_batched::<PHASE, 1>(
        world, prng_seed, deadline, level, inner_iter, alpha, root_filter, warm_policy,
    )
}

fn search_world_gnrpa_batched<const PHASE: bool, const BATCH: usize>(
    world: &LiveSim,
    prng_seed: u32,
    deadline: Instant,
    level: u8,
    inner_iter: usize,
    alpha: f32,
    root_filter: Option<&[i32]>,
    warm_policy: Option<&PolicyMap>,
) -> (BestLine, SearchStats) {
    search_world_bounded::<PHASE, BATCH>(world, prng_seed, deadline, level, inner_iter, alpha, root_filter, warm_policy)
}

fn search_world_bounded<const PHASE: bool, const BATCH: usize>(
    world: &LiveSim, prng_seed: u32, bound: impl NrpaBound, level: u8, inner_iter: usize,
    alpha: f32, root_filter: Option<&[i32]>, warm_policy: Option<&PolicyMap>,
) -> (BestLine, SearchStats) {
    search_world_path::<PHASE, BATCH>(world, prng_seed, bound, level, inner_iter, alpha, root_filter, warm_policy, &mut DirectPath)
}

fn search_world_path<const PHASE: bool, const BATCH: usize>(
    world: &LiveSim, prng_seed: u32, bound: impl NrpaBound, level: u8, inner_iter: usize,
    alpha: f32, root_filter: Option<&[i32]>, warm_policy: Option<&PolicyMap>, path: &mut impl RolloutPath,
) -> (BestLine, SearchStats) {
    let mut prng = if prng_seed == 0 { 0x6d2b_79f5 } else { prng_seed };
    let mut stats = SearchStats {
        rollouts: 0,
        steps: 0,
    };
    let mut policy: PolicyMap = warm_policy
        .cloned()
        .unwrap_or_else(|| HashMap::with_hasher(BuildHasherDefault::default()));
    let mut global_best = BestLine::empty(if bound.step_cap().is_some() { -1 } else {
        root_filter.and_then(|f| f.first().copied()).unwrap_or(-1)
    });
    // Only the stabilized exact-route lane pays for calibration. Its first leaf
    // batch is real search: keep its terminal winner and learn from it. Add a
    // nesting level only if the observed batch cost fits a whole subtree.
    let level = if BATCH > 1 {
        let before = bound.remaining(&stats);
        global_best = nrpa_batches::<PHASE, BATCH>(
            0, &policy, world, &mut prng, bound, inner_iter, alpha, root_filter, &mut stats,
            path,
        );
        let remaining = bound.remaining(&stats);
        let spent = before.saturating_sub(remaining);
        if global_best.rank == LineRank::MIN || remaining == 0
            || (bound.step_cap().is_some() && spent == 0)
            || (bound.step_cap().is_none() && remaining < spent) { return (global_best, stats); }
        let mut cost = spent.max(1);
        if !global_best.seq.is_empty() { path.learn(&mut policy, &global_best.seq, alpha * 0.5); }
        let mut depth = 0;
        while depth < level {
            cost = cost.saturating_mul(inner_iter.max(1) as u64);
            if cost > remaining { break; }
            depth += 1;
        }
        if bound.step_cap().is_some() { depth } else { depth.max(1) }
    } else { level };
    let mut round = 0usize;
    let mut stale_rounds = 0usize;
    loop {
        if (round > 0 || bound.step_cap().is_some()) && bound.expired(&stats) {
            break;
        }
        let before = stats.steps;
        let cand = nrpa_batches::<PHASE, BATCH>(
            level,
            &policy,
            world,
            &mut prng,
            bound,
            inner_iter,
            alpha,
            root_filter,
            &mut stats,
            path,
        );
        if BATCH > 1 && cand.rank == LineRank::MIN { break; }
        if cand.rank > global_best.rank {
            global_best = cand;
            stale_rounds = 0;
        } else {
            stale_rounds += 1;
        }
        if bound.step_cap().is_some() && stats.steps == before { break; }
        if (BATCH > 1 || bound.step_cap().is_some()) && bound.expired(&stats) { break; }
        if stale_rounds >= 3 {
            policy.clear();
            stale_rounds = 0;
        } else if !global_best.seq.is_empty() {
            path.learn(&mut policy, &global_best.seq, alpha * 0.5);
        }
        round += 1;
        if round >= 512 || bound.expired(&stats) {
            break;
        }
    }
    (global_best, stats)
}

#[cfg(test)]
fn score_drink_test_root() -> Engine {
    let mut tables = data!({});
    for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceDrink"] = data!([{"id":"score","produceDrinkEffectIds":["gain"]}]);
    tables["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamAggressive","effectValue1":75,"effectCount":1}]);
    let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
    let mut root = Engine::empty(Arc::new(master), &mut data!({}));
    root.turn = 1;
    root.limit_turn = 1;
    root.drinks.push(Drink::new(data!("score")).unwrap());
    root
}

#[cfg(test)]
#[test]
fn select_records_large_menu_then_stop_without_reoffering_the_pick() {
    let mut b = score_drink_test_root();
    let plain = b.add_card(data!({"id":"plain"}));
    let target = b.add_card(data!({"id":"target"}));
    let mk = |cid: C| SelectCand {
        handle: cid as u16,
        form_idx: 0,
        id_hash: b.card(cid).id_hash(),
        up: b.card(cid).upgrade_count() as i8,
        cust_count: b.card(cid).customize_count() as i8,
        is_trouble: b.card(cid).is_trouble(),
    };
    let mut cards = [mk(plain); 66];
    cards[65] = mk(target);
    let meta = SelectMeta {
        turn: b.turn,
        effect_tag: 0x51e7_0001_cafe_babe,
        is_deck_hold: false,
        destructive: false,
    };
    let target_key = select_candidate_code_sim(meta.turn, meta.effect_tag, cards[65]);
    let stop_key = select_stop_code_sim(meta.turn, meta.effect_tag, 1);
    let mut policy = PolicyMap::default();
    policy.insert(target_key, 100.0);
    policy.insert(stop_key, 100.0);
    LIVE_SELECT.with_borrow_mut(|s| *s = Some(LiveSelectCtx::new(&policy, 17, Some(Default::default()))));
    let _guard = LiveSelectGuard;
    assert_eq!(sample_select_live_sim(std::ptr::null_mut(), &cards, 1, 2, meta, None), [65]);
    assert!(sample_select_live_sim(std::ptr::null_mut(), &cards, 0, 0, meta, None).is_empty());
    LIVE_SELECT.with_borrow(|s| {
        let ctx = s.as_ref().unwrap();
        assert_eq!(ctx.recorded, [vec![65], vec![]]);
        let mut menus = ctx.seq.as_ref().unwrap().menus();
        let (first, i) = menus.next().unwrap();
        let (second, j) = menus.next().unwrap();
        assert_eq!((first.len(), i, first[i]), (66, 65, (target_key, 0.0)));
        assert_eq!((second.len(), j, second[j]), (66, 65, (stop_key, -0.35)));
        assert_eq!(first[..65], second[..65]);
        assert!(menus.next().is_none());
    });
}

#[cfg(test)]
#[test]
fn stabilized_leaf_uses_one_fixed_policy_tape_and_never_prices_a_cutoff() {
    let mut root = score_drink_test_root();

    let batch = |b: &Engine, allowed: &[i32]| {
        let sim = to_live_sim(b).unwrap();
        let mut stats = SearchStats { rollouts: 0, steps: 0 };
        let mut tape = 0x1234_5678;
        let line = nrpa_batches::<true, 3>(0, &PolicyMap::default(), &sim, &mut tape,
            Instant::now() + Duration::from_secs(2), 4, 0.8, Some(allowed), &mut stats, &mut DirectPath);
        (line, stats)
    };
    // The first sample passes; the second takes the drink. The full-batch
    // winner must reproduce its score under strict commands on the input root.
    let (line, stats) = batch(&root, &[-1, -2]);
    assert_eq!(stats.rollouts, 3);
    assert_eq!((line.first_action, line.rank.score), (-2, 75));
    let mut replay = root.clone();
    for cmd in line.commands { replay.step_with_selects(cmd.action, cmd.selects).unwrap(); }
    assert!(replay.is_finished());
    assert_eq!(LineRank::of(&replay), line.rank);

    let (pass, _) = batch(&root, &[-1]);
    assert_eq!((pass.first_action, pass.rank.score), (-1, 0));
    root.limit_turn = 121;
    root.drinks.clear();
    let (cutoff, stats) = batch(&root, &[-1]);
    assert_eq!((stats.rollouts, stats.steps), (3, 360));
    assert_eq!(cutoff.rank, LineRank::MIN);
    assert!(cutoff.commands.is_empty());
}

fn search_world_gnrpa_warm(
    world: &LiveSim,
    prng_seed: u32,
    deadline: Instant,
    level: u8,
    inner_iter: usize,
    root_filter: Option<&[i32]>,
    warm_policy: Option<&PolicyMap>,
) -> (BestLine, SearchStats) {
    search_world_gnrpa_cfg::<false>(world, prng_seed, deadline, level, inner_iter, 1.0, root_filter, warm_policy)
}

fn search_world_gnrpa(
    world: &LiveSim,
    prng_seed: u32,
    deadline: Instant,
    level: u8,
    inner_iter: usize,
    root_filter: Option<&[i32]>,
) -> (BestLine, SearchStats) {
    search_world_gnrpa_warm(world, prng_seed, deadline, level, inner_iter, root_filter, None)
}

fn sample_world_sim(base: &LiveSim, world_seed: u32) -> LiveSim {
    let mut w = base.clone();
    w.shuffle_deck_and_rng(world_seed);
    w
}

/// Hydrate a mid-exam public UIObs state into an Engine matching uobs-bridge.cjs semantics.
pub fn hydrate_obs_engine(master: Arc<Master>, mut spec: Cell) -> R<Engine> {
    let grave = take_field(&mut spec, "grave").into_array().unwrap_or_default();
    let hold = take_field(&mut spec, "hold").into_array().unwrap_or_default();
    let lost = take_field(&mut spec, "lost").into_array().unwrap_or_default();
    let raw_statuses = take_field(&mut spec, "rawStatuses").into_array().unwrap_or_default();
    let active_enchants = take_field(&mut spec, "activeEnchants").into_array().unwrap_or_default();
    let block = n(&take_field(&mut spec, "block"));
    let judge_param = n(&take_field(&mut spec, "judgeParameter"));
    let play_count = n(&take_field(&mut spec, "playCount"));
    let base_plays_spent = n(&take_field(&mut spec, "basePlaysSpent"));
    let fpp = n(&take_field(&mut spec, "fullPowerPoint"));
    let fpp_sum = n(&take_field(&mut spec, "fullPowerPointSum"));
    let gimmick_zeal = n(&take_field(&mut spec, "gimmickZeal")).max(0);
    let want_playable_total = n(&take_field(&mut spec, "wantPlayableTotal"));

    let mut e = Engine::new(master, spec)?;
    let mut extra_cards = Vec::with_capacity(grave.len() + hold.len() + lost.len());
    for row in grave {
        let c = e.add_card(row);
        e.pools.grave.push(c);
        extra_cards.push(c);
    }
    for row in hold {
        let c = e.add_card(row);
        e.pools.hold.push(c);
        extra_cards.push(c);
    }
    for row in lost {
        let c = e.add_card(row);
        e.pools.lost.push(c);
        extra_cards.push(c);
    }
    if !extra_cards.is_empty() {
        e.arm_card_growth(&extra_cards)?;
    }

    // Materialize in-exam dynamic card grows (`obs.*.g` -> `dynamicGrowEffectIds`) into `added_grows`
    // across all 5 pools so `LessonAdd`, `LessonCountAdd`, `BlockAdd`, `CostReduce`, etc. take effect.
    let all_cards: Vec<C> = e
        .pools
        .hand
        .iter()
        .chain(e.pools.deck.iter())
        .chain(e.pools.grave.iter())
        .chain(e.pools.hold.iter())
        .chain(e.pools.lost.iter())
        .copied()
        .collect();
    let master_ref = e.pin_master();
    for c in all_cards {
        let dyn_ids: Vec<Cell> = e.card(c).dynamic_ids().to_vec();
        if dyn_ids.is_empty() {
            continue;
        }
        let mut to_push = Vec::new();
        for gid_cell in &dyn_ids {
            if let Some(gid) = gid_cell.as_str() {
                let g = master_ref.grow(gid);
                if !g.is_null() {
                    to_push.push(g.clone());
                }
            } else if gid_cell.is_object() {
                let gid = s(&gid_cell["id"]);
                if !gid.is_empty() {
                    let g = master_ref.grow(gid);
                    if !g.is_null() {
                        to_push.push(g.clone());
                    }
                } else if !s(&gid_cell["growType"]).is_empty() {
                    to_push.push(gid_cell.clone());
                }
            }
        }
        if !to_push.is_empty() {
            let card_m = e.card_mut(c);
            for op in to_push {
                card_m.push_added_grow(op);
            }
        }
    }

    e.block = block;
    e.judge_parameter = judge_param;
    e.turn_score = judge_param;
    e.play_count = play_count;
    e.base_plays_spent = base_plays_spent;
    e.full_power_point = fpp;
    e.full_power_point_sum = fpp_sum.max(fpp);

    e.statuses.clear();
    for st in raw_statuses {
        e.statuses.push(Status::from_cell(&st));
    }
    e.gimmick_zeal = gimmick_zeal;
    e.gimmick_enthusiastic = gimmick_zeal + e.status_value("zeal");
    let turn = e.turn;
    if want_playable_total > 0 {
        let base_cap = e.playable_this_turn();
        if want_playable_total > base_cap {
            e.statuses.push(Status::new(
                "playableValueAdd",
                "playableValueAdd",
                want_playable_total - base_cap,
                1,
                Some(i64::from(turn)),
            ));
        }
    }

    // Register EVERY active enchant instance from `obs.ench` without deduplicating by ID
    // (players frequently stack multiple copies of the same item/card enchant).
    // Temporarily set `in_turn_start = true` so `effectTurn = rem_turns` produces exact
    // `expires_turn = cur_turn + rem_turns - 1` (matching `rem_turns = exp - cur_turn + 1`).
    let prev_in_turn_start = e.x.in_turn_start;
    e.x.in_turn_start = true;
    for row in active_enchants {
        let eid = s(&row["id"]).to_owned();
        if eid.is_empty() {
            continue;
        }
        if e.master.enchant(&eid).is_null() {
            continue;
        }
        let from_item = b(&row["fromItem"]);
        let charges_cell = &row["charges"];
        let rem_turns = n(&row["remTurns"]);
        let mut opts = data!({"fromItem": from_item});
        if !charges_cell.is_null() {
            opts["charges"] = charges_cell.clone();
        }
        if rem_turns > 0 && rem_turns <= 999 {
            opts["effectTurn"] = data!(rem_turns);
        }
        if let Some(idx) = e.register_enchant(&eid, &opts)? {
            let ench = &mut e.enchantments[idx];
            ench.pending = false;
            if ench.rule().phase.as_ref() == "ProduceExamPhaseType_StartPlay"
                && ench.rule().play_search_id.is_empty()
            {
                ench.last_start_play_turn = Some(turn);
            }
        }
    }
    e.x.in_turn_start = prev_in_turn_start;
    Ok(e)
}

/// Graft non-observable deterministic internal counters (enchant interval counts,
/// per-turn fire counts, pending scheduled timers, cumulative consumption counters)
/// from a shadow-stepped Engine onto a freshly `UIObs`-hydrated Engine.
/// All public fields (`pools`, `score`, `stamina`, `block`, `statuses`, `ench` charges/turns)
/// remain 100% anchored to the latest `UIObs`.
pub fn graft_shadow_counters(target: &mut Engine, shadow: &Engine) {
    // Match active enchants by `(enchant_id, occurrence_index)` so duplicate enchants pair cleanly.
    let mut shadow_by_id: HashMap<&str, Vec<&Enchant>> = HashMap::new();
    for en in shadow.enchantments.iter() {
        let eid = en.enchant_id();
        if !eid.is_empty() {
            shadow_by_id.entry(eid).or_default().push(en);
        }
    }
    let mut occ_seen: HashMap<String, usize> = HashMap::new();
    for en in &mut target.enchantments {
        let eid = en.enchant_id().to_owned();
        if eid.is_empty() {
            continue;
        }
        let occ = {
            let entry = occ_seen.entry(eid.clone()).or_insert(0);
            let cur = *entry;
            *entry += 1;
            cur
        };
        if let Some(prev) = shadow_by_id.get(eid.as_str()).and_then(|v| v.get(occ)) {
            en.carry_progress_from(prev);
        }
    }

    // Carry forward pending scheduled timers whose fire turn is still >= current turn.
    let cur_turn = target.turn;
    target.scheduled = shadow
        .scheduled
        .iter()
        .filter(|sc| sc.at >= cur_turn)
        .cloned()
        .collect();

    // Carry cumulative counters & played history length when shadow is on the same or adjacent turn.
    target.total_consume_stamina = target.total_consume_stamina.max(shadow.total_consume_stamina);
    target.block_consumption_sum = target.block_consumption_sum.max(shadow.block_consumption_sum);
    target.review_consumption_sum = target.review_consumption_sum.max(shadow.review_consumption_sum);
    target.concentration_consumption_sum = target
        .concentration_consumption_sum
        .max(shadow.concentration_consumption_sum);
    target.full_power_point_sum = target.full_power_point_sum.max(shadow.full_power_point_sum);
    if shadow.stance_change_count.get("total") > target.stance_change_count.get("total") {
        target.stance_change_count = shadow.stance_change_count.clone();
    }
}

/// Evaluate multiple candidate post-action boards (e.g. root Select choices) across sampled worlds.
/// Returns the winner and its geometric mean over complete, paired worlds, plus total rollout/step counts.
#[allow(clippy::too_many_arguments)]
pub fn eval_boards_across_worlds(
    candidates: &[Engine],
    world_seeds: &[u32],
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
) -> (Option<(usize, f64)>, u64, u64) {
    let n_c = candidates.len();
    if n_c == 0 { return (None, 0, 0); }
    let seeds = if world_seeds.is_empty() { &[0x574f_524c][..] } else { world_seeds };
    let mut scores = vec![i32::MIN; seeds.len() * n_c];
    let workers = threads.clamp(1, 32).min(scores.len());
    let chunk_size = scores.len().div_ceil(workers);
    let overall_deadline = Instant::now() + Duration::from_millis(budget_ms);
    let cand_sims: Vec<Option<LiveSim>> = candidates.iter().map(to_live_sim).collect();
    let run = |lane: usize, chunk: &mut [i32]| {
        let mut rollouts = 0;
        let mut steps = 0;
        let n = chunk.len();
        for (k, slot) in chunk.iter_mut().enumerate() {
            let j = lane * chunk_size + k;
            let (wi, ci) = (j / n_c, j % n_c);
            let Some(candidate) = cand_sims[ci].as_ref() else { continue; };
            if candidate.is_finished() {
                *slot = candidate.score_of();
                continue;
            }
            let now = Instant::now();
            if now >= overall_deadline { break; }
            let remaining = overall_deadline.saturating_duration_since(now);
            let slice = (remaining / (n - k) as u32).max(Duration::from_millis(5)).min(remaining);
            let world = sample_world_sim(candidate, seeds[wi]);
            let seed = seeds[wi].wrapping_mul(2654435761) ^ (ci as u32 + 1).wrapping_mul(0x9e37_79b9);
            let (best, st) = search_world_gnrpa(&world, seed, now + slice, level, inner_iter, None);
            rollouts += st.rollouts;
            steps += st.steps;
            *slot = best.rank.score;
        }
        (rollouts, steps)
    };
    let (rollouts, steps) = std::thread::scope(|scope| {
        let mut chunks = scores.chunks_mut(chunk_size).enumerate();
        let (_, first) = chunks.next().unwrap();
        let handles: Vec<_> = chunks.map(|(i, chunk)| {
            let run = &run;
            scope.spawn(move || run(i, chunk))
        }).collect();
        handles.into_iter().fold(run(0, first), |(r, s), h| {
            let (rr, ss) = h.join().unwrap();
            (r + rr, s + ss)
        })
    });
    (paired_board_price(&scores, n_c), rollouts, steps)
}

fn paired_board_price(scores: &[i32], cols: usize) -> Option<(usize, f64)> {
    let mut logs = vec![0.0; cols];
    let mut rows = 0;
    for row in scores.chunks_exact(cols).filter(|row| !row.contains(&i32::MIN)) {
        rows += 1;
        for (sum, &v) in logs.iter_mut().zip(row) { *sum += f64::from(v.max(0)).ln(); }
    }
    if rows == 0 { return None; }
    let mut best = 0;
    for i in 1..cols { if logs[i] > logs[best] { best = i; } }
    Some((best, (logs[best] / rows as f64).exp()))
}

#[cfg(test)]
#[test]
fn select_prices_pair_terminal_worlds_and_preserve_zero() {
    let missing = i32::MIN;
    assert_eq!(paired_board_price(&[1000, missing, missing, 5], 2), None);
    assert_eq!(paired_board_price(&[1000, missing, 0, 1], 2), Some((1, 1.0)));
    assert_eq!(paired_board_price(&[0, 0, 99, 0], 2), Some((0, 0.0)));
    let mut root = score_drink_test_root();
    root.judge_parameter = 7;
    let eval = |b: &Engine| eval_boards_across_worlds(std::slice::from_ref(b), &[17], 0, 1, 1, 4);
    assert_eq!(eval(&root), (None, 0, 0));
    root.judge_parameter = 0;
    root.step(-1).unwrap();
    assert_eq!(eval(&root), (Some((0, 0.0)), 0, 0));
}

#[allow(clippy::too_many_arguments)]
fn eval_actions_across_worlds(
    worlds: &[Engine],
    world_seeds: &[u32],
    actions: &[i32],
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
    belief: bool,
    nn: Option<&NnGuidance<'_>>,
    online_auto_deck_hold: Option<usize>,
) -> (Vec<Vec<i32>>, u64, u64) {
    if worlds.is_empty() || actions.is_empty() {
        return (vec![Vec::new(); actions.len()], 0, 0);
    }
    // Shard the (world, root action) matrix, not just its rows: a belief with two
    // remaining worlds can still use more than two cores. Only complete rows count.
    let jobs = worlds.len() * actions.len();
    let workers = threads.clamp(1, 32).min(jobs);
    let budget = Duration::from_millis(budget_ms.max(1));
    let deadline = Instant::now() + budget;
    let slice = budget / jobs.div_ceil(workers) as u32;
    let world_sims: Vec<Option<LiveSim>> = worlds.iter().map(to_live_sim).collect();
    let run = |lane: usize| {
        let _adh = AutoDeckHoldGuard::set(online_auto_deck_hold);
        let mut cells = Vec::with_capacity(jobs.div_ceil(workers));
        let (mut rollouts, mut steps) = (0, 0);
        for j in (lane..jobs).step_by(workers) {
            let now = Instant::now();
            if now >= deadline { break; }
            let (wi, ai) = (j / actions.len(), j % actions.len());
            let forced = [actions[ai]];
            let Some(world) = world_sims[wi].as_ref() else { continue; };
            let mut seed = world_seeds[wi].wrapping_mul(2654435761);
            if !belief { seed ^= (ai as u32 + 1).wrapping_mul(0x9e37_79b9); }
            let cell_deadline = (now + slice).min(deadline);
            if belief {
                if let Some((sc, r, s)) = route::eval_action_fast_sim(
                    world, forced[0], nn, seed, level, inner_iter, cell_deadline,
                ) {
                    rollouts += r;
                    steps += s;
                    cells.push((j, sc));
                }
                // A timed-out teacher is missing evidence, not permission to optimize
                // the root Select against this determinization's hidden future.
                continue;
            }
            // When no Select is encountered, this forced transition is common to every
            // rollout in the cell. An interactive root must still sample its Selects.
            let mut child_strict = to_strict_sim(world, false);
            let applies = child_strict.step_with_selects(forced[0], Vec::new()).is_ok();
            // A skipped root rule must not become the suffix search's baseline.
            if applies && child_strict.unmodeled_len() != world.unmodeled_len() {
                steps += 1;
                continue;
            }
            if applies && child_strict.is_finished() {
                cells.push((j, child_strict.score_of()));
                steps += 1;
                continue;
            }
            let child_live = if applies {
                Some(child_strict.clone_with_selector(live_selector(false)))
            } else {
                None
            };
            let (line, st) = search_world_gnrpa(
                child_live.as_ref().unwrap_or(world), seed, cell_deadline,
                level, inner_iter, if applies { None } else { Some(&forced) },
            );
            rollouts += st.rollouts;
            steps += st.steps + u64::from(applies);
            cells.push((j, line.rank.score));
        }
        (cells, rollouts, steps)
    };
    let mut matrix = vec![i32::MIN; jobs];
    let (mut total_rollouts, mut total_steps) = (0, 0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (1..workers).map(|i| scope.spawn(move || run(i))).collect();
        for (cells, r, s) in std::iter::once(run(0)).chain(handles.into_iter().map(|h| h.join().unwrap())) {
            total_rollouts += r;
            total_steps += s;
            for (j, val) in cells { matrix[j] = val; }
        }
    });
    let mut scores: Vec<_> = (0..actions.len()).map(|_| Vec::with_capacity(worlds.len())).collect();
    for row in matrix.chunks_exact(actions.len()).filter(|r| !r.contains(&i32::MIN)) {
        for (column, &value) in scores.iter_mut().zip(row) { column.push(value); }
    }
    (scores, total_rollouts, total_steps)
}

/// Blind-play search entry point for C ABI (`ge_pimc_search`), routed to the `ismcts` solver.
pub fn pimc_search(master: Arc<Master>, mut req: Cell) -> R<Cell> {
    let board_spec = take_field(&mut req, "board");
    let base = hydrate_obs_engine(master, board_spec)?;

    let legal_actions: Vec<i32> = arr(&req["legalActions"]).iter().map(n).collect();
    if legal_actions.is_empty() {
        return Err("pimc_search requires at least one legal action".into());
    }
    let world_seeds: Vec<u32> = arr(&req["worldSeeds"]).iter().map(|v| n(v) as u32).collect();
    let seed = world_seeds.first().copied().unwrap_or(0x574f_524c);
    let budget_ms = n(&req["budgetMs"]).max(20) as u64;
    let threads = n(&req["threads"]).clamp(1, 24) as usize;
    ismcts::choose(&base, &legal_actions, seed, budget_ms, threads, world_seeds.len(), None)
}

/// Single-threaded paired-CRN multi-world action evaluator for 24-thread counterfactual data generation.
/// Evaluates EVERY legal action on the exact same `world_seeds` and returns `mean_ln_score` per action.
pub fn eval_actions_fast_pimc(
    base: &Engine,
    legal_actions: &[i32],
    world_seeds: &[u32],
    ms_per_action_world: u64,
    level: u8,
    inner_iter: usize,
) -> Vec<f32> {
    let n_act = legal_actions.len();
    if n_act == 0 {
        return Vec::new();
    }
    let slice_ms = ms_per_action_world.max(2);
    let mut sum_ln = vec![0.0f64; n_act];
    let mut cnt = vec![0usize; n_act];
    let Some(base_sim) = to_live_sim(base) else {
        return vec![0.0; n_act];
    };
    for &wsd in world_seeds {
        let world = sample_world_sim(&base_sim, wsd);
        for (ai, &act) in legal_actions.iter().enumerate() {
            let forced = [act];
            let deadline = Instant::now() + Duration::from_millis(slice_ms);
            let sd = wsd.wrapping_mul(2654435761) ^ ((ai as u32 + 1).wrapping_mul(0x9e37_79b9));
            let (best, _) = search_world_gnrpa(&world, sd, deadline, level, inner_iter, Some(&forced));
            if best.rank.score > i32::MIN {
                sum_ln[ai] += (best.rank.score.max(1) as f64).ln();
                cnt[ai] += 1;
            }
        }
    }
    let mut out = Vec::with_capacity(n_act);
    for i in 0..n_act {
        out.push(if cnt[i] > 0 {
            (sum_ln[i] / cnt[i] as f64) as f32
        } else {
            0.0
        });
    }
    out
}

/// Optional `GKNet` Policy + Advantage + Value guidance for `ismcts` and pure `nn` modes.
pub struct NnGuidance<'a> {
    pub net: &'a crate::nn::GkNet,
    pub vocab: &'a crate::nn::NnVocab,
    pub val_weight: f32,
    pub pol_weight: f32,
}

/// Pure Master-driven pre-lock option-value / hand-room adjustment for `seedlock-fast`
/// `belief` mode (only before seed lock, early in the exam when `limit_turn - turn >= 3`).
///
/// Permanent setup drinks (`ExamStatusEnchant` with `effectTurn < 0`, or permanent
/// `ExamLessonBuff` / `ExamReview` / `ExamFullPowerPoint` buffs) incur zero penalty.
/// Irreversible tactical drinks (Create/Draw/Hold/Boost/Repeat/ExtraPlay/etc.) require a
/// modest margin before locking so noisy shallow rollouts don't burn scarce drinks or fill
/// the hand ahead of a playable draw card (which both wastes draws and delays seed lock).
fn belief_option_adjust(root: &Engine, action: i32, has_card: bool, max_playable_draw: usize) -> f64 {
    if !has_card || root.turn > 3 || root.limit_turn - root.turn < 3 {
        return 0.0;
    }
    if action < -1 {
        let slot = (-2_i64 - i64::from(action)) as usize;
        let Some(drink) = root.drinks.get(slot) else {
            return 0.0;
        };
        let mut is_setup = true;
        let mut adds_hand = false;
        let mut moves_deck = false;
        let mut seen = 0usize;
        for e in root.master.consumable_effect_views(drink.id(), true) {
            seen += 1;
            let row = e.as_row();
            let turns = n(&row["effectTurn"]);
            let val = n(&row["effectValue1"]);
            let ty = tail(e.ty());
            match ty {
                "ExamReview" | "ExamLessonBuff" | "ExamFullPowerPoint" if val > 0 => {}
                "ExamStatusEnchant" if turns < 0 => {}
                "ExamCardCreateSearch"
                    if tail(s(&row["movePositionType"])) == "Hand" =>
                {
                    is_setup = false;
                    adds_hand = true;
                }
                "ExamCardDraw" => {
                    is_setup = false;
                    adds_hand = true;
                }
                "ExamCardMove" => {
                    is_setup = false;
                    let sid = s(&row["produceCardSearchId"]);
                    let pos = s(&root.master.search(sid)["cardPositionType"]);
                    if pos.contains("Deck") {
                        moves_deck = true;
                    }
                }
                _ => {
                    is_setup = false;
                }
            }
        }
        if seen > 0 && is_setup {
            return 0.0;
        }
        let mut pen = -0.08;
        if adds_hand {
            let hand_limit = root.config.settings.hand_limit.max(1) as usize;
            let room_after_drink = hand_limit.saturating_sub(root.pools.hand.len() + 1);
            // Playing a card frees 1 slot before its draw resolves, so draws overflow if
            // `max_playable_draw > room_after_drink + 1` (or if drink caps hand at limit).
            if room_after_drink == 0 || max_playable_draw > room_after_drink + 1 {
                pen -= 0.08;
            }
        }
        if moves_deck {
            // Mid-deck moves (e.g. DeckGrave -> Hold) both spend a tactical drink and
            // perturb the hidden deck order before seed lock.
            pen -= 0.08;
        }
        return pen;
    }
    if action >= 0 && root.turn <= 2 && root.pools.deck.len() >= 2 {
        if card_draw_amount(root, action as usize) > 0 {
            return 0.03;
        }
    }
    0.0
}

/// Pre-lock confirmation option-value multiplier: preserves finite-turn score multipliers,
/// encore/burst drinks, and irreversible tactical drinks on Turn 1-2 until seed lock
/// gives 100% perfect information, while leaving pure permanent setup drinks untouched.
fn belief_confirm_mult(root: &Engine, action: i32, has_card: bool, max_playable_draw: usize) -> f64 {
    if !has_card || root.turn > 2 || root.limit_turn - root.turn < 4 {
        return 1.0;
    }
    if action < -1 {
        let slot = (-2_i64 - i64::from(action)) as usize;
        let Some(drink) = root.drinks.get(slot) else {
            return 1.0;
        };
        let mut is_setup = true;
        let mut is_burst_or_mult = false;
        let mut adds_hand = false;
        let mut moves_deck = false;
        let mut seen = 0usize;
        for e in root.master.consumable_effect_views(drink.id(), true) {
            seen += 1;
            let row = e.as_row();
            let turns = n(&row["effectTurn"]);
            let val = n(&row["effectValue1"]);
            let ty = tail(e.ty());
            match ty {
                "ExamReview" | "ExamLessonBuff" | "ExamFullPowerPoint" | "ExamCardPlayAggressive"
                    if val > 0 => {}
                "ExamStatusEnchant" if turns < 0 => {}
                "ExamLessonValueMultiple"
                | "ExamParameterBuff"
                | "ExamParameterBuffMultiplePerTurn"
                | "ExamLessonAddMultipleParameterBuff"
                | "ExamCardSearchEffectPlayCountBuff"
                | "ExamPlayableValueAdd"
                | "ExamExtraTurn"
                | "ExamForcePlayCardSearch"
                | "ExamLesson"
                | "ExamLessonFix"
                | "ExamLessonDependBlock"
                | "ExamLessonDependExamReview"
                | "ExamLessonDependExamCardPlayAggressive"
                | "ExamLessonDependParameterBuff"
                | "ExamLessonDependStamina"
                | "ExamMultipleLessonBuffLesson" => {
                    is_setup = false;
                    is_burst_or_mult = true;
                }
                "ExamCardCreateSearch" => {
                    is_setup = false;
                    is_burst_or_mult = true;
                    if tail(s(&row["movePositionType"])) == "Hand" {
                        adds_hand = true;
                    }
                }
                "ExamCardDraw" => {
                    is_setup = false;
                    adds_hand = true;
                }
                "ExamCardMove" => {
                    is_setup = false;
                    let sid = s(&row["produceCardSearchId"]);
                    let pos = s(&root.master.search(sid)["cardPositionType"]);
                    if pos.contains("Deck") {
                        moves_deck = true;
                    }
                }
                _ => {
                    is_setup = false;
                }
            }
        }
        if seen > 0 && is_setup {
            return 1.0;
        }
        if is_burst_or_mult && root.limit_turn - root.turn >= 5 {
            return 0.86;
        }
        let mut mult = 0.94;
        if adds_hand {
            let hand_limit = root.config.settings.hand_limit.max(1) as usize;
            let room_after_drink = hand_limit.saturating_sub(root.pools.hand.len() + 1);
            if room_after_drink == 0 || max_playable_draw > room_after_drink + 1 {
                mult -= 0.03;
            }
        }
        if moves_deck {
            mult -= 0.03;
        }
        return mult;
    }
    if action >= 0 && root.pools.deck.len() >= 2 && card_draw_amount(root, action as usize) > 0 {
        return 1.015;
    }
    1.0
}

fn card_draw_amount(root: &Engine, hand_idx: usize) -> usize {
    let Some(&cid) = root.pools.hand.get(hand_idx) else {
        return 0;
    };
    let card = root.card(cid);
    let row = root.master.card(card.id(), card.upgrade_count());
    let mut draw = 0usize;
    for pe in arr(&row["playEffects"]) {
        if let Some(ev) = root.master.effect_view(s(&pe["produceExamEffectId"])) {
            if tail(ev.ty()) == "ExamCardDraw" {
                draw += n(&ev.as_row()["effectValue1"]).max(0) as usize;
            }
        }
    }
    draw
}

/// Compare the same public roots on a supplied belief bank. The search seeds randomize
/// exploration, not the decks. No private world is singled out as the actual episode.
#[allow(clippy::too_many_arguments)]
pub fn choose_on_world_bank(
    worlds: &[Engine], seeds: &[u32], actions: &[i32], budget_ms: u64, threads: usize,
    level: u8, inner: usize, nn: Option<&NnGuidance<'_>>, mode: &str,
) -> R<Cell> {
    choose_on_world_bank_with_auto_hold(worlds, seeds, actions, budget_ms, threads, level, inner, nn, mode, None)
}

#[allow(clippy::too_many_arguments)]
pub fn choose_on_world_bank_with_auto_hold(
    worlds: &[Engine], seeds: &[u32], actions: &[i32], budget_ms: u64, threads: usize,
    level: u8, inner: usize, nn: Option<&NnGuidance<'_>>, mode: &str,
    online_auto_deck_hold: Option<usize>,
) -> R<Cell> {
    if worlds.is_empty() || worlds.len() != seeds.len() || actions.is_empty() {
        return Err("empty or unpaired world bank".into());
    }
    let start = Instant::now();
    let prior = nn.map(|g| {
        let st = if let Some(mut sim) = to_live_sim(&worlds[0]) {
            g.vocab.extract_state_sim(&mut sim, Some(actions))
        } else {
            g.vocab.extract_state(&mut worlds[0].clone(), Some(actions))
        };
        let (logits, adv, _) = g.net.forward_v2(&st);
        let logp = crate::nn::GkNet::log_softmax(&logits);
        logp.into_iter().enumerate().map(|(i, p)| {
            g.pol_weight * p + if g.net.has_adv_head { g.val_weight * adv[i] } else { 0.0 }
        }).collect::<Vec<_>>()
    });
    if mode == "belief" {
        return Ok(belief::choose(worlds, seeds, actions, budget_ms, threads, level, inner,
            nn, online_auto_deck_hold, prior.as_deref(), start));
    }
    let (scores, rollouts, steps) = eval_actions_across_worlds(
        worlds, seeds, actions, budget_ms, threads, level, inner, false, nn, online_auto_deck_hold,
    );
    let mut best = actions[0];
    let mut best_metric = f64::NEG_INFINITY;
    let mut expected = Vec::with_capacity(actions.len());
    for (i, (&a, samples)) in actions.iter().zip(&scores).enumerate() {
        let mean_log = samples.iter().map(|&x| f64::from(x.max(1)).ln()).sum::<f64>() / samples.len().max(1) as f64;
        let metric = mean_log + prior.as_ref().map_or(0.0, |p| f64::from(p[i]));
        if metric > best_metric { best_metric = metric; best = a; }
        expected.push(data!({"action": a, "geo": if samples.is_empty() { 0 } else { mean_log.exp().round() as i64 }, "n": samples.len() as i32}));
    }
    Ok(data!({"action": best, "mode": mode, "worlds": worlds.len() as i32, "rollouts": rollouts as i64,
        "steps": steps as i64, "earlyStop": false, "elapsedMs": start.elapsed().as_secs_f64() * 1000.0,
        "expected": Cell::array(expected)}))
}

/// Pure `GKNet` zero-search action selection (`--mode nn`, <0.5 ms/step).
pub fn nn_choose_action(
    base: &Engine,
    legal_actions: &[i32],
    g: &NnGuidance<'_>,
    t0: Instant,
) -> R<Cell> {
    if legal_actions.is_empty() {
        return Err("nn_choose_action requires at least one legal action".into());
    }
    if legal_actions.len() == 1 {
        return Ok(data!({
            "action": legal_actions[0],
            "mode": "forced",
            "earlyStop": true,
            "rollouts": 0,
            "steps": 0,
            "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0
        }));
    }
    let st = if let Some(mut sim) = to_live_sim(base) {
        g.vocab.extract_state_sim(&mut sim, Some(legal_actions))
    } else {
        let mut root_clone = base.clone();
        g.vocab.extract_state(&mut root_clone, Some(legal_actions))
    };
    let (logits, advs, root_v) = g.net.forward_v2(&st);
    let logp = crate::nn::GkNet::log_softmax(&logits);
    let mut best_i = 0usize;
    let mut best_sc = f32::NEG_INFINITY;
    for i in 0..legal_actions.len() {
        let sc = if g.net.has_adv_head && g.val_weight.abs() > 1e-6 {
            g.val_weight * advs[i] + g.pol_weight * logp[i]
        } else {
            logits[i]
        };
        if sc > best_sc {
            best_sc = sc;
            best_i = i;
        }
    }
    Ok(data!({
        "action": legal_actions[best_i],
        "mode": if g.net.has_adv_head && g.val_weight.abs() > 1e-6 { "nn-adv" } else { "nn" },
        "earlyStop": true,
        "worlds": 0,
        "rollouts": 0,
        "steps": 0,
        "rootVal": root_v as f64,
        "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0
    }))
}

/// Open-information GNRPA solver directly on an existing GexBoard (no deck reshuffle).
/// Uses bounded exhaustive DFS when `limit_turn - turn <= 1`,
/// and runs multi-alpha / multi-level diverse 16-thread GNRPA otherwise.
pub fn gnrpa_solve_board(
    base: &Engine,
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
    seed: u32,
) -> Cell {
    gnrpa_solve_board_filtered(base, budget_ms, threads, level, inner_iter, seed, None)
}

/// Direct bounded exhaustive endgame DFS entry point (returns `(best_score, visited_nodes, proven)`).
pub fn endgame_solve_board(base: &Engine, budget_ms: u64, threads: usize) -> (i32, u64, bool) {
    let deadline = Instant::now() + Duration::from_millis(budget_ms.max(10));
    let (line, nodes, proven) = endgame::solve(base, deadline, None, threads.clamp(1, 32));
    (line.rank.score, nodes, proven)
}

/// Same as `gnrpa_solve_board`, operating directly on `FastEngine` (zero `Engine` conversion).
pub fn gnrpa_solve_sim(
    base: &crate::sim::FastEngine,
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
    seed: u32,
    root_filter: Option<&[i32]>,
) -> Cell {
    gnrpa_solve_sim_with_options(
        base,
        SolveOptions {
            budget_ms,
            threads,
            level,
            inner_iter,
            seed,
            objective: SearchObjective::MaxScore,
        },
        root_filter,
    )
}

/// Configurable open-information solver operating directly on `FastEngine`.
pub fn gnrpa_solve_sim_with_options(
    base: &crate::sim::FastEngine,
    opts: SolveOptions,
    root_filter: Option<&[i32]>,
) -> Cell {
    let t0 = Instant::now();
    let deadline = t0 + Duration::from_millis(opts.budget_ms.max(10));
    let t_count = opts.threads.clamp(1, 32);
    let initial_drinks = base.drinks_remaining();
    let rem_turns = base.limit_turn() - base.turn();
    let rf_opt = root_filter.filter(|rf| !rf.is_empty());
    let objective = opts.objective;

    let mut total_rollouts = 0u64;
    let mut total_steps = 0u64;
    let mut best = BestLine::empty(-1);
    let mut proven_optimal = false;

    // `endgame::solve_sim` uses a pure-score TT; only invoke it for standard `MaxScore`.
    if objective.is_max_score() && rem_turns <= 1 {
        let tail_ms = if rem_turns <= 0 {
            (opts.budget_ms * 75 / 100).min(1500).max(20)
        } else {
            (opts.budget_ms * 45 / 100).min(1000).max(20)
        };
        let (tail_line, tail_nodes, proven) = endgame::solve_sim(
            base,
            deadline.min(t0 + Duration::from_millis(tail_ms)),
            rf_opt,
            t_count,
        );
        total_steps += tail_nodes;
        if tail_line.rank > best.rank && !tail_line.commands.is_empty() {
            best = tail_line;
        }
        if proven {
            proven_optimal = true;
        }
    }

    if !proven_optimal && Instant::now() < deadline {
        let rem_ms = deadline
            .saturating_duration_since(Instant::now())
            .as_millis() as u64;
        if let Some((f_rank, f_acts, f_selects, f_rollouts, f_steps)) =
            crate::sim::gnrpa_solve_fast_engine_with_objective(
                base,
                rem_ms.max(10),
                t_count,
                opts.level,
                opts.inner_iter,
                opts.seed,
                rf_opt,
                objective,
            )
        {
            total_rollouts += f_rollouts;
            total_steps += f_steps;
            if f_rank != crate::sim::gnrpa::FastRank::MIN {
                let rank = LineRank::from_metrics(
                    f_rank.score,
                    base.limit_border(),
                    f_rank.drinks_remaining,
                    f_rank.stamina,
                    f_rank.neg_turn,
                    objective,
                );
                if rank > best.rank {
                    let first_action = f_acts.first().copied().unwrap_or(-1);
                    best = BestLine {
                        rank,
                        first_action,
                        commands: f_acts
                            .into_iter()
                            .zip(f_selects)
                            .map(|(action, selects)| RecordedCommand { action, selects })
                            .collect(),
                        seq: PolicySequence::default(),
                    };
                }
            }
        } else {
            let root_sim = base.clone_with_selector(live_selector(false));
            let alphas = [1.0f32, 0.70, 1.30, 0.85];
            let results: Vec<(BestLine, SearchStats)> = if t_count == 1 {
                let _og = ObjectiveGuard::enter(objective);
                vec![search_world_gnrpa_cfg::<false>(
                    &root_sim, opts.seed, deadline, opts.level, opts.inner_iter, 1.0, rf_opt, None,
                )]
            } else {
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(t_count);
                    for ti in 0..t_count {
                        let s = opts.seed.wrapping_add((ti as u32 + 1).wrapping_mul(0x9e37_79b9));
                        let alpha = alphas[ti % alphas.len()];
                        let (t_lvl, t_iter) =
                            if opts.budget_ms >= 1200 && rem_turns >= 3 && t_count >= 8 && ti % 4 == 3 {
                                (3u8, 10usize)
                            } else {
                                let it = match ti % 3 {
                                    0 => opts.inner_iter,
                                    1 => (opts.inner_iter * 3 / 2).min(36),
                                    _ => (opts.inner_iter * 4 / 5).max(12),
                                };
                                (opts.level, it)
                            };
                        let sim_ref = &root_sim;
                        handles.push(scope.spawn(move || {
                            let _og = ObjectiveGuard::enter(objective);
                            search_world_gnrpa_cfg::<false>(
                                sim_ref, s, deadline, t_lvl, t_iter, alpha, rf_opt, None,
                            )
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                })
            };

            for (line, st) in results {
                total_rollouts += st.rollouts;
                total_steps += st.steps;
                if line.rank > best.rank {
                    best = line;
                }
            }
        }
    }

    let actions: Vec<Cell> = best.commands.iter().map(|c| data!(c.action)).collect();
    let selects: Vec<Cell> = best
        .commands
        .iter()
        .map(|c| {
            Cell::array(
                c.selects
                    .iter()
                    .map(|sel| Cell::array(sel.iter().map(|&idx| data!(idx as i32)).collect()))
                    .collect(),
            )
        })
        .collect();
    let drinks_used = if best.rank == LineRank::MIN {
        0
    } else {
        (initial_drinks - best.rank.drinks_remaining).max(0)
    };
    let best_turn = if best.rank == LineRank::MIN {
        base.turn()
    } else {
        -best.rank.neg_turn
    };
    let capped = base.limit_border() > 0 && best.rank.score >= base.limit_border();
    let target_score = objective.target();
    let target_achieved = target_score.map(|t| best.rank != LineRank::MIN && best.rank.score >= t);
    data!({
        "score": best.rank.score,
        "provenOptimal": proven_optimal,
        "drinksUsed": drinks_used,
        "drinksRemaining": best.rank.drinks_remaining,
        "stamina": best.rank.stamina,
        "turn": best_turn,
        "capped": capped,
        "targetScore": target_score.map(|t| data!(t)).unwrap_or(Cell::Null),
        "targetAchieved": target_achieved.map(|b| data!(b)).unwrap_or(Cell::Null),
        "actions": Cell::array(actions),
        "selects": Cell::array(selects),
        "rollouts": total_rollouts as i64,
        "steps": total_steps as i64,
        "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0
    })
}

/// Same as `gnrpa_solve_board`, restricting the root move to `root_filter` when provided.
pub fn gnrpa_solve_board_filtered(
    base: &Engine,
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
    seed: u32,
    root_filter: Option<&[i32]>,
) -> Cell {
    gnrpa_solve_board_with_options(
        base,
        SolveOptions {
            budget_ms,
            threads,
            level,
            inner_iter,
            seed,
            objective: SearchObjective::MaxScore,
        },
        root_filter,
    )
}

/// Configurable open-information GNRPA solver on an `Engine` with custom `SearchObjective` & optional `root_filter`.
pub fn gnrpa_solve_board_with_options(
    base: &Engine,
    opts: SolveOptions,
    root_filter: Option<&[i32]>,
) -> Cell {
    if let Some(fast_root) = crate::sim::FastEngine::try_from_engine(base) {
        return gnrpa_solve_sim_with_options(&fast_root, opts, root_filter);
    }
    let t0 = Instant::now();
    let initial_drinks: i32 = base.drinks.iter().map(|d| d.uses.max(0)).sum();
    let target_score = opts.objective.target();
    data!({
        "score": i32::MIN,
        "provenOptimal": false,
        "drinksUsed": 0,
        "drinksRemaining": initial_drinks,
        "stamina": base.stamina,
        "turn": base.turn,
        "capped": false,
        "targetScore": target_score.map(|t| data!(t)).unwrap_or(Cell::Null),
        "targetAchieved": target_score.map(|_| data!(false)).unwrap_or(Cell::Null),
        "actions": Cell::array(Vec::new()),
        "selects": Cell::array(Vec::new()),
        "rollouts": 0i64,
        "steps": 0i64,
        "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0
    })
}

#[cfg(test)]
mod belief_option_tests {
    use super::*;

    #[test]
    fn belief_option_preserves_setup_drinks_and_guards_crowding_and_deck_moves() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceDrink"] = data!([
            {"id":"d_setup","produceDrinkEffectIds":["e_setup"]},
            {"id":"d_create","produceDrinkEffectIds":["e_create"]},
            {"id":"d_hold","produceDrinkEffectIds":["e_hold"]}
        ]);
        tables["ProduceExamEffect"] = data!([
            {"id":"e_setup","effectType":"ProduceExamEffectType_ExamStatusEnchant","effectTurn":-1},
            {"id":"e_create","effectType":"ProduceExamEffectType_ExamCardCreateSearch","movePositionType":"ProduceCardMovePositionType_Hand"},
            {"id":"e_hold","effectType":"ProduceExamEffectType_ExamCardMove","movePositionType":"ProduceCardMovePositionType_Hold","produceCardSearchId":"s_dg"},
            {"id":"e_draw3","effectType":"ProduceExamEffectType_ExamCardDraw","effectValue1":3}
        ]);
        tables["ProduceCardSearch"] = data!([
            {"id":"s_dg","cardPositionType":"ProduceCardPositionType_DeckGrave"}
        ]);
        tables["ProduceCard"] = data!([
            {"id":"c_draw","upgradeCount":1,"playEffects":[{"produceExamEffectId":"e_draw3"}]},
            {"id":"c_plain","upgradeCount":0,"playEffects":[]}
        ]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap());
        let mut b = Engine::empty(master, &mut data!({}));
        b.turn = 1;
        b.limit_turn = 12;
        for id in ["d_setup", "d_create", "d_hold"] {
            b.drinks.push(Drink::new(data!(id)).unwrap());
        }
        let h0 = b.add_card(data!({"id":"c_draw","upgradeCount":1}));
        let h1 = b.add_card(data!({"id":"c_plain","upgradeCount":0}));
        let h2 = b.add_card(data!({"id":"c_plain","upgradeCount":0}));
        b.pools.hand = vec![h0, h1, h2];
        let d0 = b.add_card(data!({"id":"c_plain","upgradeCount":0}));
        let d1 = b.add_card(data!({"id":"c_plain","upgradeCount":0}));
        b.pools.deck = vec![d0, d1];

        assert_eq!(belief_option_adjust(&b, -2, true, 3), 0.0);
        assert!((belief_option_adjust(&b, -3, true, 3) - (-0.16)).abs() < 1e-9);
        assert!((belief_option_adjust(&b, -4, true, 3) - (-0.16)).abs() < 1e-9);
        assert!((belief_option_adjust(&b, 0, true, 3) - 0.03).abs() < 1e-9);
        assert_eq!(belief_option_adjust(&b, 1, true, 3), 0.0);
        assert_eq!(belief_option_adjust(&b, -3, true, 0), -0.08);
    }

    #[test]
    fn silent_repeated_hold_fills_available_slots_but_explicit_select_can_decline() {
        let mut tables = data!({});
        for &key in crate::master_pack::REQUIRED_TABLES { tables[key] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"twice","produceDrinkEffectIds":["hold","hold"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"both",
            "pickRangeType":"Select","pickCountMin":0,"pickCountMax":2,"movePositionType":"ProduceCardMovePositionType_Hold"}]);
        tables["ProduceCardSearch"] = data!([{"id":"both","cardPositionType":"ProduceCardPositionType_DeckGrave"}]);
        tables["ProduceCard"] = data!([{"id":"old"},{"id":"p_card-00-acc-0_002"},{"id":"regular","upgradeCount":1}]);
        let m = Master::from_pack(data!({"version":2,"rules":{"holdLimit":2},"tables":tables})).unwrap();
        let mut b = Engine::empty(Arc::new(m), &mut data!({}));
        b.turn = 1;
        b.limit_turn = 2;
        b.drinks.push(Drink::new(data!("twice")).unwrap());
        let old = b.add_card(data!({"id":"old"}));
        let accident = b.add_card(data!({"id":"p_card-00-acc-0_002"}));
        let regular = b.add_card(data!({"id":"regular","upgradeCount":1}));
        b.pools.hold.push(old);
        b.pools.deck.push(accident);
        b.pools.grave.push(regular);
        let mut explicit = b.clone();
        explicit.step_with_selects(-2, vec![vec![], vec![]]).unwrap();
        assert_eq!(explicit.pools.deck, [accident]);
        assert_eq!(explicit.pools.hold, [old]);
        for (plan, matches) in [
            (Some(vec![vec![0, 1], vec![0]]), true),
            (Some(vec![vec![1, 0], vec![0]]), false),
            (Some(vec![vec![0, 1]]), false),
            (Some(vec![vec![0, 1], vec![0], vec![]]), false),
            (Some(vec![vec![], vec![]]), false),
        ] {
            let mut trial = b.clone();
            let receipt = replay_hosted_command(&mut trial, -2, 3, plan).unwrap();
            assert_eq!(receipt.matched_issued, matches);
            assert_eq!(receipt.prompts, 2);
            assert_eq!(trial.pools.hold, [regular, old]); // A stale plan cannot influence the selection.
            assert_eq!(trial.pools.grave, [accident]);
        }
        let mut empty = b.clone();
        empty.pools.deck.clear();
        empty.pools.grave.clear();
        for (plan, matches) in [(vec![vec![], vec![]], true), (vec![], false)] {
            let receipt = replay_hosted_command(&mut empty.clone(), -2, 3, Some(plan)).unwrap();
            assert_eq!(receipt.matched_issued, matches);
        }
        assert!(replay_hosted_command(&mut b, -2, 3, None).unwrap().ranked_hold);
        assert!(b.pools.deck.is_empty());
        assert_eq!(b.pools.hold, [regular, old]);
        assert_eq!(b.pools.grave, [accident]);
    }

    #[test]
    fn online_auto_deck_hold_matches_verified_priority_order() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceCard"] = data!([
            {"id":"p_card-03-ido-3_135","upgradeCount":1},
            {"id":"p_card-03-act-0_042","upgradeCount":1},
            {"id":"p_card-03-men-0_044","upgradeCount":0},
            {"id":"p_card-01-act-2_030","upgradeCount":1},
            {"id":"p_card-03-men-2_112","upgradeCount":1},
            {"id":"p_card-03-act-3_188","upgradeCount":1},
            {"id":"p_card-00-acc-0_002","upgradeCount":0}
        ]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let mut b = Engine::empty(master, &mut data!({}));
        // Initial loadout deck: 0..5
        let c0 = b.add_card(data!({"id":"p_card-03-ido-3_135","upgradeCount":1}));
        let c1 = b.add_card(data!({"id":"p_card-03-act-0_042","upgradeCount":1}));
        let c2 = b.add_card(data!({"id":"p_card-03-men-0_044","upgradeCount":0}));
        let c3 = b.add_card(data!({"id":"p_card-01-act-2_030","upgradeCount":1}));
        let c4 = b.add_card(data!({"id":"p_card-03-men-2_112","upgradeCount":1}));
        let c5 = b.add_card(data!({"id":"p_card-01-act-2_030","upgradeCount":1}));
        let init_len = 6;
        // Dynamically created mid-exam cards: >= init_len
        let c_gen = b.add_card(data!({"id":"p_card-03-act-3_188","upgradeCount":1}));
        let c_trb = b.add_card(data!({"id":"p_card-00-acc-0_002","upgradeCount":0}));

        let mk = |cid: C| SelectCand {
            handle: cid as u16,
            form_idx: 0,
            id_hash: b.card(cid).id_hash(),
            up: b.card(cid).upgrade_count() as i8,
            cust_count: b.card(cid).customize_count() as i8,
            is_trouble: b.card(cid).is_trouble(),
        };
        // Initial cards only: picks loadout index 0 (`135+1`) regardless of shuffled pool position.
        assert_eq!(crate::sim::pick_auto_deck_hold(&[mk(c3), mk(c2), mk(c1), mk(c0)], 1, 1, init_len), vec![3]);
        // Without index 0, `max=2` skips unupgraded `c2` and trouble `c_trb`, picks `c1` and `c3`.
        assert_eq!(crate::sim::pick_auto_deck_hold(&[mk(c_trb), mk(c5), mk(c4), mk(c2), mk(c3), mk(c1)], 0, 2, init_len), vec![4, 5]);
        // Dynamically created upgraded card `c_gen` beats initial deck cards; second pick is `c3`.
        assert_eq!(crate::sim::pick_auto_deck_hold(&[mk(c2), mk(c5), mk(c_gen), mk(c3)], 0, 2, init_len), vec![2, 3]);
    }
}
