//! Lightweight in-process multi-threaded GNRPA + PIMC search (both open-info and blind-play).
//! Supports live Select sampling inside rollouts (strictly recorded for independent replay)
//! and cap-aware secondary ranking (save drinks -> keep stamina -> fewer turns).
use crate::model::next_rand;
mod belief;
mod drink_timing;
pub(crate) mod endgame;
pub mod ismcts;
pub mod opening_market;
mod prefix_reuse;
use prefix_reuse::fixed_reused;
pub mod public_tree;
pub mod route;

use crate::*;
use std::cell::RefCell;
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
fn fnv1a(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
fn move_code(e: &Engine, action: i32) -> u64 {
    move_key(e, action, move_context::<false>(e))
}

#[inline]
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
fn select_effect_tag(effect: &Cell) -> u64 {
    let et = tail(s(&effect["effectType"]));
    let mp = tail(s(&effect["movePositionType"]));
    let h = fnv1a(0x51e7_0001_cafe_babe, et.as_bytes());
    fnv1a(h ^ 0x2468_ace0, mp.as_bytes())
}

#[inline]
fn select_candidate_code(e: &Engine, effect_tag: u64, cid: C) -> u64 {
    let turn = (e.turn.clamp(0, 63) as u64) << 57;
    let card = e.card(cid);
    let h = (effect_tag ^ card.id_hash().wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ ((card.upgrade_count().clamp(0, 15) as u64) << 44)
        ^ ((card.customize_count().clamp(0, 15) as u64) << 40);
    // Bit 63 = 1 marks Select codes strictly disjoint from normal move_code.
    (h & 0x01ff_ffff_ffff_ffff) | (1u64 << 63) | turn
}

#[inline]
fn select_stop_code(e: &Engine, effect_tag: u64, picked_so_far: usize) -> u64 {
    let turn = (e.turn.clamp(0, 63) as u64) << 57;
    let h = effect_tag ^ 0x5709_5709_0000_0000 ^ (picked_so_far as u64);
    (h & 0x01ff_ffff_ffff_ffff) | (1u64 << 63) | turn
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

#[inline]
fn legal_actions_into(e: &mut Engine, out: &mut Vec<i32>) -> bool {
    legal_menu(e, out).0
}

/// The rollout policy needs to know whether there is a card; an exhaustive
/// search also needs to know whether a failed predicate hid any legal move.
#[inline]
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

/// Lexicographic line quality: primary is score; on ties (especially score-capped
/// exams with limitBorder > 0), prefer saving drinks, keeping stamina, and fewer turns.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[cfg_attr(feature = "route-ledger", derive(serde::Serialize))]
struct LineRank {
    score: i32,
    drinks_remaining: i32,
    stamina: i32,
    neg_turn: i32,
}

impl LineRank {
    const MIN: Self = Self {
        score: i32::MIN,
        drinks_remaining: i32::MIN,
        stamina: i32::MIN,
        neg_turn: i32::MIN,
    };

    #[inline]
    fn of(e: &Engine) -> Self {
        let score = e.score_of();
        let drinks_remaining: i32 = e.drinks.iter().map(|d| d.uses.max(0)).sum();
        // When limitBorder > 0 and cap is reached (or on any exact score tie),
        // fewer drinks spent -> higher remaining stamina -> fewer turns wins.
        Self {
            score,
            drinks_remaining,
            stamina: e.stamina,
            neg_turn: -e.turn,
        }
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
#[cfg_attr(feature = "route-ledger", derive(PartialEq, Eq, serde::Serialize))]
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

// Called only for genuine menus. Keep the summation and subtraction order
// identical for actions and Selects, including the last-index fallback.
#[inline]
fn sample_logits(weights: &mut [f32], max_w: f32, rng: &mut u32) -> usize {
    let mut total = 0.0;
    for w in weights.iter_mut() {
        *w = (*w - max_w).clamp(-20.0, 0.0).exp();
        total += *w;
    }
    let mut pick = sample_f32(rng) * total;
    for (i, &p) in weights.iter().enumerate() {
        pick -= p;
        if pick <= 0.0 { return i; }
    }
    weights.len() - 1
}

struct LiveSelectCtx {
    policy_ptr: *const PolicyMap,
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
    // Separate from route search: a recorded Select must never gain an answer
    // just because a solver happens to have its auto-hold guard installed.
    static SILENT_REPLAY: RefCell<Option<SilentReplay>> = const { RefCell::new(None) };
}

impl LiveSelectCtx {
    fn new(policy: &PolicyMap, prng: u32, seq: Option<PolicySequence>) -> Self {
        let (mut weights, mut indexes, mut recorded) = LIVE_SELECT_POOL.with_borrow_mut(|p| {
            (std::mem::take(&mut p.0), std::mem::take(&mut p.1), std::mem::take(&mut p.2))
        });
        weights.clear();
        indexes.clear();
        recorded.clear();
        Self { policy_ptr: policy, prng, seq, weights, indexes, recorded }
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

fn is_deck_hold_select(e: &Engine, effect: &Cell) -> bool {
    tail(s(&effect["effectType"])) == "ExamCardMove"
        && tail(s(&effect["movePositionType"])) == "Hold"
        && {
            let sid = s(&effect["produceCardSearchId"]);
            matches!(tail(s(&e.master.search(sid)["cardPositionType"])), "Deck" | "DeckGrave")
        }
}

/// Deterministic `gakumas.wiki` auto-selection rule for unprompted `Deck`/`DeckGrave -> Hold`
/// effects. A fitting menu is taken in encounter order. Oversubscribed menus rank by:
///   1) Non-trouble cards before Trouble/Accident cards
///   2) Higher `upgradeCount` first
///   3) Dynamically created cards (`cid >= init_len`) before initial loadout deck cards
///   4) Initial loadout deck index ascending (`cid`)
fn pick_online_auto_deck_hold(
    e: &Engine,
    candidates: &[C],
    min_u: usize,
    max_u: usize,
    init_len: usize,
) -> Vec<usize> {
    if max_u == 0 || candidates.is_empty() {
        return Vec::new();
    }
    // Hosted takes even an accident when the entire menu fits. In a repeated
    // hold, taking it on the first pass can change the next pass via overflow.
    if candidates.len() == max_u {
        return (0..max_u).collect();
    }
    let ranked = candidates.iter().enumerate().map(|(i, &cid)| {
        let card = e.card(cid);
        let trouble = card.is_trouble();
        ((trouble, std::cmp::Reverse(card.upgrade_count()), cid < init_len, cid), i)
    });
    // The usual effect asks for exactly one card. No ranking buffer or sort
    // on this path; the index belongs to the original physical candidate list.
    if max_u == 1 {
        return match ranked.min() {
            Some(((trouble, ..), i)) if !trouble || min_u != 0 => vec![i],
            _ => Vec::new(),
        };
    }
    let mut ranked: Vec<_> = ranked.collect();
    ranked.sort_unstable();
    let mut picks = Vec::with_capacity(max_u);
    for ((trb, ..), i) in ranked {
        if picks.len() >= max_u {
            break;
        }
        if trb && picks.len() >= min_u {
            break;
        }
        picks.push(i);
    }
    picks.sort_unstable();
    picks
}

#[derive(Clone, Copy, Default)]
pub struct HostedPicks {
    pub ranked_hold: bool,
    pub forced: bool,
    pub prompts: usize,
    /// The entire issued transcript agreed with independently chosen answers.
    pub matched_issued: bool,
}

struct SilentReplay {
    deck_len: usize,
    remaining: Option<std::vec::IntoIter<Vec<usize>>>,
    facts: HostedPicks,
}

/// Replay a completed command with no explicit Select. Do not consult a later
/// observation or choose among multiple answers except for the known hold rule.
pub fn replay_hosted_command(e: &mut Engine, action: i32, initial_deck_len: usize,
                             issued: Option<Vec<Vec<usize>>>) -> R<HostedPicks> {
    struct Restore(Option<SilentReplay>);
    impl Drop for Restore {
        fn drop(&mut self) { SILENT_REPLAY.set(self.0.take()); }
    }
    let _guard = Restore(SILENT_REPLAY.replace(Some(SilentReplay {
        deck_len: initial_deck_len, remaining: issued.map(Vec::into_iter), facts: HostedPicks::default(),
    })));
    e.step_with_selects(action, Vec::new())?;
    Ok(SILENT_REPLAY.with_borrow(|slot| {
        let ctx = slot.as_ref().unwrap();
        HostedPicks { matched_issued: ctx.facts.prompts != 0 && ctx.remaining.as_ref().is_some_and(|p| p.len() == 0),
                      ..ctx.facts }
    }))
}

pub(crate) fn implicit_hosted_pick(e: &Engine, candidates: &[C], min: i32, max: i32, effect: &Cell) -> Option<Vec<usize>> {
    SILENT_REPLAY.with_borrow_mut(|slot| {
        let ctx = slot.as_mut()?;
        let hi = (max.max(0) as usize).min(candidates.len());
        let lo = (min.max(0) as usize).min(hi);
        // All members of a larger menu are not a forced *ordered* answer.
        let fixed: Option<&[usize]> = if hi == 0 { Some(&[]) }
            else if lo == 1 && candidates.len() == 1 { Some(&[0]) } else { None };
        let pick = if let Some(answer) = fixed {
            ctx.facts.forced = true;
            answer.to_vec()
        } else if is_deck_hold_select(e, effect) {
            ctx.facts.ranked_hold = true;
            pick_online_auto_deck_hold(e, candidates, lo, hi, ctx.deck_len)
        } else { return None };
        // Never drive a silent replay with the plan it is supposed to check.
        ctx.facts.prompts += 1;
        if ctx.remaining.as_mut().is_some_and(|p| p.next().as_deref() != Some(pick.as_slice())) {
            ctx.remaining = None;
        }
        Some(pick)
    })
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

/// Called from Engine::select_indexes when select_live == true inside GNRPA playout.
/// Samples a legal subset within min..=max using the active NRPA policy and records
/// both the exact chosen indexes (for strict replay) and policy steps (for NRPA adapt).
pub(crate) fn sample_select_live(
    e: &Engine,
    candidates: &[C],
    min: i32,
    max: i32,
    effect: &Cell,
) -> Vec<usize> {
    let k = candidates.len();
    let max_u = (max.max(0) as usize).min(k);
    let min_u = (min.max(0) as usize).min(max_u);

    if let Some(init_len) = AUTO_DECK_HOLD_INIT_LEN.with(std::cell::Cell::get) {
        if is_deck_hold_select(e, effect) {
            let picked = pick_online_auto_deck_hold(e, candidates, min_u, max_u, init_len);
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

        // SAFETY: policy_ptr points to the immutable `&PolicyMap` alive on the calling
        // playout stack frame for the exact synchronous duration of `playout`.
        let policy = unsafe { &*ctx.policy_ptr };
        let etag = select_effect_tag(effect);
        let move_pos = s(&effect["movePositionType"]);
        let destructive = move_pos.ends_with("Grave")
            || move_pos.ends_with("Lost")
            || move_pos.ends_with("DeckLast");

        // O(1) card quality prior (zero table/string allocation): keeps initial rollouts
        // smart without slowing down Select-heavy exams, while NRPA adapt learns exact combos.
        let mut prior_bias = [0.0f32; 32];
        if k > 1 {
            let limit_k = k.min(32);
            for (i, &cid) in candidates.iter().take(limit_k).enumerate() {
                let card = e.card(cid);
                let quality = if card.is_trouble() {
                    -1.0
                } else {
                    (card.upgrade_count().min(3) as f32) * 0.25
                        + (card.customize_count().min(3) as f32) * 0.2
                };
                prior_bias[i] = if destructive { -quality } else { quality };
            }
        }

        let mut used = [false; 64];
        let mut picked = Vec::with_capacity(max_u);
        let weights = &mut ctx.weights;
        let indexes = &mut ctx.indexes;

        for pick_no in 0..max_u {
            // min_u < k (the all-forced case returned above), so there are
            // at least two remaining cards or one remaining card plus Stop.
            weights.clear();
            indexes.clear();
            let mut max_w = f32::NEG_INFINITY;
            let mut offer = |index, code, bias| {
                let w = policy.get(&code).copied().unwrap_or(0.0) + bias;
                if w > max_w { max_w = w; }
                if let Some(seq) = &mut ctx.seq { seq.options.push((code, bias)); }
                weights.push(w);
                indexes.push(index);
            };

            for (i, &cid) in candidates.iter().enumerate() {
                if used.get(i).copied().unwrap_or_else(|| picked.contains(&i)) {
                    continue;
                }
                let code = select_candidate_code(e, etag, cid);
                let bias = if i < 32 { prior_bias[i] } else { 0.0 };
                offer(i, code, bias);
            }
            if pick_no >= min_u {
                let code = select_stop_code(e, etag, pick_no);
                let bias = if destructive { 0.2 } else { -0.35 };
                offer(k, code, bias);
            }
            let chosen = sample_logits(weights, max_w, &mut ctx.prng);
            if let Some(seq) = &mut ctx.seq { seq.finish_menu(chosen); }
            let idx = indexes[chosen];
            if idx == k { break; } // Stop
            if idx < used.len() { used[idx] = true; }
            picked.push(idx);
        }
        picked.sort_unstable();
        ctx.recorded.push(picked.clone());
        picked
    })
}

fn playout_with_temp<const PHASE: bool>(
    root: &Engine,
    policy: &PolicyMap,
    prng: &mut u32,
    root_filter: Option<&[i32]>,
    inv_temp: f32,
    stats: &mut SearchStats,
) -> BestLine {
    playout_with_bias::<PHASE>(root, policy, prng, root_filter, inv_temp, stats, |_, _| 0.0)
}

fn playout_with_bias<const PHASE: bool>(
    root: &Engine, policy: &PolicyMap, prng: &mut u32, root_filter: Option<&[i32]>,
    inv_temp: f32, stats: &mut SearchStats, extra: impl Fn(&Engine, i32) -> f32,
) -> BestLine {
    playout_bounded::<PHASE, false>(root, policy, prng, root_filter, inv_temp, stats, 0, extra, &mut DirectPath)
}

/// `end_steps` is absolute, including work already charged by the caller.
fn playout_credits<const PHASE: bool>(
    root: &Engine, policy: &PolicyMap, prng: &mut u32, root_filter: Option<&[i32]>,
    inv_temp: f32, stats: &mut SearchStats, end_steps: u64,
) -> BestLine {
    playout_bounded::<PHASE, true>(root, policy, prng, root_filter, inv_temp, stats, end_steps, |_, _| 0.0, &mut DirectPath)
}

fn action_menu(b: &mut Engine, actions: &mut Vec<i32>, filter: Option<&[i32]>) -> bool {
    if let Some(allowed) = filter {
        actions.clear();
        actions.extend_from_slice(allowed);
        allowed.iter().any(|&a| a >= 0)
    } else {
        legal_actions_into(b, actions)
    }
}

fn action_options<'a, const PHASE: bool>(
    b: &'a Engine, actions: &'a [i32], has_card: bool, extra: &'a impl Fn(&Engine, i32) -> f32,
) -> impl Iterator<Item = (u64, f32)> + 'a {
    let context = move_context::<PHASE>(b);
    actions.iter().map(move |&a| (move_key(b, a, context), move_bias(b, a, has_card) + extra(b, a)))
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
    b: &mut Engine, actions: &mut Vec<i32>, filter: Option<&[i32]>, policy: &PolicyMap,
    prng: &mut u32, inv_temp: f32, extra: &impl Fn(&Engine, i32) -> f32,
) -> Option<i32> {
    let has_card = action_menu(b, actions, filter);
    draw_action(actions, || action_options::<PHASE>(b, actions, has_card, extra), policy, prng, inv_temp)
}

fn recorded_selects(b: &mut Engine) -> Vec<Vec<usize>> {
    if b.select_fired {
        b.select_fired = false;
        LIVE_SELECT.with_borrow_mut(|s| std::mem::take(&mut s.as_mut().unwrap().recorded))
    } else {
        Vec::new()
    }
}

// Monomorphized: an ordinary rollout has exactly one owned board, no trie
// allocations, cursor tags, or indirect calls in the sampling loop.
trait RolloutPath {
    type Position;
    fn start(&mut self, root: &Engine) -> Self::Position;
    fn board<'a>(&'a self, pos: &'a Self::Position) -> &'a Engine;
    fn finished(&self, pos: &Self::Position) -> bool { self.board(pos).is_finished() }
    fn choose<const PHASE: bool>(
        &mut self, pos: &mut Self::Position, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, prng: &mut u32, inv_temp: f32, extra: &impl Fn(&Engine, i32) -> f32,
    ) -> Option<i32>;
    fn step(&mut self, pos: &mut Self::Position, act: i32) -> R<Vec<Vec<usize>>>;
    fn learn(&mut self, policy: &mut PolicyMap, seq: &PolicySequence, alpha: f32) { adapt(policy, seq, alpha); }
    fn terminal(&mut self, _line: &BestLine, _policy: &PolicyMap) {}
}

thread_local! {
    static PLAYOUT_BOARD: RefCell<Option<Engine>> = const { RefCell::new(None) };
}

struct PlayoutBoard(Option<Engine>);

impl PlayoutBoard {
    #[inline]
    fn acquire(root: &Engine) -> Self {
        let mut b = PLAYOUT_BOARD.with_borrow_mut(Option::take).map_or_else(
            || root.clone(),
            |mut recycled| {
                recycled.reset_from(root);
                recycled
            },
        );
        b.select_live = true;
        b.select_fired = false;
        Self(Some(b))
    }
}

impl std::ops::Deref for PlayoutBoard {
    type Target = Engine;
    #[inline]
    fn deref(&self) -> &Engine {
        self.0.as_ref().unwrap()
    }
}

impl std::ops::DerefMut for PlayoutBoard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Engine {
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
    type Position = Engine;
    fn start(&mut self, root: &Engine) -> Engine {
        let mut b = root.clone();
        b.select_live = true;
        b.select_fired = false;
        b
    }
    fn board<'a>(&'a self, pos: &'a Engine) -> &'a Engine { pos }
    fn choose<const PHASE: bool>(
        &mut self, b: &mut Engine, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, prng: &mut u32, inv_temp: f32, extra: &impl Fn(&Engine, i32) -> f32,
    ) -> Option<i32> {
        choose_direct::<PHASE>(b, actions, filter, policy, prng, inv_temp, extra)
    }
    fn step(&mut self, b: &mut Engine, act: i32) -> R<Vec<Vec<usize>>> {
        b.step(act)?;
        Ok(recorded_selects(b))
    }
}

fn playout_bounded<const PHASE: bool, const METERED: bool>(
    root: &Engine, policy: &PolicyMap, prng: &mut u32, root_filter: Option<&[i32]>,
    inv_temp: f32, stats: &mut SearchStats, end_steps: u64, extra: impl Fn(&Engine, i32) -> f32,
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
    if !path.finished(&pos) || b.unsupported.len() != root.unsupported.len() {
        return BestLine::empty(-1);
    }
    let line = BestLine {
        rank: LineRank::of(b),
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
            let e = (*w - max_w).clamp(-20.0, 0.0).exp();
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
    /// A new subsearch has zeroed counters; give it at most 1/n of the unspent allowance.
    fn share(self, stats: &SearchStats, n: u32) -> Self;
    fn step_cap(self) -> Option<u64> { None }
    // A timed repair probe can count real commands without acquiring a step limit.
    fn count_repair_steps(self) -> bool { self.step_cap().is_some() }
}

impl NrpaBound for Instant {
    fn expired(self, _: &SearchStats) -> bool { Instant::now() >= self }
    fn share(self, _: &SearchStats, n: u32) -> Self {
        let now = Instant::now();
        self.min(now + self.saturating_duration_since(now) / n)
    }
    fn remaining(self, _: &SearchStats) -> u64 {
        self.saturating_duration_since(Instant::now()).as_nanos().min(u128::from(u64::MAX)) as u64
    }
}

#[derive(Clone, Copy)]
struct StepCap(u64);

impl NrpaBound for StepCap {
    fn expired(self, stats: &SearchStats) -> bool { stats.steps >= self.0 }
    fn remaining(self, stats: &SearchStats) -> u64 { self.0.saturating_sub(stats.steps) }
    fn share(self, stats: &SearchStats, n: u32) -> Self { Self(self.remaining(stats) / u64::from(n)) }
    fn step_cap(self) -> Option<u64> { Some(self.0) }
}

fn nrpa_alpha<const PHASE: bool>(
    level: u8, policy: &PolicyMap, root: &Engine, prng: &mut u32, deadline: Instant,
    n_iter: usize, alpha: f32, root_filter: Option<&[i32]>, stats: &mut SearchStats,
) -> BestLine {
    nrpa_batches::<PHASE, 1>(level, policy, root, prng, deadline, n_iter, alpha, root_filter, stats, &mut DirectPath)
}

fn nrpa_batches<const PHASE: bool, const BATCH: usize>(
    level: u8,
    policy: &PolicyMap,
    root: &Engine,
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
fn move_context_mode<const CTX: u8>(e: &Engine) -> u64 {
    match CTX {
        0 => {
            // Exact fine: (turn, stance8, play_count, has_encore, fpp>=7)
            ((e.turn.clamp(0, 63) as u64) << 57)
                | (stance_code(e) << 54)
                | ((e.play_count.clamp(0, 7) as u64) << 51)
                | ((e.has("effectPlayCountBuff") as u64) << 50)
                | (((e.full_power_point >= 7) as u64) << 49)
        }
        1 => {
            // Exact turn-generalized: (turn, stance8, remaining_plays.min(2), has_encore, fpp>=7)
            ((e.turn.clamp(0, 63) as u64) << 57)
                | (stance_code(e) << 54)
                | ((e.remaining_plays().clamp(0, 2) as u64) << 51)
                | ((e.has("effectPlayCountBuff") as u64) << 50)
                | (((e.full_power_point >= 7) as u64) << 49)
        }
        2 => {
            // Exact turn + stance8 only (fast intra-turn generalization)
            ((e.turn.clamp(0, 63) as u64) << 57)
                | (stance_code(e) << 54)
        }
        _ => move_context::<true>(e),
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

#[allow(clippy::too_many_arguments)]
fn playout_portfolio<const CTX: u8>(
    root: &Engine,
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
                        let code = move_key(&b, a, mctx);
                        let w = policy.get(&code).copied().unwrap_or(0.0);
                        if w > max_w { max_w = w; }
                        seq.options.push((code, 0.0));
                        weights.push(w);
                    }
                } else {
                    let rem = b.limit_turn - b.turn;
                    let d_bias = if drink_hold_bias != 0.0 {
                        if rem > 4 { drink_hold_bias } else if rem <= 2 { 0.8 } else { 0.0 }
                    } else { 0.0 };
                    for &a in &actions {
                        let code = move_key(&b, a, mctx);
                        let mut bias = if bias_scale != 0.0 {
                            move_bias(&b, a, has_card) * bias_scale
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
    if !b.is_finished() || b.unsupported.len() != root.unsupported.len() {
        return BestLine::empty(-1);
    }
    BestLine {
        rank: LineRank::of(&b),
        first_action,
        commands,
        seq: LIVE_SELECT.with_borrow_mut(|s| s.as_mut().unwrap().seq.take().unwrap()),
    }
}

#[allow(clippy::too_many_arguments)]
fn nrpa_portfolio_rec<const CTX: u8>(
    level: u8,
    policy: &PolicyMap,
    root: &Engine,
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
) -> BestLine {
    if level == 0 {
        let mut best = BestLine::empty(-1);
        let s = stab.max(1);
        for k in 0..s {
            if k > 0 && Instant::now() >= deadline {
                break;
            }
            let line = playout_portfolio::<CTX>(root, policy, prng, root_filter, bias_scale, drink_hold_bias, stats);
            if line.rank > best.rank {
                if line.rank.score > global_best_score.load(std::sync::atomic::Ordering::Relaxed) {
                    on_best(&line);
                }
                best = line;
            }
        }
        return best;
    }
    let mut local_policy = policy.clone();
    let mut best = BestLine::empty(-1);
    let iters = n_iter.max(1);
    for i in 0..iters {
        if i > 0 && Instant::now() >= deadline {
            break;
        }
        let cand = nrpa_portfolio_rec::<CTX>(
            level - 1,
            &local_policy,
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
        );
        if cand.rank > best.rank {
            best = cand;
        }
        if i + 1 < iters && !best.seq.is_empty() && Instant::now() < deadline {
            adapt(&mut local_policy, &best.seq, alpha);
        }
    }
    best
}

fn search_nrpa_portfolio_lane(
    root: &Engine,
    legal: &[i32],
    deadline: Instant,
    prng_seed: u32,
    cfg: NrpaLaneCfg,
    warm_policy: Option<&PolicyMap>,
    global_best_score: &std::sync::atomic::AtomicI32,
    mut on_best: impl FnMut(&BestLine),
) -> (BestLine, SearchStats) {
    let mut prng = if prng_seed == 0 { 0x6d2b_79f5 } else { prng_seed };
    let mut stats = SearchStats { rollouts: 0, steps: 0 };
    let mut policy: PolicyMap = warm_policy
        .cloned()
        .unwrap_or_else(|| HashMap::with_hasher(BuildHasherDefault::default()));
    let mut global_best = BestLine::empty(legal.first().copied().unwrap_or(-1));
    let mut round = 0usize;
    while Instant::now() < deadline || round == 0 {
        let cand = match cfg.ctx_mode {
            0 => nrpa_portfolio_rec::<0>(
                cfg.level, &policy, root, &mut prng, deadline, cfg.n_iter, cfg.stab,
                cfg.alpha, cfg.bias_scale, cfg.drink_hold_bias, Some(legal), &mut stats, global_best_score, &mut on_best,
            ),
            1 => nrpa_portfolio_rec::<1>(
                cfg.level, &policy, root, &mut prng, deadline, cfg.n_iter, cfg.stab,
                cfg.alpha, cfg.bias_scale, cfg.drink_hold_bias, Some(legal), &mut stats, global_best_score, &mut on_best,
            ),
            _ => nrpa_portfolio_rec::<2>(
                cfg.level, &policy, root, &mut prng, deadline, cfg.n_iter, cfg.stab,
                cfg.alpha, cfg.bias_scale, cfg.drink_hold_bias, Some(legal), &mut stats, global_best_score, &mut on_best,
            ),
        };
        if cand.rank > global_best.rank {
            global_best = cand;
        }
        round += 1;
        if round >= 128 || Instant::now() >= deadline {
            break;
        }
        // Alternate fresh cold restarts and soft-warmed restarts from this lane's best
        policy.clear();
        if round % 2 == 1 && !global_best.seq.is_empty() {
            adapt(&mut policy, &global_best.seq, cfg.alpha * 0.6);
        }
    }
    (global_best, stats)
}

fn search_world_gnrpa_cfg<const PHASE: bool>(
    world: &Engine,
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
    world: &Engine,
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

fn fixed_fine(root: &Engine, legal: &[i32], limit: u64, tape: u32, prior: Option<&PolicyMap>) -> (BestLine, SearchStats) {
    fixed_fine_path(root, legal, limit, tape, prior, &mut DirectPath)
}

fn fixed_fine_path(root: &Engine, legal: &[i32], limit: u64, tape: u32, prior: Option<&PolicyMap>, path: &mut impl RolloutPath) -> (BestLine, SearchStats) {
    search_world_path::<false, 1>(root, tape, StepCap(limit), 2, 20, 0.8, Some(legal), prior, path)
}

fn fixed_gnrpa(root: &Engine, legal: &[i32], limit: u64, tape: u32, stabilized: bool) -> (BestLine, SearchStats) {
    // Match route discovery with its normal level=2, inner=20 and cold worker 0.
    if root.is_finished() {
        return (BestLine { rank: LineRank::of(root), ..BestLine::empty(-1) }, SearchStats { rollouts: 0, steps: 0 });
    }
    if legal.is_empty() || limit == 0 {
        return (BestLine::empty(-1), SearchStats { rollouts: 0, steps: 0 });
    }
    if stabilized {
        search_world_bounded::<true, 3>(root, tape, StepCap(limit), 3, 6, 0.8, Some(legal), None)
    } else {
        fixed_fine(root, legal, limit, tape, None)
    }
}

fn search_world_bounded<const PHASE: bool, const BATCH: usize>(
    world: &Engine, prng_seed: u32, bound: impl NrpaBound, level: u8, inner_iter: usize,
    alpha: f32, root_filter: Option<&[i32]>, warm_policy: Option<&PolicyMap>,
) -> (BestLine, SearchStats) {
    search_world_path::<PHASE, BATCH>(world, prng_seed, bound, level, inner_iter, alpha, root_filter, warm_policy, &mut DirectPath)
}

fn search_world_path<const PHASE: bool, const BATCH: usize>(
    world: &Engine, prng_seed: u32, bound: impl NrpaBound, level: u8, inner_iter: usize,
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
    let mut cards = [plain; 66];
    cards[65] = target;
    let effect = data!({"effectType":"ExamCardMove"});
    let tag = select_effect_tag(&effect);
    let target_key = select_candidate_code(&b, tag, target);
    let stop_key = select_stop_code(&b, tag, 1);
    let mut policy = PolicyMap::default();
    policy.insert(target_key, 100.0);
    policy.insert(stop_key, 100.0);
    LIVE_SELECT.with_borrow_mut(|s| *s = Some(LiveSelectCtx::new(&policy, 17, Some(Default::default()))));
    let _guard = LiveSelectGuard;
    assert_eq!(sample_select_live(&b, &cards, 1, 2, &effect), [65]);
    assert!(sample_select_live(&b, &cards, 0, 0, &effect).is_empty());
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
fn fixed_work_only_returns_terminal_witnesses_on_a_repeatable_tape() {
    let root = score_drink_test_root();
    let policy = PolicyMap::default();
    let force = |action, cap| {
        let mut stats = SearchStats { rollouts: 0, steps: 7 };
        let line = playout_credits::<false>(&root, &policy, &mut 17, Some(&[action]), 1.0, &mut stats, cap);
        (line, stats)
    };
    let (none, stats) = force(-2, 7);
    assert_eq!((none.rank, stats.rollouts, stats.steps), (LineRank::MIN, 0, 7));
    let (unfinished, stats) = force(-2, 8); // drink scored, turn did not finish
    assert_eq!((unfinished.rank, unfinished.first_action, stats.steps), (LineRank::MIN, -1, 8));
    assert!(unfinished.commands.is_empty() && unfinished.seq.is_empty());
    let (terminal, stats) = force(-2, 9);
    assert_eq!((terminal.rank.score, terminal.commands.len(), stats.steps), (75, 2, 9));
    let (invalid, stats) = force(-3, 9); // absent drink slot still costs a command
    assert_eq!((invalid.rank, stats.steps), (LineRank::MIN, 8));

    for stabilized in [false, true] {
        for cap in [1, 2, 3, 23, 81] {
            let run = || fixed_gnrpa(&root, &[-1, -2], cap, 0x1234_5678, stabilized);
            let (line, stats) = run();
            let (again, repeated) = run();
            assert_eq!((stats.steps, repeated.steps), (cap, cap));
            assert_eq!((line.rank, stats.rollouts), (again.rank, repeated.rollouts));
            assert_eq!(line.commands.len(), again.commands.len());
            assert!(line.commands.iter().zip(&again.commands).all(|(a, b)| a.action == b.action && a.selects == b.selects));
            let mut replay = root.clone();
            for c in line.commands { replay.step_with_selects(c.action, c.selects).unwrap(); }
            assert!(replay.is_finished());
            assert_eq!(line.rank, LineRank::of(&replay));
            if stabilized && cap == 2 { assert_eq!(line.rank.score, 0); }
            if stabilized && cap == 3 { assert_eq!(line.rank.score, 75); }
        }
        let (failed, stats) = fixed_gnrpa(&root, &[-3], 7, 1, stabilized);
        assert_eq!(failed.rank, LineRank::MIN);
        assert!(failed.commands.is_empty());
        assert_eq!(stats.steps, if stabilized { 3 } else { 7 });
        let (empty, stats) = fixed_gnrpa(&root, &[], 7, 1, stabilized);
        assert_eq!((empty.rank, stats.steps, stats.rollouts), (LineRank::MIN, 0, 0));
    }
}

#[cfg(test)]
#[test]
fn stabilized_leaf_uses_one_fixed_policy_tape_and_never_prices_a_cutoff() {
    let mut root = score_drink_test_root();

    let batch = |b: &Engine, allowed: &[i32]| {
        let mut stats = SearchStats { rollouts: 0, steps: 0 };
        let mut tape = 0x1234_5678;
        let line = nrpa_batches::<true, 3>(0, &PolicyMap::default(), b, &mut tape,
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
    world: &Engine,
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
    world: &Engine,
    prng_seed: u32,
    deadline: Instant,
    level: u8,
    inner_iter: usize,
    root_filter: Option<&[i32]>,
) -> (BestLine, SearchStats) {
    search_world_gnrpa_warm(world, prng_seed, deadline, level, inner_iter, root_filter, None)
}

fn sample_world(base: &Engine, world_seed: u32) -> Engine {
    let mut w = base.clone();
    let mut rng_state = if world_seed == 0 { 1 } else { world_seed };
    let n = w.pools.deck.len();
    if n > 1 {
        for i in (1..n).rev() {
            let j = next_rand(&mut rng_state, (i + 1) as u32) as usize;
            w.pools.deck.swap(i, j);
        }
    }
    let next_r = next_rand(&mut rng_state, u32::MAX);
    w.rng = if next_r == 0 { 1 } else { next_r };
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
    if want_playable_total > 0 {
        let base_cap = e.playable_this_turn();
        if want_playable_total > base_cap {
            e.statuses.push(Status::new(
                "playableValueAdd",
                "playableValueAdd",
                want_playable_total - base_cap,
                1,
                Some(e.turn as i64),
            ));
        }
    }

    // Register EVERY active enchant instance from `obs.ench` without deduplicating by ID
    // (players frequently stack multiple copies of the same item/card enchant).
    // Temporarily set `in_turn_start = true` so `effectTurn = rem_turns` produces exact
    // `expires_turn = cur_turn + rem_turns - 1` (matching `rem_turns = exp - cur_turn + 1`).
    let turn = e.turn;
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
    let run = |lane: usize, chunk: &mut [i32]| {
        let mut rollouts = 0;
        let mut steps = 0;
        let n = chunk.len();
        for (k, slot) in chunk.iter_mut().enumerate() {
            let j = lane * chunk_size + k;
            let (wi, ci) = (j / n_c, j % n_c);
            let candidate = &candidates[ci];
            if candidate.is_finished() {
                *slot = candidate.score_of();
                continue;
            }
            let now = Instant::now();
            if now >= overall_deadline { break; }
            let remaining = overall_deadline.saturating_duration_since(now);
            let slice = (remaining / (n - k) as u32).max(Duration::from_millis(5)).min(remaining);
            let world = sample_world(candidate, seeds[wi]);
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
    let run = |lane: usize| {
        let _adh = AutoDeckHoldGuard::set(online_auto_deck_hold);
        let mut cells = Vec::with_capacity(jobs.div_ceil(workers));
        let (mut rollouts, mut steps) = (0, 0);
        for j in (lane..jobs).step_by(workers) {
            let now = Instant::now();
            if now >= deadline { break; }
            let (wi, ai) = (j / actions.len(), j % actions.len());
            let forced = [actions[ai]];
            let world = &worlds[wi];
            let mut seed = world_seeds[wi].wrapping_mul(2654435761);
            if !belief { seed ^= (ai as u32 + 1).wrapping_mul(0x9e37_79b9); }
            let cell_deadline = (now + slice).min(deadline);
            if belief {
                if let Some((sc, r, s)) = route::eval_action_fast(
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
            let mut child = world.clone();
            let applies = child.step_with_selects(forced[0], Vec::new()).is_ok();
            // A skipped root rule must not become the suffix search's baseline.
            if applies && child.unsupported.len() != world.unsupported.len() {
                steps += 1;
                continue;
            }
            if applies && child.is_finished() {
                cells.push((j, child.score_of()));
                steps += 1;
                continue;
            }
            let (line, st) = search_world_gnrpa(
                if applies { &child } else { world }, seed, cell_deadline,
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

pub fn pimc_search(master: Arc<Master>, mut req: Cell) -> R<Cell> {
    let t0 = Instant::now();
    let board_spec = take_field(&mut req, "board");
    let base = hydrate_obs_engine(master, board_spec)?;

    let legal_actions: Vec<i32> = arr(&req["legalActions"]).iter().map(n).collect();
    if legal_actions.is_empty() {
        return Err("pimc_search requires at least one legal action".into());
    }
    let world_seeds: Vec<u32> = arr(&req["worldSeeds"]).iter().map(|v| n(v) as u32).collect();
    let budget_ms = n(&req["budgetMs"]).max(20) as u64;
    let threads = n(&req["threads"]).clamp(1, 32) as usize;
    let mode = s(&req["mode"]);
    let mode = if mode.is_empty() { "hybrid" } else { mode };
    let level = n(&req["level"]).clamp(1, 2) as u8;
    let inner_iter = n(&req["innerIter"]).clamp(4, 64) as usize;
    pimc_search_on_board(
        &base,
        &legal_actions,
        &world_seeds,
        budget_ms,
        threads,
        mode,
        level,
        inner_iter,
        t0,
    )
}

pub fn pimc_search_board(
    base: &Engine,
    legal_actions: &[i32],
    world_seeds: &[u32],
    budget_ms: u64,
    threads: usize,
    mode: &str,
    level: u8,
    inner_iter: usize,
) -> i32 {
    pimc_search_on_board(
        base,
        legal_actions,
        world_seeds,
        budget_ms,
        threads,
        mode,
        level,
        inner_iter,
        Instant::now(),
    )
    .map(|c| n(&c["action"]))
    .unwrap_or_else(|_| legal_actions.first().copied().unwrap_or(-1))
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
    for &wsd in world_seeds {
        let world = sample_world(base, wsd);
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

/// Optional `GKNet` Policy + Advantage + Value guidance for `nn`, `nn-1step`, and `nn-hybrid` modes.
pub struct NnGuidance<'a> {
    pub net: &'a crate::nn::GkNet,
    pub vocab: &'a crate::nn::NnVocab,
    pub val_weight: f32,
    pub pol_weight: f32,
    /// Optional action-consequence residual. Only the observation-only planner applies it.
    pub advisor: Option<&'a crate::nn::ActionAdvisor>,
    /// An independently qualified public policy (episode-local or globally fitted), never a route.
    pub priority: Option<&'a public_tree::branch_policy::Program>,
    /// Empirical root-margin calibration bound to this exact checkpoint and blend.
    pub prior: Option<crate::nn::ReturnPrior>,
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
                "ExamReview" | "ExamLessonBuff" | "ExamFullPowerPoint" if val > 0 => {}
                "ExamStatusEnchant" if turns < 0 => {}
                "ExamLessonValueMultiple"
                | "ExamParameterBuff"
                | "ExamParameterBuffMultiplePerTurn"
                | "ExamLessonAddMultipleParameterBuff"
                | "ExamCardSearchEffectPlayCountBuff"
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
        let st = g.vocab.extract_state(&mut worlds[0].clone(), Some(actions));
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

/// Evaluate 1-step post-action expected value `E_w[V_nn(s_after_a)]` across up to `n_worlds` worlds.
fn nn_eval_post_actions(
    worlds: &[Engine],
    actions: &[i32],
    nn: &NnGuidance<'_>,
    n_worlds: usize,
) -> Vec<f32> {
    let nw = n_worlds.clamp(1, worlds.len());
    let mut out = Vec::with_capacity(actions.len());
    for &act in actions {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for w in worlds.iter().take(nw) {
            let mut trial = w.clone();
            if trial.step(act).is_ok() && trial.unsupported.len() == w.unsupported.len() {
                let v = if trial.is_finished() {
                    (trial.score_of().max(1) as f32).ln()
                } else {
                    let st = nn.vocab.extract_state(&mut trial, None);
                    nn.net.forward(&st).1
                };
                sum += v;
                cnt += 1;
            }
        }
        out.push(if cnt > 0 { sum / cnt as f32 } else { 0.0 });
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn pimc_search_on_board(
    base: &Engine,
    legal_actions: &[i32],
    world_seeds: &[u32],
    budget_ms: u64,
    threads: usize,
    mode: &str,
    level: u8,
    inner_iter: usize,
    t0: Instant,
) -> R<Cell> {
    pimc_search_on_board_nn(
        base,
        legal_actions,
        world_seeds,
        budget_ms,
        threads,
        mode,
        level,
        inner_iter,
        t0,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn pimc_search_on_board_nn(
    base: &Engine,
    legal_actions: &[i32],
    world_seeds: &[u32],
    budget_ms: u64,
    threads: usize,
    mode: &str,
    level: u8,
    inner_iter: usize,
    t0: Instant,
    nn: Option<&NnGuidance<'_>>,
) -> R<Cell> {
    if legal_actions.is_empty() {
        return Err("pimc_search requires at least one legal action".into());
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

    let world_seeds = if world_seeds.is_empty() { &[0x574f_524c] } else { world_seeds };
    let budget_ms = budget_ms.max(20);
    let threads = threads.clamp(1, 32);
    let mode = if mode.is_empty() { "hybrid" } else { mode };
    let level = level.clamp(1, 2);
    let inner_iter = inner_iter.clamp(4, 64);

    // Pure GKNet policy / advantage mode (`< 0.1ms/step`, zero rollouts)
    if mode == "nn" {
        let g = nn.ok_or("mode `nn` requires --nn-model")?;
        let mut root_clone = base.clone();
        if g.net.has_actor_switch() {
            let mut work = crate::nn::PolicyWorkspace::default();
            g.net.action_scores(g.vocab, &mut root_clone, legal_actions, g.val_weight, g.pol_weight, &mut work);
            if let Some(code) = work.switch_choice() {
                return Ok(data!({"action":code,"mode":"nn-switch","switchConflict":work.switch_conflict(),
                    "switchUsed":work.switch_used(),"worlds":0,"rollouts":0,"steps":0,"earlyStop":true,
                    "elapsedMs":t0.elapsed().as_secs_f64()*1000.0}));
            }
            root_clone.rng = base.rng;
        }
        if g.net.has_cascade() {
            let mut work = crate::nn::PolicyWorkspace::default();
            let scores = g.net.action_scores(g.vocab,&mut root_clone,legal_actions,g.val_weight,g.pol_weight,&mut work);
            let mut best = 0;
            for i in 1..scores.len() { if scores[i] > scores[best] { best = i; } }
            // A direct screen-policy trial must actually use the gate, not the
            // full-teacher root prior used by public-tree's outer race.
            return Ok(data!({"action":legal_actions[best],"mode":"nn-cascade","teacherUsed":work.used_teacher(),
                "earlyStop":true,"worlds":0,"rollouts":0,"steps":0,"elapsedMs":t0.elapsed().as_secs_f64()*1000.0}));
        }
        let st = g.vocab.extract_state(&mut root_clone, Some(legal_actions));
        let (mut logits, advs, root_v) = g.net.forward_v2(&st);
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
            if g.priority.is_some() { logits[i] = sc; }
        }
        if let Some(p) = g.priority {
            // Same raw bids, tie order and value head as the direct policy above.
            // The teacher comparison is on this actual screen, before the change.
            let eligible = p.adjust_window(base, legal_actions, &mut logits);
            let mut adjusted = 0;
            for i in 1..logits.len() { if logits[i] > logits[adjusted] { adjusted = i; } }
            return Ok(data!({"action":legal_actions[adjusted],"mode":"nn-card-window",
                "cardWindowRootArms":eligible,"cardWindowChanged":adjusted != best_i,
                "earlyStop":true,"worlds":0,"rollouts":0,"steps":0,"rootVal":root_v as f64,
                "elapsedMs":t0.elapsed().as_secs_f64()*1000.0}));
        }
        return Ok(data!({
            "action": legal_actions[best_i],
            "mode": if g.net.has_adv_head && g.val_weight.abs() > 1e-6 { "nn-adv" } else { "nn" },
            "earlyStop": true,
            "worlds": 0,
            "rollouts": 0,
            "steps": 0,
            "rootVal": root_v as f64,
            "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0
        }));
    }

    // UIHorizon-style 1-step exact lookahead (`~2-4ms/step`, zero rollouts)
    if mode == "nn-1step" {
        let g = nn.ok_or("mode `nn-1step` requires --nn-model")?;
        let mut root_clone = base.clone();
        let st = g.vocab.extract_state(&mut root_clone, Some(legal_actions));
        let (logits, root_v) = g.net.forward(&st);
        let log_probs = crate::nn::GkNet::log_softmax(&logits);
        let n_w = world_seeds.len().min(8);
        let worlds: Vec<Engine> = world_seeds[..n_w]
            .iter()
            .map(|&sd| sample_world(base, sd))
            .collect();
        let v_after = nn_eval_post_actions(&worlds, legal_actions, g, n_w);
        let mut best_i = 0usize;
        let mut best_sc = f32::NEG_INFINITY;
        for i in 0..legal_actions.len() {
            let sc = g.val_weight * v_after[i] + g.pol_weight * log_probs[i];
            if sc > best_sc {
                best_sc = sc;
                best_i = i;
            }
        }
        return Ok(data!({
            "action": legal_actions[best_i],
            "mode": "nn-1step",
            "earlyStop": true,
            "worlds": n_w as i32,
            "rollouts": 0,
            "steps": 0,
            "rootVal": root_v as f64,
            "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0
        }));
    }

    // Precompute root GKNet log-probabilities & counterfactual advantages for `nn-hybrid` / `locked-deck-nn` (~0.06ms)
    let paired = matches!(mode, "paired" | "paired-deck");
    let use_nn_hybrid = matches!(mode, "nn-hybrid" | "locked-deck-nn") && nn.is_some();
    let (nn_root_logp, nn_root_adv, nn_top_actions): (HashMap<i32, f32>, HashMap<i32, f32>, Vec<i32>) =
        if use_nn_hybrid {
            let g = nn.unwrap();
            let mut root_clone = base.clone();
            let st = g.vocab.extract_state(&mut root_clone, Some(legal_actions));
            let (logits, advs, _) = g.net.forward_v2(&st);
            let logp = crate::nn::GkNet::log_softmax(&logits);
            let logp_map: HashMap<i32, f32> = legal_actions
                .iter()
                .copied()
                .zip(logp.iter().copied())
                .collect();
            let adv_map: HashMap<i32, f32> = legal_actions
                .iter()
                .copied()
                .zip(advs.iter().copied())
                .collect();
            let mut ranked_nn: Vec<(i32, f32)> = legal_actions
                .iter()
                .enumerate()
                .map(|(i, &a)| {
                    let s = if g.net.has_adv_head {
                        advs[i] + 0.08 * logp[i]
                    } else {
                        logp[i]
                    };
                    (a, s)
                })
                .collect();
            ranked_nn.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let tops = ranked_nn.into_iter().map(|(a, _)| a).collect();
            (logp_map, adv_map, tops)
        } else {
            (HashMap::new(), HashMap::new(), Vec::new())
        };

    let preserve_deck = matches!(mode, "locked-deck" | "locked-deck-nn" | "paired-deck");
    let make_world = |sd| {
        if preserve_deck {
            let mut w = base.clone();
            w.rng = if sd == 0 { 1 } else { sd };
            w
        } else {
            sample_world(base, sd)
        }
    };
    let worlds: Vec<Engine> = world_seeds.iter().copied().map(make_world).collect();
    let mut total_rollouts = 0u64;
    let mut total_steps = 0u64;

    // Deterministic endgame (`worlds.len() == 1`, e.g. deck <= 1 and grave == 0):
    // parallelize ALL threads on that single deterministic world with independent seeds & restarts!
    if worlds.len() == 1 {
        let deadline = t0 + Duration::from_millis(budget_ms);
        let t_count = threads.clamp(1, 32);
        let world_ref = &worlds[0];
        let base_seed = world_seeds[0];
        let results: Vec<(BestLine, SearchStats)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(t_count);
            for ti in 0..t_count {
                let filter = legal_actions;
                let s = base_seed.wrapping_add((ti as u32 + 1).wrapping_mul(0x9e37_79b9));
                handles.push(scope.spawn(move || {
                    search_world_gnrpa(world_ref, s, deadline, level, inner_iter, Some(filter))
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut best = BestLine::empty(legal_actions[0]);
        for (line, st) in results {
            total_rollouts += st.rollouts;
            total_steps += st.steps;
            if line.rank > best.rank && legal_actions.contains(&line.first_action) {
                best = line;
            }
        }
        return Ok(data!({
            "action": best.first_action,
            "mode": "deterministic",
            "earlyStop": true,
            "worlds": 1,
            "rollouts": total_rollouts as i64,
            "steps": total_steps as i64,
            "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0
        }));
    }

    if mode == "is" {
        return pimc_is_search_on_board(
            base,
            &worlds,
            &world_seeds,
            legal_actions,
            budget_ms,
            threads,
            level,
            inner_iter,
            t0,
        );
    }

    if mode == "eval" || paired {
        return choose_on_world_bank(&worlds, world_seeds, legal_actions, budget_ms, threads,
            level, inner_iter, nn.filter(|_| paired), mode);
    }

    let vote_budget_ms = if mode == "vote" || legal_actions.len() <= 2 {
        if (mode == "hybrid" || mode == "nn-hybrid" || mode == "locked-deck" || mode == "locked-deck-nn")
            && legal_actions.len() <= 2
        {
            0
        } else {
            budget_ms
        }
    } else {
        (budget_ms * 32 / 100).max(40)
    };

    let mut vote_counts: HashMap<i32, (usize, f64)> = HashMap::new();
    if vote_budget_ms > 0 {
        let t_count = threads.max(1).min(worlds.len());
        let chunk_size = worlds.len().div_ceil(t_count);
        let vote_deadline = Instant::now() + Duration::from_millis(vote_budget_ms);
        let indices: Vec<usize> = (0..worlds.len()).collect();
        let worlds_ref: &[Engine] = &worlds;
        let seeds_ref: &[u32] = &world_seeds;
        let vote_results: Vec<(Vec<(i32, i32)>, u64, u64)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(t_count);
            for chunk in indices.chunks(chunk_size) {
                let filter = legal_actions;
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    let mut r = 0u64;
                    let mut s = 0u64;
                    let n_chunk = chunk.len() as u64;
                    for (ci, &wi) in chunk.iter().enumerate() {
                        let now = Instant::now();
                        if now >= vote_deadline {
                            break;
                        }
                        let rem = vote_deadline.saturating_duration_since(now).as_millis() as u64;
                        let left = (n_chunk - ci as u64).max(1);
                        let slice_ms = (rem / left).max(10);
                        let wd = (now + Duration::from_millis(slice_ms)).min(vote_deadline);
                        let (best, st) = search_world_gnrpa(
                            &worlds_ref[wi],
                            seeds_ref[wi] ^ 0x1357_9bdf,
                            wd,
                            level,
                            inner_iter,
                            Some(filter),
                        );
                        r += st.rollouts;
                        s += st.steps;
                        if best.rank.score > i32::MIN && filter.contains(&best.first_action) {
                            out.push((best.first_action, best.rank.score));
                        }
                    }
                    (out, r, s)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_default())
                .collect()
        });

        for (triples, r, s) in vote_results {
            total_rollouts += r;
            total_steps += s;
            for (act, sc) in triples {
                let entry = vote_counts.entry(act).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += sc as f64;
            }
        }
    }

    let mut ranked: Vec<(i32, usize, f64)> = vote_counts
        .iter()
        .map(|(&act, &(cnt, sum))| (act, cnt, if cnt > 0 { sum / cnt as f64 } else { 0.0 }))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
    });

    let total_votes: usize = ranked.iter().map(|x| x.1).sum();
    let nn_agrees_top1 = !use_nn_hybrid
        || nn_top_actions.first().copied() == ranked.first().map(|x| x.0);
    let unanimous_early = (mode == "hybrid" || mode == "nn-hybrid" || mode == "locked-deck" || mode == "locked-deck-nn")
        && nn_agrees_top1
        && !ranked.is_empty()
        && total_votes >= 8
        && ranked[0].1 * 100 >= total_votes * 90;

    if mode == "vote"
        || unanimous_early
        || (!use_nn_hybrid && vote_budget_ms > 0 && ranked.len() <= 1)
    {
        let best_action = ranked.first().map(|x| x.0).unwrap_or(legal_actions[0]);
        let votes_json: Vec<Cell> = ranked
            .iter()
            .map(|&(a, c, m)| data!({"action": a, "votes": c as i32, "mean": m.round() as i64}))
            .collect();
        return Ok(data!({
            "action": best_action,
            "mode": if mode == "vote" { "vote" } else if use_nn_hybrid { "nn-hybrid-early" } else { "hybrid-early" },
            "earlyStop": unanimous_early,
            "worlds": worlds.len() as i32,
            "rollouts": total_rollouts as i64,
            "steps": total_steps as i64,
            "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0,
            "votes": Cell::array(votes_json)
        }));
    }

    let max_fin = if budget_ms >= 600 { 4 } else { 3 };
    let mut finalists: Vec<i32> = if ranked.is_empty() {
        legal_actions.iter().copied().take(max_fin).collect()
    } else {
        ranked.iter().take(max_fin).map(|x| x.0).collect()
    };
    // In `nn-hybrid`, guarantee NN's top-1 action (and top-2 if slot allows) is evaluated in Phase 2
    // so non-clairvoyant plays missed by clairvoyant Phase-1 voting still enter Paired-CRN evaluation!
    if use_nn_hybrid {
        let inject_k = if budget_ms >= 300 { 2 } else { 1 };
        for &na in nn_top_actions.iter().take(inject_k) {
            if !finalists.contains(&na) {
                if finalists.len() < (max_fin + 1).min(4) {
                    finalists.push(na);
                } else if let Some(last) = finalists.last_mut() {
                    *last = na;
                }
            }
        }
    }
    // Sample FRESH disjoint worlds for Phase 2 so selection from Phase 1 has zero bias!
    let eval_seeds: Vec<u32> = world_seeds
        .iter()
        .enumerate()
        .map(|(i, &sd)| {
            let s = sd.wrapping_mul(2246822519) ^ ((i as u32 + 1).wrapping_mul(0x85eb_ca6b));
            if s == 0 { 1 } else { s }
        })
        .collect();
    let eval_worlds: Vec<Engine> = eval_seeds.iter().copied().map(make_world).collect();
    let spent_ms = t0.elapsed().as_millis() as u64;
    let rem_ms = budget_ms.saturating_sub(spent_ms).max(30);
    // Keep Phase 2 unbiased (warm_policy = None) with strict world-major Paired CRN
    // so Phase 1's top action does not bias continuation exploration of competing finalists.
    let (scores, r, s) = eval_actions_across_worlds(
        &eval_worlds,
        &eval_seeds,
        &finalists,
        rem_ms,
        threads,
        level,
        inner_iter,
        false,
        None,
        None,
    );
    total_rollouts += r;
    total_steps += s;

    // For GKNN0002, use zero-cost calibrated counterfactual Advantage `A_nn(s, a)` directly!
    // For legacy GKNN0001, fall back to 1-step post-action `V_nn(s')`.
    let nn_v_after: Vec<f32> = if use_nn_hybrid {
        let g = nn.unwrap();
        if g.net.has_adv_head {
            finalists
                .iter()
                .map(|a| nn_root_adv.get(a).copied().unwrap_or(-0.5))
                .collect()
        } else if g.val_weight.abs() > 1e-6 {
            nn_eval_post_actions(&eval_worlds, &finalists, g, 8)
        } else {
            vec![0.0; finalists.len()]
        }
    } else {
        Vec::new()
    };

    let mut best_action = finalists[0];
    let mut best_metric = f64::NEG_INFINITY;
    let mut expected = Vec::with_capacity(finalists.len());
    for (i, &act) in finalists.iter().enumerate() {
        let scs = &scores[i];
        let (ln_geo, geo) = if scs.is_empty() {
            (0.0, 0.0)
        } else {
            let mean_ln = scs.iter().map(|&x| (x.max(1) as f64).ln()).sum::<f64>() / scs.len() as f64;
            (mean_ln, mean_ln.exp())
        };
        let metric = if use_nn_hybrid {
            let g = nn.unwrap();
            let v_term = (g.val_weight as f64) * (nn_v_after[i] as f64);
            let p_term = (g.pol_weight as f64)
                * (nn_root_logp.get(&act).copied().unwrap_or(-5.0) as f64);
            ln_geo + v_term + p_term
        } else {
            ln_geo
        };
        if metric > best_metric {
            best_metric = metric;
            best_action = act;
        }
        if use_nn_hybrid {
            expected.push(data!({
                "action": act,
                "geo": geo.round() as i64,
                "n": scs.len() as i32,
                "nnV": nn_v_after[i] as f64,
                "nnLogP": nn_root_logp.get(&act).copied().unwrap_or(-5.0) as f64
            }));
        } else {
            expected.push(data!({"action": act, "geo": geo.round() as i64, "n": scs.len() as i32}));
        }
    }
    Ok(data!({
        "action": best_action,
        "mode": if use_nn_hybrid { "nn-hybrid-eval" } else { "hybrid-eval" },
        "earlyStop": false,
        "worlds": eval_worlds.len() as i32,
        "rollouts": total_rollouts as i64,
        "steps": total_steps as i64,
        "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0,
        "expected": Cell::array(expected)
    }))
}

/// Information-Set Shared-Policy GNRPA (`mode = "is"`):
///   Phase 1 (~28% budget): Multi-world screening + universal warm-start policy distillation.
///   Phase 2 (~57% budget): Train ONE shared non-clairvoyant policy `P_a` per finalist across
///                          a fresh bank of `W_eval` worlds using world-normalized advantage
///                          (eliminates single-world Strategy Fusion!).
///   Phase 3 (~15% budget): Paired Common-Random-Number low-temperature evaluation of all
///                          finalists under their frozen non-clairvoyant policies `P_a`.
#[allow(clippy::too_many_arguments)]
fn pimc_is_search_on_board(
    base: &Engine,
    screen_worlds: &[Engine],
    screen_seeds: &[u32],
    legal_actions: &[i32],
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
    t0: Instant,
) -> R<Cell> {
    let mut total_rollouts = 0u64;
    let mut total_steps = 0u64;
    let overall_deadline = t0 + Duration::from_millis(budget_ms);

    // Phase 1: Screening & Warm-Start Policy Distillation
    let screen_ms = if legal_actions.len() <= 2 {
        (budget_ms * 15 / 100).max(20)
    } else {
        (budget_ms * 28 / 100).max(35)
    };
    let screen_deadline = (t0 + Duration::from_millis(screen_ms)).min(overall_deadline);

    let t_count = threads.clamp(1, 32).min(screen_worlds.len());
    let chunk_size = screen_worlds.len().div_ceil(t_count);
    let indices: Vec<usize> = (0..screen_worlds.len()).collect();
    let screen_iter = inner_iter.min(16);
    let screen_results: Vec<(Vec<(i32, i32, PolicySequence)>, u64, u64)> =
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(t_count);
            for chunk in indices.chunks(chunk_size) {
                let filter = legal_actions;
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    let mut r = 0u64;
                    let mut s = 0u64;
                    let n_chunk = chunk.len() as u64;
                    for (ci, &wi) in chunk.iter().enumerate() {
                        let now = Instant::now();
                        if now >= screen_deadline {
                            break;
                        }
                        let rem = screen_deadline.saturating_duration_since(now).as_millis() as u64;
                        let left = (n_chunk - ci as u64).max(1);
                        let slice_ms = (rem / left).max(8);
                        let wd = (now + Duration::from_millis(slice_ms)).min(screen_deadline);
                        let (best, st) = search_world_gnrpa(
                            &screen_worlds[wi],
                            screen_seeds[wi] ^ 0x1357_9bdf,
                            wd,
                            level,
                            screen_iter,
                            Some(filter),
                        );
                        r += st.rollouts;
                        s += st.steps;
                        if best.rank.score > i32::MIN && filter.contains(&best.first_action) {
                            out.push((best.first_action, best.rank.score, best.seq));
                        }
                    }
                    (out, r, s)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_default())
                .collect()
        });

    let mut vote_counts: HashMap<i32, (usize, f64)> = HashMap::new();
    let mut distilled_seqs: Vec<PolicySequence> = Vec::new();
    for (triples, r, s) in screen_results {
        total_rollouts += r;
        total_steps += s;
        for (act, sc, seq) in triples {
            let entry = vote_counts.entry(act).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += (sc.max(1) as f64).ln();
            if !seq.is_empty() {
                distilled_seqs.push(seq);
            }
        }
    }

    let mut ranked: Vec<(i32, usize, f64)> = vote_counts
        .iter()
        .map(|(&act, &(cnt, sum_ln))| (act, cnt, if cnt > 0 { (sum_ln / cnt as f64).exp() } else { 0.0 }))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
    });

    let total_votes: usize = ranked.iter().map(|x| x.1).sum();
    if legal_actions.len() > 2 && total_votes >= 12 && !ranked.is_empty() && ranked[0].1 * 100 >= total_votes * 92 {
        let best_action = ranked[0].0;
        let votes_json: Vec<Cell> = ranked
            .iter()
            .map(|&(a, c, m)| data!({"action": a, "votes": c as i32, "geo": m.round() as i64}))
            .collect();
        return Ok(data!({
            "action": best_action,
            "mode": "is-early",
            "earlyStop": true,
            "worlds": screen_worlds.len() as i32,
            "rollouts": total_rollouts as i64,
            "steps": total_steps as i64,
            "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0,
            "votes": Cell::array(votes_json)
        }));
    }

    // Distill a non-clairvoyant warm-start policy P_warm from Phase 1 best lines across all worlds.
    let mut p_warm: PolicyMap = HashMap::with_hasher(BuildHasherDefault::default());
    if !distilled_seqs.is_empty() {
        let step_alpha = (0.35 / (distilled_seqs.len() as f32).sqrt()).clamp(0.05, 0.25);
        for seq in &distilled_seqs {
            adapt(&mut p_warm, seq, step_alpha);
        }
    }

    // Build finalists list (up to 4 at <=500ms, up to 5 at >500ms).
    let max_fin = if budget_ms >= 600 { 5 } else { 4 };
    let mut finalists: Vec<i32> = Vec::with_capacity(max_fin);
    if legal_actions.len() <= max_fin {
        finalists.extend_from_slice(legal_actions);
    } else {
        for &(act, _, _) in ranked.iter().take(max_fin) {
            finalists.push(act);
        }
        if finalists.len() < 2 {
            for &act in legal_actions {
                if !finalists.contains(&act) {
                    finalists.push(act);
                    if finalists.len() >= max_fin.min(3) {
                        break;
                    }
                }
            }
        }
    }
    if finalists.len() == 1 {
        return Ok(data!({
            "action": finalists[0],
            "mode": "is-single",
            "earlyStop": true,
            "worlds": screen_worlds.len() as i32,
            "rollouts": total_rollouts as i64,
            "steps": total_steps as i64,
            "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0
        }));
    }

    // Phase 2: Fresh disjoint bank of W_eval worlds for Information-Set Shared-Policy optimization.
    let w_eval = if budget_ms <= 250 {
        32
    } else if budget_ms <= 500 {
        48
    } else if budget_ms <= 1200 {
        80
    } else {
        112
    }
    .max(screen_worlds.len());

    let mut eval_seeds = Vec::with_capacity(w_eval);
    let mut s_gen = screen_seeds
        .first()
        .copied()
        .unwrap_or(0x574f_524c)
        .wrapping_mul(0x9e37_79b9)
        ^ 0x243f_6a88;
    for _ in 0..w_eval {
        let next = sample_u32(&mut s_gen);
        eval_seeds.push(if next == 0 { 1 } else { next });
    }
    let eval_worlds: Vec<Engine> = eval_seeds.iter().map(|&sd| sample_world(base, sd)).collect();

    let n_f = finalists.len();
    let mut policies: Vec<PolicyMap> = (0..n_f).map(|_| p_warm.clone()).collect();
    let mut world_baseline: Vec<f64> = vec![0.0; w_eval];
    let mut baseline_init = vec![false; w_eval];

    // Reserve ~16% of total budget (at least 18ms, capped at 260ms) for Phase 3 frozen paired evaluation.
    let eval_reserve_ms = (budget_ms * 16 / 100).clamp(18, 260);
    let opt_deadline = overall_deadline
        .checked_sub(Duration::from_millis(eval_reserve_ms))
        .unwrap_or(overall_deadline);

    let tasks: Vec<(usize, usize)> = (0..n_f)
        .flat_map(|fi| (0..w_eval).map(move |wi| (fi, wi)))
        .collect();
    let opt_threads = threads.clamp(1, 32).min(tasks.len());
    let opt_chunk = tasks.len().div_ceil(opt_threads);
    let mut round = 0u32;

    while Instant::now() < opt_deadline {
        let inv_temp = (0.95 + (round as f32) * 0.025).min(1.55);
        let pol_ref: &[PolicyMap] = &policies;
        let worlds_ref: &[Engine] = &eval_worlds;
        let fin_ref: &[i32] = &finalists;
        let seeds_ref: &[u32] = &eval_seeds;

        let batch: Vec<(Vec<(usize, usize, i32, PolicySequence)>, u64, u64)> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(opt_threads);
                for chunk in tasks.chunks(opt_chunk) {
                    handles.push(scope.spawn(move || {
                        let mut out = Vec::with_capacity(chunk.len());
                        let mut st = SearchStats { rollouts: 0, steps: 0 };
                        for &(fi, wi) in chunk {
                            if Instant::now() >= opt_deadline {
                                break;
                            }
                            let mut prng = seeds_ref[wi]
                                .wrapping_mul(2654435761)
                                ^ ((fi as u32 + 1).wrapping_mul(0x9e37_79b9))
                                ^ ((round + 1).wrapping_mul(0x85eb_ca6b));
                            if prng == 0 {
                                prng = 0x6d2b_79f5;
                            }
                            let forced = [fin_ref[fi]];
                            let line = playout_with_temp::<false>(
                                &worlds_ref[wi],
                                &pol_ref[fi],
                                &mut prng,
                                Some(&forced),
                                inv_temp,
                                &mut st,
                            );
                            if line.rank.score > i32::MIN {
                                out.push((fi, wi, line.rank.score, line.seq));
                            }
                        }
                        (out, st.rollouts, st.steps)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_default())
                    .collect()
            });

        let mut per_fin: Vec<Vec<(usize, f64, PolicySequence)>> =
            (0..n_f).map(|_| Vec::with_capacity(w_eval)).collect();
        let mut world_sum_ln = vec![0.0f64; w_eval];
        let mut world_cnt = vec![0usize; w_eval];

        for (items, r, s) in batch {
            total_rollouts += r;
            total_steps += s;
            for (fi, wi, sc, seq) in items {
                let ln_sc = (sc.max(1) as f64).ln();
                world_sum_ln[wi] += ln_sc;
                world_cnt[wi] += 1;
                per_fin[fi].push((wi, ln_sc, seq));
            }
        }

        // Update cross-action per-world baseline (difficulty normalizer).
        for wi in 0..w_eval {
            if world_cnt[wi] > 0 {
                let mean_ln = world_sum_ln[wi] / world_cnt[wi] as f64;
                if !baseline_init[wi] {
                    world_baseline[wi] = mean_ln;
                    baseline_init[wi] = true;
                } else {
                    world_baseline[wi] = 0.65 * world_baseline[wi] + 0.35 * mean_ln;
                }
            }
        }

        // Cross-world Information-Set Elite Adaptation per finalist!
        for fi in 0..n_f {
            let list = &mut per_fin[fi];
            if list.len() < 4 {
                continue;
            }
            // Gentle decay prevents any single world's trajectory from saturating the shared policy.
            for v in policies[fi].values_mut() {
                *v *= 0.985;
            }
            list.sort_by(|a, b| {
                let adv_a = a.1 - world_baseline[a.0];
                let adv_b = b.1 - world_baseline[b.0];
                adv_b.partial_cmp(&adv_a).unwrap_or(std::cmp::Ordering::Equal)
            });
            let n_elite = (list.len() / 5).clamp(3, 16);
            let alpha = (0.55 / (n_elite as f32).sqrt()).clamp(0.12, 0.35);
            for &(_, _, ref seq) in list.iter().take(n_elite) {
                adapt(&mut policies[fi], seq, alpha);
            }
        }
        round += 1;
        if round >= 160 {
            break;
        }
    }

    // Phase 3: Paired Common-Random-Number Final Evaluation under frozen non-clairvoyant P_a!
    let r_eval: u32 = if budget_ms <= 400 { 2 } else { 4 };
    let pol_ref: &[PolicyMap] = &policies;
    let worlds_ref: &[Engine] = &eval_worlds;
    let fin_ref: &[i32] = &finalists;
    let seeds_ref: &[u32] = &eval_seeds;

    let final_batch: Vec<(Vec<(usize, usize, f64)>, u64, u64)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(opt_threads);
        for chunk in tasks.chunks(opt_chunk) {
            handles.push(scope.spawn(move || {
                let mut out = Vec::with_capacity(chunk.len());
                let mut st = SearchStats { rollouts: 0, steps: 0 };
                for &(fi, wi) in chunk {
                    if Instant::now() >= overall_deadline {
                        break;
                    }
                    let mut sum_ln = 0.0f64;
                    let mut cnt = 0u32;
                    let forced = [fin_ref[fi]];
                    for rep in 0..r_eval {
                        let mut prng = seeds_ref[wi]
                            .wrapping_mul(2246822519)
                            ^ ((fi as u32 + 17).wrapping_mul(0x9e37_79b9))
                            ^ ((rep + 1).wrapping_mul(0x517c_c1b7));
                        if prng == 0 {
                            prng = 0x1357_9bdf;
                        }
                        let line = playout_with_temp::<false>(
                            &worlds_ref[wi],
                            &pol_ref[fi],
                            &mut prng,
                            Some(&forced),
                            2.4,
                            &mut st,
                        );
                        if line.rank.score > i32::MIN {
                            sum_ln += (line.rank.score.max(1) as f64).ln();
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        out.push((fi, wi, sum_ln / cnt as f64));
                    }
                }
                (out, st.rollouts, st.steps)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });

    let mut per_fin_lns: Vec<Vec<f64>> = (0..n_f).map(|_| Vec::with_capacity(w_eval)).collect();
    for (items, r, s) in final_batch {
        total_rollouts += r;
        total_steps += s;
        for (fi, _wi, avg_ln) in items {
            per_fin_lns[fi].push(avg_ln);
        }
    }

    let mut best_action = finalists[0];
    let mut best_geo = f64::NEG_INFINITY;
    let mut expected = Vec::with_capacity(n_f);
    for (fi, &act) in finalists.iter().enumerate() {
        let lns = &per_fin_lns[fi];
        let geo = if lns.is_empty() {
            0.0
        } else {
            (lns.iter().sum::<f64>() / lns.len() as f64).exp()
        };
        if geo > best_geo {
            best_geo = geo;
            best_action = act;
        }
        expected.push(data!({"action": act, "geo": geo.round() as i64, "n": lns.len() as i32}));
    }

    Ok(data!({
        "action": best_action,
        "mode": "is-eval",
        "earlyStop": false,
        "worlds": w_eval as i32,
        "isRounds": round as i32,
        "rollouts": total_rollouts as i64,
        "steps": total_steps as i64,
        "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0,
        "expected": Cell::array(expected)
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
    let t0 = Instant::now();
    let deadline = t0 + Duration::from_millis(budget_ms.max(10));
    let t_count = threads.clamp(1, 32);
    let initial_drinks: i32 = base.drinks.iter().map(|d| d.uses.max(0)).sum();
    let rem_turns = base.limit_turn - base.turn;
    let rf_opt = root_filter.filter(|rf| !rf.is_empty());

    let mut total_rollouts = 0u64;
    let mut total_steps = 0u64;
    let mut best = BestLine::empty(-1);
    let mut proven_optimal = false;

    // Last <=2 turns: try exhaustive DFS; the deadline and truncated Selects preclude a proof.
    // If proved globally optimal within budget, return immediately (0ms on remaining steps!).
    if rem_turns <= 1 {
        let tail_ms = if rem_turns <= 0 {
            (budget_ms * 75 / 100).min(1500).max(20)
        } else {
            (budget_ms * 45 / 100).min(1000).max(20)
        };
        let (tail_line, tail_nodes, proven) = endgame::solve(base, deadline.min(t0 + Duration::from_millis(tail_ms)), rf_opt, t_count);
        total_steps += tail_nodes;
        if tail_line.rank > best.rank && !tail_line.commands.is_empty() {
            best = tail_line;
        }
        if proven {
            proven_optimal = true;
        }
    }

    if !proven_optimal && Instant::now() < deadline {
        // Diversify worker threads across `(alpha, inner_iter, level)` for deeper combo discovery!
        let alphas = [1.0f32, 0.70, 1.30, 0.85];
        let results: Vec<(BestLine, SearchStats)> = if t_count == 1 {
            vec![search_world_gnrpa_cfg::<false>(base, seed, deadline, level, inner_iter, 1.0, rf_opt, None)]
        } else {
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(t_count);
                for ti in 0..t_count {
                    let s = seed.wrapping_add((ti as u32 + 1).wrapping_mul(0x9e37_79b9));
                    let alpha = alphas[ti % alphas.len()];
                    // On high-budget early/mid-game (>=1200ms, >=3 turns left), assign 4 of 16 threads
                    // to level-3 nested NRPA (inner=10) to uncover deeper multi-turn Logic/Anomaly combos!
                    let (t_lvl, t_iter) = if budget_ms >= 1200 && rem_turns >= 3 && t_count >= 8 && ti % 4 == 3 {
                        (3u8, 10usize)
                    } else {
                        let it = match ti % 3 {
                            0 => inner_iter,
                            1 => (inner_iter * 3 / 2).min(36),
                            _ => (inner_iter * 4 / 5).max(12),
                        };
                        (level, it)
                    };
                    handles.push(scope.spawn(move || {
                        search_world_gnrpa_cfg::<false>(base, s, deadline, t_lvl, t_iter, alpha, rf_opt, None)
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
    let drinks_used = (initial_drinks - best.rank.drinks_remaining).max(0);
    let capped = base.limit_border > 0 && best.rank.score >= base.limit_border;
    data!({
        "score": best.rank.score,
        "provenOptimal": proven_optimal,
        "drinksUsed": drinks_used,
        "drinksRemaining": best.rank.drinks_remaining,
        "stamina": best.rank.stamina,
        "turn": -best.rank.neg_turn,
        "capped": capped,
        "actions": Cell::array(actions),
        "selects": Cell::array(selects),
        "rollouts": total_rollouts as i64,
        "steps": total_steps as i64,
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

        // Initial cards only: picks loadout index 0 (`135+1`) regardless of shuffled pool position.
        assert_eq!(pick_online_auto_deck_hold(&b, &[c3, c2, c1, c0], 1, 1, init_len), vec![3]);
        // Without index 0, `max=2` skips unupgraded `c2` and trouble `c_trb`, picks `c1` and `c3`.
        assert_eq!(pick_online_auto_deck_hold(&b, &[c_trb, c5, c4, c2, c3, c1], 0, 2, init_len), vec![4, 5]);
        // Dynamically created upgraded card `c_gen` beats initial deck cards; second pick is `c3`.
        assert_eq!(pick_online_auto_deck_hold(&b, &[c2, c5, c_gen, c3], 0, 2, init_len), vec![2, 3]);
    }
}
