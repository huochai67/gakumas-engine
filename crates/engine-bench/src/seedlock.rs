//! Public seed hypotheses and open-information route cache. The opening kernel
//! scans the schedule interval in resumable chunks. `seedlock-fast` and expanded
//! openings certify a singleton only after full-bank public action replay;
//! material contradictions retire the model. Legacy ordinary openings retain
//! their draw-stream/re-anchor path for approximate hosted simulations.
use crate::problem::{build_loadout_template_engine, BenchMasterIndex};
use engine_core::search::RecordedCommand;
use engine_core::{arr, n, Engine};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const STEP_SCAN_CAP_MS: u64 = 2200;
const LARGE_REPLAY_BANK: usize = 2048;
// One strict replay or retrospective Select audit, never a search slice.
const CACHE_REPLAY_SLICE: Duration = Duration::from_millis(6);
// A forced three-Initial hand can leave >65k valid one-ticket votes. Keep
// the complete opening bank (~2 MiB of keys), or abstain on overflow.
const MAX_EXPANDED: u64 = 262_144;

fn opening_trace() -> bool {
    static TRACE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("GKBENCH_OPENING_TRACE").is_some());
    *TRACE
}

// Index in the actual price sampler's circular grid, not a candidate key.
#[inline]
pub(crate) fn price_grid_slot(n: usize, offset: u32, attempts: usize, ordinal: usize) -> usize {
    (offset as usize % n + ordinal * n / attempts) % n
}

mod deal_index;
mod opening;

#[inline(always)]
fn advance(state: &mut u32) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
}

#[inline(always)]
fn next_rand(state: &mut u32, bound: u32) -> u32 {
    let r = ((*state as u64 * bound as u64) >> 32) as u32;
    advance(state);
    r
}

fn bucket_seed_range(slots: u32, b_lo: u32, b_hi: u32) -> (u32, u32) {
    let s = slots as u64;
    let lo = if b_lo == 0 {
        1u64
    } else {
        (((b_lo as u64) << 32) + s - 1) / s
    };
    let hi = if b_hi >= slots {
        u32::MAX as u64
    } else {
        ((((b_hi as u64) << 32) + s - 1) / s).saturating_sub(1)
    };
    (lo.max(1) as u32, hi.min(u32::MAX as u64) as u32)
}

#[cfg(test)]
#[inline(always)]
fn check_schedule_from_step1(
    mut s: u32,
    slots: usize,
    init_counts: [u8; 3],
    targets: &[u8],
) -> bool {
    let mut c = init_counts;
    advance(&mut s);
    let mut rem = (slots - 1) as u32;
    let mut idx = 1usize;
    while rem >= 1 {
        let pick = ((s as u64 * rem as u64) >> 32) as u8;
        let bucket = if pick < c[0] {
            0
        } else if pick < c[0] + c[1] {
            1
        } else {
            2
        };
        if bucket != targets[idx] {
            return false;
        }
        c[bucket as usize] -= 1;
        advance(&mut s);
        rem -= 1;
        idx += 1;
    }
    true
}

#[cfg(test)]
#[inline(always)]
fn match_t1_hand_fast(
    seed: u32,
    burn: u8,
    deck_len: usize,
    deck_id_idx: &[u16],
    deck_up: &[i8],
    is_initial: &[u8],
    has_any_init: bool,
    obs_id_idx: &[u16],
    obs_up: &[i8],
    draw_count: usize,
) -> bool {
    let mut rng = seed;
    for _ in 0..burn {
        advance(&mut rng);
    }

    let mut order = [0u8; 64];
    for i in 0..deck_len {
        order[i] = i as u8;
    }
    for i in (1..deck_len).rev() {
        let j = next_rand(&mut rng, (i + 1) as u32) as usize;
        order.swap(i, j);
    }

    let check_slot = |card_idx: usize, k: usize| -> bool {
        deck_id_idx[card_idx] == obs_id_idx[k] && obs_up[k] >= deck_up[card_idx]
    };

    if !has_any_init {
        for k in 0..draw_count {
            if !check_slot(order[k] as usize, k) {
                return false;
            }
        }
        return true;
    }

    let mut init_buf = [0u8; 16];
    let mut init_n = 0usize;
    let mut rest_buf = [0u8; 8];
    let mut rest_n = 0usize;
    for k in 0..deck_len {
        let idx = order[k] as usize;
        if is_initial[idx] != 0 {
            if init_n < 16 {
                init_buf[init_n] = idx as u8;
                init_n += 1;
            }
        } else if rest_n < draw_count {
            rest_buf[rest_n] = idx as u8;
            rest_n += 1;
        }
    }
    let take_init = init_n.min(draw_count);
    for k in 0..take_init {
        let idx = init_buf[init_n - 1 - k] as usize;
        if !check_slot(idx, k) {
            return false;
        }
    }
    for k in take_init..draw_count {
        let idx = rest_buf[k - take_init] as usize;
        if !check_slot(idx, k) {
            return false;
        }
    }
    true
}

/// Compute the exact post-Turn-1 deck queue (top-to-bottom, encoded as `deck_id_idx` codes)
/// and post-shuffle `Xorshift32` state for `(seed, burn)`. Zero allocations, ~120ns.
#[inline(always)]
fn build_post_t1_queue(
    seed: u32,
    burn: u8,
    deck_len: usize,
    deck_id_idx: &[u16],
    is_initial: &[u8],
    has_any_init: bool,
    draw_count: usize,
) -> ([u16; 64], usize, u32) {
    let mut rng = if seed == 0 { 1 } else { seed };
    for _ in 0..burn {
        advance(&mut rng);
    }
    queue_after_burn(rng, deck_len, deck_id_idx, is_initial, has_any_init, draw_count)
}

#[inline]
fn queue_after_burn(mut rng: u32, deck_len: usize, deck_id_idx: &[u16], is_initial: &[u8],
                    has_any_init: bool, draw_count: usize) -> ([u16; 64], usize, u32) {
    let mut order = [0u8; 64];
    for i in 0..deck_len {
        order[i] = i as u8;
    }
    for i in (1..deck_len).rev() {
        let j = next_rand(&mut rng, (i + 1) as u32) as usize;
        order.swap(i, j);
    }
    let mut q = [0u16; 64];
    let mut q_len = 0usize;
    if !has_any_init {
        for k in draw_count..deck_len {
            q[q_len] = deck_id_idx[order[k] as usize];
            q_len += 1;
        }
    } else {
        let mut init_buf = [0u8; 16];
        let mut init_n = 0usize;
        let mut rest_buf = [0u8; 64];
        let mut rest_n = 0usize;
        for k in 0..deck_len {
            let idx = order[k] as usize;
            if is_initial[idx] != 0 && init_n < 16 {
                init_buf[init_n] = idx as u8;
                init_n += 1;
            } else {
                rest_buf[rest_n] = idx as u8;
                rest_n += 1;
            }
        }
        let take_init = init_n.min(draw_count);
        let fill = (draw_count - take_init).min(rest_n);
        for k in take_init..init_n {
            q[q_len] = deck_id_idx[init_buf[init_n - 1 - k] as usize];
            q_len += 1;
        }
        for k in fill..rest_n {
            q[q_len] = deck_id_idx[rest_buf[k] as usize];
            q_len += 1;
        }
    }
    (q, q_len, rng)
}

/// Simulator-agnostic Draw-Stream & Remaining-Deck filter across all candidates (runs in <1ms!).
///
/// Works BEFORE the first deck reshuffle (`obs.deck.len() < initial_q_len`) with ZERO dependency on
/// `engine-core` card/item/enchant play-effect fidelity:
///   - `strict = true`: requires `obs.deck` (known cards) to match the EXACT suffix of `Q` AND, at turn
///     start (`plays == 0`), requires `obs.hand` (known cards) to match the exact contiguous slice just
///     popped from `Q` in exact order.
///   - `strict = false` (fallback when a Turn-1 card searched mid-deck, returned a held card, or added a
///     card to deck): matches `obs.deck` back-to-front on `Q` (allowing up to 2 generated duplicates) and
///     requires `obs.hand` known cards (that were not present in the previous turn's hand/hold) to appear
///     in exact relative order inside the popped cards of `Q`.
fn filter_candidates_draw_stream(
    deck_len: usize,
    deck_id_idx: &[u16],
    is_init: &[u8],
    has_any_init: bool,
    draw_cnt: usize,
    id_map: &HashMap<String, u16>,
    cands: &[(u32, u8)],
    obs: &Value,
    prev_known_in_deck: usize,
    strict: bool,
) -> Vec<(u32, u8)> {
    let max_code = id_map.len() + 1;
    if deck_len == 0 || deck_len > 64 || max_code > 64 || cands.is_empty() {
        return cands.to_vec();
    }
    let Some(obs_deck) = obs.get("deck").and_then(Value::as_array) else {
        return cands.to_vec();
    };
    let mut deck_cnt = [0u8; 64];
    let mut known_in_deck = 0usize;
    for c in obs_deck {
        if let Some(oid) = c.get("id").and_then(Value::as_str) {
            if let Some(&code) = id_map.get(oid) {
                if (code as usize) < 64 {
                    deck_cnt[code as usize] += 1;
                    known_in_deck += 1;
                }
            }
        }
    }
    let init_q_len = deck_len.saturating_sub(draw_cnt);
    if known_in_deck >= init_q_len {
        return cands.to_vec();
    }
    let plays = obs.pointer("/num/plays").and_then(Value::as_i64).unwrap_or(0);
    let obs_turn = obs.pointer("/exam/turn").and_then(Value::as_i64).unwrap_or(1);
    let mut hand_codes = [0u16; 16];
    let mut hand_n = 0usize;
    if let Some(obs_hand) = obs.get("hand").and_then(Value::as_array) {
        for c in obs_hand {
            if let Some(oid) = c.get("id").and_then(Value::as_str) {
                if let Some(&code) = id_map.get(oid) {
                    if hand_n < 16 {
                        hand_codes[hand_n] = code;
                        hand_n += 1;
                    }
                }
            }
        }
    }
    // Exact number of newly drawn cards on this turn transition (handles held/retained cards at front of hand!)
    let just_drawn = if prev_known_in_deck > known_in_deck {
        (prev_known_in_deck - known_in_deck).min(hand_n).min(draw_cnt)
    } else {
        hand_n.min(draw_cnt)
    };
    let check_turn_start_hand = plays == 0 && obs_turn >= 2 && just_drawn > 0;
    let hand_tail_start = hand_n.saturating_sub(just_drawn);
    let threads = 24usize.min(cands.len()).max(1);
    let chunk_sz = cands.len().div_ceil(threads);

    let per_t: Vec<Vec<(u32, u8)>> = std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(threads);
        for chunk in cands.chunks(chunk_sz) {
            handles.push(sc.spawn(move || {
                let mut out = Vec::new();
                for &(sd, burn) in chunk {
                    let (q, q_len, _) = build_post_t1_queue(
                        sd,
                        burn,
                        deck_len,
                        deck_id_idx,
                        is_init,
                        has_any_init,
                        draw_cnt,
                    );
                    if known_in_deck > q_len {
                        continue;
                    }
                    let popped_len = q_len - known_in_deck;
                    if strict {
                        // 1. Exact suffix multiset check on Q[popped_len .. q_len]
                        let mut rem = deck_cnt;
                        let mut ok = true;
                        for i in popped_len..q_len {
                            let c = q[i] as usize;
                            if rem[c] == 0 {
                                ok = false;
                                break;
                            }
                            rem[c] -= 1;
                        }
                        if !ok {
                            continue;
                        }
                        // 2. At fresh turn start (plays == 0), the last `just_drawn` popped cards
                        //    equal the tail `hand_codes[hand_tail_start..hand_n]` in exact order!
                        if check_turn_start_hand && just_drawn <= popped_len {
                            let start = popped_len - just_drawn;
                            for k in 0..just_drawn {
                                if q[start + k] != hand_codes[hand_tail_start + k] {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                continue;
                            }
                        }
                        out.push((sd, burn));
                    } else {
                        // Relaxed mode: match `obs.deck` back-to-front against `Q` (handles mid-deck searches & generated cards)
                        let mut rem = deck_cnt;
                        let mut popped = [0u16; 64];
                        let mut pop_n = 0usize;
                        let mut in_deck_mask = [false; 64];
                        for i in (0..q_len).rev() {
                            let c = q[i] as usize;
                            if rem[c] > 0 {
                                rem[c] -= 1;
                                in_deck_mask[i] = true;
                            }
                        }
                        let mut unmatched_deck = 0usize;
                        for c in 1..max_code {
                            unmatched_deck += rem[c] as usize;
                        }
                        if unmatched_deck > 2 {
                            continue;
                        }
                        for i in 0..q_len {
                            if !in_deck_mask[i] {
                                popped[pop_n] = q[i];
                                pop_n += 1;
                            }
                        }
                        if check_turn_start_hand && pop_n >= just_drawn {
                            // Check that the tail `just_drawn` cards match near the end of `popped`!
                            let tail_win_start = pop_n.saturating_sub(just_drawn + 2);
                            let mut hi = hand_tail_start;
                            let mut pi = tail_win_start;
                            while hi < hand_n && pi < pop_n {
                                if popped[pi] == hand_codes[hi] {
                                    hi += 1;
                                }
                                pi += 1;
                            }
                            if hi < hand_n {
                                continue;
                            }
                        }
                        out.push((sd, burn));
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
    });
    let mut res = Vec::new();
    for v in per_t {
        res.extend(v);
    }
    res
}

/// Instantiate an exact `Engine` for `(seed, burn)` from the pre-built unshuffled template in ~15 us.
fn instantiate_seed_engine(template: &Engine, seed: u32, burn: u8) -> Option<Engine> {
    let mut eng = template.clone();
    let mut rng = if seed == 0 { 1 } else { seed };
    for _ in 0..burn {
        advance(&mut rng);
    }
    let n = eng.pools.deck.len();
    for i in (1..n).rev() {
        let j = next_rand(&mut rng, (i + 1) as u32) as usize;
        eng.pools.deck.swap(i, j);
    }
    eng.rng = rng;
    eng.fire_opening_audition_entry().ok()?;
    Some(eng)
}

/// Verify whether `eng`'s public piles match `obs` (`allow_hand_reorder`: when true, allows identical
/// hand multiset in different slot order — handled via in-place hand reorder without destroying `eng`!).
fn engine_matches_obs_inner(eng: &Engine, obs: &Value, allow_hand_reorder: bool) -> bool {
    let obs_turn = obs.pointer("/exam/turn").and_then(Value::as_i64).unwrap_or(-1) as i32;
    if eng.turn != obs_turn {
        return false;
    }
    let Some(obs_hand) = obs.get("hand").and_then(Value::as_array) else {
        return false;
    };
    if eng.pools.hand.len() != obs_hand.len() {
        return false;
    }
    if allow_hand_reorder {
        let eh: Vec<String> = eng.pools.hand.iter().map(|&c| eng.card(c).id().to_owned()).collect();
        let oh: Vec<String> = obs_hand
            .iter()
            .map(|v| v.get("id").and_then(Value::as_str).unwrap_or("").to_owned())
            .collect();
        if !same_multiset(&eh, &oh) {
            return false;
        }
    } else {
        for (k, &c) in eng.pools.hand.iter().enumerate() {
            let card = eng.card(c);
            let oid = obs_hand[k].get("id").and_then(Value::as_str).unwrap_or("");
            if card.id() != oid {
                return false;
            }
        }
    }
    let check_len = |key: &str, actual: usize| -> bool {
        obs.get(key).and_then(Value::as_array).map_or(0, Vec::len) == actual
    };
    if !check_len("deck", eng.pools.deck.len())
        || !check_len("grave", eng.pools.grave.len())
        || !check_len("hold", eng.pools.hold.len())
        || !check_len("lost", eng.pools.lost.len())
    {
        return false;
    }
    if !eng.pools.deck.is_empty() {
        let eng_deck_ids: Vec<String> = eng
            .pools
            .deck
            .iter()
            .map(|&ch| eng.card(ch).id().to_owned())
            .collect();
        let obs_deck_ids = extract_pool_ids(obs, "deck");
        if !same_multiset(&eng_deck_ids, &obs_deck_ids) {
            return false;
        }
    }
    true
}

fn engine_matches_obs(eng: &Engine, obs: &Value) -> bool {
    engine_matches_obs_inner(eng, obs, false)
}

fn hand_upgrades_match_obs(eng: &Engine, obs: &Value) -> bool {
    let Some(obs_hand) = obs.get("hand").and_then(Value::as_array) else {
        return false;
    };
    if eng.pools.hand.len() != obs_hand.len() {
        return false;
    }
    for (k, &c) in eng.pools.hand.iter().enumerate() {
        let card = eng.card(c);
        let ou = obs_hand[k].get("u").and_then(Value::as_i64).unwrap_or(0) as i32;
        if card.upgrade_count() != ou {
            return false;
        }
    }
    true
}

/// Reorder `eng.pools.hand` in-place to match `obs_hand_ids` slot-for-slot (returns true if order changed).
fn align_hand_order_inplace(eng: &mut Engine, obs_hand_ids: &[String]) -> bool {
    let cur: Vec<&str> = eng.pools.hand.iter().map(|&c| eng.card(c).id()).collect();
    if cur.len() == obs_hand_ids.len()
        && cur.iter().zip(obs_hand_ids.iter()).all(|(a, b)| *a == b.as_str())
    {
        return false;
    }
    let orig = std::mem::take(&mut eng.pools.hand);
    let mut used = vec![false; orig.len()];
    let mut ordered = Vec::with_capacity(orig.len());
    for want in obs_hand_ids {
        if let Some(pos) = orig
            .iter()
            .enumerate()
            .position(|(i, &ch)| !used[i] && eng.card(ch).id() == want.as_str())
        {
            used[pos] = true;
            ordered.push(orig[pos]);
        }
    }
    for (i, &ch) in orig.iter().enumerate() {
        if !used[i] {
            ordered.push(ch);
        }
    }
    eng.pools.hand = ordered;
    true
}

/// Surgically patch minor numeric stat diffs (`score`/`stamina`/`block`) in-place on `eng`
/// without destroying `eng.rng`, `eng.pools.deck`, `eng.pools.grave`, `eng.items`, or `eng.support_cards`!
/// Returns `true` if stamina or block changed (so `CachedPlan` legality should be refreshed).
fn patch_minor_stats_inplace(eng: &mut Engine, obs: &Value) -> bool {
    let obs_score = obs.pointer("/num/score").and_then(Value::as_i64).map(|x| x as i32);
    let obs_stam = obs.pointer("/num/stamina").and_then(Value::as_i64).map(|x| x as i32);
    let obs_block = obs.pointer("/num/block").and_then(Value::as_i64).map(|x| x as i32);
    let mut resource_changed = false;
    if let Some(st) = obs_stam {
        if eng.stamina != st {
            eng.stamina = st;
            resource_changed = true;
        }
    }
    if let Some(bl) = obs_block {
        if eng.block != bl {
            eng.block = bl;
            resource_changed = true;
        }
    }
    if let Some(sc) = obs_score {
        if eng.score_of() != sc {
            eng.judge_parameter = sc;
            eng.turn_score = sc;
        }
    }
    resource_changed
}

/// Correct the gauges whose totals are public. Never rebuild the locked board from an
/// unordered handout: card identities, RNG, grant provenance and item counters carry history.
pub(crate) fn correct_public_gauges(locked: &mut Engine, public: &Engine, hosted_clock: bool) -> bool {
    let mut changed = locked.full_power_point != public.full_power_point;
    if changed {
        locked.full_power_point = public.full_power_point;
        locked.full_power_point_sum = locked.full_power_point_sum.max(public.full_power_point);
    }
    let stock = public.debuff_blocks();
    if locked.debuff_blocks() != stock {
        changed = true;
        let shield = |s: &engine_core::Status| s.is_kind("antiDebuff");
        if locked.count_statuses("antiDebuff") == 1 && public.count_statuses("antiDebuff") == 1 {
            locked.statuses.iter_mut().find(|s| shield(s)).unwrap().set_uses(stock);
        } else {
            // The screen gives inventory, not which of several grants changed.
            locked.statuses.retain(|s| !shield(s));
            locked.statuses.extend(public.statuses.iter().filter(|s| shield(s)).cloned());
        }
    }
    for (kind, timed) in [
        ("concentration", false), ("review", false), ("enthusiastic", false),
        ("parameterBuff", true), ("parameterBuffPerTurn", true),
    ] {
        let total = |e: &Engine| if timed { crate::policy::scalar_clock::turns(e, kind, hosted_clock) } else { e.status_value(kind) };
        let (forecast, observed) = (total(locked), total(public));
        if forecast == observed { continue; }
        changed = true;
        if locked.count_statuses(kind) == 1 && public.count_statuses(kind) == 1 {
            // Preserve when/how the status was granted; only its quantity was contradicted.
            if timed {
                // The native grant may skip its first tick. Only the difference
                // in displayed boundaries is an error, not that implicit tick.
                let native = observed - (forecast - locked.status_turns(kind));
                if native > 0 { locked.set_status_turns(kind, native); continue; }
            } else if let Some(row) = locked.statuses.iter_mut().find(|s| s.is_kind(kind)) {
                row.set_value(observed);
                continue;
            }
        }
        // Changed stack shape, or a one-boundary observation that the old grant
        // clock cannot represent. Install only the public rows for this kind.
        locked.statuses.retain(|s| !s.is_kind(kind));
        locked.statuses.extend(public.statuses.iter().filter(|s| s.is_kind(kind)).cloned());
    }
    // Anomaly zeal (`熱意`) splits across turn-local `gimmick_zeal` and multi-turn `zeal`
    // statuses; compare the combined active total so turn-local zeal is never double-counted
    // or turned into a permanent status.
    let locked_zeal = locked.status_value("zeal") + locked.gimmick_zeal;
    let public_zeal = public.status_value("zeal") + public.gimmick_zeal;
    if locked_zeal != public_zeal {
        changed = true;
        locked.gimmick_zeal = public.gimmick_zeal;
        locked.statuses.retain(|s| !s.is_kind("zeal"));
        locked.statuses.extend(public.statuses.iter().filter(|s| s.is_kind("zeal")).cloned());
        locked.gimmick_enthusiastic = locked.gimmick_zeal + locked.status_value("zeal");
    }
    changed
}

/// Strict match including core numeric stats so we know when `locked_engine` can keep `CachedPlan`
/// untouched vs when we should self-heal re-anchor it to `hydrated_base`.
fn engine_matches_obs_strict(eng: &Engine, obs: &Value) -> bool {
    if !engine_matches_obs(eng, obs) {
        return false;
    }
    let obs_score = obs.pointer("/num/score").and_then(Value::as_i64).unwrap_or(-1) as i32;
    let obs_stam = obs.pointer("/num/stamina").and_then(Value::as_i64).unwrap_or(-1) as i32;
    let obs_block = obs.pointer("/num/block").and_then(Value::as_i64).unwrap_or(-1) as i32;
    let obs_plays = obs.pointer("/num/plays").and_then(Value::as_i64).unwrap_or(-1) as i32;
    eng.score_of() == obs_score
        && eng.stamina == obs_stam
        && eng.block == obs_block
        && eng.play_count == obs_plays
}

/// Reconcile `known_deck_order` (top-to-bottom remaining card IDs) against `obs.deck` multiset
/// using back-to-front matching so cards drawn from the top are popped from the front.
/// Returns `(new_order, popped_from_front, unmatched_obs_cards)`.
fn reconcile_deck_order(known: &[String], obs_deck_ids: &[String]) -> (Vec<String>, Vec<String>, usize) {
    let mut rem_counts: HashMap<&str, usize> = HashMap::new();
    for id in obs_deck_ids {
        *rem_counts.entry(id.as_str()).or_insert(0) += 1;
    }
    let mut keep = vec![false; known.len()];
    for i in (0..known.len()).rev() {
        if let Some(cnt) = rem_counts.get_mut(known[i].as_str()) {
            if *cnt > 0 {
                *cnt -= 1;
                keep[i] = true;
            }
        }
    }
    let unmatched: usize = rem_counts.values().sum();
    let mut new_order = Vec::with_capacity(obs_deck_ids.len());
    let mut popped = Vec::new();
    for (i, id) in known.iter().enumerate() {
        if keep[i] {
            new_order.push(id.clone());
        } else {
            popped.push(id.clone());
        }
    }
    (new_order, popped, unmatched)
}

/// Reorder `eng.pools.deck` so its cards match `known_order` from top to bottom.
/// Any extra (generated) cards in `eng.pools.deck` not present in `known_order` are appended at the end.
fn apply_deck_order(eng: &mut Engine, known_order: &[String]) {
    let orig = std::mem::take(&mut eng.pools.deck);
    let mut used = vec![false; orig.len()];
    let mut ordered = Vec::with_capacity(orig.len());
    for want_id in known_order {
        if let Some(pos) = orig
            .iter()
            .enumerate()
            .position(|(i, &ch)| !used[i] && eng.card(ch).id() == want_id.as_str())
        {
            used[pos] = true;
            ordered.push(orig[pos]);
        }
    }
    for (i, &ch) in orig.iter().enumerate() {
        if !used[i] {
            ordered.push(ch);
        }
    }
    eng.pools.deck = ordered;
}

/// Incrementally maintain `exact_grave_order` (insertion/discard order) against the latest sorted `obs.grave`
/// multiset, appending newly discarded cards in the exact left-to-right order they appeared in `prev_hand`.
fn update_exact_grave_order(
    grave_order: &mut Vec<String>,
    obs_grave_ids: &[String],
    prev_hand_ids: &[String],
) {
    let mut want: HashMap<&str, usize> = HashMap::new();
    for id in obs_grave_ids {
        *want.entry(id.as_str()).or_insert(0) += 1;
    }
    let mut kept = Vec::with_capacity(obs_grave_ids.len());
    for id in grave_order.iter() {
        if let Some(cnt) = want.get_mut(id.as_str()) {
            if *cnt > 0 {
                *cnt -= 1;
                kept.push(id.clone());
            }
        }
    }
    // Append newly arrived cards in `prev_hand_ids` left-to-right order first!
    for id in prev_hand_ids {
        if let Some(cnt) = want.get_mut(id.as_str()) {
            if *cnt > 0 {
                *cnt -= 1;
                kept.push(id.clone());
            }
        }
    }
    // Append any remaining newly arrived cards (e.g. milled from deck or generated directly to grave)
    for id in obs_grave_ids {
        if let Some(cnt) = want.get_mut(id.as_str()) {
            if *cnt > 0 {
                *cnt -= 1;
                kept.push(id.clone());
            }
        }
    }
    *grave_order = kept;
}

/// Scan `k = 0..=max_k` advances from `base_rng` to re-lock a `grave -> deck` Fisher-Yates reshuffle
/// in ~40 microseconds. Returns all `(remaining_deck_order, post_shuffle_rng, k)` matching
/// `drawn_new` in exact order AND `obs_deck_ids` as an exact multiset.
fn scan_reshuffle_k_offset(
    base_rng: u32,
    pre_grave: &[String],
    drawn_new: &[String],
    obs_deck_ids: &[String],
    max_k: usize,
) -> Vec<(Vec<String>, u32, usize)> {
    let g_len = pre_grave.len();
    let d_new = drawn_new.len();
    if g_len == 0 || d_new == 0 || g_len != d_new + obs_deck_ids.len() {
        return Vec::new();
    }
    let mut hits = Vec::new();
    let mut cur = if base_rng == 0 { 1 } else { base_rng };
    let mut idx_buf = vec![0usize; g_len];
    for k in 0..=max_k {
        let mut r = cur;
        for i in 0..g_len {
            idx_buf[i] = i;
        }
        for i in (1..g_len).rev() {
            let j = next_rand(&mut r, (i + 1) as u32) as usize;
            idx_buf.swap(i, j);
        }
        let mut ok = true;
        for t in 0..d_new {
            if pre_grave[idx_buf[t]] != drawn_new[t] {
                ok = false;
                break;
            }
        }
        if ok {
            let rem_deck: Vec<String> = (d_new..g_len).map(|t| pre_grave[idx_buf[t]].clone()).collect();
            if same_multiset(&rem_deck, obs_deck_ids) {
                hits.push((rem_deck, r, k));
            }
        }
        advance(&mut cur);
    }
    hits
}

/// Check whether two string slices have identical multisets.
fn same_multiset(a: &[String], b: &[String]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut cnt: HashMap<&str, isize> = HashMap::new();
    for x in a {
        *cnt.entry(x.as_str()).or_insert(0) += 1;
    }
    for x in b {
        *cnt.entry(x.as_str()).or_insert(0) -= 1;
    }
    cnt.values().all(|&v| v == 0)
}

#[derive(Clone, Default)]
struct CachedPlan {
    best_score: i32,
    proven_optimal: bool,
    expected_sig: Option<String>,
    searched_turn: Option<i32>,
    commands_at_search: usize,
    commands: VecDeque<RecordedCommand>,
    silent_suffix_prompts: usize,
    // Retained until the next public screen confirms the sent command and Selects.
    issued: Option<RecordedCommand>,
}

impl CachedPlan {
    fn issue(&mut self, root: &Engine, command: RecordedCommand) {
        let mut next = root.clone();
        self.expected_sig = next.step_with_selects(command.action, command.selects.clone())
            .ok().map(|()| engine_state_sig(&next));
        self.issued = Some(command);
    }

    fn invalidate_price(&mut self) {
        self.proven_optimal = false;
        self.searched_turn = None;
    }
}

pub(crate) struct LockedDecision {
    pub action: Value,
    pub rollouts: u64,
    pub score: i32,
    pub reused: bool,
    pub repriced: bool,
    silent_suffix_prompts: usize,
}

impl LockedDecision {
    pub(crate) fn note_silent_suffix(&self, meta: &mut Value) {
        if self.silent_suffix_prompts != 0 {
            meta["silentSuffixPrompts"] = self.silent_suffix_prompts.into();
            if meta.get("planScore").is_none() { meta["planScore"] = self.score.into(); }
        }
    }
}

fn engine_state_sig(eng: &Engine) -> String {
    let mut s = format!(
        "{}|{}|{}|{}|{}|{}|{}|{}|",
        eng.turn,
        eng.score_of(),
        eng.stamina,
        eng.block,
        eng.play_count,
        eng.stance.ty,
        eng.pools.deck.len(),
        eng.pools.grave.len(),
    );
    for &c in &eng.pools.hand {
        let card = eng.card(c);
        s.push_str(card.id());
        s.push(':');
        s.push_str(&card.upgrade_count().to_string());
        s.push(',');
    }
    s.push('|');
    for &c in &eng.pools.hold {
        let card = eng.card(c);
        s.push_str(card.id());
        s.push(':');
        s.push_str(&card.upgrade_count().to_string());
        s.push(',');
    }
    s.push('|');
    for d in &eng.drinks {
        s.push_str(&d.uses.to_string());
        s.push(',');
    }
    s
}

/// Map an `Engine` action code (using `eng.drinks` indices) back to a legal `UIObs` action value.
pub fn locked_code_to_obs_action(
    eng: &Engine,
    code: i32,
    obs: &Value,
    legal: &[Value],
) -> Option<Value> {
    let want = if code == -1 {
        serde_json::json!(["end"])
    } else if code >= 0 {
        serde_json::json!(["play", code])
    } else {
        let di = (-2_i64 - code as i64) as usize;
        let drink = eng.drinks.get(di).filter(|d| d.uses > 0)?;
        let occurrence: usize = eng.drinks[..di].iter().filter(|d| d.id() == drink.id())
            .map(|d| d.uses.max(0) as usize).sum();
        let slot = obs.get("drinks")?.as_array()?.iter().enumerate()
            .filter(|(_, v)| v.as_str() == Some(drink.id())).nth(occurrence)?.0;
        serde_json::json!(["drink", slot])
    };
    legal.iter().find(|a| **a == want).cloned()
}

/// The wire expands remaining uses into bottle slots; a replay command indexes
/// the engine's persistent inventory. Preserve the occurrence among identical IDs.
fn replay_drink_slot<'a>(visible: &[Value], slot: usize, stock: impl Iterator<Item = (&'a str, i32)>) -> Option<i32> {
    let id = visible.get(slot)?.as_str()?;
    let mut occurrence = visible[..slot].iter().filter(|v| v.as_str() == Some(id)).count();
    for (di, (name, uses)) in stock.enumerate() {
        if name != id { continue; }
        let n = uses.max(0) as usize;
        if occurrence < n { return Some(-2 - di as i32); }
        occurrence -= n;
    }
    None
}

/// Map a `UIObs` action value to the exact `Engine` action code using the fixed `ref_eng.drinks` layout.
pub(crate) fn obs_action_to_engine_code(ref_eng: &Engine, obs: &Value, action: &Value) -> Option<i32> {
    let op = action.get(0).and_then(Value::as_str)?;
    match op {
        "end" => Some(-1),
        "play" => action.get(1).and_then(Value::as_i64).map(|x| x as i32),
        "drink" => {
            let slot = action.get(1).and_then(Value::as_u64)? as usize;
            replay_drink_slot(obs.get("drinks")?.as_array()?, slot,
                ref_eng.drinks.iter().map(|d| (d.id(), d.uses)))
        }
        _ => None,
    }
}

pub(crate) fn public_root_codes(eng: &Engine, obs: &Value, legal: &[Value]) -> Vec<i32> {
    let mut codes = Vec::with_capacity(legal.len());
    for a in legal {
        if let Some(c) = obs_action_to_engine_code(eng, obs, a) {
            if !codes.contains(&c) { codes.push(c); }
        }
    }
    codes
}

#[derive(Clone)]
struct Turn1ScanState {
    next_seed: u64,
    end_seed: u64,
    kernel: Arc<opening::OpeningScan>,
}

#[derive(Clone)]
struct HistoryStep {
    action: i32,
    selects: Vec<Vec<usize>>,
    /// Cards newly observed in `obs.hold` immediately after an action that completed
    /// without emitting a `select` prompt (e.g. online auto-resolved Deck/DeckGrave holds).
    revealed_hold: Vec<(String, i32)>,
}

impl HistoryStep {
    // A reason to audit alternatives, never an answer. Another physical copy
    // or a later trigger could also explain the newly visible held face.
    fn possible_silent_hand_hold(&self, before: &ReplayScreen) -> bool {
        let [(id, up)] = self.revealed_hold.as_slice() else { return false };
        self.action >= 0 && self.selects.is_empty() && before.hand.iter().enumerate()
            .any(|(i, f)| i != self.action as usize && f.id.as_ref() == id && f.up == *up)
    }
}

fn extract_pool_faces(obs: &Value, key: &str) -> Vec<(String, i32)> {
    obs.get(key)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|c| {
                    let id = c.get("id").and_then(Value::as_str)?;
                    let up = c.get("u").and_then(Value::as_i64).unwrap_or(0) as i32;
                    Some((id.to_owned(), up))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Multiset difference `after - before`: cards newly added to a pool.
fn diff_added_faces(before: &[(String, i32)], after: &[(String, i32)]) -> Vec<(String, i32)> {
    if after.len() <= before.len() {
        return Vec::new();
    }
    let mut rem: HashMap<(&str, i32), usize> = HashMap::new();
    for (id, up) in before {
        *rem.entry((id.as_str(), *up)).or_insert(0) += 1;
    }
    let mut added = Vec::new();
    for (id, up) in after {
        if let Some(cnt) = rem.get_mut(&(id.as_str(), *up)) {
            if *cnt > 0 {
                *cnt -= 1;
                continue;
            }
        }
        added.push((id.clone(), *up));
    }
    added
}

/// Match `revealed` target `(id, up)` cards against a `SELECT_REQUIRED` prompt's `candidates`.
fn match_revealed_select_indices(prompt: &Value, revealed: &[(String, i32)]) -> Option<Vec<usize>> {
    let cands = prompt.get("candidates").and_then(Value::as_array)?;
    let min = prompt.get("min").and_then(Value::as_u64).unwrap_or(1) as usize;
    let max = prompt.get("max").and_then(Value::as_u64).unwrap_or(min as u64).max(min as u64) as usize;
    if revealed.is_empty() || max == 0 {
        return None;
    }
    let mut used = vec![false; cands.len()];
    let mut picks = Vec::new();
    for (want_id, want_up) in revealed {
        if picks.len() >= max {
            break;
        }
        // Prefer exact `(id, upgradeCount)` match; fallback to `id`-only match.
        let pos = cands
            .iter()
            .enumerate()
            .position(|(i, c)| {
                !used[i]
                    && c.get("id").and_then(Value::as_str) == Some(want_id.as_str())
                    && c.get("upgradeCount").and_then(Value::as_i64).unwrap_or(0) as i32 == *want_up
            })
            .or_else(|| {
                cands
                    .iter()
                    .enumerate()
                    .position(|(i, c)| !used[i] && c.get("id").and_then(Value::as_str) == Some(want_id.as_str()))
            });
        if let Some(idx) = pos {
            used[idx] = true;
            picks.push(idx);
        }
    }
    if picks.len() >= min && picks.len() <= max {
        Some(picks)
    } else {
        None
    }
}

/// A completed hosted command had either actual Select responses or none.
/// Without a response, accept only a forced ordered answer or the known hosted
/// Deck/DeckGrave -> Hold ranking; a held card may release before the next screen.
fn replay_step_resilient(eng: &mut Engine, step: &HistoryStep, hosted_deck_len: Option<usize>) -> bool {
    if let Some(n) = hosted_deck_len {
        return if step.selects.is_empty() {
            engine_core::search::replay_hosted_command(eng, step.action, n, None).is_ok()
        } else {
            eng.step_with_selects(step.action, step.selects.clone()).is_ok()
        };
    }
    if step.revealed_hold.is_empty() {
        return eng.step_with_selects(step.action, step.selects.clone()).is_ok();
    }
    let orig = eng.clone();
    let mut sels = step.selects.clone();
    for _ in 0..2 {
        match eng.step_with_selects(step.action, sels.clone()) {
            Ok(()) => return true,
            Err(msg) => {
                let Some(json_str) = msg.strip_prefix("SELECT_REQUIRED ") else {
                    return false;
                };
                let Ok(prompt) = serde_json::from_str::<Value>(json_str) else {
                    return false;
                };
                let Some(picks) = match_revealed_select_indices(&prompt, &step.revealed_hold) else {
                    return false;
                };
                sels.push(picks);
                *eng = orig.clone();
            }
        }
    }
    eng.step_with_selects(step.action, sels).is_ok()
}

/// The values used to price a replay must come from the wire, not a hydrated
/// approximation. Keep positional hands, but only multisets for the other piles.
#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct ReplayFace {
    id: Box<str>,
    up: i32,
    custom: Vec<(Box<str>, i32)>,
    grows: Vec<Box<str>>,
}

impl ReplayFace {
    fn read(v: &Value) -> Option<Self> {
        let custom = match v.get("c") {
            None => Vec::new(),
            Some(c) => c.as_array()?.iter().map(|pair| {
                Some((pair.get(0)?.as_str()?.into(), i32::try_from(pair.get(1)?.as_i64()?).ok()?))
            }).collect::<Option<_>>()?,
        };
        let grows = match v.get("g") {
            None => Vec::new(),
            Some(g) => g.as_array()?.iter().map(|v| v.as_str().map(Into::into)).collect::<Option<_>>()?,
        };
        Some(Self { id: v.get("id")?.as_str()?.into(),
            up: match v.get("u") { Some(u) => i32::try_from(u.as_i64()?).ok()?, None => 0 }, custom, grows })
    }

    fn matches(&self, card: &engine_core::Card) -> bool {
        self.id.as_ref() == card.id() && self.up == card.upgrade_count()
            && self.custom.len() == card.bench_customizes().len()
            && self.custom.iter().zip(card.bench_customizes()).all(|((id,n), pair)| {
                let p = engine_core::arr(pair);
                p.first().and_then(|c| c.as_str()) == Some(id.as_ref())
                    && p.get(1).and_then(|c| c.as_i64()) == Some(i64::from(*n))
            })
            && self.grows.iter().map(AsRef::as_ref).eq(card.visible_grow_ids())
    }
}

/// First face mismatch in an offline one-step forecast. For unordered piles identify
/// the missing public face and potential alternatives, never dump a hidden deck order.
pub(crate) fn public_face_difference(e: &Engine, obs: &Value) -> Option<Value> {
    for (name, pile) in [("hand",&e.pools.hand), ("deck",&e.pools.deck), ("grave",&e.pools.grave),
                         ("lost",&e.pools.lost), ("hold",&e.pools.hold)] {
        let wire = obs.get(name)?.as_array()?;
        if wire.len() != pile.len() {
            return Some(serde_json::json!({"pile":name,"modelCount":pile.len(),"wireCount":wire.len()}));
        }
        let mut used = vec![false; pile.len()];
        for (pos, raw) in wire.iter().enumerate() {
            let want = ReplayFace::read(raw)?;
            let hit = if name == "hand" {
                want.matches(e.card(pile[pos])).then_some(pos)
            } else {
                pile.iter().enumerate().position(|(i,&c)| !used[i] && want.matches(e.card(c)))
            };
            if let Some(i) = hit { used[i] = true; continue; }
            let alternatives: Vec<_> = pile.iter().map(|&c| e.card(c)).filter(|c| c.id() == want.id.as_ref())
                .map(|c| serde_json::json!({"u":c.upgrade_count(),"c":c.bench_customizes(),
                    "g":c.visible_grow_ids().collect::<Vec<_>>()})).collect();
            return Some(serde_json::json!({"pile":name,"wire":raw,"modelFacesWithId":alternatives}));
        }
    }
    None
}

#[derive(Clone, PartialEq, Eq)]
struct ReplayScreen {
    turn: i32,
    counters: [i32; 5],
    hand: Vec<ReplayFace>,
    // Sorted by face, independent of any engine positions or hidden order.
    piles: [Vec<ReplayFace>; 4],
    drinks: Vec<Box<str>>,
}

struct SimScreenCheck {
    turn: i32,
    counters: [i32; 5],
    hand: Vec<(u64, i32)>,
    pile_lens: [usize; 4],
    drinks_rem: i32,
}

impl SimScreenCheck {
    fn from_screen(s: &ReplayScreen) -> Self {
        let hand = s.hand.iter().map(|f| {
            let mut h: u64 = 0xcbf29ce484222325;
            for &byte in f.id.as_bytes() {
                h ^= byte as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            (h, f.up)
        }).collect();
        Self {
            turn: s.turn,
            counters: s.counters,
            hand,
            pile_lens: [s.piles[0].len(), s.piles[1].len(), s.piles[2].len(), s.piles[3].len()],
            drinks_rem: s.drinks.len() as i32,
        }
    }

    #[inline]
    fn matches(&self, sim: &engine_core::sim::SimCore<engine_core::sim::NoopObserver, engine_core::sim::ExplicitQueueSelect>) -> bool {
        if sim.turn() != self.turn
            || sim.score_of() != self.counters[0]
            || sim.stamina() != self.counters[1]
            || sim.block() != self.counters[2]
            || sim.play_count() != self.counters[3]
            || sim.remaining_plays() != self.counters[4]
            || sim.hand_len() != self.hand.len()
            || sim.deck_len() != self.pile_lens[0]
            || sim.grave_len() != self.pile_lens[1]
            || sim.hold_len() != self.pile_lens[2]
            || sim.lost_len() != self.pile_lens[3]
            || sim.drinks_remaining() != self.drinks_rem
        {
            return false;
        }
        for (i, &(want_hash, want_up)) in self.hand.iter().enumerate() {
            let Some((_, h, up, _, _)) = sim.hand_card_info(i) else { return false; };
            if h != want_hash || i32::from(up) != want_up {
                return false;
            }
        }
        true
    }
}

impl ReplayScreen {
    fn read(obs: &Value) -> Option<Self> {
        let pool = |key: &str| obs.get(key)?.as_array()?.iter().map(ReplayFace::read).collect::<Option<Vec<_>>>();
        let num = |k: &str| i32::try_from(obs.get("num")?.get(k)?.as_i64()?).ok();
        let mut piles = [pool("deck")?, pool("grave")?, pool("hold")?, pool("lost")?];
        for pile in &mut piles { pile.sort_unstable(); }
        let mut drinks = obs.get("drinks")?.as_array()?.iter().map(|d| d.as_str().map(Box::<str>::from))
            .collect::<Option<Vec<_>>>()?;
        drinks.sort_unstable();
        Some(Self {
            turn: i32::try_from(obs.pointer("/exam/turn")?.as_i64()?).ok()?,
            counters: [num("score")?, num("stamina")?, num("block")?, num("plays")?, num("playable")?],
            hand: pool("hand")?, piles, drinks,
        })
    }

    fn matches(&self, e: &Engine) -> bool {
        if self.turn != e.turn || self.counters != [e.score_of(), e.stamina, e.block, e.play_count, e.remaining_plays()]
            || self.hand.len() != e.pools.hand.len()
            || !self.hand.iter().zip(&e.pools.hand).all(|(f,&c)| f.matches(e.card(c)))
            || self.drinks.len() != e.drinks.iter().map(|d| d.uses.max(0) as usize).sum::<usize>()
            || !self.drinks.chunk_by(|a,b| a == b).all(|stock| {
                e.drinks.iter().filter(|d| d.id() == stock[0].as_ref()).map(|d| d.uses.max(0) as usize).sum::<usize>() == stock.len()
            }) { return false; }
        self.piles.iter().zip([&e.pools.deck, &e.pools.grave, &e.pools.hold, &e.pools.lost]).all(|(faces, pile)| {
            if faces.len() != pile.len() { return false; }
            // Piles usually fit in a word. Matching consumes one observed copy
            // per physical card, including equal IDs with different modifiers.
            let mut used = 0u128;
            if faces.len() <= 128 {
                pile.iter().all(|&c| {
                    let card = e.card(c);
                    let lo = faces.partition_point(|f| f.id.as_ref() < card.id());
                    for (i, f) in faces.iter().enumerate().skip(lo).take_while(|(_,f)| f.id.as_ref() == card.id()) {
                        let bit = 1u128 << i;
                        if used & bit == 0 && f.matches(card) { used |= bit; return true; }
                    }
                    false
                })
            } else {
                faces.chunk_by(|a,b| a == b).all(|group| {
                    pile.iter().filter(|&&c| group[0].matches(e.card(c))).count() == group.len()
                })
            }
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum ReplayIssue {
    Rejected(&'static str),
    // Not a negative vote: at least one possible history remains unexamined
    // or more than one physical successor fits the same received screen.
    Unproven,
}

impl ReplayIssue {
    fn reason(self) -> &'static str {
        match self { Self::Rejected(reason) => reason, Self::Unproven => "unresolved silent choice" }
    }
}

fn audit_one_select(parent: &Engine, action: i32, error: &str, screen: &ReplayScreen, limit: usize, deadline: Instant)
        -> Result<(Engine, usize), ReplayIssue> {
    use ReplayIssue::Unproven;
    if !parent.unsupported.is_empty() || Instant::now() >= deadline { return Err(Unproven); }
    let prompt: Value = serde_json::from_str(error.strip_prefix("SELECT_REQUIRED ").ok_or(Unproven)?).map_err(|_| Unproven)?;
    if prompt["ordinal"].as_u64() != Some(0) || prompt["min"].as_u64() != Some(1) || prompt["max"].as_u64() != Some(1) {
        return Err(Unproven);
    }
    let count = prompt["candidates"].as_array().ok_or(Unproven)?.len();
    if !(1..=limit).contains(&count) { return Err(Unproven); }
    let mut only = None;
    for i in 0..count {
        if Instant::now() >= deadline { return Err(Unproven); }
        let mut branch = parent.clone();
        branch.step_with_selects(action, vec![vec![i]]).map_err(|_| Unproven)?;
        if !branch.unsupported.is_empty() { return Err(Unproven); }
        if screen.matches(&branch) {
            if only.is_some() { return Err(Unproven); }
            only = Some((branch, i));
        }
    }
    if Instant::now() >= deadline { return Err(Unproven); }
    only.ok_or(ReplayIssue::Rejected("no matching Select"))
}

// This parent was already certified; its caller has no other key to eliminate.
fn resolve_past_select(parent: &Engine, action: i32, error: &str, obs: &Value, deadline: Instant) -> Option<(Engine, usize)> {
    if Instant::now() >= deadline || !parent.unsupported.is_empty() { return None; }
    audit_one_select(parent, action, error, &ReplayScreen::read(obs)?, 64, deadline).ok()
}

#[derive(Clone, Default)]
pub struct SeedTracker {
    pub online_hosted: bool,
    pub initialized: bool,
    pub failed: bool,
    pub lock_turn: Option<i32>,
    pub locked_seed: Option<u32>,
    pub locked_burn: Option<u8>,
    pub locked_engine: Option<Engine>,
    template: Option<Engine>,
    scan_state: Option<Turn1ScanState>,
    // Public hand + deck exceeds the raw loadout: raw draw-stream evidence cannot authorize a lock.
    expanded_opening: bool,
    // Shared with the price-only draw index; the exhaustive scan owns its own reference.
    topup: Option<Arc<opening::Topup>>,
    // Static opening metadata retained after Turn-1 scan finishes (for Draw-Stream filter & re-anchoring)
    deck_len: usize,
    draw_cnt: usize,
    id_map: HashMap<String, u16>,
    code_to_id: Vec<String>,
    deck_id_idx: Vec<u16>,
    is_init_flags: Vec<u8>,
    has_any_init: bool,
    // Deck cycle tracking
    reshuffled_seen: bool,
    last_obs_deck_len: usize,
    last_obs_grave_len: usize,
    prev_obs_hand_ids: Vec<String>,
    prev_obs_hold_faces: Vec<(String, i32)>,
    exact_grave_order: Vec<String>,
    cycle_base_rng: u32,
    reshuffle_cands: Vec<(Vec<String>, u32)>,
    known_deck_order: Vec<String>,
    deck_order_valid: bool,
    pub reanchor_count: usize,
    // Candidate pool & replay state
    candidates: Vec<(u32, u8)>,
    backup_candidates: Vec<(u32, u8)>,
    history: Vec<HistoryStep>,
    replay_screens: Vec<ReplayScreen>,
    replay_cursor: usize,
    replay_hits: Vec<(u32, u8)>,
    replay_pass_screens: usize,
    replay_fresh_start: usize,
    // Price proposals only. Neither these seeds nor a line from one witness
    // may replace the exhaustive bank, advance its cursor or certify a lock.
    price_seeds: Vec<(u32, u8)>,
    deal_index: Option<deal_index::DealIndex>,
    witness_line: Option<((u32, u8), std::vec::IntoIter<RecordedCommand>)>,
    pending_action: Option<(i32, Vec<Vec<usize>>)>,
    locked_pre_select: Option<Engine>,
    locked_missing_prompt: Option<String>,
    last_filter_sig: String,
    plan: CachedPlan,
    first_lock_spent: bool,
    pub scan_ms: f64,
}

impl SeedTracker {
    pub fn is_locked(&self) -> bool {
        self.locked_engine.is_some()
    }

    pub(crate) fn online_auto_deck_hold(&self) -> Option<usize> {
        (self.online_hosted && self.deck_len > 0).then_some(self.deck_len)
    }

    pub(crate) fn sync_public_gauges(&mut self, public: &Engine, hosted_clock: bool) -> bool {
        if self.locked_engine.as_mut().is_some_and(|e| correct_public_gauges(e, public, hosted_clock)) {
            // The commands are still a candidate, not a priced suffix or an optimality proof.
            self.plan.invalidate_price();
            true
        } else { false }
    }

    pub fn candidate_count(&self) -> usize {
        if self.locked_engine.is_some() {
            1
        } else {
            self.candidates.len()
        }
    }

    pub(crate) fn has_locked_plan(&self) -> bool {
        self.locked_engine.is_some() && !self.plan.commands.is_empty()
    }

    /// Workload estimate only. A witness may suggest a long game, never authorize a move.
    pub(crate) fn forecast_commands_left(&self) -> usize {
        if self.locked_engine.is_some() { self.plan.commands.len() }
        else if let Some((_, line)) = &self.witness_line {
            match &self.pending_action {
                Some((a, picks)) if line.as_slice().first().is_some_and(|c| c.action == *a && c.selects.starts_with(picks)) =>
                    line.len().saturating_sub(1),
                Some(_) => 0,
                None => line.len(),
            }
        } else { 0 }
    }

    fn finish_command(&mut self, step: HistoryStep) {
        let issued = self.plan.issued.take();
        if !self.replay_screens.is_empty() && !self.plan.commands.is_empty()
            && !issued.is_some_and(|c| c.action == step.action && c.selects == step.selects) {
            self.plan = CachedPlan::default();
        }
        // Forced, public and budget moves advance this tape too. In particular a
        // missed Select cannot leave a long stale route in the transport forecast.
        if self.witness_line.as_mut().is_some_and(|(_, line)| {
            !line.next().is_some_and(|c| c.action == step.action && c.selects == step.selects) || line.len() == 0
        }) {
            self.witness_line = None;
        }
        self.history.push(step);
    }

    /// A bounded sample of *already discovered* hypotheses, including when the opening
    /// scan is incomplete. Validate each against the public state after our own history.
    /// An incomplete bank is merely a proposal distribution, never evidence of a lock.
    pub(crate) fn public_worlds(&mut self, base: &Engine, count: usize, offset: u32, until: Instant) -> Vec<Engine> {
        let n = self.candidates.len();
        if self.failed || n == 0 || self.replay_screens.last().is_none_or(|s| s.turn != base.turn) { return Vec::new(); }
        let indexed = n > LARGE_REPLAY_BANK && (base.turn >= 2 || self.expanded_opening);
        let now = Instant::now();
        let narrow = if indexed {
            deal_index::DealIndex::update(self, now + until.saturating_duration_since(now) / 2)
        } else { Vec::new() };
        let mut seeds = Vec::with_capacity(count.min(n));
        let mut worlds = Vec::with_capacity(count.min(n));
        let mut sample = |bank: &[(u32, u8)]| {
            let attempts = bank.len().min(count * 4);
            for i in 0..attempts {
                if worlds.len() == count || Instant::now() >= until { break; }
                let key = bank[price_grid_slot(bank.len(), offset, attempts, i)];
                if seeds.contains(&key) { continue; }
                if let Ok(e) = self.replay_public_checked(key.0, key.1, Some(until)) {
                    seeds.push(key);
                    worlds.push(e);
                }
            }
            worlds.len() == count || Instant::now() >= until
        };
        let fresh = self.replay_fresh_start.min(self.replay_hits.len());
        let mut done = sample(&self.replay_hits[fresh..]);
        if !done && indexed {
            done = sample(&self.price_seeds);
            if !done {
                done = sample(&narrow);
                if !done {
                    if let Some(index) = &self.deal_index { done = sample(index.hits()); }
                }
            }
        }
        if !done && !sample(&self.replay_hits[..fresh]) { sample(&self.candidates); }
        self.price_seeds = seeds;
        worlds
    }

    pub(crate) fn can_price_witness(&self, board: &Engine, worlds: usize) -> bool {
        self.candidates.len() > LARGE_REPLAY_BANK && worlds != 1 && board.turn >= 3 && self.price_seeds.len() == 1
    }

    /// A single replay-valid proposal after two observed turn transitions can
    /// price a move before the audit finishes. Reprice even its warm suffix on
    /// the current witness. No cached command, Select or optimality claim gets
    /// the privileges of an exhaustively certified board.
    pub(crate) fn price_single_witness(&mut self, board: &Engine, obs: &Value, legal: &[Value],
        budget_ms: u64, cfg: &crate::policy::PimcConfig, seed: u32, nn: Option<&engine_core::search::NnGuidance<'_>>,
    ) -> Option<(Value, u64, i32)> {
        let &[key] = self.price_seeds.as_slice() else { return None; };
        if budget_ms < 20 || !self.can_price_witness(board, cfg.worlds) { return None; }
        let legal_codes = public_root_codes(board, obs, legal);
        let hint = self.witness_line.as_ref().filter(|(k, _)| *k == key)
            .map_or(&[][..], |(_, line)| line.as_slice());
        let result = engine_core::search::route::improve_route_with_auto_hold(board, &legal_codes, hint,
            budget_ms.min(if hint.is_empty() { 1100 } else { 450 }), cfg.threads, cfg.level, cfg.inner_iter, seed,
            nn, self.online_auto_deck_hold())?;
        let action = locked_code_to_obs_action(board, result.commands.first()?.action, obs, legal)?;
        self.witness_line = Some((key, result.commands.into_iter()));
        Some((action, result.rollouts, result.score))
    }

    fn setup_turn1_scan(&mut self, idx: &BenchMasterIndex, obs: &Value, loadout: &Value) {
        self.initialized = true;
        let Ok((template, raw_deck, params, limit_turn, draw_per_turn)) =
            build_loadout_template_engine(idx, loadout, obs, self.online_hosted)
        else {
            self.failed = true;
            return;
        };
        if self.online_hosted && !opening::hosted_start_keeps_deal(&template) {
            if opening_trace() { eprintln!("  [seedlock] opening refused: unsupported StartPlay program"); }
            self.failed = true;
            return;
        }
        let deck_len = template.pools.deck.len();
        if deck_len == 0 || deck_len > 64 || limit_turn <= 3 {
            self.failed = true;
            return;
        }
        let Some(types_arr) = obs.pointer("/exam/types").and_then(Value::as_array) else {
            self.failed = true;
            return;
        };
        let slots = (limit_turn as usize).saturating_sub(3);
        if types_arr.len() < limit_turn as usize || slots < 2 {
            self.failed = true;
            return;
        }

        // Derive exact `ranked` order and `init_counts` directly from `obs.exam.types`!
        let _ = params;
        let r0 = types_arr[limit_turn as usize - 1].as_i64().unwrap_or(1);
        let r1 = types_arr[limit_turn as usize - 2].as_i64().unwrap_or(2);
        let r2 = types_arr[limit_turn as usize - 3].as_i64().unwrap_or(3);
        let mut init_counts = [0u8; 3];
        let mut targets = Vec::with_capacity(slots);
        for v in types_arr.iter().take(slots) {
            let tv = v.as_i64().unwrap_or(1);
            let b_idx = if tv == r0 {
                0u8
            } else if tv == r1 {
                1u8
            } else if tv == r2 {
                2u8
            } else {
                2u8
            };
            init_counts[b_idx as usize] += 1;
            targets.push(b_idx);
        }

        let mut id_map: HashMap<String, u16> = HashMap::new();
        let mut code_to_id: Vec<String> = vec![String::new()];
        let mut deck_id_idx = Vec::with_capacity(deck_len);
        let mut deck_up = Vec::with_capacity(deck_len);
        let mut is_init = Vec::with_capacity(deck_len);
        for (i, &ch) in template.pools.deck.iter().enumerate() {
            let cid = template.card(ch).id().to_owned();
            let code = if let Some(&existing) = id_map.get(&cid) {
                existing
            } else {
                let next_id = code_to_id.len() as u16;
                id_map.insert(cid.clone(), next_id);
                code_to_id.push(cid);
                next_id
            };
            deck_id_idx.push(code);
            let up = raw_deck[i]
                .get("upgradeCount")
                .and_then(Value::as_i64)
                .unwrap_or(0) as i8;
            deck_up.push(up);
            let mut ini = template.is_initial_card(ch).unwrap_or(false);
            if !ini {
                if let Some(custs) = raw_deck[i].get("_benchCustomizes").and_then(Value::as_array) {
                    if custs.iter().any(|v| v.to_string().contains("initial_add")) {
                        ini = true;
                    }
                }
            }
            is_init.push(if ini { 1u8 } else { 0u8 });
        }
        let has_any_init = is_init.iter().any(|&x| x != 0);
        // Exact stage-aware `burn_k = slots + num_rivals * limit_turn` (verified against Master NPC groups):
        //   - produce-008 (H.I.F main1/main2): 2 rivals (burn=24 for T=9, burn=33 for T=12)
        //   - produce-007 (H.I.F sel1/sel2/sel3, incl. AUDITION_FINAL!): 5 rivals (burn=57 for T=10, burn=69 for T=12)
        //   - LocalJudge (offline): burn=7
        let prod_id = obs
            .pointer("/exam/produce")
            .and_then(Value::as_str)
            .or_else(|| loadout.get("produce_id").and_then(Value::as_str))
            .unwrap_or("");
        let round = loadout
            .get("round")
            .and_then(Value::as_str)
            .or_else(|| obs.pointer("/exam/step").and_then(Value::as_str))
            .unwrap_or("");
        let idol_id = loadout
            .get("idol_card_id")
            .and_then(Value::as_str)
            .or_else(|| obs.pointer("/exam/idol").and_then(Value::as_str))
            .unwrap_or("");
        let step_select_number = loadout
            .get("step_select_number")
            .and_then(Value::as_i64)
            .map(|v| v as i32);
        let exact_rivals = idx.audition_rival_count(prod_id, idol_id, round, step_select_number);
        let fallback_rivals: &[usize] = if prod_id == "produce-007" {
            &[5]
        } else if prod_id == "produce-008" {
            // 293/342 produce-008 problems have 2 rivals; 43 have 3 rivals; 6 have 1 rival.
            &[2, 3, 1]
        } else if round.eq_ignore_ascii_case("final")
            || round.eq_ignore_ascii_case("AUDITION_FINAL")
        {
            &[2, 5, 3, 1]
        } else {
            &[5, 2, 3, 1, 4]
        };
        let mut burns: Vec<u8> = if self.online_hosted {
            if let Some(r) = exact_rivals {
                vec![(slots + r * limit_turn as usize) as u8]
            } else {
                fallback_rivals
                    .iter()
                    .map(|&r| (slots + r * limit_turn as usize) as u8)
                    .collect()
            }
        } else {
            vec![7u8]
        };
        burns.sort_unstable();
        burns.dedup();

        let Some(obs_hand) = obs.get("hand").and_then(Value::as_array) else {
            self.failed = true;
            return;
        };
        let obs_deck_len = obs.get("deck").and_then(Value::as_array).map_or(0, Vec::len);
        let public_len = obs_hand.len() + obs_deck_len;
        self.expanded_opening = public_len > deck_len;
        let draw_cnt = (draw_per_turn.max(1) as usize).min(public_len.max(deck_len));
        if obs_hand.len() < draw_cnt {
            self.failed = true;
            return;
        }
        let t0_b = targets[0] as usize;
        let b_lo = match t0_b {
            0 => 0u32,
            1 => init_counts[0] as u32,
            _ => (init_counts[0] + init_counts[1]) as u32,
        };
        let b_hi = b_lo + init_counts[t0_b] as u32;
        if init_counts[t0_b] == 0 {
            self.failed = true;
            return;
        }
        init_counts[t0_b] -= 1;
        let (range_lo, mut range_hi) = bucket_seed_range(slots as u32, b_lo, b_hi);
        // Live gakumas.wiki / Unity seeds are positive signed 32-bit ints (`1..=0x7fff_ffff`).
        // Capping online scan to `2^31 - 1` cuts Turn-1 scan time & false candidates in HALF!
        if self.online_hosted {
            range_hi = range_hi.min(0x7fff_ffff);
            if range_lo > range_hi {
                // Fallback to full 32-bit range if bucket starts above 2^31 (cannot happen for valid online seeds)
                range_hi = bucket_seed_range(slots as u32, b_lo, b_hi).1;
            }
        }

        let kernel = if self.expanded_opening {
            // Uniform-schedule work estimate, not evidence about an individual seed.
            // Degenerate schedules can expose billions of lottery draws; abstain instead.
            let mut counts = init_counts;
            let mut probes = (u64::from(range_hi) + 1 - u64::from(range_lo)) as f64 * burns.len() as f64;
            for (i, &bucket) in targets.iter().enumerate().skip(1) {
                let count = &mut counts[bucket as usize];
                probes *= f64::from(*count) / (slots - i) as f64;
                *count -= 1;
            }
            let Some(topup) = (probes <= 32_000_000.).then(|| opening::Topup::compile(&template, obs)).flatten() else {
                if opening_trace() { eprintln!("  [seedlock] expanded opening refused: {}",
                    if probes > 32_000_000. { "schedule work bound" } else { "unsupported opening witness" }); }
                self.failed = true;
                return;
            };
            self.topup = Some(Arc::clone(&topup));
            opening::OpeningScan::expanded(init_counts, &targets, &burns, topup)
        } else {
            let mut obs_id_idx = Vec::with_capacity(draw_cnt);
            let mut obs_up = Vec::with_capacity(draw_cnt);
            for card in &obs_hand[..draw_cnt] {
                let id = card.get("id").and_then(Value::as_str).unwrap_or("");
                let Some(&code) = id_map.get(id) else {
                    self.failed = true;
                    return;
                };
                obs_id_idx.push(code);
                obs_up.push(card.get("u").and_then(Value::as_i64).unwrap_or(0) as i8);
            }
            opening::OpeningScan::new(init_counts, &targets, &burns, &deck_id_idx, &deck_up,
                &is_init, &obs_id_idx, &obs_up)
        };
        let obs_grave_len = obs.get("grave").and_then(Value::as_array).map_or(0, Vec::len);
        self.deck_len = deck_len;
        self.draw_cnt = draw_cnt;
        self.id_map = id_map;
        self.code_to_id = code_to_id;
        self.deck_id_idx = deck_id_idx;
        self.is_init_flags = is_init;
        self.has_any_init = has_any_init;
        self.last_obs_deck_len = obs_deck_len;
        self.last_obs_grave_len = obs_grave_len;
        self.template = Some(template);
        self.scan_state = Some(Turn1ScanState {
            next_seed: range_lo as u64,
            end_seed: range_hi as u64,
            kernel: Arc::new(kernel),
        });
    }

    /// Finish every claimed chunk before saving the cursor; partial scans never authorize a lock.
    fn advance_turn1_scan(&mut self, deadline: Instant) -> bool {
        let Some(ref mut st) = self.scan_state else {
            return true;
        };
        let t0 = Instant::now();
        let start = st.next_seed;
        let end = st.end_seed;
        let first_block = opening::block_start(start);
        // An expanded opening may reveal very little about the raw shuffle. Never
        // truncate such a posterior and then call its only checked survivor a lock.
        let count = self.expanded_opening.then(|| AtomicU64::new(self.candidates.len() as u64));
        let chunk = if self.expanded_opening { 4096 } else { 32 * 1024 };
        let cursor = AtomicU64::new(first_block);
        let threads = ((end - first_block) / chunk + 1).min(24) as usize;
        let kernel = st.kernel.as_ref();
        let batch_start = self.candidates.len();
        std::thread::scope(|sc| {
            let mut workers = Vec::with_capacity(threads);
            for _ in 0..threads {
                let cursor = &cursor;
                let count = count.as_ref();
                workers.push(sc.spawn(move || {
                    let mut local = Vec::new();
                    while Instant::now() < deadline {
                        if count.is_some_and(|n| n.load(Ordering::Relaxed) > MAX_EXPANDED) { break; }
                        let lo = cursor.fetch_add(chunk, Ordering::Relaxed);
                        if lo > end {
                            break;
                        }
                        let before = local.len();
                        kernel.scan(lo.max(start), (lo + chunk).min(end + 1), &mut local);
                        if let Some(count) = count {
                            let n = (local.len() - before) as u64;
                            if n != 0 && count.fetch_add(n, Ordering::Relaxed) + n > MAX_EXPANDED {
                                local.truncate(before);
                                break;
                            }
                        }
                    }
                    local
                }));
            }
            for worker in workers {
                self.candidates.append(&mut worker.join().unwrap());
            }
        });
        let reached = cursor.load(Ordering::Relaxed).max(start);
        self.scan_ms += t0.elapsed().as_secs_f64() * 1000.0;
        if count.is_some_and(|n| n.into_inner() > MAX_EXPANDED) {
            eprintln!("  [seedlock] expanded opening exceeds candidate bank; retiring to public play");
            self.scan_state = None;
            self.candidates.clear();
            self.failed = true;
            return false;
        }
        self.candidates[batch_start..].sort_unstable();
        if reached > end {
            if opening_trace() { eprintln!("  [seedlock] opening scan complete: {} candidates", self.candidates.len()); }
            self.scan_state = None;
            true
        } else {
            st.next_seed = reached;
            false
        }
    }

    #[cfg(test)]
    fn replay_public(&self, seed: u32, burn: u8) -> Option<Engine> {
        self.replay_public_checked(seed, burn, None).ok()
    }

    // Action index and failure class only: the optional offline trace never emits
    // a candidate key or hidden queue, including when the whole bank disagrees.
    fn replay_public_checked_into(
        &self,
        tpl: &Engine,
        board: &mut Engine,
        seed: u32,
        burn: u8,
        jump: Option<&opening::Jump>,
        deadline: Option<Instant>,
    ) -> Result<(), (usize, ReplayIssue)> {
        use ReplayIssue::{Rejected, Unproven};
        let (opening, after) = self.replay_screens.split_first().ok_or((0, Rejected("missing opening")))?;
        if after.len() != self.history.len() { return Err((after.len(), Rejected("history alignment"))); }
        board.reset_from(tpl);
        let mut rng = if let Some(j) = jump {
            j.state(seed.max(1))
        } else {
            let mut r = seed.max(1);
            for _ in 0..burn { advance(&mut r); }
            r
        };
        let n = board.pools.deck.len();
        for i in (1..n).rev() {
            let j = next_rand(&mut rng, (i + 1) as u32) as usize;
            board.pools.deck.swap(i, j);
        }
        board.rng = rng;
        board.fire_opening_audition_entry().map_err(|_| (0, Rejected("opening engine")))?;
        if !opening.matches(board) { return Err((0, Rejected("opening screen"))); }
        let hosted = self.online_auto_deck_hold();
        for (i, (step, screen)) in self.history.iter().zip(after).enumerate() {
            if let Some(n) = hosted.filter(|_| step.possible_silent_hand_hold(&self.replay_screens[i])) {
                let parent = board.clone();
                if let Err(error) = engine_core::search::replay_hosted_command(board, step.action, n, None) {
                    let cap = Instant::now() + CACHE_REPLAY_SLICE;
                    let until = deadline.map_or(cap, |d| d.min(cap));
                    *board = audit_one_select(&parent, step.action, &error, screen, 8, until)
                        .map_err(|e| (i + 1, e))?.0;
                    continue;
                }
                if !board.unsupported.is_empty() { return Err((i + 1, Unproven)); }
            } else if !replay_step_resilient(board, step, hosted) {
                return Err((i + 1, Rejected("command/Select")));
            }
            if !screen.matches(board) { return Err((i + 1, Rejected("public screen"))); }
        }
        Ok(())
    }

    fn replay_public_checked(&self, seed: u32, burn: u8, deadline: Option<Instant>) -> Result<Engine, (usize, ReplayIssue)> {
        let tpl = self.template.as_ref().ok_or((0, ReplayIssue::Rejected("missing template")))?;
        let mut board = tpl.clone();
        self.replay_public_checked_into(tpl, &mut board, seed, burn, None, deadline)?;
        Ok(board)
    }

    fn retire_replay(&mut self) {
        self.failed = true;
        self.locked_engine = None;
        self.locked_seed = None;
        self.locked_burn = None;
        self.lock_turn = None;
        self.deck_order_valid = false;
        self.plan = CachedPlan::default();
        self.candidates.clear();
        self.replay_hits.clear();
    }

    /// Mathematically sound necessary-condition draw strips for large candidate banks.
    ///
    /// Proves that every seed surviving `replay_public_checked` must match each returned
    /// contiguous `q[start..start+len]` card-ID slice before the first non-top deck access,
    /// non-support-upgrade RNG call, select prompt, reshuffle, or post-draw hand inspection.
    fn proven_queue_strips(&self) -> Vec<(usize, usize, [u16; 16])> {
        use engine_core::{DECK_AUDIT_HAND_AFTER_DRAW, DECK_AUDIT_NONTOP, DECK_AUDIT_RNG};
        let Some((opening, after_screens)) = self.replay_screens.split_first() else { return Vec::new(); };
        if after_screens.len() != self.history.len() || self.history.is_empty() { return Vec::new(); }
        let Some(tpl) = self.template.as_ref() else { return Vec::new(); };
        if self.candidates.is_empty() { return Vec::new(); }

        // Refuse if any deck card has a non-empty MoveToHand trigger (could depend on drawn card ID).
        for &c in &tpl.pools.deck {
            let card = tpl.card(c);
            for up in [card.upgrade_count(), card.upgrade_count() + 1] {
                let row = tpl.master.card(card.id(), up);
                if engine_core::s(&row["moveEffectTriggerType"]) == "ProduceCardMoveEffectTriggerType_Hand"
                    && !arr(&row["moveProduceExamEffectIds"]).is_empty()
                {
                    if opening_trace() { eprintln!("  [seedlock] prefilter skip: card {} has MoveToHand trigger", card.id()); }
                    return Vec::new();
                }
            }
        }

        // Find one opening-matching witness seed (candidates[0] may miss a T1 support-upgrade roll
        // or duplicate-ID customize match, whereas all surviving seeds must pass `opening.matches`).
        let mut witness = None;
        let stride = (self.candidates.len() / 64).max(1);
        let probe_keys = self.price_seeds.iter().copied()
            .chain(self.replay_hits.iter().copied().take(8))
            .chain((0..self.candidates.len().min(64)).map(|k| self.candidates[(k * stride) % self.candidates.len()]));
        for (sd, burn) in probe_keys {
            if let Some(b) = instantiate_seed_engine(tpl, sd, burn) {
                if opening.matches(&b) && b.unsupported.is_empty() {
                    witness = Some((sd, burn, b));
                    break;
                }
            }
        }
        let Some((s0, b0, mut board)) = witness else {
            if opening_trace() { eprintln!("  [seedlock] prefilter skip: no opening-matching witness in probe"); }
            return Vec::new();
        };

        // Verify the opening deck queue matches our fast generator element-for-element!
        let mut rng0 = s0.max(1);
        for _ in 0..b0 { advance(&mut rng0); }
        let (q0, q0_len) = if let Some(topup) = &self.topup {
            topup.remaining_queue(rng0)
        } else {
            let (q, n, _) = queue_after_burn(rng0, self.deck_len, &self.deck_id_idx, &self.is_init_flags, self.has_any_init, self.draw_cnt);
            (q, n)
        };
        if board.pools.deck.len() != q0_len {
            if opening_trace() { eprintln!("  [seedlock] prefilter skip: opening deck len {} != q0_len {}", board.pools.deck.len(), q0_len); }
            return Vec::new();
        }
        let code_of = |id: &str| -> Option<u16> {
            match &self.topup {
                Some(topup) => topup.code(id),
                None => self.id_map.get(id).copied(),
            }
        };
        for (i, &c) in board.pools.deck.iter().enumerate() {
            if code_of(board.card(c).id()) != Some(q0[i]) {
                if opening_trace() { eprintln!("  [seedlock] prefilter skip: opening deck[{}] mismatch", i); }
                return Vec::new();
            }
        }

        let hosted = self.online_auto_deck_hold();
        let allow_sup_up = board.has_support_upgrade_cards();
        let mut offset = 0usize;
        let mut strips = Vec::new();
        for (i, (step, after)) in self.history.iter().zip(after_screens).enumerate() {
            let before = &self.replay_screens[i];
            if !step.selects.is_empty() || hosted.is_some() && step.possible_silent_hand_hold(before) {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: select/silent_hold"); }
                break;
            }
            let pre_len = before.piles[0].len();
            let post_len = after.piles[0].len();
            if post_len > pre_len || board.pools.deck.len() != pre_len {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: deck grew or len mismatch"); }
                break;
            }
            let take = pre_len - post_len;
            let mut expected_popped = [0usize; 16];
            let mut strip_ids = [0u16; 16];
            if take > 0 {
                if take > 16 || take > after.hand.len() { break; }
                let drawn_faces = &after.hand[after.hand.len() - take..];
                // Reorder `board.pools.deck` so its top `take` cards match the observed drawn faces.
                let mut ok = true;
                for (slot, face) in drawn_faces.iter().enumerate() {
                    let Some(code) = code_of(face.id.as_ref()) else { ok = false; break; };
                    strip_ids[slot] = code;
                    let found = (slot..board.pools.deck.len())
                        .find(|&pos| face.matches(board.card(board.pools.deck[pos])))
                        .or_else(|| allow_sup_up.then(|| {
                            (slot..board.pools.deck.len()).find(|&pos| {
                                let card = board.card(board.pools.deck[pos]);
                                card.id() == face.id.as_ref() && card.upgrade_count() <= face.up
                            })
                        }).flatten());
                    let Some(pos) = found else { ok = false; break; };
                    board.pools.deck.swap(slot, pos);
                    expected_popped[slot] = board.pools.deck[slot];
                }
                if !ok {
                    if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: drawn face not in deck"); }
                    break;
                }
            }
            let expected_tail: Vec<usize> = board.pools.deck[take..].to_vec();
            board.clear_deck_audit();
            if !replay_step_resilient(&mut board, step, hosted) {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: replay failed"); }
                break;
            }
            if !board.unsupported.is_empty() {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: unsupported"); }
                break;
            }
            let flags = board.deck_audit_flags();
            if (flags & (DECK_AUDIT_NONTOP | DECK_AUDIT_RNG | DECK_AUDIT_HAND_AFTER_DRAW)) != 0 {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: audit flags={flags}"); }
                break;
            }
            if board.pools.deck.len() != post_len || board.pools.deck != expected_tail {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: tail mismatch"); }
                break;
            }
            if take > 0 {
                if board.pools.hand.len() < take { break; }
                let hand_tail = &board.pools.hand[board.pools.hand.len() - take..];
                if hand_tail != &expected_popped[..take] {
                    if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: hand tail mismatch"); }
                    break;
                }
                strips.push((offset, take, strip_ids));
                offset += take;
            }
            // Only continue to step `i + 1` if `board` matches `after` identically.
            if !after.matches(&board) { break; }
        }
        strips
    }

    /// Soundly narrow a large candidate bank (`> LARGE_REPLAY_BANK`) in milliseconds using
    /// proven top-draw queue strips before running exhaustive `replay_public_checked`.
    fn prefilter_large_bank(&mut self) {
        use rayon::prelude::*;
        if self.candidates.len() <= LARGE_REPLAY_BANK || self.history.is_empty() {
            return;
        }
        let strips = self.proven_queue_strips();
        if strips.is_empty() { return; }
        let t0 = Instant::now();
        let before_n = self.candidates.len();
        let mut jumps: Vec<(u8, opening::Jump)> = Vec::new();
        for &(_, b) in &self.candidates {
            if !jumps.iter().any(|(jb, _)| *jb == b) {
                jumps.push((b, opening::Jump::new(b as usize)));
            }
        }
        let topup = self.topup.as_ref();
        let deck_len = self.deck_len;
        let deck_id_idx = &self.deck_id_idx;
        let is_init_flags = &self.is_init_flags;
        let has_any_init = self.has_any_init;
        let draw_cnt = self.draw_cnt;
        let filtered: Vec<(u32, u8)> = self.candidates.par_iter().with_min_len(2048).copied().filter(|&(seed, burn)| {
            let rng = if let Some((_, j)) = jumps.iter().find(|(jb, _)| *jb == burn) {
                j.state(seed.max(1))
            } else {
                let mut r = seed.max(1);
                for _ in 0..burn { advance(&mut r); }
                r
            };
            let (q, n) = if let Some(tu) = topup {
                tu.remaining_queue(rng)
            } else {
                let (q, n, _) = queue_after_burn(rng, deck_len, deck_id_idx, is_init_flags, has_any_init, draw_cnt);
                (q, n)
            };
            strips.iter().all(|&(start, len, ref ids)| q[..n].get(start..start + len) == Some(&ids[..len]))
        }).collect();
        if filtered.len() < before_n {
            if opening_trace() {
                eprintln!(
                    "  [seedlock] proven-strip prefilter: {} -> {} ({} strip(s), {:.1}ms)",
                    before_n, filtered.len(), strips.len(), t0.elapsed().as_secs_f64() * 1000.0
                );
            }
            self.candidates = filtered;
            self.deal_index = None;
            self.replay_hits.clear();
            self.replay_fresh_start = 0;
            self.replay_cursor = 0;
            self.replay_pass_screens = 0;
        }
    }

    /// A search into the middle of the deck looks just like a top draw in the
    /// pile lengths. A raw suffix may therefore reject the true seed even on an
    /// ordinary opening; it cannot establish uniqueness. Replay the full bank.
    fn sync_verified(&mut self, obs: &Value, deadline: Instant) {
        let Some(screen) = ReplayScreen::read(obs) else { self.retire_replay(); return; };
        if let Some(board) = self.locked_engine.as_ref() {
            if !screen.matches(board) { self.retire_replay(); }
            return;
        }
        if self.replay_screens.len() == self.history.len() {
            self.replay_screens.push(screen);
        } else if self.replay_screens.len() != self.history.len() + 1 || self.replay_screens.last() != Some(&screen) {
            self.retire_replay();
            return;
        }
        if self.scan_state.is_some() && (Instant::now() >= deadline || !self.advance_turn1_scan(deadline)) { return; }
        if self.candidates.is_empty() { self.retire_replay(); return; }
        if self.candidates.len() > LARGE_REPLAY_BANK && !self.history.is_empty() && Instant::now() < deadline {
            self.prefilter_large_bank();
            if self.candidates.is_empty() { self.retire_replay(); return; }
        }
        let generation = self.replay_screens.len();
        // Certifying tens of thousands of identical opening hands before a
        // second informative screen biases the price sample toward the start
        // of the seed interval and delays real evidence. No lock is at stake.
        let deadline = if self.candidates.len() > LARGE_REPLAY_BANK {
            if self.history.is_empty() { return; }
            // Once T2+ public hand evidence is available, grant a larger slice (up to 550ms)
            // so thread-detached zero-alloc replay finishes certifying large non-top-draw banks
            // (e.g. T1 DeckRandom inserts) on T2/T3 instead of dragging across 6 turns.
            let cur_turn = self.replay_screens.last().map_or(1, |s| s.turn);
            let cap_ms = if cur_turn >= 2 { 550 } else { 180 };
            let ms = self.witness_line.as_ref().filter(|(k, _)| self.price_seeds.as_slice() == [*k])
                .map_or(cap_ms, |(_, line)| (45 + 4 * line.len().min(34) as u64).max(if cur_turn >= 2 { 400 } else { 0 }));
            deadline.min(Instant::now() + Duration::from_millis(ms.min(cap_ms)))
        } else { deadline };
        self.replay_fresh_start = self.replay_hits.len();
        while Instant::now() < deadline && (self.replay_cursor != 0 || self.replay_pass_screens < generation) {
            if self.candidates.len() == 1 {
                // The opening interval and all preceding rejection passes are complete.
                let (seed, burn) = self.candidates[0];
                let board = match self.replay_public_checked(seed, burn, Some(deadline)) {
                    Ok(e) => e,
                    Err((_, ReplayIssue::Unproven)) => {
                        self.replay_pass_screens = generation; // abstain until new public evidence
                        return;
                    }
                    Err((i, ReplayIssue::Rejected(reason))) => {
                        if opening_trace() { eprintln!("  [seedlock] final candidate rejected: screen {i}, {reason}"); }
                        self.retire_replay();
                        return;
                    }
                };
                self.lock_turn = Some(board.turn);
                self.locked_seed = Some(seed);
                self.locked_burn = Some(burn);
                eprintln!("  [seedlock] LOCKED on T{} via public-replay (T1_scan={:.0}ms)", board.turn, self.scan_ms);
                self.locked_engine = Some(board);
                if self.witness_line.as_ref().is_some_and(|(key, _)| *key != (seed, burn)) { self.witness_line = None; }
                self.deal_index = None;
                self.price_seeds.clear();
                self.candidates.clear();
                return;
            }
            let start = self.replay_cursor;
            let end = self.candidates.len();
            let Some(tpl) = self.template.as_ref() else { self.retire_replay(); return; };
            let mut jumps: Vec<(u8, opening::Jump)> = Vec::new();
            for &(_, b) in self.candidates[start..end].iter().step_by(((end - start) / 64).max(1)) {
                if !jumps.iter().any(|(jb, _)| *jb == b) {
                    jumps.push((b, opening::Jump::new(b as usize)));
                }
            }
            let batch_sz = if end - start > 4096 { 256u64 } else { 4u64 };
            let cursor = AtomicU64::new(start as u64);
            // T0.3.3: Bare-metal SimCore pre-screen for large candidate banks!
            // 100% sound necessary-condition filter (~10x faster than Engine+WireOverlay):
            // only survivors (typically 1-50 out of millions) pay for full Engine verification.
            let hosted = self.online_auto_deck_hold();
            let sim_tpl = if end - start >= 64
                && self.replay_screens.len() == self.history.len() + 1
            {
                engine_core::sim::SimCore::try_from_engine_with(
                    tpl,
                    engine_core::sim::NoopObserver,
                    engine_core::sim::ExplicitQueueSelect::default(),
                ).ok()
            } else {
                None
            };
            let sim_screens: Vec<SimScreenCheck> = if sim_tpl.is_some() {
                self.replay_screens.iter().map(SimScreenCheck::from_screen).collect()
            } else {
                Vec::new()
            };
            let sim_tpl_ref = sim_tpl.as_ref();
            let sim_screens_ref = &sim_screens;
            let worker = || {
                let local_tpl = if end - start >= 64 { Some(tpl.detach_for_thread()) } else { None };
                let use_tpl = local_tpl.as_ref().unwrap_or(tpl);
                let mut board = use_tpl.clone();
                let mut sim_work = sim_tpl_ref.cloned();
                let mut hits = Vec::new();
                while Instant::now() < deadline {
                    let lo = cursor.fetch_add(batch_sz, Ordering::Relaxed) as usize;
                    if lo >= end { break; }
                    for &(seed, burn) in &self.candidates[lo..(lo + batch_sz as usize).min(end)] {
                        let jump = jumps.iter().find(|(jb, _)| *jb == burn).map(|(_, j)| j);
                        if let (Some(tpl_s), Some(sw)) = (sim_tpl_ref, sim_work.as_mut()) {
                            sw.reset_state_from(tpl_s);
                            let rng = if let Some(j) = jump {
                                j.state(seed.max(1))
                            } else {
                                let mut r = seed.max(1);
                                for _ in 0..burn { advance(&mut r); }
                                r
                            };
                            sw.shuffle_deck_with_rng(rng);
                            let opening_ok = sw.fire_opening_audition_entry().is_ok();
                            if sw.unmodeled_len() == 0 {
                                if !opening_ok || !sim_screens_ref[0].matches(sw) {
                                    continue;
                                }
                                let mut sim_rejected = false;
                                for (si, (step, scr)) in self.history.iter().zip(&sim_screens_ref[1..]).enumerate() {
                                    if (hosted.is_some() && (step.selects.is_empty() || step.possible_silent_hand_hold(&self.replay_screens[si])))
                                        || !step.revealed_hold.is_empty()
                                    {
                                        break; // conservative handoff to full Engine replay
                                    }
                                    sw.selector_mut().auto_deck_hold_init_len = hosted;
                                    sw.selector_mut().verify_hosted_hold = false;
                                    let step_ok = sw.step_with_selects(step.action, step.selects.clone()).is_ok();
                                    if sw.unmodeled_len() != 0 {
                                        break; // conservative handoff
                                    }
                                    if !step_ok || !scr.matches(sw) {
                                        sim_rejected = true;
                                        break;
                                    }
                                }
                                if sim_rejected {
                                    continue;
                                }
                            }
                        }
                        if !matches!(self.replay_public_checked_into(use_tpl, &mut board, seed, burn, jump, Some(deadline)), Err((_, ReplayIssue::Rejected(_)))) {
                            hits.push((seed, burn));
                        }
                    }
                }
                hits
            };
            let threads = (end - start).div_ceil(8).min(24);
            let mut hits = if threads == 1 { worker() } else {
                std::thread::scope(|s| {
                    let workers: Vec<_> = (1..threads).map(|_| s.spawn(&worker)).collect();
                    let mut hits = worker();
                    for w in workers { hits.append(&mut w.join().unwrap()); }
                    hits
                })
            };
            self.replay_cursor = (cursor.into_inner() as usize).min(end);
            if self.replay_cursor == start { return; }
            if start == 0 { self.replay_pass_screens = generation; }
            self.replay_hits.append(&mut hits);
            if self.replay_cursor < end { return; }
            // Every survivor was checked through at least the first screen of
            // this pass. On a mixed-generation pass, refresh older survivors.
            self.replay_cursor = 0;
            if self.replay_hits.is_empty() && opening_trace() {
                let (seed, burn) = self.candidates[0];
                if let Err((i, issue)) = self.replay_public_checked(seed, burn, Some(deadline)) {
                    eprintln!("  [seedlock] strict replay rejected bank of {end}; sample: screen {i}, {}", issue.reason());
                }
            }
            std::mem::swap(&mut self.candidates, &mut self.replay_hits);
            self.deal_index = None; // Index offsets referred to the preceding bank.
            self.replay_hits.clear();
            self.replay_fresh_start = 0;
            self.candidates.sort_unstable();
            if self.candidates.is_empty() { self.retire_replay(); return; }
            if self.candidates.len() == 1 { self.replay_pass_screens = 0; }
        }
    }

    /// Offline explicit-root setup only. Finish pending work on the already
    /// observed screen, not another command. A complete ambiguous pass stays
    /// ambiguous; an interrupted pass never becomes a certificate.
    #[cfg(test)]
    pub(crate) fn finish_probe_audit(&mut self, obs: &Value, deadline: Instant) {
        while !self.failed && !self.is_locked() && Instant::now() < deadline {
            if self.scan_state.is_none() &&
                ((self.history.is_empty() && self.candidates.len() > LARGE_REPLAY_BANK)
                || (self.replay_cursor == 0 && self.replay_pass_screens == self.replay_screens.len())) {
                break;
            }
            self.sync_verified(obs, deadline);
        }
    }

    fn filter_candidates_budgeted(
        &self,
        template: &Engine,
        cands: &[(u32, u8)],
        start_idx: usize,
        obs: &Value,
        deadline: Instant,
    ) -> (Vec<(u32, u8, Engine)>, usize, bool) {
        if start_idx >= cands.len() {
            return (Vec::new(), cands.len(), true);
        }
        let threads = 24usize.min(cands.len() - start_idx).max(1);
        let hist = &self.history;
        let hosted = self.online_auto_deck_hold();
        let cursor = AtomicU64::new(start_idx as u64);
        let end = cands.len() as u64;
        let block_sz = 32u64;

        let per_t: Vec<Vec<(u32, u8, Engine)>> = std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                let cur_ref = &cursor;
                handles.push(sc.spawn(move || {
                    let mut out = Vec::new();
                    loop {
                        if Instant::now() >= deadline {
                            break;
                        }
                        let lo = cur_ref.fetch_add(block_sz, Ordering::Relaxed);
                        if lo >= end {
                            break;
                        }
                        let hi = (lo + block_sz).min(end);
                        for idx in lo..hi {
                            let (sd, burn) = cands[idx as usize];
                            let Some(mut eng) = instantiate_seed_engine(template, sd, burn) else {
                                continue;
                            };
                            let mut ok = true;
                            for step in hist {
                                if !replay_step_resilient(&mut eng, step, hosted) {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok && engine_matches_obs(&eng, obs) {
                                out.push((sd, burn, eng));
                            }
                        }
                    }
                    out
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let mut all = Vec::new();
        for v in per_t {
            all.extend(v);
        }
        let next_pos = (cursor.load(Ordering::Relaxed) as usize).min(cands.len());
        (all, next_pos, next_pos >= cands.len())
    }

    /// Finalize locking onto `(sd, burn)`, preferring exact replayed `eng` when it matches `obs`
    /// and seamlessly re-anchoring onto `hydrated` + exact `known_deck_order` otherwise!
    fn commit_lock(
        &mut self,
        sd: u32,
        burn: u8,
        exact_eng: Option<Engine>,
        hydrated: &Engine,
        obs: &Value,
        obs_turn: i32,
        via: &str,
    ) {
        if self.expanded_opening || !self.replay_screens.is_empty() {
            self.retire_replay();
            return;
        }
        let obs_deck_ids = extract_pool_ids(obs, "deck");
        let (q_codes, q_len, post_rng) = build_post_t1_queue(
            sd,
            burn,
            self.deck_len,
            &self.deck_id_idx,
            &self.is_init_flags,
            self.has_any_init,
            self.draw_cnt,
        );
        let init_order: Vec<String> = (0..q_len)
            .map(|i| self.code_to_id[q_codes[i] as usize].clone())
            .collect();

        // Try exact replay if not already provided so we get exact `eng` + exact `rng` when simulator aligns!
        let replayed: Option<Engine> = exact_eng.or_else(|| {
            let tpl = self.template.as_ref()?;
            let mut eng = instantiate_seed_engine(tpl, sd, burn)?;
            for step in &self.history {
                if !replay_step_resilient(&mut eng, step, self.online_auto_deck_hold()) {
                    return None;
                }
            }
            Some(eng)
        });

        let obs_plays = obs.pointer("/num/plays").and_then(Value::as_i64).unwrap_or(-1) as i32;
        let (locked_eng, known_order, reanchored) = match replayed {
            Some(mut eng) if engine_matches_obs(&eng, obs) && eng.play_count == obs_plays => {
                // Exact piles + exact deck multiset + exact play_count + exact RNG!
                // Surgically sync minor score/stamina/block diffs in-place without destroying `eng`!
                let _ = patch_minor_stats_inplace(&mut eng, obs);
                let order: Vec<String> = eng
                    .pools
                    .deck
                    .iter()
                    .map(|&ch| eng.card(ch).id().to_owned())
                    .collect();
                (eng, order, false)
            }
            maybe_eng => {
                if let Some(ref e) = maybe_eng {
                    let eh: Vec<&str> = e.pools.hand.iter().map(|&c| e.card(c).id()).collect();
                    let oh = extract_pool_ids(obs, "hand");
                    eprintln!(
                        "  [seedlock] commit_reanchor T{obs_turn}: e(T{},sc={},st={},bl={},pl={},d={},g={},ho={},lo={}) vs obs(T{obs_turn},sc={},st={},bl={},pl={},d={},g={},ho={},lo={}) | eh={eh:?} vs oh={oh:?}",
                        e.turn, e.score_of(), e.stamina, e.block, e.play_count,
                        e.pools.deck.len(), e.pools.grave.len(), e.pools.hold.len(), e.pools.lost.len(),
                        obs.pointer("/num/score").and_then(Value::as_i64).unwrap_or(-1),
                        obs.pointer("/num/stamina").and_then(Value::as_i64).unwrap_or(-1),
                        obs.pointer("/num/block").and_then(Value::as_i64).unwrap_or(-1),
                        obs_plays,
                        obs_deck_ids.len(),
                        obs.get("grave").and_then(Value::as_array).map_or(0, Vec::len),
                        obs.get("hold").and_then(Value::as_array).map_or(0, Vec::len),
                        obs.get("lost").and_then(Value::as_array).map_or(0, Vec::len),
                    );
                } else {
                    eprintln!("  [seedlock] commit_reanchor T{obs_turn}: replay_err (hist_len={})", self.history.len());
                }
                // Self-healing re-anchor: start from `hydrated` (100% synced to `obs`) and inject exact deck order + rng!
                let (reconciled, _popped, unmatched) = reconcile_deck_order(&init_order, &obs_deck_ids);
                let mut re = hydrated.clone();
                if let Some(ref e) = maybe_eng {
                    re.rng = e.rng;
                } else {
                    re.rng = post_rng;
                }
                apply_deck_order(&mut re, &reconciled);
                let _ = unmatched;
                (re, reconciled, true)
            }
        };

        eprintln!(
            "  [seedlock] LOCKED on T{obs_turn} via {via} (seed={sd}, burn={burn}, T1_scan={:.0}ms, deck_rem={}, reanchor={reanchored})",
            self.scan_ms,
            known_order.len(),
        );
        self.locked_seed = Some(sd);
        self.locked_burn = Some(burn);
        self.cycle_base_rng = post_rng;
        self.exact_grave_order = locked_eng
            .pools
            .grave
            .iter()
            .map(|&ch| locked_eng.card(ch).id().to_owned())
            .collect();
        self.locked_engine = Some(locked_eng);
        self.known_deck_order = known_order;
        self.deck_order_valid = true;
        self.last_obs_deck_len = obs_deck_ids.len();
        self.prev_obs_hand_ids = extract_pool_ids(obs, "hand");
        self.lock_turn = Some(obs_turn);
        if reanchored {
            self.reanchor_count += 1;
        }
        // Retain remaining Turn-1/2 candidates briefly so if a premature T2 false-lock contradicts T3 hand,
        // we immediately recover the true seed!
        self.backup_candidates = self
            .candidates
            .iter()
            .copied()
            .filter(|&(s, b)| !(s == sd && b == burn))
            .collect();
        self.candidates.clear();
        self.reshuffle_cands.clear();
        self.plan = CachedPlan::default();
    }

    /// Synchronize with the latest non-select `obs` and its shadow-hydrated `Engine`.
    pub fn sync_obs(
        &mut self,
        idx: &BenchMasterIndex,
        obs: &Value,
        loadout: &Value,
        hydrated: &Engine,
        scan_slice_ms: Option<u64>,
    ) {
        if self.failed {
            return;
        }
        let deadline = Instant::now() + Duration::from_millis(scan_slice_ms.unwrap_or(STEP_SCAN_CAP_MS).min(STEP_SCAN_CAP_MS));
        let obs_turn = obs.pointer("/exam/turn").and_then(Value::as_i64).unwrap_or(1) as i32;
        let obs_hold_faces = extract_pool_faces(obs, "hold");

        // Finalize any pending action that has now completed (since `obs` is non-select!)
        if let Some((act, sels)) = self.pending_action.take() {
            let revealed_hold = if sels.is_empty() {
                diff_added_faces(&self.prev_obs_hold_faces, &obs_hold_faces)
            } else {
                Vec::new()
            };
            let step = HistoryStep { action: act, selects: sels, revealed_hold };
            if let Some(missing) = self.locked_missing_prompt.take() {
                if let Some(mut pre) = self.locked_pre_select.take() {
                    let hosted = self.online_auto_deck_hold();
                    let resolved = if let Some(n) = hosted.filter(|_| step.selects.is_empty()) {
                        let issued = self.plan.issued.as_mut().filter(|c| c.action == act)
                            .map(|c| std::mem::take(&mut c.selects));
                        let single_index = issued.as_deref().and_then(|p| match p {
                            [pick] => match pick.as_slice() { [i] => Some(*i), _ => None }, _ => None,
                        });
                        match engine_core::search::replay_hosted_command(&mut pre, act, n, issued) {
                            Ok(facts) => {
                                let extended = facts.ranked_hold || facts.prompts > 1;
                                let verified = scan_slice_ms.is_some() && !self.replay_screens.is_empty() && self.reanchor_count == 0
                                    && self.locked_seed.zip(self.locked_burn).is_some();
                                let aligned = facts.matched_issued && (!extended || verified);
                                Some((pre, aligned, if extended && aligned { facts.prompts } else { 0 }))
                            }
                            Err(_) if !self.replay_screens.is_empty() => {
                                let cap = Instant::now() + CACHE_REPLAY_SLICE;
                                let until = if scan_slice_ms == Some(0) && single_index.is_some() && !self.plan.commands.is_empty() {
                                    cap
                                } else { deadline.min(cap) };
                                self.locked_engine.as_ref().and_then(|p| resolve_past_select(p, act, &missing, obs, until))
                                    .map(|(board, i)| (board, single_index == Some(i), 0))
                            }
                            Err(_) => None,
                        }
                    } else { replay_step_resilient(&mut pre, &step, hosted).then_some((pre, false, 0)) };
                    if let Some((pre, aligned, silent_prompts)) = resolved {
                        // The independent answers consumed the issued command, not
                        // its suffix or its price. Wire history still has no Select.
                        if aligned {
                            self.plan.silent_suffix_prompts = silent_prompts;
                            self.plan.invalidate_price();
                            self.plan.expected_sig = Some(engine_state_sig(&pre));
                        } else if hosted.is_some() || self.plan.expected_sig.as_deref() != Some(engine_state_sig(&pre).as_str()) {
                            self.plan = CachedPlan::default();
                        }
                        self.locked_engine = Some(pre);
                    } else if !self.replay_screens.is_empty() {
                        self.retire_replay();
                        return;
                    }
                }
            } else {
                self.locked_pre_select = None;
            }
            self.finish_command(step);
        }
        self.prev_obs_hold_faces = obs_hold_faces;
        if !self.initialized {
            self.setup_turn1_scan(idx, obs, loadout);
            if self.failed {
                return;
            }
        }
        if scan_slice_ms.is_some() || self.expanded_opening || !self.replay_screens.is_empty() {
            self.sync_verified(obs, deadline);
            return;
        }
        let obs_hand_ids = extract_pool_ids(obs, "hand");
        let obs_deck_ids = extract_pool_ids(obs, "deck");
        let obs_grave_ids = extract_pool_ids(obs, "grave");
        let obs_deck_len = obs_deck_ids.len();
        let obs_grave_len = obs_grave_ids.len();
        if self.history.is_empty() {
            self.prev_obs_hand_ids.clone_from(&obs_hand_ids);
            self.exact_grave_order.clone_from(&obs_grave_ids);
        }
        // True `grave -> deck` reshuffle ONLY occurs when deck grows AND grave shrinks!
        let reshuffled_now = obs_deck_len > self.last_obs_deck_len
            && self.last_obs_grave_len >= 1
            && obs_grave_len < self.last_obs_grave_len;
        if reshuffled_now {
            self.reshuffled_seen = true;
        }

        // If we are resolving a multi-hit post-reshuffle `k`-offset candidate pool, narrow it now!
        if !self.reshuffle_cands.is_empty() && self.locked_engine.is_none() {
            let plays = obs.pointer("/num/plays").and_then(Value::as_i64).unwrap_or(0);
            let mut next_rc = Vec::new();
            for (cand_deck, post_rng) in &self.reshuffle_cands {
                let (reconciled, popped, unmatched) = reconcile_deck_order(cand_deck, &obs_deck_ids);
                if unmatched > 1 {
                    continue;
                }
                if plays == 0 && !obs_hand_ids.is_empty() && popped.len() >= obs_hand_ids.len() {
                    let start = popped.len() - obs_hand_ids.len();
                    if popped[start..] != obs_hand_ids[..] {
                        continue;
                    }
                }
                next_rc.push((reconciled, *post_rng));
            }
            self.last_obs_deck_len = obs_deck_len;
            self.last_obs_grave_len = obs_grave_len;
            update_exact_grave_order(&mut self.exact_grave_order, &obs_grave_ids, &self.prev_obs_hand_ids);
            self.prev_obs_hand_ids = obs_hand_ids;
            if next_rc.len() == 1 {
                let (rem_deck, post_rng) = next_rc.into_iter().next().unwrap();
                eprintln!(
                    "  [seedlock] RESHUFFLE RE-LOCKED on T{obs_turn} (2-turn confirm, deck_rem={})",
                    rem_deck.len(),
                );
                let mut re = hydrated.clone();
                re.rng = post_rng;
                apply_deck_order(&mut re, &rem_deck);
                self.known_deck_order = rem_deck;
                self.cycle_base_rng = post_rng;
                self.deck_order_valid = true;
                self.locked_engine = Some(re);
                self.reshuffle_cands.clear();
                self.plan = CachedPlan::default();
                self.reanchor_count += 1;
            } else if next_rc.is_empty() {
                self.reshuffle_cands.clear();
                self.failed = true;
            } else {
                self.reshuffle_cands = next_rc;
            }
            return;
        }

        // Finish (or advance within 2.2s budget) the resumable Turn-1 full-2^32 scan
        if self.scan_state.is_some() {
            let done = self.advance_turn1_scan(deadline);
            if !done {
                self.last_obs_deck_len = obs_deck_len;
                self.last_obs_grave_len = obs_grave_len;
                update_exact_grave_order(&mut self.exact_grave_order, &obs_grave_ids, &self.prev_obs_hand_ids);
                self.prev_obs_hand_ids = obs_hand_ids;
                return;
            }
            if self.candidates.is_empty() {
                eprintln!(
                    "  [seedlock] fallback (0 T1 fast-scan hits in {:.0}ms)",
                    self.scan_ms
                );
                self.failed = true;
                return;
            }
            if self.candidates.len() == 1 {
                let (sd, burn) = self.candidates[0];
                self.commit_lock(sd, burn, None, hydrated, obs, obs_turn, "T1-unique");
                self.last_filter_sig = obs_hand_sig(obs);
                self.last_obs_grave_len = obs_grave_len;
                return;
            }
            // If small enough AND budget remains on T1, try exact opening check (incl. support-card upgrade rng!)
            if obs_turn == 1 && self.candidates.len() <= 2500 && Instant::now() < deadline {
                if let Some(template) = self.template.clone() {
                    let (exact, _, finished) = self.filter_candidates_budgeted(
                        &template,
                        &self.candidates,
                        0,
                        obs,
                        deadline,
                    );
                    if finished && !exact.is_empty() {
                        // Prefer exact upgrade-count match (e.g. T1 support-card upgrades can lock on T1 Step 0!),
                        // falling back cleanly to ID-only exact matches if none match `u`.
                        let exact_u: Vec<(u32, u8, Engine)> = exact
                            .iter()
                            .filter(|(_, _, eng)| hand_upgrades_match_obs(eng, obs))
                            .cloned()
                            .collect();
                        let chosen = if !exact_u.is_empty() { exact_u } else { exact };
                        if chosen.len() == 1 {
                            let (sd, burn, eng) = chosen.into_iter().next().unwrap();
                            self.commit_lock(sd, burn, Some(eng), hydrated, obs, obs_turn, "T1-exact");
                            self.last_filter_sig = obs_hand_sig(obs);
                            self.last_obs_deck_len = obs_deck_len;
                            self.last_obs_grave_len = obs_grave_len;
                            self.prev_obs_hand_ids = obs_hand_ids;
                            return;
                        } else {
                            self.candidates = chosen.into_iter().map(|(sd, b, _)| (sd, b)).collect();
                        }
                    }
                }
                self.last_filter_sig = obs_hand_sig(obs);
                self.last_obs_deck_len = obs_deck_len;
                self.last_obs_grave_len = obs_grave_len;
                self.prev_obs_hand_ids = obs_hand_ids;
                return;
            }
            if obs_turn == 1 {
                self.last_filter_sig = obs_hand_sig(obs);
                self.last_obs_deck_len = obs_deck_len;
                self.last_obs_grave_len = obs_grave_len;
                self.prev_obs_hand_ids = obs_hand_ids;
                return;
            }
        }

        // Already locked: verify or self-heal re-anchor to `hydrated` while keeping exact deck order!
        let prev_deck_len = self.last_obs_deck_len;
        if self.locked_engine.is_some() {
            let obs_plays = obs.pointer("/num/plays").and_then(Value::as_i64).unwrap_or(-1) as i32;
            self.last_obs_deck_len = obs_deck_len;
            self.last_obs_grave_len = obs_grave_len;

            // Fast path 1: 100% exact match OR pile/deck/play_count-exact (even if 2 hand cards swapped slots
            // or minor score/stamina/block differed by a few points)!
            // Surgical in-place patch keeps `eng.rng`, `eng.pools.deck/grave`, `items`, and `support_cards` 100% intact!
            let pile_exact = {
                let eng = self.locked_engine.as_ref().unwrap();
                engine_matches_obs_inner(eng, obs, true) && eng.play_count == obs_plays
            };
            if pile_exact {
                let eng = self.locked_engine.as_mut().unwrap();
                let strict_ok = engine_matches_obs_strict(eng, obs);
                if !strict_ok {
                    let hand_swapped = align_hand_order_inplace(eng, &obs_hand_ids);
                    let res_changed = patch_minor_stats_inplace(eng, obs);
                    if hand_swapped || res_changed {
                        self.plan = CachedPlan::default();
                    } else if let Some(ref mut exp) = self.plan.expected_sig {
                        // A correction changes the value of the suffix. Keep it as a candidate,
                        // but reprice it before trusting its terminal score or proof.
                        self.plan.searched_turn = None;
                        self.plan.proven_optimal = false;
                        *exp = engine_state_sig(eng);
                    }
                }
                self.known_deck_order = eng
                    .pools
                    .deck
                    .iter()
                    .map(|&ch| eng.card(ch).id().to_owned())
                    .collect();
                self.exact_grave_order = eng
                    .pools
                    .grave
                    .iter()
                    .map(|&ch| eng.card(ch).id().to_owned())
                    .collect();
                if reshuffled_now {
                    self.cycle_base_rng = eng.rng;
                }
                self.prev_obs_hand_ids = obs_hand_ids;
                self.deck_order_valid = true;
                return;
            }

            // False-lock auto-recovery: if on a fresh pre-reshuffle turn start (`plays == 0`, `!reshuffled_now`)
            // our locked hand contradicts `obs.hand` (<= 1 overlapping card out of >= 3) and we still hold
            // `backup_candidates`, drop the false lock and immediately re-filter `backup_candidates` on this `obs`!
            if !reshuffled_now
                && !self.reshuffled_seen
                && obs_plays == 0
                && obs_hand_ids.len() >= 3
                && !self.backup_candidates.is_empty()
            {
                let eng = self.locked_engine.as_ref().unwrap();
                let mut eng_cnt: HashMap<&str, usize> = HashMap::new();
                for &ch in &eng.pools.hand {
                    *eng_cnt.entry(eng.card(ch).id()).or_insert(0) += 1;
                }
                let mut overlap = 0usize;
                for oid in &obs_hand_ids {
                    if let Some(c) = eng_cnt.get_mut(oid.as_str()) {
                        if *c > 0 {
                            *c -= 1;
                            overlap += 1;
                        }
                    }
                }
                if overlap * 2 < obs_hand_ids.len() {
                    eprintln!(
                        "  [seedlock] false-lock detected on T{obs_turn} (overlap={overlap}/{}); recovering from {} backup cands",
                        obs_hand_ids.len(),
                        self.backup_candidates.len(),
                    );
                    self.locked_engine = None;
                    self.locked_seed = None;
                    self.locked_burn = None;
                    self.lock_turn = None;
                    self.reanchor_count = 0;
                    self.deck_order_valid = false;
                    self.plan = CachedPlan::default();
                    self.candidates = std::mem::take(&mut self.backup_candidates);
                    self.last_obs_deck_len = prev_deck_len;
                    self.last_filter_sig.clear();
                    // Fall through cleanly to the unlocked candidate-filtering section below!
                }
            }
        }
        if let Some(ref eng) = self.locked_engine {
            let prev_rng = eng.rng;

            // Minor divergence (e.g., online H.I.F item/upgrade/enchant diff):
            // Reconcile `known_deck_order` and self-heal re-anchor onto `hydrated`!
            if reshuffled_now {
                let eng_deck_ids: Vec<String> = eng
                    .pools
                    .deck
                    .iter()
                    .map(|&ch| eng.card(ch).id().to_owned())
                    .collect();
                if same_multiset(&eng_deck_ids, &obs_deck_ids) {
                    self.known_deck_order = eng_deck_ids;
                    self.cycle_base_rng = prev_rng;
                    self.exact_grave_order = obs_grave_ids.clone();
                    self.deck_order_valid = true;
                } else {
                    // 40-microsecond Post-Reshuffle `k`-offset Re-Lock (`k in 0..=500`)!
                    let r_prev = prev_deck_len.min(self.known_deck_order.len()).min(obs_hand_ids.len());
                    let r_match = r_prev == 0 || self.known_deck_order[..r_prev] == obs_hand_ids[..r_prev];
                    let drawn_new: &[String] = if r_match && r_prev < obs_hand_ids.len() {
                        &obs_hand_ids[r_prev..]
                    } else {
                        &obs_hand_ids[..]
                    };
                    // Build target multiset = obs_deck_ids U drawn_new, ordered by `exact_grave_order` + `prev_obs_hand_ids`!
                    let mut target_pool = obs_deck_ids.clone();
                    target_pool.extend_from_slice(drawn_new);
                    let mut pre_grave = self.exact_grave_order.clone();
                    update_exact_grave_order(&mut pre_grave, &target_pool, &self.prev_obs_hand_ids);
                    let mut hits = scan_reshuffle_k_offset(
                        self.cycle_base_rng,
                        &pre_grave,
                        drawn_new,
                        &obs_deck_ids,
                        800,
                    );
                    if hits.is_empty() {
                        // Also try `prev_rng` (in case `cycle_base_rng` is >800 behind)
                        hits = scan_reshuffle_k_offset(
                            prev_rng,
                            &pre_grave,
                            drawn_new,
                            &obs_deck_ids,
                            300,
                        );
                    }
                    if hits.len() == 1 {
                        let (rem_deck, post_rng, k) = hits.into_iter().next().unwrap();
                        eprintln!(
                            "  [seedlock] RESHUFFLE RE-LOCKED on T{obs_turn} (k={k}, deck_rem={})",
                            rem_deck.len(),
                        );
                        self.known_deck_order = rem_deck;
                        self.cycle_base_rng = post_rng;
                        self.exact_grave_order = obs_grave_ids;
                        self.deck_order_valid = true;
                        let mut re = hydrated.clone();
                        re.rng = post_rng;
                        apply_deck_order(&mut re, &self.known_deck_order);
                        self.locked_engine = Some(re);
                        self.plan = CachedPlan::default();
                        self.reanchor_count += 1;
                        self.prev_obs_hand_ids = obs_hand_ids;
                        return;
                    } else if hits.len() > 1 && hits.len() <= 256 {
                        eprintln!(
                            "  [seedlock] reshuffle ambiguous on T{obs_turn} ({} k-hits; confirming next turn)",
                            hits.len(),
                        );
                        self.reshuffle_cands = hits.into_iter().map(|(d, r, _)| (d, r)).collect();
                        self.locked_engine = None;
                        self.deck_order_valid = false;
                        self.exact_grave_order = obs_grave_ids;
                        self.prev_obs_hand_ids = obs_hand_ids;
                        self.plan = CachedPlan::default();
                        return;
                    } else {
                        // Reshuffle occurred after grave/RNG drift — cleanly switch to `nn-hybrid`!
                        eprintln!(
                            "  [seedlock] post-reshuffle drift on T{obs_turn} (held lock T{}..T{}, reanchors={}) -> switching to nn-hybrid",
                            self.lock_turn.unwrap_or(obs_turn),
                            obs_turn - 1,
                            self.reanchor_count,
                        );
                        self.locked_engine = None;
                        self.locked_seed = None;
                        self.deck_order_valid = false;
                        self.plan = CachedPlan::default();
                        self.failed = true;
                        return;
                    }
                }
            } else if self.deck_order_valid {
                let (reconciled, _popped, unmatched) =
                    reconcile_deck_order(&self.known_deck_order, &obs_deck_ids);
                if unmatched <= 3 {
                    self.known_deck_order = reconciled;
                    update_exact_grave_order(&mut self.exact_grave_order, &obs_grave_ids, &self.prev_obs_hand_ids);
                } else {
                    eprintln!(
                        "  [seedlock] deck order diverged on T{obs_turn} (unmatched={unmatched}, reanchors={}) -> switching to nn-hybrid",
                        self.reanchor_count,
                    );
                    self.locked_engine = None;
                    self.locked_seed = None;
                    self.deck_order_valid = false;
                    self.plan = CachedPlan::default();
                    self.failed = true;
                    return;
                }
            }

            self.prev_obs_hand_ids = obs_hand_ids;
            if self.deck_order_valid {
                if self.reanchor_count < 2 {
                    let eh: Vec<&str> = eng.pools.hand.iter().map(|&c| eng.card(c).id()).collect();
                    eprintln!(
                        "  [seedlock] reanchor#{} T{obs_turn}: e(sc={},st={},bl={},pl={},d={},g={},ho={},lo={}) vs obs(sc={},st={},bl={},pl={},d={},g={},ho={},lo={}) | eh={eh:?} vs oh={:?}",
                        self.reanchor_count + 1,
                        eng.score_of(), eng.stamina, eng.block, eng.play_count,
                        eng.pools.deck.len(), eng.pools.grave.len(), eng.pools.hold.len(), eng.pools.lost.len(),
                        obs.pointer("/num/score").and_then(Value::as_i64).unwrap_or(-1),
                        obs.pointer("/num/stamina").and_then(Value::as_i64).unwrap_or(-1),
                        obs.pointer("/num/block").and_then(Value::as_i64).unwrap_or(-1),
                        obs.pointer("/num/plays").and_then(Value::as_i64).unwrap_or(-1),
                        obs_deck_len,
                        obs_grave_len,
                        obs.get("hold").and_then(Value::as_array).map_or(0, Vec::len),
                        obs.get("lost").and_then(Value::as_array).map_or(0, Vec::len),
                        self.prev_obs_hand_ids,
                    );
                }
                let mut re = hydrated.clone();
                re.rng = prev_rng;
                apply_deck_order(&mut re, &self.known_deck_order);
                self.locked_engine = Some(re);
                self.plan = CachedPlan::default();
                self.reanchor_count += 1;
            }
            return;
        }

        // Not yet locked: filter surviving candidates!
        let sig = obs_hand_sig(obs);
        let prev_deck_len = self.last_obs_deck_len;
        self.last_obs_deck_len = obs_deck_len;
        self.last_obs_grave_len = obs_grave_len;
        update_exact_grave_order(&mut self.exact_grave_order, &obs_grave_ids, &self.prev_obs_hand_ids);
        self.prev_obs_hand_ids = obs_hand_ids;
        if sig == self.last_filter_sig {
            return;
        }
        let Some(template) = self.template.clone() else {
            self.failed = true;
            return;
        };

        let init_q_len = self.deck_len.saturating_sub(self.draw_cnt);
        let deck_shrank = obs_deck_len < init_q_len;
        if obs_turn == 1 && !deck_shrank && self.candidates.len() > 2500 {
            return;
        }

        // Tier 1: Ultra-fast (<1ms) simulator-agnostic Draw-Stream & Remaining-Deck filter!
        // Note: `strict = true` assumes every removed deck card was popped contiguously from the top
        // of `Q`. If any mid-deck search/hold occurred (e.g. `revealed_hold`, `selects`, or `obs.hold`
        // non-empty), `strict = true` would falsely keep only wrong seeds that happened to have the
        // held card at `Q[0]` and discard the true seed — so skip straight to `relaxed`!
        let allow_strict_stream = self.prev_obs_hold_faces.is_empty()
            && self.history.iter().all(|h| h.revealed_hold.is_empty() && h.selects.is_empty());
        let mut work_cands = self.candidates.clone();
        if !self.reshuffled_seen && deck_shrank {
            let strict_hits = if allow_strict_stream {
                filter_candidates_draw_stream(
                    self.deck_len,
                    &self.deck_id_idx,
                    &self.is_init_flags,
                    self.has_any_init,
                    self.draw_cnt,
                    &self.id_map,
                    &work_cands,
                    obs,
                    prev_deck_len,
                    true,
                )
            } else {
                Vec::new()
            };
            if !strict_hits.is_empty() {
                work_cands = strict_hits;
            } else {
                let relaxed_hits = filter_candidates_draw_stream(
                    self.deck_len,
                    &self.deck_id_idx,
                    &self.is_init_flags,
                    self.has_any_init,
                    self.draw_cnt,
                    &self.id_map,
                    &work_cands,
                    obs,
                    prev_deck_len,
                    false,
                );
                if !relaxed_hits.is_empty() {
                    work_cands = relaxed_hits;
                }
            }
        }

        if work_cands.len() == 1 {
            let (sd, burn) = work_cands[0];
            // Priority guard: verify if `(sd, burn)` passes exact replay; if NOT and the pre-stream
            // candidate pool is small (<=800), check exact replay across `self.candidates` first so
            // an exact local match ALWAYS beats a spurious cross-burn draw-stream hit!
            let mut exact_hit = None;
            if let Some(mut eng) = instantiate_seed_engine(&template, sd, burn) {
                let mut ok = true;
                for step in &self.history {
                    if !replay_step_resilient(&mut eng, step, self.online_auto_deck_hold()) {
                        ok = false;
                        break;
                    }
                }
                if ok && engine_matches_obs(&eng, obs) {
                    exact_hit = Some(eng);
                }
            }
            if exact_hit.is_some() {
                self.commit_lock(sd, burn, exact_hit, hydrated, obs, obs_turn, "draw-stream");
                self.last_filter_sig = sig;
                return;
            }
            if self.candidates.len() > 1 && self.candidates.len() <= 800 && Instant::now() < deadline {
                let (exact, _, finished) = self.filter_candidates_budgeted(
                    &template,
                    &self.candidates,
                    0,
                    obs,
                    deadline,
                );
                if finished && exact.len() == 1 {
                    let (esd, eburn, eeng) = exact.into_iter().next().unwrap();
                    self.commit_lock(esd, eburn, Some(eeng), hydrated, obs, obs_turn, "exact-replay");
                    self.last_filter_sig = sig;
                    return;
                }
            }
            self.commit_lock(sd, burn, None, hydrated, obs, obs_turn, "draw-stream");
            self.last_filter_sig = sig;
            return;
        }

        // Tier 2: Budgeted exact Engine replay to break any remaining tie (only if pool <= 2500)!
        if work_cands.len() <= 2500 && Instant::now() < deadline {
            let (exact, next_idx, finished) = self.filter_candidates_budgeted(
                &template,
                &work_cands,
                0,
                obs,
                deadline,
            );
            if !finished {
                let mut next_cands: Vec<(u32, u8)> =
                    exact.into_iter().map(|(sd, b, _)| (sd, b)).collect();
                next_cands.extend_from_slice(&work_cands[next_idx..]);
                self.candidates = next_cands;
                return;
            }
            self.last_filter_sig = sig;
            if !exact.is_empty() {
                let exact_u: Vec<(u32, u8, Engine)> = exact
                    .iter()
                    .filter(|(_, _, eng)| hand_upgrades_match_obs(eng, obs))
                    .cloned()
                    .collect();
                let chosen = if !exact_u.is_empty() { exact_u } else { exact };
                if chosen.len() == 1 {
                    let (sd, burn, eng) = chosen.into_iter().next().unwrap();
                    self.commit_lock(sd, burn, Some(eng), hydrated, obs, obs_turn, "exact-replay");
                    return;
                }
                self.candidates = chosen.into_iter().map(|(sd, b, _)| (sd, b)).collect();
                return;
            } else if !self.reshuffled_seen && work_cands.len() < self.candidates.len() {
                // Exact replay returned 0 (online H.I.F simulator divergence!), but Draw-Stream
                // STILL narrowed the pool cleanly — keep `work_cands` and lock on the next turn!
                self.candidates = work_cands;
                return;
            } else if !self.reshuffled_seen && obs_turn <= 6 && !work_cands.is_empty() {
                // Keep surviving candidates until next draw narrows via Draw-Stream!
                self.candidates = work_cands;
                return;
            } else {
                eprintln!(
                    "  [seedlock] fallback (0 matches after T{obs_turn} filter; had {} cands, stream={})",
                    self.candidates.len(),
                    work_cands.len(),
                );
                self.failed = true;
                self.candidates.clear();
                return;
            }
        }

        // Pool still > 2500 (e.g. tiny turn-1 draw): keep narrowed `work_cands` for next turn!
        self.candidates = work_cands;
        self.last_filter_sig = sig;
    }

    /// Record every chosen action (normal or select) so history and locked_engine stay 100% in sync.
    pub fn record_action(&mut self, obs: &Value, action: &Value) {
        if self.failed {
            return;
        }
        let op = action.get(0).and_then(Value::as_str).unwrap_or("");
        if op == "select" {
            let picks: Vec<usize> = action
                .get(1)
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect())
                .unwrap_or_default();
            if let Some((act_code, ref mut sels)) = self.pending_action {
                sels.push(picks);
                if let Some(ref pre) = self.locked_pre_select {
                    let mut trial = pre.clone();
                    match trial.step_with_selects(act_code, sels.clone()) {
                        Ok(()) => {
                            self.locked_engine = Some(trial);
                            self.locked_missing_prompt = None;
                        }
                        Err(msg) if msg.starts_with("SELECT_REQUIRED ") => {
                            self.locked_missing_prompt = Some(msg);
                        }
                        Err(_) if !self.replay_screens.is_empty() => self.retire_replay(),
                        Err(_) => {}
                    }
                }
            } else if !self.replay_screens.is_empty() {
                self.retire_replay();
            }
            return;
        }
        if let Some((prev_act, prev_sels)) = self.pending_action.take() {
            self.finish_command(HistoryStep { action: prev_act, selects: prev_sels, revealed_hold: Vec::new() });
            self.locked_pre_select = None;
            self.locked_missing_prompt = None;
        }
        let code = if let Some(ref eng) = self.locked_engine {
            obs_action_to_engine_code(eng, obs, action)
        } else if let Some(ref tpl) = self.template {
            if op == "drink" {
                action.get(1).and_then(Value::as_u64).and_then(|slot| {
                    replay_drink_slot(obs.get("drinks")?.as_array()?, slot as usize,
                        tpl.drinks.iter().enumerate().map(|(di,d)| {
                            let code = -2 - di as i32;
                            let spent = self.history.iter().filter(|s| s.action == code).count() as i32;
                            (d.id(), d.uses - spent)
                        }))
                })
            } else {
                obs_action_to_engine_code(tpl, obs, action)
            }
        } else {
            None
        };
        if let Some(c) = code {
            self.pending_action = Some((c, Vec::new()));
            if let Some(base) = self.locked_engine.clone() {
                self.locked_pre_select = Some(base.clone());
                let mut trial = base;
                match trial.step_with_selects(c, Vec::new()) {
                    Ok(()) => {
                        self.locked_engine = Some(trial);
                        self.locked_missing_prompt = None;
                    }
                    Err(msg) if msg.starts_with("SELECT_REQUIRED ") => {
                        // Server may either emit a `select` prompt next OR auto-resolve it
                        // (e.g. `pdrink_03-2-007` DeckGrave hold). Defer until next `obs`!
                        self.locked_missing_prompt = Some(msg);
                    }
                    Err(_) if !self.replay_screens.is_empty() => self.retire_replay(),
                    Err(_) => {
                        self.locked_missing_prompt = None;
                    }
                }
            }
        } else if !self.replay_screens.is_empty() {
            self.retire_replay();
        }
    }

    /// Reconcile the public root with the cached continuation before paying for a new solve.
    pub(crate) fn decide_locked_action(
        &mut self,
        obs: &Value,
        legal: &[Value],
        budget_ms: u64,
        cfg: &crate::policy::PimcConfig,
        rng_seed: u32,
        nn: Option<&engine_core::search::NnGuidance<'_>>,
    ) -> Option<LockedDecision> {
        let fast = cfg.mode == "seedlock-fast";
        let (threads, level, inner_iter) = (cfg.threads, cfg.level, cfg.inner_iter);
        let eng = self.locked_engine.as_ref()?;
        let cache_only = fast && budget_ms == 0;
        if cache_only && self.plan.commands.is_empty() && self.witness_line.is_none() { return None; }
        let cur_sig = engine_state_sig(eng);

        if self.plan.expected_sig.as_deref() != Some(cur_sig.as_str()) {
            self.plan = CachedPlan::default();
        }

        // Paid challenges already replay the incumbent from the current board.
        // On a budget screen buy at most one terminal replay, and only for an
        // issued, consumed suffix from the authenticated (never reanchored) path.
        let mut repriced = false;
        if cache_only && self.plan.searched_turn.is_none() && !self.plan.commands.is_empty() {
            let until = Instant::now() + CACHE_REPLAY_SLICE;
            let eligible = self.locked_seed.zip(self.locked_burn).is_some() && !self.replay_screens.is_empty()
                && self.reanchor_count == 0 && !self.failed && self.pending_action.is_none() && self.plan.issued.is_none()
                && self.plan.commands_at_search > self.plan.commands.len()
                && self.plan.commands.front().and_then(|c| locked_code_to_obs_action(eng, c.action, obs, legal)).is_some()
                && ReplayScreen::read(obs).is_some_and(|s| s.matches(eng));
            let hosted = self.online_auto_deck_hold();
            let Some(score) = eligible.then(|| engine_core::search::route::replay_route_score_before(
                eng, self.plan.commands.make_contiguous(), hosted, until)).flatten() else {
                self.plan = CachedPlan::default();
                return None;
            };
            self.plan.best_score = score;
            self.plan.proven_optimal = false;
            self.plan.searched_turn = Some(eng.turn);
            repriced = true;
        }

        // Certification transfers no witness *price*. A matching key may donate
        // its remaining commands after replay on the current, gauge-synced board.
        let mut promoted = false;
        if fast && self.plan.commands.is_empty() {
            if let Some((key, line)) = self.witness_line.take() {
                if self.locked_seed.zip(self.locked_burn) == Some(key) && line.as_slice().first()
                    .and_then(|c| locked_code_to_obs_action(eng, c.action, obs, legal)).is_some() {
                    let hosted = self.online_auto_deck_hold();
                    let score = if cache_only {
                        engine_core::search::route::replay_route_score_before(eng, line.as_slice(), hosted, Instant::now() + CACHE_REPLAY_SLICE)
                    } else {
                        engine_core::search::route::replay_route_score(eng, line.as_slice(), hosted)
                    };
                    if let Some(score) = score {
                        self.plan.best_score = score;
                        self.plan.proven_optimal = false;
                        self.plan.searched_turn = Some(eng.turn);
                        self.plan.commands_at_search = line.len();
                        self.plan.commands = line.collect();
                        promoted = true;
                    }
                }
            }
        }
        let cache_valid_pre = promoted || self
            .plan
            .commands
            .front()
            .and_then(|c| locked_code_to_obs_action(eng, c.action, obs, legal))
            .is_some();

        let same_turn = !promoted && cache_valid_pre && self.plan.searched_turn == Some(eng.turn);
        // Never blindly execute an irreversible early drink (`rem >= 4`) at 1ms from an older
        // same-turn plan: run a crisp ~1.2s Dual-Island challenge where Island 1 bans the drink
        // and searches deferred-drink lines, directly preventing Turn-2 drink-burn collapses!
        let next_is_early_drink = fast && same_turn && !self.plan.proven_optimal
            && self.plan.commands.front().is_some_and(|c| c.action < -1)
            && (eng.limit_turn - eng.turn) >= 4
            && legal.len() >= 2
            && budget_ms >= 900;
        // On a locked deterministic board, the cached route already planned every intra-turn
        // card, drink, and Select! Reusing intra-turn steps at 0ms saves 3-6s per game so we
        // can invest deep Level-3/Level-4 stabilized NRPA at First Lock and each new Turn Start.
        let reuse = cache_valid_pre && (self.plan.proven_optimal || (fast && same_turn && !next_is_early_drink)
            || (cache_only && self.plan.searched_turn.is_some()));
        if cache_only && !reuse { return None; }
        let silent_suffix_prompts = if cache_valid_pre && !promoted { self.plan.silent_suffix_prompts } else { 0 };
        self.plan.silent_suffix_prompts = 0;
        let rollouts = if reuse {
            0u64
        } else {
            let root_codes = public_root_codes(eng, obs, legal);
            if root_codes.is_empty() { return None; }
            if fast {
                let auto_hold = self.online_auto_deck_hold();
                let incumbent = if cache_valid_pre { self.plan.commands.make_contiguous() } else { &mut [] };
                let rem_turns = (eng.limit_turn - eng.turn).max(0) as u64;
                // Dynamic episode-full budget allocator (strictly bounded by `budget_ms` from
                // `fast_deadline`): unlocks 7.5s First Lock and up to 3.2s mid-game macro turns
                // on 9-turn mid1 exams (and fast-RTT finals) while staying strictly < 30s Hosted!
                let scale = cfg.budget_ms.clamp(100, 1000);
                let first_lock_cap = if cfg.step_cap_ms > 0 {
                    cfg.step_cap_ms.min(7500)
                } else if self.online_hosted {
                    3500
                } else {
                    7500
                };
                let slice = if (!cache_valid_pre || promoted) && !self.first_lock_spent {
                    // First Lock (cold start or newly promoted witness): deep 7.5s Dual-Island
                    // search with dynamic root-exclusion & deep L3/L4 (auto-clamped to 3.2s under step=5s)!
                    self.first_lock_spent = true;
                    budget_ms.min(scale.saturating_mul(15).clamp(1500, first_lock_cap))
                } else if next_is_early_drink {
                    // Crisp 1.2s Dual-Island challenge before committing an irreversible early drink
                    budget_ms.min(scale.saturating_mul(24).saturating_div(10).clamp(900, 1300))
                } else if !cache_valid_pre {
                    // Mid-game replan after reanchor/cache miss: crisp 2.2s recovery slice so we
                    // never burn a second First Lock and starve the rest of the exam.
                    budget_ms.min(scale.saturating_mul(44).saturating_div(10).clamp(1000, 2200))
                } else if rem_turns <= 2 {
                    // Exact 3-turn tail DFS: prove optimality so all remaining steps cost 0ms!
                    // Cap at 1800ms on rem==2 so rem==1 still retains >=500ms if not exhausted.
                    let cap = if rem_turns == 2 { 1800 } else { 2000 };
                    budget_ms.min(scale.saturating_mul(4).clamp(800, cap))
                } else if rem_turns == 3 {
                    // Pre-tail: 1100ms zero-alloc exact 4-turn DFS probe + deep Dual-Island polish
                    budget_ms.min(scale.saturating_mul(48).saturating_div(10).clamp(800, 2400))
                } else {
                    // Let `fast_deadline` dynamically pace remaining episode compute room across
                    // remaining pre-tail turns (up to 3.2s on T2-T5, 2.4s on T6+)!
                    let cap = if eng.turn <= 5 { 3200 } else { 2400 };
                    budget_ms.min(scale.saturating_mul(64).saturating_div(10).clamp(800, cap))
                };
                let route = engine_core::search::route::improve_route_with_auto_hold(
                    eng,
                    &root_codes,
                    incumbent,
                    slice,
                    threads,
                    level,
                    inner_iter,
                    rng_seed,
                    nn,
                    auto_hold,
                )?;
                self.plan.commands_at_search = route.commands.len();
                self.plan.commands = route.commands.into();
                self.plan.best_score = route.score;
                self.plan.proven_optimal = route.exhaustive;
                self.plan.searched_turn = Some(eng.turn);
                route.rollouts
            } else {
                let res = engine_core::search::gnrpa_solve_board_filtered(
                    eng, budget_ms, threads, level, inner_iter, rng_seed, Some(&root_codes),
                );
                let new_score = n(&res["score"]);
                let proven = engine_core::b(&res["provenOptimal"]);
                let actions = arr(&res["actions"]);
                let new_valid = actions.first()
                    .and_then(|c| locked_code_to_obs_action(eng, n(c), obs, legal)).is_some();
                if new_valid && (!cache_valid_pre || new_score > self.plan.best_score || (proven && new_score >= self.plan.best_score)) {
                    self.plan.best_score = new_score;
                    self.plan.proven_optimal = proven;
                    self.plan.commands = actions.iter().zip(arr(&res["selects"])).map(|(a, s)| RecordedCommand {
                        action: n(a),
                        selects: arr(s).iter().map(|sel| arr(sel).iter().map(|v| n(v).max(0) as usize).collect()).collect(),
                    }).collect();
                }
                res["rollouts"].as_u64().unwrap_or(0)
            }
        };

        let chosen = self.plan.commands.pop_front()?;
        let action = locked_code_to_obs_action(eng, chosen.action, obs, legal)?;
        self.plan.issue(eng, chosen);
        Some(LockedDecision { action, rollouts, score: self.plan.best_score, reused: reuse, repriced, silent_suffix_prompts })
    }

    /// Consume every prompt, including forced ones. A mismatched choice invalidates the
    /// remaining positional commands even when the next public hand happens to look identical.
    pub(crate) fn planned_select(&mut self, legal: &[Value]) -> Option<Value> {
        if let Some(picks) = self.pending_action.as_ref().and_then(|(code, sent)| {
            let issued = self.plan.issued.as_ref()?;
            (issued.action == *code && issued.selects.starts_with(sent)).then(|| issued.selects.get(sent.len())).flatten()
        }) {
            let want = serde_json::json!(["select", picks]);
            if legal.contains(&want) { return Some(want); }
        }
        self.plan = CachedPlan::default();
        None
    }
}

fn extract_pool_ids(obs: &Value, key: &str) -> Vec<String> {
    obs.get(key)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|c| c.get("id").and_then(Value::as_str).map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn obs_hand_sig(obs: &Value) -> String {
    let turn = obs.pointer("/exam/turn").and_then(Value::as_i64).unwrap_or(0);
    let score = obs.pointer("/num/score").and_then(Value::as_i64).unwrap_or(0);
    let hand = obs.get("hand").map(|v| v.to_string()).unwrap_or_default();
    let deck_n = obs.get("deck").and_then(Value::as_array).map_or(0, Vec::len);
    format!("{turn}|{score}|{deck_n}|{hand}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expanded_bank_overflow_retires_instead_of_certifying_a_prefix() {
        let kernel = opening::OpeningScan::new([1,0,0], &[0,0], &[0], &[1], &[0], &[1], &[1], &[0]);
        let mut tracker = SeedTracker {
            expanded_opening: true,
            scan_state: Some(Turn1ScanState { next_seed: 1, end_seed: 1, kernel: Arc::new(kernel) }),
            candidates: vec![(2, 0); MAX_EXPANDED as usize],
            ..Default::default()
        };
        assert!(!tracker.advance_turn1_scan(Instant::now() + Duration::from_secs(1)));
        assert!(tracker.failed && tracker.scan_state.is_none() && tracker.candidates.is_empty() && !tracker.is_locked());
    }

    #[test]
    fn hosted_silent_hold_releases_after_draw_and_rejects_changed_face() {
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        use serde_json::json;
        let mut t = data!({});
        for &name in REQUIRED_TABLES { t[name] = data!([]); }
        let ids = ["a","b","c","d","e","f","g","h"];
        t["ProduceCard"] = engine_core::Cell::array(ids.iter().map(|&id| data!({
            "id":id,"upgradeCount":0,"playMovePositionType":"ProduceCardMovePositionType_Grave",
            "playEffects":[{"produceExamEffectId":"power"},{"produceExamEffectId":"hold"}]
        })).collect());
        t["ProduceCardSearch"] = data!([{"id":"dg","cardPositionType":"ProduceCardPositionType_DeckGrave"}]);
        t["ProduceExamEffect"] = data!([
            {"id":"power","effectType":"ExamFullPowerPoint","effectValue1":20,"effectCount":1},
            {"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"dg","pickRangeType":"Select",
             "pickCountMin":1,"pickCountMax":1,"effectCount":1,"movePositionType":"ProduceCardMovePositionType_Hold"}
        ]);
        let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({
            "version":2,"rules":{"fullPowerAutoEntry":10,"handLimit":5,"holdLimit":2},"tables":t
        })).unwrap()));
        let lo = json!({"deck_cards":ids,"parameters":[300,200,100]});
        let problem = crate::problem::BenchProblem { id: String::new(), name: String::new(), core: false,
            plan:"PLAN3".into(), stage:String::new(), turns:9, seeds:Vec::new(), loadout:lo.clone(), raw:Value::Null };
        let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
        let before = judge.public_obs();
        let mut active = SeedTracker { online_hosted:true, ..Default::default() };
        active.setup_turn1_scan(&idx, &before, &lo);
        let template = active.template.clone().unwrap();
        active.scan_state = None;
        active.candidates = vec![(25,7)];
        let mut bank = active.clone();
        active.sync_obs(&idx, &before, &lo, &template, Some(500));
        bank.sync_obs(&idx, &before, &lo, &template, Some(0));
        assert!(active.is_locked() && !bank.is_locked());

        let certified = active.clone();
        let play = json!(["play",0]);
        active.record_action(&before, &play);
        bank.record_action(&before, &play);
        judge.step(&play).unwrap();
        let prompt = judge.public_obs();
        let choices = prompt["select"]["cards"].as_array().unwrap();
        assert!(choices.len() > 1);
        // Equal upgrades: public loadout order is alphabetical, prompt order
        // is the shuffled pile order. Use the actual judge's explicit branch
        // as the oracle but don't send its fabricated prompt to either tracker.
        let (pick, chosen) = choices.iter().enumerate().min_by_key(|(_, c)| c["id"].as_str().unwrap()).unwrap();
        judge.step(&json!(["select",[pick]])).unwrap();
        let next = judge.public_obs();
        // An actual public Select is the user's command, even when it
        // contradicts the silent server policy.
        let mut explicit = active.clone();
        let other = (pick + 1) % choices.len();
        explicit.record_action(&prompt, &json!(["select",[other]]));
        let e = explicit.locked_engine.as_ref().unwrap();
        assert_eq!(e.card(*e.pools.hand.last().unwrap()).id(), choices[other]["id"].as_str().unwrap());
        assert_eq!(next["exam"]["turn"], 2);
        assert_eq!(next["hold"], json!([]));
        assert_eq!(next["hand"].as_array().unwrap().last().unwrap()["id"], chosen["id"]);

        let mut contradicted = active.clone();
        let mut wrong = next.clone();
        wrong["hand"][0]["g"] = json!(["unobserved-growth"]);
        contradicted.sync_obs(&idx, &wrong, &lo, &template, Some(500));
        assert!(contradicted.failed && !contradicted.is_locked());
        for tracker in [&mut active, &mut bank] {
            tracker.sync_obs(&idx, &next, &lo, &template, Some(500));
            assert_eq!(tracker.locked_seed, Some(25));
            let e = tracker.locked_engine.as_ref().unwrap();
            assert_eq!(e.rng, judge.engine_ref().rng);
            assert_eq!(e.pools.deck.iter().map(|&h| e.card(h).id()).collect::<Vec<_>>(),
                judge.engine_ref().pools.deck.iter().map(|&h| judge.engine_ref().card(h).id()).collect::<Vec<_>>());
        }
        // Price a complete new route, issue its first command, and do not send
        // the judge's Select to this tracker. Matching picks preserve commands,
        // not optimality or the previous price; a different receipt drops them.
        let cfg = crate::policy::PimcConfig { mode: "seedlock-fast".into(), ..Default::default() };
        let mut tape = vec![RecordedCommand { action: 0, selects: vec![vec![pick]] }];
        let mut end = judge.engine_ref().clone();
        while !end.is_finished() {
            end.step_with_selects(-1, Vec::new()).unwrap();
            tape.push(RecordedCommand { action: -1, selects: Vec::new() });
        }
        let root = certified.locked_engine.as_ref().unwrap();
        let quote = engine_core::search::route::replay_route_score(root, &tape, Some(ids.len())).unwrap();
        for aligned in [true, false] {
            let mut tracker = certified.clone();
            tracker.plan = CachedPlan { best_score: quote, expected_sig: Some(engine_state_sig(root)), searched_turn: Some(root.turn),
                commands_at_search: tape.len(), commands: tape.clone().into(), ..Default::default() };
            let menu = before["legal"].as_array().unwrap();
            let first = tracker.decide_locked_action(&before, menu, 0, &cfg, 1, None).unwrap();
            assert_eq!(first.action, play);
            tracker.record_action(&before, &play);
            if !aligned { tracker.plan.issued.as_mut().unwrap().selects[0][0] = other; }
            tracker.sync_obs(&idx, &next, &lo, &template, Some(0));
            assert!(tracker.is_locked() && tracker.history.last().unwrap().selects.is_empty());
            let choice = tracker.decide_locked_action(&next, next["legal"].as_array().unwrap(), 0, &cfg, 1, None);
            if aligned {
                let d = choice.unwrap();
                assert!(d.repriced && d.reused && !tracker.plan.proven_optimal);
                assert_eq!((d.action, d.score, d.rollouts, d.silent_suffix_prompts), (json!(["end"]), end.score_of(), 0, 1));
            } else { assert!(choice.is_none()); }
        }
    }

    #[test]
    fn unobserved_hand_pick_cannot_prune_an_ambiguous_opening() {
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        use serde_json::json;
        let mut t = data!({});
        for &name in REQUIRED_TABLES { t[name] = data!([]); }
        let ids = ["a","b","c","d","e","f","g","h"];
        t["ProduceCard"] = engine_core::Cell::array(ids.iter().map(|&id| data!({"id":id,"upgradeCount":0,
            "playMovePositionType":"ProduceCardMovePositionType_Grave","playEffects":[{"produceExamEffectId":"hold"}]})).collect());
        t["ProduceCardSearch"] = data!([{"id":"hand","cardPositionType":"ProduceCardPositionType_Hand"}]);
        t["ProduceExamEffect"] = data!([{"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"hand",
            "pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"effectCount":1,
            "movePositionType":"ProduceCardMovePositionType_Hold"}]);
        let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({
            "version":2,"rules":{"handLimit":5,"holdLimit":2,"fullPowerAutoEntry":10,"turnStartDistribute":3},"tables":t
        })).unwrap()));
        for twins in [true, false] {
            let lo = json!({"deck_cards": if twins {["a";8]} else {ids}, "parameters":[300,200,100]});
            let p = crate::problem::BenchProblem { id:String::new(), name:String::new(), core:false, plan:"PLAN3".into(),
                stage:String::new(), turns:9, seeds:Vec::new(), loadout:lo.clone(), raw:Value::Null };
            let mut judge = crate::judge::LocalJudge::new(&idx, &p, 25).unwrap();
            let before = judge.public_obs();
            let mut tracker = SeedTracker { online_hosted:true, ..Default::default() };
            tracker.setup_turn1_scan(&idx, &before, &lo);
            let template = tracker.template.clone().unwrap();
            tracker.scan_state = None;
            tracker.candidates = vec![(7,7),(25,7)];
            tracker.sync_obs(&idx, &before, &lo, &template, Some(500));
            assert_eq!(tracker.candidates.len(), 2);
            let play = json!(["play",0]);
            tracker.record_action(&before, &play);
            judge.step(&play).unwrap();
            assert!(judge.public_obs()["select"]["cards"].as_array().unwrap().len() >= 2);
            judge.step(&json!(["select",[1]])).unwrap(); // only the judge gets the choice
            let after = judge.public_obs();
            assert_eq!(after["hold"].as_array().unwrap().len(), 1, "this case requires a still-visible held card");
            tracker.sync_obs(&idx, &after, &lo, &template, Some(0));
            assert!(!tracker.is_locked());
            tracker.finish_probe_audit(&after, Instant::now() + Duration::from_secs(1));
            assert!(tracker.history.last().unwrap().selects.is_empty());
            if twins {
                assert!(!tracker.failed && !tracker.is_locked());
                assert_eq!(tracker.candidates, [(7,7),(25,7)]);
                assert!(tracker.public_worlds(judge.engine_ref(), 2, 0, Instant::now() + Duration::from_secs(1)).is_empty());
            } else {
                let proven = tracker.locked_engine.as_ref().unwrap();
                let actual = judge.engine_ref();
                assert_eq!(tracker.locked_seed, Some(25));
                assert_eq!(proven.rng, actual.rng);
                // Arena handles are local to each constructor. With distinct
                // cards, face order identifies the exact next draws and held card.
                for (a, b) in [(&proven.pools.hold,&actual.pools.hold), (&proven.pools.deck,&actual.pools.deck),
                               (&proven.pools.hand,&actual.pools.hand), (&proven.pools.grave,&actual.pools.grave)] {
                    assert!(a.iter().map(|&c| proven.card(c).id()).eq(b.iter().map(|&c| actual.card(c).id())));
                }
            }
        }
    }

    #[test]
    fn completed_transfer_keeps_only_a_uniquely_observed_physical_branch() {
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        use serde_json::json;
        let mut t = data!({});
        for &name in REQUIRED_TABLES { t[name] = data!([]); }
        let ids = ["a","b","c","d","e","f","g","h"];
        t["ProduceCard"] = engine_core::Cell::array(ids.iter().map(|&id| data!({"id":id})).collect());
        t["ProduceDrink"] = data!([{"id":"tutor","produceDrinkEffectIds":["pick"]}]);
        t["ProduceCardSearch"] = data!([{"id":"deck","cardPositionType":"ProduceCardPositionType_Deck"}]);
        t["ProduceExamEffect"] = data!([{"id":"pick","effectType":"ExamCardMove","produceCardSearchId":"deck",
            "movePositionType":"ProduceCardMovePositionType_Hand","pickRangeType":"Select",
            "pickCountMin":1,"pickCountMax":1,"effectCount":1}]);
        let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({
            "version":2,"rules":{"handLimit":5},"tables":t
        })).unwrap()));
        let lo = json!({"deck_cards":["a","a","a","a","a","b","c","d","e","f","g","h"],
            "drink_ids":["tutor"],"parameters":[300,200,100]});
        let problem = crate::problem::BenchProblem { id:String::new(), name:String::new(), core:false,
            plan:"PLAN1".into(), stage:String::new(), turns:1, seeds:Vec::new(), loadout:lo.clone(), raw:Value::Null };
        let cfg = crate::policy::PimcConfig { mode:"seedlock-fast".into(), ..Default::default() };
        for (ambiguous, explicit, matches_plan) in [(false,false,true), (true,false,true), (false,false,false), (false,true,false)] {
            let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
            let before = judge.public_obs();
            let parent = judge.engine_ref().clone();
            let mut tracker = SeedTracker { initialized:true, online_hosted:true, deck_len:12, locked_seed:Some(25), locked_burn:Some(7),
                replay_screens:vec![ReplayScreen::read(&before).unwrap()], locked_engine:Some(parent.clone()), ..Default::default() };
            let drink = json!(["drink",0]);
            judge.step(&drink).unwrap();
            let prompt = judge.public_obs();
            let choices = prompt["select"]["cards"].as_array().unwrap();
            let pick = choices.iter().position(|c| (c["id"] == "a") == ambiguous).unwrap();
            let planned = if matches_plan { pick } else { (pick + 1) % choices.len() };
            let line = vec![RecordedCommand { action:-2, selects:vec![vec![planned]] },
                RecordedCommand { action:-1, selects:Vec::new() }];
            tracker.witness_line = Some(((25,7),line.into_iter()));
            let d = tracker.decide_locked_action(&before,before["legal"].as_array().unwrap(),0,&cfg,1,None).unwrap();
            assert_eq!(d.action, drink);
            tracker.record_action(&before, &d.action);
            let answer = json!(["select",[pick]]);
            if explicit { tracker.record_action(&prompt, &answer); }
            judge.step(&answer).unwrap();
            let next = judge.public_obs();
            tracker.sync_obs(&idx, &next, &lo, &parent, Some(0));
            if ambiguous {
                assert!(tracker.failed && !tracker.is_locked());
            } else {
                let board = tracker.locked_engine.as_ref().unwrap();
                assert_eq!(board.pools.deck, judge.engine_ref().pools.deck);
                assert_eq!(board.pools.hand, judge.engine_ref().pools.hand);
                assert_eq!(tracker.history.last().unwrap().selects.is_empty(), !explicit);
                let next_decision = tracker.decide_locked_action(&next,next["legal"].as_array().unwrap(),0,&cfg,1,None);
                if matches_plan {
                    let d = next_decision.unwrap();
                    assert_eq!(d.action, json!(["end"]));
                    assert!(d.repriced && d.rollouts == 0 && !tracker.plan.proven_optimal);
                } else {
                    assert!(next_decision.is_none(), "the authenticated board survived, but its old plan must not");
                }
            }
        }
        // A singleton is forced before observing the result. An arbitrary answer
        // for two cards is not; ordinary strict replay still requires its Select.
        let mut one = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap().engine_ref().clone();
        one.pools.deck.truncate(2);
        let mut two = one.clone();
        assert!(engine_core::search::replay_hosted_command(&mut two, -2, 12, None).is_err());
        one.pools.deck.truncate(1);
        let physical = one.pools.deck[0];
        assert!(one.clone().step_with_selects(-2, Vec::new()).is_err());
        let picks = engine_core::search::replay_hosted_command(&mut one, -2, 12, Some(vec![vec![0]])).unwrap();
        assert!(picks.matched_issued && picks.prompts == 1);
        assert!(picks.forced && !picks.ranked_hold);
        assert_eq!(one.pools.hand.last(), Some(&physical));
    }

    #[test]
    fn witness_suffix_survives_only_matching_commands_and_terminal_certified_replay() {
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        use serde_json::json;
        let mut t = data!({});
        for &name in REQUIRED_TABLES { t[name] = data!([]); }
        t["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["gain"]}]);
        t["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamAggressive","effectValue1":75,"effectCount":1}]);
        let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap()));
        let problem = crate::problem::BenchProblem { id:String::new(), name:String::new(), core:false, plan:"PLAN1".into(),
            stage:String::new(), turns:1, seeds:Vec::new(), loadout:json!({"deck_cards":[],"drink_ids":["juice"],
                "parameters":[300,200,100]}), raw:Value::Null };
        let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
        let obs = judge.public_obs();
        let board = judge.engine_ref().clone();
        let code = |action| RecordedCommand { action, selects:Vec::new() };
        let first = RecordedCommand { action:0, selects:vec![vec![1]] };
        let cfg = crate::policy::PimcConfig { mode:"seedlock-fast".into(), ..Default::default() };
        let legal = [json!(["drink",0]), json!(["end"])];
        let key = (25,7);
        let base = SeedTracker { witness_line:Some((key, vec![first,code(-2),code(-1)].into_iter())), ..Default::default() };
        for (picks, certified, complete, allowed, payable) in [
            (1, key, true, true, true), (0, key, true, true, false), (1, (24,7), true, true, false),
            (1, key, false, true, false), (1, key, true, false, false),
        ] {
            let mut t = base.clone();
            t.finish_command(HistoryStep { action:0, selects:vec![vec![picks]], revealed_hold:Vec::new() });
            if !complete { t.witness_line = Some((key,vec![code(-2)].into_iter())); }
            assert!(t.decide_locked_action(&obs,&legal,0,&cfg,1,None).is_none());
            t.locked_engine = Some(board.clone()); t.locked_seed = Some(certified.0); t.locked_burn = Some(certified.1);
            let menu = if allowed { &legal[..] } else { &legal[1..] };
            let result = t.decide_locked_action(&obs,menu,0,&cfg,1,None);
            if payable {
                let d = result.unwrap();
                assert_eq!(d.action, legal[0]);
                assert!(d.reused && !d.repriced && d.rollouts == 0 && d.score > board.score_of() && !t.plan.proven_optimal);
            } else { assert!(result.is_none()); }
        }
    }

    #[test]
    fn corrected_route_reprices_only_a_complete_legal_consumed_suffix() {
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        use serde_json::json;
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["gain"]},
            {"id":"convert","produceDrinkEffectIds":["reviewScore"]}]);
        tables["ProduceExamEffect"] = data!([
            {"id":"gain","effectType":"ExamAggressive","effectValue1":75,"effectCount":1},
            {"id":"reviewScore","effectType":"ExamLessonDependExamReview","effectValue1":1000,"effectCount":1}
        ]);
        let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap()));
        let lo = json!({"deck_cards":[],"drink_ids":["juice","convert"],"parameters":[300,200,100]});
        let problem = crate::problem::BenchProblem { id:String::new(), name:String::new(), core:false, plan:"PLAN1".into(),
            stage:String::new(), turns:1, seeds:Vec::new(), loadout:lo.clone(), raw:Value::Null };
        let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
        let before = judge.public_obs();
        let root = judge.engine_ref().clone();
        let command = |action| RecordedCommand { action, selects:Vec::new() };
        let tape = vec![command(-2), command(-3), command(-1)];
        let old_score = engine_core::search::route::replay_route_score(&root, &tape, None).unwrap();
        let cfg = crate::policy::PimcConfig { mode:"seedlock-fast".into(), ..Default::default() };
        let mut tracker = SeedTracker { initialized:true, locked_seed:Some(25), locked_burn:Some(7),
            replay_screens:vec![ReplayScreen::read(&before).unwrap()], locked_engine:Some(root.clone()),
            plan:CachedPlan { best_score:old_score, proven_optimal:true, expected_sig:Some(engine_state_sig(&root)),
                searched_turn:Some(root.turn), commands_at_search:tape.len(), commands:tape.into(), ..Default::default() },
            ..Default::default() };
        let wire_menu = |obs: &Value| obs["legal"].as_array().unwrap().clone();
        let first = tracker.decide_locked_action(&before, &wire_menu(&before), 0, &cfg, 1, None).unwrap();
        assert!(!first.repriced && first.score == old_score);
        tracker.record_action(&before, &first.action);
        judge.step(&first.action).unwrap();
        let mut next = judge.public_obs();
        tracker.sync_obs(&idx, &next, &lo, &root, Some(0));
        let mut public = judge.engine_ref().clone();
        public.set_status_value("review", 90, None);
        next["status"] = json!([["review",90,-1]]);
        assert!(tracker.sync_public_gauges(&public, false));
        let legal = wire_menu(&next);
        for fault in ["truncated","bad select","wrong screen","illegal root","unissued"] {
            let mut t = tracker.clone();
            let mut obs = next.clone();
            let mut menu = legal.clone();
            match fault {
                "truncated" => { t.plan.commands.pop_back(); }
                "bad select" => { t.plan.commands.back_mut().unwrap().selects.push(vec![0]); }
                "wrong screen" => { obs["num"]["playable"] = json!(-1); }
                "illegal root" => { menu.retain(|a| a[0] != "drink"); }
                "unissued" => { t.plan.commands_at_search = t.plan.commands.len(); }
                _ => unreachable!(),
            }
            assert!(t.decide_locked_action(&obs, &menu, 0, &cfg, 1, None).is_none(), "{fault}");
        }
        public.step_with_selects(-3, Vec::new()).unwrap();
        public.step_with_selects(-1, Vec::new()).unwrap();
        let d = tracker.decide_locked_action(&next, &legal, 0, &cfg, 1, None).unwrap();
        assert!(d.repriced && d.reused && !tracker.plan.proven_optimal && d.rollouts == 0);
        assert_eq!(d.score, public.score_of());
        assert!(d.score > old_score);
    }

    #[test]
    fn duplicate_bottle_commands_keep_their_public_occurrence() {
        let visible = serde_json::json!(["b","a","b","b"]);
        let slots = visible.as_array().unwrap();
        let stock = [("b",1), ("a",1), ("b",2)];
        assert_eq!(replay_drink_slot(slots, 0, stock.into_iter()), Some(-2));
        assert_eq!(replay_drink_slot(slots, 2, stock.into_iter()), Some(-4));
        assert_eq!(replay_drink_slot(slots, 3, stock.into_iter()), Some(-4));
        assert_eq!(replay_drink_slot(slots, 3, [("b",1),("a",1),("b",1)].into_iter()), None);
    }

    #[test]
    fn middle_search_preserves_the_true_seed_across_partial_replay() {
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        use serde_json::json;
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        let ids = ["a","b","c","d","e","f","g","h"];
        tables["ProduceCard"] = engine_core::Cell::array(ids.iter().map(|&id| data!({"id":id,"upgradeCount":0})).collect());
        tables["ProduceDrink"] = data!([
            {"id":"search","produceDrinkEffectIds":["find"]}, {"id":"draw","produceDrinkEffectIds":["top"]}
        ]);
        tables["ProduceExamEffect"] = data!([
            {"id":"find","effectType":"ExamCardMove","produceCardSearchId":"only-d","pickRangeType":"All",
             "movePositionType":"ProduceCardMovePositionType_Hand"},
            {"id":"top","effectType":"ExamCardDraw","effectValue1":1}
        ]);
        tables["ProduceCardSearch"] = data!([{"id":"only-d","cardPositionType":"ProduceCardPositionType_DeckGrave","produceCardIds":["d"]}]);
        let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({
            "version":2,"rules":{"handLimit":5},"tables":tables
        })).unwrap()));
        let lo = json!({"deck_cards":ids,"drink_ids":["search","draw"],"parameters":[300,200,100]});
        let problem = crate::problem::BenchProblem { id: String::new(), name: String::new(), core: false,
            plan: "PLAN2".into(), stage: String::new(), turns: 9, seeds: Vec::new(), loadout: lo.clone(), raw: Value::Null };
        let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
        let mut obs = judge.public_obs();
        let mut tracker = SeedTracker::default();
        tracker.setup_turn1_scan(&idx, &obs, &lo);
        let public_template = tracker.template.clone().unwrap();
        // Both shuffles deal g,f,e. Their remaining decks begin d,h,c and c,h,d.
        tracker.scan_state = None;
        tracker.candidates = vec![(7,7),(25,7)];
        tracker.sync_obs(&idx, &obs, &lo, &public_template, Some(500));
        assert_eq!(tracker.candidates, [(7,7),(25,7)]);
        tracker.finish_probe_audit(&obs, Instant::now() + Duration::from_secs(1));
        assert!(!tracker.is_locked() && !tracker.failed, "setup time is not additional public evidence");
        let drink = json!(["drink",0]);
        tracker.record_action(&obs, &drink);
        judge.step(&drink).unwrap();
        obs = judge.public_obs();
        assert_eq!(obs["hand"][3]["id"], "d");
        // Finding d reveals nothing about which top card remained. Start a
        // partial pass, with only the false hypothesis checked on this screen.
        tracker.sync_obs(&idx, &obs, &lo, &public_template, Some(0));
        assert!(!tracker.is_locked());
        let probe = tracker.replay_public(7,7).unwrap();
        let mut tops = tracker.public_worlds(&probe, 2, 0, Instant::now() + Duration::from_secs(1)).iter()
            .map(|b| b.card(b.pools.deck[0]).id().to_owned()).collect::<Vec<_>>();
        tops.sort_unstable();
        assert_eq!(tops, ["c","h"], "pricing must preserve both futures of the same observed search");
        tracker.replay_cursor = 1;
        tracker.replay_hits.push((7,7));
        tracker.replay_pass_screens = 2;
        tracker.record_action(&obs, &drink);
        judge.step(&drink).unwrap();
        obs = judge.public_obs();
        assert_eq!(obs["hand"][4]["id"], "c");
        tracker.sync_obs(&idx, &obs, &lo, &public_template, Some(0));
        tracker.finish_probe_audit(&obs, Instant::now() + Duration::from_secs(1));
        assert_eq!(tracker.locked_seed, Some(25));
        // A later public face contradiction is not a license to inject the raw queue.
        obs["deck"][0]["u"] = json!(1);
        tracker.sync_obs(&idx, &obs, &lo, &public_template, Some(500));
        assert!(tracker.failed && !tracker.is_locked());
    }

    #[test]
    fn diff_added_faces_and_match_revealed_select_handles_unprompted_hold() {
        let before = vec![("card_a".to_owned(), 1)];
        let after = vec![
            ("card_a".to_owned(), 1),
            ("p_card-03-ido-3_135".to_owned(), 1),
        ];
        let added = diff_added_faces(&before, &after);
        assert_eq!(added, vec![("p_card-03-ido-3_135".to_owned(), 1)]);

        let prompt = serde_json::json!({
            "ordinal": 0,
            "min": 1,
            "max": 1,
            "candidates": [
                {"id": "p_card-00-sup-3_152", "upgradeCount": 1},
                {"id": "p_card-03-ido-3_135", "upgradeCount": 0},
                {"id": "p_card-03-ido-3_135", "upgradeCount": 1}
            ]
        });
        assert_eq!(match_revealed_select_indices(&prompt, &added), Some(vec![2]));

        // Also cover optional DeckGrave hold prompts (`min = 0, max = 2`, e.g. `p_card-03-men-3_060`).
        let opt_prompt = serde_json::json!({
            "ordinal": 0,
            "min": 0,
            "max": 2,
            "candidates": [
                {"id": "p_card-03-act-2_102", "upgradeCount": 1},
                {"id": "p_card-01-act-2_030", "upgradeCount": 1},
                {"id": "p_card-03-act-3_188", "upgradeCount": 1}
            ]
        });
        let added2 = diff_added_faces(
            &[("p_card-03-ido-3_135".to_owned(), 1)],
            &[
                ("p_card-01-act-2_030".to_owned(), 1),
                ("p_card-03-act-3_188".to_owned(), 1),
            ],
        );
        assert_eq!(match_revealed_select_indices(&opt_prompt, &added2), Some(vec![1, 2]));
    }

    #[test]
    fn correct_public_gauges_respects_turn_local_gimmick_zeal_without_doubling() {
        let mut tables = engine_core::data!({});
        for &name in engine_core::master_pack::REQUIRED_TABLES {
            tables[name] = engine_core::data!([]);
        }
        let master = Arc::new(
            engine_core::Master::from_pack(engine_core::data!({"version":2,"rules":{},"tables":tables}))
                .unwrap(),
        );
        let mut locked = engine_core::search::hydrate_obs_engine(
            Arc::clone(&master),
            engine_core::data!({"gimmickZeal": 111}),
        )
        .unwrap();
        let mut public = engine_core::search::hydrate_obs_engine(
            master,
            engine_core::data!({"gimmickZeal": 111}),
        )
        .unwrap();
        assert_eq!(locked.gimmick_zeal, 111);
        assert_eq!(locked.gimmick_enthusiastic, 111);
        assert!(!correct_public_gauges(&mut locked, &public, false));
        assert_eq!(locked.gimmick_zeal, 111);
        assert_eq!(locked.status_value("zeal"), 0);

        // If public reports a different turn-local zeal, update `gimmick_zeal` cleanly without adding a permanent status.
        public.gimmick_zeal = 90;
        assert!(correct_public_gauges(&mut locked, &public, false));
        assert_eq!(locked.gimmick_zeal, 90);
        assert_eq!(locked.gimmick_enthusiastic, 90);
        assert_eq!(locked.status_value("zeal"), 0);
    }
}
