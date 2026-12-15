//! Enumerate the bounded opening interval in resumable, ordered chunks.
//! The scalar shuffle also supplies necessary draw constraints to verification.
use super::{opening, opening_trace, SeedTracker, MAX_EXPANDED};
use crate::problem::{build_loadout_template_engine, BenchMasterIndex};
use engine_core::Engine;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Workers claim disjoint consecutive ranges in increasing order. Within
/// each range the scan emits ordered (seed, burn) pairs, or the verifier
/// keeps a subsequence of an already ordered bank. Only the ranges need
/// reordering after the workers finish.
#[derive(Default)]
pub(super) struct CandidateRuns {
    pub(super) values: Vec<(u32, u8)>,
    ends: Vec<usize>,
}

impl CandidateRuns {
    pub(super) fn finish_range(&mut self) {
        if self.ends.last().copied().unwrap_or(0) != self.values.len() {
            self.ends.push(self.values.len());
        }
    }

    pub(super) fn merge(parts: Vec<Self>, into: &mut Vec<(u32, u8)>) {
        let count: usize = parts.iter().map(|p| p.values.len()).sum();
        let ranges: usize = parts.iter().map(|p| p.ends.len()).sum();
        // Sparse ranges often hold just one match. Sorting the values
        // directly then costs less than allocating and sorting spans.
        into.reserve(count);
        let start = into.len();
        if parts.len() == 1 || count < 4096 || ranges * 3 > count {
            let multiple = parts.len() > 1;
            for mut part in parts { into.append(&mut part.values); }
            if multiple { into[start..].sort_unstable(); }
        } else {
            let mut runs = Vec::with_capacity(ranges);
            for part in &parts {
                let mut begin = 0;
                for &end in &part.ends {
                    runs.push(&part.values[begin..end]);
                    begin = end;
                }
            }
            runs.sort_unstable_by_key(|run| run[0]);
            for run in runs { into.extend_from_slice(run); }
        }
        debug_assert_eq!(into.len() - start, count);
        debug_assert!(into[start..].is_sorted());
    }
}

#[inline(always)]
pub(super) fn advance(state: &mut u32) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
}

#[inline(always)]
pub(super) fn next_rand(state: &mut u32, bound: u32) -> u32 {
    let r = ((*state as u64 * bound as u64) >> 32) as u32;
    advance(state);
    r
}

pub(super) fn bucket_seed_range(slots: u32, b_lo: u32, b_hi: u32) -> (u32, u32) {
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
pub(super) fn check_schedule_from_step1(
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
pub(super) fn match_t1_hand_fast(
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

    let mut init_buf = [0u8; 64];
    let mut init_n = 0usize;
    let mut rest_buf = [0u8; 64];
    let mut rest_n = 0usize;
    for k in 0..deck_len {
        let idx = order[k] as usize;
        if is_initial[idx] != 0 {
            init_buf[init_n] = idx as u8;
            init_n += 1;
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

/// Prefix of the ordinary-card sequence after all Initial cards fit
/// in the opening draw. Zero is reserved for Initial cards. Actual card
/// identifiers here are compact, one-based labels, including duplicates.
pub(super) struct QueuePrefix {
    cards: [u16; 64],
    need: [u16; 64],
    length: usize,
    limit: usize,
    skip: usize,
    take: usize,
}

impl QueuePrefix {
    pub(super) fn new(ids: &[u16], initial: &[u8], draw: usize,
        strips: &[(usize, usize, [u16; 16])]) -> Option<Self> {
        let length = ids.len();
        if length > 64 || draw > length || initial.len() != length { return None; }
        let skip = draw.checked_sub(initial.iter().filter(|&&b| b != 0).count())?;
        let mut cards = [0; 64];
        for (k, &code) in ids.iter().enumerate() {
            if code == 0 { return None; }
            if initial[k] == 0 { cards[k] = code; }
        }
        let mut take = 0;
        let mut need = [0; 64];
        for &(start, len, ref names) in strips {
            if start != take || len > names.len() { return None; }
            need.get_mut(take..take + len)?.copy_from_slice(&names[..len]);
            take += len;
        }
        let limit = draw + take;
        if take == 0 || limit > length { return None; }
        Some(Self { cards, need, length, limit, skip, take })
    }

    #[inline]
    pub(super) fn matches(&self, mut rng: u32) -> bool {
        // Finalized tail slots can't be among the first skip+take
        // ordinary cards, even when every Initial falls in this prefix.
        let mut order = self.cards;
        for i in (self.limit..self.length).rev() {
            let j = next_rand(&mut rng, (i + 1) as u32) as usize;
            order[j] = order[i];
        }
        for i in (1..self.limit).rev() {
            let j = next_rand(&mut rng, (i + 1) as u32) as usize;
            order.swap(i, j);
        }
        let mut k = 0;
        let mut skip = self.skip;
        for &card in &order[..self.limit] {
            if card == 0 { continue; }
            if skip > 0 { skip -= 1; continue; }
            if card != self.need[k] { return false; }
            k += 1;
            if k == self.take { return true; }
        }
        false
    }
}

#[inline]
pub(super) fn queue_after_burn(mut rng: u32, deck_len: usize, deck_id_idx: &[u16], is_initial: &[u8],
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
        let mut init_buf = [0u8; 64];
        let mut init_n = 0usize;
        let mut rest_buf = [0u8; 64];
        let mut rest_n = 0usize;
        for k in 0..deck_len {
            let idx = order[k] as usize;
            if is_initial[idx] != 0 {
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

/// Instantiate an exact `Engine` for `(seed, burn)` from the pre-built unshuffled template.
pub(super) fn instantiate_seed_engine(template: &Engine, seed: u32, burn: u8) -> Option<Engine> {
    let mut eng = template.clone();
    deal_opening(&mut eng, seed, burn, None)?;
    Some(eng)
}

/// Both the draw-filter witness and the final proof start from the same
/// unshuffled template. A precomputed jump may replace the scalar burn.
pub(super) fn deal_opening(eng: &mut Engine, seed: u32, burn: u8, jump: Option<&opening::Jump>) -> Option<()> {
    let mut rng = seed.max(1);
    if let Some(jump) = jump {
        rng = jump.state(rng);
    } else {
        for _ in 0..burn { advance(&mut rng); }
    }
    let n = eng.pools.deck.len();
    for i in (1..n).rev() {
        let j = next_rand(&mut rng, (i + 1) as u32) as usize;
        eng.pools.deck.swap(i, j);
    }
    eng.rng = rng;
    eng.fire_opening_audition_entry().ok()
}

#[derive(Clone)]
pub(super) struct Turn1ScanState {
    pub(super) next_seed: u64,
    pub(super) end_seed: u64,
    pub(super) kernel: Arc<opening::OpeningScan>,
}

impl SeedTracker {
    pub(super) fn setup_turn1_scan(&mut self, idx: &BenchMasterIndex, obs: &Value, loadout: &Value) {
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
        let mut deck_id_idx = Vec::with_capacity(deck_len);
        let mut deck_up = Vec::with_capacity(deck_len);
        let mut is_init = Vec::with_capacity(deck_len);
        for (i, &ch) in template.pools.deck.iter().enumerate() {
            let cid = template.card(ch).id().to_owned();
            let code = if let Some(&existing) = id_map.get(&cid) {
                existing
            } else {
                let next_id = id_map.len() as u16 + 1;
                id_map.insert(cid, next_id);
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
        self.deck_len = deck_len;
        self.draw_cnt = draw_cnt;
        self.id_map = id_map;
        self.deck_id_idx = deck_id_idx;
        self.is_init_flags = is_init;
        self.has_any_init = has_any_init;
        self.template = Some(template);
        self.scan_state = Some(Turn1ScanState {
            next_seed: range_lo as u64,
            end_seed: range_hi as u64,
            kernel: Arc::new(kernel),
        });
    }

    /// Finish every claimed chunk before saving the cursor; partial scans never authorize a lock.
    pub(super) fn advance_turn1_scan(&mut self, deadline: Instant) -> bool {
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
        let parts = std::thread::scope(|sc| {
            let mut workers = Vec::with_capacity(threads);
            for _ in 0..threads {
                let cursor = &cursor;
                let count = count.as_ref();
                workers.push(sc.spawn(move || {
                    let mut local = CandidateRuns::default();
                    while Instant::now() < deadline {
                        if count.is_some_and(|n| n.load(Ordering::Relaxed) > MAX_EXPANDED) { break; }
                        let lo = cursor.fetch_add(chunk, Ordering::Relaxed);
                        if lo > end {
                            break;
                        }
                        let before = local.values.len();
                        kernel.scan(lo.max(start), (lo + chunk).min(end + 1), &mut local.values);
                        if let Some(count) = count {
                            let n = (local.values.len() - before) as u64;
                            if n != 0 && count.fetch_add(n, Ordering::Relaxed) + n > MAX_EXPANDED {
                                local.values.truncate(before);
                                break;
                            }
                        }
                        local.finish_range();
                    }
                    local
                }));
            }
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });
        let reached = cursor.load(Ordering::Relaxed).max(start);
        if count.is_some_and(|n| n.into_inner() > MAX_EXPANDED) {
            self.scan_ms += t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!("  [seedlock] expanded opening exceeds candidate bank; retiring to public play");
            self.scan_state = None;
            self.candidates.clear();
            self.failed = true;
            return false;
        }
        CandidateRuns::merge(parts, &mut self.candidates);
        self.scan_ms += t0.elapsed().as_secs_f64() * 1000.0;
        if reached > end {
            if opening_trace() { eprintln!("  [seedlock] opening scan complete: {} candidates", self.candidates.len()); }
            self.scan_state = None;
            true
        } else {
            st.next_seed = reached;
            false
        }
    }
}
