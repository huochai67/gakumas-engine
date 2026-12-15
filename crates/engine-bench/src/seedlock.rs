//! Recover a deterministic board from public evidence. Opening scans and replay
//! passes are resumable. Only an exhaustively verified singleton can be locked;
//! a sample of replay-valid worlds is never a certificate.
use crate::problem::{build_loadout_template_engine, BenchMasterIndex};
use engine_core::search::RecordedCommand;
use engine_core::{arr, Engine};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const LARGE_REPLAY_BANK: usize = 2048;
const OPENING_PASS_LIMIT: usize = 96 * 1024;
const SELECT_AUDIT_SLICE: Duration = Duration::from_millis(6);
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

/// Workers claim disjoint consecutive ranges in increasing order. Within
/// each range the scan emits ordered (seed, burn) pairs, or the verifier
/// keeps a subsequence of an already ordered bank. Only the ranges need
/// reordering after the workers finish.
#[derive(Default)]
struct CandidateRuns {
    values: Vec<(u32, u8)>,
    ends: Vec<usize>,
}

impl CandidateRuns {
    fn finish_range(&mut self) {
        if self.ends.last().copied().unwrap_or(0) != self.values.len() {
            self.ends.push(self.values.len());
        }
    }

    fn merge(parts: Vec<Self>, into: &mut Vec<(u32, u8)>) {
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
struct QueuePrefix {
    cards: [u16; 64],
    need: [u16; 64],
    length: usize,
    limit: usize,
    skip: usize,
    take: usize,
}

impl QueuePrefix {
    fn new(ids: &[u16], initial: &[u8], draw: usize,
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
    fn matches(&self, mut rng: u32) -> bool {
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
    // A hand hold can be released at the next turn start before there is a
    // visible change in Hold. Classify the public play once, before scanning.
    direct_hand_hold: bool,
    /// Cards newly observed in `obs.hold` immediately after an action that completed
    /// without emitting a `select` prompt (e.g. online auto-resolved Deck/DeckGrave holds).
    revealed_hold: Vec<(String, i32)>,
}

impl HistoryStep {
    fn hand_hold_effect(master: &engine_core::Master, face: &ReplayFace) -> bool {
        use engine_core::s;
        let row = master.card(&face.id, face.up);
        arr(&row["playEffects"]).iter().any(|play| {
            let effect = master.effect(s(&play["produceExamEffectId"]));
            s(&effect["movePositionType"]).rsplit('_').next() == Some("Hold")
                && s(&master.search(s(&effect["produceCardSearchId"]))["cardPositionType"])
                    .rsplit('_').next() == Some("Hand")
        })
    }

    // A reason to audit alternatives, never an answer. Another physical copy
    // or a later trigger could also explain the newly visible held face.
    fn possible_silent_hand_hold(&self, before: &ReplayScreen) -> bool {
        // A temporary support upgrade may expire while this play ends the
        // turn. Match only the identity here. The full successor still has
        // to match the exact observed upgrade and modifiers.
        if self.direct_hand_hold { return true; }
        let [(id, _)] = self.revealed_hold.as_slice() else { return false };
        self.action >= 0 && self.selects.is_empty() && before.hand.iter().enumerate()
            .any(|(i, f)| i != self.action as usize && f.id.as_ref() == id)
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
/// Without a response accept only forced answers and ranked transfers.
/// In bank verification newly observed hand transfers go through a separate audit.
fn replay_step_resilient(eng: &mut Engine, step: &HistoryStep, hosted_deck_len: Option<usize>) -> bool {
    if let Some(n) = hosted_deck_len {
        return if step.selects.is_empty() {
            engine_core::search::replay_hosted_probe(eng, step.action, n).is_ok()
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

    fn matches(&self, card: &engine_core::Card, master: &engine_core::Master) -> bool {
        self.id.as_ref() == card.id() && self.up == card.upgrade_count()
            && self.custom.len() == card.bench_customizes().len()
            && self.custom.iter().zip(card.bench_customizes()).all(|((id,n), pair)| {
                let p = engine_core::arr(pair);
                p.first().and_then(|c| c.as_str()) == Some(id.as_ref())
                    && p.get(1).and_then(|c| c.as_i64()) == Some(i64::from(*n))
            })
            && (self.grows.iter().map(AsRef::as_ref).eq(card.visible_grow_ids())
                || self.same_additions(card.visible_grow_ids(), master))
    }

    // Hosted and native trigger batches can report simultaneous lesson gains in
    // different order. Accept a permutation only within a contiguous run of
    // positive LessonAdd grants. Preserve every other position and multiplicity.
    #[cold]
    fn same_additions<'a>(&self, actual: impl Iterator<Item = &'a str>, master: &engine_core::Master) -> bool {
        let mut actual: Vec<_> = actual.collect();
        if self.grows.len() != actual.len() { return false; }
        let addition = |id: &str| {
            let row = master.grow(id);
            engine_core::s(&row["growType"]).rsplit('_').next() == Some("LessonAdd")
                && engine_core::n(&row["value"]) > 0
        };
        for (i, want) in self.grows.iter().enumerate() {
            if actual[i] == want.as_ref() { continue; }
            if !addition(want) { return false; }
            let Some(j) = actual[i..].iter().take_while(|id| addition(id))
                .position(|&id| id == want.as_ref()) else { return false; };
            actual.swap(i, i + j);
        }
        true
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
                want.matches(e.card(pile[pos]), &e.master).then_some(pos)
            } else {
                pile.iter().enumerate().position(|(i,&c)| !used[i] && want.matches(e.card(c), &e.master))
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
    hold: Vec<(u64, i32)>,
    pile_lens: [usize; 4],
    drinks_rem: i32,
}

type ReplaySim = engine_core::sim::SimCore<
    engine_core::sim::NoopObserver,
    engine_core::sim::ExplicitQueueSelect,
>;

impl SimScreenCheck {
    fn from_screen(s: &ReplayScreen) -> Self {
        let face = |f: &ReplayFace| {
            let mut h: u64 = 0xcbf29ce484222325;
            for &byte in f.id.as_bytes() {
                h ^= byte as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            (h, f.up)
        };
        Self {
            turn: s.turn,
            counters: s.counters,
            hand: s.hand.iter().map(face).collect(),
            hold: s.piles[2].iter().map(face).collect(),
            pile_lens: [s.piles[0].len(), s.piles[1].len(), s.piles[2].len(), s.piles[3].len()],
            drinks_rem: s.drinks.len() as i32,
        }
    }

    #[inline]
    fn matches(&self, sim: &ReplaySim) -> bool {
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
        // Hold order is not public. Compare counts of each distinct face
        // without sorting or copying the entire simulated card pool.
        self.hold.iter().enumerate().all(|(i, &face)| {
            self.hold[..i].contains(&face) ||
                (0..sim.hold_len()).filter(|&slot| sim.held_card_face(slot) == Some(face)).count()
                    == self.hold[i..].iter().filter(|&&f| f == face).count()
        })
    }

    /// A drink can tutor a card or a play can move it to Hold. Audit the
    /// missing answer in the simulator, independently of its predicted
    /// ranking. None keeps this seed for the full audit. Only a uniquely
    /// matching physical branch may be used to filter later draws.
    fn try_transfer(&self, sim: &mut ReplaySim, action: i32) -> Option<bool> {
        use engine_core::sim::FastErr;
        let parent = sim.clone();
        sim.selector_mut().set_choices(Vec::new());
        match sim.step(action) {
            Ok(()) | Err(FastErr::ScoreLimit) => {
                return (sim.unmodeled_len() == 0).then(|| self.matches(sim));
            }
            Err(FastErr::SelectRequired) if sim.unmodeled_len() == 0 => {}
            Err(_) => return None,
        }
        let count = sim.selector().pending_single_count()?;
        if !(1..=64).contains(&count) { return None; }
        let mut hit = None;
        for index in 0..count {
            sim.reset_state_from(&parent);
            sim.step_with_selects(action, vec![vec![index]]).ok()?;
            if sim.unmodeled_len() != 0 { return None; }
            if self.matches(sim) {
                if hit.is_some() { return None; }
                hit = Some(sim.clone());
            }
        }
        if let Some(next) = hit {
            *sim = next;
            Some(true)
        } else {
            Some(false)
        }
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
            || !self.hand.iter().zip(&e.pools.hand).all(|(f,&c)| f.matches(e.card(c), &e.master))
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
                        if used & bit == 0 && f.matches(card, &e.master) { used |= bit; return true; }
                    }
                    false
                })
            } else {
                faces.chunk_by(|a,b| a == b).all(|group| {
                    pile.iter().filter(|&&c| group[0].matches(e.card(c), &e.master)).count() == group.len()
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

/// Outcome of comparing the command actually completed on the wire against
/// the issued command. Inferred answers never become explicit wire history.
pub(crate) enum CommandReceipt {
    Unmatched,
    Confirmed,
    Implicit { prompts: usize },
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
    // Static opening metadata for the proven draw filter and proposal index.
    deck_len: usize,
    draw_cnt: usize,
    id_map: HashMap<String, u16>,
    deck_id_idx: Vec<u16>,
    is_init_flags: Vec<u8>,
    has_any_init: bool,
    prev_obs_hold_faces: Vec<(String, i32)>,
    candidates: Vec<(u32, u8)>,
    history: Vec<HistoryStep>,
    replay_screens: Vec<ReplayScreen>,
    replay_cursor: usize,
    replay_hits: Vec<(u32, u8)>,
    replay_pass_screens: usize,
    replay_fresh_start: usize,
    // Proposals never replace the exhaustive bank or advance its cursor.
    price_seeds: Vec<(u32, u8)>,
    deal_index: Option<deal_index::DealIndex>,
    pub(crate) pending_action: Option<RecordedCommand>,
    locked_missing_prompt: Option<String>,
    pub scan_ms: f64,
}

impl SeedTracker {
    pub fn is_locked(&self) -> bool {
        self.locked_engine.is_some()
    }

    pub(crate) fn waiting_for_select(&self) -> bool {
        self.locked_missing_prompt.is_some()
    }

    pub(crate) fn online_auto_deck_hold(&self) -> Option<usize> {
        (self.online_hosted && self.deck_len > 0).then_some(self.deck_len)
    }

    pub(crate) fn sync_public_gauges(&mut self, public: &Engine, hosted_clock: bool) -> bool {
        self.locked_engine.as_mut().is_some_and(|e| correct_public_gauges(e, public, hosted_clock))
    }

    pub fn candidate_count(&self) -> usize {
        if self.locked_engine.is_some() {
            1
        } else {
            self.candidates.len()
        }
    }

    pub(crate) fn certified_screen(&self, obs: &Value) -> bool {
        !self.failed && self.pending_action.is_none() && !self.replay_screens.is_empty()
            && self.locked_seed.zip(self.locked_burn).is_some()
            && self.locked_engine.as_ref().is_some_and(|board|
                ReplayScreen::read(obs).is_some_and(|screen| screen.matches(board)))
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
        let mut opening = if n > OPENING_PASS_LIMIT && self.history.is_empty() {
            let check = SimScreenCheck::from_screen(&self.replay_screens[0]);
            self.template.as_ref().and_then(|tpl| {
                engine_core::sim::SimCore::try_from_engine_with(
                    tpl, engine_core::sim::NoopObserver, engine_core::sim::ExplicitQueueSelect::default()
                ).ok().map(|sim| (sim.clone(), sim, check))
            })
        } else { None };
        let mut sample = |bank: &[(u32, u8)]| {
            // A support upgrade on the first hand can leave only a tiny
            // fraction of the schedule/face matches. Spend the sample slice
            // on cheap rejections and keep the full verifier for positives.
            let attempts = bank.len().min(count * if opening.is_some() { 512 } else { 4 });
            for i in 0..attempts {
                if worlds.len() == count || Instant::now() >= until { break; }
                let ordinal = if attempts == count * 512 {
                    (i % count) * 512 + i / count
                } else { i };
                let key = bank[price_grid_slot(bank.len(), offset, attempts, ordinal)];
                if seeds.contains(&key) { continue; }
                if let Some((root, work, check)) = opening.as_mut() {
                    work.reset_state_from(root);
                    let mut rng = key.0.max(1);
                    for _ in 0..key.1 { advance(&mut rng); }
                    work.shuffle_deck_with_rng(rng);
                    if work.fire_opening_audition_entry().is_err() || !check.matches(work) { continue; }
                }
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
            let before = &self.replay_screens[i];
            // Some hosted drinks silently tutor a card directly into the hand.
            // Audit the completed command, including all physical alternatives.
            let transfer = step.action < -1 && step.selects.is_empty() && screen.hand.len() > before.hand.len();
            if let Some(n) = hosted.filter(|_| transfer || step.possible_silent_hand_hold(before)) {
                let parent = board.clone();
                let result = if transfer {
                    // A forecast is never evidence for eliminating another seed.
                    board.step_with_selects(step.action, Vec::new())
                } else {
                    engine_core::search::replay_hosted_probe(board, step.action, n)
                };
                if let Err(error) = result {
                    let cap = Instant::now() + SELECT_AUDIT_SLICE;
                    let until = deadline.map_or(cap, |d| d.min(cap));
                    *board = audit_one_select(&parent, step.action, &error, screen, if transfer { 64 } else { 8 }, until)
                        .map_err(|e| (i + 1, e))?.0;
                    continue;
                }
                if !board.unsupported.is_empty() { return Err((i + 1, Unproven)); }
            } else if let Some(n) = hosted.filter(|_| step.selects.is_empty()) {
                if let Err(err) = engine_core::search::replay_hosted_probe(board, step.action, n) {
                    // An unclassified prompt (e.g. from a triggered effect)
                    // cannot eliminate a deal solely because it needs a choice.
                    let issue = if err.starts_with("SELECT_REQUIRED ") { Unproven } else { Rejected("command") };
                    return Err((i + 1, issue));
                }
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

    /// Consumes the tracker so a board reconstructed using *later* evidence
    /// cannot advance the live policy. Used only by offline replay diagnosis.
    pub(crate) fn diagnostic_root(mut self, prefix: usize, obs: &Value) -> Option<Engine> {
        if self.failed || !self.is_locked() || self.history.len() < prefix { return None; }
        let screen = ReplayScreen::read(obs)?;
        let board = if prefix == self.history.len() {
            self.locked_engine.take()?
        } else {
            self.history.truncate(prefix);
            self.replay_screens.truncate(prefix + 1);
            self.replay_public_checked(self.locked_seed?, self.locked_burn?, None).ok()?
        };
        screen.matches(&board).then_some(board)
    }

    fn retire_replay(&mut self) {
        self.failed = true;
        self.locked_engine = None;
        self.locked_seed = None;
        self.locked_burn = None;
        self.lock_turn = None;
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
                        .find(|&pos| face.matches(board.card(board.pools.deck[pos]), &board.master))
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
        let prefix = if topup.is_none() {
            QueuePrefix::new(deck_id_idx, is_init_flags, draw_cnt, &strips)
        } else { None };
        let filtered: Vec<(u32, u8)> = self.candidates.par_iter().with_min_len(2048).copied().filter(|&(seed, burn)| {
            let rng = if let Some((_, j)) = jumps.iter().find(|(jb, _)| *jb == burn) {
                j.state(seed.max(1))
            } else {
                let mut r = seed.max(1);
                for _ in 0..burn { advance(&mut r); }
                r
            };
            if let Some(prefix) = &prefix { return prefix.matches(rng); }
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
        // An upgraded opening hand can be highly informative even without
        // another draw. Filter mid-sized banks on the compact simulator first.
        // For a very large bank wait for evidence from another command.
        let deadline = if self.candidates.len() > LARGE_REPLAY_BANK {
            if self.history.is_empty() && self.candidates.len() > OPENING_PASS_LIMIT { return; }
            // Once T2+ public hand evidence is available, grant a larger slice (up to 550ms)
            // so thread-detached zero-alloc replay finishes certifying large non-top-draw banks
            // (e.g. T1 DeckRandom inserts) on T2/T3 instead of dragging across 6 turns.
            let cur_turn = self.replay_screens.last().map_or(1, |s| s.turn);
            let cap_ms = if cur_turn >= 2 { 550 } else { 180 };
            deadline.min(Instant::now() + Duration::from_millis(cap_ms))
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
            // A compact pass can rule out hypotheses, never certify them.
            // Avoid a full wire reconstruction for thousands of matching but
            // uninformative deals. Recheck a narrowed bank below, including
            // *every* survivor when it becomes small enough to be actionable.
            let compact_only = end > LARGE_REPLAY_BANK && sim_tpl_ref.is_some();
            let worker = || {
                let local_tpl = if !compact_only && end - start >= 64 { Some(tpl.detach_for_thread()) } else { None };
                let use_tpl = local_tpl.as_ref().unwrap_or(tpl);
                let mut board = use_tpl.clone();
                let mut sim_work = sim_tpl_ref.cloned();
                let mut hits = CandidateRuns::default();
                while Instant::now() < deadline {
                    let lo = cursor.fetch_add(batch_sz, Ordering::Relaxed) as usize;
                    if lo >= end { break; }
                    for &(seed, burn) in &self.candidates[lo..(lo + batch_sz as usize).min(end)] {
                        let jump = jumps.iter().find(|(jb, _)| *jb == burn).map(|(_, j)| j);
                        if let (Some(tpl_s), Some(sw)) = (sim_tpl_ref, sim_work.as_mut()) {
                            sw.reset_state_from(tpl_s);
                            // An interrupted Select may have left its queue armed.
                            *sw.selector_mut() = Default::default();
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
                                for (step, scr) in self.history.iter().zip(&sim_screens_ref[1..]) {
                                    let held = !step.revealed_hold.is_empty();
                                    if held && hosted.is_none() { break; }
                                    // A response-free command usually has no Select at all.
                                    // Try strict execution first. Any missing hosted answer
                                    // goes through the silent-choice audit, never a rejection.
                                    sw.selector_mut().auto_deck_hold_init_len = None;
                                    sw.selector_mut().verify_hosted_hold = false;
                                    if hosted.is_some() && step.selects.is_empty()
                                        && (held || step.direct_hand_hold || step.action < -1 && scr.hand.len() > sw.hand_len()) {
                                        match scr.try_transfer(sw, step.action) {
                                            Some(true) => continue,
                                            Some(false) => sim_rejected = true,
                                            None => {}
                                        }
                                        break;
                                    }
                                    let step_ok = sw.step_with_selects(step.action, step.selects.clone()).is_ok();
                                    if sw.unmodeled_len() != 0 || (!step_ok && hosted.is_some()) {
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
                        if compact_only || !matches!(self.replay_public_checked_into(use_tpl, &mut board, seed, burn, jump, Some(deadline)), Err((_, ReplayIssue::Rejected(_)))) {
                            hits.values.push((seed, burn));
                        }
                    }
                    hits.finish_range();
                }
                hits
            };
            let threads = (end - start).div_ceil(8).min(24);
            let parts = if threads == 1 { vec![worker()] } else {
                std::thread::scope(|s| {
                    let workers: Vec<_> = (1..threads).map(|_| s.spawn(&worker)).collect();
                    let mut parts = Vec::with_capacity(threads);
                    parts.push(worker());
                    parts.extend(workers.into_iter().map(|w| w.join().unwrap()));
                    parts
                })
            };
            self.replay_cursor = (cursor.into_inner() as usize).min(end);
            if self.replay_cursor == start { return; }
            if start == 0 { self.replay_pass_screens = generation; }
            CandidateRuns::merge(parts, &mut self.replay_hits);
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
            debug_assert!(self.candidates.is_sorted());
            if self.candidates.is_empty() { self.retire_replay(); return; }
            if self.candidates.len() == 1 || (compact_only && self.candidates.len() <= LARGE_REPLAY_BANK) {
                self.replay_pass_screens = 0;
            }
        }
    }

    /// Offline explicit-root setup only. Finish pending work on the already
    /// observed screen, not another command. A complete ambiguous pass stays
    /// ambiguous; an interrupted pass never becomes a certificate.
    #[cfg(test)]
    pub(crate) fn finish_probe_audit(&mut self, obs: &Value, deadline: Instant) {
        while !self.failed && !self.is_locked() && Instant::now() < deadline {
            if self.scan_state.is_none() &&
                ((self.history.is_empty() && self.candidates.len() > OPENING_PASS_LIMIT)
                || (self.replay_cursor == 0 && self.replay_pass_screens == self.replay_screens.len())) {
                break;
            }
            self.sync_verified(obs, deadline);
        }
    }

    /// Settle the preceding wire command, then authenticate the next non-Select screen.
    /// `issued` is used only to compare receipts, never to pick a hidden answer.
    pub(crate) fn sync_obs(
        &mut self,
        idx: &BenchMasterIndex,
        obs: &Value,
        loadout: &Value,
        scan_slice_ms: u64,
        issued: Option<RecordedCommand>,
    ) -> CommandReceipt {
        if self.failed { return CommandReceipt::Unmatched; }
        let deadline = Instant::now() + Duration::from_millis(scan_slice_ms);
        let hold = extract_pool_faces(obs, "hold");
        let mut receipt = CommandReceipt::Unmatched;
        if let Some(RecordedCommand { action, selects }) = self.pending_action.take() {
            let revealed_hold = if selects.is_empty() {
                diff_added_faces(&self.prev_obs_hold_faces, &hold)
            } else { Vec::new() };
            let direct_hand_hold = self.online_hosted && !self.is_locked() && action >= 0 && selects.is_empty()
                && self.replay_screens.last().and_then(|s| s.hand.get(action as usize))
                    .is_some_and(|face| HistoryStep::hand_hold_effect(&idx.master, face));
            let step = HistoryStep { action, selects, revealed_hold, direct_hand_hold };
            let expected = issued.filter(|c| c.action == action).map(|c| c.selects);
            if let Some(missing) = self.locked_missing_prompt.take() {
                let cap = Instant::now() + SELECT_AUDIT_SLICE;
                let until = if scan_slice_ms == 0 && expected.is_some() { cap } else { deadline.min(cap) };
                let Some((board, result)) = self.resolve_implicit(&step, &missing, obs, expected, until) else {
                    self.retire_replay();
                    return CommandReceipt::Unmatched;
                };
                self.locked_engine = Some(board);
                receipt = result;
            } else if expected.as_ref() == Some(&step.selects) {
                receipt = CommandReceipt::Confirmed;
            }
            self.history.push(step);
        }
        self.prev_obs_hold_faces = hold;
        if !self.initialized {
            self.setup_turn1_scan(idx, obs, loadout);
            if self.failed { return CommandReceipt::Unmatched; }
        }
        self.sync_verified(obs, deadline);
        if self.is_locked() { receipt } else { CommandReceipt::Unmatched }
    }

    fn resolve_implicit(&self, step: &HistoryStep, missing: &str, obs: &Value,
        expected: Option<Vec<Vec<usize>>>, until: Instant) -> Option<(Engine, CommandReceipt)> {
        let parent = self.locked_engine.as_ref()?;
        let mut trial = parent.clone();
        let hosted = self.online_auto_deck_hold();
        let Some(n) = hosted.filter(|_| step.selects.is_empty()) else {
            return replay_step_resilient(&mut trial, step, hosted)
                .then_some((trial, CommandReceipt::Unmatched));
        };
        let single_index = expected.as_deref().and_then(|p| match p {
            [pick] => match pick.as_slice() { [i] => Some(*i), _ => None }, _ => None,
        });
        match engine_core::search::replay_hosted_command(&mut trial, step.action, n, expected) {
            Ok(facts) => {
                // The server's final tie break can differ on generated copies.
                // Reconstruct the already completed pick only when exactly one
                // physical branch matches the whole received screen. Retire
                // the old suffix even on a score tie.
                let ranked = facts.ranked_hold || facts.ranked_tutor;
                if ranked && !ReplayScreen::read(obs)?.matches(&trial) {
                    let (actual, _) = resolve_past_select(parent, step.action, missing, obs, until)?;
                    return Some((actual, CommandReceipt::Unmatched));
                }
                let receipt = if facts.matched_issued {
                    let extended = ranked || facts.prompts > 1;
                    CommandReceipt::Implicit { prompts: if extended { facts.prompts } else { 0 } }
                } else { CommandReceipt::Unmatched };
                Some((trial, receipt))
            }
            Err(_) => {
                let (board, index) = resolve_past_select(parent, step.action, missing, obs, until)?;
                let receipt = if single_index == Some(index) {
                    CommandReceipt::Implicit { prompts: 0 }
                } else { CommandReceipt::Unmatched };
                Some((board, receipt))
            }
        }
    }

    /// On SELECT_REQUIRED the locked board stays at the parent until all picks are known.
    pub fn record_action(&mut self, obs: &Value, action: &Value) {
        if self.failed { return; }
        let op = action.get(0).and_then(Value::as_str).unwrap_or("");
        if op == "select" {
            let Some(command) = self.pending_action.as_mut() else { self.retire_replay(); return; };
            let picks = action.get(1).and_then(Value::as_array).into_iter().flatten()
                .filter_map(|v| v.as_u64().map(|x| x as usize)).collect();
            command.selects.push(picks);
        } else {
            let code = if let Some(board) = &self.locked_engine {
                obs_action_to_engine_code(board, obs, action)
            } else if let Some(tpl) = &self.template {
                if op == "drink" {
                    action.get(1).and_then(Value::as_u64).and_then(|slot| {
                        replay_drink_slot(obs.get("drinks")?.as_array()?, slot as usize,
                            tpl.drinks.iter().enumerate().map(|(di, d)| {
                                let code = -2 - di as i32;
                                let spent = self.history.iter().filter(|s| s.action == code).count() as i32;
                                (d.id(), d.uses - spent)
                            }))
                    })
                } else { obs_action_to_engine_code(tpl, obs, action) }
            } else { None };
            let Some(action) = code else { self.retire_replay(); return; };
            self.pending_action = Some(RecordedCommand { action, selects: Vec::new() });
        }
        if let (Some(mut trial), Some(command)) = (self.locked_engine.clone(), &self.pending_action) {
            match trial.step_with_selects(command.action, command.selects.clone()) {
                Ok(()) => {
                    self.locked_engine = Some(trial);
                    self.locked_missing_prompt = None;
                }
                Err(msg) if msg.starts_with("SELECT_REQUIRED ") => self.locked_missing_prompt = Some(msg),
                Err(_) => self.retire_replay(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn visible_lesson_adds_commute_only_within_their_batch() {
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        let mut tables = data!({});
        for &table in REQUIRED_TABLES { tables[table] = data!([]); }
        tables["ProduceCardGrowEffect"] = data!([
            {"id":"a","effectType":"LessonAdd","value":3},
            {"id":"b","effectType":"LessonAdd","value":30},
            {"id":"c","effectType":"CostAdd","value":1}
        ]);
        let master = Master::from_pack(data!({"version":2,"tables":tables,"rules":{}})).unwrap();
        let face = ReplayFace::read(&serde_json::json!({"id":"p","g":["a","c","a","b","a"]})).unwrap();
        assert!(face.same_additions(["a","c","b","a","a"].into_iter(), &master));
        for bad in [["a","c","b","b","a"], ["a","a","c","b","a"], ["b","c","a","a","a"]] {
            assert!(!face.same_additions(bad.into_iter(), &master));
        }
        assert!(!face.same_additions(["a","c","a","b"].into_iter(), &master));
    }
    use crate::policy::{open_plan::OpenPlan, ObsTracker, PimcConfig};

    fn session_with_route(tracker: SeedTracker, commands: Vec<RecordedCommand>, score: i32) -> ObsTracker {
        let turn = tracker.locked_engine.as_ref().unwrap().turn;
        let mut session = ObsTracker::default();
        session.seed_tracker = tracker;
        session.open_plan = OpenPlan::new(engine_core::search::route::RouteResult {
            commands, score, rollouts: 0, exhaustive: true,
        }, turn);
        session
    }

    fn settle(session: &mut ObsTracker, idx: &BenchMasterIndex, obs: &Value, lo: &Value) {
        let issued = session.open_plan.issued.take();
        let receipt = session.seed_tracker.sync_obs(idx, obs, lo, 0, issued);
        session.open_plan.confirm(receipt);
    }

    #[test]
    fn queue_prefix_matches_a_full_shuffle_and_initial_partition() {
        let mut rng = 0x918d_a271;
        for length in [4, 8, 16, 23, 32, 64] {
            let ids = (0..length).map(|i| 1 + (i % 9) as u16).collect::<Vec<_>>();
            for count in 0..=4 {
                let flags = (0..length).map(|i| u8::from(i < count)).collect::<Vec<_>>();
                for draw in [1, 3, 4] {
                    for _ in 0..60 {
                        advance(&mut rng);
                        let (q, n, _) = queue_after_burn(rng, length, &ids, &flags, count != 0, draw);
                        let mut strips = Vec::new();
                        for i in (0..n).step_by(8) {
                            let take = (n - i).min(8);
                            let mut labels = [0; 16];
                            labels[..take].copy_from_slice(&q[i..i + take]);
                            strips.push((i, take, labels));
                            let prefix = QueuePrefix::new(&ids, &flags, draw, &strips);
                            if count > draw {
                                assert!(prefix.is_none());
                                continue;
                            }
                            let prefix = prefix.unwrap();
                            assert!(prefix.matches(rng));
                            let other = rng ^ 0x7ac4_52e1;
                            let (r, _, _) = queue_after_burn(other, length, &ids, &flags, count != 0, draw);
                            assert_eq!(prefix.matches(other), q[..i+take] == r[..i+take]);
                            let mut false_strip = strips.clone();
                            false_strip.last_mut().unwrap().2[take - 1] += 1;
                            assert!(!QueuePrefix::new(&ids, &flags, draw, &false_strip).unwrap().matches(rng));
                        }
                    }
                }
            }
        }
        let compile = |ids: &[u16], start, take| QueuePrefix::new(ids, &[0; 5], 3, &[(start,take,[1;16])]);
        assert!(compile(&[1;5], 1, 1).is_none());
        assert!(compile(&[1;5], 0, 3).is_none());
        assert!(compile(&[0;5], 0, 1).is_none());
        assert!(compile(&[1;5], 0, 0).is_none());
    }

    #[test]
    fn merging_candidate_ranges_preserves_duplicates_burn_order_and_resumption() {
        // Include sparse and dense claims, empty ranges and chunks that split
        // a sequence of equal seeds with different burn counts.
        for width in [1usize, 2, 3, 4, 37, 256, 8192] {
            let mut oracle = vec![(1u32, 3u8)];
            let mut joined = oracle.clone();
            for pass in 0..3 {
                let mut parts: Vec<_> = (0..7).map(|_| CandidateRuns::default()).collect();
                let mut rng = 1234;
                for i in 0..(8192usize.div_ceil(width) + 1) {
                    advance(&mut rng);
                    let p = &mut parts[rng as usize % 7];
                    if i % 5 != 1 {
                        for value in i * width..((i + 1) * width).min(8192) {
                            let seed = 2 + pass * 2048 + value as u32 / 4;
                            let pair = (seed, [2, 4, 4, 9][value % 4]);
                            oracle.push(pair);
                            p.values.push(pair);
                        }
                    }
                    p.finish_range();
                }
                CandidateRuns::merge(parts, &mut joined);
                assert_eq!(oracle, joined);
            }
        }
    }

    #[test]
    fn ordered_candidate_chunks_match_a_scalar_scan_on_adjacent_intervals() {
        let kernel = Arc::new(opening::OpeningScan::new(
            [1, 0, 0], &[0, 0], &[3, 7], &[1, 2], &[0, 0], &[1, 0], &[1], &[0],
        ));
        let mut tracker = SeedTracker::default();
        let mut expected = Vec::new();
        for (lo, hi) in [(3, 70_519), (70_519, 245_010), (u64::from(u32::MAX) - 98_000, 1 << 32)] {
            kernel.scan(lo, hi, &mut expected);
            tracker.scan_state = Some(Turn1ScanState {
                next_seed: lo, end_seed: hi - 1, kernel: Arc::clone(&kernel),
            });
            assert!(!tracker.advance_turn1_scan(Instant::now()));
            assert_eq!(tracker.scan_state.as_ref().unwrap().next_seed, lo);
            assert!(tracker.advance_turn1_scan(Instant::now() + Duration::from_secs(5)));
            assert_eq!(tracker.candidates, expected);
        }
    }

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
        active.scan_state = None;
        active.candidates = vec![(25,7)];
        let mut bank = active.clone();
        active.sync_obs(&idx, &before, &lo, 500, None);
        bank.sync_obs(&idx, &before, &lo, 0, None);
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
        contradicted.sync_obs(&idx, &wrong, &lo, 500, None);
        assert!(contradicted.failed && !contradicted.is_locked());
        let mut different = active.clone();
        let mut alternate = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
        alternate.step(&play).unwrap();
        alternate.step(&json!(["select",[other]])).unwrap();
        let different_screen = alternate.public_obs();
        let planned = RecordedCommand { action: 0, selects: vec![vec![pick]] };
        let receipt = different.sync_obs(&idx, &different_screen, &lo, 500, Some(planned));
        assert!(matches!(receipt, CommandReceipt::Unmatched));
        assert_eq!(different.locked_engine.as_ref().unwrap().pools.hand, explicit.locked_engine.as_ref().unwrap().pools.hand);
        for tracker in [&mut active, &mut bank] {
            tracker.sync_obs(&idx, &next, &lo, 500, None);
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
            let mut session = session_with_route(certified.clone(), tape.clone(), quote);
            let menu = before["legal"].as_array().unwrap();
            let first = session.decide_open(&before, menu, 0, &cfg, &mut 1, Instant::now()).unwrap();
            assert_eq!(first.action, play);
            session.record_action(&before, &play);
            if aligned {
                // The same server may instead show a real prompt. Send the exact cached
                // answer and keep the price only when that explicit receipt agrees.
                let mut prompted = session.clone();
                let answer = crate::policy::decide_action(&idx, &prompt, &lo, &mut prompted, &mut 1, &cfg).unwrap();
                assert_eq!(answer.action, json!(["select", [pick]]));
                prompted.record_action(&prompt, &answer.action);
                settle(&mut prompted, &idx, &next, &lo);
                let d = prompted.decide_open(&next, next["legal"].as_array().unwrap(), 0,
                    &cfg, &mut 1, Instant::now()).unwrap();
                assert_eq!(d.action, json!(["end"]));
                assert_eq!(d.meta["routeRepriced"], false);
                assert_eq!(d.meta["planScore"], end.score_of());
            } else {
                session.open_plan.issued.as_mut().unwrap().selects[0][0] = other;
            }
            settle(&mut session, &idx, &next, &lo);
            assert!(session.seed_tracker.is_locked() && session.seed_tracker.history.last().unwrap().selects.is_empty());
            let choice = session.decide_open(&next, next["legal"].as_array().unwrap(), 0, &cfg, &mut 1, Instant::now());
            if aligned {
                let d = choice.unwrap();
                assert_eq!(d.meta["routeRepriced"], true);
                assert_eq!(d.meta["provenOptimal"], false);
                assert_eq!(d.meta["silentSuffixPrompts"], 1);
                assert_eq!(d.meta["planScore"], end.score_of());
                assert_eq!((d.action, d.rollouts), (json!(["end"]), 0));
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
            let parent = judge.engine_ref().clone();
            let mut tracker = SeedTracker { online_hosted:true, ..Default::default() };
            tracker.setup_turn1_scan(&idx, &before, &lo);
            tracker.scan_state = None;
            tracker.candidates = vec![(7,7),(25,7)];
            tracker.sync_obs(&idx, &before, &lo, 500, None);
            assert_eq!(tracker.candidates.len(), 2);
            let play = json!(["play",0]);
            tracker.record_action(&before, &play);
            judge.step(&play).unwrap();
            assert!(judge.public_obs()["select"]["cards"].as_array().unwrap().len() >= 2);
            judge.step(&json!(["select",[1]])).unwrap(); // only the judge gets the choice
            let after = judge.public_obs();
            assert_eq!(after["hold"].as_array().unwrap().len(), 1, "this case requires a still-visible held card");
            let held = extract_pool_faces(&after, "hold");
            let mut previous = ReplayScreen::read(&before).unwrap();
            // A turn-end support upgrade may expire after the selection.
            for face in &mut previous.hand { face.up += 1; }
            assert!(HistoryStep::hand_hold_effect(&idx.master, &ReplayScreen::read(&before).unwrap().hand[0]));
            let step = HistoryStep { action:0, selects:Vec::new(), revealed_hold:held, direct_hand_hold:false };
            assert!(step.possible_silent_hand_hold(&previous));
            let released = HistoryStep { revealed_hold: Vec::new(), direct_hand_hold:true, ..step };
            assert!(released.possible_silent_hand_hold(&previous));
            let mut sim = ReplaySim::try_from_engine_with(&parent,
                engine_core::sim::NoopObserver, Default::default()).unwrap();
            let screen = SimScreenCheck::from_screen(&ReplayScreen::read(&after).unwrap());
            assert_eq!(screen.try_transfer(&mut sim, 0), (!twins).then_some(true));
            tracker.sync_obs(&idx, &after, &lo, 0, None);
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
                let original = tracker.clone().diagnostic_root(0, &before).unwrap();
                assert_eq!(original.rng, parent.rng);
                assert!(tracker.clone().diagnostic_root(1, &before).is_none());
                assert!(tracker.clone().diagnostic_root(2, &after).is_none());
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
        let cfg = PimcConfig { mode:"seedlock-fast".into(), ..Default::default() };
        for (ambiguous, explicit, matches_plan) in [(false,false,true), (true,false,true), (false,false,false), (false,true,false)] {
            let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
            let before = judge.public_obs();
            let parent = judge.engine_ref().clone();
            let tracker = SeedTracker { initialized:true, online_hosted:true, deck_len:12, locked_seed:Some(25), locked_burn:Some(7),
                replay_screens:vec![ReplayScreen::read(&before).unwrap()], locked_engine:Some(parent.clone()), ..Default::default() };
            let drink = json!(["drink",0]);
            judge.step(&drink).unwrap();
            let prompt = judge.public_obs();
            let choices = prompt["select"]["cards"].as_array().unwrap();
            let pick = choices.iter().position(|c| (c["id"] == "a") == ambiguous).unwrap();
            let planned = if matches_plan { pick } else { (pick + 1) % choices.len() };
            let line = vec![RecordedCommand { action:-2, selects:vec![vec![planned]] },
                RecordedCommand { action:-1, selects:Vec::new() }];
            let quote = engine_core::search::route::replay_route_score(&parent, &line, Some(12)).unwrap();
            let mut session = session_with_route(tracker, line, quote);
            let d = session.decide_open(&before, before["legal"].as_array().unwrap(), 0, &cfg, &mut 1, Instant::now()).unwrap();
            assert_eq!(d.action, drink);
            session.record_action(&before, &d.action);
            let answer = json!(["select",[pick]]);
            if explicit { session.record_action(&prompt, &answer); }
            judge.step(&answer).unwrap();
            let next = judge.public_obs();
            let compact = ReplaySim::try_from_engine_with(&parent,
                engine_core::sim::NoopObserver, Default::default()).unwrap();
            let mut screen = SimScreenCheck::from_screen(&ReplayScreen::read(&next).unwrap());
            assert_eq!(screen.try_transfer(&mut compact.clone(), -2), (!ambiguous).then_some(true));
            screen.counters[0] += 1;
            assert_eq!(screen.try_transfer(&mut compact.clone(), -2), Some(false));
            settle(&mut session, &idx, &next, &lo);
            let tracker = &session.seed_tracker;
            if ambiguous {
                assert!(tracker.failed && !tracker.is_locked());
            } else {
                let board = tracker.locked_engine.as_ref().unwrap();
                assert_eq!(board.pools.deck, judge.engine_ref().pools.deck);
                assert_eq!(board.pools.hand, judge.engine_ref().pools.hand);
                assert_eq!(tracker.history.last().unwrap().selects.is_empty(), !explicit);
                let next_decision = session.decide_open(&next, next["legal"].as_array().unwrap(), 0, &cfg, &mut 1, Instant::now());
                if matches_plan {
                    let d = next_decision.unwrap();
                    assert_eq!(d.action, json!(["end"]));
                    assert_eq!(d.meta["routeRepriced"], true);
                    assert_eq!(d.meta["provenOptimal"], false);
                    assert_eq!(d.rollouts, 0);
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
    fn pondered_routes_require_the_actual_receipt_legal_menu_and_terminal_price() {
        use engine_core::{data, master_pack::REQUIRED_TABLES, search::route::RouteResult, Master};
        use serde_json::json;
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"water"}, {"id":"gain","produceDrinkEffectIds":["score"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"score","effectType":"ExamAggressive","effectValue1":75,"effectCount":1}]);
        let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap()));
        let lo = json!({"deck_cards":[],"drink_ids":["water","gain"],"parameters":[300,200,100]});
        let problem = crate::problem::BenchProblem { id:String::new(), name:String::new(), core:false, plan:"PLAN1".into(),
            stage:String::new(), turns:3, seeds:Vec::new(), loadout:lo.clone(), raw:Value::Null };
        let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
        let before = judge.public_obs();
        let root = judge.engine_ref().clone();
        let cmd = |action| RecordedCommand { action, selects:Vec::new() };
        let route = |actions: &[i32], score| RouteResult {
            commands: actions.iter().map(|&a| cmd(a)).collect(), score, rollouts:1, exhaustive:false,
        };
        let cfg = PimcConfig { mode:"seedlock-fast".into(), threads:1, ..Default::default() };
        let mut session = ObsTracker::default();
        session.seed_tracker = SeedTracker { initialized:true, online_hosted:true, deck_len:3,
            locked_seed:Some(25), locked_burn:Some(7), lock_turn:Some(1),
            replay_screens:vec![ReplayScreen::read(&before).unwrap()], locked_engine:Some(root),
            ..Default::default() };
        session.open_plan = OpenPlan::new(route(&[-2,-1,-1,-1], 0), 1);
        assert!(session.ponder_job(&cfg, 20, 3).is_none());
        let first = session.decide_open(&before, before["legal"].as_array().unwrap(), 0, &cfg, &mut 1, Instant::now()).unwrap();
        session.record_action(&before, &first.action);
        judge.step(&first.action).unwrap();
        let next = judge.public_obs();
        assert!(session.ponder_job(&cfg, 0, 3).is_none());
        assert!(session.ponder_job(&cfg, 20, 3).is_some());
        let mut waiting = session.clone();
        waiting.seed_tracker.locked_missing_prompt = Some("SELECT_REQUIRED".into());
        assert!(waiting.ponder_job(&cfg, 20, 3).is_none());
        let line = [-3,-1,-1,-1];
        let price = engine_core::search::route::replay_route_score(judge.engine_ref(), &route(&line, 0).commands, Some(3)).unwrap();
        assert!(price > 0);
        // A tied vote never substitutes its own commands. Only suppress
        // further background jobs if the original suffix still checks out.
        for fault in ["none", "no-vote", "price", "parent", "observation", "correction"] {
            let mut t = session.clone();
            let old_score = price + i32::from(fault == "price");
            let parent = if fault == "parent" { -1 } else { -2 };
            t.open_plan = OpenPlan::new(route(&line, old_score), 1);
            t.open_plan.issued = Some(cmd(parent));
            t.open_plan.offer(route(&[-1, -3, -1, -1], old_score), fault != "no-vote");
            settle(&mut t, &idx, &next, &lo);
            if fault == "correction" { t.open_plan.invalidate_price(); }
            let mut obs = next.clone();
            if fault == "observation" { obs["num"]["block"] = json!(-1); }
            let d = t.decide_open(&obs, next["legal"].as_array().unwrap(), 0, &cfg, &mut 1, Instant::now());
            if fault != "none" {
                assert!(d.is_none_or(|d| d.meta["ponderPaused"] != true), "{fault}");
                continue;
            }
            let d = d.unwrap();
            assert_eq!(d.action, json!(["drink",0]));
            assert_eq!(d.meta["ponderPaused"], true);
            assert_eq!(d.meta["provenOptimal"], false);
            assert_ne!(d.meta["independentAgreement"], true);
            t.record_action(&obs, &d.action);
            assert!(!t.skipped_ponder(0));
            assert!(t.skipped_ponder(30));
            assert!(t.ponder_job(&cfg, 30, 1).is_none());
            t.open_plan.invalidate_price();
            assert!(!t.skipped_ponder(30));
            assert!(t.ponder_job(&cfg, 30, 1).is_some());
        }
        for fault in ["none","menu","observation","price","parent","truncated","correction"] {
            let mut t = session.clone();
            let mut obs = next.clone();
            let mut legal = next["legal"].as_array().unwrap().clone();
            let mut trial = route(&line, price);
            match fault {
                "menu" => legal.retain(|a| a[0] != "drink"),
                "observation" => obs["num"]["block"] = json!(-1),
                "price" => trial.score += 1,
                "parent" => t.open_plan.issued.as_mut().unwrap().action = 0,
                "truncated" => { trial.commands.pop(); }
                _ => (),
            }
            t.open_plan.offer(trial, true);
            settle(&mut t, &idx, &next, &lo);
            if fault == "correction" { t.open_plan.invalidate_price(); }
            let d = t.decide_open(&obs, &legal, 0, &cfg, &mut 1, Instant::now());
            if fault == "none" {
                let received = d.unwrap();
                assert_eq!(received.action, json!(["drink",0]));
                assert_eq!(received.meta["ponderImproved"], true);
                assert_eq!(received.meta["planScore"], price);
            } else {
                assert!(d.is_none_or(|choice| choice.action == json!(["end"])), "{fault}");
            }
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
        let cfg = PimcConfig { mode:"seedlock-fast".into(), ..Default::default() };
        let tracker = SeedTracker { initialized:true, locked_seed:Some(25), locked_burn:Some(7),
            replay_screens:vec![ReplayScreen::read(&before).unwrap()], locked_engine:Some(root),
            ..Default::default() };
        let mut session = session_with_route(tracker, tape, old_score);
        let wire_menu = |obs: &Value| obs["legal"].as_array().unwrap().clone();
        let first = session.decide_open(&before, &wire_menu(&before), 0, &cfg, &mut 1, Instant::now()).unwrap();
        assert_eq!(first.meta["routeRepriced"], false);
        assert_eq!(first.meta["planScore"], old_score);
        session.record_action(&before, &first.action);
        judge.step(&first.action).unwrap();
        let mut next = judge.public_obs();
        settle(&mut session, &idx, &next, &lo);
        let mut public = judge.engine_ref().clone();
        public.set_status_value("review", 90, None);
        next["status"] = json!([["review",90,-1]]);
        assert!(session.seed_tracker.sync_public_gauges(&public, false));
        session.open_plan.invalidate_price();
        let legal = wire_menu(&next);
        for fault in ["truncated","bad select","wrong screen","illegal root","unissued"] {
            let mut t = session.clone();
            let mut obs = next.clone();
            let mut menu = legal.clone();
            match fault {
                "truncated" => { t.open_plan.commands.pop_back(); }
                "bad select" => { t.open_plan.commands.back_mut().unwrap().selects.push(vec![0]); }
                "wrong screen" => { obs["num"]["playable"] = json!(-1); }
                "illegal root" => { menu.retain(|a| a[0] != "drink"); }
                "unissued" => { t.open_plan.commands_at_search = t.open_plan.commands.len(); }
                _ => unreachable!(),
            }
            assert!(t.decide_open(&obs, &menu, 0, &cfg, &mut 1, Instant::now()).is_none(), "{fault}");
        }
        public.step_with_selects(-3, Vec::new()).unwrap();
        public.step_with_selects(-1, Vec::new()).unwrap();
        let d = session.decide_open(&next, &legal, 0, &cfg, &mut 1, Instant::now()).unwrap();
        assert_eq!(d.meta["routeRepriced"], true);
        assert_eq!(d.meta["provenOptimal"], false);
        assert_eq!(d.rollouts, 0);
        assert_eq!(d.meta["planScore"], public.score_of());
        assert!(public.score_of() > old_score);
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
        // Both shuffles deal g,f,e. Their remaining decks begin d,h,c and c,h,d.
        tracker.scan_state = None;
        tracker.candidates = vec![(7,7),(25,7)];
        tracker.sync_obs(&idx, &obs, &lo, 500, None);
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
        tracker.sync_obs(&idx, &obs, &lo, 0, None);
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
        tracker.sync_obs(&idx, &obs, &lo, 0, None);
        tracker.finish_probe_audit(&obs, Instant::now() + Duration::from_secs(1));
        assert_eq!(tracker.locked_seed, Some(25));
        // A later public face contradiction is not a license to inject the raw queue.
        obs["deck"][0]["u"] = json!(1);
        tracker.sync_obs(&idx, &obs, &lo, 500, None);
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
