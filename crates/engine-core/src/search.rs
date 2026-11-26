//! Lightweight in-process multi-threaded GNRPA + PIMC search (both open-info and blind-play).
//! Supports live Select sampling inside rollouts (strictly recorded for independent replay)
//! and cap-aware secondary ranking (save drinks -> keep stamina -> fewer turns).
use crate::model::next_rand;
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
        self.0 = i;
    }
}
type PolicyMap = HashMap<u64, f32, BuildHasherDefault<IdentityHasher>>;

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
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    // Bit 63 = 0 (normal action; Select codes set bit 63 = 1).
    let turn = (e.turn.clamp(0, 63) as u64) << 57;
    let stance = (e.stance.ty.clamp(0, 7) as u64) << 54;
    let play_slot = (e.play_count.clamp(0, 7) as u64) << 51;
    let dbl = (e.has("effectPlayCountBuff") as u64) << 50;
    let tag = if action == -1 {
        fnv1a(FNV_OFFSET ^ 0x1111_2222_3333_4444, b"__END__")
    } else if action >= 0 {
        let idx = action as usize;
        if let Some(&cid) = e.pools.hand.get(idx) {
            let card = e.card(cid);
            let h = fnv1a(FNV_OFFSET, card.id().as_bytes());
            h ^ ((card.upgrade_count().clamp(0, 15) as u64) << 44)
                ^ ((card.customize_count().clamp(0, 15) as u64) << 40)
        } else {
            FNV_OFFSET ^ (action as u64)
        }
    } else {
        let slot = (-2_i64 - action as i64) as usize;
        let id = e.drinks.get(slot).map(Drink::id).unwrap_or("");
        fnv1a(FNV_OFFSET ^ 0x9999_aaaa_bbbb_cccc, id.as_bytes())
    };
    (tag & 0x0003_ffff_ffff_ffff) | turn | stance | play_slot | dbl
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
    let h = fnv1a(effect_tag, card.id().as_bytes())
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
        if e.turn + 2 < e.limit_turn {
            -0.5
        } else {
            0.15
        }
    } else {
        let Some(&cid) = e.pools.hand.get(action as usize) else {
            return 0.0;
        };
        let id = e.card(cid).id();
        if id.contains("-trb-") || id.contains("-acc-") {
            return -1.8;
        }
        if e.turn + 1 >= e.limit_turn {
            if id.contains("-act-") {
                return 0.45;
            }
            if id.contains("-men-") {
                return -0.25;
            }
        } else if e.turn * 2 <= e.limit_turn && id.contains("-men-") {
            return 0.25;
        }
        0.0
    }
}

fn legal_actions_into(e: &mut Engine, out: &mut Vec<i32>) -> bool {
    out.clear();
    let mut has_card = false;
    let hand_len = e.pools.hand.len();
    for i in 0..hand_len {
        if e.can_play_card(i).unwrap_or(false) {
            out.push(i as i32);
            has_card = true;
        }
    }
    for (di, d) in e.drinks.iter().enumerate() {
        if d.uses > 0 {
            out.push(-2 - di as i32);
        }
    }
    out.push(-1);
    has_card
}

/// Lexicographic line quality: primary is score; on ties (especially score-capped
/// exams with limitBorder > 0), prefer saving drinks, keeping stamina, and fewer turns.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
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

#[derive(Clone, Default)]
struct SeqStep {
    chosen_idx: u16,
    codes: Vec<u64>,
    biases: Vec<f32>,
}

#[derive(Clone)]
struct RecordedCommand {
    action: i32,
    selects: Vec<Vec<usize>>,
}

#[derive(Clone)]
struct BestLine {
    rank: LineRank,
    first_action: i32,
    commands: Vec<RecordedCommand>,
    seq: Vec<SeqStep>,
}

impl BestLine {
    fn empty(default_action: i32) -> Self {
        Self {
            rank: LineRank::MIN,
            first_action: default_action,
            commands: Vec::new(),
            seq: Vec::new(),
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

struct LiveSelectCtx {
    policy_ptr: *const PolicyMap,
    prng: u32,
    seq: Vec<SeqStep>,
    recorded: Vec<Vec<usize>>,
}

thread_local! {
    static LIVE_SELECT: RefCell<Option<LiveSelectCtx>> = const { RefCell::new(None) };
}

struct LiveSelectGuard;
impl Drop for LiveSelectGuard {
    fn drop(&mut self) {
        LIVE_SELECT.with(|slot| {
            slot.borrow_mut().take();
        });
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

    LIVE_SELECT.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(ctx) = borrow.as_mut() else {
            return (0..min_u).collect();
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
                let id = card.id();
                let is_trouble = id.contains("-acc-") || id.contains("-trb-");
                let quality = if is_trouble {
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
        let mut codes = Vec::with_capacity(k + 1);
        let mut biases = Vec::with_capacity(k + 1);
        let mut weights = Vec::with_capacity(k + 1);
        let mut opt_idx = Vec::with_capacity(k + 1);

        for pick_no in 0..max_u {
            codes.clear();
            biases.clear();
            weights.clear();
            opt_idx.clear();
            let mut max_w = f32::NEG_INFINITY;

            for (i, &cid) in candidates.iter().enumerate() {
                if i < 64 && used[i] {
                    continue;
                }
                let code = select_candidate_code(e, etag, cid);
                let bias = if i < 32 { prior_bias[i] } else { 0.0 };
                let w = policy.get(&code).copied().unwrap_or(0.0) + bias;
                if w > max_w {
                    max_w = w;
                }
                codes.push(code);
                biases.push(bias);
                weights.push(w);
                opt_idx.push(Some(i));
            }
            if pick_no >= min_u {
                let code = select_stop_code(e, etag, pick_no);
                let bias = if destructive { 0.2 } else { -0.35 };
                let w = policy.get(&code).copied().unwrap_or(0.0) + bias;
                if w > max_w {
                    max_w = w;
                }
                codes.push(code);
                biases.push(bias);
                weights.push(w);
                opt_idx.push(None);
            }
            if opt_idx.is_empty() {
                break;
            }
            let chosen_opt = if opt_idx.len() == 1 {
                0
            } else {
                let mut total = 0.0f32;
                for w in &mut weights {
                    let p = (*w - max_w).clamp(-20.0, 0.0).exp();
                    *w = p;
                    total += p;
                }
                let mut r = sample_f32(&mut ctx.prng) * total;
                let mut sel = opt_idx.len() - 1;
                for (i, &p) in weights.iter().enumerate() {
                    r -= p;
                    if r <= 0.0 {
                        sel = i;
                        break;
                    }
                }
                ctx.seq.push(SeqStep {
                    chosen_idx: sel as u16,
                    codes: codes.clone(),
                    biases: biases.clone(),
                });
                sel
            };

            match opt_idx[chosen_opt] {
                Some(idx) => {
                    if idx < 64 {
                        used[idx] = true;
                    }
                    picked.push(idx);
                }
                None => break,
            }
        }
        picked.sort_unstable();
        ctx.recorded.push(picked.clone());
        picked
    })
}

fn playout(
    root: &Engine,
    policy: &PolicyMap,
    prng: &mut u32,
    root_filter: Option<&[i32]>,
    stats: &mut SearchStats,
) -> BestLine {
    playout_with_temp(root, policy, prng, root_filter, 1.0, stats)
}

fn playout_with_temp(
    root: &Engine,
    policy: &PolicyMap,
    prng: &mut u32,
    root_filter: Option<&[i32]>,
    inv_temp: f32,
    stats: &mut SearchStats,
) -> BestLine {
    let mut b = root.clone();
    b.select_live = true;
    b.select_fired = false;
    let mut actions = Vec::with_capacity(12);
    let mut weights = Vec::with_capacity(12);
    let mut seq = Vec::with_capacity(40);
    let mut commands = Vec::with_capacity(32);
    let mut first_action = -1;
    let mut depth = 0usize;

    // Install thread-local Select sampler ONCE per playout; only touch TLS on steps where select_fired == true.
    let init_seed = sample_u32(prng);
    LIVE_SELECT.with(|slot| {
        *slot.borrow_mut() = Some(LiveSelectCtx {
            policy_ptr: policy as *const PolicyMap,
            prng: init_seed,
            seq: Vec::new(),
            recorded: Vec::new(),
        });
    });
    let _guard = LiveSelectGuard;

    while !b.is_finished() && depth < 120 {
        let has_card = if depth == 0 {
            if let Some(allowed) = root_filter {
                actions.clear();
                actions.extend_from_slice(allowed);
                allowed.iter().any(|&a| a >= 0)
            } else {
                legal_actions_into(&mut b, &mut actions)
            }
        } else {
            legal_actions_into(&mut b, &mut actions)
        };
        if actions.is_empty() {
            break;
        }
        let mut codes = Vec::with_capacity(actions.len());
        let mut biases = Vec::with_capacity(actions.len());
        weights.clear();
        let mut max_w = f32::NEG_INFINITY;
        for &a in &actions {
            let code = move_code(&b, a);
            let bias = move_bias(&b, a, has_card);
            let w = (policy.get(&code).copied().unwrap_or(0.0) + bias) * inv_temp;
            if w > max_w {
                max_w = w;
            }
            codes.push(code);
            biases.push(bias);
            weights.push(w);
        }
        let mut total = 0.0f32;
        for w in &mut weights {
            let p = (*w - max_w).clamp(-20.0, 0.0).exp();
            *w = p;
            total += p;
        }
        let mut pick = sample_f32(prng) * total;
        let mut chosen = actions.len() - 1;
        for (i, &p) in weights.iter().enumerate() {
            pick -= p;
            if pick <= 0.0 {
                chosen = i;
                break;
            }
        }
        let act = actions[chosen];
        if depth == 0 {
            first_action = act;
        }
        let seq_before = seq.len();
        if actions.len() > 1 {
            seq.push(SeqStep {
                chosen_idx: chosen as u16,
                codes,
                biases,
            });
        }
        match b.step(act) {
            Ok(()) => {
                let selects = if b.select_fired {
                    b.select_fired = false;
                    LIVE_SELECT.with(|slot| {
                        let mut borrow = slot.borrow_mut();
                        let ctx = borrow.as_mut().unwrap();
                        if !ctx.seq.is_empty() {
                            seq.append(&mut ctx.seq);
                        }
                        std::mem::take(&mut ctx.recorded)
                    })
                } else {
                    Vec::new()
                };
                commands.push(RecordedCommand {
                    action: act,
                    selects,
                });
            }
            Err(_) => {
                seq.truncate(seq_before);
                if b.select_fired {
                    b.select_fired = false;
                    LIVE_SELECT.with(|slot| {
                        if let Some(ctx) = slot.borrow_mut().as_mut() {
                            ctx.recorded.clear();
                            ctx.seq.clear();
                        }
                    });
                }
                break;
            }
        }
        stats.steps += 1;
        depth += 1;
    }
    b.select_live = false;
    stats.rollouts += 1;
    if !b.is_finished() {
        return BestLine::empty(first_action);
    }
    BestLine {
        rank: LineRank::of(&b),
        first_action,
        commands,
        seq,
    }
}

fn adapt(policy: &mut PolicyMap, seq: &[SeqStep], alpha: f32) {
    let mut probs = Vec::with_capacity(12);
    for step in seq {
        if step.codes.len() <= 1 {
            continue;
        }
        probs.clear();
        let mut max_w = f32::NEG_INFINITY;
        for i in 0..step.codes.len() {
            let w = policy.get(&step.codes[i]).copied().unwrap_or(0.0) + step.biases[i];
            if w > max_w {
                max_w = w;
            }
            probs.push(w);
        }
        let mut sum = 0.0f32;
        for w in &mut probs {
            let e = (*w - max_w).clamp(-20.0, 0.0).exp();
            *w = e;
            sum += e;
        }
        if sum <= 0.0 {
            continue;
        }
        let inv = 1.0 / sum;
        for (i, &code) in step.codes.iter().enumerate() {
            let p = probs[i] * inv;
            let entry = policy.entry(code).or_insert(0.0);
            *entry -= alpha * p;
            if i == step.chosen_idx as usize {
                *entry += alpha;
            }
            *entry = entry.clamp(-12.0, 12.0);
        }
    }
}

fn nrpa_alpha(
    level: u8,
    policy: &PolicyMap,
    root: &Engine,
    prng: &mut u32,
    deadline: Instant,
    n_iter: usize,
    alpha: f32,
    root_filter: Option<&[i32]>,
    stats: &mut SearchStats,
) -> BestLine {
    if level == 0 {
        return playout(root, policy, prng, root_filter, stats);
    }
    let mut local_policy = policy.clone();
    let mut best = BestLine::empty(root_filter.and_then(|f| f.first().copied()).unwrap_or(-1));
    let iters = n_iter.max(1);
    for i in 0..iters {
        if i > 0 && Instant::now() >= deadline {
            break;
        }
        let cand = nrpa_alpha(
            level - 1,
            &local_policy,
            root,
            prng,
            deadline,
            n_iter,
            alpha,
            root_filter,
            stats,
        );
        if cand.rank > best.rank {
            best = cand;
        }
        if !best.seq.is_empty() {
            adapt(&mut local_policy, &best.seq, alpha);
        }
    }
    best
}

#[allow(dead_code)]
fn nrpa(
    level: u8,
    policy: &PolicyMap,
    root: &Engine,
    prng: &mut u32,
    deadline: Instant,
    n_iter: usize,
    root_filter: Option<&[i32]>,
    stats: &mut SearchStats,
) -> BestLine {
    nrpa_alpha(level, policy, root, prng, deadline, n_iter, 1.0, root_filter, stats)
}

fn search_world_gnrpa_cfg(
    world: &Engine,
    prng_seed: u32,
    deadline: Instant,
    level: u8,
    inner_iter: usize,
    alpha: f32,
    root_filter: Option<&[i32]>,
    warm_policy: Option<&PolicyMap>,
) -> (BestLine, SearchStats) {
    let mut prng = if prng_seed == 0 { 0x6d2b_79f5 } else { prng_seed };
    let mut stats = SearchStats {
        rollouts: 0,
        steps: 0,
    };
    let mut policy: PolicyMap = warm_policy
        .cloned()
        .unwrap_or_else(|| HashMap::with_hasher(BuildHasherDefault::default()));
    let mut global_best =
        BestLine::empty(root_filter.and_then(|f| f.first().copied()).unwrap_or(-1));
    let mut round = 0usize;
    let mut stale_rounds = 0usize;
    loop {
        if round > 0 && Instant::now() >= deadline {
            break;
        }
        let cand = nrpa_alpha(
            level,
            &policy,
            world,
            &mut prng,
            deadline,
            inner_iter,
            alpha,
            root_filter,
            &mut stats,
        );
        if cand.rank > global_best.rank {
            global_best = cand;
            stale_rounds = 0;
        } else {
            stale_rounds += 1;
        }
        if stale_rounds >= 3 {
            policy.clear();
            stale_rounds = 0;
        } else if !global_best.seq.is_empty() {
            adapt(&mut policy, &global_best.seq, alpha * 0.5);
        }
        round += 1;
        if round >= 512 || Instant::now() >= deadline {
            break;
        }
    }
    (global_best, stats)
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
    search_world_gnrpa_cfg(world, prng_seed, deadline, level, inner_iter, 1.0, root_filter, warm_policy)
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
    let master_ref = Arc::clone(&e.master);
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
/// Returns `(best_candidate_index, total_rollouts, total_steps, per_candidate_geo)`.
#[allow(clippy::too_many_arguments)]
pub fn eval_boards_across_worlds(
    candidates: &[Engine],
    world_seeds: &[u32],
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
) -> (usize, u64, u64, Vec<f64>) {
    if candidates.is_empty() {
        return (0, 0, 0, Vec::new());
    }
    if candidates.len() == 1 {
        return (0, 0, 0, vec![candidates[0].score_of() as f64]);
    }
    let seeds: Vec<u32> = if world_seeds.is_empty() {
        vec![0x574f_524c]
    } else {
        world_seeds.to_vec()
    };
    let n_w = seeds.len();
    let n_c = candidates.len();
    let tasks: Vec<(usize, usize)> = (0..n_w)
        .flat_map(|wi| (0..n_c).map(move |ci| (wi, ci)))
        .collect();
    let t_count = threads.clamp(1, 32).min(tasks.len());
    let chunk_size = tasks.len().div_ceil(t_count);
    let started = Instant::now();
    let overall_deadline = started + Duration::from_millis(budget_ms.max(20));

    let per_thread: Vec<(Vec<(usize, i32)>, u64, u64)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(t_count);
        for chunk in tasks.chunks(chunk_size) {
            let seeds_ref = &seeds;
            handles.push(scope.spawn(move || {
                let mut res = Vec::with_capacity(chunk.len());
                let mut rollouts = 0u64;
                let mut steps = 0u64;
                let n_chunk = chunk.len() as u64;
                for (k, &(wi, ci)) in chunk.iter().enumerate() {
                    let now = Instant::now();
                    if now >= overall_deadline {
                        break;
                    }
                    let remain_ms = overall_deadline.saturating_duration_since(now).as_millis() as u64;
                    let left = (n_chunk - k as u64).max(1);
                    let slice_ms = (remain_ms / left).max(5);
                    let task_deadline = (now + Duration::from_millis(slice_ms)).min(overall_deadline);

                    let world = sample_world(&candidates[ci], seeds_ref[wi]);
                    let seed = seeds_ref[wi]
                        .wrapping_mul(2654435761)
                        ^ ((ci as u32 + 1).wrapping_mul(0x9e37_79b9));
                    let (best, st) = search_world_gnrpa(
                        &world,
                        seed,
                        task_deadline,
                        level,
                        inner_iter,
                        None,
                    );
                    rollouts += st.rollouts;
                    steps += st.steps;
                    if best.rank.score > i32::MIN {
                        res.push((ci, best.rank.score));
                    }
                }
                (res, rollouts, steps)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });

    let mut scores = vec![Vec::with_capacity(n_w); n_c];
    let mut total_rollouts = 0u64;
    let mut total_steps = 0u64;
    for (pairs, r, s) in per_thread {
        total_rollouts += r;
        total_steps += s;
        for (ci, sc) in pairs {
            scores[ci].push(sc);
        }
    }
    let mut geos = Vec::with_capacity(n_c);
    let mut best_ci = 0usize;
    let mut best_geo = f64::NEG_INFINITY;
    for (ci, scs) in scores.iter().enumerate() {
        let geo = if scs.is_empty() {
            candidates[ci].score_of() as f64
        } else {
            let sum_log: f64 = scs.iter().map(|&x| (x.max(1) as f64).ln()).sum();
            (sum_log / scs.len() as f64).exp()
        };
        geos.push(geo);
        if geo > best_geo {
            best_geo = geo;
            best_ci = ci;
        }
    }
    (best_ci, total_rollouts, total_steps, geos)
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
    warm_policy: Option<&PolicyMap>,
) -> (Vec<Vec<i32>>, u64, u64) {
    if worlds.is_empty() || actions.is_empty() {
        return (vec![Vec::new(); actions.len()], 0, 0);
    }
    // World-major partitioning guarantees strict paired Common Random Numbers:
    // every completed world evaluates ALL candidate actions on that exact world.
    let world_indices: Vec<usize> = (0..worlds.len()).collect();
    let t_count = threads.max(1).min(worlds.len());
    let chunk_size = worlds.len().div_ceil(t_count);
    let started = Instant::now();
    let overall_deadline = started + Duration::from_millis(budget_ms.max(10));

    let per_thread: Vec<(Vec<Vec<i32>>, u64, u64)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(t_count);
        for chunk in world_indices.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut completed_worlds: Vec<Vec<i32>> = Vec::with_capacity(chunk.len());
                let mut rollouts = 0u64;
                let mut steps = 0u64;
                let n_chunk = chunk.len() as u64;
                let n_act = actions.len() as u64;
                for (ci, &wi) in chunk.iter().enumerate() {
                    let now = Instant::now();
                    if now >= overall_deadline {
                        break;
                    }
                    let remain_ms = overall_deadline.saturating_duration_since(now).as_millis() as u64;
                    let left_worlds = (n_chunk - ci as u64).max(1);
                    let world_budget_ms = (remain_ms / left_worlds).max(n_act * 5);
                    let act_slice_ms = (world_budget_ms / n_act).max(5);

                    let mut row = Vec::with_capacity(actions.len());
                    let mut all_ok = true;
                    for (ai, &act) in actions.iter().enumerate() {
                        let a_now = Instant::now();
                        if a_now >= overall_deadline {
                            all_ok = false;
                            break;
                        }
                        let task_deadline =
                            (a_now + Duration::from_millis(act_slice_ms)).min(overall_deadline);
                        let seed = world_seeds[wi]
                            .wrapping_mul(2654435761)
                            ^ ((ai as u32 + 1).wrapping_mul(0x9e37_79b9));
                        let forced = [act];
                        let (best, st) = search_world_gnrpa_warm(
                            &worlds[wi],
                            seed,
                            task_deadline,
                            level,
                            inner_iter,
                            Some(&forced),
                            warm_policy,
                        );
                        rollouts += st.rollouts;
                        steps += st.steps;
                        if best.rank.score > i32::MIN {
                            row.push(best.rank.score);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok && row.len() == actions.len() {
                        completed_worlds.push(row);
                    }
                }
                (completed_worlds, rollouts, steps)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });

    let mut scores = vec![Vec::with_capacity(worlds.len()); actions.len()];
    let mut total_rollouts = 0u64;
    let mut total_steps = 0u64;
    for (rows, r, s) in per_thread {
        total_rollouts += r;
        total_steps += s;
        for row in rows {
            for (ai, sc) in row.into_iter().enumerate() {
                scores[ai].push(sc);
            }
        }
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
            if trial.step(act).is_ok() {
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

    let world_seeds: Vec<u32> = if world_seeds.is_empty() {
        vec![0x574f_524c]
    } else {
        world_seeds.to_vec()
    };
    let budget_ms = budget_ms.max(20);
    let threads = threads.clamp(1, 32);
    let mode = if mode.is_empty() { "hybrid" } else { mode };
    let level = level.clamp(1, 2);
    let inner_iter = inner_iter.clamp(4, 64);

    // Pure GKNet policy / advantage mode (`< 0.1ms/step`, zero rollouts)
    if mode == "nn" {
        let g = nn.ok_or("mode `nn` requires --nn-model")?;
        let mut root_clone = base.clone();
        let st = g.vocab.extract_state(&mut root_clone, Some(legal_actions));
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
    let use_nn_hybrid = (mode == "nn-hybrid" || mode == "locked-deck-nn") && nn.is_some();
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

    let preserve_deck = mode == "locked-deck" || mode == "locked-deck-nn";
    let worlds: Vec<Engine> = world_seeds
        .iter()
        .map(|&sd| {
            if preserve_deck {
                let mut w = base.clone();
                w.rng = if sd == 0 { 1 } else { sd };
                w
            } else {
                sample_world(base, sd)
            }
        })
        .collect();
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

    if mode == "eval" {
        let (scores, r, s) = eval_actions_across_worlds(
            &worlds,
            &world_seeds,
            legal_actions,
            budget_ms,
            threads,
            level,
            inner_iter,
            None,
        );
        total_rollouts += r;
        total_steps += s;
        let mut best_action = legal_actions[0];
        let mut best_geo = f64::NEG_INFINITY;
        let mut expected = Vec::with_capacity(legal_actions.len());
        for (i, &act) in legal_actions.iter().enumerate() {
            let scs = &scores[i];
            let geo = if scs.is_empty() {
                0.0
            } else {
                let sum_log: f64 = scs.iter().map(|&x| (x.max(1) as f64).ln()).sum();
                (sum_log / scs.len() as f64).exp()
            };
            if geo > best_geo {
                best_geo = geo;
                best_action = act;
            }
            expected.push(data!({"action": act, "geo": geo.round() as i64, "n": scs.len() as i32}));
        }
        return Ok(data!({
            "action": best_action,
            "mode": "eval",
            "earlyStop": false,
            "worlds": worlds.len() as i32,
            "rollouts": total_rollouts as i64,
            "steps": total_steps as i64,
            "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0,
            "expected": Cell::array(expected)
        }));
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
    let mut distilled_seqs: Vec<Vec<SeqStep>> = Vec::new();
    if vote_budget_ms > 0 {
        let t_count = threads.max(1).min(worlds.len());
        let chunk_size = worlds.len().div_ceil(t_count);
        let vote_deadline = Instant::now() + Duration::from_millis(vote_budget_ms);
        let indices: Vec<usize> = (0..worlds.len()).collect();
        let worlds_ref: &[Engine] = &worlds;
        let seeds_ref: &[u32] = &world_seeds;
        let vote_results: Vec<(Vec<(i32, i32, Vec<SeqStep>)>, u64, u64)> = std::thread::scope(|scope| {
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

        for (triples, r, s) in vote_results {
            total_rollouts += r;
            total_steps += s;
            for (act, sc, seq) in triples {
                let entry = vote_counts.entry(act).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += sc as f64;
                if !seq.is_empty() {
                    distilled_seqs.push(seq);
                }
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
    let eval_worlds: Vec<Engine> = eval_seeds.iter().map(|&sd| sample_world(base, sd)).collect();
    let spent_ms = t0.elapsed().as_millis() as u64;
    let rem_ms = budget_ms.saturating_sub(spent_ms).max(30);
    // Keep Phase 2 unbiased (warm_policy = None) with strict world-major Paired CRN
    // so Phase 1's top action does not bias continuation exploration of competing finalists.
    let _ = distilled_seqs;
    let (scores, r, s) = eval_actions_across_worlds(
        &eval_worlds,
        &eval_seeds,
        &finalists,
        rem_ms,
        threads,
        level,
        inner_iter,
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
    let screen_results: Vec<(Vec<(i32, i32, Vec<SeqStep>)>, u64, u64)> =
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
    let mut distilled_seqs: Vec<Vec<SeqStep>> = Vec::new();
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

        let batch: Vec<(Vec<(usize, usize, i32, Vec<SeqStep>)>, u64, u64)> =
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
                            let line = playout_with_temp(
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

        let mut per_fin: Vec<Vec<(usize, f64, Vec<SeqStep>)>> =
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
                        let line = playout_with_temp(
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

// =========================================================================
// Exact Last-<=2-Turns Endgame Solver (`solve_tail_exact`) with 64-bit TT
// =========================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
struct TailKey {
    hash: u64,
    score: i32,
    stamina: i32,
    block: i32,
    turn_play: u32,
}

impl std::hash::Hash for TailKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

#[inline]
fn mix64(mut h: u64, v: u64) -> u64 {
    h ^= v.wrapping_add(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^ (h >> 27)
}

fn tail_state_key(e: &Engine) -> TailKey {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = mix64(h, e.rng as u64);
    h = mix64(h, ((e.turn as u64) << 32) | ((e.play_count as u64) << 16) | (e.base_plays_spent as u64 & 0xffff));
    h = mix64(h, ((e.stamina as u64) << 32) | (e.block as u64 & 0xffff_ffff));
    h = mix64(h, ((e.score_of() as u64) << 32) | (e.full_power_point as u64 & 0xffff_ffff));
    h = mix64(h, ((e.stance.ty as u64) << 16) | (e.stance.step as u64 & 0xffff));
    for d in &e.drinks {
        h = mix64(h, (d.uses as u64) ^ fnv1a(0x5566, d.id().as_bytes()));
    }
    h = mix64(
        h,
        ((e.pools.hand.len() as u64) << 48)
            | ((e.pools.deck.len() as u64) << 32)
            | ((e.pools.grave.len() as u64) << 16)
            | (e.pools.hold.len() as u64),
    );
    h = mix64(h, e.pools.lost.len() as u64);
    for &ch in &e.pools.hand {
        let c = e.card(ch);
        let chash = fnv1a(0x7788, c.id().as_bytes())
            ^ ((c.upgrade_count() as u64) << 40)
            ^ ((c.customize_count() as u64) << 32)
            ^ ((c.effect_levels() as u64) << 24);
        h = mix64(h, chash);
    }
    for &ch in e.pools.deck.iter().take(6) {
        let c = e.card(ch);
        h = mix64(h, fnv1a(0x99aa, c.id().as_bytes()) ^ (c.upgrade_count() as u64));
    }
    for st in e.statuses.iter() {
        let sh = fnv1a(0xbbcc, st.kind().as_bytes())
            ^ ((st.value() as u64) << 24)
            ^ ((st.turns() as u64) & 0xffff);
        h = mix64(h, sh);
    }
    for en in e.enchantments.iter() {
        if !en.enchant_id().is_empty() {
            let eh = fnv1a(0xddee, en.enchant_id().as_bytes())
                ^ ((en.remaining_uses().unwrap_or(-1) as u64) << 16)
                ^ (en.expires_turn().unwrap_or(-1) as u64 & 0xffff);
            h = mix64(h, eh);
        }
    }
    TailKey {
        hash: h,
        score: e.score_of(),
        stamina: e.stamina,
        block: e.block,
        turn_play: ((e.turn as u32) << 16) | ((e.play_count as u32) & 0xff) | (((e.pools.hand.len() as u32) & 0xff) << 8),
    }
}

fn gen_combinations(n: usize, min_k: usize, max_k: usize, cap: usize) -> (Vec<Vec<usize>>, bool) {
    fn dfs(start: usize, n: usize, target_k: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>, cap: usize, trunc: &mut bool) {
        if cur.len() == target_k {
            if out.len() < cap {
                out.push(cur.clone());
            } else {
                *trunc = true;
            }
            return;
        }
        if *trunc {
            return;
        }
        let need = target_k - cur.len();
        if start + need > n {
            return;
        }
        for i in start..=(n - need) {
            cur.push(i);
            dfs(i + 1, n, target_k, cur, out, cap, trunc);
            cur.pop();
            if *trunc {
                return;
            }
        }
    }
    let mut out = Vec::new();
    let mut cur = Vec::new();
    let mut trunc = false;
    let hi = max_k.min(n);
    let lo = min_k.min(hi);
    for k in (lo..=hi).rev() {
        dfs(0, n, k, &mut cur, &mut out, cap, &mut trunc);
        if trunc {
            break;
        }
    }
    (out, trunc)
}

fn expand_action_with_selects(
    parent: &Engine,
    action: i32,
    prefix: &mut Vec<Vec<usize>>,
    out: &mut Vec<(Engine, Vec<Vec<usize>>)>,
    truncated: &mut bool,
    depth: usize,
) {
    if depth > 3 || out.len() >= 32 {
        if out.len() >= 32 {
            *truncated = true;
        }
        return;
    }
    let mut trial = parent.clone();
    trial.select_live = false;
    match trial.step_with_selects(action, prefix.clone()) {
        Ok(()) => {
            out.push((trial, prefix.clone()));
        }
        Err(msg) => {
            let Some(json_str) = msg.strip_prefix("SELECT_REQUIRED ") else {
                return;
            };
            let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) else {
                return;
            };
            let n_cands = val
                .get("candidates")
                .and_then(|v| v.as_array())
                .map_or(0, Vec::len);
            let min_k = val.get("min").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let max_k = val.get("max").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            if n_cands == 0 && min_k > 0 {
                return;
            }
            let (combos, trunc) = gen_combinations(n_cands, min_k, max_k, 24);
            if trunc {
                *truncated = true;
            }
            for picks in combos {
                prefix.push(picks);
                expand_action_with_selects(parent, action, prefix, out, truncated, depth + 1);
                prefix.pop();
                if out.len() >= 32 {
                    *truncated = true;
                    break;
                }
            }
        }
    }
}

struct TailCtx {
    deadline: Instant,
    nodes: u64,
    node_cap: u64,
    aborted: bool,
    truncated: bool,
    tt: HashMap<TailKey, (LineRank, Vec<RecordedCommand>), BuildHasherDefault<IdentityHasher>>,
}

fn tail_dfs(
    e: &Engine,
    depth: usize,
    root_filter: Option<&[i32]>,
    ctx: &mut TailCtx,
) -> (LineRank, Vec<RecordedCommand>) {
    if e.is_finished() || depth >= 48 {
        return (LineRank::of(e), Vec::new());
    }
    ctx.nodes += 1;
    if ctx.nodes >= ctx.node_cap || (ctx.nodes & 63 == 0 && Instant::now() >= ctx.deadline) {
        ctx.aborted = true;
        return (LineRank::MIN, Vec::new());
    }
    let key = tail_state_key(e);
    if depth > 0 {
        if let Some(cached) = ctx.tt.get(&key) {
            return cached.clone();
        }
    }

    let mut probe = e.clone();
    let mut actions = Vec::with_capacity(12);
    let _ = legal_actions_into(&mut probe, &mut actions);
    if depth == 0 {
        if let Some(rf) = root_filter {
            if !rf.is_empty() {
                let filtered: Vec<i32> = actions.iter().copied().filter(|a| rf.contains(a)).collect();
                if !filtered.is_empty() {
                    actions = filtered;
                }
            }
        }
    }
    if actions.is_empty() {
        return (LineRank::of(e), Vec::new());
    }
    // Order plays & drinks before `-1` (end turn) so strong lines are found immediately even if capped!
    actions.sort_by_key(|&a| if a == -1 { 2 } else if a >= 0 { 0 } else { 1 });

    let mut best_rank = LineRank::MIN;
    let mut best_cmds: Vec<RecordedCommand> = Vec::new();
    let mut children = Vec::with_capacity(4);
    let mut sel_buf = Vec::new();

    for act in actions {
        children.clear();
        sel_buf.clear();
        expand_action_with_selects(e, act, &mut sel_buf, &mut children, &mut ctx.truncated, 0);
        for (child, sels) in children.drain(..) {
            let (r, mut tail_cmds) = tail_dfs(&child, depth + 1, None, ctx);
            if ctx.aborted {
                return (best_rank, best_cmds);
            }
            if r > best_rank {
                best_rank = r;
                let mut full = Vec::with_capacity(1 + tail_cmds.len());
                full.push(RecordedCommand {
                    action: act,
                    selects: sels,
                });
                full.append(&mut tail_cmds);
                best_cmds = full;
            }
        }
    }

    if !ctx.aborted && depth > 0 && ctx.tt.len() < 250_000 {
        ctx.tt.insert(key, (best_rank, best_cmds.clone()));
    }
    (best_rank, best_cmds)
}

fn solve_tail_exact(
    base: &Engine,
    tail_budget_ms: u64,
    root_filter: Option<&[i32]>,
) -> (BestLine, u64, bool) {
    let mut ctx = TailCtx {
        deadline: Instant::now() + Duration::from_millis(tail_budget_ms.max(10)),
        nodes: 0,
        node_cap: 300_000,
        aborted: false,
        truncated: false,
        tt: HashMap::with_capacity_and_hasher(8192, BuildHasherDefault::default()),
    };
    let (rank, commands) = tail_dfs(base, 0, root_filter, &mut ctx);
    let proven = !ctx.aborted && !ctx.truncated && !commands.is_empty() && rank > LineRank::MIN;
    let first_action = commands.first().map_or(-1, |c| c.action);
    let line = BestLine {
        rank,
        first_action,
        commands,
        seq: Vec::new(),
    };
    (line, ctx.nodes, proven)
}

/// Open-information GNRPA solver directly on an existing GexBoard (no deck reshuffle).
/// Automatically activates Exact Last-<=2-Turns DFS + Transposition Table when `limit_turn - turn <= 1`,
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

    // Last <=2 turns: run exact DFS + 64-bit Transposition Table first!
    // If proved globally optimal within budget, return immediately (0ms on remaining steps!).
    if rem_turns <= 1 {
        let tail_ms = if rem_turns <= 0 {
            (budget_ms * 75 / 100).min(1500).max(20)
        } else {
            (budget_ms * 45 / 100).min(1000).max(20)
        };
        let (tail_line, tail_nodes, proven) = solve_tail_exact(base, tail_ms, rf_opt);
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
            vec![search_world_gnrpa_cfg(base, seed, deadline, level, inner_iter, 1.0, rf_opt, None)]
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
                        search_world_gnrpa_cfg(base, s, deadline, t_lvl, t_iter, alpha, rf_opt, None)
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
