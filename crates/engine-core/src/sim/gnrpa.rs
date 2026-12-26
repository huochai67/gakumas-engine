//! Zero-allocation bare-metal GNRPA solver operating directly on `FastEngine`.
use super::master::{FORM_IS_ACT, FORM_IS_MEN, FORM_IS_TRB};
use super::observer::SimObserver;
use super::select::{ExplicitQueueSelect, SelectDriver};
use super::state::{FastEngine, SimCore};
use super::exec::FastErr;
use crate::search::{complete_score_parts, RankPrefix, SearchObjective};
use crate::{data, Cell, Engine};
use std::time::{Duration, Instant};

const TARGET_MET_MIX: u64 = 0x0000_d1b5_4a32_d192;

const POLICY_CAP: usize = 1024;
const POLICY_MASK: usize = POLICY_CAP - 1;
const POLICY_MAX_LEN: usize = 768;

const END_ACTION_TAG: u64 = 0x7a12_9f3c_4b51_e08d;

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

#[inline(always)]
fn xorshift64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

#[inline(always)]
fn rand_f32(s: &mut u64) -> f32 {
    ((xorshift64(s) >> 40) as f32) * (1.0 / 16_777_216.0)
}

/// Fixed-capacity open-addressing policy table (zero heap alloc per rollout/adapt).
pub(crate) struct FastPolicy {
    keys: [u64; POLICY_CAP],
    vals: [f32; POLICY_CAP],
    len: usize,
}

impl FastPolicy {
    fn new_boxed() -> Box<Self> {
        // Heap-allocate once per worker/level to avoid blowing thread stack.
        let layout = std::alloc::Layout::new::<Self>();
        // Safe zero-initialization: keys=0 (empty), vals=0.0, len=0.
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.keys.fill(0);
        self.len = 0;
    }

    #[inline(always)]
    fn copy_from(&mut self, other: &Self) {
        self.keys.copy_from_slice(&other.keys);
        self.vals.copy_from_slice(&other.vals);
        self.len = other.len;
    }

    #[inline(always)]
    fn hash_slot(key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize & POLICY_MASK
    }

    #[inline(always)]
    fn get(&self, raw_key: u64) -> f32 {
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
            i = (i + 1) & POLICY_MASK;
        }
    }

    #[inline(always)]
    fn add(&mut self, raw_key: u64, delta: f32) {
        let key = raw_key | 1;
        let mut i = Self::hash_slot(key);
        loop {
            let k = unsafe { *self.keys.get_unchecked(i) };
            if k == key {
                unsafe {
                    let v = self.vals.get_unchecked_mut(i);
                    *v = (*v + delta).clamp(-8.0, 8.0);
                }
                return;
            }
            if k == 0 {
                if self.len < POLICY_MAX_LEN {
                    unsafe {
                        *self.keys.get_unchecked_mut(i) = key;
                        *self.vals.get_unchecked_mut(i) = delta.clamp(-8.0, 8.0);
                    }
                    self.len += 1;
                }
                return;
            }
            i = (i + 1) & POLICY_MASK;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct FastRank {
    pub score: i32,
    pub capped: bool,
    pub drinks_remaining: i32,
    pub stamina: i32,
    pub neg_turn: i32,
    /// Computed once for the search's split bounds. Zero for ordinary objectives.
    pub split_distance_permil: i16,
}

impl FastRank {
    pub const MIN: Self = Self {
        score: i32::MIN,
        capped: false,
        drinks_remaining: i32::MIN,
        stamina: i32::MIN,
        neg_turn: i32::MIN,
        split_distance_permil: 0,
    };

    #[inline(always)]
    pub fn objective_key(
        self,
        objective: SearchObjective,
        limit_border: i32,
    ) -> (bool, i32, i32, i32, i32, i32) {
        if self == Self::MIN {
            return (false, i32::MIN, i32::MIN, i32::MIN, i32::MIN, i32::MIN);
        }
        let prefix = objective.rank_prefix(self.score, limit_border, self.stamina, self.split_distance_permil);
        let achieved = matches!(prefix, RankPrefix::Reached { .. });
        let priority = prefix.eff_score();
        let proximity = -i32::from(self.split_distance_permil);
        // Preserve the public six-element key. A split already includes score or
        // stamina in its prefix, so omit that duplicate from the tie breakers.
        match objective {
            SearchObjective::ScoreSplit { prefer_stamina: true, .. } if achieved =>
                (true, proximity, priority, self.drinks_remaining, self.neg_turn, self.score),
            SearchObjective::ScoreSplit { .. } if achieved =>
                (true, proximity, priority, self.drinks_remaining, self.stamina, self.neg_turn),
            SearchObjective::ScoreSplit { .. } =>
                (false, priority, proximity, self.drinks_remaining, self.stamina, self.neg_turn),
            _ => (achieved, priority, self.drinks_remaining, self.stamina, self.neg_turn, self.score),
        }
    }

    #[inline(always)]
    pub fn is_better_than(
        self,
        other: Self,
        objective: SearchObjective,
        limit_border: i32,
    ) -> bool {
        if matches!(objective, SearchObjective::MaxScore) && limit_border <= 0 {
            return self > other;
        }
        self.objective_key(objective, limit_border) > other.objective_key(objective, limit_border)
    }

    #[inline(always)]
    fn of<O: SimObserver, S: SelectDriver>(e: &SimCore<O, S>, objective: SearchObjective) -> Self {
        let score = e.score_of();
        if matches!(objective, SearchObjective::ScoreSplit { .. }) && !complete_score_parts(score, e.score_by_attr()) {
            return Self::MIN;
        }
        let capped = e.st.limit_border > 0 && score >= e.st.limit_border;
        let mut dr = 0i32;
        if e.overflow.is_none() {
            for i in 0..e.st.n_drinks as usize {
                let u = e.st.drinks[i].uses as i32;
                if u > 0 {
                    dr += u;
                }
            }
        } else {
            for i in 0..e.drinks_len() {
                let u = e.drink_uses(i);
                if u > 0 {
                    dr += u;
                }
            }
        }
        Self {
            score,
            capped,
            drinks_remaining: dr,
            stamina: e.st.stamina,
            neg_turn: -e.st.turn,
            split_distance_permil: objective.split_distance_permil(e.score_by_attr()).unwrap_or_default(),
        }
    }
}

/// Compact recorded decision sequence for fast policy adaptation.
struct FastSeq {
    options: Vec<(u64, f32)>,
    menus: Vec<(usize, usize)>, // (end_offset, chosen_idx_in_menu)
}

impl FastSeq {
    fn new() -> Self {
        Self {
            options: Vec::with_capacity(512),
            menus: Vec::with_capacity(128),
        }
    }
    #[inline(always)]
    fn clear(&mut self) {
        self.options.clear();
        self.menus.clear();
    }
    #[inline(always)]
    fn copy_from(&mut self, other: &Self) {
        self.options.clear();
        self.options.extend_from_slice(&other.options);
        self.menus.clear();
        self.menus.extend_from_slice(&other.menus);
    }
}

pub(crate) struct FastLine {
    pub rank: FastRank,
    pub actions: Vec<i32>,
    seq: FastSeq,
}

impl FastLine {
    fn empty() -> Self {
        Self {
            rank: FastRank::MIN,
            actions: Vec::with_capacity(128),
            seq: FastSeq::new(),
        }
    }
    #[inline(always)]
    fn copy_from(&mut self, other: &Self) {
        self.rank = other.rank;
        self.actions.clone_from(&other.actions);
        self.seq.copy_from(&other.seq);
    }
}

#[inline(always)]
fn stance_code(e: &FastEngine) -> u64 {
    match (e.st.stance_ty, e.st.stance_step) {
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

#[inline(always)]
fn move_context(e: &FastEngine) -> u64 {
    let time = e.st.turn.clamp(0, 63) as u64;
    let slot = e.st.play_count.clamp(0, 7) as u64;
    let epcb = e.has_effect_play_count_buff() as u64;
    let fp7 = (e.st.full_power_point >= 7) as u64;
    (time << 57) | (stance_code(e) << 54) | (slot << 51) | (epcb << 50) | (fp7 << 49)
}

#[inline(always)]
fn move_key(e: &FastEngine, action: i32, context: u64, target_met: bool) -> u64 {
    let mut tag = if action == -1 {
        END_ACTION_TAG
    } else if action >= 0 {
        let c = if e.overflow.is_none() {
            &e.st.cards[e.st.hand[action as usize] as usize]
        } else {
            e.card_ref(e.hand_card_at(action as usize))
        };
        let fm = e.fm();
        fm.forms[c.form_idx as usize].id_hash
            ^ (((c.up.clamp(0, 15) as u64) << 44)
                | ((c.cust_count.clamp(0, 15) as u64) << 40))
    } else {
        let slot = (-2 - action) as usize;
        e.round.drink_hash(slot)
    };
    if target_met {
        tag ^= TARGET_MET_MIX;
    }
    (tag & 0x0001_ffff_ffff_ffff) | context
}

#[inline(always)]
fn move_bias(e: &FastEngine, action: i32, has_card: bool, target_met: bool) -> f32 {
    if target_met {
        if action == -1 {
            return 0.85;
        }
        if action <= -2 {
            return -2.2;
        }
        let fi = if e.overflow.is_none() {
            e.st.cards[e.st.hand[action as usize] as usize].form_idx as usize
        } else {
            e.card_ref(e.hand_card_at(action as usize)).form_idx as usize
        };
        let fl = e.fm().forms[fi].flags;
        if (fl & FORM_IS_TRB) != 0 {
            return -1.8;
        }
        if (fl & FORM_IS_MEN) != 0 {
            return 0.15;
        }
        if (fl & FORM_IS_ACT) != 0 {
            return -0.35;
        }
        return 0.0;
    }
    if action == -1 {
        if has_card { -2.8 } else { 0.0 }
    } else if action <= -2 {
        if e.st.limit_turn - e.st.turn > 2 { -0.5 } else { 0.15 }
    } else {
        let fi = if e.overflow.is_none() {
            e.st.cards[e.st.hand[action as usize] as usize].form_idx as usize
        } else {
            e.card_ref(e.hand_card_at(action as usize)).form_idx as usize
        };
        let fl = e.fm().forms[fi].flags;
        if (fl & FORM_IS_TRB) != 0 {
            return -1.8;
        }
        if e.st.turn + 1 >= e.st.limit_turn {
            if (fl & FORM_IS_ACT) != 0 { return 0.45; }
            if (fl & FORM_IS_MEN) != 0 { return -0.25; }
        } else if e.st.turn * 2 <= e.st.limit_turn && (fl & FORM_IS_MEN) != 0 {
            return 0.25;
        }
        0.0
    }
}

struct WorkerCtx<'a> {
    root: &'a FastEngine,
    work: FastEngine,
    prng: u64,
    deadline: Instant,
    root_filter: Option<&'a [i32]>,
    objective: SearchObjective,
    limit_border: i32,
    alpha: f32,
    rollouts: u64,
    steps: u64,
    hit_unsupported: bool,
    actions: Vec<i32>,
    weights: Vec<f32>,
    scratch_line: FastLine,
    policies: Vec<Box<FastPolicy>>,
    level_bests: Vec<FastLine>,
}

impl<'a> WorkerCtx<'a> {
    fn new(
        root: &'a FastEngine,
        seed: u32,
        deadline: Instant,
        max_level: usize,
        alpha: f32,
        root_filter: Option<&'a [i32]>,
        objective: SearchObjective,
    ) -> Self {
        let mut s = (seed as u64) ^ 0x9e37_79b9_7f4a_7c15;
        if s == 0 {
            s = 0xdead_beef_cafe_babe;
        }
        let mut policies = Vec::with_capacity(max_level + 1);
        let mut level_bests = Vec::with_capacity(max_level + 1);
        for _ in 0..=max_level {
            policies.push(FastPolicy::new_boxed());
            level_bests.push(FastLine::empty());
        }
        Self {
            root,
            work: root.clone(),
            prng: s,
            deadline,
            root_filter,
            objective,
            limit_border: root.st.limit_border,
            alpha,
            rollouts: 0,
            steps: 0,
            hit_unsupported: false,
            actions: Vec::with_capacity(28),
            weights: Vec::with_capacity(28),
            scratch_line: FastLine::empty(),
            policies,
            level_bests,
        }
    }

    #[inline(always)]
    fn expired(&self) -> bool {
        (self.rollouts & 63) == 0 && Instant::now() >= self.deadline
    }

    #[inline(always)]
    fn rank_better<const HAS_TARGET: bool>(&self, a: FastRank, b: FastRank) -> bool {
        if !HAS_TARGET && self.limit_border <= 0 {
            a > b
        } else if !HAS_TARGET {
            a.is_better_than(b, SearchObjective::MaxScore, self.limit_border)
        } else {
            a.is_better_than(b, self.objective, self.limit_border)
        }
    }

    fn playout_inner<const HAS_TARGET: bool>(&mut self, pol_idx: usize) {
        self.rollouts += 1;
        self.work.reset_from(self.root);
        self.scratch_line.rank = FastRank::MIN;
        self.scratch_line.actions.clear();
        self.scratch_line.seq.clear();

        let actions = &mut self.actions;
        let weights = &mut self.weights;
        while !self.work.is_finished() {
            let depth = self.scratch_line.actions.len();
            // Bound pathological long lines by the worker deadline, not by a narrow action count.
            if depth != 0 && depth % 128 == 0 && Instant::now() >= self.deadline {
                return;
            }
            let filter = if depth == 0 { self.root_filter } else { None };
            actions.clear();
            let has_card = self.work.legal_actions(|a| actions.push(a), filter);
            let n_act = actions.len();
            if self.work.st.unsupported {
                self.hit_unsupported = true;
                return;
            }
            if n_act == 0 {
                return;
            }
            let act = if n_act == 1 {
                actions[0]
            } else {
                let mctx = move_context(&self.work);
                let target_met = HAS_TARGET && self.objective.is_achieved(self.work.score_of());
                let prefer_rest = HAS_TARGET && self.objective.prefer_rest(self.work.score_of());
                let mut max_w = f32::NEG_INFINITY;
                let pol = &self.policies[pol_idx];
                weights.clear();
                for &a in actions.iter() {
                    let code = move_key(&self.work, a, mctx, target_met);
                    let bias = move_bias(&self.work, a, has_card, prefer_rest);
                    let w = pol.get(code) + bias;
                    if w > max_w {
                        max_w = w;
                    }
                    weights.push(w);
                    self.scratch_line.seq.options.push((code, bias));
                }
                let mut sum = 0.0f32;
                for i in 0..n_act {
                    let p = fast_exp_neg(weights[i] - max_w);
                    weights[i] = p;
                    sum += p;
                }
                let mut r = rand_f32(&mut self.prng) * sum;
                let mut chosen = n_act - 1;
                for i in 0..n_act {
                    r -= weights[i];
                    if r <= 0.0 {
                        chosen = i;
                        break;
                    }
                }
                let end_off = self.scratch_line.seq.options.len();
                self.scratch_line.seq.menus.push((end_off, chosen));
                actions[chosen]
            };

            self.steps += 1;
            self.scratch_line.actions.push(act);
            match self.work.step(act) {
                Ok(()) => {}
                Err(FastErr::ScoreLimit) => {
                    break;
                }
                Err(FastErr::Unsupported) => {
                    self.hit_unsupported = true;
                    return;
                }
                Err(FastErr::Illegal | FastErr::SelectRequired | FastErr::InvalidSelect | FastErr::HistoryMismatch | FastErr::MissingIdentity) => {
                    return;
                }
            }
        }
        if !self.work.is_finished() || self.work.st.unsupported {
            if self.work.st.unsupported {
                self.hit_unsupported = true;
            }
            return;
        }
        self.scratch_line.rank = FastRank::of(&self.work, self.objective);
    }

    #[cfg(test)]
    fn playout(&mut self, pol_idx: usize) {
        if !self.objective.is_max_score() {
            self.playout_inner::<true>(pol_idx);
        } else {
            self.playout_inner::<false>(pol_idx);
        }
    }
    fn adapt(pol: &mut FastPolicy, seq: &FastSeq, alpha: f32, weights: &mut Vec<f32>) {
        let mut start = 0usize;
        for &(end, chosen) in &seq.menus {
            let n = end - start;
            weights.clear();
            let opts = &seq.options[start..end];
            let mut max_w = f32::NEG_INFINITY;
            for i in 0..n {
                let (code, bias) = opts[i];
                let w = pol.get(code) + bias;
                if w > max_w {
                    max_w = w;
                }
                weights.push(w);
            }
            let mut sum = 0.0f32;
            for i in 0..n {
                let e = fast_exp_neg(weights[i] - max_w);
                weights[i] = e;
                sum += e;
            }
            let inv = 1.0 / sum.max(1e-12);
            for i in 0..n {
                let p = weights[i] * inv;
                let delta = if i == chosen { alpha * (1.0 - p) } else { -alpha * p };
                pol.add(opts[i].0, delta);
            }
            start = end;
        }
    }

    fn nrpa<const HAS_TARGET: bool>(&mut self, level: usize, n_iter: usize) {
        if level == 0 {
            self.playout_inner::<HAS_TARGET>(0);
            self.level_bests[0].copy_from(&self.scratch_line);
            return;
        }
        // Copy parent policy (`level`) down into child (`level - 1`)
        let (low, high) = self.policies.split_at_mut(level);
        low[level - 1].copy_from(&high[0]);

        self.level_bests[level].rank = FastRank::MIN;
        self.level_bests[level].actions.clear();
        self.level_bests[level].seq.clear();

        let iters = n_iter.max(1);
        if level == 1 {
            for i in 0..iters {
                if i > 0 && self.expired() {
                    break;
                }
                if self.hit_unsupported {
                    return;
                }
                self.playout_inner::<HAS_TARGET>(0);
                if self.rank_better::<HAS_TARGET>(self.scratch_line.rank, self.level_bests[1].rank) {
                    self.level_bests[1].copy_from(&self.scratch_line);
                }
                if i + 1 < iters && !self.level_bests[1].seq.menus.is_empty() && !self.expired() {
                    Self::adapt(&mut self.policies[0], &self.level_bests[1].seq, self.alpha, &mut self.weights);
                }
            }
            return;
        }
        for i in 0..iters {
            if i > 0 && self.expired() {
                break;
            }
            if self.hit_unsupported {
                return;
            }
            self.nrpa::<HAS_TARGET>(level - 1, n_iter);
            if self.rank_better::<HAS_TARGET>(
                self.level_bests[level - 1].rank,
                self.level_bests[level].rank,
            ) {
                let (low_b, high_b) = self.level_bests.split_at_mut(level);
                high_b[0].copy_from(&low_b[level - 1]);
            }
            if i + 1 < iters && !self.level_bests[level].seq.menus.is_empty() && !self.expired() {
                Self::adapt(&mut self.policies[level - 1], &self.level_bests[level].seq, self.alpha, &mut self.weights);
            }
        }
    }

    fn run_until_deadline(&mut self, level: usize, n_iter: usize) -> FastLine {
        if !self.objective.is_max_score() {
            self.run_until_deadline_inner::<true>(level, n_iter)
        } else {
            self.run_until_deadline_inner::<false>(level, n_iter)
        }
    }

    fn run_until_deadline_inner<const HAS_TARGET: bool>(
        &mut self,
        level: usize,
        n_iter: usize,
    ) -> FastLine {
        let mut global_best = FastLine::empty();
        let mut stale = 0usize;
        self.policies[level].clear();
        loop {
            self.nrpa::<HAS_TARGET>(level, n_iter);
            if self.hit_unsupported {
                return global_best;
            }
            if self.rank_better::<HAS_TARGET>(self.level_bests[level].rank, global_best.rank) {
                global_best.copy_from(&self.level_bests[level]);
                stale = 0;
            } else {
                stale += 1;
            }
            // A restart count is not a budget: shallow levels can do thousands of
            // restarts before even a short deadline.
            if self.root.is_finished() || Instant::now() >= self.deadline {
                break;
            }
            if stale >= 3 {
                self.policies[level].clear();
                stale = 0;
            } else if !global_best.seq.menus.is_empty() {
                Self::adapt(&mut self.policies[level], &global_best.seq, self.alpha * 0.5, &mut self.weights);
            }
        }
        global_best
    }
}

/// Fast multi-threaded GNRPA directly on a `FastEngine` (default `MaxScore` objective).
/// Returns `None` if `FastEngine` hits an unsupported rule (caller falls back to `Engine`).
pub fn gnrpa_solve_fast_engine(
    root: &FastEngine,
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
    seed: u32,
    root_filter: Option<&[i32]>,
) -> Option<(FastRank, Vec<i32>, Vec<Vec<Vec<usize>>>, u64, u64)> {
    gnrpa_solve_fast_engine_with_objective(
        root,
        budget_ms,
        threads,
        level,
        inner_iter,
        seed,
        root_filter,
        SearchObjective::MaxScore,
    )
}

/// Fast multi-threaded GNRPA directly on a `FastEngine` with a configurable `SearchObjective`.
/// Returns `None` if `FastEngine` hits an unsupported rule (caller falls back to `Engine`).
#[allow(clippy::too_many_arguments)]
pub fn gnrpa_solve_fast_engine_with_objective(
    root: &FastEngine,
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
    seed: u32,
    root_filter: Option<&[i32]>,
    objective: SearchObjective,
) -> Option<(FastRank, Vec<i32>, Vec<Vec<Vec<usize>>>, u64, u64)> {
    let t0 = Instant::now();
    objective.validate_root(root).ok()?;
    let deadline = t0 + Duration::from_millis(budget_ms.max(10));
    let t_count = threads.clamp(1, 32);
    let mut search_root = root.clone();
    search_root.st.strict_select_replay = true;
    let limit_border = search_root.st.limit_border;
    let rem_turns = search_root.st.limit_turn - search_root.st.turn;
    let rf_opt = root_filter.filter(|rf| !rf.is_empty());
    if !search_root.is_finished() {
        let mut probe = search_root.clone();
        let mut any = false;
        probe.legal_actions(|_| any = true, rf_opt);
        if probe.st.unsupported {
            return None;
        }
        if !any {
            return Some((FastRank::MIN, Vec::new(), Vec::new(), 0, 0));
        }
    }
    let alphas = [1.0f32, 0.70, 1.30, 0.85];
    let root_ref = &search_root;

    let results: Vec<(FastLine, u64, u64, bool)> = if t_count == 1 {
        let lvl = (level as usize).min(3);
        let mut ctx = WorkerCtx::new(root_ref, seed, deadline, lvl, 1.0, rf_opt, objective);
        let best = ctx.run_until_deadline(lvl, inner_iter);
        vec![(best, ctx.rollouts, ctx.steps, ctx.hit_unsupported)]
    } else {
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(t_count);
            for ti in 0..t_count {
                let s = seed.wrapping_add((ti as u32 + 1).wrapping_mul(0x9e37_79b9));
                let alpha = alphas[ti % alphas.len()];
                let (t_lvl, t_iter) =
                    if budget_ms >= 1200 && rem_turns >= 3 && t_count >= 8 && ti % 4 == 3 {
                        (3usize, 10usize)
                    } else {
                        let it = match ti % 3 {
                            0 => inner_iter,
                            1 => (inner_iter * 3 / 2).min(36),
                            _ => (inner_iter * 4 / 5).max(12),
                        };
                        ((level as usize).min(3), it)
                    };
                handles.push(scope.spawn(move || {
                    let mut ctx =
                        WorkerCtx::new(root_ref, s, deadline, t_lvl, alpha, rf_opt, objective);
                    let best = ctx.run_until_deadline(t_lvl, t_iter);
                    (best, ctx.rollouts, ctx.steps, ctx.hit_unsupported)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let mut total_rollouts = 0u64;
    let mut total_steps = 0u64;
    let mut best_rank = FastRank::MIN;
    let mut best_actions = Vec::new();
    for (line, r, st, unsup) in results {
        if unsup {
            return None;
        }
        total_rollouts += r;
        total_steps += st;
        if line.rank.is_better_than(best_rank, objective, limit_border) {
            best_rank = line.rank;
            best_actions = line.actions;
        }
    }
    if matches!(objective, SearchObjective::ScoreSplit { .. }) && best_rank == FastRank::MIN {
        return None;
    }
    let mut best_selects = Vec::with_capacity(best_actions.len());
    if best_rank != FastRank::MIN && !best_actions.is_empty() {
        let mut rep = search_root.clone();
        let mut strict = search_root.clone_with_selector(ExplicitQueueSelect::default());
        for &act in &best_actions {
            let mut cmd_sels = Vec::new();
            match rep.step_recording_selects(act, &mut cmd_sels) {
                Ok(()) | Err(FastErr::ScoreLimit) => {}
                Err(_) => return None,
            }
            if rep.st.unsupported {
                return None;
            }
            strict.step_with_selects(act, cmd_sels.clone()).ok()?;
            best_selects.push(cmd_sels);
        }
        if !strict.is_finished() || FastRank::of(&strict, objective) != best_rank {
            return None;
        }
    }
    Some((best_rank, best_actions, best_selects, total_rollouts, total_steps))
}

/// Single-threaded deadline-driven `FastEngine` GNRPA for parallel world workers (`ismcts`, `chokudai`).
/// Avoids thread spawning overhead and `Engine -> FastEngine` conversion per world.
pub(crate) fn gnrpa_solve_fast_deadline(
    root: &FastEngine,
    deadline: Instant,
    level: u8,
    inner_iter: usize,
    seed: u32,
    root_filter: Option<&[i32]>,
) -> Option<(FastRank, i32, u64, u64)> {
    let rf_opt = root_filter.filter(|rf| !rf.is_empty());
    let lvl = (level as usize).min(3);
    let mut ctx = WorkerCtx::new(
        root,
        seed,
        deadline,
        lvl,
        1.0,
        rf_opt,
        SearchObjective::MaxScore,
    );
    let best = ctx.run_until_deadline(lvl, inner_iter);
    if ctx.hit_unsupported {
        return None;
    }
    let first_action = best.actions.first().copied().unwrap_or(-1);
    Some((best.rank, first_action, ctx.rollouts, ctx.steps))
}

/// Drop-in fast solver for `search::gnrpa_solve_board_filtered`.
/// Returns `None` if the board uses features unsupported by `FastEngine` (so caller falls back to `Engine`).
pub fn gnrpa_solve_board_fast(
    base: &Engine,
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
    seed: u32,
    root_filter: Option<&[i32]>,
) -> Option<Cell> {
    gnrpa_solve_board_fast_with_objective(
        base,
        budget_ms,
        threads,
        level,
        inner_iter,
        seed,
        root_filter,
        SearchObjective::MaxScore,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gnrpa_solve_board_fast_with_objective(
    base: &Engine,
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
    seed: u32,
    root_filter: Option<&[i32]>,
    objective: SearchObjective,
) -> Option<Cell> {
    let t0 = Instant::now();
    let root = FastEngine::try_from_engine(base)?;
    let initial_drinks: i32 = base.drinks.iter().map(|d| d.uses.max(0)).sum();
    let (rank, acts, sels, rollouts, steps) = gnrpa_solve_fast_engine_with_objective(
        &root,
        budget_ms,
        threads,
        level,
        inner_iter,
        seed,
        root_filter,
        objective,
    )?;
    if rank == FastRank::MIN {
        return None;
    }
    let actions: Vec<Cell> = acts.iter().map(|&a| data!(a)).collect();
    let selects: Vec<Cell> = sels
        .into_iter()
        .map(|cmd_sels| {
            Cell::array(
                cmd_sels
                    .into_iter()
                    .map(|sel| Cell::array(sel.into_iter().map(|idx| data!(idx as i32)).collect()))
                    .collect(),
            )
        })
        .collect();
    let drinks_used = (initial_drinks - rank.drinks_remaining).max(0);
    let capped = base.limit_border > 0 && rank.score >= base.limit_border;
    let target_score = objective.target();
    let target_achieved = target_score.map(|t| rank.score >= t);
    Some(data!({
        "score": rank.score,
        "provenOptimal": false,
        "drinksUsed": drinks_used,
        "drinksRemaining": rank.drinks_remaining,
        "stamina": rank.stamina,
        "turn": -rank.neg_turn,
        "capped": capped,
        "targetScore": target_score.map(|t| data!(t)).unwrap_or(Cell::Null),
        "targetAchieved": target_achieved.map(|b| data!(b)).unwrap_or(Cell::Null),
        "actions": Cell::array(actions),
        "selects": Cell::array(selects),
        "rollouts": rollouts as i64,
        "steps": steps as i64,
        "elapsedMs": t0.elapsed().as_secs_f64() * 1000.0
    }))
}

#[cfg(test)]
mod overflow_menu_edges {
    use super::*;
    use crate::{master_pack::REQUIRED_TABLES, Master};
    use std::sync::Arc;

    fn board() -> Engine {
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceCardSearch"] = data!([
            {"id":"all","cardPositionType":"ProduceCardPositionType_DeckAll"}
        ]);
        tables["ProduceExamEffect"] = data!([
            {"id":"lesson","effectType":"ExamLesson","effectValue1":10,"effectCount":1},
            {"id":"ping","effectType":"ExamAggressive","effectValue1":1},
            {"id":"count","effectType":"ExamEffectPerSearchCount","produceCardSearchId":"all","chainProduceExamEffectId":"ping"},
            {"id":"buff","effectType":"ExamLessonBuff","effectValue1":7},
            {"id":"aggr","effectType":"ExamCardPlayAggressive","effectValue1":1}
        ]);
        tables["ProduceCard"] = data!([
            {"id":"blank"},
            {"id":"winner","playEffects":[{"produceExamEffectId":"lesson"}]},
            {"id":"gated","playProduceExamTriggerId":"gate"},
            {"id":"counter","playEffects":[{"produceExamEffectId":"count"}]}
        ]);
        let mut gate = vec![data!("NoStance"); 8];
        gate.push(data!("ReviewUp"));
        tables["ProduceExamTrigger"] = data!([
            {"id":"gate","phaseTypes":["ProduceExamPhaseType_ExamCardPlayAfter"],"fieldStatusTypes":Cell::array(gate)},
            {"id":"never","phaseTypes":["ProduceExamPhaseType_ExamCardMoveLost"]},
            {"id":"timer","phaseTypes":["ProduceExamPhaseType_ExamTurnTimer"],"phaseValues":[2]},
            {"id":"interval","phaseTypes":["ProduceExamPhaseType_ExamTurnInterval"],"phaseValues":[1]},
            {"id":"on_aggr","phaseTypes":["ProduceExamPhaseType_ExamAggressiveUpInterval"],"phaseValues":[1]}
        ]);
        let mut timer_effects = vec![data!("ping"); 17];
        timer_effects.extend([data!("buff"), data!("aggr")]);
        tables["ProduceExamStatusEnchant"] = data!([
            {"id":"gated_ping","produceExamTriggerId":"gate","produceExamEffectIds":["ping"]},
            {"id":"spacer","produceExamTriggerId":"never","produceExamEffectIds":["ping"]},
            {"id":"on_timer","produceExamTriggerId":"timer","produceExamEffectIds":Cell::array(timer_effects)},
            {"id":"on_interval","produceExamTriggerId":"interval","produceExamEffectIds":["lesson"]},
            {"id":"on_aggressive","produceExamTriggerId":"on_aggr","produceExamEffectIds":["ping"]}
        ]);
        // Isolate the queued effects from the automatic full-power transition at turn start.
        let master = Master::from_pack(data!({"version":2,"rules":{"fullPowerAutoEntry":10},"tables":tables})).unwrap();
        let mut b = Engine::empty(Arc::new(master), &mut data!({"noDraw":true,"autoEndTurn":false}));
        b.turn = 1;
        b.limit_turn = 3;
        b.play_per_turn = 1;
        b
    }

    fn wide_hand(winner: usize) -> FastEngine {
        let mut b = board();
        b.limit_turn = 1;
        for i in 0..=winner {
            let obj = if i == winner { data!({"id":"winner","lessonValueAdd":7}) } else { data!({"id":"blank"}) };
            let c = b.add_card(obj);
            b.pools.hand.push(c);
        }
        FastEngine::try_from_engine(&b).unwrap()
    }

    #[test]
    fn late_winning_hand_slot_is_sampled_and_reinforced() {
        for (winner, filtered) in [(27, false), (27, true), (256, true)] {
            let root = wide_hand(winner);
            let allowed: Vec<i32> = (0..=winner as i32).collect();
            let mut ctx = WorkerCtx::new(
                &root,
                7,
                Instant::now() + Duration::from_secs(1),
                1,
                1.0,
                filtered.then_some(allowed.as_slice()),
                SearchObjective::MaxScore,
            );
            // A fixed policy makes the outcome independent of search time and rollout count.
            let context = move_context(&root);
            let win_key = move_key(&root, winner as i32, context, false);
            ctx.policies[0].add(win_key, 8.);
            ctx.policies[0].add(move_key(&root, 0, context, false), -8.);
            ctx.policies[0].add(move_key(&root, -1, context, false), -8.);
            ctx.playout(0);
            assert_eq!(ctx.scratch_line.actions[0], winner as i32);
            assert_eq!(ctx.scratch_line.rank.score, 17);
            WorkerCtx::adapt(&mut ctx.policies[1], &ctx.scratch_line.seq, 1., &mut ctx.weights);
            assert!(ctx.policies[1].get(win_key) > 0., "did not reinforce slot {winner}");
        }
    }

    #[test]
    fn filtered_action_255_replays_to_reported_rank() {
        let root = wide_hand(255);
        let (rank, actions, selects, _, _) =
            gnrpa_solve_fast_engine(&root, 10, 1, 0, 1, 13, Some(&[255])).unwrap();
        assert_eq!(actions[0], 255);
        assert_eq!(rank.score, 17);
        assert_eq!(actions.len(), selects.len());
        let mut replay = root.clone_with_selector(ExplicitQueueSelect::default());
        for (a, s) in actions.into_iter().zip(selects) {
            replay.step_with_selects(a, s).unwrap();
        }
        assert!(replay.is_finished());
        assert_eq!(FastRank::of(&replay, SearchObjective::MaxScore), rank);
    }

    #[test]
    fn lesson_bonus_uses_full_physical_card_identity() {
        for handle in [1, 64, 256] {
            let mut b = board();
            for _ in 0..handle {
                b.add_card(data!({"id":"blank"}));
            }
            let c = b.add_card(data!({"id":"winner","lessonValueAdd":7}));
            b.pools.hand.push(c);
            let mut core = FastEngine::try_from_engine(&b).unwrap();
            core.step(0).unwrap();
            assert_eq!(core.score_of(), 17, "lesson on handle {handle}");
            if handle == 256 {
                core.set_playing_card(255);
                core.set_effect_source(256);
                core.add_parameter(10, Default::default()).unwrap();
                assert_eq!(core.score_of(), 27, "two wide handles are not the same source");
            }
        }
    }

    #[test]
    fn combined_search_and_discard_cover_extra_cards_in_compact_piles() {
        let mut b = board();
        let c = b.add_card(data!({"id":"counter"}));
        b.pools.hand.push(c);
        for _ in 0..63 {
            let c = b.add_card(data!({"id":"blank"}));
            b.pools.deck.push(c);
        }
        let c = b.add_card(data!({"id":"blank"}));
        b.pools.hand.push(c);
        let mut core = FastEngine::try_from_engine(&b).unwrap();
        assert!(!core.has_pool_overflow());
        core.step(0).unwrap();
        assert_eq!(core.score_of(), 65);
        core.step(-1).unwrap();
        assert_eq!(core.grave_len(), 2);
    }

    #[test]
    fn ninth_trigger_clause_gates_both_the_menu_and_the_enchantment() {
        for review in [0, 1] {
            let mut b = board();
            b.set_status_value("review", review, None);
            for id in ["gated", "blank"] {
                let c = b.add_card(data!({"id":id}));
                b.pools.hand.push(c);
            }
            b.register_enchant("gated_ping", &data!({})).unwrap().unwrap();
            let mut core = FastEngine::try_from_engine(&b).unwrap();
            assert_eq!(core.can_play_card(0), review > 0);
            core.step(1).unwrap();
            assert_eq!(core.score_of(), review);
        }
    }

    #[test]
    fn queued_enchants_keep_their_slots_and_activation_order() {
        for padding in [0, 48, 256] {
            let mut b = board();
            for _ in 0..padding {
                b.register_enchant("spacer", &data!({})).unwrap().unwrap();
            }
            b.register_enchant("on_timer", &data!({"encore":true})).unwrap().unwrap();
            b.register_enchant("on_interval", &data!({})).unwrap().unwrap();
            b.register_enchant("on_aggressive", &data!({})).unwrap().unwrap();
            let mut core = FastEngine::try_from_engine(&b).unwrap();
            core.step(-1).unwrap();
            // Timer: 17 pings, +7 concentration, plus encore's aggressive tick (+1 score).
            // Interval runs afterwards, so its 10-point lesson scores 17, not 10.
            assert_eq!(core.score_of(), 35, "enchant slot {padding}");
        }
    }
}
