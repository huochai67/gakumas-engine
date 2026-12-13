//! Bounded exact search from a deterministic board with sound 128-bit transposition pruning.
//! Split the public roots, not the clock: every worker has the same deadline. Only a completed
//! forest is a proof.
use super::*;
use crate::sim::{CapturedSelect, EndgameCaptureSelect, NoopObserver, SimCore};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

type EndgameSim = SimCore<NoopObserver, EndgameCaptureSelect>;

// A saved/restored RNG word is not evidence of a random-free transition:
// even a rejected card can read hidden randomness while computing its cost.
#[inline]
fn random_free(b: &EndgameSim, before: u32) -> bool {
    !b.selector().used_rng && b.rng() == before
}

const LOCAL_TT_CAP: usize = 1_048_576;
const SOLVE_STEP_CAP: u64 = 500_000_000;

/// Lock-free 2-way (Depth-Preferred + Always-Replace) 128-bit XOR-verified shared TT.
/// 1,048,576 buckets x 2 ways = 2,097,152 entries (~48 MiB, allocated once, O(1) epoch reset).
const SHARED_TT_BUCKETS: usize = 1 << 20;
const SHARED_TT_MASK: usize = SHARED_TT_BUCKETS - 1;

const DAG_MAX_LAYER_STATES: usize = 24_000;
const DAG_MAX_RAW_EMITS: usize = 96_000;

struct TtSlot {
    data: AtomicU64,   // bits 0..32: score as u32, bits 32..40: depth as u8, bits 40..64: epoch (nonzero 24-bit)
    k0_xor: AtomicU64, // k0 ^ data
    k1_xor: AtomicU64, // k1 ^ data
}

struct TtBucket([TtSlot; 2]);

struct SharedExactTt {
    buckets: Box<[TtBucket]>,
}

impl SharedExactTt {
    fn global() -> &'static Self {
        static TABLE: OnceLock<SharedExactTt> = OnceLock::new();
        TABLE.get_or_init(|| {
            let mut v = Vec::with_capacity(SHARED_TT_BUCKETS);
            for _ in 0..SHARED_TT_BUCKETS {
                v.push(TtBucket([
                    TtSlot { data: AtomicU64::new(0), k0_xor: AtomicU64::new(0), k1_xor: AtomicU64::new(0) },
                    TtSlot { data: AtomicU64::new(0), k0_xor: AtomicU64::new(0), k1_xor: AtomicU64::new(0) },
                ]));
            }
            Self { buckets: v.into_boxed_slice() }
        })
    }

    fn next_epoch(&self) -> u64 {
        static EPOCH: AtomicU64 = AtomicU64::new(1);
        loop {
            let raw = EPOCH.fetch_add(1, Ordering::Relaxed) & 0x00ff_ffff;
            if raw != 0 {
                return raw;
            }
            // Wraparound only occurs after 16.7M solves; clear stale tags safely.
            for b in self.buckets.iter() {
                b.0[0].data.store(0, Ordering::Relaxed);
                b.0[1].data.store(0, Ordering::Relaxed);
            }
        }
    }

    #[inline(always)]
    fn pack(sc: i32, depth: u8, epoch: u64) -> u64 {
        (sc as u32 as u64) | ((depth as u64) << 32) | (epoch << 40)
    }

    #[inline(always)]
    fn bucket_idx(key: (u64, u64)) -> usize {
        let h = key.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ key.1.rotate_left(17);
        ((h ^ (h >> 32)) as usize) & SHARED_TT_MASK
    }

    #[inline(always)]
    fn store_slot(slot: &TtSlot, key: (u64, u64), data: u64) {
        slot.k0_xor.store(key.0 ^ data, Ordering::Relaxed);
        slot.k1_xor.store(key.1 ^ data, Ordering::Relaxed);
        slot.data.store(data, Ordering::Release);
    }

    /// Probe shared TT and insert/upgrade if not dominated. Returns `true` iff soundly pruned.
    #[inline]
    fn probe_and_insert(&self, epoch: u64, key: (u64, u64), sc: i32, depth: u8) -> bool {
        let b = &self.buckets[Self::bucket_idx(key)];
        let new_d = Self::pack(sc, depth, epoch);
        let mut s0_stale = false;
        let mut s0_depth = u8::MAX;
        for way in 0..2 {
            let slot = &b.0[way];
            let d = slot.data.load(Ordering::Acquire);
            if (d >> 40) != epoch {
                if way == 0 {
                    s0_stale = true;
                }
                continue;
            }
            let x0 = slot.k0_xor.load(Ordering::Relaxed);
            let x1 = slot.k1_xor.load(Ordering::Relaxed);
            let d2 = slot.data.load(Ordering::Acquire);
            if d == d2 && (x0 ^ d) == key.0 && (x1 ^ d) == key.1 {
                let prev_sc = (d as u32) as i32;
                let prev_depth = ((d >> 32) & 0xff) as u8;
                if prev_sc >= sc && prev_depth <= depth {
                    return true;
                }
                if sc > prev_sc || (sc == prev_sc && depth < prev_depth) {
                    Self::store_slot(slot, key, new_d);
                }
                return false;
            }
            if way == 0 {
                s0_depth = ((d >> 32) & 0xff) as u8;
            }
        }
        // Way 0 = depth-preferred (keep shallower subtrees), Way 1 = always-replace recent.
        let target = if s0_stale || depth <= s0_depth { 0 } else { 1 };
        Self::store_slot(&b.0[target], key, new_d);
        false
    }
}

#[derive(Default)]
struct PairHasher(u64);
impl Hasher for PairHasher {
    #[inline]
    fn finish(&self) -> u64 { self.0 }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}
type ExactTt = HashMap<(u64, u64), (i32, u8), BuildHasherDefault<PairHasher>>;

struct Walk<'a> {
    deadline: Option<Instant>,
    cap: u64,
    steps: u64,
    complete: bool,
    public: bool,
    stopped: bool,
    hosted: Option<usize>,
    path: Vec<RecordedCommand>,
    best: BestLine,
    menus: Vec<Vec<i32>>,
    boards: Vec<EndgameSim>,
    tt: ExactTt,
    shared_tt: Option<(&'a SharedExactTt, u64)>,
}

// A later DeckGrave -> Hold can distinguish copies by their initial deck
// handles. Neither the TT nor sibling pruning may merge those histories.
#[inline]
fn tt_key(board: &EndgameSim) -> Option<(u64, u64)> {
    board.exact_tt_key(board.selector().auto_deck_hold_init_len.is_some())
}

fn dedup_equivalent_actions_sim(b: &EndgameSim, actions: &mut Vec<i32>) {
    if actions.len() <= 2 { return; }
    let hosted = b.selector().auto_deck_hold_init_len.is_some();
    let mut keep = 0usize;
    for i in 0..actions.len() {
        let a = actions[i];
        let mut dup = false;
        if a >= 0 && !hosted {
            let ca = b.hand_card_handle(a as usize);
            for &prev in &actions[..keep] {
                if prev >= 0 && b.cards_equivalent_for_play(ca, b.hand_card_handle(prev as usize)) {
                    dup = true;
                    break;
                }
            }
        } else if a < -1 {
            let da = b.drink_hash_and_uses((-2 - a) as usize);
            for &prev in &actions[..keep] {
                if prev < -1 && da == b.drink_hash_and_uses((-2 - prev) as usize) {
                    dup = true;
                    break;
                }
            }
        }
        if !dup {
            actions[keep] = a;
            keep += 1;
        }
    }
    actions.truncate(keep);
}

/// Soundly prune duplicate legal actions at a single decision node:
/// two hand cards with identical gameplay state (`Card::is_equivalent_for_play`)
/// or two drinks with identical `(id, uses)` produce isomorphic subtrees.
#[allow(dead_code)]
pub(super) fn dedup_equivalent_actions(b: &Engine, actions: &mut Vec<i32>) {
    if actions.len() <= 2 { return; }
    let mut keep = 0usize;
    for i in 0..actions.len() {
        let a = actions[i];
        let mut dup = false;
        if a >= 0 {
            let ca = b.card(b.pools.hand[a as usize]);
            for &prev in &actions[..keep] {
                if prev >= 0 && ca.is_equivalent_for_play(b.card(b.pools.hand[prev as usize])) {
                    dup = true;
                    break;
                }
            }
        } else if a < -1 {
            let da = &b.drinks[(-2 - a) as usize];
            for &prev in &actions[..keep] {
                if prev < -1 {
                    let dp = &b.drinks[(-2 - prev) as usize];
                    if da.id() == dp.id() && da.uses == dp.uses {
                        dup = true;
                        break;
                    }
                }
            }
        }
        if !dup {
            actions[keep] = a;
            keep += 1;
        }
    }
    actions.truncate(keep);
}

#[inline]
fn order_endgame_actions(actions: &mut [i32]) {
    if actions.len() <= 1 {
        return;
    }
    // Stable in-place ordering: drinks (a < -1) first, hand cards (a >= 0) second, end-turn (-1) last.
    // Exploring buff/draw drinks before cards discovers high-scoring terminals earlier, improving
    // TT dominance pruning and anytime lower bounds without affecting exact completeness.
    let rank = |a: i32| -> u8 {
        if a < -1 {
            0
        } else if a >= 0 {
            1
        } else {
            2
        }
    };
    for i in 1..actions.len() {
        let x = actions[i];
        let rx = rank(x);
        let mut j = i;
        while j > 0 && rank(actions[j - 1]) > rx {
            actions[j] = actions[j - 1];
            j -= 1;
        }
        actions[j] = x;
    }
}

impl Walk<'_> {
    fn branch(&mut self, parent: &EndgameSim, action: i32, picks: &mut Vec<Vec<usize>>) {
        if self.stopped { return; }
        if self.steps >= self.cap
            || ((self.steps & 1023) == 0 && self.deadline.is_some_and(|d| Instant::now() >= d))
        {
            self.complete = false; self.stopped = true; return;
        }
        if picks.len() > 4 { self.complete = false; return; }
        self.steps += 1;
        let mut child = self.boards.pop().map_or_else(
            || {
                let mut c = parent.clone();
                c.selector_mut().auto_deck_hold_init_len = self.hosted;
                c
            },
            |mut b| {
                b.reset_state_from(parent);
                b
            },
        );
        child.selector_mut().arm_slice(picks);
        let parent_u = parent.unmodeled_len();
        let result = child.step(action);
        let captured = child.selector_mut().take_captured();
        child.selector_mut().disarm();
        if self.public && !random_free(&child, parent.rng()) {
            self.complete = false;
            self.stopped = true;
            self.boards.push(child);
            return;
        }
        match (result, captured) {
            (Ok(()), None) => {
                if child.unmodeled_len() != parent_u {
                    self.complete = false;
                    self.boards.push(child);
                    return;
                }
                self.path.push(RecordedCommand { action, selects: std::mem::take(picks) });
                if child.is_finished() {
                    let rank = LineRank::of_sim(&child);
                    if rank > self.best.rank {
                        self.best.rank = rank;
                        self.best.commands.clone_from(&self.path);
                        self.best.first_action = self.path[0].action;
                    }
                } else if self.path.len() == 48 {
                    self.complete = false;
                } else {
                    let depth = self.path.len() as u8;
                    let sc = child.score_of();
                    let pruned = if let Some(key) = tt_key(&child) {
                        if let Some((stt, epoch)) = self.shared_tt {
                            stt.probe_and_insert(epoch, key, sc, depth)
                        } else if let Some(&(prev_sc, prev_depth)) = self.tt.get(&key) {
                            if prev_sc >= sc && prev_depth <= depth {
                                true
                            } else {
                                if sc > prev_sc || (sc == prev_sc && depth < prev_depth) {
                                    self.tt.insert(key, (sc, depth));
                                }
                                false
                            }
                        } else {
                            if self.tt.len() < LOCAL_TT_CAP {
                                self.tt.insert(key, (sc, depth));
                            }
                            false
                        }
                    } else {
                        false
                    };
                    if !pruned {
                        self.visit(&mut child);
                    }
                }
                *picks = self.path.pop().unwrap().selects;
                self.boards.push(child);
            }
            (Err(_), Some(CapturedSelect::Fixed(pick))) => {
                self.boards.push(child);
                picks.push(pick); self.branch(parent, action, picks); picks.pop();
            }
            (Err(_), Some(CapturedSelect::Menu { len: n, min: lo, max: hi })) => {
                self.boards.push(child);
                let mut tried = 0;
                // The engine filters its ordered candidate pool by membership;
                // permutations of a selection are the same action.
                for k in (lo..=hi).rev() {
                    let mut pick: Vec<_> = (0..k).collect();
                    loop {
                        if self.stopped { return; }
                        if tried == 24 { self.complete = false; return; }
                        tried += 1;
                        picks.push(pick); self.branch(parent, action, picks); pick = picks.pop().unwrap();
                        let Some(i) = (0..k).rfind(|&i| pick[i] < n-k+i) else { break; };
                        pick[i] += 1;
                        for j in i+1..k { pick[j] = pick[j-1] + 1; }
                    }
                }
            }
            _ => {
                self.boards.push(child);
                self.complete = false;
            }
        }
    }
    fn visit(&mut self, b: &mut EndgameSim) {
        let depth = self.path.len() - 1;
        if self.menus.len() <= depth { self.menus.resize_with(depth + 1, Vec::new); }
        let mut actions = std::mem::take(&mut self.menus[depth]);
        let rng = b.rng();
        self.complete &= legal_menu_sim(b, &mut actions).1;
        if self.public && !random_free(b, rng) {
            self.complete = false;
            self.stopped = true;
            self.menus[depth] = actions;
            return;
        }
        dedup_equivalent_actions_sim(b, &mut actions);
        order_endgame_actions(&mut actions);
        let mut picks = Vec::new();
        for &a in &actions {
            self.branch(b, a, &mut picks);
            if self.stopped { break; }
        }
        self.menus[depth] = actions;
    }
}

pub(super) fn solve(base: &Engine, deadline: Instant, root_filter: Option<&[i32]>, threads: usize) -> (BestLine, u64, bool) {
    forest(base, Some(deadline), SOLVE_STEP_CAP, root_filter, threads, false)
}

pub(super) fn solve_sim<S: crate::sim::SelectDriver>(
    base: &SimCore<NoopObserver, S>,
    deadline: Instant,
    root_filter: Option<&[i32]>,
    threads: usize,
) -> (BestLine, u64, bool) {
    let hosted = AUTO_DECK_HOLD_INIT_LEN.get();
    let root_sim = base.clone_with_selector(EndgameCaptureSelect::new(hosted));
    forest_sim(root_sim, base.unmodeled_len() == 0, Some(deadline), SOLVE_STEP_CAP, root_filter, threads, false, hosted)
}

/// Prove a public endgame only when the entire forest is independent of randomness.
/// At most one initial deck card is known; future deck layers and the RNG are hidden.
#[allow(dead_code)]
pub(super) fn solve_public(base: &Engine, deadline: Instant, root_filter: Option<&[i32]>, threads: usize) -> (BestLine, u64, bool) {
    if base.pools.deck.len() > 1 {
        return (BestLine::empty(-1), 0, false);
    }
    forest(base, Some(deadline), SOLVE_STEP_CAP, root_filter, threads, true)
}

/// Deterministic single-worker DFS. An incomplete forest supplies only a feasible lower bound.
#[cfg(test)]
pub(super) fn fixed(base: &Engine, cap: u64, root_filter: Option<&[i32]>) -> (BestLine, u64, bool) {
    forest(base, None, cap, root_filter, 1, false)
}

/// Bounded single-worker DFS honoring both a step cap and a wall-clock deadline.
#[allow(dead_code)]
pub(super) fn fixed_before(base: &Engine, cap: u64, deadline: Instant, root_filter: Option<&[i32]>) -> (BestLine, u64, bool) {
    forest(base, Some(deadline), cap, root_filter, 1, false)
}

/// Bounded single-worker DFS directly on a `SimCore` (avoids `Engine -> SimCore` conversion).
pub(super) fn fixed_before_sim<S: crate::sim::SelectDriver>(
    base: &SimCore<NoopObserver, S>,
    cap: u64,
    deadline: Instant,
    root_filter: Option<&[i32]>,
) -> (BestLine, u64, bool) {
    let hosted = AUTO_DECK_HOLD_INIT_LEN.get();
    let root_sim = base.clone_with_selector(EndgameCaptureSelect::new(hosted));
    forest_sim(root_sim, base.unmodeled_len() == 0, Some(deadline), cap, root_filter, 1, false, hosted)
}

/// Prove a public endgame directly on a `SimCore`.
pub(super) fn solve_public_sim<S: crate::sim::SelectDriver>(
    base: &SimCore<NoopObserver, S>,
    deadline: Instant,
    root_filter: Option<&[i32]>,
    threads: usize,
) -> (BestLine, u64, bool) {
    if base.deck_len() > 1 {
        return (BestLine::empty(-1), 0, false);
    }
    let hosted = AUTO_DECK_HOLD_INIT_LEN.get();
    let mut root_sim = base.clone_with_selector(EndgameCaptureSelect::new(hosted));
    root_sim.clear_future_deck_and_set_rng(1);
    forest_sim(root_sim, base.unmodeled_len() == 0, Some(deadline), SOLVE_STEP_CAP, root_filter, threads, true, hosted)
}

struct Task {
    board: EndgameSim,
    prefix: Vec<RecordedCommand>,
}

fn expand_one(parent: &EndgameSim, prefix: &[RecordedCommand], action: i32, picks: &mut Vec<Vec<usize>>,
              deadline: Option<Instant>, steps: &mut u64, cap: u64, complete: &mut bool,
              tasks: &mut Vec<Task>, best: &mut BestLine, public: bool, hosted: Option<usize>) {
    if *steps >= cap || deadline.is_some_and(|d| Instant::now() >= d) {
        *complete = false;
        return;
    }
    if picks.len() > 4 {
        *complete = false;
        return;
    }
    *steps += 1;
    let mut child = parent.clone();
    child.selector_mut().auto_deck_hold_init_len = hosted;
    child.selector_mut().arm_slice(picks);
    let parent_u = parent.unmodeled_len();
    let result = child.step(action);
    let captured = child.selector_mut().take_captured();
    child.selector_mut().disarm();
    if public && !random_free(&child, parent.rng()) {
        *complete = false;
        return;
    }
    match (result, captured) {
        (Ok(()), None) => {
            if child.unmodeled_len() != parent_u {
                *complete = false;
                return;
            }
            let mut path = Vec::with_capacity(prefix.len() + 1);
            path.extend_from_slice(prefix);
            path.push(RecordedCommand { action, selects: picks.clone() });
            if child.is_finished() {
                let rank = LineRank::of_sim(&child);
                if rank > best.rank {
                    best.rank = rank;
                    best.first_action = path[0].action;
                    best.commands = path;
                }
            } else if path.len() < 48 {
                tasks.push(Task { board: child, prefix: path });
            } else {
                *complete = false;
            }
        }
        (Err(_), Some(CapturedSelect::Fixed(pick))) => {
            picks.push(pick);
            expand_one(parent, prefix, action, picks, deadline, steps, cap, complete, tasks, best, public, hosted);
            picks.pop();
        }
        (Err(_), Some(CapturedSelect::Menu { len: n, min: lo, max: hi })) => {
            let mut tried = 0;
            for k in (lo..=hi).rev() {
                let mut pick: Vec<_> = (0..k).collect();
                loop {
                    if *steps >= cap || deadline.is_some_and(|d| Instant::now() >= d) {
                        *complete = false;
                        return;
                    }
                    if tried == 24 {
                        *complete = false;
                        return;
                    }
                    tried += 1;
                    picks.push(pick);
                    expand_one(parent, prefix, action, picks, deadline, steps, cap, complete, tasks, best, public, hosted);
                    pick = picks.pop().unwrap();
                    let Some(i) = (0..k).rfind(|&i| pick[i] < n - k + i) else { break; };
                    pick[i] += 1;
                    for j in i + 1..k { pick[j] = pick[j - 1] + 1; }
                }
            }
        }
        _ => *complete = false,
    }
}

fn forest(base: &Engine, deadline: Option<Instant>, cap: u64, root_filter: Option<&[i32]>, threads: usize, public: bool)
    -> (BestLine, u64, bool) {
    let hosted = AUTO_DECK_HOLD_INIT_LEN.get();
    let Ok(mut root_sim) = EndgameSim::try_from_engine_with(base, NoopObserver, EndgameCaptureSelect::new(hosted)) else {
        return (BestLine::empty(-1), 0, false);
    };
    if public {
        root_sim.clear_future_deck_and_set_rng(1);
    }
    forest_sim(root_sim, base.unsupported.is_empty(), deadline, cap, root_filter, threads, public, hosted)
}

enum DedupEntry {
    One(i32, u8, usize),
    Many(Vec<(i32, u8, usize)>),
}

struct LayerCollector {
    keyed: HashMap<(u64, u64), DedupEntry, BuildHasherDefault<PairHasher>>,
    tasks: Vec<Option<Task>>,
    unkeyed: Vec<Task>,
    live_count: usize,
}

impl LayerCollector {
    fn new() -> Self {
        Self {
            keyed: HashMap::default(),
            tasks: Vec::new(),
            unkeyed: Vec::new(),
            live_count: 0,
        }
    }

    /// Insert a state with exact Pareto dominance on `(score, -depth)` per `exact_tt_key()`.
    /// Returns `true` iff `live_count` increased.
    fn insert(&mut self, board: EndgameSim, prefix: Vec<RecordedCommand>, recycle: &mut Vec<EndgameSim>) -> bool {
        let sc = board.score_of();
        let depth = prefix.len() as u8;
        let Some(key) = tt_key(&board) else {
            self.unkeyed.push(Task { board, prefix });
            self.live_count += 1;
            return true;
        };
        match self.keyed.get_mut(&key) {
            Some(entry) => match entry {
                DedupEntry::One(psc, pd, idx) => {
                    if *psc >= sc && *pd <= depth {
                        recycle.push(board);
                        return false;
                    }
                    if sc >= *psc && depth <= *pd {
                        if let Some(old) = self.tasks[*idx].replace(Task { board, prefix }) {
                            recycle.push(old.board);
                        }
                        *psc = sc;
                        *pd = depth;
                        return false;
                    }
                    let old_entry = (*psc, *pd, *idx);
                    let new_idx = self.tasks.len();
                    self.tasks.push(Some(Task { board, prefix }));
                    *entry = DedupEntry::Many(vec![old_entry, (sc, depth, new_idx)]);
                    self.live_count += 1;
                    true
                }
                DedupEntry::Many(v) => {
                    if v.iter().any(|&(psc, pd, _)| psc >= sc && pd <= depth) {
                        recycle.push(board);
                        return false;
                    }
                    let mut i = 0;
                    let mut removed = 0usize;
                    while i < v.len() {
                        if sc >= v[i].0 && depth <= v[i].1 {
                            let (_, _, old_idx) = v.swap_remove(i);
                            if let Some(old) = self.tasks[old_idx].take() {
                                recycle.push(old.board);
                            }
                            removed += 1;
                        } else {
                            i += 1;
                        }
                    }
                    let new_idx = self.tasks.len();
                    self.tasks.push(Some(Task { board, prefix }));
                    v.push((sc, depth, new_idx));
                    if removed == 0 {
                        self.live_count += 1;
                        true
                    } else {
                        self.live_count = self.live_count + 1 - removed;
                        false
                    }
                }
            },
            None => {
                let new_idx = self.tasks.len();
                self.tasks.push(Some(Task { board, prefix }));
                self.keyed.insert(key, DedupEntry::One(sc, depth, new_idx));
                self.live_count += 1;
                true
            }
        }
    }

    fn into_tasks(self) -> Vec<Task> {
        let mut out = Vec::with_capacity(self.live_count);
        for t in self.tasks.into_iter().flatten() {
            out.push(t);
        }
        out.extend(self.unkeyed);
        out
    }
}

fn merge_collectors(mut collectors: Vec<LayerCollector>, max_states: usize) -> Option<Vec<Task>> {
    if collectors.is_empty() {
        return Some(Vec::new());
    }
    // Start from the largest collector to minimize rehashing and board moves.
    let best_i = collectors
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| c.live_count)
        .map_or(0, |(i, _)| i);
    let mut acc = collectors.swap_remove(best_i);
    if acc.live_count > max_states {
        return None;
    }
    let mut dummy_recycle = Vec::new();
    for c in collectors {
        for task in c.tasks.into_iter().flatten().chain(c.unkeyed.into_iter()) {
            acc.insert(task.board, task.prefix, &mut dummy_recycle);
            dummy_recycle.clear();
            if acc.live_count > max_states {
                return None;
            }
        }
    }
    Some(acc.into_tasks())
}

struct TurnWalk<'a> {
    start_turn: i32,
    deadline: Option<Instant>,
    is_final_turn: bool,
    cap: u64,
    steps: u64,
    complete: bool,
    stopped: bool,
    overflowed: bool,
    hosted: Option<usize>,
    path: Vec<RecordedCommand>,
    best: BestLine,
    menus: Vec<Vec<i32>>,
    boards: Vec<EndgameSim>,
    shared_tt: (&'a SharedExactTt, u64),
    emitted_total: &'a AtomicUsize,
    overflow_flag: &'a AtomicBool,
    collector: LayerCollector,
}

impl TurnWalk<'_> {
    fn branch(&mut self, parent: &EndgameSim, action: i32, picks: &mut Vec<Vec<usize>>) {
        if self.stopped {
            return;
        }
        if (self.steps & 255) == 0 && self.overflow_flag.load(Ordering::Relaxed) {
            self.overflowed = true;
            self.stopped = true;
            return;
        }
        if self.steps >= self.cap {
            self.complete = false;
            self.stopped = true;
            return;
        }
        if (self.steps & 511) == 0 && self.deadline.is_some_and(|d| Instant::now() >= d) {
            if self.is_final_turn {
                self.complete = false;
            } else {
                self.overflowed = true;
                self.overflow_flag.store(true, Ordering::Relaxed);
            }
            self.stopped = true;
            return;
        }
        if picks.len() > 4 {
            self.complete = false;
            return;
        }
        self.steps += 1;
        let mut child = self.boards.pop().map_or_else(
            || {
                let mut c = parent.clone();
                c.selector_mut().auto_deck_hold_init_len = self.hosted;
                c
            },
            |mut b| {
                b.reset_state_from(parent);
                b
            },
        );
        child.selector_mut().arm_slice(picks);
        let parent_u = parent.unmodeled_len();
        let result = child.step(action);
        let captured = child.selector_mut().take_captured();
        child.selector_mut().disarm();
        match (result, captured) {
            (Ok(()), None) => {
                if child.unmodeled_len() != parent_u {
                    self.complete = false;
                    self.boards.push(child);
                    return;
                }
                self.path.push(RecordedCommand { action, selects: std::mem::take(picks) });
                if child.is_finished() {
                    let rank = LineRank::of_sim(&child);
                    if rank > self.best.rank {
                        self.best.rank = rank;
                        self.best.commands.clone_from(&self.path);
                        self.best.first_action = self.path[0].action;
                    }
                    *picks = self.path.pop().unwrap().selects;
                    self.boards.push(child);
                } else if self.path.len() == 48 {
                    self.complete = false;
                    *picks = self.path.pop().unwrap().selects;
                    self.boards.push(child);
                } else if child.turn() != self.start_turn {
                    let next_prefix = self.path.clone();
                    let grew = self.collector.insert(child, next_prefix, &mut self.boards);
                    *picks = self.path.pop().unwrap().selects;
                    if grew {
                        let tot = self.emitted_total.fetch_add(1, Ordering::Relaxed) + 1;
                        if tot > DAG_MAX_RAW_EMITS || self.collector.live_count > DAG_MAX_LAYER_STATES {
                            self.overflow_flag.store(true, Ordering::Relaxed);
                            self.overflowed = true;
                            self.stopped = true;
                        }
                    }
                } else {
                    let depth = self.path.len() as u8;
                    let sc = child.score_of();
                    let pruned = tt_key(&child)
                        .is_some_and(|key| self.shared_tt.0.probe_and_insert(self.shared_tt.1, key, sc, depth));
                    if !pruned {
                        self.visit(&mut child);
                    }
                    *picks = self.path.pop().unwrap().selects;
                    self.boards.push(child);
                }
            }
            (Err(_), Some(CapturedSelect::Fixed(pick))) => {
                self.boards.push(child);
                picks.push(pick);
                self.branch(parent, action, picks);
                picks.pop();
            }
            (Err(_), Some(CapturedSelect::Menu { len: n, min: lo, max: hi })) => {
                self.boards.push(child);
                let mut tried = 0;
                for k in (lo..=hi).rev() {
                    let mut pick: Vec<_> = (0..k).collect();
                    loop {
                        if self.stopped {
                            return;
                        }
                        if tried == 24 {
                            self.complete = false;
                            return;
                        }
                        tried += 1;
                        picks.push(pick);
                        self.branch(parent, action, picks);
                        pick = picks.pop().unwrap();
                        let Some(i) = (0..k).rfind(|&i| pick[i] < n - k + i) else {
                            break;
                        };
                        pick[i] += 1;
                        for j in i + 1..k {
                            pick[j] = pick[j - 1] + 1;
                        }
                    }
                }
            }
            _ => {
                self.boards.push(child);
                self.complete = false;
            }
        }
    }

    fn visit(&mut self, b: &mut EndgameSim) {
        let depth = self.path.len().saturating_sub(1);
        if self.menus.len() <= depth {
            self.menus.resize_with(depth + 1, Vec::new);
        }
        let mut actions = std::mem::take(&mut self.menus[depth]);
        self.complete &= legal_menu_sim(b, &mut actions).1;
        dedup_equivalent_actions_sim(b, &mut actions);
        order_endgame_actions(&mut actions);
        let mut picks = Vec::new();
        for &a in &actions {
            self.branch(b, a, &mut picks);
            if self.stopped {
                break;
            }
        }
        self.menus[depth] = actions;
    }
}

/// Expand all tasks in `intra_tasks` (which are mid-turn) until each path either finishes
/// or crosses into a later turn. Returns `(next_layer_if_not_overflowed, best, steps, complete, final_timeout)`.
#[allow(clippy::too_many_arguments)]
fn expand_turn_parallel(
    intra_tasks: &[Task],
    mut seed_next: LayerCollector,
    threads: usize,
    is_final_turn: bool,
    turn_deadline: Option<Instant>,
    rem_cap: u64,
    hosted: Option<usize>,
) -> (Option<Vec<Task>>, BestLine, u64, bool, bool) {
    if intra_tasks.is_empty() {
        let next = if seed_next.live_count <= DAG_MAX_LAYER_STATES {
            Some(seed_next.into_tasks())
        } else {
            None
        };
        return (next, BestLine::empty(-1), 0, true, false);
    }
    let workers = threads.clamp(1, 32).min(intra_tasks.len());
    let shared_tt = SharedExactTt::global();
    let epoch = shared_tt.next_epoch();
    for task in intra_tasks {
        if let Some(key) = tt_key(&task.board) {
            shared_tt.probe_and_insert(epoch, key, task.board.score_of(), task.prefix.len() as u8);
        }
    }
    let next_idx = AtomicUsize::new(0);
    let emitted_total = AtomicUsize::new(seed_next.live_count);
    let overflow_flag = AtomicBool::new(seed_next.live_count > DAG_MAX_LAYER_STATES);
    let per_worker_cap = rem_cap.div_ceil(workers as u64).max(1);
    let run = || {
        let mut tw = TurnWalk {
            start_turn: 0,
            deadline: turn_deadline,
            is_final_turn,
            cap: per_worker_cap,
            steps: 0,
            complete: true,
            stopped: false,
            overflowed: false,
            hosted,
            path: Vec::new(),
            best: BestLine::empty(-1),
            menus: Vec::new(),
            boards: Vec::new(),
            shared_tt: (shared_tt, epoch),
            emitted_total: &emitted_total,
            overflow_flag: &overflow_flag,
            collector: LayerCollector::new(),
        };
        while !tw.stopped {
            if overflow_flag.load(Ordering::Relaxed) {
                tw.overflowed = true;
                break;
            }
            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
            let Some(task) = intra_tasks.get(idx) else {
                break;
            };
            tw.start_turn = task.board.turn();
            tw.path.clear();
            tw.path.extend_from_slice(&task.prefix);
            let mut b = task.board.clone();
            tw.visit(&mut b);
        }
        (tw.collector, tw.best, tw.steps, tw.complete, tw.overflowed, tw.stopped && !tw.overflowed)
    };

    let mut collectors = Vec::with_capacity(workers + 1);
    if seed_next.live_count > 0 {
        collectors.push(std::mem::replace(&mut seed_next, LayerCollector::new()));
    }
    let mut best = BestLine::empty(-1);
    let mut steps = 0u64;
    let mut complete = true;
    let mut overflowed = false;
    let mut final_stopped = false;
    std::thread::scope(|s| {
        let handles: Vec<_> = (1..workers).map(|_| s.spawn(&run)).collect();
        let (c0, b0, n0, all0, ov0, fs0) = run();
        if c0.live_count > 0 {
            collectors.push(c0);
        }
        if b0.rank > best.rank {
            best = b0;
        }
        steps += n0;
        complete &= all0;
        overflowed |= ov0;
        final_stopped |= fs0;
        for h in handles {
            let (c, b, n, all, ov, fs) = h.join().unwrap();
            if c.live_count > 0 {
                collectors.push(c);
            }
            if b.rank > best.rank {
                best = b;
            }
            steps += n;
            complete &= all;
            overflowed |= ov;
            final_stopped |= fs;
        }
    });

    if overflowed || overflow_flag.load(Ordering::Relaxed) {
        return (None, best, steps, complete, false);
    }
    if final_stopped && is_final_turn {
        return (Some(Vec::new()), best, steps, false, true);
    }
    let merged = merge_collectors(collectors, DAG_MAX_LAYER_STATES);
    (merged, best, steps, complete, false)
}

#[allow(clippy::too_many_arguments)]
fn forest_sim(
    root_sim: EndgameSim,
    base_clean: bool,
    deadline: Option<Instant>,
    cap: u64,
    root_filter: Option<&[i32]>,
    threads: usize,
    public: bool,
    hosted: Option<usize>,
) -> (BestLine, u64, bool) {
    let mut roots = Vec::new();
    let mut probe = root_sim.clone();
    let mut checked = legal_menu_sim(&mut probe, &mut roots).1 && base_clean;
    if public && !random_free(&probe, root_sim.rng()) {
        return (BestLine::empty(-1), 0, false);
    }
    drop(probe);
    if let Some(pub_f) = root_filter {
        checked &= pub_f.iter().all(|a| roots.contains(a));
        roots.retain(|a| pub_f.contains(a));
    }
    dedup_equivalent_actions_sim(&root_sim, &mut roots);
    order_endgame_actions(&mut roots);
    if roots.is_empty() { return (BestLine::empty(-1), 0, false); }
    if threads <= 1 {
        let mut w = Walk { deadline, cap, steps: 0, complete: true, public,
            stopped: false, hosted, path: Vec::new(), best: BestLine::empty(-1), menus: Vec::new(), boards: Vec::new(),
            tt: ExactTt::default(), shared_tt: None };
        let mut picks = Vec::new();
        for &action in &roots {
            w.branch(&root_sim, action, &mut picks);
            if w.stopped { break; }
        }
        let proven = checked && w.complete && !w.best.commands.is_empty();
        return (w.best, w.steps, proven);
    }

    let mut prep_steps = 0u64;
    let mut prep_complete = true;
    let mut prep_best = BestLine::empty(-1);
    let mut frontier = Vec::with_capacity(roots.len() * 6);

    // Hybrid Turn-Boundary Exact Layered DAG for multi-turn deterministic endgames.
    // Globally merges identical exact_tt_key() states at every turn boundary (eliminating
    // exponential cross-turn re-expansion of suboptimal prefixes). If any layer exceeds
    // DAG_MAX_LAYER_STATES or the intermediate DAG time cap, seamlessly falls back to
    // 24-core Shared-TT DFS directly from the last complete, globally deduplicated layer!
    let mut dag_handled = false;
    if !public && root_sim.turn() < root_sim.limit_turn() {
        let root_turn = root_sim.turn();
        let dag_deadline = deadline.map(|d| {
            let now = Instant::now();
            let rem = d.saturating_duration_since(now);
            now + rem * 55 / 100
        });
        let mut picks = Vec::new();
        let mut root_expanded = Vec::with_capacity(roots.len() * 4);
        for &a in &roots {
            expand_one(
                &root_sim, &[], a, &mut picks, deadline, &mut prep_steps, cap,
                &mut prep_complete, &mut root_expanded, &mut prep_best, false, hosted,
            );
        }
        // Split root children into same-turn intra tasks vs already crossed into a later turn.
        let mut intra_col = LayerCollector::new();
        let mut next_seed = LayerCollector::new();
        let mut recycle = Vec::new();
        for task in root_expanded {
            if task.board.turn() == root_turn {
                intra_col.insert(task.board, task.prefix, &mut recycle);
            } else {
                next_seed.insert(task.board, task.prefix, &mut recycle);
            }
            recycle.clear();
        }
        let mut intra_tasks = intra_col.into_tasks();
        // Expand up to 2 quick intra-turn plies on Turn 0 if intra_tasks is small so all cores stay busy.
        let min_tasks = threads.clamp(2, 32) * 2;
        for _ in 0..2 {
            if !prep_complete || intra_tasks.is_empty() || intra_tasks.len() >= min_tasks {
                break;
            }
            if dag_deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            let mut next_intra_col = LayerCollector::new();
            let mut menu = Vec::with_capacity(12);
            let mut tmp_out = Vec::with_capacity(8);
            for mut task in intra_tasks {
                prep_complete &= legal_menu_sim(&mut task.board, &mut menu).1;
                dedup_equivalent_actions_sim(&task.board, &mut menu);
                order_endgame_actions(&mut menu);
                for &a in &menu {
                    picks.clear();
                    tmp_out.clear();
                    expand_one(
                        &task.board, &task.prefix, a, &mut picks, deadline, &mut prep_steps, cap,
                        &mut prep_complete, &mut tmp_out, &mut prep_best, false, hosted,
                    );
                    for child_task in tmp_out.drain(..) {
                        if child_task.board.turn() == root_turn {
                            next_intra_col.insert(child_task.board, child_task.prefix, &mut recycle);
                        } else {
                            next_seed.insert(child_task.board, child_task.prefix, &mut recycle);
                        }
                        recycle.clear();
                    }
                }
            }
            intra_tasks = next_intra_col.into_tasks();
        }

        // Complete Turn 0 -> Turn 1 boundary.
        let (turn1_opt, t0_best, t0_steps, t0_complete, _) = expand_turn_parallel(
            &intra_tasks,
            next_seed,
            threads,
            false,
            dag_deadline,
            cap.saturating_sub(prep_steps),
            hosted,
        );
        prep_steps += t0_steps;
        if t0_best.rank > prep_best.rank {
            prep_best = t0_best;
        }

        let mut layer_opt = if let Some(mut layer1) = turn1_opt {
            prep_complete &= t0_complete;
            // Advance subsequent turns one turn boundary at a time!
            loop {
                if layer1.is_empty() {
                    break Some(Vec::new());
                }
                let is_final_turn = layer1.iter().all(|t| t.board.turn() >= t.board.limit_turn());
                let turn_dl = if is_final_turn { deadline } else { dag_deadline };
                if !is_final_turn && turn_dl.is_some_and(|d| Instant::now() >= d) {
                    break Some(layer1);
                }
                if prep_steps >= cap || deadline.is_some_and(|d| Instant::now() >= d) {
                    return (prep_best, prep_steps, false);
                }
                let (next_opt, tb, ts, tc, final_timeout) = expand_turn_parallel(
                    &layer1,
                    LayerCollector::new(),
                    threads,
                    is_final_turn,
                    turn_dl,
                    cap.saturating_sub(prep_steps),
                    hosted,
                );
                prep_steps += ts;
                if tb.rank > prep_best.rank {
                    prep_best = tb;
                }
                if final_timeout {
                    return (prep_best, prep_steps, false);
                }
                if let Some(nl) = next_opt {
                    prep_complete &= tc;
                    layer1 = nl;
                } else {
                    // Layer overflowed or hit intermediate DAG deadline: hand complete `layer1` to DFS!
                    break Some(layer1);
                }
            }
        } else {
            // Turn 0 itself overflowed (e.g. massive intra-turn draw loop): fall back to standard DFS from root.
            None
        };

        if let Some(rem_layer) = layer_opt.take() {
            if rem_layer.is_empty() {
                let proven = checked && prep_complete && !prep_best.commands.is_empty();
                return (prep_best, prep_steps, proven);
            }
            frontier = rem_layer;
            // Explore highest-scoring turn-boundary states first for stronger TT dominance and anytime bounds.
            frontier.sort_unstable_by(|a, b| b.board.score_of().cmp(&a.board.score_of()));
            dag_handled = true;
        }
    }

    // Standard depth-3 frontier splitter (used for rem == 0, public proofs, or Turn-0 DAG overflow).
    if !dag_handled {
        let mut picks = Vec::new();
        for &a in &roots {
            expand_one(&root_sim, &[], a, &mut picks, deadline, &mut prep_steps, cap, &mut prep_complete, &mut frontier, &mut prep_best, public, hosted);
            if public && !prep_complete {
                return (prep_best, prep_steps, false);
            }
        }
    }
    {
        let mut picks = Vec::new();
        let target_tasks = threads.clamp(2, 32) * 8;
        let max_split_plies = if dag_handled { 2 } else { 3 };
        for _ in 0..max_split_plies {
            if !prep_complete || frontier.is_empty() || frontier.len() >= target_tasks { break; }
            let mut next_layer = Vec::with_capacity(frontier.len() * 6);
            let mut layer_tt: ExactTt = ExactTt::default();
            let mut menu = Vec::with_capacity(12);
            for mut task in frontier {
                let rng = task.board.rng();
                prep_complete &= legal_menu_sim(&mut task.board, &mut menu).1;
                if public && !random_free(&task.board, rng) {
                    return (prep_best, prep_steps, false);
                }
                dedup_equivalent_actions_sim(&task.board, &mut menu);
                order_endgame_actions(&mut menu);
                for &a in &menu {
                    picks.clear();
                    let before = next_layer.len();
                    expand_one(&task.board, &task.prefix, a, &mut picks, deadline, &mut prep_steps, cap, &mut prep_complete, &mut next_layer, &mut prep_best, public, hosted);
                    if public && !prep_complete {
                        return (prep_best, prep_steps, false);
                    }
                    let mut w_idx = before;
                    for r_idx in before..next_layer.len() {
                        let keep = if let Some(key) = tt_key(&next_layer[r_idx].board) {
                            let sc = next_layer[r_idx].board.score_of();
                            let d = next_layer[r_idx].prefix.len() as u8;
                            match layer_tt.get(&key) {
                                Some(&(psc, pd)) if psc >= sc && pd <= d => false,
                                _ => {
                                    layer_tt.insert(key, (sc, d));
                                    true
                                }
                            }
                        } else {
                            true
                        };
                        if keep {
                            if w_idx != r_idx { next_layer.swap(w_idx, r_idx); }
                            w_idx += 1;
                        }
                    }
                    next_layer.truncate(w_idx);
                }
            }
            frontier = next_layer;
        }
    }
    if frontier.is_empty() {
        let proven = checked && prep_complete && !prep_best.commands.is_empty();
        return (prep_best, prep_steps, proven);
    }

    let workers = threads.clamp(1, 32).min(frontier.len());
    let shared_tt = SharedExactTt::global();
    let epoch = shared_tt.next_epoch();
    // Pre-seed deduplicated frontier states into the shared TT so workers never re-expand
    // states that are already queued on another worker's frontier task at shallower/equal depth.
    for task in &frontier {
        if let Some(key) = tt_key(&task.board) {
            shared_tt.probe_and_insert(epoch, key, task.board.score_of(), task.prefix.len() as u8);
        }
    }
    let rem_cap = cap.saturating_sub(prep_steps);
    let next = AtomicUsize::new(0);
    let run = || {
        let mut w = Walk { deadline, cap: rem_cap.div_ceil(workers as u64).max(1), steps: 0, complete: true, public,
            stopped: false, hosted, path: Vec::new(), best: BestLine::empty(-1), menus: Vec::new(), boards: Vec::new(),
            tt: ExactTt::default(), shared_tt: Some((shared_tt, epoch)) };
        while !w.stopped {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            let Some(task) = frontier.get(idx) else { break; };
            w.path.clear();
            w.path.extend_from_slice(&task.prefix);
            let mut b = task.board.clone();
            w.visit(&mut b);
        }
        (w.best, w.steps, w.complete)
    };
    let (mut best, mut steps, mut complete) = (prep_best, prep_steps, prep_complete);
    std::thread::scope(|s| {
        let handles: Vec<_> = (1..workers).map(|_| s.spawn(&run)).collect();
        let (b0, n0, all0) = run();
        if b0.rank > best.rank { best = b0; }
        steps += n0; complete &= all0;
        for h in handles {
            let (b, n, all) = h.join().unwrap();
            if b.rank > best.rank { best = b; }
            steps += n; complete &= all;
        }
    });
    let proven = checked && complete && !best.commands.is_empty();
    (best, steps, proven)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::FastEngine;

    #[test]
    fn public_proof_rejects_a_rewound_cost_lottery_but_proves_a_fixed_coupon() {
        for random in [true, false] {
            let mut tables = data!({});
            for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
            let order = if random { "Random" } else { "Last" };
            tables["ProduceCardSearch"] = data!([{"id":"couponTarget","cardPositionType":"DeckHand",
                "orderType":order,"limitCount":1}]);
            tables["ProduceExamEffect"] = data!([
                {"id":"grant","effectType":"ExamSearchPlayCardStaminaConsumptionChange","effectValue1":0,
                    "effectCount":1,"produceCardSearchId":"couponTarget"},
                {"id":"win","effectType":"ExamAggressive","effectValue1":90,"effectCount":1}
            ]);
            tables["ProduceDrink"] = data!([{"id":"coupon","produceDrinkEffectIds":["grant"]}]);
            tables["ProduceCard"] = data!([{"id":"blank"},
                {"id":"winner","stamina":5,"playEffects":[{"produceExamEffectId":"win"}]}]);
            let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
            let mut b = Engine::empty(master, &mut data!({}));
            b.turn = 1; b.limit_turn = 1; b.play_per_turn = 1; b.stamina = 1; b.max_stamina = 1;
            let blank = b.add_card(data!({"id":"blank"}));
            let winner = b.add_card(data!({"id":"winner"}));
            b.pools.deck.push(blank); b.pools.hand.push(winner);
            b.drinks.push(Drink::new(data!("coupon")).unwrap());
            let mut sim = FastEngine::try_from_engine(&b).unwrap();
            let deadline = || Instant::now() + Duration::from_secs(5);
            // Probe both at the root and one step into DFS/parallel frontier preparation.
            for already_granted in [false, true] {
                if already_granted { sim.step(-2).unwrap(); }
                for seed in [1, u32::MAX] {
                    sim.clear_future_deck_and_set_rng(seed);
                    let (line, _, proven) = fixed_before_sim(&sim, 64, deadline(), None);
                    assert!(proven);
                    // Seed 1 discounts the deck blank, so the winning hand action disappears
                    // and no subsequent step consumes RNG: checking only the final word lies.
                    assert_eq!(line.rank.score, if random && seed == 1 { 0 } else { 90 });
                }
                for threads in [1, 3] {
                    let (line, _, proven) = solve_public_sim(&sim, deadline(), None, threads);
                    assert_eq!(proven, !random);
                    if proven {
                        let mut replay = sim.clone();
                        for cmd in &line.commands { replay.step(cmd.action).unwrap(); }
                        assert!(replay.is_finished());
                        assert_eq!(replay.score_of(), 90);
                    }
                }
            }
        }
    }

    #[test]
    fn exact_tt_keeps_lower_score_when_it_unlocks_the_winning_card() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([
            {"id":"draw","produceDrinkEffectIds":["draw"]},
            {"id":"count","produceDrinkEffectIds":["perHand","shield"]}
        ]);
        tables["ProduceCardSearch"] = data!([{"id":"hand","cardPositionType":"Hand"}]);
        tables["ProduceExamEffect"] = data!([
            {"id":"draw","effectType":"ExamCardDraw","effectValue1":1,"effectCount":1},
            {"id":"perHand","effectType":"ExamEffectPerSearchCount","produceCardSearchId":"hand","chainProduceExamEffectId":"ten"},
            {"id":"ten","effectType":"ExamAggressive","effectValue1":10,"effectCount":1},
            {"id":"shield","effectType":"ExamBlock","effectValue1":1,"effectCount":1},
            {"id":"win","effectType":"ExamAggressive","effectValue1":90,"effectCount":1}
        ]);
        tables["ProduceExamTrigger"] = data!([{"id":"shieldAndLowScore","fieldStatusTypes":["BlockUp","ConditionThresholdMultiple"],
            "fieldStatusValues":[1,10],"fieldStatusCheckTypes":["","ProduceExamFieldStatusCheckType_Not"]}]);
        tables["ProduceCard"] = data!([{"id":"winner","playProduceExamTriggerId":"shieldAndLowScore",
            "playEffects":[{"produceExamEffectId":"win"}]}]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{"handLimit":1},"tables":tables})).unwrap());
        let mut b = Engine::empty(master, &mut data!({}));
        b.turn = 1; b.limit_turn = 1; b.play_per_turn = 1;
        let card = b.add_card(data!({"id":"winner"})); b.pools.deck.push(card);
        for id in ["draw", "count"] { b.drinks.push(Drink::new(data!(id)).unwrap()); }
        // draw->count and count->draw have identical resources, pools, and drinks, but only
        // the lower-scoring order may play the shielded finisher.
        let sim = FastEngine::try_from_engine(&b).unwrap();
        for (order, score, can_finish) in [([-2, -3], 10, false), ([-3, -2], 0, true)] {
            let mut after = sim.clone();
            for action in order { after.step(action).unwrap(); }
            assert_eq!((after.hand_len(), after.score_of(), after.can_play_card(0)), (1, score, can_finish));
        }
        for threads in [1, 3] {
            let (line, _, proven) = solve_public_sim(&sim, Instant::now() + Duration::from_secs(5), None, threads);
            assert!(proven);
            assert_eq!((line.first_action, line.rank.score), (-3, 90));
        }
    }

    #[test]
    fn hosted_hold_distinguishes_playing_identical_copies_before_drawing() {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"swap","produceDrinkEffectIds":["hold","draw"]}]);
        tables["ProduceCardSearch"] = data!([{"id":"both","cardPositionType":"ProduceCardPositionType_DeckGrave"}]);
        tables["ProduceExamEffect"] = data!([
            {"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"both","movePositionType":"ProduceCardMovePositionType_Hold","pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"effectCount":1},
            {"id":"draw","effectType":"ExamCardDraw","effectValue1":1,"effectCount":1},
            {"id":"win","effectType":"ExamAggressive","effectValue1":90,"effectCount":1}
        ]);
        tables["ProduceCard"] = data!([{"id":"blank"},{"id":"winner","playEffects":[{"produceExamEffectId":"win"}]}]);
        let master = Master::from_pack(data!({"version":2,"rules":{"holdLimit":1,"handLimit":3},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1;
        root.limit_turn = 1;
        root.play_per_turn = 2;
        root.drinks.push(Drink::new(data!("swap")).unwrap());
        let early = root.add_card(data!({"id":"blank"}));
        let winner = root.add_card(data!({"id":"winner"}));
        let late = root.add_card(data!({"id":"blank"}));
        root.pools.hand = vec![late, early];
        root.pools.deck.push(winner);
        // Playing slot 0 puts the later blank in the grave: Hold takes the
        // winner instead. Only the earlier copy leaves the winner drawable.
        let opts = SolveOptions { budget_ms: 500, ..Default::default() };
        let result = solve_open_route(&root, opts, &[0, 1, -1], Vec::new(), Some(3)).unwrap();
        assert!(result.exhaustive);
        assert_eq!((result.commands[0].action, result.score), (1, 90));
        assert_eq!(route::replay_route_score(&root, &result.commands, Some(3)), Some(90));

        // Force the losing copy under TargetScore (no exact probe). A single
        // worker treating Hold as interactive could incorrectly claim a win.
        let opts = SolveOptions {
            budget_ms: 100, threads: 3, objective: SearchObjective::target_score(90), ..opts
        };
        let result = solve_open_route(&root, opts, &[0], Vec::new(), Some(3)).unwrap();
        assert!(!result.exhaustive);
        assert_eq!((result.commands[0].action, result.score), (0, 0));
        assert_eq!(route::replay_route_score(&root, &result.commands, Some(3)), Some(0));
    }

    #[test]
    fn fixed_hold_does_not_hide_a_later_interactive_discard() {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"swap","produceDrinkEffectIds":["hold","discard"]}]);
        tables["ProduceCardSearch"] = data!([{"id":"d","cardPositionType":"ProduceCardPositionType_Deck"},
            {"id":"h","cardPositionType":"ProduceCardPositionType_Hand"}]);
        tables["ProduceExamEffect"] = data!([
            {"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"d","movePositionType":"ProduceCardMovePositionType_Hold","pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"effectCount":1},
            {"id":"discard","effectType":"ExamCardMove","produceCardSearchId":"h","movePositionType":"ProduceCardMovePositionType_Lost","pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"effectCount":1},
            {"id":"win","effectType":"ExamAggressive","effectValue1":90,"effectCount":1}]);
        tables["ProduceCard"] = data!([{"id":"blank"},{"id":"winner","playEffects":[{"produceExamEffectId":"win"}]}]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{"holdLimit":1},"tables":tables})).unwrap());
        let mut b = Engine::empty(master, &mut data!({})); b.turn = 1; b.limit_turn = 1;
        b.play_per_turn = 1;
        b.drinks.push(Drink::new(data!("swap")).unwrap());
        for id in ["winner","blank"] { let card = b.add_card(data!({"id":id})); b.pools.hand.push(card); }
        for _ in 0..2 { let card = b.add_card(data!({"id":"blank"})); b.pools.deck.push(card); }
        let _hosted = AutoDeckHoldGuard::set(Some(4));
        let (cut, spent, done) = fixed(&b, 1, Some(&[-2]));
        assert_eq!(spent, 1);
        assert!(!done && cut.commands.is_empty()); // unresolved fixed Hold, not a successful terminal
        let (full, spent, done) = fixed(&b, 128, Some(&[-2,-1]));
        assert!(done && spent < 128);
        assert_eq!((full.rank.score, full.commands[0].action), (90, -2));
        let (best, _, proven) = solve(&b, Instant::now()+Duration::from_secs(1), Some(&[-2,-1]), 2);
        assert!(proven); assert_eq!(best.rank.score, 90);
        assert_eq!(best.commands[0].action, -2);
        assert_eq!(best.commands[0].selects, [vec![0], vec![1]]);
        for c in &best.commands { b.step_with_selects(c.action, c.selects.clone()).unwrap(); }
        assert_eq!(b.score_of(), best.rank.score);
    }

    #[test]
    fn exact_tt_prunes_commuting_drinks_and_preserves_global_optimum() {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        tables["ProduceDrink"] = data!([
            {"id":"d_rev","produceDrinkEffectIds":["rev"]},
            {"id":"d_buf","produceDrinkEffectIds":["buf"]},
            {"id":"d_agg","produceDrinkEffectIds":["agg"]}
        ]);
        tables["ProduceExamEffect"] = data!([
            {"id":"rev","effectType":"ExamReview","effectValue1":5,"effectCount":1},
            {"id":"buf","effectType":"ExamLessonBuff","effectValue1":4,"effectCount":1},
            {"id":"agg","effectType":"ExamAggressive","effectValue1":3,"effectCount":1},
            {"id":"hit","effectType":"ExamLesson","effectValue1":10,"effectCount":1}
        ]);
        tables["ProduceCard"] = data!([
            {"id":"c_hit","playEffects":[{"produceExamEffectId":"hit"}]}
        ]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{"turnStartDistribute":1},"tables":tables})).unwrap());
        let mut b = Engine::empty(master, &mut data!({}));
        b.turn = 1;
        b.limit_turn = 2;
        b.play_per_turn = 1;
        for id in ["d_rev", "d_buf", "d_agg"] {
            b.drinks.push(Drink::new(data!(id)).unwrap());
        }
        let c1 = b.add_card(data!({"id":"c_hit"}));
        let c2 = b.add_card(data!({"id":"c_hit"}));
        b.pools.hand.push(c1);
        b.pools.deck.push(c2);

        // 3 distinct drinks have 3! = 6 commuting permutations on Turn 1 before playing c_hit.
        // Without TT, all 6 permutations expand Turn 2 identically; with TT, 5 of 6 prune immediately!
        let (best, steps, proven) = fixed(&b, 100_000, None);
        assert!(proven);
        let mut replay = b.clone();
        for c in &best.commands {
            replay.step_with_selects(c.action, c.selects.clone()).unwrap();
        }
        assert_eq!(replay.score_of(), best.rank.score);
        assert!(best.rank.score > 20, "expected buffed multi-turn score, got {}", best.rank.score);
        // Brute-force tree for 3 drinks + 1 card across 2 turns exceeds 250 steps; TT collapses it sharply.
        assert!(steps < 160, "expected TT pruning to keep steps compact, got {steps}");

        // Verify multi-threaded Hybrid Turn-Boundary Layered DAG matches single-threaded reference DFS.
        let sim = FastEngine::try_from_engine(&b).unwrap();
        for threads in [2, 4] {
            let (dag_best, _, dag_proven) = solve_sim(&sim, Instant::now() + Duration::from_secs(5), None, threads);
            assert!(dag_proven, "hybrid DAG must prove 2-turn commuting-drink optimum");
            assert_eq!(dag_best.rank, best.rank, "hybrid DAG must match exact single-thread DFS optimum");
            let mut r2 = b.clone();
            for c in &dag_best.commands {
                r2.step_with_selects(c.action, c.selects.clone()).unwrap();
            }
            assert_eq!(r2.score_of(), dag_best.rank.score);
        }
    }

    #[test]
    fn hybrid_layered_dag_matches_single_thread_dfs_across_three_turns_with_root_filter() {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        tables["ProduceDrink"] = data!([
            {"id":"d_rev","produceDrinkEffectIds":["rev"]},
            {"id":"d_buf","produceDrinkEffectIds":["buf"]}
        ]);
        tables["ProduceExamEffect"] = data!([
            {"id":"rev","effectType":"ExamReview","effectValue1":6,"effectCount":1},
            {"id":"buf","effectType":"ExamLessonBuff","effectValue1":5,"effectCount":1},
            {"id":"hit","effectType":"ExamLesson","effectValue1":12,"effectCount":1},
            {"id":"big","effectType":"ExamLesson","effectValue1":25,"effectCount":1}
        ]);
        tables["ProduceCard"] = data!([
            {"id":"c_hit","playEffects":[{"produceExamEffectId":"hit"}]},
            {"id":"c_big","playEffects":[{"produceExamEffectId":"big"}]}
        ]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{"turnStartDistribute":1},"tables":tables})).unwrap());
        let mut b = Engine::empty(master, &mut data!({}));
        b.turn = 1;
        b.limit_turn = 3;
        b.play_per_turn = 1;
        for id in ["d_rev", "d_buf"] {
            b.drinks.push(Drink::new(data!(id)).unwrap());
        }
        let h0 = b.add_card(data!({"id":"c_hit"}));
        let h1 = b.add_card(data!({"id":"c_big"}));
        let d0 = b.add_card(data!({"id":"c_hit"}));
        let d1 = b.add_card(data!({"id":"c_big"}));
        b.pools.hand.extend([h0, h1]);
        b.pools.deck.extend([d0, d1]);

        let sim = FastEngine::try_from_engine(&b).unwrap();
        let (ref_all, _, ref_proven) = fixed(&b, 200_000, None);
        assert!(ref_proven);
        let (dag_all, _, dag_proven) = solve_sim(&sim, Instant::now() + Duration::from_secs(5), None, 4);
        assert!(dag_proven);
        assert_eq!(dag_all.rank, ref_all.rank);

        // Also test root_filter parity (force holding drinks on Turn 1).
        let rf = [0i32, 1i32, -1i32];
        let (ref_f, _, ref_fp) = fixed(&b, 200_000, Some(&rf));
        assert!(ref_fp);
        let (dag_f, _, dag_fp) = solve_sim(&sim, Instant::now() + Duration::from_secs(5), Some(&rf), 4);
        assert!(dag_fp);
        assert_eq!(dag_f.rank, ref_f.rank);
        assert!(rf.contains(&dag_f.first_action));
    }
}
