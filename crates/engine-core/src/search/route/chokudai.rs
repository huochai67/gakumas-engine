//! Turn-boundary state-graph Chokudai Search with MAP-Elites behavioral bucketing,
//! DAG deduplication/dominance pruning, self-adapting continuation-policy pricing,
//! and bounded exact TT-endgame tail completion. Zero NN dependency.
use super::*;
use std::hash::{BuildHasherDefault, Hasher};

const NICHE_CAP: usize = 4;
const MAX_DAG_ENTRIES: usize = 32_768;
const MAX_NODES_PER_LAYER: usize = 512;
const RIDGE_DIM: usize = 15;
const RIDGE_LAMBDA: f64 = 1.0;

/// Zero-NN online in-game Ridge value estimator V_hat(s) -> ln(final_score).
/// Incrementally accumulates 15x15 normal equations (XtX, Xty) from priced turn-boundary states
/// and refits via Cholesky factorization (~4 us) every 32 observations.
struct OnlineRidgeValue {
    xtx: [[f64; RIDGE_DIM]; RIDGE_DIM],
    xty: [f64; RIDGE_DIM],
    w: [f64; RIDGE_DIM],
    count: u32,
    ready: bool,
}

impl OnlineRidgeValue {
    fn new() -> Self {
        Self {
            xtx: [[0.0; RIDGE_DIM]; RIDGE_DIM],
            xty: [0.0; RIDGE_DIM],
            w: [0.0; RIDGE_DIM],
            count: 0,
            ready: false,
        }
    }

    #[inline]
    fn features(b: &LiveSim) -> [f64; RIDGE_DIM] {
        let lim = f64::from(b.limit_turn().max(1));
        let turn = f64::from(b.turn().max(0));
        let rem = (lim - turn).max(0.0);
        let max_st = f64::from(b.max_stamina().max(1));
        let st = b.stance_ty();
        [
            1.0,
            turn / lim,
            rem / lim,
            f64::from(b.score_of().max(1)).ln() / 16.0,
            (f64::from(b.stamina().max(0)) / max_st).min(1.5),
            f64::from(b.block().max(0) + 1).ln() / 6.0,
            f64::from(b.review().max(0) + 1).ln() / 6.0,
            f64::from(b.aggressive().max(0) + 1).ln() / 6.0,
            f64::from(b.concentration().max(0) + 1).ln() / 6.0,
            (f64::from(b.full_power_point().max(0)) / 10.0).min(2.0),
            f64::from(u8::from(st == 1)),
            f64::from(u8::from(st == 2 || st == 4)),
            f64::from(u8::from(st == 3)),
            f64::from(b.drinks_remaining().max(0)) / 4.0,
            f64::from(b.hold_len().min(4) as u32) / 4.0,
        ]
    }

    #[inline]
    fn observe_vec(&mut self, phi: &[f64; RIDGE_DIM], target: f64, weight: f64) {
        for i in 0..RIDGE_DIM {
            let wi = weight * phi[i];
            self.xty[i] += wi * target;
            for j in i..RIDGE_DIM {
                self.xtx[i][j] += wi * phi[j];
            }
        }
        self.count = self.count.saturating_add(1);
        if self.count >= 32 && (self.count & 31) == 0 {
            self.fit();
        }
    }

    #[inline]
    fn observe(&mut self, b: &LiveSim, terminal_score: i32, weight: f64) {
        if terminal_score <= 0 {
            return;
        }
        let phi = Self::features(b);
        let y = f64::from(terminal_score).ln();
        self.observe_vec(&phi, y, weight);
    }

    fn fit(&mut self) {
        // Symmetric Cholesky L * L^T = XtX + lambda * I.
        let mut l = [[0.0f64; RIDGE_DIM]; RIDGE_DIM];
        for i in 0..RIDGE_DIM {
            for j in 0..=i {
                let mut sum = if i >= j { self.xtx[j][i] } else { self.xtx[i][j] };
                if i == j {
                    // Do not regularize bias term heavily; regularize slopes with RIDGE_LAMBDA.
                    sum += if i == 0 { 1e-4 } else { RIDGE_LAMBDA };
                }
                for k in 0..j {
                    sum -= l[i][k] * l[j][k];
                }
                if i == j {
                    if sum <= 1e-12 || !sum.is_finite() {
                        return;
                    }
                    l[i][j] = sum.sqrt();
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
        }
        // Forward substitution: L * z = Xty
        let mut z = [0.0f64; RIDGE_DIM];
        for i in 0..RIDGE_DIM {
            let mut sum = self.xty[i];
            for k in 0..i {
                sum -= l[i][k] * z[k];
            }
            z[i] = sum / l[i][i];
        }
        // Backward substitution: L^T * w = z
        let mut w = [0.0f64; RIDGE_DIM];
        for i in (0..RIDGE_DIM).rev() {
            let mut sum = z[i];
            for k in (i + 1)..RIDGE_DIM {
                sum -= l[k][i] * w[k];
            }
            w[i] = sum / l[i][i];
            if !w[i].is_finite() {
                return;
            }
        }
        self.w = w;
        self.ready = true;
    }

    #[inline]
    fn predict(&self, b: &LiveSim) -> f64 {
        let phi = Self::features(b);
        let mut acc = 0.0;
        for i in 0..RIDGE_DIM {
            acc += self.w[i] * phi[i];
        }
        acc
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

type DagMap = HashMap<(u64, u64), i32, BuildHasherDefault<PairHasher>>;

/// Behavioral niche descriptor for MAP-Elites bucketing at turn boundaries.
/// Separates strategic regimes (drinks remaining, stance/FPP phase, core buff tier,
/// hold/deck phase) so short-sighted early-drink states never evict long-term setups.
#[inline]
pub(super) fn niche_key(b: &LiveSim, coarse: bool) -> u64 {
    let mut dmask = 0u64;
    let mut dcnt = 0u64;
    let nd = b.drinks_len().min(6);
    for i in 0..nd {
        let u = b.drink_uses(i);
        if u > 0 {
            dmask |= 1u64 << i;
            dcnt += u.min(2) as u64;
        }
    }
    let drink_part = if coarse { dcnt.min(7) } else { dmask };

    let has_stance = b.stance_ty() != 0 || b.full_power_point() > 0 || b.full_power_point_sum() > 0;
    let regime = if has_stance {
        let fpp_bin = match b.full_power_point() {
            0..=3 => 0u64,
            4..=6 => 1,
            7..=9 => 2,
            _ => 3,
        };
        (stance_code_sim(b) << 2) | fpp_bin
    } else {
        let rev = b.review();
        let lb = b.concentration();
        let pb = b.nn_layer_turns(crate::status::Kind::parameterBuff);
        let rev_tier = if rev >= 80 { 3u64 } else if rev >= 30 { 2 } else if rev > 0 { 1 } else { 0 };
        let lb_tier = if lb >= 35 { 3u64 } else if lb >= 12 { 2 } else if lb > 0 { 1 } else { 0 };
        let pb_bit = u64::from(pb > 0);
        (pb_bit << 4) | (rev_tier << 2) | lb_tier
    };

    let hold_bin = b.hold_len().min(2) as u64;
    let deck_bin = if coarse {
        0u64
    } else {
        ((b.deck_len() / 3) & 3) as u64
    };

    (drink_part << 16) | (regime << 8) | (hold_bin << 4) | deck_bin
}

#[inline]
fn macro_dag_key(b: &LiveSim) -> (u64, u64) {
    b.macro_dag_key()
}

struct TurnNode {
    board: LiveSim,
    prefix: Vec<RecordedCommand>,
    est_rank: LineRank,
    expanded: bool,
}

#[derive(Default)]
struct NicheBucket {
    nodes: Vec<TurnNode>,
}

impl NicheBucket {
    fn insert(&mut self, node: TurnNode) -> bool {
        let pos = self.nodes.partition_point(|n| n.est_rank >= node.est_rank);
        if pos >= NICHE_CAP {
            return false;
        }
        self.nodes.insert(pos, node);
        if self.nodes.len() > NICHE_CAP {
            self.nodes.pop();
        }
        true
    }

    fn next_unexpanded(&mut self) -> Option<usize> {
        self.nodes.iter().position(|n| !n.expanded)
    }
}

#[derive(Default)]
struct TurnLayer {
    niches: HashMap<u64, NicheBucket, BuildHasherDefault<IdentityHasher>>,
    niche_order: Vec<u64>,
    dag_best: DagMap,
    rr_cursor: usize,
    total_nodes: usize,
}

impl TurnLayer {
    #[inline]
    fn is_dominated(&self, key: &(u64, u64), score: i32) -> bool {
        self.dag_best.get(key).is_some_and(|&prev| prev >= score)
    }

    fn admit_and_insert(&mut self, key: (u64, u64), niche: u64, node: TurnNode) -> bool {
        let sc = node.board.score_of();
        if self.is_dominated(&key, sc) {
            return false;
        }
        if self.dag_best.len() < MAX_DAG_ENTRIES || self.dag_best.contains_key(&key) {
            self.dag_best.insert(key, sc);
        }
        if !self.niches.contains_key(&niche) {
            if self.total_nodes >= MAX_NODES_PER_LAYER {
                return false;
            }
            self.niche_order.push(niche);
            self.niches.insert(niche, NicheBucket::default());
        }
        let bucket = self.niches.get_mut(&niche).unwrap();
        let before = bucket.nodes.len();
        let inserted = bucket.insert(node);
        if inserted && bucket.nodes.len() > before {
            self.total_nodes += 1;
        }
        inserted
    }

    /// Pop the next unexpanded `(niche, node_idx)` in round-robin order across behavioral niches.
    /// First prefers the highest-estimated unexpanded niche on initial passes, then cycles fairly
    /// across all active niches so no strategic regime (e.g., deferred drinks or alternate stance)
    /// is ever starved.
    fn pop_next(&mut self, prefer_best: bool) -> Option<(LiveSim, Vec<RecordedCommand>, LineRank)> {
        let n = self.niche_order.len();
        if n == 0 {
            return None;
        }
        if prefer_best {
            let mut best_choice: Option<(u64, usize, LineRank)> = None;
            for &nk in &self.niche_order {
                if let Some(bucket) = self.niches.get_mut(&nk) {
                    if let Some(idx) = bucket.next_unexpanded() {
                        let r = bucket.nodes[idx].est_rank;
                        if best_choice.is_none_or(|(_, _, br)| r > br) {
                            best_choice = Some((nk, idx, r));
                        }
                    }
                }
            }
            if let Some((nk, idx, _)) = best_choice {
                let node = &mut self.niches.get_mut(&nk).unwrap().nodes[idx];
                node.expanded = true;
                return Some((node.board.clone(), node.prefix.clone(), node.est_rank));
            }
            return None;
        }
        for step in 0..n {
            let pos = (self.rr_cursor + step) % n;
            let nk = self.niche_order[pos];
            if let Some(bucket) = self.niches.get_mut(&nk) {
                if let Some(idx) = bucket.next_unexpanded() {
                    self.rr_cursor = (pos + 1) % n;
                    let node = &mut bucket.nodes[idx];
                    node.expanded = true;
                    return Some((node.board.clone(), node.prefix.clone(), node.est_rank));
                }
            }
        }
        None
    }
}

/// Step one command with `LIVE_SELECT` driven by `policy`, returning `(next_board, recorded_selects)`.
fn step_with_live_policy(
    parent: &LiveSim,
    action: i32,
    policy: &PortfolioFastPolicy,
    rng: &mut u32,
) -> Option<(LiveSim, Vec<Vec<usize>>)> {
    let mut b = parent.clone();
    b.selector = live_selector(true);
    let init_seed = sample_u32(rng);
    LIVE_SELECT.with(|slot| {
        *slot.borrow_mut() = Some(LiveSelectCtx::new_fast(policy, init_seed, None));
    });
    let _guard = LiveSelectGuard;
    if b.step(action).is_err() || b.unmodeled_len() != parent.unmodeled_len() {
        return None;
    }
    let selects = recorded_selects(&mut b);
    b.selector.active = false;
    Some((b, selects))
}

/// Complete the remainder of the current turn `turn` using `policy`, collecting the exact
/// intra-turn command suffix and the resulting Turn `t+1` (or terminal) board.
fn finish_turn_with_policy(
    start: &LiveSim,
    turn: i32,
    policy: &PortfolioFastPolicy,
    rng: &mut u32,
    drink_hold_bias: f32,
    out_cmds: &mut Vec<RecordedCommand>,
) -> Option<LiveSim> {
    let mut b = start.clone();
    b.selector = live_selector(true);
    let init_seed = sample_u32(rng);
    LIVE_SELECT.with(|slot| {
        *slot.borrow_mut() = Some(LiveSelectCtx::new_fast(policy, init_seed, None));
    });
    let _guard = LiveSelectGuard;
    let mut actions = Vec::with_capacity(12);
    let mut steps = 0usize;
    while !b.is_finished() && b.turn() == turn && steps < 20 {
        let has_card = action_menu(&mut b, &mut actions, None);
        let act = match actions.as_slice() {
            [] => return None,
            [only] => *only,
            _ => {
                let mctx = move_context_mode::<1>(&b);
                let rem = b.limit_turn() - b.turn();
                let d_bias = if drink_hold_bias != 0.0 {
                    if rem > 4 { drink_hold_bias } else if rem <= 2 { 0.8 } else { 0.0 }
                } else { 0.0 };
                let mut weights = [0.0f32; 32];
                let n = actions.len().min(32);
                let mut max_w = f32::NEG_INFINITY;
                for i in 0..n {
                    let a = actions[i];
                    let code = move_key_sim(&b, a, mctx);
                    let mut w = policy.get(code)
                        + move_bias_sim(&b, a, has_card) * 0.25;
                    if a < -1 { w += d_bias; }
                    if w > max_w { max_w = w; }
                    weights[i] = w;
                }
                actions[sample_logits(&mut weights[..n], max_w, rng)]
            }
        };
        if b.step(act).is_err() || b.unmodeled_len() != start.unmodeled_len() {
            return None;
        }
        let selects = recorded_selects(&mut b);
        out_cmds.push(RecordedCommand { action: act, selects });
        steps += 1;
    }
    b.selector.active = false;
    (b.is_finished() || b.turn() != turn).then_some(b)
}

#[allow(clippy::too_many_arguments)]
fn expand_one_turn(
    board: &LiveSim,
    root_filter: Option<&[i32]>,
    policy: &PortfolioFastPolicy,
    rng: &mut u32,
    drink_hold_bias: f32,
    max_children: usize,
    deadline: Instant,
) -> Vec<(Vec<RecordedCommand>, LiveSim)> {
    let turn = board.turn();
    let mut first_actions = Vec::with_capacity(12);
    legal_menu_sim(&mut board.clone(), &mut first_actions);
    if let Some(mask) = root_filter {
        first_actions.retain(|a| mask.contains(a));
    }
    endgame::dedup_equivalent_actions_sim(board, &mut first_actions);
    if first_actions.is_empty() {
        return Vec::new();
    }

    let mut children: Vec<(Vec<RecordedCommand>, LiveSim)> = Vec::with_capacity(max_children);
    let mut intra_seen: DagMap = DagMap::default();
    let per_first_cap = (max_children / first_actions.len().max(1)).clamp(2, 6);

    for i in (1..first_actions.len()).rev() {
        first_actions.swap(i, index(rng, i + 1));
    }

    for &a0 in &first_actions {
        if Instant::now() >= deadline || children.len() >= max_children {
            break;
        }
        let Some((b1, sel0)) = step_with_live_policy(board, a0, policy, rng) else { continue; };
        let cmd0 = RecordedCommand { action: a0, selects: sel0 };
        if b1.is_finished() || b1.turn() != turn {
            let k = macro_dag_key(&b1);
            let sc = b1.score_of();
            if intra_seen.get(&k).is_none_or(|&prev| sc > prev) {
                intra_seen.insert(k, sc);
                children.push((vec![cmd0], b1));
            }
            continue;
        }

        let mut emitted_for_a0 = 0usize;
        let mut sub_actions = Vec::with_capacity(12);
        legal_menu_sim(&mut b1.clone(), &mut sub_actions);
        endgame::dedup_equivalent_actions_sim(&b1, &mut sub_actions);
        for i in (1..sub_actions.len()).rev() {
            sub_actions.swap(i, index(rng, i + 1));
        }

        {
            let mut cmds = Vec::with_capacity(8);
            cmds.push(cmd0.clone());
            if let Some(end_b) = finish_turn_with_policy(&b1, turn, policy, rng, drink_hold_bias, &mut cmds) {
                let k = macro_dag_key(&end_b);
                let sc = end_b.score_of();
                if intra_seen.get(&k).is_none_or(|&prev| sc > prev) {
                    intra_seen.insert(k, sc);
                    children.push((cmds, end_b));
                    emitted_for_a0 += 1;
                }
            }
        }

        for &a1 in &sub_actions {
            if emitted_for_a0 >= per_first_cap || children.len() >= max_children || Instant::now() >= deadline {
                break;
            }
            let Some((b2, sel1)) = step_with_live_policy(&b1, a1, policy, rng) else { continue; };
            let mut cmds = Vec::with_capacity(8);
            cmds.push(cmd0.clone());
            cmds.push(RecordedCommand { action: a1, selects: sel1 });
            let end_b = if b2.is_finished() || b2.turn() != turn {
                Some(b2)
            } else {
                finish_turn_with_policy(&b2, turn, policy, rng, drink_hold_bias, &mut cmds)
            };
            if let Some(end_b) = end_b {
                let k = macro_dag_key(&end_b);
                let sc = end_b.score_of();
                if intra_seen.get(&k).is_none_or(|&prev| sc > prev) {
                    intra_seen.insert(k, sc);
                    children.push((cmds, end_b));
                    emitted_for_a0 += 1;
                }
            }
        }
    }
    children
}

#[allow(clippy::too_many_arguments)]
fn price_node(
    board: &LiveSim,
    prefix_len: usize,
    policy: &mut PortfolioFastPolicy,
    scratch: &mut FastPlayoutScratch,
    best_buf: &mut BestLine,
    rng: &mut u32,
    drink_hold_bias: f32,
    n_eval: usize,
    deadline: Instant,
    local_best: &mut LineRank,
    stats: &mut SearchStats,
) -> (LineRank, Option<Vec<RecordedCommand>>, bool) {
    if board.is_finished() {
        return (LineRank::of_sim(board), Some(Vec::new()), true);
    }
    if Instant::now() >= deadline {
        return (LineRank::MIN, None, false);
    }
    let rem = board.limit_turn() - board.turn();
    if rem <= 1 {
        let dfs_end = deadline.min(Instant::now() + Duration::from_millis(6));
        let (tail, steps, proven) = endgame::fixed_before_sim(board, 10_000, dfs_end, None);
        stats.steps += steps;
        if tail.rank != LineRank::MIN && prefix_len + tail.commands.len() <= 120 {
            if tail.rank > *local_best {
                *local_best = tail.rank;
            }
            if proven {
                return (tail.rank, Some(tail.commands), true);
            }
            let mut best_rank = tail.rank;
            let mut best_cmds = Some(tail.commands);
            if Instant::now() < deadline {
                if let Some((rank, _)) = playout_portfolio_fast::<1>(
                    board, policy, rng, None, 0.0, 0.0, stats, scratch,
                ) {
                    if rank > best_rank && prefix_len + scratch.commands.len() <= 120 {
                        best_rank = rank;
                        if !scratch.seq.is_empty() && rank > *local_best {
                            *local_best = rank;
                            adapt_fast(policy, &scratch.seq, 0.85);
                        }
                        best_cmds = Some(scratch.commands.clone());
                    }
                }
            }
            return (best_rank, best_cmds, false);
        }
    }

    best_buf.rank = LineRank::MIN;
    best_buf.commands.clear();
    best_buf.seq.options.clear();
    best_buf.seq.ends.clear();

    for i in 0..n_eval {
        if i > 0 && Instant::now() >= deadline {
            break;
        }
        let (bias_scale, dh) = match i {
            0 => (0.0f32, drink_hold_bias),
            1 => (0.35f32, 0.0f32),
            _ => (0.15f32, drink_hold_bias * 0.5),
        };
        if let Some((rank, first_act)) = playout_portfolio_fast::<1>(
            board, policy, rng, None, bias_scale, dh, stats, scratch,
        ) {
            if rank > best_buf.rank && prefix_len + scratch.commands.len() <= 120 {
                best_buf.copy_from_scratch(rank, first_act, scratch);
            }
        }
    }

    let best_rank = best_buf.rank;
    if best_rank != LineRank::MIN && !best_buf.seq.is_empty() {
        if best_rank > *local_best {
            *local_best = best_rank;
            adapt_fast(policy, &best_buf.seq, 0.90);
        } else if best_rank.score > 0
            && local_best.score > 0
            && best_rank.score >= local_best.score - local_best.score / 10
            && policy.len() < 1200
        {
            // Gentle reinforcement from strong alternative niches keeps continuation pricing sharp.
            adapt_fast(policy, &best_buf.seq, 0.20);
        }
    }
    let best_cmds = (best_rank != LineRank::MIN).then(|| best_buf.commands.clone());
    (best_rank, best_cmds, false)
}

/// Seed `policy` (`ctx_mode == 1`) from an existing verified `Guide` so Chokudai immediately starts
/// with warm late-game combo knowledge instead of cold random rollouts.
fn seed_policy_from_guide(policy: &mut PortfolioFastPolicy, g: &Guide, weight: f32) {
    for (b, c) in g.before.iter().zip(&g.commands) {
        let code = move_key_sim(b, c.action, move_context_mode::<1>(b));
        policy.set_max(code, weight);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn search(
    root: &LiveSim,
    legal: &[i32],
    elite: &std::sync::Mutex<Option<Arc<Guide>>>,
    best_score_ref: &std::sync::atomic::AtomicI32,
    island0_first_action: Option<&std::sync::atomic::AtomicI32>,
    rng: &mut u32,
    deadline: Instant,
    drink_hold_bias: f32,
    variant: u8,
) -> u64 {
    let start_turn = root.turn();
    let limit_turn = root.limit_turn();
    if root.is_finished() || start_turn > limit_turn || legal.is_empty() {
        return 0;
    }
    let span = (limit_turn - start_turn + 1) as usize;
    let mut layers: Vec<TurnLayer> = (0..=span).map(|_| TurnLayer::default()).collect();
    let mut policy = PortfolioFastPolicy::new_boxed();
    let mut scratch = FastPlayoutScratch::new(root);
    let mut best_buf = BestLine::empty(-1);
    let mut ridge = OnlineRidgeValue::new();
    let mut stats = SearchStats { rollouts: 0, steps: 0 };
    let mut local_best = LineRank::MIN;
    let mut seen_elite_score = i32::MIN;

    let coarse = variant == 1;
    let max_children = match variant {
        0 => 18usize,
        1 => 16usize,
        _ => 24usize,
    };
    let n_eval = if variant >= 2 { 3usize } else { 2usize };

    // Sync initial policy from island incumbent if already available.
    let init_guide = elite.lock().unwrap().clone();
    if let Some(g) = init_guide {
        seen_elite_score = g.rank.score;
        local_best = g.rank;
        seed_policy_from_guide(&mut policy, &g, 1.4);
    } else {
        // Quick 8-playout warm-up so Layer 0 -> Layer 1 pricing immediately has a non-random continuation policy!
        let mut warm_best = BestLine::empty(-1);
        for _ in 0..8 {
            if Instant::now() >= deadline { break; }
            if let Some((rank, first_act)) = playout_portfolio_fast::<1>(
                root, &policy, rng, Some(legal), 0.25, drink_hold_bias, &mut stats, &mut scratch,
            ) {
                if rank > warm_best.rank {
                    warm_best.copy_from_scratch(rank, first_act, &scratch);
                }
            }
            if !warm_best.seq.is_empty() {
                adapt_fast(&mut policy, &warm_best.seq, 0.85);
            }
        }
        if warm_best.rank != LineRank::MIN && Instant::now() < deadline {
            local_best = warm_best.rank;
            if let Some(g) = Guide::replay(root, legal, warm_best.commands)
                .filter(|g| g.rank == warm_best.rank)
                .map(Arc::new)
            {
                if install(elite, g.rank, "chokudai-warm", || Arc::clone(&g)) {
                    best_score_ref.fetch_max(g.rank.score, std::sync::atomic::Ordering::Relaxed);
                    if let Some(f0) = island0_first_action {
                        if let Some(first) = g.commands.first() {
                            f0.store(first.action, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    seen_elite_score = g.rank.score;
                }
            }
        }
    }

    // Seed Layer 0 with the root board.
    layers[0].admit_and_insert(
        macro_dag_key(root),
        niche_key(root, coarse),
        TurnNode {
            board: root.clone(),
            prefix: Vec::new(),
            est_rank: local_best,
            expanded: false,
        },
    );

    let mut pass = 0u32;
    while Instant::now() < deadline {
        // Periodically absorb discoveries from sibling lanes (L3/L4, Drink-Calendar, LNS)
        // into our continuation pricing policy AND inject their turn prefixes into our layers!
        let global_sc = best_score_ref.load(std::sync::atomic::Ordering::Relaxed);
        if global_sc > seen_elite_score {
            let shared_guide = elite.lock().unwrap().clone();
            if let Some(g) = shared_guide {
                seen_elite_score = g.rank.score;
                if g.rank > local_best {
                    local_best = g.rank;
                }
                seed_policy_from_guide(&mut policy, &g, 1.35);
                // Inject verified turn-boundary checkpoints from the new global champion into Chokudai layers
                // so Chokudai can branch off any intermediate turn of the best known route!
                for (i, b) in g.before.iter().enumerate() {
                    if i > 0 && b.turn() > start_turn && b.turn() <= limit_turn && b.play_count() == 0 {
                        ridge.observe(b, g.rank.score, 2.0);
                        let li = (b.turn() - start_turn) as usize;
                        if li < span {
                            layers[li].admit_and_insert(
                                macro_dag_key(b),
                                niche_key(b, coarse),
                                TurnNode {
                                    board: b.clone(),
                                    prefix: g.commands[..i].to_vec(),
                                    est_rank: g.rank,
                                    expanded: false,
                                },
                            );
                        }
                    }
                }
            }
        }

        let mut expanded_any = false;
        // Chokudai sweep: traverse Turn `start_turn .. limit_turn` each pass, expanding diverse
        // MAP-Elites niches and streaming discoveries straight down to `limit_turn`.
        for li in 0..span {
            if Instant::now() >= deadline {
                break;
            }
            // Alternate between best-first niche selection and round-robin diversity across passes.
            let prefer_best = pass % 3 == 0;
            let pops = if li == 0 { 1 } else if pass == 0 { 2 } else { 1 };
            for _ in 0..pops {
                if Instant::now() >= deadline {
                    break;
                }
                let Some((p_board, p_prefix, _)) = layers[li].pop_next(prefer_best) else {
                    break;
                };
                expanded_any = true;
                let root_mask = (li == 0 && p_prefix.is_empty()).then_some(legal);
                let base_cap = if li == 0 { (max_children * 3 / 2).min(48) } else { max_children };
                let gen_cap = if ridge.ready { (base_cap + 10).min(48) } else { base_cap };
                let mut children = expand_one_turn(
                    &p_board,
                    root_mask,
                    &policy,
                    rng,
                    drink_hold_bias,
                    gen_cap,
                    deadline,
                );
                if ridge.ready && children.len() > base_cap {
                    // Online Ridge pre-screen: keep top (base_cap - 4) highest-predicted children
                    // PLUS 4 diverse children (favoring unseen MAP-Elites niches) so Chokudai screens
                    // +55% more turn-boundary states at identical rollout cost per pass!
                    let mut scored: Vec<(usize, f64, bool)> = children
                        .iter()
                        .enumerate()
                        .map(|(idx, (_, nb))| {
                            let unseen = if !nb.is_finished() && nb.turn() <= limit_turn {
                                let nli = (nb.turn() - start_turn) as usize;
                                nli > li && nli < span && !layers[nli].niches.contains_key(&niche_key(nb, coarse))
                            } else {
                                true
                            };
                            (idx, ridge.predict(nb), unseen)
                        })
                        .collect();
                    scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    let mut keep = vec![false; children.len()];
                    let top_k = base_cap.saturating_sub(4);
                    for &(idx, _, _) in scored.iter().take(top_k) {
                        keep[idx] = true;
                    }
                    let mut extra = 0usize;
                    for &(idx, _, unseen) in scored.iter().skip(top_k) {
                        if extra >= 4 { break; }
                        if unseen {
                            keep[idx] = true;
                            extra += 1;
                        }
                    }
                    for &(idx, _, _) in scored.iter().skip(top_k) {
                        if extra >= 4 { break; }
                        if !keep[idx] {
                            keep[idx] = true;
                            extra += 1;
                        }
                    }
                    let mut keep_it = keep.into_iter();
                    children.retain(|_| keep_it.next().unwrap_or(false));
                }
                for (turn_cmds, next_board) in children {
                    if Instant::now() >= deadline {
                        break;
                    }
                    let next_prefix_len = p_prefix.len() + turn_cmds.len();
                    if next_prefix_len > 120 {
                        continue;
                    }
                    // Pre-pricing DAG domination check: avoid spending rollouts pricing a
                    // Turn `t+1` board that is already dominated in the target layer!
                    let next_dag_key = if !next_board.is_finished() && next_board.turn() <= limit_turn {
                        let next_li = (next_board.turn() - start_turn) as usize;
                        if next_li > li && next_li < span {
                            let k = macro_dag_key(&next_board);
                            if layers[next_li].is_dominated(&k, next_board.score_of()) {
                                continue;
                            }
                            Some((next_li, k))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let (est_rank, tail_cmds, proven_done) = price_node(
                        &next_board,
                        next_prefix_len,
                        &mut policy,
                        &mut scratch,
                        &mut best_buf,
                        rng,
                        drink_hold_bias,
                        n_eval,
                        deadline,
                        &mut local_best,
                        &mut stats,
                    );
                    if est_rank == LineRank::MIN {
                        continue;
                    }
                    if !next_board.is_finished() {
                        ridge.observe(&next_board, est_rank.score, 1.0);
                    }
                    // Publish any strict improvement to the shared island elite immediately!
                    if est_rank.score > best_score_ref.load(std::sync::atomic::Ordering::Relaxed)
                        || (est_rank.score == best_score_ref.load(std::sync::atomic::Ordering::Relaxed) && est_rank > local_best)
                    {
                        if let Some(tail) = tail_cmds {
                            let mut full = Vec::with_capacity(next_prefix_len + tail.len());
                            full.extend_from_slice(&p_prefix);
                            full.extend_from_slice(&turn_cmds);
                            full.extend(tail);
                            if let Some(g) = Guide::replay(root, legal, full)
                                .filter(|g| g.rank == est_rank)
                                .map(Arc::new)
                            {
                                if install(elite, g.rank, "chokudai", || Arc::clone(&g)) {
                                    best_score_ref.fetch_max(g.rank.score, std::sync::atomic::Ordering::Relaxed);
                                    if let Some(f0) = island0_first_action {
                                        if let Some(first) = g.commands.first() {
                                            f0.store(first.action, std::sync::atomic::Ordering::Relaxed);
                                        }
                                    }
                                    seen_elite_score = g.rank.score;
                                    local_best = g.rank;
                                }
                            }
                        }
                    }

                    if !proven_done {
                        if let Some((next_li, dag_k)) = next_dag_key {
                            let mut next_prefix = Vec::with_capacity(next_prefix_len);
                            next_prefix.extend_from_slice(&p_prefix);
                            next_prefix.extend(turn_cmds);
                            layers[next_li].admit_and_insert(
                                dag_k,
                                niche_key(&next_board, coarse),
                                TurnNode {
                                    board: next_board,
                                    prefix: next_prefix,
                                    est_rank,
                                    expanded: false,
                                },
                            );
                        }
                    }
                }
            }
        }
        pass += 1;
        // If the entire state graph within current caps is exhausted before deadline, restart with
        // a fresh exploratory policy perturbation so the worker never idles.
        if !expanded_any {
            for layer in &mut layers {
                layer.niches.clear();
                layer.niche_order.clear();
                layer.dag_best.clear();
                layer.rr_cursor = 0;
                layer.total_nodes = 0;
            }
            policy.clear();
            let shared_guide = elite.lock().unwrap().clone();
            if let Some(g) = shared_guide {
                seed_policy_from_guide(&mut policy, &g, 0.7);
            }
            layers[0].admit_and_insert(
                macro_dag_key(root),
                niche_key(root, coarse),
                TurnNode {
                    board: root.clone(),
                    prefix: Vec::new(),
                    est_rank: local_best,
                    expanded: false,
                },
            );
        }
    }
    stats.rollouts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::route::tests::juice_root;

    #[test]
    fn chokudai_discovers_deferred_burst_combo_without_nn() {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        tables["ProduceDrink"] = data!([
            {"id":"mult","produceDrinkEffectIds":["m1"]}
        ]);
        tables["ProduceExamEffect"] = data!([
            {"id":"m1","effectType":"ExamLessonValueMultiple","effectValue1":2000,"effectTurn":1,"effectCount":1},
            {"id":"buff","effectType":"ExamLessonBuff","effectValue1":20,"effectCount":1},
            {"id":"hit","effectType":"ExamLesson","effectValue1":30,"effectCount":1}
        ]);
        tables["ProduceCard"] = data!([
            {"id":"c_buff","playEffects":[{"produceExamEffectId":"buff"}]},
            {"id":"c_hit","playEffects":[{"produceExamEffectId":"hit"}]}
        ]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{"turnStartDistribute":1,"handLimit":5,"fullPowerAutoEntry":10},"tables":tables})).unwrap());
        let mut root = Engine::empty(master, &mut data!({"turnPermils":[1000, 1000, 1000]}));
        root.turn = 1;
        root.limit_turn = 3;
        root.play_per_turn = 1;
        root.draw_per_turn = 1;
        root.max_stamina = 20;
        root.stamina = 20;
        root.drinks.push(Drink::new(data!("mult")).unwrap());
        // Turn 1 hand: c_buff; Turn 2 draw: c_buff; Turn 3 draw: c_hit.
        // Optimal line: save `mult` drink until Turn 3 so it doubles (30 + 40) instead of Turn 1!
        let c1 = root.add_card(data!({"id":"c_buff"}));
        let c2 = root.add_card(data!({"id":"c_buff"}));
        let c3 = root.add_card(data!({"id":"c_hit"}));
        root.pools.hand.push(c1);
        root.pools.deck.push(c2);
        root.pools.deck.push(c3);

        let legal = vec![0, -2, -1];
        let elite = std::sync::Mutex::new(None);
        let best_sc = std::sync::atomic::AtomicI32::new(i32::MIN);
        let mut rng = 42;
        let deadline = Instant::now() + Duration::from_millis(250);
        let root_sim = to_live_sim(&root).unwrap();
        let _ = search(&root_sim, &legal, &elite, &best_sc, None, &mut rng, deadline, 0.0, 0);
        let g = elite.into_inner().unwrap().expect("chokudai should publish a verified guide");
        assert_eq!(Guide::follow(&root_sim, &g.commands, |_| ()), Some(g.rank));
        // Saving mult for Turn 3 gives 3.0 * (30 + 20 + 20) = 210 (strictly > 70 without doubling).
        assert!(g.rank.score >= 210, "expected deferred-drink optimum >= 210, got {}", g.rank.score);
        // Must NOT burn drink on Turn 1!
        assert_eq!(g.commands[0].action, 0);
    }

    #[test]
    fn chokudai_handles_single_turn_juice_root() {
        let root = juice_root();
        let root_sim = to_live_sim(&root).unwrap();
        let legal = vec![-2, -1];
        let elite = std::sync::Mutex::new(None);
        let best_sc = std::sync::atomic::AtomicI32::new(i32::MIN);
        let mut rng = 7;
        let _ = search(&root_sim, &legal, &elite, &best_sc, None, &mut rng, Instant::now() + Duration::from_millis(100), 0.0, 0);
        let g = elite.into_inner().unwrap().unwrap();
        assert_eq!(g.rank.score, 75);
        assert_eq!(g.commands.iter().map(|c| c.action).collect::<Vec<_>>(), [-2, -1]);
    }

    #[test]
    fn online_ridge_cholesky_recovers_linear_value_function() {
        let mut ridge = OnlineRidgeValue::new();
        let mut rng = 0x1234_5678u32;
        for _ in 0..96 {
            let mut phi = [0.0f64; RIDGE_DIM];
            phi[0] = 1.0;
            for v in phi.iter_mut().skip(1) {
                *v = f64::from(sample_u32(&mut rng) & 1023) / 1024.0;
            }
            let target = 8.5 + 2.0 * phi[3] + 1.5 * phi[6] - 0.8 * phi[1];
            ridge.observe_vec(&phi, target, 1.0);
        }
        assert!(ridge.ready);
        let mut test_phi = [0.0f64; RIDGE_DIM];
        test_phi[0] = 1.0;
        test_phi[1] = 0.5;
        test_phi[3] = 0.7;
        test_phi[6] = 0.8;
        let pred: f64 = test_phi.iter().zip(ridge.w.iter()).map(|(a, b)| a * b).sum();
        let expected = 8.5 + 2.0 * 0.7 + 1.5 * 0.8 - 0.8 * 0.5;
        assert!((pred - expected).abs() < 0.25, "pred={pred}, expected={expected}");
    }
}
