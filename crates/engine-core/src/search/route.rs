//! Receding-horizon search on a deterministic board. An incumbent is a sequence of executable
//! commands, not an estimate of future value. Checkpoints are private to one search/root.
use super::*;

mod chokudai;
mod waypoints;

pub struct RouteResult {
    pub commands: Vec<RecordedCommand>,
    pub score: i32,
    pub rollouts: u64,
    pub exhaustive: bool,
}

// Live Selects must be recorded even if a mutation creates a different number of prompts.
// Reuse an old pick only if legal in this invocation; otherwise sample without replacement.
#[derive(Default)]
struct Picks {
    rng: u32,
    hint: Vec<Vec<usize>>,
    actual: Vec<Vec<usize>>,
}

thread_local! {
    static PICKS: RefCell<Picks> = RefCell::new(Picks::default());
}

pub(super) fn record_fixed_select(picked: &[usize]) {
    PICKS.with_borrow_mut(|p| p.actual.push(picked.to_vec()));
}

pub(super) fn select(n: usize, lo: usize, hi: usize) -> Vec<usize> {
    PICKS.with_borrow_mut(|p| {
        let hint = p.hint.get(p.actual.len()).filter(|h| {
            (lo..=hi).contains(&h.len()) && h.iter().enumerate().all(|(i, &x)| x < n && !h[..i].contains(&x))
        });
        let picked = if let Some(h) = hint {
            h.clone()
        } else if lo == n {
            (0..n).collect()
        } else {
            let k = lo + index(&mut p.rng, hi - lo + 1);
            // Floyd's subset sampler: exactly k draws even when k is near n.
            let mut v = Vec::with_capacity(k);
            for j in n - k..n {
                let x = index(&mut p.rng, j + 1);
                v.push(if v.contains(&x) { j } else { x });
            }
            v.sort_unstable();
            v
        };
        p.actual.push(picked.clone());
        picked
    })
}

#[inline]
fn index(rng: &mut u32, n: usize) -> usize {
    bucket(sample_u32(rng), n)
}

#[inline]
fn bucket(draw: u32, n: usize) -> usize {
    ((u64::from(draw) * n as u64) >> 32) as usize
}

const GUIDE_PICK_BIAS: f32 = 2.8;

struct Guide {
    // before[i] and commands[i] refer to the same decision, including repeated plays in a turn.
    before: Vec<LiveSim>,
    commands: Vec<RecordedCommand>,
    rank: LineRank,
}

#[inline]
fn playable(b: &mut LiveSim, a: i32) -> bool {
    b.can_play_action(a)
}

// Both recorded routes and price-free wire prefixes borrow their ordered
// answers here. Only the engine's strict Select queue needs an owned copy.
fn follow_commands<'a>(
    b: &mut StrictSim,
    commands: impl IntoIterator<Item = (i32, &'a Vec<Vec<usize>>)>,
    mut admit: impl FnMut(&StrictSim) -> bool,
) -> Option<()> {
    let hosted_len = AUTO_DECK_HOLD_INIT_LEN.with(std::cell::Cell::get);
    for (action, selects) in commands {
        if b.is_finished() || !b.can_play_action(action) || !admit(b) {
            return None;
        }
        let verify_hosted = hosted_len.is_some() && !selects.is_empty();
        b.selector.verify_hosted_hold = verify_hosted;
        b.selector.auto_deck_hold_init_len = if verify_hosted { hosted_len } else { None };
        b.step_with_selects(action, selects.clone()).ok()?;
    }
    Some(())
}

impl Guide {
    fn follow(root: &LiveSim, commands: &[RecordedCommand], mut checkpoint: impl FnMut(&StrictSim)) -> Option<LineRank> {
        Self::follow_while(root, commands, |b| { checkpoint(b); true })
    }

    fn follow_while<'a>(root: &LiveSim, commands: impl IntoIterator<Item = &'a RecordedCommand>, admit: impl FnMut(&StrictSim) -> bool) -> Option<LineRank> {
        let mut b = to_strict_sim(root, false);
        follow_commands(&mut b, commands.into_iter().map(|c| (c.action, &c.selects)), admit)?;
        (b.is_finished() && b.unmodeled_len() == root.unmodeled_len()).then(|| LineRank::of_sim(&b))
    }

    fn replay(root: &LiveSim, legal: &[i32], commands: Vec<RecordedCommand>) -> Option<Self> {
        if !legal.contains(&commands.first()?.action) { return None; }
        let mut before = Vec::with_capacity(commands.len());
        let rank = Self::follow(root, &commands, |b| before.push(b.clone_with_selector(live_selector(false))))?;
        Some(Self { before, commands, rank })
    }

    // The unchanged prefix and its checkpoint were already verified on this root.
    // Re-execute only the new suffix with strict Selects; reject a mismatched price.
    fn splice(&self, pivot: usize, legal: &[i32], suffix: &mut Vec<RecordedCommand>, rank: LineRank) -> Option<Self> {
        self.splice_while(pivot, legal, suffix, rank, || true)
    }

    fn splice_while(&self, pivot: usize, legal: &[i32], suffix: &mut Vec<RecordedCommand>, rank: LineRank,
                    mut admit: impl FnMut() -> bool) -> Option<Self> {
        if pivot == 0 && !legal.contains(&suffix.first()?.action) { return None; }
        let n = pivot + suffix.len();
        let mut before = Vec::with_capacity(n);
        before.extend_from_slice(&self.before[..pivot]);
        if Self::follow_while(&self.before[pivot], suffix.iter(), |b| {
            if !admit() { return false; }
            before.push(b.clone_with_selector(live_selector(false)));
            true
        })? != rank { return None; }
        let mut commands = Vec::with_capacity(n);
        commands.extend_from_slice(&self.commands[..pivot]);
        commands.append(suffix);
        Some(Self { before, commands, rank })
    }

    /// A bias, not a forced sequence. Codes include turn, stance and play ordinal, so
    /// warm GNRPA can deviate yet still rediscover reachable parts of a long combo.
    fn prior(&self) -> PolicyMap {
        self.before.iter().zip(&self.commands)
            .map(|(b, c)| (move_code_sim(b, c.action), GUIDE_PICK_BIAS)).collect()
    }

    // The old slot is meaningless after a deviation. Try the same physical card first, then
    // a matching skill (possibly another copy). Newly generated handles may denote other cards.
    fn rebind(&self, i: usize, b: &mut LiveSim) -> Option<i32> {
        self.rebind_with(i, b, playable)
    }

    fn rebind_with(&self, i: usize, b: &mut LiveSim, admit: impl Fn(&mut LiveSim, i32) -> bool) -> Option<i32> {
        let a = self.commands[i].action;
        if a < 0 { return admit(b, a).then_some(a); }
        let old = &self.before[i];
        let (cid, wanted_hash, wanted_up, _, _) = old.hand_card_info(a as usize)?;
        let hn = b.hand_len();
        for slot in 0..hn {
            if let Some((c, id_hash, _, _, _)) = b.hand_card_info(slot) {
                if c == cid && id_hash == wanted_hash && admit(b, slot as i32) {
                    return Some(slot as i32);
                }
            }
        }
        for slot in 0..hn {
            if let Some((_, id_hash, up, _, _)) = b.hand_card_info(slot) {
                if id_hash == wanted_hash && up == wanted_up && admit(b, slot as i32) {
                    return Some(slot as i32);
                }
            }
        }
        None
    }
}

// Construct/clone the Arc only after the final rank comparison under the slot lock.
#[inline]
fn install(elite: &std::sync::Mutex<Option<Arc<Guide>>>, rank: LineRank, _source: &'static str,
           next: impl FnOnce() -> Arc<Guide>) -> bool {
    let mut slot = elite.lock().unwrap();
    if slot.as_ref().is_none_or(|old| rank > old.rank) {
        let g = next();
        *slot = Some(g);
        return true;
    }
    false
}

fn offer(root: &LiveSim, legal: &[i32], prefix: &[RecordedCommand], tail: &[RecordedCommand], rank: LineRank,
         elite: &std::sync::Mutex<Option<Arc<Guide>>>, deadline: Instant) {
    if prefix.len() + tail.len() > 120 || Instant::now() >= deadline ||
        elite.lock().unwrap().as_ref().is_some_and(|g| rank <= g.rank) { return; }
    let mut commands = Vec::with_capacity(prefix.len() + tail.len());
    commands.extend_from_slice(prefix);
    commands.extend_from_slice(tail);
    if let Some(g) = Guide::replay(root, legal, commands).filter(|g| g.rank == rank) {
        install(elite, g.rank, "offer", || Arc::new(g));
    }
}

// Used when the guide cannot be followed or inside the mutation window. Only integer weights;
// no policy-map allocations and no softmax for the thousands of unchanged suffix decisions.
fn explore(b: &LiveSim, actions: &[i32], rng: &mut u32) -> i32 {
    let has_card = actions.iter().any(|&a| a >= 0);
    let weight = |a| {
        let bias = move_bias_sim(b, a, has_card);
        if bias < -2.0 { 1 } else if bias < -1.0 { 2 } else if bias < 0.0 { 5 }
        else if bias > 0.0 { 11 } else { 8 }
    };
    // Weighted reservoir sampling, one pass and no temporary weights array.
    let mut total = 0;
    let mut chosen = actions[0];
    for &a in actions {
        let w = weight(a);
        total += w;
        if index(rng, total) < w { chosen = a; }
    }
    chosen
}

// Repair a trajectory from a checkpoint. A forced first action has already been intersected
// with the checkpoint's legal menu; all other exploration, including at the root, is masked here.
#[allow(clippy::too_many_arguments)]
fn repair(g: &Guide, pivot: usize, window: usize, first: Option<i32>, root_legal: &[i32], rng: &mut u32,
          actions: &mut Vec<i32>, suffix: &mut Vec<RecordedCommand>, deadline: Instant) -> Option<LineRank> {
    repair_bounded(g, pivot, window, first, root_legal, rng, actions, suffix, deadline, &mut SearchStats { steps: 0, rollouts: 0 })
}

#[allow(clippy::too_many_arguments)]
fn repair_bounded(g: &Guide, pivot: usize, window: usize, first: Option<i32>, root_legal: &[i32], rng: &mut u32,
                  actions: &mut Vec<i32>, suffix: &mut Vec<RecordedCommand>, bound: impl NrpaBound, stats: &mut SearchStats) -> Option<LineRank> {
    repair_window(g, pivot, window, first, root_legal, rng, actions, suffix, bound, stats, |_, _| None)
}

#[allow(clippy::too_many_arguments)]
fn repair_window(g: &Guide, pivot: usize, window: usize, first: Option<i32>, root_legal: &[i32], rng: &mut u32,
                 actions: &mut Vec<i32>, suffix: &mut Vec<RecordedCommand>, bound: impl NrpaBound, stats: &mut SearchStats,
                 propose: impl FnMut(&mut LiveSim, &[i32]) -> Option<i32>) -> Option<LineRank> {
    repair_window_rebound(g, pivot, window, first, root_legal, rng, actions, suffix, bound, stats, propose, |_, _, _| None)
}

#[allow(clippy::too_many_arguments)]
fn repair_window_rebound(g: &Guide, pivot: usize, window: usize, first: Option<i32>, root_legal: &[i32], rng: &mut u32,
                         actions: &mut Vec<i32>, suffix: &mut Vec<RecordedCommand>, bound: impl NrpaBound, stats: &mut SearchStats,
                         propose: impl FnMut(&mut LiveSim, &[i32]) -> Option<i32>,
                         replace: impl FnMut(&mut LiveSim, i32, &mut Vec<i32>) -> Option<i32>) -> Option<LineRank> {
    repair_with_stranding::<false>(g, pivot, window, first, root_legal, rng, actions, suffix, bound, stats,
        propose, replace, |_, _, drawn| drawn)
}

#[allow(clippy::too_many_arguments)]
fn repair_with_stranding<const PROBE: bool>(g: &Guide, pivot: usize, window: usize, first: Option<i32>, root_legal: &[i32], rng: &mut u32,
                         actions: &mut Vec<i32>, suffix: &mut Vec<RecordedCommand>, bound: impl NrpaBound, stats: &mut SearchStats,
                         mut propose: impl FnMut(&mut LiveSim, &[i32]) -> Option<i32>,
                         mut replace: impl FnMut(&mut LiveSim, i32, &mut Vec<i32>) -> Option<i32>,
                         mut stranded: impl FnMut(&LiveSim, &[i32], i32) -> i32) -> Option<LineRank> {
    let len = g.commands.len();
    let mut b = PlayoutBoard::acquire(&g.before[pivot]);
    let mut cursor = pivot;
    suffix.clear();
    while !b.is_finished() && pivot + suffix.len() < 120 {
        if (PROBE || bound.step_cap().is_some() || suffix.len() % 8 == 0) && bound.expired(stats) { return None; }
        let b_turn = b.turn();
        while cursor < len && g.before[cursor].turn() < b_turn { cursor += 1; }
        let turn = b_turn;
        let guided = if suffix.len() >= window {
            (cursor..len).take_while(|&i| g.before[i].turn() == turn)
                .find_map(|i| g.rebind(i, &mut b).map(|a| (i, a)))
        } else { None };
        let (a, hint) = if let Some((i, a)) = guided {
            cursor = i + 1;
            match replace(&mut b, a, actions) {
                Some(other) => (other, &[][..]),
                None => (a, g.commands[i].selects.as_slice()),
            }
        } else if let Some(a) = first.filter(|_| suffix.is_empty()) {
            if a == g.commands[pivot].action { cursor += 1; }
            (a, &[][..])
        } else {
            let (_, complete) = legal_menu_sim(&mut b, actions);
            if pivot == 0 && suffix.is_empty() { actions.retain(|a| root_legal.contains(a)); }
            if actions.is_empty() { return None; }
            if suffix.is_empty() && g.commands[pivot].selects.is_empty() {
                actions.retain(|&a| a != g.commands[pivot].action);
                if actions.is_empty() { return None; }
            }
            let suggested = if suffix.len() < window { propose(&mut b, actions) } else { None };
            let a = suggested.unwrap_or_else(|| explore(&b, actions, rng));
            let a = if PROBE && suffix.len() >= window && complete && actions.len() > 1 {
                stranded(&b, actions, a)
            } else { a };
            if cursor < len && g.before[cursor].turn() == b.turn() && g.rebind(cursor, &mut b) == Some(a) { cursor += 1; }
            (a, &[][..])
        };
        if !hint.is_empty() {
            PICKS.with_borrow_mut(|p| p.hint.extend_from_slice(hint));
        }
        if PROBE || bound.count_repair_steps() { stats.steps += 1; }
        let ok = b.step(a).is_ok();
        let selects = if b.selector.select_fired || !hint.is_empty() {
            b.selector.select_fired = false;
            PICKS.with_borrow_mut(|p| { p.hint.clear(); std::mem::take(&mut p.actual) })
        } else { Vec::new() };
        if !ok { return None; }
        if suffix.is_empty() && window == 1 && a == g.commands[pivot].action && selects == g.commands[pivot].selects {
            return None;
        }
        suffix.push(RecordedCommand { action: a, selects });
    }
    (b.is_finished() && b.unmodeled_len() == g.before[pivot].unmodeled_len()).then(|| LineRank::of_sim(&b))
}

// A discrepancy tournament: try each sibling at a checkpoint once, then spend a small
// policy-search batch on the best *alternative*, even when its first completion loses to
// the incumbent. Freezing its first command (including Selects) lets adaptation coordinate
// several later setup/burst decisions without immediately reverting to the parent.
#[derive(Default)]
struct Discrepancies {
    pivots: Vec<usize>,
    siblings: Vec<i32>,
    best: Vec<RecordedCommand>,
    policy: PolicyMap,
}

impl Discrepancies {
    #[allow(clippy::too_many_arguments)]
    fn search(&mut self, g: &Guide, legal: &[i32], rng: &mut u32, actions: &mut Vec<i32>,
              suffix: &mut Vec<RecordedCommand>, inner: usize, deadline: Instant,
              rollouts: &mut u64) -> Option<(usize, LineRank)> {
        // Draw without replacement; a newly adopted guide may have fewer checkpoints.
        let pivot = loop {
            if self.pivots.is_empty() {
                self.pivots.extend(0..g.commands.len());
                for i in (1..self.pivots.len()).rev() { self.pivots.swap(i, index(rng, i + 1)); }
            }
            let i = self.pivots.pop()?;
            if i < g.commands.len() { break i; }
        };
        let mut checkpoint = to_strict_sim(&g.before[pivot], false);
        legal_actions_into_sim(&mut checkpoint, &mut self.siblings);
        let old = &g.commands[pivot];
        self.siblings.retain(|a| (pivot != 0 || legal.contains(a)) && (*a != old.action || !old.selects.is_empty()));
        let mut best_rank = LineRank::MIN;
        for i in (0..self.siblings.len()).rev() {
            self.siblings.swap(i, index(rng, i + 1));
            if Instant::now() >= deadline { break; }
            if let Some(rank) = repair(g, pivot, 1, Some(self.siblings[i]), legal, rng, actions, suffix, deadline) {
                *rollouts += 1;
                if rank > best_rank {
                    best_rank = rank;
                    std::mem::swap(&mut self.best, suffix);
                }
            }
        }
        if best_rank == LineRank::MIN { return None; }
        if self.best.len() > 1 && Instant::now() < deadline {
            let first = &self.best[0];
            if checkpoint.step_with_selects(first.action, first.selects.clone()).is_ok() {
                let mut replay = checkpoint.clone();
                self.policy.clear();
                for c in &self.best[1..] {
                    self.policy.insert(move_code_sim(&replay, c.action), 2.8);
                    if replay.step_with_selects(c.action, c.selects.clone()).is_err() { break; }
                }
                if replay.is_finished() && Instant::now() < deadline {
                    let checkpoint_live = checkpoint.clone_with_selector(live_selector(false));
                    let mut stats = SearchStats { rollouts: 0, steps: 0 };
                    let mut learned = Default::default();
                    for i in 0..inner.clamp(6, 16) {
                        if Instant::now() >= deadline { break; }
                        let temp = [1.0, 0.65, 1.35][i % 3];
                        let alt = playout_with_temp::<false>(&checkpoint_live, &self.policy, rng, None, temp, &mut stats);
                        if alt.rank > best_rank && pivot + 1 + alt.commands.len() <= 120 {
                            self.best.truncate(1);
                            self.best.extend(alt.commands);
                            learned = alt.seq;
                            best_rank = alt.rank;
                        }
                        if !learned.is_empty() { adapt(&mut self.policy, &learned, 1.0); }
                    }
                    *rollouts += stats.rollouts;
                }
            }
        }
        std::mem::swap(&mut self.best, suffix);
        Some((pivot, best_rank))
    }

    // Change the whole continuation from a verified checkpoint. Scale each restart slice
    // proportionally to the overall budget: short slices (1-3.5s) run 48-115ms restarts
    // (15-25 restarts), while long First Locks (5-7s) run 80-220ms deep suffix L2/L3 restarts!
    fn restart(&mut self, g: &Guide, legal: &[i32], rng: &mut u32, suffix: &mut Vec<RecordedCommand>,
               deadline: Instant, budget_ms: u64, level: u8, drink_hold_bias: f32, rollouts: &mut u64) -> Option<(usize, LineRank)> {
        let len = g.commands.len();
        if len < 4 { return None; }
        let mut pivot = match index(rng, 4) {
            0 => index(rng, (len / 3).max(1)),
            1 => (len / 3) + index(rng, (len / 3).max(1)),
            2 => (len / 2) + index(rng, (len - len / 2).max(1)),
            _ => index(rng, len.saturating_sub(2).max(1)),
        }.min(len - 1);
        if index(rng, 3) != 0 {
            let turn = g.before[pivot].turn();
            while pivot > 0 && g.before[pivot - 1].turn() == turn { pivot -= 1; }
        }
        let root = &g.before[pivot];
        legal_actions_into_sim(&mut root.clone(), &mut self.siblings);
        if pivot == 0 { self.siblings.retain(|a| legal.contains(a)); }
        if self.siblings.len() < 2 { return None; }
        let mode = index(rng, 3); // 0: warm exact-turn, 1: cold exact-turn, 2: warm phase-GNRPA
        self.policy.clear();
        if mode == 0 {
            for (b, c) in g.before[pivot..].iter().zip(&g.commands[pivot..]) {
                self.policy.insert(move_key_sim(b, c.action, move_context_mode::<1>(b)), 1.2);
            }
        } else if mode == 2 {
            for (b, c) in g.before[pivot..].iter().zip(&g.commands[pivot..]) {
                self.policy.insert(move_key_sim(b, c.action, move_context_sim::<true, _, _>(b)), 1.4);
            }
        }
        if index(rng, 2) == 0 { self.siblings.retain(|&a| a != g.commands[pivot].action); }
        let rem_ms = deadline.saturating_duration_since(Instant::now()).as_millis() as u64;
        if rem_ms < 16 { return None; }
        let slice_ms = if budget_ms >= 5500 {
            (rem_ms / 7).clamp(100, 260).min(rem_ms)
        } else if budget_ms >= 2200 {
            (rem_ms / 10).clamp(70, 165).min(rem_ms)
        } else {
            (rem_ms / 14).clamp(48, 115).min(rem_ms)
        };
        let end = deadline.min(Instant::now() + Duration::from_millis(slice_ms));
        let (line, st) = if mode <= 1 {
            let dummy = std::sync::atomic::AtomicI32::new(i32::MAX);
            let short_suffix = len - pivot <= 26 && slice_ms >= 100;
            let dh = if mode == 1 { drink_hold_bias } else { 0.0 };
            let cfg = if short_suffix {
                NrpaLaneCfg { level: 3, n_iter: if slice_ms >= 180 { 7 } else { 6 }, stab: 2, alpha: 0.95, ctx_mode: 1, bias_scale: if mode == 1 { 0.0 } else { 0.35 }, drink_hold_bias: dh }
            } else {
                NrpaLaneCfg { level: 2, n_iter: if slice_ms >= 110 { 15 } else if slice_ms >= 80 { 13 } else { 10 }, stab: 2, alpha: 0.90, ctx_mode: 1, bias_scale: if mode == 1 { 0.0 } else { 0.35 }, drink_hold_bias: dh }
            };
            let warm = (mode == 0).then_some(&self.policy);
            search_nrpa_portfolio_lane(root, &self.siblings, end, sample_u32(rng), cfg, warm, &dummy, |_| {})
        } else {
            search_world_gnrpa_cfg::<true>(root, sample_u32(rng), end,
                if level >= 2 { 3 } else { 1 }, 6, 0.85, Some(&self.siblings), Some(&self.policy))
        };
        *rollouts += st.rollouts;
        if line.commands.is_empty() || pivot + line.commands.len() > 120 { return None; }
        *suffix = line.commands;
        Some((pivot, line.rank))
    }
}

fn teacher(base: &LiveSim, legal: &[i32], g: &NnGuidance<'_>, rng: &mut u32, noisy: bool, until: Instant) -> Option<Guide> {
    let mut stats = SearchStats { rollouts: 0, steps: 0 };
    let line = sample_teacher(base, legal, g, rng, noisy, uniform_teacher_draw, until, &mut stats, &mut Default::default(), |_, _, _, _| {});
    Guide::replay(base, legal, line.commands).filter(|guide| guide.rank == line.rank)
}

fn raw_teacher_bids<'a>(g: &NnGuidance<'_>, board: &mut LiveSim, actions: &[i32], ws: &'a mut crate::nn::PolicyWorkspace) -> &'a [f32] {
    let policy_weight = if g.net.has_adv_head { 0.1 } else { 1.0 };
    g.net.action_scores_sim(g.vocab, board, actions, 1.0, policy_weight, ws)
}

fn teacher_bids<'a>(g: &NnGuidance<'_>, board: &mut LiveSim, actions: &[i32], ws: &'a mut crate::nn::PolicyWorkspace) -> Option<&'a [f32]> {
    let bids = raw_teacher_bids(g, board, actions, ws);
    (bids.len() == actions.len() && bids.iter().all(|v| v.is_finite())).then_some(bids)
}

#[inline]
fn uniform_teacher_draw(draw: u32, _: f32) -> bool { bucket(draw, 6) == 0 }

#[allow(clippy::too_many_arguments)]
fn sample_teacher(base: &LiveSim, legal: &[i32], g: &NnGuidance<'_>, rng: &mut u32, noisy: bool,
    mut challenge: impl FnMut(u32, f32) -> bool, bound: impl NrpaBound, stats: &mut SearchStats, ws: &mut crate::nn::PolicyWorkspace,
    mut menu: impl FnMut(&LiveSim, &[i32], &[f32], usize)) -> BestLine {
    let mut b = base.clone();
    b.selector = live_selector(true);
    let mut actions = Vec::with_capacity(12);
    let mut commands = Vec::with_capacity(40);
    stats.rollouts += 1;
    while !b.is_finished() && commands.len() < 120 && !bound.expired(stats) {
        if !legal_menu_sim(&mut b, &mut actions).1 { return BestLine::empty(-1); }
        if commands.is_empty() { actions.retain(|a| legal.contains(a)); }
        let Some(mut chosen) = actions.first().copied() else { return BestLine::empty(-1); };
        if actions.len() > 1 {
            let Some(bids) = teacher_bids(g, &mut b, &actions, ws) else { return BestLine::empty(-1); };
            let (mut first, mut second) = if bids[1] > bids[0] { (1, 0) } else { (0, 1) };
            for i in 2..bids.len() {
                if bids[i] > bids[first] { second = first; first = i; }
                else if bids[i] > bids[second] { second = i; }
            }
            let i = if noisy && challenge(sample_u32(rng), bids[first] - bids[second]) { second } else { first };
            menu(&b, &actions, bids, i);
            chosen = actions[i];
        }
        stats.steps += 1;
        let ok = b.step(chosen).is_ok();
        let selects = if b.selector.select_fired {
            b.selector.select_fired = false;
            PICKS.with_borrow_mut(|p| std::mem::take(&mut p.actual))
        } else { Vec::new() };
        if !ok || b.unmodeled_len() != base.unmodeled_len() { return BestLine::empty(-1); }
        commands.push(RecordedCommand { action: chosen, selects });
    }
    if !b.is_finished() { return BestLine::empty(-1); }
    BestLine { rank: LineRank::of_sim(&b), first_action: commands.first().map_or(-1, |c| c.action), commands, seq: Default::default() }
}

pub fn solve_opening(base: &mut Engine, budget_ms: u64, threads: usize, level: u8, inner: usize,
                     search_seed: u32, nn: Option<&NnGuidance<'_>>) -> Option<RouteResult> {
    if base.is_finished() || !base.unsupported.is_empty() || budget_ms == 0 { return None; }
    let mut root_sim = to_live_sim(base)?;
    let mut legal = Vec::with_capacity(root_sim.hand_len() + root_sim.drinks_len() + 1);
    legal_actions_into_sim(&mut root_sim, &mut legal);
    improve_route_sim(&root_sim, &legal, &[], budget_ms, threads, level, inner, search_seed, nn, None)
}

#[cfg(test)]
pub(super) fn eval_action_fast(
    world: &Engine,
    forced_action: i32,
    nn: Option<&NnGuidance<'_>>,
    seed: u32,
    level: u8,
    inner_iter: usize,
    deadline: Instant,
) -> Option<(i32, u64, u64)> {
    let sim = to_live_sim(world)?;
    eval_action_fast_sim(&sim, forced_action, nn, seed, level, inner_iter, deadline)
}

pub(super) fn eval_action_fast_sim(
    world: &LiveSim,
    forced_action: i32,
    nn: Option<&NnGuidance<'_>>,
    seed: u32,
    level: u8,
    inner_iter: usize,
    deadline: Instant,
) -> Option<(i32, u64, u64)> {
    let mut rng = if seed == 0 { 0x6d2b_79f5 } else { seed };
    PICKS.with_borrow_mut(|p| {
        p.rng = sample_u32(&mut rng);
        p.hint.clear();
        p.actual.clear();
    });
    let mut child = world.clone();
    child.selector = live_selector(true);
    if child.step(forced_action).is_err() || child.unmodeled_len() != world.unmodeled_len() {
        return None;
    }
    child.selector.active = false;
    if child.selector.select_fired {
        child.selector.select_fired = false;
        PICKS.with_borrow_mut(|p| p.actual.clear());
    }
    if child.is_finished() {
        return Some((child.score_of(), 1, 1));
    }

    let mut best_score = i32::MIN;
    let mut rollouts = 0u64;
    let mut steps = 1u64;
    let mut warm: Option<PolicyMap> = None;

    if let Some(t) = nn.and_then(|g| {
        let mut legal = Vec::with_capacity(12);
        legal_actions_into_sim(&mut child, &mut legal);
        teacher(&child, &legal, g, &mut rng, false, deadline)
    }) {
        best_score = t.rank.score;
        rollouts += 1;
        steps += t.commands.len() as u64;
        let mut p: PolicyMap = HashMap::with_hasher(BuildHasherDefault::default());
        for (b, c) in t.before.iter().zip(&t.commands) {
            p.insert(move_key_sim(b, c.action, move_context_sim::<true, _, _>(b)), 1.4);
        }
        warm = Some(p);
    }

    let rem_ms = deadline.saturating_duration_since(Instant::now()).as_millis() as u64;
    if rem_ms >= 3 {
        let (eff_level, eff_inner) = if rem_ms < 90 {
            (1u8, inner_iter.clamp(8, 16))
        } else {
            (level.clamp(1, 2), inner_iter.clamp(8, 20))
        };
        let cfg = NrpaLaneCfg {
            level: eff_level,
            n_iter: eff_inner,
            stab: 1,
            alpha: 1.0,
            ctx_mode: 4, // phase context (move_context_sim::<true>)
            bias_scale: 1.0,
            drink_hold_bias: 0.0,
        };
        let dummy = std::sync::atomic::AtomicI32::new(i32::MAX);
        let (line, st) = search_nrpa_portfolio_fast_opt(
            &child,
            None,
            deadline,
            sample_u32(&mut rng),
            cfg,
            warm.as_ref(),
            None,
            &dummy,
            |_| {},
        );
        rollouts += st.rollouts;
        steps += st.steps;
        if line.rank.score > best_score {
            best_score = line.rank.score;
        }
    }
    (best_score > i32::MIN).then_some((best_score, rollouts, steps))
}

/// Validate the complete suffix without search or checkpoint allocation. Root UI
/// legality is checked by the caller; this checks native legality and every Select.
pub fn replay_route_score(base: &Engine, commands: &[RecordedCommand], online_auto_deck_hold: Option<usize>) -> Option<i32> {
    if commands.is_empty() || commands.len() > 120 || !base.unsupported.is_empty() { return None; }
    let root_sim = to_live_sim(base)?;
    let _hold = AutoDeckHoldGuard::set(online_auto_deck_hold);
    Guide::follow(&root_sim, commands, |_| ()).map(|r| r.score)
}

/// Price at most one complete route. A cutoff before, during or after replay is not a quote.
pub fn replay_route_score_before(base: &Engine, commands: &[RecordedCommand], online_auto_deck_hold: Option<usize>,
                                 deadline: Instant) -> Option<i32> {
    if Instant::now() >= deadline || commands.is_empty() || commands.len() > 120 || !base.unsupported.is_empty() { return None; }
    let root_sim = to_live_sim(base)?;
    let _hold = AutoDeckHoldGuard::set(online_auto_deck_hold);
    let rank = Guide::follow_while(&root_sim, commands, |_| Instant::now() < deadline)?;
    (Instant::now() < deadline).then_some(rank.score)
}

/// Reprice the incumbent on *this* root. Independent lanes sample complete lines, cross
/// setup and conversion policies, or optimize discrepancies from verified checkpoints.
#[allow(clippy::too_many_arguments)]
pub fn improve_route(base: &Engine, legal: &[i32], incumbent: &[RecordedCommand], budget_ms: u64, threads: usize,
                     level: u8, inner: usize, seed: u32, nn: Option<&NnGuidance<'_>>) -> Option<RouteResult> {
    improve_route_with_auto_hold(base, legal, incumbent, budget_ms, threads, level, inner, seed, nn, None)
}

fn timed_discovery(root: &LiveSim, legal: &[i32], blank: drink_timing::Timing, rng: &mut u32,
    elite: &std::sync::Mutex<Option<Arc<Guide>>>, deadline: Instant) -> u64 {
    let mut inherited = blank;
    let mut seen = LineRank::MIN;
    let mut prior = PortfolioFastPolicy::new_boxed();
    let mut policy = PortfolioFastPolicy::new_boxed();
    let mut inner_pol = PortfolioFastPolicy::new_boxed();
    let mut scratch = FastPlayoutScratch::new(root);
    let mut best = BestLine::empty(-1);
    let mut l1_best = BestLine::empty(-1);
    let mut leaf_best = BestLine::empty(-1);
    let mut stats = SearchStats { rollouts: 0, steps: 0 };
    let mut generation = 0;
    while Instant::now() < deadline {
        let shared = elite.lock().unwrap().clone();
        if let Some(g) = shared.as_ref().filter(|g| g.rank > seen) {
            seen = g.rank;
            prior.clear();
            for (b, cmd) in g.before.iter().zip(&g.commands) {
                prior.set_max(move_code_sim(b, cmd.action), GUIDE_PICK_BIAS);
            }
            inherited = blank;
            for (b, cmd) in g.before.iter().zip(&g.commands) { inherited.note(b, cmd.action); }
        }
        let mut dates = inherited;
        if seen == LineRank::MIN || generation % 3 == 0 {
            dates.spread(rng);
        } else {
            dates.retime(rng);
        }
        let joint = generation % 3 != 2 && dates.bundle(root,
            shared.as_ref().map_or(&[], |g| g.before.as_slice()), rng).is_some();
        let pivot = if joint && generation % 4 != 3 {
            shared.as_ref().and_then(|g| g.before.iter().zip(&g.commands)
                .take(120).position(|(b, c)| !dates.keep_prefix(b, c.action))).unwrap_or(0)
        } else { 0 };
        let setup = shared.as_ref().filter(|_| pivot != 0).map_or(root, |g| &g.before[pivot]);
        if generation % 4 == 3 { policy.clear(); } else { policy.copy_from(&prior); }
        best.rank = LineRank::MIN;
        best.commands.clear();
        best.seq.options.clear();
        best.seq.ends.clear();
        // Zero-alloc Level-2 stabilized NRPA under the proposed drink calendar (~50-98 playouts per calendar)
        // so deferred-drink plans run 2-3x faster and compete directly with deep L3/L4 early-drink basins!
        let (outer, inner_n) = if joint { (5usize, 5usize) } else { (7usize, 7usize) };
        for o in 0..outer {
            if o > 0 && Instant::now() >= deadline { break; }
            inner_pol.copy_from(&policy);
            l1_best.rank = LineRank::MIN;
            for ii in 0..inner_n {
                if ii > 0 && Instant::now() >= deadline { break; }
                leaf_best.rank = LineRank::MIN;
                for k in 0..2 {
                    if k > 0 && Instant::now() >= deadline { break; }
                    if let Some((rank, first_act)) = playout_fast_with_extra::<0>(
                        setup, &inner_pol, rng, (pivot == 0).then_some(legal), 1.0,
                        |b, a| dates.bias(b, a), &mut stats, &mut scratch,
                    ) {
                        if rank > leaf_best.rank && pivot + scratch.commands.len() <= 120 {
                            leaf_best.copy_from_scratch(rank, first_act, &scratch);
                        }
                    }
                }
                if leaf_best.rank > l1_best.rank { l1_best.copy_from_line(&leaf_best); }
                if !l1_best.seq.is_empty() { adapt_fast(&mut inner_pol, &l1_best.seq, 0.9); }
            }
            if l1_best.rank > best.rank { best.copy_from_line(&l1_best); }
            if !best.seq.is_empty() { adapt_fast(&mut policy, &best.seq, 0.95); }
        }
        if joint { dates.refine_fast(setup, &mut best, &mut policy, &mut scratch, rng, &mut stats, 120 - pivot, deadline); }
        if best.rank > seen && Instant::now() < deadline {
            let mut cmds = best.commands.clone();
            let candidate = if pivot == 0 {
                Guide::replay(root, legal, cmds).filter(|g| g.rank == best.rank)
            } else {
                shared.as_ref().unwrap().splice(pivot, legal, &mut cmds, best.rank)
            };
            if let Some(g) = candidate {
                install(elite, g.rank, "drink-calendar", || Arc::new(g));
            }
        }
        generation += 1;
    }
    stats.rollouts
}

/// Same as `improve_route`, with optional `online_auto_deck_hold = Some(initial_deck_len)`
/// to model hosted `gakumas.wiki` deterministic `Deck`/`DeckGrave -> Hold` auto-selection.
#[allow(clippy::too_many_arguments)]
pub fn improve_route_with_auto_hold(
    base: &Engine, legal: &[i32], incumbent: &[RecordedCommand], budget_ms: u64, threads: usize,
    level: u8, inner: usize, seed: u32, nn: Option<&NnGuidance<'_>>, online_auto_deck_hold: Option<usize>,
) -> Option<RouteResult> {
    let root_sim = to_live_sim(base)?;
    improve_route_sim(&root_sim, legal, incumbent, budget_ms, threads, level, inner, seed, nn, online_auto_deck_hold)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn improve_route_sim(
    base: &LiveSim, legal: &[i32], incumbent: &[RecordedCommand], budget_ms: u64, threads: usize,
    level: u8, inner: usize, seed: u32, nn: Option<&NnGuidance<'_>>, online_auto_deck_hold: Option<usize>,
) -> Option<RouteResult> {
    if threads >= 16 && budget_ms >= 200 {
        improve_lanes::<2>(base, legal, incumbent, budget_ms, threads, level, inner, seed, nn, online_auto_deck_hold)
    } else {
        improve_lanes::<1>(base, legal, incumbent, budget_ms, threads, level, inner, seed, nn, online_auto_deck_hold)
    }
}

fn retire_elites<const GROUPS: usize>(
    elites: [std::sync::Mutex<Option<Arc<Guide>>>; GROUPS], rollouts: [u64; GROUPS],
) -> Option<RouteResult> {
    let mut best: Option<Arc<Guide>> = None;
    for elite in elites {
        if let Some(g) = elite.into_inner().unwrap() {
            if best.as_ref().is_none_or(|old| g.rank > old.rank) { best = Some(g); }
        }
    }
    // Two unmodified islands may still hold the very same starting guide.
    let best = Arc::into_inner(best?)?;
    Some(RouteResult { commands: best.commands, score: best.rank.score, rollouts: rollouts.iter().sum(), exhaustive: false })
}

fn v5_discovery_cfg(ti: usize, budget_ms: u64, rem: i32, drink_hold_bias: f32) -> NrpaLaneCfg {
    let long_slice = budget_ms >= 1500 || rem <= 6;
    match ti % 24 {
        // Exact-turn stabilized L3 (properly sized to finish inside discovery slice!)
        0 => if long_slice {
            NrpaLaneCfg { level: 3, n_iter: 7, stab: 3, alpha: 0.95, ctx_mode: 0, bias_scale: 0.0, drink_hold_bias }
        } else {
            NrpaLaneCfg { level: 3, n_iter: 6, stab: 2, alpha: 0.95, ctx_mode: 0, bias_scale: 0.0, drink_hold_bias }
        },
        8 => if long_slice {
            NrpaLaneCfg { level: 3, n_iter: 7, stab: 3, alpha: 0.90, ctx_mode: 1, bias_scale: 0.35, drink_hold_bias }
        } else {
            NrpaLaneCfg { level: 3, n_iter: 6, stab: 2, alpha: 0.90, ctx_mode: 1, bias_scale: 0.35, drink_hold_bias }
        },
        // Full-budget dedicated deep stabilized L3/L4 explorers on high-core CPUs
        16 => if budget_ms >= 2000 {
            NrpaLaneCfg { level: 4, n_iter: 5, stab: 3, alpha: 1.00, ctx_mode: 0, bias_scale: 0.0, drink_hold_bias }
        } else {
            NrpaLaneCfg { level: 3, n_iter: 8, stab: 3, alpha: 1.00, ctx_mode: 0, bias_scale: 0.0, drink_hold_bias }
        },
        21 => if budget_ms >= 2000 {
            NrpaLaneCfg { level: 3, n_iter: 8, stab: 5, alpha: 0.95, ctx_mode: 1, bias_scale: 0.0, drink_hold_bias }
        } else {
            NrpaLaneCfg { level: 3, n_iter: 8, stab: 3, alpha: 0.95, ctx_mode: 1, bias_scale: 0.0, drink_hold_bias }
        },
        // Fast-converging exact-turn stabilized L2/L3 for discovery -> Discrepancy polish lanes
        2 => NrpaLaneCfg { level: 2, n_iter: 16, stab: 3, alpha: 0.95, ctx_mode: 0, bias_scale: 0.0, drink_hold_bias },
        10 => NrpaLaneCfg { level: 3, n_iter: 6, stab: 2, alpha: 0.90, ctx_mode: 1, bias_scale: 0.35, drink_hold_bias },
        18 => NrpaLaneCfg { level: 2, n_iter: 16, stab: 3, alpha: 1.00, ctx_mode: 2, bias_scale: 0.0, drink_hold_bias },
        3 => NrpaLaneCfg { level: 2, n_iter: 18, stab: 2, alpha: 0.85, ctx_mode: 0, bias_scale: 0.35, drink_hold_bias },
        11 => NrpaLaneCfg { level: 2, n_iter: 16, stab: 3, alpha: 1.05, ctx_mode: 1, bias_scale: 1.0, drink_hold_bias },
        _ => NrpaLaneCfg { level: 2, n_iter: 16, stab: 2, alpha: 0.95, ctx_mode: 0, bias_scale: 0.5, drink_hold_bias },
    }
}

#[allow(clippy::too_many_arguments)]
fn improve_lanes<const GROUPS: usize>(
    base: &LiveSim, legal: &[i32], incumbent: &[RecordedCommand], budget_ms: u64, threads: usize,
    level: u8, inner: usize, seed: u32, nn: Option<&NnGuidance<'_>>, online_auto_deck_hold: Option<usize>,
) -> Option<RouteResult> {
    let _adh_main = AutoDeckHoldGuard::set(online_auto_deck_hold);
    let start = Instant::now();
    let budget = Duration::from_millis(budget_ms);
    let deadline = start + budget;
    let mut initial = Guide::replay(base, legal, incumbent.to_vec());
    let rem = base.limit_turn() - base.turn();
    let use_v5 = threads >= 4 && budget_ms >= 120;
    let short_hand = base.hand_len() <= 4 && base.drinks_remaining() == 0;
    if rem <= 2 || (rem == 3 && (use_v5 || short_hand)) {
        let slice = if use_v5 {
            if rem <= 1 { (budget * 3 / 4).min(Duration::from_millis(1600)) }
            else if rem == 2 { (budget * 2 / 3).min(Duration::from_millis(1600)) }
            else { (budget / 2).min(Duration::from_millis(1100)) }
        } else if rem <= 1 { budget / 2 }
        else if rem == 2 { (budget / 5).min(Duration::from_millis(75)) }
        else { (budget / 12).min(Duration::from_millis(24)) };
        let (tail, _, exhausted) = endgame::solve_sim(base, deadline.min(start + slice), Some(legal), threads);
        if initial.as_ref().is_none_or(|g| tail.rank >= g.rank) {
            if let Some(g) = Guide::replay(base, legal, tail.commands) {
                if exhausted && g.rank == tail.rank {
                    return Some(RouteResult { commands: g.commands, score: g.rank.score, rollouts: 0, exhaustive: true });
                }
                if initial.as_ref().is_none_or(|old| g.rank > old.rank) { initial = Some(g); }
            }
        }
    }
    // Independent discovery lanes keep exploring. With GROUPS == 2 on 16-24 threads,
    // Island 0 polishes the incumbent while Island 1 runs a 100% independent cold escape
    // search (or two independent cold islands at First Lock), eliminating early-basin collapse!
    let initial = initial.map(Arc::new);
    let workers = threads.clamp(1, 32);
    debug_assert!(GROUPS > 0 && GROUPS <= workers);
    let group = |lane: usize| if GROUPS == 1 { 0 } else { lane * GROUPS / workers };
    let multi_island = use_v5 && GROUPS >= 2;
    let island_seeds: [Option<Arc<Guide>>; GROUPS] = std::array::from_fn(|g| {
        if multi_island && g >= 1 { None } else { initial.clone() }
    });
    let island_priors: [Option<PolicyMap>; GROUPS] = std::array::from_fn(|g| {
        island_seeds[g].as_deref().map(Guide::prior)
    });
    let elites: [_; GROUPS] = std::array::from_fn(|g| {
        std::sync::Mutex::new(island_seeds[g].clone())
    });
    let global_best_scores: [_; GROUPS] = std::array::from_fn(|g| {
        let init_sc = island_seeds[g].as_ref().map_or(i32::MIN, |x| x.rank.score);
        std::sync::atomic::AtomicI32::new(init_sc)
    });
    let island0_first_action = std::sync::atomic::AtomicI32::new(
        island_seeds[0].as_ref().and_then(|g| g.commands.first()).map_or(i32::MIN, |c| c.action)
    );
    let run = |ti: usize| {
        let grp = group(ti);
        let elite = &elites[grp];
        let best_score_ref = &global_best_scores[grp];
        let publish = |g: &Arc<Guide>, source| {
            let ok = install(elite, g.rank, source, || Arc::clone(g));
            if ok {
                best_score_ref.fetch_max(g.rank.score, std::sync::atomic::Ordering::Relaxed);
                if grp == 0 {
                    if let Some(first) = g.commands.first() {
                        island0_first_action.store(first.action, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            ok
        };
        let _adh = AutoDeckHoldGuard::set(online_auto_deck_hold);
        let mut rng = seed.wrapping_add((ti as u32 + 1).wrapping_mul(0x9e37_79b9));
        let mut rollouts = 0;
        let mut local = island_seeds[grp].clone();
        let island_has_init = local.is_some();
        let island_cold = multi_island && grp >= 1 && !island_has_init;
        let island_prior = island_priors[grp].as_ref();
        let group_size = workers / GROUPS;
        let local_ti = if multi_island { ti - grp * group_size } else { ti };
        PICKS.with_borrow_mut(|p| {
            p.rng = sample_u32(&mut rng);
            p.actual.clear();
            p.hint.clear();
        });
        let has_drinks = base.drinks_remaining() > 0;
        // Orthogonal Dual-Island Drink Timing:
        // - Island 0 (`grp == 0`, 12 threads) stays 100% unbiased (finds early-drink lines when optimal).
        // - Island 1 (`grp == 1`, 12 threads) searches deferred-drink basins (`drink_hold_bias = -3.5 / -2.5`)
        //   when `rem >= 5 && has_drinks`, preventing both islands from collapsing into Turn-2 drink-burn traps!
        let island_deep_hold = if multi_island && grp >= 1 && rem >= 5 && has_drinks { -3.5 } else { 0.0 };
        let island_disc_hold = if multi_island && grp >= 1 && rem >= 5 && has_drinks { -2.5 } else { 0.0 };
        // Full-budget deep L3 (`local_ti == 0`) AND full-budget deep L4 (`local_ti == 8` on >=5s First Locks)
        // on BOTH islands!
        if multi_island && (local_ti == 0 || (local_ti == 8 && budget_ms >= 5000)) {
            let cfg = if local_ti == 8 {
                match grp {
                    0 => NrpaLaneCfg { level: 4, n_iter: 5, stab: 3, alpha: 1.00, ctx_mode: 0, bias_scale: 0.0, drink_hold_bias: 0.0 },
                    _ => NrpaLaneCfg { level: 4, n_iter: 5, stab: 3, alpha: 0.95, ctx_mode: 1, bias_scale: 0.0, drink_hold_bias: island_deep_hold },
                }
            } else {
                match grp {
                    0 => if budget_ms >= 6500 {
                        NrpaLaneCfg { level: 3, n_iter: 8, stab: 3, alpha: 1.00, ctx_mode: 0, bias_scale: 0.0, drink_hold_bias: 0.0 }
                    } else if budget_ms >= 2000 {
                        NrpaLaneCfg { level: 3, n_iter: 7, stab: 3, alpha: 1.00, ctx_mode: 0, bias_scale: 0.0, drink_hold_bias: 0.0 }
                    } else {
                        NrpaLaneCfg { level: 3, n_iter: 7, stab: 2, alpha: 1.00, ctx_mode: 0, bias_scale: 0.0, drink_hold_bias: 0.0 }
                    },
                    1 => if budget_ms >= 6500 {
                        NrpaLaneCfg { level: 3, n_iter: 8, stab: 3, alpha: 0.95, ctx_mode: 1, bias_scale: 0.0, drink_hold_bias: island_deep_hold }
                    } else if budget_ms >= 2000 {
                        NrpaLaneCfg { level: 3, n_iter: 7, stab: 3, alpha: 0.95, ctx_mode: 1, bias_scale: 0.0, drink_hold_bias: island_deep_hold }
                    } else {
                        NrpaLaneCfg { level: 3, n_iter: 6, stab: 3, alpha: 0.95, ctx_mode: 1, bias_scale: 0.0, drink_hold_bias: island_deep_hold }
                    },
                    _ => NrpaLaneCfg { level: 3, n_iter: 6, stab: 2, alpha: 0.90, ctx_mode: 0, bias_scale: 0.35, drink_hold_bias: island_deep_hold },
                }
            };
            let tape = sample_u32(&mut rng);
            let (fresh, stats) = search_nrpa_portfolio_lane(
                base, legal, deadline, tape, cfg, None, best_score_ref,
                |cand| {
                    if let Some(g) = Guide::replay(base, legal, cand.commands.clone())
                        .filter(|g| g.rank == cand.rank).map(Arc::new)
                    {
                        publish(&g, "nrpa-deep-live");
                    }
                },
            );
            if fresh.rank.score >= best_score_ref.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(g) = Guide::replay(base, legal, fresh.commands).filter(|g| g.rank == fresh.rank).map(Arc::new) {
                    publish(&g, "nrpa-deep-final");
                }
            }
            return stats.rollouts;
        }
        // On the cold escape island (grp == 1), dedicate `local_ti == 2, 10` to root-collapse immunity:
        // - On warm turns (`initial.is_some()`), immediately ban `incumbent[0]` for the full turn.
        // - On deep First Locks (`initial.is_none() && budget_ms >= 4000 && legal.len() >= 3`),
        //   run Explicit Per-Root Sequential Halving across ALL deduplicated legal root actions
        //   (split across `local_ti == 2` unbiased and `local_ti == 10` deferred-drink) so every
        //   root action gets a fair isolated L2 NRPA probe before committing deep polish!
        let do_warm_alt = multi_island && island_cold && initial.is_some() && legal.len() >= 2 && matches!(local_ti, 2 | 10);
        let do_firstlock_alt = multi_island && island_cold && initial.is_none() && budget_ms >= 4000 && legal.len() >= 3 && matches!(local_ti, 2 | 10);
        if do_firstlock_alt {
            let mut roots = legal.to_vec();
            endgame::dedup_equivalent_actions_sim(base, &mut roots);
            let my_parity = usize::from(local_ti == 10);
            let lane_dh = if local_ti == 10 { island_disc_hold } else { 0.0 };
            // Stage 1: Give every assigned root action an equal isolated stabilized L2 probe (~280ms each).
            let mut scored_roots: Vec<(i32, Option<Arc<Guide>>)> = Vec::with_capacity(roots.len());
            let my_roots: Vec<i32> = roots.iter().enumerate()
                .filter(|(i, _)| roots.len() <= 3 || i % 2 == my_parity)
                .map(|(_, &a)| a)
                .collect();
            let round1_per = if my_roots.is_empty() { 0 } else { (900 / my_roots.len() as u64).clamp(160, 320) };
            for &ra in &my_roots {
                if Instant::now() >= deadline { break; }
                let slice_end = deadline.min(Instant::now() + Duration::from_millis(round1_per));
                let cfg = NrpaLaneCfg { level: 2, n_iter: 16, stab: 3, alpha: 0.95, ctx_mode: 1, bias_scale: 0.25, drink_hold_bias: lane_dh };
                let tape = sample_u32(&mut rng);
                let single = [ra];
                let (fresh, stats) = search_nrpa_portfolio_lane(
                    base, &single, slice_end, tape, cfg, None, best_score_ref,
                    |cand| {
                        if let Some(g) = Guide::replay(base, legal, cand.commands.clone())
                            .filter(|g| g.rank == cand.rank).map(Arc::new)
                        {
                            publish(&g, "nrpa-sh1-live");
                        }
                    },
                );
                rollouts += stats.rollouts;
                let g_opt = Guide::replay(base, legal, fresh.commands)
                    .filter(|g| g.rank == fresh.rank)
                    .map(Arc::new);
                if let Some(ref g) = g_opt {
                    publish(g, "nrpa-sh1");
                }
                scored_roots.push((ra, g_opt));
            }
            // Stage 2: Deep L3 probe on the top Stage-1 root differing from Island 0's leader,
            // then UNLOCK `polish_legal = legal \ {ban_action}` for the remaining LNS/Discrepancies
            // budget so repair/restart can pivot freely across all alternative roots!
            let ban_action = island0_first_action.load(std::sync::atomic::Ordering::Relaxed);
            let polish_legal: Vec<i32> = if ban_action != i32::MIN {
                legal.iter().copied().filter(|&a| a != ban_action).collect()
            } else {
                legal.to_vec()
            };
            scored_roots.sort_by(|a, b| {
                let ra = a.1.as_ref().map_or(LineRank::MIN, |g| g.rank);
                let rb = b.1.as_ref().map_or(LineRank::MIN, |g| g.rank);
                rb.cmp(&ra)
            });
            let chosen = scored_roots.iter()
                .find(|(ra, g)| g.is_some() && *ra != ban_action)
                .or_else(|| scored_roots.first())
                .cloned();
            if let Some((best_ra, mut alt_local)) = chosen {
                let focus_legal = [best_ra];
                let alt_legal = if polish_legal.is_empty() { legal.to_vec() } else { polish_legal };
                if Instant::now() < deadline {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    let disc_end = Instant::now() + remaining / 3;
                    let cfg = NrpaLaneCfg { level: 3, n_iter: 7, stab: 2, alpha: 0.90, ctx_mode: 1, bias_scale: 0.20, drink_hold_bias: lane_dh };
                    let tape = sample_u32(&mut rng);
                    let (fresh, stats) = search_nrpa_portfolio_lane(
                        base, &focus_legal, disc_end, tape, cfg, None, best_score_ref,
                        |cand| {
                            if let Some(g) = Guide::replay(base, legal, cand.commands.clone())
                                .filter(|g| g.rank == cand.rank).map(Arc::new)
                            {
                                publish(&g, "nrpa-sh2-live");
                            }
                        },
                    );
                    rollouts += stats.rollouts;
                    if let Some(g) = Guide::replay(base, legal, fresh.commands)
                        .filter(|g| g.rank == fresh.rank)
                        .map(Arc::new)
                    {
                        publish(&g, "nrpa-sh2");
                        if alt_local.as_ref().is_none_or(|old| g.rank > old.rank) {
                            alt_local = Some(g);
                        }
                    }
                }
                let mut actions = Vec::with_capacity(12);
                let mut suffix = Vec::with_capacity(40);
                let mut discrepancies = Discrepancies::default();
                let mut trials = 0u32;
                while Instant::now() < deadline {
                    let Some(g) = alt_local.as_deref() else { break; };
                    trials += 1;
                    let mutation = if trials % 3 == 0 && g.commands.len() >= 8 {
                        discrepancies.restart(g, &alt_legal, &mut rng, &mut suffix, deadline, budget_ms, level, lane_dh, &mut rollouts)
                    } else if trials % 3 == 1 {
                        discrepancies.search(g, &alt_legal, &mut rng, &mut actions, &mut suffix, inner, deadline, &mut rollouts)
                    } else {
                        let len = g.commands.len();
                        let pivot = if index(&mut rng, 4) == 0 { 0 } else { 1 + index(&mut rng, len.saturating_sub(1).max(1)) }.min(len - 1);
                        let window = [1, 1, 2, 2, 3, 5][index(&mut rng, 6)];
                        repair(g, pivot, window, None, &alt_legal, &mut rng, &mut actions, &mut suffix, deadline).map(|rank| {
                            rollouts += 1;
                            (pivot, rank)
                        })
                    };
                    if let Some((pivot, rank)) = mutation {
                        if rank > g.rank {
                            if let Some(next) = g.splice(pivot, legal, &mut suffix, rank).map(Arc::new) {
                                publish(&next, "sh-repair");
                                alt_local = Some(next);
                            }
                        }
                    }
                }
                return rollouts;
            }
        }
        if do_warm_alt {
            let ban_action = initial.as_ref().unwrap().commands[0].action;
            let alt_legal: Vec<i32> = legal.iter().copied().filter(|&a| a != ban_action).collect();
            if !alt_legal.is_empty() && Instant::now() < deadline {
                let remaining = deadline.saturating_duration_since(Instant::now());
                let disc_end = Instant::now() + remaining / 2;
                let cfg = v5_discovery_cfg(ti, budget_ms, rem, island_disc_hold);
                let tape = sample_u32(&mut rng);
                let (fresh, stats) = search_nrpa_portfolio_lane(
                    base, &alt_legal, disc_end, tape, cfg, None, best_score_ref,
                    |cand| {
                        if let Some(g) = Guide::replay(base, legal, cand.commands.clone())
                            .filter(|g| g.rank == cand.rank).map(Arc::new)
                        {
                            publish(&g, "nrpa-alt-live");
                        }
                    },
                );
                rollouts += stats.rollouts;
                let mut alt_local = Guide::replay(base, legal, fresh.commands)
                    .filter(|g| g.rank == fresh.rank)
                    .map(Arc::new);
                if let Some(ref g) = alt_local {
                    publish(g, "nrpa-alt");
                }
                let mut actions = Vec::with_capacity(12);
                let mut suffix = Vec::with_capacity(40);
                let mut discrepancies = Discrepancies::default();
                let mut trials = 0u32;
                while Instant::now() < deadline {
                    let Some(g) = alt_local.as_deref() else { break; };
                    trials += 1;
                    let mutation = if trials % 3 == 0 && g.commands.len() >= 8 {
                        discrepancies.restart(g, &alt_legal, &mut rng, &mut suffix, deadline, budget_ms, level, island_disc_hold, &mut rollouts)
                    } else if trials % 3 == 1 {
                        discrepancies.search(g, &alt_legal, &mut rng, &mut actions, &mut suffix, inner, deadline, &mut rollouts)
                    } else {
                        let len = g.commands.len();
                        let pivot = if index(&mut rng, 4) == 0 { 0 } else { 1 + index(&mut rng, len.saturating_sub(1).max(1)) }.min(len - 1);
                        let window = [1, 1, 2, 2, 3, 5][index(&mut rng, 6)];
                        repair(g, pivot, window, None, &alt_legal, &mut rng, &mut actions, &mut suffix, deadline).map(|rank| {
                            rollouts += 1;
                            (pivot, rank)
                        })
                    };
                    if let Some((pivot, rank)) = mutation {
                        if rank > g.rank {
                            if let Some(next) = g.splice(pivot, legal, &mut suffix, rank).map(Arc::new) {
                                publish(&next, "alt-repair");
                                alt_local = Some(next);
                            }
                        }
                    }
                }
                return rollouts;
            }
        }
        let lane_idx = if multi_island { local_ti } else { ti };
        let lane_workers = if multi_island { group_size } else { workers };
        // Dedicated Turn-Boundary Chokudai + MAP-Elites + DAG State-Graph lanes (Zero-NN) on
        // `local_ti == 5` of BOTH islands (replaces single-turn `turn_race` without starving LNS
        // repair lanes `1, 8, 9` or `waypoints` lanes `6, 7`!).
        if multi_island && rem >= 2 && budget_ms >= 80 && local_ti == 5 {
            let variant = if grp == 0 { 0 } else { 1 };
            let dh = if grp >= 1 { island_disc_hold } else { 0.0 };
            let f0_ref = (grp == 0).then_some(&island0_first_action);
            return chokudai::search(base, legal, elite, best_score_ref, f0_ref, &mut rng, deadline, dh, variant);
        }
        if rem >= 2 && budget_ms >= 24 && waypoints::lane(lane_idx, lane_workers) {
            return waypoints::search(base, legal, elite, &mut rng, ti, deadline);
        }
        if lane_idx % 8 == 4 && budget_ms >= 24 {
            if let Some(dates) = drink_timing::Timing::new(base) {
                return timed_discovery(base, legal, dates, &mut rng, elite, deadline);
            }
        }
        if (!island_has_init || lane_idx % 8 == 1) && lane_idx % 4 == 1 {
            if let Some(g) = nn.and_then(|nn| teacher(base, legal, nn, &mut rng, lane_idx != 1, start + budget / 3)).map(Arc::new) {
                if local.as_ref().is_none_or(|l| g.rank > l.rank) {
                    publish(&g, "teacher");
                    local = Some(g);
                }
                rollouts += 1;
            }
        }
        if (!island_has_init || lane_idx % 4 <= 1) && Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let end = Instant::now() + remaining / if lane_idx % 4 == 1 || island_has_init { 2 } else { 3 };
            let tape = sample_u32(&mut rng);
            let (fresh, stats) = if use_v5 {
                let teacher_prior = if lane_idx % 4 == 1 && !island_has_init { local.as_deref().map(Guide::prior) } else { None };
                let warm = if lane_idx % 4 == 1 { teacher_prior.as_ref().or(island_prior) } else { None };
                let cfg = if lane_idx % 4 == 1 {
                    NrpaLaneCfg {
                        level: level.clamp(1, 2),
                        n_iter: inner.clamp(12, 20),
                        stab: 2,
                        alpha: [0.85, 1.00, 1.15][ti % 3],
                        ctx_mode: 0,
                        bias_scale: if warm.is_some() { 0.0 } else { 0.25 },
                        drink_hold_bias: if warm.is_some() { 0.0 } else { island_disc_hold },
                    }
                } else {
                    v5_discovery_cfg(ti, budget_ms, rem, island_disc_hold)
                };
                search_nrpa_portfolio_lane(
                    base, legal, end, tape, cfg, warm, best_score_ref,
                    |cand| {
                        if let Some(g) = Guide::replay(base, legal, cand.commands.clone())
                            .filter(|g| g.rank == cand.rank).map(Arc::new)
                        {
                            publish(&g, "nrpa-disc-live");
                        }
                    },
                )
            } else if ti % 8 == 0 && threads > 1 {
                search_world_gnrpa_batched::<true, 3>(base, tape, end, 3, (inner / 2).clamp(3, 6),
                    0.8, Some(legal), None)
            } else if ti % 4 == 0 && threads > 1 {
                search_world_gnrpa_cfg::<true>(base, tape, end, level.clamp(1, 2), (inner / 2).clamp(6, 16),
                    0.8, Some(legal), None)
            } else {
                let teacher_prior = if lane_idx % 4 == 1 && !island_has_init { local.as_deref().map(Guide::prior) } else { None };
                let warm = if lane_idx % 4 == 1 { teacher_prior.as_ref().or(island_prior) } else { None };
                let cfg = NrpaLaneCfg {
                    level: level.clamp(1, 2),
                    n_iter: inner.clamp(4, 24),
                    stab: 1,
                    alpha: [0.8, 1.0, 1.2][ti % 3],
                    ctx_mode: 0,
                    bias_scale: 1.0,
                    drink_hold_bias: 0.0,
                };
                search_nrpa_portfolio_lane(base, legal, end, tape, cfg, warm, best_score_ref, |_| {})
            };
            rollouts += stats.rollouts;
            if local.as_ref().is_none_or(|g| fresh.rank > g.rank) {
                if let Some(g) = Guide::replay(base, legal, fresh.commands).filter(|g| g.rank == fresh.rank).map(Arc::new) {
                    publish(&g, "discovery");
                    local = Some(g);
                }
            }
        }
        let mut actions = Vec::with_capacity(12);
        let mut suffix = Vec::with_capacity(40);
        let mut discrepancies = Discrepancies::default();
        let mut trials = 0u32;
        let mut stale = 0u32;
        while Instant::now() < deadline {
            if lane_idx % 4 != 0 && trials % (if lane_idx % 4 >= 2 { 4 } else { 64 }) == 0 {
                let shared = elite.lock().unwrap();
                if shared.as_ref().is_some_and(|g| local.as_ref().is_none_or(|l| g.rank > l.rank)) {
                    local.clone_from(&shared);
                }
            }
            trials += 1;
            stale += 1;
            let Some(g) = local.as_deref() else { break; };
            let mutation = if lane_idx % 8 == 3 && g.commands.len() >= 8 {
                discrepancies.restart(g, legal, &mut rng, &mut suffix, deadline, budget_ms, level, island_disc_hold, &mut rollouts)
            } else if lane_idx % 4 == 2 || (threads < 3 && ti == 0 && trials % 12 == 1) {
                discrepancies.search(g, legal, &mut rng, &mut actions, &mut suffix, inner, deadline, &mut rollouts)
            } else {
                let len = g.commands.len();
                let pivot = match index(&mut rng, 5) {
                    0 => 0, 1 => index(&mut rng, len.div_ceil(2)), _ => index(&mut rng, len),
                };
                let window = [1, 1, 1, 2, 2, 3, 5, 8][index(&mut rng, 8)];
                repair(g, pivot, window, None, legal, &mut rng, &mut actions, &mut suffix, deadline).map(|rank| {
                    rollouts += 1;
                    (pivot, rank)
                })
            };
            if let Some((pivot, rank)) = mutation {
                // Half the lanes may leave a plateau by accepting a near-elite terminal
                // route. Only strict improvements can replace the shared incumbent.
                let kick = lane_idx % 4 >= 2 && stale >= 32 && rank.score >= g.rank.score - g.rank.score / 12
                    && index(&mut rng, 12) == 0;
                if rank > g.rank || kick {
                    if let Some(next) = g.splice(pivot, legal, &mut suffix, rank).map(Arc::new) {
                        publish(&next, "repair");
                        local = Some(next);
                        stale = 0;
                    }
                }
            }
        }
        rollouts
    };
    let rollouts = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers - 1);
        for ti in 1..workers { handles.push(scope.spawn(move || run(ti))); }
        let mut total = [0; GROUPS];
        total[0] = run(0);
        for (i, h) in handles.into_iter().enumerate() { total[group(i + 1)] += h.join().unwrap(); }
        total
    });
    drop(island_seeds);
    drop(initial);
    retire_elites(elites, rollouts)
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn juice_root() -> Engine {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["gain"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamAggressive","effectValue1":75,"effectCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1;
        root.limit_turn = 1;
        root.drinks.push(Drink::new(data!("juice")).unwrap());
        root
    }

    #[test]
    fn discrepancy_freezes_a_public_sibling_and_returns_a_replayable_terminal_line() {
        let mut root = juice_root();
        root.drinks.push(Drink::new(data!("juice")).unwrap());
        let root_sim = to_live_sim(&root).unwrap();
        let pass = RecordedCommand { action: -1, selects: Vec::new() };
        let guide = Guide::replay(&root_sim, &[-1], vec![pass]).unwrap();
        let mut search = Discrepancies::default();
        let (mut rng, mut rollouts) = (17, 0);
        let (mut actions, mut suffix) = (Vec::new(), Vec::new());
        let deadline = Instant::now() + Duration::from_secs(1);
        let (pivot, rank) = search.search(&guide, &[-1, -2], &mut rng, &mut actions, &mut suffix,
                                          8, deadline, &mut rollouts).unwrap();
        assert_eq!(pivot, 0);
        assert_eq!(suffix[0].action, -2); // -3 is native legal, but not a public root sibling.
        assert!(rank.score >= 75);
        assert_eq!(Guide::replay(&root_sim, &[-1, -2], suffix).unwrap().rank, rank);
        assert!(search.search(&guide, &[-1], &mut rng, &mut actions, &mut Vec::new(),
                              8, deadline, &mut rollouts).is_none());
    }

    #[test]
    fn guide_rejects_in_range_but_stale_hosted_hold() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"hold","produceDrinkEffectIds":["hold"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"deck",
            "pickRangeType":"Select","pickCountMin":0,"pickCountMax":1,
            "movePositionType":"ProduceCardMovePositionType_Hold","effectCount":1}]);
        tables["ProduceCardSearch"] = data!([{"id":"deck","cardPositionType":"ProduceCardPositionType_Deck"}]);
        tables["ProduceCard"] = data!([{"id":"a","upgradeCount":0},{"id":"a","upgradeCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{"holdLimit":1},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1;
        root.limit_turn = 1;
        root.drinks.push(Drink::new(data!("hold")).unwrap());
        for up in [0, 1] {
            let c = root.add_card(data!({"id":"a","upgradeCount":up}));
            root.pools.deck.push(c);
        }
        let line = |pick| vec![RecordedCommand { action: -2, selects: vec![vec![pick]] },
                               RecordedCommand { action: -1, selects: Vec::new() }];
        let root_sim = to_live_sim(&root).unwrap();
        // Both indices are legal for a caller-controlled Select.
        assert!(Guide::replay(&root_sim, &[-2], line(0)).is_some());
        assert!(Guide::replay(&root_sim, &[-2], line(1)).is_some());
        let _hosted = AutoDeckHoldGuard::set(Some(2));
        // Swapping physically distinct deck cards reverses the deterministic answer.
        let first = Guide::replay(&root_sim, &[-2], line(0)).is_some();
        assert_ne!(Guide::replay(&root_sim, &[-2], line(1)).is_some(), first);
        root.pools.deck.reverse();
        let rev_sim = to_live_sim(&root).unwrap();
        assert_ne!(Guide::replay(&rev_sim, &[-2], line(0)).is_some(), first);
    }

    #[test]
    fn route_tail_reprices_incumbent_and_obeys_public_root() {
        let root = juice_root();
        let pass = RecordedCommand { action: -1, selects: Vec::new() };
        let result = improve_route(&root, &[-1, -2], &[pass], 500, 1, 1, 4, 1, None).unwrap();
        assert_eq!(result.score, 75);
        assert_eq!(result.commands.iter().map(|c| c.action).collect::<Vec<_>>(), [-2, -1]);
        let restricted = improve_route(&root, &[-1], &result.commands, 500, 1, 1, 4, 1, None).unwrap();
        assert_eq!(restricted.score, 0);
        assert_eq!(restricted.commands[0].action, -1);
        assert_eq!(root.drinks[0].uses, 1);
    }
}
