//! Bounded exact search from a deterministic board with sound 128-bit transposition pruning.
//! Split the public roots, not the clock: every worker has the same deadline. Only a completed
//! forest is a proof.
use super::*;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};

const TT_CAP: usize = 262_144;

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

/// Sound 128-bit structural fingerprint of `Engine` excluding only additive score accumulators
/// (`judge_parameter`, `turn_score`, `score_by_attr`, `boundary_card_score`). Two boards with
/// the same key have identical future legal actions, RNG stream, draws, drinks, stamina,
/// stances, buffs, enchants, and triggers; thus the one with `<= score` (at `>= depth`) is
/// strictly dominated and can be pruned without losing optimality proofs.
pub(super) fn exact_tt_key(b: &Engine) -> Option<(u64, u64)> {
    if b.limit_border > 0
        || b.config.judge_weights.is_some()
        || !b.unsupported.is_empty()
        || !b.x.turn_used_support_cards.is_empty()
        || !b.x.deferred_play_after.is_empty()
        || !b.x.pending_force_plays.is_empty()
        || !b.x.pending_grows.is_empty()
        || !b.x.pending_hand_arrivals.is_empty()
    {
        return None;
    }
    let stance_vals = b.stance_change_count.exact_values()?;
    let (sh1, sh2) = b.statuses.exact_hash()?;
    let (eh1, eh2) = b.enchantments.exact_hash()?;

    #[inline(always)]
    fn mix1(h: u64, v: u64) -> u64 {
        (h ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15)).rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb)
    }
    #[inline(always)]
    fn mix2(h: u64, v: u64) -> u64 {
        (h ^ v.wrapping_add(0x517c_c1b7_2722_0a95)).rotate_left(31).wrapping_mul(0xbf58_476d_1ce4_e5b9)
    }
    let mut h1 = 0x428a_2f98_d728_ae22u64;
    let mut h2 = 0x7137_4491_23ef_65cdu64;
    let mut feed = |v: u64| {
        h1 = mix1(h1, v);
        h2 = mix2(h2, v);
    };
    let pair = |a: i32, c: i32| ((a as u32 as u64) << 32) | (c as u32 as u64);

    feed(pair(b.turn, b.limit_turn));
    feed(pair(b.play_count, b.play_per_turn));
    feed(pair(b.draw_per_turn, b.max_stamina));
    feed(pair(b.stamina, b.block));
    feed(pair(b.full_power_point, b.full_power_point_sum));
    feed(pair(b.total_consume_stamina, b.block_consumption_sum));
    feed(pair(b.review_consumption_sum, b.concentration_consumption_sum));
    feed(pair(b.gimmick_enthusiastic, b.gimmick_zeal));
    feed(pair(b.base_plays_spent, b.rng as i32));
    feed(pair(b.stance.ty, b.stance.step));
    feed(pair(stance_vals[0], stance_vals[1]));
    feed(pair(stance_vals[2], stance_vals[3]));
    feed(pair(stance_vals[4], stance_vals[5]));
    feed(pair(b.parameter.vocal, b.parameter.dance));
    feed(pair(b.parameter.visual, b.played.len() as i32));
    feed(pair(b.x.gimmick_aggressive, b.x.full_power_payout_additive_paid_turn.unwrap_or(i32::MIN)));
    feed(
        (b.x.full_power_payout_additive_paid as u64)
            | ((b.x.turn_start_stance_transition as u64) << 1)
            | ((b.x.turn_start_limit_turn.unwrap_or(i32::MIN) as u32 as u64) << 32),
    );
    if let Some(last_c) = b.x.last_played_card {
        feed(b.card(last_c).exact_gameplay_hash()? ^ 0x1111_2222_3333_4444);
    } else {
        feed(0);
    }
    for &done in &b.x.gimmick_done { feed(u64::from(done)); }
    for &fired in &b.x.gimmick_turn_fired { feed(u64::from(fired) ^ 0x200); }
    for &uses in &b.x.gimmick_uses { feed(uses.unwrap_or(i32::MIN) as u32 as u64); }

    feed(b.drinks.len() as u64);
    for d in &b.drinks {
        feed(d.id_hash() ^ ((d.uses as u32 as u64) << 1));
    }

    let has_bound_card = b.enchantments.iter().any(|e| !e.is_null() && e.rule().card.is_some());
    let pools = [
        &b.pools.hand,
        &b.pools.deck,
        &b.pools.grave,
        &b.pools.lost,
        &b.pools.hold,
    ];
    for (pi, pool) in pools.iter().enumerate() {
        feed(((pi as u64) << 32) | (pool.len() as u64));
        for &cid in *pool {
            let ch = b.card(cid).exact_gameplay_hash()?;
            if has_bound_card {
                feed(ch ^ ((cid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            } else {
                feed(ch);
            }
        }
    }
    feed(b.future_deck.len() as u64);
    for fd in &b.future_deck {
        feed(fd.len() as u64 ^ 0x7777);
        for &cid in fd {
            feed(b.card(cid).exact_gameplay_hash()?);
        }
    }

    feed(sh1); feed(sh2);
    feed(eh1); feed(eh2);

    feed(b.scheduled.len() as u64 ^ 0x9999);
    for sc in &b.scheduled {
        feed(sc.exact_hash()?);
    }
    Some((h1, h2))
}

// Capture the first unresolved Select directly from the engine, before serializing
// card faces. A forced hosted hold and a caller-controlled prompt can occur in the
// *same* command; sample neither. Outside a tail search the normal error is unchanged.
enum Prompt { Off, Armed, Menu(usize, usize, usize), Fixed(Vec<usize>) }
thread_local! { static REQUEST: RefCell<Prompt> = const { RefCell::new(Prompt::Off) }; }
struct Scope(Prompt);
impl Scope { fn enter() -> Self { Self(REQUEST.replace(Prompt::Armed)) } }
impl Drop for Scope { fn drop(&mut self) { REQUEST.replace(std::mem::replace(&mut self.0, Prompt::Off)); } }

pub(crate) fn capture(e: &Engine, candidates: &[C], min: i32, max: i32, effect: &Cell) -> bool {
    REQUEST.with_borrow_mut(|p| {
        if !matches!(p, Prompt::Armed) { return false; }
        let hi = (max.max(0) as usize).min(candidates.len());
        let lo = (min.max(0) as usize).min(hi);
        *p = if let Some(len) = AUTO_DECK_HOLD_INIT_LEN.get().filter(|_| is_deck_hold_select(e, effect)) {
            Prompt::Fixed(pick_online_auto_deck_hold(e, candidates, lo, hi, len))
        } else { Prompt::Menu(candidates.len(), lo, hi) };
        true
    })
}

struct Walk {
    deadline: Option<Instant>,
    cap: u64,
    steps: u64,
    complete: bool,
    public: bool,
    stopped: bool,
    path: Vec<RecordedCommand>,
    best: BestLine,
    menus: Vec<Vec<i32>>,
    boards: Vec<Engine>,
    tt: ExactTt,
}
/// Soundly prune duplicate legal actions at a single decision node:
/// two hand cards with identical gameplay state (`Card::is_equivalent_for_play`)
/// or two drinks with identical `(id, uses)` produce isomorphic subtrees.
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

impl Walk {
    fn branch(&mut self, parent: &Engine, action: i32, picks: &mut Vec<Vec<usize>>) {
        if self.stopped { return; }
        if self.steps >= self.cap || self.deadline.is_some_and(|d| Instant::now() >= d) {
            self.complete = false; self.stopped = true; return;
        }
        if picks.len() > 4 { self.complete = false; return; }
        self.steps += 1;
        let mut child = self.boards.pop().map_or_else(
            || parent.clone(),
            |mut b| {
                b.clone_from(parent);
                b
            },
        );
        child.select_live = false;
        let result = child.step_with_selects(action, picks.clone());
        if self.public && !random_free(&child, parent.rng) {
            self.complete = false;
            self.stopped = true;
            self.boards.push(child);
            return;
        }
        match (result, REQUEST.replace(Prompt::Armed)) {
            (Ok(()), Prompt::Armed) => {
                if child.unsupported.len() != parent.unsupported.len() {
                    self.complete = false;
                    self.boards.push(child);
                    return;
                }
                self.path.push(RecordedCommand { action, selects: std::mem::take(picks) });
                if child.is_finished() {
                    let rank = LineRank::of(&child);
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
                    let pruned = if let Some(key) = exact_tt_key(&child) {
                        if let Some(&(prev_sc, prev_depth)) = self.tt.get(&key) {
                            if prev_sc >= sc && prev_depth <= depth {
                                true
                            } else {
                                if sc > prev_sc || (sc == prev_sc && depth < prev_depth) {
                                    self.tt.insert(key, (sc, depth));
                                }
                                false
                            }
                        } else {
                            if self.tt.len() < TT_CAP {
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
            (Err(_), Prompt::Fixed(pick)) => {
                self.boards.push(child);
                picks.push(pick); self.branch(parent, action, picks); picks.pop();
            }
            (Err(_), Prompt::Menu(n, lo, hi)) => {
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
    fn visit(&mut self, b: &mut Engine) {
        let depth = self.path.len() - 1;
        if self.menus.len() <= depth { self.menus.resize_with(depth + 1, Vec::new); }
        let mut actions = std::mem::take(&mut self.menus[depth]);
        let rng = b.rng;
        self.complete &= legal_menu(b, &mut actions).1;
        if self.public && !random_free(b, rng) {
            self.complete = false;
            self.stopped = true;
            self.menus[depth] = actions;
            return;
        }
        dedup_equivalent_actions(b, &mut actions);
        let mut picks = Vec::new();
        for &a in &actions {
            self.branch(b, a, &mut picks);
            if self.stopped { break; }
        }
        self.menus[depth] = actions;
    }
}

pub(super) fn solve(base: &Engine, deadline: Instant, root_filter: Option<&[i32]>, threads: usize) -> (BestLine, u64, bool) {
    forest(base, Some(deadline), 8_000_000, root_filter, threads, false)
}

// Audit the transitions actually explored, including legal-menu probes. This catches
// later recycling, random searches/creation and support upgrades without scanning
// every master effect. The RNG comparison also covers support rolls, which are
// deliberately excluded from DECK_AUDIT_RNG.
fn random_free(b: &Engine, rng: u32) -> bool {
    b.deck_audit_flags() & crate::DECK_AUDIT_RNG == 0 && b.rng == rng
}

/// Prove a public endgame only when the entire forest is independent of randomness.
/// At most one initial deck card is known; future deck layers and the RNG are hidden.
pub(super) fn solve_public(base: &Engine, deadline: Instant, root_filter: Option<&[i32]>, threads: usize) -> (BestLine, u64, bool) {
    if base.pools.deck.len() > 1 {
        return (BestLine::empty(-1), 0, false);
    }
    let mut public = base.clone();
    public.future_deck.clear();
    public.rng = 1;
    public.clear_deck_audit();
    forest(&public, Some(deadline), 8_000_000, root_filter, threads, true)
}

/// Deterministic single-worker DFS. An incomplete forest supplies only a feasible lower bound.
#[cfg(test)]
pub(super) fn fixed(base: &Engine, cap: u64, root_filter: Option<&[i32]>) -> (BestLine, u64, bool) {
    forest(base, None, cap, root_filter, 1, false)
}

/// Bounded single-worker DFS honoring both a step cap and a wall-clock deadline.
pub(super) fn fixed_before(base: &Engine, cap: u64, deadline: Instant, root_filter: Option<&[i32]>) -> (BestLine, u64, bool) {
    forest(base, Some(deadline), cap, root_filter, 1, false)
}

struct Task {
    board: Engine,
    prefix: Vec<RecordedCommand>,
}

fn expand_one(parent: &Engine, prefix: &[RecordedCommand], action: i32, picks: &mut Vec<Vec<usize>>,
              deadline: Option<Instant>, steps: &mut u64, cap: u64, complete: &mut bool,
              tasks: &mut Vec<Task>, best: &mut BestLine, public: bool) {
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
    child.select_live = false;
    let result = child.step_with_selects(action, picks.clone());
    if public && !random_free(&child, parent.rng) {
        *complete = false;
        return;
    }
    match (result, REQUEST.replace(Prompt::Armed)) {
        (Ok(()), Prompt::Armed) => {
            if child.unsupported.len() != parent.unsupported.len() {
                *complete = false;
                return;
            }
            let mut path = Vec::with_capacity(prefix.len() + 1);
            path.extend_from_slice(prefix);
            path.push(RecordedCommand { action, selects: picks.clone() });
            if child.is_finished() {
                let rank = LineRank::of(&child);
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
        (Err(_), Prompt::Fixed(pick)) => {
            picks.push(pick);
            expand_one(parent, prefix, action, picks, deadline, steps, cap, complete, tasks, best, public);
            picks.pop();
        }
        (Err(_), Prompt::Menu(n, lo, hi)) => {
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
                    expand_one(parent, prefix, action, picks, deadline, steps, cap, complete, tasks, best, public);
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
    let mut roots = Vec::new();
    let mut probe = base.clone();
    let mut checked = legal_menu(&mut probe, &mut roots).1 && base.unsupported.is_empty();
    if public && !random_free(&probe, base.rng) {
        return (BestLine::empty(-1), 0, false);
    }
    drop(probe);
    if let Some(public) = root_filter {
        checked &= public.iter().all(|a| roots.contains(a));
        roots.retain(|a| public.contains(a));
    }
    dedup_equivalent_actions(base, &mut roots);
    if roots.is_empty() { return (BestLine::empty(-1), 0, false); }
    let hosted = AUTO_DECK_HOLD_INIT_LEN.get();
    if threads <= 1 {
        let _hosted = AutoDeckHoldGuard::set(hosted);
        let _scope = Scope::enter();
        let mut w = Walk { deadline, cap, steps: 0, complete: true, public,
            stopped: false, path: Vec::new(), best: BestLine::empty(-1), menus: Vec::new(), boards: Vec::new(),
            tt: ExactTt::default() };
        let mut picks = Vec::new();
        for &action in &roots {
            w.branch(base, action, &mut picks);
            if w.stopped { break; }
        }
        let proven = checked && w.complete && !w.best.commands.is_empty();
        return (w.best, w.steps, proven);
    }

    // Parallel work splitting: expand depth 1 (and depth 2 if still fewer than 2*threads tasks)
    // so all 16-24 CPU cores stay busy even when the root only has 3-5 legal actions.
    // Soundly deduplicate equivalent frontier boards so duplicate subtrees are never spawned.
    let mut prep_steps = 0u64;
    let mut prep_complete = true;
    let mut prep_best = BestLine::empty(-1);
    let mut frontier = Vec::with_capacity(roots.len() * 6);
    {
        let _hosted = AutoDeckHoldGuard::set(hosted);
        let _scope = Scope::enter();
        let mut picks = Vec::new();
        for &a in &roots {
            expand_one(base, &[], a, &mut picks, deadline, &mut prep_steps, cap, &mut prep_complete, &mut frontier, &mut prep_best, public);
            if public && !prep_complete {
                return (prep_best, prep_steps, false);
            }
        }
        let target_tasks = threads.clamp(2, 32) * 3;
        for _ in 0..2 {
            if !prep_complete || frontier.is_empty() || frontier.len() >= target_tasks { break; }
            let mut next_layer = Vec::with_capacity(frontier.len() * 6);
            let mut layer_tt: ExactTt = ExactTt::default();
            let mut menu = Vec::with_capacity(12);
            for mut task in frontier {
                let rng = task.board.rng;
                prep_complete &= legal_menu(&mut task.board, &mut menu).1;
                if public && !random_free(&task.board, rng) {
                    return (prep_best, prep_steps, false);
                }
                dedup_equivalent_actions(&task.board, &mut menu);
                for &a in &menu {
                    picks.clear();
                    let before = next_layer.len();
                    expand_one(&task.board, &task.prefix, a, &mut picks, deadline, &mut prep_steps, cap, &mut prep_complete, &mut next_layer, &mut prep_best, public);
                    if public && !prep_complete {
                        return (prep_best, prep_steps, false);
                    }
                    let mut w_idx = before;
                    for r_idx in before..next_layer.len() {
                        let keep = if let Some(key) = exact_tt_key(&next_layer[r_idx].board) {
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
    let rem_cap = cap.saturating_sub(prep_steps);
    let next = AtomicUsize::new(0);
    let run = || {
        let _hosted = AutoDeckHoldGuard::set(hosted);
        let _scope = Scope::enter();
        let mut w = Walk { deadline, cap: rem_cap.div_ceil(workers as u64).max(1), steps: 0, complete: true, public,
            stopped: false, path: Vec::new(), best: BestLine::empty(-1), menus: Vec::new(), boards: Vec::new(),
            tt: ExactTt::default() };
        while !w.stopped {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            let Some(task) = frontier.get(idx) else { break; };
            w.path.clear();
            w.path.extend_from_slice(&task.prefix);
            let mut b = task.board.detach_for_thread();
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
    }
}
