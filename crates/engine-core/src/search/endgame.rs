//! Bounded exact search from a deterministic board with sound 128-bit transposition pruning.
//! Split the public roots, not the clock: every worker has the same deadline. Only a completed
//! forest is a proof.
use super::*;
use crate::sim::{CapturedSelect, EndgameCaptureSelect, NoopObserver, SimCore};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};

type EndgameSim = SimCore<NoopObserver, EndgameCaptureSelect>;

// A saved/restored RNG word is not evidence of a random-free transition:
// even a rejected card can read hidden randomness while computing its cost.
#[inline]
fn random_free(b: &EndgameSim, before: u32) -> bool {
    !b.selector().used_rng && b.rng() == before
}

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

struct Walk {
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
}
/// Soundly prune duplicate legal actions at a single decision node on `SimCore`.
pub(super) fn dedup_equivalent_actions_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(
    b: &SimCore<O, S>,
    actions: &mut Vec<i32>,
) {
    if actions.len() <= 2 { return; }
    let mut keep = 0usize;
    for i in 0..actions.len() {
        let a = actions[i];
        let mut dup = false;
        if a >= 0 {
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

impl Walk {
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
                    let pruned = if let Some(key) = child.exact_tt_key() {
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

pub(super) fn solve_sim<S: crate::sim::SelectDriver>(
    base: &SimCore<NoopObserver, S>,
    deadline: Instant,
    root_filter: Option<&[i32]>,
    threads: usize,
) -> (BestLine, u64, bool) {
    let hosted = AUTO_DECK_HOLD_INIT_LEN.get();
    let root_sim = base.clone_with_selector(EndgameCaptureSelect::new(hosted));
    forest_sim(root_sim, base.unmodeled_len() == 0, Some(deadline), 8_000_000, root_filter, threads, false, hosted)
}

/// Prove a public endgame only when the entire forest is independent of randomness.
/// At most one initial deck card is known; future deck layers and the RNG are hidden.
#[allow(dead_code)]
pub(super) fn solve_public(base: &Engine, deadline: Instant, root_filter: Option<&[i32]>, threads: usize) -> (BestLine, u64, bool) {
    if base.pools.deck.len() > 1 {
        return (BestLine::empty(-1), 0, false);
    }
    forest(base, Some(deadline), 8_000_000, root_filter, threads, true)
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
    forest_sim(root_sim, base.unmodeled_len() == 0, Some(deadline), 8_000_000, root_filter, threads, true, hosted)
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
    if roots.is_empty() { return (BestLine::empty(-1), 0, false); }
    if threads <= 1 {
        let mut w = Walk { deadline, cap, steps: 0, complete: true, public,
            stopped: false, hosted, path: Vec::new(), best: BestLine::empty(-1), menus: Vec::new(), boards: Vec::new(),
            tt: ExactTt::default() };
        let mut picks = Vec::new();
        for &action in &roots {
            w.branch(&root_sim, action, &mut picks);
            if w.stopped { break; }
        }
        let proven = checked && w.complete && !w.best.commands.is_empty();
        return (w.best, w.steps, proven);
    }

    // Parallel work splitting: expand depth 1 (and depth 2 if still fewer than 3*threads tasks)
    // so all 16-24 CPU cores stay busy even when the root only has 3-5 legal actions.
    // Soundly deduplicate equivalent frontier boards so duplicate subtrees are never spawned.
    let mut prep_steps = 0u64;
    let mut prep_complete = true;
    let mut prep_best = BestLine::empty(-1);
    let mut frontier = Vec::with_capacity(roots.len() * 6);
    {
        let mut picks = Vec::new();
        for &a in &roots {
            expand_one(&root_sim, &[], a, &mut picks, deadline, &mut prep_steps, cap, &mut prep_complete, &mut frontier, &mut prep_best, public, hosted);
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
                let rng = task.board.rng();
                prep_complete &= legal_menu_sim(&mut task.board, &mut menu).1;
                if public && !random_free(&task.board, rng) {
                    return (prep_best, prep_steps, false);
                }
                dedup_equivalent_actions_sim(&task.board, &mut menu);
                for &a in &menu {
                    picks.clear();
                    let before = next_layer.len();
                    expand_one(&task.board, &task.prefix, a, &mut picks, deadline, &mut prep_steps, cap, &mut prep_complete, &mut next_layer, &mut prep_best, public, hosted);
                    if public && !prep_complete {
                        return (prep_best, prep_steps, false);
                    }
                    let mut w_idx = before;
                    for r_idx in before..next_layer.len() {
                        let keep = if let Some(key) = next_layer[r_idx].board.exact_tt_key() {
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
        let mut w = Walk { deadline, cap: rem_cap.div_ceil(workers as u64).max(1), steps: 0, complete: true, public,
            stopped: false, hosted, path: Vec::new(), best: BestLine::empty(-1), menus: Vec::new(), boards: Vec::new(),
            tt: ExactTt::default() };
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
