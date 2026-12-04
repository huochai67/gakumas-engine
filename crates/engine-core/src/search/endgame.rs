//! Bounded exact search from a deterministic board. Split the public roots, not the
//! clock: every worker has the same deadline. Only a completed forest is a proof.
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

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
    stopped: bool,
    path: Vec<RecordedCommand>,
    best: BestLine,
    menus: Vec<Vec<i32>>,
    boards: Vec<Engine>,
}
/// Soundly prune duplicate legal actions at a single decision node:
/// two hand cards with identical gameplay state (`Card::is_equivalent_for_play`)
/// or two drinks with identical `(id, uses)` produce isomorphic subtrees.
fn dedup_equivalent_actions(b: &Engine, actions: &mut Vec<i32>) {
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
                } else if self.path.len() == 48 { self.complete = false; }
                else { self.visit(&mut child); }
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
        self.complete &= legal_menu(b, &mut actions).1;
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
    forest(base, Some(deadline), 8_000_000, root_filter, threads)
}

/// Deterministic single-worker DFS. An incomplete forest supplies only a feasible lower bound.
pub(super) fn fixed(base: &Engine, cap: u64, root_filter: Option<&[i32]>) -> (BestLine, u64, bool) {
    forest(base, None, cap, root_filter, 1)
}

struct Task {
    board: Engine,
    prefix: Vec<RecordedCommand>,
}

fn expand_one(parent: &Engine, prefix: &[RecordedCommand], action: i32, picks: &mut Vec<Vec<usize>>,
              deadline: Option<Instant>, steps: &mut u64, cap: u64, complete: &mut bool,
              tasks: &mut Vec<Task>, best: &mut BestLine) {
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
            expand_one(parent, prefix, action, picks, deadline, steps, cap, complete, tasks, best);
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
                    expand_one(parent, prefix, action, picks, deadline, steps, cap, complete, tasks, best);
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

fn forest(base: &Engine, deadline: Option<Instant>, cap: u64, root_filter: Option<&[i32]>, threads: usize)
    -> (BestLine, u64, bool) {
    let mut roots = Vec::new();
    let mut checked = legal_menu(&mut base.clone(), &mut roots).1 && base.unsupported.is_empty();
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
        let mut w = Walk { deadline, cap, steps: 0, complete: true,
            stopped: false, path: Vec::new(), best: BestLine::empty(-1), menus: Vec::new(), boards: Vec::new() };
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
    let mut prep_steps = 0u64;
    let mut prep_complete = true;
    let mut prep_best = BestLine::empty(-1);
    let mut frontier = Vec::with_capacity(roots.len() * 6);
    {
        let _hosted = AutoDeckHoldGuard::set(hosted);
        let _scope = Scope::enter();
        let mut picks = Vec::new();
        for &a in &roots {
            expand_one(base, &[], a, &mut picks, deadline, &mut prep_steps, cap, &mut prep_complete, &mut frontier, &mut prep_best);
        }
        let target_tasks = threads.clamp(2, 32) * 3;
        for _ in 0..2 {
            if !prep_complete || frontier.is_empty() || frontier.len() >= target_tasks { break; }
            let mut next_layer = Vec::with_capacity(frontier.len() * 6);
            let mut menu = Vec::with_capacity(12);
            for mut task in frontier {
                prep_complete &= legal_menu(&mut task.board, &mut menu).1;
                dedup_equivalent_actions(&task.board, &mut menu);
                for &a in &menu {
                    picks.clear();
                    expand_one(&task.board, &task.prefix, a, &mut picks, deadline, &mut prep_steps, cap, &mut prep_complete, &mut next_layer, &mut prep_best);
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
        let mut w = Walk { deadline, cap: rem_cap.div_ceil(workers as u64).max(1), steps: 0, complete: true,
            stopped: false, path: Vec::new(), best: BestLine::empty(-1), menus: Vec::new(), boards: Vec::new() };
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
}
