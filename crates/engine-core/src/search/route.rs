//! Executable routes for Open-GNRPA. Checkpoints are private to one search/root.
use super::*;

pub(super) mod anytime;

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
    ((u64::from(sample_u32(rng)) * n as u64) >> 32) as usize
}

const GUIDE_PICK_BIAS: f32 = 2.8;

struct Guide {
    // before[i] and commands[i] refer to the same decision, including repeated plays in a turn.
    before: Vec<LiveSim>,
    commands: Vec<RecordedCommand>,
    rank: LineRank,
}

impl Guide {
    fn follow(root: &LiveSim, commands: &[RecordedCommand], mut checkpoint: impl FnMut(&StrictSim)) -> Option<LineRank> {
        Self::follow_while(root, commands, |b| { checkpoint(b); true })
    }

    fn follow_while(root: &LiveSim, commands: &[RecordedCommand], mut admit: impl FnMut(&StrictSim) -> bool) -> Option<LineRank> {
        let mut selector = ExplicitQueueSelect::default();
        selector.auto_deck_hold_init_len = AUTO_DECK_HOLD_INIT_LEN.get();
        selector.verify_hosted_hold = selector.auto_deck_hold_init_len.is_some();
        let mut b = root.clone_with_selector(selector);
        for c in commands {
            if b.is_finished() || !b.can_play_action(c.action) || !admit(&b) {
                return None;
            }
            b.step_with_selects(c.action, c.selects.clone()).ok()?;
        }
        if !b.is_finished() || b.unmodeled_len() != root.unmodeled_len() {
            return None;
        }
        let rank = LineRank::of_sim(&b);
        (rank != LineRank::MIN).then_some(rank)
    }

    fn replay(root: &LiveSim, legal: &[i32], commands: Vec<RecordedCommand>) -> Option<Self> {
        if !legal.contains(&commands.first()?.action) { return None; }
        let mut before = Vec::with_capacity(commands.len());
        let rank = Self::follow(root, &commands, |b| before.push(b.clone_with_selector(live_selector(false))))?;
        Some(Self { before, commands, rank })
    }

    // The unchanged prefix and its checkpoint were already verified on this root.
    // Re-execute only the new suffix with strict Selects; reject a mismatched price.
    fn verify_suffix(&self, pivot: usize, legal: &[i32], suffix: &[RecordedCommand], rank: LineRank,
                     before: &mut Vec<LiveSim>) -> Option<()> {
        if pivot == 0 && !legal.contains(&suffix.first()?.action) { return None; }
        let actual = Self::follow(&self.before[pivot], suffix, |b| {
            before.push(b.clone_with_selector(live_selector(false)));
        })?;
        (actual == rank).then_some(())
    }

    fn splice(&self, pivot: usize, legal: &[i32], suffix: &mut Vec<RecordedCommand>, rank: LineRank) -> Option<Self> {
        let n = pivot + suffix.len();
        let mut before = Vec::with_capacity(n);
        before.extend_from_slice(&self.before[..pivot]);
        self.verify_suffix(pivot, legal, suffix, rank, &mut before)?;
        let mut commands = Vec::with_capacity(n);
        commands.extend_from_slice(&self.commands[..pivot]);
        commands.append(suffix);
        Some(Self { before, commands, rank })
    }

    // The old slot is meaningless after a deviation. Try the same physical card first, then
    // a matching skill (possibly another copy). Newly generated handles may denote other cards.
    fn rebind(&self, i: usize, b: &mut LiveSim) -> Option<i32> {
        let a = self.commands[i].action;
        if a < 0 { return b.can_play_action(a).then_some(a); }
        let old = &self.before[i];
        let (cid, wanted_hash, wanted_up, _, _) = old.hand_card_info(a as usize)?;
        let hn = b.hand_len();
        for slot in 0..hn {
            if let Some((c, id_hash, _, _, _)) = b.hand_card_info(slot) {
                if c == cid && id_hash == wanted_hash && b.can_play_action(slot as i32) {
                    return Some(slot as i32);
                }
            }
        }
        for slot in 0..hn {
            if let Some((_, id_hash, up, _, _)) = b.hand_card_info(slot) {
                if id_hash == wanted_hash && up == wanted_up && b.can_play_action(slot as i32) {
                    return Some(slot as i32);
                }
            }
        }
        None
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
fn repair_bounded(g: &Guide, pivot: usize, window: usize, first: Option<i32>, root_legal: &[i32], rng: &mut u32,
                  scratch: &mut FastPlayoutScratch, suffix: &mut Vec<RecordedCommand>, deadline: Instant, stats: &mut SearchStats) -> Option<LineRank> {
    let len = g.commands.len();
    // Repair and nested sampling are sequential on the same lane. Reset
    // just the active state; do not move a full board in and out of TLS.
    let b = &mut scratch.work;
    let actions = &mut scratch.actions;
    b.reset_state_from(&g.before[pivot]);
    b.selector = live_selector(true);
    let mut cursor = pivot;
    suffix.clear();
    while !b.is_finished() {
        if suffix.len() % 8 == 0 && Instant::now() >= deadline { return None; }
        let turn = b.turn();
        while cursor < len && g.before[cursor].turn() < turn { cursor += 1; }
        let guided = if suffix.len() >= window {
            (cursor..len).take_while(|&i| g.before[i].turn() == turn)
                .find_map(|i| g.rebind(i, b).map(|a| (i, a)))
        } else { None };
        let (a, hint) = if let Some((i, a)) = guided {
            cursor = i + 1;
            (a, g.commands[i].selects.as_slice())
        } else if let Some(a) = first.filter(|_| suffix.is_empty()) {
            if a == g.commands[pivot].action { cursor += 1; }
            (a, &[][..])
        } else {
            legal_actions_into_sim(b, actions);
            if pivot == 0 && suffix.is_empty() { actions.retain(|a| root_legal.contains(a)); }
            if actions.is_empty() { return None; }
            if suffix.is_empty() && g.commands[pivot].selects.is_empty() {
                actions.retain(|&a| a != g.commands[pivot].action);
                if actions.is_empty() { return None; }
            }
            let a = explore(b, actions, rng);
            if cursor < len && g.before[cursor].turn() == b.turn() && g.rebind(cursor, b) == Some(a) { cursor += 1; }
            (a, &[][..])
        };
        if !hint.is_empty() {
            PICKS.with_borrow_mut(|p| p.hint.extend_from_slice(hint));
        }
        stats.steps += 1;
        let ok = matches!(b.step(a), Ok(()) | Err(crate::sim::FastErr::ScoreLimit));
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
    (b.unmodeled_len() == g.before[pivot].unmodeled_len()).then(|| LineRank::of_sim(b))
}

// The optional model proposes a single complete line, never a terminal price.
// The same strict replay as any other incumbent decides whether it can compete.
fn teacher(base: &crate::sim::FastEngine, g: &NnGuidance<'_>, seed: u32, until: Instant) -> Option<Vec<RecordedCommand>> {
    PICKS.with_borrow_mut(|p| {
        p.rng = seed;
        p.actual.clear();
        p.hint.clear();
    });
    let mut b = base.clone_with_selector(live_selector(true));
    let mut actions = Vec::with_capacity(12);
    let mut commands = Vec::with_capacity(40);
    let mut ws = crate::nn::PolicyWorkspace::default();
    while !b.is_finished() {
        if Instant::now() >= until || !legal_menu_sim(&mut b, &mut actions).1 { return None; }
        let mut chosen = *actions.first()?;
        if actions.len() > 1 {
            let bids = g.net.action_scores_sim(g.vocab, &mut b, &actions, g.val_weight, g.pol_weight, &mut ws);
            if bids.iter().any(|v| !v.is_finite()) { return None; }
            let mut best = 0;
            for i in 1..bids.len() {
                if bids[i] > bids[best] { best = i; }
            }
            chosen = actions[best];
        }
        b.step(chosen).ok()?;
        if b.unmodeled_len() != base.unmodeled_len() { return None; }
        let selects = if b.selector.select_fired {
            b.selector.select_fired = false;
            PICKS.with_borrow_mut(|p| std::mem::take(&mut p.actual))
        } else { Vec::new() };
        commands.push(RecordedCommand { action: chosen, selects });
    }
    Some(commands)
}

/// Solve an unrestricted opening, optionally warming Open-GNRPA with a GKNet route.
pub fn solve_opening(base: &mut Engine, budget_ms: u64, threads: usize, level: u8, inner: usize,
                     search_seed: u32, nn: Option<&NnGuidance<'_>>) -> Option<RouteResult> {
    let opts = SolveOptions {
        budget_ms, threads, level, inner_iter: inner, seed: search_seed, objective: SearchObjective::MaxScore,
    };
    solve(base, opts, None, Vec::new(), nn, None, None)
}

pub(super) fn solve(
    base: &Engine,
    opts: SolveOptions,
    legal: Option<&[i32]>,
    mut incumbent: Vec<RecordedCommand>,
    nn: Option<&NnGuidance<'_>>,
    agreement: Option<&anytime::Agreement>,
    outer_deadline: Option<Instant>,
) -> Option<RouteResult> {
    if base.is_finished() || !base.unsupported.is_empty() || (opts.budget_ms == 0 && incumbent.is_empty()) {
        return None;
    }
    let start = Instant::now();
    let slice = start + Duration::from_millis(opts.budget_ms);
    let deadline = outer_deadline.map_or(slice, |limit| limit.min(slice));
    if start >= deadline && incumbent.is_empty() { return None; }
    let root = crate::sim::FastEngine::try_from_engine(base)?;
    if let Some(g) = nn {
        let until = start + deadline.saturating_duration_since(start) / 4;
        incumbent = teacher(&root, g, opts.seed, until).unwrap_or_default();
    }
    let (line, stats, exhaustive) = search_open_sim(&root, opts, legal, incumbent, start, deadline, agreement).ok()?;
    if line.commands.is_empty() { return None; }
    Some(RouteResult {
        commands: line.commands,
        score: line.rank.score,
        rollouts: stats.rollouts + u64::from(nn.is_some()),
        exhaustive,
    })
}

/// Validate the complete suffix without search or checkpoint allocation. Root UI
/// legality is checked by the caller; this checks native legality and every Select.
pub fn replay_route_score(base: &Engine, commands: &[RecordedCommand], online_auto_deck_hold: Option<usize>) -> Option<i32> {
    if commands.is_empty() || !base.unsupported.is_empty() { return None; }
    let root_sim = to_live_sim(base)?;
    let _hold = AutoDeckHoldGuard::set(online_auto_deck_hold);
    Guide::follow(&root_sim, commands, |_| ()).map(|r| r.score)
}

/// Price at most one complete route. A cutoff before, during or after replay is not a quote.
pub fn replay_route_score_before(base: &Engine, commands: &[RecordedCommand], online_auto_deck_hold: Option<usize>,
                                 deadline: Instant) -> Option<i32> {
    if Instant::now() >= deadline || commands.is_empty() || !base.unsupported.is_empty() { return None; }
    let root_sim = to_live_sim(base)?;
    let _hold = AutoDeckHoldGuard::set(online_auto_deck_hold);
    let rank = Guide::follow_while(&root_sim, commands, |_| Instant::now() < deadline)?;
    (Instant::now() < deadline).then_some(rank.score)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let opts = SolveOptions { budget_ms: 0, threads: 3, ..Default::default() };
        let warm = |root: &Engine, pick| solve_open_route(root, opts, &[-2], line(pick), Some(2));
        // Swapping physically distinct deck cards reverses the deterministic answer.
        let first = warm(&root, 0).is_some();
        assert_ne!(warm(&root, 1).is_some(), first);
        root.pools.deck.reverse();
        assert_ne!(warm(&root, 0).is_some(), first);
        let valid = usize::from(first);
        let result = warm(&root, valid).unwrap();
        assert_eq!((result.rollouts, result.exhaustive), (0, false));
        assert_eq!(replay_route_score(&root, &result.commands, Some(2)), Some(result.score));
        assert!(replay_route_score_before(&root, &result.commands, Some(2), Instant::now()).is_none());
        assert!(replay_route_score(&root, &line(1 - valid), Some(2)).is_none());
        assert!(replay_route_score(&root, &line(1 - valid), None).is_some());
        // Even a large nominal slice cannot restart search past the session cutoff.
        let timed = SolveOptions { budget_ms: 500, ..opts };
        let expired = Instant::now();
        assert!(solve_rolling_route(&root, timed, &[-2], Vec::new(), Some(2), expired).is_none());
        let (cached, paused) = solve_rolling_route(&root, timed, &[-2], line(valid), Some(2), expired).unwrap();
        assert!(cached.commands == result.commands);
        assert_eq!((cached.rollouts, cached.exhaustive, paused), (0, false, false));
    }

    #[test]
    fn opening_saves_the_burst_drink_for_the_finisher() {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"mult","produceDrinkEffectIds":["m1"]}]);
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
        let first = root.add_card(data!({"id":"c_buff"}));
        let second = root.add_card(data!({"id":"c_buff"}));
        let hit = root.add_card(data!({"id":"c_hit"}));
        root.pools.hand.push(first);
        root.pools.deck = vec![second, hit];

        let result = solve_opening(&mut root, 500, 1, 2, 16, 42, None).unwrap();
        assert!(result.score >= 210); // 3 * (30 + 20 + 20)
        assert_eq!(result.commands[0].action, 0);
        assert_eq!(replay_route_score(&root, &result.commands, None), Some(result.score));
    }

    #[test]
    fn route_tail_reprices_incumbent_and_obeys_public_root() {
        let root = score_drink_test_root();
        let opts = SolveOptions { budget_ms: 500, ..Default::default() };
        let pass = RecordedCommand { action: -1, selects: Vec::new() };
        let result = solve_open_route(&root, opts, &[-1, -2], vec![pass], None).unwrap();
        assert!(result.exhaustive);
        assert_eq!(result.score, 75);
        assert_eq!(result.commands.iter().map(|c| c.action).collect::<Vec<_>>(), [-2, -1]);
        assert!(solve_open_route(&root, opts, &[], Vec::new(), None).is_none());
        let restricted = solve_open_route(&root, opts, &[-1], result.commands, None).unwrap();
        assert_eq!(restricted.score, 0);
        assert_eq!(restricted.commands[0].action, -1);
        assert_eq!(root.drinks[0].uses, 1);
    }
}
