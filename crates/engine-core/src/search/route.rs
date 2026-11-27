//! Receding-horizon search on a deterministic board. An incumbent is a sequence of executable
//! commands, not an estimate of future value. Checkpoints are private to one search/root.
use super::*;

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

pub(super) fn clear_and_take_fixed_selects(clear_only: bool) -> Vec<Vec<usize>> {
    PICKS.with_borrow_mut(|p| {
        p.hint.clear();
        if clear_only {
            p.actual.clear();
            Vec::new()
        } else {
            std::mem::take(&mut p.actual)
        }
    })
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

struct Guide {
    // before[i] and commands[i] refer to the same decision, including repeated plays in a turn.
    before: Vec<Engine>,
    commands: Vec<RecordedCommand>,
    rank: LineRank,
}

fn playable(b: &mut Engine, a: i32) -> bool {
    match a {
        -1 => true,
        n if n < -1 => b.drinks.get((-2_i64 - i64::from(n)) as usize).is_some_and(|d| d.uses > 0),
        n => (n as usize) < b.pools.hand.len() && b.can_play_card(n as usize).unwrap_or(false),
    }
}

impl Guide {
    fn replay(root: &Engine, legal: &[i32], commands: Vec<RecordedCommand>) -> Option<Self> {
        if !legal.contains(&commands.first()?.action) { return None; }
        let mut b = root.clone();
        b.select_live = false;
        let mut before = Vec::with_capacity(commands.len());
        for c in &commands {
            if b.is_finished() || !playable(&mut b, c.action) { return None; }
            before.push(b.clone());
            b.step_with_selects(c.action, c.selects.clone()).ok()?;
        }
        b.is_finished().then(|| Self { before, commands, rank: LineRank::of(&b) })
    }

    /// A bias, not a forced sequence. Codes include turn, stance and play ordinal, so
    /// warm GNRPA can deviate yet still rediscover reachable parts of a long combo.
    fn prior(&self) -> PolicyMap {
        self.before.iter().zip(&self.commands)
            .map(|(b, c)| (move_code(b, c.action), 2.8)).collect()
    }

    // The old slot is meaningless after a deviation. Try the same physical card first, then
    // a matching skill (possibly another copy). Newly generated handles may denote other cards.
    fn rebind(&self, i: usize, b: &mut Engine) -> Option<i32> {
        let a = self.commands[i].action;
        if a < 0 { return playable(b, a).then_some(a); }
        let old = &self.before[i];
        let cid = old.pools.hand[a as usize];
        let wanted = old.card(cid);
        if let Some(slot) = b.pools.hand.iter().position(|&c| c == cid && b.card(c).id() == wanted.id()) {
            if playable(b, slot as i32) { return Some(slot as i32); }
        }
        for slot in 0..b.pools.hand.len() {
            let card = b.card(b.pools.hand[slot]);
            if card.id() == wanted.id() && card.upgrade_count() == wanted.upgrade_count() && playable(b, slot as i32) {
                return Some(slot as i32);
            }
        }
        None
    }
}

// Used when the guide cannot be followed or inside the mutation window. Only integer weights;
// no policy-map allocations and no softmax for the thousands of unchanged suffix decisions.
fn explore(b: &Engine, actions: &[i32], rng: &mut u32) -> i32 {
    let has_card = actions.iter().any(|&a| a >= 0);
    let weight = |a| {
        let bias = move_bias(b, a, has_card);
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

fn perturb(g: &Guide, root_legal: &[i32], rng: &mut u32, actions: &mut Vec<i32>, suffix: &mut Vec<RecordedCommand>) -> Option<(usize, LineRank)> {
    let len = g.commands.len();
    let pivot = match index(rng, 5) {
        0 => 0, 1 => index(rng, len.div_ceil(2)), _ => index(rng, len),
    };
    let window = [1, 1, 1, 2, 2, 3, 5, 8][index(rng, 8)];
    let mut b = g.before[pivot].clone();
    b.select_live = true;
    let mut cursor = pivot;
    suffix.clear();
    while !b.is_finished() && pivot + suffix.len() < 120 {
        while cursor < len && g.before[cursor].turn < b.turn { cursor += 1; }
        let turn = b.turn;
        let guided = if suffix.len() >= window {
            (cursor..len).take_while(|&i| g.before[i].turn == turn)
                .find_map(|i| g.rebind(i, &mut b).map(|a| (i, a)))
        } else { None };
        let (a, hint) = if let Some((i, a)) = guided {
            cursor = i + 1;
            (a, g.commands[i].selects.as_slice())
        } else {
            legal_actions_into(&mut b, actions);
            if pivot == 0 && suffix.is_empty() { actions.retain(|a| root_legal.contains(a)); }
            if actions.is_empty() { return None; }
            if suffix.is_empty() && g.commands[pivot].selects.is_empty() {
                // No alternative command or Select at this checkpoint: don't replay an identical line.
                actions.retain(|&a| a != g.commands[pivot].action);
                if actions.is_empty() { return None; }
            }
            let a = explore(&b, actions, rng);
            if cursor < len && g.before[cursor].turn == b.turn && g.rebind(cursor, &mut b) == Some(a) { cursor += 1; }
            (a, &[][..])
        };
        if !hint.is_empty() {
            PICKS.with_borrow_mut(|p| p.hint.extend_from_slice(hint));
        }
        let ok = b.step(a).is_ok();
        let selects = if b.select_fired || !hint.is_empty() {
            b.select_fired = false;
            PICKS.with_borrow_mut(|p| { p.hint.clear(); std::mem::take(&mut p.actual) })
        } else { Vec::new() };
        if !ok { return None; }
        suffix.push(RecordedCommand { action: a, selects });
    }
    b.is_finished().then(|| (pivot, LineRank::of(&b)))
}

// A few inexpensive teacher trajectories seed the search. Never rank two lines by NN
// value: even a greedy teacher has to finish and replay under the actual simulator.
fn teacher(base: &Engine, legal: &[i32], g: &NnGuidance<'_>, rng: &mut u32, noisy: bool, until: Instant) -> Option<Guide> {
    let mut b = base.clone();
    b.select_live = true;
    let mut actions = Vec::with_capacity(12);
    let mut commands = Vec::with_capacity(40);
    while !b.is_finished() && commands.len() < 120 && Instant::now() < until {
        legal_actions_into(&mut b, &mut actions);
        if commands.is_empty() { actions.retain(|a| legal.contains(a)); }
        let mut chosen = *actions.first()?;
        if actions.len() > 1 {
            let st = g.vocab.extract_state(&mut b, Some(&actions));
            let (logits, adv, _) = g.net.forward_v2(&st);
            let mut best = f32::NEG_INFINITY;
            let mut runner_up = (chosen, f32::NEG_INFINITY);
            for (i, &a) in actions.iter().enumerate() {
                let v = if g.net.has_adv_head { adv[i] + 0.1 * logits[i] } else { logits[i] };
                if v > best {
                    runner_up = (chosen, best);
                    (chosen, best) = (a, v);
                } else if v > runner_up.1 { runner_up = (a, v); }
            }
            if noisy && index(rng, 6) == 0 { chosen = runner_up.0; }
        }
        let ok = b.step(chosen).is_ok();
        let selects = if b.select_fired {
            b.select_fired = false;
            PICKS.with_borrow_mut(|p| std::mem::take(&mut p.actual))
        } else { Vec::new() };
        if !ok { return None; }
        commands.push(RecordedCommand { action: chosen, selects });
    }
    if b.is_finished() { Guide::replay(base, legal, commands) } else { None }
}

/// Fixed, explicitly supplied opening. Unlike a public root mask, the whole
/// native legal menu is available; do not infer, shuffle or replace the board.
pub fn solve_opening(base: &mut Engine, budget_ms: u64, threads: usize, level: u8, inner: usize,
                     search_seed: u32, nn: Option<&NnGuidance<'_>>) -> Option<RouteResult> {
    if base.is_finished() || !base.unsupported.is_empty() || budget_ms == 0 { return None; }
    let mut legal = Vec::with_capacity(base.pools.hand.len() + base.drinks.len() + 1);
    legal_actions_into(base, &mut legal);
    improve_route(base, &legal, &[], budget_ms, threads, level, inner, search_seed, nn)
}

/// Fast single-thread evaluation of one forced root action on one world:
/// 1) Steps the forced root action ONCE (resolving any root `SELECT_REQUIRED` non-adaptively
///    so hidden-deck selects like `DeckGrave -> Hold` cannot be clairvoyantly cherry-picked).
/// 2) Seeds from a GKNet teacher trajectory (~2ms) to get a warm `PolicyMap` prior, then runs
///    GNRPA (`level=1` on tight slices) from that warm prior so complex multi-play turns are
///    properly valued instead of being starved by random level-2 rollouts.
pub(super) fn eval_action_fast(
    world: &Engine,
    forced_action: i32,
    nn: &NnGuidance<'_>,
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
    // Step the forced root action once. If it triggers SELECT_REQUIRED (e.g. DeckGrave Hold),
    // `select_live = true` with `LIVE_SELECT = None` resolves it via one fair uniform draw
    // (`route::select`) without letting NRPA adapt to cherry-pick hidden deck cards.
    let mut child = world.clone();
    child.select_live = true;
    if child.step(forced_action).is_err() {
        return None;
    }
    child.select_live = false;
    if child.is_finished() {
        return Some((child.score_of(), 1, 1));
    }

    let mut legal = Vec::with_capacity(12);
    legal_actions_into(&mut child, &mut legal);
    let mut best_score = i32::MIN;
    let mut rollouts = 0u64;
    let mut steps = 1u64;
    let mut warm: Option<PolicyMap> = None;

    if let Some(t) = teacher(&child, &legal, nn, &mut rng, false, deadline) {
        best_score = t.rank.score;
        rollouts += 1;
        steps += t.commands.len() as u64;
        // Moderate warm prior (1.4 instead of 2.8) so GNRPA keeps the NN combo backbone
        // while remaining free to discover superior lines in this specific world.
        let mut p: PolicyMap = HashMap::with_hasher(BuildHasherDefault::default());
        for (b, c) in t.before.iter().zip(&t.commands) {
            p.insert(move_code(b, c.action), 1.4);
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
        let (line, st) = search_world_gnrpa_cfg(
            &child,
            sample_u32(&mut rng),
            deadline,
            eff_level,
            eff_inner,
            1.0,
            None,
            warm.as_ref(),
        );
        rollouts += st.rollouts;
        steps += st.steps;
        if line.rank.score > best_score {
            best_score = line.rank.score;
        }
    }
    (best_score > i32::MIN).then_some((best_score, rollouts, steps))
}

/// Validate the old suffix on *this* root. Some workers explore from scratch with GNRPA;
/// all hill-climb a terminal line by mutating a window and repairing the remaining turns.
#[allow(clippy::too_many_arguments)]
pub fn improve_route(base: &Engine, legal: &[i32], incumbent: &[RecordedCommand], budget_ms: u64, threads: usize,
                     level: u8, inner: usize, seed: u32, nn: Option<&NnGuidance<'_>>) -> Option<RouteResult> {
    improve_route_with_auto_hold(base, legal, incumbent, budget_ms, threads, level, inner, seed, nn, None)
}

/// Same as `improve_route`, with optional `online_auto_deck_hold = Some(initial_deck_len)`
/// to model hosted `gakumas.wiki` deterministic `Deck`/`DeckGrave -> Hold` auto-selection.
#[allow(clippy::too_many_arguments)]
pub fn improve_route_with_auto_hold(
    base: &Engine, legal: &[i32], incumbent: &[RecordedCommand], budget_ms: u64, threads: usize,
    level: u8, inner: usize, seed: u32, nn: Option<&NnGuidance<'_>>, online_auto_deck_hold: Option<usize>,
) -> Option<RouteResult> {
    let _adh_main = AutoDeckHoldGuard::set(online_auto_deck_hold);
    let start = Instant::now();
    let budget = Duration::from_millis(budget_ms);
    let deadline = start + budget;
    let mut initial = Guide::replay(base, legal, incumbent.to_vec());
    let rem = base.limit_turn - base.turn;
    let cheap_tail = rem <= 3 && base.pools.hand.len() <= 4 && base.drinks.iter().all(|d| d.uses == 0);
    if rem <= 1 || cheap_tail {
        let tail_ms = if rem <= 1 { (budget_ms / 2).max(1) } else { (budget_ms / 8).min(8) };
        let (tail, _, exhausted) = solve_tail_exact(base, tail_ms, Some(legal));
        if initial.as_ref().is_none_or(|g| tail.rank >= g.rank) {
            if let Some(g) = Guide::replay(base, legal, tail.commands) {
                if exhausted && g.rank == tail.rank {
                    return Some(RouteResult { commands: g.commands, score: g.rank.score, rollouts: 0, exhaustive: true });
                }
                if initial.as_ref().is_none_or(|old| g.rank > old.rank) { initial = Some(g); }
            }
        }
    }
    // Independent discovery lanes keep exploring. Other lanes can adopt a verified incumbent
    // between trials. No board is mutated or replayed under the mutex.
    let initial = initial.map(Arc::new);
    let prior = initial.as_deref().map(Guide::prior);
    let elite = std::sync::Mutex::new(initial.clone());
    let publish = |g: &Arc<Guide>| {
        let mut slot = elite.lock().unwrap();
        if slot.as_ref().is_none_or(|old| g.rank > old.rank) { *slot = Some(Arc::clone(g)); }
    };
    let run = |ti: usize| {
        let _adh = AutoDeckHoldGuard::set(online_auto_deck_hold);
        let mut rng = seed.wrapping_add((ti as u32 + 1).wrapping_mul(0x9e37_79b9));
        let mut rollouts = 0;
        let mut local = initial.clone();
        PICKS.with_borrow_mut(|p| p.rng = sample_u32(&mut rng));
        if (initial.is_none() || ti % 8 == 1) && ti % 4 == 1 {
            if let Some(g) = nn.and_then(|nn| teacher(base, legal, nn, &mut rng, ti != 1, start + budget / 3)).map(Arc::new) {
                if local.as_ref().is_none_or(|l| g.rank > l.rank) {
                    publish(&g);
                    local = Some(g);
                }
                rollouts += 1;
            }
        }
        if (initial.is_none() || ti % 4 <= 1) && Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let end = Instant::now() + remaining / if ti % 4 == 1 || initial.is_some() { 2 } else { 3 };
            let teacher_prior = if ti % 4 == 1 && initial.is_none() { local.as_deref().map(Guide::prior) } else { None };
            let warm = if ti % 4 == 1 { teacher_prior.as_ref().or(prior.as_ref()) } else { None };
            let (fresh, stats) = search_world_gnrpa_cfg(base, sample_u32(&mut rng), end, level.clamp(1, 2), inner.clamp(4, 32),
                [0.8, 1.0, 1.2][ti % 3], Some(legal), warm);
            rollouts += stats.rollouts;
            if local.as_ref().is_none_or(|g| fresh.rank > g.rank) {
                if let Some(g) = Guide::replay(base, legal, fresh.commands).map(Arc::new) {
                    publish(&g);
                    local = Some(g);
                }
            }
        }
        let mut actions = Vec::with_capacity(12);
        let mut suffix = Vec::with_capacity(40);
        let mut trials = 0u32;
        let mut stale = 0u32;
        while Instant::now() < deadline {
            if ti % 4 != 0 && trials % 64 == 0 {
                let shared = elite.lock().unwrap();
                if shared.as_ref().is_some_and(|g| local.as_ref().is_none_or(|l| g.rank > l.rank)) {
                    local.clone_from(&shared);
                }
            }
            trials += 1;
            stale += 1;
            let Some(g) = local.as_deref() else { break; };
            if let Some((pivot, rank)) = perturb(g, legal, &mut rng, &mut actions, &mut suffix) {
                rollouts += 1;
                // Half the lanes may leave a plateau by accepting a near-elite terminal
                // route. Only strict improvements can replace the shared incumbent.
                let kick = ti % 4 >= 2 && stale >= 32 && rank.score >= g.rank.score - g.rank.score / 12
                    && index(&mut rng, 12) == 0;
                if rank > g.rank || kick {
                    let mut candidate = Vec::with_capacity(pivot + suffix.len());
                    candidate.extend_from_slice(&g.commands[..pivot]);
                    candidate.append(&mut suffix);
                    if let Some(next) = Guide::replay(base, legal, candidate) {
                        if next.rank == rank {
                            let next = Arc::new(next);
                            publish(&next);
                            local = Some(next);
                            stale = 0;
                        }
                    }
                }
            }
        }
        rollouts
    };
    let workers = threads.clamp(1, 32);
    let rollouts = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers - 1);
        for ti in 1..workers { handles.push(scope.spawn(move || run(ti))); }
        let mut total = run(0);
        for h in handles { total += h.join().unwrap(); }
        total
    });
    drop(initial);
    let best = Arc::into_inner(elite.into_inner().unwrap()?)?;
    Some(RouteResult { commands: best.commands, score: best.rank.score, rollouts, exhaustive: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_tail_reprices_incumbent_and_obeys_public_root() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["gain"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamAggressive","effectValue1":75,"effectCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1;
        root.limit_turn = 1;
        root.drinks.push(Drink::new(data!("juice")).unwrap());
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
