//! Price an observed menu, not the best root/Select for an individual hidden deal.
//! Discovery donates suffix policies; independent deals, not training maxima, price their transfer.
use super::*;

// The prompt is part of the root intervention. Freeze its tape before looking at any
// returns, including when the same board is used by several continuation searches.
fn after(world: &LiveSim, action: i32, select_tape: u32) -> Option<LiveSim> {
    let (child, picks) = sample_intervention(world, action, select_tape)?;
    let out = if child.selector.select_fired {
        let mut strict = to_strict_sim(world, false);
        strict.step_with_selects(action, picks).ok()?;
        strict.clone_with_selector(live_selector(false))
    } else {
        let mut c = child;
        c.selector.select_fired = false;
        c
    };
    (out.unmodeled_len() == world.unmodeled_len()).then_some(out)
}

/// Exactly one command attempt. The caller can replay the frozen choices from
/// the original world, either immediately or as part of a full terminal audit.
pub(super) fn sample_intervention(world: &LiveSim, action: i32, select_tape: u32) -> Option<(LiveSim, Vec<Vec<usize>>)> {
    let neutral = PolicyMap::default();
    LIVE_SELECT.with_borrow_mut(|ctx| *ctx = Some(LiveSelectCtx::new(&neutral, select_tape, None)));
    let _guard = LiveSelectGuard;
    let mut child = world.clone();
    child.selector = live_selector(true);
    child.step(action).ok()?;
    child.selector.active = false;
    let picks = LIVE_SELECT.with_borrow_mut(|s| std::mem::take(&mut s.as_mut().unwrap().recorded));
    Some((child, picks))
}

// No Engine copies in the matrix: each lane constructs only its active post-action board.
fn batch<T: Send>(worlds: &[LiveSim], arms: &[i32], threads: usize, until: Instant, hold: Option<usize>,
    work: impl Fn(&LiveSim, usize, i32, Instant) -> Option<T> + Sync) -> Vec<Option<T>> {
    let n = worlds.len() * arms.len();
    let workers = threads.clamp(1, 32).min(n);
    let mut slots: Vec<_> = (0..n).map(|_| None).collect();
    if n == 0 { return slots; }
    let waves = n.div_ceil(workers);
    let slice = until.saturating_duration_since(Instant::now()) / waves as u32;
    let run = |chunk: usize, slots: &mut [Option<T>]| {
        let _hold = AutoDeckHoldGuard::set(hold);
        for (i, cell) in slots.iter_mut().enumerate() {
            let now = Instant::now();
            if now >= until { break; }
            let j = chunk * waves + i;
            let w = j / arms.len();
            *cell = work(&worlds[w], w, arms[j % arms.len()], (now + slice).min(until));
        }
    };
    std::thread::scope(|scope| {
        let mut chunks = slots.chunks_mut(waves).enumerate();
        let first = chunks.next().unwrap();
        for (i, chunk) in chunks { let run = &run; scope.spawn(move || run(i, chunk)); }
        run(first.0, first.1);
    });
    slots
}

const DEPTHS: usize = 14; // estimates after exactly 1, 2, 4, ..., 8192 trials
struct Discovery {
    marks: [i32; DEPTHS],
    rank: LineRank,
    suffix: PolicySequence,
    stats: SearchStats,
}

fn discover(child: &LiveSim, mut tape: u32, inner: usize, until: Instant) -> Discovery {
    let mut stats = SearchStats { rollouts: 0, steps: 1 };
    if child.is_finished() {
        let rank = LineRank::of_sim(child);
        return Discovery { marks: [rank.score; DEPTHS], rank, suffix: Default::default(), stats };
    }
    let mut marks = [i32::MIN; DEPTHS];
    let mut policy = PortfolioFastPolicy::new_boxed();
    let mut scratch = FastPlayoutScratch::new(child);
    let segment = inner.clamp(8, 24);
    let mut champion = BestLine::empty(-1);
    let mut local = BestLine::empty(-1);
    let mut dates = drink_timing::Timing::new(child);
    let mut calendar_rng = tape ^ 0x6ab3_7c19;
    let first_family = (tape & 1) as usize;
    for visit in 1usize..=(1 << (DEPTHS - 1)) {
        if Instant::now() >= until { break; }
        if visit > 1 && (visit - 1) % segment == 0 {
            if local.rank > champion.rank { std::mem::swap(&mut local, &mut champion); }
            local.rank = LineRank::MIN;
            local.commands.clear();
            local.seq.options.clear();
            local.seq.ends.clear();
            policy.clear();
            if ((visit - 1) / segment) % 2 == 1 && !champion.seq.is_empty() {
                adapt_fast(&mut policy, &champion.seq, 1.0);
            }
        }
        // Variable line lengths must not advance the next trial's common tape.
        let mut rng = sample_u32(&mut tape);
        let res = if let Some(d) = dates.as_mut().filter(|_| ((visit - 1) / segment) % 2 == 0) {
            if (visit - 1) % segment == 0 {
                d.spread(&mut calendar_rng);
                if ((visit - 1) / segment / 2 + first_family) % 2 == 0 {
                    // Same date proposal tape on every arm, independent of how many
                    // charges its forced intervention left or how long its lines run.
                    let _ = d.bundle(child, &[], &mut (rng ^ 0x9e37_79b9));
                }
            }
            playout_fast_with_extra::<4>(child, &policy, &mut rng, None, 1.0, |b, a| d.bias(b, a), &mut stats, &mut scratch)
        } else {
            playout_portfolio_fast::<4>(child, &policy, &mut rng, None, 1.0, 0.0, &mut stats, &mut scratch)
        };
        // Live choices are drawn within the prompt's bounds. The engine's strict
        // queue additionally forbids repeated indexes in a multi-pick.
        if let Some((rank, first_act)) = res {
            if rank > local.rank && scratch.commands.iter().flat_map(|c| &c.selects)
                .all(|p| p.windows(2).all(|w| w[0] < w[1]))
            {
                local.copy_from_scratch(rank, first_act, &scratch);
            }
        }
        if visit.is_power_of_two() { marks[visit.trailing_zeros() as usize] = local.rank.max(champion.rank).score; }
        if !local.seq.is_empty() { adapt_fast(&mut policy, &local.seq, 1.0); }
    }
    if local.rank > champion.rank { champion = local; }
    Discovery { marks, rank: champion.rank, suffix: champion.seq, stats }
}

// Cheap arms never win just by finishing more exploratory playouts in their slice.
fn matched_depth(row: &[Option<Discovery>]) -> Option<usize> {
    (0..DEPTHS).rev().find(|&d| row.iter().all(|x| x.as_ref().is_some_and(|x| x.marks[d] != i32::MIN)))
}

struct Price { score: i32, warm: SearchStats, route_rollouts: u64 }

#[allow(clippy::too_many_arguments)]
fn confirm(child: &mut LiveSim, seed: u32, shared: Option<&PortfolioFastPolicy>, deadline: Instant,
    level: u8, inner: usize, nn: Option<&NnGuidance<'_>>, hold: Option<usize>) -> Option<Price> {
    if child.is_finished() {
        return Some(Price { score: child.score_of(), warm: SearchStats { rollouts: 0, steps: 1 }, route_rollouts: 0 });
    }
    let now = Instant::now();
    if now >= deadline { return None; }
    let mut legal = Vec::with_capacity(12);
    legal_actions_into_sim(child, &mut legal);
    let cfg = NrpaLaneCfg {
        level: 1,
        n_iter: inner.clamp(6, 16),
        stab: 1,
        alpha: 1.0,
        ctx_mode: 4, // phase context (move_context_sim::<true>)
        bias_scale: 1.0,
        drink_hold_bias: 0.0,
    };
    let dummy = std::sync::atomic::AtomicI32::new(i32::MAX);
    let (line, mut warm) = search_nrpa_portfolio_fast_opt(
        child, None, now + (deadline - now) / 3, seed, cfg, None, shared, &dummy, |_| {},
    );
    warm.steps += 1;
    let ms = deadline.saturating_duration_since(Instant::now()).as_millis() as u64;
    if ms > 0 {
        if let Some(route) = route::improve_route_sim(child, &legal, &line.commands, ms, 1,
            level, inner, seed ^ 0x5b24_dda7, nn, hold) {
            return Some(Price { score: route.score, warm, route_rollouts: route.rollouts });
        }
    }
    let baseline = child.unmodeled_len();
    let mut strict = to_strict_sim(child, false);
    for c in line.commands { strict.step_with_selects(c.action, c.selects).ok()?; }
    (strict.is_finished() && strict.unmodeled_len() == baseline && strict.score_of() == line.rank.score)
        .then_some(Price { score: line.rank.score, warm, route_rollouts: 0 })
}

#[derive(Default, Clone, Copy)]
struct Prices { sum: i64, logs: f64, n: usize }
impl Prices {
    fn add(&mut self, v: i32) { self.sum += i64::from(v); self.logs += f64::from(v.max(1)).ln(); self.n += 1; }
    fn mean(self) -> f64 { self.sum as f64 / self.n.max(1) as f64 }
}

#[cfg(test)]
fn confirmed_root(active: &[usize], prices: &[Prices], _squared_gaps: &[f64], required_bank: Option<usize>) -> usize {
    confirmed_root_weighted(active, prices, required_bank, None)
}

fn confirmed_root_weighted(active: &[usize], prices: &[Prices], required_bank: Option<usize>, mult: Option<&[f64]>) -> usize {
    let mut best = active[0]; // the independent scout if no challenge qualifies
    let reference = prices[best];
    if let Some(n) = required_bank {
        if reference.n != n { return best; }
        for &i in &active[1..] {
            if prices[i].n == n && prices[i].sum > prices[best].sum { best = i; }
        }
    } else {
        if reference.n == 0 { return best; }
        let weight = |i: usize| mult.map_or(1.0, |m| m[i]);
        let mut best_val = reference.mean() * weight(best);
        for &i in &active[1..] {
            let f = prices[i];
            if f.n == 0 { continue; }
            let val = f.mean() * weight(i);
            if val > best_val {
                best = i;
                best_val = val;
            }
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
pub(super) fn choose(worlds: &[Engine], seeds: &[u32], arms: &[i32], ms: u64, threads: usize, level: u8,
    inner: usize, nn: Option<&NnGuidance<'_>>, hold: Option<usize>, prior: Option<&[f32]>, start: Instant) -> Cell {
    let budget = Duration::from_millis(ms);
    let end = start + budget;
    let select_tape = seeds[0] ^ 0xd1b5_4a35;
    let width = threads.clamp(1, 32).div_ceil(arms.len()).clamp(1, 4);
    let large = worlds.len() >= 3 && ms >= 60;
    let deep = worlds.len() >= 2 && ms >= 32;
    let root = &worlds[0];
    let cards = arms.iter().any(|&a| a >= 0);
    // Splitting just two hypotheses gives the final price to a single deal.
    // Only early resource menus spread both phases across both deals.
    let cross = worlds.len() == 2 && ms >= 96 && root.turn <= 3 && root.limit_turn - root.turn >= 3
        && arms.len() >= 3 && cards && arms.iter().any(|&a| a < -1);
    let train_n = if cross { 2 } else if deep { width.min(worlds.len() / if large { 3 } else { 2 }) } else { 0 };
    let screen_n = if large { (2 * width).min((worlds.len() - train_n) / 2) }
        else if deep { 0 } else { width.min(worlds.len()) };
    let mut prices = vec![Prices::default(); arms.len()];
    let mut donors = Vec::with_capacity(train_n);
    let (mut rollouts, mut steps, mut route_rollouts) = (0, 0, 0);
    let world_sims: Vec<LiveSim> = worlds.iter().filter_map(to_live_sim).collect();
    let has_all_sims = world_sims.len() == worlds.len();
    if train_n > 0 && has_all_sims {
        let until = start + budget / if large { 4 } else if cross { 3 } else { 2 };
        let mut cells = batch(&world_sims[..train_n], arms, threads, until, hold, |b, w, a, until| {
            Some(discover(&after(b, a, select_tape)?, seeds[w], inner, until))
        });
        for row in cells.chunks_mut(arms.len()) {
            for x in row.iter().flatten() { rollouts += x.stats.rollouts; steps += x.stats.steps; }
            let Some(d) = matched_depth(row) else {
                if cross { donors.push(None); } // preserve the physical deal's index
                continue;
            };
            for (p, x) in prices.iter_mut().zip(row.iter().flatten()) { p.add(x.marks[d]); }
            // One transferable hypothesis per training world. Do not blur incompatible combos
            // into a single mean policy. Every finalist receives the same donor on each new deal.
            let best = row.iter_mut().flatten().max_by_key(|x| x.rank).unwrap();
            let mut policy = PortfolioFastPolicy::new_boxed();
            for _ in 0..2 { adapt_fast(&mut policy, &best.suffix, 1.0); }
            donors.push(Some(policy));
        }
    }
    let screen_start = train_n;
    let confirm_start = if cross { 0 } else { train_n + screen_n };
    let discovered = prices.clone();
    if screen_n > 0 {
        // A different family (NN teacher + local phase GNRPA) examines EVERY arm on
        // separate deals before elimination. The NN bid itself never counts as points.
        let until = if deep { start + budget * 2 / 5 } else { end };
        let left = until.saturating_duration_since(Instant::now()).as_millis() as u64;
        if left > 0 {
            let (rows, r, s) = eval_actions_across_worlds(&worlds[screen_start..confirm_start],
                &seeds[screen_start..confirm_start], arms, left, threads, level, inner, true, nn, hold);
            rollouts += r; steps += s;
            for (p, samples) in prices.iter_mut().zip(rows) { for v in samples { p.add(v); } }
        }
    }
    let draw = arms.iter().filter(|&&a| a >= 0).map(|&a| card_draw_amount(root, a as usize)).max().unwrap_or(0);
    // The broad scout nominates the incumbent. Its geometric mean resists a
    // single lucky deal; the bounded public prior cannot outweigh clear scores.
    let tie: Vec<_> = arms.iter().enumerate().map(|(i,&a)| belief_option_adjust(root, a, cards, draw)
        + prior.map_or(0.0, |v| 0.35 * f64::from(v[i]))).collect();
    let mut active: Vec<_> = (0..arms.len()).collect();
    let scout = |i: usize| prices[i].logs / prices[i].n.max(1) as f64 + tie[i].clamp(-0.25, 0.25);
    active.sort_by(|&a,&b| scout(b).total_cmp(&scout(a)));
    if deep && discovered[0].n > 0 && prices[0].n > discovered[0].n && arms.len() > 4 {
        // Allow either independent scout to nominate its winner, including a setup arm
        // whose plan the other family has not rediscovered. No pruning on a single family.
        active.truncate(active.len().div_ceil(2));
        for which in [true, false] {
            let leader = (0..arms.len()).max_by_key(|&i| if which { discovered[i].sum } else { prices[i].sum - discovered[i].sum }).unwrap();
            if !active.contains(&leader) { active.push(leader); }
        }
    }
    let mut final_prices = vec![Prices::default(); arms.len()];
    if deep && has_all_sims && Instant::now() < end {
        let menu: Vec<_> = active.iter().map(|&i| arms[i]).collect();
        let n = (worlds.len() - confirm_start).min((2 * threads.clamp(1,32)).div_ceil(menu.len()).clamp(2,8));
        let cells = batch(&world_sims[confirm_start..confirm_start+n], &menu, threads, end, hold, |b,w,a,until| {
            let mut child = after(b, a, select_tape)?;
            let index = if cross { 1 - w } else { w % donors.len().max(1) };
            let donor = donors.get(index).and_then(|d| d.as_deref());
            let tape = seeds[confirm_start+w] ^ if cross { 0x75a2_98ef } else { 0 };
            confirm(&mut child, tape, donor, until, level, inner, nn, hold)
        });
        for row in cells.chunks(menu.len()) {
            for x in row.iter().flatten() { rollouts += x.warm.rollouts; steps += x.warm.steps; route_rollouts += x.route_rollouts; }
            if row.iter().all(Option::is_some) {
                for (&i,x) in active.iter().zip(row.iter().flatten()) {
                    final_prices[i].add(x.score);
                }
            }
        }
    }
    // Small-bank challengers must cover both deals, never just the last one
    // returned before the cutoff. Broad independent scouts keep the paired SE rule.
    let confirm_mult: Vec<f64> = arms.iter().map(|&a| belief_confirm_mult(root, a, cards, draw)).collect();
    let best = confirmed_root_weighted(&active, &final_prices, cross.then_some(worlds.len()), Some(&confirm_mult));
    let expected: Vec<_> = arms.iter().enumerate().map(|(i,&a)| {
        let p = prices[i]; let f = final_prices[i];
        data!({"action":a, "n":p.n as i32, "geo":if p.n == 0 { 0 } else { (p.logs / p.n as f64).exp().round() as i64 },
            "discoveryN": discovered[i].n as i32, "confirmN":f.n as i32, "confirmMean":f.mean().round() as i64})
    }).collect();
    let mut out = data!({"action":arms[best], "mode":"belief", "worlds":worlds.len() as i32, "rollouts":(rollouts+route_rollouts) as i64,
        "steps":steps as i64, "routeRollouts":route_rollouts as i64, "earlyStop":false,
        "elapsedMs":start.elapsed().as_secs_f64()*1000.0, "expected":Cell::array(expected)});
    if cross { out["pairedSmallBank"] = data!(true); }
    out
}

#[cfg(test)]
#[test]
fn two_deal_confirmation_rejects_partial_winner_and_preserves_scout_on_tie() {
    let row = |scores: &[i32]| {
        let mut p = Prices::default();
        for &s in scores { p.add(s); }
        p
    };
    let active = [1, 0, 2]; // scout nominated action 1
    let zero = [0.0; 3];
    assert_eq!(confirmed_root(&active, &[row(&[500]), row(&[100]), row(&[50])], &zero, Some(2)), 1);
    assert_eq!(confirmed_root(&active, &[row(&[500, 0]), row(&[280, 280]), row(&[5, 600])], &zero, Some(2)), 2);
    assert_eq!(confirmed_root(&active, &[row(&[500, 0]), row(&[200, 300]), row(&[499])], &zero, Some(2)), 1);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matched_training_uses_common_depth_and_rejects_incomplete_world() {
        let price = |marks| Some(Discovery { marks, rank: LineRank::MIN, suffix: Default::default(), stats: SearchStats { rollouts: 0, steps: 0 } });
        let mut slow = [i32::MIN; DEPTHS]; slow[..2].copy_from_slice(&[0, 7]);
        let mut row = [price([20; DEPTHS]), price(slow)];
        assert_eq!(matched_depth(&row), Some(1));
        row[1] = None;
        assert_eq!(matched_depth(&row), None);
    }

    #[test]
    fn permissive_terminal_skips_are_missing_not_zero() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["skip","gain"]}]);
        tables["ProduceExamEffect"] = data!([
            {"id":"skip","effectType":"ExamHandGraveCountCardDraw","effectValue1":1,"effectCount":1},
            {"id":"gain","effectType":"ExamAggressive","effectValue1":75,"effectCount":1}
        ]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({"strict":false}));
        root.turn = 1; root.limit_turn = 1; root.limit_border = 75;
        root.drinks.push(Drink::new(data!("juice")).unwrap());
        root.unmodeled("already skipped before this screen").unwrap();
        let mut raw = root.clone();
        raw.step(-2).unwrap();
        assert!(raw.is_finished());
        assert_eq!((raw.score_of(), raw.unsupported.len()), (75, 2));

        let root_sim = to_live_sim(&root).unwrap();
        let force = |a| playout_with_temp::<false>(&root_sim, &PolicyMap::default(), &mut 17,
            Some(&[a]), 1.0, &mut SearchStats { steps: 0, rollouts: 0 }).rank;
        assert_eq!(force(-2), LineRank::MIN);
        assert_eq!(force(-1).score, 0);
        assert!(after(&root_sim, -2, 17).is_none());
        assert!(after(&root_sim, -1, 17).unwrap().is_finished());
        let fast = |a| route::eval_action_fast(&root, a, None, 17, 1, 4, Instant::now());
        assert!(fast(-2).is_none());
        assert_eq!(fast(-1).unwrap().0, 0);

        // Hybrid confirmation pairs arms by world: one missing cell discards the
        // pair, whereas a fully witnessed zero is an observation, not a timeout.
        let price = |arms: &[i32]| eval_actions_across_worlds(std::slice::from_ref(&root),
            &[17], arms, 1000, 1, 1, 4, false, None, None).0;
        assert_eq!(price(&[-2, -1]), [Vec::<i32>::new(), Vec::new()]);
        assert_eq!(price(&[-1]), [vec![0]]);
    }

    #[test]
    fn fixed_optional_root_and_hosted_hold_do_not_consult_future_deals() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([
            {"id":"discard","produceDrinkEffectIds":["discard"]}, {"id":"hold","produceDrinkEffectIds":["hold"]}
        ]);
        tables["ProduceExamEffect"] = data!([
            {"id":"discard","effectType":"ExamCardMove","produceCardSearchId":"hand","pickRangeType":"Select",
             "pickCountMin":0,"pickCountMax":2,"movePositionType":"ProduceCardMovePositionType_Grave","effectCount":1},
            {"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"deck","pickRangeType":"Select",
             "pickCountMin":0,"pickCountMax":1,"movePositionType":"ProduceCardMovePositionType_Hold","effectCount":1}
        ]);
        tables["ProduceCardSearch"] = data!([
            {"id":"hand","cardPositionType":"ProduceCardPositionType_Hand"},
            {"id":"deck","cardPositionType":"ProduceCardPositionType_Deck"}
        ]);
        tables["ProduceCard"] = data!([{"id":"a","upgradeCount":0},{"id":"a","upgradeCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{"handLimit":5,"holdLimit":1},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1; root.limit_turn = 3;
        for id in ["discard", "hold"] { root.drinks.push(Drink::new(data!(id)).unwrap()); }
        for _ in 0..3 {
            let c = root.add_card(data!({"id":"a","upgradeCount":0}));
            root.pools.hand.push(c);
        }
        let low = root.add_card(data!({"id":"a","upgradeCount":0}));
        let high = root.add_card(data!({"id":"a","upgradeCount":1}));
        root.pools.deck = vec![low, high];
        let mut other = root.clone();
        other.pools.deck.reverse();
        other.rng = 0xa81b_d7c3;
        let root_sim = to_live_sim(&root).unwrap();
        let other_sim = to_live_sim(&other).unwrap();
        let _hold = AutoDeckHoldGuard::set(Some(5));
        for tape in [1, 123_456, u32::MAX] {
            let a = after(&root_sim, -2, tape).unwrap();
            let b = after(&other_sim, -2, tape).unwrap();
            let a_hand: Vec<u16> = (0..a.hand_len()).map(|i| a.pool_card_at(0, i)).collect();
            let b_hand: Vec<u16> = (0..b.hand_len()).map(|i| b.pool_card_at(0, i)).collect();
            let a_grave: Vec<u16> = (0..a.grave_len()).map(|i| a.pool_card_at(2, i)).collect();
            let b_grave: Vec<u16> = (0..b.grave_len()).map(|i| b.pool_card_at(2, i)).collect();
            assert_eq!(a_hand, b_hand);
            assert_eq!(a_grave, b_grave);
            assert!(a_grave.len() <= 2);
            let h1 = after(&root_sim, -3, tape).unwrap();
            let h2 = after(&other_sim, -3, tape).unwrap();
            assert_eq!(h1.hold_len(), 1);
            assert_eq!(h1.pool_card_at(4, 0), high as u16);
            assert_eq!(h2.hold_len(), 1);
            assert_eq!(h2.pool_card_at(4, 0), high as u16);
        }
        assert!(root.drinks.iter().all(|d| d.uses == 1));
    }

    #[test]
    fn terminal_score_beats_root_bid_on_supplied_menu() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["gain"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamAggressive","effectValue1":75,"effectCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1; root.limit_turn = 1;
        root.drinks.push(Drink::new(data!("juice")).unwrap());
        let worlds = [root.clone(), root];
        let result = choose(&worlds, &[3, 91], &[-1, -2], 160, 2, 1, 8, None, None,
            Some(&[1000.0, -1000.0]), Instant::now());
        assert_eq!(n(&result["action"]), -2);
        let expected = arr(&result["expected"]);
        assert_eq!(n(&expected[0]["confirmN"]), 1);
        assert_eq!(n(&expected[0]["confirmMean"]), 0);
        assert_eq!(n(&expected[1]["confirmMean"]), 75);
        assert!(worlds.iter().all(|b| b.drinks[0].uses == 1));
    }
}
