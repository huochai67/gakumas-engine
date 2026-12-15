//! Offline attribution of saved choices. Keep historical and live policy paths separate.
use super::*;

/// Retrospective diagnostic for a saved public replay. Stop following recorded
/// commands as soon as the requested decision and a certificate are available.
/// Only the simulator sees the reconstructed board. The result contains
/// terminal scores, never a seed, shuffled deck, or future commands.
pub fn price_step(
    idx: &BenchMasterIndex,
    loadout: &Value,
    replay: &Value,
    step: usize,
    per_action_ms: u64,
    threads: usize,
) -> R<Value> {
    replay_search(idx, loadout, replay, step, per_action_ms, threads, Pricing::Retrospective)
}

/// Compare the search itself on identical, already certified decision points.
/// No later observations, earlier quotes or cached incumbents are available.
pub fn solve_step(
    idx: &BenchMasterIndex,
    loadout: &Value,
    replay: &Value,
    step: usize,
    budget_ms: u64,
    threads: usize,
) -> R<Value> {
    replay_search(idx, loadout, replay, step, budget_ms, threads, Pricing::Joint)
}

/// For an offline value-of-information experiment, stop at the requested
/// public observation. Each entry is a pair of independent search quotes,
/// never a deal identifier or a recorded choice.
pub fn price_opening(
    idx: &BenchMasterIndex,
    loadout: &Value,
    replay: &Value,
    step: usize,
    budget_ms: u64,
    threads: usize,
    worlds: usize,
) -> R<Value> {
    if !(2..=32).contains(&worlds) {
        return Err("opening estimates require 2..32 candidate worlds".into());
    }
    replay_search(idx, loadout, replay, step, budget_ms, threads, Pricing::Opening(worlds))
}

#[derive(Clone, Copy)]
enum Pricing {
    Retrospective,
    Joint,
    Opening(usize),
}

fn quote_opening(
    tracker: &mut ObsTracker,
    public: &Engine,
    obs: &Value,
    legal: &[Value],
    worlds: usize,
    opts: engine_core::search::SolveOptions,
) -> R<Value> {
    use engine_core::search::{route::replay_route_score, solve_open_route};

    if tracker.seed_tracker.is_locked() {
        return Err("opening estimates require an unresolved public observation".into());
    }
    let mut bank = tracker.seed_tracker.public_worlds(
        public, worlds, PUBLIC_TAPE_START, Instant::now() + Duration::from_millis(100),
    );
    if bank.len() < 2 {
        return Err("fewer than two verified public hypotheses".into());
    }
    let hosted = tracker.seed_tracker.online_auto_deck_hold();
    // Preserve wire slots and drop only equivalent uses of one physical
    // inventory entry. The same menu must be available in every world.
    let mut menu = Vec::new();
    let mut codes = Vec::new();
    for action in legal {
        let code = crate::seedlock::obs_action_to_engine_code(&bank[0], obs, action)
            .ok_or_else(|| format!("cannot map menu entry {action}"))?;
        if !codes.contains(&code) {
            codes.push(code);
            menu.push(action);
        }
    }
    if menu.len() < 2 {
        return Err("opening estimates require at least two distinct actions".into());
    }
    let mut estimates = Vec::with_capacity(bank.len());
    for (i, board) in bank.iter_mut().enumerate() {
        if obs["status"].is_array() {
            crate::seedlock::correct_public_gauges(board, public, obs["v"] == "uiobs.v2");
        }
        let mut row = vec![[0; 2]; menu.len()];
        // Use a fresh search tape for each repeat, shared across the actions
        // in this world. Reverse evaluation order on the second pass.
        for repeat in 0..2 {
            let seed = PUBLIC_TAPE_START ^ (i as u32).wrapping_mul(0x9e37_79b9)
                ^ (repeat as u32).wrapping_mul(0x6e23_fb27);
            let settings = engine_core::search::SolveOptions { seed, ..opts };
            for j in 0..menu.len() {
                let k = if repeat == 0 { j } else { menu.len() - 1 - j };
                let code = codes[k];
                if crate::seedlock::obs_action_to_engine_code(board, obs, menu[k]) != Some(code) {
                    return Err("opening menu changed across public hypotheses".into());
                }
                let line = solve_open_route(board, settings, &[code], Vec::new(), hosted)
                    .ok_or("could not finish a forced opening continuation")?;
                if line.commands.first().map(|c| c.action) != Some(code)
                    || replay_route_score(board, &line.commands, hosted) != Some(line.score)
                {
                    return Err("could not verify a forced opening continuation".into());
                }
                row[k][repeat] = line.score;
            }
        }
        estimates.push(row);
    }
    Ok(serde_json::json!({
        "schema": "opening-prices.v1", "worlds": bank.len(), "actions": menu,
        "perSolveMs": opts.budget_ms, "hindsight": false, "estimates": estimates,
    }))
}

fn replay_search(
    idx: &BenchMasterIndex,
    loadout: &Value,
    replay: &Value,
    step: usize,
    budget_ms: u64,
    threads: usize,
    pricing: Pricing,
) -> R<Value> {
    use engine_core::search::{route::replay_route_score, solve_open_route, SolveOptions};

    if budget_ms == 0 || !(1..=32).contains(&threads) {
        return Err("need a positive search budget and 1..32 workers".into());
    }
    let opts = SolveOptions { budget_ms, threads, seed: PUBLIC_TAPE_START, ..Default::default() };
    let steps = replay["steps"].as_array().ok_or("need a full hosted replay")?;
    let decision = steps.get(step).ok_or("decision index outside replay")?;
    let root = &decision["obs"];
    let legal = root["legal"].as_array().filter(|v| !v.is_empty()).ok_or("missing menu")?;
    if legal[0][0] == "select" {
        return Err("use the parent decision of a Select".into());
    }
    let mut tracked = ObsTracker::default();
    tracked.seed_tracker.online_hosted = true;
    let mut parents = 0;
    let mut requested = None;
    let mut first_lock = None;
    for (i, record) in steps.iter().enumerate() {
        let obs = &record["obs"];
        let act = &record["action"];
        tracked.observe(obs);
        // For the requested step only its public menu is known.
        if i == step || act[0] != "select" {
            let (public, _, _) = hydrate_with_shadow(idx, obs, loadout, &tracked)?;
            tracked.sync_shadow(&public);
            tracked.sync_seed(idx, obs, loadout, &public, Instant::now() + Duration::from_millis(1200), false);
            if tracked.public_guard.retired() {
                return Err(format!("replay model retired before attribution at step {i}"));
            }
            if i == step {
                if let Pricing::Opening(worlds) = pricing {
                    let mut quote = quote_opening(&mut tracked, &public, root, legal, worlds, opts)?;
                    quote["id"] = replay["id"].clone();
                    quote["step"] = step.into();
                    return Ok(quote);
                }
                requested = Some((parents, public));
            }
            if tracked.seed_tracker.is_locked() {
                let lock_step = *first_lock.get_or_insert(i);
                if let Some((prefix, public)) = requested.take() {
                    let hosted = tracked.seed_tracker.online_auto_deck_hold();
                    let mut board = tracked.seed_tracker.diagnostic_root(prefix, root)
                        .ok_or("could not verify the requested prefix")?;
                    if root["status"].is_array() {
                        crate::seedlock::correct_public_gauges(&mut board, &public, root["v"] == "uiobs.v2");
                    }
                    if matches!(pricing, Pricing::Joint) {
                        let codes = crate::seedlock::public_root_codes(&board, root, legal);
                        let start = Instant::now();
                        let line = solve_open_route(&board, opts, &codes, Vec::new(), hosted)
                            .ok_or("no complete continuation within the budget")?;
                        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                        let first = line.commands.first().ok_or("empty continuation")?;
                        let action = crate::seedlock::locked_code_to_obs_action(&board, first.action, root, legal)
                            .ok_or("continuation starts outside the public menu")?;
                        if replay_route_score(&board, &line.commands, hosted) != Some(line.score) {
                            return Err("could not verify continuation score".into());
                        }
                        return Ok(serde_json::json!({
                            "id": replay["id"], "step": step, "turn": root["exam"]["turn"],
                            "lockedAtStep": lock_step, "hindsight": false, "budgetMs": budget_ms,
                            "searchMs": elapsed_ms, "rollouts": line.rollouts,
                            "action": action, "score": line.score, "proven": line.exhaustive,
                            "commands": line.commands.len()
                        }));
                    }
                    let mut values = Vec::with_capacity(legal.len());
                    for action in legal {
                        let code = crate::seedlock::obs_action_to_engine_code(&board, root, action)
                            .ok_or_else(|| format!("cannot map menu entry {action}"))?;
                        let result = solve_open_route(&board, opts, &[code], Vec::new(), hosted);
                        let score = result.as_ref().and_then(|r| {
                            if r.commands.first()?.action != code { return None; }
                            let terminal = replay_route_score(&board, &r.commands, hosted)?;
                            (r.score == terminal).then_some(terminal)
                        });
                        values.push(serde_json::json!({
                            "action": action, "score": score,
                            "proven": score.is_some() && result.is_some_and(|r| r.exhaustive),
                        }));
                    }
                    return Ok(serde_json::json!({
                        "id": replay["id"], "step": step, "turn": root["exam"]["turn"],
                        "lockedAtStep": lock_step, "hindsight": step < lock_step,
                        "perActionMs": budget_ms, "recorded": decision["action"],
                        "estimates": values
                    }));
                }
            }
            parents += 1;
        }
        if matches!(pricing, Pricing::Joint) && i == step {
            return Err(format!("no certified board by step {step}, joint search requires a lock"));
        }
        tracked.record_action(obs, act);
    }
    Err("no certified board in the replay".into())
}
