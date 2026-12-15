//! Offline diagnosis of a saved hosted replay. Recorded commands are labels here, never policy inputs.
use super::*;

/// Verify the `seedlock-fast` public-evidence contract on hosted screens, without
/// running route search or choosing a single action on the recorded episode.
pub fn check_fast(idx: &BenchMasterIndex, loadout: &Value, replay: &Value) -> R<Value> {
    check_impl(idx, loadout, replay, ReplayModel::Fast)
}

/// Public-model diagnostics: no candidate tracking; compare timer reconciliation and
/// the succeeding public observation with the actual recorded command held constant.
pub fn check_screen(idx: &BenchMasterIndex, loadout: &Value, replay: &Value) -> R<Value> {
    check_impl(idx, loadout, replay, ReplayModel::Screen)
}

// Quantities with an official screen representation. In particular UIObs "enthusiastic"
// is the total of turn-local and persistent zeal, not the simulator's "enthusiastic".
const WIRE_GAUGES: [&str; 10] = ["full_power_point", "lesson_buff", "review", "aggressive", "anti_debuff",
    "parameter_buff", "parameter_buff_multiple", "enthusiastic", "stamina_consumption_add", "stamina_consumption_down"];

fn wire_gauges(b: &Engine, hosted: bool) -> [i64; WIRE_GAUGES.len()] {
    [b.full_power_point.into(), b.status_value("concentration").into(), b.status_value("review").into(),
        b.status_value("enthusiastic").into(), b.debuff_blocks(), b.status_turns("parameterBuff").into(),
        scalar_clock::turns(b, "parameterBuffPerTurn", hosted).into(), (b.gimmick_zeal + b.status_value("zeal")).into(),
        scalar_clock::turns(b, "staminaConsumptionAdd", hosted).into(), scalar_clock::turns(b, "staminaConsumptionDown", hosted).into()]
}

fn sync_replay_tracker(idx: &BenchMasterIndex, loadout: &Value, obs: &Value, base: &Engine, tracked: &mut ObsTracker,
                       before_correction: impl FnOnce(&Engine)) -> bool {
    tracked.seed_tracker.sync_obs(idx, obs, loadout, 700, None);
    if !obs["status"].is_array() { return false; }
    if let Some(locked) = &tracked.seed_tracker.locked_engine { before_correction(locked); }
    tracked.seed_tracker.sync_public_gauges(base, obs["v"] == "uiobs.v2")
}

fn finite_model(b: &Engine) -> Vec<[i32; 2]> {
    let mut v: Vec<_> = b.statuses.iter().filter(|s| s.is_kind("lessonParameterMultiple") && (1..900).contains(&s.turns()))
        .map(|s| [s.value(),s.turns()]).collect();
    v.sort_unstable(); v
}

fn finite_wire(obs: &Value) -> Option<Vec<Value>> {
    let mut finite = Vec::new();
    for row in obs["pcount"].as_array()? {
        let [key, value, uses, turns] = row.as_array()?.as_slice() else { return None };
        key.as_str()?; value.as_i64()?; uses.as_i64()?;
        if turns.as_i64()? > 0 { finite.push(row.clone()); }
    }
    Some(finite)
}

// Offline counterfactual, never a Select answer. Run the engine's own automatic
// drink resolution from the untouched *public* parent, before inspecting the
// next screen. Keep the strict interface error even if this forecast matches.
fn unprompted_drink(parent: &Engine, code: i32, next: Option<&Value>) -> Option<Value> {
    let mut trial = parent.clone();
    trial.step(code).ok()?;
    if !trial.unsupported.is_empty() { return None; }
    let hold: Vec<_> = trial.pools.hold.iter().map(|&h| {
        let c = trial.card_at(h); (c.id(),c.upgrade_count())
    }).collect();
    let matches = next.map(|obs| public_guard::agrees_with_screen(&trial,obs)
        && [("score",trial.score_of()),("stamina",trial.stamina),("block",trial.block),("plays",trial.play_count)]
            .iter().all(|&(name,v)| obs["num"][name].as_i64() == Some(i64::from(v)))
        && [("hold",&trial.pools.hold),("deck",&trial.pools.deck),("grave",&trial.pools.grave),("lost",&trial.pools.lost)]
            .iter().all(|&(name,pile)| obs[name].as_array().is_some_and(|visible| public_guard::same_faces(visible,pile.iter().map(|&h| {
                let c=trial.card_at(h); (c.id(),c.upgrade_count())
            })))));
    Some(serde_json::json!({"score":trial.score_of(),"stamina":trial.stamina,"block":trial.block,
        "holdFaces":hold,"nextFacePoolsAndCountersMatch":matches}))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReplayModel { Fast, Screen }

fn check_impl(idx: &BenchMasterIndex, loadout: &Value, replay: &Value, mode: ReplayModel) -> R<Value> {
    let screen = mode == ReplayModel::Screen;
    let steps = replay["steps"].as_array().filter(|v| !v.is_empty()).ok_or("need a full replay with steps, not a route summary")?;
    let mut tracked = ObsTracker::default();
    tracked.seed_tracker.online_hosted = !screen;
    tracked.public_guard.public_parent = screen;
    let mut rows = Vec::new();
    let mut i = 0;
    while i < steps.len() {
        let s = &steps[i];
        let obs = &s["obs"];
        let act = &s["action"];
        if !obs.is_object() || act[0].as_str().is_none_or(|op| op == "select") {
            return Err(format!("step {i}: missing observation or parent action"));
        }
        tracked.observe(obs);
        if screen {
            tracked.grant_ages.observe(obs);
            tracked.power_history.observe(obs);
        }
        let (mut base, _, _) = hydrate_with_shadow(idx, obs, loadout, &tracked)?;
        let rebound = screen && tracked.apply_revealed_choice(&mut base, obs);
        let encores = if screen { tracked.bind_public_encores(&mut base) } else { 0 };
        let pre_repeat = if screen && finite_wire(obs).is_some_and(|r| !r.is_empty()) {
            Some(base.statuses.iter().filter(|st| st.is_kind("effectPlayCountBuff")).cloned().collect::<Vec<_>>())
        } else { None };
        let charges = if screen { idx.visible_charges.apply(&mut base, obs, tracked.shadow_engine.as_ref()) } else { 0 };
        let repeats = if charges != 0 { finite_repeats(&base) } else { 0 };
        let prior_power = base.full_power_point_sum;
        let power_floor = if screen { tracked.power_history.apply(&mut base, obs) } else { 0 };
        tracked.sync_shadow(&base);
        let before_timers = if screen && visible_timers::reconcile(&mut base, obs, &idx.visible_timers) {
            tracked.shadow_engine.replace(base.clone())
        } else { None };
        // Both forecasts see precisely the same hydrated board, visible timers
        // and own command. Only the date of the witnessed finite grant differs.
        let before_grant = (screen && tracked.grant_ages.active()).then(|| base.clone());
        let grants = if screen { tracked.grant_ages.apply(&mut base) } else { 0 };
        if grants != 0 { tracked.sync_shadow(&base); }
        let mut prior_gauges = None;
        let hosted_clock = obs["v"] == "uiobs.v2";
        let gauge_changed = !screen && sync_replay_tracker(idx, loadout, obs, &base, &mut tracked,
            |e| prior_gauges = Some(wire_gauges(e, hosted_clock)));
        // Diagnose the same replay-valid proposals available to live play. Do not
        // promote a price-only world or feed a recorded future action to the search.
        let priced = if mode == ReplayModel::Fast && !tracked.seed_tracker.is_locked() {
            tracked.seed_tracker.public_worlds(&base, 16, PUBLIC_TAPE_START.wrapping_add(i as u32),
                Instant::now() + Duration::from_millis(100)).len()
        } else { 0 };
        let mut public_probe = Some(base);
        let (mut model, source) = match &tracked.seed_tracker.locked_engine {
            Some(e) => (e.clone(), "locked"),
            None => (public_probe.take().unwrap(), if screen { "screen-unordered" }
                else if tracked.seed_tracker.failed { "retired" } else { "public-unordered" }),
        };
        let code = crate::seedlock::obs_action_to_engine_code(&model, obs, act)
            .ok_or_else(|| format!("step {i}: cannot map {act}"))?;
        let mut end = i + 1;
        let mut choices = Vec::new();
        while end < steps.len() && steps[end]["action"][0] == "select" {
            choices.push(serde_json::from_value(steps[end]["action"][1].clone()).map_err(|e| format!("step {end}: {e}"))?);
            end += 1;
        }
        let mut row = serde_json::json!({"i": i, "turn": obs["exam"]["turn"], "action": act, "source": source});
        if mode == ReplayModel::Fast { row["pricedWorlds"] = priced.into(); }
        if mode == ReplayModel::Fast && source == "locked" {
            // Compare even plays the original agent did not send. Predicate
            // errors are unknown, never a negative vote or a tracker input.
            let mut trial = model.clone();
            let admits: Vec<_> = (0..trial.pools.hand.len()).map(|slot| trial.can_play_card(slot).ok()).collect();
            row["nativeHandPlayable"] = admits.into();
        }
        if gauge_changed { row["publicGaugesCorrected"] = true.into(); }
        if let Some(prior) = prior_gauges {
            let current = wire_gauges(&model, hosted_clock);
            let deltas: serde_json::Map<_, _> = WIRE_GAUGES.iter().zip(prior).zip(current)
                .filter_map(|((&name, a), b)| (a != b).then(|| (name.to_owned(), serde_json::json!([a,b])))).collect();
            if !deltas.is_empty() { row["publicGaugeChanges"] = Value::Object(deltas); }
        }
        if charges != 0 { row["visibleChargeRows"] = charges.into(); }
        if power_floor > 0 {
            row["publicPowerSum"] = serde_json::json!([prior_power, model.full_power_point_sum]);
            let mut raw = model.clone();
            raw.full_power_point_sum = prior_power;
            if raw.step_with_selects(code, choices.clone()).is_ok() { row["beforePowerScore"] = raw.score_of().into(); }
        }
        let old_repeat = pre_repeat.filter(|_| repeats != 0).and_then(|previous| {
            row["publicFiniteRepeats"] = repeats.into();
            let mut raw = model.clone();
            raw.statuses.retain(|st| !st.is_kind("effectPlayCountBuff"));
            for st in previous { raw.statuses.push(st); }
            raw.step_with_selects(code, choices.clone()).ok()?;
            row["beforeRepeatScore"] = raw.score_of().into();
            // The forecast is for the AFTER screen, including when the command ended a turn.
            let next_obs = &steps.get(end)?["obs"];
            Some((visible_charges::finite_forecast(&raw, next_obs)?, raw.score_of()))
        });
        if encores != 0 { row["boundEncores"] = encores.into(); }
        if rebound { row["pastHoldResolved"] = Value::Bool(true); }
        if grants != 0 { row["witnessedGrantAges"] = grants.into(); }
        let old_grant = before_grant.filter(|_| grants != 0).and_then(|mut raw| {
            raw.step_with_selects(code,choices.clone()).ok()?;
            Some((finite_model(&raw),raw.score_of()))
        });
        let after = &steps[end - 1]["result"]["after"];
        if let Some(mut raw) = before_timers {
            row["timerCounts"] = serde_json::json!([raw.scheduled.len(), model.scheduled.len()]);
            if raw.step_with_selects(code, choices.clone()).is_ok() { row["beforeTimerScore"] = raw.score_of().into(); }
        }
        if let Some(mut public) = public_probe {
            // Compare with a fresh public-state reconstruction. Its deck is unordered:
            // this is useful for scoring a final conversion, not for attributing a draw.
            let mut status_drift = serde_json::Map::new();
            if let Some(states) = obs["status"].as_array() {
                for st in states {
                    let Some(name) = st[0].as_str() else { continue; };
                    let Some(spec) = status_spec(name) else { continue; };
                    let total = |e: &Engine| if spec.duration_kind {
                        scalar_clock::turns(e, spec.kind, hosted_clock)
                    } else if spec.kind == "zeal" {
                        e.status_value("zeal") + e.gimmick_zeal
                    } else {
                        e.status_value(spec.kind)
                    };
                    let (a, b) = (total(&model), total(&public));
                    if a != b { status_drift.insert(name.to_owned(), serde_json::json!([a, b])); }
                }
            }
            if !status_drift.is_empty() { row["rootStatusDrift"] = Value::Object(status_drift); }
            // One-step counterfactual on the *same* locked board, not the unordered public
            // reconstruction. Keep tracking the original command history for comparable rows.
            if let Some(raw) = tracked.seed_tracker.locked_engine.as_ref() {
                if obs["status"].is_array() && crate::seedlock::correct_public_gauges(&mut model, &public, hosted_clock) {
                    match model.step_with_selects(code, choices.clone()) {
                        Ok(_) => row["gaugeSyncedScore"] = model.score_of().into(),
                        Err(e) => row["gaugeSyncError"] = Value::String(e),
                    }
                    model.clone_from(raw);
                }
            }
            if let Some(pc) = crate::seedlock::obs_action_to_engine_code(&public, obs, act) {
                if public.step_with_selects(pc, choices.clone()).is_ok() {
                    row["publicOnlyScore"] = public.score_of().into();
                }
            }
        }
        // A hydrated unordered board has synthetic card handles, not the
        // loadout's physical tie breakers. Forecast silent holds only from
        // replay-valid boards, without looking at the following observation.
        let outcome = if choices.is_empty() && source == "locked" {
            if let Some(n) = tracked.seed_tracker.online_auto_deck_hold() {
                engine_core::search::replay_hosted_command(&mut model, code, n, None).map(|used| {
                    if used.ranked_hold { row["hostedImplicitHold"] = true.into(); }
                    if used.ranked_tutor { row["hostedImplicitTutor"] = true.into(); }
                    if used.forced { row["hostedForcedSelect"] = true.into(); }
                })
            } else { model.step_with_selects(code, choices) }
        } else { model.step_with_selects(code, choices) };
        if let Err(e) = outcome {
            if screen && end == i+1 && code < -1 && e.starts_with("SELECT_REQUIRED ") {
                if let Some(forecast) = tracked.shadow_engine.as_ref()
                    .and_then(|p| unprompted_drink(p,code,steps.get(end).map(|s| &s["obs"]))) {
                    row["nativeUnpromptedDrink"] = forecast;
                }
            }
            row["error"] = Value::String(e);
        } else {
            let certified = source == "locked";
            if screen || certified {
                // A screen-only forecast is explicitly labelled as such; neither
                // forecast may read or be corrected with the subsequent observation.
                row["nextPublicGauges"] = WIRE_GAUGES.iter().zip(wire_gauges(&model, hosted_clock))
                    .map(|(&name,v)| (name.to_owned(), Value::from(v))).collect::<serde_json::Map<_,_>>().into();
            }
            if certified {
                if let Some(next) = steps.get(end) {
                    if let Some(diff) = crate::seedlock::public_face_difference(&model, &next["obs"]) {
                        row["nextFaceDifference"] = diff;
                    }
                }
            }
            if screen {
                if let Some(next) = steps.get(end) {
                    let obs = &next["obs"];
                    let matched = public_guard::agrees_with_screen(&model, obs);
                    row["nextScreenAgrees"] = matched.into();
                    if !matched {
                        let hand = obs["hand"].as_array().is_some_and(|h| public_guard::same_faces(h,model.pools.hand.iter().map(|&c| {
                            let face=model.card_at(c); (face.id(),face.upgrade_count())
                        })));
                        row["nextScreenEvidence"] = serde_json::json!({"handFacesMatch":hand,
                            "turn":[model.turn,obs["exam"]["turn"]],"deckCount":[model.pools.deck.len(),obs["deck"].as_array().map(Vec::len)]});
                    }
                    if let Some((old, score)) = &old_repeat {
                        if let (Some(forecast), Some(actual)) = (visible_charges::finite_forecast(&model, &next["obs"]), finite_wire(&next["obs"])) {
                            row["finiteRepeatForecast"] = serde_json::json!({"before":old, "after":forecast, "observed":actual,
                                "beforeScore":score, "changedTurn":model.turn != obs["exam"]["turn"].as_i64().unwrap_or(0) as i32});
                        }
                    }
                    if let Some((old,old_score)) = &old_grant {
                        if let Some(observed) = visible_grants::finite_screen(&next["obs"]) {
                            row["finiteGrantForecast"] = serde_json::json!({"before":old,"after":finite_model(&model),
                                "observed":observed,"beforeScore":old_score,"changedTurn":model.turn != obs["exam"]["turn"].as_i64().unwrap_or(0) as i32});
                        }
                    }
                }
            }
            for (name, prediction) in [("score", model.score_of()), ("stamina", model.stamina), ("block", model.block)] {
                let observed = after[name].as_i64().ok_or_else(|| format!("step {}: missing result.after.{name}", end - 1))?;
                row[name] = serde_json::json!({"predicted": prediction, "observed": observed, "diff": i64::from(prediction) - observed});
            }
        }
        rows.push(row);
        tracked.record_action(obs, act);
        for select in &steps[i + 1..end] {
            tracked.observe(&select["obs"]);
            tracked.record_action(&select["obs"], &select["action"]);
        }
        i = end;
    }
    Ok(serde_json::json!({"id": replay["id"], "commands": rows}))
}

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
            tracked.sync_seed(idx, obs, loadout, &public, 1200, false);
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
