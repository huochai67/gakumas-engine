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
    tracked.seed_tracker.sync_obs(idx, obs, loadout, base, Some(700));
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
        let mut proposals = if mode == ReplayModel::Fast && !tracked.seed_tracker.is_locked() {
            tracked.seed_tracker.public_worlds(&base, 16, PUBLIC_TAPE_START.wrapping_add(i as u32),
                Instant::now() + Duration::from_millis(100))
        } else { Vec::new() };
        let priced = proposals.len();
        let mut public_probe = Some(base);
        let (mut model, source) = match &tracked.seed_tracker.locked_engine {
            Some(e) => (e.clone(), if tracked.seed_tracker.reanchor_count == 0 { "locked" } else { "reanchored" }),
            None if priced == 1 && tracked.seed_tracker.can_price_witness(&proposals[0], 0) =>
                (proposals.pop().unwrap(), "price-witness"),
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
        let outcome = if choices.is_empty() && matches!(source, "locked" | "price-witness") {
            if let Some(n) = tracked.seed_tracker.online_auto_deck_hold() {
                engine_core::search::replay_hosted_command(&mut model, code, n, None).map(|used| {
                    if used.ranked_hold { row["hostedImplicitHold"] = true.into(); }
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
            let certified = mode == ReplayModel::Fast && matches!(source, "locked" | "price-witness");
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
