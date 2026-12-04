//! Offline diagnosis of a saved hosted replay. Recorded commands are labels here, never policy inputs.
use super::*;

/// Replay each command from the model available at that step. A Select is part of its parent
/// command, not an independent state transition. Results are the server's after-action fields.
pub fn check(idx: &BenchMasterIndex, loadout: &Value, replay: &Value) -> R<Value> {
    check_impl(idx, loadout, replay, false)
}

/// Public-model diagnostics: no candidate tracking; compare timer reconciliation and
/// the succeeding public observation with the actual recorded command held constant.
pub fn check_screen(idx: &BenchMasterIndex, loadout: &Value, replay: &Value) -> R<Value> {
    check_impl(idx, loadout, replay, true)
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

fn check_impl(idx: &BenchMasterIndex, loadout: &Value, replay: &Value, screen: bool) -> R<Value> {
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
        if !screen { tracked.seed_tracker.sync_obs(idx, obs, loadout, &base, None); }
        let mut public_probe = Some(base);
        let (mut model, source) = match &tracked.seed_tracker.locked_engine {
            Some(e) => (e.clone(), if tracked.seed_tracker.reanchor_count == 0 { "locked" } else { "reanchored" }),
            None => (public_probe.take().unwrap(), if screen { "screen-unordered" } else { "public-unordered" }),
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
                        e.status_turns(spec.kind)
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
                if obs["status"].is_array() && crate::seedlock::correct_public_gauges(&mut model, &public, false) {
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
        if let Err(e) = model.step_with_selects(code, choices) {
            if screen && end == i+1 && code < -1 && e.starts_with("SELECT_REQUIRED ") {
                if let Some(forecast) = tracked.shadow_engine.as_ref()
                    .and_then(|p| unprompted_drink(p,code,steps.get(end).map(|s| &s["obs"]))) {
                    row["nativeUnpromptedDrink"] = forecast;
                }
            }
            row["error"] = Value::String(e);
        } else {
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
