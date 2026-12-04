//! Offline upper bound, not a historical bank, a reusable suffix, or a live policy.
use super::*;
use serde_json::json;

mod strata;

struct Visible {
    turn: i32,
    deck_len: usize,
    hand: Vec<(Box<str>, i32)>,
    counters: [i32; 5],
}

impl Visible {
    fn project(e: &Engine) -> Self {
        Self { turn: e.turn, deck_len: e.pools.deck.len(), hand: e.pools.hand.iter().map(|&c| {
            let card = e.card_at(c);
            (card.id().into(), card.upgrade_count())
        }).collect(), counters: [e.score_of(), e.stamina, e.block, e.play_count, e.remaining_plays()] }
    }

    fn matches(&self, obs: &Value) -> (bool, bool) {
        let Some(hand) = obs["hand"].as_array() else { return (false, false) };
        let faces = self.hand.iter().map(|(id, up)| (id.as_ref(), *up));
        let weak = obs["exam"]["turn"].as_i64() == Some(self.turn.into())
            && obs["deck"].as_array().map(Vec::len) == Some(self.deck_len)
            && public_guard::same_faces(hand, faces.clone());
        (weak, weak && faces.zip(hand).all(|(f, c)| Some(f) == public_guard::face(c))
            && ["score", "stamina", "block", "plays", "playable"].iter().zip(self.counters)
                .all(|(&k, v)| obs["num"][k].as_i64() == Some(v.into())))
    }
}

#[derive(Default)]
struct Bank {
    size: usize,
    advanced: Vec<Visible>,
    unresolved: usize,
    illegal: usize,
    unsupported: usize,
    frozen_us: u128,
}

fn sync(idx: &BenchMasterIndex, loadout: &Value, obs: &Value, tracked: &mut ObsTracker) -> R<Engine> {
    let (base, _, _) = hydrate_with_shadow(idx, obs, loadout, tracked)?;
    tracked.sync_shadow(&base);
    sync_replay_tracker(idx, loadout, obs, &base, tracked, true, |_| {});
    Ok(base)
}

fn menu(obs: &Value) -> Option<&[Value]> { obs["legal"].as_array().filter(|m| !m.is_empty()).map(Vec::as_slice) }

#[derive(Clone, Copy)]
enum Miss { Illegal, Unresolved, Unsupported }

// Execute only what was issued. No new prompt answer or later screen can
// rescue a prediction. The caller owns this replay-validated candidate board.
fn advance_issued(e: &mut Engine, obs: &Value, action: &Value, choices: &[Vec<usize>]) -> Result<(), Miss> {
    let code = crate::seedlock::obs_action_to_engine_code(e, obs, action).ok_or(Miss::Illegal)?;
    if code >= 0 {
        let slot = code as usize;
        let wire = obs["hand"].get(slot).and_then(public_guard::face);
        if wire.is_none() || e.pools.hand.get(slot).map(|&c| {
            let card = e.card_at(c); (card.id(), card.upgrade_count())
        }) != wire { return Err(Miss::Illegal); }
        if !e.can_play_card(slot).map_err(|_| Miss::Unsupported)? { return Err(Miss::Illegal); }
    }
    match e.step_with_selects(code, choices.to_vec()) {
        Ok(()) if e.unsupported.is_empty() => Ok(()),
        Err(s) if s.starts_with("SELECT_REQUIRED ") || s.starts_with("invalid Select ") || s.starts_with("used ") => Err(Miss::Unresolved),
        _ => Err(Miss::Unsupported),
    }
}

// No successor observation, result, or replay object is in scope here.
fn freeze(tracked: &ObsTracker, base: &Engine, obs: &Value, action: &Value, choices: &[Vec<usize>], offset: u32) -> Bank {
    let mut snapshot = tracked.seed_tracker.clone();
    let worlds = snapshot.public_worlds(base, 16, offset, Instant::now() + Duration::from_millis(100));
    let mut bank = Bank { size: worlds.len(), advanced: Vec::with_capacity(worlds.len()), ..Default::default() };
    for mut e in worlds {
        match advance_issued(&mut e, obs, action, choices) {
            Ok(()) => bank.advanced.push(Visible::project(&e)),
            Err(Miss::Illegal) => bank.illegal += 1,
            Err(Miss::Unresolved) => bank.unresolved += 1,
            Err(Miss::Unsupported) => bank.unsupported += 1,
        }
    }
    bank
}

pub(super) fn cover(idx: &BenchMasterIndex, loadout: &Value, replay: &Value, at: usize, tapes: u8, spread: bool) -> R<Value> {
    if tapes != 4 { return Err("public bank comparisons require four planner offsets".into()); }
    let start = Instant::now();
    let steps = replay["steps"].as_array().ok_or("missing public replay steps")?;
    let prior = steps.get(..at).ok_or("requested prefix absent")?;
    let mut report = if spread {
        json!({"schema":"bank-strata.v1","id":replay["id"],"step":at,"parentStep":null,"tapes":[]})
    } else {
        json!({"schema":"ba-carry.v1", "id":replay["id"], "step":at, "parentStep":null, "childCertified":false,
            "scope":"offline bank upper bound; elapsed microseconds from prefix reconstruction start", "tapes":[]})
    };
    let Some(parent) = prior.iter().rposition(|s| s["action"][0] != "select") else {
        report["status"] = "no-prior-command".into(); return Ok(report);
    };
    report["parentStep"] = parent.into();
    let mut tracked = ObsTracker::default();
    tracked.seed_tracker.online_hosted = true;
    for (i, s) in prior[..parent].iter().enumerate() {
        let (obs, a) = (&s["obs"], &s["action"]);
        let m = menu(obs).filter(|m| m.contains(a)).ok_or_else(|| format!("step {i}: missing or illegal receipt"))?;
        tracked.observe(obs);
        if m[0][0] != "select" { sync(idx, loadout, obs, &mut tracked)?; }
        tracked.record_action(obs, a);
    }
    let (obs, action) = (&prior[parent]["obs"], &prior[parent]["action"]);
    if !menu(obs).is_some_and(|m| m[0][0] != "select" && m.contains(action)) {
        report["status"] = "illegal-or-missing-parent".into(); return Ok(report);
    }
    tracked.observe(obs);
    let base = sync(idx, loadout, obs, &mut tracked)?;
    let selects = &prior[parent + 1..];
    let choices = selects.iter().map(|s| {
        let a = &s["action"];
        menu(&s["obs"]).filter(|m| m[0][0] == "select" && m.contains(a))?;
        serde_json::from_value::<Vec<usize>>(a[1].clone()).ok()
    }).collect::<Option<Vec<_>>>();
    let Some(choices) = choices else { report["status"] = "unresolved-select-receipt".into(); return Ok(report) };
    if spread {
        tracked.seed_tracker.finish_probe_audit(obs, Instant::now() + Duration::from_secs(1));
    }
    let locked = tracked.seed_tracker.is_locked();
    let failed = tracked.seed_tracker.failed;
    report["issuedAction"] = action.clone();
    report["explicitSelects"] = choices.len().into();
    report["parentLocked"] = locked.into();
    report["parentFailed"] = failed.into();
    if spread {
        let Some(worlds) = tracked.seed_tracker.audited_price_worlds() else {
            report["status"] = "no-complete-price-bank".into();
            report["candidateCount"] = tracked.seed_tracker.candidate_count().into();
            return Ok(report);
        };
        let frozen = strata::freeze(worlds, obs, action, &choices);
        report["frozenUs"] = json!(start.elapsed().as_micros());
        // Only the parent's observations and issued wire receipts were
        // available to both forecasts and the disjoint reference above.
        frozen.settle(&mut report, steps.get(at).and_then(|s| s.get("obs")));
        return Ok(report);
    }
    let banks: Vec<_> = (0..tapes).map(|j| {
        let offset = PUBLIC_TAPE_START ^ (1 + u32::from(j)).wrapping_mul(0x9e37_79b9);
        let mut b = if locked || failed { Bank::default() } else { freeze(&tracked, &base, obs, action, &choices, offset) };
        b.frozen_us = start.elapsed().as_micros(); b
    }).collect();
    report["frozenUs"] = json!(start.elapsed().as_micros());

    tracked.record_action(obs, action);
    for s in selects { tracked.observe(&s["obs"]); tracked.record_action(&s["obs"], &s["action"]); }
    // First access to step `at`. Its action/result and everything beyond it remain unread.
    let child = steps.get(at).and_then(|s| s.get("obs"));
    let mut certified = false;
    let status = match child {
        None => "child-absent",
        Some(o) => {
            tracked.observe(o);
            match menu(o) {
                None => "child-menu-absent",
                Some(m) if m[0][0] == "select" => "unanswered-select",
                Some(m) => match sync(idx, loadout, o, &mut tracked) {
                    Err(_) => "child-unsupported",
                    Ok(base) => {
                        if m.len() >= 3 && !tracked.seed_tracker.is_locked() {
                            tracked.seed_tracker.finish_probe_audit(o, Instant::now() + Duration::from_secs(8));
                            if o["status"].is_array() { tracked.seed_tracker.sync_public_gauges(&base, o["v"] == "uiobs.v2"); }
                        }
                        certified = tracked.seed_tracker.locked_engine.as_ref().is_some_and(|e|
                            crate::seedlock::public_root_codes(e, o, m).len() >= 3 && public_guard::agrees_with_screen(e, o)
                            && Visible::project(e).matches(o).1);
                        if certified { "certified" } else { "uncertified" }
                    }
                },
            }
        }
    };
    report["status"] = status.into();
    report["childCertified"] = certified.into();
    report["certificationFinishedUs"] = json!(start.elapsed().as_micros());
    report["tapes"] = banks.into_iter().enumerate().map(|(offset, b)| {
        let applicable = certified && !locked && !failed && b.size >= 2;
        let comparisons = child.filter(|_| certified).map(|o| b.advanced.iter().fold((0usize, 0usize), |(w,s), v| {
            let (weak,strict) = v.matches(o); (w + usize::from(weak), s + usize::from(strict))
        }));
        let strict = comparisons.map(|p| p.1);
        let eligible = if locked { "prior-locked" } else if failed { "prior-failed" } else if b.size == 0 { "no-worlds" }
            else if b.size == 1 { "single-world" } else if !certified { status } else { "eligible" };
        json!({"tape":offset, "status":eligible, "sampled":!locked && !failed, "bankSize":b.size, "advanced":b.advanced.len(),
            "illegalOrUnmatched":b.illegal, "unsupported":b.unsupported, "unresolvedSelect":b.unresolved,
            "errors":b.illegal + b.unsupported + b.unresolved, "frozenUs":b.frozen_us,
            "weakMatches":comparisons.map(|p| p.0), "strictMatches":strict,
            "strictCovered":if applicable && (strict != Some(0) || b.advanced.len() == b.size) { strict.map(|n| n > 0) } else { None }})
    }).collect::<Vec<_>>().into();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weak_cover_is_not_an_ordered_counter_match() {
        let v = Visible { turn:2, deck_len:0, hand:vec![("a".into(),1),("b".into(),0)], counters:[9,3,2,1,0] };
        let mut o = json!({"exam":{"turn":2}, "deck":[], "hand":[{"id":"b"},{"id":"a","u":1}],
            "num":{"score":9,"stamina":3,"block":2,"plays":1,"playable":0}});
        assert_eq!(v.matches(&o), (true,false));
        o["hand"].as_array_mut().unwrap().reverse();
        assert_eq!(v.matches(&o), (true,true));
        o["num"].as_object_mut().unwrap().remove("playable");
        assert_eq!(v.matches(&o), (true,false));
    }
}
