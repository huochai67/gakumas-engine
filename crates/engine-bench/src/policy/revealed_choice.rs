//! A UI may finish an action without issuing a separate Select request. Use a
//! uniquely *revealed* held card to restore the public shadow, never to price the
//! previous action or to update any hidden-state tracker.
use super::public_guard::{agrees_with_screen, face, same_faces};
use engine_core::Engine;
use serde_json::Value;

fn unique_pick(prompt: &Value, n_prior: usize, id: &str, up: i32) -> Option<usize> {
    if prompt["ordinal"].as_u64()? != n_prior as u64 || prompt["min"].as_i64()? != 1 || prompt["max"].as_i64()? != 1 { return None; }
    let mut matches = prompt["candidates"].as_array()?.iter().enumerate().filter(|(_, c)| {
        c["id"].as_str() == Some(id) && c["upgradeCount"].as_i64().unwrap_or(0) == i64::from(up)
    });
    let i = matches.next()?.0;
    matches.next().is_none().then_some(i)
}

pub(super) fn restore(parent: &Engine, action: i32, prior: &[Vec<usize>], error: &str, obs: &Value) -> Option<Engine> {
    if obs["v"].as_str()? != "uiobs.v2" || obs["exam"]["turn"].as_i64()? != i64::from(parent.turn) { return None; }
    let held = obs["hold"].as_array()?;
    if held.len() != parent.pools.hold.len() + 1 { return None; }
    let old_held = parent.pools.hold.iter().map(|&h| { let c = parent.card_at(h); (c.id(), c.upgrade_count()) });
    // Require exactly one addition, no disappearance or change of any existing copy.
    let mut added = None;
    for (i, v) in held.iter().enumerate() {
        let k = face(v)?;
        if held[..i].iter().any(|other| face(other) == Some(k)) { continue; }
        let now = held[i..].iter().filter(|other| face(other) == Some(k)).count();
        let before = old_held.clone().filter(|&p| p == k).count();
        match now.checked_sub(before)? {
            0 => (), 1 if added.is_none() => added = Some(k), _ => return None,
        }
    }
    let (id, up) = added?;
    let prompt: Value = serde_json::from_str(error.strip_prefix("SELECT_REQUIRED ")?).ok()?;
    let choice = unique_pick(&prompt, prior.len(), id, up)?;
    let mut picks = prior.to_vec();
    picks.push(vec![choice]);
    let mut trial = parent.clone();
    trial.step_with_selects(action, picks).ok()?;
    let num = &obs["num"];
    if !agrees_with_screen(&trial, obs) || num["score"].as_i64()? != i64::from(trial.score_of())
        || num["stamina"].as_i64()? != i64::from(trial.stamina) || num["block"].as_i64()? != i64::from(trial.block)
        || num["plays"].as_i64()? != i64::from(trial.play_count) { return None; }
    for (name, pile) in [("hold", &trial.pools.hold), ("deck", &trial.pools.deck), ("grave", &trial.pools.grave), ("lost", &trial.pools.lost)] {
        if !same_faces(obs[name].as_array()?, pile.iter().map(|&h| { let c = trial.card_at(h); (c.id(), c.upgrade_count()) })) { return None; }
    }
    Some(trial)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn visible_choice_requires_one_matching_physical_candidate_and_prompt() {
        let mut p = json!({"ordinal":1,"min":1,"max":1,"candidates":[{"id":"a","upgradeCount":0},{"id":"a","upgradeCount":1}]});
        assert_eq!(unique_pick(&p, 1, "a", 1), Some(1));
        assert_eq!(unique_pick(&p, 0, "a", 1), None);
        p["candidates"][0]["upgradeCount"] = 1.into();
        assert_eq!(unique_pick(&p, 1, "a", 1), None);
    }
}
