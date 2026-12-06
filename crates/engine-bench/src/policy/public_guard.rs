//! A circuit breaker for using a speculative route. This gate can discard a model;
//! it never produces, ranks or retries hidden-state candidates.
use engine_core::Engine;
use serde_json::Value;

#[derive(Clone, Default)]
pub(super) struct PublicGuard {
    retired: Option<&'static str>,
    // A Select is a continuation of its parent, possibly on a different turn.
    pub(super) public_parent: bool,
}

impl PublicGuard {
    pub(super) fn retired(&self) -> bool { self.retired.is_some() }

    pub(super) fn retire(&mut self, reason: &'static str) {
        self.retired.get_or_insert(reason);
    }

    pub(super) fn reason(&self) -> Option<&'static str> { self.retired }
}

pub(super) fn face(card: &Value) -> Option<(&str, i32)> {
    let id = card.get("id")?.as_str()?;
    let up = match card.get("u") { None => 0, Some(v) => i32::try_from(v.as_i64()?).ok()? };
    Some((id, up))
}

// Hands are small. Matching multiplicities avoids both heap allocation and mistaking a
// benign slot reorder for a contradiction. An unknown card is not positive evidence.
pub(super) fn same_faces<'a>(hand: &[Value], predicted: impl ExactSizeIterator<Item = (&'a str, i32)> + Clone) -> bool {
    if predicted.len() != hand.len() { return false; }
    if predicted.clone().zip(hand).all(|(p, c)| Some(p) == face(c)) { return true; }
    for (i, c) in hand.iter().enumerate() {
        let Some(k) = face(c) else { return false; };
        if hand[..i].iter().any(|v| face(v) == Some(k)) { continue; }
        if predicted.clone().filter(|&p| p == k).count() != hand[i..].iter().filter(|v| face(v) == Some(k)).count() { return false; }
    }
    true
}

pub(super) fn agrees_with_screen(model: &Engine, obs: &Value) -> bool {
    obs["exam"]["turn"].as_i64() == Some(i64::from(model.turn))
        && obs["deck"].as_array().is_some_and(|d| d.len() == model.pools.deck.len())
        && obs["hand"].as_array().is_some_and(|h| same_faces(h, model.pools.hand.iter().map(|&c| {
            let card = model.card_at(c);
            (card.id(), card.upgrade_count())
        })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn contradicted_and_exhausted_routes_still_choose_the_scoring_public_action() {
        use crate::policy::{decide_action, hydrate_with_shadow, ObsTracker, PimcConfig};
        use crate::problem::BenchMasterIndex;
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["gain"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamLesson","effectValue1":75,"effectCount":1}]);
        let idx = BenchMasterIndex::build(std::sync::Arc::new(Master::from_pack(data!({"version":2,"tables":tables,"rules":{}})).unwrap()));
        let obs = json!({"exam":{"turn":1,"limit":1,"types":[1],"permil":[1000,1000,1000],"plan":2},
            "num":{"score":0,"stamina":20,"max_stamina":20,"block":0,"plays":0,"playable":1},
            "hand":[],"deck":[],"grave":[],"lost":[],"hold":[],"status":[],"drinks":["juice"],"legal":[["end"],["drink",0]]});
        let loadout = json!({});
        let cfg = PimcConfig { mode:"seedlock-fast".into(), budget_ms:200, worlds:8, threads:1, ..Default::default() };
        for reason in ["public-contradiction", "model-exhausted", "episode-budget"] {
            let mut t = if reason == "episode-budget" {
                ObsTracker::for_episode(std::time::Instant::now() - std::time::Duration::from_secs(31))
            } else { ObsTracker::default() };
            t.observe(&obs);
            if reason == "public-contradiction" {
                let (mut inconsistent, _, _) = hydrate_with_shadow(&idx, &obs, &loadout, &t).unwrap();
                inconsistent.turn += 1;
                t.seed_tracker.initialized = true;
                t.seed_tracker.locked_engine = Some(inconsistent);
            } else if reason == "model-exhausted" {
                t.seed_tracker.failed = true;
            }
            let d = decide_action(&idx, &obs, &loadout, &mut t, &mut 77, &cfg).unwrap();
            assert_eq!(d.action, json!(["drink",0]));
            assert_eq!(d.meta["publicCause"], reason);
            assert!(t.public_guard.retired() && !t.seed_tracker.is_locked());
            // A new turn cannot revive a contradicted route.
            let mut next = obs.clone();
            next["exam"] = json!({"turn":2,"limit":2,"types":[1,1],"permil":[1000,1000,1000],"plan":2});
            t.observe(&next);
            let again = decide_action(&idx, &next, &loadout, &mut t, &mut 99, &cfg).unwrap();
            assert_eq!(again.action, json!(["drink",0]));
            assert_eq!(again.meta["publicCause"], reason);
        }
    }

    #[test]
    fn exhausted_episode_with_nonterminal_menu_does_not_sample_or_roll_out() {
        use crate::policy::{decide_action, ObsTracker, PimcConfig};
        use crate::problem::BenchMasterIndex;
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["gain"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamLesson","effectValue1":75,"effectCount":1}]);
        let idx = BenchMasterIndex::build(std::sync::Arc::new(
            Master::from_pack(data!({"version":2,"tables":tables,"rules":{}})).unwrap()));
        let obs = json!({"exam":{"turn":1,"limit":6,"types":[1,1,1,1,1,1],"permil":[1000,1000,1000],"plan":2},
            "num":{"score":0,"stamina":20,"max_stamina":20,"block":0,"plays":0,"playable":1},
            "hand":[],"deck":[],"grave":[],"lost":[],"hold":[],"status":[],"drinks":["juice"],
            "legal":[["drink",0],["end"]]});
        let cfg = PimcConfig { mode:"seedlock-fast".into(), budget_ms:200, threads:1, ..Default::default() };
        let mut tracker = ObsTracker::for_episode(
            std::time::Instant::now() - std::time::Duration::from_secs(31));
        tracker.observe(&obs);
        let mut rng = 77;
        let decision = decide_action(&idx, &obs, &json!({}), &mut tracker, &mut rng, &cfg).unwrap();
        assert!(obs["legal"].as_array().unwrap().contains(&decision.action));
        assert_eq!(decision.rollouts, 0);
        // The public random tape must not advance for sampling a world or starting a search.
        assert_eq!(rng, 77);
        assert_eq!(decision.meta["publicCause"], "episode-budget");
        assert!(tracker.public_guard.public_parent);
        assert!(tracker.public_guard.retired());
        assert!(!tracker.seed_tracker.initialized);
        assert!(tracker.shadow_engine.is_some());
    }

    #[test]
    fn reordered_visible_duplicates_match_but_replaced_or_upgraded_copies_do_not() {
        let hand = [json!({"id":"a"}), json!({"id":"b"}), json!({"id":"a","u":1})];
        assert!(same_faces(&hand, [("a",1), ("a",0), ("b",0)].into_iter()));
        assert!(!same_faces(&hand, [("a",1), ("b",0), ("b",0)].into_iter()));
        assert!(!same_faces(&hand, [("a",1), ("a",1), ("b",0)].into_iter()));
    }
}
