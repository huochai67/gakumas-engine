//! A two-turn example where the whole visible history is equal but optimal
//! first plays differ. Use the actual master, native shuffle and local judge.
//! It is an information test, not a lower bound on the loss in core120.
use engine_bench::{BenchMasterIndex, BenchProblem, LocalJudge};
use engine_core::Master;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

// Recreate each branch from its seed. No solver, time cutoff or model score
// participates in the comparison. There is exactly one command per turn.
fn best_finishes(
    index: &BenchMasterIndex,
    problem: &BenchProblem,
    seed: u32,
    opening: &Value,
) -> Vec<i32> {
    let new = || LocalJudge::new(index, problem, seed).unwrap();
    assert_eq!(new().public_obs(), *opening);
    let mut values = Vec::new();
    for first in opening["legal"].as_array().unwrap() {
        let mut after = new();
        after.step(first).unwrap();
        let next = after.public_obs();
        assert_eq!(next["exam"]["turn"], 2);
        let best = next["legal"]
            .as_array()
            .unwrap()
            .iter()
            .map(|second| {
                let mut judge = new();
                judge.step(first).unwrap();
                judge.step(second).unwrap();
                assert!(judge.is_finished());
                judge.score()
            })
            .max()
            .unwrap();
        values.push(best);
    }
    values
}

#[test]
#[ignore = "requires data/master.gkmp"]
fn identical_public_openings_can_require_different_optimal_actions() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/master.gkmp");
    let index = BenchMasterIndex::build(Arc::new(Master::open(&path).unwrap()));
    let hit = "p_card-00-act-0_001"; // 9
    let focus = "p_card-01-men-1_024"; // +3 concentration
    let double = "p_card-01-act-0_028+1"; // 9 twice, requires concentration >= 3
    let block = "p_card-00-men-0_003";
    let problem = BenchProblem {
        id: "two-turns".into(),
        name: String::new(),
        core: false,
        plan: "PLAN1".into(),
        stage: "mid1".into(),
        turns: 2,
        seeds: vec![44, 127],
        loadout: json!({
            "produce_id": "training",
            "deck_cards": [hit, focus, double, block, hit, block, block],
            "score_bonus_permils": [1000, 1000, 1000]
        }),
        raw: Value::Null,
    };
    let obs = LocalJudge::new(&index, &problem, 44).unwrap().public_obs();
    assert_eq!(
        obs["legal"],
        json!([["play", 0], ["play", 1], ["play", 2], ["end"]])
    );
    assert_eq!(obs["hand"][0]["id"], hit);
    assert_eq!(obs["hand"][1]["id"], focus);
    assert_eq!(obs["hand"][2]["id"], block);

    // The second draw includes the conditional double hit only on seed 44.
    let x = best_finishes(&index, &problem, 44, &obs);
    let y = best_finishes(&index, &problem, 127, &obs);
    assert_eq!(x, [18, 24, 9, 9]);
    assert_eq!(y, [18, 12, 9, 9]);
    let common = x.iter().zip(&y).map(|(a, b)| a * b).max().unwrap();
    let informed = x.iter().max().unwrap() * y.iter().max().unwrap();
    assert_eq!((common, informed), (324, 432));
}
