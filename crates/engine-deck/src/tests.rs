use super::*;
use engine_core::{data, master_pack::REQUIRED_TABLES};
use std::time::Duration;

fn card(id: &str) -> Cell {
    data!({"id":id,"upgradeCount":0})
}

fn fixture() -> (Arc<Master>, Context) {
    let mut tables = data!({});
    for &name in REQUIRED_TABLES {
        tables[name] = data!([]);
    }
    tables["ProduceExamEffect"] = data!([
        {"id":"setup","effectType":"ExamBlock","effectValue1":1,"effectCount":1},
        {"id":"pay","effectType":"ExamAggressive","effectValue1":100,"effectCount":1},
        {"id":"hit","effectType":"ExamAggressive","effectValue1":35,"effectCount":1}
    ]);
    tables["ProduceExamTrigger"] = data!([{"id":"ready","fieldStatusTypes":["BlockUp"],"fieldStatusValues":[1],"fieldStatusCheckTypes":[""]}]);
    tables["ProduceCard"] = data!([
        {"id":"starter","searchTag":"starter"}, {"id":"trouble","rarity":"N"},
        {"id":"plain","playEffects":[{"produceExamEffectId":"hit"}]},
        {"id":"prepare","playEffects":[{"produceExamEffectId":"setup"}]},
        {"id":"finish","planType":"Plan3","noDeckDuplication":true,"playProduceExamTriggerId":"ready","playEffects":[{"produceExamEffectId":"pay"}]},
        {"id":"finish","upgradeCount":1,"planType":"Plan3","noDeckDuplication":true,"playProduceExamTriggerId":"ready","playEffects":[{"produceExamEffectId":"pay"}]},
        {"id":"converted","planType":"Plan3"}, {"id":"locked","planType":"Plan3","unlockProducerLevel":75},
        {"id":"foreign","planType":"Plan2"}
    ]);
    tables["ProduceCardPool"] = data!([{"id":"p_random_pool-all-upgrade_1","produceCardRatios":[
        {"id":"finish"},{"id":"foreign"},{"id":"locked"},{"id":"converted"}]}]);
    let master = Master::from_pack(
        data!({"version":2,"rules":{"handLimit":5,"turnStartDistribute":5},"tables":tables}),
    )
    .unwrap();
    let ctx = Context {
        produce_id: "produce-005".into(),
        exam: data!({"planType":"Plan3","limitTurn":1,"drawPerTurn":5,"playPerTurn":2}),
        deck: vec![card("starter"), card("trouble")],
        candidates: vec![card("plain"), card("prepare")],
        guaranteed_cards: vec![],
        producer_level: 73,
        blocked: HashSet::from(["converted".to_owned()]),
        future: vec![Day::Lesson],
    };
    (Arc::new(master), ctx)
}

fn decide(m: Arc<Master>, ctx: Context, threads: usize) -> Decision {
    Mean::new(threads)
        .unwrap()
        .choose(m, ctx, 8, 1357, Instant::now() + Duration::from_secs(10))
        .unwrap()
}

#[test]
fn a_weak_setup_wins_only_with_a_reachable_payoff() {
    let (master, mut ctx) = fixture();
    forecast::project(&master, &mut ctx).unwrap();
    assert_eq!(ctx.deck, [card("trouble")]);
    let result = decide(master, ctx, 2);
    assert_eq!(result.eligible_families, 1);
    assert_eq!(result.means, [35., 100.]);
    assert_eq!(result.choice, 1);
    let (master, mut ctx) = fixture();
    ctx.future.clear();
    let result = decide(master, ctx, 1);
    assert_eq!(result.means, [35., 0.]);
    assert_eq!(result.choice, 0);
}

#[test]
fn current_take_preempts_unique_gift_without_revoking_other_grants() {
    let (master, mut ctx) = fixture();
    ctx.future.clear();
    ctx.candidates.push(card("finish"));
    ctx.guaranteed_cards
        .push(data!({"id":"finish","upgradeCount":1}));
    ctx.blocked.insert("finish".into());
    let result = decide(master, ctx, 2);
    assert_eq!(result.guaranteed, [1, 1, 0]);
    assert_eq!(result.means, [35., 100., 0.]);
}

#[test]
fn no_partial_world_or_later_fast_worker_can_change_a_choice() {
    let mut totals = [0, 0];
    let mut n = 0;
    accumulate(
        &mut totals,
        &mut n,
        vec![Some(vec![0, 5]), None, Some(vec![100, 0])],
    );
    assert_eq!((totals, n), ([0, 5], 1));
    let (master, ctx) = fixture();
    let solver = Mean::new(1).unwrap();
    assert!(solver
        .choose(master, ctx, 8, 111, Instant::now())
        .unwrap_err()
        .contains("expired"));
}

#[test]
fn forecast_pool_cannot_duplicate_a_restricted_copy() {
    let (master, mut ctx) = fixture();
    ctx.guaranteed_cards.push(card("finish"));
    let err = Mean::new(2)
        .unwrap()
        .choose(master, ctx, 8, 9, Instant::now() + Duration::from_secs(5))
        .unwrap_err();
    assert!(err.contains("exhausted future card pool"));
}
