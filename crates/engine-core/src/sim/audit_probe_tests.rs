use crate::{data, Cell, Engine, Master};
use std::sync::Arc;

fn empty_tables() -> Cell {
    let mut tables = data!({});
    for &table in crate::master_pack::REQUIRED_TABLES {
        tables[table] = data!([]);
    }
    tables
}

fn recorded_play() -> Vec<Cell> {
    let mut tables = empty_tables();
    tables["ProduceCardSearch"] = data!([
        {"id":"reserve","cardPositionType":"ProduceCardPositionType_Deck"}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id":"another","effectType":"ProduceExamEffectType_ExamPlayableValueAdd","effectCount":2},
        {"id":"launch","effectType":"ProduceExamEffectType_ExamForcePlayCardSearch","produceCardSearchId":"reserve","pickRangeType":"PickRangeType_All"},
        {"id":"finish","effectType":"ProduceExamEffectType_ExamAggressive","effectValue1":40}
    ]);
    tables["ProduceCard"] = data!([
        {"id":"starter","stamina":3,"playEffects":[{"produceExamEffectId":"another"},{"produceExamEffectId":"launch"}]},
        {"id":"finisher","stamina":5,"playEffects":[{"produceExamEffectId":"finish"}]}
    ]);
    let master = Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap();
    let mut engine = Engine::new(Arc::new(master), data!({
        "audit":true,"skipInitialTurnStart":true,"startTurn":2,"limitTurn":4,"limitBorder":35,
        "randomState":123456,"maxStamina":28,"stamina":17,"autoEndTurn":false,
        "initialHand":[{"id":"starter","guid":42,"upgradeCount":"0","fixedDeckOrder":"4","captured":true}],
        "deck":[{"id":"finisher","guid":"forced-copy","upgrade":"+","customizeCount":0}],
        "preStatuses":[{"id":"custom-review","kind":"review","value":7,"turns":12}],
        "drinks":[{"id":"tea","label":"reserve"}]
    })).unwrap();
    engine.apply_command(&data!({"op":"play","index":0,"historyType":1,
        "historyActions":[{"type":1,"indexes":[0]}]})).unwrap();
    engine.take_probes()
}

// Entire command trace captured from the pre-SimCore Engine (015c753), not
// reconstructed with today's snapshot serializer. The forced finisher crosses
// the score border before placement, so its `after` is the pre-effect frame.
#[test]
fn public_audit_probes_match_015c753_forced_score_boundary() {
    let expected: Cell = serde_json::from_str(include_str!("audit_probe_015c753.json")).unwrap();
    assert_eq!(Cell::array(recorded_play()), expected);
}

#[test]
fn unresolved_card_reference_is_not_an_unmodeled_effect() {
    let mut tables = empty_tables();
    tables["ProduceCard"] = data!([{"id":"mixed","stamina":2,"playEffects":[
        {"produceExamEffectId":"hit"},{"produceExamEffectId":"absent"},{"produceExamEffectId":"future"}
    ]}]);
    tables["ProduceExamEffect"] = data!([
        {"id":"hit","effectType":"ExamAggressive","effectValue1":3},
        {"id":"future","effectType":"ProduceExamEffectType_Future"}
    ]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    let opening = data!({"audit":true,"skipInitialTurnStart":true,"startTurn":1,"limitTurn":2,
        "initialHand":[{"id":"mixed"}],"stamina":10,"autoEndTurn":false});
    let mut strict_opening = opening.clone();
    strict_opening["strict"] = true.into();
    let mut strict = Engine::new(Arc::clone(&master), strict_opening).unwrap();
    assert_eq!(strict.step(0).unwrap_err(), "unresolved play effect on mixed#0: [\"absent\"]");
    let partial = strict.snapshot(true);
    assert_eq!(partial["stamina"], data!(8));
    assert_eq!(partial["playCount"], data!(1));
    assert_eq!(partial["score"], data!(0));
    assert_eq!(partial["unsupported"], data!([]));

    let mut loose = Engine::new(master, opening).unwrap();
    loose.step(0).unwrap();
    let probes = loose.take_probes();
    assert_eq!(probes[0]["after"]["score"], data!(3));
    assert_eq!(probes[0]["after"]["unsupported"],
        data!(["unsupported effect type ProduceExamEffectType_Future (effect future)"]));
}

#[test]
fn created_card_keeps_native_wire_guid_and_creation_shape() {
    let mut tables = empty_tables();
    tables["ProduceExamEffect"] = data!([{"id":"spawn","effectType":"ExamCardCreateId",
        "targetProduceCardId":"token","pickCountMin":1,"pickCountMax":1,"movePositionType":"Hand"}]);
    tables["ProduceCard"] = data!([
        {"id":"maker","playEffects":[{"produceExamEffectId":"spawn"}]},
        {"id":"token","name":"Tea","stamina":2}
    ]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap());
    let mut e = Engine::new(master, data!({"audit":true,"skipInitialTurnStart":true,"startTurn":1,
        "playPerTurn":2,"autoEndTurn":false,"initialHand":[{"id":"maker"}],
        "nativeCreatedCards":[{"id":"token","guid":12345}]})).unwrap();
    e.apply_command(&data!({"op":"play","index":0})).unwrap();
    let probe = e.take_probes().pop().unwrap();
    assert_eq!(probe["after"]["pools"]["hand"][0],
        data!({"id":"token","guid":12345,"_uid":1,"upgradeCount":0}));
    e.apply_command(&data!({"op":"play","index":0})).unwrap();
    assert_eq!(e.take_probes()[0]["playedGuid"], data!(12345));
}
