use super::features::{features, Feature, Feature::*, KEYS};
use super::tables::{Tables, Term, Weight};
use super::{AutoBoard, NativeAuto};
use crate::{data, master_pack, Cell, Master};
use std::sync::Arc;

fn master(mut tables: Cell) -> Arc<Master> {
    for &name in master_pack::REQUIRED_TABLES {
        if tables[name].is_null() {
            tables[name] = data!([]);
        }
    }
    Arc::new(
        Master::from_pack(data!({
            "version":2, "rules":{"handLimit":5,"fullPowerAutoEntry":10}, "tables":tables
        }))
        .unwrap(),
    )
}

fn evaluation_rows(term: i32) -> Cell {
    Cell::array(
        KEYS.iter()
            .map(|&key| {
                data!({"type":"AutoPlay","examEffectType":"test","remainingTerm":term,
            "evaluationType":key,"evaluation":0,"examStatusEnchantCoefficientPermil":0})
            })
            .collect(),
    )
}

fn contest_board(tables: Cell, hand: Cell, deck: Cell) -> AutoBoard {
    AutoBoard::from_opening_cell(master(tables), data!({
        "startTurn":1,"limitTurn":5,"stamina":30,"maxStamina":30,"playPerTurn":3,
        "autoEndTurn":false,"drawPerTurn":1,"examType":"Contest","autoSelectContext":{"examType":"Contest"},
        "attributePermils":{"vocal":1000,"dance":1000,"visual":1000},
        "initialHand":hand,"deck":deck
    })).unwrap()
}

fn auto_tables() -> Cell {
    data!({
        "ProduceExamAutoEvaluation":evaluation_rows(-1),
        "ProduceExamAutoGrowEffectEvaluation":[
            {"type":"AutoPlay","examEffectType":"test","remainingTerm":-1,
             "growEffectType":"LessonCountAdd","evaluation":8}
        ]
    })
}

#[test]
fn resource_rules_require_an_export_and_reject_only_autoplay_rows() {
    let mut tables = auto_tables();
    let resource = "ProduceExamAutoResourceEvaluation";
    let load = |rows| NativeAuto::load(&master(rows));
    assert!(load(tables.clone()).err().unwrap().contains(resource));
    tables[resource] = data!([]);
    load(tables.clone()).unwrap();
    tables[resource] = data!([{"type":"Other"}]);
    load(tables.clone()).unwrap();
    tables[resource] = data!([{"type":"AutoPlay","addition":5}]);
    assert!(load(tables).err().unwrap().contains("resource-conditioned"));
}

#[test]
fn reserved_and_unknown_rules_cannot_silently_change_the_evaluation_contract() {
    let mut tables = auto_tables();
    tables["ProduceExamAutoResourceEvaluation"] = data!([]);
    let index = KEYS
        .iter()
        .position(|&key| key == "ExamMetamorphose")
        .unwrap();
    let failure = |rows| NativeAuto::load(&master(rows)).err().unwrap();
    tables["ProduceExamAutoEvaluation"][index]["evaluation"] = data!(1);
    tables["ProduceExamAutoEvaluation"][index]["examStatusEnchantCoefficientPermil"] = data!(1);
    NativeAuto::load(&master(tables.clone())).unwrap();
    tables["ProduceExamAutoEvaluation"][index]["evaluation"] = data!(5);
    assert!(failure(tables.clone()).contains("ExamMetamorphose"));
    tables["ProduceExamAutoEvaluation"][index]["evaluationType"] = data!("FutureStatus");
    assert!(failure(tables.clone()).contains("FutureStatus"));
    tables["ProduceExamAutoEvaluation"][index]["evaluationType"] = data!("Parameter");
    assert!(failure(tables.clone()).contains("duplicate auto evaluation"));
    tables["ProduceExamAutoEvaluation"] = evaluation_rows(-1);
    tables["ProduceExamAutoGrowEffectEvaluation"][0]["growEffectType"] = data!("FutureGrow");
    assert!(failure(tables.clone()).contains("FutureGrow"));
    tables["ProduceExamAutoGrowEffectEvaluation"][0]["growEffectType"] = data!("LessonCountAdd");
    tables["ProduceExamAutoCardSelectEvaluation"] = data!([
        {"type":"AutoPlay","evaluationType":"FutureSelect"}
    ]);
    assert!(failure(tables).contains("FutureSelect"));
}

#[test]
fn review_count_add_is_not_an_evaluation_operand_even_with_nonzero_weights() {
    let mut tables = auto_tables();
    tables["ProduceExamAutoResourceEvaluation"] = data!([]);
    tables["ProduceExamEffect"] = data!([
        {"id":"bonus","effectType":"ExamReviewCountAdd","effectValue1":2,"effectTurn":2},
        {"id":"guard","effectType":"ExamBlock","effectValue1":3}
    ]);
    tables["ProduceCard"] = data!([
        {"id":"a","playEffects":[{"produceExamEffectId":"bonus"},{"produceExamEffectId":"guard"}]}
    ]);
    for (i, &key) in KEYS.iter().enumerate() {
        let row = &mut tables["ProduceExamAutoEvaluation"][i];
        match key {
            "ExamReviewCountAdd" => {
                row["evaluation"] = data!(500);
                row["examStatusEnchantCoefficientPermil"] = data!(1000);
            }
            "Block" => row["evaluation"] = data!(4),
            _ => {}
        }
    }
    let mut board = contest_board(tables, data!([{"id":"a"}]), data!([]));
    let ai = NativeAuto::load(&board.master).unwrap();
    let mut session = ai.session(&board, "test", 2, 1).unwrap();
    assert_eq!(
        session.search(&mut board, &|| Ok(())).unwrap().evaluation,
        12
    );
}

fn selection_master() -> Arc<Master> {
    master(data!({
        "ProduceCardSearch":[{"id":"s","cardPositionType":"Deck"}],
        "ProduceExamAutoCardSelectEvaluation":[
            {"type":"AutoPlay","remainingTerm":3,"examEffectType":"test",
             "evaluationType":"LessonCoefficient","evaluation":-1}
        ],
        "ProduceCardGrowEffect":[{"id":"repeat","effectType":"LessonCountAdd","value":1}],
        "ProduceExamEffect":[
            {"id":"pick","effectType":"ExamCardMove","produceCardSearchId":"s",
             "pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"movePositionType":"Hand"},
            {"id":"hit","effectType":"ExamLesson","effectValue1":10,"effectCount":1},
            {"id":"boost","effectType":"ExamCardPlayAggressive","effectValue1":3}
        ],
        "ProduceCard":[
            {"id":"pick","isInitial":true,"moveEffectTriggerType":"Hand",
             "moveProduceExamEffectIds":["boost"],"playEffects":[{"produceExamEffectId":"pick"}]},
            {"id":"hit","effectGroupIds":["exam_lesson-direct"],"playEffects":[{"produceExamEffectId":"hit"}]},
            {"id":"tag","effectGroupIds":["exam_lesson-indirect"],"playEffects":[]}
        ]
    }))
}

#[test]
fn exam_rules_not_audit_control_initial_hand_growth_and_selection() {
    let master = selection_master();
    let opening = data!({
        "startTurn":1,"limitTurn":4,"playPerTurn":2,"drawPerTurn":1,"autoEndTurn":false,
        "stamina":10,"maxStamina":10,"initialHand":[],"deck":[{"id":"hit"},{"id":"tag"},{"id":"pick"}],
        "autoSelectContext":{"examType":"Contest","planType":"Plan1","mainEffectType":"test"}
    });
    // Only the inclusive term has a negative lesson coefficient. This
    // distinguishes context-aware ranking from simply taking the deck head.
    for (mode, hosted, contest) in [
        (Some("Contest"), false, true),
        (None, false, true), // legacy replay options
        (Some("Audition"), false, false),
        (Some("Contest"), true, false),
        (Some("Competition"), false, false),
    ] {
        for audit in [false, true] {
            let mut options = opening.clone();
            if let Some(mode) = mode {
                options["examType"] = data!(mode);
            }
            options["hostedAudition"] = data!(hosted);
            options["audit"] = data!(audit);
            let mut board = AutoBoard::from_opening_cell(master.clone(), options).unwrap();
            board.fire_opening_audition_entry().unwrap();
            assert_eq!(board.hand_card_id(0), "pick");
            assert_eq!(board.aggressive(), if contest { 3 } else { 0 });
            let tag = board.pool_card_at(1, 1);
            board.apply_grow_to_card(tag, 0).unwrap();
            assert_eq!(board.card_ref(tag).granted_lesson_hits, (!contest) as i8);
            board.step(0).unwrap();
            assert_eq!(board.hand_card_id(0), if contest { "tag" } else { "hit" });
        }
    }
}

#[test]
fn competition_history_still_breaks_duplicate_target_ties_by_live_card_value() {
    use crate::sim::{AuditObserver, HistoryReplaySelect, SimCore};
    let master = selection_master();
    for audit in [false, true] {
        let opts = data!({
            "audit":audit,"startTurn":1,"limitTurn":4,"playPerTurn":2,"autoEndTurn":false,
            "stamina":10,"maxStamina":10,"initialHand":[{"id":"pick"}],"deck":[{"id":"hit"},{"id":"hit"}],
            "autoSelectContext":{"examType":"Competition","planType":"Plan1","mainEffectType":"test"},
            "choicesByPlay":{"1:0":[{"id":"hit","subscription":0}]}
        });
        let mut board =
            SimCore::<AuditObserver, HistoryReplaySelect>::from_opening_cell(master.clone(), opts)
                .unwrap();
        let second = board.pool_card_at(1, 1);
        board.apply_grow_to_card(second, 0).unwrap();
        board.step(0).unwrap();
        assert_eq!(board.hand_card_handle(0), second);
    }
}

fn weighted(weights: &[(Feature, i32)]) -> NativeAuto {
    let mut term = Term::default();
    for &(feature, value) in weights {
        term.weights[feature as usize] = Weight {
            base: value,
            enchant: value as f32,
        };
    }
    let mut tables = Tables::default();
    tables
        .profiles
        .entry("test".into())
        .or_default()
        .terms
        .insert(-1, term);
    NativeAuto(tables)
}

#[test]
fn draw_credit_belongs_to_the_leaf_command_not_its_ancestors() {
    let mut board = contest_board(
        data!({
            "ProduceExamEffect":[{"id":"draw","effectType":"ExamCardDraw","effectValue1":1}],
            "ProduceCard":[
                {"id":"draw","playEffects":[{"produceExamEffectId":"draw"}]},
                {"id":"plain","playEffects":[]}
            ]
        }),
        data!([{"id":"draw"},{"id":"plain"}]),
        data!([{"id":"plain"}]),
    );
    let ai = weighted(&[(DrawCardCount, 100)]);
    let mut session = ai.session(&board, "test", 2, 2).unwrap();
    let plan = session.search(&mut board, &|| Ok(())).unwrap();
    assert_eq!(plan.actions(), [1, 0]);
    assert_eq!(plan.evaluation, 100);
    // A real draw before the next search must not leak into it either.
    board.step(0).unwrap();
    assert_eq!(
        session.search(&mut board, &|| Ok(())).unwrap().evaluation,
        0
    );
}

#[test]
fn growth_nets_by_physical_card_and_ignores_indirect_lesson_tags() {
    let mut board = contest_board(
        data!({
            "ProduceExamAutoResourceEvaluation":[],
            "ProduceExamAutoEvaluation":evaluation_rows(1),
            "ProduceExamAutoGrowEffectEvaluation":[
                {"type":"AutoPlay","examEffectType":"test","remainingTerm":1,"growEffectType":"LessonCountAdd","evaluation":100},
                {"type":"AutoPlay","examEffectType":"test","remainingTerm":1,"growEffectType":"CostReduce","evaluation":7}
            ],
            "ProduceExamEffect":[
                {"id":"score","effectType":"ExamLesson","effectValue1":5},
                {"id":"later","effectType":"ExamEffectTimer","effectValue1":1,"chainProduceExamEffectId":"score"}
            ],
            "ProduceCardGrowEffect":[
                {"id":"repeat","effectType":"LessonCountAdd","value":1},
                {"id":"tax","effectType":"CostAdd","value":2},
                {"id":"discount","effectType":"CostReduce","value":1}
            ],
            "ProduceCard":[
                {"id":"direct","stamina":2,"playMovePositionType":"Lost","playEffects":[{"produceExamEffectId":"score"}]},
                {"id":"indirect","effectGroupIds":["effect_group-visible-exam_lesson-000"],"playEffects":[{"produceExamEffectId":"later"}]}
            ]
        }),
        data!([{"id":"direct"},{"id":"direct"},{"id":"indirect"}]),
        data!([]),
    );
    let tables = Tables::load(&board.master).unwrap();
    let term = &tables.profiles["test"].terms[&1];
    let mut totals = Vec::new();
    let [a, b, indirect] = [0, 1, 2].map(|i| board.hand_card_handle(i));
    for card in [a, a, b, indirect] {
        board.apply_grow_to_card(card, 0).unwrap();
    }
    assert_eq!(tables.growth_score(term, &board, &mut totals), 200.0);
    board.apply_grow_to_card(b, 1).unwrap();
    board.apply_grow_to_card(b, 2).unwrap();
    assert_eq!(tables.growth_score(term, &board, &mut totals), 193.0);
    board.apply_grow_to_card(b, 2).unwrap();
    board.step(0).unwrap();
    assert_eq!(board.score_of(), 15);
    assert_eq!(tables.growth_score(term, &board, &mut totals), 100.0);
}

#[test]
fn opening_deal_fires_only_the_dealt_cards_hand_effect_before_the_first_play() {
    let mut board = contest_board(
        data!({
            "ProduceExamEffect":[
                {"id":"motivation","effectType":"ExamCardPlayAggressive","effectValue1":3},
                {"id":"guard","effectType":"ExamBlock","effectValue1":4}
            ],
            "ProduceCard":[
                {"id":"later","moveEffectTriggerType":"Hand","moveProduceExamEffectIds":["motivation"]},
                {"id":"first","isInitial":true,"moveEffectTriggerType":"Hand","moveProduceExamEffectIds":["motivation"],
                 "playEffects":[{"produceExamEffectId":"guard"}]}
            ]
        }),
        data!([]),
        data!([{"id":"later"},{"id":"first"}]),
    );
    board.fire_opening_audition_entry().unwrap();
    assert_eq!(board.hand_card_id(0), "first");
    assert_eq!(board.aggressive(), 3);
    board.step(0).unwrap();
    assert_eq!(board.block(), 7);
}

#[test]
fn projected_growth_uses_raw_amount_and_the_original_cost_direction() {
    let mut board = contest_board(
        data!({
            "ProduceExamAutoResourceEvaluation":[],
            "ProduceExamAutoEvaluation":evaluation_rows(-1),
            "ProduceExamAutoGrowEffectEvaluation":[
                {"type":"AutoPlay","examEffectType":"test","remainingTerm":-1,"growEffectType":"LessonAdd","evaluation":10,"examStatusEnchantCoefficientPermil":1000},
                {"type":"AutoPlay","examEffectType":"test","remainingTerm":-1,"growEffectType":"CostAdd","evaluation":3,"examStatusEnchantCoefficientPermil":1000}
            ],
            "ProduceCardGrowEffect":[
                {"id":"power","effectType":"LessonAdd","value":4},
                {"id":"tax","effectType":"CostAdd","value":2}
            ],
            "ProduceCardSearch":[{"id":"deck","cardPositionType":"ProduceCardPositionType_Deck"}],
            "ProduceExamTrigger":[{"id":"end","phaseTypes":["ProduceExamPhaseType_ExamEndTurn"]}],
            "ProduceExamStatusEnchant":[{"id":"once","produceExamTriggerId":"end","triggerCount":1,"produceExamEffectIds":["grant"]}],
            "ProduceExamEffect":[
                {"id":"grant","effectType":"ExamAddGrowEffect","produceCardSearchId":"deck","pickRangeType":"All","produceCardGrowEffectIds":["power","tax"]},
                {"id":"score","effectType":"ExamLesson","effectValue1":8},
                {"id":"buff","effectType":"ExamStatusEnchant","produceExamStatusEnchantId":"once"}
            ],
            "ProduceCard":[
                {"id":"setup","playEffects":[{"produceExamEffectId":"buff"}]},
                {"id":"target","stamina":3,"playEffects":[{"produceExamEffectId":"score"}]}
            ]
        }),
        data!([{"id":"setup"}]),
        data!([{"id":"target"}]),
    );
    let ai = NativeAuto::load(&board.master).unwrap();
    let mut session = ai.session(&board, "test", 2, 1).unwrap();
    assert_eq!(
        session.search(&mut board, &|| Ok(())).unwrap().evaluation,
        46
    );
    // Reusing the session must replace the physical grant history, and the
    // projection must count only new grants regardless of its previous root.
    let mut grown = board.clone();
    let target = grown.pool_card_at(1, 0);
    grown.apply_grow_to_card(target, 0).unwrap();
    assert_eq!(
        session.search(&mut grown, &|| Ok(())).unwrap().evaluation,
        56
    );
    let clean = session.search(&mut board, &|| Ok(())).unwrap();
    assert_eq!((clean.evaluation, clean.searched_nodes), (46, 1));
}

#[test]
fn expired_passive_stops_competing_with_active_triggers() {
    let mut board = contest_board(
        data!({
            "ProduceExamTrigger":[{"id":"end","phaseTypes":["ProduceExamPhaseType_ExamEndTurn"]}],
            "ProduceExamStatusEnchant":[{"id":"bonus","produceExamTriggerId":"end","produceExamEffectIds":["score"]}],
            "ProduceExamEffect":[
                {"id":"score","effectType":"ExamLesson","effectValue1":10},
                {"id":"brief","effectType":"ExamStatusEnchant","produceExamStatusEnchantId":"bonus","effectTurn":1}
            ],
            "ProduceCard":[{"id":"grant","playEffects":[{"produceExamEffectId":"brief"}]},{"id":"plain","playEffects":[]}]
        }),
        data!([{"id":"grant"}]),
        data!([{"id":"plain"},{"id":"plain"}]),
    );
    let ai = weighted(&[(Parameter, 1)]);
    board.step(0).unwrap();
    let mut session = ai.session(&board, "test", 2, 1).unwrap();
    board.step(-1).unwrap();
    assert_eq!(
        session.search(&mut board, &|| Ok(())).unwrap().evaluation,
        50
    );
    board.step(-1).unwrap();
    assert_eq!(
        session.search(&mut board, &|| Ok(())).unwrap().evaluation,
        20
    );
}

#[test]
fn evaluates_remaining_shields_and_signed_permanent_duration() {
    let mut board = contest_board(
        data!({
            "ProduceExamEffect":[
                {"id":"shield","effectType":"ExamAntiDebuff","effectCount":2},
                {"id":"permanent","effectType":"ExamEnthusiasticAdditive","effectValue1":3,"effectTurn":-1}
            ],
            "ProduceCard":[{"id":"gain","playEffects":[{"produceExamEffectId":"shield"},{"produceExamEffectId":"permanent"}]}]
        }),
        data!([{"id":"gain"}]),
        data!([]),
    );
    let ai = weighted(&[(ExamAntiDebuff, 100), (ExamEnthusiasticAdditive, 1000)]);
    let mut session = ai.session(&board, "test", 2, 1).unwrap();
    assert_eq!(
        session.search(&mut board, &|| Ok(())).unwrap().evaluation,
        197
    );
}

#[test]
fn projected_effect_scores_raw_points_but_not_future_draws_or_stance_entries() {
    let mut tables = data!({});
    for &name in master_pack::REQUIRED_TABLES {
        tables[name] = data!([]);
    }
    tables["ProduceExamEffect"] = data!([
        {"id":"hit","effectType":"ExamLesson","effectValue1":10,"effectCount":1},
        {"id":"draw","effectType":"ExamCardDraw","effectCount":1},
        {"id":"stance","effectType":"ExamConcentration","effectValue1":1}
    ]);
    tables["ProduceCard"] = data!([
        {"id":"a","category":"ActiveSkill","playEffects":[
            {"produceExamEffectId":"hit"},{"produceExamEffectId":"draw"},{"produceExamEffectId":"stance"}
        ]}
    ]);
    let master =
        Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap();
    let board = AutoBoard::from_opening_cell(
        Arc::new(master),
        data!({
            "startTurn":1,"limitTurn":3,"stamina":20,"maxStamina":20,"autoEndTurn":false,
            "attributePermils":{"vocal":2000,"dance":2000,"visual":2000},
            "turnPermils":[2000,2000,2000],"initialHand":[{"id":"a"}],"deck":[{"id":"a"}]
        }),
    )
    .unwrap();
    let mut projected = board.clone();
    projected.step(0).unwrap();
    assert_eq!(projected.score_of(), 20);
    assert_eq!(projected.observer.draws, 1);
    assert_eq!(projected.st.stance_counts[0], 1);
    let mut term = Term::default();
    term.weights[Parameter as usize].enchant = 2.0;
    term.weights[DrawCardCount as usize].enchant = 100.0;
    term.weights[ExamConcentrationCount as usize].enchant = 1000.0;
    assert_eq!(
        term.effect_difference(&board, &projected, &features(&board, 3), 3),
        40.0
    );
}

#[test]
fn command_limit_changes_choice_without_advancing_the_real_board() {
    let mut tables = data!({});
    for &name in master_pack::REQUIRED_TABLES {
        tables[name] = data!([]);
    }
    tables["ProduceCard"] = data!([
        {"id":"plain","upgradeCount":0,"category":"MentalSkill","playEffects":[]},
        {"id":"preferred","upgradeCount":0,"category":"MentalSkill","playEffects":[]}
    ]);
    let master = Arc::new(
        Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap(),
    );
    let mut board = AutoBoard::from_opening_cell(
        master,
        data!({
            "startTurn":1,"limitTurn":2,"stamina":30,"maxStamina":30,"autoEndTurn":true,"drawPerTurn":1,
            "attributePermils":{"vocal":1000,"dance":1000,"visual":1000},
            "initialHand":[{"id":"plain"},{"id":"preferred"}],"deck":[{"id":"plain"}]
        }),
    )
    .unwrap();
    let mut t = Tables::default();
    let mut term = Term::default();
    term.weights[Parameter as usize].base = 1;
    t.profiles
        .entry("test".into())
        .or_default()
        .terms
        .insert(1, term);
    t.played
        .entry(1)
        .or_default()
        .insert("preferred".into(), 500);
    let ai = NativeAuto(t);
    let before = board.rng();
    let mut short = ai.session(&board, "test", 2, 1).unwrap();
    assert_eq!(
        short.search(&mut board, &|| Ok(())).unwrap().actions(),
        &[1]
    );
    let mut full = ai.session(&board, "test", 2, 5).unwrap();
    // Both lines reach end phase: the play-card bonus no longer applies.
    assert_eq!(
        full.search(&mut board, &|| Ok(())).unwrap().actions(),
        &[0, 0]
    );
    assert_eq!(
        (board.rng(), board.turn(), board.hand_len()),
        (before, 1, 2)
    );
    assert_eq!(
        full.search(&mut board, &|| Err("cancelled".into()))
            .unwrap_err(),
        "cancelled"
    );
}
