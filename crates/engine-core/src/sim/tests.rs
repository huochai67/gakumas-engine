//! Targeted unit & differential regression tests for `FastEngine`, GNRPA replayability,
//! and review items R1–R12.
use super::exec::FastErr;
use super::gnrpa::{gnrpa_solve_fast_engine, FastRank};
use super::state::{FastEngine, FastState, MAX_CARDS};
use crate::search::gnrpa_solve_board_filtered;
use crate::{data, Cell, Drink, Engine, Master};
use std::sync::Arc;

// Phase 0 guardrail: lock `FastState` stack footprint to stay L1-resident (<= 7 KiB).
const _: () = assert!(std::mem::size_of::<FastState>() <= 7168);

fn empty_tables() -> Cell {
    let mut tables = data!({});
    for &name in crate::master_pack::REQUIRED_TABLES {
        tables[name] = data!([]);
    }
    tables
}

fn make_master(tables: Cell, rules: Cell) -> Arc<Master> {
    Arc::new(Master::from_pack(data!({"version": 2, "rules": rules, "tables": tables})).unwrap())
}

#[test]
fn opening_deal_matches_partition_with_inline_and_overflow_pools() {
    let mut tables = empty_tables();
    tables["ProduceCard"] = data!([{"id":"a","isInitial":true},{"id":"b"}]);
    let master = make_master(tables, data!({}));
    for size in [1, 5, MAX_CARDS, MAX_CARDS + 17] {
        let mut e = Engine::empty(master.clone(), &mut data!({}));
        e.draw_per_turn = 3;
        for i in 0..size {
            let c = e.add_card(data!({"id": if i % 3 == 0 { "b" } else { "a" }}));
            e.pools.deck.push(c);
        }
        let mut sim = FastEngine::try_from_engine(&e).unwrap();
        sim.fire_opening_audition_entry().unwrap();
        let expected: Vec<_> = (0..size).rev().filter(|i| i % 3 != 0)
            .chain((0..size).filter(|i| i % 3 == 0)).collect();
        assert_eq!(sim.hand_len(), size.min(3));
        let actual: Vec<_> = (0..=1).flat_map(|pi| (0..sim.pool_len(pi))
            .map(|i| sim.pool_card_at(pi, i) as usize).collect::<Vec<_>>()).collect();
        assert_eq!(actual, expected);
    }
}

fn replay_and_verify_cell(root: &Engine, sol: &Cell, root_filter: Option<&[i32]>) {
    let acts = crate::arr(&sol["actions"]);
    let sels = crate::arr(&sol["selects"]);
    assert_eq!(acts.len(), sels.len(), "actions and selects length mismatch");
    assert!(!acts.is_empty(), "expected non-empty replayable line");
    if let Some(rf) = root_filter {
        let first = crate::n(&acts[0]);
        assert!(rf.contains(&first), "first action {first} not in root_filter {rf:?}");
    }
    let mut e = root.clone();
    for (i, (a, s_row)) in acts.iter().zip(sels.iter()).enumerate() {
        let act = crate::n(a);
        let choices: Vec<Vec<usize>> = crate::arr(s_row)
            .iter()
            .map(|m| crate::arr(m).iter().map(|idx| crate::n(idx) as usize).collect())
            .collect();
        e.step_with_selects(act, choices)
            .unwrap_or_else(|err| panic!("replay failed at step {i} (act={act}): {err}"));
    }
    assert!(e.is_finished(), "replayed line did not reach terminal state");
    assert_eq!(e.score_of(), crate::n(&sol["score"]), "score mismatch on strict replay");
    let dr: i32 = e.drinks.iter().map(|d| d.uses.max(0)).sum();
    assert_eq!(dr, crate::n(&sol["drinksRemaining"]), "drinksRemaining mismatch");
    assert_eq!(e.stamina, crate::n(&sol["stamina"]), "stamina mismatch");
    assert_eq!(e.turn, crate::n(&sol["turn"]), "turn mismatch");
}

/// R1 (fast execution): cloning and resetting a `FastEngine` must always leave the entire
/// `FastState` (including unused tail slots containing `MovePos` enums) fully initialized.
#[test]
fn r1_clone_and_reset_initializes_full_state_including_tail_slots() {
    let mut tables = empty_tables();
    tables["ProduceExamEffect"] = data!([
        {"id": "create_c", "effectType": "ProduceExamEffectType_ExamCardCreateId", "targetProduceCardId": "c1", "pickCountMin": 1, "pickCountMax": 1, "movePositionType": "ProduceCardMovePositionType_Hand"},
        {"id": "hit", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 10}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "maker", "stamina": 0, "playEffects": [{"produceExamEffectId": "create_c"}]},
        {"id": "c1", "stamina": 0, "playEffects": [{"produceExamEffectId": "hit"}]}
    ]);
    let master = make_master(tables, data!({"handLimit": 5, "fullPowerAutoEntry": 10}));
    let mut e = Engine::empty(master, &mut data!({}));
    e.turn = 1;
    e.limit_turn = 3;
    e.play_per_turn = 2;
    let c0 = e.add_card(data!({"id": "maker"}));
    e.pools.hand.push(c0);

    // Case 1: empty tails (0 sched, 0 layers, 0 enchants, 1 card)
    let root = FastEngine::try_from_engine(&e).expect("fast import must succeed");
    let mut cloned = root.clone();
    // Touch every tail slot (including MovePos enum) — would be UB if uninitialized!
    for i in 0..MAX_CARDS {
        assert_eq!(cloned.st.cards[i].play_move_override as u8, root.st.cards[i].play_move_override as u8);
    }
    // Expand active cards via card creation, then reset_from(&root)
    cloned.step(0).unwrap();
    assert_eq!(cloned.st.n_cards, 2);
    cloned.reset_from(&root);
    assert_eq!(cloned.st.n_cards, 1);
    assert_eq!(cloned.hand_len(), 1);

    // Case 2: non-empty layers & multiple cards
    e.set_status_value("parameterBuff", 1, Some(3));
    let root2 = FastEngine::try_from_engine(&e).expect("fast import with layer must succeed");
    let mut cloned2 = root2.clone();
    assert_eq!(cloned2.st.n_layers, 1);
    cloned2.step(0).unwrap();
    cloned2.step(0).unwrap();
    assert_eq!(cloned2.score_of(), 10);
    cloned2.reset_from(&root2);
    assert_eq!(cloned2.score_of(), 0);
    assert_eq!(cloned2.st.n_layers, 1);
}

/// R2 (fast execution + strict replay): fast GNRPA records exact Select indices in prompt
/// order (including forced 1-of-1 and explicit empty `[]`), and every returned line replays
/// cleanly on `Engine::step_with_selects`.
#[test]
fn r2_fast_gnrpa_records_selects_and_replays_strictly_via_step_with_selects() {
    let mut tables = empty_tables();
    tables["ProduceDrink"] = data!([
        {"id": "swap", "produceDrinkEffectIds": ["hold", "discard"]},
        {"id": "empty_sel", "produceDrinkEffectIds": ["hold_lost"]}
    ]);
    tables["ProduceCardSearch"] = data!([
        {"id": "d", "cardPositionType": "ProduceCardPositionType_Deck"},
        {"id": "h", "cardPositionType": "ProduceCardPositionType_Hand"},
        {"id": "l", "cardPositionType": "ProduceCardPositionType_Lost"}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id": "hold", "effectType": "ExamCardMove", "produceCardSearchId": "d", "movePositionType": "ProduceCardMovePositionType_Hold", "pickRangeType": "Select", "pickCountMin": 1, "pickCountMax": 1, "effectCount": 1},
        {"id": "discard", "effectType": "ExamCardMove", "produceCardSearchId": "h", "movePositionType": "ProduceCardMovePositionType_Lost", "pickRangeType": "Select", "pickCountMin": 1, "pickCountMax": 1, "effectCount": 1},
        {"id": "hold_lost", "effectType": "ExamCardMove", "produceCardSearchId": "l", "movePositionType": "ProduceCardMovePositionType_Hold", "pickRangeType": "Select", "pickCountMin": 0, "pickCountMax": 1, "effectCount": 1},
        {"id": "win", "effectType": "ExamAggressive", "effectValue1": 90, "effectCount": 1}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "blank"},
        {"id": "winner", "playEffects": [{"produceExamEffectId": "win"}]}
    ]);
    let master = make_master(tables, data!({"holdLimit": 1, "handLimit": 5}));
    let mut b = Engine::empty(master, &mut data!({"noDraw": true}));
    // rem_turns = 3 > 1 so gnrpa_solve_board_filtered skips endgame DFS and exercises FastEngine!
    b.turn = 1;
    b.limit_turn = 4;
    b.play_per_turn = 1;
    b.drinks.push(Drink::new(data!("swap")).unwrap());
    b.drinks.push(Drink::new(data!("empty_sel")).unwrap());
    for id in ["winner", "blank"] {
        let card = b.add_card(data!({"id": id}));
        b.pools.hand.push(card);
    }
    for _ in 0..2 {
        let card = b.add_card(data!({"id": "blank"}));
        b.pools.deck.push(card);
    }

    // Verify fast path executes directly (not fallback!)
    let fast_root = FastEngine::try_from_engine(&b).expect("must import into FastEngine");
    let (rank, acts, sels, rollouts, _) =
        gnrpa_solve_fast_engine(&fast_root, 80, 2, 2, 12, 7, Some(&[-2]))
            .expect("FastEngine GNRPA must succeed on Select board");
    assert!(rollouts > 0);
    assert_eq!(rank.score, 90);
    assert_eq!(acts[0], -2);
    assert_eq!(sels[0], vec![vec![0], vec![1]]);

    // Verify end-to-end search::gnrpa_solve_board_filtered replays strictly on Engine
    let sol = gnrpa_solve_board_filtered(&b, 80, 2, 2, 12, 7, Some(&[-2]));
    assert_eq!(crate::n(&sol["score"]), 90);
    replay_and_verify_cell(&b, &sol, Some(&[-2]));

    // Also verify empty-candidate Select records explicit `vec![]` (action -3 = empty_sel on empty Lost)
    let sol_empty = gnrpa_solve_board_filtered(&b, 80, 1, 1, 8, 11, Some(&[-3]));
    let sels_empty = crate::arr(&sol_empty["selects"]);
    assert_eq!(crate::arr(&sels_empty[0]).len(), 1, "empty Select must still record 1 menu prompt");
    assert!(crate::arr(&crate::arr(&sels_empty[0])[0]).is_empty(), "empty Select must record []");
    replay_and_verify_cell(&b, &sol_empty, Some(&[-3]));
}

#[test]
fn open_search_can_reject_the_default_discard_on_a_forced_drink() {
    let mut tables = empty_tables();
    tables["ProduceDrink"] = data!([{"id":"discard", "produceDrinkEffectIds":["drop"]}]);
    tables["ProduceCardSearch"] = data!([{"id":"hand", "cardPositionType":"ProduceCardPositionType_Hand"}]);
    tables["ProduceExamEffect"] = data!([
        {"id":"drop","effectType":"ExamCardMove","produceCardSearchId":"hand",
         "movePositionType":"ProduceCardMovePositionType_Lost","pickRangeType":"Select",
         "pickCountMin":1,"pickCountMax":1,"effectCount":1},
        {"id":"points","effectType":"ExamLesson","effectValue1":90,"effectCount":1}
    ]);
    tables["ProduceCard"] = data!([
        {"id":"blank"}, {"id":"winner","playEffects":[{"produceExamEffectId":"points"}]}
    ]);
    let mut b = Engine::empty(make_master(tables, data!({})), &mut data!({"noDraw":true}));
    b.turn = 1;
    b.limit_turn = 5;
    b.play_per_turn = 1;
    b.drinks.push(Drink::new(data!("discard")).unwrap());
    for id in ["blank", "winner"] {
        let c = b.add_card(data!({"id":id}));
        b.pools.hand.push(c);
    }
    // AutoSelect always discards the last card (winner). The only route to 90
    // discards slot 0, then plays the survivor, which is now also in slot 0.
    let filter = [-2, 999, -999];
    let sol = gnrpa_solve_board_filtered(&b, 30, 1, 2, 8, 1, Some(&filter));
    assert_eq!(crate::n(&sol["score"]), 90);
    assert_eq!(crate::arr(&sol["selects"])[0], data!([[0]]));
    replay_and_verify_cell(&b, &sol, Some(&[-2]));
}

/// R3 (fast execution): when `root_filter` leaves no legal move, FastEngine must return
/// an empty menu and no solution (never inject `-1`).
#[test]
fn r3_empty_root_filter_does_not_bypass_with_end_turn() {
    let tables = empty_tables();
    let master = make_master(tables, data!({}));
    let mut b = Engine::empty(master, &mut data!({"noDraw": true}));
    b.turn = 1;
    b.limit_turn = 4;
    b.play_per_turn = 1;

    let mut fast = FastEngine::try_from_engine(&b).expect("must import");
    assert!(!fast.legal_actions(|a| panic!("unexpected legal action {a}"), Some(&[0])));

    let (rank, f_acts, f_sels, _, _) =
        gnrpa_solve_fast_engine(&fast, 40, 2, 2, 8, 1, Some(&[0]))
            .expect("fast solver should cleanly report no legal move");
    assert_eq!(rank, FastRank::MIN);
    assert!(f_acts.is_empty());
    assert!(f_sels.is_empty());

    let sol = gnrpa_solve_board_filtered(&b, 40, 2, 2, 8, 1, Some(&[0]));
    assert!(crate::arr(&sol["actions"]).is_empty(), "must not return -1 bypassing root_filter");
}

/// R4 (fast execution for 33 enchants; explicit import rejection for >48):
/// 33 ownerless `ExamEndTurn` enchants must all fire without out-of-bounds panic or truncation.
#[test]
fn r4_33_end_turn_enchants_fire_without_panic_or_truncation() {
    let mut tables = empty_tables();
    tables["ProduceExamTrigger"] = data!([
        {"id": "trig_end", "phaseTypes": ["ProduceExamPhaseType_ExamEndTurn"]}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id": "ping", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 10}
    ]);
    tables["ProduceExamStatusEnchant"] = data!([
        {"id": "enc_end", "produceExamTriggerId": "trig_end", "produceExamEffectIds": ["ping"], "triggerCount": 0, "effectTurn": -1}
    ]);
    let master = make_master(tables, data!({}));
    let mut b = Engine::empty(master.clone(), &mut data!({"noDraw": true}));
    b.turn = 1;
    b.limit_turn = 3;
    for _ in 0..33 {
        b.register_enchant("enc_end", &data!({})).unwrap();
    }

    let mut fast = FastEngine::try_from_engine(&b).expect("33 enchants must import into FastEngine");
    let mut eng = b.clone();
    eng.step(-1).unwrap();
    fast.step(-1).unwrap();
    assert_eq!(eng.score_of(), 330);
    assert_eq!(fast.score_of(), eng.score_of(), "all 33 enchants must fire without truncation");

    // 60 enchants exceed MAX_ENCHANTS=48 -> seamless overflow into OverflowState matching Engine!
    for _ in 33..60 {
        b.register_enchant("enc_end", &data!({})).unwrap();
    }
    let mut fast_ov = FastEngine::try_from_engine(&b).expect("60 enchants must import via OverflowState");
    let mut eng_ov = b.clone();
    eng_ov.step(-1).unwrap();
    fast_ov.step(-1).unwrap();
    assert_eq!(eng_ov.score_of(), 600);
    assert_eq!(fast_ov.score_of(), eng_ov.score_of(), "all 60 enchants must fire via OverflowState");
}

/// R5 (Phase 1 overflow parity): `handLimit = 17` exceeds fixed 16-slot array and seamlessly
/// spills into `OverflowPools`, matching `Engine` cleanly without panic or truncation.
#[test]
fn r5_hand_limit_17_spills_to_overflow_pools_matching_engine() {
    let mut tables = empty_tables();
    tables["ProduceExamEffect"] = data!([
        {"id": "d1", "effectType": "ProduceExamEffectType_ExamCardDraw", "effectValue1": 1}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "c", "playEffects": [{"produceExamEffectId": "d1"}]}
    ]);
    let master = make_master(tables, data!({"handLimit": 17, "holdLimit": 5}));
    let mut b = Engine::empty(master, &mut data!({"noDraw": true}));
    b.turn = 1;
    b.limit_turn = 3;
    b.play_per_turn = 1;
    for _ in 0..16 {
        let c = b.add_card(data!({"id": "c"}));
        b.pools.hand.push(c);
    }
    for _ in 0..3 {
        let d = b.add_card(data!({"id": "c"}));
        b.pools.deck.push(d);
    }

    let fast = FastEngine::try_from_engine(&b).expect("handLimit=17 must import via OverflowPools");
    // Add 17th card to hand directly
    let d17 = b.pools.deck.remove(0);
    b.pools.hand.push(d17);
    assert_eq!(b.pools.hand.len(), 17);
    let mut fast17 = FastEngine::try_from_engine(&b).expect("17 cards in hand must import via OverflowPools");
    assert_eq!(fast17.hand_len(), 17);
    assert_eq!(fast.hand_len(), 16);
    b.step(0).unwrap();
    fast17.step(0).unwrap();
    assert_eq!(fast17.hand_len(), b.pools.hand.len());
    assert_eq!(fast17.deck_len(), b.pools.deck.len());
    assert_eq!(fast17.grave_len(), b.pools.grave.len());
}

/// R6 (fast execution + differential): `ExamForcePlayCardSearch` with `PickRangeType_All`
/// and `limitCount = 0` must play ALL matching cards in Hold, not just 1.
#[test]
fn r6_force_play_pick_range_all_executes_every_matching_hold_card() {
    let mut tables = empty_tables();
    tables["ProduceCardSearch"] = data!([
        {"id": "all_hold", "cardPositionType": "ProduceCardPositionType_Hold", "limitCount": 0}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id": "fp_all", "effectType": "ProduceExamEffectType_ExamForcePlayCardSearch", "produceCardSearchId": "all_hold", "pickRangeType": "PickRangeType_All"},
        {"id": "score_a", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 40},
        {"id": "score_b", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 70}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "launcher", "stamina": 0, "playEffects": [{"produceExamEffectId": "fp_all"}]},
        {"id": "h1", "stamina": 0, "playEffects": [{"produceExamEffectId": "score_a"}]},
        {"id": "h2", "stamina": 0, "playEffects": [{"produceExamEffectId": "score_b"}]}
    ]);
    let master = make_master(tables, data!({"holdLimit": 2, "handLimit": 5}));
    let mut eng = Engine::empty(master, &mut data!({"noDraw": true}));
    eng.turn = 1;
    eng.limit_turn = 3;
    eng.play_per_turn = 1;
    let launcher = eng.add_card(data!({"id": "launcher"}));
    let h1 = eng.add_card(data!({"id": "h1"}));
    let h2 = eng.add_card(data!({"id": "h2"}));
    eng.pools.hand.push(launcher);
    eng.pools.hold.push(h1);
    eng.pools.hold.push(h2);

    let mut fast = FastEngine::try_from_engine(&eng).expect("must import");
    eng.step(0).unwrap();
    fast.step(0).unwrap();
    assert_eq!(eng.score_of(), 110);
    assert_eq!(fast.score_of(), eng.score_of());
    assert_eq!(fast.st.hold_len as usize, eng.pools.hold.len());
    assert_eq!(fast.st.grave_len as usize, eng.pools.grave.len());
}

/// R7 (fast execution for `CostReviewAdd` & intrinsic clamp; explicit fallback for unknown `Cost*`):
/// imported `CostReviewAdd(7)` must be priced into both `can_play_card` and `step`.
#[test]
fn r7_imported_cost_review_add_and_unsupported_cost_grow() {
    let mut tables = empty_tables();
    tables["ProduceExamEffect"] = data!([
        {"id": "hit", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 50}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "fee", "upgradeCount": 0, "stamina": 4, "playEffects": [{"produceExamEffectId": "hit"}]}
    ]);
    let master = make_master(tables, data!({}));
    let mut eng = Engine::empty(master.clone(), &mut data!({"noDraw": true}));
    eng.turn = 1;
    eng.limit_turn = 3;
    eng.play_per_turn = 1;
    eng.stamina = 20;
    let mut card_cell = data!({"id": "fee"});
    card_cell["addedGrows"] = data!([{"growType": "CostReviewAdd", "value": 7}]);
    let c = eng.add_card(card_cell);
    eng.pools.hand.push(c);

    // Review = 0 -> unplayable in both Engine and FastEngine
    let mut fast = FastEngine::try_from_engine(&eng).expect("CostReviewAdd must import");
    assert_eq!(eng.can_play_card(0), Ok(false));
    assert!(!fast.can_play_card(0));
    assert!(matches!(fast.step(0), Err(FastErr::Illegal)));

    // Review = 7 -> playable in both, deducts 7 review
    eng.set_status_value("review", 7, None);
    let mut fast_ok = FastEngine::try_from_engine(&eng).expect("must import");
    assert_eq!(eng.can_play_card(0), Ok(true));
    assert!(fast_ok.can_play_card(0));
    eng.step(0).unwrap();
    fast_ok.step(0).unwrap();
    assert_eq!(fast_ok.score_of(), eng.score_of());
    assert_eq!(fast_ok.st.review, eng.status_value("review"));
    assert_eq!(fast_ok.st.review, 0);

    // Unsupported Cost* grow must reject at import instead of pricing as 0!
    let mut eng_bad = Engine::empty(master, &mut data!({"noDraw": true}));
    eng_bad.turn = 1;
    eng_bad.limit_turn = 3;
    let mut bad_card = data!({"id": "fee"});
    bad_card["addedGrows"] = data!([{"growType": "CostMysteryResourceAdd", "value": 5}]);
    let cb = eng_bad.add_card(bad_card);
    eng_bad.pools.hand.push(cb);
    assert!(
        FastEngine::try_from_engine(&eng_bad).is_none(),
        "unsupported Cost* grow must explicitly fall back to Engine"
    );
}

/// R8 (fast execution + differential): physical card search must see effects/groups/Initial
/// added by customize or dynamic growth rather than only checking base form cache.
#[test]
fn r8_physical_card_search_respects_growth_effects_and_initial_status() {
    let mut tables = empty_tables();
    tables["ProduceExamEffect"] = data!([
        {"id": "blk", "effectType": "ProduceExamEffectType_ExamBlock", "effectValue1": 5},
        {"id": "ping", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 10},
        {"id": "cnt_blk", "effectType": "ProduceExamEffectType_ExamEffectPerSearchCount", "produceCardSearchId": "s_blk", "chainProduceExamEffectId": "ping"},
        {"id": "cnt_init", "effectType": "ProduceExamEffectType_ExamEffectPerSearchCount", "produceCardSearchId": "s_init", "chainProduceExamEffectId": "ping"}
    ]);
    tables["ProduceCardGrowEffect"] = data!([
        {"id": "g_blk", "effectType": "EffectAdd", "effectGroupIds": ["new-group"], "playProduceExamEffectId": "blk"},
        {"id": "g_init", "effectType": "InitialAdd"}
    ]);
    tables["ProduceCardSearch"] = data!([
        {"id": "s_blk", "cardPositionType": "ProduceCardPositionType_Deck", "effectGroupIds": ["NEW GROUP"], "examEffectType": "ProduceExamEffectType_ExamBlock"},
        {"id": "s_init", "cardPositionType": "ProduceCardPositionType_Deck", "cardStatusType": "Initial"}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "plain", "upgradeCount": 0, "playEffects": []},
        {"id": "probe", "upgradeCount": 0, "playEffects": [{"produceExamEffectId": "cnt_blk"}, {"produceExamEffectId": "cnt_init"}]}
    ]);
    let master = make_master(tables, data!({"handLimit": 5, "fullPowerAutoEntry": 10}));
    let mut eng = Engine::empty(master, &mut data!({"noDraw": true}));
    eng.turn = 1;
    eng.limit_turn = 3;
    eng.play_per_turn = 1;
    let probe = eng.add_card(data!({"id": "probe"}));
    eng.pools.hand.push(probe);
    // One plain card without growth + one physical copy grown with ExamBlock + Initial
    let plain_copy = eng.add_card(data!({"id": "plain"}));
    let grown_copy = eng.add_card(data!({
        "id": "plain",
        "customizeCount": 1,
        "customizeGrowEffectIds": ["g_blk", "g_init"]
    }));
    eng.pools.deck.push(plain_copy);
    eng.pools.deck.push(grown_copy);

    let mut fast = FastEngine::try_from_engine(&eng).expect("grown card must import");
    eng.step(0).unwrap();
    fast.step(0).unwrap();
    assert_eq!(eng.score_of(), 20, "each search must match exactly 1 grown copy");
    assert_eq!(fast.score_of(), eng.score_of());
}

/// R9 (fast execution + differential): `ExamEffectPerSearchCount` must honor `limitCount`
/// and consume `orderType = Random` RNG keys for ALL matching candidates before truncation.
#[test]
fn r9_effect_per_search_count_respects_limit_and_random_rng() {
    let mut tables = empty_tables();
    tables["ProduceCardSearch"] = data!([
        {"id": "s_lim", "cardPositionType": "ProduceCardPositionType_Deck", "orderType": "ProduceCardSearchOrderType_Random", "limitCount": 1}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id": "ping", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 10},
        {"id": "per_cnt", "effectType": "ProduceExamEffectType_ExamEffectPerSearchCount", "produceCardSearchId": "s_lim", "chainProduceExamEffectId": "ping"}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "trigger", "playEffects": [{"produceExamEffectId": "per_cnt"}]},
        {"id": "filler"}
    ]);
    let master = make_master(tables, data!({}));
    let mut eng = Engine::empty(master, &mut data!({"noDraw": true}));
    eng.rng = 123456;
    eng.turn = 1;
    eng.limit_turn = 3;
    eng.play_per_turn = 1;
    let t = eng.add_card(data!({"id": "trigger"}));
    eng.pools.hand.push(t);
    for _ in 0..3 {
        let f = eng.add_card(data!({"id": "filler"}));
        eng.pools.deck.push(f);
    }

    let rng_before = eng.rng;
    let mut fast = FastEngine::try_from_engine(&eng).expect("must import");
    eng.step(0).unwrap();
    fast.step(0).unwrap();
    assert_eq!(eng.score_of(), 10, "limitCount=1 must cap chained execution to 1");
    assert_eq!(fast.score_of(), eng.score_of());
    assert_ne!(eng.rng, rng_before, "Random orderType must advance RNG");
    assert_eq!(fast.st.rng, eng.rng, "FastEngine RNG must match Engine exactly");
}

/// R10 (fast execution + differential):
/// (A) `ExamEnthusiasticTurnAdd` converts `gimmick_zeal` to finite-duration `zeal` and extends it;
/// (B) imported finite-duration `zeal` expires at turn end instead of persisting forever.
#[test]
fn r10_enthusiastic_turn_add_converts_gimmick_zeal_and_imported_zeal_expires() {
    let mut tables = empty_tables();
    tables["ProduceExamEffect"] = data!([
        {"id": "ext", "effectType": "ProduceExamEffectType_ExamEnthusiasticTurnAdd", "effectValue1": 2},
        {"id": "les", "effectType": "ProduceExamEffectType_ExamLesson", "effectValue1": 10, "effectCount": 1}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "ext_card", "playEffects": [{"produceExamEffectId": "ext"}]},
        {"id": "les_card", "playEffects": [{"produceExamEffectId": "les"}]}
    ]);
    let master = make_master(tables, data!({"handLimit": 5, "fullPowerAutoEntry": 10}));

    // Direction A: gimmick_zeal = 15, extend by 2 turns, cross turn boundary, play lesson
    let mut cfg_a = data!({
        "graveRecycle": false,
        "turnTargets": ["vocal", "vocal", "vocal", "vocal", "vocal", "vocal"],
        "attributePermils": {"vocal": 1000, "dance": 1000, "visual": 1000}
    });
    let mut eng_a = Engine::empty(master.clone(), &mut cfg_a);
    eng_a.turn = 1;
    eng_a.limit_turn = 6;
    eng_a.play_per_turn = 1;
    eng_a.draw_per_turn = 1;
    eng_a.auto_end_turn = false;
    eng_a.gimmick_zeal = 15;
    let c_ext = eng_a.add_card(data!({"id": "ext_card"}));
    let c_les1 = eng_a.add_card(data!({"id": "les_card"}));
    let c_les2 = eng_a.add_card(data!({"id": "les_card"}));
    let c_les3 = eng_a.add_card(data!({"id": "les_card"}));
    eng_a.pools.hand.push(c_ext);
    eng_a.pools.deck.extend([c_les1, c_les2, c_les3]);

    let mut fast_a = FastEngine::try_from_engine(&eng_a).expect("must import");
    // Turn 1: play ext (gimmick_zeal 15 -> zeal turns=3, ticks to 2 at end of turn 1)
    // Turn 2: draw les1, play it (+15 zeal => 25), end turn (zeal ticks to 1)
    // Turn 3: draw les2, end turn without playing (zeal ticks to 0 -> expires)
    // Turn 4: draw les3, play it (+0 zeal => 10)
    for act in [0, -1, 0, -1, -1, 0] {
        eng_a.step(act).unwrap();
        fast_a.step(act).unwrap();
        assert_eq!(fast_a.score_of(), eng_a.score_of(), "score diff after act {act}");
        assert_eq!(fast_a.st.gimmick_zeal, eng_a.gimmick_zeal);
    }
    assert_eq!(eng_a.score_of(), 35);

    // Direction B: imported finite-duration zeal (turns=1, granted_turn=0) must expire at end of turn 1
    let mut cfg_b = data!({
        "graveRecycle": false,
        "turnTargets": ["vocal", "vocal", "vocal", "vocal"],
        "attributePermils": {"vocal": 1000, "dance": 1000, "visual": 1000}
    });
    let mut eng_b = Engine::empty(master, &mut cfg_b);
    eng_b.turn = 1;
    eng_b.limit_turn = 4;
    eng_b.play_per_turn = 1;
    eng_b.draw_per_turn = 1;
    eng_b.auto_end_turn = false;
    eng_b.statuses.push(crate::status::Status::new("zeal", "zeal", 20, 1, Some(0)));
    let c_les = eng_b.add_card(data!({"id": "les_card"}));
    eng_b.pools.deck.push(c_les);

    let mut fast_b = FastEngine::try_from_engine(&eng_b).expect("must import finite zeal");
    eng_b.step(-1).unwrap();
    fast_b.step(-1).unwrap();
    eng_b.step(0).unwrap();
    fast_b.step(0).unwrap();
    assert_eq!(eng_b.score_of(), 10, "imported 1-turn zeal must expire before turn 2");
    assert_eq!(fast_b.score_of(), eng_b.score_of());
}

/// R11 (fast execution + differential): `ExamCardCreateSearch` fresh pool must respect both
/// `produceCardBlackList` and `planIgnoreProduceCardWhiteList`.
#[test]
fn r11_create_search_pool_honors_blacklist_and_plan_whitelist() {
    let mut tables = empty_tables();
    tables["ProduceCard"] = data!([
        {"id": "banned", "upgradeCount": 0, "planType": "ProducePlanType_Common"},
        {"id": "wl", "upgradeCount": 0, "planType": "ProducePlanType_Plan2"},
        {"id": "maker_ban", "upgradeCount": 0, "playEffects": [{"produceExamEffectId": "mk_ban"}]},
        {"id": "maker_wl", "upgradeCount": 0, "playEffects": [{"produceExamEffectId": "mk_wl"}]}
    ]);
    tables["ProduceCardPool"] = data!([
        {"id": "pool_ban", "produceCardRatios": [{"produceCardId": "banned", "upgradeCount": 0, "ratio": 1}]},
        {"id": "pool_wl", "produceCardRatios": [{"produceCardId": "wl", "upgradeCount": 0, "ratio": 1}]}
    ]);
    tables["ProduceCardSearch"] = data!([
        {"id": "s_ban", "produceCardPoolId": "pool_ban"},
        {"id": "s_wl", "produceCardPoolId": "pool_wl"}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id": "mk_ban", "effectType": "ProduceExamEffectType_ExamCardCreateSearch", "produceCardSearchId": "s_ban", "movePositionType": "ProduceCardMovePositionType_Hand", "effectCount": 1},
        {"id": "mk_wl", "effectType": "ProduceExamEffectType_ExamCardCreateSearch", "produceCardSearchId": "s_wl", "movePositionType": "ProduceCardMovePositionType_Hand", "effectCount": 1}
    ]);
    let master = make_master(tables, data!({"handLimit": 5, "fullPowerAutoEntry": 10}));

    // Blacklist test: "banned" must NOT be created
    let mut cfg_ban = data!({
        "noDraw": true,
        "planType": "ProducePlanType_Plan1",
        "produceCardBlackList": ["banned"]
    });
    let mut eng_ban = Engine::empty(master.clone(), &mut cfg_ban);
    eng_ban.turn = 1;
    eng_ban.limit_turn = 3;
    eng_ban.play_per_turn = 1;
    let c0 = eng_ban.add_card(data!({"id": "maker_ban"}));
    eng_ban.pools.hand.push(c0);
    let mut fast_ban = FastEngine::try_from_engine(&eng_ban).expect("must import");
    eng_ban.step(0).unwrap();
    fast_ban.step(0).unwrap();
    assert_eq!(eng_ban.pools.hand.len(), 0);
    assert_eq!(fast_ban.hand_len(), 0, "blacklisted card must not be created");

    // Cross-plan whitelist test: Plan2 card "wl" MUST be created under Plan1
    let mut cfg_wl = data!({
        "noDraw": true,
        "planType": "ProducePlanType_Plan1",
        "planIgnoreProduceCardWhiteList": ["wl"]
    });
    let mut eng_wl = Engine::empty(master, &mut cfg_wl);
    eng_wl.turn = 1;
    eng_wl.limit_turn = 3;
    eng_wl.play_per_turn = 1;
    let c1 = eng_wl.add_card(data!({"id": "maker_wl"}));
    eng_wl.pools.hand.push(c1);
    let mut fast_wl = FastEngine::try_from_engine(&eng_wl).expect("must import");
    eng_wl.step(0).unwrap();
    fast_wl.step(0).unwrap();
    assert_eq!(eng_wl.pools.hand.len(), 1);
    assert_eq!(fast_wl.hand_len(), 1, "whitelisted cross-plan card must be created");
    assert_eq!(fast_wl.hand_card_id(0), "wl");
}

/// R12 (normal `Engine` audit vs non-audit): repeated `set_status_value` must produce the exact
/// same total status turns regardless of whether `audit` is enabled.
#[test]
fn r12_engine_set_status_value_matches_between_audit_and_non_audit() {
    let tables = empty_tables();
    let master = make_master(tables, data!({}));
    let mut e_audit = Engine::empty(master.clone(), &mut data!({"audit": true}));
    let mut e_fast = Engine::empty(master, &mut data!({"audit": false}));
    for e in [&mut e_audit, &mut e_fast] {
        e.turn = 1;
        e.limit_turn = 5;
        e.set_status_value("parameterBuff", 1, Some(2));
        e.set_status_value("parameterBuff", 1, Some(3));
    }
    assert_eq!(e_audit.status_turns("parameterBuff"), 5);
    assert_eq!(
        e_fast.status_turns("parameterBuff"),
        e_audit.status_turns("parameterBuff"),
        "non-audit Engine must preserve total parameterBuff turns identically to audit mode"
    );
}

/// Phase 0 synthetic differential fuzz: exercises stances, buffs, drinks, enchants, timers,
/// card creation, random search, growth, and Select prompts across multiple seeds, asserting
/// step-by-step exact parity between `FastEngine` and `Engine`.
#[test]
fn p0_synthetic_differential_fuzz_matches_engine_step_by_step() {
    let mut tables = empty_tables();
    tables["ProduceExamTrigger"] = data!([
        {"id": "t_end", "phaseTypes": ["ProduceExamPhaseType_ExamEndTurn"]},
        {"id": "t_play", "phaseTypes": ["ProduceExamPhaseType_ExamCardPlayAfter"]}
    ]);
    tables["ProduceCardSearch"] = data!([
        {"id": "s_deck_rnd", "cardPositionType": "ProduceCardPositionType_Deck", "orderType": "ProduceCardSearchOrderType_Random", "limitCount": 2},
        {"id": "s_hand", "cardPositionType": "ProduceCardPositionType_Hand"},
        {"id": "s_deck_all", "cardPositionType": "ProduceCardPositionType_DeckAll"}
    ]);
    tables["ProduceCardGrowEffect"] = data!([
        {"id": "g_les", "effectType": "LessonAdd", "value": 4}
    ]);
    tables["ProduceExamStatusEnchant"] = data!([
        {"id": "enc_end", "produceExamTriggerId": "t_end", "produceExamEffectIds": ["ef_blk"], "triggerCount": 0, "effectTurn": 3},
        {"id": "enc_play", "produceExamTriggerId": "t_play", "produceExamEffectIds": ["ef_rev"], "triggerCount": 2, "effectTurn": -1}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id": "ef_les", "effectType": "ProduceExamEffectType_ExamLesson", "effectValue1": 12, "effectCount": 1},
        {"id": "ef_blk", "effectType": "ProduceExamEffectType_ExamBlock", "effectValue1": 5},
        {"id": "ef_rev", "effectType": "ProduceExamEffectType_ExamReview", "effectValue1": 3},
        {"id": "ef_conc", "effectType": "ProduceExamEffectType_ExamLessonBuff", "effectValue1": 4},
        {"id": "ef_aggr", "effectType": "ProduceExamEffectType_ExamCardPlayAggressive", "effectValue1": 3},
        {"id": "ef_pb", "effectType": "ProduceExamEffectType_ExamParameterBuff", "effectValue1": 1, "effectTurn": 2},
        {"id": "ef_draw", "effectType": "ProduceExamEffectType_ExamCardDraw", "effectValue1": 1},
        {"id": "ef_stance_c", "effectType": "ProduceExamEffectType_ExamConcentration", "effectValue1": 1},
        {"id": "ef_stance_p", "effectType": "ProduceExamEffectType_ExamPreservation", "effectValue1": 1},
        {"id": "ef_fpp", "effectType": "ProduceExamEffectType_ExamFullPowerPoint", "effectValue1": 5},
        {"id": "ef_enc_end", "effectType": "ProduceExamEffectType_ExamStatusEnchant", "produceExamStatusEnchantId": "enc_end"},
        {"id": "ef_enc_play", "effectType": "ProduceExamEffectType_ExamStatusEnchant", "produceExamStatusEnchantId": "enc_play"},
        {"id": "ef_grow", "effectType": "ProduceExamEffectType_ExamAddGrowEffect", "produceCardSearchId": "s_deck_all", "produceCardGrowEffectIds": ["g_les"]},
        {"id": "ef_create", "effectType": "ProduceExamEffectType_ExamCardCreateId", "targetProduceCardId": "c_hit", "pickCountMin": 1, "pickCountMax": 1, "movePositionType": "ProduceCardMovePositionType_Hand"},
        {"id": "ef_sel_hold", "effectType": "ProduceExamEffectType_ExamCardMove", "produceCardSearchId": "s_deck_rnd", "movePositionType": "ProduceCardMovePositionType_Hold", "pickRangeType": "Select", "pickCountMin": 0, "pickCountMax": 1, "effectCount": 1},
        {"id": "ef_timer", "effectType": "ProduceExamEffectType_ExamEffectTimer", "effectTurn": 2, "chainProduceExamEffectIds": ["ef_les"]}
    ]);
    tables["ProduceDrink"] = data!([
        {"id": "dr_draw_sel", "produceDrinkEffectIds": ["ef_draw", "ef_sel_hold"]},
        {"id": "dr_buff", "produceDrinkEffectIds": ["ef_pb", "ef_fpp"]}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "c_hit", "category": "ActiveSkill", "stamina": 2, "playEffects": [{"produceExamEffectId": "ef_les"}, {"produceExamEffectId": "ef_aggr"}]},
        {"id": "c_buf", "category": "MentalSkill", "stamina": 1, "playEffects": [{"produceExamEffectId": "ef_conc"}, {"produceExamEffectId": "ef_blk"}, {"produceExamEffectId": "ef_enc_end"}]},
        {"id": "c_stance", "category": "MentalSkill", "stamina": 1, "playEffects": [{"produceExamEffectId": "ef_stance_c"}, {"produceExamEffectId": "ef_fpp"}, {"produceExamEffectId": "ef_grow"}]},
        {"id": "c_pres", "category": "MentalSkill", "stamina": 0, "playEffects": [{"produceExamEffectId": "ef_stance_p"}, {"produceExamEffectId": "ef_enc_play"}, {"produceExamEffectId": "ef_timer"}]},
        {"id": "c_mk", "category": "ActiveSkill", "stamina": 1, "playEffects": [{"produceExamEffectId": "ef_create"}, {"produceExamEffectId": "ef_les"}]}
    ]);
    let master = make_master(tables, data!({"handLimit": 5, "holdLimit": 2, "fullPowerAutoEntry": 10}));

    let mut prng = 0x5eed_c0de_1234_5678u64;
    let next_u64 = |s: &mut u64| {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *s = x;
        x
    };

    for trial in 0..16u32 {
        let mut cfg = data!({
            "randomState": 1000u32 + trial * 7919,
            "turnTargets": ["vocal", "dance", "visual", "vocal", "dance", "visual"],
            "turnPermils": [1000, 1200, 1500, 1000, 1300, 2000],
            "attributePermils": {"vocal": 1500, "dance": 1200, "visual": 1000},
            "turnEndStaminaRecovery": 2
        });
        let mut eng = Engine::empty(master.clone(), &mut cfg);
        eng.turn = 1;
        eng.limit_turn = 6;
        eng.play_per_turn = 1;
        eng.draw_per_turn = 3;
        eng.stamina = 20;
        eng.max_stamina = 20;
        eng.drinks.push(Drink::new(data!("dr_draw_sel")).unwrap());
        eng.drinks.push(Drink::new(data!("dr_buff")).unwrap());
        let ids = ["c_hit", "c_buf", "c_stance", "c_pres", "c_mk", "c_hit", "c_buf", "c_stance", "c_hit"];
        for (idx, cid) in ids.iter().enumerate() {
            let c = eng.add_card(data!({"id": *cid}));
            if idx < 3 { eng.pools.hand.push(c); } else { eng.pools.deck.push(c); }
        }

        let mut fast = FastEngine::try_from_engine(&eng).expect("synthetic board must import");
        fast.set_strict_select_replay(true);

        let mut acts_buf = Vec::with_capacity(28);
        let mut sels = Vec::new();
        for step_idx in 0..64 {
            assert_eq!(fast.is_finished(), eng.is_finished(), "trial={trial} step={step_idx} finished");
            if fast.is_finished() { break; }
            acts_buf.clear();
            fast.legal_actions(|a| acts_buf.push(a), None);
            let n_act = acts_buf.len();
            assert!(n_act > 0);
            let act = acts_buf[(next_u64(&mut prng) as usize) % n_act];
            let f_res = fast.step_recording_selects(act, &mut sels);
            let e_res = eng.step_with_selects(act, sels.clone());
            match (&f_res, &e_res) {
                (Ok(()), Ok(())) => {}
                (Err(FastErr::ScoreLimit), Err(msg)) if msg == "score-limit-reached" => {}
                _ => panic!("trial={trial} step={step_idx} act={act} res mismatch: fast={f_res:?} eng={e_res:?}"),
            }
            assert_eq!(fast.score_of(), eng.score_of(), "trial={trial} step={step_idx} score");
            assert_eq!(fast.stamina(), eng.stamina, "trial={trial} step={step_idx} stamina");
            assert_eq!(fast.block(), eng.block, "trial={trial} step={step_idx} block");
            assert_eq!(fast.stance(), (eng.stance.ty as i8, eng.stance.step as i8), "trial={trial} step={step_idx} stance");
            assert_eq!(fast.turn(), eng.turn, "trial={trial} step={step_idx} turn");
            assert_eq!(fast.rng(), eng.rng, "trial={trial} step={step_idx} rng");
            assert_eq!(fast.hand_len(), eng.pools.hand.len(), "trial={trial} step={step_idx} hand_len");
            assert_eq!(fast.deck_len(), eng.pools.deck.len(), "trial={trial} step={step_idx} deck_len");
            assert_eq!(fast.grave_len(), eng.pools.grave.len(), "trial={trial} step={step_idx} grave_len");
            assert_eq!(fast.lost_len(), eng.pools.lost.len(), "trial={trial} step={step_idx} lost_len");
            assert_eq!(fast.hold_len(), eng.pools.hold.len(), "trial={trial} step={step_idx} hold_len");
        }
        assert!(fast.is_finished() && eng.is_finished(), "trial={trial} should finish");
        assert_eq!(fast.score_of(), eng.score_of(), "trial={trial} terminal score");
    }
}

/// Phase 1: Overflow parity for >64 cards, handLimit/holdLimit=20, hold release >16,
/// >48 status layers, >16 scheduled timers, >8 drinks, and `future_deck` refill.
#[test]
fn p1_overflow_cards_hand_hold_drinks_layers_sched_and_future_deck() {
    let mut tables = empty_tables();
    tables["ProduceExamEffect"] = data!([
        {"id": "ping", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 5},
        {"id": "add_pb", "effectType": "ProduceExamEffectType_ExamParameterBuffAdditiveFix", "effectValue1": 1, "effectTurn": 4},
        {"id": "timer_ping", "effectType": "ProduceExamEffectType_ExamEffectTimer", "effectTurn": 1, "chainProduceExamEffectIds": ["ping"]},
        {"id": "mk20", "effectType": "ProduceExamEffectType_ExamCardCreateId", "targetProduceCardId": "c_ping", "pickCountMin": 20, "pickCountMax": 20, "movePositionType": "ProduceCardMovePositionType_Deck"},
        {"id": "fpp10", "effectType": "ProduceExamEffectType_ExamFullPowerPoint", "effectValue1": 10},
        {"id": "les", "effectType": "ProduceExamEffectType_ExamLesson", "effectValue1": 10, "effectCount": 1}
    ]);
    tables["ProduceDrink"] = data!([
        {"id": "dr_ping", "produceDrinkEffectIds": ["ping"]},
        {"id": "dr_mk20", "produceDrinkEffectIds": ["mk20"]},
        {"id": "dr_timer", "produceDrinkEffectIds": ["timer_ping"]}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "c_ping", "stamina": 0, "playEffects": [{"produceExamEffectId": "ping"}, {"produceExamEffectId": "les"}]},
        {"id": "c_fpp", "stamina": 0, "playEffects": [{"produceExamEffectId": "fpp10"}]}
    ]);
    let master = make_master(tables, data!({"handLimit": 20, "holdLimit": 20, "fullPowerAutoEntry": 10}));
    let mut cfg = data!({"randomState": 9999});
    let mut eng = Engine::empty(master.clone(), &mut cfg);
    eng.turn = 1;
    eng.limit_turn = 4;
    eng.play_per_turn = 1;
    eng.draw_per_turn = 4;
    // 12 drinks (> MAX_DRINKS=8)
    for _ in 0..10 {
        eng.drinks.push(Drink::new(data!("dr_ping")).unwrap());
    }
    eng.drinks.push(Drink::new(data!("dr_mk20")).unwrap());
    eng.drinks.push(Drink::new(data!("dr_timer")).unwrap());
    // 70 initial cards (> MAX_CARDS=64): 2 in hand, 18 in hold, 2 in deck, 48 split across future_deck
    let cf = eng.add_card(data!({"id": "c_fpp"}));
    eng.pools.hand.push(cf);
    let cp = eng.add_card(data!({"id": "c_ping"}));
    eng.pools.hand.push(cp);
    for _ in 0..18 {
        let c = eng.add_card(data!({"id": "c_ping"}));
        eng.pools.hold.push(c);
    }
    for _ in 0..2 {
        let c = eng.add_card(data!({"id": "c_ping"}));
        eng.pools.deck.push(c);
    }
    let mut fut1 = Vec::new();
    for _ in 0..48 {
        fut1.push(eng.add_card(data!({"id": "c_ping"})));
    }
    eng.future_deck.push(fut1);
    // 55 status layers (> MAX_LAYERS=48)
    let ef_add_pb = master.effect("add_pb").clone();
    for _ in 0..55 {
        eng.apply_effect_cell(&ef_add_pb, None).unwrap();
    }
    // 20 scheduled timers (> MAX_SCHED=16)
    let ef_timer = master.effect("timer_ping").clone();
    for _ in 0..20 {
        eng.apply_effect_cell(&ef_timer, None).unwrap();
    }

    let mut fast = FastEngine::try_from_engine(&eng).expect("overflow board must import");
    assert_eq!(fast.drinks_len(), 12);
    assert_eq!(fast.hold_len(), 18);

    // Use drink slot 10 (mk20 -> creates 20 more cards, total 90 cards!) and slot 9 (ping)
    for act in [-2 - 10, -2 - 9, -2 - 11, 0, -1, 0, -1] {
        if eng.is_finished() { break; }
        eng.step(act).unwrap();
        fast.step(act).unwrap();
        assert_eq!(fast.score_of(), eng.score_of(), "act={act} score mismatch");
        assert_eq!(fast.turn(), eng.turn, "act={act} turn mismatch");
        assert_eq!(fast.hand_len(), eng.pools.hand.len(), "act={act} hand_len mismatch");
        assert_eq!(fast.hold_len(), eng.pools.hold.len(), "act={act} hold_len mismatch");
        assert_eq!(fast.deck_len(), eng.pools.deck.len(), "act={act} deck_len mismatch");
        assert_eq!(fast.grave_len(), eng.pools.grave.len(), "act={act} grave_len mismatch");
        assert_eq!(fast.rng(), eng.rng, "act={act} rng mismatch");
    }
    // Hold release pushed 18 cards + 4 drawn -> 22 cards in hand on turn 2!
    assert!(eng.score_of() > 0);
}

/// Phase 1: >16 queued force-plays and deferred after-play hooks overflow cleanly matching Engine.
#[test]
fn p1_overflow_force_plays_and_deferred_after_match_engine() {
    let mut tables = empty_tables();
    tables["ProduceExamTrigger"] = data!([
        {"id": "t_after", "phaseTypes": ["ProduceExamPhaseType_ExamCardPlayAfter"]}
    ]);
    tables["ProduceCardSearch"] = data!([
        {"id": "all_hold", "cardPositionType": "ProduceCardPositionType_Hold", "limitCount": 0}
    ]);
    tables["ProduceExamStatusEnchant"] = data!([
        {"id": "enc_after", "produceExamTriggerId": "t_after", "produceExamEffectIds": ["ping1"], "triggerCount": 0, "effectTurn": -1}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id": "fp_all", "effectType": "ProduceExamEffectType_ExamForcePlayCardSearch", "produceCardSearchId": "all_hold", "pickRangeType": "PickRangeType_All"},
        {"id": "ping10", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 10},
        {"id": "ping1", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 1}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "launcher", "stamina": 0, "playEffects": [{"produceExamEffectId": "fp_all"}]},
        {"id": "h", "stamina": 0, "playEffects": [{"produceExamEffectId": "ping10"}]}
    ]);
    let master = make_master(tables, data!({"holdLimit": 20, "handLimit": 20}));
    let mut eng = Engine::empty(master, &mut data!({"noDraw": true}));
    eng.turn = 1;
    eng.limit_turn = 3;
    eng.play_per_turn = 1;
    eng.register_enchant("enc_after", &data!({})).unwrap();
    let l = eng.add_card(data!({"id": "launcher"}));
    eng.pools.hand.push(l);
    for _ in 0..18 {
        let h = eng.add_card(data!({"id": "h"}));
        eng.pools.hold.push(h);
    }
    let mut fast = FastEngine::try_from_engine(&eng).expect("must import");
    eng.step(0).unwrap();
    fast.step(0).unwrap();
    // 18 forced cards * 10 + 19 after-play hooks * 1 = 199
    assert_eq!(eng.score_of(), 199);
    assert_eq!(fast.score_of(), eng.score_of());
    assert_eq!(fast.hold_len(), 0);
    assert_eq!(fast.grave_len(), eng.pools.grave.len());
}

/// Phase 1: Runtime dynamic `EffectAdd`/`EffectChange`/`PlayTriggerChange`, Reduce grows,
/// `EffectBinding::Inline`, and `ExamStatusChange` phase enchant parity with `Engine`.
#[test]
fn p1_inline_effects_runtime_grows_reduce_grows_and_status_change_phase() {
    let mut tables = empty_tables();
    tables["ProduceExamTrigger"] = data!([
        {"id": "t_status_chg", "phaseTypes": ["ProduceExamPhaseType_ExamStatusChange"]},
        {"id": "t_end", "phaseTypes": ["ProduceExamPhaseType_ExamEndTurn"]},
        {"id": "t_block_up", "phaseTypes": [], "condition": {"kind": "BlockUp", "value": 999}}
    ]);
    tables["ProduceCardSearch"] = data!([
        {"id": "s_hand", "cardPositionType": "ProduceCardPositionType_Hand"}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id": "ef_les", "effectType": "ProduceExamEffectType_ExamLesson", "effectValue1": 20, "effectCount": 1},
        {"id": "ef_blk", "effectType": "ProduceExamEffectType_ExamBlock", "effectValue1": 10},
        {"id": "ef_ping", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 7},
        {"id": "ef_ping50", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 50},
        {"id": "ef_pb", "effectType": "ProduceExamEffectType_ExamParameterBuff", "effectValue1": 1, "effectTurn": 2},
        {"id": "ef_grow_all", "effectType": "ProduceExamEffectType_ExamAddGrowEffect", "produceCardSearchId": "s_hand",
            "produceCardGrowEffectIds": ["g_les_red", "g_blk_red"]}
    ]);
    tables["ProduceCardGrowEffect"] = data!([
        {"id": "g_les_red", "effectType": "LessonReduce", "value": 5},
        {"id": "g_blk_red", "effectType": "BlockReduce", "value": 3},
        {"id": "g_add_ping", "effectType": "EffectAdd", "playProduceExamEffectId": "ef_ping"},
        {"id": "g_chg_ping", "effectType": "EffectChange", "targetProduceExamEffectIds": ["ef_ping"], "playProduceExamEffectId": "ef_ping50"}
    ]);
    tables["ProduceExamStatusEnchant"] = data!([
        {"id": "enc_status", "produceExamTriggerId": "t_status_chg", "produceExamEffectIds": ["ef_ping"], "triggerCount": 2, "effectTurn": -1}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "c_grower", "stamina": 0, "playEffects": [{"produceExamEffectId": "ef_grow_all"}, {"produceExamEffectId": "ef_pb"}]},
        {"id": "c_target", "stamina": 0, "playEffects": [{"produceExamEffectId": "ef_les"}, {"produceExamEffectId": "ef_blk"}]}
    ]);
    let master = make_master(tables, data!({"handLimit": 5, "examParameterBuffPermil": 1500}));
    let mut cfg = data!({
        "noDraw": true,
        "turnScoring": true,
        "turnTargets": ["vocal", "vocal", "vocal"],
        "turnPermils": [1000, 1000, 1000],
        "attributePermils": {"vocal": 1000, "dance": 1000, "visual": 1000}
    });
    let mut eng = Engine::empty(master, &mut cfg);
    eng.turn = 1;
    eng.limit_turn = 3;
    eng.play_per_turn = 2;
    eng.register_enchant("enc_status", &data!({})).unwrap();
    // Register an inline effect scheduled timer (EffectBinding::Inline)
    eng.scheduled.push(crate::enchant_state::Scheduled {
        at: 1,
        phase: crate::enchant_state::ScheduledPhase::End,
        effect: crate::enchant_state::EffectBinding::inline(data!({"effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 13})),
        source: Some("item".into()),
    });
    let cg = eng.add_card(data!({"id": "c_grower"}));
    let ct = eng.add_card(data!({
        "id": "c_target",
        "customizeCount": 2,
        "customizeGrowEffectIds": ["g_add_ping", "g_chg_ping"]
    }));
    eng.pools.hand.push(cg);
    eng.pools.hand.push(ct);

    let mut fast = FastEngine::try_from_engine(&eng).expect("inline + ExamStatusChange must import");
    // Play grower (applies runtime LessonReduce, BlockReduce, and triggers ExamStatusChange!)
    eng.step(0).unwrap();
    fast.step(0).unwrap();
    assert_eq!(fast.score_of(), eng.score_of(), "after grower score");
    // Play grown + customized target card (Lesson 20-5=15 with parameterBuff +50%, BlockReduce is a no-op matching Engine -> block 10, EffectAdd+EffectChange -> +50)
    eng.step(0).unwrap();
    fast.step(0).unwrap();
    assert_eq!(fast.score_of(), eng.score_of(), "after grown target score");
    assert_eq!(fast.block(), eng.block, "after grown target block");
    assert_eq!(fast.block(), 10);
    // End turn triggers inline scheduled timer (+13)
    eng.step(-1).unwrap();
    fast.step(-1).unwrap();
    assert_eq!(fast.score_of(), eng.score_of(), "after inline timer end_turn score");
    assert!(eng.score_of() >= 43, "expected Lesson(20-5)*1.5 + EffectAdd + inline timer, got {}", eng.score_of());
}

/// Phase 1: `strict = false` vs `strict = true` parity on unmodeled effects.
#[test]
fn p1_strict_vs_non_strict_unmodeled_parity() {
    let mut tables = empty_tables();
    tables["ProduceExamEffect"] = data!([
        {"id": "ef_unk", "effectType": "ProduceExamEffectType_TotallyUnknownFutureEffect", "effectValue1": 1},
        {"id": "ef_ping", "effectType": "ProduceExamEffectType_ExamAggressive", "effectValue1": 25}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "c_mix", "stamina": 0, "playEffects": [{"produceExamEffectId": "ef_unk"}, {"produceExamEffectId": "ef_ping"}]}
    ]);
    let master = make_master(tables, data!({"handLimit": 5, "examParameterBuffPermil": 1500}));

    // Non-strict: records unmodeled message and continues to execute ef_ping (+25)
    let mut eng_loose = Engine::empty(master.clone(), &mut data!({"noDraw": true, "strict": false}));
    eng_loose.turn = 1;
    eng_loose.limit_turn = 3;
    eng_loose.play_per_turn = 1;
    let c1 = eng_loose.add_card(data!({"id": "c_mix"}));
    eng_loose.pools.hand.push(c1);
    let mut fast_loose = FastEngine::try_from_engine(&eng_loose).expect("non-strict must import");
    eng_loose.step(0).unwrap();
    fast_loose.step(0).unwrap();
    assert_eq!(fast_loose.score_of(), eng_loose.score_of());
    assert_eq!(fast_loose.score_of(), 25);
    assert!(!fast_loose.unmodeled().is_empty(), "non-strict must record unmodeled message");

    // Strict: returns error on unmodeled effect
    let mut eng_strict = Engine::empty(master, &mut data!({"noDraw": true}));
    eng_strict.strict = true;
    eng_strict.turn = 1;
    eng_strict.limit_turn = 3;
    eng_strict.play_per_turn = 1;
    let c2 = eng_strict.add_card(data!({"id": "c_mix"}));
    eng_strict.pools.hand.push(c2);
    let mut fast_strict = FastEngine::try_from_engine(&eng_strict).expect("strict must import");
    assert!(eng_strict.step(0).is_err());
    assert_eq!(fast_strict.step(0), Err(FastErr::Unsupported));
    assert!(!fast_strict.unmodeled().is_empty());
}

fn select_test_master() -> Arc<Master> {
    let mut tables = empty_tables();
    tables["ProduceCardSearch"] = data!([
        {"id": "s_deck", "cardPositionType": "ProduceCardPositionType_Deck"},
        {"id": "s_hand", "cardPositionType": "ProduceCardPositionType_Hand"}
    ]);
    tables["ProduceExamEffect"] = data!([
        {
            "id": "ef_pick_2_2",
            "effectType": "ProduceExamEffectType_ExamCardMove",
            "produceCardSearchId": "s_deck",
            "movePositionType": "ProduceCardMovePositionType_Lost",
            "pickRangeType": "ProducePickRangeType_Select",
            "pickCountMin": 2,
            "pickCountMax": 2
        },
        {
            "id": "ef_pick_0_3",
            "effectType": "ProduceExamEffectType_ExamCardMove",
            "produceCardSearchId": "s_deck",
            "movePositionType": "ProduceCardMovePositionType_Lost",
            "pickRangeType": "ProducePickRangeType_Select",
            "pickCountMin": 0,
            "pickCountMax": 3
        },
        {
            "id": "ef_short_2",
            "effectType": "ProduceExamEffectType_ExamCardMove",
            "produceCardSearchId": "s_deck",
            "movePositionType": "ProduceCardMovePositionType_Lost",
            "pickRangeType": "ProducePickRangeType_Select",
            "pickCountType": "ProducePickCountType_Shortage",
            "pickCountMin": 2,
            "pickCountMax": 2,
            "pickCountReferenceProduceCardSearchId": "s_hand"
        },
        {
            "id": "ef_short_3",
            "effectType": "ProduceExamEffectType_ExamCardMove",
            "produceCardSearchId": "s_deck",
            "movePositionType": "ProduceCardMovePositionType_Lost",
            "pickRangeType": "ProducePickRangeType_Select",
            "pickCountType": "ProducePickCountType_Shortage",
            "pickCountMin": 3,
            "pickCountMax": 3,
            "pickCountReferenceProduceCardSearchId": "s_hand"
        },
        {
            "id": "ef_short_4",
            "effectType": "ProduceExamEffectType_ExamCardMove",
            "produceCardSearchId": "s_deck",
            "movePositionType": "ProduceCardMovePositionType_Lost",
            "pickRangeType": "ProducePickRangeType_Select",
            "pickCountType": "ProducePickCountType_Shortage",
            "pickCountMin": 4,
            "pickCountMax": 4,
            "pickCountReferenceProduceCardSearchId": "s_hand"
        },
        {
            "id": "ef_create_one",
            "effectType": "ProduceExamEffectType_ExamCardCreateId",
            "targetProduceCardId": "c_tok",
            "movePositionType": "ProduceCardMovePositionType_Hand",
            "pickCountMin": 1,
            "pickCountMax": 1
        }
    ]);
    tables["ProduceCard"] = data!([
        {"id": "c_tok", "upgradeCount": 0, "category": "ProduceCardCategory_ActiveSkill", "stamina": 0, "playEffects": []},
        {"id": "c_pick2", "upgradeCount": 0, "category": "ProduceCardCategory_MentalSkill", "stamina": 0, "playEffects": [{"produceExamEffectId": "ef_pick_2_2"}]},
        {"id": "c_pick03", "upgradeCount": 0, "category": "ProduceCardCategory_MentalSkill", "stamina": 0, "playEffects": [{"produceExamEffectId": "ef_pick_0_3"}]},
        {"id": "c_short2", "upgradeCount": 0, "category": "ProduceCardCategory_MentalSkill", "stamina": 0, "playEffects": [{"produceExamEffectId": "ef_short_2"}]},
        {"id": "c_short3", "upgradeCount": 0, "category": "ProduceCardCategory_MentalSkill", "stamina": 0, "playEffects": [{"produceExamEffectId": "ef_short_3"}]},
        {"id": "c_short4", "upgradeCount": 0, "category": "ProduceCardCategory_MentalSkill", "stamina": 0, "playEffects": [{"produceExamEffectId": "ef_short_4"}]},
        {"id": "c_mk", "upgradeCount": 0, "category": "ProduceCardCategory_MentalSkill", "stamina": 0, "playEffects": [{"produceExamEffectId": "ef_create_one"}]}
    ]);
    make_master(tables, data!({"handLimit": 5, "examParameterBuffPermil": 1500}))
}

fn select_opening(play_card: &str, extra_hand: usize, history: Cell) -> Cell {
    let mut hand = vec![data!({"id": play_card, "upgradeCount": 0})];
    for _ in 0..extra_hand {
        hand.push(data!({"id": "c_tok", "upgradeCount": 0}));
    }
    let deck = vec![
        data!({"id": "c_tok", "upgradeCount": 0, "guid": "d0"}),
        data!({"id": "c_tok", "upgradeCount": 0, "guid": "d1"}),
        data!({"id": "c_tok", "upgradeCount": 0, "guid": "d2"}),
    ];
    data!({
        "audit": !history.is_null(),
        "strict": true,
        "noDraw": true,
        "autoEndTurn": false,
        "limitTurn": 5,
        "playPerTurn": 2,
        "stamina": 20,
        "maxStamina": 20,
        "initialHand": Cell::array(hand),
        "deck": Cell::array(deck),
        "historyActions": history,
        "historyCursor": 0
    })
}

#[test]
fn simcore_recorded_select_preserves_native_counts_and_order() {
    use super::observer::AuditObserver;
    use super::select::HistoryReplaySelect;
    use super::state::SimCore;

    let master = select_test_master();
    for indexes in [vec![], vec![2usize], vec![2, 0], vec![2, 0, 1]] {
        let hist = data!([
            {"type": 1, "indexes": [0]},
            {"type": 4, "indexes": indexes.iter().map(|&i| Cell::from(i as i64)).collect::<Vec<_>>()}
        ]);
        let opts = select_opening("c_pick2", 0, hist);
        let mut sim = SimCore::<AuditObserver, HistoryReplaySelect>::from_opening_cell(
            Arc::clone(&master),
            opts,
        )
        .unwrap();
        sim.play_audit(0, true, Some(1)).unwrap();
        assert_eq!(sim.selector().history_cursor, 2);
        assert_eq!(sim.deck_len(), 3 - indexes.len());
    }
}

#[test]
fn simcore_select_rejects_duplicate_and_out_of_range() {
    use super::observer::{AuditObserver, NoopObserver};
    use super::select::{ExplicitQueueSelect, HistoryReplaySelect};
    use super::state::SimCore;

    let master = select_test_master();
    for bad in [vec![0usize, 0], vec![3], vec![0, usize::MAX]] {
        // Recorded HistoryReplaySelect
        let hist = data!([
            {"type": 1, "indexes": [0]},
            {"type": 4, "indexes": bad.iter().map(|&i| Cell::from(i as u64)).collect::<Vec<_>>()}
        ]);
        let mut rec = SimCore::<AuditObserver, HistoryReplaySelect>::from_opening_cell(
            Arc::clone(&master),
            select_opening("c_pick03", 0, hist),
        )
        .unwrap();
        let err = rec.play_audit(0, true, Some(1)).unwrap_err();
        assert!(err.contains("invalid Select"), "recorded bad={bad:?} err={err}");

        // ExplicitQueueSelect
        let mut exp = SimCore::<NoopObserver, ExplicitQueueSelect>::from_opening_cell(
            Arc::clone(&master),
            select_opening("c_pick03", 0, Cell::Null),
        )
        .unwrap();
        let err = exp.step_with_selects(0, vec![bad.clone()]).unwrap_err();
        assert!(err.contains("invalid Select"), "explicit bad={bad:?} err={err}");
    }
}

#[test]
fn simcore_explicit_select_enforces_bounds_required_and_unused() {
    use super::observer::NoopObserver;
    use super::select::ExplicitQueueSelect;
    use super::state::SimCore;

    let master = select_test_master();

    // Missing select -> SELECT_REQUIRED
    let mut req = SimCore::<NoopObserver, ExplicitQueueSelect>::from_opening_cell(
        Arc::clone(&master),
        select_opening("c_pick2", 0, Cell::Null),
    )
    .unwrap();
    let err = req.step_with_selects(0, vec![]).unwrap_err();
    assert!(err.contains("SELECT_REQUIRED"), "expected SELECT_REQUIRED, got {err}");

    // Min/max violation
    for bad in [vec![], vec![1usize], vec![2, 0, 1]] {
        let mut sim = SimCore::<NoopObserver, ExplicitQueueSelect>::from_opening_cell(
            Arc::clone(&master),
            select_opening("c_pick2", 0, Cell::Null),
        )
        .unwrap();
        let err = sim.step_with_selects(0, vec![bad.clone()]).unwrap_err();
        assert!(err.contains("invalid Select"), "bad={bad:?} err={err}");
    }

    // Valid selection succeeds
    let mut ok_sim = SimCore::<NoopObserver, ExplicitQueueSelect>::from_opening_cell(
        Arc::clone(&master),
        select_opening("c_pick2", 0, Cell::Null),
    )
    .unwrap();
    ok_sim.step_with_selects(0, vec![vec![2, 0]]).unwrap();
    assert_eq!(ok_sim.deck_len(), 1);

    // Extra unused Select -> rejected ("used 1/2 Selects")
    let mut extra = SimCore::<NoopObserver, ExplicitQueueSelect>::from_opening_cell(
        Arc::clone(&master),
        select_opening("c_pick2", 0, Cell::Null),
    )
    .unwrap();
    let err = extra.step_with_selects(0, vec![vec![2, 0], vec![0]]).unwrap_err();
    assert!(err.contains("used 1/2 Selects"), "expected unused selects error, got {err}");
}

#[test]
fn simcore_shortage_select_distinguishes_recorded_vs_interactive() {
    use super::observer::{AuditObserver, NoopObserver};
    use super::select::{ExplicitQueueSelect, HistoryReplaySelect};
    use super::state::SimCore;

    let master = select_test_master();
    // Play card leaves 2 cards in hand (extra_hand = 2) so Shortage against hand (len=2):
    // wanted=2 -> needed=0, wanted=3 -> needed=1, wanted=4 -> needed=2
    for (card_id, needed) in [("c_short2", 0usize), ("c_short3", 1), ("c_short4", 2)] {
        let exact: Vec<usize> = (0..needed).collect();
        // Exact shortage passes on explicit
        let mut exp = SimCore::<NoopObserver, ExplicitQueueSelect>::from_opening_cell(
            Arc::clone(&master),
            select_opening(card_id, 2, Cell::Null),
        )
        .unwrap();
        let selects = if needed == 0 { vec![vec![]] } else { vec![exact.clone()] };
        exp.step_with_selects(0, selects).unwrap();
        assert_eq!(exp.deck_len(), 3 - needed);

        // Over-shortage (picking all 3) rejected on explicit
        let mut exp_bad = SimCore::<NoopObserver, ExplicitQueueSelect>::from_opening_cell(
            Arc::clone(&master),
            select_opening(card_id, 2, Cell::Null),
        )
        .unwrap();
        let err = exp_bad.step_with_selects(0, vec![vec![2, 0, 1]]).unwrap_err();
        assert!(err.contains("invalid Select"), "card={card_id} err={err}");

        // Over-shortage accepted on recorded history replay (native is authoritative)
        let hist = data!([
            {"type": 1, "indexes": [0]},
            {"type": 4, "indexes": [2, 0, 1]}
        ]);
        let mut rec = SimCore::<AuditObserver, HistoryReplaySelect>::from_opening_cell(
            Arc::clone(&master),
            select_opening(card_id, 2, hist),
        )
        .unwrap();
        rec.play_audit(0, true, Some(1)).unwrap();
        assert_eq!(rec.deck_len(), 0);
    }
}

#[test]
fn simcore_ended_recorded_history_keeps_empty_select_without_consuming_next() {
    use super::observer::AuditObserver;
    use super::select::HistoryReplaySelect;
    use super::state::SimCore;

    let master = select_test_master();
    // Next history entry after Play(1) is another Play(1), not Select(4) -> history ends for selects
    // without advancing past the second Play(1).
    let hist = data!([
        {"type": 1, "indexes": [0]},
        {"type": 1, "indexes": [0]},
        {"type": 4, "indexes": [0, 1]}
    ]);
    let mut sim = SimCore::<AuditObserver, HistoryReplaySelect>::from_opening_cell(
        Arc::clone(&master),
        select_opening("c_pick2", 0, hist),
    )
    .unwrap();
    sim.play_audit(0, true, Some(1)).unwrap();
    assert!(sim.selector().history_ended);
    assert_eq!(sim.selector().history_cursor, 1);
    assert_eq!(sim.deck_len(), 3);
}

#[test]
fn simcore_audit_native_created_identity_applied() {
    use super::observer::AuditObserver;
    use super::select::HistoryReplaySelect;
    use super::state::SimCore;

    let master = select_test_master();
    let mut opts = select_opening("c_mk", 0, Cell::Null);
    opts["audit"] = data!(true);
    opts["nativeCreatedCards"] = data!([
        {"id": "c_tok", "upgradeCount": 0, "guid": "created-guid-1", "fixedDeckOrder": 7}
    ]);
    let mut sim = SimCore::<AuditObserver, HistoryReplaySelect>::from_opening_cell(
        Arc::clone(&master),
        opts,
    )
    .unwrap();
    sim.play_audit(0, true, None).unwrap();
    sim.finalize_audit();
    assert!(sim.observer().native_created_applied);
    assert!(sim.observer().native_created_missing.is_empty());
    assert_eq!(sim.hand_len(), 1);
    let h = sim.hand_card_handle(0);
    assert_eq!(sim.observer().guid_of(h), Some("created-guid-1"));
    assert_eq!(sim.observer().fixed_deck_order_of(h), 0);
}

#[test]
fn nn_extract_sim_parity_within_1e5() {
    use crate::nn::NnVocab;

    let mut tables = empty_tables();
    tables["ProduceDrink"] = data!([
        {"id": "d_rev", "produceDrinkEffectIds": ["ef_rev"]}
    ]);
    tables["ProduceExamTrigger"] = data!([
        {"id": "tr_start", "phaseTypes": ["ProduceExamPhaseType_ExamStartTurn"]}
    ]);
    tables["ProduceExamStatusEnchant"] = data!([
        {"id": "enc_1", "produceExamTriggerId": "tr_start", "produceExamEffectIds": ["ef_blk"]}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id": "ef_rev", "effectType": "ProduceExamEffectType_ExamReview", "effectValue1": 4, "effectCount": 1},
        {"id": "ef_blk", "effectType": "ProduceExamEffectType_ExamBlock", "effectValue1": 5, "effectCount": 1},
        {"id": "ef_hit", "effectType": "ProduceExamEffectType_ExamLesson", "effectValue1": 12, "effectCount": 1},
        {"id": "ef_enc", "effectType": "ProduceExamEffectType_ExamStatusEnchant", "produceExamStatusEnchantId": "enc_1", "effectTurn": -1}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "c_hit", "upgradeCount": 0, "category": "ProduceCardCategory_ActiveSkill", "rarity": "ProduceCardRarity_Ssr", "stamina": 3, "playEffects": [{"produceExamEffectId": "ef_hit"}]},
        {"id": "c_enc", "upgradeCount": 0, "category": "ProduceCardCategory_MentalSkill", "rarity": "ProduceCardRarity_Sr", "stamina": 2, "playEffects": [{"produceExamEffectId": "ef_enc"}, {"produceExamEffectId": "ef_rev"}]}
    ]);
    let master = make_master(tables, data!({"handLimit": 5, "examParameterBuffPermil": 1500}));
    let vocab = NnVocab::from_master(&master);

    let mut eng = Engine::empty(Arc::clone(&master), &mut data!({
        "planType": "Plan2",
        "noDraw": false,
        "turnPermils": [1000, 1500, 2000, 1500, 2500, 3000]
    }));
    eng.turn = 1;
    eng.limit_turn = 6;
    eng.play_per_turn = 2;
    eng.stamina = 25;
    eng.max_stamina = 30;
    eng.drinks.push(Drink::new(data!("d_rev")).unwrap());
    let c1 = eng.add_card(data!({"id": "c_enc"}));
    let c2 = eng.add_card(data!({"id": "c_hit"}));
    let c3 = eng.add_card(data!({"id": "c_hit"}));
    eng.pools.hand.push(c1);
    eng.pools.hand.push(c2);
    eng.pools.deck.push(c3);

    let mut sim = FastEngine::try_from_engine(&eng).unwrap();
    for step_act in [None, Some(0i32), Some(-2), Some(-1)] {
        if let Some(a) = step_act {
            eng.step(a).unwrap();
            sim.step(a).unwrap();
        }
        let ea = vocab.extract_state(&mut eng, None);
        let sa = vocab.extract_state_sim(&mut sim, None);
        for i in 0..ea.global.len() {
            assert!(
                (ea.global[i] - sa.global[i]).abs() <= 1e-5,
                "global[{i}] mismatch after {step_act:?}: eng={} sim={}",
                ea.global[i],
                sa.global[i]
            );
        }
        assert_eq!(ea.hand_ids, sa.hand_ids);
        assert_eq!(ea.deck_ids, sa.deck_ids);
        assert_eq!(ea.grave_ids, sa.grave_ids);
        assert_eq!(ea.hold_ids, sa.hold_ids);
        assert_eq!(ea.drink_ids, sa.drink_ids);
        assert_eq!(ea.ench_ids, sa.ench_ids);
        assert_eq!(ea.legal_actions, sa.legal_actions);
        assert_eq!(ea.legal_kinds, sa.legal_kinds);
        assert_eq!(ea.legal_ids, sa.legal_ids);
        assert_eq!(ea.legal_hand_pos, sa.legal_hand_pos);
        for (name, ef, sf) in [
            ("hand", &ea.hand_feats, &sa.hand_feats),
            ("deck", &ea.deck_feats, &sa.deck_feats),
            ("grave", &ea.grave_feats, &sa.grave_feats),
            ("hold", &ea.hold_feats, &sa.hold_feats),
        ] {
            assert_eq!(ef.len(), sf.len(), "{name} len");
            for (ci, (a, b)) in ef.iter().zip(sf.iter()).enumerate() {
                for j in 0..a.len() {
                    assert!(
                        (a[j] - b[j]).abs() <= 1e-5,
                        "{name}[{ci}][{j}] mismatch after {step_act:?}: eng={} sim={}",
                        a[j],
                        b[j]
                    );
                }
            }
        }
    }
}

/// Phase 4: verify `Engine` executing 100% through `SimCore<AuditObserver, WireSelectMode>`
/// preserves lossless `Card::residual`, `Status::wire_extras`, `StanceCounts::wire_extras`,
/// `apply_command`, and every `snapshot(true)` JSON wire key.
#[test]
fn p4_wire_facade_lossless_residual_and_snapshot_keys() {
    let mut tables = empty_tables();
    tables["ProduceExamEffect"] = data!([
        {"id": "ef_les", "effectType": "ProduceExamEffectType_ExamLesson", "effectValue1": 12, "effectCount": 1},
        {"id": "ef_rev", "effectType": "ProduceExamEffectType_ExamReview", "effectValue1": 3}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "c_act", "stamina": 2, "playEffects": [{"produceExamEffectId": "ef_les"}]},
        {"id": "c_men", "stamina": 0, "playEffects": [{"produceExamEffectId": "ef_rev"}]}
    ]);
    tables["ProduceDrink"] = data!([
        {"id": "d_rev", "produceDrinkEffectIds": ["ef_rev"]}
    ]);
    let master = make_master(tables, data!({"handLimit": 5}));
    let opening = data!({
        "startTurn": 1,
        "limitTurn": 3,
        "playPerTurn": 2,
        "stamina": 20,
        "maxStamina": 20,
        "noDraw": true,
        "turnScoring": true,
        "turnTargets": ["vocal", "vocal", "vocal"],
        "turnPermils": [1000, 1000, 1000],
        "attributePermils": {"vocal": 1000, "dance": 1000, "visual": 1000},
        "stanceChangeCount": {"concentration": 0, "customWireTag": "keep-me"},
        "initialHand": [
            {"id": "c_act", "customMeta": "preserved-card-residual", "fixedDeckOrder": 7},
            {"id": "c_men", "customMeta": "second-residual"}
        ],
        "drinks": [{"id": "d_rev", "customDrinkTag": 42}]
    });
    let mut eng = Engine::new(master, opening).unwrap();
    eng.statuses.push(crate::Status::from_cell(&data!({
        "id": "customWireStatus",
        "kind": "customWireStatus",
        "value": 9,
        "turns": 5,
        "wireExtraField": "retained"
    })));

    assert!(eng.can_play_card(0).unwrap());
    let costs = eng.card_stats(eng.pools.hand[0]).unwrap();
    assert_eq!(costs.stamina, 2);

    eng.apply_command(&data!({"op": "drink", "id": "d_rev"})).unwrap();
    eng.apply_command(&data!({"op": "play", "index": 0})).unwrap();
    eng.apply_command(&data!({"op": "end"})).unwrap();

    let snap = eng.snapshot(true);
    for key in [
        "turn", "limitTurn", "playCount", "block", "stamina", "maxStamina",
        "score", "judgeParameter", "scoreByAttr", "finished", "rng", "stance",
        "stanceChangeCount", "fullPowerPoint", "fullPowerPointSum", "gimmickEnthusiastic",
        "statuses", "status", "parameterMultiplier", "boundaryCardScore",
        "unsupported", "played", "pools", "drinks",
    ] {
        assert!(!snap[key].is_null(), "missing snapshot(true) key: {key}");
    }
    assert_eq!(snap["turn"], data!(2));
    assert_eq!(snap["score"], data!(15)); // 12 lesson + 3 review at turn end
    assert_eq!(snap["stanceChangeCount"]["customWireTag"], data!("keep-me"));
    assert_eq!(snap["drinks"][0]["customDrinkTag"], data!(42));
    assert_eq!(snap["drinks"][0]["uses"], data!(0));
    assert_eq!(snap["played"].as_array().unwrap().len(), 1);
    assert_eq!(snap["played"][0]["staminaCost"], data!(2));

    // Card residual metadata survives SimCore round-trip
    let grave = snap["pools"]["grave"].as_array().unwrap();
    assert_eq!(grave.len(), 2);
    assert_eq!(grave[0]["customMeta"], data!("preserved-card-residual"));
    assert_eq!(grave[0]["fixedDeckOrder"], data!(7));
    assert_eq!(grave[1]["customMeta"], data!("second-residual"));

    // Unknown status with wire_extras survives SimCore round-trip untouched
    let statuses = snap["statuses"].as_array().unwrap();
    let custom_st = statuses
        .iter()
        .find(|s| s["kind"] == data!("customWireStatus"))
        .expect("customWireStatus must be preserved");
    assert_eq!(custom_st["wireExtraField"], data!("retained"));
    assert_eq!(custom_st["value"], data!(9));
}

// ============================================================================
// Behavioral rule regression tests migrated from retired turn/effects/gauges/growth modules
// (all executing exclusively on SimCore!)
// ============================================================================

#[test]
fn hosted_turn_progress_gate_waits_for_completed_turns_only_in_manual_play() {
    let mut tables = empty_tables();
    tables["ProduceCard"] = data!([{"id":"support","playProduceExamTriggerId":"after-two"}]);
    tables["ProduceExamTrigger"] = data!([{"id":"after-two",
        "fieldStatusTypes":["ProduceExamFieldStatusType_TurnProgressUp"],"fieldStatusValues":[2]}]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    for hosted in [false, true] {
        for turn in 1..=3 {
            let mut e = Engine::new(Arc::clone(&master), data!({
                "hostedAudition":hosted,"skipInitialTurnStart":true,"stamina":20,"maxStamina":20,
                "startTurn":turn,"limitTurn":5,"initialHand":[{"id":"support"}]
            })).unwrap();
            let allowed = turn >= if hosted { 3 } else { 2 };
            assert_eq!(e.can_play_card(0).unwrap(), allowed);
            let mut forced = e.clone();
            forced.play_card_forced_test(0).unwrap();
            assert_eq!(e.step(0).is_ok(), allowed);
        }
    }
}

#[test]
fn hosted_manual_wallet_admission_matches_payment_not_a_clamped_debit() {
    let mut tables = empty_tables();
    tables["ProduceCard"] = data!([
        {"id":"power","upgradeCount":0,"costType":"ExamCostType_ExamFullPowerPoint","costValue":3},
        {"id":"motivation","upgradeCount":0,"costType":"ExamCostType_ExamCardPlayAggressive","costValue":3}
    ]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    for (id, reduction) in [("power", "CostFullPowerPointReduce"), ("motivation", "CostAggressiveReduce")] {
        for discounted in [false, true] {
            let mut card = data!({"id":id});
            if discounted { card["addedGrows"] = data!([{"growType":reduction,"value":1}]); }
            let mut e = Engine::new(Arc::clone(&master), data!({"hostedAudition":true,"skipInitialTurnStart":true,
                "startTurn":1,"limitTurn":3,"stamina":20,"maxStamina":20,"initialHand":[card]})).unwrap();
            e.full_power_point = 2;
            e.set_status_value("enthusiastic", 2, None);
            assert_eq!(e.can_play_card(0).unwrap(), discounted);
            if !discounted {
                let mut forced = e.clone();
                forced.play_card_forced_test(0).unwrap();
                assert!(e.step(0).is_err());
                assert_eq!(e.pools.hand.len(), 1);
                e.full_power_point = 3;
                e.set_status_value("enthusiastic", 3, None);
            }
            assert!(e.can_play_card(0).unwrap());
            e.step(0).unwrap();
            assert_eq!(if id == "power" { e.full_power_point } else { e.status_value("enthusiastic") }, 0);
        }
    }
}

#[test]
fn hosted_manual_coupon_checks_the_listed_wallet_then_waives_the_debit() {
    let mut tables = empty_tables();
    tables["ProduceCard"] = data!([{"id":"shieldable","stamina":5},{"id":"direct","forceStamina":5}]);
    tables["ProduceCardSearch"] = data!([{"id":"all"}]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    for (id, block, minimum) in [("shieldable", 3, 2), ("direct", 20, 5)] {
        for hosted in [false, true] {
            let mut b = Engine::new(Arc::clone(&master), data!({"hostedAudition":hosted,"skipInitialTurnStart":true,
                "startTurn":1,"limitTurn":3,"stamina":10,"maxStamina":10,"initialHand":[{"id":id},{"id":id}]})).unwrap();
            b.auto_end_turn = false;
            b.block = block;
            b.stamina = minimum - 1;
            b.statuses.push(crate::Status::from_cell(&data!({"kind":"cardCostFix","searchId":"all","turns":999,"uses":1,"value":0})));
            assert_eq!(b.card_stats(b.pools.hand[0]).unwrap().stamina, 0);
            assert_eq!(b.can_play_card(0).unwrap(), !hosted);
            if hosted {
                assert!(b.step(0).is_err());
                assert_eq!(b.pools.hand.len(), 2);
                b.stamina = minimum;
            }
            assert!(b.can_play_card(0).unwrap());
            let hp = b.stamina;
            b.step(0).unwrap();
            assert_eq!((b.stamina, b.block), (hp, block));
            assert_eq!(b.card_stats(b.pools.hand[0]).unwrap().stamina, 5);
        }
    }
}

#[test]
fn hosted_manual_stance_surcharge_is_not_an_extra_admission_threshold() {
    let mut tables = empty_tables();
    tables["ProduceCard"] = data!([{"id":"move","stamina":2}]);
    let m = Master::from_pack(data!({"version":2,"rules":{"examConcentrationStaminaMultiplePermil2":2000},"tables":tables})).unwrap();
    let mut b = Engine::new(Arc::new(m), data!({"hostedAudition":true,"skipInitialTurnStart":true,
        "startTurn":1,"limitTurn":3,"stamina":3,"maxStamina":10,"initialHand":[{"id":"move"}]})).unwrap();
    b.auto_end_turn = false;
    b.stance.ty = 1;
    b.stance.step = 2;
    assert_eq!(b.card_stats(b.pools.hand[0]).unwrap().stamina, 5);
    assert!(!b.can_play_card(0).unwrap());
    b.stamina = 4;
    assert!(b.can_play_card(0).unwrap());
    b.step(0).unwrap();
    assert_eq!(b.stamina, 0);
}

#[test]
fn unresolved_middle_effect_preserves_neighbor_trigger_and_strict_error() {
    let mut tables = empty_tables();
    tables["ProduceCard"] = data!([{"id":"combo","upgradeCount":0,"playEffects":[
        {"produceExamEffectId":"three"},{"produceExamEffectId":"missing"},{"produceExamEffectId":"three","produceExamTriggerId":"empty-shield"}]},
        {"id":"plain","upgradeCount":0,"playEffects":[{"produceExamEffectId":"three"},{"produceExamEffectId":"three"}]}]);
    tables["ProduceExamEffect"] = data!([{"id":"three","effectType":"ExamAggressive","effectValue1":3,"effectCount":1}]);
    tables["ProduceExamTrigger"] = data!([{"id":"empty-shield","fieldStatusTypes":["NoBlock"],"fieldStatusValues":[1]}]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    let run = |id: &str, block: i32, strict| {
        let mut b = Engine::new(master.clone(), data!({"startTurn":1,"limitTurn":3,"skipInitialTurnStart":true,
            "stamina":20,"maxStamina":20,"initialHand":[{"id":id,"upgradeCount":3}]})).unwrap();
        b.auto_end_turn = false; b.block = block; b.strict = strict;
        b.step(0).map(|()| b.score_of())
    };
    assert_eq!(run("combo", 0, false), Ok(6));
    assert_eq!(run("combo", 5, false), Ok(3));
    assert!(run("combo", 0, true).is_err());
    assert_eq!(run("plain", 5, true), Ok(6));
}

fn payment_move_case(target: Option<&str>, last: bool) {
    use crate::enchant_state::{EffectBinding, Enchant, EnchantEffect, EnchantRule};
    let mut tables = empty_tables();
    tables["ProduceCard"] = data!([
        {"id":"prior"}, {"id":"after"},
        {"id":"paid","stamina":2,"playEffects":[{"produceExamEffectId":"score"}]}
    ]);
    tables["ProduceExamEffect"] = data!([{"id":"score","effectType":"ExamAggressive","effectValue1":3,"effectCount":1}]);
    tables["ProduceCardSearch"] = data!([{"id":"move","cardPositionType":"Hand","produceCardIds":[target.unwrap_or("prior")]}]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    let hand = if last { data!([{"id":"prior"},{"id":"paid"}]) }
        else { data!([{"id":"prior"},{"id":"paid"},{"id":"after"}]) };
    let mut board = Engine::new(master, data!({"startTurn":1,"limitTurn":3,"skipInitialTurnStart":true,
        "stamina":20,"maxStamina":20,"initialHand":hand})).unwrap();
    board.auto_end_turn = false;
    let before = board.pools.hand.clone();
    let played = before[1];
    if target.is_some() {
        board.enchantments.push(Enchant::new(EnchantRule {
            phase: "ProduceExamPhaseType_ExamStaminaReduceCard".into(),
            effects: vec![EnchantEffect::Bound(EffectBinding::inline(data!({
                "effectType":"ExamCardMove","produceCardSearchId":"move",
                "pickRangeType":"All","movePositionType":"ProduceCardMovePositionType_Lost"
            })))].into_boxed_slice(),
            ..EnchantRule::default()
        }, 1, Some(1)));
    }
    board.step(1).unwrap();
    assert_eq!((board.stamina, board.total_consume_stamina), (18, 2));
    assert_eq!((board.play_count, board.played.len(), board.score_of()), (1, 1, 3));
    assert_eq!(board.played[0].card, played);
    let moved = target.map(|id| *before.iter().find(|&&c| board.card(c).id() == id).unwrap());
    let remaining: Vec<_> = before.iter().copied().filter(|&c| c != played && Some(c) != moved).collect();
    assert_eq!(board.pools.hand, remaining);
    assert_eq!(board.pools.lost, moved.into_iter().collect::<Vec<_>>());
    assert_eq!(board.pools.grave, if moved == Some(played) { vec![] } else { vec![played] });
    for c in before {
        assert_eq!(["hand","deck","grave","lost","hold"].iter().flat_map(|p| board.pools.get(p)).filter(|&&entry| entry == c).count(), 1);
    }
}

#[test]
fn payment_callback_moving_preceding_card_keeps_played_identity() {
    payment_move_case(Some("prior"), false);
}

#[test]
fn payment_callback_moving_preceding_card_allows_original_last_card() {
    payment_move_case(Some("prior"), true);
}

#[test]
fn payment_callback_moving_played_card_preserves_destination() {
    payment_move_case(Some("paid"), false);
}

#[test]
fn paid_play_without_movement_keeps_normal_placement() {
    payment_move_case(None, false);
}

#[test]
fn empty_block_conversion_differs_between_hosted_and_native() {
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":empty_tables()})).unwrap());
    let row = data!({"effectType":"ExamLessonDependBlock","effectValue1":1300,"effectCount":1});
    for (hosted, block, expected) in [(true, 0, 0), (false, 0, 12), (true, 3, 16), (false, 3, 16)] {
        let mut e = Engine::empty(master.clone(), &mut data!({"hostedAudition":hosted}));
        e.set_status_value("concentration", 12, None);
        e.block = block;
        e.apply_effect_cell(&row, None).unwrap();
        assert_eq!((e.score_of(), e.block), (expected, block), "hosted={hosted}, block={block}");
    }
}

#[test]
fn lesson_heal_spends_a_charge_only_on_an_admitted_subject_and_stamina() {
    let mut t = empty_tables();
    t["ProduceExamTrigger"] = data!([{"id":"low-lesson_dance","phaseTypes":["ProduceExamPhaseType_ExamStartTurn"],
        "lessonType":"ProduceStepLessonType_LessonDance","fieldStatusTypes":["ProduceExamFieldStatusType_StaminaLessMultiple"],"fieldStatusValues":[500]}]);
    t["ProduceExamStatusEnchant"] = data!([{"id":"restore","produceExamTriggerId":"low-lesson_dance","produceExamEffectIds":["heal"]}]);
    t["ProduceExamEffect"] = data!([{"id":"heal","effectType":"ExamStaminaRecoverMultiple","effectValue1":150}]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap());
    for (targets, extend, turn, hp, heals) in [
        (data!(["visual","dance"]), true, 3, 18, true),
        (data!(["dance","visual"]), true, 3, 9, false),
        (data!(["visual","dance"]), true, 3, 19, false),
        (data!(["dance","visual"]), false, 3, 9, false),
        (data!(["visual","dance"]), false, 2, 18, true),
        (data!(["dance"]), true, 0, 9, false),
        (data!(["dance",null]), true, 3, 9, false),
        (data!([]), true, 1, 9, false),
    ] {
        let mut b = Engine::empty(Arc::clone(&master), &mut data!({"turnTargets":targets,"extendLastTurnTarget":extend}));
        b.max_stamina = 37;
        b.stamina = hp;
        b.turn = turn;
        let item = b.register_enchant("restore", &data!({"charges":1})).unwrap().unwrap();
        b.fire_turn_start_enchants(&Cell::Null).unwrap();
        assert_eq!(b.stamina, hp + if heals { 6 } else { 0 });
        assert_eq!(b.enchantments[item].remaining_uses(), Some(i32::from(!heals)));
        if heals {
            b.turn += 1;
            b.stamina = 2;
            b.fire_turn_start_enchants(&Cell::Null).unwrap();
            assert_eq!(b.stamina, 2);
        }
    }
}

#[test]
fn hosted_labels_keep_inert_grants_interleaved_without_paying_them() {
    let mut tables = empty_tables();
    tables["ProduceCard"] = data!([{"id":"setup","upgradeCount":0}]);
    tables["ProduceCardSearch"] = data!([{"id":"all","cardPositionType":"ProduceCardPositionType_Deck"}]);
    tables["ProduceCardGrowEffect"] = data!([
        {"id":"lesson","effectType":"LessonAdd","value":9},
        {"id":"shield","effectType":"BlockAdd","value":6},
        {"id":"agg","effectType":"AggressiveAdd","value":4}
    ]);
    tables["ProduceExamEffect"] = data!([{
        "id":"grant_all","effectType":"ProduceExamEffectType_ExamAddGrowEffect",
        "produceCardSearchId":"all","pickRangeType":"ProducePickRangeType_All",
        "produceCardGrowEffectIds":["lesson","agg","shield","lesson"]
    }]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    for hosted in [false, true] {
        let mut e = Engine::empty(master.clone(), &mut data!({"hostedAudition":hosted}));
        let c = e.add_card(data!({"id":"setup","dynamicGrowEffectIds":["old"]}));
        e.pools.deck.push(c);
        let parent = e.clone();
        e.apply_effect_cell(master.effect("grant_all"), None).unwrap();
        let card = e.card(c);
        assert_eq!(card.visible_grow_ids().collect::<Vec<_>>(), if hosted {
            vec!["old","lesson","agg","lesson"]
        } else { vec!["old","agg"] });
        assert_eq!(card.added_grows().iter().map(|m| crate::s(&m["growEffectId"])).collect::<Vec<_>>(), ["agg"]);
        assert!(parent.card(c).visible_grow_ids().eq(["old"]));
    }
}

#[test]
fn imported_and_late_price_grants_apply_after_the_intrinsic_clamp_only_on_their_copy() {
    let mut t = empty_tables();
    t["ProduceCard"] = data!([{"id":"fee","upgradeCount":0,"stamina":4}]);
    t["ProduceCardGrowEffect"] = data!([{"id":"cust_red","effectType":"CostReduce","value":99}]);
    let m = Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap();
    let mut parent = Engine::empty(Arc::new(m), &mut data!({}));
    let mut added = vec![data!({"growType":"LessonAdd","value":9});31];
    added[0] = data!({"growType":"ProduceCardGrowEffectType_CostAdd","value":2});
    added[29] = data!({"growType":"CostReviewAdd","value":7});
    let mut card = data!({"id":"fee","customizeCount":1,"customizeGrowEffectIds":["cust_red"]});
    card["addedGrows"] = Cell::array(added);
    let c = parent.add_card(card);
    let mut child = parent.clone();
    child.card_mut(c).push_added_grow(data!({"growType":"CostReduce","value":1}));
    child.card_mut(c).push_added_grow(data!({"growType":"CostAdd","value":5}));
    let a = parent.card_stats(c).unwrap();
    let b = child.card_stats(c).unwrap();
    assert_eq!((a.stamina, a.review), (2, 7));
    assert_eq!((b.stamina, b.review), (6, 7));
}
