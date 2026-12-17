use super::*;
use crate::sim::observer::{AuditObserver, NoopObserver};
use crate::sim::select::{CapturedSelect, EndgameCaptureSelect, ExplicitQueueSelect, HistoryReplaySelect, LiveSamplingSelect};
use crate::{data, Cell, Engine, Master};
use std::sync::Arc;

fn tables() -> Cell {
    let mut t = data!({});
    for &k in crate::master_pack::REQUIRED_TABLES { t[k] = data!([]); }
    t
}

fn master(t: Cell) -> Arc<Master> {
    Arc::new(Master::from_pack(data!({"version":2,"tables":t,"rules":{"handLimit":8}})).unwrap())
}

fn opening() -> Cell {
    data!({"startTurn":1,"limitTurn":6,"playPerTurn":5,"noDraw":true,"autoEndTurn":false,
        "planType":"ProducePlanType_Plan1","skipInitialTurnStart":true,"randomState":12345})
}

#[test]
fn metamorphose_splits_the_opening_turns_and_survives_wire_reimport() {
    let mut t = tables();
    t["ProduceItem"] = data!([{"id":"item","produceItemEffectIds":["passive"]}]);
    t["ProduceItemEffect"] = data!([{
        "id":"passive","effectType":"ExamStatusEnchant","produceExamStatusEnchantId":"start","effectCount":1
    }]);
    t["ProduceExamTrigger"] = data!([{"id":"enter","phaseTypes":["ProduceExamPhaseType_StartExamPlay"]}]);
    t["ProduceExamStatusEnchant"] = data!([{
        "id":"start","produceExamTriggerId":"enter","produceExamEffectIds":["transform","focus"]
    }]);
    t["ProduceExamEffect"] = data!([
        {"id":"transform","effectType":"ProduceExamEffectType_ExamMetamorphose","effectTurn":0},
        {"id":"focus","effectType":"ExamLessonBuff","effectValue1":1},
        {"id":"extra","effectType":"ExamExtraTurn"}
    ]);
    let m = master(t.clone());
    let mut opts = opening();
    opts["items"] = data!(["item"]);
    opts["rules"] = serde_json::from_value(crate::master_pack::default_rules_json()).unwrap();
    // Game help: preparation takes the odd turn. Later extensions are all
    // performance turns. The item grants +1 focus after the phase starts.
    for (limit, permil, expected) in [
        (5, 500, &[3, 2, 1, 0, 0, 0][..]),
        (6, 500, &[3, 2, 1, 0, 0, 0, 0]),
        (5, 400, &[2, 1, 0, 0, 0, 0]),
        (1, 500, &[1, 0]),
    ] {
        opts["limitTurn"] = data!(limit);
        opts["rules"]["examMetamorphoseBeforeTurnPermil"] = data!(permil);
        let mut sim = FastEngine::from_opening_cell(m.clone(), opts.clone()).unwrap();
        let mut wire = Engine::new(m.clone(), opts.clone()).unwrap();
        let rng = sim.rng();
        sim.fire_opening_audition_entry().unwrap();
        wire.fire_opening_audition_entry().unwrap();
        assert_eq!(sim.rng(), rng);
        assert_eq!(sim.concentration(), 2);
        sim.apply_effect_idx(m.effect_index("extra").unwrap() as u16, NONE16).unwrap();
        wire.limit_turn += 1;
        for (i, &left) in expected.iter().enumerate() {
            let before = left > 0;
            assert_eq!(sim.turn(), i as i32 + 1);
            assert_eq!(sim.layer_turns(StatusKind::metamorphoseBefore), left);
            assert_eq!(sim.has_layer(StatusKind::metamorphoseAfter), !before);
            assert_eq!(wire.status_turns("metamorphoseBefore"), left);
            assert_eq!(wire.has("metamorphoseAfter"), !before);
            assert_eq!(wire.parameter_multiplier(), if before { 750.0 } else { 1250.0 });
            assert_eq!(sim.parameter_multiplier(), wire.parameter_multiplier());
            // Base 99 + 2 focus, then ceil after multiplying by 0.75 or 1.25.
            assert_eq!(sim.calc_add_param(99, ParamOpts::default()), if before { 76 } else { 127 });
            let mut probe = FastEngine::try_from_engine_diag(&wire).unwrap();
            probe.add_concentration(1).unwrap();
            assert_eq!(probe.concentration(), if before { 4 } else { 2 });
            for kind in [StatusKind::parameterBuff, StatusKind::parameterBuffPerTurn] {
                probe.apply_status(kind, 0, 1, 0, 0, 0, NONE16).unwrap();
                assert_eq!(probe.layer_turns(kind), if before { 2 } else { 0 });
            }
            sim.step(-1).unwrap();
            wire.step(-1).unwrap();
        }
        assert!(sim.unmodeled().is_empty());
    }

    // Another effect in the same StartExamPlay batch extends a four-turn
    // baseline to five. The split must still come from the original four.
    t["ProduceExamStatusEnchant"][0]["produceExamEffectIds"] = data!(["extra","transform","focus"]);
    let m = master(t);
    opts["limitTurn"] = Cell::Null;
    opts["baseline"] = data!({"LimitTurn":4});
    let mut sim = FastEngine::from_opening_cell(m.clone(), opts.clone()).unwrap();
    let mut wire = Engine::new(m, opts).unwrap();
    sim.fire_opening_audition_entry().unwrap();
    wire.fire_opening_audition_entry().unwrap();
    assert_eq!((sim.limit_turn(), sim.layer_turns(StatusKind::metamorphoseBefore)), (5, 2));
    assert_eq!((wire.limit_turn, wire.status_turns("metamorphoseBefore")), (5, 2));
}

fn panic_opening() -> (Arc<Master>, Cell) {
    let mut t = tables();
    t["ProduceCard"] = data!([
        {"id":"a","stamina":2},
        {"id":"b","costType":"ProduceCardCostType_ExamReview","costValue":1}
    ]);
    t["ProduceExamEffect"] = data!([{
        "id":"panic","effectType":"ProduceExamEffectType_ExamPanic","effectTurn":2
    }]);
    let opts = data!({
        "startTurn":1,"limitTurn":5,"playPerTurn":3,"drawPerTurn":3,
        "autoEndTurn":false,"skipInitialTurnStart":true,"randomState":1861778424,
        "rules":{"produceExamPanicStaminaCandidates":[1,2,3,4,5,6,7,7,8,8,9,9,10,11,12,13,14,15]},
        "deck":[{"id":"a"},{"id":"a"},{"id":"b"},{"id":"a"},{"id":"a"},{"id":"a"}],
        "turnGimmicks":[{"when":"turnStart","turn":2,"actions":[{"op":"effect","id":"panic"}]}]
    });
    (master(t), opts)
}

#[test]
fn panic_rolls_once_per_hand_slot_and_keeps_physical_card_costs() {
    let (m, opts) = panic_opening();
    let mut wire = Engine::new(m.clone(), opts.clone()).unwrap();
    let direct = FastEngine::from_opening_cell(m, opts).unwrap();
    let imported = FastEngine::try_from_engine_diag(&wire).unwrap();
    for mut sim in [direct, imported] {
        sim.step(-1).unwrap();
        // Tower turn 14: after recycling, the three RNG words index 7, 5, 0.
        // Slot 2 pays Review instead of stamina but still consumes its roll.
        assert_eq!(sim.rng(), 3031685243);
        assert_eq!(sim.layer_turns(StatusKind::panic), 2);
        let [a,b,c] = [0,1,2].map(|i| sim.hand_card_at(i));
        assert_eq!([a,b,c].map(|id| sim.card_stats(id).unwrap().0.stamina), [7,6,0]);
        assert_eq!(sim.card_stats(c).unwrap().0.review, 1);
        sim.st.stamina = 6;
        assert!(!sim.can_play_card(0));
        assert!(sim.can_play_card(1));
        sim.st.stamina = 20;
        sim.step(0).unwrap();
        assert_eq!(sim.stamina(), 13);
        assert_eq!(sim.hand_card_at(0), b);
        assert_eq!(sim.card_stats(b).unwrap().0.stamina, 6);
        assert_eq!(sim.rng(), 3031685243);
        sim.step(-1).unwrap();
        assert_eq!(sim.layer_turns(StatusKind::panic), 1);
        assert_eq!(sim.card_stats(a).unwrap().0.stamina, 2);
        sim.step(-1).unwrap();
        assert!(!sim.has_layer(StatusKind::panic));
        assert!(sim.unmodeled().is_empty());
    }
    wire.step(-1).unwrap();
    let card = wire.pools.hand[0];
    assert_eq!(wire.card_stats(card).unwrap().stamina, 7);
    wire.stamina = 20; // Force the wire projection to be imported again.
    wire.step(0).unwrap();
    assert_eq!((wire.stamina, wire.rng), (13,3031685243));
}

#[test]
fn panic_missing_candidates_does_not_silently_price_a_route() {
    let (m, mut opts) = panic_opening();
    opts["rules"] = data!({});
    let mut sim = FastEngine::from_opening_cell(m, opts).unwrap();
    sim.step(-1).unwrap();
    assert_eq!(sim.rng(), 1861778424);
    assert_eq!(sim.unmodeled(), ["ExamPanic missing produceExamPanicStaminaCandidates"]);
}

#[test]
fn panic_blocked_by_anti_debuff_does_not_draw_rng() {
    let (m, opts) = panic_opening();
    let mut sim = FastEngine::from_opening_cell(m, opts).unwrap();
    sim.apply_status(StatusKind::antiDebuff, 0, 999, 0, 0, 1, NONE16).unwrap();
    sim.step(-1).unwrap();
    assert!(!sim.has_layer(StatusKind::antiDebuff));
    assert!(!sim.has_layer(StatusKind::panic));
    assert_eq!(sim.rng(), 1861778424);
}

#[test]
fn random_insert_respects_the_native_exam_setting_and_preserves_hosted_order() {
    let mut t = tables();
    t["ProduceCard"] = data!([{"id":"a"},{"id":"b"}]);
    let master = master(t);
    for (contest, hosted, fixed, expected) in [
        (true, false, true, "a"),
        (true, false, false, "b"),
        (false, false, true, "a"),
        (false, false, false, "b"),
        (false, true, true, "b"),
    ] {
        let mut opts = opening();
        opts["deck"] = data!([{"id":"a"}]);
        opts["initialHand"] = data!([{"id":"b"}]);
        opts["randomState"] = data!(u32::MAX);
        opts["rules"] = data!({"fixMoveCardDeckRandomPositionEnable":fixed});
        opts["audit"] = data!(true);
        if contest {
            opts["autoSelectContext"] = data!({"examType":"Contest"});
        }
        opts["hostedAudition"] = data!(hosted);
        let mut sim = FastEngine::from_opening_cell(master.clone(), opts).unwrap();
        let b = sim.hand_card_at(0);
        let mut generated = sim.clone();
        sim.move_cards(&[b], MovePos::DeckRandom, false).unwrap();
        generated.remove_from_all_piles(b);
        generated.place_created_only(&[b], MovePos::DeckRandom);
        assert_eq!(sim.card_id_of(sim.pool_card_at(1, 0)), expected, "contest={contest} hosted={hosted} fixed={fixed}");
        assert_eq!(sim.copy_piles_u16(), generated.copy_piles_u16());
        assert_eq!(sim.rng(), generated.rng());
    }
}

#[test]
fn optional_contest_hold_does_not_displace_a_better_card() {
    let mut t = tables();
    t["ProduceCardSearch"] = data!([{"id":"s","cardPositionType":"Deck"}]);
    t["ProduceExamEffect"] = data!([
        {"id":"pick","effectType":"ExamCardMove","produceCardSearchId":"s","pickRangeType":"Select",
         "pickCountMin":0,"pickCountMax":1,"movePositionType":"Hold"},
        {"id":"hit","effectType":"ExamLesson","effectValue1":40,"effectCount":1}
    ]);
    t["ProduceCard"] = data!([
        {"id":"x","playEffects":[{"produceExamEffectId":"pick"}]},
        {"id":"weak","playEffects":[]},{"id":"best","playEffects":[{"produceExamEffectId":"hit"}]}
    ]);
    let mut opts = opening();
    opts["rules"] = data!({"holdLimit":1});
    opts["initialHand"] = data!([{"id":"x"},{"id":"x"}]);
    opts["deck"] = data!([{"id":"weak"},{"id":"best"}]);
    opts["audit"] = data!(true);
    opts["autoSelectContext"] = data!({"examType":"Contest"});
    let mut sim = FastEngine::from_opening_cell(master(t), opts).unwrap();
    let mut choices = Vec::new();
    sim.step_recording_selects(0, &mut choices).unwrap();
    assert_eq!(choices, [vec![1]]);
    sim.step_recording_selects(0, &mut choices).unwrap();
    assert_eq!(choices, [Vec::<usize>::new()]);
    assert_eq!(sim.card_id_of(sim.pool_card_at(4, 0)), "best");
}

#[test]
fn concentration_layers_that_expire_together_keep_the_judges_rounding_order() {
    let master = master(tables());
    let kind = StatusKind::lessonBuffMultiple;
    for hosted in [false, true] {
        // Match two distinct durations, then let the older row tick down.
        // All three products are exact integers in decimal arithmetic.
        for (old, new, push, native, online) in [
            (200, 50, 50, 183, 182),
            (500, 100, 50, 231, 232),
            (200, 200, 0, 197, 197),
        ] {
            let mut opts = opening();
            opts["hostedAudition"] = data!(hosted);
            let mut sim = FastEngine::from_opening_cell(master.clone(), opts).unwrap();
            sim.st.concentration = 140;
            sim.apply_status(kind, old, 2, 0, 0, 0, NONE16).unwrap();
            sim.st.turn += 1;
            sim.apply_status(kind, new, 1, 0, 0, 0, NONE16).unwrap();
            sim.tick_statuses();
            if push != 0 {
                sim.apply_status(kind, push, 1, 0, 0, 0, NONE16).unwrap();
            }
            assert_eq!(sim.layer_count(), 2);
            let rows = (sim.layer_ref(0).value, sim.layer_ref(1).value);
            assert_eq!(rows, if hosted { (old + push, new) } else { (old, new + push) });
            let gain = sim.calc_add_param(0, ParamOpts::default());
            assert_eq!(gain, if hosted { online } else { native }, "hosted={hosted}, rows={rows:?}");
        }
    }
}

#[test]
fn three_concentration_rows_round_once_per_group_on_hosted() {
    let master = master(tables());
    for hosted in [false, true] {
        let mut opts = opening();
        opts["hostedAudition"] = data!(hosted);
        let mut sim = FastEngine::from_opening_cell(master.clone(), opts).unwrap();
        for (permil, turns) in [(200, 2), (100, 1), (200, 3)] {
            sim.apply_status(StatusKind::lessonBuffMultiple, permil, turns, 0, 0, 0, NONE16).unwrap();
        }
        for (focus, actual) in [(44, 66), (102, 153), (100, 150)] {
            sim.st.concentration = focus;
            assert_eq!(sim.calc_add_param(0, ParamOpts::default()), actual + i32::from(!hosted));
        }
        // [20%, 25%, 20%] at 100 must still round up. Summing all the
        // percentages before adding 1.0 would incorrectly give 165.
        sim.apply_status(StatusKind::lessonBuffMultiple, 150, 1, 0, 0, 0, NONE16).unwrap();
        assert_eq!(sim.calc_add_param(0, ParamOpts::default()), 166);
    }
}

#[test]
fn unresolved_children_report_in_execution_order_in_master_and_inline_chains() {
    for (op, phase, delay) in [("ExamChainEffect", None, 0), ("ExamEffectTimer", Some(0), 40_003), ("ExamEffectTimerEndTurn", Some(1), 1)] {
        let root = data!({"id":"parent","effectType":op,"effectValue1":1,"effectTurn":40_003,
            "chainProduceExamEffectIds":["a","unknown-a","b","unknown-b"],"chainProduceExamEffectId":"b"});
        let mut t = tables();
        t["ProduceExamEffect"] = data!([root.clone(),{"id":"a","effectType":"ExamAggressive","effectValue1":2},
            {"id":"b","effectType":"ExamAggressive","effectValue1":7}]);
        let m = master(t);
        for inline in [false,true] {
            for strict in [true,false] {
                let mut opts = opening();
                opts["strict"] = data!(strict);
                let mut core = FastEngine::from_opening_cell(m.clone(), opts).unwrap();
                let idx = if inline {
                    Arc::make_mut(&mut core.round).compile_inline_effect(&root, &m, m.fast())
                } else { m.effect_index("parent").unwrap() as u16 };
                let result = core.apply_effect_idx(idx, NONE16);
                assert_eq!(result, if strict { Err(FastErr::Unsupported) } else { Ok(()) });
                let prefix = if phase.is_some() { "timer effect parent" } else { "chain" };
                let mut errors = vec![format!("{prefix} references unknown effect \"unknown-a\"")];
                if !strict { errors.push(format!("{prefix} references unknown effect \"unknown-b\"")); }
                assert_eq!(core.unmodeled(), errors, "{op}, inline={inline}, strict={strict}");
                if let Some(phase) = phase {
                    core.fire_scheduled(phase).unwrap();
                    assert_eq!(core.score_of(), 0, "timer must not execute at registration");
                    core.st.turn += delay;
                    core.fire_scheduled(1 - phase).unwrap();
                    assert_eq!(core.score_of(), 0, "wrong phase must leave timers pending");
                    core.fire_scheduled(phase).unwrap();
                }
                assert_eq!(core.score_of(), if strict { 2 } else { 9 });
            }
        }
    }
}

#[test]
fn singular_references_distinguish_timer_chain_and_per_search_count() {
    let mut t = tables();
    t["ProduceCard"] = data!([{"id":"x","playEffects":[]}]);
    t["ProduceCardSearch"] = data!([{"id":"hand","cardPositionType":"Hand"}]);
    t["ProduceExamEffect"] = data!([
        {"id":"hit","effectType":"ExamAggressive","effectValue1":2},
        {"id":"chain","effectType":"ExamChainEffect","chainProduceExamEffectId":"hit"},
        {"id":"repeat","effectType":"ExamEffectPerSearchCount","produceCardSearchId":"hand",
         "chainProduceExamEffectId":"missing","chainProduceExamEffectIds":["hit"]},
        {"id":"timer","effectType":"ExamEffectTimerEndTurn","ChainProduceExamEffectId":"hit"},
        {"id":"empty","effectType":"ExamEffectTimer"}
    ]);
    let m = master(t);
    let mut opts = opening();
    opts["initialHand"] = data!([{"id":"x"},{"id":"x"}]);
    let mut sim = FastEngine::from_opening_cell(m.clone(), opts).unwrap();
    for id in ["chain","repeat","timer","empty"] {
        sim.apply_effect_idx(m.effect_index(id).unwrap() as u16, NONE16).unwrap();
    }
    assert_eq!(sim.unmodeled(), ["ProduceExamEffectType_ExamChainEffect without chain effects", "chain references unknown effect \"missing\"",
        "chain references unknown effect \"missing\"", "timer effect empty references unknown effect null"]);
    assert_eq!(sim.score_of(), 0);
    sim.fire_scheduled(1).unwrap(); // end-turn delay zero is due on the same turn
    assert_eq!(sim.score_of(), 2);
}

#[test]
fn duration_grows_fold_in_order_only_on_roots_for_both_imports_and_live_grants() {
    let mut t = tables();
    let mut effects = Vec::new();
    let mut roots = Vec::new();
    let mut reductions = Vec::new();
    let mut additions = Vec::new();
    let mut grow_ids = Vec::new();
    for (i, (effect, grow)) in [("ExamParameterBuff","ParameterBuffTurn"),
        ("ExamParameterBuffMultiplePerTurn","ParameterBuffMultiplePerTurn"),
        ("ExamStaminaConsumptionDown","StaminaConsumptionDownTurn"),
        ("ExamStaminaConsumptionAdd","StaminaConsumptionAddTurn")].into_iter().enumerate() {
        let id = format!("e{i}");
        let mut row = data!({"id":id.clone(),"effectType":format!("ProduceExamEffectType_{effect}")});
        match i {
            0 => row["effectTurn"] = data!(3),
            1 => row["effectTurn"] = data!("3"),
            2 => row["EffectTurn"] = data!(9), // handler alias, *not* the duration-grow base
            _ => row["effectTurn"] = data!(0),
        }
        effects.push(row);
        roots.push(data!({"produceExamEffectId":id}));
        reductions.push(data!({"growType":format!("{grow}Reduce"),"value":5}));
        let gid = format!("g{i}");
        additions.push(data!({"id":gid.clone(),"effectType":format!("{grow}Add"),"value":2}));
        grow_ids.push(Cell::from(gid));
    }
    effects.push(data!({"id":"chain","effectType":"ExamChainEffect","chainProduceExamEffectIds":["e2","e3"]}));
    roots.push(data!({"produceExamEffectId":"chain"}));
    effects.push(data!({"id":"grant","effectType":"ExamAddGrowEffect","produceCardSearchId":"hand","produceCardGrowEffectIds":grow_ids}));
    t["ProduceCardSearch"] = data!([{"id":"hand","cardPositionType":"Hand"}]);
    t["ProduceExamEffect"] = Cell::array(effects);
    t["ProduceCardGrowEffect"] = Cell::array(additions);
    t["ProduceCard"] = data!([{"id":"x","playEffects":roots},{"id":"giver","playEffects":[{"produceExamEffectId":"grant"}]}]);
    let m = master(t);
    let mut opts = opening();
    opts["initialHand"] = data!([{"id":"giver"},{"id":"x","addedGrows":reductions}]);
    let direct = FastEngine::from_opening_cell(m.clone(), opts.clone()).unwrap();
    let imported = FastEngine::try_from_engine_diag(&Engine::new(m, opts).unwrap()).unwrap();
    for mut sim in [direct, imported] {
        sim.step(0).unwrap();
        sim.step(0).unwrap();
        assert_eq!([StatusKind::parameterBuff, StatusKind::parameterBuffPerTurn, StatusKind::staminaConsumptionDown,
            StatusKind::staminaConsumptionAdd].map(|kind| sim.layer_turns(kind)), [3,3,3+9,3+1]);
    }
}

fn pick_master(fresh: bool, empty: bool) -> Arc<Master> {
    let mut t = tables();
    let mut search = data!({"id":"s","cardPositionType":"Deck","orderType":"Last","limitCount":2});
    if fresh { search["produceCardPoolId"] = data!("pool"); }
    t["ProduceCardPool"] = data!([{"id":"pool","produceCardRatios":if empty { data!([]) } else {
        data!([{"produceCardId":"a","ratio":3},{"produceCardId":"b","ratio":2},{"produceCardId":"c","ratio":0}]) }}]);
    t["ProduceCardSearch"] = data!([search,{"id":"ref","cardPositionType":"Hand","orderType":"Random"}]);
    t["ProduceExamEffect"] = data!([{"id":"pick","effectType":if fresh { "ExamCardCreateSearch" } else { "ExamCardMove" },
        "pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"pickCountType":"Shortage",
        "pickCountReferenceProduceCardSearchId":"ref","movePositionType":"ProduceCardMovePositionType_Lost","produceCardSearchId":"s"}]);
    t["ProduceCard"] = data!([{"id":"x","playEffects":[{"produceExamEffectId":"pick"}]},
        {"id":"a","planType":"Common","playEffects":[]},{"id":"b","planType":"Common","playEffects":[]},
        {"id":"c","planType":"Common","playEffects":[]}]);
    master(t)
}

fn lost<O: SimObserver, S: SelectDriver>(sim: &SimCore<O,S>) -> Vec<String> {
    sim.copy_piles_u16()[3].iter().map(|&id| sim.fm().form_id_str(sim.card_ref(id).form_idx).to_owned()).collect()
}

#[test]
fn last_orders_physical_and_fresh_menus_before_limit_for_every_driver() {
    for fresh in [false,true] {
        let m = pick_master(fresh, false);
        let mut opts = opening();
        opts["initialHand"] = data!([{"id":"x"}]);
        opts["deck"] = data!([{"id":"a"},{"id":"b"},{"id":"c"}]);
        let mut auto = FastEngine::from_opening_cell(m.clone(), opts.clone()).unwrap();
        auto.set_strict_select_replay(true);
        let mut choices = Vec::new();
        auto.step_recording_selects(0, &mut choices).unwrap();
        assert_eq!(choices, [vec![0]]);
        assert_eq!(lost(&auto), ["c"]);
        let mut explicit = SimCore::<NoopObserver,ExplicitQueueSelect>::from_opening_cell(m.clone(), opts.clone()).unwrap();
        explicit.step_with_selects(0, choices.clone()).unwrap();
        assert_eq!(lost(&explicit), ["c"]);
        let mut live = SimCore::<NoopObserver,LiveSamplingSelect>::from_opening_cell(m.clone(), opts.clone()).unwrap();
        live.selector_mut().active = true;
        live.step(0).unwrap();
        assert_eq!(lost(&live), ["c"]);
        let mut capture = SimCore::<NoopObserver,EndgameCaptureSelect>::from_opening_cell(m.clone(), opts.clone()).unwrap();
        let mut pending = capture.clone();
        pending.selector_mut().arm(vec![]);
        assert_eq!(pending.step(0), Err(FastErr::SelectRequired));
        assert_eq!(pending.selector_mut().take_captured(), Some(CapturedSelect::Menu {len:2,min:1,max:1}));
        capture.selector_mut().arm(choices);
        capture.step(0).unwrap();
        assert_eq!(lost(&capture), ["c"]);
        opts["historyActions"] = data!([{"type":1,"indexes":[0]},{"type":4,"indexes":[0]}]);
        let mut history = SimCore::<AuditObserver,HistoryReplaySelect>::from_opening_cell(m, opts).unwrap();
        history.play_audit(0, true, Some(1)).unwrap();
        assert_eq!(lost(&history), ["c"]);
    }
}

#[test]
fn automatic_discard_prices_and_records_only_offered_combinations() {
    let mut t = tables();
    t["ProduceCardSearch"] = data!([{"id":"s","cardPositionType":"Hand"}]);
    t["ProduceExamEffect"] = data!([{"id":"discard","effectType":"ExamCardMove",
        "produceCardSearchId":"s","pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,
        "movePositionType":"ProduceCardMovePositionType_Lost","effectCount":1}]);
    t["ProduceCard"] = data!([{"id":"x","playEffects":[{"produceExamEffectId":"discard"}]},
        {"id":"a"},{"id":"b"}]);
    let m = master(t);
    for (limit, index, id) in [(0, 1, "b"), (1, 0, "a"), (2, 1, "b")] {
        let mut opts = opening();
        opts["initialHand"] = data!([{"id":"x"},{"id":"a"},{"id":"b"}]);
        opts["selectMenuLimit"] = data!(limit);
        let mut sim = FastEngine::from_opening_cell(m.clone(), opts).unwrap();
        let mut recorded = sim.clone();
        sim.step(0).unwrap();
        assert_eq!(lost(&sim), [id]);
        recorded.set_strict_select_replay(true);
        let mut choices = Vec::new();
        recorded.step_recording_selects(0, &mut choices).unwrap();
        assert_eq!(choices, [vec![index]]);
        assert_eq!(lost(&recorded), [id]);
    }
}

#[test]
fn empty_shortage_prompts_consume_reference_rng_before_and_after_gather() {
    for fresh in [false,true] {
        let m = pick_master(fresh, true);
        let mut opts = opening();
        opts["initialHand"] = data!([{"id":"x"},{"id":"a"}]);
        let mut recorder = FastEngine::from_opening_cell(m.clone(), opts.clone()).unwrap();
        let mut expected = recorder.clone();
        let once = { expected.next_key(); expected.st.rng };
        expected.next_key();
        let twice = expected.st.rng;
        recorder.set_strict_select_replay(true);
        let mut choices = Vec::new();
        recorder.step_recording_selects(0, &mut choices).unwrap();
        assert_eq!(choices, [Vec::<usize>::new()]);
        assert_eq!(recorder.st.rng, twice);
        let mut explicit = SimCore::<NoopObserver,ExplicitQueueSelect>::from_opening_cell(m.clone(), opts.clone()).unwrap();
        explicit.step_with_selects(0, choices).unwrap();
        assert_eq!(explicit.st.rng, twice);
        opts["historyActions"] = data!([{"type":1,"indexes":[0]},{"type":4,"indexes":[]}]);
        let mut history = SimCore::<AuditObserver,HistoryReplaySelect>::from_opening_cell(m, opts).unwrap();
        history.play_audit(0,true,Some(1)).unwrap();
        assert_eq!(history.st.rng, once, "history uses authoritative counts");
    }
}

#[test]
fn due_timer_batch_finishes_neighboring_effects_before_score_limit() {
    for blocks in [1, MAX_SCHED + 1] {
        let mut ids = vec!["hit"];
        ids.resize(blocks + 1, "block");
        let mut t = tables();
        t["ProduceExamEffect"] = data!([
            {"id":"hit","effectType":"ExamAggressive","effectValue1":20},
            {"id":"block","effectType":"ExamBlockFix","effectValue1":3},
            {"id":"timer","effectType":"ExamEffectTimerEndTurn","chainProduceExamEffectIds":ids}
        ]);
        let m = master(t);
        let mut opts = opening();
        opts["limitBorder"] = data!(10);
        let mut core = FastEngine::from_opening_cell(m.clone(), opts).unwrap();
        core.apply_effect_idx(m.effect_index("timer").unwrap() as u16, NONE16).unwrap();
        assert_eq!(core.fire_scheduled(1), Err(FastErr::ScoreLimit));
        assert_eq!((core.score_of(), core.st.block), (10, 3 * blocks as i32));
    }
}

#[test]
fn single_pick_matches_ranked_shuffle_and_consumes_both_final_draws() {
    let mut t = tables();
    t["ProduceCardSearch"] = data!([{"id":"pool","cardPositionType":"Deck","orderType":"Random","limitCount":1}]);
    let mut sim = SimCore::<NoopObserver, EndgameCaptureSelect>::from_opening_cell(master(t), opening()).unwrap();
    let sr = sim.fm().searches[0];
    assert_eq!(sr.order, SearchOrder::Random);
    for n in [1usize, 2, 3, 34, 38, 64, 65, 129] {
        for seed in [0, 1, 12345, 1 << 31, u32::MAX] {
            sim.st.rng = seed;
            sim.selector.used_rng = false;
            let mut slow = sim.clone();
            for _ in 0..n { slow.next_key(); }
            let mut keys: Vec<_> = (0..n).map(|i| (slow.next_key() as i32, i)).collect();
            keys.sort_unstable();
            slow.next_rand(1);
            slow.next_key();
            let mut candidates = SmallU16::new();
            for i in 0..n { candidates.push(i as u16); }
            sim.pick_random_range(&mut candidates, sr, 1, 1, 1, false);
            assert_eq!(candidates.as_slice(), &[keys[0].1 as u16]);
            assert_eq!(sim.rng(), slow.rng());
            assert!(sim.selector.used_rng);
        }
    }
}

#[test]
fn random_range_shortage_samples_once_and_preserves_original_rank() {
    for fresh in [false, true] {
        let mut t = tables();
        let mut search = data!({"id":"pool","cardPositionType":"Deck","orderType":"Last","limitCount":2});
        if fresh { search["produceCardPoolId"] = data!("forms"); }
        t["ProduceCardSearch"] = data!([search,{"id":"held","cardPositionType":"Hand","orderType":"Random"}]);
        t["ProduceCardPool"] = data!([{"id":"forms","produceCardRatios":[
            {"id":"a","ratio":1},{"id":"b","ratio":1},{"id":"c","ratio":1}]}]);
        t["ProduceCard"] = data!([{"id":"a","planType":"Common"},{"id":"b","planType":"Common"},{"id":"c","planType":"Common"}]);
        t["ProduceExamEffect"] = data!([{"id":"pick","effectType":if fresh { "ExamCardCreateSearch" } else { "ExamCardMove" },
            "produceCardSearchId":"pool","movePositionType":"ProduceCardMovePositionType_Lost",
            "pickRangeType":"Random","pickCountType":"Shortage","pickCountMin":3,"pickCountMax":3,"pickCountReferenceProduceCardSearchId":"held"}]);
        let m = master(t);
        let mut opts = opening();
        opts["initialHand"] = data!([{"id":"a"}]);
        opts["deck"] = data!([{"id":"a"},{"id":"b"},{"id":"c"}]);
        let mut sim = FastEngine::from_opening_cell(m.clone(), opts).unwrap();
        let mut expected = sim.clone();
        // One reference key, one sampled count, two keys for ranked candidates.
        for _ in 0..4 { expected.next_key(); }
        sim.apply_effect_idx(m.effect_index("pick").unwrap() as u16, NONE16).unwrap();
        assert_eq!(sim.st.rng, expected.st.rng);
        assert_eq!(lost(&sim), ["b","c"]);
    }
}

#[test]
fn zero_duration_modifier_is_distinct_from_no_modifier() {
    let mut t = tables();
    t["ProduceExamEffect"] = data!([{"id":"buff","effectType":"ProduceExamEffectType_ExamParameterBuff","effectTurn":"invalid"}]);
    t["ProduceCard"] = data!([{"id":"x","playEffects":[{"produceExamEffectId":"buff"}]}]);
    let mut opts = opening();
    opts["initialHand"] = data!([{"id":"x","addedGrows":[{"growType":"ParameterBuffTurnAdd","value":0}]},{"id":"x"}]);
    let mut sim = FastEngine::from_opening_cell(master(t), opts).unwrap();
    sim.step(0).unwrap();
    assert_eq!(sim.layer_turns(StatusKind::parameterBuff), 1);
    sim.step(0).unwrap();
    assert_eq!(sim.layer_turns(StatusKind::parameterBuff), 4);
}
