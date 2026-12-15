use super::replay::match_revealed_select_indices;
use super::scan::{queue_after_burn, CandidateRuns, QueuePrefix};
use super::wire::{ReplayFace, ReplaySim};
use super::*;

#[test]
fn visible_lesson_adds_commute_only_within_their_batch() {
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
    let mut tables = data!({});
    for &table in REQUIRED_TABLES { tables[table] = data!([]); }
    tables["ProduceCardGrowEffect"] = data!([
        {"id":"a","effectType":"LessonAdd","value":3},
        {"id":"b","effectType":"LessonAdd","value":30},
        {"id":"c","effectType":"CostAdd","value":1}
    ]);
    let master = Master::from_pack(data!({"version":2,"tables":tables,"rules":{}})).unwrap();
    let face = ReplayFace::read(&serde_json::json!({"id":"p","g":["a","c","a","b","a"]})).unwrap();
    assert!(face.same_additions(["a","c","b","a","a"].into_iter(), &master));
    for bad in [["a","c","b","b","a"], ["a","a","c","b","a"], ["b","c","a","a","a"]] {
        assert!(!face.same_additions(bad.into_iter(), &master));
    }
    assert!(!face.same_additions(["a","c","a","b"].into_iter(), &master));
}
use crate::policy::{open_plan::OpenPlan, ObsTracker, PimcConfig};

fn session_with_route(tracker: SeedTracker, commands: Vec<RecordedCommand>, score: i32) -> ObsTracker {
    let turn = tracker.locked_engine.as_ref().unwrap().turn;
    let mut session = ObsTracker::default();
    session.seed_tracker = tracker;
    session.open_plan = OpenPlan::new(engine_core::search::route::RouteResult {
        commands, score, rollouts: 0, exhaustive: true,
    }, turn, false);
    session
}

fn settle(session: &mut ObsTracker, idx: &BenchMasterIndex, obs: &Value, lo: &Value) {
    let issued = session.open_plan.issued.take();
    let receipt = session.seed_tracker.sync_obs(idx, obs, lo, Instant::now(), issued);
    session.open_plan.confirm(receipt);
}

#[test]
fn queue_prefix_matches_a_full_shuffle_and_initial_partition() {
    let mut rng = 0x918d_a271;
    for length in [4, 8, 16, 23, 32, 64] {
        let ids = (0..length).map(|i| 1 + (i % 9) as u16).collect::<Vec<_>>();
        for count in 0..=4 {
            let flags = (0..length).map(|i| u8::from(i < count)).collect::<Vec<_>>();
            for draw in [1, 3, 4] {
                for _ in 0..60 {
                    advance(&mut rng);
                    let (q, n, _) = queue_after_burn(rng, length, &ids, &flags, count != 0, draw);
                    let mut strips = Vec::new();
                    for i in (0..n).step_by(8) {
                        let take = (n - i).min(8);
                        let mut labels = [0; 16];
                        labels[..take].copy_from_slice(&q[i..i + take]);
                        strips.push((i, take, labels));
                        let prefix = QueuePrefix::new(&ids, &flags, draw, &strips);
                        if count > draw {
                            assert!(prefix.is_none());
                            continue;
                        }
                        let prefix = prefix.unwrap();
                        assert!(prefix.matches(rng));
                        let other = rng ^ 0x7ac4_52e1;
                        let (r, _, _) = queue_after_burn(other, length, &ids, &flags, count != 0, draw);
                        assert_eq!(prefix.matches(other), q[..i+take] == r[..i+take]);
                        let mut false_strip = strips.clone();
                        false_strip.last_mut().unwrap().2[take - 1] += 1;
                        assert!(!QueuePrefix::new(&ids, &flags, draw, &false_strip).unwrap().matches(rng));
                    }
                }
            }
        }
    }
    let compile = |ids: &[u16], start, take| QueuePrefix::new(ids, &[0; 5], 3, &[(start,take,[1;16])]);
    assert!(compile(&[1;5], 1, 1).is_none());
    assert!(compile(&[1;5], 0, 3).is_none());
    assert!(compile(&[0;5], 0, 1).is_none());
    assert!(compile(&[1;5], 0, 0).is_none());
}

#[test]
fn merging_candidate_ranges_preserves_duplicates_burn_order_and_resumption() {
    // Include sparse and dense claims, empty ranges and chunks that split
    // a sequence of equal seeds with different burn counts.
    for width in [1usize, 2, 3, 4, 37, 256, 8192] {
        let mut oracle = vec![(1u32, 3u8)];
        let mut joined = oracle.clone();
        for pass in 0..3 {
            let mut parts: Vec<_> = (0..7).map(|_| CandidateRuns::default()).collect();
            let mut rng = 1234;
            for i in 0..(8192usize.div_ceil(width) + 1) {
                advance(&mut rng);
                let p = &mut parts[rng as usize % 7];
                if i % 5 != 1 {
                    for value in i * width..((i + 1) * width).min(8192) {
                        let seed = 2 + pass * 2048 + value as u32 / 4;
                        let pair = (seed, [2, 4, 4, 9][value % 4]);
                        oracle.push(pair);
                        p.values.push(pair);
                    }
                }
                p.finish_range();
            }
            CandidateRuns::merge(parts, &mut joined);
            assert_eq!(oracle, joined);
        }
    }
}

#[test]
fn ordered_candidate_chunks_match_a_scalar_scan_on_adjacent_intervals() {
    let kernel = Arc::new(opening::OpeningScan::new(
        [1, 0, 0], &[0, 0], &[3, 7], &[1, 2], &[0, 0], &[1, 0], &[1], &[0],
    ));
    let mut tracker = SeedTracker::default();
    let mut expected = Vec::new();
    for (lo, hi) in [(3, 70_519), (70_519, 245_010), (u64::from(u32::MAX) - 98_000, 1 << 32)] {
        kernel.scan(lo, hi, &mut expected);
        tracker.scan_state = Some(Turn1ScanState {
            next_seed: lo, end_seed: hi - 1, kernel: Arc::clone(&kernel),
        });
        assert!(!tracker.advance_turn1_scan(Instant::now()));
        assert_eq!(tracker.scan_state.as_ref().unwrap().next_seed, lo);
        assert!(tracker.advance_turn1_scan(Instant::now() + Duration::from_secs(5)));
        assert_eq!(tracker.candidates, expected);
    }
}

#[test]
fn expanded_bank_overflow_retires_instead_of_certifying_a_prefix() {
    let kernel = opening::OpeningScan::new([1,0,0], &[0,0], &[0], &[1], &[0], &[1], &[1], &[0]);
    let mut tracker = SeedTracker {
        expanded_opening: true,
        scan_state: Some(Turn1ScanState { next_seed: 1, end_seed: 1, kernel: Arc::new(kernel) }),
        candidates: vec![(2, 0); MAX_EXPANDED as usize],
        ..Default::default()
    };
    assert!(!tracker.advance_turn1_scan(Instant::now() + Duration::from_secs(1)));
    assert!(tracker.failed && tracker.scan_state.is_none() && tracker.candidates.is_empty() && !tracker.is_locked());
}

#[test]
fn hosted_silent_hold_releases_after_draw_and_rejects_changed_face() {
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
    use serde_json::json;
    let mut t = data!({});
    for &name in REQUIRED_TABLES { t[name] = data!([]); }
    let ids = ["a","b","c","d","e","f","g","h"];
    t["ProduceCard"] = engine_core::Cell::array(ids.iter().map(|&id| data!({
        "id":id,"upgradeCount":0,"playMovePositionType":"ProduceCardMovePositionType_Grave",
        "playEffects":[{"produceExamEffectId":"power"},{"produceExamEffectId":"hold"}]
    })).collect());
    t["ProduceCardSearch"] = data!([{"id":"dg","cardPositionType":"ProduceCardPositionType_DeckGrave"}]);
    t["ProduceExamEffect"] = data!([
        {"id":"power","effectType":"ExamFullPowerPoint","effectValue1":20,"effectCount":1},
        {"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"dg","pickRangeType":"Select",
         "pickCountMin":1,"pickCountMax":1,"effectCount":1,"movePositionType":"ProduceCardMovePositionType_Hold"}
    ]);
    let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({
        "version":2,"rules":{"fullPowerAutoEntry":10,"handLimit":5,"holdLimit":2},"tables":t
    })).unwrap()));
    let lo = json!({"deck_cards":ids,"parameters":[300,200,100]});
    let problem = crate::problem::BenchProblem { id: String::new(), name: String::new(), core: false,
        plan:"PLAN3".into(), stage:String::new(), turns:9, seeds:Vec::new(), loadout:lo.clone(), raw:Value::Null };
    let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
    let before = judge.public_obs();
    let mut active = SeedTracker { online_hosted:true, ..Default::default() };
    active.setup_turn1_scan(&idx, &before, &lo);
    active.scan_state = None;
    active.candidates = vec![(25,7)];
    let mut bank = active.clone();
    active.sync_obs(&idx, &before, &lo, Instant::now() + Duration::from_millis(500), None);
    bank.sync_obs(&idx, &before, &lo, Instant::now(), None);
    assert!(active.is_locked() && !bank.is_locked());

    let certified = active.clone();
    let play = json!(["play",0]);
    active.record_action(&before, &play);
    bank.record_action(&before, &play);
    judge.step(&play).unwrap();
    let prompt = judge.public_obs();
    let choices = prompt["select"]["cards"].as_array().unwrap();
    assert!(choices.len() > 1);
    // Equal upgrades: public loadout order is alphabetical, prompt order
    // is the shuffled pile order. Use the actual judge's explicit branch
    // as the oracle but don't send its fabricated prompt to either tracker.
    let (pick, chosen) = choices.iter().enumerate().min_by_key(|(_, c)| c["id"].as_str().unwrap()).unwrap();
    judge.step(&json!(["select",[pick]])).unwrap();
    let next = judge.public_obs();
    // An actual public Select is the user's command, even when it
    // contradicts the silent server policy.
    let mut explicit = active.clone();
    let other = (pick + 1) % choices.len();
    explicit.record_action(&prompt, &json!(["select",[other]]));
    let e = explicit.locked_engine.as_ref().unwrap();
    assert_eq!(e.card(*e.pools.hand.last().unwrap()).id(), choices[other]["id"].as_str().unwrap());
    assert_eq!(next["exam"]["turn"], 2);
    assert_eq!(next["hold"], json!([]));
    assert_eq!(next["hand"].as_array().unwrap().last().unwrap()["id"], chosen["id"]);

    let mut contradicted = active.clone();
    let mut wrong = next.clone();
    wrong["hand"][0]["g"] = json!(["unobserved-growth"]);
    contradicted.sync_obs(&idx, &wrong, &lo, Instant::now() + Duration::from_millis(500), None);
    assert!(contradicted.failed && !contradicted.is_locked());
    let mut different = active.clone();
    let mut alternate = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
    alternate.step(&play).unwrap();
    alternate.step(&json!(["select",[other]])).unwrap();
    let different_screen = alternate.public_obs();
    let planned = RecordedCommand { action: 0, selects: vec![vec![pick]] };
    let receipt = different.sync_obs(&idx, &different_screen, &lo, Instant::now() + Duration::from_millis(500), Some(planned));
    assert!(matches!(receipt, CommandReceipt::Unmatched));
    assert_eq!(different.locked_engine.as_ref().unwrap().pools.hand, explicit.locked_engine.as_ref().unwrap().pools.hand);
    for tracker in [&mut active, &mut bank] {
        tracker.sync_obs(&idx, &next, &lo, Instant::now() + Duration::from_millis(500), None);
        assert_eq!(tracker.locked_seed, Some(25));
        let e = tracker.locked_engine.as_ref().unwrap();
        assert_eq!(e.rng, judge.engine_ref().rng);
        assert_eq!(e.pools.deck.iter().map(|&h| e.card(h).id()).collect::<Vec<_>>(),
            judge.engine_ref().pools.deck.iter().map(|&h| judge.engine_ref().card(h).id()).collect::<Vec<_>>());
    }
    // Price a complete new route, issue its first command, and do not send
    // the judge's Select to this tracker. Matching picks preserve commands,
    // not optimality or the previous price; a different receipt drops them.
    let cfg = crate::policy::PimcConfig { mode: "seedlock-fast".into(), ..Default::default() };
    let mut tape = vec![RecordedCommand { action: 0, selects: vec![vec![pick]] }];
    let mut end = judge.engine_ref().clone();
    while !end.is_finished() {
        end.step_with_selects(-1, Vec::new()).unwrap();
        tape.push(RecordedCommand { action: -1, selects: Vec::new() });
    }
    let root = certified.locked_engine.as_ref().unwrap();
    let quote = engine_core::search::route::replay_route_score(root, &tape, Some(ids.len())).unwrap();
    for aligned in [true, false] {
        let mut session = session_with_route(certified.clone(), tape.clone(), quote);
        let menu = before["legal"].as_array().unwrap();
        let first = session.decide_open(&before, menu, Instant::now(), &cfg, &mut 1, Instant::now()).unwrap();
        assert_eq!(first.action, play);
        session.record_action(&before, &play);
        if aligned {
            // The same server may instead show a real prompt. Send the exact cached
            // answer and keep the price only when that explicit receipt agrees.
            let mut prompted = session.clone();
            let answer = crate::policy::decide_action(&idx, &prompt, &lo, &mut prompted, &mut 1, &cfg).unwrap();
            assert_eq!(answer.action, json!(["select", [pick]]));
            prompted.record_action(&prompt, &answer.action);
            settle(&mut prompted, &idx, &next, &lo);
            let d = prompted.decide_open(&next, next["legal"].as_array().unwrap(), Instant::now(),
                &cfg, &mut 1, Instant::now()).unwrap();
            assert_eq!(d.action, json!(["end"]));
            assert_eq!(d.meta["routeRepriced"], false);
            assert_eq!(d.meta["planScore"], end.score_of());
        } else {
            session.open_plan.issued.as_mut().unwrap().selects[0][0] = other;
        }
        settle(&mut session, &idx, &next, &lo);
        assert!(session.seed_tracker.is_locked() && session.seed_tracker.history.last().unwrap().selects.is_empty());
        let choice = session.decide_open(&next, next["legal"].as_array().unwrap(), Instant::now(), &cfg, &mut 1, Instant::now());
        if aligned {
            let d = choice.unwrap();
            assert_eq!(d.meta["routeRepriced"], true);
            assert_eq!(d.meta["provenOptimal"], false);
            assert_eq!(d.meta["silentSuffixPrompts"], 1);
            assert_eq!(d.meta["planScore"], end.score_of());
            assert_eq!((d.action, d.rollouts), (json!(["end"]), 0));
        } else { assert!(choice.is_none()); }
    }
}

#[test]
fn unobserved_hand_pick_cannot_prune_an_ambiguous_opening() {
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
    use serde_json::json;
    let mut t = data!({});
    for &name in REQUIRED_TABLES { t[name] = data!([]); }
    let ids = ["a","b","c","d","e","f","g","h"];
    t["ProduceCard"] = engine_core::Cell::array(ids.iter().map(|&id| data!({"id":id,"upgradeCount":0,
        "playMovePositionType":"ProduceCardMovePositionType_Grave","playEffects":[{"produceExamEffectId":"hold"}]})).collect());
    t["ProduceCardSearch"] = data!([{"id":"hand","cardPositionType":"ProduceCardPositionType_Hand"}]);
    t["ProduceExamEffect"] = data!([{"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"hand",
        "pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"effectCount":1,
        "movePositionType":"ProduceCardMovePositionType_Hold"}]);
    let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({
        "version":2,"rules":{"handLimit":5,"holdLimit":2,"fullPowerAutoEntry":10,"turnStartDistribute":3},"tables":t
    })).unwrap()));
    for twins in [true, false] {
        let lo = json!({"deck_cards": if twins {["a";8]} else {ids}, "parameters":[300,200,100]});
        let p = crate::problem::BenchProblem { id:String::new(), name:String::new(), core:false, plan:"PLAN3".into(),
            stage:String::new(), turns:9, seeds:Vec::new(), loadout:lo.clone(), raw:Value::Null };
        let mut judge = crate::judge::LocalJudge::new(&idx, &p, 25).unwrap();
        let before = judge.public_obs();
        let parent = judge.engine_ref().clone();
        let mut tracker = SeedTracker { online_hosted:true, ..Default::default() };
        tracker.setup_turn1_scan(&idx, &before, &lo);
        tracker.scan_state = None;
        tracker.candidates = vec![(7,7),(25,7)];
        tracker.sync_obs(&idx, &before, &lo, Instant::now() + Duration::from_millis(500), None);
        assert_eq!(tracker.candidates.len(), 2);
        let play = json!(["play",0]);
        tracker.record_action(&before, &play);
        judge.step(&play).unwrap();
        assert!(judge.public_obs()["select"]["cards"].as_array().unwrap().len() >= 2);
        judge.step(&json!(["select",[1]])).unwrap(); // only the judge gets the choice
        let after = judge.public_obs();
        assert_eq!(after["hold"].as_array().unwrap().len(), 1, "this case requires a still-visible held card");
        let held = extract_pool_faces(&after, "hold");
        let mut previous = ReplayScreen::read(&before).unwrap();
        // A turn-end support upgrade may expire after the selection.
        for face in &mut previous.hand { face.up += 1; }
        assert!(HistoryStep::hand_hold_effect(&idx.master, &ReplayScreen::read(&before).unwrap().hand[0]));
        let step = HistoryStep { action:0, selects:Vec::new(), revealed_hold:held, direct_hand_hold:false };
        assert!(step.possible_silent_hand_hold(&previous));
        let released = HistoryStep { revealed_hold: Vec::new(), direct_hand_hold:true, ..step };
        assert!(released.possible_silent_hand_hold(&previous));
        let mut sim = ReplaySim::try_from_engine_with(&parent,
            engine_core::sim::NoopObserver, Default::default()).unwrap();
        let screen = SimScreenCheck::from_screen(&ReplayScreen::read(&after).unwrap());
        assert_eq!(screen.try_transfer(&mut sim, 0), (!twins).then_some(true));
        tracker.sync_obs(&idx, &after, &lo, Instant::now(), None);
        assert!(!tracker.is_locked());
        tracker.finish_probe_audit(&after, Instant::now() + Duration::from_secs(1));
        assert!(tracker.history.last().unwrap().selects.is_empty());
        if twins {
            assert!(!tracker.failed && !tracker.is_locked());
            assert_eq!(tracker.candidates, [(7,7),(25,7)]);
            assert!(tracker.public_worlds(judge.engine_ref(), 2, 0, Instant::now() + Duration::from_secs(1)).is_empty());
        } else {
            let proven = tracker.locked_engine.as_ref().unwrap();
            let actual = judge.engine_ref();
            assert_eq!(tracker.locked_seed, Some(25));
            assert_eq!(proven.rng, actual.rng);
            let original = tracker.clone().diagnostic_root(0, &before).unwrap();
            assert_eq!(original.rng, parent.rng);
            assert!(tracker.clone().diagnostic_root(1, &before).is_none());
            assert!(tracker.clone().diagnostic_root(2, &after).is_none());
            // Arena handles are local to each constructor. With distinct
            // cards, face order identifies the exact next draws and held card.
            for (a, b) in [(&proven.pools.hold,&actual.pools.hold), (&proven.pools.deck,&actual.pools.deck),
                           (&proven.pools.hand,&actual.pools.hand), (&proven.pools.grave,&actual.pools.grave)] {
                assert!(a.iter().map(|&c| proven.card(c).id()).eq(b.iter().map(|&c| actual.card(c).id())));
            }
        }
    }
}

#[test]
fn completed_transfer_keeps_only_a_uniquely_observed_physical_branch() {
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
    use serde_json::json;
    let mut t = data!({});
    for &name in REQUIRED_TABLES { t[name] = data!([]); }
    let ids = ["a","b","c","d","e","f","g","h"];
    t["ProduceCard"] = engine_core::Cell::array(ids.iter().map(|&id| data!({"id":id})).collect());
    t["ProduceDrink"] = data!([{"id":"tutor","produceDrinkEffectIds":["pick"]}]);
    t["ProduceCardSearch"] = data!([{"id":"deck","cardPositionType":"ProduceCardPositionType_Deck"}]);
    t["ProduceExamEffect"] = data!([{"id":"pick","effectType":"ExamCardMove","produceCardSearchId":"deck",
        "movePositionType":"ProduceCardMovePositionType_Hand","pickRangeType":"Select",
        "pickCountMin":1,"pickCountMax":1,"effectCount":1}]);
    let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({
        "version":2,"rules":{"handLimit":5},"tables":t
    })).unwrap()));
    let lo = json!({"deck_cards":["a","a","a","a","a","b","c","d","e","f","g","h"],
        "drink_ids":["tutor"],"parameters":[300,200,100]});
    let problem = crate::problem::BenchProblem { id:String::new(), name:String::new(), core:false,
        plan:"PLAN1".into(), stage:String::new(), turns:1, seeds:Vec::new(), loadout:lo.clone(), raw:Value::Null };
    let cfg = PimcConfig { mode:"seedlock-fast".into(), ..Default::default() };
    for (ambiguous, explicit, matches_plan) in [(false,false,true), (true,false,true), (false,false,false), (false,true,false)] {
        let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
        let before = judge.public_obs();
        let parent = judge.engine_ref().clone();
        let tracker = SeedTracker { initialized:true, online_hosted:true, deck_len:12, locked_seed:Some(25), locked_burn:Some(7),
            replay_screens:vec![ReplayScreen::read(&before).unwrap()], locked_engine:Some(parent.clone()), ..Default::default() };
        let drink = json!(["drink",0]);
        judge.step(&drink).unwrap();
        let prompt = judge.public_obs();
        let choices = prompt["select"]["cards"].as_array().unwrap();
        let pick = choices.iter().position(|c| (c["id"] == "a") == ambiguous).unwrap();
        let planned = if matches_plan { pick } else { (pick + 1) % choices.len() };
        let line = vec![RecordedCommand { action:-2, selects:vec![vec![planned]] },
            RecordedCommand { action:-1, selects:Vec::new() }];
        let quote = engine_core::search::route::replay_route_score(&parent, &line, Some(12)).unwrap();
        let mut session = session_with_route(tracker, line, quote);
        let d = session.decide_open(&before, before["legal"].as_array().unwrap(), Instant::now(), &cfg, &mut 1, Instant::now()).unwrap();
        assert_eq!(d.action, drink);
        session.record_action(&before, &d.action);
        let answer = json!(["select",[pick]]);
        if explicit { session.record_action(&prompt, &answer); }
        judge.step(&answer).unwrap();
        let next = judge.public_obs();
        let compact = ReplaySim::try_from_engine_with(&parent,
            engine_core::sim::NoopObserver, Default::default()).unwrap();
        let mut observed = ReplayScreen::read(&next).unwrap();
        let screen = SimScreenCheck::from_screen(&observed);
        assert_eq!(screen.try_transfer(&mut compact.clone(), -2), (!ambiguous).then_some(true));
        observed.counters[0] += 1;
        let screen = SimScreenCheck::from_screen(&observed);
        assert_eq!(screen.try_transfer(&mut compact.clone(), -2), Some(false));
        settle(&mut session, &idx, &next, &lo);
        let tracker = &session.seed_tracker;
        if ambiguous {
            assert!(tracker.failed && !tracker.is_locked());
        } else {
            let board = tracker.locked_engine.as_ref().unwrap();
            assert_eq!(board.pools.deck, judge.engine_ref().pools.deck);
            assert_eq!(board.pools.hand, judge.engine_ref().pools.hand);
            assert_eq!(tracker.history.last().unwrap().selects.is_empty(), !explicit);
            let next_decision = session.decide_open(&next, next["legal"].as_array().unwrap(), Instant::now(), &cfg, &mut 1, Instant::now());
            if matches_plan {
                let d = next_decision.unwrap();
                assert_eq!(d.action, json!(["end"]));
                assert_eq!(d.meta["routeRepriced"], true);
                assert_eq!(d.meta["provenOptimal"], false);
                assert_eq!(d.rollouts, 0);
            } else {
                assert!(next_decision.is_none(), "the authenticated board survived, but its old plan must not");
            }
        }
    }
    // A singleton is forced before observing the result. An arbitrary answer
    // for two cards is not; ordinary strict replay still requires its Select.
    let mut one = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap().engine_ref().clone();
    one.pools.deck.truncate(2);
    let mut two = one.clone();
    assert!(two.replay_hosted_command(-2, 12, None).is_err());
    one.pools.deck.truncate(1);
    let physical = one.pools.deck[0];
    assert!(one.clone().step_with_selects(-2, Vec::new()).is_err());
    let picks = one.replay_hosted_command(-2, 12, Some(vec![vec![0]])).unwrap();
    assert!(picks.matched_issued && picks.prompts == 1);
    assert!(picks.forced && !picks.ranked_hold);
    assert_eq!(one.pools.hand.last(), Some(&physical));
}

#[test]
fn pondered_routes_require_the_actual_receipt_legal_menu_and_terminal_price() {
    use crate::policy::open_plan::{PonderQuote, PonderRequest};
    use engine_core::{data, master_pack::REQUIRED_TABLES, search::route::RouteResult, Master};
    use serde_json::json;
    let mut tables = data!({});
    for &name in REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceDrink"] = data!([{"id":"water"}, {"id":"gain","produceDrinkEffectIds":["score"]}]);
    tables["ProduceExamEffect"] = data!([{"id":"score","effectType":"ExamAggressive","effectValue1":75,"effectCount":1}]);
    let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap()));
    let lo = json!({"deck_cards":[],"drink_ids":["water","gain"],"parameters":[300,200,100]});
    let problem = crate::problem::BenchProblem { id:String::new(), name:String::new(), core:false, plan:"PLAN1".into(),
        stage:String::new(), turns:3, seeds:Vec::new(), loadout:lo.clone(), raw:Value::Null };
    let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
    let before = judge.public_obs();
    let root = judge.engine_ref().clone();
    let cmd = |action| RecordedCommand { action, selects:Vec::new() };
    let route = |actions: &[i32], score| RouteResult {
        commands: actions.iter().map(|&a| cmd(a)).collect(), score, rollouts:1, exhaustive:false,
    };
    let cfg = PimcConfig { mode:"seedlock-fast".into(), threads:1, ..Default::default() };
    let mut session = ObsTracker::default();
    session.seed_tracker = SeedTracker { initialized:true, online_hosted:true, deck_len:3,
        locked_seed:Some(25), locked_burn:Some(7), lock_turn:Some(1),
        replay_screens:vec![ReplayScreen::read(&before).unwrap()], locked_engine:Some(root),
        ..Default::default() };
    session.open_plan = OpenPlan::new(route(&[-2,-1,-1,-1], 0), 1, false);
    assert!(matches!(session.ponder_job(&cfg, 20, 3), PonderRequest::Idle));
    let first = session.decide_open(&before, before["legal"].as_array().unwrap(), Instant::now(), &cfg, &mut 1, Instant::now()).unwrap();
    session.record_action(&before, &first.action);
    judge.step(&first.action).unwrap();
    let next = judge.public_obs();
    assert!(matches!(session.ponder_job(&cfg, 0, 3), PonderRequest::Idle));
    assert!(matches!(session.ponder_job(&cfg, 20, 3), PonderRequest::Run(_)));
    let mut waiting = session.clone();
    waiting.seed_tracker.locked_missing_prompt = Some("SELECT_REQUIRED".into());
    assert!(matches!(waiting.ponder_job(&cfg, 20, 3), PonderRequest::Idle));
    let line = [-3,-1,-1,-1];
    let price = engine_core::search::route::replay_route_score(judge.engine_ref(), &route(&line, 0).commands, Some(3)).unwrap();
    assert!(price > 0);
    // A tied vote never substitutes its own commands. Only suppress
    // further background jobs if the original suffix still checks out.
    for fault in ["none", "no-vote", "price", "parent", "observation", "correction"] {
        let mut t = session.clone();
        let old_score = price + i32::from(fault == "price");
        let parent = if fault == "parent" { -1 } else { -2 };
        t.open_plan = OpenPlan::new(route(&line, old_score), 1, false);
        t.open_plan.issued = Some(cmd(parent));
        t.open_plan.offer(PonderQuote { route: route(&[-1, -3, -1, -1], old_score), agreed: fault != "no-vote" });
        settle(&mut t, &idx, &next, &lo);
        if fault == "correction" { t.open_plan.invalidate_price(); }
        let mut obs = next.clone();
        if fault == "observation" { obs["num"]["block"] = json!(-1); }
        let d = t.decide_open(&obs, next["legal"].as_array().unwrap(), Instant::now(), &cfg, &mut 1, Instant::now());
        if fault != "none" {
            assert!(d.is_none_or(|d| d.meta["ponderPaused"] != true), "{fault}");
            continue;
        }
        let d = d.unwrap();
        assert_eq!(d.action, json!(["drink",0]));
        assert_eq!(d.meta["ponderPaused"], true);
        assert_eq!(d.meta["provenOptimal"], false);
        assert_ne!(d.meta["independentAgreement"], true);
        t.record_action(&obs, &d.action);
        assert!(matches!(t.ponder_job(&cfg, 0, 1), PonderRequest::Idle));
        assert!(matches!(t.ponder_job(&cfg, 30, 1), PonderRequest::Skipped));
        t.open_plan.invalidate_price();
        assert!(matches!(t.ponder_job(&cfg, 30, 1), PonderRequest::Run(_)));
    }
    for fault in ["none","menu","observation","price","parent","truncated","correction"] {
        let mut t = session.clone();
        let mut obs = next.clone();
        let mut legal = next["legal"].as_array().unwrap().clone();
        let mut trial = route(&line, price);
        match fault {
            "menu" => legal.retain(|a| a[0] != "drink"),
            "observation" => obs["num"]["block"] = json!(-1),
            "price" => trial.score += 1,
            "parent" => t.open_plan.issued.as_mut().unwrap().action = 0,
            "truncated" => { trial.commands.pop(); }
            _ => (),
        }
        t.open_plan.offer(PonderQuote { route: trial, agreed: true });
        settle(&mut t, &idx, &next, &lo);
        if fault == "correction" { t.open_plan.invalidate_price(); }
        let d = t.decide_open(&obs, &legal, Instant::now(), &cfg, &mut 1, Instant::now());
        if fault == "none" {
            let received = d.unwrap();
            assert_eq!(received.action, json!(["drink",0]));
            assert_eq!(received.meta["ponderImproved"], true);
            assert_eq!(received.meta["planScore"], price);
        } else {
            assert!(d.is_none_or(|choice| choice.action == json!(["end"])), "{fault}");
        }
    }
}


#[test]
fn corrected_route_reprices_only_a_complete_legal_consumed_suffix() {
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
    use serde_json::json;
    let mut tables = data!({});
    for &name in REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["gain"]},
        {"id":"convert","produceDrinkEffectIds":["reviewScore"]}]);
    tables["ProduceExamEffect"] = data!([
        {"id":"gain","effectType":"ExamAggressive","effectValue1":75,"effectCount":1},
        {"id":"reviewScore","effectType":"ExamLessonDependExamReview","effectValue1":1000,"effectCount":1}
    ]);
    let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap()));
    let lo = json!({"deck_cards":[],"drink_ids":["juice","convert"],"parameters":[300,200,100]});
    let problem = crate::problem::BenchProblem { id:String::new(), name:String::new(), core:false, plan:"PLAN1".into(),
        stage:String::new(), turns:1, seeds:Vec::new(), loadout:lo.clone(), raw:Value::Null };
    let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
    let before = judge.public_obs();
    let root = judge.engine_ref().clone();
    let command = |action| RecordedCommand { action, selects:Vec::new() };
    let tape = vec![command(-2), command(-3), command(-1)];
    let old_score = engine_core::search::route::replay_route_score(&root, &tape, None).unwrap();
    let cfg = PimcConfig { mode:"seedlock-fast".into(), ..Default::default() };
    let tracker = SeedTracker { initialized:true, locked_seed:Some(25), locked_burn:Some(7),
        replay_screens:vec![ReplayScreen::read(&before).unwrap()], locked_engine:Some(root),
        ..Default::default() };
    let mut session = session_with_route(tracker, tape, old_score);
    let wire_menu = |obs: &Value| obs["legal"].as_array().unwrap().clone();
    let first = session.decide_open(&before, &wire_menu(&before), Instant::now(), &cfg, &mut 1, Instant::now()).unwrap();
    assert_eq!(first.meta["routeRepriced"], false);
    assert_eq!(first.meta["planScore"], old_score);
    session.record_action(&before, &first.action);
    judge.step(&first.action).unwrap();
    let mut next = judge.public_obs();
    settle(&mut session, &idx, &next, &lo);
    let mut public = judge.engine_ref().clone();
    public.set_status_value("review", 90, None);
    next["status"] = json!([["review",90,-1]]);
    assert!(session.seed_tracker.sync_public_gauges(&public, false));
    session.open_plan.invalidate_price();
    let legal = wire_menu(&next);
    for fault in ["truncated","bad select","wrong screen","illegal root","unissued"] {
        let mut t = session.clone();
        let mut obs = next.clone();
        let mut menu = legal.clone();
        match fault {
            "truncated" => { t.open_plan.commands.pop_back(); }
            "bad select" => { t.open_plan.commands.back_mut().unwrap().selects.push(vec![0]); }
            "wrong screen" => { obs["num"]["playable"] = json!(-1); }
            "illegal root" => { menu.retain(|a| a[0] != "drink"); }
            "unissued" => { t.open_plan.commands_at_search = t.open_plan.commands.len(); }
            _ => unreachable!(),
        }
        assert!(t.decide_open(&obs, &menu, Instant::now(), &cfg, &mut 1, Instant::now()).is_none(), "{fault}");
    }
    public.step_with_selects(-3, Vec::new()).unwrap();
    public.step_with_selects(-1, Vec::new()).unwrap();
    let d = session.decide_open(&next, &legal, Instant::now(), &cfg, &mut 1, Instant::now()).unwrap();
    assert_eq!(d.meta["routeRepriced"], true);
    assert_eq!(d.meta["provenOptimal"], false);
    assert_eq!(d.rollouts, 0);
    assert_eq!(d.meta["planScore"], public.score_of());
    assert!(public.score_of() > old_score);
}

#[test]
fn duplicate_bottle_commands_keep_their_public_occurrence() {
    let visible = serde_json::json!(["b","a","b","b"]);
    let slots = visible.as_array().unwrap();
    let stock = [("b",1), ("a",1), ("b",2)];
    assert_eq!(replay_drink_slot(slots, 0, stock.into_iter()), Some(-2));
    assert_eq!(replay_drink_slot(slots, 2, stock.into_iter()), Some(-4));
    assert_eq!(replay_drink_slot(slots, 3, stock.into_iter()), Some(-4));
    assert_eq!(replay_drink_slot(slots, 3, [("b",1),("a",1),("b",1)].into_iter()), None);
}

#[test]
fn middle_search_preserves_the_true_seed_across_partial_replay() {
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
    use serde_json::json;
    let mut tables = data!({});
    for &name in REQUIRED_TABLES { tables[name] = data!([]); }
    let ids = ["a","b","c","d","e","f","g","h"];
    tables["ProduceCard"] = engine_core::Cell::array(ids.iter().map(|&id| data!({"id":id,"upgradeCount":0})).collect());
    tables["ProduceDrink"] = data!([
        {"id":"search","produceDrinkEffectIds":["find"]}, {"id":"draw","produceDrinkEffectIds":["top"]}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id":"find","effectType":"ExamCardMove","produceCardSearchId":"only-d","pickRangeType":"All",
         "movePositionType":"ProduceCardMovePositionType_Hand"},
        {"id":"top","effectType":"ExamCardDraw","effectValue1":1}
    ]);
    tables["ProduceCardSearch"] = data!([{"id":"only-d","cardPositionType":"ProduceCardPositionType_DeckGrave","produceCardIds":["d"]}]);
    let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({
        "version":2,"rules":{"handLimit":5},"tables":tables
    })).unwrap()));
    let lo = json!({"deck_cards":ids,"drink_ids":["search","draw"],"parameters":[300,200,100]});
    let problem = crate::problem::BenchProblem { id: String::new(), name: String::new(), core: false,
        plan: "PLAN2".into(), stage: String::new(), turns: 9, seeds: Vec::new(), loadout: lo.clone(), raw: Value::Null };
    let mut judge = crate::judge::LocalJudge::new(&idx, &problem, 25).unwrap();
    let mut obs = judge.public_obs();
    let mut tracker = SeedTracker::default();
    tracker.setup_turn1_scan(&idx, &obs, &lo);
    // Both shuffles deal g,f,e. Their remaining decks begin d,h,c and c,h,d.
    tracker.scan_state = None;
    tracker.candidates = vec![(7,7),(25,7)];
    tracker.sync_obs(&idx, &obs, &lo, Instant::now() + Duration::from_millis(500), None);
    assert_eq!(tracker.candidates, [(7,7),(25,7)]);
    tracker.finish_probe_audit(&obs, Instant::now() + Duration::from_secs(1));
    assert!(!tracker.is_locked() && !tracker.failed, "setup time is not additional public evidence");
    let drink = json!(["drink",0]);
    tracker.record_action(&obs, &drink);
    judge.step(&drink).unwrap();
    obs = judge.public_obs();
    assert_eq!(obs["hand"][3]["id"], "d");
    // Finding d reveals nothing about which top card remained. Start a
    // partial pass, with only the false hypothesis checked on this screen.
    tracker.sync_obs(&idx, &obs, &lo, Instant::now(), None);
    assert!(!tracker.is_locked());
    let probe = tracker.replay_public(7,7).unwrap();
    let mut tops = tracker.public_worlds(&probe, 2, 0, Instant::now() + Duration::from_secs(1)).iter()
        .map(|b| b.card(b.pools.deck[0]).id().to_owned()).collect::<Vec<_>>();
    tops.sort_unstable();
    assert_eq!(tops, ["c","h"], "pricing must preserve both futures of the same observed search");
    tracker.replay_cursor = 1;
    tracker.replay_hits.push((7,7));
    tracker.replay_pass_screens = 2;
    tracker.record_action(&obs, &drink);
    judge.step(&drink).unwrap();
    obs = judge.public_obs();
    assert_eq!(obs["hand"][4]["id"], "c");
    tracker.sync_obs(&idx, &obs, &lo, Instant::now(), None);
    tracker.finish_probe_audit(&obs, Instant::now() + Duration::from_secs(1));
    assert_eq!(tracker.locked_seed, Some(25));
    // A later public face contradiction is not a license to inject the raw queue.
    obs["deck"][0]["u"] = json!(1);
    tracker.sync_obs(&idx, &obs, &lo, Instant::now() + Duration::from_millis(500), None);
    assert!(tracker.failed && !tracker.is_locked());
}

#[test]
fn diff_added_faces_and_match_revealed_select_handles_unprompted_hold() {
    let before = vec![("card_a".to_owned(), 1)];
    let after = vec![
        ("card_a".to_owned(), 1),
        ("p_card-03-ido-3_135".to_owned(), 1),
    ];
    let added = diff_added_faces(&before, &after);
    assert_eq!(added, vec![("p_card-03-ido-3_135".to_owned(), 1)]);

    let prompt = serde_json::json!({
        "ordinal": 0,
        "min": 1,
        "max": 1,
        "candidates": [
            {"id": "p_card-00-sup-3_152", "upgradeCount": 1},
            {"id": "p_card-03-ido-3_135", "upgradeCount": 0},
            {"id": "p_card-03-ido-3_135", "upgradeCount": 1}
        ]
    });
    assert_eq!(match_revealed_select_indices(&prompt, &added), Some(vec![2]));

    // Also cover optional DeckGrave hold prompts (`min = 0, max = 2`, e.g. `p_card-03-men-3_060`).
    let opt_prompt = serde_json::json!({
        "ordinal": 0,
        "min": 0,
        "max": 2,
        "candidates": [
            {"id": "p_card-03-act-2_102", "upgradeCount": 1},
            {"id": "p_card-01-act-2_030", "upgradeCount": 1},
            {"id": "p_card-03-act-3_188", "upgradeCount": 1}
        ]
    });
    let added2 = diff_added_faces(
        &[("p_card-03-ido-3_135".to_owned(), 1)],
        &[
            ("p_card-01-act-2_030".to_owned(), 1),
            ("p_card-03-act-3_188".to_owned(), 1),
        ],
    );
    assert_eq!(match_revealed_select_indices(&opt_prompt, &added2), Some(vec![1, 2]));
}

#[test]
fn correct_public_gauges_respects_turn_local_gimmick_zeal_without_doubling() {
    let mut tables = engine_core::data!({});
    for &name in engine_core::master_pack::REQUIRED_TABLES {
        tables[name] = engine_core::data!([]);
    }
    let master = Arc::new(
        engine_core::Master::from_pack(engine_core::data!({"version":2,"rules":{},"tables":tables}))
            .unwrap(),
    );
    let mut locked = engine_core::search::hydrate_obs_engine(
        Arc::clone(&master),
        engine_core::data!({"gimmickZeal": 111}),
    )
    .unwrap();
    let mut public = engine_core::search::hydrate_obs_engine(
        master,
        engine_core::data!({"gimmickZeal": 111}),
    )
    .unwrap();
    assert_eq!(locked.gimmick_zeal, 111);
    assert_eq!(locked.gimmick_enthusiastic, 111);
    assert!(!correct_public_gauges(&mut locked, &public, false));
    assert_eq!(locked.gimmick_zeal, 111);
    assert_eq!(locked.status_value("zeal"), 0);

    // If public reports a different turn-local zeal, update `gimmick_zeal` cleanly without adding a permanent status.
    public.gimmick_zeal = 90;
    assert!(correct_public_gauges(&mut locked, &public, false));
    assert_eq!(locked.gimmick_zeal, 90);
    assert_eq!(locked.gimmick_enthusiastic, 90);
    assert_eq!(locked.status_value("zeal"), 0);
}
