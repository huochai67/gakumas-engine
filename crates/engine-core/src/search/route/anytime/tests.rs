use super::*;

#[test]
fn deterministic_prefixes_preserve_rng_learning_and_select_transcripts() {
    let mut tables = data!({});
    for &key in crate::master_pack::REQUIRED_TABLES {
        tables[key] = data!([]);
    }
    tables["ProduceDrink"] = data!([
        {"id":"pick","produceDrinkEffectIds":["discard"]},
        {"id":"gain","produceDrinkEffectIds":["score"]}
    ]);
    tables["ProduceCardSearch"] =
        data!([{"id":"hand","cardPositionType":"ProduceCardPositionType_Hand"}]);
    tables["ProduceExamEffect"] = data!([
        {"id":"discard","effectType":"ExamCardMove","produceCardSearchId":"hand",
         "pickRangeType":"Select","pickCountMin":0,"pickCountMax":1,"effectCount":1,
         "movePositionType":"ProduceCardMovePositionType_Grave"},
        {"id":"score","effectType":"ExamLesson","effectValue1":30,"effectCount":1}
    ]);
    tables["ProduceCard"] = data!([
        {"id":"p_card-03-act-2_102","playEffects":[{"produceExamEffectId":"score"}]},
        {"id":"other"}
    ]);
    let master =
        Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap();
    let mut engine = Engine::new(
        Arc::new(master),
        data!({
            "planType":"Plan3","skipInitialTurnStart":true,"drawPerTurn":1,"playPerTurn":1,
            "initialHand":[{"id":"p_card-03-act-2_102"},{"id":"other"}],
            "deck":[{"id":"other"},{"id":"p_card-03-act-2_102"}],
            "startTurn":1,"limitTurn":3,"maxStamina":20,"stamina":20
        }),
    )
    .unwrap();
    engine.drinks.push(Drink::new(data!("pick")).unwrap());
    engine.drinks.push(Drink::new(data!("gain")).unwrap());
    let root = to_live_sim(&engine).unwrap();
    let policy = &mut PortfolioFastPolicy::new_boxed();
    let (mut a, mut b) = (
        FastPlayoutScratch::new(&root),
        FastPlayoutScratch::new(&root),
    );
    let (mut ra, mut rb) = (917u32, 917u32);
    let mut sa = SearchStats {
        steps: 0,
        rollouts: 0,
    };
    let mut sb = SearchStats {
        steps: 0,
        rollouts: 0,
    };
    let mut prompts = 0;
    for first in [-2, -3, -1, 0] {
        a.cache.start(0);
        b.cache.start(120);
        let rollout = Rollout {
            deadline: Instant::now() + Duration::from_secs(5),
            zeal: None,
            prior: (first < -1).then(|| (&*prior::MODEL, 1.2)),
            tempo: false,
            save_drinks: false,
            dates: None,
        };
        for _ in 0..72 {
            let play =
                |rng: &mut u32, stats: &mut SearchStats, scratch: &mut FastPlayoutScratch| {
                    playout_portfolio_fast::<true>(
                        &root,
                        policy,
                        rng,
                        Some(&[first]),
                        1.0,
                        &rollout,
                        stats,
                        scratch,
                    )
                };
            let left = play(&mut ra, &mut sa, &mut a);
            let right = play(&mut rb, &mut sb, &mut b);
            assert_eq!(left.unwrap().1, first);
            assert_eq!(left, right);
            assert_eq!(ra, rb);
            assert!(a.commands == b.commands);
            assert_eq!(a.seq.options, b.seq.options);
            assert_eq!(a.seq.ends, b.seq.ends);
            prompts += a
                .commands
                .iter()
                .filter(|cmd| !cmd.selects.is_empty())
                .count();
            adapt_fast(policy, &a.seq, 0.15);
        }
    }
    assert!(prompts >= 72);
    assert_eq!(sa.rollouts, sb.rollouts);
    assert!(sb.steps < sa.steps);
}

#[test]
fn nested_winners_survive_buffer_reuse_without_learning_stale_menus() {
    let root = to_live_sim(&score_drink_test_root()).unwrap();
    let mut arena = NrpaFastArena::new(&root, 2);
    let rollout = Rollout {
        deadline: Instant::now() + Duration::from_secs(5),
        zeal: None,
        prior: None,
        tempo: false,
        save_drinks: false,
        dates: None,
    };
    let run = |arena: &mut NrpaFastArena, actions: &[i32]| {
        let mut tape = 0x1234_5678;
        let mut stats = SearchStats { steps: 0, rollouts: 0 };
        nrpa_portfolio_rec_fast::<true>(
            2, &root, &mut tape, &rollout, 6, 2, 0.95, 1.0,
            Some(actions), &mut stats, arena,
        );
        assert_eq!(stats.rollouts, 72);
        tape
    };
    let legal = [-2, -1];
    let first = run(&mut arena, &legal);
    let winner = arena.level_bests[2].clone();
    assert_eq!((winner.rank.score, winner.first_action), (75, -2));
    assert!(!winner.seq.is_empty());
    assert_eq!(Guide::follow(&root, &winner.commands, |_| ()), Some(winner.rank));

    // An empty filter rejects all trajectories, even when a previous
    // generation left an excellent result in this arena's buffers.
    run(&mut arena, &[]);
    assert_eq!(arena.level_bests[2].rank, LineRank::MIN);
    assert_eq!(arena.policies[2].len, 0);
    assert_eq!(arena.policies[1].len, 0);
    run(&mut arena, &[-1]);
    assert_eq!(arena.level_bests[2].rank.score, 0);
    assert!(arena.level_bests[2].seq.is_empty());

    assert_eq!(run(&mut arena, &legal), first);
    let repeated = &arena.level_bests[2];
    assert_eq!(winner.rank, repeated.rank);
    assert!(winner.commands == repeated.commands);
    assert_eq!(winner.seq.options, repeated.seq.options);
    assert_eq!(winner.seq.ends, repeated.seq.ends);
}

#[test]
fn cutoff_keeps_only_a_complete_repriced_and_admissible_suffix() {
    let root = crate::sim::FastEngine::try_from_engine(&score_drink_test_root()).unwrap();
    let cmd = |action| RecordedCommand {
        action,
        selects: Vec::new(),
    };
    let opts = SolveOptions {
        objective: SearchObjective::target_score(70),
        ..Default::default()
    };
    let expired = Instant::now();
    let (line, stats) = solve(&root, opts, None, expired, vec![cmd(-2), cmd(-1)], None);
    assert_eq!(stats.rollouts, 0);
    assert!(line.rank.achieved);
    assert_eq!((line.rank.score, line.rank.drinks_remaining), (75, 0));
    let (blocked, _) = solve(
        &root,
        opts,
        Some(&[-1]),
        expired,
        vec![cmd(-2), cmd(-1)],
        None,
    );
    assert_eq!(blocked.rank, LineRank::MIN);
    let (truncated, _) = solve(&root, opts, None, expired, vec![cmd(-2)], None);
    assert_eq!(truncated.rank, LineRank::MIN);
}
