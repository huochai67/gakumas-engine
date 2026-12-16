use super::*;

fn memory(id: &str, character: &str, idol: &str, plan: &str) -> PvpMemory {
    PvpMemory {
        memory_id: id.into(),
        character_id: character.into(),
        idol_card_id: idol.into(),
        plan_type: plan.into(),
        exam_effect_type: "ExamLessonBuff".into(),
        ..Default::default()
    }
}

fn pair(main: usize, sub: Option<usize>) -> Pair {
    Pair { main, sub }
}

fn rules() -> PvpRules {
    PvpRules {
        stages: ["Plan1", "Common", "Plan2"]
            .into_iter()
            .enumerate()
            .map(|(i, plan)| PvpStage {
                stage: i as i32 + 1,
                plan_type: plan.into(),
                unlocked_slots: 2,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    }
}

#[test]
fn common_stage_can_swap_only_when_the_displaced_pair_is_legal() {
    let memories = [
        memory("one", "a", "a1", "Plan1"),
        memory("two", "b", "b1", "Plan1"),
        memory("three", "c", "c1", "Plan2"),
    ];
    let inv = Inventory {
        memories: memories.iter().collect(),
        effects: HashMap::new(),
        allow_same_character: false,
    };
    let mut board = [[None; POSITIONS]; 3];
    board[0][0] = Some(pair(0, None));
    board[1][1] = Some(pair(1, None));
    board[2][0] = Some(pair(2, None));
    let swapped = inv.propose(&rules(), &board, 1, 1, pair(0, None)).unwrap();
    assert_eq!(swapped[0][0], board[1][1]);
    assert_eq!(swapped[1][1], board[0][0]);
    assert!(inv.propose(&rules(), &board, 1, 1, pair(2, None)).is_none());
}

#[test]
fn same_character_permission_does_not_allow_duplicate_cards_or_physical_memories() {
    let memories = [
        memory("a", "s", "first", "Plan1"),
        memory("b", "s", "first", "Plan1"),
        memory("c", "s", "other", "Plan1"),
        memory("d", "s", "third", "Plan2"),
        memory("e", "t", "fourth", "Plan1"),
    ];
    let mut inv = Inventory {
        memories: memories.iter().collect(),
        effects: HashMap::new(),
        allow_same_character: false,
    };
    let mut board = [[None; POSITIONS]; 3];
    board[0][0] = Some(pair(0, Some(1)));
    assert!(inv.propose(&rules(), &board, 1, 0, pair(2, None)).is_none());
    inv.allow_same_character = true;
    assert!(inv.propose(&rules(), &board, 1, 0, pair(2, None)).is_some());
    assert!(inv.propose(&rules(), &board, 0, 1, pair(2, None)).is_none());
    assert!(inv
        .propose(&rules(), &board, 1, 0, pair(2, Some(1)))
        .is_none());
    board[0][0] = Some(pair(0, None));
    assert!(inv.propose(&rules(), &board, 1, 0, pair(1, None)).is_none());
    let common = &rules().stages[1];
    assert!(inv.valid_pair(common, pair(0, Some(1))));
    assert!(!inv.valid_pair(common, pair(0, Some(0))));
    assert!(!inv.valid_pair(common, pair(0, Some(3))));
    assert!(!inv.valid_pair(common, pair(0, Some(4))));
}

#[test]
fn active_and_bench_views_share_identity_but_not_an_unrelated_pair_strategy() {
    let mut active = memory("a", "s", "first", "Plan1");
    let bench = memory("b", "s", "first", "Plan1");
    let spare = memory("c", "s", "third", "Plan1");
    let mut rules = rules();
    rules.stages.truncate(1);
    let mut unit = PvpUnit {
        support_bonus_permyriad: Some(0),
        memories: vec![bench.clone(), active.clone(), spare],
        ..Default::default()
    };
    // An older active view can lack the standalone field the bench supplies.
    active.exam_effect_type.clear();
    unit.teams.push(PvpTeam {
        stage: 1,
        slots: vec![
            None,
            Some(PvpSlot {
                main: active,
                sub: Some(bench),
                exam_effect_type: "Combined".into(),
                ..Default::default()
            }),
        ],
    });
    let (inventory, board) = Inventory::read(&unit, &rules).unwrap();
    assert_eq!(board[0], [None, Some(pair(0, Some(1))), None]);
    let (ranked, unknown) = inventory.ranked();
    assert_eq!(unknown, 5); // Six ordered pairs, only one observed.
    assert_eq!(inventory.effects[&pair(0, Some(1))], "Combined");
    assert_eq!(inventory.effects[&pair(0, None)], "ExamLessonBuff");
    assert!(ranked.contains(&pair(0, Some(1))));
    assert!(ranked.contains(&pair(0, None)));
    assert!(ranked.contains(&pair(1, None)));
    assert!(ranked.contains(&pair(2, None)));
    assert!(!ranked.contains(&pair(1, Some(0))));
    assert!(!ranked.contains(&pair(0, Some(2))));
    assert!(ranked
        .iter()
        .all(|p| p.main < 3 && p.sub.is_none_or(|sub| sub < 3 && sub != p.main)));

    unit.memories[1].exam_effect_type.clear();
    let (legacy, _) = Inventory::read(&unit, &rules).unwrap();
    assert!(!legacy.ranked().0.contains(&pair(0, None)));
    assert_eq!(legacy.effects[&pair(0, Some(1))], "Combined");
}

#[test]
fn indirect_same_stage_swaps_cannot_collect_another_deal() {
    let mut board = [[None; POSITIONS]; 3];
    let [a, b, c] = [0, 1, 2].map(|id| Some(pair(id, None)));
    board[0] = [a, None, b];
    let mut seen = HashSet::from([members(board)]);
    board[0] = [c, None, b];
    assert!(seen.insert(members(board)));
    board[0] = [c, None, a];
    assert!(seen.insert(members(board)));
    board[0] = [b, a, None];
    assert!(!seen.insert(members(board)));
    board.swap(0, 1);
    assert!(seen.insert(members(board)));
    board[1][0] = Some(pair(1, Some(2)));
    assert!(seen.insert(members(board)));
}

fn outcome(wins: usize) -> Outcome {
    let mut result = Outcome::default();
    result.wins = wins;
    result
}

fn candidate(id: usize, wins: usize) -> Candidate {
    let mut board = [[None; POSITIONS]; 3];
    board[0][0] = Some(pair(id, None));
    let mut columns = [[None; POSITIONS]; 3];
    columns[0][0] = Some(id);
    Candidate {
        board,
        columns,
        search: outcome(wins),
    }
}

#[test]
fn independent_final_scores_can_reverse_search_or_keep_the_baseline() {
    let baseline = candidate(0, 1);
    let mut top = Vec::new();
    for (id, wins) in [(1, 2), (2, 6), (3, 4), (4, 7)] {
        shortlist(&mut top, candidate(id, wins));
    }
    // The highest search result loses; the discarded candidate must not
    // re-enter, even if that column happens to be in another finalist.
    let fresh = [3, 10, 8, 4, 0];
    let (best, original, result) = recommend(&baseline, &top, |columns| {
        Ok(outcome(fresh[columns[0][0].unwrap()]))
    })
    .unwrap();
    assert_eq!(best.board[0][0], Some(pair(2, None)));
    assert_eq!((original.wins, result.wins), (3, 8));
    let (best, _, result) = recommend(&baseline, &top, |_| Ok(outcome(3))).unwrap();
    assert_eq!(best.board, baseline.board);
    assert_eq!(result.wins, 3);
    let interrupted = recommend(&baseline, &top, |columns| match columns[0][0] {
        Some(2) => Err("contest cancelled".into()),
        _ => Ok(outcome(4)),
    });
    assert!(matches!(interrupted, Err(e) if e == "contest cancelled"));
}
