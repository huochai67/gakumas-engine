use crate::{model::*, Context};
use engine_core::{
    audit_setup::contest_opening,
    data, n,
    native_auto::{AutoBoard, Session},
    refs, s, tail, Cell, Master, OpenBoardSnapshot, R,
};
use rayon::prelude::*;

fn deck<'a>(rules: &'a PvpRules, plan: &str) -> R<&'a PvpCommonDeck> {
    let mut decks = rules.common_decks.iter().filter(|d| d.plan_type == plan);
    let deck = decks
        .next()
        .ok_or_else(|| format!("no contest deck for {plan}"))?;
    if decks.next().is_some() {
        return Err(format!("duplicate contest deck for {plan}"));
    }
    Ok(deck)
}

pub(crate) fn prepare(rules: &PvpRules, stage: &PvpStage, slot: &PvpSlot) -> R<Actor> {
    let m = &slot.main;
    let base = deck(rules, &m.plan_type)?;
    if base.cards.is_empty() || slot.memory_cards.is_empty() {
        return Err(format!("incomplete contest deck for {}", m.idol_card_id));
    }
    let rounded = |v: i32| -> R<i32> {
        if !(1..=1_000_000).contains(&v) {
            return Err("invalid attribute bonus".into());
        }
        Ok((v + 9) / 10 * 10)
    };
    // The slot already contains the native, conversion-aware merge. In
    // particular, never apply the owner's card conversions to the other side.
    Ok(Actor {
        character_id: m.character_id.clone(),
        idol_card_id: m.idol_card_id.clone(),
        plan_type: m.plan_type.clone(),
        exam_effect_type: slot.exam_effect_type.clone(),
        cards: base
            .cards
            .iter()
            .map(|c| &c.form)
            .chain(&slot.memory_cards)
            .cloned()
            .collect(),
        item_ids: stage
            .item_ids
            .iter()
            .chain(&slot.memory_item_ids)
            .cloned()
            .collect(),
        max_stamina: slot.stamina,
        vocal_bonus_permil: rounded(slot.vocal_bonus_permil)?,
        dance_bonus_permil: rounded(slot.dance_bonus_permil)?,
        visual_bonus_permil: rounded(slot.visual_bonus_permil)?,
    })
}

fn items(master: &Master, ids: &[String]) -> R<Cell> {
    let mut items = Vec::with_capacity(ids.len());
    for id in ids {
        if !master.row("ProduceItem", id).is_null() {
            items.push(Cell::from(id.as_str()));
            continue;
        }
        let recipe = master.row("ProduceCustomizeItem", id);
        if recipe.is_null() {
            return Err(format!("unknown contest item {id}"));
        }
        if !refs(&recipe["produceExamEffectIds"], "id").is_empty() {
            return Err(format!("unsupported direct exam recipe {id}"));
        }
        for key in refs(&recipe["produceEffectIds"], "id") {
            let row = master.row("ProduceEffect", key);
            if row.is_null() {
                return Err(format!("missing item effect {key}"));
            }
            if matches!(
                tail(s(&row["produceEffectType"])),
                "ExamStatusEnchant" | "ExamPermanentAuditionStatusEnchant"
            ) {
                let eid = s(&row["produceExamStatusEnchantId"]);
                if master.enchant(eid).is_null() {
                    return Err(format!("unknown item enchant {eid}"));
                }
                items.push(data!({"id":id, "effects":[{"id":eid,"uses":0}]}));
            }
        }
    }
    Ok(Cell::array(items))
}

/// Pre-deal inputs only. No round, observer, or RNG state survives an exam.
struct PreparedActor<'a> {
    ctx: &'a Context<'a>,
    rules: &'a PvpRules,
    actor: &'a Actor,
    turns: usize,
    weights: Cell,
    cards: Vec<Cell>,
    opts: Cell,
}

fn prepare_actor<'a>(
    ctx: &'a Context<'a>,
    rules: &'a PvpRules,
    stage: &PvpStage,
    actor: &'a Actor,
) -> R<PreparedActor<'a>> {
    ctx.check()?;
    let bonus = [
        actor.vocal_bonus_permil,
        actor.dance_bonus_permil,
        actor.visual_bonus_permil,
    ];
    if actor.idol_card_id.is_empty()
        || actor.character_id.is_empty()
        || actor.exam_effect_type.is_empty()
        || !matches!(actor.plan_type.as_str(), "Plan1" | "Plan2" | "Plan3")
        || !(1..=10000).contains(&actor.max_stamina)
        || !(1..=128).contains(&actor.cards.len())
        || bonus.iter().any(|v| !(1..=1_000_000).contains(v))
    {
        return Err(format!("invalid contest actor {}", actor.idol_card_id));
    }
    let master = &ctx.master;
    let weights = data!({"vocal":stage.vocal,"dance":stage.dance,"visual":stage.visual});
    let mut cards = Vec::with_capacity(actor.cards.len());
    for card in &actor.cards {
        let row = master.card(&card.id, card.upgrade_count);
        if row.is_null() || n(&row["upgradeCount"]) != card.upgrade_count {
            return Err(format!(
                "unknown contest card {} +{}",
                card.id, card.upgrade_count
            ));
        }
        if !(0..=127).contains(&card.customize_count)
            || (card.customize_count > 0 && card.customize_grow_effect_ids.is_empty())
            || card
                .customize_grow_effect_ids
                .iter()
                .any(|id| master.grow(id).is_null())
        {
            return Err(format!("unresolved customization on {}", card.id));
        }
        cards.push(data!({"id":card.id,"upgradeCount":card.upgrade_count,
            "customizeCount":card.customize_count,"customizeGrowEffectIds":card.customize_grow_effect_ids}));
    }
    let setting = master.row("ExamSetting", &rules.exam_setting_id);
    // A recorded -1 is a manual end with recovery enabled. SimCore reads the
    // amount from the season's ExamSetting and skips it on automatic turn ends.
    let mut opts = data!({
        "planType":actor.plan_type, "startTurn":1, "limitTurn":stage.turn, "strict":true,
        "drawPerTurn":n(&setting["turnStartDistribute"]),
        "stamina":actor.max_stamina, "maxStamina":actor.max_stamina,
        "attributePermils":{"vocal":bonus[0], "dance":bonus[1], "visual":bonus[2]},
        "parameterRouting":"turn", "extendLastTurnTarget":true, "autoEndTurn":true,
        "rules":setting, "items":items(master, &actor.item_ids)?,
        "randomState":null, "turnTargets":null, "turnPermils":null, "deck":null,
        "examType":"Contest", "autoSelectContext":{"examType":"Contest", "planType":actor.plan_type,
            "mainEffectType":actor.exam_effect_type}
    });
    if !stage.gimmick_id.is_empty() {
        let snapshot = OpenBoardSnapshot {
            setting_id: rules.exam_setting_id.clone(),
            current_turn: 1,
            limit_turn: stage.turn,
            gimmick_ids: vec![stage.gimmick_id.clone()],
            ..Default::default()
        };
        let (mut wire, _) = snapshot.to_board_json(master);
        if wire["turnGimmicks"]
            .as_array()
            .is_none_or(|rows| rows.is_empty())
        {
            return Err(format!("unknown contest gimmick {}", stage.gimmick_id));
        }
        opts["turnGimmicks"] =
            serde_json::from_value(wire["turnGimmicks"].take()).map_err(|e| e.to_string())?;
    }
    Ok(PreparedActor {
        ctx,
        rules,
        actor,
        turns: stage.turn as usize,
        weights,
        cards,
        opts,
    })
}

fn opening(prepared: &PreparedActor, seed: u32) -> R<AutoBoard> {
    prepared.ctx.check()?;
    // Schedule, shuffle, then exam consume one continuous contest RNG stream.
    let (targets, order, rng) = contest_opening(
        seed,
        prepared.turns,
        &prepared.weights,
        prepared.cards.len(),
    )?;
    // Cell is copy-on-write: share the compiled rows, replace only seed-dependent slots.
    let mut opts = prepared.opts.clone();
    let bonuses = &prepared.opts["attributePermils"];
    opts["randomState"] = rng.into();
    opts["turnTargets"] = data!(targets);
    opts["turnPermils"] = Cell::array(targets.iter().map(|&t| bonuses[t].clone()).collect());
    opts["deck"] = Cell::array(
        order
            .into_iter()
            .map(|i| prepared.cards[i].clone())
            .collect(),
    );
    let mut board = AutoBoard::from_opening_cell(prepared.ctx.master.clone(), opts)?;
    board
        .fire_opening_audition_entry()
        .map_err(|e| format!("contest opening: {e:?} {:?}", board.unmodeled()))?;
    Ok(board)
}

/// `Replay` is the only path that can see recorded choices. Neither path can
/// observe a settled score, another actor's policy, or a future checkpoint.
pub(crate) enum Policy<'a> {
    Replay(&'a [i32]),
    Native,
}

pub(crate) fn execute(
    ctx: &Context,
    rules: &PvpRules,
    stage: &PvpStage,
    actor: &Actor,
    seed: u32,
    policy: Policy<'_>,
    trace: Option<&mut Vec<Decision>>,
) -> R<ActorResult> {
    let prepared = prepare_actor(ctx, rules, stage, actor)?;
    run(&prepared, seed, policy, trace, &mut None)
}

fn run<'a>(
    prepared: &PreparedActor<'a>,
    seed: u32,
    policy: Policy<'_>,
    trace: Option<&mut Vec<Decision>>,
    scratch: &mut Option<Session<'a>>,
) -> R<ActorResult> {
    let ctx = prepared.ctx;
    let actor = prepared.actor;
    let mut board = opening(prepared, seed)?;
    let mut trace = trace;
    let mut ordinal = 0;
    let mut step = |board: &mut AutoBoard, action: i32, evaluation, nodes| -> R<()> {
        ordinal += 1;
        let turn = board.turn();
        if board.is_finished() {
            return Err(format!("command {ordinal}: exam already finished"));
        }
        if ordinal > 512 || turn > 128 {
            return Err("contest exam exceeded command or turn limit".into());
        }
        if action < -1
            || (action >= 0
                && (action as usize >= board.hand_len() || !board.can_play_card(action as usize)))
        {
            let hand: Vec<_> = (0..board.hand_len())
                .map(|i| board.hand_card_id(i))
                .collect();
            return Err(format!(
                "command {ordinal}, turn {turn}: illegal action {action}; hand {hand:?}"
            ));
        }
        let decision = trace.as_ref().map(|_| Decision {
            turn,
            action,
            evaluation,
            searched_nodes: nodes,
            score: 0,
            card_id: if action < 0 {
                String::new()
            } else {
                board.hand_card_id(action as usize).to_owned()
            },
            hand: (0..board.hand_len())
                .map(|i| board.hand_card_id(i).to_owned())
                .collect(),
        });
        board.step(action).map_err(|e| {
            format!(
                "command {ordinal}, turn {turn} action {action}: {e:?} {:?}",
                board.unmodeled()
            )
        })?;
        if board.is_unsupported() || board.unmodeled_len() > 0 {
            return Err(format!(
                "unsupported contest effects: {:?}",
                board.unmodeled()
            ));
        }
        if let (Some(log), Some(mut row)) = (trace.as_deref_mut(), decision) {
            row.score = board.score_of();
            log.push(row);
        }
        Ok(())
    };
    match policy {
        Policy::Replay(actions) => {
            for &action in actions {
                ctx.check()?;
                step(&mut board, action, None, 0)?;
            }
            if !board.is_finished() {
                return Err(format!("record ended before exam at turn {}", board.turn()));
            }
        }
        Policy::Native => {
            let session = match scratch {
                Some(session) => session,
                None => {
                    let d = deck(prepared.rules, &actor.plan_type)?;
                    let ai = ctx.ai.as_ref().ok_or("missing auto evaluation")?;
                    scratch.insert(ai.session(
                        &board,
                        &actor.exam_effect_type,
                        d.search_turns,
                        d.search_commands,
                    )?)
                }
            };
            while !board.is_finished() {
                let segment = session.search(&mut board, &|| ctx.check())?;
                for (i, &action) in segment.actions().iter().enumerate() {
                    let first = i == 0;
                    step(
                        &mut board,
                        action,
                        first.then_some(segment.evaluation),
                        if first { segment.searched_nodes } else { 0 },
                    )?;
                }
            }
        }
    }
    let [vocal_score, dance_score, visual_score] = board.score_by_attr();
    let mut result = ActorResult {
        seed,
        score: board.score_of(),
        vocal_score,
        dance_score,
        visual_score,
        ..Default::default()
    };
    if let Some(log) = trace {
        result.turns = std::mem::take(log);
        result.character_id.clone_from(&actor.character_id);
        result.idol_card_id.clone_from(&actor.idol_card_id);
    }
    Ok(result)
}

pub(crate) fn play(
    ctx: &Context,
    rules: &PvpRules,
    stage: &PvpStage,
    actor: &Actor,
    seed: u32,
    trace: bool,
) -> R<ActorResult> {
    let mut log = Vec::new();
    execute(
        ctx,
        rules,
        stage,
        actor,
        seed,
        Policy::Native,
        trace.then_some(&mut log),
    )
    .map_err(|e| exam_error(stage, actor, seed, e))
}

fn exam_error(stage: &PvpStage, actor: &Actor, seed: u32, error: String) -> String {
    format!(
        "stage {} {} seed {seed}: {error}",
        stage.stage, actor.idol_card_id
    )
}

pub(crate) fn sample_scores(
    ctx: &Context,
    rules: &PvpRules,
    stage: &PvpStage,
    actor: &Actor,
    samples: usize,
    seed: impl Fn(usize) -> u32 + Sync,
) -> R<Vec<i32>> {
    let prepared = prepare_actor(ctx, rules, stage, actor)
        .map_err(|e| exam_error(stage, actor, seed(0), e))?;
    // One scratch session per contiguous shard, bounded by the current job's
    // worker count. Write by original sample index, never by completion order.
    let width = samples.div_ceil(rayon::current_num_threads()).max(1);
    let mut scores = vec![0; samples];
    scores
        .par_chunks_mut(width)
        .enumerate()
        .try_for_each(|(chunk, out)| -> R<()> {
            let mut scratch = None;
            for (offset, score) in out.iter_mut().enumerate() {
                let seed = seed(chunk * width + offset);
                *score = run(&prepared, seed, Policy::Native, None, &mut scratch)
                    .map_err(|e| exam_error(stage, actor, seed, e))?
                    .score;
            }
            Ok(())
        })?;
    Ok(scores)
}

pub(crate) fn settle(own: &[i32], rival: &[i32], bonus_permil: i32) -> R<Settlement> {
    fn side(scores: &[i32]) -> R<(i32, i32)> {
        let best = *scores.iter().max().ok_or("empty contest stage lineup")?;
        if scores.iter().any(|&x| x < 0) {
            return Err("negative contest score".into());
        }
        let total = scores
            .iter()
            .try_fold(0i32, |acc, &v| acc.checked_add(v))
            .ok_or("contest score overflow")?;
        Ok((best, total))
    }
    let (a, user_battle_score) = side(own)?;
    let (b, rival_battle_score) = side(rival)?;
    // Native rank is stable over the concatenated user-then-rival lists. A
    // total-score tie goes to the team holding rank 1, not to both teams.
    let first = a >= b;
    let bonus = (i64::from(a.max(b)) * i64::from(bonus_permil) / 1000) as i32;
    let (user_win_bonus, rival_win_bonus) = if first { (bonus, 0) } else { (0, bonus) };
    let user_total_score = user_battle_score
        .checked_add(user_win_bonus)
        .ok_or("contest total overflow")?;
    let rival_total_score = rival_battle_score
        .checked_add(rival_win_bonus)
        .ok_or("contest total overflow")?;
    Ok(Settlement {
        user_battle_score,
        rival_battle_score,
        user_win_bonus,
        rival_win_bonus,
        user_total_score,
        rival_total_score,
        is_win: user_total_score > rival_total_score
            || (user_total_score == rival_total_score && first),
    })
}

pub(crate) fn series_win(won: usize, stages: usize) -> R<bool> {
    if !matches!(stages, 1 | 3) || won > stages {
        return Err("invalid contest series".into());
    }
    Ok(won > stages / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Cell, Actor) {
        let mut tables = data!({});
        for &name in engine_core::master_pack::REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceCard"] = data!([
            {"id":"costly","category":"MentalSkill","stamina":3,"playEffects":[]}
        ]);
        tables["ExamSetting"] = data!([
            {"id":"normal","turnStartDistribute":1,"examTurnEndRecoveryStamina":2},
            {"id":"disabled","turnStartDistribute":1,"examTurnEndRecoveryStamina":0}
        ]);
        let actor = Actor {
            character_id: "idol".into(),
            idol_card_id: "form".into(),
            plan_type: "Plan1".into(),
            exam_effect_type: "ExamLessonBuff".into(),
            cards: vec![
                PvpMemoryCard {
                    id: "costly".into(),
                    ..Default::default()
                };
                3
            ],
            max_stamina: 4,
            vocal_bonus_permil: 1000,
            dance_bonus_permil: 1000,
            visual_bonus_permil: 1000,
            ..Default::default()
        };
        (tables, actor)
    }

    fn context(tables: Cell) -> Context<'static> {
        Context {
            master: std::sync::Arc::new(
                Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables}))
                    .unwrap(),
            ),
            ai: None,
            deadline: std::time::Instant::now() + std::time::Duration::from_secs(10),
            cancelled: &|| false,
        }
    }

    #[test]
    fn only_explicit_pass_recovers_the_season_amount() {
        let (tables, actor) = fixture();
        let ctx = context(tables);
        let stage = PvpStage {
            turn: 3,
            ..Default::default()
        };
        for (setting, can_pay) in [("normal", true), ("disabled", false)] {
            let rules = PvpRules {
                exam_setting_id: setting.into(),
                ..Default::default()
            };
            let prepared = prepare_actor(&ctx, &rules, &stage, &actor).unwrap();
            let mut board = opening(&prepared, 42).unwrap();
            board.step(0).unwrap();
            assert_eq!((board.turn(), board.stamina()), (2, 1));
            assert!(!board.can_play_card(0));
            board.step(-1).unwrap();
            assert_eq!(board.turn(), 3);
            assert_eq!(board.can_play_card(0), can_pay);
        }
    }

    fn scoring_fixture() -> (Cell, Actor) {
        let (mut tables, actor) = fixture();
        // Native evaluation requires a complete term, even for a score-only profile.
        let features = "
            Parameter Block Stamina ExamLessonBuff ExamReview ExamCardPlayAggressive
            ExamParameterBuff ExamStaminaConsumptionDown ExamStaminaConsumptionAdd
            ExamBlockAddDown ExamGimmickLessonDebuff ExamGimmickParameterDebuff
            ExamGimmickSleepy ExamGimmickSlump ExamStaminaConsumptionDownFix
            PlayableValueAdd ParameterBuffMultiplePerTurn ParameterBuffOverTurn
            ExamExtraTurn ExamConcentration ExamPreservation ExamFullPower
            ExamFullPowerPointTotal ExamConcentrationCount ExamPreservationCount
            ExamFullPowerCount HoldCount DrawCardCount RemainTurn ExamAntiDebuff
            StanceLock ExamBlockRestriction ExamLessonValueMultiple ExamReviewMultiple
            ExamEnthusiasticAdditive ExamEnthusiasticMultiple ExamFullPowerLessonMultipleAdditive
            ExamConcentrationLessonMultipleAdditive ExamLessonBuffAdditive
            ExamParameterBuffAdditive ExamAggressiveAdditive ExamReviewAdditive
            ExamFullPowerPointAdditive ExamGrowEffectLessonAddAdditive
            ExamLessonValueMultipleDependReviewOrAggressive StanceLockConcentration
            StanceLockFullPower StanceLockPreservation ExamReviewCountAdd
            ExamReviewTurnEndReduceLock ExamParameterBuffTurnEndReduceLock
            ExamBuffConsumptionDown ExamBuffConsumptionAdd ExamMetamorphose";
        tables["ProduceExamAutoEvaluation"] = Cell::array(
            features
                .split_ascii_whitespace()
                .map(|key| {
                    data!({"type":"AutoPlay","examEffectType":actor.exam_effect_type,
                        "remainingTerm":-1,"evaluationType":key,"evaluation":(key == "Parameter") as i32})
                })
                .collect(),
        );
        tables["ProduceExamAutoResourceEvaluation"] = data!([]);
        tables["ProduceExamAutoGrowEffectEvaluation"] = data!([
            {"type":"AutoPlay","examEffectType":actor.exam_effect_type,"remainingTerm":-1,
             "growEffectType":"LessonAdd","evaluation":0}
        ]);
        tables["ProduceExamEffect"] = data!([
            {"id":"score","effectType":"ExamLesson","effectValue1":20}
        ]);
        tables["ProduceCard"] = data!([
            {"id":"plain","category":"MentalSkill","playEffects":[]},
            {"id":"hit","category":"ActiveSkill","playEffects":[{"produceExamEffectId":"score"}]}
        ]);
        tables["ExamSetting"] = data!([{"id":"normal","turnStartDistribute":2}]);
        (tables, actor)
    }

    #[test]
    fn reused_search_matches_fresh_exams_across_deals_and_worker_counts() {
        let (tables, mut actor) = scoring_fixture();
        actor.cards = ["hit", "plain", "plain"]
            .into_iter()
            .cycle()
            .take(12)
            .map(|id| PvpMemoryCard {
                id: id.into(),
                ..Default::default()
            })
            .collect();
        actor.dance_bonus_permil = 2000;
        actor.visual_bonus_permil = 3000;
        let mut ctx = context(tables);
        ctx.ai = Some(engine_core::native_auto::NativeAuto::load(&ctx.master).unwrap());
        let stage = PvpStage {
            stage: 1,
            turn: 6,
            ..Default::default()
        };
        let rules = PvpRules {
            exam_setting_id: "normal".into(),
            common_decks: vec![PvpCommonDeck {
                plan_type: actor.plan_type.clone(),
                search_turns: 2,
                search_commands: 2,
                ..Default::default()
            }],
            ..Default::default()
        };
        // Repeat a deal after intervening shuffles and changes of turn targets.
        let seed = |i: usize| (i % 9 + 1) as u32 * 1_000_003;
        let samples = 17;
        let prepared = prepare_actor(&ctx, &rules, &stage, &actor).unwrap();
        let mut scratch = None;
        let mut expected = Vec::with_capacity(samples);
        for i in 0..samples {
            let fresh = play(&ctx, &rules, &stage, &actor, seed(i), true).unwrap();
            let reused = run(
                &prepared,
                seed(i),
                Policy::Native,
                Some(&mut Vec::new()),
                &mut scratch,
            )
            .unwrap();
            // A stale round in a search child can change the evaluation even
            // when the best card and the committed score happen to agree.
            assert_eq!(
                serde_json::to_value(reused).unwrap(),
                serde_json::to_value(&fresh).unwrap(),
                "sample {i}"
            );
            expected.push(fresh.score);
        }
        assert!(expected.iter().any(|&score| score != expected[0]));
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(8 * 1024 * 1024)
                .build()
                .unwrap();
            let scores = pool
                .install(|| sample_scores(&ctx, &rules, &stage, &actor, samples, seed))
                .unwrap();
            assert_eq!(scores, expected);
        }
    }

    #[test]
    fn verify_deals_the_preview_even_when_the_battle_disagrees() {
        use serde_json::json;
        let (tables, _) = scoring_fixture();
        let master = std::sync::Arc::new(
            Master::from_pack(data!({
                "version":2,"masterVersion":"v","rules":{"handLimit":5},"tables":tables
            }))
            .unwrap(),
        );
        let hit = PvpMemoryCard {
            id: "hit".into(),
            ..Default::default()
        };
        let card = PvpCard {
            form: hit.clone(),
            ..Default::default()
        };
        let rules = PvpRules {
            master_hash: "v".into(),
            app_version: "1".into(),
            config_id: "season".into(),
            exam_setting_id: "normal".into(),
            search_version: "V2".into(),
            exam_battle_first_rank_bonus_permil: 200,
            common_decks: vec![PvpCommonDeck {
                plan_type: "Plan1".into(),
                cards: vec![card.clone()],
                search_turns: 2,
                search_commands: 5,
            }],
            stages: vec![PvpStage {
                stage: 1,
                turn: 1,
                vocal: 100,
                unlocked_slots: 2,
                plan_type: "Plan1".into(),
                ..Default::default()
            }],
        };
        let team = |id: &str, bonus| PvpTeam {
            stage: 1,
            slots: vec![
                None,
                Some(PvpSlot {
                    main: PvpMemory {
                        memory_id: id.into(),
                        idol_card_id: id.into(),
                        character_id: id.into(),
                        plan_type: "Plan1".into(),
                        ..Default::default()
                    },
                    conversions: Some(vec![]),
                    memory_cards: vec![hit.clone()],
                    stamina: 10,
                    exam_effect_type: "ExamLessonBuff".into(),
                    vocal_bonus_permil: bonus,
                    dance_bonus_permil: 1000,
                    visual_bonus_permil: 1000,
                    ..Default::default()
                }),
            ],
        };
        let preview = json!({"rules":rules,
            "own":PvpUnit { teams:vec![team("a",1999)], ..Default::default() },
            "rivals":[PvpRival { slot:"high".into(), teams:Some(vec![team("b",1000)]), ..Default::default() }]
        });
        let recorded = |id: &str, score, seed| PvpPlayer {
            character_id: id.into(),
            idol_card_id: id.into(),
            plan_type: "Plan1".into(),
            exam_effect_type: "ExamLessonBuff".into(),
            max_stamina: 10,
            cards: vec![card.clone(), card.clone()],
            vocal_bonus_permil: score * 50,
            dance_bonus_permil: 1000,
            visual_bonus_permil: 1000,
            seed,
            selections: Some(vec![0]),
            score,
            vocal_score: score,
            ..Default::default()
        };
        let history = PvpBattle {
            master_hash: "v".into(),
            app_version: "1".into(),
            exam_setting_id: "normal".into(),
            is_valid_version: true,
            is_win: true,
            stages: vec![PvpBattleStage {
                stage: 1,
                limit_turn: 1,
                vocal: 100,
                own: vec![None, Some(recorded("a", 40, 11))],
                rival: vec![None, Some(recorded("b", 20, 13))],
                user_battle_score: 40,
                user_win_bonus: 8,
                user_total_score: 48,
                rival_battle_score: 20,
                rival_total_score: 20,
                is_win: true,
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut raw = json!({"mode":"verify","threads":1,"rival":"high",
            "snapshot":{"battle":history}, "preview":{"ok":true,"data":{"result":preview}}});
        let verify = |req| crate::run(master.clone(), crate::Input::new(req).unwrap(), &|| false);
        let good = verify(raw.clone()).unwrap();
        assert_eq!(good["aligned"], true, "{good}");
        assert_eq!(good["inputExact"], 2);
        assert_eq!(good["stages"][0]["own"][0]["position"], 2);
        // Neither a false recorded hand nor the claimed action is an input to the simulator.
        let player = &mut raw["snapshot"]["battle"]["stages"][0]["own"][1];
        player["cards"][0]["id"] = json!("plain");
        player["selections"] = json!([-1]);
        let bad = verify(raw.clone()).unwrap();
        assert_eq!(bad["aligned"], false);
        assert_eq!(bad["inputExact"], 1);
        let row = &bad["stages"][0]["own"][0];
        assert!(row["firstDifference"].as_str().unwrap().contains("cards"));
        assert_eq!(row["turns"], good["stages"][0]["own"][0]["turns"]);
        assert_eq!(row["score"], 40);
        raw["snapshot"]["battle"]["stages"][0]["own"]
            .as_array_mut()
            .unwrap()
            .swap(0, 1);
        assert!(verify(raw).unwrap_err().contains("occupancy"));
    }

    #[test]
    fn first_place_bonus_floors_once_and_breaks_total_ties() {
        let row = settle(&[100, 20], &[101], 200).unwrap();
        assert_eq!(
            (row.user_total_score, row.rival_total_score, row.is_win),
            (120, 121, false)
        );
        assert!(!settle(&[90, 30], &[100], 200).unwrap().is_win);
        assert!(settle(&[100], &[90, 30], 200).unwrap().is_win);
        assert_eq!(settle(&[100], &[100], 200).unwrap().user_win_bonus, 20);
        assert!(settle(&[], &[10], 200).is_err());
    }
}
