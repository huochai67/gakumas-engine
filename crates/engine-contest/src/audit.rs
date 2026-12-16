use crate::{
    battle::{self, Policy},
    model::*,
    simulation, Context,
};
use engine_core::R;
use rayon::prelude::*;
use serde_json::{json, Value};

impl From<&PvpPlayer> for Actor {
    fn from(p: &PvpPlayer) -> Self {
        Self {
            character_id: p.character_id.clone(),
            idol_card_id: p.idol_card_id.clone(),
            plan_type: p.plan_type.clone(),
            exam_effect_type: p.exam_effect_type.clone(),
            max_stamina: p.max_stamina,
            cards: p.cards.iter().map(|c| c.form.clone()).collect(),
            item_ids: p
                .item_ids
                .iter()
                .chain(&p.customize_item_ids)
                .cloned()
                .collect(),
            vocal_bonus_permil: p.vocal_bonus_permil,
            dance_bonus_permil: p.dance_bonus_permil,
            visual_bonus_permil: p.visual_bonus_permil,
        }
    }
}

fn difference(p: &PvpPlayer, actual: &ActorResult) -> Option<String> {
    let Some(expected) = &p.selections else {
        return Some("战报没有出牌记录，无法核对决策".into());
    };
    for (i, (decision, action)) in actual.turns.iter().zip(expected).enumerate() {
        if decision.action != *action {
            return Some(format!(
                "第 {} 条指令（回合 {}）：预测 {}，记录 {}",
                i + 1,
                decision.turn,
                decision.action,
                action
            ));
        }
    }
    if actual.turns.len() != expected.len() {
        return Some(format!(
            "第 {} 条指令起长度不同：计算 {}，记录 {}",
            actual.turns.len().min(expected.len()) + 1,
            actual.turns.len(),
            expected.len()
        ));
    }
    for (name, computed, recorded) in [
        ("总分", actual.score, p.score),
        ("Vo", actual.vocal_score, p.vocal_score),
        ("Da", actual.dance_score, p.dance_score),
        ("Vi", actual.visual_score, p.visual_score),
    ] {
        if computed != recorded {
            return Some(format!("{name}：计算 {computed}，记录 {recorded}"));
        }
    }
    None
}

struct Row {
    json: Value,
    score: Option<i32>,
    exact: bool,
    input_exact: bool,
}

/// Match positions before dropping vacancies. The action log and scores only
/// participate in the comparison after the independent simulation.
struct Pairing<'a> {
    own: &'a [PvpTeam],
    rival: &'a [PvpTeam],
}

impl<'a> Pairing<'a> {
    fn new(preview: &'a PvpSnapshot, rules: &PvpRules, slot: &str) -> R<Self> {
        let own = preview.own.as_ref().ok_or("missing preview.own")?;
        let mut matches = preview.rivals.iter().filter(|r| r.slot == slot);
        let rival = matches.next().ok_or("missing preview rival")?;
        if matches.next().is_some() {
            return Err(format!("duplicate preview rival {slot}"));
        }
        let teams = rival
            .teams
            .as_deref()
            .ok_or("missing preview rival teams")?;
        simulation::validate(rules, &own.teams, false, own.allow_same_character)?;
        simulation::validate(rules, teams, true, true)?;
        Ok(Self {
            own: &own.teams,
            rival: teams,
        })
    }
}

fn input_difference(actor: &Actor, expected: &PvpPlayer) -> Option<String> {
    let field = if actor.character_id != expected.character_id {
        "characterId"
    } else if actor.idol_card_id != expected.idol_card_id {
        "idolCardId"
    } else if actor.plan_type != expected.plan_type {
        "planType"
    } else if actor.exam_effect_type != expected.exam_effect_type {
        "examEffectType"
    } else if actor.max_stamina != expected.max_stamina {
        "maxStamina"
    } else if actor.vocal_bonus_permil != expected.vocal_bonus_permil {
        "vocalBonusPermil"
    } else if actor.dance_bonus_permil != expected.dance_bonus_permil {
        "danceBonusPermil"
    } else if actor.visual_bonus_permil != expected.visual_bonus_permil {
        "visualBonusPermil"
    } else if !actor
        .cards
        .iter()
        .eq(expected.cards.iter().map(|c| &c.form))
    {
        "cards"
    } else if !actor
        .item_ids
        .iter()
        .eq(expected.item_ids.iter().chain(&expected.customize_item_ids))
    {
        "itemIds"
    } else {
        return None;
    };
    Some(format!("赛前还原的 {field} 与战报入场数据不同"))
}

fn player(
    ctx: &Context,
    rules: &PvpRules,
    stage: &PvpStage,
    p: &PvpPlayer,
    replay: bool,
    slot: Option<&PvpSlot>,
    position: usize,
) -> R<Row> {
    ctx.check()?;
    let actor = match slot {
        Some(slot) => battle::prepare(rules, stage, slot)?,
        None => Actor::from(p),
    };
    let seed = u32::try_from(p.seed).map_err(|_| "invalid contest actor seed")?;
    let mut log = Vec::new();
    let result = if replay {
        let actions = p
            .selections
            .as_deref()
            .ok_or("replay requires recorded selections")?;
        battle::execute(
            ctx,
            rules,
            stage,
            &actor,
            seed,
            Policy::Replay(actions),
            Some(&mut log),
        )
    } else {
        battle::execute(
            ctx,
            rules,
            stage,
            &actor,
            seed,
            Policy::Native,
            Some(&mut log),
        )
    };
    ctx.check()?;
    // Compare only after simulation. Incomplete replays keep the successful
    // prefix for inspection, never the last intermediate score as a final one.
    let (mut row, score, error) = match result {
        Ok(actual) => {
            let difference = difference(p, &actual);
            (json!(actual), Some(actual.score), difference)
        }
        Err(message) => (
            json!({"characterId":actor.character_id,"idolCardId":actor.idol_card_id,
            "seed":seed,"score":null,"vocalScore":null,"danceScore":null,"visualScore":null,
            "turns":log}),
            None,
            Some(message),
        ),
    };
    let mismatch = slot.and_then(|_| input_difference(&actor, p));
    let input_exact = mismatch.is_none();
    if slot.is_some() {
        row["inputExact"] = json!(input_exact);
        if let Some(reason) = &error {
            row["simulationDifference"] = json!(reason);
        }
    }
    let error = mismatch.or(error);
    let exact = error.is_none();
    row["position"] = json!(position + 1);
    row["exact"] = json!(exact);
    row["expectedScore"] = json!(p.score);
    row["expectedActions"] = json!(p.selections.as_deref().unwrap_or_default());
    row["expectedAttributes"] = json!([p.vocal_score, p.dance_score, p.visual_score]);
    if let Some(reason) = error {
        row["firstDifference"] = Value::from(reason);
    }
    Ok(Row {
        json: row,
        score,
        exact,
        input_exact,
    })
}

fn matches_score(s: &Settlement, expected: &PvpBattleStage) -> bool {
    s.user_battle_score == expected.user_battle_score
        && s.rival_battle_score == expected.rival_battle_score
        && s.user_win_bonus == expected.user_win_bonus
        && s.rival_win_bonus == expected.rival_win_bonus
        && s.user_total_score == expected.user_total_score
        && s.rival_total_score == expected.rival_total_score
        && s.is_win == expected.is_win
}

pub(crate) fn run(ctx: &Context, req: &Request, rules: &PvpRules) -> R<Value> {
    let battle = req.snapshot.battle.as_ref().ok_or("missing battle")?;
    let pairing = req
        .preview
        .as_ref()
        .map(|preview| {
            Pairing::new(
                preview,
                rules,
                req.rival.as_deref().ok_or("missing preview rival slot")?,
            )
        })
        .transpose()?;
    let mut stages = Vec::with_capacity(battle.stages.len());
    let (mut total, mut exact, mut input_exact, mut stage_exact) = (0, 0, 0, 0);
    let mut won = Some(0usize);
    for stage in &rules.stages {
        let saved = battle
            .stages
            .iter()
            .find(|s| s.stage == stage.stage)
            .ok_or("missing battle stage")?;
        if (
            stage.turn,
            stage.vocal,
            stage.dance,
            stage.visual,
            &stage.gimmick_id,
        ) != (
            saved.limit_turn,
            saved.vocal,
            saved.dance,
            saved.visual,
            &saved.gimmick_id,
        ) {
            return Err(format!(
                "stage {} rules differ from the battle",
                stage.stage
            ));
        }
        let side = |players: &[Option<PvpPlayer>],
                    teams: Option<&[PvpTeam]>,
                    label: &str|
         -> R<Vec<Row>> {
            if players.len() > simulation::POSITIONS || players.iter().all(Option::is_none) {
                return Err("invalid battle lineup".into());
            }
            let lineup = teams
                .map(|rows| simulation::team(rows, stage.stage))
                .transpose()?;
            if let Some(team) = lineup {
                for i in 0..simulation::POSITIONS {
                    if team.slots.get(i).is_some_and(Option::is_some)
                        != players.get(i).is_some_and(Option::is_some)
                    {
                        return Err(format!(
                            "stage {} {label} position {} occupancy differs from battle",
                            stage.stage,
                            i + 1
                        ));
                    }
                }
            }
            players
                .par_iter()
                .enumerate()
                .filter_map(|(i, p)| p.as_ref().map(|p| (i, p)))
                .map(|(i, p)| {
                    let slot = lineup.and_then(|team| team.slots[i].as_ref());
                    player(ctx, rules, stage, p, req.mode == "replay", slot, i)
                })
                .collect()
        };
        let (own, rival) = rayon::join(
            || side(&saved.own, pairing.as_ref().map(|x| x.own), "own"),
            || side(&saved.rival, pairing.as_ref().map(|x| x.rival), "rival"),
        );
        let (own, rival) = (own?, rival?);
        total += own.len() + rival.len();
        exact += own.iter().chain(&rival).filter(|r| r.exact).count();
        input_exact += own.iter().chain(&rival).filter(|r| r.input_exact).count();
        let scores = |rows: &[Row]| rows.iter().map(|r| r.score).collect::<Option<Vec<_>>>();
        let settlement = scores(&own)
            .zip(scores(&rival))
            .map(|(a, b)| battle::settle(&a, &b, rules.exam_battle_first_rank_bonus_permil))
            .transpose()?;
        let is_win = settlement.as_ref().map(|row| row.is_win);
        won = won.zip(is_win).map(|(count, win)| count + win as usize);
        let matches = settlement
            .as_ref()
            .is_some_and(|row| matches_score(row, saved));
        stage_exact += matches as usize;
        let mut row = json!({"stage":stage.stage,"expectedWin":saved.is_win,"isWin":is_win,
            "exact":matches,"settlement":settlement,"expectedTotals":[saved.user_total_score,saved.rival_total_score]});
        row["own"] = Value::Array(own.into_iter().map(|r| r.json).collect());
        row["rival"] = Value::Array(rival.into_iter().map(|r| r.json).collect());
        stages.push(row);
    }
    let is_win = won
        .map(|n| battle::series_win(n, stages.len()))
        .transpose()?;
    let aligned = total == exact && stage_exact == stages.len() && is_win == Some(battle.is_win);
    let mut out = json!({"total":total,"exact":exact,"stageExact":stage_exact,"aligned":aligned,
        "isWin":is_win,"expectedWin":battle.is_win});
    out["stages"] = Value::Array(stages);
    if pairing.is_some() {
        out["inputExact"] = json!(input_exact);
        out["slot"] = json!(req.rival);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn equal_total_is_not_decision_or_attribute_parity() {
        let mut p = PvpPlayer {
            selections: Some(vec![1]),
            score: 12,
            vocal_score: 12,
            ..Default::default()
        };
        let actual = ActorResult {
            turns: vec![Decision {
                action: 2,
                turn: 1,
                hand: vec!["a".into(), "b".into(), "c".into()],
                card_id: "c".into(),
                score: 12,
                searched_nodes: 3,
                evaluation: Some(12),
            }],
            score: 12,
            dance_score: 12,
            ..Default::default()
        };
        assert!(difference(&p, &actual).unwrap().contains("第 1 条"));
        p.selections = Some(vec![2]);
        assert!(difference(&p, &actual).unwrap().contains("Vo"));
    }
}
