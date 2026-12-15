use crate::Context;
use engine_core::{arr, b, data, n, s, tail, Cell, Master, R};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// A capacity estimate from the visible itinerary, not a promise about a
/// future menu. Mutually exclusive options on a day count only once.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Day {
    Lesson,
    SpLesson,
    Event,
    Shop,
    Midterm,
}

impl Day {
    pub(crate) fn slots(self) -> usize {
        match self {
            Self::SpLesson => 2,
            Self::Lesson | Self::Event | Self::Shop => 1,
            Self::Midterm => 0,
        }
    }
}

const REMOVE: &str = "e_effect-exam_card_move-p_card_search-deck_all-starter-lost-all-0_0";
const COUNT: &str = "p_card_search-r-sr-ssr-legend-deck_all";

pub(crate) fn project(master: &Master, ctx: &mut Context) -> R<()> {
    match ctx.produce_id.as_str() {
        "produce-004" | "produce-005" | "produce-007" | "produce-008" => {
            // Free deletions are applied to starter skills only, not N-rarity trouble.
            ctx.deck.retain(|c| {
                s(&master.card(s(&c["id"]), n(&c["upgradeCount"]))["searchTag"]) != "starter"
            });
        }
        "produce-006" => {
            // Keep the physical starters. After the midterm the real item owns
            // both removal and its secondary bonus. Before it, project only
            // the common 21 R+ condition, evaluated on EACH completed deck.
            let pending = ctx.future.iter().any(|d| matches!(d, Day::Midterm));
            let equipped = arr(&ctx.exam["items"]).iter().any(|item| {
                let has_move = |id: &str| {
                    arr(&master.enchant(id)["produceExamEffectIds"])
                        .iter()
                        .any(|e| s(e) == REMOVE)
                };
                if let Some(effects) = item["effects"].as_array() {
                    effects.iter().any(|e| has_move(s(&e["id"])))
                } else {
                    let id = item.as_str().unwrap_or_else(|| s(&item["id"]));
                    master
                        .item_effects(id)
                        .iter()
                        .any(|e| has_move(s(&e["produceExamStatusEnchantId"])))
                }
            });
            if pending && !equipped {
                if master.effect(REMOVE).is_null() || master.search(COUNT).is_null() {
                    return Err("missing Legend starter removal rules".into());
                }
                if ctx.exam.get("turnGimmicks").is_none() {
                    ctx.exam["turnGimmicks"] = data!([]);
                }
                ctx.exam["turnGimmicks"]
                    .as_array_mut()
                    .ok_or("invalid turnGimmicks")?
                    .push(data!({
                        "when":"turnStart", "turn":1, "once":true,
                        "condition":{"kind":"CardSearchCountUp","searchId":COUNT,"value":21},
                        "actions":[{"op":"effect","id":REMOVE}]
                    }));
            }
        }
        id => return Err(format!("unsupported final scenario {id}")),
    }
    Ok(())
}

pub(crate) struct Ticket {
    pub forms: [Cell; 2],
    pub unique: bool,
}

/// Eligibility is for future physical rewards only. In-exam creation (e.g.
/// special green juice) uses its own native pool and never sees this filter.
pub(crate) fn lottery(master: &Master, ctx: &Context) -> R<Vec<Ticket>> {
    let plan = s(&ctx.exam["planType"]);
    if !matches!(plan, "Plan1" | "Plan2" | "Plan3") || ctx.producer_level == 0 {
        return Err("expected a known plan and a positive producer level".into());
    }
    let all = master.row("ProduceCardPool", "p_random_pool-all-upgrade_1");
    let mut ids = HashSet::new();
    let mut pool = Vec::new();
    for entry in arr(&all["produceCardRatios"]) {
        let id = entry["id"]
            .as_str()
            .or_else(|| entry["produceCardId"].as_str())
            .ok_or("missing lottery card ID")?;
        let form = master.card(id, 0);
        if form.is_null() {
            return Err(format!("unknown lottery card {id}"));
        }
        let family = tail(s(&form["planType"]));
        if (family != "Common" && family != plan)
            || ctx.blocked.contains(id)
            || form["unlockProducerLevel"].as_u64().unwrap_or(0) > u64::from(ctx.producer_level)
            || !ids.insert(id)
        {
            continue;
        }
        if n(&master.card(id, 1)["upgradeCount"]) != 1 {
            return Err(format!("missing upgraded lottery form {id}"));
        }
        pool.push(Ticket {
            forms: [0, 1].map(|up| data!({"id":id,"upgradeCount":up})),
            unique: b(&form["noDeckDuplication"]),
        });
    }
    if pool.is_empty() {
        return Err(format!("no eligible reward cards for {plan}"));
    }
    Ok(pool)
}
