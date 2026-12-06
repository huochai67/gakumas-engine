use crate::*;
use std::collections::HashMap;
use std::fmt::Write as _;

pub(crate) fn enum_name(value: &Cell) -> &str {
    let value = s(value);
    value
        .split_once('_')
        .filter(|(p, _)| p.ends_with("Type") && p.bytes().all(|c| c.is_ascii_alphabetic()))
        .map_or(value, |(_, v)| v)
}

#[derive(Debug, Default, Clone)]
pub struct SelectionTables {
    pub(crate) weights: HashMap<i32, HashMap<String, [i32; 3]>>,
    pub(crate) triggers: HashMap<String, f32>,
    pub(crate) fixed: HashMap<i32, HashMap<String, i32>>,
}

impl SelectionTables {
    pub(crate) fn load(master: &Master) -> Self {
        let mut out = Self::default();
        for row in master.table("ProduceExamAutoCardSelectEvaluation") {
            if enum_name(&row["type"]) != "AutoPlay" {
                continue;
            }
            let weights = out
                .weights
                .entry(n(&row["remainingTerm"]))
                .or_default()
                .entry(enum_name(&row["examEffectType"]).to_owned())
                .or_insert([1; 3]);
            match enum_name(&row["evaluationType"]) {
                "LessonCoefficient" => weights[0] = n(&row["evaluation"]),
                "FullPowerPointCoefficient" => weights[1] = n(&row["evaluation"]),
                "FullPowerPointValue2Coefficient" => weights[2] = n(&row["evaluation"]),
                _ => (),
            }
        }
        for row in master.table("ProduceExamAutoTriggerEvaluation") {
            if enum_name(&row["type"]) == "AutoPlay" {
                out.triggers.insert(
                    s(&row["examStatusEnchantProduceExamTriggerId"]).to_owned(),
                    (f64::from(n(&row["coefficientPermil"])) / 1000.0) as f32,
                );
            }
        }
        for row in master.table("ProduceExamAutoPlayProduceCardEvaluation") {
            if enum_name(&row["type"]) == "AutoPlay" {
                out.fixed
                    .entry(n(&row["remainingTerm"]))
                    .or_default()
                    .insert(s(&row["produceCardId"]).to_owned(), n(&row["evaluation"]));
            }
        }
        out
    }
}

impl Engine {
    /// Native card-selection evaluation, not the card-play forecast. Per-effect contributions
    /// are rounded to single precision; the weighted sum uses doubles and truncates only once.
    pub fn evaluate_card_select(&self, c: C) -> R<f64> {
        let master = &self.master;
        let tables = master
            .selection
            .get_or_init(|| SelectionTables::load(master));
        let divisor =
            if self.config.select_plan_three && self.config.settings.auto_play_enable_version < 2 {
                1
            } else {
                2
            };
        let term = (self.limit_turn - self.turn) / divisor + 1;
        let effect_type = self.config.select_effect_type.as_ref();
        let weights = [term, -1]
            .iter()
            .find_map(|t| tables.weights.get(t)?.get(effect_type))
            .copied()
            .unwrap_or([1; 3]);
        let id = self.card(c).id();
        if let Some(&fixed) = tables.fixed.get(&term).and_then(|rows| rows.get(id)) {
            if fixed < 0 {
                return Ok(f64::from(fixed));
            }
        }
        let up = self.card(c).upgrade_count();
        let row = master.card(id, up);
        let resolved = master.card_effects(id, up);
        if row.is_null() || resolved.is_null() || !arr(&resolved["unresolved"]).is_empty() {
            return Err(format!(
                "Cannot evaluate native card selection for {id}: unresolved play effects"
            ));
        }
        let custom = self.custom_operands(c)?;
        let card = self.card(c);
        if b(&custom["ambiguous"]) {
            return Err(format!(
                "Cannot evaluate native card selection for {}: ambiguous customization",
                card.id()
            ));
        }
        let modifiers = arr(&custom["modifiers"]);
        let intrinsic_applied = card.custom_lesson_key().is_some_and(|old| {
            let mut key = String::new();
            for m in modifiers
                .iter()
                .filter(|m| matches!(enum_name(&m["growType"]), "LessonAdd" | "LessonCountAdd"))
            {
                if !key.is_empty() {
                    key.push('|');
                }
                let effect_id = if b(&m["effectId"]) {
                    s(&m["effectId"])
                } else {
                    s(&m["growEffectId"])
                };
                let _ = write!(
                    key,
                    "{}:{}:{}",
                    s(&m["growType"]),
                    n(&m["value"]),
                    effect_id
                );
            }
            key == old
        });
        // Only the row/trigger binding is mutable, so no effect JSON needs cloning.
        let original = || {
            arr(&resolved["effects"])
                .iter()
                .map(|e| (e, e["_produceExamTriggerId"].as_str()))
        };
        let mut edits: Option<Vec<(&Cell, Option<&str>)>> = None;
        let mut play_trigger = s(&row["playProduceExamTriggerId"]);
        let mut value = i64::from(card.lesson_value_add());
        let mut count = i64::from(card.lesson_hit_add());
        let mut points = 0;
        for (i, m) in modifiers.iter().chain(card.added_grows()).enumerate() {
            let v = i64::from(n(&m["value"]));
            match enum_name(&m["growType"]) {
                "LessonAdd" if i >= modifiers.len() || !intrinsic_applied => value += v,
                "LessonReduce" => value -= v,
                "LessonCountAdd" if i >= modifiers.len() || !intrinsic_applied => count += v,
                "LessonCountReduce" => count -= v,
                "FullPowerPointAdd" => points += v,
                "FullPowerPointReduce" => points -= v,
                "PlayTriggerChange" => play_trigger = s(&m["triggerId"]),
                "PlayEffectTriggerChange" => {
                    for (_, trigger) in edits.get_or_insert_with(|| original().collect()) {
                        if trigger.is_some()
                            && arr(&m["targetTriggerIds"])
                                .iter()
                                .any(|t| t.as_str() == *trigger)
                        {
                            *trigger = Some(s(&m["triggerId"]));
                        }
                    }
                }
                "EffectChange" => {
                    for (effect, _) in edits.get_or_insert_with(|| original().collect()) {
                        if arr(&m["targetEffectIds"]).contains(&effect["id"]) {
                            let id = s(&m["effectId"]);
                            *effect = master.effect(id);
                            if effect.is_null() {
                                return Err(format!("Missing selection effect {id}"));
                            }
                        }
                    }
                }
                "EffectAdd" => {
                    let id = s(&m["effectId"]);
                    let effect = master.effect(id);
                    if effect.is_null() {
                        return Err(format!("Missing selection effect {id}"));
                    }
                    edits
                        .get_or_insert_with(|| original().collect())
                        .push((effect, effect["_produceExamTriggerId"].as_str()));
                }
                _ => (),
            }
        }
        let play_coefficient = tables.triggers.get(play_trigger).copied().unwrap_or(1.0);
        let mut sums = [0.0_f64; 3];
        let keep = if edits.is_none() { usize::MAX } else { 0 };
        for (effect, trigger) in original().take(keep).chain(edits.into_iter().flatten()) {
            let coefficient = trigger
                .and_then(|key| tables.triggers.get(key))
                .copied()
                .unwrap_or(1.0)
                * play_coefficient;
            let ty = enum_name(&effect["effectType"]);
            if ty == "ExamLesson" || ty == "ExamLessonFullPowerPoint" {
                let hits = i64::from(n(&effect["effectCount"])) + count;
                let v = (i64::from(n(&effect["effectValue1"])) + value) as i32;
                sums[0] += f64::from(v.wrapping_mul(hits as i32) as f32 * coefficient);
                if ty == "ExamLessonFullPowerPoint" {
                    let rate = (f64::from(n(&effect["effectValue2"])) / 1000.0) as f32;
                    sums[2] += f64::from(hits as f32 * rate * coefficient);
                }
            } else if ty == "ExamFullPowerPoint" {
                sums[1] += f64::from(
                    (i64::from(n(&effect["effectValue1"])) + points) as f32 * coefficient,
                );
            }
        }
        Ok((sums[1] * f64::from(weights[1])
            + sums[0] * f64::from(weights[0])
            + sums[2] * f64::from(weights[2]))
        .trunc())
    }
}
