//! Validate master rules and compile per-profile, per-term lookup tables once.
use super::features::{Feature, ALL, N};
use crate::selection::enum_name;
use crate::{n, s, Cell, Master, R};
use std::collections::HashMap;

#[derive(Clone, Copy, Default)]
pub(super) struct Weight {
    pub(super) base: i32,
    pub(super) enchant: f32,
}
impl Weight {
    fn read(row: &Cell) -> Self {
        let base = n(&row["evaluation"]);
        let coefficient = (n(&row["examStatusEnchantCoefficientPermil"]) as f64 / 1000.0) as f32;
        Self {
            base,
            enchant: base as f32 * coefficient,
        }
    }
}

pub(super) struct Term {
    pub(super) weights: [Weight; N],
    pub(super) grows: Vec<Weight>,
    present: u64,
}
impl Default for Term {
    fn default() -> Self {
        Self {
            weights: [Weight::default(); N],
            grows: Vec::new(),
            present: 0,
        }
    }
}

#[derive(Default)]
pub(super) struct Profile {
    pub(super) terms: HashMap<i32, Term>,
}

#[derive(Default)]
pub(super) struct Tables {
    pub(super) profiles: HashMap<String, Profile>,
    pub(super) played: HashMap<i32, HashMap<String, i32>>,
    pub(super) triggers: HashMap<u16, (f32, i32)>,
    pub(super) grow_types: Vec<Grow>,
}

pub(super) struct Grow {
    pub(super) kind: usize,
    pub(super) amount: i32,
    pub(super) effect: usize,
    pub(super) value: i32,
}

// Only physical grants use GetPositiveEffectType. The raw index is retained
// for DifferenceData. Some evaluated types have no granting card in a given
// pack, so membership must not be inferred from ProduceCardGrowEffect alone.
fn positive_grow(key: &str) -> R<(&str, i32)> {
    let positive = match key {
        "CostAdd" | "CostReduce" => "CostReduce",
        "CostBuffAdd" | "CostBuffReduce" => "CostBuffReduce",
        "CostPenetrateAdd" | "CostPenetrateReduce" => "CostPenetrateReduce",
        "CostReviewAdd" | "CostReviewReduce" => "CostReviewReduce",
        "CostLessonBuffAdd" | "CostLessonBuffReduce" => "CostLessonBuffReduce",
        "CostAggressiveAdd" | "CostAggressiveReduce" => "CostAggressiveReduce",
        "CostParameterBuffAdd" | "CostParameterBuffReduce" => "CostParameterBuffReduce",
        "CostParameterBuffMultiplePerTurnAdd" | "CostParameterBuffMultiplePerTurnReduce" => {
            "CostParameterBuffMultiplePerTurnReduce"
        }
        "CostFullPowerPointAdd" | "CostFullPowerPointReduce" => "CostFullPowerPointReduce",
        "LessonReduce" | "LessonAdd" => "LessonAdd",
        "LessonCountReduce" | "LessonCountAdd" => "LessonCountAdd",
        "BlockReduce" | "BlockAdd" => "BlockAdd",
        "FullPowerPointReduce" | "FullPowerPointAdd" => "FullPowerPointAdd",
        "ParameterBuffTurnReduce" | "ParameterBuffTurnAdd" => "ParameterBuffTurnAdd",
        "LessonBuffReduce" | "LessonBuffAdd" => "LessonBuffAdd",
        "ReviewReduce" | "ReviewAdd" => "ReviewAdd",
        "AggressiveReduce" | "AggressiveAdd" => "AggressiveAdd",
        "CardDrawReduce" | "CardDrawAdd" => "CardDrawAdd",
        "StaminaConsumptionDownTurnReduce" | "StaminaConsumptionDownTurnAdd" => {
            "StaminaConsumptionDownTurnAdd"
        }
        "StaminaConsumptionAddTurnReduce" | "StaminaConsumptionAddTurnAdd" => {
            "StaminaConsumptionAddTurnAdd"
        }
        "ParameterBuffMultiplePerTurnReduce" | "ParameterBuffMultiplePerTurnAdd" => {
            "ParameterBuffMultiplePerTurnAdd"
        }
        "LessonDependBlockAdd"
        | "LessonDependExamCardPlayAggressiveAdd"
        | "LessonDependExamReviewAdd"
        | "EffectAdd"
        | "EffectChange"
        | "EffectDelete"
        | "MoveEffectChange"
        | "PlayTriggerChange"
        | "PlayEffectTriggerChange"
        | "PlayMovePositionTypeChange"
        | "InitialAdd"
        | "CardStatusEnchantChange" => key,
        _ => return Err(format!("unsupported auto grow evaluation {key}")),
    };
    Ok((positive, if positive == key { 1 } else { -1 }))
}

fn auto<'a>(master: &'a Master, table: &str) -> impl Iterator<Item = &'a Cell> {
    master
        .table(table)
        .iter()
        .filter(|row| enum_name(&row["type"]) == "AutoPlay")
}

impl Tables {
    pub(super) fn load(master: &Master) -> R<Self> {
        const RESOURCE: &str = "ProduceExamAutoResourceEvaluation";
        if !master.has_table(RESOURCE) {
            return Err(format!(
                "missing {RESOURCE}; sync master with the current bridge"
            ));
        }
        if auto(master, RESOURCE).next().is_some() {
            return Err(
                "this master has additional resource-conditioned auto evaluation rules".into(),
            );
        }
        // SelectionTables is also used by non-native clients. Keep their
        // policy unchanged, but never forecast using an unknown coefficient.
        let mut selection = std::collections::HashSet::new();
        for row in auto(master, "ProduceExamAutoCardSelectEvaluation") {
            let key = enum_name(&row["evaluationType"]);
            match key {
                "LessonCoefficient"
                | "FullPowerPointCoefficient"
                | "FullPowerPointValue2Coefficient" => {}
                _ => return Err(format!("unsupported auto card selection evaluation {key}")),
            }
            let profile = enum_name(&row["examEffectType"]);
            let index = n(&row["remainingTerm"]);
            if !selection.insert((profile, index, key)) {
                return Err(format!(
                    "duplicate auto card selection {profile}, term {index}: {key}"
                ));
            }
        }
        let mut tables = Self::default();
        for row in auto(master, "ProduceExamAutoEvaluation") {
            let key = enum_name(&row["evaluationType"]);
            let (bit, feature) = Feature::parse(key, row)?;
            let profile = enum_name(&row["examEffectType"]);
            let index = n(&row["remainingTerm"]);
            if profile.is_empty() || (index != -1 && index <= 0) {
                return Err(format!(
                    "invalid auto evaluation profile {profile}, term {index}"
                ));
            }
            if !tables.profiles.contains_key(profile) {
                tables
                    .profiles
                    .insert(profile.to_owned(), Profile::default());
            }
            let terms = &mut tables.profiles.get_mut(profile).unwrap().terms;
            let term = terms.entry(index).or_default();
            if term.present & bit != 0 {
                return Err(format!(
                    "duplicate auto evaluation {profile}, term {index}: {key}"
                ));
            }
            term.present |= bit;
            if let Some(feature) = feature {
                term.weights[feature as usize] = Weight::read(row);
            }
        }
        if tables.profiles.is_empty()
            || auto(master, "ProduceExamAutoGrowEffectEvaluation")
                .next()
                .is_none()
        {
            return Err(
                "missing native auto evaluation tables; sync master with the current bridge".into(),
            );
        }
        for (profile, rules) in &tables.profiles {
            for (index, term) in &rules.terms {
                if term.present != ALL {
                    return Err(format!(
                        "incomplete auto evaluation {profile}, term {index}"
                    ));
                }
            }
        }
        tables.load_grows(master)?;
        for row in auto(master, "ProduceExamAutoPlayProduceCardEvaluation") {
            let card = s(&row["produceCardId"]);
            let index = n(&row["remainingTerm"]);
            let fixed = tables.played.entry(index).or_default();
            if card.is_empty()
                || fixed
                    .insert(card.to_owned(), n(&row["evaluation"]))
                    .is_some()
            {
                return Err(format!(
                    "invalid or duplicate auto card rule {card}, term {index}"
                ));
            }
        }
        for row in auto(master, "ProduceExamAutoTriggerEvaluation") {
            let id = s(&row["examStatusEnchantProduceExamTriggerId"]);
            if id.is_empty() {
                return Err("missing auto trigger identifier".into());
            }
            let Some(index) = master.trigger_index(id) else {
                // No registered effect can activate this trigger in this pack.
                continue;
            };
            let index = u16::try_from(index)
                .map_err(|_| format!("auto trigger index out of range: {id}"))?;
            let rule = (
                (n(&row["coefficientPermil"]) as f64 / 1000.0) as f32,
                n(&row["count"]),
            );
            if tables.triggers.insert(index, rule).is_some() {
                return Err(format!("duplicate auto trigger rule {id}"));
            }
        }
        Ok(tables)
    }

    fn load_grows(&mut self, master: &Master) -> R<()> {
        let mut kinds = HashMap::new();
        self.grow_types.reserve(master.fast().grow_id_strs.len());
        for id in &master.fast().grow_id_strs {
            let row = master.grow(id);
            let raw = enum_name(&row["effectType"]);
            let raw = if raw.is_empty() {
                enum_name(&row["growType"])
            } else {
                raw
            };
            let (positive, sign) = positive_grow(raw)?;
            let next = kinds.len();
            let kind = *kinds.entry(positive).or_insert(next);
            let effect = if sign < 0 {
                let next = kinds.len();
                *kinds.entry(raw).or_insert(next)
            } else {
                kind
            };
            // Non-numeric grants (e.g. an effect change) have a zero Value
            // but still contribute one entry to the card's grow list.
            let value = n(&row["value"]);
            let amount = sign * value.max(1);
            self.grow_types.push(Grow {
                kind,
                amount,
                effect,
                value,
            });
        }
        for profile in self.profiles.values_mut() {
            for term in profile.terms.values_mut() {
                term.grows.resize(kinds.len(), Weight::default());
            }
        }
        let mut seen = std::collections::HashSet::new();
        for row in auto(master, "ProduceExamAutoGrowEffectEvaluation") {
            let profile = enum_name(&row["examEffectType"]);
            let index = n(&row["remainingTerm"]);
            let term = self
                .profiles
                .get_mut(profile)
                .and_then(|p| p.terms.get_mut(&index))
                .ok_or_else(|| format!("missing auto grow profile {profile}, term {index}"))?;
            let key = enum_name(&row["growEffectType"]);
            positive_grow(key)?;
            if !seen.insert((profile, index, key)) {
                return Err(format!(
                    "duplicate auto grow evaluation {profile}, term {index}: {key}"
                ));
            }
            if let Some(&kind) = kinds.get(key) {
                term.grows[kind] = Weight::read(row);
            }
        }
        Ok(())
    }

    pub(super) fn profile(&self, effect: &str) -> R<&Profile> {
        self.profiles
            .get(effect)
            .ok_or_else(|| format!("missing native auto profile {effect}"))
    }
}
