//! Reconstruct only *new* memory pairs. An equipped pair already has a native
//! preview and does not need reconstruction.
use crate::model::*;
use engine_core::{b, n, s, Master, R};

pub(super) struct Curve<'a> {
    points: Vec<&'a PvpScorePoint>,
    support: i32,
}

impl<'a> Curve<'a> {
    pub(super) fn new(stage: &'a PvpStage, support: i32) -> R<Self> {
        let mut points: Vec<_> = stage.score_table.iter().collect();
        points.sort_unstable_by_key(|p| p.parameter);
        if points.is_empty()
            || points.windows(2).any(|p| p[0].parameter == p[1].parameter)
            || points.iter().any(|p| {
                p.parameter < 0 || p.vocal_permil < 0 || p.dance_permil < 0 || p.visual_permil < 0
            })
        {
            return Err(format!("invalid score table for stage {}", stage.stage));
        }
        match (stage.penalty_min_permil, stage.penalty_max_permil) {
            (None, None) => {}
            (Some(min), Some(max)) if (0..=1000).contains(&max) && (0..=max).contains(&min) => {}
            _ => return Err(format!("invalid penalty range for stage {}", stage.stage)),
        }
        Ok(Self { points, support })
    }

    fn bonus(&self, stat: i32, multiplier: i32, axis: fn(&PvpScorePoint) -> i32) -> R<i32> {
        // At a breakpoint the next segment starts at delta zero. Above the
        // highest breakpoint the native calculator saturates, not extrapolates.
        let index = self.points.partition_point(|p| p.parameter <= stat);
        let (start, value) = if index == 0 {
            (0, 0)
        } else {
            let lo = self.points[index - 1];
            (lo.parameter, axis(lo))
        };
        let mut permil = i64::from(value);
        if let Some(hi) = self.points.get(index) {
            let slope = f64::from(axis(hi) - value) / f64::from(hi.parameter - start);
            permil += (slope * f64::from(stat - start)).ceil() as i64;
        }
        // Penalty applies to all axes before rounding the preview UP to
        // tens. battle::prepare does the separate final in-battle rounding.
        let base = (1000 + permil * i64::from(multiplier) / 1000 + 9) / 10 * 10;
        let preview = base
            .checked_mul(10_000 + i64::from(self.support))
            .ok_or("contest support bonus overflow")?
            / 10_000;
        i32::try_from(preview).map_err(|_| "contest preview bonus overflow".into())
    }
}

fn multiplier(stage: &PvpStage, stats: [i32; 3]) -> Option<i32> {
    let mut result = 1000;
    for (stat, threshold) in stats
        .into_iter()
        .zip([stage.vocal, stage.dance, stage.visual])
    {
        if stat < threshold {
            // Old snapshots lacking the penalty settings remain usable for
            // unpenalized candidates only. Preserve native truncation order.
            let min = f64::from(stage.penalty_min_permil?) / 1000.0;
            let max = f64::from(stage.penalty_max_permil?) / 1000.0;
            let slope = (max - min) / f64::from(threshold);
            result -= ((slope * f64::from(threshold - stat) + min) * 1000.0) as i32;
        }
    }
    Some(result)
}

fn resolve_cards(
    main: &PvpMemory,
    sub: Option<&PvpMemory>,
    conversions: &[PvpConversion],
    restricted: impl Fn(&PvpMemoryCard) -> R<bool>,
) -> R<Vec<PvpMemoryCard>> {
    let mut cards: Vec<&PvpMemoryCard> =
        Vec::with_capacity(main.cards.len() + sub.map_or(0, |m| m.cards.len()));
    for card in main
        .cards
        .iter()
        .chain(sub.into_iter().flat_map(|m| &m.cards))
    {
        let form = &card.form;
        // Existing post-conversion cards are already present under their own
        // IDs. A disabled pre-conversion form is removed, not relabelled.
        if conversions
            .iter()
            .any(|c| c.before_produce_card_id == form.id)
        {
            continue;
        }
        if restricted(form)? {
            if let Some(old) = cards.iter_mut().find(|old| old.id == form.id) {
                // A tied priority keeps the first (main) physical copy and
                // its exact growth branch, even if the other branch differs.
                if (form.upgrade_count, form.customize_count)
                    > (old.upgrade_count, old.customize_count)
                {
                    *old = form;
                }
                continue;
            }
        }
        cards.push(form);
    }
    cards.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(cards.into_iter().cloned().collect())
}

pub(super) fn slot(
    master: &Master,
    stage: &PvpStage,
    curve: &Curve,
    conversions: &[PvpConversion],
    main: &PvpMemory,
    sub: Option<&PvpMemory>,
    effect: &str,
) -> R<Option<PvpSlot>> {
    let stat = |get: fn(&PvpMemory) -> i32| {
        let a = get(main);
        let b = sub.map_or(0, get);
        if a < 0 || b < 0 {
            return Err("negative contest memory stat");
        }
        a.checked_add(b / 5).ok_or("contest memory stat overflow")
    };
    let vocal = stat(|m| m.vocal)?;
    let dance = stat(|m| m.dance)?;
    let visual = stat(|m| m.visual)?;
    let stamina = stat(|m| m.stamina)?;
    let Some(factor) = multiplier(stage, [vocal, dance, visual]) else {
        return Ok(None);
    };
    let vocal_bonus_permil = curve.bonus(vocal, factor, |p| p.vocal_permil)?;
    let dance_bonus_permil = curve.bonus(dance, factor, |p| p.dance_permil)?;
    let visual_bonus_permil = curve.bonus(visual, factor, |p| p.visual_permil)?;
    let memory_cards = resolve_cards(main, sub, conversions, |form| {
        let row = master.card(&form.id, form.upgrade_count);
        if s(&row["id"]) != form.id || n(&row["upgradeCount"]) != form.upgrade_count {
            return Err(format!(
                "unresolved inventory card {} +{}",
                form.id, form.upgrade_count
            ));
        }
        Ok(b(&row["noDeckDuplication"]))
    })?;
    Ok(Some(PvpSlot {
        main: main.clone(),
        sub: sub.cloned(),
        memory_cards,
        // The sub contributes cards and 20% of stats/stamina, not items.
        memory_item_ids: main.item_ids.clone(),
        support_bonus_permyriad: curve.support,
        exam_effect_type: effect.to_owned(),
        vocal,
        dance,
        visual,
        stamina,
        vocal_bonus_permil,
        dance_bonus_permil,
        visual_bonus_permil,
        ..Default::default()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descending_curve_rounds_before_support_and_includes_last_endpoint() {
        let stage = PvpStage {
            score_table: vec![
                PvpScorePoint {
                    parameter: 1500,
                    vocal_permil: 14700,
                    ..Default::default()
                },
                PvpScorePoint {
                    parameter: 900,
                    vocal_permil: 9450,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let curve = Curve::new(&stage, 239).unwrap();
        let bonus = |v| curve.bonus(v, 1000, |p| p.vocal_permil).unwrap();
        assert_eq!(bonus(1141), 12860);
        assert_eq!(bonus(1500), 16075);
        assert_eq!(bonus(1501), 16075);
        assert_eq!(bonus(0), 1023);
    }

    #[test]
    fn a_deficient_axis_penalizes_the_other_two_before_rounding() {
        let mut stage = PvpStage {
            vocal: 400,
            dance: 200,
            visual: 200,
            ..Default::default()
        };
        assert_eq!(multiplier(&stage, [400, 200, 200]), Some(1000));
        assert_eq!(multiplier(&stage, [0, 200, 200]), None);
        stage.penalty_min_permil = Some(100);
        stage.penalty_max_permil = Some(250);
        assert_eq!(multiplier(&stage, [0, 200, 200]), Some(750));
        assert_eq!(multiplier(&stage, [0, 0, 200]), Some(500));
    }

    #[test]
    fn keeps_physical_growths_and_unrestricted_duplicates_without_inventing_conversions() {
        let card = |id: &str, up, count, branch: &str| PvpCard {
            form: PvpMemoryCard {
                id: id.into(),
                upgrade_count: up,
                customize_count: count,
                customize_grow_effect_ids: vec![branch.into()],
            },
            ..Default::default()
        };
        let main = PvpMemory {
            cards: vec![
                card("tied", 1, 1, "main"),
                card("free", 0, 0, "a"),
                card("old", 1, 0, "gone"),
                card("better", 1, 0, "unmodified"),
            ],
            ..Default::default()
        };
        let sub = PvpMemory {
            cards: vec![
                card("tied", 1, 1, "other"),
                card("free", 1, 0, "b"),
                card("better", 1, 2, "modified"),
            ],
            ..Default::default()
        };
        let conversions = [PvpConversion {
            before_produce_card_id: "old".into(),
            after_produce_card_id: "new".into(),
        }];
        let resolved = resolve_cards(
            &main,
            Some(&sub),
            &conversions,
            |form| Ok(form.id != "free"),
        )
        .unwrap();
        let branches: Vec<_> = resolved
            .iter()
            .map(|card| card.customize_grow_effect_ids[0].as_str())
            .collect();
        assert_eq!(branches, ["modified", "a", "b", "main"]);
    }
}
