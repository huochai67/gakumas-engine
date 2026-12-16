//! A sample is one complete series, not three independent win probabilities.
//! Only the per-actor exams are independent; the first-place bonus is not.
use crate::{battle, model::*, optimize, Context};
use engine_core::R;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{hash_map::Entry, HashMap, HashSet};

// PvpRateUnitSlotUnlock has at most three positions per stage. A locked or
// vacant position must not renumber the random streams of its neighbours.
pub(crate) const POSITIONS: usize = 3;
pub(crate) type Team = [Option<usize>; POSITIONS];

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Role {
    stage: i32,
    position: usize,
    rival: bool,
}

impl Role {
    fn seed(self, root: u32, sample: usize) -> u32 {
        // A keyed permutation of 31-bit counters. Keeping the low 5 bits for
        // role guarantees distinct seeds even for two identical actors. No
        // rival ID in the key: comparison uses common random numbers.
        let role = (self.stage as u32 - 1) * 8 + self.position as u32 * 2 + self.rival as u32;
        const MASK: u32 = i32::MAX as u32;
        let counter = (sample as u32) << 5 | role;
        // Xorshift has an absorbing zero state. Start in 1..=MASK; both
        // xor-shifts and odd multiplies modulo 2^31 permute that set.
        let mut x = ((u64::from(counter) + u64::from(root)) % u64::from(MASK)) as u32 + 1;
        x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d) & MASK;
        // Consecutive root seeds should not simply shift every actor to the
        // next seat's stream.
        let key = (0x846c_a68b ^ root.rotate_left(9).wrapping_mul(0x9e37_79b9)) | 1;
        x = (x ^ (x >> 15)).wrapping_mul(key) & MASK;
        x ^ (x >> 16)
    }
}

/// Flipping bit 22 offsets the counters by ±2^22, beyond the 2^21-word
/// sample range. After rotate_left(9) only key bit 31 changes, discarded
/// by MASK. This keeps both streams disjoint without remapping user seeds.
pub(crate) fn search_seed(root: u32) -> u32 {
    root ^ (1 << 22)
}

pub(crate) fn team(teams: &[PvpTeam], stage: i32) -> R<&PvpTeam> {
    let mut matching = teams.iter().filter(|t| t.stage == stage);
    let found = matching
        .next()
        .ok_or_else(|| format!("missing stage {stage} lineup"))?;
    if matching.next().is_some() {
        return Err(format!("duplicate stage {stage} lineup"));
    }
    Ok(found)
}

#[derive(Clone, Copy)]
pub(crate) struct Selection<'a> {
    pub main: &'a PvpMemory,
    pub sub: Option<&'a PvpMemory>,
}

impl Selection<'_> {
    pub fn valid_for(self, stage: &PvpStage) -> bool {
        let main = self.main;
        !main.idol_card_id.is_empty()
            && !main.character_id.is_empty()
            && matches!(main.plan_type.as_str(), "Plan1" | "Plan2" | "Plan3")
            && (stage.plan_type == "Common" || stage.plan_type == main.plan_type)
            && self.sub.is_none_or(|sub| {
                !sub.idol_card_id.is_empty()
                    && sub.character_id == main.character_id
                    && sub.plan_type == main.plan_type
                    && (main.memory_id.is_empty() || main.memory_id != sub.memory_id)
            })
    }

    pub fn conflicts(self, other: Self, same_stage: bool, allow_same_character: bool) -> bool {
        // Idol card uniqueness concerns mains. A sub can be another physical
        // memory of the same card. Anonymous IDs are not evidence of reuse.
        let reused = |m: &PvpMemory| {
            !m.memory_id.is_empty()
                && (m.memory_id == other.main.memory_id
                    || other.sub.is_some_and(|s| m.memory_id == s.memory_id))
        };
        self.main.idol_card_id == other.main.idol_card_id
            || ((same_stage || !allow_same_character)
                && self.main.character_id == other.main.character_id)
            || reused(self.main)
            || self.sub.is_some_and(reused)
    }
}

pub(crate) fn validate(
    rules: &PvpRules,
    teams: &[PvpTeam],
    rival: bool,
    allow_same_character: bool,
) -> R<()> {
    if rules.stages.is_empty() || teams.len() != rules.stages.len() {
        return Err("lineup does not match the contest stages".into());
    }
    // The account's cross-stage permission and unlocked count are not
    // properties of its opponent. The physical limits still apply to both.
    let mut occupied = [[None; POSITIONS]; 3];
    for (i, stage) in rules.stages.iter().enumerate() {
        if !(1..=3).contains(&stage.stage)
            || (!rival && !(1..=POSITIONS as i32).contains(&stage.unlocked_slots))
            || rules.stages[..i].iter().any(|s| s.stage == stage.stage)
        {
            return Err(format!(
                "invalid stage or slot count for stage {}",
                stage.stage
            ));
        }
        let members = team(teams, stage.stage)?;
        if members.slots.iter().all(Option::is_none) {
            return Err(format!("empty lineup for stage {}", stage.stage));
        }
        for (position, slot) in members.slots.iter().enumerate() {
            let Some(slot) = slot else { continue };
            if position >= POSITIONS || (!rival && position >= stage.unlocked_slots as usize) {
                return Err(format!("stage {} has an occupied locked slot", stage.stage));
            }
            if rival && slot.conversions.is_none() {
                return Err(format!(
                    "missing rival conversions for stage {}",
                    stage.stage
                ));
            }
            let selection = Selection {
                main: &slot.main,
                sub: slot.sub.as_ref(),
            };
            if !selection.valid_for(stage)
                || occupied[..=i].iter().enumerate().any(|(k, row)| {
                    row.iter().flatten().any(|&other| {
                        selection.conflicts(other, i == k, rival || allow_same_character)
                    })
                })
            {
                return Err(format!(
                    "invalid {} memory selection at stage {}, slot {}",
                    if rival { "rival" } else { "own" },
                    stage.stage,
                    position + 1
                ));
            }
            occupied[i][position] = Some(selection);
        }
    }
    Ok(())
}

fn play_side(
    ctx: &Context,
    rules: &PvpRules,
    stage: &PvpStage,
    teams: &[PvpTeam],
    rival: bool,
    seed: u32,
) -> R<Vec<ActorResult>> {
    let mut results = Vec::new();
    for (position, slot) in team(teams, stage.stage)?.slots.iter().enumerate() {
        let Some(slot) = slot else { continue };
        ctx.check()?;
        let actor = battle::prepare(rules, stage, slot)?;
        let role = Role {
            stage: stage.stage,
            position,
            rival,
        };
        results.push(battle::play(
            ctx,
            rules,
            stage,
            &actor,
            role.seed(seed, 0),
            true,
        )?);
    }
    Ok(results)
}

#[derive(Serialize)]
struct PlayedStage {
    stage: i32,
    #[serde(flatten)]
    settlement: Settlement,
    own: Vec<ActorResult>,
    rival: Vec<ActorResult>,
}

fn play(
    ctx: &Context,
    rules: &PvpRules,
    own: &PvpUnit,
    rival: &[PvpTeam],
    slot: &str,
    seed: u32,
) -> R<Value> {
    let mut stages = Vec::with_capacity(rules.stages.len());
    let mut won = 0;
    for stage in &rules.stages {
        let own = play_side(ctx, rules, stage, &own.teams, false, seed)?;
        let rival = play_side(ctx, rules, stage, rival, true, seed)?;
        let settlement = settle(
            own.iter().map(|r| r.score),
            rival.iter().map(|r| r.score),
            rules.exam_battle_first_rank_bonus_permil,
        )?;
        won += settlement.is_win as usize;
        stages.push(PlayedStage {
            stage: stage.stage,
            settlement,
            own,
            rival,
        });
    }
    let is_win = battle::series_win(won, stages.len())?;
    Ok(json!({"seed":seed, "slot":slot, "isWin":is_win, "stages":stages}))
}

/// Each sampling round fixes master/AI, rules, root seed and sample count.
/// The effective actor and physical position identify an exam in that round.
pub(crate) struct Samples<'a> {
    ctx: &'a Context<'a>,
    rules: &'a PvpRules,
    seed: u32,
    samples: usize,
    index: HashMap<(Role, Actor), usize>,
    scores: Vec<Vec<i32>>,
}

impl<'a> Samples<'a> {
    pub fn new(ctx: &'a Context<'a>, rules: &'a PvpRules, seed: u32, samples: usize) -> Self {
        Self {
            ctx,
            rules,
            seed,
            samples,
            index: HashMap::new(),
            scores: Vec::new(),
        }
    }

    pub fn column(
        &mut self,
        stage: &PvpStage,
        position: usize,
        rival: bool,
        slot: &PvpSlot,
    ) -> R<usize> {
        let actor = battle::prepare(self.rules, stage, slot)?;
        let role = Role {
            stage: stage.stage,
            position,
            rival,
        };
        let entry = match self.index.entry((role, actor)) {
            Entry::Occupied(found) => return Ok(*found.get()),
            Entry::Vacant(new) => new,
        };
        let scores = battle::sample_scores(
            self.ctx,
            self.rules,
            stage,
            &entry.key().1,
            self.samples,
            |i| role.seed(self.seed, i),
        )?;
        let id = self.scores.len();
        entry.insert(id);
        self.scores.push(scores);
        Ok(id)
    }

    pub fn lineup(&mut self, teams: &[PvpTeam], rival: bool) -> R<Vec<Team>> {
        let rules = self.rules;
        let mut lineup = Vec::with_capacity(rules.stages.len());
        for stage in &rules.stages {
            let mut row = [None; POSITIONS];
            for (position, slot) in team(teams, stage.stage)?.slots.iter().enumerate() {
                if let Some(slot) = slot {
                    row[position] = Some(self.column(stage, position, rival, slot)?);
                }
            }
            lineup.push(row);
        }
        Ok(lineup)
    }

    /// Keep column IDs and the exact prepared actors, never their search
    /// scores. Every finalist (including the baseline) faces the same draws.
    pub fn resample<'b>(
        &mut self,
        teams: impl Iterator<Item = &'b Team>,
        seed: u32,
        samples: usize,
    ) -> R<()> {
        let keep: HashSet<_> = teams.flatten().flatten().copied().collect();
        self.index.retain(|_, id| keep.contains(id));
        self.scores.fill_with(Vec::new);
        self.seed = seed;
        self.samples = samples;
        for ((role, actor), &id) in &self.index {
            self.ctx.check()?;
            let stage = self
                .rules
                .stages
                .iter()
                .find(|s| s.stage == role.stage)
                .expect("sampled stage");
            self.scores[id] =
                battle::sample_scores(self.ctx, self.rules, stage, actor, samples, |i| {
                    role.seed(seed, i)
                })?;
        }
        Ok(())
    }

    pub fn mean(&self, column: usize) -> f64 {
        mean(&self.scores[column])
    }

    pub fn compare(
        &self,
        own: &[Team],
        rival: &[Team],
        observe: impl FnMut(usize, &Settlement),
    ) -> R<Outcome> {
        self.ctx.check()?;
        compare(
            &self.scores,
            own,
            rival,
            self.samples,
            self.rules.exam_battle_first_rank_bonus_permil,
            observe,
        )
    }

    fn estimate(&self, own: &[Team], other: &[Team], rival: &PvpRival) -> R<Value> {
        let samples = self.samples;
        let earned = rival.earned_rate.ok_or("missing rival earnedRate")?;
        let mut stats: Vec<_> = self
            .rules
            .stages
            .iter()
            .map(|_| {
                (
                    0usize,
                    Vec::with_capacity(samples),
                    Vec::with_capacity(samples),
                )
            })
            .collect();
        let outcome = self.compare(own, other, |index, row| {
            let (wins, ours, theirs) = &mut stats[index];
            *wins += row.is_win as usize;
            ours.push(row.user_total_score);
            theirs.push(row.rival_total_score);
        })?;
        let stages: Vec<_> = self
            .rules
            .stages
            .iter()
            .zip(stats)
            .map(|(stage, (wins, own, rival))| {
                json!({"stage":stage.stage, "winRate":wins as f64 / samples as f64,
                   "own":distribution(own), "rival":distribution(rival)})
            })
            .collect();
        let rate = outcome.wins as f64 / samples as f64;
        Ok(
            json!({"slot":rival.slot, "name":rival.name, "power":rival.power, "earnedRate":earned,
            "winRate":rate, "expectedPoints":rate * f64::from(earned), "wins":outcome.wins, "stages":stages}),
        )
    }
}

fn mean(scores: &[i32]) -> f64 {
    scores.iter().map(|&s| i64::from(s)).sum::<i64>() as f64 / scores.len() as f64
}

fn distribution(mut scores: Vec<i32>) -> Value {
    scores.sort_unstable();
    // Empirical inverse CDF (nearest rank), including the single-sample case.
    let quantile = |p: usize| scores[(p * scores.len()).div_ceil(100) - 1];
    json!({"mean":mean(&scores), "p10":quantile(10), "p50":quantile(50), "p90":quantile(90)})
}

fn settle(
    own: impl Iterator<Item = i32>,
    rival: impl Iterator<Item = i32>,
    bonus: i32,
) -> R<Settlement> {
    fn pack(values: impl Iterator<Item = i32>) -> ([i32; POSITIONS], usize) {
        let mut row = [0; POSITIONS];
        let mut count = 0;
        for value in values {
            row[count] = value;
            count += 1;
        }
        (row, count)
    }
    let (own, n) = pack(own);
    let (rival, m) = pack(rival);
    battle::settle(&own[..n], &rival[..m], bonus)
}

/// The optimizer breaks ties by stages won and then aggregate score margin,
/// never trading a series win for either secondary metric.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Outcome {
    pub wins: usize,
    stage_wins: usize,
    margin: i64,
}

fn compare(
    scores: &[Vec<i32>],
    own: &[Team],
    rival: &[Team],
    samples: usize,
    bonus: i32,
    mut observe: impl FnMut(usize, &Settlement),
) -> R<Outcome> {
    let mut outcome = Outcome::default();
    for i in 0..samples {
        let mut won = 0;
        for (stage, (a, b)) in own.iter().zip(rival).enumerate() {
            let row = settle(
                a.iter().flatten().map(|&id| scores[id][i]),
                b.iter().flatten().map(|&id| scores[id][i]),
                bonus,
            )?;
            observe(stage, &row);
            won += row.is_win as usize;
            outcome.margin += i64::from(row.user_total_score) - i64::from(row.rival_total_score);
        }
        outcome.stage_wins += won;
        outcome.wins += battle::series_win(won, own.len())? as usize;
    }
    Ok(outcome)
}

pub(crate) fn run(ctx: &Context, req: &Request) -> R<Value> {
    let snapshot = &req.snapshot;
    let rules = snapshot
        .rules
        .as_ref()
        .ok_or("preview requires snapshot.rules")?;
    let own = snapshot
        .own
        .as_ref()
        .ok_or("preview requires snapshot.own")?;
    validate(rules, &own.teams, false, own.allow_same_character)?;
    let requested = req
        .rival
        .as_deref()
        .or((req.mode != "simulate").then_some("high"));
    let mut selected: Vec<(&PvpRival, &[PvpTeam])> = Vec::new();
    for rival in &snapshot.rivals {
        if requested.is_some_and(|slot| slot != rival.slot) {
            continue;
        }
        if !matches!(rival.slot.as_str(), "high" | "middle" | "low")
            || selected.iter().any(|(r, _)| r.slot == rival.slot)
        {
            return Err(format!("invalid or duplicate rival slot {}", rival.slot));
        }
        let teams = rival
            .teams
            .as_deref()
            .ok_or("preview requires rival lineups")?;
        validate(rules, teams, true, true)?;
        if req.mode == "simulate" && rival.earned_rate.is_none() {
            return Err(format!("missing earnedRate for {}", rival.slot));
        }
        selected.push((rival, teams));
    }
    let &(first, teams) = selected.first().ok_or("no matching contest rival")?;
    if req.mode == "play" {
        return play(ctx, rules, own, teams, &first.slot, req.seed);
    }
    if req.mode == "optimize" {
        return optimize::run(ctx, req, rules, own, &first.slot, teams);
    }
    let mut bank = Samples::new(ctx, rules, req.seed, req.samples);
    let baseline = bank.lineup(&own.teams, false)?;
    let mut rivals = Vec::with_capacity(selected.len());
    for (rival, teams) in selected {
        let opponent = bank.lineup(teams, true)?;
        rivals.push(bank.estimate(&baseline, &opponent, rival)?);
    }
    Ok(json!({"seed":req.seed, "samples":req.samples, "rivals":rivals}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_streams_do_not_depend_on_iteration_order() {
        let roles: Vec<_> = (1..=3)
            .flat_map(|stage| {
                (0..POSITIONS).flat_map(move |position| {
                    [true, false].map(|rival| Role {
                        stage,
                        position,
                        rival,
                    })
                })
            })
            .collect();
        for root in [0, 17, 1 << 22, i32::MAX as u32, 1 << 31, u32::MAX] {
            let mut seen = HashSet::new();
            for i in (0..128).chain([65_535]) {
                for &role in &roles {
                    for stream in [root, search_seed(root)] {
                        let seed = role.seed(stream, i);
                        assert_ne!(seed, 0);
                        assert!(seen.insert(seed));
                    }
                }
            }
        }
    }

    fn slot(id: &str, character: &str, card: &str) -> PvpSlot {
        PvpSlot {
            main: PvpMemory {
                memory_id: id.into(),
                character_id: character.into(),
                idol_card_id: card.into(),
                plan_type: "Plan1".into(),
                ..Default::default()
            },
            conversions: Some(Vec::new()),
            ..Default::default()
        }
    }

    fn stage(stage: i32, unlocked_slots: i32) -> PvpStage {
        PvpStage {
            stage,
            unlocked_slots,
            plan_type: "Plan1".into(),
            ..Default::default()
        }
    }

    #[test]
    fn reject_duplicate_or_incompatible_members_before_sampling_without_inventory() {
        let rules = PvpRules {
            stages: vec![stage(1, 2)],
            ..Default::default()
        };
        let main = slot("m", "a", "card");
        let valid = |first: PvpSlot, second| {
            let lineup = [PvpTeam {
                stage: 1,
                slots: vec![Some(first), second, None],
            }];
            validate(&rules, &lineup, false, true).is_ok()
        };
        assert!(!valid(main.clone(), Some(main.clone())));
        assert!(!valid(main.clone(), Some(slot("b", "a", "other"))));
        assert!(!valid(main.clone(), Some(slot("m", "b", "other"))));
        let mut paired = main.clone();
        paired.sub = Some(main.main.clone());
        assert!(!valid(paired.clone(), None));
        paired.sub = Some(slot("sub", "b", "other").main);
        assert!(!valid(paired.clone(), None));
        paired.sub = Some(slot("sub", "a", "card").main);
        assert!(valid(paired.clone(), None));
        assert!(!valid(paired.clone(), Some(slot("sub", "b", "other"))));
        paired.sub.as_mut().unwrap().plan_type = "Plan2".into();
        assert!(!valid(paired, None));
        let mut wrong_plan = main;
        wrong_plan.main.plan_type = "Plan2".into();
        assert!(!valid(wrong_plan, None));
    }

    #[test]
    fn anonymous_opponents_use_physical_slots_and_not_our_cross_stage_unlocks() {
        let rules = PvpRules {
            stages: vec![stage(1, 1), stage(2, 1), stage(3, 1)],
            ..Default::default()
        };
        let mut teams: Vec<_> = (1..=3)
            .map(|stage| PvpTeam {
                stage,
                slots: vec![Some(slot("", "a", &format!("card{stage}")))],
            })
            .collect();
        assert!(validate(&rules, &teams, false, true).is_ok());
        assert!(validate(&rules, &teams, false, false).is_err());
        teams[1].slots.insert(0, None);
        assert!(validate(&rules, &teams, false, true).is_err());
        assert!(validate(&rules, &teams, true, false).is_ok());
        teams[1].slots[1] = Some(slot("", "a", "card1"));
        assert!(validate(&rules, &teams, true, false).is_err());
        teams[1].slots[1] = None;
        assert!(validate(&rules, &teams, true, true).is_err());
        assert!(validate(&rules, &teams, false, true).is_err());
        teams[1].slots.extend([None, Some(slot("", "b", "b"))]);
        assert!(validate(&rules, &teams, true, true).is_err());
    }

    #[test]
    fn paired_series_uses_solo_leader_before_aggregating() {
        // Both sides total 150 before the first-place bonus in each stage.
        // The first two stages move together. Every stage has a 1/3 marginal,
        // but independent resampling would give 7/27 instead of 1/3.
        let scores = vec![
            vec![100, 75, 75],
            vec![50, 75, 75],
            vec![75, 100, 100],
            vec![75, 50, 50],
            vec![75, 100, 75],
            vec![75, 50, 75],
            vec![100, 75, 100],
            vec![50, 75, 50],
        ];
        let a = [Some(0), None, Some(1)];
        let b = [Some(2), Some(3), None];
        let c = [Some(4), Some(5), None];
        let d = [Some(6), Some(7), None];
        let result = compare(&scores, &[a, a, c], &[b, b, d], 3, 200, |_, row| {
            assert_eq!(row.user_total_score.max(row.rival_total_score), 170);
            assert_eq!(row.user_total_score.min(row.rival_total_score), 150);
        })
        .unwrap();
        assert_eq!(result.wins, 1);
        assert_eq!(result.stage_wins, 3);
    }
}
