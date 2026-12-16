//! Bounded coordinate search with paired full-series scoring. Power only
//! orders proposals; it never substitutes for a sampled match result.
mod assemble;

use crate::{
    model::*,
    simulation::{team, Outcome, Samples, Selection, Team, POSITIONS},
    Context,
};
use engine_core::R;
use serde_json::{json, Value};
use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord)]
struct Pair {
    main: usize,
    sub: Option<usize>,
}

type Board = [[Option<Pair>; POSITIONS]; 3];

struct Inventory<'a> {
    memories: Vec<&'a PvpMemory>,
    effects: HashMap<Pair, &'a str>,
    allow_same_character: bool,
}

fn known(effect: &str) -> bool {
    !matches!(effect, "" | "Unknown")
}

impl<'a> Inventory<'a> {
    fn read(unit: &'a PvpUnit, rules: &PvpRules) -> R<(Self, Board)> {
        if unit.memories.is_empty() {
            return Err("optimization requires a preview with includeMemories enabled".into());
        }
        let mut by_id = HashMap::new();
        let mut memories = Vec::with_capacity(unit.memories.len());
        let mut effects = HashMap::new();
        let mut register = |memory: &'a PvpMemory| -> R<usize> {
            if memory.memory_id.is_empty()
                || memory.idol_card_id.is_empty()
                || memory.character_id.is_empty()
                || memory.plan_type.is_empty()
            {
                return Err(
                    "optimization requires memory, character, idol card and plan IDs".into(),
                );
            }
            let index = *by_id.entry(memory.memory_id.as_str()).or_insert_with(|| {
                memories.push(memory);
                memories.len() - 1
            });
            let previous = memories[index];
            if previous.idol_card_id != memory.idol_card_id
                || previous.character_id != memory.character_id
                || previous.plan_type != memory.plan_type
                || (known(&previous.exam_effect_type)
                    && known(&memory.exam_effect_type)
                    && previous.exam_effect_type != memory.exam_effect_type)
            {
                return Err("conflicting contest memory IDs".into());
            }
            // An older active view may omit the standalone resolver result.
            if !known(&previous.exam_effect_type) && known(&memory.exam_effect_type) {
                memories[index] = memory;
            }
            Ok(index)
        };
        let mut board = [[None; POSITIONS]; 3];
        for (i, stage) in rules.stages.iter().enumerate() {
            let active = team(&unit.teams, stage.stage)?;
            for (position, slot) in active.slots.iter().enumerate() {
                let Some(slot) = slot else { continue };
                if Some(slot.support_bonus_permyriad) != unit.support_bonus_permyriad {
                    return Err("active and inventory support bonuses disagree".into());
                }
                let main = register(&slot.main)?;
                let sub = slot.sub.as_ref().map(&mut register).transpose()?;
                let pair = Pair { main, sub };
                if known(&slot.exam_effect_type) {
                    effects.insert(pair, slot.exam_effect_type.as_str());
                }
                board[i][position] = Some(pair);
            }
        }
        for memory in &unit.memories {
            register(memory)?;
        }
        for (main, &memory) in memories.iter().enumerate() {
            if known(&memory.exam_effect_type) {
                effects.insert(Pair { main, sub: None }, memory.exam_effect_type.as_str());
            }
        }
        let inventory = Self {
            memories,
            effects,
            allow_same_character: unit.allow_same_character,
        };
        Ok((inventory, board))
    }

    fn selection(&self, pair: Pair) -> Selection<'a> {
        Selection {
            main: self.memories[pair.main],
            sub: pair.sub.map(|id| self.memories[id]),
        }
    }

    fn valid_pair(&self, stage: &PvpStage, pair: Pair) -> bool {
        self.selection(pair).valid_for(stage)
    }

    fn conflict(
        &self,
        board: &Board,
        stage: usize,
        position: usize,
        pair: Pair,
    ) -> Option<(usize, usize)> {
        let selection = self.selection(pair);
        for (i, row) in board.iter().enumerate() {
            for (j, other) in row.iter().enumerate() {
                let Some(other) = other else { continue };
                if (i, j) == (stage, position) {
                    continue;
                }
                if selection.conflicts(
                    self.selection(*other),
                    i == stage,
                    self.allow_same_character,
                ) {
                    return Some((i, j));
                }
            }
        }
        None
    }

    fn propose(
        &self,
        rules: &PvpRules,
        board: &Board,
        i: usize,
        j: usize,
        pair: Pair,
    ) -> Option<Board> {
        if board[i][j] == Some(pair) || !self.valid_pair(&rules.stages[i], pair) {
            return None;
        }
        let mut next = *board;
        next[i][j] = Some(pair);
        if let Some((a, b)) = self.conflict(board, i, j, pair) {
            // Swapping two positions of the same stage would merely select
            // a luckier deal. Cross-stage swaps can actually change the team.
            if i == a {
                return None;
            }
            let displaced = board[i][j]?;
            next[a][b] = Some(displaced);
            if !self.valid_pair(&rules.stages[a], displaced)
                || self.conflict(&next, a, b, displaced).is_some()
                || self.conflict(&next, i, j, pair).is_some()
            {
                return None;
            }
        }
        Some(next)
    }

    fn ranked(&self) -> (Vec<Pair>, usize) {
        // Each character/plan group of n memories permits n singles and
        // n*(n-1) ordered pairs. Count the unknown strategies without ever
        // materializing that product. Even matching standalone strategies
        // don't establish which table the native merged slot would use.
        let mut groups = HashMap::new();
        for m in &self.memories {
            *groups
                .entry((&m.character_id, &m.plan_type))
                .or_insert(0usize) += 1;
        }
        let possible: usize = groups.values().map(|n| n * n).sum();
        let mut ranked: Vec<_> = self.effects.keys().copied().collect();
        ranked.sort_unstable_by_key(|p| {
            let main = self.memories[p.main];
            let sub = p.sub.map(|id| self.memories[id]);
            let power = 5 * i64::from(main.power) + sub.map_or(0, |m| i64::from(m.power));
            (Reverse(power), &main.memory_id, sub.map(|m| &m.memory_id))
        });
        // Give each character and plan a turn before revisiting a group.
        let mut rest = Vec::new();
        ranked.retain(|p| {
            let main = self.memories[p.main];
            if groups
                .remove(&(&main.character_id, &main.plan_type))
                .is_some()
            {
                true
            } else {
                rest.push(*p);
                false
            }
        });
        ranked.extend(rest);
        (ranked, possible - self.effects.len())
    }
}

struct Seat {
    stage: usize,
    position: usize,
    cursor: usize,
    local: Option<Pair>,
    attempted: bool,
}

impl Seat {
    fn new(stage: usize, position: usize, active: Option<Pair>, inventory: &Inventory) -> Self {
        let local = active
            .filter(|pair| pair.sub.is_some())
            .map(|pair| Pair {
                main: pair.main,
                sub: None,
            })
            .filter(|pair| inventory.effects.contains_key(pair));
        Self {
            stage,
            position,
            cursor: 0,
            local,
            attempted: false,
        }
    }

    fn next(&mut self, ranked: &[Pair]) -> Option<Pair> {
        if self.attempted {
            if let Some(pair) = self.local.take() {
                return Some(pair);
            }
        }
        let pair = *ranked.get(self.cursor)?;
        self.cursor += 1;
        Some(pair)
    }
}

fn identity(memory: &PvpMemory) -> Value {
    json!({"memoryId":memory.memory_id, "characterId":memory.character_id, "idolCardId":memory.idol_card_id})
}

fn members(mut board: Board) -> Board {
    for row in &mut board {
        row.sort_unstable();
    }
    board
}

const FINALISTS: usize = 3;

struct Candidate {
    board: Board,
    columns: [Team; 3],
    search: Outcome,
}

fn shortlist(top: &mut Vec<Candidate>, candidate: Candidate) {
    let index = top.partition_point(|c| c.search >= candidate.search);
    if index < FINALISTS {
        if top.len() == FINALISTS {
            top.pop();
        }
        top.insert(index, candidate);
    }
}

fn recommend<'a>(
    baseline: &'a Candidate,
    top: &'a [Candidate],
    mut score: impl FnMut(&[Team; 3]) -> R<Outcome>,
) -> R<(&'a Candidate, Outcome, Outcome)> {
    let original = score(&baseline.columns)?;
    let mut best = baseline;
    let mut result = original;
    for candidate in top {
        let outcome = score(&candidate.columns)?;
        if outcome > result {
            best = candidate;
            result = outcome;
        }
    }
    Ok((best, original, result))
}

pub(crate) fn run(
    ctx: &Context,
    req: &Request,
    rules: &PvpRules,
    unit: &PvpUnit,
    slot: &str,
    opponent: &[PvpTeam],
) -> R<Value> {
    // A simulate call with the supplied seed and sample count reproduces
    // the reported baseline. Only the cheaper search uses the paired stream.
    let search_seed = crate::simulation::search_seed(req.seed);
    let search_samples = req.samples.min(32);
    let mut bank = Samples::new(ctx, rules, search_seed, search_samples);
    let support = unit
        .support_bonus_permyriad
        .filter(|&value| value >= 0)
        .ok_or("includeMemories preview requires own.supportBonusPermyriad")?;
    let (inventory, initial) = Inventory::read(unit, rules)?;
    let curves = rules
        .stages
        .iter()
        .map(|s| assemble::Curve::new(s, support))
        .collect::<R<Vec<_>>>()?;
    let baseline = bank.lineup(&unit.teams, false)?;
    let rival = bank.lineup(opponent, true)?;
    let mut stage_wins = [0usize; 3];
    let baseline_result = bank.compare(&baseline, &rival, |i, row| {
        stage_wins[i] += row.is_win as usize
    })?;
    let mut original = Candidate {
        board: initial,
        columns: [[None; POSITIONS]; 3],
        search: baseline_result,
    };
    original.columns[..baseline.len()].copy_from_slice(&baseline);
    let mut top: Vec<Candidate> = Vec::with_capacity(FINALISTS);
    let (ranked, unknown) = inventory.ranked();
    let mut seats = Vec::new();
    for (i, stage) in rules.stages.iter().enumerate() {
        for j in 0..stage.unlocked_slots as usize {
            seats.push(Seat::new(i, j, initial[i][j], &inventory));
        }
    }
    seats.sort_by_key(|s| (initial[s.stage][s.position].is_some(), stage_wins[s.stage]));
    let mut excluded = HashSet::new();
    let mut seen = HashSet::from([members(initial)]);
    let mut evaluated = 0;
    // Round-robin among positions; accept improvements immediately so later
    // substitutions can combine with earlier ones. Never publish partial rows.
    'search: loop {
        let before = evaluated;
        for seat in &mut seats {
            'candidate: while let Some(pair) = seat.next(&ranked) {
                ctx.check()?;
                let best = top
                    .first()
                    .filter(|c| c.search > original.search)
                    .unwrap_or(&original);
                let Some(next) =
                    inventory.propose(rules, &best.board, seat.stage, seat.position, pair)
                else {
                    continue;
                };
                let key = members(next);
                if seen.contains(&key) {
                    continue;
                }
                let mut proposed = best.columns;
                for (i, stage) in rules.stages.iter().enumerate() {
                    for j in 0..stage.unlocked_slots as usize {
                        if next[i][j] == best.board[i][j] {
                            continue;
                        }
                        if next[i][j] == initial[i][j] {
                            proposed[i][j] = baseline[i][j];
                            continue;
                        }
                        let choice = next[i][j].expect("a substitution never removes a main");
                        if excluded.contains(&(i, choice)) {
                            continue 'candidate;
                        }
                        let Some(&effect) = inventory.effects.get(&choice) else {
                            // A displaced legacy slot need not have a usable strategy.
                            continue 'candidate;
                        };
                        let selection = inventory.selection(choice);
                        let Some(candidate) = assemble::slot(
                            &ctx.master,
                            stage,
                            &curves[i],
                            &unit.conversions,
                            selection.main,
                            selection.sub,
                            effect,
                        )?
                        else {
                            excluded.insert((i, choice));
                            continue 'candidate;
                        };
                        proposed[i][j] = Some(bank.column(stage, j, false, &candidate)?);
                    }
                }
                let outcome = bank.compare(&proposed[..baseline.len()], &rival, |_, _| {})?;
                evaluated += 1;
                seen.insert(key);
                shortlist(
                    &mut top,
                    Candidate {
                        board: next,
                        columns: proposed,
                        search: outcome,
                    },
                );
                if evaluated >= req.candidate_limit {
                    break 'search;
                }
                seat.attempted = true;
                break;
            }
        }
        if before == evaluated {
            break;
        }
    }
    bank.resample(
        rival
            .iter()
            .chain(&baseline)
            .chain(top.iter().flat_map(|c| &c.columns)),
        req.seed,
        req.samples,
    )?;
    let (best, baseline_result, result) = recommend(&original, &top, |columns| {
        bank.compare(&columns[..baseline.len()], &rival, |_, _| {})
    })?;
    ctx.check()?;
    let teams: Vec<_> = rules
        .stages
        .iter()
        .enumerate()
        .map(|(i, stage)| {
            let slots: Vec<_> = (0..stage.unlocked_slots as usize)
                .map(|j| {
                    let Some(pair) = best.board[i][j] else {
                        return Value::Null;
                    };
                    let mut value = json!({"main":identity(inventory.memories[pair.main]),
                                   "mean":bank.mean(best.columns[i][j].expect("scored slot"))});
                    if let Some(sub) = pair.sub {
                        value["sub"] = identity(inventory.memories[sub]);
                    }
                    value
                })
                .collect();
            json!({"stage":stage.stage, "slots":slots})
        })
        .collect();
    Ok(json!({"slot":slot, "seed":req.seed, "samples":req.samples,
        "searchSeed":search_seed, "searchSamples":search_samples,
        "reevaluationSeed":req.seed, "reevaluationSamples":req.samples,
        "reevaluated":top.len() + 1, "unknownStrategyPairs":unknown,
        "baselineWins":baseline_result.wins, "wins":result.wins,
        "baselineWinRate":baseline_result.wins as f64 / req.samples as f64,
        "winRate":result.wins as f64 / req.samples as f64,
        "evaluated":evaluated, "excluded":excluded.len(), "provenOptimal":false, "teams":teams}))
}

#[cfg(test)]
mod tests;
