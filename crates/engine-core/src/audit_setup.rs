//! Input-only reconstruction, before the command-level audit begins. No battle-log
//! checkpoints or settled scores are arguments to either of these functions.
use crate::model::next_rand;
use crate::*;

fn turn_schedule_weights(seed: &mut u32, limit: usize, weights: [u32; 3]) -> R<Vec<&'static str>> {
    if limit == 0 {
        return Err("invalid schedule turn limit".into());
    }
    let mut ranked = [
        ("vocal", weights[0]),
        ("dance", weights[1]),
        ("visual", weights[2]),
    ];
    for &(attr, weight) in &ranked {
        if weight > i32::MAX as u32 {
            return Err(format!("invalid schedule weight for {attr}"));
        }
    }
    // Keep vocal/dance/visual order for equal weights.
    ranked.sort_by_key(|&(_, w)| std::cmp::Reverse(w));
    let slots = limit.saturating_sub(3);
    let [a, b, c] = ranked.map(|(_, w)| w as i64);
    let total = a + b + c;
    let (first, second) = if total == 0 {
        (slots / 3, slots / 3)
    } else {
        let first = ((a as f32 * slots as f32 / total as f32).ceil() as usize).min(slots);
        let rest = slots - first;
        let second = if rest == 0 {
            0
        } else {
            ((b as f32 * rest as f32 / (b + c) as f32).round() as usize).min(rest)
        };
        (first, second)
    };
    // The native removal list is three contiguous runs. Removing an indexed
    // entry only shortens its run, so keep the run lengths instead of moving cards.
    let mut counts = [first, second, slots - first - second];
    let mut targets = Vec::with_capacity(limit);
    for remaining in (1..=slots).rev() {
        let pick = next_rand(seed, remaining as u32) as usize;
        let i = if pick < counts[0] {
            0
        } else if pick < counts[0] + counts[1] {
            1
        } else {
            2
        };
        targets.push(ranked[i].0);
        counts[i] -= 1;
    }
    for i in (0..limit.min(3)).rev() {
        targets.push(ranked[i].0);
    }
    Ok(targets)
}

fn turn_schedule(seed: &mut u32, limit: usize, weights: &Cell) -> R<Vec<&'static str>> {
    let mut parsed = [0u32; 3];
    for (slot, attr) in parsed.iter_mut().zip(["vocal", "dance", "visual"]) {
        *slot = weights[attr]
            .as_u64()
            .filter(|w| *w <= i32::MAX as u64)
            .ok_or_else(|| format!("invalid schedule weight for {attr}"))? as u32;
    }
    turn_schedule_weights(seed, limit, parsed)
}

/// Sample a fresh turn-target schedule from `(vocal, dance, visual)` weights
/// without allocating intermediate `Cell` documents.
pub fn sample_turn_schedule(mut seed: u32, limit: usize, weights: [u32; 3]) -> R<Vec<&'static str>> {
    turn_schedule_weights(&mut seed, limit, weights)
}

fn shuffle(order: &mut [usize], rng: &mut u32) {
    for i in (1..order.len()).rev() {
        order.swap(i, next_rand(rng, i as u32 + 1) as usize);
    }
}

/// Contest consumes one continuous RNG stream: schedule, initial shuffle, exam.
/// A captured audit can instead supply an independent shuffle-entry word.
pub fn contest_opening(mut seed: u32, limit: usize, weights: &Cell, cards: usize)
    -> R<(Vec<&'static str>, Vec<usize>, u32)>
{
    let schedule = turn_schedule(&mut seed, limit, weights)?;
    let mut order = (0..cards).collect::<Vec<_>>();
    shuffle(&mut order, &mut seed);
    Ok((schedule, order, seed))
}

pub fn audit_prepare(opts: &Cell) -> R<Cell> {
    let fixed = opts["deckOrder"].as_array().ok_or("missing deck order")?;
    let mut rng = opts["randomState"]
        .as_u64()
        .and_then(|x| u32::try_from(x).ok())
        .ok_or("missing or invalid shuffle-entry RNG")?;
    let mut order: Vec<usize> = (0..fixed.len()).collect();
    if fixed.iter().any(|v| n(v) > 0) {
        order.sort_unstable_by_key(|&i| {
            let v = n(&fixed[i]);
            (v <= 0, v.max(0), i)
        });
    } else {
        shuffle(&mut order, &mut rng);
    }
    let schedule = if opts["weights"].is_null() {
        None
    } else {
        let limit = opts["limitTurn"]
            .as_u64()
            .filter(|&n| n > 0 && n <= u32::MAX as u64)
            .ok_or("invalid schedule turn limit")? as usize;
        let mut seed = opts["seed"]
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .ok_or("missing schedule seed")?;
        Some(turn_schedule(&mut seed, limit, &opts["weights"])?)
    };
    Ok(data!({"order":order, "randomState":rng, "turnTargets":schedule}))
}

pub fn audit_matches(master: &Master, id: &str, card: Cell) -> R<bool> {
    let search = master.search_view(id);
    if search.row.is_null() {
        return Err(format!("missing evidence search {id}"));
    }
    search.matches_card(master, &Card::from_cell(card))
}
