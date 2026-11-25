//! Input-only reconstruction, before the command-level audit begins. No battle-log
//! checkpoints or settled scores are arguments to either of these functions.
use crate::model::next_rand;
use crate::*;

fn turn_schedule(mut seed: u32, limit: usize, weights: &Cell) -> R<Vec<&'static str>> {
    let mut ranked = [("vocal", 0), ("dance", 0), ("visual", 0)];
    for (attr, weight) in &mut ranked {
        *weight = weights[*attr]
            .as_u64()
            .filter(|w| *w <= i32::MAX as u64)
            .ok_or_else(|| format!("invalid schedule weight for {attr}"))? as i32;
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
        let pick = next_rand(&mut seed, remaining as u32) as usize;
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
        for i in (1..order.len()).rev() {
            order.swap(i, next_rand(&mut rng, i as u32 + 1) as usize);
        }
    }
    let schedule = if opts["weights"].is_null() {
        None
    } else {
        let limit = opts["limitTurn"]
            .as_u64()
            .filter(|&n| n > 0 && n <= u32::MAX as u64)
            .ok_or("invalid schedule turn limit")? as usize;
        let seed = opts["seed"]
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .ok_or("missing schedule seed")?;
        Some(turn_schedule(seed, limit, &opts["weights"])?)
    };
    Ok(data!({"order":order, "randomState":rng, "turnTargets":schedule}))
}

pub fn audit_matches(master: &Master, id: &str, card: Cell) -> R<bool> {
    let row = master.search(id);
    if row.is_null() {
        return Err(format!("missing evidence search {id}"));
    }
    crate::pools::search_matches_row(master, row, &Card::from_cell(card))
}
