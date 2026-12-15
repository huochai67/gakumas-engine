//! Card acquisition decisions, not exam play. Compare the arithmetic mean
//! of complete terminal scores on matched future decks and fresh deals.
mod forecast;

use engine_core::{b, s, search::evaluate_world, sim::AuditionTemplate, Cell, Master, R};
pub use forecast::Day;
use forecast::Ticket;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, sync::Arc, time::Instant};

/// Fresh exam options and physical skill forms, never a dealt board, a
/// leaderboard deck, a future menu, or the action the player dispatched.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Context {
    pub produce_id: String,
    pub exam: Cell,
    pub deck: Vec<Cell>,
    pub guaranteed_cards: Vec<Cell>,
    pub candidates: Vec<Cell>,
    pub producer_level: u32,
    pub blocked: HashSet<String>,
    pub future: Vec<Day>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Decision {
    /// Zero-based position in the input candidates, not an action index in a UI.
    pub choice: usize,
    pub means: Vec<f64>,
    pub samples: usize,
    pub future_slots: usize,
    pub guaranteed: Vec<usize>,
    pub eligible_families: usize,
}

/// The pool is reusable across master reloads; no weights, decks or scores
/// survive a decision. A worker prices an entire row, never a single arm.
pub struct Mean {
    workers: rayon::ThreadPool,
}

impl Mean {
    pub fn new(threads: usize) -> R<Self> {
        if !(1..=256).contains(&threads) {
            return Err("expected 1..256 deck workers".into());
        }
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self { workers })
    }

    pub fn choose(
        &self,
        master: Arc<Master>,
        mut ctx: Context,
        samples: usize,
        seed: u64,
        deadline: Instant,
    ) -> R<Decision> {
        if !(2..=65536).contains(&samples)
            || !(1..=64).contains(&ctx.candidates.len())
            || ctx.future.len() > 64
        {
            return Err(
                "expected 2..65536 samples, 1..64 candidates and at most 64 upcoming days".into(),
            );
        }
        if Instant::now() >= deadline {
            return Err("deck deadline expired".into());
        }
        forecast::project(&master, &mut ctx)?;
        let slots = ctx.future.iter().map(|d| d.slots()).sum();
        let pool = if slots == 0 {
            Vec::new()
        } else {
            forecast::lottery(&master, &ctx)?
        };
        let arms = ctx
            .candidates
            .iter()
            .map(|pick| Arm::new(&master, &ctx.deck, pick, &ctx.guaranteed_cards, &pool))
            .collect::<R<Vec<_>>>()?;
        let examiner = AuditionTemplate::new(master, ctx.exam)?;
        let mut totals = vec![0i64; arms.len()];
        let mut completed = 0;
        let batch = self.workers.current_num_threads() * 2;
        for start in (0..samples).step_by(batch) {
            if Instant::now() >= deadline {
                break;
            }
            let rows: R<Vec<_>> = self.workers.install(|| {
                (start..samples.min(start + batch))
                    .into_par_iter()
                    .map(|i| {
                        let world = mix(seed ^ mix(i as u64));
                        score_row(&examiner, &arms, &pool, slots, world, deadline)
                    })
                    .collect()
            });
            // Commit a contiguous prefix, so a cheaper hand, faster worker or
            // early timeout cannot change which deals a candidate is scored on.
            if !accumulate(&mut totals, &mut completed, rows?) {
                break;
            }
        }
        if completed < 2 {
            return Err("insufficient complete paired deck samples before deadline".into());
        }
        let choice = (1..totals.len()).fold(0, |a, b| if totals[b] > totals[a] { b } else { a });
        Ok(Decision {
            choice,
            means: totals
                .into_iter()
                .map(|v| v as f64 / completed as f64)
                .collect(),
            samples: completed,
            future_slots: slots,
            guaranteed: arms
                .iter()
                .map(|arm| arm.base.len() - ctx.deck.len() - 1)
                .collect(),
            eligible_families: pool.len(),
        })
    }
}

fn accumulate(totals: &mut [i64], count: &mut usize, rows: Vec<Option<Vec<i32>>>) -> bool {
    for row in rows {
        let Some(scores) = row else {
            return false;
        };
        for (sum, score) in totals.iter_mut().zip(scores) {
            *sum += i64::from(score);
        }
        *count += 1;
    }
    true
}

struct Arm<'a> {
    base: Vec<&'a Cell>,
    taken: Vec<bool>,
}

impl<'a> Arm<'a> {
    fn new(
        master: &Master,
        held: &'a [Cell],
        pick: &'a Cell,
        gifts: &'a [Cell],
        pool: &[Ticket],
    ) -> R<Self> {
        let mut base = Vec::with_capacity(held.len() + 1 + gifts.len());
        let mut unique = HashSet::new();
        for (pos, card) in held.iter().chain([pick]).chain(gifts).enumerate() {
            let id = card["id"].as_str().ok_or("missing card ID")?;
            if b(&master.card(id, 0)["noDeckDuplication"]) && !unique.insert(id) {
                // A visible acquisition preempts a later unique gift. A held
                // duplicate or a conflicting action is not a legal hypothesis.
                if pos <= held.len() {
                    return Err(format!("restricted duplicate {id}"));
                }
                continue;
            }
            base.push(card);
        }
        let taken = pool
            .iter()
            .map(|t| unique.contains(s(&t.forms[0]["id"])))
            .collect();
        Ok(Self { base, taken })
    }
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn score_row(
    exam: &AuditionTemplate,
    arms: &[Arm<'_>],
    pool: &[Ticket],
    slots: usize,
    world: u64,
    deadline: Instant,
) -> R<Option<Vec<i32>>> {
    if Instant::now() >= deadline {
        return Ok(None);
    }
    let mut decks: Vec<_> = arms
        .iter()
        .map(|a| {
            let mut deck = Vec::with_capacity(a.base.len() + slots);
            deck.extend_from_slice(&a.base);
            (deck, a.taken.clone())
        })
        .collect();
    // Equal support for all eligible families and both grades. The same
    // random permutation supplies all arms. Skipping an occupied unique
    // family does not shift later opportunity, deal or search randomness.
    let mut order: Vec<_> = (0..pool.len()).collect();
    for slot in 0..slots {
        let ticket_seed = mix(world ^ mix(slot as u64 + 0x1000));
        order.sort_unstable_by_key(|&k| mix(ticket_seed ^ k as u64));
        let grade = (mix(ticket_seed ^ 0x2000) & 1) as usize;
        for (deck, taken) in &mut decks {
            let &i = order
                .iter()
                .find(|&&i| !taken[i])
                .ok_or("exhausted future card pool")?;
            deck.push(&pool[i].forms[grade]);
            taken[i] = pool[i].unique;
        }
    }
    let mut scores = Vec::with_capacity(arms.len());
    for (deck, _) in decks {
        if Instant::now() >= deadline {
            return Ok(None);
        }
        let board = exam.instantiate_from(&deck, mix(world ^ 0x3000))?;
        let Some(score) = evaluate_world(&board, mix(world ^ 0x4000) as u32, deadline)? else {
            return Ok(None);
        };
        scores.push(score);
    }
    Ok(Some(scores))
}

#[cfg(test)]
mod tests;
