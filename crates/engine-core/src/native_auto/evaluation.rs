//! V2 evaluates terminal points alone; intermediate leaves add resources,
//! fixed card bonuses, net physical grants and rounded future effect deltas.
use super::features::{features, normalized_score, Feature::Parameter, EPS, N};
use super::tables::{Grow, Profile, Tables, Term};
use super::{AutoBoard, EvalScratch};
use crate::R;

impl Tables {
    // A card has a single signed operand per positive grow type. Multiple
    // grants add or cancel in value, but the surviving type scores only once.
    pub(super) fn growth_score(
        &self,
        term: &Term,
        board: &AutoBoard,
        totals: &mut Vec<i64>,
    ) -> f64 {
        let grants = &board.observer.grows;
        let index = |card: u16, g: &Grow| card as usize * term.grows.len() + g.kind;
        for &(card, gid) in grants {
            let grow = &self.grow_types[gid as usize];
            let i = index(card, grow);
            if i >= totals.len() {
                totals.resize(i + 1, 0);
            }
            totals[i] += i64::from(grow.amount);
        }
        let mut score = 0;
        for &(card, gid) in grants {
            let grow = &self.grow_types[gid as usize];
            // Drain only touched slots. Lost cards retain growth for a later
            // return to the deck but do not participate in this evaluation.
            let amount = std::mem::take(&mut totals[index(card, grow)]);
            if amount != 0 && !(0..board.lost_len()).any(|i| board.pool_card_at(3, i) == card) {
                score += amount.signum() * i64::from(term.grows[grow.kind].base);
            }
        }
        score as f64
    }

    pub(super) fn evaluate(
        &self,
        profile: &Profile,
        board: &AutoBoard,
        scratch: &mut EvalScratch,
        turns: i32,
        cards: &[Option<u16>],
    ) -> R<i32> {
        // RemainTurn starts at LimitTurn and is decremented before the next
        // turn starts. At the main phase it includes the current turn.
        let remain = (board.limit_turn() + 1 - board.turn()).max(0);
        let index = remain / turns + 1;
        let term = profile
            .terms
            .get(&index)
            .or_else(|| profile.terms.get(&-1))
            .ok_or_else(|| format!("missing native auto evaluation for remaining term {index}"))?;
        if board.is_finished() {
            // End phase ignores every resource, growth and play-card correction.
            return Ok(
                (normalized_score(board) * term.weights[Parameter as usize].base as f64) as i32,
            );
        }
        let values = features(board, remain);
        let mut score = term.score(&values);
        if let Some(fixed) = self.played.get(&index).or_else(|| self.played.get(&-1)) {
            for &fi in cards.iter().flatten() {
                if let Some(v) = fixed.get(board.fm().form_id_str(fi)) {
                    score += *v as f64;
                }
            }
        }
        score += self.growth_score(term, board, &mut scratch.growth);
        score = self.project(term, board, &mut scratch.projection, &values, remain, score)?;
        Ok((score + EPS) as i32)
    }
}

impl Term {
    fn score(&self, values: &[f64; N]) -> f64 {
        values
            .iter()
            .zip(&self.weights)
            .map(|(v, w)| *v * w.base as f64)
            .sum()
    }
}
