//! Project each passive independently from the same leaf. Rounded deltas are
//! added in activation order, without advancing the real board or its RNG.
use super::features::{features, Feature::*, EPS, N};
use super::tables::{Tables, Term};
use super::AutoBoard;
use crate::sim::state::{ENC_CARD_PROVIDED, ENC_DEAD, ENC_FROM_DRINK, ENC_FROM_ITEM};
use crate::R;

impl Tables {
    pub(super) fn project(
        &self,
        term: &Term,
        board: &AutoBoard,
        projection: &mut AutoBoard,
        values: &[f64; N],
        remain: i32,
        mut score: f64,
    ) -> R<f64> {
        // A projected trigger reports differences only. Reuse the allocation
        // and record new grants without copying the real board's grant history.
        let reset = |projection: &mut AutoBoard| {
            projection.reset_state_from(board);
            projection.observer.draws = 0;
            projection.observer.grows.clear();
        };
        let difference = |projection: &AutoBoard| -> R<f32> {
            if projection.is_unsupported() || projection.unmodeled_len() > 0 {
                return Err(format!(
                    "unsupported auto projection: {:?}",
                    projection.unmodeled()
                ));
            }
            let mut delta = term.effect_difference(board, projection, values, remain);
            for &(_, gid) in &projection.observer.grows {
                let grow = &self.grow_types[gid as usize];
                // DifferenceData pairs the original effect type with its full
                // value, unlike the net signed entries on an existing card.
                delta += term.grows[grow.effect].enchant * grow.value as f32;
            }
            Ok(delta)
        };
        for i in 0..board.enchant_count() {
            let enc = board.enchant_ref(i);
            if enc.flags & (ENC_DEAD | ENC_FROM_ITEM | ENC_FROM_DRINK | ENC_CARD_PROVIDED) != 0
                || enc.charges == 0
                || board.turn() > i32::from(enc.expires_turn)
            {
                continue;
            }
            let def = board.enchant_def(enc);
            if def.effects_len == 0 {
                continue;
            }
            let &(coefficient, cap) = self.triggers.get(&def.trigger_idx).unwrap_or(&(1.0, 0));
            let mut count = remain;
            if enc.charges > 0 {
                count = count.min(enc.charges as i32);
            }
            if cap > 0 {
                count = count.min(cap);
            }
            if count == 0 || coefficient == 0.0 {
                continue;
            }
            reset(projection);
            projection.activate_enchant(i).map_err(|e| {
                format!("auto enchant valuation: {e:?} {:?}", projection.unmodeled())
            })?;
            score +=
                (difference(projection)? * coefficient * count as f32 + EPS as f32).trunc() as f64;
        }
        // EffectTimer is a one-shot projection, never multiplied by remaining turns.
        let pending = &board.st.sched[..board.st.n_sched as usize];
        let spilled = board
            .overflow
            .as_deref()
            .into_iter()
            .flat_map(|o| &o.extra_sched);
        for timer in pending.iter().chain(spilled) {
            if timer.src != 4 {
                continue;
            }
            reset(projection);
            projection.st.in_scheduled = true;
            projection.st.scheduled_src = timer.src;
            projection
                .apply_effect_idx(timer.effect_idx, projection.playing_card())
                .map_err(|e| format!("auto timer valuation: {e:?} {:?}", projection.unmodeled()))?;
            score += (difference(projection)? + EPS as f32).trunc() as f64;
        }
        Ok(score)
    }
}

impl Term {
    // ExamEffectDifferenceData reports raw judge points, stamina, block, growth
    // and status changes. It does not re-evaluate the whole future board: e.g.
    // a delayed draw is not yet a draw, nor is a stance change a new entry count.
    pub(super) fn effect_difference(
        &self,
        board: &AutoBoard,
        projection: &AutoBoard,
        before: &[f64; N],
        remain: i32,
    ) -> f32 {
        let after = features(projection, remain);
        let mut delta = (projection.score_of() - board.score_of()) as f32
            * self.weights[Parameter as usize].enchant;
        for (i, weight) in self.weights.iter().enumerate().skip(1) {
            if weight.enchant == 0.0
                || (ExamExtraTurn as usize..=RemainTurn as usize).contains(&i)
                || i == ParameterBuffOverTurn as usize
            {
                continue;
            }
            delta += (after[i] - before[i]) as f32 * weight.enchant;
        }
        delta
    }
}
