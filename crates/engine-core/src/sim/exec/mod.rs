//! Zero-allocation bare-metal execution engine for `SimCore`.
mod accessors;
mod effects;
mod enchants;
mod gauges;
mod growth;
mod pools;
mod search_match;
mod turn;

use crate::sim::master::*;
use crate::sim::observer::SimObserver;
use crate::sim::select::SelectDriver;
use crate::sim::state::*;
use crate::master::ClauseKind;
use crate::{arr, n};

pub(super) const EPS: f32 = 1e-4;

#[inline(always)]
pub(super) fn p(x: i32) -> f32 {
    x as f32 / 1000.0
}
#[inline(always)]
pub(super) fn ceil_f32(x: f32) -> i32 {
    x.ceil() as i32
}
#[inline(always)]
pub(super) fn rnd(x: f64) -> i32 {
    (x + 0.5).floor() as i32
}
#[inline(always)]
pub(super) fn nz(x: i32, fallback: i32) -> i32 {
    if x == 0 { fallback } else { x }
}

#[inline]
pub(crate) fn stance_base_permil(s: &crate::config::Settings, ty: i32, step: i32) -> i32 {
    match (ty, step) {
        (1, 2..) => s.concentration_lesson_value_multiple_permil2,
        (1, _) => s.concentration_lesson_value_multiple_permil1,
        (2, 2..) => s.preservation_lesson_value_multiple_permil2,
        (2, _) => s.preservation_lesson_value_multiple_permil1,
        (3, _) => s.full_power_lesson_value_multiple_permil,
        (4, _) => s.over_preservation_lesson_value_multiple_permil,
        _ => 1000,
    }
}

#[inline]
fn metamorphose_permil(s: &crate::config::Settings, has: impl Fn(crate::status::Kind) -> bool) -> i32 {
    use crate::status::Kind as K;
    if has(K::metamorphoseBefore) {
        1000 - s.metamorphose_before_parameter_down_permil
    } else if has(K::metamorphoseAfter) {
        1000 + s.metamorphose_after_parameter_up_permil
    } else {
        1000
    }
}

/// Native display value (permil), rounded after each multiplicative stage.
pub(crate) fn parameter_display_permil(
    s: &crate::config::Settings, ty: i32, step: i32,
    has: impl Fn(crate::status::Kind) -> bool, val: impl Fn(crate::status::Kind) -> i32,
    turns: impl Fn(crate::status::Kind) -> i32,
) -> f32 {
    use crate::status::Kind as K;
    let mut buff = 1000;
    if has(K::parameterBuff) {
        buff = s.parameter_buff_permil;
        if has(K::parameterBuffPerTurn) {
            buff += turns(K::parameterBuff) * s.parameter_buff_multiple_per_turn_permil;
        }
    }
    let mut lesson = 1000 + val(K::lessonParameterMultiple) - val(K::lessonMultipleDown);
    if has(K::pride) {
        let per = nz(s.lesson_value_multiple_depend_review_or_aggressive_multiple_permil, 20);
        let cap = nz(s.lesson_value_multiple_depend_review_or_aggressive_max_permil, 500);
        lesson += (val(K::review).min(val(K::enthusiastic)) * per).min(cap);
    }
    let stance = stance_base_permil(s, ty, step) + match ty {
        1 => val(K::concentrationLessonAdditive),
        3 => val(K::fullPowerLessonAdditive),
        _ => 0,
    };
    let m = rnd(f64::from(buff) * f64::from(lesson) / 1000.0);
    let m = rnd(f64::from(m) * f64::from(stance) / 1000.0);
    let rate = metamorphose_permil(s, has);
    if rate == 1000 { m as f32 } else { rnd(f64::from(m) * f64::from(rate) / 1000.0) as f32 }
}
#[inline(always)]
pub(super) fn gain_f(v: i32, rate: i32) -> i32 {
    (v as f32 * p(rate)).ceil() as i32
}
#[inline(always)]
pub(super) fn guarded_gain(v: i32, rate: i32) -> i32 {
    (v as f32 * p(rate) - EPS).ceil() as i32
}
#[inline(always)]
pub(super) fn retained(v: i32, rate: i32) -> i32 {
    ((1.0 - p(rate)) * v as f32).ceil().max(0.0) as i32
}

#[derive(Clone, Copy, Default)]
pub(crate) struct FastCosts {
    pub stamina: i32,
    pub blockable: i32,
    pub review: i32,
    pub concentration: i32,
    pub full_power: i32,
    pub aggressive: i32,
    pub good: i32,
    pub excellent: i32,
    pub fixed_by: u16, // NONE16 if none
}
impl FastCosts {
    #[inline(always)]
    pub(super) fn pays_buff(&self) -> bool {
        self.review > 0
            || self.concentration > 0
            || self.full_power > 0
            || self.aggressive > 0
            || self.good > 0
            || self.excellent > 0
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ParamOpts {
    pub(super) fixed: bool,
    pub(super) ignore_gimmick_zeal: bool,
    pub(super) parameter_buff_scale: f32, // 0.0 = None
    pub(super) enthusiastic_scale: f32,   // 0.0 = None
    pub(super) concentration_scale: f32,  // 0.0 = None
    pub(super) full_power_scale: f32,     // 0.0 = None
}

#[derive(Clone, Copy, Default)]
pub(crate) struct PhaseEvt {
    pub(super) card: u16,        // NONE16
    pub(super) search: u16,      // NONE16
    pub(super) search_form: u16, // NONE16 = use card's live form_idx
    pub(super) from_card: i8,    // -1=None, 0=false, 1=true
    pub(super) has_gate: bool,
    pub(super) gate: FastGate,
    pub(super) queue: bool,
    pub(super) ignore_turns: i8, // -1=None, 0=false, 1=true
    pub(super) ignore_after: bool,
}

pub(crate) const EVT_NONE: PhaseEvt = PhaseEvt {
    card: NONE16,
    search: NONE16,
    search_form: NONE16,
    from_card: -1,
    has_gate: false,
    gate: FastGate {
        stance_ty: 0, stance_step: 0, block: 0, stamina: 0, review: 0,
        concentration: 0, enthusiastic: 0, full_power_point: 0,
        parameter_buff: 0, parameter_buff_per_turn: 0,
    },
    queue: false,
    ignore_turns: -1,
    ignore_after: false,
};

/// Stack-first `u16` buffer (zero heap allocation up to `MAX_CARDS`, spills seamlessly to heap `Vec`).
pub(crate) struct SmallU16 {
    pub(super) inline: [u16; MAX_CARDS],
    pub(super) len: u8,
    pub(super) heap: Option<Box<Vec<u16>>>,
}

impl SmallU16 {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self {
            inline: [0; MAX_CARDS],
            len: 0,
            heap: None,
        }
    }
    #[inline(always)]
    pub(super) fn push(&mut self, v: u16) {
        let n = self.len as usize;
        if self.heap.is_none() && n < MAX_CARDS {
            self.inline[n] = v;
            self.len = (n + 1) as u8;
        } else {
            self.push_slow(v);
        }
    }
    #[cold]
    #[inline(never)]
    pub(super) fn push_slow(&mut self, v: u16) {
        if let Some(h) = self.heap.as_mut() {
            h.push(v);
        } else {
            let mut h = Vec::with_capacity(MAX_CARDS * 2);
            h.extend_from_slice(&self.inline[..self.len as usize]);
            h.push(v);
            self.heap = Some(Box::new(h));
        }
    }
    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        if self.heap.is_none() { self.len as usize } else { self.heap.as_deref().unwrap().len() }
    }
    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[u16] {
        if self.heap.is_none() { &self.inline[..self.len as usize] } else { self.heap.as_deref().unwrap().as_slice() }
    }
    #[inline(always)]
    pub(super) fn as_mut_slice(&mut self) -> &mut [u16] {
        if self.heap.is_none() { &mut self.inline[..self.len as usize] } else { self.heap.as_deref_mut().unwrap().as_mut_slice() }
    }
    #[inline(always)]
    pub(super) fn truncate(&mut self, new_len: usize) {
        if self.heap.is_none() {
            if new_len < self.len as usize {
                self.len = new_len as u8;
            }
        } else {
            self.heap.as_deref_mut().unwrap().truncate(new_len);
        }
    }
    #[inline(always)]
    pub(super) fn clear(&mut self) {
        self.len = 0;
        if let Some(h) = self.heap.as_deref_mut() {
            h.clear();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FastErr {
    ScoreLimit,
    Illegal,
    Unsupported,
    SelectRequired,
    InvalidSelect,
    HistoryMismatch,
    MissingIdentity,
}

type FR<T = ()> = Result<T, FastErr>;

/// A full-information snapshot at the deal boundary contains the RNG state
/// *after* the hand's rolls. Walk just those draws backwards without touching
/// the simulation or its observer. Never use this on an already reduced hand.
pub(crate) fn panic_deal_costs(mut after: u32, count: usize, candidates: &[i32]) -> Vec<i32> {
    let mut costs = Vec::with_capacity(count);
    for _ in 0..count {
        // Undo the three xor-shifts in draw_rng_word, in reverse order.
        after ^= after << 5;
        after ^= after << 10;
        after ^= after << 20;
        after ^= after >> 17;
        after ^= after << 13;
        after ^= after << 26;
        let i = (u64::from(after) * candidates.len() as u64) >> 32;
        costs.push(candidates[i as usize]);
    }
    costs.reverse();
    costs
}

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
    // ------------------------------------------------------------------
    // RNG (exact match with model::next_rand)
    // ------------------------------------------------------------------
    #[inline(always)]
    fn draw_rng_word(&mut self) -> u32 {
        if O::ENABLED {
            self.observer.on_rng_draw();
        }
        self.selector.on_rng_draw();
        let word = self.st.rng;
        let mut s = word;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        self.st.rng = s;
        word
    }
    #[inline(always)]
    pub(super) fn next_rand(&mut self, bound: u32) -> u32 {
        ((self.draw_rng_word() as u64 * bound as u64) >> 32) as u32
    }
    #[inline(always)]
    pub(super) fn next_key(&mut self) -> u32 {
        self.draw_rng_word() ^ 0x8000_0000
    }

    // ------------------------------------------------------------------
    // Scoring & turn helpers
    // ------------------------------------------------------------------
    #[inline(always)]
    pub fn score_of(&self) -> i32 {
        let base = if self.round.turn_scoring {
            self.st.turn_score
        } else {
            self.st.judge_parameter
        };
        let Some(w) = self.round.judge_weights else {
            return base;
        };
        let v = base as f64
            + self.st.param[0] as f64 * w[0]
            + self.st.param[1] as f64 * w[1]
            + self.st.param[2] as f64 * w[2];
        rnd(v)
    }

    #[inline(always)]
    pub fn is_finished(&self) -> bool {
        self.st.turn > self.st.limit_turn
            || (self.st.limit_border > 0 && self.score_of() >= self.st.limit_border)
    }

    #[inline(always)]
    pub(super) fn limit_score_gain(&self, v: i32) -> i32 {
        if self.st.limit_border > 0 {
            v.min((self.st.limit_border - self.score_of()).max(0))
        } else {
            v
        }
    }

    #[inline(always)]
    pub(super) fn check_score_limit(&self) -> FR {
        if !self.st.defer_score_limit
            && self.st.limit_border > 0
            && self.score_of() >= self.st.limit_border
        {
            Err(FastErr::ScoreLimit)
        } else {
            Ok(())
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn record_unmodeled(&mut self, msg: &str) -> FR {
        self.ensure_overflow().unmodeled.push(msg.to_owned());
        if O::ENABLED {
            self.observer.on_unmodeled(msg);
        }
        if self.round.strict {
            self.st.unsupported = true;
            if O::ENABLED {
                self.observer.set_error(msg.to_owned());
            }
            Err(FastErr::Unsupported)
        } else {
            Ok(())
        }
    }

    #[inline(always)]
    pub(super) fn effect_op(&self, eidx: u16) -> EffectOp {
        if (eidx & EFF_INLINE_BIT) == 0 {
            self.fm().effects[eidx as usize].op
        } else {
            self.round.inline_effects[(eidx & !EFF_INLINE_BIT) as usize].op
        }
    }

    #[inline(always)]
    pub(super) fn get_effect(&self, eidx: u16) -> (FastEffect, bool) {
        if (eidx & EFF_INLINE_BIT) == 0 {
            (self.fm().effects[eidx as usize], false)
        } else {
            self.get_effect_inline(eidx)
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn get_effect_inline(&self, eidx: u16) -> (FastEffect, bool) {
        (self.round.inline_effects[(eidx & !EFF_INLINE_BIT) as usize], true)
    }

    #[inline(always)]
    pub(super) fn permil_for_turn(&self, turn: i32) -> i32 {
        let n = self.round.n_turn_permils as usize;
        if n == 0 {
            return 1000;
        }
        let i = turn.wrapping_sub(1) as usize;
        if i < n {
            self.round.turn_permil_at(i)
        } else {
            self.round.turn_permil_at(n - 1)
        }
    }

    #[inline(always)]
    pub(super) fn current_target_attr(&self) -> u8 {
        self.target_attr_for_turn(self.st.turn)
    }

    #[inline(always)]
    pub(crate) fn target_attr_for_turn(&self, turn: i32) -> u8 {
        let n = self.round.n_turn_targets as usize;
        if n == 0 {
            return 0;
        }
        let i = turn.saturating_sub(1).max(0) as usize;
        let idx = if i < n {
            i
        } else if self.round.extend_last_target {
            n - 1
        } else {
            i % n
        };
        self.round.turn_target_at(idx)
    }

}
