//! Zero-allocation bare-metal execution engine for `FastEngine`.
use super::master::*;
use super::observer::SimObserver;
use super::select::{SelectCand, SelectDriver, SelectMeta, SelectOutcome};
use super::state::*;
use crate::master::ClauseKind;
use crate::{arr, n, s};
use crate::status::Kind as StatusKind;

const EPS: f32 = 1e-4;

#[inline(always)]
fn p(x: i32) -> f32 {
    x as f32 / 1000.0
}
#[inline(always)]
fn ceil_f32(x: f32) -> i32 {
    x.ceil() as i32
}
#[inline(always)]
fn rnd(x: f64) -> i32 {
    (x + 0.5).floor() as i32
}
#[inline(always)]
fn nz(x: i32, fallback: i32) -> i32 {
    if x == 0 { fallback } else { x }
}
#[inline(always)]
fn gain_f(v: i32, rate: i32) -> i32 {
    (v as f32 * p(rate)).ceil() as i32
}
#[inline(always)]
fn guarded_gain(v: i32, rate: i32) -> i32 {
    (v as f32 * p(rate) - EPS).ceil() as i32
}
#[inline(always)]
fn retained(v: i32, rate: i32) -> i32 {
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
    fn pays_buff(&self) -> bool {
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
    fixed: bool,
    ignore_gimmick_zeal: bool,
    parameter_buff_scale: f32, // 0.0 = None
    enthusiastic_scale: f32,   // 0.0 = None
    concentration_scale: f32,  // 0.0 = None
    full_power_scale: f32,     // 0.0 = None
}

#[derive(Clone, Copy, Default)]
pub(crate) struct PhaseEvt {
    card: u16,        // NONE16
    search: u16,      // NONE16
    search_form: u16, // NONE16 = use card's live form_idx
    from_card: i8,    // -1=None, 0=false, 1=true
    has_gate: bool,
    gate: FastGate,
    queue: bool,
    ignore_turns: i8, // -1=None, 0=false, 1=true
    ignore_after: bool,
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
    inline: [u16; MAX_CARDS],
    len: u8,
    heap: Option<Box<Vec<u16>>>,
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
    fn push(&mut self, v: u16) {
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
    fn push_slow(&mut self, v: u16) {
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
    fn len(&self) -> usize {
        if self.heap.is_none() { self.len as usize } else { self.heap.as_deref().unwrap().len() }
    }
    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[u16] {
        if self.heap.is_none() { &self.inline[..self.len as usize] } else { self.heap.as_deref().unwrap().as_slice() }
    }
    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [u16] {
        if self.heap.is_none() { &mut self.inline[..self.len as usize] } else { self.heap.as_deref_mut().unwrap().as_mut_slice() }
    }
    #[inline(always)]
    fn truncate(&mut self, new_len: usize) {
        if self.heap.is_none() {
            if new_len < self.len as usize {
                self.len = new_len as u8;
            }
        } else {
            self.heap.as_deref_mut().unwrap().truncate(new_len);
        }
    }
    #[inline(always)]
    fn clear(&mut self) {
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

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
    // ------------------------------------------------------------------
    // RNG (exact match with model::next_rand)
    // ------------------------------------------------------------------
    #[inline(always)]
    fn next_rand(&mut self, bound: u32) -> u32 {
        if O::ENABLED {
            self.observer.on_rng_draw();
        }
        let mut s = self.st.rng;
        let result = ((s as u64 * bound as u64) >> 32) as u32;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        self.st.rng = s;
        result
    }
    #[inline(always)]
    fn next_key(&mut self) -> u32 {
        if O::ENABLED {
            self.observer.on_rng_draw();
        }
        let r = self.st.rng ^ 0x8000_0000;
        let mut s = self.st.rng;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        self.st.rng = s;
        r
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
    fn limit_score_gain(&self, v: i32) -> i32 {
        if self.st.limit_border > 0 {
            v.min((self.st.limit_border - self.score_of()).max(0))
        } else {
            v
        }
    }

    #[inline(always)]
    fn check_score_limit(&self) -> FR {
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
    fn effect_op(&self, eidx: u16) -> EffectOp {
        if (eidx & EFF_INLINE_BIT) == 0 {
            self.fm().effects[eidx as usize].op
        } else {
            self.round.inline_effects[(eidx & !EFF_INLINE_BIT) as usize].op
        }
    }

    #[inline(always)]
    fn get_effect(&self, eidx: u16) -> (FastEffect, bool) {
        if (eidx & EFF_INLINE_BIT) == 0 {
            (self.fm().effects[eidx as usize], false)
        } else {
            self.get_effect_inline(eidx)
        }
    }

    #[cold]
    #[inline(never)]
    fn get_effect_inline(&self, eidx: u16) -> (FastEffect, bool) {
        (self.round.inline_effects[(eidx & !EFF_INLINE_BIT) as usize], true)
    }

    #[inline(always)]
    fn permil_for_turn(&self, turn: i32) -> i32 {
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
    fn current_target_attr(&self) -> u8 {
        let n = self.round.n_turn_targets as usize;
        if n == 0 {
            return 0;
        }
        let i = self.st.turn.saturating_sub(1).max(0) as usize;
        let idx = if i < n {
            i
        } else if self.round.extend_last_target {
            n - 1
        } else {
            i % n
        };
        self.round.turn_target_at(idx)
    }

    // ------------------------------------------------------------------
    // Layer / Status fast queries (O(1) bitmask skip + cold overflow!)
    // ------------------------------------------------------------------
    #[inline(always)]
    fn has_layer(&self, k: StatusKind) -> bool {
        (self.st.layer_mask & k.bit()) != 0
    }

    #[inline(always)]
    fn layer_val(&self, k: StatusKind) -> i32 {
        if (self.st.layer_mask & k.bit()) == 0 {
            return 0;
        }
        let ku = k as u8;
        let mut sum = 0i32;
        for i in 0..self.st.n_layers as usize {
            let l = &self.st.layers[i];
            if l.kind == ku {
                sum += l.value;
            }
        }
        if self.overflow.is_some() {
            sum += self.layer_val_ov(ku);
        }
        sum
    }

    #[cold]
    #[inline(never)]
    fn layer_val_ov(&self, ku: u8) -> i32 {
        let mut sum = 0i32;
        for l in &self.overflow.as_deref().unwrap().extra_layers {
            if l.kind == ku {
                sum += l.value;
            }
        }
        sum
    }

    #[inline(always)]
    fn layer_turns(&self, k: StatusKind) -> i32 {
        if (self.st.layer_mask & k.bit()) == 0 {
            return 0;
        }
        let ku = k as u8;
        let mut sum = 0i32;
        for i in 0..self.st.n_layers as usize {
            let l = &self.st.layers[i];
            if l.kind == ku {
                sum += l.turns as i32;
            }
        }
        if self.overflow.is_some() {
            sum += self.layer_turns_ov(ku);
        }
        sum
    }

    #[cold]
    #[inline(never)]
    fn layer_turns_ov(&self, ku: u8) -> i32 {
        let mut sum = 0i32;
        for l in &self.overflow.as_deref().unwrap().extra_layers {
            if l.kind == ku {
                sum += l.turns as i32;
            }
        }
        sum
    }

    #[inline(always)]
    fn layer_mult(&self, k: StatusKind, live: bool) -> f32 {
        if (self.st.layer_mask & k.bit()) == 0 {
            return 1.0;
        }
        let ku = k as u8;
        let mut m = 1.0f32;
        for i in 0..self.st.n_layers as usize {
            let l = &self.st.layers[i];
            if l.kind == ku && (!live || l.turns > 0) {
                m += l.value as f32 / 1000.0;
            }
        }
        if self.overflow.is_some() {
            m += self.layer_mult_ov(ku, live);
        }
        m
    }

    #[cold]
    #[inline(never)]
    fn layer_mult_ov(&self, ku: u8, live: bool) -> f32 {
        let mut m = 0.0f32;
        for l in &self.overflow.as_deref().unwrap().extra_layers {
            if l.kind == ku && (!live || l.turns > 0) {
                m += l.value as f32 / 1000.0;
            }
        }
        m
    }

    #[inline(always)]
    fn playable_this_turn(&self) -> i32 {
        self.st.play_count
            + (self.st.play_per_turn - self.st.base_plays_spent).max(0)
            + self.st.playable_add as i32
    }

    #[inline(always)]
    fn hand_slots(&self) -> usize {
        (self.round.settings.hand_limit - self.hand_len() as i32).max(0) as usize
    }

    #[inline]
    fn recompute_layer_mask(&mut self) {
        let mut m = 0u64;
        for i in 0..self.st.n_layers as usize {
            m |= 1u64 << self.st.layers[i].kind;
        }
        if let Some(ov) = self.overflow.as_deref() {
            for l in &ov.extra_layers {
                m |= 1u64 << l.kind;
            }
        }
        self.st.layer_mask = m;
    }

    pub(crate) fn push_layer(&mut self, layer: FastLayer) -> FR {
        let n = self.st.n_layers as usize;
        if n < MAX_LAYERS && self.overflow.as_deref().is_none_or(|o| o.extra_layers.is_empty()) {
            self.st.layers[n] = layer;
            self.st.n_layers = (n + 1) as u8;
        } else {
            self.ensure_overflow().extra_layers.push(layer);
        }
        self.st.layer_mask |= 1u64 << layer.kind;
        Ok(())
    }

    #[inline]
    fn start_grant(&self) -> bool {
        (self.st.in_turn_boundary && !self.st.in_turn_end)
            || self.st.in_turn_start
            || self.st.turn_start_stance_trans
    }

    fn reduce_layer_turns(&mut self, k: StatusKind, amount: i32) {
        let mut left = amount.max(0);
        if left <= 0 || !self.has_layer(k) {
            return;
        }
        let ku = k as u8;
        let mut changed = false;
        if let Some(ov) = self.overflow.as_deref_mut() {
            for l in ov.extra_layers.iter_mut().rev() {
                if left <= 0 { break; }
                if l.kind == ku {
                    let take = left.min(l.turns as i32);
                    l.turns -= take as i16;
                    left -= take;
                }
            }
            let before = ov.extra_layers.len();
            ov.extra_layers.retain(|l| l.turns > 0);
            if ov.extra_layers.len() != before {
                changed = true;
            }
        }
        for i in (0..self.st.n_layers as usize).rev() {
            if left <= 0 {
                break;
            }
            let l = &mut self.st.layers[i];
            if l.kind == ku {
                let take = left.min(l.turns as i32);
                l.turns -= take as i16;
                left -= take;
            }
        }
        let mut w = 0usize;
        for r in 0..self.st.n_layers as usize {
            if self.st.layers[r].turns > 0 {
                self.st.layers[w] = self.st.layers[r];
                w += 1;
            }
        }
        if w != self.st.n_layers as usize {
            self.st.n_layers = w as u8;
            changed = true;
        }
        if changed {
            self.recompute_layer_mask();
        }
    }

    fn set_layer_turns(&mut self, k: StatusKind, turns: i32) {
        if !self.has_layer(k) {
            return;
        }
        let ku = k as u8;
        if turns <= 0 {
            let mut w = 0usize;
            for r in 0..self.st.n_layers as usize {
                if self.st.layers[r].kind != ku {
                    self.st.layers[w] = self.st.layers[r];
                    w += 1;
                }
            }
            self.st.n_layers = w as u8;
            if let Some(ov) = self.overflow.as_deref_mut() {
                ov.extra_layers.retain(|l| l.kind != ku);
            }
            self.st.layer_mask &= !k.bit();
        } else {
            for i in 0..self.st.n_layers as usize {
                if self.st.layers[i].kind == ku {
                    self.st.layers[i].turns = turns as i16;
                }
            }
            if let Some(ov) = self.overflow.as_deref_mut() {
                for l in &mut ov.extra_layers {
                    if l.kind == ku {
                        l.turns = turns as i16;
                    }
                }
            }
        }
    }

    fn try_block_debuff(&mut self) -> bool {
        if !self.has_layer(StatusKind::antiDebuff) {
            return false;
        }
        let ku = StatusKind::antiDebuff as u8;
        for i in 0..self.st.n_layers as usize {
            let l = &mut self.st.layers[i];
            if l.kind == ku {
                let stock = if (l.flags & LAYER_USES_TRUTHY) != 0 || l.uses != 0 {
                    l.uses
                } else {
                    1
                };
                if stock != 0 {
                    let rem = stock - 1;
                    if rem == 0 {
                        let n = self.st.n_layers as usize;
                        for j in i..n - 1 {
                            self.st.layers[j] = self.st.layers[j + 1];
                        }
                        self.st.n_layers = (n - 1) as u8;
                        self.recompute_layer_mask();
                    } else {
                        l.uses = rem;
                        l.flags |= LAYER_USES_TRUTHY;
                    }
                    return true;
                }
            }
        }
        if let Some(ov) = self.overflow.as_deref_mut() {
            for i in 0..ov.extra_layers.len() {
                let l = &mut ov.extra_layers[i];
                if l.kind == ku {
                    let stock = if (l.flags & LAYER_USES_TRUTHY) != 0 || l.uses != 0 {
                        l.uses
                    } else {
                        1
                    };
                    if stock != 0 {
                        let rem = stock - 1;
                        if rem == 0 {
                            ov.extra_layers.remove(i);
                            self.recompute_layer_mask();
                        } else {
                            l.uses = rem;
                            l.flags |= LAYER_USES_TRUTHY;
                        }
                        return true;
                    }
                }
            }
        }
        false
    }

    fn recover_debuffs(&mut self, amount: i32) {
        let mut removed = 0;
        if let Some(ov) = self.overflow.as_deref_mut() {
            let mut i = ov.extra_layers.len();
            while i > 0 && removed < amount {
                i -= 1;
                let k: StatusKind = unsafe { std::mem::transmute(ov.extra_layers[i].kind) };
                if k.is_debuff() {
                    ov.extra_layers.remove(i);
                    removed += 1;
                }
            }
        }
        let mut i = self.st.n_layers as usize;
        while i > 0 && removed < amount {
            i -= 1;
            let k: StatusKind = unsafe { std::mem::transmute(self.st.layers[i].kind) };
            if k.is_debuff() {
                let n = self.st.n_layers as usize;
                for j in i..n - 1 {
                    self.st.layers[j] = self.st.layers[j + 1];
                }
                self.st.n_layers = (n - 1) as u8;
                removed += 1;
            }
        }
        if removed > 0 {
            self.recompute_layer_mask();
        }
    }

    #[inline]
    fn metamorphose_buff_add(&self) -> i32 {
        if self.has_layer(StatusKind::metamorphoseBefore) {
            self.round.settings.metamorphose_before_buff_value_add
        } else if self.has_layer(StatusKind::metamorphoseAfter) {
            -self.round.settings.metamorphose_after_buff_value_reduce
        } else {
            0
        }
    }

    fn is_item_grant_now(&self) -> bool {
        if self.st.using_drink || self.st.in_turn_end {
            return false;
        }
        if self.st.scheduled_src == 1 {
            return true;
        }
        let ae = self.st.active_enchant;
        ae != NONE8
            && (self.enchant_ref(ae as usize).flags & ENC_FROM_ITEM) != 0
            && self.playing_card() == NONE16
            && !self.st.resolving_play_triggers
            && !self.st.in_play_card
    }

    fn add_playable_value(&mut self, mut add: i32, turn_start_grant: bool) {
        if add == 0 {
            return;
        }
        if add > 0 && self.st.base_plays_spent >= self.st.play_per_turn {
            self.st.base_plays_spent = (self.st.base_plays_spent - 1).max(0);
            add -= 1;
        }
        if add == 0 {
            return;
        }
        if self.st.playable_add > 0 {
            self.st.playable_add += add as i16;
            return;
        }
        self.st.playable_add = add as i16;
        self.st.playable_add_grant = self.st.turn as i16;
        let early = self.st.turn_start_stance_trans
            || self.st.in_turn_start
            || self.st.in_turn_start_seq
            || self.st.in_turn_boundary
            || turn_start_grant;
        self.st.playable_add_tick = early;
    }

    fn apply_status(&mut self, kind: StatusKind, val_in: i32, turns_in: i32, fallback_val: i32, fallback_turn: i16, uses: i16, search_idx: u16) -> FR {
        let amount = nz(val_in, fallback_val);
        let raw = if turns_in != 0 || kind == StatusKind::parameterBuff {
            turns_in
        } else {
            fallback_turn as i32
        };
        let mut duration = if raw > 0 || (raw == 0 && kind == StatusKind::parameterBuff) {
            raw
        } else {
            999
        };
        if kind == StatusKind::playableValueAdd {
            self.add_playable_value(amount, false);
            return Ok(());
        }
        if kind.is_debuff() && self.try_block_debuff() {
            return Ok(());
        }
        let item_grant = self.is_item_grant_now();
        let ku = kind as u8;
        match kind {
            StatusKind::cardCostFix => {
                if self.has_layer(kind) {
                    for i in (0..self.layer_count()).rev() {
                        let l = self.layer_mut(i);
                        if l.kind == ku
                            && l.value == amount
                            && l.search_idx == search_idx
                            && ((l.flags & LAYER_USES_TRUTHY) == 0 || l.used < l.uses)
                            && (l.turns as i32 == duration || (l.turns >= 900 && duration >= 900))
                        {
                            l.uses += uses;
                            if l.uses != 0 {
                                l.flags |= LAYER_USES_TRUTHY;
                            }
                            return Ok(());
                        }
                    }
                }
            }
            StatusKind::parameterBuff
            | StatusKind::parameterBuffPerTurn
            | StatusKind::staminaConsumptionDown
            | StatusKind::staminaConsumptionAdd
            | StatusKind::blockRestriction
            | StatusKind::stanceLock
            | StatusKind::cardPlayLimit => {
                if duration < 900 {
                    if kind == StatusKind::parameterBuff {
                        duration = ceil_f32(
                            ((self.layer_val(StatusKind::parameterBuffAddFix)
                                + self.metamorphose_buff_add()) as f32
                                + duration as f32)
                                * self.layer_mult(StatusKind::parameterBuffAdditive, false),
                        )
                        .max(0);
                    } else if kind == StatusKind::parameterBuffPerTurn {
                        duration = (duration + self.metamorphose_buff_add()).max(0);
                    }
                }
                if duration == 0 {
                    return Ok(());
                }
                if self.has_layer(kind) {
                    for i in 0..self.layer_count() {
                        let l = self.layer_mut(i);
                        if l.kind == ku
                            && if kind == StatusKind::cardPlayLimit {
                                l.search_idx == search_idx
                            } else {
                                l.turns > 0
                            }
                        {
                            l.turns = l.turns.saturating_add(duration as i16);
                            if kind == StatusKind::parameterBuff && !item_grant {
                                self.fire_watch(WatchKind::ParameterBuff, duration)?;
                            }
                            return Ok(());
                        }
                    }
                }
            }
            StatusKind::enthusiasticAddFix | StatusKind::fullPowerPointAdditive => {
                if self.has_layer(kind) {
                    for i in 0..self.layer_count() {
                        let l = self.layer_mut(i);
                        if l.kind == ku && l.turns as i32 == duration {
                            l.value += amount;
                            return Ok(());
                        }
                    }
                }
            }
            StatusKind::lessonBuffMultiple
            | StatusKind::reviewMultiple
            | StatusKind::reviewAdditive
            | StatusKind::enthusiasticMultiple
            | StatusKind::reviewCountAdd
            | StatusKind::aggressiveAddMultiple
            | StatusKind::lessonBuffAddFix
            | StatusKind::lessonBuffAdditive
            | StatusKind::aggressiveAddFix
            | StatusKind::fullPowerLessonAdditive
            | StatusKind::concentrationLessonAdditive
            | StatusKind::lessonParameterMultiple => {
                if self.has_layer(kind) {
                    for i in (0..self.layer_count()).rev() {
                        let l = self.layer_mut(i);
                        if l.kind == ku
                            && (l.turns as i32 == duration || (l.turns >= 900 && duration >= 900))
                        {
                            l.value += amount;
                            return Ok(());
                        }
                    }
                }
            }
            _ => {}
        }
        let mut flags = 0u8;
        if self.start_grant() || item_grant {
            flags |= LAYER_TICK_ON_GRANT;
        }
        if uses != 0 {
            flags |= LAYER_USES_TRUTHY;
        }
        self.push_layer(FastLayer {
            kind: ku,
            flags,
            search_idx,
            value: amount,
            turns: duration.min(i16::MAX as i32) as i16,
            grant_turn: self.st.turn as i16,
            uses,
            used: 0,
        })?;
        if kind == StatusKind::parameterBuff && !item_grant {
            self.fire_watch(WatchKind::ParameterBuff, duration)?;
        }
        Ok(())
    }

    fn tick_statuses(&mut self) {
        let turn = self.st.turn as i16;
        if self.st.playable_add > 0 && (self.st.playable_add_tick || self.st.playable_add_grant != turn) {
            self.st.playable_add = 0;
        }
        let mut w = 0usize;
        let mut mask = 0u64;
        for r in 0..self.st.n_layers as usize {
            let mut l = self.st.layers[r];
            if (l.flags & LAYER_TICK_ON_GRANT) != 0 || l.grant_turn != turn {
                l.turns -= 1;
            }
            if l.kind == StatusKind::metamorphoseBefore as u8 && l.turns <= 0 {
                l.kind = StatusKind::metamorphoseAfter as u8;
                l.turns = 999;
            }
            if l.turns > 0 {
                mask |= 1u64 << l.kind;
                self.st.layers[w] = l;
                w += 1;
            }
        }
        self.st.n_layers = w as u8;
        if let Some(ov) = self.overflow.as_deref_mut() {
            ov.extra_layers.retain_mut(|l| {
                if (l.flags & LAYER_TICK_ON_GRANT) != 0 || l.grant_turn != turn {
                    l.turns -= 1;
                }
                if l.kind == StatusKind::metamorphoseBefore as u8 && l.turns <= 0 {
                    l.kind = StatusKind::metamorphoseAfter as u8;
                    l.turns = 999;
                }
                if l.turns > 0 {
                    mask |= 1u64 << l.kind;
                    true
                } else {
                    false
                }
            });
        }
        self.st.layer_mask = mask;
    }

    fn extend_layer_turns(&mut self, kind: StatusKind, add: i32) {
        if !self.has_layer(kind) {
            return;
        }
        let ku = kind as u8;
        for i in 0..self.st.n_layers as usize {
            if self.st.layers[i].kind == ku {
                self.st.layers[i].turns = self.st.layers[i].turns.saturating_add(add as i16);
            }
        }
        if let Some(ov) = self.overflow.as_deref_mut() {
            for l in &mut ov.extra_layers {
                if l.kind == ku {
                    l.turns = l.turns.saturating_add(add as i16);
                }
            }
        }
    }

    #[inline(always)]
    fn record_select(&mut self, picks: Vec<usize>) {
        if !self.select_rec.is_null() {
            unsafe { (*self.select_rec).push(picks); }
        }
    }

    // ------------------------------------------------------------------
    // Live Gate capture & clause evaluation
    // ------------------------------------------------------------------
    #[inline]
    fn capture_gate(&self) -> FastGate {
        FastGate {
            stance_ty: self.st.stance_ty,
            stance_step: self.st.stance_step,
            block: self.st.block,
            stamina: self.st.stamina,
            review: self.st.review,
            concentration: self.st.concentration,
            enthusiastic: self.st.aggressive,
            full_power_point: self.st.full_power_point,
            parameter_buff: self.layer_turns(StatusKind::parameterBuff),
            parameter_buff_per_turn: self.layer_turns(StatusKind::parameterBuffPerTurn),
        }
    }

    fn check_clauses(&mut self, clauses: &[FastClause], gate: Option<&FastGate>, use_effect_gate: bool) -> FR<bool> {
        if clauses.is_empty() {
            return Ok(true);
        }
        let mut met = true;
        for &cl in clauses {
            let need = cl.need as f64;
            let have = match cl.kind {
                ClauseKind::CardSearchCountUp => {
                    if cl.search_idx != NONE16 {
                        self.search_count_idx(cl.search_idx)? as f64
                    } else {
                        0.0
                    }
                }
                ClauseKind::Unknown => return Ok(true),
                ClauseKind::BlockUp => {
                    let v = gate.map(|g| g.block).or_else(|| (use_effect_gate && self.st.eg_block != i32::MIN).then_some(self.st.eg_block)).unwrap_or(self.st.block);
                    v as f64
                }
                ClauseKind::NoBlock => {
                    let v = gate.map(|g| g.block).or_else(|| (use_effect_gate && self.st.eg_block != i32::MIN).then_some(self.st.eg_block)).unwrap_or(self.st.block);
                    (v == 0) as i32 as f64
                }
                ClauseKind::CardPlayAggressiveUp => {
                    let v = gate.map(|g| g.enthusiastic).or_else(|| (use_effect_gate && self.st.eg_aggr != i32::MIN).then_some(self.st.eg_aggr)).unwrap_or(self.st.aggressive);
                    v as f64
                }
                ClauseKind::LessonBuff => {
                    let v = gate.map(|g| g.concentration).or_else(|| (use_effect_gate && self.st.eg_conc != i32::MIN).then_some(self.st.eg_conc)).unwrap_or(self.st.concentration);
                    v as f64
                }
                ClauseKind::ParameterBuff => {
                    gate.map_or_else(|| self.layer_turns(StatusKind::parameterBuff), |g| g.parameter_buff) as f64
                }
                ClauseKind::StaminaConsumptionDown => {
                    (self.layer_turns(StatusKind::staminaConsumptionDown) > 0) as i32 as f64
                }
                ClauseKind::Review => self.st.review as f64,
                ClauseKind::ReviewUp => {
                    let v = gate.map(|g| g.review).or_else(|| (use_effect_gate && self.st.eg_review != i32::MIN).then_some(self.st.eg_review)).unwrap_or(self.st.review);
                    v as f64
                }
                ClauseKind::Stamina => self.st.stamina as f64,
                ClauseKind::NoStance => {
                    let ty = gate.map(|g| g.stance_ty).unwrap_or_else(|| if use_effect_gate && self.st.effect_stance_ty >= 0 { self.st.effect_stance_ty } else { self.st.stance_ty });
                    (ty == 0) as i32 as f64
                }
                ClauseKind::ConcentrationUp | ClauseKind::PreservationUp | ClauseKind::FullPowerUp | ClauseKind::OverPreservationUp => {
                    let (ty, step) = if let Some(g) = gate {
                        (g.stance_ty, g.stance_step)
                    } else if use_effect_gate && self.st.effect_stance_ty >= 0 {
                        (self.st.effect_stance_ty, self.st.effect_stance_step)
                    } else {
                        (self.st.stance_ty, self.st.stance_step)
                    };
                    let ok = match cl.kind {
                        ClauseKind::ConcentrationUp => ty == 1,
                        ClauseKind::PreservationUp => ty == 2 || ty == 4,
                        ClauseKind::FullPowerUp => ty == 3,
                        _ => ty == 4,
                    };
                    (if !ok { 0 } else if step == 0 { 1 } else { step as i32 }) as f64
                }
                ClauseKind::FullPowerPointUp => {
                    let v = gate.map(|g| g.full_power_point).or_else(|| (use_effect_gate && self.st.eg_fpp != i32::MIN).then_some(self.st.eg_fpp)).unwrap_or(self.st.full_power_point);
                    v as f64
                }
                ClauseKind::FullPowerPointGetSumUp => self.st.full_power_point_sum as f64,
                ClauseKind::ParameterBuffMultiplePerTurnUp => {
                    gate.map_or_else(|| self.layer_turns(StatusKind::parameterBuffPerTurn), |g| g.parameter_buff_per_turn) as f64
                }
                ClauseKind::TurnProgressUp => self.st.turn as f64,
                ClauseKind::RemainingTurn => {
                    let limit = if (self.st.in_turn_start || self.st.in_turn_start_seq) && self.st.turn_start_limit_turn >= 0 {
                        self.st.turn_start_limit_turn as i32
                    } else {
                        self.st.limit_turn
                    };
                    (limit - self.st.turn + 1) as f64
                }
                ClauseKind::StanceChangeCountUp => self.st.stance_counts[4] as f64,
                ClauseKind::ConcentrationChangeCountUp => self.st.stance_counts[0] as f64,
                ClauseKind::PreservationChangeCountUp => self.st.stance_counts[1] as f64,
                ClauseKind::FullPowerChangeCountUp => self.st.stance_counts[2] as f64,
                ClauseKind::DebuffCountUp => {
                    let mut cnt = 0;
                    for i in 0..self.layer_count() {
                        let k: StatusKind = unsafe { std::mem::transmute(self.layer_ref(i).kind) };
                        if k.is_debuff() { cnt += 1; }
                    }
                    cnt as f64
                }
                ClauseKind::StaminaLessMultiple => {
                    let st = gate.map(|g| g.stamina).unwrap_or(self.st.stamina);
                    if self.st.max_stamina > 0 {
                        st as f64 * 1000.0 / self.st.max_stamina as f64
                    } else {
                        0.0
                    }
                }
                ClauseKind::StaminaUpMultiple => {
                    let st = gate.map(|g| g.stamina).or_else(|| (self.st.pre_pay_stamina != i32::MIN).then_some(self.st.pre_pay_stamina)).unwrap_or(self.st.stamina);
                    if self.st.max_stamina > 0 {
                        st as f64 * 1000.0 / self.st.max_stamina as f64
                    } else {
                        0.0
                    }
                }
                ClauseKind::ConditionThresholdMultiple => self.score_of() as f64,
                ClauseKind::PlayCardLesson => self.last_play_has_flag(FORM_IS_ACT) as i32 as f64,
                ClauseKind::PlayCardSkill => self.last_play_has_flag(FORM_IS_MEN) as i32 as f64,
            };
            met &= if cl.negated {
                if need > 0.0 { have < need } else { have <= 0.0 }
            } else if cl.less {
                have <= need
            } else {
                have >= need
            };
            if !met {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[inline]
    fn check_trigger_idx(&mut self, tidx: u16, gate: Option<&FastGate>) -> FR<bool> {
        if tidx == NONE16 {
            return Ok(true);
        }
        let fm = self.fm();
        let tr = fm.triggers[tidx as usize];
        if tr.clauses_len == 0 {
            return Ok(true);
        }
        let mut buf = [FastClause { kind: ClauseKind::Unknown, need: 0, negated: false, less: false, search_idx: NONE16 }; 8];
        let len = (tr.clauses_len as usize).min(8);
        let s = tr.clauses_start as usize;
        buf[..len].copy_from_slice(&fm.clauses[s..s + len]);
        self.check_clauses(&buf[..len], gate, true)
    }

    // ------------------------------------------------------------------
    // Search & Card Matching (1-ns bitset + pure integer grown-card path!)
    // ------------------------------------------------------------------
    #[cold]
    #[inline(never)]
    fn card_matches_search_native_slow(&self, c: u16, sidx: u16, form_override: u16) -> bool {
        const STATIC_MASK: u16 = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 9);
        let fm = self.fm();
        let sr = fm.searches[sidx as usize];
        let sm = fm.search_meta[sidx as usize];
        let fb = sr.filter_bits;
        let card = self.card_ref(c);
        let fi = if form_override != NONE16 { form_override } else { card.form_idx };
        let form = fm.forms[fi as usize];
        if (fb & STATIC_MASK) != 0 && !fm.search_static_form_matches(&self.master, sidx as usize, fi as usize) {
            return false;
        }
        if (fb & (1 << 2)) != 0 {
            let target_up = if form_override != NONE16 {
                form.upgrade_count as i32
            } else {
                card.up as i32
            };
            if target_up < 0 || target_up >= 16 || (sm.upgrade_mask & (1u16 << target_up)) == 0 {
                return false;
            }
        }
        if (fb & (1 << 6)) != 0 {
            let ok = match sm.status_kind {
                SEARCH_STAT_LOST_PLAY => (form.status_bits & FORM_STAT_LOST_PLAY) != 0,
                SEARCH_STAT_GRAVE_PLAY => (form.status_bits & FORM_STAT_GRAVE_PLAY) != 0,
                SEARCH_STAT_INITIAL => (form.flags & FORM_IS_INITIAL) != 0 || (card.flags & CARD_INITIAL_GROW) != 0,
                SEARCH_STAT_RESTRICT => (form.status_bits & FORM_STAT_RESTRICT) != 0,
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        let mut need_ty = (fb & (1 << 7)) != 0;
        let mut need_group = (fb & (1 << 8)) != 0;
        if need_ty || need_group {
            let want_ty = sm.want_effect_type_id;
            let want_groups = &fm.groups[sm.groups_start as usize..sm.groups_start as usize + sm.groups_len as usize];
            let has_matching_group = |gs: u32, gl: u16| -> bool {
                if gl == 0 || want_groups.is_empty() {
                    return false;
                }
                let slice = &fm.groups[gs as usize..gs as usize + gl as usize];
                slice.iter().any(|g| want_groups.contains(g))
            };
            let check_eff = |eidx: u16, need_ty: &mut bool, need_group: &mut bool| {
                if eidx == NONE16 || (eidx & EFF_INLINE_BIT) != 0 {
                    return;
                }
                let em = fm.effect_meta[eidx as usize];
                if *need_ty && want_ty != 0 && em.effect_type_id == want_ty {
                    *need_ty = false;
                }
                if *need_group && has_matching_group(em.groups_start, em.groups_len) {
                    *need_group = false;
                }
            };
            // Base form play effects
            let ps = form.plays_start as usize;
            let pl = form.plays_len as usize;
            for link in &fm.play_links[ps..ps + pl] {
                check_eff(link.effect_idx, &mut need_ty, &mut need_group);
                if !need_ty && !need_group {
                    return true;
                }
            }
            let check_grow = |gidx: u16, need_ty: &mut bool, need_group: &mut bool| {
                let g = fm.grows[gidx as usize];
                if *need_group && has_matching_group(g.groups_start, g.groups_len) {
                    *need_group = false;
                }
                if g.play_effect_idx != NONE16 {
                    check_eff(g.play_effect_idx, need_ty, need_group);
                }
            };
            // Static imported customize / dynamic grows
            if card.grown_slot != NONE8 {
                let (s_start, s_len) = self.round.card_search_grows_spans[card.grown_slot as usize];
                for &gidx in &self.round.card_search_grows[s_start as usize..s_start as usize + s_len as usize] {
                    check_grow(gidx, &mut need_ty, &mut need_group);
                    if !need_ty && !need_group {
                        return true;
                    }
                }
            } else if let Some(ov) = self.overflow.as_deref() {
                for &(hc, s_start, s_len) in &ov.grown_slot_ov {
                    if hc == c {
                        for &gidx in &self.round.card_search_grows[s_start as usize..s_start as usize + s_len as usize] {
                            check_grow(gidx, &mut need_ty, &mut need_group);
                            if !need_ty && !need_group {
                                return true;
                            }
                        }
                    }
                }
            }
            // Runtime dynamic grows added during the exam
            if let Some(ov) = self.overflow.as_deref() {
                for &(hc, gidx) in &ov.dyn_search_grows {
                    if hc == c {
                        check_grow(gidx, &mut need_ty, &mut need_group);
                        if !need_ty && !need_group {
                            return true;
                        }
                    }
                }
            }
            if need_ty || need_group {
                return false;
            }
        }
        true
    }

    #[inline]
    fn card_matches_search_form_with(&self, c: u16, sidx: u16, form_override: u16) -> bool {
        const DYNAMIC_FILTER_BITS: u16 = (1 << 6) | (1 << 7) | (1 << 8); // STATUS | EFFECT | GROUPS
        let fm = self.fm();
        let sr = fm.searches[sidx as usize];
        let fb = sr.filter_bits;
        if (fb & ((1 << 11) - 1)) == 0 {
            return true;
        }
        let card = self.card_ref(c);
        if (fb & (1 << 10)) != 0 && card.cust_count <= 0 {
            return false;
        }
        if (fb & DYNAMIC_FILTER_BITS) != 0 && (card.flags & CARD_HAS_SEARCH_GROW) != 0 {
            return self.card_matches_search_native_slow(c, sidx, form_override);
        }
        let fi = if form_override != NONE16 { form_override } else { card.form_idx };
        if (fb & (1 << 2)) != 0 && form_override == NONE16 && card.up as i32 != fm.forms[fi as usize].upgrade_count as i32 {
            return self.card_matches_search_native_slow(c, sidx, form_override);
        }
        self.master.search_form_matches(sidx as usize, fi as usize)
    }

    #[inline]
    fn card_matches_search_form(&self, c: u16, sidx: u16) -> bool {
        self.card_matches_search_form_with(c, sidx, NONE16)
    }

    fn card_in_search_with(&mut self, c: u16, sidx: u16, form_override: u16) -> FR<bool> {
        let fm = self.fm();
        let sr = fm.searches[sidx as usize];
        if sr.is_direct_pos {
            return Ok(self.card_matches_search_form_with(c, sidx, form_override));
        }
        let saved = self.card_ref(c).form_idx;
        if form_override != NONE16 {
            self.card_mut(c).form_idx = form_override;
        }
        let res = self.card_in_search(c, sidx);
        if form_override != NONE16 {
            self.card_mut(c).form_idx = saved;
        }
        res
    }

    fn collect_search_inline(&self, sidx: u16, upgrade_only: bool, out: &mut [u16; MAX_CARDS]) -> usize {
        let sr = self.fm().searches[sidx as usize];
        let mut n = 0usize;
        let mut push_pile = |pile: &[u8]| {
            for &c8 in pile {
                let c = c8 as u16;
                if self.card_matches_search_form(c, sidx) {
                    if upgrade_only && !self.can_temp_upgrade(c) {
                        continue;
                    }
                    out[n] = c;
                    n += 1;
                }
            }
        };
        let playing = self.playing_card();
        match sr.pos {
            SearchPos::Hand => push_pile(&self.st.hand[..self.st.hand_len as usize]),
            SearchPos::Deck => push_pile(&self.st.deck[..self.st.deck_len as usize]),
            SearchPos::Grave => push_pile(&self.st.grave[..self.st.grave_len as usize]),
            SearchPos::Hold => push_pile(&self.st.hold[..self.st.hold_len as usize]),
            SearchPos::Lost => push_pile(&self.st.lost[..self.st.lost_len as usize]),
            SearchPos::DeckAll => {
                push_pile(&self.st.hand[..self.st.hand_len as usize]);
                push_pile(&self.st.deck[..self.st.deck_len as usize]);
                push_pile(&self.st.grave[..self.st.grave_len as usize]);
                push_pile(&self.st.lost[..self.st.lost_len as usize]);
                push_pile(&self.st.hold[..self.st.hold_len as usize]);
                if playing != NONE16
                    && !out[..n].contains(&playing)
                    && self.card_matches_search_form(playing, sidx)
                    && (!upgrade_only || self.can_temp_upgrade(playing))
                {
                    out[n] = playing;
                    n += 1;
                }
            }
            SearchPos::NotLost => {
                push_pile(&self.st.hand[..self.st.hand_len as usize]);
                push_pile(&self.st.deck[..self.st.deck_len as usize]);
                push_pile(&self.st.grave[..self.st.grave_len as usize]);
                push_pile(&self.st.hold[..self.st.hold_len as usize]);
                if playing != NONE16
                    && self.card_matches_search_form(playing, sidx)
                    && (!upgrade_only || self.can_temp_upgrade(playing))
                {
                    out[n] = playing;
                    n += 1;
                }
            }
            SearchPos::DeckGrave => {
                push_pile(&self.st.deck[..self.st.deck_len as usize]);
                push_pile(&self.st.grave[..self.st.grave_len as usize]);
            }
            SearchPos::HandGrave => {
                push_pile(&self.st.hand[..self.st.hand_len as usize]);
                push_pile(&self.st.grave[..self.st.grave_len as usize]);
            }
            SearchPos::DeckHand => {
                push_pile(&self.st.deck[..self.st.deck_len as usize]);
                push_pile(&self.st.hand[..self.st.hand_len as usize]);
            }
            SearchPos::Target => {
                if playing != NONE16 && self.card_matches_search_form(playing, sidx) {
                    out[n] = playing;
                    n += 1;
                }
            }
            SearchPos::RandomPool => unreachable!(),
        }
        n
    }

    fn card_in_search(&mut self, c: u16, sidx: u16) -> FR<bool> {
        let fm = self.fm();
        let sr = fm.searches[sidx as usize];
        if sr.is_direct_pos {
            return Ok(self.card_matches_search_form(c, sidx));
        }
        if sr.is_fresh_pool {
            // Fresh pool lottery tickets are never equal to an existing live card handle;
            // still consume Random RNG keys identically to `pools.rs:704-708`.
            let _ = self.search_count_idx(sidx)?;
            return Ok(false);
        }
        if self.overflow.is_some() && self.has_pool_overflow() {
            return self.card_in_search_ov(c, sidx);
        }
        let mut cands = [0u16; MAX_CARDS];
        let nc = self.collect_search_inline(sidx, false, &mut cands);
        if sr.limit <= 0 {
            let found = cands[..nc].contains(&c);
            if sr.order == SearchOrder::Random {
                for _ in 0..nc {
                    self.next_key();
                }
            }
            return Ok(found);
        }
        self.order_cards(&mut cands[..nc], sr.order);
        let n = nc.min(sr.limit as usize);
        Ok(cands[..n].contains(&c))
    }

    #[cold]
    #[inline(never)]
    fn card_in_search_ov(&mut self, c: u16, sidx: u16) -> FR<bool> {
        let sr = self.fm().searches[sidx as usize];
        let mut cands = SmallU16::new();
        self.collect_search_candidates(sidx, false, &mut cands)?;
        let nc = cands.len();
        if sr.limit <= 0 {
            let found = cands.as_slice().contains(&c);
            if sr.order == SearchOrder::Random {
                for _ in 0..nc {
                    self.next_key();
                }
            }
            return Ok(found);
        }
        self.order_cards(cands.as_mut_slice(), sr.order);
        let n = nc.min(sr.limit as usize);
        Ok(cands.as_slice()[..n].contains(&c))
    }

    pub(crate) fn collect_search_candidates(&mut self, sidx: u16, upgrade_only: bool, out: &mut SmallU16) -> FR<usize> {
        out.clear();
        let sr = self.fm().searches[sidx as usize];
        if sr.is_fresh_pool {
            return self.collect_fresh_pool_candidates(sidx, upgrade_only, out);
        }
        if O::ENABLED
            && matches!(
                sr.pos,
                SearchPos::Deck | SearchPos::DeckGrave | SearchPos::DeckHand | SearchPos::DeckAll | SearchPos::NotLost
            )
        {
            self.observer.on_deck_audit(crate::DECK_AUDIT_NONTOP);
        }
        if O::ENABLED
            && matches!(
                sr.pos,
                SearchPos::Hand | SearchPos::HandGrave | SearchPos::DeckHand | SearchPos::DeckAll | SearchPos::NotLost
            )
            && (self.observer.deck_audit_flags() & crate::DECK_AUDIT_DREW) != 0
        {
            self.observer.on_deck_audit(crate::DECK_AUDIT_HAND_AFTER_DRAW);
        }
        if self.has_pool_overflow() {
            return self.collect_search_candidates_overflow(sidx, upgrade_only, out);
        }
        let push_pile = |pile: &[u8], out: &mut SmallU16| {
            for &c8 in pile {
                let c = c8 as u16;
                if self.card_matches_search_form(c, sidx) {
                    if upgrade_only && !self.can_temp_upgrade(c) {
                        continue;
                    }
                    out.push(c);
                }
            }
        };
        let playing = self.playing_card();
        match sr.pos {
            SearchPos::Hand => push_pile(&self.st.hand[..self.st.hand_len as usize], out),
            SearchPos::Deck => push_pile(&self.st.deck[..self.st.deck_len as usize], out),
            SearchPos::Grave => push_pile(&self.st.grave[..self.st.grave_len as usize], out),
            SearchPos::Hold => push_pile(&self.st.hold[..self.st.hold_len as usize], out),
            SearchPos::Lost => push_pile(&self.st.lost[..self.st.lost_len as usize], out),
            SearchPos::DeckAll => {
                push_pile(&self.st.hand[..self.st.hand_len as usize], out);
                push_pile(&self.st.deck[..self.st.deck_len as usize], out);
                push_pile(&self.st.grave[..self.st.grave_len as usize], out);
                push_pile(&self.st.lost[..self.st.lost_len as usize], out);
                push_pile(&self.st.hold[..self.st.hold_len as usize], out);
                if playing != NONE16
                    && !out.as_slice().contains(&playing)
                    && self.card_matches_search_form(playing, sidx)
                    && (!upgrade_only || self.can_temp_upgrade(playing))
                {
                    out.push(playing);
                }
            }
            SearchPos::NotLost => {
                push_pile(&self.st.hand[..self.st.hand_len as usize], out);
                push_pile(&self.st.deck[..self.st.deck_len as usize], out);
                push_pile(&self.st.grave[..self.st.grave_len as usize], out);
                push_pile(&self.st.hold[..self.st.hold_len as usize], out);
                if playing != NONE16
                    && self.card_matches_search_form(playing, sidx)
                    && (!upgrade_only || self.can_temp_upgrade(playing))
                {
                    out.push(playing);
                }
            }
            SearchPos::DeckGrave => {
                push_pile(&self.st.deck[..self.st.deck_len as usize], out);
                push_pile(&self.st.grave[..self.st.grave_len as usize], out);
            }
            SearchPos::HandGrave => {
                push_pile(&self.st.hand[..self.st.hand_len as usize], out);
                push_pile(&self.st.grave[..self.st.grave_len as usize], out);
            }
            SearchPos::DeckHand => {
                push_pile(&self.st.deck[..self.st.deck_len as usize], out);
                push_pile(&self.st.hand[..self.st.hand_len as usize], out);
            }
            SearchPos::Target => {
                if playing != NONE16 && self.card_matches_search_form(playing, sidx) {
                    out.push(playing);
                }
            }
            SearchPos::RandomPool => unreachable!(),
        }
        Ok(out.len())
    }

    #[cold]
    #[inline(never)]
    fn collect_search_candidates_overflow(&self, sidx: u16, upgrade_only: bool, out: &mut SmallU16) -> FR<usize> {
        let sr = self.fm().searches[sidx as usize];
        let p = self.overflow.as_deref().unwrap().pools.as_ref().unwrap();
        let push_pile = |pile: &[u16], out: &mut SmallU16| {
            for &c in pile {
                if self.card_matches_search_form(c, sidx) {
                    if upgrade_only && !self.can_temp_upgrade(c) {
                        continue;
                    }
                    out.push(c);
                }
            }
        };
        let playing = self.playing_card();
        match sr.pos {
            SearchPos::Hand => push_pile(&p.hand, out),
            SearchPos::Deck => push_pile(&p.deck, out),
            SearchPos::Grave => push_pile(&p.grave, out),
            SearchPos::Hold => push_pile(&p.hold, out),
            SearchPos::Lost => push_pile(&p.lost, out),
            SearchPos::DeckAll => {
                push_pile(&p.hand, out);
                push_pile(&p.deck, out);
                push_pile(&p.grave, out);
                push_pile(&p.lost, out);
                push_pile(&p.hold, out);
                if playing != NONE16
                    && !out.as_slice().contains(&playing)
                    && self.card_matches_search_form(playing, sidx)
                    && (!upgrade_only || self.can_temp_upgrade(playing))
                {
                    out.push(playing);
                }
            }
            SearchPos::NotLost => {
                push_pile(&p.hand, out);
                push_pile(&p.deck, out);
                push_pile(&p.grave, out);
                push_pile(&p.hold, out);
                if playing != NONE16
                    && self.card_matches_search_form(playing, sidx)
                    && (!upgrade_only || self.can_temp_upgrade(playing))
                {
                    out.push(playing);
                }
            }
            SearchPos::DeckGrave => {
                push_pile(&p.deck, out);
                push_pile(&p.grave, out);
            }
            SearchPos::HandGrave => {
                push_pile(&p.hand, out);
                push_pile(&p.grave, out);
            }
            SearchPos::DeckHand => {
                push_pile(&p.deck, out);
                push_pile(&p.hand, out);
            }
            SearchPos::Target => {
                if playing != NONE16 && self.card_matches_search_form(playing, sidx) {
                    out.push(playing);
                }
            }
            SearchPos::RandomPool => unreachable!(),
        }
        Ok(out.len())
    }

    #[cold]
    #[inline(never)]
    fn collect_fresh_pool_candidates(&mut self, sidx: u16, upgrade_only: bool, out: &mut SmallU16) -> FR<usize> {
        let sr = self.fm().searches[sidx as usize];
        let plan = self.round.plan_code;
        let ps = sr.pool_start as usize;
        let pl = sr.pool_len as usize;
        let mut forms: Vec<u16> = Vec::with_capacity(pl);
        for ent in &self.fm().pool_entries[ps..ps + pl] {
            if (ent.plan_code != 0 && ent.plan_code != plan && !self.round.is_whitelisted(ent.form_idx))
                || self.round.is_blacklisted(ent.form_idx)
            {
                continue;
            }
            let form = self.fm().forms[ent.form_idx as usize];
            if upgrade_only && !(form.upgrade_count == 0 && (form.flags & FORM_CAN_UPGRADE) != 0) {
                continue;
            }
            for _ in 0..ent.copies {
                forms.push(ent.form_idx);
            }
        }
        for fi in forms {
            let up = self.fm().forms[fi as usize].upgrade_count;
            let c = self.alloc_card(FastCard { form_idx: fi, up, ..FastCard::default() });
            out.push(c);
        }
        Ok(out.len())
    }

    fn search_count_idx(&mut self, sidx: u16) -> FR<i32> {
        if sidx == NONE16 {
            return Ok(0);
        }
        let sr = self.fm().searches[sidx as usize];
        let size = if sr.is_fresh_pool {
            let plan = self.round.plan_code;
            let ps = sr.pool_start as usize;
            let pl = sr.pool_len as usize;
            let mut total = 0usize;
            for ent in &self.fm().pool_entries[ps..ps + pl] {
                if (ent.plan_code != 0 && ent.plan_code != plan && !self.round.is_whitelisted(ent.form_idx))
                    || self.round.is_blacklisted(ent.form_idx)
                {
                    continue;
                }
                total += ent.copies as usize;
            }
            total
        } else if self.overflow.is_some() && self.has_pool_overflow() {
            self.search_count_ov(sidx)?
        } else {
            let mut cands = [0u16; MAX_CARDS];
            self.collect_search_inline(sidx, false, &mut cands)
        };
        if sr.order == SearchOrder::Random {
            for _ in 0..size {
                self.next_key();
            }
        }
        Ok(if !sr.is_fresh_pool && sr.limit > 0 {
            (size as i32).min(sr.limit as i32)
        } else {
            size as i32
        })
    }

    #[cold]
    #[inline(never)]
    fn search_count_ov(&mut self, sidx: u16) -> FR<usize> {
        let mut cands = SmallU16::new();
        self.collect_search_candidates(sidx, false, &mut cands)
    }

    fn order_cards(&mut self, hits: &mut [u16], order: SearchOrder) {
        match order {
            SearchOrder::First => {}
            SearchOrder::Last => hits.reverse(),
            SearchOrder::Random => {
                let n = hits.len();
                if n <= MAX_CARDS {
                    let mut keyed = [(0i32, 0u16, 0u16); MAX_CARDS];
                    for i in 0..n {
                        keyed[i] = (self.next_key() as i32, i as u16, hits[i]);
                    }
                    keyed[..n].sort_unstable_by_key(|&(k, i, _)| (k, i));
                    for i in 0..n {
                        hits[i] = keyed[i].2;
                    }
                } else {
                    self.order_cards_ov(hits);
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn order_cards_ov(&mut self, hits: &mut [u16]) {
        let n = hits.len();
        let mut keyed: Vec<(i32, usize, u16)> = (0..n)
            .map(|i| (self.next_key() as i32, i, hits[i]))
            .collect();
        keyed.sort_unstable_by_key(|&(k, i, _)| (k, i));
        for i in 0..n {
            hits[i] = keyed[i].2;
        }
    }

    #[inline]
    fn can_temp_upgrade(&self, c: u16) -> bool {
        let card = self.card_ref(c);
        let raw = if card.base_up >= 0 {
            card.base_up as i32 + card.effect_levels as i32
        } else {
            card.up as i32
        };
        if raw != 0 {
            return false;
        }
        if card.up == 0 {
            (self.fm().forms[card.form_idx as usize].flags & FORM_CAN_UPGRADE) != 0
        } else {
            self.master
                .card_can_upgrade(self.fm().form_id_str(card.form_idx), 0)
                == Some(true)
        }
    }

    // ------------------------------------------------------------------
    // Costs & Playability
    // ------------------------------------------------------------------
    #[inline]
    fn stamina_cost_factor(&self, base: f32) -> f32 {
        let mut f = base;
        let rules = &self.round.settings;
        let sp = match self.st.stance_ty {
            1 => Some(if self.st.stance_step >= 2 { rules.concentration_stamina_multiple_permil2 } else { rules.concentration_stamina_multiple_permil1 }),
            2 => Some(if self.st.stance_step >= 2 { rules.preservation_stamina_multiple_permil2 } else { rules.preservation_stamina_multiple_permil1 }),
            4 => Some(rules.over_preservation_stamina_multiple_permil),
            _ => None,
        };
        if let Some(permil) = sp {
            f *= permil as f32 / 1000.0;
        }
        if self.has_layer(StatusKind::staminaConsumptionDown) {
            let permil = if self.has_layer(StatusKind::staminaConsumptionDownAdd) {
                rules.stamina_consumption_down_add_permil
            } else {
                rules.stamina_consumption_down_permil
            };
            f *= (1000.0 - permil as f32) / 1000.0;
        }
        if self.has_layer(StatusKind::staminaConsumptionAdd) {
            let permil = if self.has_layer(StatusKind::staminaConsumptionAddDown) {
                rules.stamina_consumption_add_down_permil
            } else {
                rules.stamina_consumption_add_permil
            };
            f *= (1000.0 + permil as f32) / 1000.0;
        }
        f
    }

    #[inline]
    fn buff_cost_factor(&self) -> f32 {
        let mut f = 1.0f32;
        if self.has_layer(StatusKind::buffConsumptionDown) {
            f *= (1000.0 - self.round.settings.buff_consumption_down_permil as f32) / 1000.0;
        }
        if self.has_layer(StatusKind::buffConsumptionAdd) {
            f *= (1000.0 + self.round.settings.buff_consumption_add_permil as f32) / 1000.0;
        }
        f
    }

    fn card_stats(&mut self, c: u16) -> FR<(FastCosts, i32)> {
        let card = *self.card_ref(c);
        let form = self.fm().forms[card.form_idx as usize];
        let is_stamina = form.cost_type == COST_STAMINA;
        let penetrate = form.force_stamina > 0;
        let mut cost = form.stamina as i32;
        if is_stamina {
            if penetrate {
                cost = (cost - card.cost_pen_custom_reduce as i32).max(0);
                cost = (cost - card.cost_pen_reduce as i32).max(0);
            } else {
                cost = (cost + card.cost_custom_delta as i32).max(0);
                cost = (cost + card.cost_stam_delta as i32).max(0);
            }
        }
        let mut review = if form.cost_type == COST_REVIEW { form.cost_val as i32 } else { 0 } - card.cost_review_reduce as i32;
        let mut conc = if form.cost_type == COST_CONC { form.cost_val as i32 } else { 0 } - card.cost_conc_reduce as i32;
        let mut fpp = if form.cost_type == COST_FPP { form.cost_val as i32 } else { 0 } + card.cost_fpp_delta as i32;
        let mut aggr = if form.cost_type == COST_AGGR { form.cost_val as i32 } else { 0 } - card.cost_aggr_reduce as i32;
        let mut good = if form.cost_type == COST_GOOD { form.cost_val as i32 } else { 0 } - card.cost_good_reduce as i32;
        let mut excl = if form.cost_type == COST_EXCELLENT { form.cost_val as i32 } else { 0 } - card.cost_excl_reduce as i32;
        let _ = (&mut review, &mut conc, &mut fpp, &mut aggr, &mut good, &mut excl);

        let listed_raw = self.stamina_cost_factor(cost as f32).ceil() as i32;
        let surcharge = (self.st.stance_ty == 1 && self.st.stance_step >= 2) as i32;
        let mut fixed_by = NONE16;
        if is_stamina && self.has_layer(StatusKind::cardCostFix) {
            let ku = StatusKind::cardCostFix as u8;
            for i in 0..self.layer_count() {
                let l = *self.layer_ref(i);
                if l.kind != ku || ((l.flags & LAYER_USES_TRUTHY) != 0 && l.used >= l.uses) {
                    continue;
                }
                if l.search_idx == NONE16 || self.card_in_search(c, l.search_idx)? {
                    fixed_by = i as u16;
                    break;
                }
            }
        }
        let add = self.layer_val(StatusKind::staminaConsumptionAddFix);
        let down = self.layer_val(StatusKind::staminaConsumptionDownFix);
        let threshold = self.layer_val(StatusKind::staminaReduceChange);
        let adjust = |v: i32| -> i32 {
            let amt = (v + add - down).max(0);
            if threshold > 0 && amt <= threshold {
                self.round.settings.stamina_reduce_change
            } else {
                amt
            }
        };
        let listed = adjust(listed_raw);
        let final_cost = if fixed_by != NONE16 {
            adjust(self.layer_ref(fixed_by as usize).value.max(0))
        } else {
            listed
        };
        let hosted = self.round.hosted_audition;
        let menu = if hosted { listed } else { final_cost };
        let hp_to_play = if penetrate { menu } else { (menu - self.st.block).max(0) }
            + if hosted { 0 } else { surcharge };
        let bf = self.buff_cost_factor();
        let scale = |v: i32| (v.max(0) as f32 * bf).ceil() as i32;
        Ok((
            FastCosts {
                stamina: final_cost + surcharge,
                blockable: if penetrate { 0 } else { final_cost },
                review: scale(review),
                concentration: scale(conc),
                full_power: scale(fpp),
                aggressive: scale(aggr),
                good: scale(good),
                excellent: scale(excl),
                fixed_by,
            },
            hp_to_play,
        ))
    }

    #[inline]
    fn can_pay(&self, stats: &FastCosts, hp_needed: i32) -> bool {
        if hp_needed > self.st.stamina { return false; }
        if stats.review > 0 && self.st.review < stats.review { return false; }
        if stats.concentration > 0 && self.st.concentration < stats.concentration { return false; }
        if stats.good > 0 && self.layer_turns(StatusKind::parameterBuff) < stats.good { return false; }
        if stats.excellent > 0 && self.layer_turns(StatusKind::parameterBuffPerTurn) < stats.excellent { return false; }
        if self.round.hosted_audition {
            if stats.full_power > 0 && self.st.full_power_point < stats.full_power { return false; }
            if stats.aggressive > 0 && self.st.aggressive < stats.aggressive { return false; }
        }
        true
    }

    #[inline]
    fn is_play_restricted(&self, c: u16) -> bool {
        if !self.has_layer(StatusKind::cardPlayLimit) {
            return false;
        }
        let ku = StatusKind::cardPlayLimit as u8;
        for i in 0..self.layer_count() {
            let l = *self.layer_ref(i);
            if l.kind == ku && l.search_idx != NONE16 && self.card_matches_search_form(c, l.search_idx) {
                return true;
            }
        }
        false
    }

    /// Ultra-fast playability check (~5–10 ns vs ~436 ns in `Engine`!).
    #[inline]
    pub fn can_play_card(&mut self, index: usize) -> bool {
        if self.is_finished() || self.st.play_count >= self.playable_this_turn() {
            return false;
        }
        if index >= self.hand_len() {
            return false;
        }
        let c = self.hand_card_at(index);
        self.can_play_card_unchecked(c)
    }

    #[inline]
    fn can_play_card_unchecked(&mut self, c: u16) -> bool {
        if self.has_layer(StatusKind::cardPlayLimit) && self.is_play_restricted(c) {
            return false;
        }
        let card = self.card_ref(c);
        let form = &self.fm().forms[card.form_idx as usize];
        let tidx = if card.play_trigger_override != NONE16 {
            card.play_trigger_override
        } else {
            form.play_trigger
        };
        // Fast path: no cardCostFix, no play_trigger, pure stamina cost (no buff-cost grows) -> zero RNG save/restore!
        if tidx == NONE16
            && form.cost_type == COST_STAMINA
            && !self.has_layer(StatusKind::cardCostFix)
            && card.cost_review_reduce >= 0
            && card.cost_conc_reduce >= 0
            && card.cost_aggr_reduce >= 0
            && card.cost_good_reduce >= 0
            && card.cost_excl_reduce >= 0
            && card.cost_fpp_delta <= 0
        {
            let penetrate = form.force_stamina > 0;
            let base = if penetrate {
                ((form.stamina as i32 - card.cost_pen_custom_reduce as i32).max(0) - card.cost_pen_reduce as i32).max(0)
            } else {
                ((form.stamina as i32 + card.cost_custom_delta as i32).max(0) + card.cost_stam_delta as i32).max(0)
            };
            let listed_raw = if base == 0 {
                0
            } else {
                self.stamina_cost_factor(base as f32).ceil() as i32
            };
            let add = self.layer_val(StatusKind::staminaConsumptionAddFix);
            let down = self.layer_val(StatusKind::staminaConsumptionDownFix);
            let threshold = self.layer_val(StatusKind::staminaReduceChange);
            let mut menu = (listed_raw + add - down).max(0);
            if threshold > 0 && menu <= threshold {
                menu = self.round.settings.stamina_reduce_change;
            }
            let surcharge = (self.st.stance_ty == 1 && self.st.stance_step >= 2 && !self.round.hosted_audition) as i32;
            let hp = if penetrate { menu } else { (menu - self.st.block).max(0) } + surcharge;
            return hp <= self.st.stamina;
        }
        let saved_rng = self.st.rng;
        let ok = (|| -> FR<bool> {
            let (stats, req) = self.card_stats(c)?;
            if !self.can_pay(&stats, req) {
                return Ok(false);
            }
            self.check_trigger_idx(tidx, None)
        })()
        .unwrap_or(false);
        self.st.rng = saved_rng;
        ok
    }

    // ------------------------------------------------------------------
    // Gauges & Scoring
    // ------------------------------------------------------------------
    #[inline]
    fn lesson_buff_mult(&self) -> f32 {
        self.layer_mult(StatusKind::lessonBuffMultiple, true)
    }

    #[inline]
    fn stance_base_permil(&self) -> i32 {
        let s = &self.round.settings;
        match (self.st.stance_ty, self.st.stance_step) {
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
    fn stance_additive(&self) -> i32 {
        match self.st.stance_ty {
            1 => self.layer_val(StatusKind::concentrationLessonAdditive),
            3 => self.layer_val(StatusKind::fullPowerLessonAdditive),
            _ => 0,
        }
    }

    fn calc_add_param(&self, v: i32, opts: ParamOpts) -> i32 {
        if opts.fixed {
            return v;
        }
        if self.has_layer(StatusKind::slump) {
            return 0;
        }
        let mut buff = 1.0f32;
        if self.has_layer(StatusKind::parameterBuff) {
            buff = p(self.round.settings.parameter_buff_permil) - 1.0;
            if self.has_layer(StatusKind::parameterBuffPerTurn) {
                buff += p(self.round.settings.parameter_buff_multiple_per_turn_permil
                    * self.layer_turns(StatusKind::parameterBuff));
            }
            if opts.parameter_buff_scale != 0.0 {
                buff *= opts.parameter_buff_scale;
            }
            buff += 1.0;
        }
        let debuff = if self.has_layer(StatusKind::parameterDebuff) {
            p(self.round.settings.gimmick_parameter_debuff_permil)
        } else {
            1.0
        };
        let src = self.st.effect_source_card;
        let value_add = if src != NONE8 && src == self.st.playing && !self.st.non_lesson_source {
            self.st.cards[src as usize].lesson_val_add as i32
        } else {
            0
        };
        let mut zeal = self.layer_val(StatusKind::zeal);
        if !opts.ignore_gimmick_zeal {
            zeal += self.st.gimmick_zeal;
        }
        if opts.enthusiastic_scale != 0.0 {
            zeal = ceil_f32(zeal as f32 * opts.enthusiastic_scale);
        }
        let base = (ceil_f32(self.st.concentration as f32 * self.lesson_buff_mult()) as i64
            + zeal as i64
            - self.layer_val(StatusKind::lessonDebuff) as i64
            + v as i64
            + value_add as i64)
            .max(0) as f32;
        let pride = if self.has_layer(StatusKind::pride) {
            let per = nz(self.round.settings.lesson_value_multiple_depend_review_or_aggressive_multiple_permil, 20);
            let cap = nz(self.round.settings.lesson_value_multiple_depend_review_or_aggressive_max_permil, 500);
            let g = self.st.review.min(self.st.aggressive);
            p(cap).min(p(per) * g as f32)
        } else {
            0.0
        };
        let down_guard = (1.0 - p(self.layer_val(StatusKind::lessonMultipleDown))).max(0.0);
        let stance = if self.st.stance_ty == 1 || self.st.stance_ty == 3 {
            let s_scale = if self.st.stance_ty == 1 {
                if opts.concentration_scale != 0.0 { opts.concentration_scale } else { 1.0 }
            } else {
                if opts.full_power_scale != 0.0 { opts.full_power_scale } else { 1.0 }
            };
            s_scale * (p(self.stance_additive()) + (p(self.stance_base_permil()) - 1.0)) + 1.0
        } else {
            p(self.stance_base_permil())
        };
        let mut prod = base
            * buff
            * debuff
            * (pride + self.layer_mult(StatusKind::lessonParameterMultiple, false))
            * down_guard
            * stance;
        if self.has_layer(StatusKind::metamorphoseBefore) {
            prod *= p(1000 - self.round.settings.metamorphose_before_parameter_down_permil);
        } else if self.has_layer(StatusKind::metamorphoseAfter) {
            prod *= p(1000 + self.round.settings.metamorphose_after_parameter_up_permil);
        }
        ceil_f32(prod - EPS)
    }

    pub(crate) fn add_parameter(&mut self, v: i32, opts: ParamOpts) -> FR {
        let mut gain = self.calc_add_param(v, opts);
        let turns = self.round.turn_scoring;
        if !turns {
            gain = self.limit_score_gain(gain);
        }
        let target = self.current_target_attr();
        let attr_permil = if target >= 1 && target <= 3 {
            self.round.attr_permils[(target - 1) as usize]
        } else {
            0
        };
        if target == 0 {
            let each = rnd(gain as f64 / 3.0);
            self.st.param[0] += each;
            self.st.param[1] += each;
            self.st.param[2] += each;
        } else {
            self.st.param[(target - 1) as usize] += gain;
        }
        self.st.judge_parameter += gain;
        if turns {
            let tperm = self.permil_for_turn(self.st.turn);
            let factor = if self.round.route_own {
                nz(attr_permil, tperm)
            } else {
                nz(tperm, attr_permil)
            };
            let add = self.limit_score_gain(ceil_f32(gain as f32 * p(factor) - EPS));
            self.st.turn_score += add;
            if target >= 1 && target <= 3 {
                self.st.score_by_attr[(target - 1) as usize] += add;
            }
        }
        self.check_score_limit()
    }

    fn add_score(&mut self, amount: i32) -> FR {
        let value = self.limit_score_gain(amount);
        self.st.judge_parameter += value;
        if self.round.turn_scoring {
            self.st.turn_score += value;
            let t = self.current_target_attr();
            if t >= 1 && t <= 3 {
                self.st.score_by_attr[(t - 1) as usize] += value;
            }
        }
        self.check_score_limit()
    }

    pub(crate) fn calc_add_block(&self, value: i32, rate: f32) -> i32 {
        if value < 1 || self.has_layer(StatusKind::blockRestriction) {
            return 0;
        }
        let eag = self.st.aggressive - self.st.deferred_aggressive;
        let mut add = value + ceil_f32(eag as f32 * rate);
        if add > 0 && !self.has_layer(StatusKind::blockAddDownRestriction) {
            let down = self.round.settings.block_add_down_permil;
            if down != 0 && self.has_layer(StatusKind::blockAddDown) {
                add -= (add as f32 * ((1000.0 - down as f32) / 1000.0) + EPS).floor() as i32;
            }
            add -= self.layer_val(StatusKind::blockAddDownFix).max(0);
        }
        add.max(0)
    }

    pub(crate) fn add_block(&mut self, d: i32) -> FR {
        let before = self.st.block;
        self.st.block = (before + d).max(0);
        if d < 0 {
            self.st.block_consumption_sum += before - self.st.block;
        }
        if self.st.block > before {
            self.fire_watch(WatchKind::Block, self.st.block - before)?;
        }
        Ok(())
    }

    pub(crate) fn add_review(&mut self, v: i32, skip_mod: bool) -> FR {
        let add = if skip_mod {
            v
        } else {
            ceil_f32(
                (self.layer_val(StatusKind::reviewAddFix) as f32 + v as f32)
                    * self.layer_mult(StatusKind::reviewAdditive, false),
            )
        };
        let old = self.st.review;
        let next = (old + add).max(0);
        if next > 0 && old <= 0 {
            self.st.review_grant_turn = (self.st.turn - i32::from(self.start_grant())) as i16;
        }
        self.st.review = next;
        if add > 0 {
            self.fire_watch(WatchKind::Review, add)?;
        }
        Ok(())
    }

    pub(crate) fn add_concentration(&mut self, v: i32) -> FR {
        let op = v + self.metamorphose_buff_add();
        let add = ceil_f32(
            (self.layer_val(StatusKind::lessonBuffAddFix) as f32 + op as f32)
                * self.layer_mult(StatusKind::lessonBuffAdditive, false),
        )
        .max(0);
        self.st.concentration = (self.st.concentration + add).max(0);
        if add > 0 {
            self.fire_watch(WatchKind::LessonBuff, add)?;
        }
        Ok(())
    }

    pub(crate) fn add_aggressive(&mut self, v: i32) -> FR {
        let flat = v as f32 + self.layer_val(StatusKind::aggressiveAddFix) as f32;
        let add = ceil_f32(flat * self.layer_mult(StatusKind::aggressiveAddMultiple, false));
        self.st.aggressive = (self.st.aggressive + add).max(0);
        self.note_batch_aggressive(v, add);
        if self.st.active_enchant == NONE8 {
            self.st.aggressive_pending = true;
        }
        Ok(())
    }

    fn note_batch_aggressive(&mut self, raw: i32, add: i32) {
        if self.st.batch_depth == 0 {
            return;
        }
        let v = match self.round.delay_mode {
            0 => 0,
            1 => raw,
            2 => add - raw,
            _ => add,
        };
        if v > 0 {
            self.st.batch_aggressive += v;
        }
    }

    fn flush_aggressive_hooks(&mut self) -> FR {
        if !self.st.aggressive_pending || self.st.in_aggressive_dispatch {
            return Ok(());
        }
        self.st.aggressive_pending = false;
        self.st.in_aggressive_dispatch = true;
        self.st.batch_depth += 1;
        let res = (|| -> FR {
            self.apply_turn_gimmicks(2)?;
            self.fire_watch(WatchKind::Aggressive, 0)
        })();
        self.st.batch_depth -= 1;
        if self.st.batch_depth == 0 {
            if self.st.batch_aggressive > 0 {
                self.st.deferred_aggressive = self.st.batch_aggressive;
            }
            self.st.batch_aggressive = 0;
        }
        self.st.in_aggressive_dispatch = false;
        self.st.aggressive_pending = false;
        res
    }

    pub(crate) fn add_fpp(&mut self, v: i32) -> FR {
        let gain = ceil_f32(
            (self.layer_val(StatusKind::fullPowerPointAddFix) as f32 + v as f32)
                * self.layer_mult(StatusKind::fullPowerPointAdditive, false),
        );
        let before = self.st.full_power_point;
        self.st.full_power_point = (before + gain).max(0);
        self.st.full_power_point_sum += self.st.full_power_point - before;
        if gain > 0 {
            self.fire_watch(WatchKind::FullPowerPoint, gain)?;
        }
        Ok(())
    }

    fn set_stance(&mut self, t: i8, step: i8) -> FR<bool> {
        let cur = self.st.stance_ty;
        let cur_step = self.st.stance_step;
        let locked = self.has_layer(StatusKind::stanceLock);
        let suppress = self.st.suppress_boundary_fp_exit;
        let expiry = cur == 3 && t == 0 && suppress;
        if (t == cur && cur_step >= 2)
            || (cur == 4 && t == 2)
            || (locked && !expiry)
            || (cur == 3 && matches!(t, 1 | 2 | 4))
            || (t == 1 && self.layer_val(StatusKind::stanceLockConcentration) > 0)
            || (t == 3 && self.layer_val(StatusKind::stanceLockFullPower) > 0)
            || (matches!(t, 2 | 4) && self.layer_val(StatusKind::stanceLockPreservation) > 0)
        {
            return Ok(false);
        }
        if matches!(cur, 2 | 4) && !matches!(t, 2 | 4) {
            let rules = &self.round.settings;
            let (plays, block, zeal) = match (cur, cur_step) {
                (4, _) => (
                    rules.over_preservation_release_playable_value_add,
                    rules.over_preservation_release_block_add,
                    rules.over_preservation_release_enthusiastic,
                ),
                (_, 2..) => (
                    rules.preservation_release_playable_value_add2,
                    rules.preservation_release_block_add2,
                    rules.preservation_release_enthusiastic2,
                ),
                _ => (
                    rules.preservation_release_playable_value_add1,
                    rules.preservation_release_block_add1,
                    rules.preservation_release_enthusiastic1,
                ),
            };
            self.add_playable_value(plays, false);
            self.add_block(block)?;
            if cur != 4 || t != 3 {
                let flat = zeal as f32
                    + self.layer_val(StatusKind::enthusiasticAddFix) as f32
                    + self.layer_val(StatusKind::aggressiveAddFix) as f32;
                let add = ceil_f32(
                    flat * (self.layer_mult(StatusKind::enthusiasticMultiple, false)
                        + p(self.layer_val(StatusKind::aggressiveAddMultiple))),
                );
                if add != 0 {
                    self.st.gimmick_enthusiastic += add;
                    self.st.gimmick_zeal += add;
                }
            }
        }
        if cur == 3
            && t != 3
            && self.st.full_power_point >= self.round.settings.full_power_auto_entry
            && !(expiry && (locked || self.layer_val(StatusKind::stanceLockFullPower) > 0))
        {
            self.st.full_power_point = (self.st.full_power_point - self.round.settings.full_power_consume_on_leave).max(0);
        }
        self.st.stance_ty = t;
        self.st.stance_step = if t == 1 || t == 2 {
            (step + i8::from(cur == t)).min(2)
        } else {
            1
        };
        if t == 3 {
            self.add_playable_value(self.round.settings.full_power_playable_value_add, false);
        }
        if cur == 4 && t == 3 {
            let fm = self.fm();
            let sidx = if self.round.hosted_audition {
                fm.full_power_grow_search_hosted
            } else {
                fm.full_power_grow_search_native
            };
            let gid = fm.full_power_grow_id;
            if sidx != NONE16 && gid != NONE16 {
                let mut cands = SmallU16::new();
                self.collect_search_candidates(sidx, false, &mut cands)?;
                for &ch in cands.as_slice() {
                    self.apply_grow_to_card(ch, gid)?;
                }
            }
        }
        self.st.pending_conc = i32::MIN;
        let entry = t == 3 || (t == 1 && cur != 1) || (matches!(t, 2 | 4) && !matches!(cur, 2 | 4));
        if entry {
            self.st.stance_counts[4] += 1;
            if self.playing_card() != NONE16 {
                self.st.stance_counts[5] += 1;
            }
            if t == 4 {
                self.st.stance_counts[3] += 1;
            }
            let slot = match t { 1 => 0, 3 => 2, _ => 1 };
            self.st.stance_counts[slot] += 1;
        }
        if t != 0 {
            self.fire_stance_enchants(t, cur, entry)?;
        }
        if cur == 3 && t != 3 && !suppress {
            self.fire_phase(PhaseKind::ExamStanceChangeFromFullPower, EVT_NONE)?;
        }
        Ok(true)
    }

    // ------------------------------------------------------------------
    // Enchantments (single u64 bitmask scan, ZERO alloc!)
    // ------------------------------------------------------------------
    #[inline(always)]
    fn enchant_def(&self, e: &FastEnchant) -> FastEnchantDef {
        if (e.flags & ENC_IS_OPENING) != 0 {
            self.round.opening_enchants[e.def_idx as usize]
        } else {
            self.fm().enchants[e.def_idx as usize]
        }
    }

    #[inline(always)]
    fn enchant_budget(e: &FastEnchant, turn: i32) -> bool {
        (e.charges < 0 || e.charges > 0)
            && !(e.per_turn_limit > 0 && e.fired_turn as i32 == turn && e.fired_this_turn >= e.per_turn_limit)
    }

    #[inline(always)]
    fn turn_allowed(e: &FastEnchant, turn: i32) -> bool {
        e.fire_turns_mask == 0 || (turn >= 0 && turn < 32 && (e.fire_turns_mask & (1u32 << turn)) != 0)
    }

    #[inline(always)]
    fn has_phase_enchants(&self, ph: PhaseKind) -> bool {
        if self.st.phase_masks[ph as usize] != 0 {
            return true;
        }
        if self.overflow.is_none() {
            return false;
        }
        (self.overflow.as_deref().unwrap().extra_phase_present & (1u32 << (ph as u32))) != 0
    }

    #[inline(always)]
    fn push_phase_queue(&mut self, i: usize) {
        let qn = self.st.phase_queue_len as usize;
        if qn < MAX_ENCHANTS && i < NONE8 as usize && self.overflow.as_deref().is_none_or(|o| o.extra_phase_queue.is_empty()) {
            self.st.phase_queue[qn] = i as u8;
            self.st.phase_queue_len = (qn + 1) as u8;
        } else {
            self.ensure_overflow().extra_phase_queue.push(i as u16);
        }
    }

    #[inline(always)]
    fn take_phase_queue_copy(&mut self, buf: &mut [u8; MAX_ENCHANTS]) -> (usize, bool) {
        let qn = self.st.phase_queue_len as usize;
        if qn > 0 {
            buf[..qn].copy_from_slice(&self.st.phase_queue[..qn]);
            self.st.phase_queue_len = 0;
        }
        if self.overflow.is_none() {
            return (qn, false);
        }
        self.take_phase_queue_ov_tail(qn)
    }

    #[cold]
    #[inline(never)]
    fn take_phase_queue_ov_tail(&mut self, qn: usize) -> (usize, bool) {
        let ov = self.overflow.as_deref_mut().unwrap();
        if ov.extra_phase_queue.is_empty() {
            return (qn, false);
        }
        let tail = std::mem::take(&mut ov.extra_phase_queue);
        ov.saved_phase_queues.push(tail);
        (qn, true)
    }

    fn activate_queued_batch(&mut self, buf: &[u8], has_ov: bool, spend: bool) -> FR {
        if !has_ov {
            return self.activate_batch_u8(buf, spend);
        }
        self.activate_queued_batch_ov(buf, spend)
    }

    #[cold]
    #[inline(never)]
    fn activate_queued_batch_ov(&mut self, buf: &[u8], spend: bool) -> FR {
        let tail = self.overflow.as_deref_mut().unwrap().saved_phase_queues.pop().unwrap_or_default();
        let mut all = Vec::with_capacity(buf.len() + tail.len());
        for &b in buf {
            all.push(b as u16);
        }
        all.extend_from_slice(&tail);
        self.activate_batch(&all, spend)
    }

    #[inline(always)]
    fn clear_phase_queue(&mut self) {
        self.st.phase_queue_len = 0;
        if self.overflow.is_some() {
            self.clear_phase_queue_ov();
        }
    }

    #[cold]
    #[inline(never)]
    fn clear_phase_queue_ov(&mut self) {
        self.overflow.as_deref_mut().unwrap().extra_phase_queue.clear();
    }

    #[inline]
    fn push_pending_grow(&mut self, card: u16, gid: u16) {
        let pn = self.st.pending_grows_len as usize;
        if pn < self.st.pending_grows.len()
            && card < NONE8 as u16
            && self.overflow.as_deref().is_none_or(|o| o.extra_pending_grows.is_empty())
        {
            self.st.pending_grows[pn] = (card as u8, gid);
            self.st.pending_grows_len = (pn + 1) as u8;
        } else {
            self.ensure_overflow().extra_pending_grows.push((card, gid));
        }
    }

    fn enchant_condition_holds(&mut self, i: usize, evt: PhaseEvt, ignore_turns: bool) -> FR<bool> {
        let e = *self.enchant_ref(i);
        if (e.flags & ENC_DEAD) != 0
            || self.st.turn > e.expires_turn as i32
            || (!ignore_turns && !Self::turn_allowed(&e, self.st.turn))
            || (e.per_turn_limit > 0 && e.fired_turn as i32 == self.st.turn && e.fired_this_turn >= e.per_turn_limit)
        {
            return Ok(false);
        }
        let def = self.enchant_def(&e);
        if def.play_search_idx != NONE16 {
            let card = if evt.search != NONE16 {
                evt.search
            } else if evt.card != NONE16 {
                evt.card
            } else {
                self.playing_card()
            };
            if card == NONE16 {
                return Ok(false);
            }
            if !self.card_in_search_with(card, def.play_search_idx, evt.search_form)? {
                return Ok(false);
            }
        }
        if def.lesson_attr != 0 {
            if self.st.turn <= 0
                || (!self.round.extend_last_target && self.st.turn as usize > self.round.n_turn_targets as usize)
                || self.current_target_attr() != def.lesson_attr
            {
                return Ok(false);
            }
        }
        if def.clauses_len > 0 {
            let mut buf = [FastClause { kind: ClauseKind::Unknown, need: 0, negated: false, less: false, search_idx: NONE16 }; 8];
            let len = (def.clauses_len as usize).min(8);
            let s = def.clauses_start as usize;
            if (e.flags & ENC_IS_OPENING) != 0 {
                buf[..len].copy_from_slice(&self.round.opening_enchant_clauses[s..s + len]);
            } else {
                buf[..len].copy_from_slice(&self.fm().clauses[s..s + len]);
            }
            let gate = evt.has_gate.then_some(&evt.gate);
            if !self.check_clauses(&buf[..len], gate, false)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn activate_enchant(&mut self, i: usize) -> FR {
        let e = *self.enchant_ref(i);
        if (e.flags & ENC_DEAD) != 0 {
            return Ok(());
        }
        let turn = self.st.turn;
        {
            let em = self.enchant_mut(i);
            if em.fired_turn as i32 == turn {
                em.fired_this_turn += 1;
            } else {
                em.fired_turn = turn as i16;
                em.fired_this_turn = 1;
            }
        }
        let def = self.enchant_def(&e);
        if def.effects_len == 0 && def.grows_len == 0 {
            return Ok(());
        }
        let mut effs = [0u16; 16];
        let len = (def.effects_len as usize).min(16);
        let s = def.effects_start as usize;
        if len > 0 {
            if (e.flags & ENC_IS_OPENING) != 0 {
                effs[..len].copy_from_slice(&self.round.opening_enchant_effects[s..s + len]);
            } else {
                effs[..len].copy_from_slice(&self.fm().enchant_effects[s..s + len]);
            }
        }
        let prev = self.st.active_enchant;
        self.st.active_enchant = i.min(NONE8 as usize - 1) as u8;
        let card = self.enchant_owner(i);
        let res = (|| -> FR {
            for k in 0..len {
                if (self.enchant_ref(i).flags & ENC_DEAD) != 0 {
                    break;
                }
                self.apply_effect_idx(effs[k], card)?;
            }
            Ok(())
        })();
        self.st.active_enchant = prev;
        res?;
        if card != NONE16 && (self.enchant_ref(i).flags & ENC_DEAD) == 0 && def.grows_len > 0 {
            let mut gids = [0u16; 8];
            let gl = (def.grows_len as usize).min(8);
            let gs = def.grows_start as usize;
            if (e.flags & ENC_IS_OPENING) != 0 {
                gids[..gl].copy_from_slice(&self.round.opening_enchant_grows[gs..gs + gl]);
            } else {
                gids[..gl].copy_from_slice(&self.fm().enchant_grows[gs..gs + gl]);
            }
            for k in 0..gl {
                if self.playing_card() == card {
                    self.push_pending_grow(card, gids[k]);
                } else {
                    self.apply_grow_to_card(card, gids[k])?;
                }
            }
        }
        self.check_score_limit()
    }

    #[inline(always)]
    fn fire_phase_slot_matches(&mut self, ph: PhaseKind, evt: PhaseEvt, boundary: bool, i: usize) -> FR<bool> {
        let e = *self.enchant_ref(i);
        if (e.flags & ENC_DEAD) != 0 { return Ok(false); }
        if ph == PhaseKind::ExamCardMoveLost && self.st.active_enchant != NONE8 {
            return Ok(false);
        }
        let owner = self.enchant_owner(i);
        if evt.from_card >= 0 {
            let want = evt.from_card != 0;
            let is_card = owner != NONE16 && (e.flags & ENC_ENCORE) == 0;
            if want != is_card { return Ok(false); }
        }
        let def = self.enchant_def(&e);
        if evt.card != NONE16 && def.play_search_idx != NONE16 {
            let sc = if evt.search != NONE16 { evt.search } else { evt.card };
            if !self.card_in_search_with(sc, def.play_search_idx, evt.search_form)? {
                return Ok(false);
            }
        }
        if boundary {
            let age = self.st.turn - e.reg_turn as i32;
            if def.value == 0 || age <= 0 || age % def.value != 0 { return Ok(false); }
        }
        if ph == PhaseKind::ExamTurnTimer && self.st.turn != def.value {
            return Ok(false);
        }
        if !self.enchant_condition_holds(i, evt, false)? {
            return Ok(false);
        }
        if def.watch_attr != 0 && self.current_target_attr() != def.watch_attr {
            return Ok(false);
        }
        if !Self::enchant_budget(self.enchant_ref(i), self.st.turn) {
            return Ok(false);
        }
        if owner != NONE16
            && (e.flags & ENC_ENCORE) == 0
            && !boundary
            && ph != PhaseKind::ExamCardPlay
            && ph != PhaseKind::ExamStanceChangeFromFullPower
            && def.play_search_is_self
            && owner != evt.card
        {
            return Ok(false);
        }
        Ok(true)
    }

    pub(crate) fn fire_phase(&mut self, ph: PhaseKind, evt: PhaseEvt) -> FR {
        let mut m = self.st.phase_masks[ph as usize];
        let has_extra = if self.overflow.is_none() {
            false
        } else {
            (self.overflow.as_deref().unwrap().extra_phase_present & (1u32 << (ph as u32))) != 0
        };
        if m == 0 && !has_extra {
            return Ok(());
        }
        if has_extra {
            return self.fire_phase_ov(ph, evt);
        }
        let mut cands = [0u8; MAX_ENCHANTS];
        let mut cn = 0usize;
        let boundary = ph == PhaseKind::ExamTurnInterval || ph == PhaseKind::ExamEndTurnInterval;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.fire_phase_slot_matches(ph, evt, boundary, i)? {
                cands[cn] = i as u8;
                cn += 1;
            }
        }
        if cn == 0 {
            return Ok(());
        }
        if evt.queue {
            for k in 0..cn {
                self.push_phase_queue(cands[k] as usize);
            }
            return Ok(());
        }
        self.activate_batch_u8(&cands[..cn], true)
    }

    fn activate_batch_u8(&mut self, batch: &[u8], spend: bool) -> FR {
        if batch.is_empty() {
            return Ok(());
        }
        let prev_def = self.st.defer_score_limit;
        self.st.defer_score_limit = true;
        let mut err = Ok(());
        for &i_u8 in batch {
            let i = i_u8 as usize;
            if spend {
                let em = &mut self.st.enchants[i];
                if em.charges > 0 {
                    em.charges -= 1;
                }
            }
            if let Err(e) = self.activate_enchant(i) {
                err = Err(e);
                break;
            }
        }
        self.st.defer_score_limit = prev_def;
        err?;
        self.check_score_limit()
    }

    #[cold]
    #[inline(never)]
    fn fire_phase_ov(&mut self, ph: PhaseKind, evt: PhaseEvt) -> FR {
        let mut m = self.st.phase_masks[ph as usize];
        let mut cands = Vec::with_capacity(64);
        let boundary = ph == PhaseKind::ExamTurnInterval || ph == PhaseKind::ExamEndTurnInterval;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.fire_phase_slot_matches(ph, evt, boundary, i)? {
                cands.push(i as u16);
            }
        }
        let total = self.enchant_count();
        for i in MAX_ENCHANTS..total {
            if self.enchant_ref(i).phase == ph as u8 && self.fire_phase_slot_matches(ph, evt, boundary, i)? {
                cands.push(i as u16);
            }
        }
        if cands.is_empty() {
            return Ok(());
        }
        if evt.queue {
            for &idx in &cands {
                self.push_phase_queue(idx as usize);
            }
            return Ok(());
        }
        self.activate_batch(&cands, true)
    }

    fn activate_batch(&mut self, batch: &[u16], spend: bool) -> FR {
        if batch.is_empty() {
            return Ok(());
        }
        let prev_def = self.st.defer_score_limit;
        self.st.defer_score_limit = true;
        let mut err = Ok(());
        for &i_u16 in batch {
            let i = i_u16 as usize;
            if spend {
                let em = self.enchant_mut(i);
                if em.charges > 0 {
                    em.charges -= 1;
                }
            }
            if let Err(e) = self.activate_enchant(i) {
                err = Err(e);
                break;
            }
        }
        self.st.defer_score_limit = prev_def;
        err?;
        self.check_score_limit()
    }

    fn tick_phase(&mut self, ph: PhaseKind, evt: PhaseEvt) -> FR {
        if !self.has_phase_enchants(ph) {
            return Ok(());
        }
        if ph == PhaseKind::ExamAggressiveUpInterval && (self.st.in_gimmick || self.st.scheduled_src != 0) {
            return Ok(());
        }
        let has_extra = self.overflow.is_some()
            && (self.overflow.as_deref().unwrap().extra_phase_present & (1u32 << (ph as u32))) != 0;
        if has_extra {
            return self.tick_phase_ov(ph, evt);
        }
        let after = ph == PhaseKind::ExamPlayCountIntervalAfter;
        let start = ph == PhaseKind::StartPlay;
        let mut batch = [0u8; MAX_ENCHANTS];
        let mut bn = 0usize;
        let mut next = 0usize;
        loop {
            let m = self.st.phase_masks[ph as usize];
            let shifted = if m != 0 && next < 64 { m & (!0u64 << next) } else { 0 };
            if shifted == 0 {
                break;
            }
            let i = shifted.trailing_zeros() as usize;
            next = i + 1;
            let e = self.st.enchants[i];
            if (e.flags & ENC_DEAD) != 0 || !Self::enchant_budget(&e, self.st.turn) {
                continue;
            }
            let def = self.enchant_def(&e);
            if ph == PhaseKind::ExamPlayTurnCountInterval {
                let turn = self.st.turn;
                let cnt = {
                    let em = &mut self.st.enchants[i];
                    if em.count_turn as i32 != turn {
                        em.count_turn = turn as i8;
                        em.count = 0;
                    }
                    em.count += 1;
                    em.count as i32
                };
                if def.value > 0 && cnt % def.value != 0 { continue; }
                if !self.enchant_condition_holds(i, evt, false)? { continue; }
                if self.st.enchants[i].charges > 0 { self.st.enchants[i].charges -= 1; }
                self.activate_enchant(i)?;
                continue;
            }
            if start {
                if (e.flags & (ENC_FROM_ITEM | ENC_FROM_DRINK)) == 0 && e.reg_turn as i32 == self.st.turn {
                    continue;
                }
                if evt.card == NONE16 && self.playing_card() == NONE16 && def.play_search_idx != NONE16 {
                    continue;
                }
                if e.last_start_turn as i32 == self.st.turn {
                    continue;
                }
                self.st.enchants[i].last_start_turn = self.st.turn as i8;
            }
            if after && (e.flags & ENC_PENDING) != 0 {
                self.st.enchants[i].flags &= !ENC_PENDING;
                continue;
            }
            let interval = def.value > 1 || matches!(ph, PhaseKind::ExamPlayCountInterval | PhaseKind::ExamPlayCountIntervalAfter | PhaseKind::ExamAggressiveUpInterval);
            let ignore_turns = if evt.ignore_turns >= 0 { evt.ignore_turns != 0 } else { interval };
            if self.enchant_condition_holds(i, evt, ignore_turns)? {
                self.st.enchants[i].count += 1;
            } else if !after {
                continue;
            }
            let cnt = self.st.enchants[i].count as i32;
            if cnt <= 0 || cnt % def.value.max(1) != 0 { continue; }
            if after {
                let mut live_evt = evt;
                live_evt.has_gate = true;
                live_evt.gate = self.capture_gate();
                if !self.enchant_condition_holds(i, live_evt, evt.ignore_after)? {
                    continue;
                }
            }
            if !Self::turn_allowed(&self.st.enchants[i], self.st.turn)
                || !Self::enchant_budget(&self.st.enchants[i], self.st.turn)
            {
                continue;
            }
            if self.st.enchants[i].charges > 0 {
                self.st.enchants[i].charges -= 1;
            }
            if evt.queue {
                self.push_phase_queue(i);
            } else if start {
                batch[bn] = i as u8;
                bn += 1;
            } else {
                self.activate_enchant(i)?;
            }
        }
        self.activate_batch_u8(&batch[..bn], false)
    }

    #[cold]
    #[inline(never)]
    fn tick_phase_ov(&mut self, ph: PhaseKind, evt: PhaseEvt) -> FR {
        let after = ph == PhaseKind::ExamPlayCountIntervalAfter;
        let start = ph == PhaseKind::StartPlay;
        let mut batch: Vec<u16> = Vec::new();
        let mut next = 0usize;
        loop {
            let i = if next < MAX_ENCHANTS {
                let m = self.st.phase_masks[ph as usize];
                let shifted = if m != 0 && next < 64 { m & (!0u64 << next) } else { 0 };
                if shifted != 0 {
                    shifted.trailing_zeros() as usize
                } else {
                    next = MAX_ENCHANTS;
                    continue;
                }
            } else {
                let has_extra = self
                    .overflow
                    .as_deref()
                    .is_some_and(|o| (o.extra_phase_present & (1u32 << (ph as u32))) != 0);
                if !has_extra {
                    break;
                }
                let total = self.enchant_count();
                let mut found = None;
                for k in next..total {
                    if self.enchant_ref(k).phase == ph as u8 {
                        found = Some(k);
                        break;
                    }
                }
                match found {
                    Some(k) => k,
                    None => break,
                }
            };
            next = i + 1;
            let e = *self.enchant_ref(i);
            if (e.flags & ENC_DEAD) != 0 || !Self::enchant_budget(&e, self.st.turn) {
                continue;
            }
            let def = self.enchant_def(&e);
            if ph == PhaseKind::ExamPlayTurnCountInterval {
                let turn = self.st.turn;
                let cnt = {
                    let em = self.enchant_mut(i);
                    if em.count_turn as i32 != turn {
                        em.count_turn = turn as i8;
                        em.count = 0;
                    }
                    em.count += 1;
                    em.count as i32
                };
                if def.value > 0 && cnt % def.value != 0 { continue; }
                if !self.enchant_condition_holds(i, evt, false)? { continue; }
                if self.enchant_ref(i).charges > 0 { self.enchant_mut(i).charges -= 1; }
                self.activate_enchant(i)?;
                continue;
            }
            if start {
                if (e.flags & (ENC_FROM_ITEM | ENC_FROM_DRINK)) == 0 && e.reg_turn as i32 == self.st.turn {
                    continue;
                }
                if evt.card == NONE16 && self.playing_card() == NONE16 && def.play_search_idx != NONE16 {
                    continue;
                }
                if e.last_start_turn as i32 == self.st.turn {
                    continue;
                }
                let turn = self.st.turn as i8;
                self.enchant_mut(i).last_start_turn = turn;
            }
            if after && (e.flags & ENC_PENDING) != 0 {
                self.enchant_mut(i).flags &= !ENC_PENDING;
                continue;
            }
            let interval = def.value > 1 || matches!(ph, PhaseKind::ExamPlayCountInterval | PhaseKind::ExamPlayCountIntervalAfter | PhaseKind::ExamAggressiveUpInterval);
            let ignore_turns = if evt.ignore_turns >= 0 { evt.ignore_turns != 0 } else { interval };
            if self.enchant_condition_holds(i, evt, ignore_turns)? {
                self.enchant_mut(i).count += 1;
            } else if !after {
                continue;
            }
            let cnt = self.enchant_ref(i).count as i32;
            if cnt <= 0 || cnt % def.value.max(1) != 0 { continue; }
            if after {
                let mut live_evt = evt;
                live_evt.has_gate = true;
                live_evt.gate = self.capture_gate();
                if !self.enchant_condition_holds(i, live_evt, evt.ignore_after)? {
                    continue;
                }
            }
            if !Self::turn_allowed(self.enchant_ref(i), self.st.turn)
                || !Self::enchant_budget(self.enchant_ref(i), self.st.turn)
            {
                continue;
            }
            if self.enchant_ref(i).charges > 0 {
                self.enchant_mut(i).charges -= 1;
            }
            if evt.queue {
                self.push_phase_queue(i);
            } else if start {
                batch.push(i as u16);
            } else {
                self.activate_enchant(i)?;
            }
        }
        self.activate_batch(&batch, false)
    }

    fn fire_stance_enchants(&mut self, ty: i8, prev: i8, entry: bool) -> FR {
        if self.st.active_enchant != NONE8 || self.st.scheduled_src == 1 {
            return Ok(());
        }
        let typed = match ty {
            1 => Some(PhaseKind::ExamStanceChangeConcentration),
            2 | 4 => Some(PhaseKind::ExamStanceChangePreservation),
            3 => Some(PhaseKind::ExamStanceChangeFullPower),
            _ => None,
        };
        let mut next = 0usize;
        loop {
            let i = if next < MAX_ENCHANTS {
                let mut m = 0u64;
                if let Some(tp) = typed { m |= self.st.phase_masks[tp as usize]; }
                if entry { m |= self.st.phase_masks[PhaseKind::ExamStanceChangeCountInterval as usize]; }
                let shifted = if m != 0 && next < 64 { m & (!0u64 << next) } else { 0 };
                if shifted != 0 {
                    shifted.trailing_zeros() as usize
                } else {
                    next = MAX_ENCHANTS;
                    continue;
                }
            } else {
                let mut mask32 = 0u32;
                if let Some(tp) = typed { mask32 |= 1u32 << (tp as u32); }
                if entry { mask32 |= 1u32 << (PhaseKind::ExamStanceChangeCountInterval as u32); }
                let has_extra = self.overflow.as_deref().is_some_and(|o| (o.extra_phase_present & mask32) != 0);
                if !has_extra {
                    break;
                }
                let total = self.enchant_count();
                let mut found = None;
                for k in next..total {
                    let ph = self.enchant_ref(k).phase;
                    if (ph as usize) < PHASE_COUNT && (mask32 & (1u32 << (ph as u32))) != 0 {
                        found = Some(k);
                        break;
                    }
                }
                match found {
                    Some(k) => k,
                    None => break,
                }
            };
            next = i + 1;
            let e = *self.enchant_ref(i);
            if (e.flags & ENC_DEAD) != 0 { continue; }
            let ph = e.phase;
            let interval = ph == PhaseKind::ExamStanceChangeCountInterval as u8;
            let owner = self.enchant_owner(i);
            if (owner != NONE16 && self.st.turn == 0)
                || !((entry && interval) || typed.is_some_and(|tp| ph == tp as u8))
            {
                continue;
            }
            let def = self.enchant_def(&e);
            if ty != 3 && typed.is_some_and(|tp| ph == tp as u8) {
                let step = if ty == 4 { 3 } else { self.st.stance_step as i32 };
                let same = prev == ty || (matches!(ty, 2 | 4) && matches!(prev, 2 | 4));
                if if def.value > 0 { def.value != step } else { same } { continue; }
            }
            if !self.enchant_condition_holds(i, EVT_NONE, false)? { continue; }
            if def.watch_attr != 0 && self.current_target_attr() != def.watch_attr { continue; }
            if def.value > 1 && interval {
                let inc = if owner != NONE16 { 2 } else { 1 };
                self.enchant_mut(i).count += inc;
                if (self.enchant_ref(i).count as i32) % def.value != 0 { continue; }
            }
            if !Self::enchant_budget(self.enchant_ref(i), self.st.turn) { continue; }
            if self.enchant_ref(i).charges > 0 { self.enchant_mut(i).charges -= 1; }
            self.activate_enchant(i)?;
        }
        Ok(())
    }

    #[inline]
    fn fire_watch(&mut self, watch: WatchKind, amount: i32) -> FR {
        if (self.st.watch_present & (1u8 << (watch as u8))) == 0
            || self.st.in_status_change
            || self.st.active_enchant != NONE8
            || self.st.in_gimmick
            || self.st.scheduled_src != 0
        {
            return Ok(());
        }
        self.fire_watch_slow(watch, amount)
    }

    #[cold]
    #[inline(never)]
    fn fire_watch_slow(&mut self, watch: WatchKind, amount: i32) -> FR {
        self.st.in_status_change = true;
        let res = (|| -> FR {
            let ne = self.enchant_count();
            for i in 0..ne {
                let e = *self.enchant_ref(i);
                if (e.flags & ENC_DEAD) != 0 { continue; }
                let def = self.enchant_def(&e);
                if def.watch != watch
                    || (def.phase != PhaseKind::ExamReviewUpInterval
                        && def.phase != PhaseKind::ExamStatusChange
                        && def.phase != PhaseKind::Other)
                {
                    continue;
                }
                if !Self::enchant_budget(&e, self.st.turn) { continue; }
                if def.phase == PhaseKind::ExamReviewUpInterval {
                    if amount <= 0 || def.value <= 0 { continue; }
                    self.enchant_mut(i).count += 1;
                    if (self.enchant_ref(i).count as i32) % def.value != 0 {
                        continue;
                    }
                } else if def.value != 0 && amount < def.value {
                    continue;
                }
                if !self.enchant_condition_holds(i, EVT_NONE, false)? { continue; }
                if def.watch_attr != 0 && self.current_target_attr() != def.watch_attr { continue; }
                if self.enchant_ref(i).charges > 0 { self.enchant_mut(i).charges -= 1; }
                self.activate_enchant(i)?;
            }
            Ok(())
        })();
        self.st.in_status_change = false;
        res
    }

    pub(crate) fn register_enchant_for_card(&mut self, def_idx: u16, card: u16) -> FR {
        self.register_enchant(def_idx, card, false, false, 0, 0, 0)
    }

    fn register_enchant(&mut self, def_idx: u16, card: u16, from_drink: bool, encore: bool, charges_override: i16, per_turn: i8, effect_turn: i16) -> FR {
        if def_idx == NONE16 {
            return self.record_unmodeled("effect references unavailable status enchant");
        }
        let def = self.fm().enchants[def_idx as usize];
        if def.phase == PhaseKind::Other && def.watch == WatchKind::None && def.trigger_idx != NONE16 {
            self.record_unmodeled("enchant trigger uses unmodeled phase")?;
        }
        let idx = self.enchant_count();
        let mut flags = ENC_PENDING;
        if from_drink { flags |= ENC_FROM_DRINK; }
        if encore { flags |= ENC_ENCORE; }
        if card != NONE16 { flags |= ENC_CARD_PROVIDED; }
        let charges = if charges_override != 0 { charges_override } else { def.default_charges };
        let turns = effect_turn;
        let expires = if turns > 0 {
            let early = !self.st.in_turn_end
                && (self.st.in_turn_boundary || self.st.in_turn_start || self.st.turn_start_stance_trans);
            (self.st.turn + turns as i32 - i32::from(early)).min(i16::MAX as i32) as i16
        } else {
            i16::MAX
        };
        let owner_u8 = if card == NONE16 {
            NONE8
        } else if card < NONE8 as u16 {
            card as u8
        } else {
            self.ensure_overflow().enchant_owners_ov.push((idx, card));
            NONE8
        };
        let fe = FastEnchant {
            def_idx,
            phase: def.phase as u8,
            flags,
            owner_card: owner_u8,
            per_turn_limit: if per_turn > 0 { per_turn } else { def.per_turn_limit },
            charges,
            count: 0,
            reg_turn: self.st.turn as i16,
            fired_turn: -1,
            fired_this_turn: 0,
            count_turn: -1,
            last_start_turn: -1,
            expires_turn: expires,
            fire_turns_mask: 0,
        };
        if idx < MAX_ENCHANTS && self.overflow.as_deref().is_none_or(|o| o.extra_enchants.is_empty()) {
            self.st.enchants[idx] = fe;
            if (def.phase as usize) < PHASE_COUNT {
                self.st.phase_masks[def.phase as usize] |= 1u64 << idx;
            }
            self.st.n_enchants = (idx + 1) as u8;
        } else {
            let ov = self.ensure_overflow();
            if (def.phase as usize) < PHASE_COUNT {
                ov.extra_phase_present |= 1u32 << (def.phase as u32);
            }
            ov.extra_enchants.push(fe);
        }
        if def.watch != WatchKind::None
            && (def.phase == PhaseKind::ExamReviewUpInterval
                || def.phase == PhaseKind::ExamStatusChange
                || def.phase == PhaseKind::Other)
        {
            self.st.watch_present |= 1u8 << (def.watch as u8);
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Pools, Draw, Move, Shuffle, Support Upgrades (inline + cold overflow)
    // ------------------------------------------------------------------
    fn shuffle_u16_slice(&mut self, slice: &mut [u16]) {
        let n = slice.len();
        for i in (1..n).rev() {
            let j = self.next_rand((i + 1) as u32) as usize;
            slice.swap(i, j);
        }
    }

    fn shuffle_deck(&mut self) {
        if O::ENABLED {
            self.observer.on_deck_audit(crate::DECK_AUDIT_NONTOP);
        }
        if self.has_pool_overflow() {
            self.shuffle_deck_overflow();
            return;
        }
        let n = self.st.deck_len as usize;
        for i in (1..n).rev() {
            let j = self.next_rand((i + 1) as u32) as usize;
            self.st.deck.swap(i, j);
        }
    }

    #[cold]
    #[inline(never)]
    fn shuffle_deck_overflow(&mut self) {
        let mut deck = std::mem::take(&mut self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().deck);
        self.shuffle_u16_slice(&mut deck);
        self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().deck = deck;
    }

    #[cold]
    #[inline(never)]
    fn refill_from_future(&mut self) {
        loop {
            if self.deck_len() > 0 {
                break;
            }
            let next_layer = self
                .overflow
                .as_deref_mut()
                .and_then(|ov| (!ov.future_deck.is_empty()).then(|| ov.future_deck.remove(0)));
            let Some(mut layer) = next_layer else {
                break;
            };
            self.shuffle_u16_slice(&mut layer);
            if self.has_pool_overflow() || layer.len() > MAX_CARDS || layer.iter().any(|&c| c >= NONE8 as u16) {
                self.promote_pools_to_overflow().deck = layer;
            } else {
                for (i, &c) in layer.iter().enumerate() {
                    self.st.deck[i] = c as u8;
                }
                self.st.deck_len = layer.len() as u8;
            }
        }
    }

    fn shuffle_grave_into_deck(&mut self) -> FR {
        if self.has_pool_overflow() || (self.st.deck_len as usize + self.st.grave_len as usize > MAX_CARDS) {
            let p = self.promote_pools_to_overflow();
            let mut g = std::mem::take(&mut p.grave);
            p.deck.append(&mut g);
            self.shuffle_deck_overflow();
            return Ok(());
        }
        let g = self.st.grave_len as usize;
        if g > 0 {
            let d = self.st.deck_len as usize;
            self.st.deck[d..d + g].copy_from_slice(&self.st.grave[..g]);
            self.st.deck_len = (d + g) as u8;
            self.st.grave_len = 0;
        }
        self.shuffle_deck();
        Ok(())
    }

    fn shuffle_lost_into_deck(&mut self) -> FR {
        if self.has_pool_overflow() || (self.st.deck_len as usize + self.st.lost_len as usize > MAX_CARDS) {
            let p = self.promote_pools_to_overflow();
            let mut l = std::mem::take(&mut p.lost);
            p.deck.append(&mut l);
            self.shuffle_deck_overflow();
            return Ok(());
        }
        let l = self.st.lost_len as usize;
        if l > 0 {
            let d = self.st.deck_len as usize;
            self.st.deck[d..d + l].copy_from_slice(&self.st.lost[..l]);
            self.st.deck_len = (d + l) as u8;
            self.st.lost_len = 0;
        }
        self.shuffle_deck();
        Ok(())
    }

    #[inline(always)]
    fn can_roll_arrival_support_upgrades(&self) -> bool {
        self.st.active_enchant == NONE8
            && !self.st.in_turn_start
            && !self.st.in_gimmick
            && (!self.st.in_scheduled || self.st.scheduled_src != 1)
    }

    fn draw(&mut self, count: i32, is_turn_start: bool) -> FR {
        let req = (count.max(0) as usize).min(self.hand_slots());
        if req == 0 {
            return Ok(());
        }
        let has_future = self.overflow.as_deref().is_some_and(|o| !o.future_deck.is_empty());
        if self.has_pool_overflow() || has_future || req > 16 || self.st.hand_len as usize + req > self.st.hand.len() {
            return self.draw_overflow(req, is_turn_start);
        }
        let h = self.st.hand_len as usize;
        let mut drawn = [0u16; 16];
        let mut dn = 0usize;
        while dn < req {
            if self.st.deck_len == 0 {
                if !self.round.grave_recycle || self.st.grave_len == 0 {
                    break;
                }
                self.shuffle_grave_into_deck()?;
                if self.has_pool_overflow() {
                    // Spill remaining draw into overflow path
                    self.st.hand[h..h + dn].iter_mut().enumerate().for_each(|(i, s)| *s = drawn[i] as u8);
                    self.st.hand_len = (h + dn) as u8;
                    if !self.round.supports.is_empty() && self.can_roll_arrival_support_upgrades() {
                        self.check_support_upgrades(&drawn[..dn])?;
                    }
                    for i in 0..dn {
                        self.apply_card_move_trigger(drawn[i], crate::master::MOVE_TRIG_HAND, is_turn_start)?;
                    }
                    return self.draw_overflow(req - dn, is_turn_start);
                }
                if self.st.deck_len == 0 {
                    break;
                }
            }
            let take = (req - dn).min(self.st.deck_len as usize);
            for k in 0..take {
                drawn[dn + k] = self.st.deck[k] as u16;
            }
            let rem = self.st.deck_len as usize - take;
            self.st.deck.copy_within(take..take + rem, 0);
            self.st.deck_len = rem as u8;
            dn += take;
        }
        if O::ENABLED && dn > 0 {
            self.observer.on_deck_audit(crate::DECK_AUDIT_DREW);
        }
        for k in 0..dn {
            self.st.hand[h + k] = drawn[k] as u8;
        }
        self.st.hand_len = (h + dn) as u8;
        if !self.round.supports.is_empty() && self.can_roll_arrival_support_upgrades() {
            self.check_support_upgrades(&drawn[..dn])?;
        }
        for i in 0..dn {
            self.apply_card_move_trigger(drawn[i], crate::master::MOVE_TRIG_HAND, is_turn_start)?;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn draw_overflow(&mut self, req: usize, is_turn_start: bool) -> FR {
        self.promote_pools_to_overflow();
        let mut drawn: Vec<u16> = Vec::with_capacity(req);
        while drawn.len() < req {
            if self.deck_len() == 0 {
                self.refill_from_future();
            }
            if self.deck_len() == 0 {
                if !self.round.grave_recycle || self.grave_len() == 0 {
                    break;
                }
                self.shuffle_grave_into_deck()?;
                if self.deck_len() == 0 {
                    break;
                }
            }
            let take = (req - drawn.len()).min(self.deck_len());
            let p = self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap();
            drawn.extend(p.deck.drain(..take));
        }
        if drawn.is_empty() {
            return Ok(());
        }
        if O::ENABLED {
            self.observer.on_deck_audit(crate::DECK_AUDIT_DREW);
        }
        self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().hand.extend_from_slice(&drawn);
        if !self.round.supports.is_empty() && self.can_roll_arrival_support_upgrades() {
            self.check_support_upgrades(&drawn)?;
        }
        for &c in &drawn {
            self.apply_card_move_trigger(c, crate::master::MOVE_TRIG_HAND, is_turn_start)?;
        }
        Ok(())
    }

    fn apply_card_move_trigger(&mut self, c: u16, want_trig: u8, defer: bool) -> FR {
        let card = *self.card_ref(c);
        if card.move_used_turn as i32 == self.st.turn {
            return Ok(());
        }
        let form = self.fm().forms[card.form_idx as usize];
        if form.move_trigger_type != want_trig || form.moves_len == 0 {
            return Ok(());
        }
        if O::ENABLED
            && want_trig == crate::master::MOVE_TRIG_HAND
            && (self.observer.deck_audit_flags() & crate::DECK_AUDIT_DREW) != 0
        {
            self.observer.on_deck_audit(crate::DECK_AUDIT_HAND_AFTER_DRAW);
        }
        let mut effs = [0u16; 8];
        let mut en = 0usize;
        let ms = form.moves_start as usize;
        let ml = (form.moves_len as usize).min(8);
        for k in 0..ml {
            let link = self.fm().move_links[ms + k];
            if link.trigger_idx != NONE16 && !self.check_trigger_idx(link.trigger_idx, None)? {
                continue;
            }
            effs[en] = link.effect_idx;
            en += 1;
        }
        if en == 0 {
            return Ok(());
        }
        if want_trig == crate::master::MOVE_TRIG_HAND && defer {
            let pn = self.st.pending_arrivals_len as usize;
            let in_inline = c < NONE8 as u16 && self.st.pending_arrivals[..pn].contains(&(c as u8));
            let in_ov = self.overflow.as_deref().is_some_and(|o| o.extra_pending_arrivals.contains(&c));
            if !in_inline && !in_ov {
                if pn < self.st.pending_arrivals.len()
                    && c < NONE8 as u16
                    && self.overflow.as_deref().is_none_or(|o| o.extra_pending_arrivals.is_empty())
                {
                    self.st.pending_arrivals[pn] = c as u8;
                    self.st.pending_arrivals_len = (pn + 1) as u8;
                } else {
                    self.ensure_overflow().extra_pending_arrivals.push(c);
                }
            }
            return Ok(());
        }
        let turn = self.st.turn as i8;
        self.card_mut(c).move_used_turn = turn;
        let prev_ae = self.st.active_enchant;
        let prev_sc = self.st.in_scheduled;
        let prev_ss = self.st.scheduled_src;
        self.st.active_enchant = NONE8;
        self.st.in_scheduled = false;
        self.st.scheduled_src = 0;
        let mut res = Ok(());
        for k in 0..en {
            if let Err(e) = self.apply_effect_idx(effs[k], c) {
                res = Err(e);
                break;
            }
        }
        self.st.active_enchant = prev_ae;
        self.st.in_scheduled = prev_sc;
        self.st.scheduled_src = prev_ss;
        res?;
        self.flush_aggressive_hooks()?;
        if want_trig == crate::master::MOVE_TRIG_HAND {
            self.drain_force_plays(false)?;
        }
        Ok(())
    }

    fn revert_support_upgrades(&mut self, c: u16) {
        let card = *self.card_ref(c);
        if (card.flags & CARD_HAS_SUPPORT) == 0
            && card.support_len == 0
            && card.effect_levels == 0
            && card.base_up < 0
        {
            return;
        }
        let new_up = if card.base_up >= 0 {
            card.base_up + card.effect_levels
        } else {
            card.up
        };
        let mut new_fi = card.form_idx;
        if new_up != card.up {
            if let Some(fi) = self.master.form_index_of(
                s(&self.master.form_row(card.form_idx as usize)["id"]),
                new_up as i32,
            ) {
                new_fi = fi as u16;
            }
        }
        let cm = self.card_mut(c);
        cm.form_idx = new_fi;
        cm.up = new_up;
        cm.base_up = -1;
        cm.effect_levels = 0;
        cm.support_len = 0;
        cm.flags &= !CARD_HAS_SUPPORT;
        self.apply_custom_up_variant(c);
        let _ = self.arm_card_growth_one(c);
    }

    #[inline(always)]
    fn apply_custom_up_variant(&mut self, c: u16) {
        if self.round.custom_up_variants.is_empty() {
            return;
        }
        let card = *self.card_ref(c);
        if let Some(&v) = self.round.custom_up_variant(card.grown_slot, card.up) {
            let cm = self.card_mut(c);
            cm.custom_plays_start = v.rules_start;
            cm.custom_plays_len = v.rules_len;
            if v.rules_len > 0 {
                cm.flags |= CARD_HAS_CUSTOM_PLAYS;
            } else {
                cm.flags &= !CARD_HAS_CUSTOM_PLAYS;
            }
            cm.play_trigger_override = v.play_trigger;
            if v.play_move != MovePos::Default {
                cm.play_move_override = v.play_move;
            }
        }
    }

    pub(crate) fn arm_card_growth_one(&mut self, c: u16) -> FR {
        let card = *self.card_ref(c);
        let want = self
            .round
            .custom_up_variant(card.grown_slot, card.up)
            .filter(|v| v.growth_enchant != NONE16)
            .map_or(self.fm().forms[card.form_idx as usize].card_enchant, |v| v.growth_enchant);
        if want == NONE16 || want == card.growth_enchant {
            return Ok(());
        }
        let old = card.growth_enchant;
        let mut prior_count = 0i16;
        let mut prior_charges = -1i16;
        let mut has_prior = false;
        let old_default = if old != NONE16 {
            self.fm().enchants[old as usize].default_charges
        } else {
            -1
        };
        if old != NONE16 {
            let total_e = self.enchant_count();
            for i in 0..total_e {
                let e = *self.enchant_ref(i);
                if (e.flags & ENC_DEAD) == 0 && self.enchant_owner(i) == c && (e.flags & ENC_CARD_PROVIDED) != 0 {
                    if !has_prior {
                        prior_count = e.count;
                        prior_charges = e.charges;
                        has_prior = true;
                    }
                    self.enchant_mut(i).flags |= ENC_DEAD;
                    if i < MAX_ENCHANTS && (e.phase as usize) < PHASE_COUNT {
                        self.st.phase_masks[e.phase as usize] &= !(1u64 << i);
                    }
                }
            }
        }
        let idx = self.enchant_count();
        self.register_enchant(want, c, false, false, 0, 0, 0)?;
        self.enchant_mut(idx).flags &= !ENC_PENDING;
        if has_prior {
            self.enchant_mut(idx).count = prior_count;
            let new_def_c = self.fm().enchants[want as usize].default_charges;
            if old_default > 0 && prior_charges >= 0 && new_def_c > 0 {
                let spent = (old_default - prior_charges).max(0);
                self.enchant_mut(idx).charges = (new_def_c - spent).max(0);
            }
        }
        self.card_mut(c).growth_enchant = want;
        Ok(())
    }

    pub(crate) fn check_support_upgrades(&mut self, cards: &[u16]) -> FR {
        let ns = self.round.supports.len();
        if cards.is_empty() || ns == 0 {
            return Ok(());
        }
        for &c in cards {
            if (self.card_ref(c).flags & CARD_HAS_SUPPORT) != 0 {
                self.revert_support_upgrades(c);
            }
        }
        let target = self.current_target_attr();
        let mut elig_buf = [0usize; 16];
        let mut elig_vec = Vec::new();
        for &c in cards {
            let fi = self.card_ref(c).form_idx as usize;
            if (self.fm().forms[fi].flags & FORM_CAN_UPGRADE) == 0 {
                continue;
            }
            let mut en = 0usize;
            elig_vec.clear();
            for si in 0..ns {
                let sc = self.round.supports[si];
                if sc.filter_attr != 0 && sc.filter_attr != target { continue; }
                if sc.id_idx < 16 && (self.st.turn_used_supports & (1u16 << sc.id_idx)) != 0 { continue; }
                if sc.search_idx == NONE16 || self.card_matches_search_form(c, sc.search_idx) {
                    if en < 16 && elig_vec.is_empty() {
                        elig_buf[en] = si;
                        en += 1;
                    } else {
                        if elig_vec.is_empty() {
                            elig_vec.extend_from_slice(&elig_buf[..en]);
                        }
                        elig_vec.push(si);
                    }
                }
            }
            let elig_len = if elig_vec.is_empty() { en } else { elig_vec.len() };
            for k in 0..elig_len {
                let si = if elig_vec.is_empty() { elig_buf[k] } else { elig_vec[k] };
                let sc = self.round.supports[si];
                if O::ENABLED {
                    self.observer.set_in_support_upgrade_roll(true);
                }
                let roll = self.next_rand(1000) as i32;
                if O::ENABLED {
                    self.observer.set_in_support_upgrade_roll(false);
                }
                if roll >= sc.permil as i32 { continue; }
                if sc.id_idx < 16 {
                    self.st.turn_used_supports |= 1u16 << sc.id_idx;
                }
                let cur_fi = self.card_ref(c).form_idx as usize;
                let next_fi = self.fm().forms[cur_fi].upgrade_form;
                if next_fi == NONE16 { continue; }
                let card = self.card_mut(c);
                if card.base_up < 0 {
                    card.base_up = card.up - card.effect_levels;
                }
                card.up += 1;
                card.form_idx = next_fi;
                card.flags |= CARD_HAS_SUPPORT;
                if (card.support_len as usize) < 4 {
                    let sl = card.support_len as usize;
                    card.support_ids[sl] = sc.id_idx;
                    card.support_len = (sl + 1) as u8;
                }
            }
            self.apply_custom_up_variant(c);
            self.arm_card_growth_one(c)?;
        }
        Ok(())
    }

    fn remove_from_all_piles(&mut self, c: u16) {
        if self.overflow.is_some() && self.has_pool_overflow() {
            self.remove_from_all_piles_ov(c);
            return;
        }
        let c8 = c as u8;
        fn remove_one(arr: &mut [u8], len: &mut u8, c: u8) -> bool {
            let n = *len as usize;
            for i in 0..n {
                if arr[i] == c {
                    arr.copy_within(i + 1..n, i);
                    *len = (n - 1) as u8;
                    return true;
                }
            }
            false
        }
        if remove_one(&mut self.st.hand, &mut self.st.hand_len, c8) { return; }
        if remove_one(&mut self.st.deck, &mut self.st.deck_len, c8) { return; }
        if remove_one(&mut self.st.grave, &mut self.st.grave_len, c8) { return; }
        if remove_one(&mut self.st.lost, &mut self.st.lost_len, c8) { return; }
        remove_one(&mut self.st.hold, &mut self.st.hold_len, c8);
    }

    #[cold]
    #[inline(never)]
    fn remove_from_all_piles_ov(&mut self, c: u16) {
        let p = self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap();
        for pile in [&mut p.hand, &mut p.deck, &mut p.grave, &mut p.lost, &mut p.hold] {
            if let Some(pos) = pile.iter().position(|&x| x == c) {
                pile.remove(pos);
                return;
            }
        }
    }

    #[inline]
    fn card_in_any_pile(&self, c: u16) -> bool {
        if self.overflow.is_some() && self.has_pool_overflow() {
            return self.card_in_any_pile_ov(c);
        }
        let c8 = c as u8;
        self.st.hand[..self.st.hand_len as usize].contains(&c8)
            || self.st.deck[..self.st.deck_len as usize].contains(&c8)
            || self.st.grave[..self.st.grave_len as usize].contains(&c8)
            || self.st.lost[..self.st.lost_len as usize].contains(&c8)
            || self.st.hold[..self.st.hold_len as usize].contains(&c8)
    }

    #[cold]
    #[inline(never)]
    fn card_in_any_pile_ov(&self, c: u16) -> bool {
        let p = self.overflow.as_deref().unwrap().pools.as_ref().unwrap();
        p.hand.contains(&c)
            || p.deck.contains(&c)
            || p.grave.contains(&c)
            || p.lost.contains(&c)
            || p.hold.contains(&c)
    }

    fn card_pile_kind(&self, c: u16) -> usize {
        if self.overflow.is_some() && self.has_pool_overflow() {
            return self.card_pile_kind_ov(c);
        }
        let c8 = c as u8;
        if self.st.hand[..self.st.hand_len as usize].contains(&c8) { 0 }
        else if self.st.deck[..self.st.deck_len as usize].contains(&c8) { 1 }
        else if self.st.grave[..self.st.grave_len as usize].contains(&c8) { 2 }
        else if self.st.lost[..self.st.lost_len as usize].contains(&c8) { 3 }
        else if self.st.hold[..self.st.hold_len as usize].contains(&c8) { 4 }
        else { 5 }
    }

    #[cold]
    #[inline(never)]
    fn card_pile_kind_ov(&self, c: u16) -> usize {
        let p = self.overflow.as_deref().unwrap().pools.as_ref().unwrap();
        if p.hand.contains(&c) { 0 }
        else if p.deck.contains(&c) { 1 }
        else if p.grave.contains(&c) { 2 }
        else if p.lost.contains(&c) { 3 }
        else if p.hold.contains(&c) { 4 }
        else { 5 }
    }

    fn move_cards(&mut self, cards: &[u16], dest: MovePos, roll_upgrades: bool) -> FR {
        if cards.is_empty() { return Ok(()); }
        if cards.len() > MAX_CARDS {
            return self.move_cards_norm_ov(cards, dest, roll_upgrades);
        }
        if cards.len() > 1 {
            return self.move_cards_multi(cards, dest, roll_upgrades);
        }
        self.move_cards_body(cards, dest, roll_upgrades)
    }

    fn move_cards_multi(&mut self, cards: &[u16], dest: MovePos, roll_upgrades: bool) -> FR {
        let mut rank = [usize::MAX; 6];
        let mut groups = 0usize;
        let mut previous = 0usize;
        let mut normalize = false;
        for (i, &c) in cards.iter().enumerate() {
            let k = self.card_pile_kind(c);
            if rank[k] == usize::MAX {
                rank[k] = groups;
                groups += 1;
            }
            normalize |= previous > rank[k] || cards[..i].contains(&c);
            previous = rank[k];
        }
        if !normalize {
            return self.move_cards_body(cards, dest, roll_upgrades);
        }
        let mut norm_buf = [0u16; MAX_CARDS];
        let mut norm_len = 0usize;
        for r in 0..groups {
            for &c in cards {
                if rank[self.card_pile_kind(c)] == r && !norm_buf[..norm_len].contains(&c) {
                    norm_buf[norm_len] = c;
                    norm_len += 1;
                }
            }
        }
        self.move_cards_body(&norm_buf[..norm_len], dest, roll_upgrades)
    }

    fn move_cards_body(&mut self, cards: &[u16], dest: MovePos, roll_upgrades: bool) -> FR {
        if O::ENABLED {
            for &c in cards {
                if self.card_pile_kind(c) == 1 {
                    self.observer.on_deck_audit(crate::DECK_AUDIT_NONTOP);
                    break;
                }
            }
            if matches!(dest, MovePos::Deck | MovePos::DeckTop | MovePos::DeckRandom) {
                self.observer.on_deck_audit(crate::DECK_AUDIT_NONTOP);
            }
            if dest == MovePos::Hand
                && (self.observer.deck_audit_flags() & crate::DECK_AUDIT_DREW) != 0
            {
                self.observer.on_deck_audit(crate::DECK_AUDIT_HAND_AFTER_DRAW);
            }
        }
        for &c in cards {
            self.remove_from_all_piles(c);
            self.revert_support_upgrades(c);
        }
        // Check if overflow path is needed
        let need_ov = self.has_pool_overflow()
            || cards.iter().any(|&c| c >= NONE8 as u16)
            || match dest {
                MovePos::Hold => {
                    let cap = self.round.settings.hold_limit.max(0) as usize;
                    let total = self.st.hold_len as usize + cards.len();
                    let ov = total.saturating_sub(cap);
                    cap > self.st.hold.len()
                        || total > MAX_CARDS
                        || self.st.grave_len as usize + ov > MAX_CARDS
                        || (total - ov) > self.st.hold.len()
                }
                MovePos::Hand => {
                    let take_n = self.hand_slots().min(cards.len());
                    let ov = cards.len() - take_n;
                    self.st.hand_len as usize + take_n > self.st.hand.len()
                        || self.st.deck_len as usize + ov > MAX_CARDS
                }
                MovePos::Grave | MovePos::Default => self.st.grave_len as usize + cards.len() > MAX_CARDS,
                MovePos::Lost => self.st.lost_len as usize + cards.len() > MAX_CARDS,
                MovePos::DeckTop | MovePos::DeckRandom | MovePos::Deck => {
                    self.st.deck_len as usize + cards.len() > MAX_CARDS
                }
            };
        if need_ov {
            return self.move_cards_overflow(cards, dest, roll_upgrades);
        }
        if dest == MovePos::Hold {
            let cap = self.round.settings.hold_limit.max(0) as usize;
            let cur0 = self.st.hold_len as usize;
            let total = cur0 + cards.len();
            let mut merged = [0u8; MAX_CARDS];
            merged[..cur0].copy_from_slice(&self.st.hold[..cur0]);
            for (k, &c) in cards.iter().enumerate() {
                merged[cur0 + k] = c as u8;
            }
            let overflow = total.saturating_sub(cap);
            if overflow > 0 {
                let gn = self.st.grave_len as usize;
                self.st.grave[gn..gn + overflow].copy_from_slice(&merged[..overflow]);
                self.st.grave_len = (gn + overflow) as u8;
            }
            let keep = total - overflow;
            self.st.hold[..keep].copy_from_slice(&merged[overflow..total]);
            self.st.hold_len = keep as u8;
            for &c in cards {
                self.apply_card_move_trigger(c, crate::master::MOVE_TRIG_HOLD, false)?;
            }
            return Ok(());
        }
        let mut take_n = cards.len();
        if dest == MovePos::Hand {
            take_n = self.hand_slots().min(cards.len());
            if take_n < cards.len() {
                let overflow = &cards[take_n..];
                let ov = overflow.len();
                let dn = self.st.deck_len as usize;
                self.st.deck.copy_within(0..dn, ov);
                for (k, &c) in overflow.iter().enumerate() {
                    self.st.deck[k] = c as u8;
                }
                self.st.deck_len = (dn + ov) as u8;
            }
            if roll_upgrades && !self.round.supports.is_empty() && self.can_roll_arrival_support_upgrades() {
                self.check_support_upgrades(&cards[..take_n])?;
            }
        }
        let sel = &cards[..take_n];
        for &c in sel {
            self.card_mut(c).flags &= !CARD_HOLD_RELEASE;
        }
        match dest {
            MovePos::Grave | MovePos::Default => {
                let gn = self.st.grave_len as usize;
                for (k, &c) in sel.iter().enumerate() {
                    self.st.grave[gn + k] = c as u8;
                }
                self.st.grave_len = (gn + sel.len()) as u8;
            }
            MovePos::Lost => {
                let ln = self.st.lost_len as usize;
                for (k, &c) in sel.iter().enumerate() {
                    self.st.lost[ln + k] = c as u8;
                }
                self.st.lost_len = (ln + sel.len()) as u8;
                for &c in sel {
                    let mut evt = EVT_NONE;
                    evt.card = c;
                    self.fire_phase(PhaseKind::ExamCardMoveLost, evt)?;
                }
            }
            MovePos::Hand => {
                let hn = self.st.hand_len as usize;
                for (k, &c) in sel.iter().enumerate() {
                    self.st.hand[hn + k] = c as u8;
                }
                self.st.hand_len = (hn + sel.len()) as u8;
                for &c in sel {
                    self.apply_card_move_trigger(c, crate::master::MOVE_TRIG_HAND, false)?;
                }
            }
            MovePos::DeckTop => {
                let dn = self.st.deck_len as usize;
                let sl = sel.len();
                self.st.deck.copy_within(0..dn, sl);
                for (k, &c) in sel.iter().enumerate() {
                    self.st.deck[k] = c as u8;
                }
                self.st.deck_len = (dn + sl) as u8;
            }
            MovePos::DeckRandom => {
                let bound = self.st.deck_len as u32;
                if sel.len() == 1 {
                    let dn = self.st.deck_len as usize;
                    let pos = self.next_rand(bound) as usize;
                    self.st.deck.copy_within(pos..dn, pos + 1);
                    self.st.deck[pos] = sel[0] as u8;
                    self.st.deck_len = (dn + 1) as u8;
                } else {
                    let mut keyed = [(0usize, 0usize, 0u8); MAX_CARDS];
                    let sl = sel.len().min(MAX_CARDS);
                    for k in 0..sl {
                        keyed[k] = (self.next_rand(bound) as usize, k, sel[k] as u8);
                    }
                    keyed[..sl].sort_unstable_by_key(|&(i, o, _)| (i, o));
                    for k in 0..sl {
                        let dn = self.st.deck_len as usize;
                        let pos = keyed[k].0.min(dn);
                        self.st.deck.copy_within(pos..dn, pos + 1);
                        self.st.deck[pos] = keyed[k].2;
                        self.st.deck_len = (dn + 1) as u8;
                    }
                }
            }
            MovePos::Deck => {
                let dn = self.st.deck_len as usize;
                for (k, &c) in sel.iter().enumerate() {
                    self.st.deck[dn + k] = c as u8;
                }
                self.st.deck_len = (dn + sel.len()) as u8;
            }
            MovePos::Hold => unreachable!(),
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn move_cards_norm_ov(&mut self, cards: &[u16], dest: MovePos, roll_upgrades: bool) -> FR {
        let mut rank = [usize::MAX; 6];
        let mut groups = 0usize;
        let mut previous = 0usize;
        let mut normalize = false;
        for (i, &c) in cards.iter().enumerate() {
            let k = self.card_pile_kind(c);
            if rank[k] == usize::MAX {
                rank[k] = groups;
                groups += 1;
            }
            normalize |= previous > rank[k] || cards[..i].contains(&c);
            previous = rank[k];
        }
        let owned;
        let sel: &[u16] = if normalize {
            let mut v = Vec::with_capacity(cards.len());
            for r in 0..groups {
                for &c in cards {
                    if rank[self.card_pile_kind(c)] == r && !v.contains(&c) {
                        v.push(c);
                    }
                }
            }
            owned = v;
            &owned
        } else {
            cards
        };
        for &c in sel {
            self.remove_from_all_piles(c);
            self.revert_support_upgrades(c);
        }
        self.move_cards_overflow(sel, dest, roll_upgrades)
    }

    #[cold]
    #[inline(never)]
    fn move_cards_overflow(&mut self, cards: &[u16], dest: MovePos, roll_upgrades: bool) -> FR {
        self.promote_pools_to_overflow();
        if dest == MovePos::Hold {
            let cap = self.round.settings.hold_limit.max(0) as usize;
            {
                let p = self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap();
                p.hold.extend_from_slice(cards);
                let overflow = p.hold.len().saturating_sub(cap);
                if overflow > 0 {
                    p.grave.extend(p.hold.drain(..overflow));
                }
            }
            for &c in cards {
                self.apply_card_move_trigger(c, crate::master::MOVE_TRIG_HOLD, false)?;
            }
            return Ok(());
        }
        let mut take_n = cards.len();
        if dest == MovePos::Hand {
            take_n = self.hand_slots().min(cards.len());
            if take_n < cards.len() {
                let overflow = &cards[take_n..];
                let p = self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap();
                p.deck.splice(0..0, overflow.iter().copied());
            }
            if roll_upgrades && !self.round.supports.is_empty() && self.can_roll_arrival_support_upgrades() {
                self.check_support_upgrades(&cards[..take_n])?;
            }
        }
        let sel = &cards[..take_n];
        for &c in sel {
            self.card_mut(c).flags &= !CARD_HOLD_RELEASE;
        }
        match dest {
            MovePos::Grave | MovePos::Default => {
                self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().grave.extend_from_slice(sel);
            }
            MovePos::Lost => {
                self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().lost.extend_from_slice(sel);
                for &c in sel {
                    let mut evt = EVT_NONE;
                    evt.card = c;
                    self.fire_phase(PhaseKind::ExamCardMoveLost, evt)?;
                }
            }
            MovePos::Hand => {
                self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().hand.extend_from_slice(sel);
                for &c in sel {
                    self.apply_card_move_trigger(c, crate::master::MOVE_TRIG_HAND, false)?;
                }
            }
            MovePos::DeckTop => {
                self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().deck.splice(0..0, sel.iter().copied());
            }
            MovePos::DeckRandom => {
                let bound = self.deck_len() as u32;
                let mut keyed: Vec<(usize, usize, u16)> = sel
                    .iter()
                    .enumerate()
                    .map(|(k, &c)| (self.next_rand(bound) as usize, k, c))
                    .collect();
                keyed.sort_unstable_by_key(|&(i, o, _)| (i, o));
                let p = self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap();
                for (pos_raw, _, c) in keyed {
                    let pos = pos_raw.min(p.deck.len());
                    p.deck.insert(pos, c);
                }
            }
            MovePos::Deck => {
                self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().deck.extend_from_slice(sel);
            }
            MovePos::Hold => unreachable!(),
        }
        Ok(())
    }

    #[inline]
    fn effect_is_lesson_value(op: EffectOp) -> bool {
        matches!(
            op,
            EffectOp::ExamLesson
                | EffectOp::ExamLessonFix
                | EffectOp::ExamLessonDependBlock
                | EffectOp::ExamLessonDependExamReview
                | EffectOp::ExamLessonDependExamCardPlayAggressive
                | EffectOp::ExamLessonDependParameterBuff
                | EffectOp::ExamLessonDependStamina
                | EffectOp::ExamMultipleLessonBuffLesson
                | EffectOp::ExamLessonAddMultipleParameterBuff
                | EffectOp::ExamLessonDependPlayCardCountSum
                | EffectOp::ExamMultipleEnthusiasticLesson
                | EffectOp::ExamLessonFullPowerPoint
        )
    }

    #[inline]
    fn card_accepts_grow(&self, c: u16, kind: GrowKind) -> bool {
        let fc = self.card_ref(c);
        let fm = self.fm();
        let form = fm.forms[fc.form_idx as usize];
        match kind {
            GrowKind::CostAdd | GrowKind::CostReduce => {
                form.cost_type == COST_STAMINA && form.force_stamina <= 0
            }
            GrowKind::CostPenetrateAdd | GrowKind::CostPenetrateReduce => {
                form.cost_type == COST_STAMINA && form.force_stamina > 0
            }
            GrowKind::BlockAdd
            | GrowKind::BlockReduce
            | GrowKind::LessonAdd
            | GrowKind::LessonReduce
            | GrowKind::LessonCountAdd
            | GrowKind::LessonCountReduce => {
                let accepts_op = |op: EffectOp| match kind {
                    GrowKind::BlockAdd | GrowKind::BlockReduce => op == EffectOp::ExamBlock,
                    _ => Self::effect_is_lesson_value(op),
                };
                if matches!(kind, GrowKind::BlockAdd | GrowKind::BlockReduce)
                    && (form.flags & FORM_HAS_BLOCK) != 0
                {
                    return true;
                }
                let start = form.plays_start as usize;
                let end = start + form.plays_len as usize;
                for link in &fm.play_links[start..end] {
                    if link.effect_idx != NONE16 {
                        let (eff, _) = self.get_effect(link.effect_idx);
                        if accepts_op(eff.op) {
                            return true;
                        }
                    }
                }
                if fc.custom_plays_len > 0 {
                    let rs = fc.custom_plays_start as usize;
                    let re = rs + fc.custom_plays_len as usize;
                    for rule in &self.round.custom_play_rules[rs..re] {
                        if rule.kind == 0 && rule.effect_idx != NONE16 {
                            let (eff, _) = self.get_effect(rule.effect_idx);
                            if accepts_op(eff.op) {
                                return true;
                            }
                        }
                    }
                }
                false
            }
            _ => true,
        }
    }

    pub(crate) fn apply_grow_to_card(&mut self, c: u16, gid: u16) -> FR {
        let g = self.fm().grows[gid as usize];
        let needs_block_target = matches!(g.kind, GrowKind::BlockAdd | GrowKind::BlockReduce);
        // Engine records runtime dynamic_ids (checked by pools.rs) when hosted_audition is true.
        // Lesson/count/cost grants label even cards with no applicable operand; Block grants require a target.
        if self.round.hosted_audition && !needs_block_target {
            if O::ENABLED {
                self.observer.on_grow_granted(c, gid);
            }
            if g.groups_len > 0 || g.play_effect_idx != NONE16 {
                self.record_dyn_search_grow(c, gid, g);
            }
        }
        if !self.card_accepts_grow(c, g.kind) {
            return Ok(());
        }
        if self.round.hosted_audition && needs_block_target {
            if O::ENABLED {
                self.observer.on_grow_granted(c, gid);
            }
            if g.groups_len > 0 || g.play_effect_idx != NONE16 {
                self.record_dyn_search_grow(c, gid, g);
            }
        }
        {
            let cm = self.card_mut(c);
            let cnt = (cm.added_grow_count & GROW_COUNT_MASK)
                .saturating_add(1)
                .min(GROW_COUNT_MASK);
            cm.added_grow_count = (cm.added_grow_count & GROW_CUSTOM_LESSON_UNAPPLIED) | cnt;
        }
        if O::ENABLED {
            self.observer.on_grow_applied(c, gid);
        }
        match g.kind {
            GrowKind::LessonAdd => {
                let cm = self.card_mut(c);
                cm.lesson_val_add = cm.lesson_val_add.saturating_add(g.value as i16);
            }
            GrowKind::LessonCountAdd => {
                let cm = self.card_mut(c);
                cm.lesson_hit_add = cm.lesson_hit_add.saturating_add(g.value as i8);
            }
            GrowKind::LessonReduce
            | GrowKind::LessonCountReduce
            | GrowKind::ReviewReduce
            | GrowKind::AggressiveReduce
            | GrowKind::LessonBuffReduce
            | GrowKind::FullPowerPointReduce => {
                self.ensure_overflow().post_play_grows.push((c, gid));
            }
            GrowKind::CostReduce | GrowKind::CostAdd => {
                let fi = self.card_ref(c).form_idx as usize;
                let form = self.fm().forms[fi];
                if form.cost_type == COST_STAMINA && form.force_stamina <= 0 {
                    let cm = self.card_mut(c);
                    if g.kind == GrowKind::CostReduce {
                        cm.cost_stam_delta = cm.cost_stam_delta.saturating_sub(g.value as i8);
                    } else {
                        cm.cost_stam_delta = cm.cost_stam_delta.saturating_add(g.value as i8);
                    }
                }
            }
            GrowKind::CostPenetrateReduce | GrowKind::CostPenetrateAdd => {
                let fi = self.card_ref(c).form_idx as usize;
                let form = self.fm().forms[fi];
                if form.cost_type == COST_STAMINA && form.force_stamina > 0 {
                    let cm = self.card_mut(c);
                    if g.kind == GrowKind::CostPenetrateReduce {
                        cm.cost_pen_reduce = cm.cost_pen_reduce.saturating_add(g.value as i8);
                    } else {
                        cm.cost_pen_reduce = cm.cost_pen_reduce.saturating_sub(g.value as i8);
                    }
                }
            }
            GrowKind::CostReviewReduce => { let cm = self.card_mut(c); cm.cost_review_reduce = cm.cost_review_reduce.saturating_add(g.value as i8); }
            GrowKind::CostReviewAdd => { let cm = self.card_mut(c); cm.cost_review_reduce = cm.cost_review_reduce.saturating_sub(g.value as i8); }
            GrowKind::CostLessonBuffReduce => { let cm = self.card_mut(c); cm.cost_conc_reduce = cm.cost_conc_reduce.saturating_add(g.value as i8); }
            GrowKind::CostLessonBuffAdd => { let cm = self.card_mut(c); cm.cost_conc_reduce = cm.cost_conc_reduce.saturating_sub(g.value as i8); }
            GrowKind::CostAggressiveReduce => { let cm = self.card_mut(c); cm.cost_aggr_reduce = cm.cost_aggr_reduce.saturating_add(g.value as i8); }
            GrowKind::CostAggressiveAdd => { let cm = self.card_mut(c); cm.cost_aggr_reduce = cm.cost_aggr_reduce.saturating_sub(g.value as i8); }
            GrowKind::CostParameterBuffReduce => { let cm = self.card_mut(c); cm.cost_good_reduce = cm.cost_good_reduce.saturating_add(g.value as i8); }
            GrowKind::CostParameterBuffAdd => { let cm = self.card_mut(c); cm.cost_good_reduce = cm.cost_good_reduce.saturating_sub(g.value as i8); }
            GrowKind::CostParameterBuffPerTurnReduce => { let cm = self.card_mut(c); cm.cost_excl_reduce = cm.cost_excl_reduce.saturating_add(g.value as i8); }
            GrowKind::CostFullPowerPointReduce => { let cm = self.card_mut(c); cm.cost_fpp_delta = cm.cost_fpp_delta.saturating_sub(g.value as i8); }
            GrowKind::CostFullPowerPointAdd => { let cm = self.card_mut(c); cm.cost_fpp_delta = cm.cost_fpp_delta.saturating_add(g.value as i8); }
            GrowKind::BlockAdd => {
                let card = *self.card_ref(c);
                let fi = card.form_idx as usize;
                let fl = card.flags;
                let cs = card.custom_plays_start as usize;
                let cl = card.custom_plays_len as usize;
                let fm = self.fm();
                let has_blk = (fm.forms[fi].flags & FORM_HAS_BLOCK) != 0
                    || ((fl & CARD_HAS_CUSTOM_PLAYS) != 0
                        && (self.round.custom_play_rules[cs..cs + cl]
                            .iter()
                            .any(|r| r.kind == 0 && fm.effects[r.effect_idx as usize].op == EffectOp::ExamBlock)
                            || self.overflow.as_deref().is_some_and(|o| {
                                o.dyn_play_rules.iter().any(|&(hc, r)| {
                                    hc == c && r.kind == 0 && fm.effects[r.effect_idx as usize].op == EffectOp::ExamBlock
                                })
                            })));
                if has_blk {
                    self.card_mut(c).block_add += g.value as i16;
                }
            }
            GrowKind::BlockReduce => {}
            GrowKind::ReviewAdd => self.card_mut(c).review_add += g.value as i16,
            GrowKind::AggressiveAdd => self.card_mut(c).aggr_add += g.value as i16,
            GrowKind::LessonBuffAdd => self.card_mut(c).conc_add += g.value as i16,
            GrowKind::FullPowerPointAdd => self.card_mut(c).fpp_add += g.value as i16,
            GrowKind::LessonDependAggressiveAdd => self.card_mut(c).dep_aggr_add += g.value as i16,
            GrowKind::PlayMovePositionChange => self.card_mut(c).play_move_override = g.move_pos,
            GrowKind::InitialAdd => {
                self.card_mut(c).flags |= CARD_INITIAL_GROW | CARD_HAS_SEARCH_GROW;
            }
            // Engine::add_grow_effects / grant_self_grows emit `{growType, value, effectId: ""}`
            // without target/effect/trigger/enchant IDs; EffectAdd/EffectChange/PlayTriggerChange/
            // PlayEffectTriggerChange/CardStatusEnchantChange only take effect from customizeGrowEffectIds
            // (compiled at import). Keep runtime apply_grow_to_card strictly aligned with Engine.
            GrowKind::PlayTriggerChange
            | GrowKind::EffectAdd
            | GrowKind::EffectChange
            | GrowKind::PlayEffectTriggerChange
            | GrowKind::CardStatusEnchantChange => {}
            _ => {}
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn record_dyn_search_grow(&mut self, c: u16, gid: u16, g: FastGrow) {
        // Only spill into OverflowState if this grow actually introduces a play effect or
        // an effectGroupId not already present on the card's base play effects.
        let adds_new = if g.play_effect_idx != NONE16 {
            true
        } else {
            let fm = self.fm();
            let form = fm.forms[self.card_ref(c).form_idx as usize];
            let ps = form.plays_start as usize;
            let pl = form.plays_len as usize;
            let g_groups = &fm.groups[g.groups_start as usize..g.groups_start as usize + g.groups_len as usize];
            g_groups.iter().any(|want| {
                !fm.play_links[ps..ps + pl].iter().any(|link| {
                    let eidx = link.effect_idx;
                    if eidx == NONE16 || (eidx & EFF_INLINE_BIT) != 0 {
                        return false;
                    }
                    let em = fm.effect_meta[eidx as usize];
                    let e_groups = &fm.groups[em.groups_start as usize..em.groups_start as usize + em.groups_len as usize];
                    e_groups.contains(want)
                })
            })
        };
        if adds_new {
            self.card_mut(c).flags |= CARD_HAS_SEARCH_GROW;
            self.ensure_overflow().dyn_search_grows.push((c, gid));
        }
    }

    // ------------------------------------------------------------------
    // Effect Execution VM (dense match jump table, ZERO Cell!)
    // ------------------------------------------------------------------
    pub(crate) fn apply_effect_idx(&mut self, eidx: u16, card: u16) -> FR {
        self.apply_effect_idx_tracked(eidx, card, false)
    }

    fn apply_effect_idx_tracked(&mut self, eidx: u16, card: u16, is_root: bool) -> FR {
        let (eff, is_inline) = self.get_effect(eidx);
        if eff.op == EffectOp::Unsupported {
            return self.record_unmodeled("unsupported effect type");
        }
        let prior_card = self.effect_source();
        let prior_non_lesson = self.st.non_lesson_source;
        let prior_red = self.st.effect_stamina_reduced;
        self.set_effect_source(card);
        self.st.non_lesson_source = eff.non_lesson_source;
        self.st.effect_stamina_reduced = false;

        let pre = if O::ENABLED {
            let lb = self.st.limit_border;
            let frame = if lb > 0 { Some(self.capture_audit_frame()) } else { None };
            self.observer.on_effect_pre(lb, || frame.unwrap())
        } else {
            self.observer.on_effect_pre(0, || unreachable!())
        };

        let mut res = self.exec_effect(eff, is_inline, card);
        if res.is_ok()
            && self.st.effect_stamina_reduced
            && self.st.active_enchant == NONE8
            && !self.st.in_gimmick
            && self.st.scheduled_src == 0
        {
            let mut evt = EVT_NONE;
            evt.card = card;
            res = self.fire_phase(PhaseKind::ExamStaminaReduce, evt);
        }
        let set_terminal = self.st.defer_score_limit && res.is_ok();
        if res.is_ok() {
            res = self.check_score_limit();
        }
        if O::ENABLED {
            let cap = matches!(res, Err(FastErr::ScoreLimit));
            self.observer.on_effect_post(pre, is_root, set_terminal, cap);
        }
        self.set_effect_source(prior_card);
        self.st.non_lesson_source = prior_non_lesson;
        self.st.effect_stamina_reduced = prior_red;
        res
    }

    #[inline]
    fn effect_lessons(&mut self, amount: i32, count: i32) -> FR {
        for _ in 0..count {
            self.add_parameter(amount, ParamOpts::default())?;
        }
        Ok(())
    }

    #[inline]
    fn effect_lesson_hits(&mut self, eff: FastEffect, amount: i32, opts: ParamOpts) -> FR {
        let mut i = 0;
        let base = eff.lesson_count as i32;
        loop {
            let src = self.effect_source();
            let hits = base + if src != NONE16 {
                self.card_ref(src).lesson_hit_add as i32
            } else {
                0
            };
            if i >= hits { break; }
            self.add_parameter(amount, opts)?;
            i += 1;
        }
        Ok(())
    }

    #[inline]
    fn effect_set_stamina(&mut self, val: i32) {
        if val < self.st.stamina {
            self.st.total_consume_stamina += self.st.stamina - val;
            self.st.effect_stamina_reduced = true;
        }
        self.st.stamina = val;
    }

    #[inline]
    fn effect_reduce_stamina(&mut self, amount: i32) {
        let next = (self.st.stamina - amount).max(0);
        if next != self.st.stamina {
            if self.layer_turns(StatusKind::uplifting) > 0 {
                self.reduce_layer_turns(StatusKind::uplifting, 1);
            }
            self.effect_set_stamina(next);
        }
    }

    #[inline]
    fn effect_prior_plays(&self) -> i32 {
        self.st.played_len as i32 - i32::from(self.playing_card() != NONE16)
    }

    #[inline]
    fn push_force_play(&mut self, card: u16, flags: u8) {
        let fn_len = self.st.force_play_len as usize;
        if fn_len < self.st.force_plays.len()
            && card < NONE8 as u16
            && self.overflow.as_deref().is_none_or(|o| o.extra_force_plays.is_empty())
        {
            self.st.force_plays[fn_len] = (card as u8, flags);
            self.st.force_play_len = (fn_len + 1) as u8;
        } else {
            self.ensure_overflow().extra_force_plays.push((card, flags));
        }
    }

    #[inline]
    fn has_force_plays(&self) -> bool {
        self.st.force_play_len > 0
            || self.overflow.as_deref().is_some_and(|o| !o.extra_force_plays.is_empty())
    }

    #[inline]
    pub(crate) fn push_sched(&mut self, sc: FastSched) {
        let sn = self.st.n_sched as usize;
        if sn < MAX_SCHED && self.overflow.as_deref().is_none_or(|o| o.extra_sched.is_empty()) {
            self.st.sched[sn] = sc;
            self.st.n_sched = (sn + 1) as u8;
        } else {
            self.ensure_overflow().extra_sched.push(sc);
        }
    }

    #[inline]
    fn push_deferred_after(&mut self, card: u16, played_form: u16) {
        let dn = self.st.deferred_after_len as usize;
        if dn < self.st.deferred_after.len()
            && card < NONE8 as u16
            && self.overflow.as_deref().is_none_or(|o| o.extra_deferred_after.is_empty())
        {
            self.st.deferred_after[dn] = (card as u8, played_form);
            self.st.deferred_after_len = (dn + 1) as u8;
        } else {
            self.ensure_overflow().extra_deferred_after.push((card, played_form));
        }
    }

    fn exec_effect(&mut self, e: FastEffect, is_inline: bool, card: u16) -> FR {
        let count = nz(e.count as i32, 1);
        let raw_count = e.count as i32;
        let turns = e.turns as i32;
        let card_cnt = nz(e.v1, e.count as i32).max(1);
        // Apply card-level grow deltas for root card effects
        let is_card_root = card != NONE16 && card == self.playing_card() && self.st.active_enchant == NONE8;
        let fc = if is_card_root { *self.card_ref(card) } else { FastCard::default() };

        match e.op {
            EffectOp::ExamAggressive => self.add_score(e.v1 * count),
            EffectOp::ExamLesson => self.effect_lesson_hits(e, e.v1, ParamOpts::default()),
            EffectOp::ExamLessonAddMultipleParameterBuff => {
                self.effect_lesson_hits(e, e.v1, ParamOpts { parameter_buff_scale: 1.0 + p(e.v2), ..ParamOpts::default() })
            }
            EffectOp::ExamMultipleEnthusiasticLesson => {
                self.effect_lesson_hits(e, e.v1, ParamOpts { enthusiastic_scale: (1.0 + e.v2 as f64 / 1000.0) as f32, ..ParamOpts::default() })
            }
            EffectOp::ExamMultipleConcentrationLesson => {
                self.effect_lesson_hits(e, e.v1, ParamOpts { concentration_scale: 1.0 + p(e.v2), ..ParamOpts::default() })
            }
            EffectOp::ExamMultipleFullPowerLesson => {
                self.effect_lesson_hits(e, e.v1, ParamOpts { full_power_scale: 1.0 + p(e.v2), ..ParamOpts::default() })
            }
            EffectOp::ExamLessonAddBlock => {
                let extra = self.block_val_add(e.v2);
                self.effect_lesson_hits(e, e.v1 + extra, ParamOpts::default())
            }
            EffectOp::ExamLessonFix => self.add_parameter(e.v1, ParamOpts { fixed: true, ..ParamOpts::default() }),
            EffectOp::ExamLessonDependBlock => {
                let before = self.st.block;
                if before != 0 || !self.round.hosted_audition {
                    self.effect_lessons(guarded_gain(before, e.v1 + fc.dep_block_add as i32), count)?;
                }
                self.add_block(retained(before, e.v2) - self.st.block)
            }
            EffectOp::ExamLessonDependBlockAndSearchCount => {
                let matches = self.search_count_idx(e.search_idx)?;
                let rate = p(e.v1) + matches as f32 * p(e.v2);
                self.effect_lessons(ceil_f32(self.st.block as f32 * rate - EPS), raw_count)
            }
            EffectOp::ExamLessonDependExamCardPlayAggressive => {
                let before = self.st.aggressive;
                self.effect_lessons(guarded_gain(before, e.v1 + fc.dep_aggr_add as i32), count)?;
                self.st.aggressive = retained(before, e.v2);
                Ok(())
            }
            EffectOp::ExamLessonDependExamReview => {
                let before = self.st.review;
                self.effect_lessons(guarded_gain(before, e.v1 + fc.dep_review_add as i32), count)?;
                if e.v2 > 0 {
                    self.st.review = retained(before, e.v2);
                }
                Ok(())
            }
            EffectOp::ExamLessonDependParameterBuff => {
                let before = self.layer_turns(StatusKind::parameterBuff);
                if before > 0 {
                    self.effect_lessons(guarded_gain(before, e.v1), count)?;
                    if e.v2 > 0 {
                        self.set_layer_turns(StatusKind::parameterBuff, retained(before, e.v2));
                    }
                }
                Ok(())
            }
            EffectOp::ExamMultipleLessonBuffLesson => {
                let product = i64::from(e.v2) * i64::from(self.st.concentration);
                let extra = (product as f32 * self.lesson_buff_mult() / 1000.0).ceil() as i32;
                self.effect_lessons(e.v1 + extra, count)
            }
            EffectOp::ExamLessonFullPowerPoint => {
                let extra = (self.st.full_power_point_sum as f32 * p(e.v2)).floor() as i32;
                self.effect_lesson_hits(e, e.v1 + extra, ParamOpts::default())
            }
            EffectOp::ExamLessonPerSearchCount => {
                let matches = self.search_count_idx(e.search_idx)?;
                self.add_parameter(e.v1 + gain_f(matches, e.v2), ParamOpts::default())
            }
            EffectOp::ExamLessonDependPlayCardCountSum => {
                self.effect_lessons(e.v1 + e.v2 * self.effect_prior_plays(), count)
            }
            EffectOp::ExamLessonDependStamina => {
                let before = self.st.stamina;
                self.effect_lessons(guarded_gain(before, e.v1), count)?;
                if e.v2 > 0 {
                    self.effect_set_stamina(retained(before, e.v2));
                }
                Ok(())
            }
            EffectOp::ExamLessonDependStaminaConsumptionSum => {
                self.effect_lessons(guarded_gain(self.st.total_consume_stamina, e.v1), e.v2.max(1))
            }
            EffectOp::ExamLessonDependBlockConsumptionSum => {
                self.effect_lessons(gain_f(self.st.block_consumption_sum, e.v1), e.v2.max(1))
            }
            EffectOp::ExamBlock => self.add_block(self.calc_add_block(e.v1 + fc.block_add as i32, 1.0)),
            EffectOp::ExamBlockFix => self.add_block(e.v1 + fc.block_add as i32),
            EffectOp::ExamBlockValueMultiple => {
                let before = self.st.block as f32;
                self.add_block((before * (p(e.v1) + 1.0) - before).ceil() as i32)
            }
            EffectOp::ExamBlockAddMultipleAggressive => {
                let amt = self.calc_add_block(e.v1 + fc.block_add as i32, p(e.v2) + 1.0);
                for _ in 0..count { self.add_block(amt)?; }
                Ok(())
            }
            EffectOp::ExamBlockDown => self.add_block(retained(self.st.block, e.v1) - self.st.block),
            EffectOp::ExamBlockPerUseCardCount => {
                self.add_block(self.calc_add_block(e.v1 + e.v2 * self.effect_prior_plays(), 1.0))
            }
            EffectOp::ExamBlockDependBlockConsumptionSum => {
                self.add_block(self.calc_add_block(gain_f(self.st.block_consumption_sum, e.v1), 1.0))
            }
            EffectOp::ExamBlockDependExamReview => {
                self.add_block(self.calc_add_block(gain_f(self.st.review, e.v1), 1.0))
            }
            EffectOp::ExamStaminaRecoverFix => {
                if !self.has_layer(StatusKind::staminaRecoverRestriction) {
                    self.st.stamina = (self.st.stamina + e.v1).min(self.st.max_stamina);
                }
                Ok(())
            }
            EffectOp::ExamStaminaRecoverAdd => {
                if !self.has_layer(StatusKind::staminaRecoverRestriction) {
                    self.st.stamina = (self.st.stamina + e.v1 * count).min(self.st.max_stamina);
                }
                Ok(())
            }
            EffectOp::ExamStaminaRecoverMultiple => {
                if !self.has_layer(StatusKind::staminaRecoverRestriction) {
                    self.st.stamina = (self.st.stamina + gain_f(self.st.max_stamina, e.v1)).min(self.st.max_stamina);
                }
                Ok(())
            }
            EffectOp::ExamStaminaDamage => {
                self.effect_set_stamina(self.st.stamina - e.v1);
                Ok(())
            }
            EffectOp::ExamStaminaReduce => {
                let amt = (self.st.max_stamina as f32 * (p(e.v1) + EPS)) as i32;
                self.effect_reduce_stamina(amt);
                Ok(())
            }
            EffectOp::ExamStaminaReduceFix => {
                self.effect_reduce_stamina(e.v1);
                Ok(())
            }
            EffectOp::ExamBlockAddDown => self.apply_status(StatusKind::blockAddDown, 0, nz(turns, 1), e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamParameterBuff => {
                let t = (nz(turns, 3) + fc.dur_param_delta as i32).max(1);
                self.apply_status(StatusKind::parameterBuff, 0, t, e.status_val_fallback, e.status_turn_fallback, 0, NONE16)
            }
            EffectOp::ExamParameterBuffAdditive => self.apply_status(StatusKind::parameterBuffAdditive, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamParameterBuffAdditiveFix => self.apply_status(StatusKind::parameterBuffAddFix, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamParameterBuffMultiplePerTurn => {
                let t = (nz(turns, 3) + fc.dur_pt_delta as i32).max(1);
                self.apply_status(StatusKind::parameterBuffPerTurn, 0, t, e.status_val_fallback, e.status_turn_fallback, 0, NONE16)
            }
            EffectOp::ExamStaminaConsumptionDown => {
                let t = (nz(turns, 3) + fc.dur_stam_down_delta as i32).max(1);
                self.apply_status(StatusKind::staminaConsumptionDown, 0, t, e.status_val_fallback, e.status_turn_fallback, 0, NONE16)
            }
            EffectOp::ExamStaminaConsumptionAdd => {
                let t = (nz(turns, 1) + fc.dur_stam_add_delta as i32).max(1);
                self.apply_status(StatusKind::staminaConsumptionAdd, 0, t, 0, 0, 0, NONE16)
            }
            EffectOp::ExamStaminaConsumptionDownFix => self.apply_status(StatusKind::staminaConsumptionDownFix, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamStaminaConsumptionAddFix => self.apply_status(StatusKind::staminaConsumptionAddFix, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamBlockRestriction => self.apply_status(StatusKind::blockRestriction, 0, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamStaminaRecoverRestriction => self.apply_status(StatusKind::staminaRecoverRestriction, 0, nz(turns, 1), e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamBuffConsumptionAdd => self.apply_status(StatusKind::buffConsumptionAdd, 0, nz(turns, 1), e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamAntiDebuff => self.apply_status(StatusKind::antiDebuff, 0, nz(turns, 999), 0, 0, count as i16, NONE16),
            EffectOp::ExamPlayableValueAdd => { self.add_playable_value(count, false); Ok(()) }
            EffectOp::ExamFullPowerPointAdditive => self.apply_status(StatusKind::fullPowerPointAdditive, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamFullPowerPointAdditiveFix => self.apply_status(StatusKind::fullPowerPointAddFix, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamConcentrationLessonMultipleAdditive => self.apply_status(StatusKind::concentrationLessonAdditive, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamFullPowerLessonMultipleAdditive => self.apply_status(StatusKind::fullPowerLessonAdditive, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamLessonValueMultiple => self.apply_status(StatusKind::lessonParameterMultiple, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamLessonValueMultipleDown => self.apply_status(StatusKind::lessonMultipleDown, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamLessonBuffMultiple => self.apply_status(StatusKind::lessonBuffMultiple, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamLessonBuffAdditive => self.apply_status(StatusKind::lessonBuffAdditive, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamLessonBuffAdditiveFix => self.apply_status(StatusKind::lessonBuffAddFix, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamReviewAdditive => self.apply_status(StatusKind::reviewAdditive, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamReviewMultiple => self.apply_status(StatusKind::reviewMultiple, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamEnthusiasticAdditive => self.apply_status(StatusKind::enthusiasticAddFix, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamReviewCountAdd => self.apply_status(StatusKind::reviewCountAdd, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamEnthusiasticMultiple => self.apply_status(StatusKind::enthusiasticMultiple, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamEnthusiasticTurnAdd => {
                if self.st.gimmick_zeal > 0 {
                    let gz = self.st.gimmick_zeal;
                    self.st.gimmick_zeal = 0;
                    self.push_layer(FastLayer {
                        kind: StatusKind::zeal as u8,
                        flags: LAYER_TICK_ON_GRANT,
                        search_idx: NONE16,
                        value: gz,
                        turns: 1,
                        grant_turn: self.st.turn as i16,
                        uses: 0,
                        used: 0,
                    })?;
                }
                self.extend_layer_turns(StatusKind::zeal, e.v1);
                Ok(())
            }
            EffectOp::ExamAggressiveAdditive => self.apply_status(StatusKind::aggressiveAddMultiple, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamAggressiveAdditiveFix => self.apply_status(StatusKind::aggressiveAddFix, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamGimmickParameterDebuff => self.apply_status(StatusKind::parameterDebuff, 0, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamGimmickSlump => self.apply_status(StatusKind::slump, 0, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamGimmickLessonDebuff => self.apply_status(StatusKind::lessonDebuff, e.v1, turns, e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamGimmickStartTurnCardDrawDown => self.apply_status(StatusKind::drawDown, e.v1, nz(turns, 1), e.status_val_fallback, e.status_turn_fallback, 0, NONE16),
            EffectOp::ExamLessonValueMultipleDependReviewOrAggressive => {
                let t = nz(turns, 5);
                self.apply_status(StatusKind::pride, t, t, 0, 0, 0, NONE16)
            }
            EffectOp::ExamSearchPlayCardStaminaConsumptionChange => {
                self.apply_status(StatusKind::cardCostFix, e.v1, turns, 0, 0, count as i16, e.search_idx)
            }
            EffectOp::ExamCardSearchEffectPlayCountBuff => {
                self.apply_status(StatusKind::effectPlayCountBuff, e.v1, nz(turns, 1), 0, 0, nz(e.count as i32, 1) as i16, e.search_idx)
            }
            EffectOp::ExamGimmickPlayCardLimit => {
                self.apply_status(StatusKind::cardPlayLimit, 0, turns, 0, 0, 0, e.search_idx)
            }
            EffectOp::ExamItemFireLimitAdd => {
                let lim = e.v1;
                self.apply_status(StatusKind::itemFireLimitAdd, lim, nz(turns, 1), 0, 0, 0, NONE16)?;
                if lim != 0 {
                    let ne = self.enchant_count();
                    for i in 0..ne {
                        let enc = self.enchant_mut(i);
                        if (enc.flags & ENC_FROM_ITEM) != 0 && enc.charges >= 0 {
                            enc.charges += lim as i16;
                        }
                    }
                }
                Ok(())
            }
            EffectOp::ExamStanceLock => self.apply_status(StatusKind::stanceLock, 0, nz(e.v1, nz(turns, 1)), 0, 0, 0, NONE16),
            EffectOp::StanceLock => self.apply_status(StatusKind::stanceLock, 0, nz(turns, nz(e.v1, 1)), 0, 0, 0, NONE16),
            EffectOp::ExamConcentration => self.set_stance(1, nz(e.v1, 1) as i8).map(|_| ()),
            EffectOp::ExamPreservation => self.set_stance(2, nz(e.v1, 1) as i8).map(|_| ()),
            EffectOp::ExamFullPower => self.set_stance(3, 1).map(|_| ()),
            EffectOp::ExamOverPreservation => self.set_stance(4, 1).map(|_| ()),
            EffectOp::ExamStanceReset => self.set_stance(0, 1).map(|_| ()),
            EffectOp::ExamExtraTurn => { self.st.limit_turn += 1; Ok(()) }
            EffectOp::ExamDebuffRecover => { self.recover_debuffs(e.v1); Ok(()) }
            EffectOp::ExamReview => self.add_review((e.v1 + fc.review_add as i32) * count, false),
            EffectOp::ExamReviewReduce => {
                self.add_review(-e.v1, true)?;
                self.st.review_consumption_sum += e.v1.max(0);
                Ok(())
            }
            EffectOp::ExamAggressiveValueMultiple => {
                let add = gain_f(self.st.aggressive, e.v1);
                if add != 0 {
                    self.st.aggressive = (self.st.aggressive + add).max(0);
                    self.note_batch_aggressive(add, add);
                    let from_item = self.st.active_enchant != NONE8
                        && (self.enchant_ref(self.st.active_enchant as usize).flags & ENC_FROM_ITEM) != 0;
                    if !from_item { self.st.aggressive_pending = true; }
                }
                Ok(())
            }
            EffectOp::ExamAggressiveReduce => self.add_aggressive(-e.v1),
            EffectOp::ExamCardPlayAggressive => {
                self.add_aggressive((e.v1 + fc.aggr_add as i32) * count)?;
                let ae = self.st.active_enchant;
                if ae == NONE8 || (self.enchant_ref(ae as usize).flags & ENC_ENCORE) != 0 {
                    self.flush_aggressive_hooks()?;
                    self.tick_phase(PhaseKind::ExamAggressiveUpInterval, EVT_NONE)?;
                }
                Ok(())
            }
            EffectOp::ExamFullPowerPoint => self.add_fpp(e.v1 + fc.fpp_add as i32),
            EffectOp::ExamFullPowerPointReduce => {
                if self.round.settings.full_power_point_reduce_cancel_disable != 0 {
                    self.st.full_power_point = (self.st.full_power_point - e.v1).max(0);
                } else if !self.try_block_debuff() && self.st.full_power_point > 0 {
                    self.st.full_power_point = (self.st.full_power_point - e.v1).max(0);
                }
                Ok(())
            }
            EffectOp::ExamFullPowerPointReduceCancellable => {
                for _ in 0..count.max(1) {
                    if !self.try_block_debuff() && self.st.full_power_point > 0 {
                        self.st.full_power_point = (self.st.full_power_point - e.v1).max(0);
                    }
                }
                Ok(())
            }
            EffectOp::ExamLessonBuff => self.add_concentration((e.v1 + fc.conc_add as i32) * count),
            EffectOp::ExamLessonBuffReduce => {
                self.st.concentration = (self.st.concentration - e.v1).max(0);
                Ok(())
            }
            EffectOp::ExamParameterBuffReduce => {
                self.reduce_layer_turns(StatusKind::parameterBuff, e.v1);
                Ok(())
            }
            EffectOp::ExamParameterBuffMultiplePerTurnReduce => {
                self.reduce_layer_turns(StatusKind::parameterBuffPerTurn, e.v1);
                Ok(())
            }
            EffectOp::ExamParameterBuffDependLessonBuff => {
                let before = self.st.concentration;
                self.apply_status(StatusKind::parameterBuff, 0, guarded_gain(before, e.v1), 0, 0, 0, NONE16)?;
                if e.v2 > 0 { self.st.concentration = retained(before, e.v2); }
                Ok(())
            }
            EffectOp::ExamLessonBuffPerSearchCount => {
                let matches = self.search_count_idx(e.search_idx)?;
                self.add_concentration(gain_f(matches, e.v2))
            }
            EffectOp::ExamReviewValueMultiple => {
                let before = self.st.review;
                if before > 0 { self.add_review(gain_f(before, e.v1), true)?; }
                Ok(())
            }
            EffectOp::ExamReviewDependExamBlock => {
                let before = self.st.block;
                let amt = guarded_gain(before, e.v1);
                for _ in 0..raw_count { self.add_review(amt, false)?; }
                self.add_block(retained(before, e.v2) - self.st.block)
            }
            EffectOp::ExamReviewDependExamCardPlayAggressive => {
                let before = self.st.aggressive;
                let amt = guarded_gain(before, e.v1);
                for _ in 0..raw_count { self.add_review(amt, false)?; }
                self.st.aggressive = retained(before, e.v2);
                Ok(())
            }
            EffectOp::ExamLessonAddMultipleLessonBuff => {
                let before = self.st.concentration;
                if before > 0 {
                    let add = ((i64::from(before) * i64::from(e.v1)) as f32 / 1000.0).ceil() as i32;
                    self.st.concentration += add;
                    if add > 0 { self.fire_watch(WatchKind::LessonBuff, add)?; }
                }
                Ok(())
            }
            EffectOp::ExamReviewDependReviewConsumptionSum => {
                self.add_review(gain_f(self.st.review_consumption_sum, e.v1), false)
            }
            EffectOp::ExamReviewPerSearchCount => {
                let matches = self.search_count_idx(e.search_idx)?;
                self.add_review(e.v1 + gain_f(matches, e.v2), false)
            }
            EffectOp::ExamLessonBuffDependParameterBuff => {
                let before = self.layer_turns(StatusKind::parameterBuff);
                let amt = guarded_gain(before, e.v1);
                if amt > 0 { self.add_concentration(amt)?; }
                if e.v2 > 0 { self.set_layer_turns(StatusKind::parameterBuff, retained(before, e.v2)); }
                Ok(())
            }
            EffectOp::ExamStatusEnchant => {
                let lim = if raw_count > 0 { raw_count as i16 } else { 0 };
                self.register_enchant(e.enchant_idx, NONE16, self.st.using_drink, false, lim, 0, e.turns)
            }
            EffectOp::ExamStatusEnchantEncore => {
                if card != NONE16 {
                    self.card_mut(card).flags |= CARD_ENCORE_REG;
                }
                self.register_enchant(e.enchant_idx, card, self.st.using_drink, true, count as i16, e.v1 as i8, e.turns)
            }
            EffectOp::ExamCardDraw => self.draw(card_cnt, false),
            EffectOp::ExamCardUpgrade => self.exec_card_upgrade(e),
            EffectOp::ExamCardMove => self.exec_card_move(e),
            EffectOp::ExamCardShuffleDeckGrave => self.shuffle_grave_into_deck(),
            EffectOp::ExamCardShuffleDeckLost => self.shuffle_lost_into_deck(),
            EffectOp::ExamHandGraveCountCardDraw => self.exec_hand_grave_draw(e),
            EffectOp::ExamAddGrowEffect => self.exec_add_grow(e, is_inline),
            EffectOp::ExamForcePlayCardSearch | EffectOp::ExamForcePlayCardSearchWithCost => {
                self.exec_force_play_search(e, card)
            }
            EffectOp::ExamEffectPerSearchCount => {
                if e.chain_len == 0 {
                    return self.record_unmodeled("ExamEffectPerSearchCount without a chain effect");
                }
                let inner = if is_inline {
                    self.round.inline_chain_effects[e.chain_start as usize]
                } else {
                    self.fm().chain_effects[e.chain_start as usize]
                };
                let matches = self.search_count_idx(e.search_idx)?;
                for _ in 0..matches {
                    self.apply_effect_idx(inner, card)?;
                }
                Ok(())
            }
            EffectOp::ExamEffectTimer | EffectOp::ExamEffectTimerEndTurn => {
                let phase = if e.op == EffectOp::ExamEffectTimerEndTurn { 1 } else { 0 };
                let delay = if phase == 0 { nz(turns, e.v1).max(1) } else { e.v1 };
                let at = (self.st.turn + delay) as i16;
                let src = if self.st.active_enchant != NONE8 {
                    if (self.enchant_ref(self.st.active_enchant as usize).flags & ENC_FROM_ITEM) != 0 { 1 } else { 0 }
                } else if self.st.scheduled_src != 0 {
                    self.st.scheduled_src
                } else if self.st.in_gimmick {
                    2
                } else {
                    0
                };
                let cs = e.chain_start as usize;
                let cl = e.chain_len as usize;
                for k in 0..cl {
                    let effect_idx = if is_inline {
                        self.round.inline_chain_effects[cs + k]
                    } else {
                        self.fm().chain_effects[cs + k]
                    };
                    self.push_sched(FastSched {
                        at_turn: at,
                        phase,
                        src,
                        effect_idx,
                    });
                }
                Ok(())
            }
            EffectOp::ExamChainEffect => {
                let cs = e.chain_start as usize;
                let cl = e.chain_len as usize;
                for k in 0..cl {
                    let ce = if is_inline {
                        self.round.inline_chain_effects[cs + k]
                    } else {
                        self.fm().chain_effects[cs + k]
                    };
                    self.apply_effect_idx(ce, card)?;
                }
                Ok(())
            }
            EffectOp::ExamCardCreateId => self.exec_card_create_id(e, is_inline),
            EffectOp::ExamCardDuplicate | EffectOp::ExamCardCreateSearch => {
                self.create_copies_fast(e, card_cnt)
            }
            EffectOp::Unsupported => self.record_unmodeled("unsupported effect type"),
        }
    }

    #[inline(never)]
    fn exec_card_upgrade(&mut self, e: FastEffect) -> FR {
        if e.search_idx == NONE16 {
            let hn = self.hand_len();
            for i in 0..hn {
                let c = self.hand_card_at(i);
                if self.can_temp_upgrade(c) {
                    let fi = self.card_ref(c).form_idx as usize;
                    let nfi = self.fm().forms[fi].upgrade_form;
                    let cm = self.card_mut(c);
                    if nfi != NONE16 {
                        cm.form_idx = nfi;
                        cm.up += 1;
                    } else if cm.support_len > 0 {
                        cm.support_len -= 1;
                        if cm.support_len == 0 {
                            cm.flags &= !CARD_HAS_SUPPORT;
                        }
                    }
                    cm.effect_levels = 1;
                    cm.flags |= CARD_UPGRADED;
                    self.apply_custom_up_variant(c);
                    self.arm_card_growth_one(c)?;
                }
            }
            return Ok(());
        }
        let mut picked = SmallU16::new();
        let np = self.pick_cards(e.search_idx, 0, e, true, &mut picked)?;
        for i in 0..np {
            let c = picked.as_slice()[i];
            let fi = self.card_ref(c).form_idx as usize;
            let nfi = self.fm().forms[fi].upgrade_form;
            let cm = self.card_mut(c);
            if nfi != NONE16 {
                cm.form_idx = nfi;
                cm.up += 1;
            } else if cm.support_len > 0 {
                cm.support_len -= 1;
                if cm.support_len == 0 {
                    cm.flags &= !CARD_HAS_SUPPORT;
                }
            }
            cm.effect_levels = 1;
            cm.flags |= CARD_UPGRADED;
            self.apply_custom_up_variant(c);
            self.arm_card_growth_one(c)?;
        }
        Ok(())
    }

    #[inline(never)]
    fn exec_card_move(&mut self, e: FastEffect) -> FR {
        if e.search_idx == NONE16 {
            let p = self.playing_card();
            if p != NONE16 {
                self.move_cards(&[p], e.move_pos, false)?;
            }
            return Ok(());
        }
        let explicit = nz(e.pick_max as i32, e.pick_min as i32);
        let cnt = if explicit > 0 { explicit } else { self.fm().searches[e.search_idx as usize].limit.max(0) as i32 };
        let mut picked = SmallU16::new();
        let np = self.pick_cards(e.search_idx, cnt, e, false, &mut picked)?;
        self.move_cards(&picked.as_slice()[..np], e.move_pos, true)
    }

    #[inline(never)]
    fn exec_hand_grave_draw(&mut self, e: FastEffect) -> FR {
        if e.v1 != 0 {
            return self.record_unmodeled("ExamHandGraveCountCardDraw with effectValue1 != 0 (grave-side branch)");
        }
        let mut tmp = SmallU16::new();
        if self.has_pool_overflow() {
            let hand = &mut self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().hand;
            for &c in hand.iter() {
                tmp.push(c);
            }
            hand.clear();
        } else {
            let hn = self.st.hand_len as usize;
            for k in 0..hn {
                tmp.push(self.st.hand[k] as u16);
            }
            self.st.hand_len = 0;
        }
        let hn = tmp.len();
        self.move_cards(tmp.as_slice(), MovePos::Grave, false)?;
        self.draw(hn as i32, false)
    }

    #[inline(never)]
    fn exec_add_grow(&mut self, e: FastEffect, is_inline: bool) -> FR {
        let mut cands = SmallU16::new();
        let nc = self.pick_cards(e.search_idx, 0, e, false, &mut cands)?;
        let gs = e.grow_start as usize;
        let gl = e.grow_len as usize;
        for i in 0..nc {
            let c = cands.as_slice()[i];
            for k in 0..gl {
                let gid = if is_inline {
                    self.round.inline_grow_ids[gs + k]
                } else {
                    self.fm().grow_ids[gs + k]
                };
                if self.playing_card() == c {
                    self.push_pending_grow(c, gid);
                } else {
                    self.apply_grow_to_card(c, gid)?;
                }
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn exec_force_play_search(&mut self, e: FastEffect, card: u16) -> FR {
        let free = e.op == EffectOp::ExamForcePlayCardSearch;
        if free && e.v1 != 0 {
            self.effect_set_stamina(self.st.stamina - e.v1);
        }
        let mut picked = SmallU16::new();
        let sr = self.fm().searches[e.search_idx as usize];
        let np = if sr.is_direct_pos {
            if card != NONE16 && self.card_matches_search_form(card, e.search_idx) {
                picked.push(card);
                1
            } else {
                0
            }
        } else {
            if sr.is_self
                && self.st.active_enchant != NONE8
                && (self.enchant_ref(self.st.active_enchant as usize).flags & ENC_ENCORE) != 0
            {
                return Ok(());
            }
            let cnt = if e.pick_is_all { 0 } else { 1 };
            self.pick_cards(e.search_idx, cnt, e, false, &mut picked)?
        };
        let cmd_owned = self.st.in_play_card || self.st.in_turn_end;
        let fl = (free as u8) | ((cmd_owned as u8) << 1);
        for i in 0..np {
            self.push_force_play(picked.as_slice()[i], fl);
        }
        Ok(())
    }

    #[inline(never)]
    fn exec_card_create_id(&mut self, e: FastEffect, is_inline: bool) -> FR {
        if e.create_len == 0 {
            return Ok(());
        }
        let mut min = e.pick_min as i32;
        let mut max = if e.pick_max != 0 { e.pick_max as i32 } else { min };
        if e.pick_shortage {
            let found = if e.pick_ref_search != NONE16 {
                self.search_count_idx(e.pick_ref_search)?
            } else {
                0
            };
            min = (min - found).max(0);
            max = (max - found).max(0);
        }
        let count = if min == max {
            min
        } else {
            self.next_rand(max.wrapping_sub(min) as u32)
                .wrapping_add(min as u32) as i32
        };
        if count <= 0 {
            return Ok(());
        }
        let fi = if is_inline {
            self.round.inline_create_forms[e.create_start as usize]
        } else {
            self.fm().create_forms[e.create_start as usize]
        };
        let up = self.fm().forms[fi as usize].upgrade_count;
        let dest = if e.move_pos == MovePos::Default { MovePos::DeckRandom } else { e.move_pos };
        if O::ENABLED {
            return self.exec_card_create_id_observed(fi, up, count as usize, dest);
        }
        let mut created = SmallU16::new();
        for _ in 0..count as usize {
            let nc = self.alloc_card(FastCard { form_idx: fi, up, ..FastCard::default() });
            self.arm_card_growth_one(nc)?;
            created.push(nc);
        }
        self.move_cards(created.as_slice(), dest, dest == MovePos::Hand)
    }

    #[cold]
    #[inline(never)]
    fn exec_card_create_id_observed(&mut self, fi: u16, up: i8, count: usize, dest: MovePos) -> FR {
        let pos_str = match dest {
            MovePos::Hand if self.hand_slots() == 0 => "ProduceCardMovePositionType_DeckFirst",
            MovePos::Hand => "ProduceCardMovePositionType_Hand",
            MovePos::Hold => "ProduceCardMovePositionType_Hold",
            MovePos::Grave | MovePos::Default => "ProduceCardMovePositionType_Grave",
            MovePos::Lost => "ProduceCardMovePositionType_Lost",
            MovePos::DeckTop => "ProduceCardMovePositionType_DeckFirst",
            MovePos::DeckRandom => "ProduceCardMovePositionType_DeckRandom",
            MovePos::Deck => "ProduceCardMovePositionType_Deck",
        };
        let id_owned = self.fm().form_id_str(fi).to_owned();
        if count == 1 {
            let nc = self.alloc_card(FastCard { form_idx: fi, up, ..FastCard::default() });
            self.observer
                .on_card_create_single(nc, &id_owned, up as i32, pos_str)?;
            self.arm_card_growth_one(nc)?;
            let eff_dest = if dest == MovePos::Hand && self.hand_slots() == 0 {
                MovePos::DeckTop
            } else {
                dest
            };
            return self.move_cards(&[nc], eff_dest, eff_dest == MovePos::Hand);
        }
        let batch = self
            .observer
            .on_card_create_batch_check(&id_owned, up as i32, count)?;
        let mut created = Vec::with_capacity(count);
        for _ in 0..count {
            let nc = self.alloc_card(FastCard { form_idx: fi, up, ..FastCard::default() });
            self.arm_card_growth_one(nc)?;
            created.push(nc);
        }
        // Place cards into piles first, bind batch GUIDs in pool encounter order, then fire arrivals.
        let arrivals = self.place_created_only(&created, dest);
        let piles = self.copy_piles_u16();
        self.observer.on_card_create_batch_bind(
            &created,
            batch,
            &id_owned,
            up as i32,
            pos_str,
            [&piles[0], &piles[1], &piles[2], &piles[3], &piles[4]],
        );
        if arrivals > 0 {
            if !self.round.supports.is_empty() && self.can_roll_arrival_support_upgrades() {
                self.check_support_upgrades(&created[..arrivals])?;
            }
            for &c in &created[..arrivals] {
                self.apply_card_move_trigger(c, crate::master::MOVE_TRIG_HAND, false)?;
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn place_created_only(&mut self, cards: &[u16], dest: MovePos) -> usize {
        if cards.is_empty() {
            return 0;
        }
        let need_ov = self.has_pool_overflow()
            || cards.iter().any(|&c| c >= NONE8 as u16)
            || match dest {
                MovePos::Hand => {
                    let fit = self.hand_slots().min(cards.len());
                    let ov = cards.len() - fit;
                    self.st.hand_len as usize + fit > self.st.hand.len()
                        || self.st.deck_len as usize + ov > MAX_CARDS
                }
                MovePos::Hold => self.st.hold_len as usize + cards.len() > self.st.hold.len(),
                MovePos::Grave | MovePos::Default => self.st.grave_len as usize + cards.len() > MAX_CARDS,
                MovePos::Lost => self.st.lost_len as usize + cards.len() > MAX_CARDS,
                MovePos::Deck | MovePos::DeckTop | MovePos::DeckRandom => {
                    self.st.deck_len as usize + cards.len() > MAX_CARDS
                }
            };
        if need_ov {
            let hand_slots = self.hand_slots();
            match dest {
                MovePos::DeckRandom => {
                    let bound = self.deck_len() as u32;
                    let mut keyed: Vec<(usize, usize, u16)> = cards
                        .iter()
                        .enumerate()
                        .map(|(k, &c)| (self.next_rand(bound) as usize, k, c))
                        .collect();
                    keyed.sort_unstable_by_key(|&(i, o, _)| (i, o));
                    let p = self.promote_pools_to_overflow();
                    for (pos, _, c) in keyed {
                        let idx = pos.min(p.deck.len());
                        p.deck.insert(idx, c);
                    }
                    0
                }
                MovePos::Hand => {
                    let fit = hand_slots.min(cards.len());
                    let p = self.promote_pools_to_overflow();
                    p.deck.splice(..0, cards[fit..].iter().copied());
                    p.hand.extend_from_slice(&cards[..fit]);
                    fit
                }
                MovePos::DeckTop => {
                    let p = self.promote_pools_to_overflow();
                    p.deck.splice(..0, cards.iter().copied());
                    0
                }
                MovePos::Grave | MovePos::Default => {
                    self.promote_pools_to_overflow().grave.extend_from_slice(cards);
                    0
                }
                MovePos::Lost => {
                    self.promote_pools_to_overflow().lost.extend_from_slice(cards);
                    0
                }
                MovePos::Hold => {
                    self.promote_pools_to_overflow().hold.extend_from_slice(cards);
                    0
                }
                MovePos::Deck => {
                    self.promote_pools_to_overflow().deck.extend_from_slice(cards);
                    0
                }
            }
        } else {
            match dest {
                MovePos::DeckRandom => {
                    let bound = self.st.deck_len as u32;
                    let mut keyed: Vec<(usize, usize, u8)> = cards
                        .iter()
                        .enumerate()
                        .map(|(k, &c)| (self.next_rand(bound) as usize, k, c as u8))
                        .collect();
                    keyed.sort_unstable_by_key(|&(i, o, _)| (i, o));
                    for (pos, _, cb) in keyed {
                        let dn = self.st.deck_len as usize;
                        let idx = pos.min(dn);
                        self.st.deck.copy_within(idx..dn, idx + 1);
                        self.st.deck[idx] = cb;
                        self.st.deck_len = (dn + 1) as u8;
                    }
                    0
                }
                MovePos::Hand => {
                    let fit = self.hand_slots().min(cards.len());
                    let ov = cards.len() - fit;
                    if ov > 0 {
                        let dn = self.st.deck_len as usize;
                        self.st.deck.copy_within(0..dn, ov);
                        for (k, &c) in cards[fit..].iter().enumerate() {
                            self.st.deck[k] = c as u8;
                        }
                        self.st.deck_len = (dn + ov) as u8;
                    }
                    let hn = self.st.hand_len as usize;
                    for (k, &c) in cards[..fit].iter().enumerate() {
                        self.st.hand[hn + k] = c as u8;
                    }
                    self.st.hand_len = (hn + fit) as u8;
                    fit
                }
                MovePos::DeckTop => {
                    let dn = self.st.deck_len as usize;
                    let sl = cards.len();
                    self.st.deck.copy_within(0..dn, sl);
                    for (k, &c) in cards.iter().enumerate() {
                        self.st.deck[k] = c as u8;
                    }
                    self.st.deck_len = (dn + sl) as u8;
                    0
                }
                MovePos::Grave | MovePos::Default => {
                    let gn = self.st.grave_len as usize;
                    for (k, &c) in cards.iter().enumerate() {
                        self.st.grave[gn + k] = c as u8;
                    }
                    self.st.grave_len = (gn + cards.len()) as u8;
                    0
                }
                MovePos::Lost => {
                    let ln = self.st.lost_len as usize;
                    for (k, &c) in cards.iter().enumerate() {
                        self.st.lost[ln + k] = c as u8;
                    }
                    self.st.lost_len = (ln + cards.len()) as u8;
                    0
                }
                MovePos::Hold => {
                    let hln = self.st.hold_len as usize;
                    for (k, &c) in cards.iter().enumerate() {
                        self.st.hold[hln + k] = c as u8;
                    }
                    self.st.hold_len = (hln + cards.len()) as u8;
                    0
                }
                MovePos::Deck => {
                    let dn = self.st.deck_len as usize;
                    for (k, &c) in cards.iter().enumerate() {
                        self.st.deck[dn + k] = c as u8;
                    }
                    self.st.deck_len = (dn + cards.len()) as u8;
                    0
                }
            }
        }
    }

    #[inline]
    fn block_val_add(&self, v2: i32) -> i32 {
        gain_f(self.st.block, v2)
    }

    fn create_copies_fast(&mut self, eff: FastEffect, count: i32) -> FR {
        if eff.search_idx == NONE16 {
            return Ok(());
        }
        let sr = self.fm().searches[eff.search_idx as usize];
        let dest = if eff.move_pos == MovePos::Default { MovePos::Hand } else { eff.move_pos };
        if !sr.is_fresh_pool {
            let mut picked = SmallU16::new();
            let np = self.pick_cards(eff.search_idx, count, eff, false, &mut picked)?;
            if np == 0 {
                return Ok(());
            }
            let mut created = SmallU16::new();
            for k in 0..np {
                let src = picked.as_slice()[k];
                let mut copy = *self.card_ref(src);
                copy.flags &= !CARD_HOLD_RELEASE;
                copy.move_used_turn = -1;
                let nc = self.alloc_card(copy);
                if O::ENABLED {
                    self.observer.on_card_dup(src, nc);
                }
                if (copy.flags & CARD_HAS_SUPPORT) != 0 || copy.support_len > 0 {
                    self.revert_support_upgrades(nc);
                }
                if O::ENABLED {
                    let fc = *self.card_ref(nc);
                    let id_str = self.fm().form_id_str(fc.form_idx).to_owned();
                    self.observer
                        .on_card_create_single(nc, &id_str, fc.up as i32, "copy")?;
                }
                created.push(nc);
            }
            return self.move_cards(created.as_slice(), dest, dest == MovePos::Hand);
        }
        // Fresh pool (ProduceCardPool) creation (e.g. SSR random drink!)
        let plan = self.round.plan_code;
        let ps = sr.pool_start as usize;
        let pl = sr.pool_len as usize;
        let mut forms: Vec<u16> = Vec::with_capacity(pl.max(32));
        {
            let entries = &self.fm().pool_entries[ps..ps + pl];
            for ent in entries {
                if (ent.plan_code != 0 && ent.plan_code != plan && !self.round.is_whitelisted(ent.form_idx))
                    || self.round.is_blacklisted(ent.form_idx)
                {
                    continue;
                }
                let copies = if eff.pick_is_select { 1 } else { ent.copies as usize };
                if copies == 0 { continue; }
                for _ in 0..copies {
                    forms.push(ent.form_idx);
                }
            }
        }
        let hooked = eff.pick_is_select && S::HAS_HOOK && self.selector.has_active_hook();
        let shortage_bounds = if eff.pick_shortage {
            let mut smin = (eff.pick_min as i32).max(0);
            let mut smax = if eff.pick_max != 0 {
                eff.pick_max as i32
            } else {
                smin
            };
            let found = if eff.pick_ref_search != NONE16 {
                self.search_count_idx(eff.pick_ref_search)?
            } else {
                0
            };
            smin = (smin - found).max(0);
            smax = (smax - found).max(0);
            Some((smin, smax))
        } else {
            None
        };
        if shortage_bounds.is_some_and(|(_, smax)| smax <= 0) && !hooked {
            if sr.order == SearchOrder::Random {
                for _ in 0..forms.len() {
                    self.next_key();
                }
            }
            return Ok(());
        }
        if hooked {
            let n = forms.len();
            if sr.order == SearchOrder::Random && n > 0 {
                for _ in 0..n { self.next_key(); }
                Self::order_forms_with(self, &mut forms, sr.order);
            }
            if sr.limit > 0 {
                forms.truncate(sr.limit as usize);
            }
            let mut min = (eff.pick_min as i32).max(0);
            let mut max = (eff.pick_max as i32).max(min);
            if !self.selector.is_recorded_history() && eff.pick_shortage {
                let found = self.search_count_idx(eff.pick_ref_search)?;
                min = (min - found).max(0);
                max = (max - found).max(0);
            }
            let cands: Vec<SelectCand> = forms
                .iter()
                .map(|&fi| {
                    let f = self.fm().forms[fi as usize];
                    SelectCand {
                        handle: NONE16,
                        form_idx: fi,
                        id_hash: f.id_hash,
                        up: f.upgrade_count,
                        cust_count: 0,
                        is_trouble: (f.flags & FORM_IS_TRB) != 0,
                    }
                })
                .collect();
            let fm_ptr = self.fm;
            let meta = SelectMeta {
                turn: self.st.turn,
                effect_tag: 0x51e7_0001_cafe_babe ^ ((eff.op as u64) << 8) ^ (eff.move_pos as u64),
                is_deck_hold: eff.op == EffectOp::ExamCardMove
                    && eff.move_pos == MovePos::Hold
                    && matches!(sr.pos, SearchPos::Deck | SearchPos::DeckGrave),
                destructive: matches!(eff.move_pos, MovePos::Grave | MovePos::Lost | MovePos::Deck),
            };
            let outcome = self.selector.select_indexes(
                &cands,
                min.min(cands.len() as i32),
                max.min(cands.len() as i32),
                meta,
                unsafe { &(*fm_ptr).form_ids },
            )?;
            if let SelectOutcome::Picked(indexes) = outcome {
                if indexes.is_empty() {
                    return Ok(());
                }
                let mut created = SmallU16::new();
                for idx in indexes {
                    let fi = forms[idx];
                    let up = self.fm().forms[fi as usize].upgrade_count;
                    let nc = self.alloc_card(FastCard { form_idx: fi, up, ..FastCard::default() });
                    if O::ENABLED {
                        let id_str = self.fm().form_id_str(fi).to_owned();
                        self.observer
                            .on_card_create_single(nc, &id_str, up as i32, "copy")?;
                    }
                    self.arm_card_growth_one(nc)?;
                    created.push(nc);
                }
                return self.move_cards(created.as_slice(), dest, dest == MovePos::Hand);
            }
        }
        if forms.is_empty() {
            if eff.pick_is_select && self.st.strict_select_replay {
                self.record_select(Vec::new());
            }
            return Ok(());
        }
        let n = forms.len();
        if eff.pick_is_select && S::HAS_MOVE_TARGETS && self.selector.move_targets_len() > 0 {
            let take = if count > 0 { count as usize } else { usize::MAX };
            let target_len = self.selector.move_targets_len().min(take);
            let mut picked_forms: Vec<u16> = Vec::new();
            let mut chosen: Vec<usize> = Vec::new();
            for i in 0..target_len {
                let (tid_ref, target_sub) = self.selector.move_target_at(i);
                let target_id = tid_ref.to_owned();
                let mut candidates = Vec::new();
                let mut exact = false;
                for (index, &fi) in forms.iter().enumerate() {
                    if chosen.contains(&index) {
                        continue;
                    }
                    if self.fm().form_id_str(fi) != target_id.as_str() {
                        continue;
                    }
                    let up = self.fm().forms[fi as usize].upgrade_count as i32;
                    let matching = up == target_sub;
                    if matching && !exact {
                        candidates.clear();
                        exact = true;
                    }
                    if !exact || matching {
                        candidates.push(index);
                    }
                }
                let Some(&first) = candidates.first() else {
                    break;
                };
                let mut index = first;
                let mut fi = forms[first];
                if self.round.auto_select && candidates.len() > 1 {
                    let mut best = self.evaluate_card_select_form(fi)?;
                    for &alt in &candidates[1..] {
                        let score = self.evaluate_card_select_form(forms[alt])?;
                        if score > best {
                            best = score;
                            index = alt;
                            fi = forms[alt];
                        }
                    }
                }
                chosen.push(index);
                picked_forms.push(fi);
            }
            if !picked_forms.is_empty() {
                self.selector.consume_move_targets(picked_forms.len());
                if sr.order == SearchOrder::Random {
                    for _ in 0..n * 2 {
                        self.next_key();
                    }
                }
                let mut created = SmallU16::new();
                for fi in picked_forms {
                    let up = self.fm().forms[fi as usize].upgrade_count;
                    let nc = self.alloc_card(FastCard { form_idx: fi, up, ..FastCard::default() });
                    if O::ENABLED {
                        let id_str = self.fm().form_id_str(fi).to_owned();
                        self.observer
                            .on_card_create_single(nc, &id_str, up as i32, "copy")?;
                    }
                    self.arm_card_growth_one(nc)?;
                    created.push(nc);
                }
                return self.move_cards(created.as_slice(), dest, dest == MovePos::Hand);
            }
        }
        let take_n = if eff.pick_is_select && self.st.strict_select_replay {
            if sr.order == SearchOrder::Random {
                for _ in 0..n { self.next_key(); }
                Self::order_forms_with(self, &mut forms, sr.order);
            } else {
                Self::order_forms_with(self, &mut forms, sr.order);
            }
            let pool_len = if sr.limit > 0 { n.min(sr.limit as usize) } else { n };
            let mut min = (eff.pick_min as i32).max(0);
            let mut max = (eff.pick_max as i32).max(min);
            if eff.pick_shortage {
                let found = self.search_count_idx(eff.pick_ref_search)?;
                min = (min - found).max(0);
                max = (max - found).max(0);
            }
            let lo = (min as usize).min(pool_len);
            let hi = (max as usize).min(pool_len);
            let cn = if count > 0 { (count as usize).clamp(lo, hi) } else { hi };
            self.record_select((0..cn).collect());
            cn
        } else if !eff.pick_is_random {
            if sr.order == SearchOrder::Random {
                for _ in 0..n { self.next_key(); }
            }
            Self::order_forms_with(self, &mut forms, sr.order);
            if S::HAS_MOVE_TARGETS
                && self.selector.move_targets_present()
                && eff.pick_is_select
                && eff.pick_min == 0
            {
                return Ok(());
            }
            let desired = if count > 0 { count as usize } else { n };
            let lim = if sr.limit > 0 { sr.limit as usize } else { n };
            desired.min(lim).min(n)
        } else {
            let last = sr.order == SearchOrder::Last;
            let mut ranked: Vec<(u16, usize)> = forms
                .iter()
                .enumerate()
                .map(|(i, &f)| (f, if last { n - i - 1 } else { i }))
                .collect();
            if sr.order == SearchOrder::Random {
                for _ in 0..n {
                    self.next_key();
                }
                Self::order_ranked_forms_random(self, &mut ranked);
            }
            if sr.limit > 0 && (sr.limit as usize) < ranked.len() {
                ranked.truncate(sr.limit as usize);
            }
            let (rmin, rmax) = if let Some(b) = shortage_bounds {
                b
            } else {
                let mn = eff.pick_min as i32;
                let mx = if eff.pick_max != 0 { eff.pick_max as i32 } else { mn };
                (mn, mx)
            };
            let sampled = self
                .next_rand((rmax.wrapping_add(1).wrapping_sub(rmin)) as u32)
                .wrapping_add(rmin as u32) as usize;
            Self::order_ranked_forms_random(self, &mut ranked);
            ranked.truncate(sampled);
            if ranked.len() > 1 {
                ranked.sort_by_key(|&(_, rank)| rank);
            }
            let out_len = ranked.len();
            for (dst, (f, _)) in forms.iter_mut().zip(ranked) {
                *dst = f;
            }
            out_len
        };
        if take_n == 0 {
            return Ok(());
        }
        let mut created = SmallU16::new();
        for k in 0..take_n {
            let fi = forms[k];
            let up = self.fm().forms[fi as usize].upgrade_count;
            let nc = self.alloc_card(FastCard { form_idx: fi, up, ..FastCard::default() });
            if O::ENABLED {
                let id_str = self.fm().form_id_str(fi).to_owned();
                self.observer
                    .on_card_create_single(nc, &id_str, up as i32, "copy")?;
            }
            self.arm_card_growth_one(nc)?;
            created.push(nc);
        }
        self.move_cards(created.as_slice(), dest, dest == MovePos::Hand)
    }

    fn order_ranked_forms_random(&mut self, arr: &mut [(u16, usize)]) {
        let mut keyed: Vec<(i32, usize, (u16, usize))> = arr
            .iter()
            .enumerate()
            .map(|(i, &item)| (self.next_key() as i32, i, item))
            .collect();
        keyed.sort_unstable_by_key(|&(k, i, _)| (k, i));
        for (dst, (_, _, item)) in arr.iter_mut().zip(keyed) {
            *dst = item;
        }
    }

    fn order_forms_with(&mut self, arr: &mut [u16], ord: SearchOrder) {
        match ord {
            SearchOrder::First => {}
            SearchOrder::Last => arr.reverse(),
            SearchOrder::Random => {
                let mut keyed: Vec<(i32, usize, u16)> = arr
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| (self.next_key() as i32, i, f))
                    .collect();
                keyed.sort_unstable_by_key(|&(k, i, _)| (k, i));
                for (dst, (_, _, f)) in arr.iter_mut().zip(keyed) {
                    *dst = f;
                }
            }
        }
    }

    #[inline]
    fn hand_contains(&self, c: u16) -> bool {
        if let Some(ov) = self.overflow.as_deref() {
            if let Some(p) = ov.pools.as_ref() {
                return p.hand.contains(&c);
            }
        }
        c < NONE8 as u16 && self.st.hand[..self.st.hand_len as usize].contains(&(c as u8))
    }

    #[inline]
    fn card_pile_rposition(&self, c: u16) -> Option<usize> {
        if let Some(ov) = self.overflow.as_deref() {
            if let Some(p) = ov.pools.as_ref() {
                return p.hold.iter().rposition(|&x| x == c)
                    .or_else(|| p.lost.iter().rposition(|&x| x == c))
                    .or_else(|| p.grave.iter().rposition(|&x| x == c))
                    .or_else(|| p.deck.iter().rposition(|&x| x == c))
                    .or_else(|| p.hand.iter().rposition(|&x| x == c));
            }
        }
        if c >= NONE8 as u16 {
            return None;
        }
        let cb = c as u8;
        self.st.hold[..self.st.hold_len as usize].iter().rposition(|&x| x == cb)
            .or_else(|| self.st.lost[..self.st.lost_len as usize].iter().rposition(|&x| x == cb))
            .or_else(|| self.st.grave[..self.st.grave_len as usize].iter().rposition(|&x| x == cb))
            .or_else(|| self.st.deck[..self.st.deck_len as usize].iter().rposition(|&x| x == cb))
            .or_else(|| self.st.hand[..self.st.hand_len as usize].iter().rposition(|&x| x == cb))
    }

    fn pick_cards_hooked_select(&mut self, sidx: u16, count: i32, eff: FastEffect, upgrade_only: bool, out: &mut SmallU16) -> FR<usize> {
        let sr = self.fm().searches[sidx as usize];
        out.clear();
        let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
        if sr.order == SearchOrder::Random && nc > 0 {
            for _ in 0..nc { self.next_key(); }
            self.order_cards(out.as_mut_slice(), sr.order);
        } else if nc > 0 {
            self.order_cards(out.as_mut_slice(), sr.order);
        }
        let pool_len = if sr.limit > 0 { nc.min(sr.limit as usize) } else { nc };
        let mut min = (eff.pick_min as i32).max(0);
        let mut max = (eff.pick_max as i32).max(min);
        if eff.pick_shortage {
            let found = self.search_count_idx(eff.pick_ref_search)?;
            min = (min - found).max(0);
            max = (max - found).max(0);
        }
        let lo = (min as usize).min(pool_len);
        let hi = (max as usize).min(pool_len);
        let n_take = if count > 0 { (count as usize).clamp(lo, hi) } else { hi };
        let start = if matches!(sr.pos, SearchPos::Hand | SearchPos::HandGrave | SearchPos::DeckHand)
            && eff.move_pos != MovePos::Hand
            && n_take < pool_len
        {
            pool_len - n_take
        } else {
            0
        };
        self.record_select((start..start + n_take).collect());
        if start > 0 && n_take > 0 {
            out.as_mut_slice().copy_within(start..start + n_take, 0);
        }
        out.truncate(n_take);
        Ok(n_take)
    }

    #[cold]
    #[inline(never)]
    fn evaluate_card_select_form(&mut self, fi: u16) -> FR<f64> {
        let up = self.fm().forms[fi as usize].upgrade_count as i32;
        let id = self.fm().form_id_str(fi).to_owned();
        self.evaluate_card_select_inner(&id, up, None)
    }

    #[cold]
    #[inline(never)]
    fn evaluate_card_select_card(&mut self, c: u16) -> FR<f64> {
        let fc = *self.card_ref(c);
        let id = self.fm().form_id_str(fc.form_idx).to_owned();
        self.evaluate_card_select_inner(&id, fc.up as i32, Some((c, fc)))
    }

    #[cold]
    #[inline(never)]
    fn evaluate_card_select_inner(&mut self, id: &str, up: i32, live: Option<(u16, FastCard)>) -> FR<f64> {
        use crate::selection::{enum_name, SelectionTables};
        let master = &self.master;
        let tables = master
            .selection
            .get_or_init(|| SelectionTables::load(master));
        let divisor = if self.round.select_plan_three
            && self.round.settings.auto_play_enable_version < 2
        {
            1
        } else {
            2
        };
        let term = (self.st.limit_turn - self.st.turn) / divisor + 1;
        let effect_type = self.round.select_effect_type.as_ref();
        let weights = [term, -1]
            .iter()
            .find_map(|t| tables.weights.get(t)?.get(effect_type))
            .copied()
            .unwrap_or([1; 3]);
        if let Some(&fixed) = tables.fixed.get(&term).and_then(|rows| rows.get(id)) {
            if fixed < 0 {
                return Ok(f64::from(fixed));
            }
        }
        let row = master.card(id, up);
        let resolved = master.card_effects(id, up);
        if row.is_null() || resolved.is_null() || !arr(&resolved["unresolved"]).is_empty() {
            let msg = format!(
                "Cannot evaluate native card selection for {id}: unresolved play effects"
            );
            self.observer.set_error(msg);
            return Err(FastErr::Unsupported);
        }
        let original = || {
            arr(&resolved["effects"])
                .iter()
                .map(|e| (e, e["_produceExamTriggerId"].as_str()))
        };
        let mut edits: Option<Vec<(&crate::Cell, Option<&str>)>> = None;
        let mut play_trigger = s(&row["playProduceExamTriggerId"]);
        let (value, count, points) = if let Some((c, fc)) = live {
            // Note: in FastCard, `lesson_val_add`, `lesson_hit_add`, `fpp_add` already incorporate
            // customizers + added grows! Apply only play-link/trigger rewrites from `card_custom_raw` if any.
            let mut val = i64::from(fc.lesson_val_add);
            let mut cnt = i64::from(fc.lesson_hit_add);
            let mut pts = i64::from(fc.fpp_add);
            if let Some(ov) = self.overflow.as_deref() {
                for &(hc, gid) in &ov.post_play_grows {
                    if hc == c {
                        let g = self.fm().grows[gid as usize];
                        match g.kind {
                            GrowKind::LessonReduce => val -= i64::from(g.value),
                            GrowKind::LessonCountReduce => cnt -= i64::from(g.value),
                            GrowKind::FullPowerPointReduce => pts -= i64::from(g.value),
                            _ => {}
                        }
                    }
                }
            }
            if let Some(raw_mods) = self.round.card_custom_raw.get(c as usize) {
                for m in arr(raw_mods) {
                    match enum_name(&m["growType"]) {
                        "PlayTriggerChange" => play_trigger = s(&m["triggerId"]),
                        "PlayEffectTriggerChange" => {
                            for (_, trigger) in edits.get_or_insert_with(|| original().collect()) {
                                if trigger.is_some()
                                    && arr(&m["targetTriggerIds"])
                                        .iter()
                                        .any(|t| t.as_str() == *trigger)
                                {
                                    *trigger = Some(s(&m["triggerId"]));
                                }
                            }
                        }
                        "EffectChange" => {
                            for (effect, _) in edits.get_or_insert_with(|| original().collect()) {
                                if arr(&m["targetEffectIds"]).contains(&effect["id"]) {
                                    let eid = s(&m["effectId"]);
                                    *effect = master.effect(eid);
                                    if effect.is_null() {
                                        self.observer.set_error(format!("Missing selection effect {eid}"));
                                        return Err(FastErr::Unsupported);
                                    }
                                }
                            }
                        }
                        "EffectAdd" => {
                            let eid = s(&m["effectId"]);
                            let effect = master.effect(eid);
                            if effect.is_null() {
                                self.observer.set_error(format!("Missing selection effect {eid}"));
                                return Err(FastErr::Unsupported);
                            }
                            edits
                                .get_or_insert_with(|| original().collect())
                                .push((effect, effect["_produceExamTriggerId"].as_str()));
                        }
                        _ => {}
                    }
                }
            }
            (val, cnt, pts)
        } else {
            (0, 0, 0)
        };
        let play_coefficient = tables.triggers.get(play_trigger).copied().unwrap_or(1.0);
        let mut sums = [0.0_f64; 3];
        let keep = if edits.is_none() { usize::MAX } else { 0 };
        for (effect, trigger) in original().take(keep).chain(edits.into_iter().flatten()) {
            let coefficient = trigger
                .and_then(|key| tables.triggers.get(key))
                .copied()
                .unwrap_or(1.0)
                * play_coefficient;
            let ty = enum_name(&effect["effectType"]);
            if ty == "ExamLesson" || ty == "ExamLessonFullPowerPoint" {
                let hits = i64::from(n(&effect["effectCount"])) + count;
                let v = (i64::from(n(&effect["effectValue1"])) + value) as i32;
                sums[0] += f64::from(v.wrapping_mul(hits as i32) as f32 * coefficient);
                if ty == "ExamLessonFullPowerPoint" {
                    let rate = (f64::from(n(&effect["effectValue2"])) / 1000.0) as f32;
                    sums[2] += f64::from(hits as f32 * rate * coefficient);
                }
            } else if ty == "ExamFullPowerPoint" {
                sums[1] += f64::from(
                    (i64::from(n(&effect["effectValue1"])) + points) as f32 * coefficient,
                );
            }
        }
        Ok((sums[1] * f64::from(weights[1])
            + sums[0] * f64::from(weights[0])
            + sums[2] * f64::from(weights[2]))
        .trunc())
    }

    #[cold]
    #[inline(never)]
    fn pick_cards_driver_hook(
        &mut self,
        sidx: u16,
        eff: FastEffect,
        upgrade_only: bool,
        out: &mut SmallU16,
    ) -> FR<(bool, usize, bool)> {
        let sr = self.fm().searches[sidx as usize];
        out.clear();
        let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
        let mut ordered = false;
        if sr.order == SearchOrder::Random && nc > 0 {
            for _ in 0..nc {
                self.next_key();
            }
            self.order_cards(out.as_mut_slice(), sr.order);
            ordered = true;
        }
        if sr.limit > 0 && (sr.limit as usize) < nc {
            out.truncate(sr.limit as usize);
        }
        let pool_len = out.len();
        let mut min = (eff.pick_min as i32).max(0);
        let mut max = (eff.pick_max as i32).max(min);
        if !self.selector.is_recorded_history() && eff.pick_shortage {
            let found = self.search_count_idx(eff.pick_ref_search)?;
            min = (min - found).max(0);
            max = (max - found).max(0);
        }
        let cands: Vec<SelectCand> = out
            .as_slice()
            .iter()
            .map(|&c| {
                let fc = *self.card_ref(c);
                let f = self.fm().forms[fc.form_idx as usize];
                SelectCand {
                    handle: c,
                    form_idx: fc.form_idx,
                    id_hash: f.id_hash,
                    up: fc.up,
                    cust_count: fc.cust_count,
                    is_trouble: (f.flags & FORM_IS_TRB) != 0,
                }
            })
            .collect();
        let fm_ptr = self.fm;
        let meta = SelectMeta {
            turn: self.st.turn,
            effect_tag: 0x51e7_0001_cafe_babe ^ ((eff.op as u64) << 8) ^ (eff.move_pos as u64),
            is_deck_hold: eff.op == EffectOp::ExamCardMove
                && eff.move_pos == MovePos::Hold
                && matches!(sr.pos, SearchPos::Deck | SearchPos::DeckGrave),
            destructive: matches!(eff.move_pos, MovePos::Grave | MovePos::Lost | MovePos::Deck),
        };
        let outcome = self.selector.select_indexes(
            &cands,
            min.min(pool_len as i32),
            max.min(pool_len as i32),
            meta,
            unsafe { &(*fm_ptr).form_ids },
        )?;
        match outcome {
            SelectOutcome::Picked(indexes) => {
                let mut picked = Vec::with_capacity(indexes.len());
                for i in indexes {
                    picked.push(out.as_slice()[i]);
                }
                out.clear();
                for c in picked {
                    out.push(c);
                }
                Ok((true, out.len(), ordered))
            }
            SelectOutcome::Fallthrough => Ok((false, pool_len, ordered)),
        }
    }

    #[cold]
    #[inline(never)]
    fn pick_cards_move_targets(
        &mut self,
        sr: FastSearch,
        count: i32,
        ordered: bool,
        out: &mut SmallU16,
    ) -> FR<Option<usize>> {
        let take = if count > 0 { count as usize } else { usize::MAX };
        let target_len = self.selector.move_targets_len().min(take);
        let nc = out.len();
        let mut picked: Vec<u16> = Vec::new();
        let mut chosen: Vec<usize> = Vec::new();
        for i in 0..target_len {
            let (tid_ref, target_sub) = self.selector.move_target_at(i);
            let target_id = tid_ref.to_owned();
            let mut candidates = Vec::new();
            let mut exact = false;
            for (index, &c) in out.as_slice().iter().enumerate() {
                if chosen.contains(&index) || picked.contains(&c) {
                    continue;
                }
                let fc = *self.card_ref(c);
                if self.fm().form_id_str(fc.form_idx) != target_id.as_str() {
                    continue;
                }
                let matching = fc.up as i32 == target_sub;
                if matching && !exact {
                    candidates.clear();
                    exact = true;
                }
                if !exact || matching {
                    candidates.push(index);
                }
            }
            let Some(&first) = candidates.first() else {
                break;
            };
            let mut index = first;
            let mut c = out.as_slice()[first];
            if self.round.auto_select && candidates.len() > 1 {
                let mut best = self.evaluate_card_select_card(c)?;
                for &alt in &candidates[1..] {
                    let other = out.as_slice()[alt];
                    let score = self.evaluate_card_select_card(other)?;
                    if score > best {
                        best = score;
                        index = alt;
                        c = other;
                    }
                }
            }
            chosen.push(index);
            picked.push(c);
        }
        if !picked.is_empty() {
            self.selector.consume_move_targets(picked.len());
            if sr.order == SearchOrder::Random && !ordered {
                for _ in 0..nc * 2 {
                    self.next_key();
                }
            }
            out.clear();
            for c in picked {
                out.push(c);
            }
            return Ok(Some(out.len()));
        }
        Ok(None)
    }

    fn pick_cards(&mut self, sidx: u16, count: i32, eff: FastEffect, upgrade_only: bool, out: &mut SmallU16) -> FR<usize> {
        if sidx == NONE16 { return Ok(0); }
        let sr = self.fm().searches[sidx as usize];
        if eff.op == EffectOp::ExamCardMove && eff.move_pos == MovePos::Hand && self.hand_len() as i32 >= self.round.settings.hand_limit {
            let inc_hand = matches!(sr.pos, SearchPos::Hand | SearchPos::NotLost | SearchPos::DeckAll);
            if S::HAS_HOOK || S::HAS_MOVE_TARGETS {
                if inc_hand || eff.pick_is_select {
                    let before_rng = self.st.rng;
                    let res = self.pick_cards_impl(sidx, count, eff, upgrade_only, out);
                    if inc_hand
                        && res.as_ref().is_ok_and(|&np| {
                            out.as_slice()[..np].iter().any(|&c| self.hand_contains(c))
                        })
                    {
                        return res;
                    }
                    self.st.rng = before_rng;
                    res?;
                }
                if sr.order == SearchOrder::Random {
                    out.clear();
                    let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
                    for _ in 0..nc { self.next_key(); }
                }
                out.clear();
                return Ok(0);
            }
            if eff.pick_is_select && self.st.strict_select_replay {
                let before_rng = self.st.rng;
                let n_picked = self.pick_cards_hooked_select(sidx, count, eff, upgrade_only, out)?;
                if inc_hand
                    && out.as_slice()[..n_picked]
                        .iter()
                        .any(|&c| self.hand_contains(c))
                {
                    return Ok(n_picked);
                }
                self.st.rng = before_rng;
                if sr.order == SearchOrder::Random {
                    out.clear();
                    let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
                    for _ in 0..nc { self.next_key(); }
                }
                out.clear();
                return Ok(0);
            }
            if !inc_hand && !eff.pick_is_select {
                if sr.order == SearchOrder::Random {
                    out.clear();
                    let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
                    for _ in 0..nc { self.next_key(); }
                }
                out.clear();
                return Ok(0);
            }
        }
        self.pick_cards_impl(sidx, count, eff, upgrade_only, out)
    }

    fn pick_cards_impl(&mut self, sidx: u16, count: i32, eff: FastEffect, upgrade_only: bool, out: &mut SmallU16) -> FR<usize> {
        let sr = self.fm().searches[sidx as usize];
        let hooked = eff.pick_is_select && S::HAS_HOOK && self.selector.has_active_hook();
        if hooked {
            let (handled, np, _ordered) =
                self.pick_cards_driver_hook(sidx, eff, upgrade_only, out)?;
            if handled {
                return Ok(np);
            }
        }
        if !S::HAS_HOOK && eff.pick_is_select && self.st.strict_select_replay {
            return self.pick_cards_hooked_select(sidx, count, eff, upgrade_only, out);
        }
        let mut take = count;
        if eff.pick_shortage {
            let found = self.search_count_idx(eff.pick_ref_search)?;
            let max = (nz(eff.pick_max as i32, eff.pick_min as i32) - found).max(0);
            if max <= 0 {
                if sr.order == SearchOrder::Random {
                    out.clear();
                    let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
                    for _ in 0..nc { self.next_key(); }
                }
                out.clear();
                return Ok(0);
            }
            take = max;
        }
        out.clear();
        let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
        if nc == 0 { return Ok(0); }
        if eff.pick_is_select
            && S::HAS_MOVE_TARGETS
            && self.selector.move_targets_len() > 0
        {
            if let Some(np) = self.pick_cards_move_targets(sr, count, false, out)? {
                return Ok(np);
            }
        }
        if !eff.pick_is_random {
            if sr.order == SearchOrder::Random {
                for _ in 0..nc { self.next_key(); }
            }
            self.order_cards(out.as_mut_slice(), sr.order);
            if S::HAS_MOVE_TARGETS
                && self.selector.move_targets_present()
                && eff.pick_is_select
                && eff.pick_min == 0
            {
                out.clear();
                return Ok(0);
            }
            let desired = if take > 0 { take as usize } else { nc };
            let lim = if sr.limit > 0 { sr.limit as usize } else { nc };
            let n_take = desired.min(lim).min(nc);
            if eff.pick_is_select
                && matches!(sr.pos, SearchPos::Hand | SearchPos::HandGrave | SearchPos::DeckHand)
                && eff.move_pos != MovePos::Hand
                && n_take < nc
            {
                let start = nc - n_take;
                out.as_mut_slice().copy_within(start..nc, 0);
            }
            out.truncate(n_take);
            return Ok(n_take);
        }
        // pickRangeType == Random (exact match with pools.rs:1022-1061)
        let mut n = nc;
        if sr.order == SearchOrder::Random {
            for _ in 0..n { self.next_key(); }
        }
        self.order_cards(out.as_mut_slice(), sr.order);
        if sr.limit > 0 && (sr.limit as usize) < n {
            n = sr.limit as usize;
            out.truncate(n);
        }
        let (min, max) = if eff.pick_shortage {
            let found = if eff.pick_ref_search != NONE16 {
                self.search_count_idx(eff.pick_ref_search)?
            } else { 0 };
            let rmin = eff.pick_min as i32;
            let rmax = if eff.pick_max != 0 { eff.pick_max as i32 } else { rmin };
            ((rmin - found).max(0), (rmax - found).max(0))
        } else {
            let rmin = eff.pick_min as i32;
            let rmax = if eff.pick_max != 0 { eff.pick_max as i32 } else { rmin };
            (rmin, rmax)
        };
        let sampled = self
            .next_rand((max.wrapping_add(1).wrapping_sub(min)) as u32)
            .wrapping_add(min as u32) as usize;
        self.order_cards(&mut out.as_mut_slice()[..n], SearchOrder::Random);
        let take_n = n.min(sampled);
        out.truncate(take_n);
        if take_n > 1 {
            // Sort by pile index descending (matching pools.rs:1048-1061)
            if take_n <= MAX_CARDS {
                let mut ranked = [(0usize, 0u16); MAX_CARDS];
                let slice = out.as_slice();
                for k in 0..take_n {
                    let c = slice[k];
                    let rank = self.card_pile_rposition(c).unwrap_or(k);
                    ranked[k] = (rank, c);
                }
                ranked[..take_n].sort_by_key(|&(r, _)| r);
                let out_s = out.as_mut_slice();
                for k in 0..take_n { out_s[k] = ranked[k].1; }
            } else {
                let mut ranked: Vec<(usize, u16)> = out
                    .as_slice()
                    .iter()
                    .enumerate()
                    .map(|(k, &c)| (self.card_pile_rposition(c).unwrap_or(k), c))
                    .collect();
                ranked.sort_by_key(|&(r, _)| r);
                let out_s = out.as_mut_slice();
                for k in 0..take_n { out_s[k] = ranked[k].1; }
            }
        }
        Ok(take_n)
    }

    // ------------------------------------------------------------------
    // Top-level step(): play card / use drink / end turn
    // ------------------------------------------------------------------
    pub fn step(&mut self, action: i32) -> FR {
        match action {
            -1 => self.end_turn(false, true)?,
            i if i >= 0 => self.play_card_inner(i as usize, false, false, false)?,
            i => {
                let slot = (-2 - i) as usize;
                self.use_drink(slot)?;
            }
        }
        if S::HAS_HOOK {
            self.selector.verify_choices()?;
        }
        Ok(())
    }

    /// Execute one action while recording every Select menu's chosen candidate indices in prompt order.
    pub fn step_recording_selects(&mut self, action: i32, selects_out: &mut Vec<Vec<usize>>) -> FR {
        struct ClearRec(*mut *mut Vec<Vec<usize>>);
        impl Drop for ClearRec {
            fn drop(&mut self) {
                unsafe { *self.0 = std::ptr::null_mut(); }
            }
        }
        selects_out.clear();
        self.select_rec = selects_out as *mut Vec<Vec<usize>>;
        let _guard = ClearRec(&mut self.select_rec as *mut _);
        self.step(action)
    }

    pub(crate) fn use_drink(&mut self, slot: usize) -> FR {
        if self.is_finished() || slot >= self.drinks_len() || self.drink_uses(slot) <= 0 {
            return Err(FastErr::Illegal);
        }
        if slot < MAX_DRINKS {
            self.st.drinks[slot].uses -= 1;
        } else {
            self.overflow.as_deref_mut().unwrap().extra_drinks[slot - MAX_DRINKS].uses -= 1;
        }
        let prev_def = self.st.defer_score_limit;
        self.st.defer_score_limit = true;
        self.st.using_drink = true;
        let (start, len) = self.round.drink_span(slot);
        let mut res = Ok(());
        for k in 0..len as usize {
            let eidx = self.fm().drink_effect_ids[start as usize + k];
            if let Err(e) = self.apply_effect_idx(eidx, NONE16) {
                res = Err(e);
                break;
            }
        }
        self.st.using_drink = false;
        self.st.defer_score_limit = prev_def;
        let res = res.and_then(|_| self.drain_force_plays(false)).and_then(|_| self.check_score_limit());
        match res {
            Err(FastErr::ScoreLimit) => Ok(()),
            other => other,
        }
    }

    pub(crate) fn play_card_inner(&mut self, index: usize, free: bool, forced: bool, recorded: bool) -> FR {
        if self.is_finished() || index >= self.hand_len() {
            return Err(FastErr::Illegal);
        }
        let card = self.hand_card_at(index);
        self.card_mut(card).added_grow_count &= GROW_COUNT_MASK;
        let interactive = !recorded && !forced;
        if interactive && self.is_play_restricted(card) {
            return Err(FastErr::Illegal);
        }
        if S::HAS_MOVE_TARGETS {
            let ord = self.observer.current_turn_ordinal(self.st.turn);
            self.selector.on_play_input(self.st.turn, ord);
        }
        if interactive && self.st.play_count >= self.playable_this_turn() {
            return Err(FastErr::Illegal);
        }
        let (stats, req) = if free {
            (FastCosts { fixed_by: NONE16, ..FastCosts::default() }, 0)
        } else {
            self.card_stats(card)?
        };
        if !recorded && !self.can_pay(&stats, if forced { 0 } else { req }) {
            return Err(FastErr::Illegal);
        }
        let fc = *self.card_ref(card);
        let tidx = if fc.play_trigger_override != NONE16 {
            fc.play_trigger_override
        } else {
            self.fm().forms[fc.form_idx as usize].play_trigger
        };
        let usable = self.check_trigger_idx(tidx, None)?;
        if interactive && !usable {
            return Err(FastErr::Illegal);
        }

        let top_level = !self.st.in_play_card;
        let score_before = if top_level && self.st.in_turn_boundary { self.score_of() } else { 0 };
        self.st.in_play_card = true;
        self.st.auto_ended = false;
        let gate = self.capture_gate();
        let play_guard = if O::ENABLED {
            self.observer.on_play_begin(self.st.turn, self.st.limit_border)
        } else {
            O::PlayGuard::default()
        };
        let saved_limit = self.st.defer_score_limit;
        self.st.defer_score_limit = true;

        let cmd_res = self.play_command(card, &stats, free, forced, usable, &gate, saved_limit);

        self.st.defer_score_limit = saved_limit;
        self.st.effect_stance_ty = -1;
        self.st.eg_block = i32::MIN;
        self.st.eg_conc = i32::MIN;
        self.st.eg_aggr = i32::MIN;
        self.st.eg_fpp = i32::MIN;
        self.st.eg_review = i32::MIN;
        self.st.pre_pay_stamina = i32::MIN;

        let hit_limit = match cmd_res {
            Ok(()) => false,
            Err(FastErr::ScoreLimit) => true,
            Err(e) => {
                if O::ENABLED {
                    self.observer.on_play_abort(play_guard);
                }
                if top_level { self.st.in_play_card = false; }
                return Err(e);
            }
        };
        if O::ENABLED {
            if let Err(e) = self.observer.on_play_end(self.st.turn, card, forced, play_guard, hit_limit) {
                if top_level { self.st.in_play_card = false; }
                return Err(e);
            }
        }
        if top_level {
            // Drain all force plays queued by this play command (matching turn.rs:454)
            let fp_res = self.drain_force_plays(true);
            self.st.in_play_card = false;
            match fp_res {
                Ok(()) | Err(FastErr::ScoreLimit) => {}
                Err(e) => return Err(e),
            }
            if self.st.auto_end_turn
                && !self.is_finished()
                && !forced
                && !self.st.in_turn_boundary
                && self.st.play_count >= self.playable_this_turn()
            {
                self.end_turn(true, false)?;
                self.st.auto_ended = true;
            }
            if self.st.in_turn_boundary {
                self.st.boundary_card_score += self.score_of() - score_before;
            }
        }
        if !top_level && self.is_finished() {
            return Err(FastErr::ScoreLimit);
        }
        Ok(())
    }

    fn play_command(&mut self, card: u16, stats: &FastCosts, free: bool, forced: bool, usable: bool, gate: &FastGate, saved_limit: bool) -> FR {
        if stats.fixed_by != NONE16 && !free {
            self.layer_mut(stats.fixed_by as usize).used += 1;
        }
        let from_block = stats.blockable.min(self.st.block);
        let from_stam = stats.stamina - from_block;
        if from_block > 0 {
            self.add_block(-from_block)?;
        }
        self.st.pre_pay_stamina = self.st.stamina;
        let surcharge = (!free && gate.stance_ty == 1 && gate.stance_step >= 2) as i32;
        let paid = self.st.stamina.min((from_stam - surcharge).max(0));
        self.st.stamina = (self.st.stamina - from_stam).max(0);
        self.st.total_consume_stamina += from_stam;
        let mut evt = EVT_NONE;
        evt.card = card;
        if paid > 0 {
            self.fire_phase(PhaseKind::ExamStaminaReduce, evt)?;
            self.fire_phase(PhaseKind::ExamStaminaReduceCard, evt)?;
        }
        if stats.review > 0 {
            let spent = self.st.review.min(stats.review);
            self.st.review -= spent;
            self.st.review_consumption_sum += spent;
        }
        if stats.concentration > 0 {
            let spent = self.st.concentration.min(stats.concentration);
            self.st.concentration -= spent;
            self.st.concentration_consumption_sum += spent;
        }
        if stats.full_power > 0 {
            self.st.full_power_point = (self.st.full_power_point - stats.full_power).max(0);
        }
        if stats.aggressive > 0 {
            self.st.aggressive = (self.st.aggressive - stats.aggressive).max(0);
        }
        if stats.good > 0 {
            self.reduce_layer_turns(StatusKind::parameterBuff, stats.good);
        }
        if stats.excellent > 0 {
            self.reduce_layer_turns(StatusKind::parameterBuffPerTurn, stats.excellent);
        }

        // Payment callbacks may move any hand card, including this one. The paid
        // play still resolves; a callback-selected destination is kept by the
        // post-play placement below rather than removing or placing it twice.
        if self.has_pool_overflow() {
            let hand = &mut self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().hand;
            if let Some(pos) = hand.iter().position(|&c| c == card) {
                hand.remove(pos);
            }
        } else if card < NONE8 as u16 {
            let hn = self.st.hand_len as usize;
            let cb = card as u8;
            if let Some(pos) = self.st.hand[..hn].iter().position(|&c| c == cb) {
                self.st.hand.copy_within(pos + 1..hn, pos);
                self.st.hand_len = (hn - 1) as u8;
            }
        }
        self.st.play_count += 1;
        self.st.played_len += 1;
        if O::ENABLED {
            let up = self.card_ref(card).up as i32;
            self.observer.on_card_played(
                self.st.turn,
                card,
                up,
                stats.stamina,
                stats.review,
                free,
                forced,
            );
        }
        self.set_playing_card(card);

        let mut consume_q = [0u8; MAX_ENCHANTS];
        let mut consume_qn = 0usize;
        let mut consume_ov = false;
        if stats.pays_buff() && self.has_phase_enchants(PhaseKind::ExamBuffConsume) {
            let mut cevt = evt;
            cevt.has_gate = true;
            cevt.gate = self.capture_gate();
            cevt.queue = true;
            self.clear_phase_queue();
            self.fire_phase(PhaseKind::ExamBuffConsume, cevt)?;
            let (n, ov) = self.take_phase_queue_copy(&mut consume_q);
            consume_qn = n;
            consume_ov = ov;
        }

        // Fire ExamCardPlay + ExamPlayTurnCountInterval + ExamPlayCountInterval with pre-payment gate!
        if self.has_phase_enchants(PhaseKind::ExamCardPlay)
            || self.has_phase_enchants(PhaseKind::ExamPlayTurnCountInterval)
            || self.has_phase_enchants(PhaseKind::ExamPlayCountInterval)
        {
            let mut pevt = evt;
            pevt.has_gate = true;
            pevt.gate = *gate;
            self.fire_phase(PhaseKind::ExamCardPlay, pevt)?;
            self.tick_phase(PhaseKind::ExamPlayTurnCountInterval, pevt)?;
            self.tick_phase(PhaseKind::ExamPlayCountInterval, pevt)?;
        }
        self.st.pre_pay_stamina = i32::MIN;
        // Check effect gate snapshots
        self.st.effect_stance_ty = self.st.stance_ty;
        self.st.effect_stance_step = self.st.stance_step;
        self.st.eg_block = self.st.block;
        self.st.eg_review = self.st.review;
        self.st.eg_fpp = self.st.full_power_point;
        self.st.eg_aggr = self.st.aggressive;
        self.st.eg_conc = self.st.concentration;

        let has_consume = consume_qn > 0 || consume_ov;
        if usable {
            let repeats = self.take_effect_play_count_buff(card)?;
            let fc = *self.card_ref(card);
            let form = self.fm().forms[fc.form_idx as usize];
            if (fc.flags & CARD_HAS_CUSTOM_PLAYS) == 0 {
                let s = form.plays_start as usize;
                let n_links = form.plays_len as usize;
                for _ in 0..repeats {
                    for k in 0..n_links {
                        let link = self.fm().play_links[s + k];
                        if self.effect_op(link.effect_idx) == EffectOp::ExamStatusEnchantEncore
                            && (self.card_ref(card).flags & CARD_ENCORE_REG) != 0
                        {
                            continue;
                        }
                        if link.trigger_idx != NONE16 && !self.check_trigger_idx(link.trigger_idx, Some(gate))? {
                            continue;
                        }
                        self.apply_effect_idx_tracked(link.effect_idx, card, true)?;
                    }
                }
            } else {
                self.play_custom_links(card, fc, form, repeats, gate)?;
            }
            self.st.defer_score_limit = saved_limit || has_consume;
            self.check_score_limit()?;
            if self.st.pending_conc != i32::MIN {
                self.st.concentration = self.st.pending_conc.max(0);
                self.st.pending_conc = i32::MIN;
            }
            if self.overflow.is_some() {
                self.apply_post_play_grows_ov(card)?;
            }
            self.flush_aggressive_hooks()?;
        }
        // Clear effect-gate snapshots right after card root effects, before ExamCardPlayAfter!
        self.st.effect_stance_ty = -1;
        self.st.eg_block = i32::MIN;
        self.st.eg_conc = i32::MIN;
        self.st.eg_aggr = i32::MIN;
        self.st.eg_fpp = i32::MIN;
        self.st.eg_review = i32::MIN;
        self.st.defer_score_limit = saved_limit || has_consume;
        self.st.deferred_aggressive = 0;

        // Fire card-sourced ExamCardPlayAfter
        let mut after_card_evt = evt;
        after_card_evt.from_card = 1;
        self.fire_phase(PhaseKind::ExamCardPlayAfter, after_card_evt)?;

        // Queue ExamPlayCountIntervalAfter
        let mut after_int_q = [0u8; MAX_ENCHANTS];
        let mut after_int_n = 0usize;
        let mut after_int_ov = false;
        if self.has_phase_enchants(PhaseKind::ExamPlayCountIntervalAfter) {
            let mut aevt = evt;
            aevt.has_gate = true;
            aevt.gate = *gate;
            aevt.queue = true;
            self.clear_phase_queue();
            self.tick_phase(PhaseKind::ExamPlayCountIntervalAfter, aevt)?;
            let (n, ov) = self.take_phase_queue_copy(&mut after_int_q);
            after_int_n = n;
            after_int_ov = ov;
        }

        // Save played form before move_cards reverts temporary support upgrades
        let played_form = self.card_ref(card).form_idx;
        // Move played card if not already moved by its own effects
        if !self.card_in_any_pile(card) {
            let fc = *self.card_ref(card);
            let form = self.fm().forms[fc.form_idx as usize];
            let dest = if fc.play_move_override != MovePos::Default {
                fc.play_move_override
            } else if form.play_move_pos != MovePos::Default {
                form.play_move_pos
            } else if (form.flags & FORM_END_TURN_LOST) != 0 {
                MovePos::Lost
            } else {
                MovePos::Grave
            };
            self.move_cards(&[card], dest, false)?;
        }
        self.set_playing_card(NONE16);
        if self.st.pending_grows_len > 0 {
            let pn = self.st.pending_grows_len as usize;
            let mut tmp = [(0u8, 0u16); 16];
            tmp[..pn].copy_from_slice(&self.st.pending_grows[..pn]);
            self.st.pending_grows_len = 0;
            for k in 0..pn {
                self.apply_grow_to_card(tmp[k].0 as u16, tmp[k].1)?;
            }
        }
        if self.overflow.is_some() {
            self.drain_extra_pending_grows_ov()?;
        }
        if !forced && !free {
            if self.st.playable_add > 0 {
                self.st.playable_add -= 1;
            } else {
                self.st.base_plays_spent += 1;
            }
        }
        self.set_last_played(card);
        if O::ENABLED {
            let frame = self.capture_audit_frame();
            self.observer.on_play_post_pop(|| frame);
        }
        self.st.resolving_play_triggers = true;
        let after_res = (|| -> FR {
            if !self.has_force_plays() {
                let dn = self.st.deferred_after_len as usize;
                if dn > 0 {
                    let mut tmp = [(0u8, NONE16); 16];
                    tmp[..dn].copy_from_slice(&self.st.deferred_after[..dn]);
                    self.st.deferred_after_len = 0;
                    for k in 0..dn {
                        self.fire_noncard_after(tmp[k].0 as u16, tmp[k].1)?;
                    }
                }
                if self.overflow.is_some() {
                    self.drain_extra_deferred_after_ov()?;
                }
                self.fire_noncard_after(card, played_form)?;
            } else {
                self.push_deferred_after(card, played_form);
            }
            if has_consume {
                self.activate_queued_batch(&consume_q[..consume_qn], consume_ov, true)?;
            }
            Ok(())
        })();
        self.st.resolving_play_triggers = false;
        after_res?;
        if after_int_n > 0 || after_int_ov {
            self.activate_queued_batch(&after_int_q[..after_int_n], after_int_ov, false)?;
        }
        self.st.defer_score_limit = saved_limit;
        self.check_score_limit()
    }

    #[cold]
    #[inline(never)]
    fn play_custom_links(&mut self, card: u16, fc: FastCard, form: FastForm, repeats: i32, gate: &FastGate) -> FR {
        let s = form.plays_start as usize;
        let n_base = form.plays_len as usize;
        let mut links: Vec<FastPlayLink> = self.fm().play_links[s..s + n_base].to_vec();
        let cs = fc.custom_plays_start as usize;
        let cl = fc.custom_plays_len as usize;
        let apply_rule = |links: &mut Vec<FastPlayLink>, r: FastCustomRule| {
            match r.kind {
                0 => {
                    links.push(FastPlayLink { effect_idx: r.effect_idx, trigger_idx: r.trigger_idx });
                }
                1 => {
                    for cur in links.iter_mut() {
                        if cur.effect_idx == r.target_idx {
                            cur.effect_idx = r.effect_idx;
                        }
                    }
                }
                2 => {
                    for cur in links.iter_mut() {
                        if r.target_idx == NONE16 || cur.trigger_idx == r.target_idx {
                            cur.trigger_idx = r.trigger_idx;
                        }
                    }
                }
                _ => {}
            }
        };
        if cl > 0 {
            for &r in &self.round.custom_play_rules[cs..cs + cl] {
                if r.kind != 0 {
                    apply_rule(&mut links, r);
                }
            }
            for &r in &self.round.custom_play_rules[cs..cs + cl] {
                if r.kind == 0 {
                    apply_rule(&mut links, r);
                }
            }
        }
        if let Some(ov) = self.overflow.as_deref() {
            for &(rc, r) in &ov.dyn_play_rules {
                if rc == card {
                    apply_rule(&mut links, r);
                }
            }
        }
        for _ in 0..repeats {
            for &link in &links {
                if self.effect_op(link.effect_idx) == EffectOp::ExamStatusEnchantEncore
                    && (self.card_ref(card).flags & CARD_ENCORE_REG) != 0
                {
                    continue;
                }
                if link.trigger_idx != NONE16 && !self.check_trigger_idx(link.trigger_idx, Some(gate))? {
                    continue;
                }
                self.apply_effect_idx_tracked(link.effect_idx, card, true)?;
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn drain_extra_pending_grows_ov(&mut self) -> FR {
        let ov = self.overflow.as_deref_mut().unwrap();
        if ov.extra_pending_grows.is_empty() {
            return Ok(());
        }
        let extra = std::mem::take(&mut ov.extra_pending_grows);
        for (c, gid) in extra {
            self.apply_grow_to_card(c, gid)?;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn drain_extra_deferred_after_ov(&mut self) -> FR {
        let ov = self.overflow.as_deref_mut().unwrap();
        if ov.extra_deferred_after.is_empty() {
            return Ok(());
        }
        let extra = std::mem::take(&mut ov.extra_deferred_after);
        for (dc, df) in extra {
            self.fire_noncard_after(dc, df)?;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn apply_post_play_grows_ov(&mut self, card: u16) -> FR {
        let Some(ov) = self.overflow.as_deref() else { return Ok(()); };
        if ov.post_play_grows.is_empty() {
            return Ok(());
        }
        let gids: Vec<u16> = ov
            .post_play_grows
            .iter()
            .filter(|&&(hc, _)| hc == card)
            .map(|&(_, gid)| gid)
            .collect();
        for gid in gids {
            let g = self.fm().grows[gid as usize];
            let signed = -g.value;
            match g.kind {
                GrowKind::LessonReduce => {
                    let cm = self.card_mut(card);
                    cm.lesson_val_add = cm.lesson_val_add.saturating_add(signed as i16);
                }
                GrowKind::LessonCountReduce => {
                    let cm = self.card_mut(card);
                    cm.lesson_hit_add = cm.lesson_hit_add.saturating_add(signed as i8);
                }
                GrowKind::ReviewReduce => self.add_review(signed, false)?,
                GrowKind::AggressiveReduce => self.add_aggressive(signed)?,
                GrowKind::LessonBuffReduce => self.add_concentration(signed)?,
                GrowKind::FullPowerPointReduce => self.add_fpp(signed)?,
                _ => {}
            }
        }
        Ok(())
    }

    fn take_effect_play_count_buff(&mut self, card: u16) -> FR<i32> {
        if !self.has_layer(StatusKind::effectPlayCountBuff) {
            return Ok(1);
        }
        let ku = StatusKind::effectPlayCountBuff as u8;
        let nl = self.layer_count();
        for i in 0..nl {
            let l = *self.layer_ref(i);
            if l.kind != ku || ((l.flags & LAYER_USES_TRUTHY) != 0 && l.used >= l.uses) {
                continue;
            }
            if l.search_idx == NONE16 || self.card_in_search(card, l.search_idx)? {
                let repeats = 1 + l.value.max(0);
                let exhausted = {
                    let lm = self.layer_mut(i);
                    lm.used += 1;
                    (lm.flags & LAYER_USES_TRUTHY) != 0 && lm.used >= lm.uses
                };
                if exhausted {
                    let mut w = 0usize;
                    for r in 0..self.st.n_layers as usize {
                        let lr = self.st.layers[r];
                        if lr.kind == ku && (lr.flags & LAYER_USES_TRUTHY) != 0 && lr.used >= lr.uses {
                            continue;
                        }
                        self.st.layers[w] = lr;
                        w += 1;
                    }
                    self.st.n_layers = w as u8;
                    if let Some(ov) = self.overflow.as_deref_mut() {
                        ov.extra_layers.retain(|lr| {
                            !(lr.kind == ku && (lr.flags & LAYER_USES_TRUTHY) != 0 && lr.used >= lr.uses)
                        });
                        while (self.st.n_layers as usize) < MAX_LAYERS && !ov.extra_layers.is_empty() {
                            let lr = ov.extra_layers.remove(0);
                            self.st.layers[self.st.n_layers as usize] = lr;
                            self.st.n_layers += 1;
                        }
                    }
                    self.recompute_layer_mask();
                }
                return Ok(repeats);
            }
        }
        Ok(1)
    }

    fn fire_noncard_after(&mut self, card: u16, played_form: u16) -> FR {
        let mut evt = EVT_NONE;
        evt.card = card;
        evt.search_form = played_form;
        evt.from_card = 0;
        self.fire_phase(PhaseKind::ExamCardPlayAfter, evt)
    }

    fn pop_force_play(&mut self, include_cmd_owned: bool) -> Option<(u16, u8)> {
        let n = self.st.force_play_len as usize;
        for i in 0..n {
            let (c, fl) = self.st.force_plays[i];
            if !include_cmd_owned && (fl & 2) != 0 {
                continue;
            }
            self.st.force_plays.copy_within((i + 1)..n, i);
            self.st.force_play_len = (n - 1) as u8;
            return Some((c as u16, fl));
        }
        if let Some(ov) = self.overflow.as_deref_mut() {
            if let Some(pos) = ov
                .extra_force_plays
                .iter()
                .position(|&(_, fl)| include_cmd_owned || (fl & 2) == 0)
            {
                return Some(ov.extra_force_plays.remove(pos));
            }
        }
        None
    }

    fn drain_force_plays(&mut self, force_in_play: bool) -> FR {
        if !force_in_play && self.st.in_play_card {
            return Ok(());
        }
        while !self.is_finished() {
            let Some((c, fl)) = self.pop_force_play(force_in_play) else { break; };
            let free = (fl & 1) != 0;
            // Ensure card is in hand for forced play
            let hpos = if self.has_pool_overflow() {
                let pos_opt = self.overflow.as_deref().unwrap().pools.as_ref().unwrap().hand.iter().position(|&x| x == c);
                if let Some(p) = pos_opt {
                    p
                } else {
                    self.remove_from_all_piles(c);
                    let hand = &mut self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().hand;
                    let idx = hand.len();
                    hand.push(c);
                    idx
                }
            } else if c < NONE8 as u16 {
                let hn = self.st.hand_len as usize;
                let cb = c as u8;
                if let Some(p) = self.st.hand[..hn].iter().position(|&x| x == cb) {
                    p
                } else {
                    self.remove_from_all_piles(c);
                    let hn2 = self.st.hand_len as usize;
                    if hn2 < 16 {
                        self.st.hand[hn2] = cb;
                        self.st.hand_len = (hn2 + 1) as u8;
                        hn2
                    } else {
                        let pools = self.promote_pools_to_overflow();
                        let idx = pools.hand.len();
                        pools.hand.push(c);
                        idx
                    }
                }
            } else {
                self.remove_from_all_piles(c);
                let pools = self.promote_pools_to_overflow();
                let idx = pools.hand.len();
                pools.hand.push(c);
                idx
            };
            let prior_ae = self.st.active_enchant;
            self.st.active_enchant = NONE8;
            let r = self.play_card_inner(hpos, free, true, false);
            self.st.active_enchant = prior_ae;
            let _ = r?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Turn Boundary (end_turn + start_turn)
    // ------------------------------------------------------------------
    pub(crate) fn end_turn(&mut self, automatic: bool, explicit_manual: bool) -> FR {
        if self.is_finished() {
            return Ok(());
        }
        if self.st.auto_ended {
            self.st.auto_ended = false;
            if !explicit_manual {
                return Ok(());
            }
        }
        self.st.in_turn_boundary = true;
        self.st.boundary_card_score = 0;
        let res = self.end_turn_body(automatic);
        self.st.in_turn_boundary = false;
        self.st.in_turn_end = false;
        match res {
            Err(FastErr::ScoreLimit) => Ok(()),
            other => other,
        }
    }

    fn fire_scheduled(&mut self, phase: u8) -> FR {
        if self.overflow.is_some() && !self.overflow.as_deref().unwrap().extra_sched.is_empty() {
            return self.fire_scheduled_ov(phase);
        }
        if self.st.n_sched == 0 {
            return Ok(());
        }
        let turn = self.st.turn as i16;
        let mut due_inline = [FastSched::default(); MAX_SCHED];
        let mut dn = 0usize;
        let mut w = 0usize;
        for r in 0..self.st.n_sched as usize {
            let sc = self.st.sched[r];
            if sc.phase == phase && sc.at_turn <= turn {
                due_inline[dn] = sc;
                dn += 1;
            } else {
                self.st.sched[w] = sc;
                w += 1;
            }
        }
        self.st.n_sched = w as u8;
        if dn == 0 { return Ok(()); }
        let prev_in = self.st.in_scheduled;
        let prev_src = self.st.scheduled_src;
        self.st.in_scheduled = true;
        let mut res = Ok(());
        for k in 0..dn {
            self.st.scheduled_src = due_inline[k].src;
            if let Err(e) = self.apply_effect_idx(due_inline[k].effect_idx, NONE16) {
                res = Err(e);
                break;
            }
        }
        self.st.in_scheduled = prev_in;
        self.st.scheduled_src = prev_src;
        res
    }

    #[cold]
    #[inline(never)]
    fn fire_scheduled_ov(&mut self, phase: u8) -> FR {
        let turn = self.st.turn as i16;
        let mut due = Vec::new();
        let mut w = 0usize;
        for r in 0..self.st.n_sched as usize {
            let sc = self.st.sched[r];
            if sc.phase == phase && sc.at_turn <= turn {
                due.push(sc);
            } else {
                self.st.sched[w] = sc;
                w += 1;
            }
        }
        self.st.n_sched = w as u8;
        if let Some(ov) = self.overflow.as_deref_mut() {
            let mut keep = Vec::with_capacity(ov.extra_sched.len());
            for sc in ov.extra_sched.drain(..) {
                if sc.phase == phase && sc.at_turn <= turn {
                    due.push(sc);
                } else {
                    keep.push(sc);
                }
            }
            ov.extra_sched = keep;
            while (self.st.n_sched as usize) < MAX_SCHED && !ov.extra_sched.is_empty() {
                let sc = ov.extra_sched.remove(0);
                self.st.sched[self.st.n_sched as usize] = sc;
                self.st.n_sched += 1;
            }
        }
        if due.is_empty() { return Ok(()); }
        let prev_in = self.st.in_scheduled;
        let prev_src = self.st.scheduled_src;
        self.st.in_scheduled = true;
        let mut res = Ok(());
        for sc in due {
            self.st.scheduled_src = sc.src;
            if let Err(e) = self.apply_effect_idx(sc.effect_idx, NONE16) {
                res = Err(e);
                break;
            }
        }
        self.st.in_scheduled = prev_in;
        self.st.scheduled_src = prev_src;
        res
    }

    #[inline]
    fn last_play_has_flag(&self, flag: u8) -> bool {
        let c = self.last_played();
        if c == NONE16 {
            return false;
        }
        let fi = self.card_ref(c).form_idx as usize;
        (self.fm().forms[fi].flags & flag) != 0
    }

    #[inline(always)]
    fn gimmick_uses_get(&self, i: usize) -> i8 {
        if i < 16 {
            self.st.gimmick_uses[i]
        } else {
            self.overflow
                .as_deref()
                .and_then(|o| o.extra_gimmick_uses.get(i - 16).copied())
                .unwrap_or(-1)
        }
    }

    #[inline(always)]
    fn gimmick_uses_set(&mut self, i: usize, v: i8) {
        if i < 16 {
            self.st.gimmick_uses[i] = v;
        } else {
            let ov = self.ensure_overflow();
            let idx = i - 16;
            if ov.extra_gimmick_uses.len() <= idx {
                ov.extra_gimmick_uses.resize(idx + 1, -1);
            }
            ov.extra_gimmick_uses[idx] = v;
        }
    }

    #[inline(always)]
    fn gimmick_done_get(&self, i: usize) -> bool {
        if i < 16 {
            (self.st.gimmick_done & (1u16 << i)) != 0
        } else {
            self.overflow
                .as_deref()
                .and_then(|o| o.extra_gimmick_done.get(i - 16).copied())
                .unwrap_or(false)
        }
    }

    #[inline(always)]
    fn gimmick_done_set(&mut self, i: usize) {
        if i < 16 {
            self.st.gimmick_done |= 1u16 << i;
        } else {
            let ov = self.ensure_overflow();
            let idx = i - 16;
            if ov.extra_gimmick_done.len() <= idx {
                ov.extra_gimmick_done.resize(idx + 1, false);
            }
            ov.extra_gimmick_done[idx] = true;
        }
    }

    #[inline(always)]
    fn gimmick_turn_fired_get(&self, i: usize) -> bool {
        if i < 16 {
            (self.st.gimmick_turn_fired & (1u16 << i)) != 0
        } else {
            self.overflow
                .as_deref()
                .and_then(|o| o.extra_gimmick_turn_fired.get(i - 16).copied())
                .unwrap_or(false)
        }
    }

    #[inline(always)]
    fn gimmick_turn_fired_set(&mut self, i: usize) {
        if i < 16 {
            self.st.gimmick_turn_fired |= 1u16 << i;
        } else {
            let ov = self.ensure_overflow();
            let idx = i - 16;
            if ov.extra_gimmick_turn_fired.len() <= idx {
                ov.extra_gimmick_turn_fired.resize(idx + 1, false);
            }
            ov.extra_gimmick_turn_fired[idx] = true;
        }
    }

    fn gimmick_condition(&self, i: usize, g: &FastGimmick) -> bool {
        let gu = self.gimmick_uses_get(i);
        let uses = if gu >= 0 {
            Some(gu as i32)
        } else if g.max_uses >= 0 {
            Some(g.max_uses as i32)
        } else {
            None
        };
        if uses.is_some_and(|left| left <= 0) {
            return false;
        }
        if g.attr != 0 && self.current_target_attr() != g.attr {
            return false;
        }
        if (g.flags & GIM_HAS_COND) == 0 {
            return true;
        }
        let have: f64 = match g.cond_kind {
            ClauseKind::CardPlayAggressiveUp => self.st.aggressive as f64,
            ClauseKind::BlockUp => self.st.block as f64,
            ClauseKind::ReviewUp => self.st.review as f64,
            ClauseKind::ConcentrationUp => if self.st.stance_ty == 1 { self.st.stance_step as f64 } else { 0.0 },
            ClauseKind::LessonBuff => self.st.concentration as f64,
            ClauseKind::ParameterBuff => self.layer_turns(StatusKind::parameterBuff) as f64,
            ClauseKind::PreservationUp => if matches!(self.st.stance_ty, 2 | 4) { self.st.stance_step as f64 } else { 0.0 },
            ClauseKind::FullPowerUp => if self.st.stance_ty == 3 { self.st.stance_step as f64 } else { 0.0 },
            ClauseKind::OverPreservationUp => if self.st.stance_ty == 4 { self.st.stance_step as f64 } else { 0.0 },
            ClauseKind::StaminaConsumptionDown => self.layer_turns(StatusKind::staminaConsumptionDown) as f64,
            ClauseKind::FullPowerPointGetSumUp => self.st.full_power_point_sum as f64,
            ClauseKind::ConditionThresholdMultiple => self.score_of() as f64,
            ClauseKind::PlayCardLesson => self.last_play_has_flag(FORM_IS_ACT) as i32 as f64,
            ClauseKind::PlayCardSkill => self.last_play_has_flag(FORM_IS_MEN) as i32 as f64,
            ClauseKind::DebuffCountUp => {
                let mut cnt = 0;
                for j in 0..self.layer_count() {
                    let k: StatusKind = unsafe { std::mem::transmute(self.layer_ref(j).kind) };
                    if k.is_debuff() { cnt += 1; }
                }
                cnt as f64
            }
            ClauseKind::StanceChangeCountUp => self.st.stance_counts[4] as f64,
            ClauseKind::ConcentrationChangeCountUp => self.st.stance_counts[0] as f64,
            ClauseKind::PreservationChangeCountUp => self.st.stance_counts[1] as f64,
            ClauseKind::FullPowerChangeCountUp => self.st.stance_counts[2] as f64,
            ClauseKind::StaminaLessMultiple | ClauseKind::StaminaUpMultiple => {
                let denom = if self.st.max_stamina == 0 { 1.0 } else { self.st.max_stamina as f64 };
                self.st.stamina as f64 / denom * 1000.0
            }
            _ => return true,
        };
        let need = if g.cond_is_presence { g.cond_need.max(1) as f64 } else { g.cond_need as f64 };
        match g.cond_check {
            1 => have < need,
            2 => have <= need,
            _ if g.cond_is_down => have <= need,
            _ => have >= need,
        }
    }

    fn rearm_per_turn_gimmicks(&mut self) {
        self.st.gimmick_turn_fired = 0;
        if let Some(ov) = self.overflow.as_deref_mut() {
            ov.extra_gimmick_turn_fired.fill(false);
        }
        let ng = self.round.gimmicks.len();
        for i in 0..ng {
            let g = self.round.gimmicks[i];
            if (g.flags & GIM_REARM_PER_TURN) != 0 {
                let v = if g.max_uses >= 0 { g.max_uses as i8 } else { -1 };
                self.gimmick_uses_set(i, v);
            }
        }
    }

    fn execute_gimmick_hook(&mut self, i: usize, g: FastGimmick, phase: u8, passive_depth: u8) -> FR {
        let gu = self.gimmick_uses_get(i);
        let uses = if gu >= 0 {
            Some(gu as i32)
        } else if g.max_uses >= 0 {
            Some(g.max_uses as i32)
        } else {
            None
        };
        if let Some(left) = uses {
            if left <= 0 {
                return Ok(());
            }
            self.gimmick_uses_set(i, (left - 1) as i8);
        }
        let a_start = g.actions_start as usize;
        let a_len = g.actions_len as usize;
        for k in 0..a_len {
            let act = self.round.gimmick_actions[a_start + k];
            let v = act.value;
            match act.op {
                0 => self.apply_effect_idx(act.effect_idx, NONE16)?,
                1 => {
                    let sk: StatusKind = unsafe { std::mem::transmute(act.status_kind) };
                    self.apply_status(sk, v, act.turns as i32, 0, 0, 0, NONE16)?;
                }
                2 => {
                    let flat = v as f32
                        + self.layer_val(StatusKind::enthusiasticAddFix) as f32
                        + self.layer_val(StatusKind::aggressiveAddFix) as f32;
                    let add = ceil_f32(
                        flat * (self.layer_mult(StatusKind::enthusiasticMultiple, false)
                            + p(self.layer_val(StatusKind::aggressiveAddMultiple))),
                    );
                    if add != 0 {
                        self.st.aggressive = (self.st.aggressive + add).max(0);
                        self.note_batch_aggressive(v, add);
                        let from_item = self.st.active_enchant != NONE8
                            && (self.enchant_ref(self.st.active_enchant as usize).flags & ENC_FROM_ITEM) != 0;
                        if !from_item {
                            self.st.aggressive_pending = true;
                        }
                    }
                }
                3 => self.add_block(v)?,
                4 => {
                    let b_add = self.calc_add_block(v, 1.0);
                    self.add_block(b_add)?;
                }
                5 => {
                    if self.st.block > 0 {
                        let gain = ceil_f32(self.st.block as f32 * p(v) - EPS);
                        if gain > 0 {
                            self.add_parameter(gain, ParamOpts::default())?;
                        }
                    }
                }
                6 => self.st.limit_turn += v.max(0),
                7 => self.add_review(v, false)?,
                8 => self.st.stamina = (self.st.stamina - v).max(0),
                9 => self.st.stamina = (self.st.stamina + v).min(self.st.max_stamina),
                _ => {}
            }
        }
        if (g.flags & GIM_PASSIVE) != 0 && phase != 2 && passive_depth < 8 {
            self.apply_turn_gimmicks_inner(2, None, passive_depth + 1)?;
        }
        Ok(())
    }

    fn apply_turn_gimmicks(&mut self, phase: u8) -> FR {
        self.apply_turn_gimmicks_inner(phase, None, 0)
    }

    pub(crate) fn apply_turn_gimmicks_inner(&mut self, phase: u8, pre_gates: Option<&[i8]>, passive_depth: u8) -> FR {
        let ng = self.round.gimmicks.len();
        if ng == 0 { return Ok(()); }
        let t = self.st.turn as i16;
        for i in 0..ng {
            let g = self.round.gimmicks[i];
            if g.phase != phase || g.turn_start > t { continue; }
            let once = (g.flags & GIM_ONCE) != 0;
            let every = (g.flags & GIM_EVERY) != 0;
            let per_turn = (g.flags & GIM_PER_TURN) != 0;
            if (once && self.gimmick_done_get(i))
                || (!once && !every && g.turn_start != t)
                || (per_turn && self.gimmick_turn_fired_get(i))
            {
                continue;
            }
            let cond_ok = match pre_gates.and_then(|pg| pg.get(i).copied()).and_then(|v| (v >= 0).then_some(v != 0)) {
                Some(b) => b,
                None => self.gimmick_condition(i, &g),
            };
            if !cond_ok { continue; }
            self.gimmick_done_set(i);
            if per_turn {
                self.gimmick_turn_fired_set(i);
            }
            let before = self.st.aggressive;
            let prev = self.st.in_gimmick;
            self.st.in_gimmick = true;
            self.st.batch_depth += 1;
            let res = self.execute_gimmick_hook(i, g, phase, passive_depth);
            self.st.batch_depth -= 1;
            if self.st.batch_depth == 0 {
                if self.st.batch_aggressive > 0 {
                    self.st.deferred_aggressive = self.st.batch_aggressive;
                }
                self.st.batch_aggressive = 0;
            }
            self.st.in_gimmick = prev;
            res?;
            let gain = self.st.aggressive - before;
            self.st.gimmick_enthusiastic += gain;
        }
        Ok(())
    }

    fn end_turn_body(&mut self, automatic: bool) -> FR {
        if !automatic && !self.has_layer(StatusKind::staminaRecoverRestriction) {
            self.st.stamina = self.st.max_stamina.min(self.st.stamina + self.round.turn_end_recovery);
        }
        self.st.in_turn_end = true;
        self.fire_phase(PhaseKind::ExamEndTurn, EVT_NONE)?;
        self.fire_phase(PhaseKind::ExamEndTurnInterval, EVT_NONE)?;
        self.fire_scheduled(1)?;
        self.apply_turn_gimmicks(1)?;
        self.drain_force_plays(true)?;

        // Review payout
        if self.st.review > 0 {
            let rv = ceil_f32(self.st.review as f32 * self.layer_mult(StatusKind::reviewMultiple, true));
            let p_val = self.calc_add_param(rv, ParamOpts::default());
            let score = ceil_f32(p_val as f32 * p(self.permil_for_turn(self.st.turn)) - EPS);
            if score > 0 {
                let reps = 1 + self.layer_val(StatusKind::reviewCountAdd);
                for _ in 0..reps {
                    self.add_score(score)?;
                }
            }
        }
        self.tick_statuses();
        if !automatic {
            self.fire_phase(PhaseKind::ExamTurnSkip, EVT_NONE)?;
        }
        if self.st.turn >= self.st.limit_turn {
            self.st.turn += 1;
            return Ok(());
        }
        if self.round.reset_block {
            self.st.block = 0;
        }
        if self.round.reset_aggressive {
            self.st.aggressive = 0;
            self.st.deferred_aggressive = 0;
        }
        let full = self.st.stance_ty == 3;
        let threshold = self.round.settings.full_power_auto_entry;
        let fp_locked = self.has_layer(StatusKind::stanceLock) || self.layer_val(StatusKind::stanceLockFullPower) > 0;
        let reenters = full && !fp_locked && self.st.full_power_point >= threshold;
        if full {
            self.st.suppress_boundary_fp_exit = true;
            let res = self.set_stance(0, 1);
            self.st.suppress_boundary_fp_exit = false;
            res?;
        }
        self.st.gimmick_zeal = 0;
        self.st.gimmick_enthusiastic = self.layer_val(StatusKind::zeal);
        self.st.in_turn_end = false;
        self.st.turn += 1;
        self.st.turn_start_limit_turn = self.st.limit_turn as i16;
        if self.st.turn <= self.st.limit_turn && self.st.review > 0 && (self.st.review_grant_turn as i32) < self.st.turn - 1 {
            self.st.review -= 1;
            self.st.review_consumption_sum += 1;
        }
        self.st.play_count = 0;
        self.st.base_plays_spent = 0;

        // Discard hand to grave
        if !self.has_pool_overflow() {
            let hn = self.st.hand_len as usize;
            if hn > 0 {
                let mut tmp = [0u16; 16];
                for k in 0..hn {
                    tmp[k] = self.st.hand[k] as u16;
                }
                self.st.hand_len = 0;
                self.move_cards(&tmp[..hn], MovePos::Grave, false)?;
            }
        } else {
            self.discard_hand_ov()?;
        }
        self.rearm_per_turn_gimmicks();
        self.st.turn_used_supports = 0;

        // Turn start stance + gimmicks
        self.st.in_turn_start = true;
        let release = (|| -> FR<bool> {
            let mut rel = false;
            let fp_locked2 = self.has_layer(StatusKind::stanceLock) || self.layer_val(StatusKind::stanceLockFullPower) > 0;
            if !fp_locked2 && (reenters || (!full && self.st.full_power_point >= threshold)) {
                if !full {
                    self.st.full_power_point = (self.st.full_power_point - threshold).max(0);
                }
                self.st.turn_start_stance_trans = true;
                let res = self.set_stance(3, 1);
                self.st.turn_start_stance_trans = false;
                rel = res?;
            }
            let ng = self.round.gimmicks.len();
            if ng <= 16 {
                let mut gates_inline = [-1i8; 16];
                for i in 0..ng {
                    let g = self.round.gimmicks[i];
                    if g.phase == 0 && ((g.flags & (GIM_HAS_COND | GIM_PASSIVE)) != 0 || g.max_uses >= 0 || g.attr != 0) {
                        gates_inline[i] = i8::from(self.gimmick_condition(i, &g));
                    }
                }
                if full {
                    self.fire_phase(PhaseKind::ExamStanceChangeFromFullPower, EVT_NONE)?;
                }
                self.apply_turn_gimmicks_inner(0, Some(&gates_inline[..ng]), 0)?;
            } else {
                self.apply_turn_start_gimmicks_ov(full)?;
            }
            Ok(rel)
        })()?;
        self.st.in_turn_start = false;

        self.st.in_turn_start_seq = true;
        let early_res = self.fire_phase(PhaseKind::ExamStartTurn, EVT_NONE);
        self.st.in_turn_start_seq = false;
        early_res?;
        self.drain_force_plays(false)?;

        let mut qevt = EVT_NONE;
        qevt.queue = true;
        let mut timers_buf = [0u8; MAX_ENCHANTS];
        let mut timers_n = 0usize;
        let mut timers_ov = false;
        if self.has_phase_enchants(PhaseKind::ExamTurnTimer) {
            self.clear_phase_queue();
            self.fire_phase(PhaseKind::ExamTurnTimer, qevt)?;
            let (n, ov) = self.take_phase_queue_copy(&mut timers_buf);
            timers_n = n;
            timers_ov = ov;
        }

        let mut intervals_buf = [0u8; MAX_ENCHANTS];
        let mut intervals_n = 0usize;
        let mut intervals_ov = false;
        if self.has_phase_enchants(PhaseKind::ExamTurnInterval) {
            self.clear_phase_queue();
            self.fire_phase(PhaseKind::ExamTurnInterval, qevt)?;
            let (n, ov) = self.take_phase_queue_copy(&mut intervals_buf);
            intervals_n = n;
            intervals_ov = ov;
        }

        let prev_def = self.st.defer_score_limit;
        self.st.defer_score_limit = true;
        self.st.in_turn_start_seq = true;
        let draw_res = (|| -> FR {
            if !self.round.no_draw {
                let cnt = (self.st.draw_per_turn - self.layer_val(StatusKind::drawDown)).max(0);
                self.draw(cnt, true)?;
            }
            if release && self.hold_len() > 0 {
                if !self.has_pool_overflow() && (self.st.hand_len as usize + self.st.hold_len as usize) <= 16 {
                    let hln = self.st.hold_len as usize;
                    let hn = self.st.hand_len as usize;
                    let mut held = [0u16; 16];
                    for k in 0..hln {
                        let cb = self.st.hold[k];
                        held[k] = cb as u16;
                        self.st.hand[hn + k] = cb;
                    }
                    self.st.hold_len = 0;
                    self.st.hand_len = (hn + hln) as u8;
                    for k in 0..hln {
                        self.apply_card_move_trigger(held[k], crate::master::MOVE_TRIG_HAND, true)?;
                    }
                    if !self.round.supports.is_empty() {
                        self.check_support_upgrades(&held[..hln])?;
                    }
                } else {
                    self.release_hold_ov()?;
                }
            }
            let saved_mt = if S::HAS_MOVE_TARGETS {
                Some(self.selector.swap_in_hold_release_targets())
            } else {
                None
            };
            let arrival_res: FR = (|| {
                let pn = self.st.pending_arrivals_len as usize;
                if pn > 0 {
                    let mut arr = [0u8; 16];
                    arr[..pn].copy_from_slice(&self.st.pending_arrivals[..pn]);
                    self.st.pending_arrivals_len = 0;
                    for k in 0..pn {
                        self.apply_card_move_trigger(arr[k] as u16, crate::master::MOVE_TRIG_HAND, false)?;
                    }
                }
                if self.overflow.is_some() {
                    self.drain_extra_pending_arrivals_ov()?;
                }
                Ok(())
            })();
            if let Some(saved) = saved_mt {
                self.selector.restore_move_targets(saved);
            }
            arrival_res?;
            if self.has_phase_enchants(PhaseKind::StartPlay) {
                self.clear_phase_queue();
                self.tick_phase(PhaseKind::StartPlay, qevt)?;
                let mut starts_buf = [0u8; MAX_ENCHANTS];
                let (sn, sov) = self.take_phase_queue_copy(&mut starts_buf);
                if sn > 0 || sov {
                    self.activate_queued_batch(&starts_buf[..sn], sov, false)?;
                }
            }
            if timers_n > 0 || timers_ov {
                self.activate_queued_batch(&timers_buf[..timers_n], timers_ov, true)?;
            }
            self.fire_scheduled(0)?;
            if intervals_n > 0 || intervals_ov {
                self.activate_queued_batch(&intervals_buf[..intervals_n], intervals_ov, true)?;
            }
            Ok(())
        })();
        self.st.in_turn_start_seq = false;
        self.st.defer_score_limit = prev_def;
        draw_res?;
        self.drain_force_plays(false)?;
        self.st.turn_start_limit_turn = -1;
        self.check_score_limit()
    }

    #[cold]
    #[inline(never)]
    fn discard_hand_ov(&mut self) -> FR {
        if self.hand_len() == 0 { return Ok(()); }
        let tmp = std::mem::take(&mut self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().hand);
        self.move_cards(&tmp, MovePos::Grave, false)
    }

    #[cold]
    #[inline(never)]
    fn apply_turn_start_gimmicks_ov(&mut self, full: bool) -> FR {
        let ng = self.round.gimmicks.len();
        let mut gates_heap = vec![-1i8; ng];
        for i in 0..ng {
            let g = self.round.gimmicks[i];
            if g.phase == 0 && ((g.flags & (GIM_HAS_COND | GIM_PASSIVE)) != 0 || g.max_uses >= 0 || g.attr != 0) {
                gates_heap[i] = i8::from(self.gimmick_condition(i, &g));
            }
        }
        if full {
            self.fire_phase(PhaseKind::ExamStanceChangeFromFullPower, EVT_NONE)?;
        }
        self.apply_turn_gimmicks_inner(0, Some(&gates_heap), 0)
    }

    #[cold]
    #[inline(never)]
    fn release_hold_ov(&mut self) -> FR {
        let pools = self.promote_pools_to_overflow();
        let held = std::mem::take(&mut pools.hold);
        pools.hand.extend_from_slice(&held);
        for &c in &held {
            self.apply_card_move_trigger(c, crate::master::MOVE_TRIG_HAND, true)?;
        }
        if !self.round.supports.is_empty() {
            self.check_support_upgrades(&held)?;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn drain_extra_pending_arrivals_ov(&mut self) -> FR {
        let ov = self.overflow.as_deref_mut().unwrap();
        if ov.extra_pending_arrivals.is_empty() {
            return Ok(());
        }
        let extra = std::mem::take(&mut ov.extra_pending_arrivals);
        for c in extra {
            self.apply_card_move_trigger(c, crate::master::MOVE_TRIG_HAND, false)?;
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn has_effect_play_count_buff(&self) -> bool {
        self.has_layer(StatusKind::effectPlayCountBuff)
    }

    // ------------------------------------------------------------------
    // Read-only accessors for GKNet (`nn.rs`) & search integration
    // ------------------------------------------------------------------
    #[inline(always)]
    pub fn limit_border(&self) -> i32 { self.st.limit_border }
    #[inline(always)]
    pub fn plan_code(&self) -> u8 { self.round.plan_code }
    #[inline(always)]
    pub fn nn_permil_for_turn(&self, turn: i32) -> i32 { self.permil_for_turn(turn) }
    #[inline(always)]
    pub fn max_stamina(&self) -> i32 { self.st.max_stamina }
    #[inline(always)]
    pub fn play_count(&self) -> i32 { self.st.play_count }
    #[inline(always)]
    pub fn remaining_plays(&self) -> i32 {
        (self.playable_this_turn() - self.st.play_count).max(0)
    }
    #[inline(always)]
    pub fn zeal(&self) -> i32 { self.layer_val(StatusKind::zeal) }
    #[inline(always)]
    pub fn full_power_point_sum(&self) -> i32 { self.st.full_power_point_sum }
    #[inline(always)]
    pub fn stance_ty(&self) -> i8 { self.st.stance_ty }
    #[inline(always)]
    pub fn stance_step(&self) -> i8 { self.st.stance_step }
    #[inline(always)]
    pub(crate) fn nn_layer_turns(&self, kind: StatusKind) -> i32 { self.layer_turns(kind) }
    #[inline(always)]
    pub(crate) fn nn_layer_val(&self, kind: StatusKind) -> i32 { self.layer_val(kind) }
    #[inline(always)]
    pub(crate) fn nn_has_layer(&self, kind: StatusKind) -> bool { self.has_layer(kind) }
    #[inline(always)]
    pub(crate) fn nn_lesson_add_multiple(&self) -> f32 {
        self.layer_mult(StatusKind::lessonParameterMultiple, false)
    }
    #[inline(always)]
    pub(crate) fn nn_lesson_buff_multiple(&self) -> f32 {
        self.layer_mult(StatusKind::lessonBuffMultiple, true)
    }
    #[inline(always)]
    pub(crate) fn nn_review_multiple(&self) -> f32 {
        self.layer_mult(StatusKind::reviewMultiple, true)
    }
    #[inline(always)]
    pub fn pool_len(&self, pi: usize) -> usize {
        match pi {
            0 => self.hand_len(),
            1 => self.deck_len(),
            2 => self.grave_len(),
            3 => self.lost_len(),
            _ => self.hold_len(),
        }
    }
    #[inline(always)]
    pub fn pool_card_at(&self, pi: usize, idx: usize) -> u16 {
        if self.has_pool_overflow() {
            let p = self.overflow.as_deref().unwrap().pools.as_ref().unwrap();
            match pi {
                0 => p.hand[idx],
                1 => p.deck[idx],
                2 => p.grave[idx],
                3 => p.lost[idx],
                _ => p.hold[idx],
            }
        } else {
            match pi {
                0 => self.st.hand[idx] as u16,
                1 => self.st.deck[idx] as u16,
                2 => self.st.grave[idx] as u16,
                3 => self.st.lost[idx] as u16,
                _ => self.st.hold[idx] as u16,
            }
        }
    }
    #[inline(always)]
    pub(crate) fn card_nn_fields(&self, c: u16) -> (u16, i8, i8, u8, i16, i8) {
        let fc = self.card_ref(c);
        let added = fc.added_grow_count & GROW_COUNT_MASK;
        let (mut l_val, mut l_hit) = (fc.lesson_val_add, fc.lesson_hit_add);
        if (fc.added_grow_count & GROW_CUSTOM_LESSON_UNAPPLIED) != 0 {
            if let Some(&(dv, dh)) = self.round.custom_lesson_unapplied.get(c as usize) {
                l_val = l_val.saturating_sub(dv);
                l_hit = l_hit.saturating_sub(dh);
            }
        }
        (fc.form_idx, fc.up, fc.cust_count, added, l_val, l_hit)
    }
    #[inline]
    pub(crate) fn card_nn_costs(&mut self, c: u16) -> (i32, i32) {
        let Ok((st, _)) = self.card_stats(c) else {
            return (0, 0);
        };
        let buff_cost = st.review + st.concentration + st.good + st.excellent;
        (st.stamina, buff_cost)
    }
    #[inline(always)]
    pub(crate) fn nn_enchant_count(&self) -> usize {
        self.enchant_count()
    }
    #[inline(always)]
    pub(crate) fn nn_enchant_ref(&self, i: usize) -> Option<(bool, u16)> {
        let e = self.enchant_ref(i);
        if (e.flags & ENC_DEAD) != 0 {
            return None;
        }
        Some(((e.flags & ENC_IS_OPENING) != 0, e.def_idx))
    }
    #[inline(always)]
    pub(crate) fn nn_opening_enchant_id(&self, def_idx: u16) -> &str {
        self.round
            .opening_enchant_ids
            .get(def_idx as usize)
            .map_or("", |s| s.as_ref())
    }

    // Search / route / chokudai / waypoints / drink_timing fast read accessors (zero allocations)
    #[inline(always)]
    pub(crate) fn hand_limit(&self) -> i32 {
        self.round.settings.hand_limit
    }
    #[inline(always)]
    pub(crate) fn grave_recycle(&self) -> bool {
        self.round.grave_recycle
    }
    #[inline(always)]
    pub(crate) fn hand_card_handle_opt(&self, slot: usize) -> Option<u16> {
        if slot >= self.hand_len() {
            return None;
        }
        Some(self.hand_card_at(slot))
    }
    #[inline(always)]
    pub(crate) fn hand_card_info(&self, slot: usize) -> Option<(u16, u64, i8, i8, u8)> {
        let h = self.hand_card_handle_opt(slot)?;
        let fc = self.card_ref(h);
        let f = self.fm().forms[fc.form_idx as usize];
        Some((h, f.id_hash, fc.up, fc.cust_count, f.flags))
    }
    #[inline(always)]
    pub(crate) fn drink_id_hash(&self, slot: usize) -> u64 {
        self.round.drink_hash(slot)
    }
    #[inline]
    pub(crate) fn can_play_action(&mut self, action: i32) -> bool {
        match action {
            -1 => true,
            n if n < -1 => {
                let slot = (-2_i64 - i64::from(n)) as usize;
                slot < self.drinks_len() && self.drink_uses(slot) > 0
            }
            n => {
                let idx = n as usize;
                idx < self.hand_len() && self.can_play_card(idx)
            }
        }
    }
    #[inline]
    fn effect_role_bits(op: EffectOp) -> u8 {
        match op {
            EffectOp::ExamCardDraw => 1,
            EffectOp::ExamPlayableValueAdd => 2,
            EffectOp::ExamCardSearchEffectPlayCountBuff
            | EffectOp::ExamLessonValueMultiple
            | EffectOp::ExamParameterBuffMultiplePerTurn => 4,
            EffectOp::ExamLesson
            | EffectOp::ExamLessonFix
            | EffectOp::ExamLessonDependBlock
            | EffectOp::ExamLessonDependExamReview
            | EffectOp::ExamLessonDependExamCardPlayAggressive
            | EffectOp::ExamLessonDependParameterBuff
            | EffectOp::ExamLessonDependStamina
            | EffectOp::ExamMultipleLessonBuffLesson
            | EffectOp::ExamLessonAddMultipleParameterBuff
            | EffectOp::ExamForcePlayCardSearch
            | EffectOp::ExamForcePlayCardSearchWithCost => 8,
            _ => 0,
        }
    }
    #[inline]
    pub(crate) fn hand_card_role(&self, slot: usize) -> u8 {
        let Some(h) = self.hand_card_handle_opt(slot) else {
            return 0;
        };
        let fm = self.fm();
        let f = fm.forms[self.card_ref(h).form_idx as usize];
        let start = f.plays_start as usize;
        let end = start + f.plays_len as usize;
        let mut r = 0u8;
        for link in &fm.play_links[start..end] {
            if link.effect_idx != NONE16 {
                let (eff, _) = self.get_effect(link.effect_idx);
                r |= Self::effect_role_bits(eff.op);
            }
        }
        r
    }
    #[inline]
    pub(crate) fn drink_role(&self, slot: usize) -> u8 {
        if slot >= self.drinks_len() {
            return 0;
        }
        let (start, len) = self.round.drink_span(slot);
        let fm = self.fm();
        let mut r = 0u8;
        for &eidx in &fm.drink_effect_ids[start as usize..(start as usize + len as usize)] {
            if eidx != NONE16 {
                let (eff, _) = self.get_effect(eidx);
                r |= Self::effect_role_bits(eff.op);
            }
        }
        r
    }
    /// Fast macro-DAG state fingerprint at turn boundaries (for Chokudai Search deduplication).
    pub(crate) fn macro_dag_key(&self) -> (u64, u64) {
        #[inline(always)]
        fn mix1(h: u64, v: u64) -> u64 {
            (h ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15))
                .rotate_left(27)
                .wrapping_mul(0x94d0_49bb_1331_11eb)
        }
        #[inline(always)]
        fn mix2(h: u64, v: u64) -> u64 {
            (h ^ v.wrapping_add(0x517c_c1b7_2722_0a95))
                .rotate_left(31)
                .wrapping_mul(0xbf58_476d_1ce4_e5b9)
        }
        let mut h1 = 0x517c_c1b7_2722_0a95u64;
        let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
        let mut feed = |v: u64| {
            h1 = mix1(h1, v);
            h2 = mix2(h2, v);
        };
        let pair = |a: i32, c: i32| ((a as u32 as u64) << 32) | (c as u32 as u64);

        feed(pair(self.st.turn, self.st.play_count));
        feed(pair(self.st.stamina, self.st.block));
        feed(pair(self.st.full_power_point, self.st.rng as i32));
        feed(pair(self.st.stance_ty as i32, self.st.stance_step as i32));
        feed(pair(self.st.gimmick_zeal, self.st.gimmick_enthusiastic));
        feed(pair(self.remaining_plays(), self.st.played_len as i32));

        let nd = self.drinks_len();
        for di in 0..nd {
            let dh = self.round.drink_hash(di);
            let du = self.drink_uses(di);
            feed(dh ^ ((du as u32 as u64) << 1));
        }

        let fm = self.fm();
        let card_sig = |h: u16| -> u64 {
            let fc = self.card_ref(h);
            let f = fm.forms[fc.form_idx as usize];
            f.id_hash
                ^ ((fc.up as u32 as u64) << 44)
                ^ ((fc.cust_count as u32 as u64) << 40)
                ^ ((fc.added_grow_count as u64) << 36)
        };

        // Ordered deck (pool 1)
        let dlen = self.deck_len();
        feed((dlen as u64) ^ 0x1000_0000);
        for i in 0..dlen {
            feed(card_sig(self.pool_card_at(1, i)));
        }

        // Order-independent multisets for hand (0), hold (4), grave (2), lost (3)
        for (tag, pool) in [
            (0x2000_0000u64, 0usize),
            (0x3000_0000u64, 4usize),
            (0x4000_0000u64, 2usize),
            (0x5000_0000u64, 3usize),
        ] {
            let plen = self.pool_len(pool);
            let mut x = tag ^ (plen as u64);
            let mut s = 0u64;
            for i in 0..plen {
                let cs = card_sig(self.pool_card_at(pool, i));
                x ^= cs;
                s = s.wrapping_add(cs);
            }
            feed(x);
            feed(s);
        }

        feed(pair(self.st.review, self.st.concentration));
        feed(pair(self.st.aggressive, self.st.full_power_point_sum));
        let nl = self.layer_count();
        feed(((nl as u64) << 32) ^ self.st.layer_mask);
        for i in 0..nl {
            let l = self.layer_ref(i);
            feed(((l.kind as u64) << 48) ^ pair(l.value, l.turns as i32));
        }
        let ne = self.enchant_count();
        feed(ne as u64);
        for i in 0..ne {
            let e = self.enchant_ref(i);
            if (e.flags & ENC_DEAD) == 0 {
                feed(
                    ((e.def_idx as u64) << 48)
                        ^ ((e.flags as u64) << 40)
                        ^ ((e.charges as u16 as u64) << 24)
                        ^ ((e.count as u16 as u64) << 8)
                        ^ (e.fired_this_turn as u8 as u64),
                );
            }
        }
        (h1, h2)
    }
    /// Diversity bucket for waypoints setup bank.
    pub(crate) fn waypoints_niche(&self) -> u64 {
        fn band(n: i32) -> u32 {
            n.unsigned_abs().checked_ilog2().map_or(0, |p| 1 + p) | (u32::from(n < 0) << 8)
        }
        #[inline(always)]
        fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for x in [
            self.st.turn,
            self.st.stance_ty as i32,
            self.remaining_plays(),
            self.st.full_power_point,
            self.st.stamina / 8,
            self.st.block / 8,
        ] {
            h = fnv(h, &x.to_le_bytes());
        }
        let nd = self.drinks_len();
        for di in 0..nd {
            h = fnv(h, &(self.drink_uses(di) as i32).to_le_bytes());
        }
        for (tag, v) in [
            (1u8, self.st.review),
            (2u8, self.st.concentration),
            (3u8, self.st.aggressive),
        ] {
            if v != 0 {
                h = fnv(h, &[tag]);
                h = fnv(h, &band(v).to_le_bytes());
            }
        }
        let nl = self.layer_count();
        for i in 0..nl {
            let l = self.layer_ref(i);
            h = fnv(h, &[l.kind + 16]);
            h = fnv(h, &band(l.value).to_le_bytes());
            h = fnv(h, &band(l.turns as i32).to_le_bytes());
        }
        h
    }
    /// Shuffle deck in-place using `next_rand` matching `sample_world`, and set RNG.
    pub(crate) fn shuffle_deck_and_rng(&mut self, world_seed: u32) {
        let mut rng_state = if world_seed == 0 { 1 } else { world_seed };
        let n = self.deck_len();
        if n > 1 {
            if self.overflow.is_none() {
                for i in (1..n).rev() {
                    let j = crate::model::next_rand(&mut rng_state, (i + 1) as u32) as usize;
                    self.st.deck.swap(i, j);
                }
            } else {
                let mut deck: Vec<u16> = (0..n).map(|i| self.pool_card_at(1, i)).collect();
                for i in (1..n).rev() {
                    let j = crate::model::next_rand(&mut rng_state, (i + 1) as u32) as usize;
                    deck.swap(i, j);
                }
                let next_r = crate::model::next_rand(&mut rng_state, u32::MAX);
                self.set_deck_order_and_rng(&deck, if next_r == 0 { 1 } else { next_r });
                return;
            }
        }
        let next_r = crate::model::next_rand(&mut rng_state, u32::MAX);
        self.st.rng = if next_r == 0 { 1 } else { next_r };
    }

    /// Run audition exam-entry pipeline: ExamStartExam enchants -> Initial-aware opening deal
    /// -> support-card upgrades -> StartPlay (if hosted) -> ExamStartTurn / ExamTurnTimer / StartExamPlay.
    pub fn fire_opening_audition_entry(&mut self) -> FR {
        self.st.in_turn_start = true;
        let res = (|| -> FR {
            self.fire_phase(PhaseKind::ExamStartExam, EVT_NONE)?;
            let count = self.st.draw_per_turn.max(1) as usize;
            let deck_len = self.deck_len();
            let mut initials: Vec<u16> = Vec::with_capacity(deck_len);
            let mut rest: Vec<u16> = Vec::with_capacity(deck_len);
            for i in 0..deck_len {
                let c = self.pool_card_at(1, i);
                let fc = self.card_ref(c);
                let form = self.fm().forms[fc.form_idx as usize];
                let is_init = (form.flags & FORM_IS_INITIAL) != 0
                    || (fc.flags & CARD_INITIAL_GROW) != 0;
                if is_init {
                    initials.push(c);
                } else {
                    rest.push(c);
                }
            }
            initials.reverse();
            let take_init = initials.len().min(count);
            let fill = (count - take_init).min(rest.len());
            let mut hand = Vec::with_capacity(take_init + fill);
            hand.extend_from_slice(&initials[..take_init]);
            hand.extend_from_slice(&rest[..fill]);
            let mut new_deck = Vec::with_capacity(initials.len() - take_init + rest.len() - fill);
            new_deck.extend_from_slice(&initials[take_init..]);
            new_deck.extend_from_slice(&rest[fill..]);
            if self.has_pool_overflow()
                || hand.len() > self.st.hand.len()
                || new_deck.len() > self.st.deck.len()
                || hand.iter().any(|&c| c >= NONE8 as u16)
                || new_deck.iter().any(|&c| c >= NONE8 as u16)
            {
                self.promote_pools_to_overflow();
                let p = self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap();
                p.hand = hand.clone();
                p.deck = new_deck;
            } else {
                for (i, &c) in hand.iter().enumerate() {
                    self.st.hand[i] = c as u8;
                }
                self.st.hand_len = hand.len() as u8;
                for (i, &c) in new_deck.iter().enumerate() {
                    self.st.deck[i] = c as u8;
                }
                self.st.deck_len = new_deck.len() as u8;
            }
            if !hand.is_empty() && !self.round.supports.is_empty() {
                self.check_support_upgrades(&hand)?;
            }
            if self.round.hosted_audition {
                self.fire_phase(PhaseKind::StartPlay, EVT_NONE)?;
            }
            self.fire_phase(PhaseKind::ExamStartTurn, EVT_NONE)?;
            self.fire_phase(PhaseKind::ExamTurnTimer, EVT_NONE)?;
            self.fire_phase(PhaseKind::StartExamPlay, EVT_NONE)?;
            Ok(())
        })();
        self.st.in_turn_start = false;
        res
    }

    #[inline(always)]
    pub fn deck_audit_flags(&self) -> u8 {
        self.observer.deck_audit_flags()
    }

    #[inline(always)]
    pub fn clear_deck_audit(&mut self) {
        self.observer.clear_deck_audit();
    }

    #[inline(always)]
    pub fn set_boundary_card_score(&mut self, v: i32) {
        self.st.boundary_card_score = v;
    }

    #[inline]
    pub(crate) fn card_stats_wire(&mut self, c: u16) -> Result<crate::CardCosts, FastErr> {
        let saved_rng = self.st.rng;
        let res = self.card_stats(c);
        self.st.rng = saved_rng;
        let (st, _) = res?;
        Ok(crate::CardCosts {
            stamina: st.stamina,
            blockable: st.blockable,
            force: st.stamina - st.blockable,
            review: st.review,
            concentration: st.concentration,
            full_power: st.full_power,
            aggressive: st.aggressive,
            good: st.good,
            excellent: st.excellent,
            fixed_by: (st.fixed_by != NONE16).then_some(st.fixed_by as usize),
        })
    }

    pub(crate) fn play_card_wire(&mut self, index: usize, recorded: bool) -> FR {
        self.play_card_inner(index, false, false, recorded)
    }

    pub(crate) fn end_turn_wire(&mut self, automatic: bool, user_initiated: bool) -> FR {
        self.end_turn(automatic, user_initiated)
    }

    pub(crate) fn use_drink_wire(&mut self, slot: usize) -> FR {
        self.use_drink(slot)
    }

    /// Execute an item's master exam effects directly on `SimCore` (for audit `op: "item"`).
    pub(crate) fn use_item_wire(&mut self, id: &str) -> FR {
        let master = std::sync::Arc::clone(&self.master);
        let effs: Vec<u16> = master
            .item_effects(id)
            .into_iter()
            .filter_map(|row| master.effect_index(s(&row["id"])).map(|i| i as u16))
            .collect();
        for eidx in effs {
            self.apply_effect_idx(eidx, NONE16)?;
        }
        Ok(())
    }

    #[inline]
    pub fn parameter_multiplier(&self) -> f32 {
        let mut mul = 1.0f32;
        if self.has_layer(StatusKind::parameterBuff) {
            mul += p(self.round.settings.parameter_buff_permil)
                + p(self.layer_val(StatusKind::parameterBuffAdditive));
        }
        if self.has_layer(StatusKind::parameterBuffPerTurn) {
            mul += self.layer_turns(StatusKind::parameterBuffPerTurn) as f32 * 0.1;
        }
        let debuff = if self.has_layer(StatusKind::parameterDebuff) {
            (1.0 - p(self.round.settings.gimmick_parameter_debuff_permil)).max(0.0)
        } else {
            1.0
        };
        let stance = match self.st.stance_ty {
            1 => 1.0 + p(if self.st.stance_step >= 2 {
                self.round.settings.concentration_lesson_value_multiple_permil2
            } else {
                self.round.settings.concentration_lesson_value_multiple_permil1
            }),
            2 => 1.0 - p(if self.st.stance_step >= 2 {
                self.round.settings.preservation_lesson_value_multiple_permil2
            } else {
                self.round.settings.preservation_lesson_value_multiple_permil1
            }),
            3 => 1.0 + p(self.round.settings.full_power_lesson_value_multiple_permil),
            4 => 1.0 - p(self.round.settings.over_preservation_lesson_value_multiple_permil),
            _ => 1.0,
        };
        mul * debuff * stance
    }

    #[inline]
    pub fn legal_actions(&mut self, out: &mut [i32; 28], filter: Option<&[i32]>) -> (usize, bool) {
        let mut n = 0usize;
        let mut has_card = false;
        let no_ov = self.overflow.is_none();
        let hn = if no_ov { self.st.hand_len as usize } else { self.hand_len() };
        let nd = if no_ov { self.st.n_drinks as usize } else { self.drinks_len() };
        if let Some(allowed) = filter {
            for &a in allowed {
                if n >= 28 { break; }
                if a == -1 {
                    out[n] = -1;
                    n += 1;
                } else if a >= 0 {
                    let i = a as usize;
                    if i < hn && self.can_play_card(i) {
                        has_card = true;
                        out[n] = a;
                        n += 1;
                    }
                } else {
                    let slot = (-2 - a) as usize;
                    let ok = if no_ov {
                        slot < nd && self.st.drinks[slot].uses > 0
                    } else {
                        slot < nd && self.drink_uses(slot) > 0
                    };
                    if ok {
                        out[n] = a;
                        n += 1;
                    }
                }
            }
            return (n, has_card);
        }
        if no_ov {
            if !self.is_finished() && self.st.play_count < self.playable_this_turn() {
                for i in 0..hn {
                    if self.can_play_card_unchecked(self.st.hand[i] as u16) {
                        has_card = true;
                        out[n] = i as i32;
                        n += 1;
                    }
                }
            }
            for i in 0..nd {
                if self.st.drinks[i].uses > 0 {
                    out[n] = -2 - i as i32;
                    n += 1;
                }
            }
        } else {
            for i in 0..hn {
                if n >= 27 { break; }
                if self.can_play_card(i) {
                    has_card = true;
                    out[n] = i as i32;
                    n += 1;
                }
            }
            for i in 0..nd {
                if n >= 27 { break; }
                if self.drink_uses(i) > 0 {
                    out[n] = -2 - i as i32;
                    n += 1;
                }
            }
        }
        out[n] = -1;
        n += 1;
        (n, has_card)
    }
}
