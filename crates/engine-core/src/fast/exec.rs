//! Zero-allocation bare-metal execution engine for `FastEngine`.
use super::master::*;
use super::state::*;
use crate::master::ClauseKind;
use crate::s;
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
    pub fixed_by: u8, // NONE8 if none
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
struct ParamOpts {
    fixed: bool,
    ignore_gimmick_zeal: bool,
    parameter_buff_scale: f32, // 0.0 = None
    enthusiastic_scale: f32,   // 0.0 = None
    concentration_scale: f32,  // 0.0 = None
    full_power_scale: f32,     // 0.0 = None
}

#[derive(Clone, Copy, Default)]
struct PhaseEvt {
    card: u8,       // NONE8
    search: u8,     // NONE8
    search_form: u16, // NONE16 = use card's live form_idx
    from_card: i8,  // -1=None, 0=false, 1=true
    has_gate: bool,
    gate: FastGate,
    queue: bool,
    ignore_turns: i8, // -1=None, 0=false, 1=true
    ignore_after: bool,
}

const EVT_NONE: PhaseEvt = PhaseEvt {
    card: NONE8,
    search: NONE8,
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FastErr {
    ScoreLimit,
    Illegal,
    Unsupported,
}

type FR<T = ()> = Result<T, FastErr>;

impl FastEngine {
    // ------------------------------------------------------------------
    // RNG (exact match with model::next_rand)
    // ------------------------------------------------------------------
    #[inline(always)]
    fn next_rand(&mut self, bound: u32) -> u32 {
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

    #[inline(always)]
    fn permil_for_turn(&self, turn: i32) -> i32 {
        let n = self.round.turn_permils_len as usize;
        if n == 0 {
            return 1000;
        }
        let i = turn.wrapping_sub(1) as usize;
        if i < n {
            self.round.turn_permils[i]
        } else {
            self.round.turn_permils[n - 1]
        }
    }

    #[inline(always)]
    fn current_target_attr(&self) -> u8 {
        let n = self.round.turn_targets_len as usize;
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
        self.round.turn_targets[idx]
    }

    // ------------------------------------------------------------------
    // Layer / Status fast queries (O(1) bitmask skip!)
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
        (self.round.settings.hand_limit - self.st.hand_len as i32).max(0) as usize
    }

    #[inline]
    fn recompute_layer_mask(&mut self) {
        let mut m = 0u64;
        for i in 0..self.st.n_layers as usize {
            m |= 1u64 << self.st.layers[i].kind;
        }
        self.st.layer_mask = m;
    }

    fn push_layer(&mut self, layer: FastLayer) -> FR {
        let n = self.st.n_layers as usize;
        if n >= MAX_LAYERS {
            self.st.unsupported = true;
            return Err(FastErr::Unsupported);
        }
        self.st.layers[n] = layer;
        self.st.n_layers = (n + 1) as u8;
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
        // Compact expired
        let mut w = 0usize;
        for r in 0..self.st.n_layers as usize {
            if self.st.layers[r].turns > 0 {
                self.st.layers[w] = self.st.layers[r];
                w += 1;
            }
        }
        if w != self.st.n_layers as usize {
            self.st.n_layers = w as u8;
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
            self.st.layer_mask &= !k.bit();
        } else {
            for i in 0..self.st.n_layers as usize {
                if self.st.layers[i].kind == ku {
                    self.st.layers[i].turns = turns as i16;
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
        false
    }

    fn recover_debuffs(&mut self, amount: i32) {
        let mut removed = 0;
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
            && (self.st.enchants[ae as usize].flags & ENC_FROM_ITEM) != 0
            && self.st.playing == NONE8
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
                    for i in (0..self.st.n_layers as usize).rev() {
                        let l = &mut self.st.layers[i];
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
                    for i in 0..self.st.n_layers as usize {
                        let l = &mut self.st.layers[i];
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
                    for i in 0..self.st.n_layers as usize {
                        let l = &mut self.st.layers[i];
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
                    for i in (0..self.st.n_layers as usize).rev() {
                        let l = &mut self.st.layers[i];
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
                    for i in 0..self.st.n_layers as usize {
                        let k: StatusKind = unsafe { std::mem::transmute(self.st.layers[i].kind) };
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
    // Search & Card Matching (1-ns bitset + exact grown-card slow path!)
    // ------------------------------------------------------------------
    #[cold]
    #[inline(never)]
    fn card_matches_search_grown(&self, c: u8, sidx: u16, form_override: u16) -> FR<bool> {
        let card = &self.st.cards[c as usize];
        let fi = if form_override != NONE16 { form_override } else { card.form_idx };
        let sv = self.master.search_view_at(sidx as usize);
        if card.grown_slot != NONE8 {
            let orig = &self.round.grown_cards[card.grown_slot as usize];
            let target_up = if form_override != NONE16 {
                self.fm().forms[fi as usize].upgrade_count as i32
            } else {
                card.up as i32
            };
            let res = if orig.upgrade_count() == target_up {
                sv.matches(&self.master, orig)
            } else {
                let mut cloned = (**orig).clone();
                cloned.set_upgrade_count(target_up);
                sv.matches(&self.master, &cloned)
            };
            return res.map_err(|_| FastErr::Unsupported);
        }
        Err(FastErr::Unsupported)
    }

    #[inline]
    fn card_matches_search_form_with(&self, c: u8, sidx: u16, form_override: u16) -> FR<bool> {
        const DYNAMIC_FILTER_BITS: u16 = (1 << 6) | (1 << 7) | (1 << 8); // STATUS | EFFECT | GROUPS
        let fm = self.fm();
        let sr = fm.searches[sidx as usize];
        let fb = sr.filter_bits;
        if (fb & ((1 << 11) - 1)) == 0 {
            return Ok(true);
        }
        let card = &self.st.cards[c as usize];
        if (fb & (1 << 10)) != 0 && card.cust_count <= 0 {
            return Ok(false);
        }
        if (fb & DYNAMIC_FILTER_BITS) != 0 && (card.flags & CARD_HAS_SEARCH_GROW) != 0 {
            return self.card_matches_search_grown(c, sidx, form_override);
        }
        let fi = if form_override != NONE16 { form_override } else { card.form_idx };
        if (fb & (1 << 2)) != 0 && form_override == NONE16 && card.up as i32 != fm.forms[fi as usize].upgrade_count as i32 {
            let cid = crate::s(&self.master.form_row(fi as usize)["id"]);
            let tmp = crate::Card::fresh(std::sync::Arc::from(cid), card.up as i32);
            return self.master.search_view_at(sidx as usize).matches(&self.master, &tmp).map_err(|_| FastErr::Unsupported);
        }
        Ok(self.master.search_form_matches(sidx as usize, fi as usize))
    }

    #[inline]
    fn card_matches_search_form(&self, c: u8, sidx: u16) -> FR<bool> {
        self.card_matches_search_form_with(c, sidx, NONE16)
    }

    fn card_in_search_with(&mut self, c: u8, sidx: u16, form_override: u16) -> FR<bool> {
        let fm = self.fm();
        let sr = fm.searches[sidx as usize];
        if sr.is_direct_pos {
            return self.card_matches_search_form_with(c, sidx, form_override);
        }
        let saved = self.st.cards[c as usize].form_idx;
        if form_override != NONE16 {
            self.st.cards[c as usize].form_idx = form_override;
        }
        let res = self.card_in_search(c, sidx);
        if form_override != NONE16 {
            self.st.cards[c as usize].form_idx = saved;
        }
        res
    }

    fn card_in_search(&mut self, c: u8, sidx: u16) -> FR<bool> {
        let fm = self.fm();
        let sr = fm.searches[sidx as usize];
        if sr.is_direct_pos {
            return self.card_matches_search_form(c, sidx);
        }
        if sr.is_fresh_pool {
            self.st.unsupported = true;
            return Err(FastErr::Unsupported);
        }
        let mut found = false;
        let mut cands = [0u8; MAX_CARDS];
        let nc = self.collect_search_candidates(sidx, false, &mut cands)?;
        if sr.limit <= 0 {
            for i in 0..nc {
                if cands[i] == c {
                    found = true;
                    break;
                }
            }
            if sr.order == SearchOrder::Random {
                for _ in 0..nc {
                    self.next_key();
                }
            }
            return Ok(found);
        }
        let mut n = nc;
        self.order_cards(&mut cands[..n], sr.order);
        n = n.min(sr.limit as usize);
        for i in 0..n {
            if cands[i] == c {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn collect_search_candidates(&mut self, sidx: u16, upgrade_only: bool, out: &mut [u8; MAX_CARDS]) -> FR<usize> {
        let fm = self.fm();
        let sr = fm.searches[sidx as usize];
        if sr.is_fresh_pool {
            self.st.unsupported = true;
            return Err(FastErr::Unsupported);
        }
        let mut n = 0usize;
        let push_pile = |pile: &[u8], out: &mut [u8; MAX_CARDS], n: &mut usize| -> FR {
            for &c in pile {
                if self.card_matches_search_form(c, sidx)? {
                    if upgrade_only && !self.can_temp_upgrade(c) {
                        continue;
                    }
                    if *n < MAX_CARDS {
                        out[*n] = c;
                        *n += 1;
                    }
                }
            }
            Ok(())
        };
        match sr.pos {
            SearchPos::Hand => push_pile(&self.st.hand[..self.st.hand_len as usize], out, &mut n)?,
            SearchPos::Deck => push_pile(&self.st.deck[..self.st.deck_len as usize], out, &mut n)?,
            SearchPos::Grave => push_pile(&self.st.grave[..self.st.grave_len as usize], out, &mut n)?,
            SearchPos::Hold => push_pile(&self.st.hold[..self.st.hold_len as usize], out, &mut n)?,
            SearchPos::Lost => push_pile(&self.st.lost[..self.st.lost_len as usize], out, &mut n)?,
            SearchPos::DeckAll => {
                push_pile(&self.st.hand[..self.st.hand_len as usize], out, &mut n)?;
                push_pile(&self.st.deck[..self.st.deck_len as usize], out, &mut n)?;
                push_pile(&self.st.grave[..self.st.grave_len as usize], out, &mut n)?;
                push_pile(&self.st.lost[..self.st.lost_len as usize], out, &mut n)?;
                push_pile(&self.st.hold[..self.st.hold_len as usize], out, &mut n)?;
                if self.st.playing != NONE8 {
                    let p = self.st.playing;
                    if !out[..n].contains(&p) && self.card_matches_search_form(p, sidx)? && (!upgrade_only || self.can_temp_upgrade(p)) {
                        out[n] = p;
                        n += 1;
                    }
                }
            }
            SearchPos::NotLost => {
                push_pile(&self.st.hand[..self.st.hand_len as usize], out, &mut n)?;
                push_pile(&self.st.deck[..self.st.deck_len as usize], out, &mut n)?;
                push_pile(&self.st.grave[..self.st.grave_len as usize], out, &mut n)?;
                push_pile(&self.st.hold[..self.st.hold_len as usize], out, &mut n)?;
                if self.st.playing != NONE8 && self.card_matches_search_form(self.st.playing, sidx)? {
                    if (!upgrade_only || self.can_temp_upgrade(self.st.playing)) && n < MAX_CARDS {
                        out[n] = self.st.playing;
                        n += 1;
                    }
                }
            }
            SearchPos::DeckGrave => {
                push_pile(&self.st.deck[..self.st.deck_len as usize], out, &mut n)?;
                push_pile(&self.st.grave[..self.st.grave_len as usize], out, &mut n)?;
            }
            SearchPos::HandGrave => {
                push_pile(&self.st.hand[..self.st.hand_len as usize], out, &mut n)?;
                push_pile(&self.st.grave[..self.st.grave_len as usize], out, &mut n)?;
            }
            SearchPos::DeckHand => {
                push_pile(&self.st.deck[..self.st.deck_len as usize], out, &mut n)?;
                push_pile(&self.st.hand[..self.st.hand_len as usize], out, &mut n)?;
            }
            SearchPos::Target => {
                if self.st.playing != NONE8 && self.card_matches_search_form(self.st.playing, sidx)? {
                    out[0] = self.st.playing;
                    n = 1;
                }
            }
            _ => {
                self.st.unsupported = true;
                return Err(FastErr::Unsupported);
            }
        }
        Ok(n)
    }

    fn search_count_idx(&mut self, sidx: u16) -> FR<i32> {
        if sidx == NONE16 {
            return Ok(0);
        }
        let sr = self.fm().searches[sidx as usize];
        let size = if sr.is_fresh_pool {
            let plan = self.round.plan_code;
            if plan == 4 {
                self.st.unsupported = true;
                return Err(FastErr::Unsupported);
            }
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
        } else {
            let mut cands = [0u8; MAX_CARDS];
            self.collect_search_candidates(sidx, false, &mut cands)?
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

    fn order_cards(&mut self, hits: &mut [u8], order: SearchOrder) {
        match order {
            SearchOrder::First => {}
            SearchOrder::Last => hits.reverse(),
            SearchOrder::Random => {
                let n = hits.len();
                let mut keyed = [(0i32, 0u8, 0u8); MAX_CARDS];
                for i in 0..n {
                    keyed[i] = (self.next_key() as i32, i as u8, hits[i]);
                }
                keyed[..n].sort_unstable_by_key(|&(k, i, _)| (k, i));
                for i in 0..n {
                    hits[i] = keyed[i].2;
                }
            }
        }
    }

    #[inline]
    fn can_temp_upgrade(&self, c: u8) -> bool {
        let card = &self.st.cards[c as usize];
        let raw = if card.base_up >= 0 {
            card.base_up as i32 + card.effect_levels as i32
        } else {
            card.up as i32
        };
        raw == 0 && (self.fm().forms[card.form_idx as usize].flags & FORM_CAN_UPGRADE) != 0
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

    fn card_stats(&mut self, c: u8) -> FR<(FastCosts, i32)> {
        let card = self.st.cards[c as usize];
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
        let mut fixed_by = NONE8;
        if is_stamina && self.has_layer(StatusKind::cardCostFix) {
            let ku = StatusKind::cardCostFix as u8;
            for i in 0..self.st.n_layers as usize {
                let l = self.st.layers[i];
                if l.kind != ku || ((l.flags & LAYER_USES_TRUTHY) != 0 && l.used >= l.uses) {
                    continue;
                }
                if l.search_idx == NONE16 || self.card_in_search(c, l.search_idx)? {
                    fixed_by = i as u8;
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
        let final_cost = if fixed_by != NONE8 {
            adjust(self.st.layers[fixed_by as usize].value.max(0))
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
    fn is_play_restricted(&mut self, c: u8) -> FR<bool> {
        if !self.has_layer(StatusKind::cardPlayLimit) {
            return Ok(false);
        }
        let ku = StatusKind::cardPlayLimit as u8;
        for i in 0..self.st.n_layers as usize {
            let l = self.st.layers[i];
            if l.kind == ku && l.search_idx != NONE16 && self.card_matches_search_form(c, l.search_idx)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Ultra-fast playability check (~5–10 ns vs ~436 ns in `Engine`!).
    #[inline]
    pub fn can_play_card(&mut self, index: usize) -> bool {
        if self.is_finished() || self.st.play_count >= self.playable_this_turn() {
            return false;
        }
        if index >= self.st.hand_len as usize {
            return false;
        }
        let c = self.st.hand[index];
        if self.has_layer(StatusKind::cardPlayLimit) {
            match self.is_play_restricted(c) {
                Ok(true) => return false,
                Ok(false) => {}
                Err(_) => {
                    self.st.unsupported = true;
                    return false;
                }
            }
        }
        let card = self.st.cards[c as usize];
        let form = self.fm().forms[card.form_idx as usize];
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

    fn add_parameter(&mut self, v: i32, opts: ParamOpts) -> FR {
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

    fn calc_add_block(&self, value: i32, rate: f32) -> i32 {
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

    fn add_block(&mut self, d: i32) -> FR {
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

    fn add_review(&mut self, v: i32, skip_mod: bool) -> FR {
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

    fn add_concentration(&mut self, v: i32) -> FR {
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

    fn add_aggressive(&mut self, v: i32) -> FR {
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

    fn add_fpp(&mut self, v: i32) -> FR {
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
                let mut cands = [0u8; MAX_CARDS];
                let nc = self.collect_search_candidates(sidx, false, &mut cands)?;
                for i in 0..nc {
                    self.apply_grow_to_card(cands[i], gid)?;
                }
            }
        }
        self.st.pending_conc = i32::MIN;
        let entry = t == 3 || (t == 1 && cur != 1) || (matches!(t, 2 | 4) && !matches!(cur, 2 | 4));
        if entry {
            self.st.stance_counts[4] += 1;
            if self.st.playing != NONE8 {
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

    fn enchant_condition_holds(&mut self, i: usize, evt: PhaseEvt, ignore_turns: bool) -> FR<bool> {
        let e = self.st.enchants[i];
        if (e.flags & ENC_DEAD) != 0
            || self.st.turn > e.expires_turn as i32
            || (!ignore_turns && !Self::turn_allowed(&e, self.st.turn))
            || (e.per_turn_limit > 0 && e.fired_turn as i32 == self.st.turn && e.fired_this_turn >= e.per_turn_limit)
        {
            return Ok(false);
        }
        let def = self.enchant_def(&e);
        if def.play_search_idx != NONE16 {
            let card = if evt.search != NONE8 { evt.search } else if evt.card != NONE8 { evt.card } else { self.st.playing };
            if card == NONE8 {
                return Ok(false);
            }
            if !self.card_in_search_with(card, def.play_search_idx, evt.search_form)? {
                return Ok(false);
            }
        }
        if def.lesson_attr != 0 {
            if self.st.turn <= 0
                || (!self.round.extend_last_target && self.st.turn as usize > self.round.turn_targets_len as usize)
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
        let e = self.st.enchants[i];
        if (e.flags & ENC_DEAD) != 0 {
            return Ok(());
        }
        if self.st.enchants[i].fired_turn as i32 == self.st.turn {
            self.st.enchants[i].fired_this_turn += 1;
        } else {
            self.st.enchants[i].fired_turn = self.st.turn as i16;
            self.st.enchants[i].fired_this_turn = 1;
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
        self.st.active_enchant = i as u8;
        let card = e.owner_card;
        let res = (|| -> FR {
            for k in 0..len {
                if (self.st.enchants[i].flags & ENC_DEAD) != 0 {
                    break;
                }
                self.apply_effect_idx(effs[k], card)?;
            }
            Ok(())
        })();
        self.st.active_enchant = prev;
        res?;
        if card != NONE8 && (self.st.enchants[i].flags & ENC_DEAD) == 0 && def.grows_len > 0 {
            let mut gids = [0u16; 8];
            let gl = (def.grows_len as usize).min(8);
            let gs = def.grows_start as usize;
            if (e.flags & ENC_IS_OPENING) != 0 {
                gids[..gl].copy_from_slice(&self.round.opening_enchant_grows[gs..gs + gl]);
            } else {
                gids[..gl].copy_from_slice(&self.fm().enchant_grows[gs..gs + gl]);
            }
            for k in 0..gl {
                if self.st.playing == card {
                    let pn = self.st.pending_grows_len as usize;
                    if pn >= self.st.pending_grows.len() {
                        self.st.unsupported = true;
                        return Err(FastErr::Unsupported);
                    }
                    self.st.pending_grows[pn] = (card, gids[k]);
                    self.st.pending_grows_len = (pn + 1) as u8;
                } else {
                    self.apply_grow_to_card(card, gids[k])?;
                }
            }
        }
        self.check_score_limit()
    }

    fn fire_phase(&mut self, ph: PhaseKind, evt: PhaseEvt) -> FR {
        let mut m = self.st.phase_masks[ph as usize];
        if m == 0 {
            return Ok(());
        }
        let mut cands = [0u8; MAX_ENCHANTS];
        let mut len = 0usize;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let e = self.st.enchants[i];
            if (e.flags & ENC_DEAD) != 0 { continue; }
            if ph == PhaseKind::ExamCardMoveLost && self.st.active_enchant != NONE8 {
                continue;
            }
            let owner = e.owner_card;
            if evt.from_card >= 0 {
                let want = evt.from_card != 0;
                let is_card = owner != NONE8 && (e.flags & ENC_ENCORE) == 0;
                if want != is_card { continue; }
            }
            let def = self.enchant_def(&e);
            if evt.card != NONE8 && def.play_search_idx != NONE16 {
                let sc = if evt.search != NONE8 { evt.search } else { evt.card };
                if !self.card_in_search_with(sc, def.play_search_idx, evt.search_form)? {
                    continue;
                }
            }
            let boundary = ph == PhaseKind::ExamTurnInterval || ph == PhaseKind::ExamEndTurnInterval;
            if boundary {
                let age = self.st.turn - e.reg_turn as i32;
                if def.value == 0 || age <= 0 || age % def.value != 0 { continue; }
            }
            if ph == PhaseKind::ExamTurnTimer && self.st.turn != def.value {
                continue;
            }
            if !self.enchant_condition_holds(i, evt, false)? {
                continue;
            }
            if def.watch_attr != 0 && self.current_target_attr() != def.watch_attr {
                continue;
            }
            if !Self::enchant_budget(&self.st.enchants[i], self.st.turn) {
                continue;
            }
            if owner != NONE8
                && (e.flags & ENC_ENCORE) == 0
                && !boundary
                && ph != PhaseKind::ExamCardPlay
                && ph != PhaseKind::ExamStanceChangeFromFullPower
                && def.play_search_is_self
                && owner != evt.card
            {
                continue;
            }
            cands[len] = i as u8;
            len += 1;
        }
        if len == 0 {
            return Ok(());
        }
        if evt.queue {
            for k in 0..len {
                let qn = self.st.phase_queue_len as usize;
                if qn >= MAX_ENCHANTS {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                self.st.phase_queue[qn] = cands[k];
                self.st.phase_queue_len = (qn + 1) as u8;
            }
            return Ok(());
        }
        self.activate_batch(&cands[..len], true)
    }

    fn activate_batch(&mut self, batch: &[u8], spend: bool) -> FR {
        if batch.is_empty() {
            return Ok(());
        }
        let prev_def = self.st.defer_score_limit;
        self.st.defer_score_limit = true;
        let mut err = Ok(());
        for &bi in batch {
            let i = bi as usize;
            if spend && self.st.enchants[i].charges > 0 {
                self.st.enchants[i].charges -= 1;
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
        let m_init = self.st.phase_masks[ph as usize];
        if m_init == 0 {
            return Ok(());
        }
        if ph == PhaseKind::ExamAggressiveUpInterval && (self.st.in_gimmick || self.st.scheduled_src != 0) {
            return Ok(());
        }
        let after = ph == PhaseKind::ExamPlayCountIntervalAfter;
        let start = ph == PhaseKind::StartPlay;
        let mut batch = [0u8; MAX_ENCHANTS];
        let mut batch_len = 0usize;
        let mut next = 0usize;
        loop {
            let m = self.st.phase_masks[ph as usize];
            if m == 0 || next >= 64 { break; }
            let shifted = m & (!0u64 << next);
            if shifted == 0 { break; }
            let i = shifted.trailing_zeros() as usize;
            next = i + 1;
            let e = self.st.enchants[i];
            if (e.flags & ENC_DEAD) != 0 || !Self::enchant_budget(&e, self.st.turn) {
                continue;
            }
            let def = self.enchant_def(&e);
            if ph == PhaseKind::ExamPlayTurnCountInterval {
                if self.st.enchants[i].count_turn as i32 != self.st.turn {
                    self.st.enchants[i].count_turn = self.st.turn as i8;
                    self.st.enchants[i].count = 0;
                }
                self.st.enchants[i].count += 1;
                let cnt = self.st.enchants[i].count as i32;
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
                if evt.card == NONE8 && self.st.playing == NONE8 && def.play_search_idx != NONE16 {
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
                let qn = self.st.phase_queue_len as usize;
                if qn >= MAX_ENCHANTS {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                self.st.phase_queue[qn] = i as u8;
                self.st.phase_queue_len = (qn + 1) as u8;
            } else if start {
                batch[batch_len] = i as u8;
                batch_len += 1;
            } else {
                self.activate_enchant(i)?;
            }
        }
        self.activate_batch(&batch[..batch_len], false)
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
            let mut m = 0u64;
            if let Some(tp) = typed { m |= self.st.phase_masks[tp as usize]; }
            if entry { m |= self.st.phase_masks[PhaseKind::ExamStanceChangeCountInterval as usize]; }
            if m == 0 || next >= 64 { break; }
            let shifted = m & (!0u64 << next);
            if shifted == 0 { break; }
            let i = shifted.trailing_zeros() as usize;
            next = i + 1;
            let e = self.st.enchants[i];
            if (e.flags & ENC_DEAD) != 0 { continue; }
            let ph = e.phase;
            let interval = ph == PhaseKind::ExamStanceChangeCountInterval as u8;
            let owner = e.owner_card;
            if (owner != NONE8 && self.st.turn == 0)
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
                self.st.enchants[i].count += if owner != NONE8 { 2 } else { 1 };
                if (self.st.enchants[i].count as i32) % def.value != 0 { continue; }
            }
            if !Self::enchant_budget(&self.st.enchants[i], self.st.turn) { continue; }
            if self.st.enchants[i].charges > 0 { self.st.enchants[i].charges -= 1; }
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
            let ne = self.st.n_enchants as usize;
            for i in 0..ne {
                let e = self.st.enchants[i];
                if (e.flags & ENC_DEAD) != 0 { continue; }
                let def = self.enchant_def(&e);
                if def.watch != watch || (def.phase != PhaseKind::ExamReviewUpInterval && def.phase != PhaseKind::Other) {
                    continue;
                }
                if !Self::enchant_budget(&e, self.st.turn) { continue; }
                if def.phase == PhaseKind::ExamReviewUpInterval {
                    if amount <= 0 || def.value <= 0 { continue; }
                    self.st.enchants[i].count += 1;
                    if (self.st.enchants[i].count as i32) % def.value != 0 {
                        continue;
                    }
                } else if def.value != 0 && amount < def.value {
                    continue;
                }
                if !self.enchant_condition_holds(i, EVT_NONE, false)? { continue; }
                if def.watch_attr != 0 && self.current_target_attr() != def.watch_attr { continue; }
                if self.st.enchants[i].charges > 0 { self.st.enchants[i].charges -= 1; }
                self.activate_enchant(i)?;
            }
            Ok(())
        })();
        self.st.in_status_change = false;
        res
    }

    fn register_enchant(&mut self, def_idx: u16, card: u8, from_drink: bool, encore: bool, charges_override: i16, per_turn: i8, effect_turn: i16) -> FR {
        if def_idx == NONE16 || self.st.n_enchants as usize >= MAX_ENCHANTS {
            self.st.unsupported = true;
            return Err(FastErr::Unsupported);
        }
        let def = self.fm().enchants[def_idx as usize];
        if def.phase == PhaseKind::Other && def.watch == WatchKind::None && def.trigger_idx != NONE16 {
            self.st.unsupported = true;
            return Err(FastErr::Unsupported);
        }
        let idx = self.st.n_enchants as usize;
        let mut flags = ENC_PENDING;
        if from_drink { flags |= ENC_FROM_DRINK; }
        if encore { flags |= ENC_ENCORE; }
        if card != NONE8 { flags |= ENC_CARD_PROVIDED; }
        let charges = if charges_override != 0 { charges_override } else { def.default_charges };
        let turns = if effect_turn > 0 { effect_turn } else { def.default_turns };
        let expires = if turns > 0 {
            let early = !self.st.in_turn_end
                && (self.st.in_turn_boundary || self.st.in_turn_start || self.st.turn_start_stance_trans);
            (self.st.turn + turns as i32 - i32::from(early)).min(i16::MAX as i32) as i16
        } else {
            i16::MAX
        };
        self.st.enchants[idx] = FastEnchant {
            def_idx,
            phase: def.phase as u8,
            flags,
            owner_card: card,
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
        if (def.phase as usize) < PHASE_COUNT {
            self.st.phase_masks[def.phase as usize] |= 1u64 << idx;
        }
        if def.watch != WatchKind::None && (def.phase == PhaseKind::ExamReviewUpInterval || def.phase == PhaseKind::Other) {
            self.st.watch_present |= 1u8 << (def.watch as u8);
        }
        self.st.n_enchants = (idx + 1) as u8;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Pools, Draw, Move, Shuffle, Support Upgrades
    // ------------------------------------------------------------------
    fn shuffle_deck(&mut self) {
        let n = self.st.deck_len as usize;
        for i in (1..n).rev() {
            let j = self.next_rand((i + 1) as u32) as usize;
            self.st.deck.swap(i, j);
        }
    }

    fn shuffle_grave_into_deck(&mut self) -> FR {
        let g = self.st.grave_len as usize;
        if g > 0 {
            let d = self.st.deck_len as usize;
            let take = g.min(MAX_CARDS - d);
            self.st.deck[d..d + take].copy_from_slice(&self.st.grave[..take]);
            self.st.deck_len = (d + take) as u8;
            self.st.grave_len = 0;
        }
        self.shuffle_deck();
        Ok(())
    }

    fn shuffle_lost_into_deck(&mut self) -> FR {
        let l = self.st.lost_len as usize;
        if l > 0 {
            let d = self.st.deck_len as usize;
            let take = l.min(MAX_CARDS - d);
            self.st.deck[d..d + take].copy_from_slice(&self.st.lost[..take]);
            self.st.deck_len = (d + take) as u8;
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
        let h = self.st.hand_len as usize;
        if req > 16 || h + req > self.st.hand.len() {
            self.st.unsupported = true;
            return Err(FastErr::Unsupported);
        }
        let mut drawn = [0u8; 16];
        let mut dn = 0usize;
        while dn < req {
            if self.st.deck_len == 0 {
                if !self.round.grave_recycle || self.st.grave_len == 0 {
                    break;
                }
                self.shuffle_grave_into_deck()?;
                if self.st.deck_len == 0 {
                    break;
                }
            }
            let take = (req - dn).min(self.st.deck_len as usize);
            drawn[dn..dn + take].copy_from_slice(&self.st.deck[..take]);
            let rem = self.st.deck_len as usize - take;
            self.st.deck.copy_within(take..take + rem, 0);
            self.st.deck_len = rem as u8;
            dn += take;
        }
        if h + dn > self.st.hand.len() {
            self.st.unsupported = true;
            return Err(FastErr::Unsupported);
        }
        self.st.hand[h..h + dn].copy_from_slice(&drawn[..dn]);
        self.st.hand_len = (h + dn) as u8;
        if self.round.n_supports > 0 && self.can_roll_arrival_support_upgrades() {
            self.check_support_upgrades(&drawn[..dn])?;
        }
        for i in 0..dn {
            self.apply_card_move_trigger(drawn[i], crate::master::MOVE_TRIG_HAND, is_turn_start)?;
        }
        Ok(())
    }

    fn apply_card_move_trigger(&mut self, c: u8, want_trig: u8, defer: bool) -> FR {
        let card = self.st.cards[c as usize];
        if card.move_used_turn as i32 == self.st.turn {
            return Ok(());
        }
        let form = self.fm().forms[card.form_idx as usize];
        if form.move_trigger_type != want_trig || form.moves_len == 0 {
            return Ok(());
        }
        let mut effs = [0u16; 8];
        let mut en = 0usize;
        let ms = form.moves_start as usize;
        let ml = form.moves_len as usize;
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
            if !self.st.pending_arrivals[..pn].contains(&c) {
                if pn >= self.st.pending_arrivals.len() {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                self.st.pending_arrivals[pn] = c;
                self.st.pending_arrivals_len = (pn + 1) as u8;
            }
            return Ok(());
        }
        self.st.cards[c as usize].move_used_turn = self.st.turn as i8;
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
        res
    }

    fn revert_support_upgrades(&mut self, c: u8) {
        let card = &mut self.st.cards[c as usize];
        if (card.flags & CARD_HAS_SUPPORT) == 0 && card.support_len == 0 {
            return;
        }
        let new_up = if card.base_up >= 0 {
            card.base_up + card.effect_levels
        } else {
            card.up
        };
        if new_up != card.up {
            // Re-bind form index for new_up
            if let Some(fi) = self.master.form_index_of(
                s(&self.master.form_row(card.form_idx as usize)["id"]),
                new_up as i32,
            ) {
                card.form_idx = fi as u16;
            }
            card.up = new_up;
        }
        card.base_up = -1;
        card.effect_levels = 0;
        card.support_len = 0;
        card.flags &= !CARD_HAS_SUPPORT;
        let _ = self.arm_card_growth_one(c);
    }

    fn arm_card_growth_one(&mut self, c: u8) -> FR {
        let card = self.st.cards[c as usize];
        let want = self.fm().forms[card.form_idx as usize].card_enchant;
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
            for i in 0..self.st.n_enchants as usize {
                let e = self.st.enchants[i];
                if (e.flags & ENC_DEAD) == 0 && e.owner_card == c && (e.flags & ENC_CARD_PROVIDED) != 0 {
                    if !has_prior {
                        prior_count = e.count;
                        prior_charges = e.charges;
                        has_prior = true;
                    }
                    self.st.enchants[i].flags |= ENC_DEAD;
                    if (e.phase as usize) < PHASE_COUNT {
                        self.st.phase_masks[e.phase as usize] &= !(1u64 << i);
                    }
                }
            }
        }
        let idx = self.st.n_enchants as usize;
        self.register_enchant(want, c, false, false, 0, 0, 0)?;
        self.st.enchants[idx].flags &= !ENC_PENDING;
        if has_prior {
            self.st.enchants[idx].count = prior_count;
            let new_def_c = self.fm().enchants[want as usize].default_charges;
            if old_default > 0 && prior_charges >= 0 && new_def_c > 0 {
                let spent = (old_default - prior_charges).max(0);
                self.st.enchants[idx].charges = (new_def_c - spent).max(0);
            }
        }
        self.st.cards[c as usize].growth_enchant = want;
        Ok(())
    }

    fn check_support_upgrades(&mut self, cards: &[u8]) -> FR {
        let ns = self.round.n_supports as usize;
        if cards.is_empty() || ns == 0 {
            return Ok(());
        }
        for &c in cards {
            if (self.st.cards[c as usize].flags & CARD_HAS_SUPPORT) != 0 {
                self.revert_support_upgrades(c);
            }
        }
        let target = self.current_target_attr();
        let mut elig = [0usize; 16];
        for &c in cards {
            let fi = self.st.cards[c as usize].form_idx as usize;
            if (self.fm().forms[fi].flags & FORM_CAN_UPGRADE) == 0 {
                continue;
            }
            let mut en = 0usize;
            for si in 0..ns {
                let sc = self.round.supports[si];
                if sc.filter_attr != 0 && sc.filter_attr != target { continue; }
                if (self.st.turn_used_supports & (1u16 << sc.id_idx)) != 0 { continue; }
                if sc.search_idx == NONE16 || self.card_matches_search_form(c, sc.search_idx)? {
                    elig[en] = si;
                    en += 1;
                }
            }
            for k in 0..en {
                let sc = self.round.supports[elig[k]];
                let roll = self.next_rand(1000) as i32;
                if roll >= sc.permil as i32 { continue; }
                self.st.turn_used_supports |= 1u16 << sc.id_idx;
                let cur_fi = self.st.cards[c as usize].form_idx as usize;
                let next_fi = self.fm().forms[cur_fi].upgrade_form;
                if next_fi == NONE16 { continue; }
                let card = &mut self.st.cards[c as usize];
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
            self.arm_card_growth_one(c)?;
        }
        Ok(())
    }

    fn remove_from_all_piles(&mut self, c: u8) {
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
        if remove_one(&mut self.st.hand, &mut self.st.hand_len, c) { return; }
        if remove_one(&mut self.st.deck, &mut self.st.deck_len, c) { return; }
        if remove_one(&mut self.st.grave, &mut self.st.grave_len, c) { return; }
        if remove_one(&mut self.st.lost, &mut self.st.lost_len, c) { return; }
        remove_one(&mut self.st.hold, &mut self.st.hold_len, c);
    }

    #[inline]
    fn card_in_any_pile(&self, c: u8) -> bool {
        self.st.hand[..self.st.hand_len as usize].contains(&c)
            || self.st.deck[..self.st.deck_len as usize].contains(&c)
            || self.st.grave[..self.st.grave_len as usize].contains(&c)
            || self.st.lost[..self.st.lost_len as usize].contains(&c)
            || self.st.hold[..self.st.hold_len as usize].contains(&c)
    }

    fn card_pile_kind(&self, c: u8) -> usize {
        if self.st.hand[..self.st.hand_len as usize].contains(&c) { 0 }
        else if self.st.deck[..self.st.deck_len as usize].contains(&c) { 1 }
        else if self.st.grave[..self.st.grave_len as usize].contains(&c) { 2 }
        else if self.st.lost[..self.st.lost_len as usize].contains(&c) { 3 }
        else if self.st.hold[..self.st.hold_len as usize].contains(&c) { 4 }
        else { 5 }
    }

    fn move_cards(&mut self, cards: &[u8], dest: MovePos, roll_upgrades: bool) -> FR {
        if cards.is_empty() { return Ok(()); }
        let mut norm_buf = [0u8; MAX_CARDS];
        let mut norm_len = 0usize;
        let selected: &[u8] = if cards.len() > 1 {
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
            if normalize {
                for r in 0..groups {
                    for &c in cards {
                        if rank[self.card_pile_kind(c)] == r && !norm_buf[..norm_len].contains(&c) {
                            norm_buf[norm_len] = c;
                            norm_len += 1;
                        }
                    }
                }
                &norm_buf[..norm_len]
            } else {
                cards
            }
        } else {
            cards
        };
        let cards = selected;
        for &c in cards {
            self.remove_from_all_piles(c);
            self.revert_support_upgrades(c);
        }
        if dest == MovePos::Hold {
            let cap = self.round.settings.hold_limit.max(0) as usize;
            if cap > self.st.hold.len() {
                self.st.unsupported = true;
                return Err(FastErr::Unsupported);
            }
            let cur0 = self.st.hold_len as usize;
            let total = cur0 + cards.len();
            if total > MAX_CARDS {
                self.st.unsupported = true;
                return Err(FastErr::Unsupported);
            }
            let mut merged = [0u8; MAX_CARDS];
            merged[..cur0].copy_from_slice(&self.st.hold[..cur0]);
            merged[cur0..total].copy_from_slice(cards);
            let overflow = total.saturating_sub(cap);
            if overflow > 0 {
                let gn = self.st.grave_len as usize;
                if gn + overflow > MAX_CARDS {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                self.st.grave[gn..gn + overflow].copy_from_slice(&merged[..overflow]);
                self.st.grave_len = (gn + overflow) as u8;
            }
            let keep = total - overflow;
            if keep > self.st.hold.len() {
                self.st.unsupported = true;
                return Err(FastErr::Unsupported);
            }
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
            if self.st.hand_len as usize + take_n > self.st.hand.len() {
                self.st.unsupported = true;
                return Err(FastErr::Unsupported);
            }
            if take_n < cards.len() {
                let overflow = &cards[take_n..];
                let ov = overflow.len();
                let dn = self.st.deck_len as usize;
                if dn + ov > MAX_CARDS {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                self.st.deck.copy_within(0..dn, ov);
                self.st.deck[..ov].copy_from_slice(overflow);
                self.st.deck_len = (dn + ov) as u8;
            }
            if roll_upgrades && self.round.n_supports > 0 && self.can_roll_arrival_support_upgrades() {
                self.check_support_upgrades(&cards[..take_n])?;
            }
        }
        let sel = &cards[..take_n];
        for &c in sel {
            self.st.cards[c as usize].flags &= !CARD_HOLD_RELEASE;
        }
        match dest {
            MovePos::Grave | MovePos::Default => {
                let gn = self.st.grave_len as usize;
                if gn + sel.len() > MAX_CARDS {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                self.st.grave[gn..gn + sel.len()].copy_from_slice(sel);
                self.st.grave_len = (gn + sel.len()) as u8;
            }
            MovePos::Lost => {
                let ln = self.st.lost_len as usize;
                if ln + sel.len() > MAX_CARDS {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                self.st.lost[ln..ln + sel.len()].copy_from_slice(sel);
                self.st.lost_len = (ln + sel.len()) as u8;
                for &c in sel {
                    let mut evt = EVT_NONE;
                    evt.card = c;
                    self.fire_phase(PhaseKind::ExamCardMoveLost, evt)?;
                }
            }
            MovePos::Hand => {
                let hn = self.st.hand_len as usize;
                if hn + sel.len() > self.st.hand.len() {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                self.st.hand[hn..hn + sel.len()].copy_from_slice(sel);
                self.st.hand_len = (hn + sel.len()) as u8;
                for &c in sel {
                    self.apply_card_move_trigger(c, crate::master::MOVE_TRIG_HAND, false)?;
                }
            }
            MovePos::DeckTop => {
                let dn = self.st.deck_len as usize;
                let sl = sel.len();
                if dn + sl > MAX_CARDS {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                self.st.deck.copy_within(0..dn, sl);
                self.st.deck[..sl].copy_from_slice(sel);
                self.st.deck_len = (dn + sl) as u8;
            }
            MovePos::DeckRandom => {
                if self.st.deck_len as usize + sel.len() > MAX_CARDS {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                let bound = self.st.deck_len as u32;
                if sel.len() == 1 {
                    let dn = self.st.deck_len as usize;
                    let pos = self.next_rand(bound) as usize;
                    self.st.deck.copy_within(pos..dn, pos + 1);
                    self.st.deck[pos] = sel[0];
                    self.st.deck_len = (dn + 1) as u8;
                } else {
                    let mut keyed = [(0usize, 0usize, 0u8); MAX_CARDS];
                    let sl = sel.len().min(MAX_CARDS);
                    for k in 0..sl {
                        keyed[k] = (self.next_rand(bound) as usize, k, sel[k]);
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
                if dn + sel.len() > MAX_CARDS {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                self.st.deck[dn..dn + sel.len()].copy_from_slice(sel);
                self.st.deck_len = (dn + sel.len()) as u8;
            }
            MovePos::Hold => unreachable!(),
        }
        Ok(())
    }

    fn apply_grow_to_card(&mut self, c: u8, gid: u16) -> FR {
        let g = self.fm().grows[gid as usize];
        let card = &mut self.st.cards[c as usize];
        match g.kind {
            GrowKind::LessonAdd => card.lesson_val_add = card.lesson_val_add.saturating_add(g.value as i16),
            GrowKind::LessonCountAdd => card.lesson_hit_add = card.lesson_hit_add.saturating_add(g.value as i8),
            GrowKind::CostReduce | GrowKind::CostAdd => {
                let fi = card.form_idx as usize;
                let form = self.fm().forms[fi];
                if form.cost_type == COST_STAMINA && form.force_stamina <= 0 {
                    if g.kind == GrowKind::CostReduce {
                        self.st.cards[c as usize].cost_stam_delta = self.st.cards[c as usize].cost_stam_delta.saturating_sub(g.value as i8);
                    } else {
                        self.st.cards[c as usize].cost_stam_delta = self.st.cards[c as usize].cost_stam_delta.saturating_add(g.value as i8);
                    }
                }
            }
            GrowKind::CostPenetrateReduce | GrowKind::CostPenetrateAdd => {
                let fi = card.form_idx as usize;
                let form = self.fm().forms[fi];
                if form.cost_type == COST_STAMINA && form.force_stamina > 0 {
                    if g.kind == GrowKind::CostPenetrateReduce {
                        self.st.cards[c as usize].cost_pen_reduce = self.st.cards[c as usize].cost_pen_reduce.saturating_add(g.value as i8);
                    } else {
                        self.st.cards[c as usize].cost_pen_reduce = self.st.cards[c as usize].cost_pen_reduce.saturating_sub(g.value as i8);
                    }
                }
            }
            GrowKind::CostReviewReduce => card.cost_review_reduce = card.cost_review_reduce.saturating_add(g.value as i8),
            GrowKind::CostReviewAdd => card.cost_review_reduce = card.cost_review_reduce.saturating_sub(g.value as i8),
            GrowKind::CostLessonBuffReduce => card.cost_conc_reduce = card.cost_conc_reduce.saturating_add(g.value as i8),
            GrowKind::CostLessonBuffAdd => card.cost_conc_reduce = card.cost_conc_reduce.saturating_sub(g.value as i8),
            GrowKind::CostAggressiveReduce => card.cost_aggr_reduce = card.cost_aggr_reduce.saturating_add(g.value as i8),
            GrowKind::CostAggressiveAdd => card.cost_aggr_reduce = card.cost_aggr_reduce.saturating_sub(g.value as i8),
            GrowKind::CostParameterBuffReduce => card.cost_good_reduce = card.cost_good_reduce.saturating_add(g.value as i8),
            GrowKind::CostParameterBuffAdd => card.cost_good_reduce = card.cost_good_reduce.saturating_sub(g.value as i8),
            GrowKind::CostParameterBuffPerTurnReduce => card.cost_excl_reduce = card.cost_excl_reduce.saturating_add(g.value as i8),
            GrowKind::CostFullPowerPointReduce => card.cost_fpp_delta = card.cost_fpp_delta.saturating_sub(g.value as i8),
            GrowKind::CostFullPowerPointAdd => card.cost_fpp_delta = card.cost_fpp_delta.saturating_add(g.value as i8),
            GrowKind::BlockAdd => {
                let fi = card.form_idx as usize;
                let fl = card.flags;
                let cs = card.custom_plays_start as usize;
                let cl = card.custom_plays_len as usize;
                let fm = self.fm();
                let has_blk = (fm.forms[fi].flags & FORM_HAS_BLOCK) != 0
                    || ((fl & CARD_HAS_CUSTOM_PLAYS) != 0
                        && self.round.custom_play_rules[cs..cs + cl]
                            .iter()
                            .any(|r| r.kind == 0 && fm.effects[r.effect_idx as usize].op == EffectOp::ExamBlock));
                if has_blk {
                    self.st.cards[c as usize].block_add += g.value as i16;
                }
            }
            GrowKind::ReviewAdd => card.review_add += g.value as i16,
            GrowKind::AggressiveAdd => card.aggr_add += g.value as i16,
            GrowKind::LessonBuffAdd => card.conc_add += g.value as i16,
            GrowKind::FullPowerPointAdd => card.fpp_add += g.value as i16,
            GrowKind::LessonDependAggressiveAdd => card.dep_aggr_add += g.value as i16,
            GrowKind::PlayMovePositionChange => card.play_move_override = g.move_pos,
            GrowKind::InitialAdd => {
                card.flags |= CARD_INITIAL_GROW | CARD_HAS_SEARCH_GROW;
            }
            GrowKind::EffectAdd | GrowKind::EffectChange | GrowKind::PlayEffectTriggerChange | GrowKind::PlayTriggerChange => {
                self.st.unsupported = true;
                return Err(FastErr::Unsupported);
            }
            _ => {}
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Effect Execution VM (dense match jump table, ZERO Cell!)
    // ------------------------------------------------------------------
    fn apply_effect_idx(&mut self, eidx: u16, card: u8) -> FR {
        let eff = self.fm().effects[eidx as usize];
        if eff.op == EffectOp::Unsupported {
            self.st.unsupported = true;
            return Err(FastErr::Unsupported);
        }
        let prior_card = self.st.effect_source_card;
        let prior_non_lesson = self.st.non_lesson_source;
        let prior_red = self.st.effect_stamina_reduced;
        self.st.effect_source_card = card;
        self.st.non_lesson_source = eff.non_lesson_source;
        self.st.effect_stamina_reduced = false;

        let mut res = self.exec_effect(eff, card);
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
        if res.is_ok() {
            res = self.check_score_limit();
        }
        self.st.effect_source_card = prior_card;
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
            let hits = base + if self.st.effect_source_card != NONE8 {
                self.st.cards[self.st.effect_source_card as usize].lesson_hit_add as i32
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
        self.st.played_len as i32 - i32::from(self.st.playing != NONE8)
    }

    fn exec_effect(&mut self, e: FastEffect, card: u8) -> FR {
        let count = nz(e.count as i32, 1);
        let raw_count = e.count as i32;
        let turns = e.turns as i32;
        let card_cnt = nz(e.v1, e.count as i32).max(1);
        // Apply card-level grow deltas for root card effects
        let is_card_root = card != NONE8 && card == self.st.playing && self.st.active_enchant == NONE8;
        let fc = if is_card_root { self.st.cards[card as usize] } else { FastCard::default() };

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
                    for i in 0..self.st.n_enchants as usize {
                        let enc = &mut self.st.enchants[i];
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
                    let from_item = self.st.active_enchant != NONE8 && (self.st.enchants[self.st.active_enchant as usize].flags & ENC_FROM_ITEM) != 0;
                    if !from_item { self.st.aggressive_pending = true; }
                }
                Ok(())
            }
            EffectOp::ExamAggressiveReduce => self.add_aggressive(-e.v1),
            EffectOp::ExamCardPlayAggressive => {
                self.add_aggressive((e.v1 + fc.aggr_add as i32) * count)?;
                let ae = self.st.active_enchant;
                if ae == NONE8 || (self.st.enchants[ae as usize].flags & ENC_ENCORE) != 0 {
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
                self.register_enchant(e.enchant_idx, NONE8, self.st.using_drink, false, lim, 0, e.turns)
            }
            EffectOp::ExamStatusEnchantEncore => {
                if card != NONE8 {
                    self.st.cards[card as usize].flags |= CARD_ENCORE_REG;
                }
                self.register_enchant(e.enchant_idx, card, self.st.using_drink, true, count as i16, e.v1 as i8, e.turns)
            }
            EffectOp::ExamCardDraw => self.draw(card_cnt, false),
            EffectOp::ExamCardUpgrade => {
                if e.search_idx == NONE16 {
                    let hn = self.st.hand_len as usize;
                    for i in 0..hn {
                        let c = self.st.hand[i];
                        if self.can_temp_upgrade(c) {
                            let fi = self.st.cards[c as usize].form_idx as usize;
                            let nfi = self.fm().forms[fi].upgrade_form;
                            if nfi != NONE16 {
                                self.st.cards[c as usize].form_idx = nfi;
                                self.st.cards[c as usize].up += 1;
                            }
                            self.st.cards[c as usize].effect_levels = 1;
                            self.st.cards[c as usize].flags |= CARD_UPGRADED;
                            self.arm_card_growth_one(c)?;
                        }
                    }
                    Ok(())
                } else {
                    let mut picked = [0u8; MAX_CARDS];
                    let np = self.pick_cards(e.search_idx, 0, e, true, &mut picked)?;
                    for i in 0..np {
                        let c = picked[i];
                        let fi = self.st.cards[c as usize].form_idx as usize;
                        let nfi = self.fm().forms[fi].upgrade_form;
                        if nfi != NONE16 {
                            self.st.cards[c as usize].form_idx = nfi;
                            self.st.cards[c as usize].up += 1;
                        }
                        self.st.cards[c as usize].effect_levels = 1;
                        self.st.cards[c as usize].flags |= CARD_UPGRADED;
                        self.arm_card_growth_one(c)?;
                    }
                    Ok(())
                }
            }
            EffectOp::ExamCardMove => {
                if e.search_idx == NONE16 {
                    if self.st.playing != NONE8 {
                        let p = self.st.playing;
                        self.move_cards(&[p], e.move_pos, false)?;
                    }
                    return Ok(());
                }
                let explicit = nz(e.pick_max as i32, e.pick_min as i32);
                let cnt = if explicit > 0 { explicit } else { self.fm().searches[e.search_idx as usize].limit.max(0) as i32 };
                let mut picked = [0u8; MAX_CARDS];
                let np = self.pick_cards(e.search_idx, cnt, e, false, &mut picked)?;
                self.move_cards(&picked[..np], e.move_pos, true)
            }
            EffectOp::ExamCardShuffleDeckGrave => self.shuffle_grave_into_deck(),
            EffectOp::ExamCardShuffleDeckLost => self.shuffle_lost_into_deck(),
            EffectOp::ExamHandGraveCountCardDraw => {
                if e.v1 != 0 {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                let hn = self.st.hand_len as usize;
                let mut tmp = [0u8; 16];
                tmp[..hn].copy_from_slice(&self.st.hand[..hn]);
                self.st.hand_len = 0;
                self.move_cards(&tmp[..hn], MovePos::Grave, false)?;
                self.draw(hn as i32, false)
            }
            EffectOp::ExamAddGrowEffect => {
                let mut cands = [0u8; MAX_CARDS];
                let nc = self.pick_cards(e.search_idx, 0, e, false, &mut cands)?;
                let gs = e.grow_start as usize;
                let gl = e.grow_len as usize;
                for i in 0..nc {
                    let c = cands[i];
                    for k in 0..gl {
                        let gid = self.fm().grow_ids[gs + k];
                        if self.st.playing == c {
                            let pn = self.st.pending_grows_len as usize;
                            if pn >= self.st.pending_grows.len() {
                                self.st.unsupported = true;
                                return Err(FastErr::Unsupported);
                            }
                            self.st.pending_grows[pn] = (c, gid);
                            self.st.pending_grows_len = (pn + 1) as u8;
                        } else {
                            self.apply_grow_to_card(c, gid)?;
                        }
                    }
                }
                Ok(())
            }
            EffectOp::ExamForcePlayCardSearch | EffectOp::ExamForcePlayCardSearchWithCost => {
                let free = e.op == EffectOp::ExamForcePlayCardSearch;
                if free && e.v1 != 0 {
                    self.effect_set_stamina(self.st.stamina - e.v1);
                }
                let mut picked = [0u8; MAX_CARDS];
                let sr = self.fm().searches[e.search_idx as usize];
                let np = if sr.is_direct_pos {
                    if card != NONE8 && self.card_matches_search_form(card, e.search_idx)? {
                        picked[0] = card;
                        1
                    } else {
                        0
                    }
                } else {
                    if sr.is_self
                        && self.st.active_enchant != NONE8
                        && (self.st.enchants[self.st.active_enchant as usize].flags & ENC_ENCORE) != 0
                    {
                        return Ok(());
                    }
                    let cnt = if e.pick_is_all { 0 } else { 1 };
                    self.pick_cards(e.search_idx, cnt, e, false, &mut picked)?
                };
                let cmd_owned = self.st.in_play_card;
                let fl = (free as u8) | ((cmd_owned as u8) << 1);
                for i in 0..np {
                    let fn_len = self.st.force_play_len as usize;
                    if fn_len >= self.st.force_plays.len() {
                        self.st.unsupported = true;
                        return Err(FastErr::Unsupported);
                    }
                    self.st.force_plays[fn_len] = (picked[i], fl);
                    self.st.force_play_len = (fn_len + 1) as u8;
                }
                Ok(())
            }
            EffectOp::ExamEffectPerSearchCount => {
                if e.chain_len == 0 {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                let inner = self.fm().chain_effects[e.chain_start as usize];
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
                    if (self.st.enchants[self.st.active_enchant as usize].flags & ENC_FROM_ITEM) != 0 { 1 } else { 0 }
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
                    let sn = self.st.n_sched as usize;
                    if sn >= MAX_SCHED {
                        self.st.unsupported = true;
                        return Err(FastErr::Unsupported);
                    }
                    self.st.sched[sn] = FastSched {
                        at_turn: at,
                        phase,
                        src,
                        effect_idx: self.fm().chain_effects[cs + k],
                    };
                    self.st.n_sched = (sn + 1) as u8;
                }
                Ok(())
            }
            EffectOp::ExamChainEffect => {
                let cs = e.chain_start as usize;
                let cl = e.chain_len as usize;
                for k in 0..cl {
                    let ce = self.fm().chain_effects[cs + k];
                    self.apply_effect_idx(ce, card)?;
                }
                Ok(())
            }
            EffectOp::ExamCardCreateId => {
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
                let fi = self.fm().create_forms[e.create_start as usize];
                let up = self.fm().forms[fi as usize].upgrade_count;
                let mut created = [0u8; 16];
                let cn = (count as usize).min(16);
                for k in 0..cn {
                    let nc = self.st.n_cards as usize;
                    if nc >= MAX_CARDS {
                        self.st.unsupported = true;
                        return Err(FastErr::Unsupported);
                    }
                    self.st.cards[nc] = FastCard { form_idx: fi, up, ..FastCard::default() };
                    self.st.n_cards = (nc + 1) as u8;
                    self.arm_card_growth_one(nc as u8)?;
                    created[k] = nc as u8;
                }
                let dest = if e.move_pos == MovePos::Default { MovePos::DeckRandom } else { e.move_pos };
                self.move_cards(&created[..cn], dest, dest == MovePos::Hand)
            }
            EffectOp::ExamCardDuplicate | EffectOp::ExamCardCreateSearch => {
                self.create_copies_fast(e, card_cnt)
            }
            EffectOp::Unsupported => {
                self.st.unsupported = true;
                Err(FastErr::Unsupported)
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
            let mut picked = [0u8; MAX_CARDS];
            let np = self.pick_cards(eff.search_idx, count, eff, false, &mut picked)?;
            if np == 0 {
                return Ok(());
            }
            let mut created = [0u8; MAX_CARDS];
            for k in 0..np {
                let nc = self.st.n_cards as usize;
                if nc >= MAX_CARDS {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                let mut copy = self.st.cards[picked[k] as usize];
                copy.flags &= !CARD_HOLD_RELEASE;
                copy.move_used_turn = -1;
                self.st.cards[nc] = copy;
                self.st.n_cards = (nc + 1) as u8;
                if (copy.flags & CARD_HAS_SUPPORT) != 0 || copy.support_len > 0 {
                    self.revert_support_upgrades(nc as u8);
                }
                created[k] = nc as u8;
            }
            return self.move_cards(&created[..np], dest, dest == MovePos::Hand);
        }
        // Fresh pool (ProduceCardPool) creation (e.g. SSR random drink!)
        let plan = self.round.plan_code;
        if plan == 4 {
            self.st.unsupported = true;
            return Err(FastErr::Unsupported);
        }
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
        if forms.is_empty() {
            if eff.pick_is_select && self.st.strict_select_replay {
                self.record_select(Vec::new());
            }
            return Ok(());
        }
        let n = forms.len();
        let order_forms = |this: &mut Self, arr: &mut [u16], ord: SearchOrder| {
            match ord {
                SearchOrder::First => {}
                SearchOrder::Last => arr.reverse(),
                SearchOrder::Random => {
                    let mut keyed: Vec<(i32, usize, u16)> = arr
                        .iter()
                        .enumerate()
                        .map(|(i, &f)| (this.next_key() as i32, i, f))
                        .collect();
                    keyed.sort_unstable_by_key(|&(k, i, _)| (k, i));
                    for (dst, (_, _, f)) in arr.iter_mut().zip(keyed) {
                        *dst = f;
                    }
                }
            }
        };
        let take_n = if eff.pick_is_select && self.st.strict_select_replay {
            if sr.order == SearchOrder::Random {
                for _ in 0..n { self.next_key(); }
                order_forms(self, &mut forms, sr.order);
            } else {
                order_forms(self, &mut forms, sr.order);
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
            order_forms(self, &mut forms, sr.order);
            let desired = if count > 0 { count as usize } else { n };
            let lim = if sr.limit > 0 { sr.limit as usize } else { n };
            desired.min(lim).min(n)
        } else {
            if sr.order == SearchOrder::Random {
                for _ in 0..n { self.next_key(); }
            }
            order_forms(self, &mut forms, sr.order);
            let mut cur_n = n;
            if sr.limit > 0 && (sr.limit as usize) < cur_n {
                cur_n = sr.limit as usize;
                forms.truncate(cur_n);
            }
            let rmin = eff.pick_min as i32;
            let rmax = if eff.pick_max != 0 { eff.pick_max as i32 } else { rmin };
            let sampled = self
                .next_rand((rmax.wrapping_add(1).wrapping_sub(rmin)) as u32)
                .wrapping_add(rmin as u32) as usize;
            order_forms(self, &mut forms[..cur_n], SearchOrder::Random);
            cur_n.min(sampled)
        };
        if take_n == 0 {
            return Ok(());
        }
        if take_n > 16 {
            self.st.unsupported = true;
            return Err(FastErr::Unsupported);
        }
        let mut created = [0u8; 16];
        let cn = take_n;
        for k in 0..cn {
            let nc = self.st.n_cards as usize;
            if nc >= MAX_CARDS {
                self.st.unsupported = true;
                return Err(FastErr::Unsupported);
            }
            let fi = forms[k];
            let up = self.fm().forms[fi as usize].upgrade_count;
            self.st.cards[nc] = FastCard { form_idx: fi, up, ..FastCard::default() };
            self.st.n_cards = (nc + 1) as u8;
            self.arm_card_growth_one(nc as u8)?;
            created[k] = nc as u8;
        }
        self.move_cards(&created[..cn], dest, dest == MovePos::Hand)
    }

    fn pick_cards_hooked_select(&mut self, sidx: u16, count: i32, eff: FastEffect, upgrade_only: bool, out: &mut [u8; MAX_CARDS]) -> FR<usize> {
        let sr = self.fm().searches[sidx as usize];
        let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
        if sr.order == SearchOrder::Random && nc > 0 {
            for _ in 0..nc { self.next_key(); }
            self.order_cards(&mut out[..nc], sr.order);
        } else if nc > 0 {
            self.order_cards(&mut out[..nc], sr.order);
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
            out.copy_within(start..start + n_take, 0);
        }
        Ok(n_take)
    }

    fn pick_cards(&mut self, sidx: u16, count: i32, eff: FastEffect, upgrade_only: bool, out: &mut [u8; MAX_CARDS]) -> FR<usize> {
        if sidx == NONE16 { return Ok(0); }
        let sr = self.fm().searches[sidx as usize];
        if eff.op == EffectOp::ExamCardMove && eff.move_pos == MovePos::Hand && self.st.hand_len as i32 >= self.round.settings.hand_limit {
            let inc_hand = matches!(sr.pos, SearchPos::Hand | SearchPos::NotLost | SearchPos::DeckAll);
            if eff.pick_is_select && self.st.strict_select_replay {
                let before_rng = self.st.rng;
                let n_picked = self.pick_cards_hooked_select(sidx, count, eff, upgrade_only, out)?;
                if inc_hand
                    && out[..n_picked]
                        .iter()
                        .any(|c| self.st.hand[..self.st.hand_len as usize].contains(c))
                {
                    return Ok(n_picked);
                }
                self.st.rng = before_rng;
                if sr.order == SearchOrder::Random {
                    let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
                    for _ in 0..nc { self.next_key(); }
                }
                return Ok(0);
            }
            if !inc_hand && !eff.pick_is_select {
                if sr.order == SearchOrder::Random {
                    let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
                    for _ in 0..nc { self.next_key(); }
                }
                return Ok(0);
            }
        }
        if eff.pick_is_select && self.st.strict_select_replay {
            return self.pick_cards_hooked_select(sidx, count, eff, upgrade_only, out);
        }
        let mut take = count;
        if eff.pick_shortage {
            let found = self.search_count_idx(eff.pick_ref_search)?;
            let max = (nz(eff.pick_max as i32, eff.pick_min as i32) - found).max(0);
            if max <= 0 {
                if sr.order == SearchOrder::Random {
                    let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
                    for _ in 0..nc { self.next_key(); }
                }
                return Ok(0);
            }
            take = max;
        }
        let nc = self.collect_search_candidates(sidx, upgrade_only, out)?;
        if nc == 0 { return Ok(0); }
        if !eff.pick_is_random {
            if sr.order == SearchOrder::Random {
                for _ in 0..nc { self.next_key(); }
            }
            self.order_cards(&mut out[..nc], sr.order);
            let desired = if take > 0 { take as usize } else { nc };
            let lim = if sr.limit > 0 { sr.limit as usize } else { nc };
            let n_take = desired.min(lim).min(nc);
            if eff.pick_is_select
                && matches!(sr.pos, SearchPos::Hand | SearchPos::HandGrave | SearchPos::DeckHand)
                && eff.move_pos != MovePos::Hand
                && n_take < nc
            {
                let start = nc - n_take;
                out.copy_within(start..nc, 0);
            }
            return Ok(n_take);
        }
        // pickRangeType == Random (exact match with pools.rs:1022-1061)
        let mut n = nc;
        if sr.order == SearchOrder::Random {
            for _ in 0..n { self.next_key(); }
        }
        self.order_cards(&mut out[..n], sr.order);
        if sr.limit > 0 && (sr.limit as usize) < n {
            n = sr.limit as usize;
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
        self.order_cards(&mut out[..n], SearchOrder::Random);
        let take_n = n.min(sampled);
        if take_n > 1 {
            // Sort by pile index descending (matching pools.rs:1048-1061)
            let mut ranked = [(0usize, 0u8); MAX_CARDS];
            for k in 0..take_n {
                let c = out[k];
                let mut rank = k;
                if let Some(p) = self.st.hold[..self.st.hold_len as usize].iter().rposition(|&x| x == c) { rank = p; }
                else if let Some(p) = self.st.lost[..self.st.lost_len as usize].iter().rposition(|&x| x == c) { rank = p; }
                else if let Some(p) = self.st.grave[..self.st.grave_len as usize].iter().rposition(|&x| x == c) { rank = p; }
                else if let Some(p) = self.st.deck[..self.st.deck_len as usize].iter().rposition(|&x| x == c) { rank = p; }
                else if let Some(p) = self.st.hand[..self.st.hand_len as usize].iter().rposition(|&x| x == c) { rank = p; }
                ranked[k] = (rank, c);
            }
            ranked[..take_n].sort_by_key(|&(r, _)| r);
            for k in 0..take_n { out[k] = ranked[k].1; }
        }
        Ok(take_n)
    }

    // ------------------------------------------------------------------
    // Top-level step(): play card / use drink / end turn
    // ------------------------------------------------------------------
    pub fn step(&mut self, action: i32) -> FR {
        match action {
            -1 => self.end_turn(false, true),
            i if i >= 0 => self.play_card(i as usize, false, false),
            i => {
                let slot = (-2 - i) as usize;
                self.use_drink(slot)
            }
        }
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

    fn use_drink(&mut self, slot: usize) -> FR {
        if self.is_finished() || slot >= self.st.n_drinks as usize || self.st.drinks[slot].uses <= 0 {
            return Err(FastErr::Illegal);
        }
        self.st.drinks[slot].uses -= 1;
        let prev_def = self.st.defer_score_limit;
        self.st.defer_score_limit = true;
        self.st.using_drink = true;
        let (start, len) = self.round.drink_spans[slot];
        let mut res = Ok(());
        for k in 0..len as usize {
            let eidx = self.fm().drink_effect_ids[start as usize + k];
            if let Err(e) = self.apply_effect_idx(eidx, NONE8) {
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

    fn play_card(&mut self, index: usize, free: bool, forced: bool) -> FR {
        if self.is_finished() || index >= self.st.hand_len as usize {
            return Err(FastErr::Illegal);
        }
        let card = self.st.hand[index];
        let interactive = !forced;
        if interactive && self.is_play_restricted(card)? {
            return Err(FastErr::Illegal);
        }
        if interactive && self.st.play_count >= self.playable_this_turn() {
            return Err(FastErr::Illegal);
        }
        let (stats, req) = if free {
            (FastCosts::default(), 0)
        } else {
            self.card_stats(card)?
        };
        if !self.can_pay(&stats, if forced { 0 } else { req }) {
            return Err(FastErr::Illegal);
        }
        let fc = self.st.cards[card as usize];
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

        match cmd_res {
            Ok(()) | Err(FastErr::ScoreLimit) => {}
            Err(e) => {
                if top_level { self.st.in_play_card = false; }
                return Err(e);
            }
        }
        if top_level {
            // Drain all force plays queued by this play command (matching turn.rs:454)
            self.drain_force_plays(true)?;
            self.st.in_play_card = false;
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

    fn play_command(&mut self, card: u8, stats: &FastCosts, free: bool, forced: bool, usable: bool, gate: &FastGate, saved_limit: bool) -> FR {
        if stats.fixed_by != NONE8 && !free {
            self.st.layers[stats.fixed_by as usize].used += 1;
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
        let hn = self.st.hand_len as usize;
        if let Some(pos) = self.st.hand[..hn].iter().position(|&c| c == card) {
            self.st.hand.copy_within(pos + 1..hn, pos);
            self.st.hand_len = (hn - 1) as u8;
        }
        self.st.play_count += 1;
        self.st.played_len += 1;
        self.st.playing = card;

        let mut consume_q = [0u8; MAX_ENCHANTS];
        let mut consume_qn = 0usize;
        if stats.pays_buff() && self.st.phase_masks[PhaseKind::ExamBuffConsume as usize] != 0 {
            let mut cevt = evt;
            cevt.has_gate = true;
            cevt.gate = self.capture_gate();
            cevt.queue = true;
            self.st.phase_queue_len = 0;
            self.fire_phase(PhaseKind::ExamBuffConsume, cevt)?;
            consume_qn = self.st.phase_queue_len as usize;
            consume_q[..consume_qn].copy_from_slice(&self.st.phase_queue[..consume_qn]);
            self.st.phase_queue_len = 0;
        }

        // Fire ExamCardPlay + ExamPlayTurnCountInterval + ExamPlayCountInterval with pre-payment gate!
        if (self.st.phase_masks[PhaseKind::ExamCardPlay as usize]
            | self.st.phase_masks[PhaseKind::ExamPlayTurnCountInterval as usize]
            | self.st.phase_masks[PhaseKind::ExamPlayCountInterval as usize]) != 0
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

        if usable {
            let repeats = self.take_effect_play_count_buff(card)?;
            let fc = self.st.cards[card as usize];
            let form = self.fm().forms[fc.form_idx as usize];
            if (fc.flags & CARD_HAS_CUSTOM_PLAYS) == 0 {
                let s = form.plays_start as usize;
                let n_links = form.plays_len as usize;
                for _ in 0..repeats {
                    for k in 0..n_links {
                        let link = self.fm().play_links[s + k];
                        if self.fm().effects[link.effect_idx as usize].op == EffectOp::ExamStatusEnchantEncore
                            && (self.st.cards[card as usize].flags & CARD_ENCORE_REG) != 0
                        {
                            continue;
                        }
                        if link.trigger_idx != NONE16 && !self.check_trigger_idx(link.trigger_idx, Some(gate))? {
                            continue;
                        }
                        self.apply_effect_idx(link.effect_idx, card)?;
                    }
                }
            } else {
                let mut links = [FastPlayLink { effect_idx: NONE16, trigger_idx: NONE16 }; 12];
                let s = form.plays_start as usize;
                let mut n_links = (form.plays_len as usize).min(12);
                links[..n_links].copy_from_slice(&self.fm().play_links[s..s + n_links]);
                let cs = fc.custom_plays_start as usize;
                let cl = fc.custom_plays_len as usize;
                let rules = &self.round.custom_play_rules[cs..cs + cl];
                for k in 0..n_links {
                    let cur = &mut links[k];
                    for r in rules {
                        if r.kind == 1 && cur.effect_idx == r.target_idx {
                            cur.effect_idx = r.effect_idx;
                        } else if r.kind == 2 && (r.target_idx == NONE16 || cur.trigger_idx == r.target_idx) {
                            cur.trigger_idx = r.trigger_idx;
                        }
                    }
                }
                for r in rules {
                    if r.kind == 0 && n_links < 12 {
                        links[n_links] = FastPlayLink { effect_idx: r.effect_idx, trigger_idx: r.trigger_idx };
                        n_links += 1;
                    }
                }
                for _ in 0..repeats {
                    for k in 0..n_links {
                        let link = links[k];
                        if self.fm().effects[link.effect_idx as usize].op == EffectOp::ExamStatusEnchantEncore
                            && (self.st.cards[card as usize].flags & CARD_ENCORE_REG) != 0
                        {
                            continue;
                        }
                        if link.trigger_idx != NONE16 && !self.check_trigger_idx(link.trigger_idx, Some(gate))? {
                            continue;
                        }
                        self.apply_effect_idx(link.effect_idx, card)?;
                    }
                }
            }
            self.st.defer_score_limit = saved_limit || consume_qn > 0;
            self.check_score_limit()?;
            if self.st.pending_conc != i32::MIN {
                self.st.concentration = self.st.pending_conc.max(0);
                self.st.pending_conc = i32::MIN;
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
        self.st.defer_score_limit = saved_limit || consume_qn > 0;
        self.st.deferred_aggressive = 0;

        // Fire card-sourced ExamCardPlayAfter
        let mut after_card_evt = evt;
        after_card_evt.from_card = 1;
        self.fire_phase(PhaseKind::ExamCardPlayAfter, after_card_evt)?;

        // Queue ExamPlayCountIntervalAfter
        let mut after_int_q = [0u8; MAX_ENCHANTS];
        let mut after_int_n = 0usize;
        if self.st.phase_masks[PhaseKind::ExamPlayCountIntervalAfter as usize] != 0 {
            let mut aevt = evt;
            aevt.has_gate = true;
            aevt.gate = *gate;
            aevt.queue = true;
            self.st.phase_queue_len = 0;
            self.tick_phase(PhaseKind::ExamPlayCountIntervalAfter, aevt)?;
            after_int_n = self.st.phase_queue_len as usize;
            after_int_q[..after_int_n].copy_from_slice(&self.st.phase_queue[..after_int_n]);
            self.st.phase_queue_len = 0;
        }

        // Save played form before move_cards reverts temporary support upgrades
        let played_form = self.st.cards[card as usize].form_idx;
        // Move played card if not already moved by its own effects
        if !self.card_in_any_pile(card) {
            let fc = self.st.cards[card as usize];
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
        self.st.playing = NONE8;
        if self.st.pending_grows_len > 0 {
            let pn = self.st.pending_grows_len as usize;
            let mut tmp = [(0u8, 0u16); 16];
            tmp[..pn].copy_from_slice(&self.st.pending_grows[..pn]);
            self.st.pending_grows_len = 0;
            for k in 0..pn {
                self.apply_grow_to_card(tmp[k].0, tmp[k].1)?;
            }
        }
        if !forced && !free {
            if self.st.playable_add > 0 {
                self.st.playable_add -= 1;
            } else {
                self.st.base_plays_spent += 1;
            }
        }
        self.st.last_played_card = card;
        self.st.resolving_play_triggers = true;
        let after_res = (|| -> FR {
            if self.st.force_play_len == 0 {
                let dn = self.st.deferred_after_len as usize;
                if dn > 0 {
                    let mut tmp = [(0u8, NONE16); 16];
                    tmp[..dn].copy_from_slice(&self.st.deferred_after[..dn]);
                    self.st.deferred_after_len = 0;
                    for k in 0..dn {
                        self.fire_noncard_after(tmp[k].0, tmp[k].1)?;
                    }
                }
                self.fire_noncard_after(card, played_form)?;
            } else {
                let dn = self.st.deferred_after_len as usize;
                if dn >= self.st.deferred_after.len() {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                self.st.deferred_after[dn] = (card, played_form);
                self.st.deferred_after_len = (dn + 1) as u8;
            }
            if consume_qn > 0 {
                self.activate_batch(&consume_q[..consume_qn], true)?;
            }
            Ok(())
        })();
        self.st.resolving_play_triggers = false;
        after_res?;
        if after_int_n > 0 {
            self.activate_batch(&after_int_q[..after_int_n], false)?;
        }
        self.st.defer_score_limit = saved_limit;
        self.check_score_limit()
    }

    fn take_effect_play_count_buff(&mut self, card: u8) -> FR<i32> {
        if !self.has_layer(StatusKind::effectPlayCountBuff) {
            return Ok(1);
        }
        let ku = StatusKind::effectPlayCountBuff as u8;
        for i in 0..self.st.n_layers as usize {
            let l = self.st.layers[i];
            if l.kind != ku || ((l.flags & LAYER_USES_TRUTHY) != 0 && l.used >= l.uses) {
                continue;
            }
            if l.search_idx == NONE16 || self.card_in_search(card, l.search_idx)? {
                let repeats = 1 + l.value.max(0);
                self.st.layers[i].used += 1;
                if (self.st.layers[i].flags & LAYER_USES_TRUTHY) != 0
                    && self.st.layers[i].used >= self.st.layers[i].uses
                {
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
                    self.recompute_layer_mask();
                }
                return Ok(repeats);
            }
        }
        Ok(1)
    }

    fn fire_noncard_after(&mut self, card: u8, played_form: u16) -> FR {
        let mut evt = EVT_NONE;
        evt.card = card;
        evt.search_form = played_form;
        evt.from_card = 0;
        self.fire_phase(PhaseKind::ExamCardPlayAfter, evt)
    }

    fn drain_force_plays(&mut self, force_in_play: bool) -> FR {
        if !force_in_play && self.st.in_play_card {
            return Ok(());
        }
        while !self.is_finished() && self.st.force_play_len > 0 {
            let (c, fl) = self.st.force_plays[0];
            let n = self.st.force_play_len as usize;
            self.st.force_plays.copy_within(1..n, 0);
            self.st.force_play_len = (n - 1) as u8;
            let free = (fl & 1) != 0;
            // Ensure card is in hand for forced play
            let hpos = if let Some(p) = self.st.hand[..self.st.hand_len as usize].iter().position(|&x| x == c) {
                p
            } else {
                self.remove_from_all_piles(c);
                let hn = self.st.hand_len as usize;
                if hn < 16 {
                    self.st.hand[hn] = c;
                    self.st.hand_len = (hn + 1) as u8;
                    hn
                } else {
                    continue;
                }
            };
            let prior_ae = self.st.active_enchant;
            self.st.active_enchant = NONE8;
            let r = self.play_card(hpos, free, true);
            self.st.active_enchant = prior_ae;
            let _ = r?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Turn Boundary (end_turn + start_turn)
    // ------------------------------------------------------------------
    fn end_turn(&mut self, automatic: bool, explicit_manual: bool) -> FR {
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
        if self.st.n_sched == 0 {
            return Ok(());
        }
        let turn = self.st.turn as i16;
        let mut due = [FastSched::default(); MAX_SCHED];
        let mut dn = 0usize;
        let mut w = 0usize;
        for r in 0..self.st.n_sched as usize {
            let sc = self.st.sched[r];
            if sc.phase == phase && sc.at_turn <= turn {
                due[dn] = sc;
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
            self.st.scheduled_src = due[k].src;
            if let Err(e) = self.apply_effect_idx(due[k].effect_idx, NONE8) {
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
        let c = self.st.last_played_card;
        if c == NONE8 {
            return false;
        }
        let fi = self.st.cards[c as usize].form_idx as usize;
        (self.fm().forms[fi].flags & flag) != 0
    }

    fn gimmick_condition(&self, i: usize, g: &FastGimmick) -> bool {
        let uses = if self.st.gimmick_uses[i] >= 0 {
            Some(self.st.gimmick_uses[i] as i32)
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
                for j in 0..self.st.n_layers as usize {
                    let k: StatusKind = unsafe { std::mem::transmute(self.st.layers[j].kind) };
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
        let ng = self.round.n_gimmicks as usize;
        for i in 0..ng {
            let g = self.round.gimmicks[i];
            if (g.flags & GIM_REARM_PER_TURN) != 0 {
                self.st.gimmick_uses[i] = if g.max_uses >= 0 { g.max_uses as i8 } else { -1 };
            }
        }
    }

    fn execute_gimmick_hook(&mut self, i: usize, g: FastGimmick, phase: u8, passive_depth: u8) -> FR {
        let uses = if self.st.gimmick_uses[i] >= 0 {
            Some(self.st.gimmick_uses[i] as i32)
        } else if g.max_uses >= 0 {
            Some(g.max_uses as i32)
        } else {
            None
        };
        if let Some(left) = uses {
            if left <= 0 {
                return Ok(());
            }
            self.st.gimmick_uses[i] = (left - 1) as i8;
        }
        let a_start = g.actions_start as usize;
        let a_len = g.actions_len as usize;
        for k in 0..a_len {
            let act = self.round.gimmick_actions[a_start + k];
            let v = act.value;
            match act.op {
                0 => self.apply_effect_idx(act.effect_idx, NONE8)?,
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
                            && (self.st.enchants[self.st.active_enchant as usize].flags & ENC_FROM_ITEM) != 0;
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

    fn apply_turn_gimmicks_inner(&mut self, phase: u8, pre_gates: Option<&[i8; 16]>, passive_depth: u8) -> FR {
        let ng = self.round.n_gimmicks as usize;
        if ng == 0 { return Ok(()); }
        let t = self.st.turn as i16;
        for i in 0..ng {
            let g = self.round.gimmicks[i];
            if g.phase != phase || g.turn_start > t { continue; }
            let once = (g.flags & GIM_ONCE) != 0;
            let every = (g.flags & GIM_EVERY) != 0;
            let per_turn = (g.flags & GIM_PER_TURN) != 0;
            if (once && (self.st.gimmick_done & (1u16 << i)) != 0)
                || (!once && !every && g.turn_start != t)
                || (per_turn && (self.st.gimmick_turn_fired & (1u16 << i)) != 0)
            {
                continue;
            }
            let cond_ok = match pre_gates.and_then(|pg| (pg[i] >= 0).then_some(pg[i] != 0)) {
                Some(b) => b,
                None => self.gimmick_condition(i, &g),
            };
            if !cond_ok { continue; }
            self.st.gimmick_done |= 1u16 << i;
            if per_turn {
                self.st.gimmick_turn_fired |= 1u16 << i;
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
        let hn = self.st.hand_len as usize;
        if hn > 0 {
            let mut tmp = [0u8; 16];
            tmp[..hn].copy_from_slice(&self.st.hand[..hn]);
            self.st.hand_len = 0;
            self.move_cards(&tmp[..hn], MovePos::Grave, false)?;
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
            let mut gates = [-1i8; 16];
            let ng = self.round.n_gimmicks as usize;
            for i in 0..ng {
                let g = self.round.gimmicks[i];
                if g.phase == 0 && ((g.flags & (GIM_HAS_COND | GIM_PASSIVE)) != 0 || g.max_uses >= 0 || g.attr != 0) {
                    gates[i] = i8::from(self.gimmick_condition(i, &g));
                }
            }
            if full {
                self.fire_phase(PhaseKind::ExamStanceChangeFromFullPower, EVT_NONE)?;
            }
            self.apply_turn_gimmicks_inner(0, Some(&gates), 0)?;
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
        self.st.phase_queue_len = 0;
        self.fire_phase(PhaseKind::ExamTurnTimer, qevt)?;
        let mut timers = [0u8; MAX_ENCHANTS];
        let tn = self.st.phase_queue_len as usize;
        timers[..tn].copy_from_slice(&self.st.phase_queue[..tn]);
        self.st.phase_queue_len = 0;

        self.fire_phase(PhaseKind::ExamTurnInterval, qevt)?;
        let mut intervals = [0u8; MAX_ENCHANTS];
        let in_n = self.st.phase_queue_len as usize;
        intervals[..in_n].copy_from_slice(&self.st.phase_queue[..in_n]);
        self.st.phase_queue_len = 0;

        let prev_def = self.st.defer_score_limit;
        self.st.defer_score_limit = true;
        self.st.in_turn_start_seq = true;
        let draw_res = (|| -> FR {
            if !self.round.no_draw {
                let cnt = (self.st.draw_per_turn - self.layer_val(StatusKind::drawDown)).max(0);
                self.draw(cnt, true)?;
            }
            if release && self.st.hold_len > 0 {
                let hln = self.st.hold_len as usize;
                let hn = self.st.hand_len as usize;
                if hn + hln > self.st.hand.len() {
                    self.st.unsupported = true;
                    return Err(FastErr::Unsupported);
                }
                let mut held = [0u8; 16];
                held[..hln].copy_from_slice(&self.st.hold[..hln]);
                self.st.hold_len = 0;
                self.st.hand[hn..hn + hln].copy_from_slice(&held[..hln]);
                self.st.hand_len = (hn + hln) as u8;
                for k in 0..hln {
                    self.apply_card_move_trigger(held[k], crate::master::MOVE_TRIG_HAND, true)?;
                }
                if self.round.n_supports > 0 {
                    self.check_support_upgrades(&held[..hln])?;
                }
            }
            let pn = self.st.pending_arrivals_len as usize;
            if pn > 0 {
                let mut arr = [0u8; 16];
                arr[..pn].copy_from_slice(&self.st.pending_arrivals[..pn]);
                self.st.pending_arrivals_len = 0;
                for k in 0..pn {
                    self.apply_card_move_trigger(arr[k], crate::master::MOVE_TRIG_HAND, false)?;
                }
            }
            self.st.phase_queue_len = 0;
            self.tick_phase(PhaseKind::StartPlay, qevt)?;
            let sn = self.st.phase_queue_len as usize;
            let mut starts = [0u8; MAX_ENCHANTS];
            starts[..sn].copy_from_slice(&self.st.phase_queue[..sn]);
            self.st.phase_queue_len = 0;
            if sn > 0 { self.activate_batch(&starts[..sn], false)?; }
            if tn > 0 { self.activate_batch(&timers[..tn], true)?; }
            self.fire_scheduled(0)?;
            if in_n > 0 { self.activate_batch(&intervals[..in_n], true)?; }
            Ok(())
        })();
        self.st.in_turn_start_seq = false;
        self.st.defer_score_limit = prev_def;
        draw_res?;
        self.drain_force_plays(false)?;
        self.st.turn_start_limit_turn = -1;
        self.check_score_limit()
    }

    #[inline(always)]
    pub(crate) fn has_effect_play_count_buff(&self) -> bool {
        self.has_layer(StatusKind::effectPlayCountBuff)
    }

    #[inline]
    pub fn legal_actions(&mut self, out: &mut [i32; 28], filter: Option<&[i32]>) -> (usize, bool) {
        let mut n = 0usize;
        let mut has_card = false;
        let hn = self.st.hand_len as usize;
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
                    if slot < self.st.n_drinks as usize && self.st.drinks[slot].uses > 0 {
                        out[n] = a;
                        n += 1;
                    }
                }
            }
            return (n, has_card);
        }
        for i in 0..hn {
            if self.can_play_card(i) {
                has_card = true;
                out[n] = i as i32;
                n += 1;
            }
        }
        for i in 0..self.st.n_drinks as usize {
            if self.st.drinks[i].uses > 0 {
                out[n] = -2 - i as i32;
                n += 1;
            }
        }
        out[n] = -1;
        n += 1;
        (n, has_card)
    }
}
