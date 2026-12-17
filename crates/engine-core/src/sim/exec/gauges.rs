use super::*;
use crate::sim::master::*;
use crate::sim::observer::SimObserver;
use crate::sim::select::SelectDriver;
use crate::sim::state::*;
use crate::status::Kind as StatusKind;

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
    // ------------------------------------------------------------------
    // Layer / Status fast queries (O(1) bitmask skip + cold overflow!)
    // ------------------------------------------------------------------
    #[inline(always)]
    pub(super) fn has_layer(&self, k: StatusKind) -> bool {
        (self.st.layer_mask & k.bit()) != 0
    }

    #[inline(always)]
    pub(super) fn layer_val(&self, k: StatusKind) -> i32 {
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
    pub(super) fn layer_val_ov(&self, ku: u8) -> i32 {
        let mut sum = 0i32;
        for l in &self.overflow.as_deref().unwrap().extra_layers {
            if l.kind == ku {
                sum += l.value;
            }
        }
        sum
    }

    #[inline(always)]
    pub(super) fn layer_turns(&self, k: StatusKind) -> i32 {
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
    pub(super) fn layer_turns_ov(&self, ku: u8) -> i32 {
        let mut sum = 0i32;
        for l in &self.overflow.as_deref().unwrap().extra_layers {
            if l.kind == ku {
                sum += l.turns as i32;
            }
        }
        sum
    }

    #[inline(always)]
    pub(super) fn layer_mult(&self, k: StatusKind, live: bool) -> f32 {
        if (self.st.layer_mask & k.bit()) == 0 {
            return 1.0;
        }
        let ku = k as u8;
        if k == StatusKind::lessonBuffMultiple && self.round.hosted_audition {
            // Grouping inferred from hosted replays. Keep the newest live
            // row with 1.0 and subtotal the older rows separately, in f32.
            // Flattening either group changes the ceil at integer boundaries
            // (140 x [55%, 10%] or 44 x [20%, 10%, 20%]).
            let (mut older, mut newest) = (0.0f32, 0.0f32);
            for i in 0..self.layer_count() {
                let l = self.layer_ref(i);
                if l.kind == ku && (!live || l.turns > 0) {
                    older += newest;
                    newest = p(l.value);
                }
            }
            return (1.0 + newest) + older;
        }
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
    pub(super) fn layer_mult_ov(&self, ku: u8, live: bool) -> f32 {
        let mut m = 0.0f32;
        for l in &self.overflow.as_deref().unwrap().extra_layers {
            if l.kind == ku && (!live || l.turns > 0) {
                m += l.value as f32 / 1000.0;
            }
        }
        m
    }

    #[inline(always)]
    pub(super) fn playable_this_turn(&self) -> i32 {
        self.st.play_count
            + (self.st.play_per_turn - self.st.base_plays_spent).max(0)
            + self.st.playable_add as i32
    }

    #[inline(always)]
    pub(super) fn hand_slots(&self) -> usize {
        (self.round.settings.hand_limit - self.hand_len() as i32).max(0) as usize
    }

    pub(crate) fn push_layer(&mut self, layer: FastLayer) -> FR {
        if O::ENABLED && self.observer.wire_statuses().is_some() {
            let item = self.is_item_grant_now() && layer.flags & LAYER_TICK_ON_GRANT != 0;
            let early = self.start_grant();
            self.observer.wire_statuses().unwrap().add_layer(layer, &self.master, item, early);
        }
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
    pub(super) fn start_grant(&self) -> bool {
        (self.st.in_turn_boundary && !self.st.in_turn_end)
            || self.st.in_turn_start
            || self.st.turn_start_stance_trans
    }

    #[inline(always)]
    pub(super) fn write_scalar(&mut self, k: StatusKind, value: i32) {
        match k {
            StatusKind::review => self.st.review = value,
            StatusKind::concentration => self.st.concentration = value,
            StatusKind::enthusiastic => self.st.aggressive = value,
            _ => unreachable!("not a scalar counter"),
        }
        if O::ENABLED {
            let grant = self.st.turn - i32::from(self.start_grant());
            if let Some(rows) = self.observer.wire_statuses() { rows.counter(k, value, grant); }
        }
    }

    /// Stable compaction also keeps the overflow suffix contiguous with the
    /// inline prefix. Report logical layer removals, not physical array shifts.
    #[inline]
    pub(super) fn retain_layers(&mut self, mut keep: impl FnMut(&mut FastLayer) -> bool) {
        let mut w = 0;
        let mut mask = 0;
        for r in 0..self.st.n_layers as usize {
            let mut l = self.st.layers[r];
            if keep(&mut l) {
                mask |= 1u64 << l.kind;
                self.st.layers[w] = l;
                w += 1;
            } else if let Some(rows) = self.observer.wire_statuses() {
                rows.remove_layer(w);
            }
        }
        if let Some(ov) = self.overflow.as_deref_mut() {
            let mut i = w;
            ov.extra_layers.retain_mut(|l| {
                if keep(l) {
                    mask |= 1u64 << l.kind;
                    i += 1;
                    true
                } else {
                    if let Some(rows) = self.observer.wire_statuses() { rows.remove_layer(i); }
                    false
                }
            });
            let fill = (MAX_LAYERS - w).min(ov.extra_layers.len());
            if fill != 0 {
                self.st.layers[w..w + fill].copy_from_slice(&ov.extra_layers[..fill]);
                ov.extra_layers.drain(..fill);
                w += fill;
            }
        }
        self.st.n_layers = w as u8;
        self.st.layer_mask = mask;
    }

    pub(super) fn reduce_layer_turns(&mut self, k: StatusKind, amount: i32) {
        let mut left = amount.max(0);
        if left <= 0 || !self.has_layer(k) {
            return;
        }
        let ku = k as u8;
        if let Some(ov) = self.overflow.as_deref_mut() {
            for l in ov.extra_layers.iter_mut().rev() {
                if left <= 0 { break; }
                if l.kind == ku {
                    let take = left.min(l.turns as i32);
                    l.turns -= take as i16;
                    left -= take;
                }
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
        self.retain_layers(|l| l.turns > 0);
    }

    pub(super) fn set_layer_turns(&mut self, k: StatusKind, turns: i32) {
        if !self.has_layer(k) {
            return;
        }
        let ku = k as u8;
        if turns <= 0 {
            self.retain_layers(|l| l.kind != ku);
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

    pub(super) fn try_block_debuff(&mut self) -> bool {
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
                        self.remove_layer_at(i);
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
                            self.remove_layer_at(self.st.n_layers as usize + i);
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

    fn remove_layer_at(&mut self, index: usize) {
        let mut i = 0;
        self.retain_layers(|_| {
            let keep = i != index;
            i += 1;
            keep
        });
    }

    pub(super) fn recover_debuffs(&mut self, amount: i32) {
        if amount <= 0 { return; }
        let debuff = |l: &FastLayer| StatusKind::from_u8(l.kind).unwrap().is_debuff();
        let first = (0..self.layer_count()).rev().filter(|&i| debuff(self.layer_ref(i)))
            .take(amount as usize).last();
        if let Some(first) = first {
            let mut i = 0;
            self.retain_layers(|l| {
                let keep = i < first || !debuff(l);
                i += 1;
                keep
            });
        }
    }

    #[inline]
    pub(super) fn metamorphose_buff_add(&self) -> i32 {
        if self.has_layer(StatusKind::metamorphoseBefore) {
            self.round.settings.metamorphose_before_buff_value_add
        } else if self.has_layer(StatusKind::metamorphoseAfter) {
            -self.round.settings.metamorphose_after_buff_value_reduce
        } else {
            0
        }
    }

    pub(super) fn is_item_grant_now(&self) -> bool {
        if self.st.using_drink || self.st.in_turn_end {
            return false;
        }
        if self.st.scheduled_src == 1 {
            return true;
        }
        let ae = self.st.active_enchant;
        ae != NONE16
            && (self.enchant_ref(ae as usize).flags & ENC_FROM_ITEM) != 0
            && self.playing_card() == NONE16
            && !self.st.resolving_play_triggers
            && !self.st.in_play_card
    }

    pub(super) fn add_playable_value(&mut self, mut add: i32, turn_start_grant: bool) {
        if add == 0 {
            return;
        }
        if O::ENABLED && self.observer.wire_enabled() {
            O::log_playable_value(self, add);
        }
        if add > 0 && self.st.base_plays_spent >= self.st.play_per_turn {
            self.st.base_plays_spent = (self.st.base_plays_spent - 1).max(0);
            add -= 1;
        }
        if add == 0 {
            return;
        }
        let early = self.st.turn_start_stance_trans || self.st.in_turn_start ||
            self.st.in_turn_start_seq || self.st.in_turn_boundary || turn_start_grant;
        if let Some(rows) = self.observer.wire_statuses() { rows.add_playable(add, self.st.turn, early); }
        if self.st.playable_add > 0 {
            self.st.playable_add += add as i16;
            return;
        }
        self.st.playable_add = add as i16;
        self.st.playable_add_grant = self.st.turn as i16;
        self.st.playable_add_tick = early;
    }

    pub(super) fn apply_status(&mut self, kind: StatusKind, val_in: i32, turns_in: i32, fallback_val: i32, fallback_turn: i16, uses: i16, search_idx: u16) -> FR {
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
            | StatusKind::panic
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
                    // A countdown can make two previously distinct layers
                    // expire at the same time. The hosted concentration
                    // increment goes into the first such row in the UI.
                    let first = kind == StatusKind::lessonBuffMultiple && self.round.hosted_audition;
                    let count = self.layer_count();
                    for offset in 0..count {
                        let i = if first { offset } else { count - 1 - offset };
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

    pub(super) fn tick_statuses(&mut self) {
        let turn = self.st.turn as i16;
        if self.st.playable_add > 0 && (self.st.playable_add_tick || self.st.playable_add_grant != turn) {
            self.st.playable_add = 0;
        }
        if let Some(rows) = self.observer.wire_statuses() { rows.tick(self.st.turn); }
        self.retain_layers(|l| {
            if (l.flags & LAYER_TICK_ON_GRANT) != 0 || l.grant_turn != turn {
                l.turns -= 1;
            }
            if l.kind == StatusKind::metamorphoseBefore as u8 && l.turns <= 0 {
                l.kind = StatusKind::metamorphoseAfter as u8;
                l.turns = 999;
            }
            l.turns > 0
        });
    }

    pub(super) fn extend_layer_turns(&mut self, kind: StatusKind, add: i32) {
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
    pub(super) fn record_select(&mut self, picks: impl Iterator<Item = usize>) {
        if !self.select_rec.is_null() {
            unsafe { (*self.select_rec).push(picks.collect()); }
        }
    }

    // ------------------------------------------------------------------
    // Gauges & Scoring
    // ------------------------------------------------------------------
    #[inline]
    pub(super) fn lesson_buff_mult(&self) -> f32 {
        self.layer_mult(StatusKind::lessonBuffMultiple, true)
    }

    #[inline]
    pub(super) fn stance_base_permil(&self) -> i32 {
        super::stance_base_permil(&self.round.settings, self.st.stance_ty.into(), self.st.stance_step.into())
    }

    #[inline]
    pub(super) fn stance_additive(&self) -> i32 {
        match self.st.stance_ty {
            1 => self.layer_val(StatusKind::concentrationLessonAdditive),
            3 => self.layer_val(StatusKind::fullPowerLessonAdditive),
            _ => 0,
        }
    }

    pub(super) fn calc_add_param(&self, v: i32, opts: ParamOpts) -> i32 {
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
        let src = self.effect_source();
        let value_add = if src != NONE16 && src == self.playing_card() && !self.st.non_lesson_source {
            let card = self.card_ref(src);
            i32::from(card.lesson_val_add) + i32::from(card.granted_lesson_value)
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
        let conc_val = if self.st.concentration == 0 || !self.has_layer(StatusKind::lessonBuffMultiple) {
            self.st.concentration as i64
        } else {
            ceil_f32(self.st.concentration as f32 * self.lesson_buff_mult()) as i64
        };
        let base = (conc_val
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
        let down_guard = if self.has_layer(StatusKind::lessonMultipleDown) {
            (1.0 - p(self.layer_val(StatusKind::lessonMultipleDown))).max(0.0)
        } else {
            1.0
        };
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

    pub(super) fn add_score(&mut self, amount: i32) -> FR {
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
        const REV_MOD_MASK: u64 =
            StatusKind::reviewAddFix.bit() | StatusKind::reviewAdditive.bit();
        let add = if skip_mod || (self.st.layer_mask & REV_MOD_MASK) == 0 {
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
        self.write_scalar(StatusKind::review, next);
        if add > 0 {
            self.fire_watch(WatchKind::Review, add)?;
        }
        Ok(())
    }

    pub(crate) fn add_concentration(&mut self, v: i32) -> FR {
        const CONC_MOD_MASK: u64 = StatusKind::metamorphoseBefore.bit()
            | StatusKind::metamorphoseAfter.bit()
            | StatusKind::lessonBuffAddFix.bit()
            | StatusKind::lessonBuffAdditive.bit();
        let add = if (self.st.layer_mask & CONC_MOD_MASK) == 0 {
            v.max(0)
        } else {
            let op = v + self.metamorphose_buff_add();
            ceil_f32(
                (self.layer_val(StatusKind::lessonBuffAddFix) as f32 + op as f32)
                    * self.layer_mult(StatusKind::lessonBuffAdditive, false),
            )
            .max(0)
        };
        self.write_scalar(StatusKind::concentration, (self.st.concentration + add).max(0));
        if add > 0 {
            self.fire_watch(WatchKind::LessonBuff, add)?;
        }
        Ok(())
    }

    pub(crate) fn add_aggressive(&mut self, v: i32) -> FR {
        const AGGR_MOD_MASK: u64 =
            StatusKind::aggressiveAddFix.bit() | StatusKind::aggressiveAddMultiple.bit();
        let add = if (self.st.layer_mask & AGGR_MOD_MASK) == 0 {
            v
        } else {
            let flat = v as f32 + self.layer_val(StatusKind::aggressiveAddFix) as f32;
            ceil_f32(flat * self.layer_mult(StatusKind::aggressiveAddMultiple, false))
        };
        self.write_scalar(StatusKind::enthusiastic, (self.st.aggressive + add).max(0));
        self.note_batch_aggressive(v, add);
        if self.st.active_enchant == NONE16 {
            self.st.aggressive_pending = true;
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn note_batch_aggressive(&mut self, raw: i32, add: i32) {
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

    #[inline(always)]
    pub(super) fn flush_aggressive_hooks(&mut self) -> FR {
        if !self.st.aggressive_pending || self.st.in_aggressive_dispatch {
            return Ok(());
        }
        self.flush_aggressive_hooks_slow()
    }

    pub(super) fn flush_aggressive_hooks_slow(&mut self) -> FR {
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
        const FPP_MOD_MASK: u64 =
            StatusKind::fullPowerPointAddFix.bit() | StatusKind::fullPowerPointAdditive.bit();
        let gain = if (self.st.layer_mask & FPP_MOD_MASK) == 0 {
            v
        } else {
            ceil_f32(
                (self.layer_val(StatusKind::fullPowerPointAddFix) as f32 + v as f32)
                    * self.layer_mult(StatusKind::fullPowerPointAdditive, false),
            )
        };
        let before = self.st.full_power_point;
        self.st.full_power_point = (before + gain).max(0);
        self.st.full_power_point_sum += self.st.full_power_point - before;
        if gain > 0 {
            self.fire_watch(WatchKind::FullPowerPoint, gain)?;
        }
        Ok(())
    }

    pub(super) fn set_stance(&mut self, t: i8, step: i8) -> FR<bool> {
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

}
