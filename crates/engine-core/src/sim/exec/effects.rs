use super::*;
use crate::sim::master::*;
use crate::sim::observer::SimObserver;
use crate::sim::select::{SelectCand, SelectDriver, SelectMeta, SelectOutcome};
use crate::sim::state::*;
use crate::status::Kind as StatusKind;
use crate::s;

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
    // ------------------------------------------------------------------
    // Effect Execution VM (dense match jump table, ZERO Cell!)
    // ------------------------------------------------------------------
    pub(crate) fn apply_effect_idx(&mut self, eidx: u16, card: u16) -> FR {
        self.apply_effect_idx_tracked(eidx, card, false)
    }

    pub(super) fn apply_effect_idx_tracked(&mut self, eidx: u16, card: u16, is_root: bool) -> FR {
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
    pub(super) fn effect_lessons(&mut self, amount: i32, count: i32) -> FR {
        for _ in 0..count {
            self.add_parameter(amount, ParamOpts::default())?;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn effect_lesson_hits(&mut self, eff: FastEffect, amount: i32, opts: ParamOpts) -> FR {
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
    pub(super) fn effect_set_stamina(&mut self, val: i32) {
        if val < self.st.stamina {
            self.st.total_consume_stamina += self.st.stamina - val;
            self.st.effect_stamina_reduced = true;
        }
        self.st.stamina = val;
    }

    #[inline]
    pub(super) fn effect_reduce_stamina(&mut self, amount: i32) {
        let next = (self.st.stamina - amount).max(0);
        if next != self.st.stamina {
            if self.layer_turns(StatusKind::uplifting) > 0 {
                self.reduce_layer_turns(StatusKind::uplifting, 1);
            }
            self.effect_set_stamina(next);
        }
    }

    #[inline]
    pub(super) fn effect_prior_plays(&self) -> i32 {
        self.st.played_len as i32 - i32::from(self.playing_card() != NONE16)
    }

    #[inline]
    pub(super) fn push_force_play(&mut self, card: u16, flags: u8) {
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
    pub(super) fn has_force_plays(&self) -> bool {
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
    pub(super) fn push_deferred_after(&mut self, card: u16, played_form: u16) {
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

    pub(super) fn exec_effect(&mut self, e: FastEffect, is_inline: bool, card: u16) -> FR {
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
    pub(super) fn exec_card_upgrade(&mut self, e: FastEffect) -> FR {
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
    pub(super) fn exec_card_move(&mut self, e: FastEffect) -> FR {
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
    pub(super) fn exec_hand_grave_draw(&mut self, e: FastEffect) -> FR {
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
    pub(super) fn exec_add_grow(&mut self, e: FastEffect, is_inline: bool) -> FR {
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
    pub(super) fn exec_force_play_search(&mut self, e: FastEffect, card: u16) -> FR {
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
    pub(super) fn exec_card_create_id(&mut self, e: FastEffect, is_inline: bool) -> FR {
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
    pub(super) fn exec_card_create_id_observed(&mut self, fi: u16, up: i8, count: usize, dest: MovePos) -> FR {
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
    pub(super) fn place_created_only(&mut self, cards: &[u16], dest: MovePos) -> usize {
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
    pub(super) fn block_val_add(&self, v2: i32) -> i32 {
        gain_f(self.st.block, v2)
    }

    pub(super) fn create_copies_fast(&mut self, eff: FastEffect, count: i32) -> FR {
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

    pub(super) fn order_ranked_forms_random(&mut self, arr: &mut [(u16, usize)]) {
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

    pub(super) fn order_forms_with(&mut self, arr: &mut [u16], ord: SearchOrder) {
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
    pub(super) fn hand_contains(&self, c: u16) -> bool {
        if let Some(ov) = self.overflow.as_deref() {
            if let Some(p) = ov.pools.as_ref() {
                return p.hand.contains(&c);
            }
        }
        c < NONE8 as u16 && self.st.hand[..self.st.hand_len as usize].contains(&(c as u8))
    }

    #[inline]
    pub(super) fn card_pile_rposition(&self, c: u16) -> Option<usize> {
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

    pub(super) fn pick_cards_hooked_select(&mut self, sidx: u16, count: i32, eff: FastEffect, upgrade_only: bool, out: &mut SmallU16) -> FR<usize> {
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
    pub(super) fn evaluate_card_select_form(&mut self, fi: u16) -> FR<f64> {
        let up = self.fm().forms[fi as usize].upgrade_count as i32;
        let id = self.fm().form_id_str(fi).to_owned();
        self.evaluate_card_select_inner(&id, up, None)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn evaluate_card_select_card(&mut self, c: u16) -> FR<f64> {
        let fc = *self.card_ref(c);
        let id = self.fm().form_id_str(fc.form_idx).to_owned();
        self.evaluate_card_select_inner(&id, fc.up as i32, Some((c, fc)))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn evaluate_card_select_inner(&mut self, id: &str, up: i32, live: Option<(u16, FastCard)>) -> FR<f64> {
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
    pub(super) fn pick_cards_driver_hook(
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
    pub(super) fn pick_cards_move_targets(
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

    pub(super) fn pick_cards(&mut self, sidx: u16, count: i32, eff: FastEffect, upgrade_only: bool, out: &mut SmallU16) -> FR<usize> {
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

    pub(super) fn pick_cards_impl(&mut self, sidx: u16, count: i32, eff: FastEffect, upgrade_only: bool, out: &mut SmallU16) -> FR<usize> {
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

}
