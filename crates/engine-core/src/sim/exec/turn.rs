use super::*;
use crate::sim::master::*;
use crate::sim::observer::SimObserver;
use crate::sim::select::SelectDriver;
use crate::sim::state::*;
use crate::status::Kind as StatusKind;

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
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

    #[cold]
    fn drink_illegal(&mut self, msg: &'static str) -> FR {
        if O::ENABLED {
            self.observer.set_error(msg.to_owned());
        }
        Err(FastErr::Illegal)
    }

    /// ID-only replay commands without an inventory apply the master payload.
    /// An explicit inventory, including an exhausted slot, is authoritative.
    pub(crate) fn use_drink_id(&mut self, id: &str) -> FR {
        if self.is_finished() { return self.drink_illegal("exam already finished"); }
        let Some(&span) = self.fm().drink_effects_map.get(id) else {
            if O::ENABLED {
                self.observer.set_error(format!("drink {id} not in master data"));
            }
            return Err(FastErr::Illegal);
        };
        let slots = self.drinks_len();
        if slots == 0 {
            return self.consume_drink_span(span, Some(id), 0);
        }
        let mut carried = false;
        for i in 0..slots {
            if self.drink_id(i) == id {
                if self.drink_uses(i) > 0 {
                    return self.use_drink(i);
                }
                carried = true;
            }
        }
        if O::ENABLED {
            self.observer.set_error(if carried {
                format!("drink {id} already used")
            } else {
                format!("drink {id} is not in this run's inventory")
            });
        }
        Err(FastErr::Illegal)
    }

    pub(crate) fn use_drink(&mut self, slot: usize) -> FR {
        if self.is_finished() { return self.drink_illegal("exam already finished"); }
        if slot >= self.drinks_len() { return self.drink_illegal("invalid drink slot"); }
        if self.drink_uses(slot) <= 0 {
            if O::ENABLED {
                self.observer.set_error(format!("drink {} already used", self.drink_id(slot)));
            }
            return Err(FastErr::Illegal);
        }
        let span = self.round.drink_span(slot);
        if span.1 == 0 && !self.fm().drink_effects_map.contains_key(self.drink_id(slot)) {
            if O::ENABLED {
                self.observer.set_error(format!("drink {} not in master data", self.drink_id(slot)));
            }
            return Err(FastErr::Illegal);
        }
        self.consume_drink_span(span, None, slot)?;
        if slot < MAX_DRINKS {
            self.st.drinks[slot].uses -= 1;
        } else {
            self.overflow.as_deref_mut().unwrap().extra_drinks[slot - MAX_DRINKS].uses -= 1;
        }
        Ok(())
    }

    fn consume_drink_span(&mut self, (start, len): (u32, u16), uncarried_id: Option<&str>, slot: usize) -> FR {
        let prev_def = self.st.defer_score_limit;
        self.st.defer_score_limit = true;
        self.st.using_drink = true;
        let mut res = Ok(());
        for k in 0..len as usize {
            let eidx = self.fm().drink_effect_ids[start as usize + k];
            if self.fm().effects[eidx as usize].op == EffectOp::Unsupported {
                if O::ENABLED {
                    let id = uncarried_id.unwrap_or_else(|| self.round.drink_ids[slot].as_ref());
                    self.observer.on_unsupported_consumable(true, id, self.master.effect_at(eidx as usize).ty());
                } else if self.round.strict {
                    res = self.record_unmodeled("unsupported drink effect");
                    break;
                }
                continue;
            }
            if let Err(e) = self.apply_effect_idx(eidx, NONE16) {
                res = Err(e);
                break;
            }
        }
        let res = res.and_then(|_| self.drain_force_plays(false));
        self.st.defer_score_limit = prev_def;
        let res = res.and_then(|_| self.check_score_limit());
        self.st.using_drink = false;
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
        // A real play resolves coupon searches even when its debit is waived.
        let quoted = self.card_stats(card)?;
        let (stats, req) = if free {
            (FastCosts { fixed_by: NONE16, ..FastCosts::default() }, 0)
        } else {
            quoted
        };
        if !recorded && !forced && !self.can_pay(&stats, req) {
            return Err(FastErr::Illegal);
        }
        let fc = *self.card_ref(card);
        let tidx = if fc.play_trigger_override != NONE16 {
            fc.play_trigger_override
        } else {
            self.fm().forms[fc.form_idx as usize].play_trigger
        };
        let usable = if interactive {
            self.check_play_trigger(tidx)?
        } else {
            self.check_trigger_idx(tidx, None)?
        };
        if interactive && !usable {
            return Err(FastErr::Illegal);
        }

        let top_level = !self.st.in_play_card;
        let score_before = if top_level && self.st.in_turn_boundary { self.score_of() } else { 0 };
        self.st.in_play_card = true;
        self.st.auto_ended = false;
        let gate = self.capture_gate();
        let observe_play = O::ENABLED && self.observer.probes_enabled();
        let play_guard = if observe_play {
            let before = O::wire_snapshot(self, false).map(|frame| {
                let costs = self.project_card_costs(card, &stats, free);
                (frame, costs.audit())
            });
            self.observer.on_play_begin(self.st.turn, self.st.limit_border, before)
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
                if observe_play {
                    self.observer.on_play_abort(play_guard);
                }
                if top_level { self.st.in_play_card = false; }
                return Err(e);
            }
        };
        if observe_play {
            let after = O::wire_snapshot(self, false);
            if let Err(e) = self.observer.on_play_end(self.st.turn, card, forced, play_guard, hit_limit, after) {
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

    pub(super) fn play_command(&mut self, card: u16, stats: &FastCosts, free: bool, forced: bool, usable: bool, gate: &FastGate, saved_limit: bool) -> FR {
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
            self.write_scalar(StatusKind::review, self.st.review - spent);
            self.st.review_consumption_sum += spent;
        }
        if stats.concentration > 0 {
            let spent = self.st.concentration.min(stats.concentration);
            self.write_scalar(StatusKind::concentration, self.st.concentration - spent);
            self.st.concentration_consumption_sum += spent;
        }
        if stats.full_power > 0 {
            self.st.full_power_point = (self.st.full_power_point - stats.full_power).max(0);
        }
        if stats.aggressive > 0 {
            self.write_scalar(StatusKind::enthusiastic, (self.st.aggressive - stats.aggressive).max(0));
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
        let mut consume_ov = Vec::new();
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
        if self.round.strict {
            let fc = self.card_ref(card);
            if self.fm().forms[fc.form_idx as usize].flags & FORM_HAS_UNRESOLVED != 0 {
                let id = self.fm().form_id_str(fc.form_idx);
                let up = fc.up;
                let unresolved = &self.master.card_effects(id, up as i32)["unresolved"];
                let msg = format!("unresolved play effect on {id}#{up}: {unresolved}");
                self.observer.set_error(msg);
                return Err(FastErr::Illegal);
            }
        }

        if self.card_ref(card).added_grow_count & GROW_CUSTOM_LESSON_UNAPPLIED != 0 {
            let prof = &self.round.intrinsic_lessons[self.card_ref(card).intrinsic_lesson as usize];
            let (value, hits) = (prof.value_delta, prof.hits_delta);
            let fc = self.card_mut(card);
            fc.lesson_val_add = fc.lesson_val_add.saturating_add(value as i16);
            fc.lesson_hit_add = fc.lesson_hit_add.saturating_add(hits as i8);
            fc.added_grow_count &= GROW_COUNT_MASK;
        }

        // In native contest play the command is constructed before its queued
        // trigger effects execute. A newly granted repeat is for the next play.
        let queued_repeats = if self.round.exam_rules.queue_repeats_before_triggers && usable {
            self.take_effect_play_count_buff(card)?
        } else {
            0
        };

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

        let has_consume = consume_qn > 0 || !consume_ov.is_empty();
        if usable {
            let repeats = if queued_repeats != 0 { queued_repeats } else { self.take_effect_play_count_buff(card)? };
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
                        self.apply_root_effect(link.effect_idx, card, fc.duration_profile)?;
                    }
                }
            } else {
                self.play_custom_links(card, fc, form, repeats, gate)?;
            }
            self.st.defer_score_limit = saved_limit || has_consume;
            self.check_score_limit()?;
            if self.st.pending_conc != i32::MIN {
                self.write_scalar(StatusKind::concentration, self.st.pending_conc.max(0));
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

        let pending = self.st.pending_grows_len as usize;
        self.st.pending_grows_len = 0;
        for i in 0..pending {
            let (c, gid, self_grant) = self.st.pending_grows[i];
            self.apply_granted_operand(u16::from(c), gid, self_grant)?;
        }
        if self.overflow.is_some() {
            self.drain_extra_pending_grows_ov()?;
        }

        // Queue ExamPlayCountIntervalAfter
        let mut after_int_q = [0u8; MAX_ENCHANTS];
        let mut after_int_n = 0usize;
        let mut after_int_ov = Vec::new();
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
            self.move_cards_detached_one(card, dest)?;
        }
        self.set_playing_card(NONE16);
        if !forced && !free {
            if self.st.playable_add > 0 {
                self.st.playable_add -= 1;
                if let Some(rows) = self.observer.wire_statuses() { rows.spend_playable(); }
            } else {
                self.st.base_plays_spent += 1;
            }
        }
        self.set_last_played(card);
        if O::ENABLED && self.observer.probes_enabled() {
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
                self.activate_queued_batch(&consume_q[..consume_qn], &consume_ov, true)?;
            }
            Ok(())
        })();
        self.st.resolving_play_triggers = false;
        after_res?;
        if after_int_n > 0 || !after_int_ov.is_empty() {
            self.activate_queued_batch(&after_int_q[..after_int_n], &after_int_ov, false)?;
        }
        self.st.defer_score_limit = saved_limit;
        self.check_score_limit()
    }

    #[cold]
    #[inline(never)]
    pub(super) fn play_custom_links(&mut self, card: u16, fc: FastCard, form: FastForm, repeats: i32, gate: &FastGate) -> FR {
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
                self.apply_root_effect(link.effect_idx, card, fc.duration_profile)?;
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn drain_extra_pending_grows_ov(&mut self) -> FR {
        let ov = self.overflow.as_deref_mut().unwrap();
        if ov.extra_pending_grows.is_empty() {
            return Ok(());
        }
        let extra = std::mem::take(&mut ov.extra_pending_grows);
        for (c, gid, self_grant) in extra {
            self.apply_granted_operand(c, gid, self_grant)?;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn drain_extra_deferred_after_ov(&mut self) -> FR {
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
    pub(super) fn apply_post_play_grows_ov(&mut self, card: u16) -> FR {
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

    #[inline(always)]
    pub(super) fn take_effect_play_count_buff(&mut self, card: u16) -> FR<i32> {
        if !self.has_layer(StatusKind::effectPlayCountBuff) {
            return Ok(1);
        }
        self.take_effect_play_count_buff_slow(card)
    }

    pub(super) fn take_effect_play_count_buff_slow(&mut self, card: u16) -> FR<i32> {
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
                    self.retain_layers(|lr| lr.kind != ku || lr.flags & LAYER_USES_TRUTHY == 0 || lr.used < lr.uses);
                }
                return Ok(repeats);
            }
        }
        Ok(1)
    }

    #[inline(always)]
    pub(super) fn fire_noncard_after(&mut self, card: u16, played_form: u16) -> FR {
        if self.st.phase_masks[PhaseKind::ExamCardPlayAfter as usize] == 0 && self.overflow.is_none() {
            return Ok(());
        }
        let mut evt = EVT_NONE;
        evt.card = card;
        evt.search_form = played_form;
        evt.from_card = 0;
        self.fire_phase_slow(PhaseKind::ExamCardPlayAfter, evt)
    }

    pub(super) fn pop_force_play(&mut self, include_cmd_owned: bool) -> Option<(u16, u8)> {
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

    #[inline(always)]
    pub(super) fn drain_force_plays(&mut self, force_in_play: bool) -> FR {
        if (self.st.force_play_len == 0 && self.overflow.is_none())
            || (!force_in_play && self.st.in_play_card)
        {
            return Ok(());
        }
        self.drain_force_plays_slow(force_in_play)
    }

    pub(super) fn drain_force_plays_slow(&mut self, force_in_play: bool) -> FR {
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
            self.st.active_enchant = NONE16;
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

    #[inline(always)]
    pub(super) fn fire_scheduled(&mut self, phase: u8) -> FR {
        if self.st.n_sched == 0 && self.overflow.is_none() {
            return Ok(());
        }
        self.fire_scheduled_slow(phase)
    }

    pub(super) fn fire_scheduled_slow(&mut self, phase: u8) -> FR {
        if self.overflow.is_some() && !self.overflow.as_deref().unwrap().extra_sched.is_empty() {
            return self.fire_scheduled_ov(phase);
        }
        if self.st.n_sched == 0 {
            return Ok(());
        }
        let turn = self.st.turn;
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
        self.fire_due_batch(&due_inline[..dn])
    }

    #[cold]
    #[inline(never)]
    pub(super) fn fire_scheduled_ov(&mut self, phase: u8) -> FR {
        let turn = self.st.turn;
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
        self.fire_due_batch(&due)
    }

    fn fire_due_batch(&mut self, due: &[FastSched]) -> FR {
        if due.is_empty() { return Ok(()); }
        let saved_limit = std::mem::replace(&mut self.st.defer_score_limit, true);
        let prev_in = self.st.in_scheduled;
        let prev_src = self.st.scheduled_src;
        self.st.in_scheduled = true;
        let res = due.iter().try_for_each(|sc| {
            self.st.scheduled_src = sc.src;
            self.apply_effect_idx(sc.effect_idx, self.playing_card())
        });
        self.st.defer_score_limit = saved_limit;
        self.st.in_scheduled = prev_in;
        self.st.scheduled_src = prev_src;
        res.and_then(|()| self.check_score_limit())
    }

    #[inline]
    pub(super) fn last_play_has_flag(&self, flag: u8) -> bool {
        let c = self.last_played();
        if c == NONE16 {
            return false;
        }
        let fi = self.card_ref(c).form_idx as usize;
        (self.fm().forms[fi].flags & flag) != 0
    }

    #[inline(always)]
    pub(super) fn gimmick_uses_get(&self, i: usize) -> i8 {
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
    pub(super) fn gimmick_uses_set(&mut self, i: usize, v: i8) {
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
    pub(super) fn gimmick_done_get(&self, i: usize) -> bool {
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
    pub(super) fn gimmick_done_set(&mut self, i: usize) {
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
    pub(super) fn gimmick_turn_fired_get(&self, i: usize) -> bool {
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
    pub(super) fn gimmick_turn_fired_set(&mut self, i: usize) {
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

    pub(super) fn gimmick_condition(&mut self, i: usize, g: &FastGimmick) -> bool {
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
            ClauseKind::CardSearchCountUp => {
                if g.cond_search_idx != NONE16 {
                    self.search_count_idx(g.cond_search_idx).unwrap_or(0) as f64
                } else {
                    0.0
                }
            }
            ClauseKind::CardPlayAggressiveUp => self.st.aggressive as f64,
            ClauseKind::BlockUp => self.st.block as f64,
            ClauseKind::NoBlock => (self.st.block == 0) as i32 as f64,
            ClauseKind::Review | ClauseKind::ReviewUp => self.st.review as f64,
            ClauseKind::Stamina => self.st.stamina as f64,
            ClauseKind::NoStance => (self.st.stance_ty == 0) as i32 as f64,
            ClauseKind::ConcentrationUp => {
                if self.st.stance_ty == 1 {
                    if self.st.stance_step == 0 { 1.0 } else { self.st.stance_step as f64 }
                } else {
                    0.0
                }
            }
            ClauseKind::LessonBuff => self.st.concentration as f64,
            ClauseKind::ParameterBuff => self.layer_turns(StatusKind::parameterBuff) as f64,
            ClauseKind::ParameterBuffMultiplePerTurnUp => {
                self.layer_turns(StatusKind::parameterBuffPerTurn) as f64
            }
            ClauseKind::PreservationUp => {
                if matches!(self.st.stance_ty, 2 | 4) {
                    if self.st.stance_step == 0 { 1.0 } else { self.st.stance_step as f64 }
                } else {
                    0.0
                }
            }
            ClauseKind::FullPowerUp => {
                if self.st.stance_ty == 3 {
                    if self.st.stance_step == 0 { 1.0 } else { self.st.stance_step as f64 }
                } else {
                    0.0
                }
            }
            ClauseKind::OverPreservationUp => {
                if self.st.stance_ty == 4 {
                    if self.st.stance_step == 0 { 1.0 } else { self.st.stance_step as f64 }
                } else {
                    0.0
                }
            }
            ClauseKind::StaminaConsumptionDown => self.layer_turns(StatusKind::staminaConsumptionDown) as f64,
            ClauseKind::FullPowerPointUp => self.st.full_power_point as f64,
            ClauseKind::FullPowerPointGetSumUp => self.st.full_power_point_sum as f64,
            ClauseKind::TurnProgressUp => self.st.turn as f64,
            ClauseKind::RemainingTurn => {
                let limit = if (self.st.in_turn_start || self.st.in_turn_start_seq)
                    && self.st.turn_start_limit_turn >= 0
                {
                    self.st.turn_start_limit_turn as i32
                } else {
                    self.st.limit_turn
                };
                (limit - self.st.turn + 1) as f64
            }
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
            ClauseKind::Unknown => return true,
        };
        let need = if g.cond_is_presence { g.cond_need.max(1) as f64 } else { g.cond_need as f64 };
        match g.cond_check {
            1 => if need > 0.0 { have < need } else { have <= 0.0 },
            2 => have <= need,
            _ if g.cond_is_down => have <= need,
            _ => have >= need,
        }
    }

    pub(super) fn rearm_per_turn_gimmicks(&mut self) {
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

    pub(super) fn execute_gimmick_hook(&mut self, i: usize, g: FastGimmick, phase: u8, passive_depth: u8) -> FR {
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
                        self.write_scalar(StatusKind::enthusiastic, (self.st.aggressive + add).max(0));
                        self.note_batch_aggressive(v, add);
                        let from_item = self.st.active_enchant != NONE16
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

    #[inline(always)]
    pub(super) fn apply_turn_gimmicks(&mut self, phase: u8) -> FR {
        if self.round.gimmicks.is_empty() {
            return Ok(());
        }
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

    // Roll once per hand slot, including cards paid with buffs. Only stamina
    // costs use the result. A later hand reorder must not move a roll.
    #[cold]
    fn roll_panic_costs(&mut self) -> FR {
        let n = self.round.settings.panic_stamina.len();
        if n == 0 {
            return self.record_unmodeled("ExamPanic missing produceExamPanicStaminaCandidates");
        }
        let count = self.hand_len();
        self.ensure_overflow().panic_costs.reserve(count);
        for i in 0..count {
            let c = self.hand_card_at(i);
            let index = self.next_rand(n as u32) as usize;
            let cost = self.round.settings.panic_stamina[index];
            self.ensure_overflow().panic_costs.push((c, cost));
        }
        Ok(())
    }

    pub(super) fn end_turn_body(&mut self, automatic: bool) -> FR {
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
        if let Some(ov) = self.overflow.as_deref_mut() {
            ov.panic_costs.clear();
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
            if let Some(rows) = self.observer.wire_statuses() { rows.reset_aggressive(); }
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
            self.write_scalar(StatusKind::review, self.st.review - 1);
            self.st.review_consumption_sum += 1;
        }
        self.st.play_count = 0;
        self.st.base_plays_spent = 0;

        // Discard hand to grave
        self.discard_hand_fast()?;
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
        let mut timers_ov = Vec::new();
        if self.has_phase_enchants(PhaseKind::ExamTurnTimer) {
            self.clear_phase_queue();
            self.fire_phase(PhaseKind::ExamTurnTimer, qevt)?;
            let (n, ov) = self.take_phase_queue_copy(&mut timers_buf);
            timers_n = n;
            timers_ov = ov;
        }

        let mut intervals_buf = [0u8; MAX_ENCHANTS];
        let mut intervals_n = 0usize;
        let mut intervals_ov = Vec::new();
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
                if sn > 0 || !sov.is_empty() {
                    self.activate_queued_batch(&starts_buf[..sn], &sov, false)?;
                }
            }
            if timers_n > 0 || !timers_ov.is_empty() {
                self.activate_queued_batch(&timers_buf[..timers_n], &timers_ov, true)?;
            }
            self.fire_scheduled(0)?;
            if intervals_n > 0 || !intervals_ov.is_empty() {
                self.activate_queued_batch(&intervals_buf[..intervals_n], &intervals_ov, true)?;
            }
            Ok(())
        })();
        self.st.in_turn_start_seq = false;
        self.st.defer_score_limit = prev_def;
        draw_res?;
        self.drain_force_plays(false)?;
        if self.has_layer(StatusKind::panic) {
            self.roll_panic_costs()?;
        }
        self.st.turn_start_limit_turn = -1;
        self.check_score_limit()
    }

    #[cold]
    #[inline(never)]
    pub(super) fn discard_hand_ov(&mut self) -> FR {
        if self.hand_len() == 0 { return Ok(()); }
        let tmp = std::mem::take(&mut self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().hand);
        self.move_cards(&tmp, MovePos::Grave, false)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn apply_turn_start_gimmicks_ov(&mut self, full: bool) -> FR {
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
    pub(super) fn release_hold_ov(&mut self) -> FR {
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
    pub(super) fn drain_extra_pending_arrivals_ov(&mut self) -> FR {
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

}
