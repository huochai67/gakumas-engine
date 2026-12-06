use super::*;
use crate::sim::master::*;
use crate::sim::observer::SimObserver;
use crate::sim::select::SelectDriver;
use crate::sim::state::*;

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
    // ------------------------------------------------------------------
    // Enchantments (single u64 bitmask scan, ZERO alloc!)
    // ------------------------------------------------------------------
    #[inline(always)]
    pub(super) fn enchant_def(&self, e: &FastEnchant) -> FastEnchantDef {
        if (e.flags & ENC_IS_OPENING) != 0 {
            self.round.opening_enchants[e.def_idx as usize]
        } else {
            self.fm().enchants[e.def_idx as usize]
        }
    }

    #[inline(always)]
    pub(super) fn enchant_budget(e: &FastEnchant, turn: i32) -> bool {
        (e.charges < 0 || e.charges > 0)
            && !(e.per_turn_limit > 0 && e.fired_turn as i32 == turn && e.fired_this_turn >= e.per_turn_limit)
    }

    #[inline(always)]
    pub(super) fn turn_allowed(e: &FastEnchant, turn: i32) -> bool {
        e.fire_turns_mask == 0 || (turn >= 0 && turn < 32 && (e.fire_turns_mask & (1u32 << turn)) != 0)
    }

    #[inline(always)]
    pub(super) fn has_phase_enchants(&self, ph: PhaseKind) -> bool {
        if self.st.phase_masks[ph as usize] != 0 {
            return true;
        }
        if self.overflow.is_none() {
            return false;
        }
        (self.overflow.as_deref().unwrap().extra_phase_present & (1u32 << (ph as u32))) != 0
    }

    #[inline(always)]
    pub(super) fn push_phase_queue(&mut self, i: usize) {
        let qn = self.st.phase_queue_len as usize;
        if qn < MAX_ENCHANTS && i < NONE8 as usize && self.overflow.as_deref().is_none_or(|o| o.extra_phase_queue.is_empty()) {
            self.st.phase_queue[qn] = i as u8;
            self.st.phase_queue_len = (qn + 1) as u8;
        } else {
            self.ensure_overflow().extra_phase_queue.push(i as u16);
        }
    }

    #[inline(always)]
    pub(super) fn take_phase_queue_copy(&mut self, buf: &mut [u8; MAX_ENCHANTS]) -> (usize, bool) {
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
    pub(super) fn take_phase_queue_ov_tail(&mut self, qn: usize) -> (usize, bool) {
        let ov = self.overflow.as_deref_mut().unwrap();
        if ov.extra_phase_queue.is_empty() {
            return (qn, false);
        }
        let tail = std::mem::take(&mut ov.extra_phase_queue);
        ov.saved_phase_queues.push(tail);
        (qn, true)
    }

    pub(super) fn activate_queued_batch(&mut self, buf: &[u8], has_ov: bool, spend: bool) -> FR {
        if !has_ov {
            return self.activate_batch_u8(buf, spend);
        }
        self.activate_queued_batch_ov(buf, spend)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn activate_queued_batch_ov(&mut self, buf: &[u8], spend: bool) -> FR {
        let tail = self.overflow.as_deref_mut().unwrap().saved_phase_queues.pop().unwrap_or_default();
        let mut all = Vec::with_capacity(buf.len() + tail.len());
        for &b in buf {
            all.push(b as u16);
        }
        all.extend_from_slice(&tail);
        self.activate_batch(&all, spend)
    }

    #[inline(always)]
    pub(super) fn clear_phase_queue(&mut self) {
        self.st.phase_queue_len = 0;
        if self.overflow.is_some() {
            self.clear_phase_queue_ov();
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn clear_phase_queue_ov(&mut self) {
        self.overflow.as_deref_mut().unwrap().extra_phase_queue.clear();
    }

    #[inline]
    pub(super) fn push_pending_grow(&mut self, card: u16, gid: u16) {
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

    pub(super) fn enchant_condition_holds(&mut self, i: usize, evt: PhaseEvt, ignore_turns: bool) -> FR<bool> {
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
            let s = def.clauses_start as usize;
            let gate = evt.has_gate.then_some(&evt.gate);
            if def.clauses_len == 1 {
                let cl = if (e.flags & ENC_IS_OPENING) != 0 {
                    self.round.opening_enchant_clauses[s]
                } else {
                    self.fm().clauses[s]
                };
                if !self.check_clauses(&[cl], gate, false)? {
                    return Ok(false);
                }
            } else {
                let mut buf = [FastClause { kind: ClauseKind::Unknown, need: 0, negated: false, less: false, search_idx: NONE16 }; 8];
                let len = (def.clauses_len as usize).min(8);
                if (e.flags & ENC_IS_OPENING) != 0 {
                    buf[..len].copy_from_slice(&self.round.opening_enchant_clauses[s..s + len]);
                } else {
                    buf[..len].copy_from_slice(&self.fm().clauses[s..s + len]);
                }
                if !self.check_clauses(&buf[..len], gate, false)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    pub(super) fn activate_enchant(&mut self, i: usize) -> FR {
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
    pub(super) fn fire_phase_slot_matches(&mut self, ph: PhaseKind, evt: PhaseEvt, boundary: bool, i: usize) -> FR<bool> {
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

    #[inline(always)]
    pub(crate) fn fire_phase(&mut self, ph: PhaseKind, evt: PhaseEvt) -> FR {
        if self.st.phase_masks[ph as usize] == 0 && self.overflow.is_none() {
            return Ok(());
        }
        self.fire_phase_slow(ph, evt)
    }

    pub(super) fn fire_phase_slow(&mut self, ph: PhaseKind, evt: PhaseEvt) -> FR {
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

    pub(super) fn activate_batch_u8(&mut self, batch: &[u8], spend: bool) -> FR {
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
    pub(super) fn fire_phase_ov(&mut self, ph: PhaseKind, evt: PhaseEvt) -> FR {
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

    pub(super) fn activate_batch(&mut self, batch: &[u16], spend: bool) -> FR {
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

    #[inline(always)]
    pub(super) fn tick_phase(&mut self, ph: PhaseKind, evt: PhaseEvt) -> FR {
        if self.st.phase_masks[ph as usize] == 0 && self.overflow.is_none() {
            return Ok(());
        }
        self.tick_phase_slow(ph, evt)
    }

    pub(super) fn tick_phase_slow(&mut self, ph: PhaseKind, evt: PhaseEvt) -> FR {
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
    pub(super) fn tick_phase_ov(&mut self, ph: PhaseKind, evt: PhaseEvt) -> FR {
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

    pub(super) fn fire_stance_enchants(&mut self, ty: i8, prev: i8, entry: bool) -> FR {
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

    #[inline(always)]
    pub(super) fn fire_watch(&mut self, watch: WatchKind, amount: i32) -> FR {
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
    pub(super) fn fire_watch_slow(&mut self, watch: WatchKind, amount: i32) -> FR {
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

    pub(super) fn register_enchant(&mut self, def_idx: u16, card: u16, from_drink: bool, encore: bool, charges_override: i16, per_turn: i8, effect_turn: i16) -> FR {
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

}
