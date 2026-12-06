use super::*;
use crate::sim::master::*;
use crate::sim::observer::SimObserver;
use crate::sim::select::SelectDriver;
use crate::sim::state::*;
use crate::status::Kind as StatusKind;
use crate::s;

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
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
    pub(super) fn effect_role_bits(op: EffectOp) -> u8 {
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
                self.tick_phase(PhaseKind::StartPlay, EVT_NONE)?;
            }
            // Fire ExamStartTurn / ExamTurnTimer / StartExamPlay in registration order (matching Engine::fire_phase_enchants).
            let mut opening_cands: Vec<u16> = Vec::new();
            let ne = self.enchant_count();
            for i in 0..ne {
                let ph = self.enchant_ref(i).phase;
                let pk = if ph == PhaseKind::ExamStartTurn as u8 {
                    PhaseKind::ExamStartTurn
                } else if ph == PhaseKind::ExamTurnTimer as u8 {
                    PhaseKind::ExamTurnTimer
                } else if ph == PhaseKind::StartExamPlay as u8 {
                    PhaseKind::StartExamPlay
                } else {
                    continue;
                };
                if self.fire_phase_slot_matches(pk, EVT_NONE, false, i)? {
                    opening_cands.push(i as u16);
                }
            }
            if !opening_cands.is_empty() {
                self.activate_batch(&opening_cands, true)?;
            }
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

    pub(crate) fn tick_statuses_wire(&mut self) {
        self.tick_statuses();
    }

    pub(crate) fn take_effect_play_count_buff_wire(&mut self, card: u16) -> FR<i32> {
        self.take_effect_play_count_buff(card)
    }

    pub(crate) fn fire_phase_wire(&mut self, phases: &[PhaseKind]) -> FR {
        for &ph in phases {
            self.fire_phase(ph, EVT_NONE)?;
        }
        self.drain_force_plays(false)
    }

    pub(crate) fn activate_enchant_wire(&mut self, idx: usize) -> FR {
        self.activate_enchant(idx)
    }

    pub(crate) fn apply_turn_gimmicks_wire(&mut self, phase: u8) -> FR {
        self.apply_turn_gimmicks(phase)
    }

    pub(crate) fn apply_effect_cell_wire(&mut self, row: &crate::Cell, card: u16) -> FR {
        let eid = s(&row["id"]);
        let eidx = if !eid.is_empty() {
            if let Some(i) = self.master.effect_index(eid) {
                i as u16
            } else {
                let m = std::sync::Arc::clone(&self.master);
                std::sync::Arc::make_mut(&mut self.round).compile_inline_effect(row, &m, m.fast())
            }
        } else {
            let m = std::sync::Arc::clone(&self.master);
            std::sync::Arc::make_mut(&mut self.round).compile_inline_effect(row, &m, m.fast())
        };
        self.apply_effect_idx(eidx, card)
    }

    pub(crate) fn apply_status_wire(
        &mut self,
        kind: StatusKind,
        val: i32,
        turns: i32,
        uses: i16,
        search_idx: u16,
        tick_on_grant: bool,
        snapshot: bool,
    ) -> FR {
        if snapshot {
            if kind == StatusKind::concentration {
                self.st.concentration += val;
                return Ok(());
            }
            if kind == StatusKind::review {
                self.st.review += val;
                return Ok(());
            }
            if kind == StatusKind::enthusiastic {
                self.st.aggressive += val;
                return Ok(());
            }
            if kind == StatusKind::playableValueAdd {
                self.st.playable_add += val as i16;
                if tick_on_grant {
                    self.st.playable_add_tick = true;
                }
                self.st.playable_add_grant = self.st.turn as i16;
                return Ok(());
            }
            let mut flags = 0u8;
            if tick_on_grant {
                flags |= LAYER_TICK_ON_GRANT;
            }
            if uses != 0 {
                flags |= LAYER_USES_TRUTHY;
            }
            return self.push_layer(FastLayer {
                kind: kind as u8,
                flags,
                search_idx,
                value: val,
                turns: turns as i16,
                grant_turn: self.st.turn as i16,
                uses,
                used: 0,
            });
        }
        let prev_ts = self.st.in_turn_start;
        if tick_on_grant {
            self.st.in_turn_start = true;
        }
        let res = self.apply_status(kind, val, turns, 0, 0, uses, search_idx);
        self.st.in_turn_start = prev_ts;
        res
    }

    pub(crate) fn trigger_condition_met_wire(&mut self, row: &crate::Cell) -> FR<bool> {
        let mut fast_clauses = Vec::new();
        for cl in crate::master_views::clauses(row) {
            let kind = parse_clause_kind(cl.kind);
            let sidx = if cl.search_id.is_empty() {
                NONE16
            } else {
                self.master
                    .search_index(cl.search_id)
                    .map_or(NONE16, |x| x as u16)
            };
            let need = if matches!(kind, ClauseKind::PlayCardLesson | ClauseKind::PlayCardSkill)
                && cl.need == 0
            {
                1
            } else {
                cl.need
            };
            fast_clauses.push(FastClause {
                kind,
                need,
                negated: cl.negated,
                less: cl.kind.ends_with("LessMultiple") || cl.kind == "RemainingTurn",
                search_idx: sidx,
            });
        }
        self.check_clauses(&fast_clauses, None, false)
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
                if !self.has_layer(StatusKind::cardPlayLimit) {
                    for i in 0..hn {
                        if self.can_play_card_no_limit(self.st.hand[i] as u16) {
                            has_card = true;
                            out[n] = i as i32;
                            n += 1;
                        }
                    }
                } else {
                    for i in 0..hn {
                        if self.can_play_card_unchecked(self.st.hand[i] as u16) {
                            has_card = true;
                            out[n] = i as i32;
                            n += 1;
                        }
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
