use super::*;
use crate::sim::master::*;
use crate::sim::observer::SimObserver;
use crate::sim::select::SelectDriver;
use crate::sim::state::*;
use crate::status::Kind as StatusKind;

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
    // ------------------------------------------------------------------
    // Live Gate capture & clause evaluation
    // ------------------------------------------------------------------
    #[inline]
    pub(super) fn capture_gate(&self) -> FastGate {
        const PB_MASK: u64 =
            StatusKind::parameterBuff.bit() | StatusKind::parameterBuffPerTurn.bit();
        let (pb, pbpt) = if (self.st.layer_mask & PB_MASK) == 0 {
            (0, 0)
        } else {
            let k1 = StatusKind::parameterBuff as u8;
            let k2 = StatusKind::parameterBuffPerTurn as u8;
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for i in 0..self.st.n_layers as usize {
                let l = &self.st.layers[i];
                if l.kind == k1 {
                    s1 += l.turns as i32;
                } else if l.kind == k2 {
                    s2 += l.turns as i32;
                }
            }
            if self.overflow.is_some() {
                s1 += self.layer_turns_ov(k1);
                s2 += self.layer_turns_ov(k2);
            }
            (s1, s2)
        };
        FastGate {
            stance_ty: self.st.stance_ty,
            stance_step: self.st.stance_step,
            block: self.st.block,
            stamina: self.st.stamina,
            review: self.st.review,
            concentration: self.st.concentration,
            enthusiastic: self.st.aggressive,
            full_power_point: self.st.full_power_point,
            parameter_buff: pb,
            parameter_buff_per_turn: pbpt,
        }
    }

    pub(super) fn check_clauses(&mut self, clauses: &[FastClause], gate: Option<&FastGate>, use_effect_gate: bool) -> FR<bool> {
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

    #[inline(always)]
    pub(super) fn check_trigger_idx(&mut self, tidx: u16, gate: Option<&FastGate>) -> FR<bool> {
        if tidx == NONE16 {
            return Ok(true);
        }
        self.check_trigger_idx_slow(tidx, gate)
    }

    pub(super) fn check_trigger_idx_slow(&mut self, tidx: u16, gate: Option<&FastGate>) -> FR<bool> {
        let fm = self.fm();
        let tr = fm.triggers[tidx as usize];
        if tr.clauses_len == 0 {
            return Ok(true);
        }
        let s = tr.clauses_start as usize;
        if tr.clauses_len == 1 {
            let cl = fm.clauses[s];
            return self.check_clauses(&[cl], gate, true);
        }
        let mut buf = [FastClause { kind: ClauseKind::Unknown, need: 0, negated: false, less: false, search_idx: NONE16 }; 8];
        let len = (tr.clauses_len as usize).min(8);
        buf[..len].copy_from_slice(&fm.clauses[s..s + len]);
        self.check_clauses(&buf[..len], gate, true)
    }

    // ------------------------------------------------------------------
    // Search & Card Matching (1-ns bitset + pure integer grown-card path!)
    // ------------------------------------------------------------------
    #[cold]
    #[inline(never)]
    pub(super) fn card_matches_search_native_slow(&self, c: u16, sidx: u16, form_override: u16) -> bool {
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
    pub(super) fn card_matches_search_form_with(&self, c: u16, sidx: u16, form_override: u16) -> bool {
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
    pub(super) fn card_matches_search_form(&self, c: u16, sidx: u16) -> bool {
        self.card_matches_search_form_with(c, sidx, NONE16)
    }

    pub(super) fn card_in_search_with(&mut self, c: u16, sidx: u16, form_override: u16) -> FR<bool> {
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

    pub(super) fn collect_search_inline(&self, sidx: u16, upgrade_only: bool, out: &mut [u16; MAX_CARDS]) -> usize {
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

    pub(super) fn card_in_search(&mut self, c: u16, sidx: u16) -> FR<bool> {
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
    pub(super) fn card_in_search_ov(&mut self, c: u16, sidx: u16) -> FR<bool> {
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
    pub(super) fn collect_search_candidates_overflow(&self, sidx: u16, upgrade_only: bool, out: &mut SmallU16) -> FR<usize> {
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
    pub(super) fn collect_fresh_pool_candidates(&mut self, sidx: u16, upgrade_only: bool, out: &mut SmallU16) -> FR<usize> {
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

    pub(super) fn search_count_idx(&mut self, sidx: u16) -> FR<i32> {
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
    pub(super) fn search_count_ov(&mut self, sidx: u16) -> FR<usize> {
        let mut cands = SmallU16::new();
        self.collect_search_candidates(sidx, false, &mut cands)
    }

    pub(super) fn order_cards(&mut self, hits: &mut [u16], order: SearchOrder) {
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
    pub(super) fn order_cards_ov(&mut self, hits: &mut [u16]) {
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
    pub(super) fn can_temp_upgrade(&self, c: u16) -> bool {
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
    pub(super) fn stamina_cost_factor(&self, base: f32) -> f32 {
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
    pub(super) fn buff_cost_factor(&self) -> f32 {
        let mut f = 1.0f32;
        if self.has_layer(StatusKind::buffConsumptionDown) {
            f *= (1000.0 - self.round.settings.buff_consumption_down_permil as f32) / 1000.0;
        }
        if self.has_layer(StatusKind::buffConsumptionAdd) {
            f *= (1000.0 + self.round.settings.buff_consumption_add_permil as f32) / 1000.0;
        }
        f
    }

    pub(super) fn card_stats(&mut self, c: u16) -> FR<(FastCosts, i32)> {
        const STAM_MULT_MASK: u64 =
            StatusKind::staminaConsumptionDown.bit() | StatusKind::staminaConsumptionAdd.bit();
        const STAM_FIX_MASK: u64 = StatusKind::staminaConsumptionAddFix.bit()
            | StatusKind::staminaConsumptionDownFix.bit()
            | StatusKind::staminaReduceChange.bit();
        const BUFF_COST_MASK: u64 =
            StatusKind::buffConsumptionDown.bit() | StatusKind::buffConsumptionAdd.bit();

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
        let review = if form.cost_type == COST_REVIEW { form.cost_val as i32 } else { 0 } - card.cost_review_reduce as i32;
        let conc = if form.cost_type == COST_CONC { form.cost_val as i32 } else { 0 } - card.cost_conc_reduce as i32;
        let fpp = if form.cost_type == COST_FPP { form.cost_val as i32 } else { 0 } + card.cost_fpp_delta as i32;
        let aggr = if form.cost_type == COST_AGGR { form.cost_val as i32 } else { 0 } - card.cost_aggr_reduce as i32;
        let good = if form.cost_type == COST_GOOD { form.cost_val as i32 } else { 0 } - card.cost_good_reduce as i32;
        let excl = if form.cost_type == COST_EXCELLENT { form.cost_val as i32 } else { 0 } - card.cost_excl_reduce as i32;

        let lm = self.st.layer_mask;
        let listed_raw = if cost == 0 {
            0
        } else if (self.st.stance_ty == 0 || self.st.stance_ty == 3) && (lm & STAM_MULT_MASK) == 0 {
            cost
        } else {
            self.stamina_cost_factor(cost as f32).ceil() as i32
        };
        let surcharge = (self.st.stance_ty == 1 && self.st.stance_step >= 2) as i32;
        let mut fixed_by = NONE16;
        if is_stamina && (lm & StatusKind::cardCostFix.bit()) != 0 {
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
        let (listed, final_cost) = if (lm & STAM_FIX_MASK) == 0 {
            let listed = listed_raw.max(0);
            let final_cost = if fixed_by != NONE16 {
                self.layer_ref(fixed_by as usize).value.max(0)
            } else {
                listed
            };
            (listed, final_cost)
        } else {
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
            (listed, final_cost)
        };
        let hosted = self.round.hosted_audition;
        let menu = if hosted { listed } else { final_cost };
        let hp_to_play = if penetrate { menu } else { (menu - self.st.block).max(0) }
            + if hosted { 0 } else { surcharge };
        let (s_rev, s_conc, s_fpp, s_aggr, s_good, s_excl) = if (lm & BUFF_COST_MASK) == 0 {
            (
                review.max(0),
                conc.max(0),
                fpp.max(0),
                aggr.max(0),
                good.max(0),
                excl.max(0),
            )
        } else {
            let bf = self.buff_cost_factor();
            let scale = |v: i32| (v.max(0) as f32 * bf).ceil() as i32;
            (scale(review), scale(conc), scale(fpp), scale(aggr), scale(good), scale(excl))
        };
        Ok((
            FastCosts {
                stamina: final_cost + surcharge,
                blockable: if penetrate { 0 } else { final_cost },
                review: s_rev,
                concentration: s_conc,
                full_power: s_fpp,
                aggressive: s_aggr,
                good: s_good,
                excellent: s_excl,
                fixed_by,
            },
            hp_to_play,
        ))
    }

    #[inline]
    pub(super) fn can_pay(&self, stats: &FastCosts, hp_needed: i32) -> bool {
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
    pub(super) fn is_play_restricted(&self, c: u16) -> bool {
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

    #[inline(always)]
    pub(super) fn can_play_card_unchecked(&mut self, c: u16) -> bool {
        if self.has_layer(StatusKind::cardPlayLimit) && self.is_play_restricted(c) {
            return false;
        }
        self.can_play_card_no_limit(c)
    }

    #[inline(always)]
    pub(super) fn can_play_card_no_limit(&mut self, c: u16) -> bool {
        const STAM_MULT_MASK: u64 =
            StatusKind::staminaConsumptionDown.bit() | StatusKind::staminaConsumptionAdd.bit();
        const STAM_FIX_MASK: u64 = StatusKind::staminaConsumptionAddFix.bit()
            | StatusKind::staminaConsumptionDownFix.bit()
            | StatusKind::staminaReduceChange.bit();

        let card = self.card_ref(c);
        let form = &self.fm().forms[card.form_idx as usize];
        let tidx = if card.play_trigger_override != NONE16 {
            card.play_trigger_override
        } else {
            form.play_trigger
        };
        let lm = self.st.layer_mask;
        // Fast path: no cardCostFix, no play_trigger, pure stamina cost (no buff-cost grows) -> zero RNG save/restore!
        if tidx == NONE16
            && form.cost_type == COST_STAMINA
            && (lm & StatusKind::cardCostFix.bit()) == 0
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
            } else if (self.st.stance_ty == 0 || self.st.stance_ty == 3) && (lm & STAM_MULT_MASK) == 0 {
                base
            } else {
                self.stamina_cost_factor(base as f32).ceil() as i32
            };
            let menu = if (lm & STAM_FIX_MASK) == 0 {
                listed_raw
            } else {
                let add = self.layer_val(StatusKind::staminaConsumptionAddFix);
                let down = self.layer_val(StatusKind::staminaConsumptionDownFix);
                let threshold = self.layer_val(StatusKind::staminaReduceChange);
                let mut m = (listed_raw + add - down).max(0);
                if threshold > 0 && m <= threshold {
                    m = self.round.settings.stamina_reduce_change;
                }
                m
            };
            let surcharge = (self.st.stance_ty == 1 && self.st.stance_step >= 2 && !self.round.hosted_audition) as i32;
            let hp = if penetrate { menu } else { (menu - self.st.block).max(0) } + surcharge;
            return hp <= self.st.stamina;
        }
        self.can_play_card_slow(c, tidx)
    }

    pub(super) fn can_play_card_slow(&mut self, c: u16, tidx: u16) -> bool {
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

}
