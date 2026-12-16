use super::*;
use crate::sim::master::*;
use crate::sim::observer::SimObserver;
use crate::sim::select::SelectDriver;
use crate::sim::state::*;
use crate::s;

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
    // ------------------------------------------------------------------
    // Pools, Draw, Move, Shuffle, Support Upgrades (inline + cold overflow)
    // ------------------------------------------------------------------
    // The updated contest rule admits insertion after the final card. Moves
    // and newly generated cards must advance exactly the same RNG stream.
    #[inline]
    pub(super) fn deck_insert_bound(&self) -> u32 {
        self.deck_len() as u32 + u32::from(self.round.exam_rules.allow_deck_append)
    }

    pub(super) fn shuffle_u16_slice(&mut self, slice: &mut [u16]) {
        let n = slice.len();
        for i in (1..n).rev() {
            let j = self.next_rand((i + 1) as u32) as usize;
            slice.swap(i, j);
        }
    }

    pub(super) fn shuffle_deck(&mut self) {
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
    pub(super) fn shuffle_deck_overflow(&mut self) {
        let mut deck = std::mem::take(&mut self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().deck);
        self.shuffle_u16_slice(&mut deck);
        self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap().deck = deck;
    }

    #[cold]
    #[inline(never)]
    pub(super) fn refill_from_future(&mut self) {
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

    pub(super) fn shuffle_grave_into_deck(&mut self) -> FR {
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

    pub(super) fn shuffle_lost_into_deck(&mut self) -> FR {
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
    pub(super) fn can_roll_arrival_support_upgrades(&self) -> bool {
        self.st.active_enchant == NONE16
            && !self.st.in_turn_start
            && !self.st.in_gimmick
            && (!self.st.in_scheduled || self.st.scheduled_src != 1)
    }

    pub(super) fn draw(&mut self, count: i32, is_turn_start: bool) -> FR {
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
                    if O::ENABLED && !is_turn_start {
                        self.observer.on_effect_draw(dn);
                    }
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
            if !is_turn_start {
                self.observer.on_effect_draw(dn);
            }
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
    pub(super) fn draw_overflow(&mut self, req: usize, is_turn_start: bool) -> FR {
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
            if !is_turn_start {
                self.observer.on_effect_draw(drawn.len());
            }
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

    #[inline(always)]
    pub(super) fn apply_card_move_trigger(&mut self, c: u16, want_trig: u8, defer: bool) -> FR {
        let card = self.card_ref(c);
        if card.move_used_turn as i32 == self.st.turn {
            return Ok(());
        }
        let form = &self.fm().forms[card.form_idx as usize];
        if form.move_trigger_type != want_trig || form.moves_len == 0 {
            return Ok(());
        }
        self.apply_card_move_trigger_slow(c, want_trig, defer)
    }

    pub(super) fn apply_card_move_trigger_slow(&mut self, c: u16, want_trig: u8, defer: bool) -> FR {
        let card = *self.card_ref(c);
        let form = self.fm().forms[card.form_idx as usize];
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
        self.st.active_enchant = NONE16;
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

    #[inline(always)]
    pub(super) fn revert_support_upgrades(&mut self, c: u16) {
        if O::ENABLED {
            self.observer.on_support_revert(c);
        }
        let card = self.card_ref(c);
        if (card.flags & CARD_HAS_SUPPORT) == 0
            && card.support_len == 0
            && card.effect_levels == 0
            && card.base_up < 0
        {
            return;
        }
        self.revert_support_upgrades_slow(c);
    }

    #[cold]
    #[inline(never)]
    pub(super) fn revert_support_upgrades_slow(&mut self, c: u16) {
        let card = *self.card_ref(c);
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
    pub(super) fn apply_custom_up_variant(&mut self, c: u16) {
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
            let mut upgraded = false;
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
                upgraded = true;
            }
            if upgraded {
                self.apply_custom_up_variant(c);
                self.arm_card_growth_one(c)?;
            }
        }
        Ok(())
    }

    pub(super) fn remove_from_all_piles(&mut self, c: u16) {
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
    pub(super) fn remove_from_all_piles_ov(&mut self, c: u16) {
        let p = self.overflow.as_deref_mut().unwrap().pools.as_mut().unwrap();
        for pile in [&mut p.hand, &mut p.deck, &mut p.grave, &mut p.lost, &mut p.hold] {
            if let Some(pos) = pile.iter().position(|&x| x == c) {
                pile.remove(pos);
                return;
            }
        }
    }

    #[inline]
    pub(super) fn card_in_any_pile(&self, c: u16) -> bool {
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
    pub(super) fn card_in_any_pile_ov(&self, c: u16) -> bool {
        let p = self.overflow.as_deref().unwrap().pools.as_ref().unwrap();
        p.hand.contains(&c)
            || p.deck.contains(&c)
            || p.grave.contains(&c)
            || p.lost.contains(&c)
            || p.hold.contains(&c)
    }

    pub(super) fn card_pile_kind(&self, c: u16) -> usize {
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
    pub(super) fn card_pile_kind_ov(&self, c: u16) -> usize {
        let p = self.overflow.as_deref().unwrap().pools.as_ref().unwrap();
        if p.hand.contains(&c) { 0 }
        else if p.deck.contains(&c) { 1 }
        else if p.grave.contains(&c) { 2 }
        else if p.lost.contains(&c) { 3 }
        else if p.hold.contains(&c) { 4 }
        else { 5 }
    }

    #[inline]
    pub(super) fn move_cards_detached_one(&mut self, c: u16, dest: MovePos) -> FR {
        if self.overflow.is_none() && c < NONE8 as u16 {
            match dest {
                MovePos::Grave | MovePos::Default if (self.st.grave_len as usize) < MAX_CARDS => {
                    self.revert_support_upgrades(c);
                    self.st.cards[c as usize].flags &= !CARD_HOLD_RELEASE;
                    let gn = self.st.grave_len as usize;
                    self.st.grave[gn] = c as u8;
                    self.st.grave_len = (gn + 1) as u8;
                    return Ok(());
                }
                MovePos::Lost if (self.st.lost_len as usize) < MAX_CARDS => {
                    self.revert_support_upgrades(c);
                    self.st.cards[c as usize].flags &= !CARD_HOLD_RELEASE;
                    let ln = self.st.lost_len as usize;
                    self.st.lost[ln] = c as u8;
                    self.st.lost_len = (ln + 1) as u8;
                    if self.has_phase_enchants(PhaseKind::ExamCardMoveLost) {
                        let mut evt = EVT_NONE;
                        evt.card = c;
                        self.fire_phase(PhaseKind::ExamCardMoveLost, evt)?;
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        self.move_cards_body(&[c], dest, false)
    }

    #[inline]
    pub(super) fn discard_hand_fast(&mut self) -> FR {
        if !self.has_pool_overflow() {
            let hn = self.st.hand_len as usize;
            if hn == 0 {
                return Ok(());
            }
            if self.st.grave_len as usize + hn <= MAX_CARDS {
                let mut tmp = [0u8; 16];
                tmp[..hn].copy_from_slice(&self.st.hand[..hn]);
                self.st.hand_len = 0;
                for k in 0..hn {
                    let c8 = tmp[k];
                    self.revert_support_upgrades(c8 as u16);
                    self.card_mut(c8 as u16).flags &= !CARD_HOLD_RELEASE;
                }
                let gn = self.st.grave_len as usize;
                self.st.grave[gn..gn + hn].copy_from_slice(&tmp[..hn]);
                self.st.grave_len = (gn + hn) as u8;
                return Ok(());
            }
            let mut tmp = [0u16; 16];
            for k in 0..hn {
                tmp[k] = self.st.hand[k] as u16;
            }
            self.st.hand_len = 0;
            self.move_cards(&tmp[..hn], MovePos::Grave, false)
        } else {
            self.discard_hand_ov()
        }
    }

    pub(super) fn move_cards(&mut self, cards: &[u16], dest: MovePos, roll_upgrades: bool) -> FR {
        if cards.is_empty() { return Ok(()); }
        if cards.len() > MAX_CARDS {
            return self.move_cards_norm_ov(cards, dest, roll_upgrades);
        }
        if cards.len() > 1 {
            return self.move_cards_multi(cards, dest, roll_upgrades);
        }
        self.move_cards_body(cards, dest, roll_upgrades)
    }

    pub(super) fn move_cards_multi(&mut self, cards: &[u16], dest: MovePos, roll_upgrades: bool) -> FR {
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

    pub(super) fn move_cards_body(&mut self, cards: &[u16], dest: MovePos, roll_upgrades: bool) -> FR {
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
                let bound = self.deck_insert_bound();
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
    pub(super) fn move_cards_norm_ov(&mut self, cards: &[u16], dest: MovePos, roll_upgrades: bool) -> FR {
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
    pub(super) fn move_cards_overflow(&mut self, cards: &[u16], dest: MovePos, roll_upgrades: bool) -> FR {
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
                let bound = self.deck_insert_bound();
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
}
