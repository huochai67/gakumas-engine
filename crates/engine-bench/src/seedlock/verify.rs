//! Certification over the *whole* candidate set. A fast check may exclude
//! a contradiction. Only a completed pass and an exact replay may lock.
use super::replay::{replay_step_resilient, ReplayIssue};
use super::scan::{advance, instantiate_seed_engine, queue_after_burn, CandidateRuns, QueuePrefix};
use super::wire::{ReplayScreen, SimScreenCheck};
use super::{opening, opening_trace, SeedTracker, LARGE_REPLAY_BANK, OPENING_PASS_LIMIT};
use engine_core::arr;
use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

impl SeedTracker {
    /// Mathematically sound necessary-condition draw strips for large candidate banks.
    ///
    /// Proves that every seed surviving `replay_public_checked` must match each returned
    /// contiguous `q[start..start+len]` card-ID slice before the first non-top deck access,
    /// non-support-upgrade RNG call, select prompt, reshuffle, or post-draw hand inspection.
    fn proven_queue_strips(&self, deadline: Instant) -> Vec<(usize, usize, [u16; 16])> {
        use engine_core::{DECK_AUDIT_HAND_AFTER_DRAW, DECK_AUDIT_NONTOP, DECK_AUDIT_RNG};
        let Some((opening, after_screens)) = self.replay_screens.split_first() else { return Vec::new(); };
        if after_screens.len() != self.history.len() || self.history.is_empty() { return Vec::new(); }
        let Some(tpl) = self.template.as_ref() else { return Vec::new(); };
        if self.candidates.is_empty() { return Vec::new(); }

        // Refuse if any deck card has a non-empty MoveToHand trigger (could depend on drawn card ID).
        for &c in &tpl.pools.deck {
            let card = tpl.card(c);
            for up in [card.upgrade_count(), card.upgrade_count() + 1] {
                let row = tpl.master.card(card.id(), up);
                if engine_core::s(&row["moveEffectTriggerType"]) == "ProduceCardMoveEffectTriggerType_Hand"
                    && !arr(&row["moveProduceExamEffectIds"]).is_empty()
                {
                    if opening_trace() { eprintln!("  [seedlock] prefilter skip: card {} has MoveToHand trigger", card.id()); }
                    return Vec::new();
                }
            }
        }

        // Find one opening-matching witness seed (candidates[0] may miss a T1 support-upgrade roll
        // or duplicate-ID customize match, whereas all surviving seeds must pass `opening.matches`).
        let mut witness = None;
        let stride = (self.candidates.len() / 64).max(1);
        let probe_keys = self.price_seeds.iter().copied()
            .chain(self.replay_hits.iter().copied().take(8))
            .chain((0..self.candidates.len().min(64)).map(|k| self.candidates[(k * stride) % self.candidates.len()]));
        for (sd, burn) in probe_keys {
            if Instant::now() >= deadline { return Vec::new(); }
            if let Some(b) = instantiate_seed_engine(tpl, sd, burn) {
                if opening.matches(&b) && b.unsupported.is_empty() {
                    witness = Some((sd, burn, b));
                    break;
                }
            }
        }
        let Some((s0, b0, mut board)) = witness else {
            if opening_trace() { eprintln!("  [seedlock] prefilter skip: no opening-matching witness in probe"); }
            return Vec::new();
        };

        // Verify the opening deck queue matches our fast generator element-for-element!
        let mut rng0 = s0.max(1);
        for _ in 0..b0 { advance(&mut rng0); }
        let (q0, q0_len) = if let Some(topup) = &self.topup {
            topup.remaining_queue(rng0)
        } else {
            let (q, n, _) = queue_after_burn(rng0, self.deck_len, &self.deck_id_idx, &self.is_init_flags, self.has_any_init, self.draw_cnt);
            (q, n)
        };
        if board.pools.deck.len() != q0_len {
            if opening_trace() { eprintln!("  [seedlock] prefilter skip: opening deck len {} != q0_len {}", board.pools.deck.len(), q0_len); }
            return Vec::new();
        }
        let code_of = |id: &str| -> Option<u16> {
            match &self.topup {
                Some(topup) => topup.code(id),
                None => self.id_map.get(id).copied(),
            }
        };
        for (i, &c) in board.pools.deck.iter().enumerate() {
            if code_of(board.card(c).id()) != Some(q0[i]) {
                if opening_trace() { eprintln!("  [seedlock] prefilter skip: opening deck[{}] mismatch", i); }
                return Vec::new();
            }
        }

        let hosted = self.online_auto_deck_hold();
        let allow_sup_up = board.has_support_upgrade_cards();
        let mut offset = 0usize;
        let mut strips = Vec::new();
        for (i, (step, after)) in self.history.iter().zip(after_screens).enumerate() {
            if Instant::now() >= deadline { break; }
            let before = &self.replay_screens[i];
            if !step.selects.is_empty() || hosted.is_some() && step.possible_silent_hand_hold(before) {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: select/silent_hold"); }
                break;
            }
            let pre_len = before.piles[0].len();
            let post_len = after.piles[0].len();
            if post_len > pre_len || board.pools.deck.len() != pre_len {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: deck grew or len mismatch"); }
                break;
            }
            let take = pre_len - post_len;
            let mut expected_popped = [0usize; 16];
            let mut strip_ids = [0u16; 16];
            if take > 0 {
                if take > 16 || take > after.hand.len() { break; }
                let drawn_faces = &after.hand[after.hand.len() - take..];
                // Reorder `board.pools.deck` so its top `take` cards match the observed drawn faces.
                let mut ok = true;
                for (slot, face) in drawn_faces.iter().enumerate() {
                    let Some(code) = code_of(face.id.as_ref()) else { ok = false; break; };
                    strip_ids[slot] = code;
                    let found = (slot..board.pools.deck.len())
                        .find(|&pos| face.matches(board.card(board.pools.deck[pos]), &board.master))
                        .or_else(|| allow_sup_up.then(|| {
                            (slot..board.pools.deck.len()).find(|&pos| {
                                let card = board.card(board.pools.deck[pos]);
                                card.id() == face.id.as_ref() && card.upgrade_count() <= face.up
                            })
                        }).flatten());
                    let Some(pos) = found else { ok = false; break; };
                    board.pools.deck.swap(slot, pos);
                    expected_popped[slot] = board.pools.deck[slot];
                }
                if !ok {
                    if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: drawn face not in deck"); }
                    break;
                }
            }
            let expected_tail: Vec<usize> = board.pools.deck[take..].to_vec();
            board.clear_deck_audit();
            if !replay_step_resilient(&mut board, step, hosted) {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: replay failed"); }
                break;
            }
            if !board.unsupported.is_empty() {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: unsupported"); }
                break;
            }
            let flags = board.deck_audit_flags();
            if (flags & (DECK_AUDIT_NONTOP | DECK_AUDIT_RNG | DECK_AUDIT_HAND_AFTER_DRAW)) != 0 {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: audit flags={flags}"); }
                break;
            }
            if board.pools.deck.len() != post_len || board.pools.deck != expected_tail {
                if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: tail mismatch"); }
                break;
            }
            if take > 0 {
                if board.pools.hand.len() < take { break; }
                let hand_tail = &board.pools.hand[board.pools.hand.len() - take..];
                if hand_tail != &expected_popped[..take] {
                    if opening_trace() && strips.is_empty() { eprintln!("  [seedlock] prefilter stop step {i}: hand tail mismatch"); }
                    break;
                }
                strips.push((offset, take, strip_ids));
                offset += take;
            }
            // Only continue to step `i + 1` if `board` matches `after` identically.
            if !after.matches(&board) { break; }
        }
        strips
    }

    /// Soundly narrow a large candidate bank (`> LARGE_REPLAY_BANK`) in milliseconds using
    /// proven top-draw queue strips before running exhaustive `replay_public_checked`.
    fn prefilter_large_bank(&mut self, deadline: Instant) {
        use rayon::prelude::*;
        let strips = self.proven_queue_strips(deadline);
        if strips.is_empty() || Instant::now() >= deadline { return; }
        let t0 = Instant::now();
        let before_n = self.candidates.len();
        let mut jumps: Vec<(u8, opening::Jump)> = Vec::new();
        for chunk in self.candidates.chunks(16384) {
            if Instant::now() >= deadline { return; }
            for &(_, b) in chunk {
                if !jumps.iter().any(|(jb, _)| *jb == b) {
                    jumps.push((b, opening::Jump::new(b as usize)));
                }
            }
        }
        let topup = self.topup.as_ref();
        let deck_len = self.deck_len;
        let deck_id_idx = &self.deck_id_idx;
        let is_init_flags = &self.is_init_flags;
        let has_any_init = self.has_any_init;
        let draw_cnt = self.draw_cnt;
        let prefix = if topup.is_none() {
            QueuePrefix::new(deck_id_idx, is_init_flags, draw_cnt, &strips)
        } else { None };
        let matches = |&(seed, burn): &(u32, u8)| {
            let rng = if let Some((_, j)) = jumps.iter().find(|(jb, _)| *jb == burn) {
                j.state(seed.max(1))
            } else {
                let mut r = seed.max(1);
                for _ in 0..burn { advance(&mut r); }
                r
            };
            if let Some(prefix) = &prefix { return prefix.matches(rng); }
            let (q, n) = if let Some(tu) = topup {
                tu.remaining_queue(rng)
            } else {
                let (q, n, _) = queue_after_burn(rng, deck_len, deck_id_idx, is_init_flags, has_any_init, draw_cnt);
                (q, n)
            };
            strips.iter().all(|&(start, len, ref ids)| q[..n].get(start..start + len) == Some(&ids[..len]))
        };
        // An interrupted chunk is not a rejection. Preserve every untested
        // key in order; a later complete replay must still account for it.
        let filtered: Vec<_> = self.candidates.par_chunks(2048).flat_map_iter(|chunk| {
            let expired = Instant::now() >= deadline;
            let matches = &matches;
            chunk.iter().copied().filter(move |key| expired || matches(key))
        }).collect();
        if filtered.len() < before_n {
            if opening_trace() {
                eprintln!(
                    "  [seedlock] proven-strip prefilter: {} -> {} ({} strip(s), {:.1}ms)",
                    before_n, filtered.len(), strips.len(), t0.elapsed().as_secs_f64() * 1000.0
                );
            }
            self.candidates = filtered;
            self.deal_index = None;
            self.replay_hits.clear();
            self.replay_fresh_start = 0;
            self.replay_cursor = 0;
            self.replay_pass_screens = 0;
        }
    }

    /// A search into the middle of the deck looks just like a top draw in the
    /// pile lengths. A raw suffix may therefore reject the true seed even on an
    /// ordinary opening; it cannot establish uniqueness. Replay the full bank.
    pub(super) fn sync_verified(&mut self, obs: &Value, deadline: Instant) {
        let Some(screen) = ReplayScreen::read(obs) else { self.retire_replay(); return; };
        if let Some(board) = self.locked_engine.as_ref() {
            if !screen.matches(board) { self.retire_replay(); }
            return;
        }
        if self.replay_screens.len() == self.history.len() {
            self.replay_screens.push(screen);
        } else if self.replay_screens.len() != self.history.len() + 1 || self.replay_screens.last() != Some(&screen) {
            self.retire_replay();
            return;
        }
        if self.scan_state.is_some() && (Instant::now() >= deadline || !self.advance_turn1_scan(deadline)) { return; }
        if self.candidates.is_empty() { self.retire_replay(); return; }
        if self.candidates.len() > LARGE_REPLAY_BANK && !self.history.is_empty() && Instant::now() < deadline {
            self.prefilter_large_bank(deadline);
            if self.candidates.is_empty() { self.retire_replay(); return; }
        }
        let generation = self.replay_screens.len();
        // An upgraded opening hand can be highly informative even without
        // another draw. Filter mid-sized banks on the compact simulator first.
        // For a very large bank wait for evidence from another command.
        let deadline = if self.candidates.len() > LARGE_REPLAY_BANK {
            if self.history.is_empty() && self.candidates.len() > OPENING_PASS_LIMIT { return; }
            // Once T2+ public hand evidence is available, grant a larger slice (up to 550ms)
            // so thread-detached zero-alloc replay finishes certifying large non-top-draw banks
            // (e.g. T1 DeckRandom inserts) on T2/T3 instead of dragging across 6 turns.
            let cur_turn = self.replay_screens.last().map_or(1, |s| s.turn);
            let cap_ms = if cur_turn >= 2 { 550 } else { 180 };
            deadline.min(Instant::now() + Duration::from_millis(cap_ms))
        } else { deadline };
        self.replay_fresh_start = self.replay_hits.len();
        while Instant::now() < deadline && (self.replay_cursor != 0 || self.replay_pass_screens < generation) {
            if self.candidates.len() == 1 {
                // The opening interval and all preceding rejection passes are complete.
                let (seed, burn) = self.candidates[0];
                let board = match self.replay_public_checked(seed, burn, Some(deadline)) {
                    Ok(e) => e,
                    Err((_, ReplayIssue::Unproven)) => {
                        self.replay_pass_screens = generation; // abstain until new public evidence
                        return;
                    }
                    Err((i, ReplayIssue::Rejected(reason))) => {
                        if opening_trace() { eprintln!("  [seedlock] final candidate rejected: screen {i}, {reason}"); }
                        self.retire_replay();
                        return;
                    }
                };
                self.lock_turn = Some(board.turn);
                self.locked_seed = Some(seed);
                self.locked_burn = Some(burn);
                if opening_trace() {
                    eprintln!("  [seedlock] LOCKED on T{} via public-replay (T1_scan={:.0}ms)", board.turn, self.scan_ms);
                }
                self.locked_engine = Some(board);
                self.deal_index = None;
                self.price_seeds.clear();
                self.candidates.clear();
                return;
            }
            let start = self.replay_cursor;
            let end = self.candidates.len();
            let Some(tpl) = self.template.as_ref() else { self.retire_replay(); return; };
            let mut jumps: Vec<(u8, opening::Jump)> = Vec::new();
            for &(_, b) in self.candidates[start..end].iter().step_by(((end - start) / 64).max(1)) {
                if !jumps.iter().any(|(jb, _)| *jb == b) {
                    jumps.push((b, opening::Jump::new(b as usize)));
                }
            }
            let batch_sz = if end - start > 4096 { 256u64 } else { 4u64 };
            let cursor = AtomicU64::new(start as u64);
            // T0.3.3: Bare-metal SimCore pre-screen for large candidate banks!
            // 100% sound necessary-condition filter (~10x faster than Engine+WireOverlay):
            // only survivors (typically 1-50 out of millions) pay for full Engine verification.
            let hosted = self.online_auto_deck_hold();
            let sim_tpl = if end - start >= 64
                && self.replay_screens.len() == self.history.len() + 1
            {
                engine_core::sim::SimCore::try_from_engine_with(
                    tpl,
                    engine_core::sim::NoopObserver,
                    engine_core::sim::ExplicitQueueSelect::default(),
                ).ok()
            } else {
                None
            };
            let sim_screens: Vec<SimScreenCheck> = if sim_tpl.is_some() {
                self.replay_screens.iter().map(SimScreenCheck::from_screen).collect()
            } else {
                Vec::new()
            };
            let sim_tpl_ref = sim_tpl.as_ref();
            let sim_screens_ref = &sim_screens;
            // A compact pass can rule out hypotheses, never certify them.
            // Avoid a full wire reconstruction for thousands of matching but
            // uninformative deals. Recheck a narrowed bank below, including
            // *every* survivor when it becomes small enough to be actionable.
            let compact_only = end > LARGE_REPLAY_BANK && sim_tpl_ref.is_some();
            let worker = || {
                let local_tpl = if !compact_only && end - start >= 64 { Some(tpl.detach_for_thread()) } else { None };
                let use_tpl = local_tpl.as_ref().unwrap_or(tpl);
                let mut board = use_tpl.clone();
                let mut sim_work = sim_tpl_ref.cloned();
                let mut hits = CandidateRuns::default();
                while Instant::now() < deadline {
                    let lo = cursor.fetch_add(batch_sz, Ordering::Relaxed) as usize;
                    if lo >= end { break; }
                    for &(seed, burn) in &self.candidates[lo..(lo + batch_sz as usize).min(end)] {
                        let jump = jumps.iter().find(|(jb, _)| *jb == burn).map(|(_, j)| j);
                        if let (Some(tpl_s), Some(sw)) = (sim_tpl_ref, sim_work.as_mut()) {
                            sw.reset_state_from(tpl_s);
                            // An interrupted Select may have left its queue armed.
                            *sw.selector_mut() = Default::default();
                            let rng = if let Some(j) = jump {
                                j.state(seed.max(1))
                            } else {
                                let mut r = seed.max(1);
                                for _ in 0..burn { advance(&mut r); }
                                r
                            };
                            sw.shuffle_deck_with_rng(rng);
                            let opening_ok = sw.fire_opening_audition_entry().is_ok();
                            if sw.unmodeled_len() == 0 {
                                if !opening_ok || !sim_screens_ref[0].matches(sw) {
                                    continue;
                                }
                                let mut sim_rejected = false;
                                for (step, scr) in self.history.iter().zip(&sim_screens_ref[1..]) {
                                    let held = !step.revealed_hold.is_empty();
                                    if held && hosted.is_none() { break; }
                                    // A response-free command usually has no Select at all.
                                    // Try strict execution first. Any missing hosted answer
                                    // goes through the silent-choice audit, never a rejection.
                                    sw.selector_mut().auto_deck_hold_init_len = None;
                                    sw.selector_mut().verify_hosted_hold = false;
                                    if hosted.is_some() && step.selects.is_empty()
                                        && (held || step.direct_hand_hold || step.action < -1 && scr.hand_len() > sw.hand_len()) {
                                        match scr.try_transfer(sw, step.action) {
                                            Some(true) => continue,
                                            Some(false) => sim_rejected = true,
                                            None => {}
                                        }
                                        break;
                                    }
                                    let step_ok = sw.step_with_selects(step.action, step.selects.clone()).is_ok();
                                    if sw.unmodeled_len() != 0 || (!step_ok && hosted.is_some()) {
                                        break; // conservative handoff
                                    }
                                    if !step_ok || !scr.matches(sw) {
                                        sim_rejected = true;
                                        break;
                                    }
                                }
                                if sim_rejected {
                                    continue;
                                }
                            }
                        }
                        if compact_only || !matches!(self.replay_public_checked_into(use_tpl, &mut board, seed, burn, jump, Some(deadline)), Err((_, ReplayIssue::Rejected(_)))) {
                            hits.values.push((seed, burn));
                        }
                    }
                    hits.finish_range();
                }
                hits
            };
            let threads = (end - start).div_ceil(8).min(24);
            let parts = if threads == 1 { vec![worker()] } else {
                std::thread::scope(|s| {
                    let workers: Vec<_> = (1..threads).map(|_| s.spawn(&worker)).collect();
                    let mut parts = Vec::with_capacity(threads);
                    parts.push(worker());
                    parts.extend(workers.into_iter().map(|w| w.join().unwrap()));
                    parts
                })
            };
            self.replay_cursor = (cursor.into_inner() as usize).min(end);
            if self.replay_cursor == start { return; }
            if start == 0 { self.replay_pass_screens = generation; }
            CandidateRuns::merge(parts, &mut self.replay_hits);
            if self.replay_cursor < end { return; }
            // Every survivor was checked through at least the first screen of
            // this pass. On a mixed-generation pass, refresh older survivors.
            self.replay_cursor = 0;
            if self.replay_hits.is_empty() && opening_trace() {
                let (seed, burn) = self.candidates[0];
                if let Err((i, issue)) = self.replay_public_checked(seed, burn, Some(deadline)) {
                    eprintln!("  [seedlock] strict replay rejected bank of {end}; sample: screen {i}, {}", issue.reason());
                }
            }
            std::mem::swap(&mut self.candidates, &mut self.replay_hits);
            self.deal_index = None; // Index offsets referred to the preceding bank.
            self.replay_hits.clear();
            self.replay_fresh_start = 0;
            debug_assert!(self.candidates.is_sorted());
            if self.candidates.is_empty() { self.retire_replay(); return; }
            if self.candidates.len() == 1 || (compact_only && self.candidates.len() <= LARGE_REPLAY_BANK) {
                self.replay_pass_screens = 0;
            }
        }
    }

    /// Offline explicit-root setup only. Finish pending work on the already
    /// observed screen, not another command. A complete ambiguous pass stays
    /// ambiguous; an interrupted pass never becomes a certificate.
    #[cfg(test)]
    pub(crate) fn finish_probe_audit(&mut self, obs: &Value, deadline: Instant) {
        while !self.failed && !self.is_locked() && Instant::now() < deadline {
            if self.scan_state.is_none() &&
                ((self.history.is_empty() && self.candidates.len() > OPENING_PASS_LIMIT)
                || (self.replay_cursor == 0 && self.replay_pass_screens == self.replay_screens.len())) {
                break;
            }
            self.sync_verified(obs, deadline);
        }
    }
}
