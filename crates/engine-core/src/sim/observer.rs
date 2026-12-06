//! Zero-cost `SimObserver` trait (`NoopObserver` for hot search/rollouts, `AuditObserver` for strict audit & replay).
use super::exec::FastErr;
use crate::{arr, b, data, n, s, Cell};
use std::sync::Arc;

/// Per-card audit identity metadata (lives ONLY in `AuditObserver`, never in `FastState`).
#[derive(Clone, Default, Debug)]
pub struct AuditCardMeta {
    pub guid: Option<Arc<str>>,
    pub fixed_deck_order: i32,
    pub uid: u32,
    pub entry_grows: Vec<Arc<str>>,
    pub dynamic_grow_ids: Vec<Arc<str>>,
}

/// Lightweight typed snapshot of one card in a pile for zero-JSON post-pop audit comparison.
#[derive(Clone, Debug)]
pub struct AuditCardSnap {
    pub form_idx: u16,
    pub guid: Option<Arc<str>>,
    pub up: i8,
    pub cust_count: i8,
    pub fixed_deck_order: i32,
}

impl AuditCardSnap {
    pub fn id<'a>(&self, master: &'a crate::Master) -> &'a str {
        master.fast().form_id_str(self.form_idx)
    }

    pub fn to_cell(&self, master: &crate::Master) -> Cell {
        let mut obj = data!({
            "id": self.id(master),
            "upgradeCount": self.up as i32,
            "customizeCount": self.cust_count as i32,
            "fixedDeckOrder": self.fixed_deck_order,
        });
        if let Some(g) = &self.guid {
            obj["guid"] = Cell::String(Arc::clone(g));
        }
        obj
    }
}

/// Lightweight typed board frame captured at post-pop / pre-effect (`limit_border > 0`).
#[derive(Clone, Default, Debug)]
pub struct AuditFrame {
    pub turn: i32,
    pub rng: u32,
    pub block: i32,
    pub stamina: i32,
    pub score: i32,
    pub score_by_attr: [i32; 3],
    pub review: i32,
    pub concentration: i32,
    pub enthusiastic: i32,
    pub full_power_point: i32,
    pub full_power_point_sum: i32,
    pub playable_value_add: i32,
    pub stance_ty: i8,
    pub stance_step: i8,
    pub stance_change_total: i16,
    pub played_turn_ordinal: usize,
    pub played_forced: bool,
    /// `[hand, deck, grave, lost, hold]`
    pub pools: [Vec<AuditCardSnap>; 5],
}

impl AuditFrame {
    pub fn to_cell(&self, master: &crate::Master) -> Cell {
        let pool_cell = |v: &[AuditCardSnap]| {
            Cell::array(v.iter().map(|c| c.to_cell(master)).collect())
        };
        data!({
            "turn": self.turn,
            "rng": { "state": self.rng },
            "block": self.block,
            "stamina": self.stamina,
            "score": self.score,
            "scoreByAttr": {
                "vocal": self.score_by_attr[0],
                "dance": self.score_by_attr[1],
                "visual": self.score_by_attr[2],
            },
            "status": {
                "review": self.review,
                "concentration": self.concentration,
                "enthusiastic": self.enthusiastic,
                "playableValueAdd": self.playable_value_add,
            },
            "fullPowerPoint": self.full_power_point,
            "fullPowerPointSum": self.full_power_point_sum,
            "stance": { "type": self.stance_ty as i32, "step": self.stance_step as i32 },
            "stanceChangeCount": { "total": self.stance_change_total as i32 },
            "pools": {
                "hand": pool_cell(&self.pools[0]),
                "deck": pool_cell(&self.pools[1]),
                "grave": pool_cell(&self.pools[2]),
                "lost": pool_cell(&self.pools[3]),
                "hold": pool_cell(&self.pools[4]),
            },
        })
    }
}

/// Complete per-play audit probe emitted by `AuditObserver`.
#[derive(Clone, Debug)]
pub struct AuditProbe {
    pub turn: i32,
    pub ordinal: usize,
    pub played_card: u16,
    pub played_guid: Option<Arc<str>>,
    pub played_forced: bool,
    pub after: AuditFrame,
    pub effect_states: Vec<Option<AuditFrame>>,
}

/// Pre-parsed entry from `opts["nativeCreatedCards"]`, shared across forks via `Arc`.
#[derive(Clone, Debug)]
pub struct NativeCreatedEntry {
    pub id: Arc<str>,
    pub upgrade_count: i32,
    pub guid: Option<Arc<str>>,
    pub first_seq: Cell,
}

impl NativeCreatedEntry {
    pub fn from_array(v: &Cell) -> Vec<Self> {
        arr(v)
            .iter()
            .map(|row| Self {
                id: Arc::from(s(&row["id"])),
                upgrade_count: n(&row["upgradeCount"]),
                guid: b(&row["guid"]).then(|| Arc::from(s(&row["guid"]))),
                first_seq: row["firstSeq"].clone(),
            })
            .collect()
    }
}

/// Saved per-play probe state for nested forced plays in `AuditObserver`.
#[derive(Clone, Default, Debug)]
pub struct AuditPlayGuard {
    pub ordinal: usize,
    pub prev_post_pop: Option<AuditFrame>,
    pub prev_effect_states: Option<Vec<Option<AuditFrame>>>,
}

/// Zero-cost simulation observer trait.
/// When `ENABLED == false` (`NoopObserver`), all associated types are ZST `()` (no `Drop`,
/// zero stack bytes, zero MSVC SEH overhead) and all hooks compile away completely.
pub trait SimObserver: Clone + Default {
    const ENABLED: bool = false;
    type PlayGuard: Default;
    type EffectPre;

    #[inline(always)]
    fn init_opening(
        &mut self,
        _native_created: &Cell,
        _require_identity: bool,
    ) {
    }

    #[inline(always)]
    fn set_opening_card_meta(
        &mut self,
        _card: u16,
        _guid: Option<Arc<str>>,
        _fixed_deck_order: i32,
        _dynamic_grow_ids: Vec<Arc<str>>,
    ) {
    }

    #[inline(always)]
    fn on_card_alloc(&mut self, _card: u16) {}

    #[inline(always)]
    fn on_card_dup(&mut self, _src: u16, _dst: u16) {}

    #[inline(always)]
    fn on_card_create_single(
        &mut self,
        _card: u16,
        _id: &str,
        _up: i32,
        _pos: &str,
    ) -> Result<(), FastErr> {
        Ok(())
    }

    #[inline(always)]
    fn on_card_create_batch_check(
        &mut self,
        _id: &str,
        _up: i32,
        _count: usize,
    ) -> Result<bool, FastErr> {
        Ok(false)
    }

    #[inline(always)]
    fn on_card_create_batch_bind(
        &mut self,
        _cards: &[u16],
        _matched: bool,
        _id: &str,
        _up: i32,
        _pos: &str,
        _pools: [&[u16]; 5],
    ) {
    }

    #[inline(always)]
    fn on_card_played(
        &mut self,
        _turn: i32,
        _card: u16,
        _up: i32,
        _stamina_cost: i32,
        _review_cost: i32,
        _free: bool,
        _forced: bool,
    ) {
    }

    #[inline(always)]
    fn current_turn_ordinal(&self, _turn: i32) -> usize {
        0
    }

    #[inline(always)]
    fn on_play_begin(&mut self, _turn: i32, _limit_border: i32) -> Self::PlayGuard {
        Self::PlayGuard::default()
    }

    #[inline(always)]
    fn on_effect_pre<F: FnOnce() -> AuditFrame>(
        &mut self,
        _limit_border: i32,
        _snap: F,
    ) -> Self::EffectPre {
        unreachable!("only called when O::ENABLED")
    }

    #[inline(always)]
    fn on_effect_post(
        &mut self,
        _pre: Self::EffectPre,
        _is_root: bool,
        _set_terminal: bool,
        _is_score_limit: bool,
    ) {
    }

    #[inline(always)]
    fn on_play_post_pop<F: FnOnce() -> AuditFrame>(&mut self, _snap: F) {}

    #[inline(always)]
    fn on_play_end(
        &mut self,
        _turn: i32,
        _card: u16,
        _forced: bool,
        _guard: Self::PlayGuard,
        _hit_limit: bool,
    ) -> Result<(), FastErr> {
        Ok(())
    }

    #[inline(always)]
    fn on_play_abort(&mut self, _guard: Self::PlayGuard) {}

    #[inline(always)]
    fn on_unmodeled(&mut self, _what: &str) {}

    #[inline(always)]
    fn set_error(&mut self, _msg: String) {}

    #[inline(always)]
    fn card_audit_info(&self, _card: u16) -> (Option<Arc<str>>, i32) {
        (None, 0)
    }

    #[inline(always)]
    fn played_tail_info(&self, _turn: i32) -> (usize, bool) {
        (0, false)
    }

    #[inline(always)]
    fn take_error(&mut self) -> Option<String> {
        None
    }

    #[inline(always)]
    fn on_deck_audit(&mut self, _flag: u8) {}

    #[inline(always)]
    fn deck_audit_flags(&self) -> u8 {
        0
    }

    #[inline(always)]
    fn clear_deck_audit(&mut self) {}

    #[inline(always)]
    fn set_in_support_upgrade_roll(&mut self, _v: bool) {}

    #[inline(always)]
    fn on_rng_draw(&mut self) {}

    #[inline(always)]
    fn on_grow_applied(&mut self, _card: u16, _gid: u16) {}

    #[inline(always)]
    fn on_grow_granted(&mut self, _card: u16, _gid: u16) {}
}

/// Zero-sized no-op observer used by `FastEngine` and all hot search/rollout engines.
#[derive(Clone, Copy, Default, Debug)]
pub struct NoopObserver;

impl SimObserver for NoopObserver {
    const ENABLED: bool = false;
    type PlayGuard = ();
    type EffectPre = ();

    #[inline(always)]
    fn on_effect_pre<F: FnOnce() -> AuditFrame>(&mut self, _limit_border: i32, _snap: F) -> () {}
}

/// Full strict-audit observer capturing per-card GUID/fixedDeckOrder metadata, native created-card
/// identity verification, played history, unmodeled rule diagnostics, and typed post-pop probes.
#[derive(Clone, Default, Debug)]
pub struct AuditObserver {
    pub card_meta: Vec<AuditCardMeta>,
    pub next_uid: u32,
    pub native_created_cards: Arc<Vec<NativeCreatedEntry>>,
    pub native_created_cursor: usize,
    pub native_created_used: usize,
    pub native_created_applied: bool,
    pub require_native_created_identity: bool,
    pub native_created_missing: Vec<(String, i32, String)>,
    pub played: Vec<(i32, u16, bool)>,
    pub played_detail: Vec<crate::Played>,
    pub probes: Vec<AuditProbe>,
    pub unsupported: Vec<String>,
    pub last_error: Option<String>,
    pub setup_dynamic_grows_from_initial: bool,
    pub deck_audit: u8,
    pub in_support_upgrade_roll: bool,
    pub applied_grows: Vec<(u16, u16)>,
    pub granted_grows: Vec<(u16, u16)>,
    pub dup_sources: Vec<(u16, u16)>,

    // Active play probe state (saved/restored across nested forced plays via AuditPlayGuard)
    active_post_pop: Option<AuditFrame>,
    active_effect_states: Option<Vec<Option<AuditFrame>>>,
    terminal_effect_state: Option<AuditFrame>,
}

impl AuditObserver {
    pub fn ensure_meta(&mut self, card: u16) -> &mut AuditCardMeta {
        let idx = card as usize;
        if self.card_meta.len() <= idx {
            self.card_meta.resize_with(idx + 1, AuditCardMeta::default);
        }
        &mut self.card_meta[idx]
    }

    pub fn meta(&self, card: u16) -> Option<&AuditCardMeta> {
        self.card_meta.get(card as usize)
    }

    pub fn guid_of(&self, card: u16) -> Option<&str> {
        self.card_meta.get(card as usize)?.guid.as_deref()
    }

    pub fn guid_arc_of(&self, card: u16) -> Option<Arc<str>> {
        self.card_meta.get(card as usize)?.guid.clone()
    }

    pub fn fixed_deck_order_of(&self, card: u16) -> i32 {
        self.card_meta
            .get(card as usize)
            .map_or(0, |m| m.fixed_deck_order)
    }

    pub fn set_card_meta(
        &mut self,
        card: u16,
        guid: Option<Arc<str>>,
        fixed_deck_order: i32,
        dynamic_grow_ids: Vec<Arc<str>>,
    ) {
        let m = self.ensure_meta(card);
        m.guid = guid;
        m.fixed_deck_order = fixed_deck_order;
        m.dynamic_grow_ids = dynamic_grow_ids;
    }

    pub fn stamp_card(&mut self, card: u16) {
        let next = self.next_uid.max(1);
        let m = self.ensure_meta(card);
        if m.uid == 0 {
            m.uid = next;
            self.next_uid = next + 1;
        }
    }

    pub fn finalize_native_created_identity(&mut self) -> bool {
        let applied = self.native_created_missing.is_empty()
            && self.native_created_cursor >= self.native_created_cards.len();
        self.native_created_applied = applied;
        applied
    }

    pub fn take_probes(&mut self) -> Vec<AuditProbe> {
        std::mem::take(&mut self.probes)
    }

    fn note_missing_identity(&mut self, id: &str, up: i32, pos: &str) {
        self.native_created_applied = false;
        self.native_created_missing
            .push((id.to_owned(), up, pos.to_owned()));
    }
}

impl SimObserver for AuditObserver {
    const ENABLED: bool = true;
    type PlayGuard = AuditPlayGuard;
    type EffectPre = Option<AuditFrame>;

    fn init_opening(
        &mut self,
        native_created: &Cell,
        require_identity: bool,
    ) {
        self.next_uid = 1;
        self.require_native_created_identity = require_identity;
        let entries = NativeCreatedEntry::from_array(native_created);
        self.native_created_applied = entries.is_empty();
        self.native_created_cards = Arc::new(entries);
    }

    fn set_opening_card_meta(
        &mut self,
        card: u16,
        guid: Option<Arc<str>>,
        fixed_deck_order: i32,
        dynamic_grow_ids: Vec<Arc<str>>,
    ) {
        self.set_card_meta(card, guid, fixed_deck_order, dynamic_grow_ids);
    }

    fn on_card_alloc(&mut self, card: u16) {
        self.ensure_meta(card);
        self.stamp_card(card);
    }

    fn on_card_dup(&mut self, src: u16, dst: u16) {
        let (fdo, dyn_ids, entry_grows) = self
            .card_meta
            .get(src as usize)
            .map(|m| (m.fixed_deck_order, m.dynamic_grow_ids.clone(), m.entry_grows.clone()))
            .unwrap_or_default();
        let m = self.ensure_meta(dst);
        // Matches Card::duplicate(): clears uid & guid, preserves fixed_deck_order.
        m.guid = None;
        m.uid = 0;
        m.fixed_deck_order = fdo;
        m.dynamic_grow_ids = dyn_ids;
        m.entry_grows = entry_grows;
        self.stamp_card(dst);
        self.dup_sources.push((src, dst));
    }

    fn on_card_create_single(
        &mut self,
        card: u16,
        id: &str,
        up: i32,
        pos: &str,
    ) -> Result<(), FastErr> {
        let matched = self
            .native_created_cards
            .get(self.native_created_cursor)
            .filter(|e| e.id.as_ref() == id && e.upgrade_count == up);
        let Some(entry) = matched else {
            self.note_missing_identity(id, up, pos);
            if self.require_native_created_identity {
                self.last_error = Some(format!(
                    "missing native created-card identity for {id}#{up}"
                ));
                return Err(FastErr::MissingIdentity);
            }
            return Ok(());
        };
        let guid = entry.guid.clone();
        self.native_created_cursor += 1;
        self.native_created_used += 1;
        self.ensure_meta(card).guid = guid;
        Ok(())
    }

    fn on_card_create_batch_check(
        &mut self,
        id: &str,
        up: i32,
        count: usize,
    ) -> Result<bool, FastErr> {
        let cursor = self.native_created_cursor;
        let batch = self
            .native_created_cards
            .get(cursor..cursor + count)
            .is_some_and(|rows| {
                rows.iter().all(|r| {
                    r.id.as_ref() == id
                        && r.upgrade_count == up
                        && r.first_seq == rows[0].first_seq
                })
            });
        if self.require_native_created_identity && !batch {
            self.last_error = Some(format!(
                "missing native created-card identity batch for {id}#{up} x{count}"
            ));
            return Err(FastErr::MissingIdentity);
        }
        Ok(batch)
    }

    fn on_card_create_batch_bind(
        &mut self,
        cards: &[u16],
        matched: bool,
        id: &str,
        up: i32,
        pos: &str,
        pools: [&[u16]; 5],
    ) {
        if cards.is_empty() {
            return;
        }
        if matched {
            let mut next = self.native_created_cursor;
            let lo = cards[0];
            let hi = cards[cards.len() - 1];
            for pile in pools {
                for &c in pile {
                    if c < lo || c > hi {
                        continue;
                    }
                    if let Some(entry) = self.native_created_cards.get(next) {
                        if let Some(g) = &entry.guid {
                            let g = Arc::clone(g);
                            self.ensure_meta(c).guid = Some(g);
                        }
                    }
                    next += 1;
                }
            }
            self.native_created_cursor += cards.len();
            self.native_created_used += cards.len();
        } else {
            for _ in cards {
                self.note_missing_identity(id, up, pos);
            }
        }
    }

    fn on_card_played(
        &mut self,
        turn: i32,
        card: u16,
        up: i32,
        stamina_cost: i32,
        review_cost: i32,
        free: bool,
        forced: bool,
    ) {
        self.played.push((turn, card, forced));
        self.played_detail.push(crate::Played {
            turn,
            card: card as usize,
            upgrade_count: up,
            stamina_cost,
            review_cost,
            free,
            forced,
        });
    }

    fn current_turn_ordinal(&self, turn: i32) -> usize {
        self.played
            .iter()
            .rev()
            .take_while(|&&(t, _, _)| t == turn)
            .count()
    }

    fn on_play_begin(&mut self, turn: i32, limit_border: i32) -> AuditPlayGuard {
        let ordinal = self.current_turn_ordinal(turn);
        let prev_post_pop = self.active_post_pop.take();
        let prev_effect_states = self.active_effect_states.take();
        if limit_border > 0 {
            self.active_effect_states = Some(Vec::new());
        }
        AuditPlayGuard {
            ordinal,
            prev_post_pop,
            prev_effect_states,
        }
    }

    fn on_effect_pre<F: FnOnce() -> AuditFrame>(
        &mut self,
        limit_border: i32,
        snap: F,
    ) -> Option<AuditFrame> {
        if limit_border > 0 {
            Some(snap())
        } else {
            None
        }
    }

    fn on_effect_post(
        &mut self,
        mut pre: Option<AuditFrame>,
        is_root: bool,
        set_terminal: bool,
        is_score_limit: bool,
    ) {
        if is_root {
            if let Some(states) = self.active_effect_states.as_mut() {
                if (set_terminal || is_score_limit) && pre.is_some() {
                    states.push(pre.clone());
                } else {
                    states.push(pre.take());
                }
            }
        }
        if set_terminal || (is_score_limit && self.terminal_effect_state.is_none()) {
            if let Some(frame) = pre {
                self.terminal_effect_state = Some(frame);
            }
        }
    }

    fn on_play_post_pop<F: FnOnce() -> AuditFrame>(&mut self, snap: F) {
        self.active_post_pop = Some(snap());
    }

    fn on_play_end(
        &mut self,
        turn: i32,
        card: u16,
        forced: bool,
        guard: AuditPlayGuard,
        hit_limit: bool,
    ) -> Result<(), FastErr> {
        let mut post_pop = self.active_post_pop.take();
        if hit_limit && post_pop.is_none() {
            post_pop = self.terminal_effect_state.take();
        }
        self.terminal_effect_state = None;
        let effect_states = self.active_effect_states.take().unwrap_or_default();
        self.active_post_pop = guard.prev_post_pop;
        self.active_effect_states = guard.prev_effect_states;

        let Some(after) = post_pop else {
            self.last_error =
                Some("completed play has no post-pop or terminal effect frame".to_owned());
            return Err(FastErr::Illegal);
        };
        let played_guid = self.guid_arc_of(card);
        self.probes.push(AuditProbe {
            turn,
            ordinal: guard.ordinal,
            played_card: card,
            played_guid,
            played_forced: forced,
            after,
            effect_states,
        });
        Ok(())
    }

    fn on_play_abort(&mut self, guard: AuditPlayGuard) {
        self.terminal_effect_state = None;
        self.active_post_pop = guard.prev_post_pop;
        self.active_effect_states = guard.prev_effect_states;
    }

    fn on_unmodeled(&mut self, what: &str) {
        self.unsupported.push(what.to_owned());
    }

    fn set_error(&mut self, msg: String) {
        self.last_error = Some(msg);
    }

    fn card_audit_info(&self, card: u16) -> (Option<Arc<str>>, i32) {
        self.card_meta
            .get(card as usize)
            .map_or((None, 0), |m| (m.guid.clone(), m.fixed_deck_order))
    }

    fn played_tail_info(&self, turn: i32) -> (usize, bool) {
        let ordinal = self
            .played
            .iter()
            .filter(|&&(t, _, _)| t == turn)
            .count()
            .saturating_sub(1);
        let forced = self.played.last().is_some_and(|&(_, _, f)| f);
        (ordinal, forced)
    }

    fn take_error(&mut self) -> Option<String> {
        self.last_error.take()
    }

    #[inline]
    fn on_deck_audit(&mut self, flag: u8) {
        self.deck_audit |= flag;
    }

    #[inline]
    fn deck_audit_flags(&self) -> u8 {
        self.deck_audit
    }

    #[inline]
    fn clear_deck_audit(&mut self) {
        self.deck_audit = 0;
    }

    #[inline]
    fn set_in_support_upgrade_roll(&mut self, v: bool) {
        self.in_support_upgrade_roll = v;
    }

    #[inline]
    fn on_rng_draw(&mut self) {
        if !self.in_support_upgrade_roll {
            self.deck_audit |= crate::DECK_AUDIT_RNG;
        }
    }

    #[inline]
    fn on_grow_applied(&mut self, card: u16, gid: u16) {
        self.applied_grows.push((card, gid));
    }

    #[inline]
    fn on_grow_granted(&mut self, card: u16, gid: u16) {
        self.granted_grows.push((card, gid));
    }
}
