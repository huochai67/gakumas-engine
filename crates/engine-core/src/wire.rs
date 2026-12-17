//! Wire facade & cold `WireOverlay` connecting `Engine` (JSON/wire session API) directly to
//! `SimCore<AuditObserver, WireSelectMode>`.
//!
//! All rule execution (`step`, `step_with_selects`, `can_play_card`, `card_stats`,
//! `fire_opening_audition_entry`, `apply_command`, `replay_hosted_command`) executes exclusively
//! through `SimCore` and projects post-step state back into `Engine` while keeping
//! `Card::residual`, `Status::wire_extras`, and `StanceCounts::wire_extras` lossless.
use crate::context::{ForcePlay, MoveTargets};
use crate::enchant_state::{
    phase_name, EffectBinding, EnchantEffect, EnchantRule, Scheduled, ScheduledPhase, TriggerClause,
};
use crate::sim::exec::FastErr;
use crate::sim::master::{PhaseKind, NONE16};
use crate::sim::observer::{AuditCardMeta, AuditObserver, NativeCreatedEntry};
use crate::model::WireOverlay;
use crate::sim::select::{
    ExplicitQueueSelect, HistoryReplaySelect, HostedPicks, SelectDriver, SilentHostedSelect, WireSelectMode,
};
use crate::sim::state::{
    SimCore, CARD_ENCORE_REG, CARD_HOLD_RELEASE, ENC_CARD_PROVIDED, ENC_DEAD,
    ENC_ENCORE, ENC_FROM_DRINK, ENC_FROM_ITEM, ENC_IS_OPENING, ENC_PENDING, LAYER_TICK_ON_GRANT,
    LAYER_USES_TRUTHY, MAX_SCHED,
};
use crate::master_views::{
    clauses, grow_type, has_text, initial_card_check, resolve_enchant_effect, EnchantOptions,
    SearchView, TriggerInputs,
};
use crate::replay::{ChoicesByPlay, History};
use crate::status::Kind as StatusKind;
use crate::{
    Attr, C, Card, CardCosts, Cell, Enchant, Engine, Master, R, Stance, Status, StatusList, arr, b, data, n, refs, s, tail,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub(crate) type WireSim = SimCore<AuditObserver, WireSelectMode>;

fn build_audit_observer(e: &Engine) -> AuditObserver {
    let mut obs = AuditObserver::default();
    obs.card_meta = Vec::with_capacity(e.cards.len());
    obs.next_uid = e.x.next_uid.max(1) as u32;
    obs.native_created_cards = Arc::new(
        e.x.native_created_cards
            .iter()
            .map(|row| NativeCreatedEntry {
                id: Arc::from(s(&row["id"])),
                upgrade_count: n(&row["upgradeCount"]),
                guid: row["guid"].clone(),
                first_seq: row["firstSeq"].clone(),
            })
            .collect(),
    );
    obs.native_created_cursor = e.x.native_created_cursor;
    obs.native_created_used = e.x.native_created_used;
    obs.native_created_applied = e.x.native_created_applied;
    obs.require_native_created_identity = e.x.require_native_created_identity;
    obs.native_created_missing = e
        .x
        .native_created_missing
        .iter()
        .map(|row| {
            (
                s(&row["id"]).to_owned(),
                n(&row["upgradeCount"]),
                s(&row["position"]).to_owned(),
            )
        })
        .collect();
    obs.played = e
        .played
        .iter()
        .map(|p| (p.turn, p.card as u16, p.forced))
        .collect();
    obs.setup_dynamic_grows_from_initial = e.x.setup_dynamic_grows_from_initial;
    obs.deck_audit = e.x.deck_audit;
    obs.in_support_upgrade_roll = e.x.in_support_upgrade_roll;
    for card in &e.cards {
        let dynamic_grow_ids = card
            .dynamic_ids()
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(Arc::from))
            .collect();
        let entry_grows = card
            .entry_ids()
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(Arc::from))
            .collect();
        obs.card_meta.push(AuditCardMeta {
            guid: card.guid_cell(),
            generated: None,
            support_reverted: false,
            fixed_deck_order: card.fixed_deck_order(),
            uid: card.has_uid().then(|| card.uid_val() as u32).unwrap_or(0),
            entry_grows,
            dynamic_grow_ids,
        });
    }
    obs
}

fn build_wire_selector(e: &mut Engine) -> R<WireSelectMode> {
    // Do not consume caller choices when the board itself cannot execute yet.
    e.prepare_wire_sim().as_ref().map_err(|err| err.to_string())?;
    let choices = e.take_selectors();
    Ok(if e.x.history_actions.recorded()
        || e.x.move_targets.is_some()
        || e.x.hold_release_targets.is_some()
        || e.x.choices_by_play.enabled()
    {
        WireSelectMode::History(HistoryReplaySelect {
            history_actions: e.x.history_actions.clone(),
            history_cursor: e.x.native_history_cursor,
            history_ended: e.x.native_history_ended,
            choices_by_play: e.x.choices_by_play.clone(),
            move_targets: e.x.move_targets.clone(),
            hold_release_targets: e.x.hold_release_targets.clone(),
            explicit: choices.map(ExplicitQueueSelect::new).unwrap_or_default(),
            last_error: None,
        })
    } else if let Some(choices) = choices {
        WireSelectMode::Explicit(ExplicitQueueSelect::new(choices))
    } else {
        WireSelectMode::Auto
    })
}

fn import_wire_sim(e: &Engine) -> R<WireSim> {
    let mut observer = build_audit_observer(e);
    // Typed probes are enabled by default for direct corpus replay, not for
    // ordinary wire sessions. Detailed probes are scoped to audited transitions.
    observer.disable_probes();
    WireSim::try_from_engine_with(e, observer, WireSelectMode::Auto)
}

fn sim_cards_len<S: SelectDriver>(sim: &SimCore<AuditObserver, S>) -> usize {
    sim.st.n_cards as usize
        + sim
            .overflow
            .as_deref()
            .map_or(0, |ov| ov.extra_cards.len())
}

fn sim_sched_count<S: SelectDriver>(sim: &SimCore<AuditObserver, S>) -> usize {
    sim.st.n_sched as usize
        + sim
            .overflow
            .as_deref()
            .map_or(0, |ov| ov.extra_sched.len())
}

fn sim_sched_at<S: SelectDriver>(sim: &SimCore<AuditObserver, S>, idx: usize) -> &crate::sim::state::FastSched {
    if idx < MAX_SCHED {
        &sim.st.sched[idx]
    } else {
        &sim.overflow.as_deref().unwrap().extra_sched[idx - MAX_SCHED]
    }
}

fn write_counter(rows: &mut StatusList, kind: &str, value: i32, turns: i32, grant: i32) {
    let mut old = 0;
    let mut date = None;
    rows.update_kind(kind, |rows| {
        for row in rows.iter_mut().filter(|row| row.is_kind(kind)) {
            old = row.value();
            date = row.granted_turn_i64();
            row.set_value(0);
        }
        if value > 0 && old <= 0 {
            date = Some(i64::from(grant));
        }
        rows.push(Status::new(kind, kind, value, turns, date));
    });
}

impl crate::sim::observer::WireStatuses {
    fn capture(rows: &StatusList) -> Self {
        let layers = rows.iter().enumerate().filter_map(|(i, r)| {
            let k = StatusKind::parse(r.kind())?;
            (!matches!(k, StatusKind::review | StatusKind::concentration | StatusKind::enthusiastic
                | StatusKind::playableValueAdd)).then_some(i)
        }).collect();
        Self { rows: rows.clone(), layers }
    }

    pub(crate) fn counter(&mut self, kind: StatusKind, value: i32, grant: i32) {
        write_counter(&mut self.rows, kind.name(), value, 999, grant);
    }

    pub(crate) fn add_layer(&mut self, l: crate::sim::state::FastLayer, master: &Master, item: bool, early: bool) {
        let kind = StatusKind::from_u8(l.kind).unwrap();
        let search = (l.search_idx != NONE16).then(|| master.search_id_arc(l.search_idx as usize)).flatten();
        let mut row = Status::from_fast_layer(kind, l.value, i32::from(l.turns), i32::from(l.grant_turn),
            l.flags & LAYER_TICK_ON_GRANT != 0 && (!item || early), i32::from(l.uses), i32::from(l.used),
            l.flags & LAYER_USES_TRUTHY != 0, search);
        row.set_granted_turn_i64(i64::from(l.grant_turn));
        if item { row.mark_item_grant(); }
        self.layers.push(self.rows.len());
        self.rows.push(row);
    }

    pub(crate) fn remove_layer(&mut self, layer: usize) {
        self.rows.remove(self.layers.remove(layer));
        for index in &mut self.layers[layer..] { *index -= 1; }
    }

    fn retain_cold(&mut self, mut keep: impl FnMut(&mut Status) -> bool) {
        let mut layer = self.layers.iter_mut().peekable();
        let (mut index, mut removed) = (0, 0);
        self.rows.retain_mut(|row| {
            let retain = if layer.peek().is_some_and(|n| **n == index) {
                *layer.next().unwrap() -= removed;
                true
            } else {
                keep(row)
            };
            index += 1;
            removed += usize::from(!retain);
            retain
        });
    }

    pub(crate) fn tick(&mut self, turn: i32) {
        self.retain_cold(|row| {
            if row.ticks_on_grant() || row.granted_turn() != turn { row.set_turns(row.turns() - 1); }
            row.turns() > 0
        });
    }

    pub(crate) fn reset_aggressive(&mut self) {
        self.rows.update_k(StatusKind::enthusiastic, |rows| {
            for row in rows.iter_mut().filter(|r| r.is_k(StatusKind::enthusiastic)) { row.set_value(0); }
        });
    }

    pub(crate) fn add_playable(&mut self, add: i32, turn: i32, early: bool) {
        let k = StatusKind::playableValueAdd;
        if let Some(i) = self.rows.iter().position(|r| r.is_k(k) && r.value() > 0) {
            let row = &mut self.rows[i];
            row.set_value(row.value() + add);
        } else if add > 0 {
            let mut row = Status::new_k(k, add, 1, Some(i64::from(turn)));
            if early { row.mark_turn_start(); }
            if let Some(i) = self.rows.iter().position(|r| r.is_k(k)) { self.rows[i] = row; }
            else { self.rows.push(row); }
        }
    }

    pub(crate) fn spend_playable(&mut self) {
        let k = StatusKind::playableValueAdd;
        if let Some(i) = self.rows.iter().rposition(|r| r.is_k(k) && r.value() > 0) {
            let row = &mut self.rows[i];
            row.set_value(row.value() - 1);
            self.retain_cold(|r| !r.is_k(k) || r.value() > 0);
        }
    }

    fn project<S: SelectDriver>(&self, sim: &SimCore<AuditObserver, S>) -> StatusList {
        let mut rows = self.rows.clone();
        for (li, &i) in self.layers.iter().enumerate() {
            let fl = sim.layer_ref(li);
            let row = &rows[i];
            if row.value() != fl.value { rows[i].set_value(fl.value); }
            if rows[i].turns() != i32::from(fl.turns) { rows[i].set_turns(i32::from(fl.turns)); }
            if rows[i].used() != i32::from(fl.used) { rows[i].set_used(i32::from(fl.used)); }
            if rows[i].uses() != i32::from(fl.uses) { rows[i].set_uses(i64::from(fl.uses)); }
            let kind = StatusKind::from_u8(fl.kind).unwrap();
            if !rows[i].is_k(kind) { rows[i].set_projected_kind(kind); }
        }
        rows
    }
}

fn granted_operand(master: &Master, id: &Arc<str>, self_grant: bool) -> Cell {
    if self_grant {
        let g = master.row("ProduceCardGrowEffect", id);
        data!({"growType": g["effectType"], "value": n(&g["value"]), "effectId": ""})
    } else {
        let g = master.grow(id);
        data!({"growEffectId": Cell::String(Arc::clone(id)), "growType": g["growType"], "value": n(&g["value"]), "effectId": ""})
    }
}

fn project_state<S: SelectDriver>(sim: &SimCore<AuditObserver, S>, e: &mut WireOverlay) {
    let fm = sim.fm();

    // 1. Scalars
    e.turn = sim.st.turn;
    e.limit_turn = sim.st.limit_turn;
    e.limit_border = sim.st.limit_border;
    e.play_count = sim.st.play_count;
    e.play_per_turn = sim.st.play_per_turn;
    e.draw_per_turn = sim.st.draw_per_turn;
    e.max_stamina = sim.st.max_stamina;
    e.stamina = sim.st.stamina;
    e.block = sim.st.block;
    e.judge_parameter = sim.st.judge_parameter;
    e.turn_score = sim.st.turn_score;
    e.full_power_point = sim.st.full_power_point;
    e.full_power_point_sum = sim.st.full_power_point_sum;
    e.total_consume_stamina = sim.st.total_consume_stamina;
    e.block_consumption_sum = sim.st.block_consumption_sum;
    e.review_consumption_sum = sim.st.review_consumption_sum;
    e.concentration_consumption_sum = sim.st.concentration_consumption_sum;
    e.gimmick_enthusiastic = sim.st.gimmick_enthusiastic;
    e.gimmick_zeal = sim.st.gimmick_zeal;
    e.base_plays_spent = sim.st.base_plays_spent;
    e.boundary_card_score = sim.st.boundary_card_score;
    e.rng = sim.st.rng;
    e.stance = Stance {
        ty: sim.st.stance_ty as i32,
        step: sim.st.stance_step as i32,
    };
    e.stance_change_count.sync_from_array([
        sim.st.stance_counts[0] as i32,
        sim.st.stance_counts[1] as i32,
        sim.st.stance_counts[2] as i32,
        sim.st.stance_counts[3] as i32,
        sim.st.stance_counts[4] as i32,
        sim.st.stance_counts[5] as i32,
    ]);
    e.parameter = Attr {
        vocal: sim.st.param[0],
        dance: sim.st.param[1],
        visual: sim.st.param[2],
    };
    e.score_by_attr = Attr {
        vocal: sim.st.score_by_attr[0],
        dance: sim.st.score_by_attr[1],
        visual: sim.st.score_by_attr[2],
    };

    // 2. Pools & future_deck
    e.pools.hand.clear();
    for i in 0..sim.hand_len() {
        e.pools.hand.push(sim.pool_card_at(0, i) as usize);
    }
    e.pools.deck.clear();
    for i in 0..sim.deck_len() {
        e.pools.deck.push(sim.pool_card_at(1, i) as usize);
    }
    e.pools.grave.clear();
    for i in 0..sim.grave_len() {
        e.pools.grave.push(sim.pool_card_at(2, i) as usize);
    }
    e.pools.lost.clear();
    for i in 0..sim.lost_len() {
        e.pools.lost.push(sim.pool_card_at(3, i) as usize);
    }
    e.pools.hold.clear();
    for i in 0..sim.hold_len() {
        e.pools.hold.push(sim.pool_card_at(4, i) as usize);
    }
    e.future_deck.clear();
    e.panic_costs.clear();
    if let Some(ov) = sim.overflow.as_deref() {
        e.panic_costs.clone_from(&ov.panic_costs);
        for layer in &ov.future_deck {
            e.future_deck
                .push(layer.iter().map(|&c| c as usize).collect());
        }
    }

    // 3. Drinks
    let nd = sim.drinks_len().min(e.drinks.len());
    for i in 0..nd {
        e.drinks[i].uses = sim.drink_uses(i);
    }

    // 4. Physical cards (preserve residual / Arc sharing on untouched cards, append new cards)
    let old_cards_len = e.cards.len();
    let new_cards_len = sim_cards_len(sim);
    for ci in old_cards_len..new_cards_len {
        let fc = *sim.card_ref(ci as u16);
        let meta = sim.observer.meta(ci as u16);
        let generated = meta.and_then(|m| m.generated);
        let source = sim.observer.dup_sources.iter()
            .find(|&&(_, dst)| dst as usize == ci)
            .map(|&(src, _)| src as usize);
        let mut card = if let Some(src) = source {
            e.cards[src].duplicate()
        } else if let Some((fi, true)) = generated {
            let fi = fi as usize;
            Card::created(Arc::clone(&fm.form_ids[fi]), e.master.form_upgrade_at(fi), e.master.form_row(fi))
        } else {
            Card::fresh(
                Arc::clone(&fm.form_ids[fc.form_idx as usize]),
                fc.up as i32,
            )
        };
        if let Some((fi, false)) = generated {
            let fi = fi as usize;
            if card.has_support_upgrades() {
                card.clear_support_upgrades(e.master.form_upgrade_at(fi));
            }
            card.fill_copy_defaults(e.master.form_row(fi));
        }
        if fc.cust_count != 0 && card.customize_count() != fc.cust_count as i32 {
            card.set_customize_count(fc.cust_count as i32);
        }
        if let Some(meta) = meta {
            if b(&meta.guid) {
                card.set_guid(meta.guid.clone());
            }
            if source.is_none() && meta.fixed_deck_order != 0 {
                card.set_fixed_deck_order(meta.fixed_deck_order);
            }
            if meta.uid != 0 {
                card.set_uid(meta.uid as i32);
            }
            if !meta.dynamic_grow_ids.is_empty() && card.dynamic_ids().is_empty() {
                card.set_dynamic_ids(
                    meta.dynamic_grow_ids
                        .iter()
                        .map(|s| Cell::String(Arc::clone(s)))
                        .collect(),
                );
            }
        }
        card.bind_form(&e.master);
        e.cards.push(Arc::new(card));
    }

    for ci in 0..new_cards_len {
        let fc = *sim.card_ref(ci as u16);
        let cur = &e.cards[ci];
        if cur.id().is_empty() && ci < old_cards_len {
            continue;
        }
        let up_diff = cur.upgrade_count() != fc.up as i32;
        let base_up_diff = if fc.base_up >= 0 {
            cur.base_upgrade_count() != Some(fc.base_up as i32)
        } else {
            cur.base_upgrade_count().is_some()
        };
        let eff_lvl_diff = cur.effect_levels() != fc.effect_levels as i32;
        let normalize = fc.base_up < 0 && fc.effect_levels == 0 && !cur.support_normalized()
            && sim.observer.meta(ci as u16).is_some_and(|m| m.support_reverted);
        let intrinsic = (fc.added_grow_count & crate::sim::state::GROW_CUSTOM_LESSON_UNAPPLIED == 0)
            .then(|| sim.round.intrinsic_lessons.get(fc.intrinsic_lesson as usize)).flatten()
            .filter(|p| cur.custom_lesson_key() != Some(p.key.as_ref()));
        let lesson_diff = intrinsic.is_some() || cur.lesson_value_add() != i32::from(fc.lesson_val_add)
            || cur.lesson_hit_add() != i32::from(fc.lesson_hit_add);
        let move_diff = fc.move_used_turn >= 0
            && cur.move_effect_used_turn() != Some(i64::from(fc.move_used_turn));
        let hr = (fc.flags & CARD_HOLD_RELEASE) != 0;
        let hr_diff = cur.has_hold_release() != hr;
        let enc_reg = (fc.flags & CARD_ENCORE_REG) != 0;
        let enc_diff = cur.encore_registered() != enc_reg;
        let ge_target = (fc.growth_enchant != NONE16)
            .then(|| fm.enchant_ids.get(fc.growth_enchant as usize).cloned())
            .flatten();
        let ge_diff = ge_target
            .as_deref()
            .is_some_and(|id| cur.growth_enchant() != id);

        let has_sup = (fc.flags & crate::sim::state::CARD_HAS_SUPPORT) != 0;
        let sup_diff = cur.has_support_upgrades() != has_sup;
        let sup_ids_to_set = if has_sup && !cur.has_support_upgrades() {
            let mut sids = Vec::with_capacity(fc.support_len as usize);
            for k in 0..(fc.support_len as usize).min(4) {
                let id_idx = fc.support_ids[k];
                if let Some(sc) = e
                    .config
                    .support_cards
                    .iter()
                    .enumerate()
                    .find(|&(si, _)| {
                        si < sim.round.supports.len() && sim.round.supports[si].id_idx == id_idx
                    })
                    .map(|(_, sc)| sc)
                {
                    sids.push(sc["supportCardId"].clone());
                }
            }
            if sids.is_empty() {
                sids.push(data!("support"));
            }
            Some(sids)
        } else {
            None
        };
        if normalize || up_diff || base_up_diff || eff_lvl_diff || move_diff || hr_diff || enc_diff || ge_diff || sup_diff || lesson_diff {
            let cm = e.card_mut(ci);
            if let Some(p) = intrinsic {
                cm.set_custom_lesson(Arc::clone(&p.key), p.value, p.hits);
            }
            if cm.lesson_value_add() != i32::from(fc.lesson_val_add) {
                cm.add_lesson_value(i32::from(fc.lesson_val_add) - cm.lesson_value_add());
            }
            if cm.lesson_hit_add() != i32::from(fc.lesson_hit_add) {
                cm.add_lesson_hits(i32::from(fc.lesson_hit_add) - cm.lesson_hit_add());
            }
            if normalize || (fc.base_up < 0 && cm.base_upgrade_count().is_some()) {
                cm.clear_support_upgrades(fc.up as i32);
            } else {
                if up_diff {
                    cm.set_upgrade_count(fc.up as i32);
                }
                if fc.base_up >= 0 && cm.base_upgrade_count() != Some(fc.base_up as i32) {
                    cm.set_base_upgrade_count(fc.base_up as i32);
                }
                if eff_lvl_diff {
                    cm.set_effect_levels(fc.effect_levels as i32);
                }
            }
            if let Some(sids) = sup_ids_to_set {
                cm.set_support_upgrades(sids);
            } else if !has_sup && cm.has_support_upgrades() {
                cm.set_support_upgrades(Vec::new());
            }
            if move_diff {
                cm.set_move_effect_used_turn(fc.move_used_turn as i32);
            }
            if hr_diff {
                cm.set_hold_release(hr);
            }
            if enc_diff {
                cm.set_encore_registered(enc_reg);
            }
            if let Some(ge_id) = ge_target {
                if cm.growth_enchant() != ge_id.as_ref() {
                    cm.set_growth_enchant(ge_id);
                }
            }
        }
        // Rebind cached form index if upgrade changed
        if up_diff {
            let master = Arc::clone(&e.master);
            e.card_mut(ci).bind_form(&master);
        }
    }

    // Apply hosted grow grant labels + runtime added_grows recorded during this step
    for &(c, gid) in &sim.observer.granted_grows {
        let ci = c as usize;
        if ci < e.cards.len() {
            if let Some(id_arc) = fm.grow_id_strs.get(gid as usize) {
                e.card_mut(ci)
                    .record_grow_grant(&Cell::String(Arc::clone(id_arc)));
            }
        }
    }
    for &(c, gid, self_grant) in &sim.observer.applied_grows {
        let ci = c as usize;
        if ci < e.cards.len() {
            if let Some(id_arc) = fm.grow_id_strs.get(gid as usize) {
                let operand = granted_operand(&e.master, id_arc, self_grant);
                e.card_mut(ci).push_added_grow(operand);
            }
        }
    }

    // Scalar rows are historical writes, not a unique row per counter. Their
    // position among timed layers and individual grant clocks are observable.
    e.statuses = sim.observer.statuses.as_ref().unwrap().project(sim);

    // 6. Enchantments (update existing slots in-place; register newly appended runtime enchants)
    let old_ench_len = e.enchantments.len();
    let new_ench_len = sim.enchant_count();
    for ei in 0..old_ench_len.min(new_ench_len) {
        let fe = sim.enchant_ref(ei);
        if (fe.flags & ENC_DEAD) != 0 {
            if !e.enchantments[ei].is_null() {
                e.enchantments[ei].take();
            }
            continue;
        }
        if !e.enchantments[ei].is_null() {
            let charges = (fe.charges >= 0).then_some(fe.charges as i32);
            let pending = (fe.flags & ENC_PENDING) != 0;
            let count_turn = (fe.count_turn >= 0).then_some(fe.count_turn as i32);
            let last_start = (fe.last_start_turn >= 0).then_some(fe.last_start_turn as i32);
            let cur = &e.enchantments[ei];
            if cur.count != fe.count as i32
                || cur.charges != charges
                || cur.pending != pending
                || cur.registered_turn != fe.reg_turn as i32
                || cur.fired_turn != fe.fired_turn as i32
                || cur.fired_this_turn != fe.fired_this_turn as i32
                || cur.count_turn != count_turn
                || cur.last_start_play_turn != last_start
            {
                let em = &mut e.enchantments[ei];
                em.count = fe.count as i32;
                em.charges = charges;
                em.pending = pending;
                em.registered_turn = fe.reg_turn as i32;
                em.fired_turn = fe.fired_turn as i32;
                em.fired_this_turn = fe.fired_this_turn as i32;
                em.count_turn = count_turn;
                em.last_start_play_turn = last_start;
            }
        }
    }
    for ei in old_ench_len..new_ench_len {
        let fe = sim.enchant_ref(ei);
        if (fe.flags & ENC_DEAD) != 0 {
            e.enchantments.push(crate::Enchant::default());
            continue;
        }
        let eid = if (fe.flags & ENC_IS_OPENING) != 0 {
            sim.round
                .opening_enchant_ids
                .get(fe.def_idx as usize)
                .map(|s| s.as_ref())
                .unwrap_or("")
        } else {
            fm.enchant_ids
                .get(fe.def_idx as usize)
                .map(|s| s.as_ref())
                .unwrap_or("")
        };
        let owner = sim.enchant_owner(ei);
        let has_expiry = fe.expires_turn != i16::MAX;
        let opts = EnchantOptions {
            from_item: (fe.flags & ENC_FROM_ITEM) != 0,
            from_drink: (fe.flags & ENC_FROM_DRINK) != 0,
            charges: (fe.charges >= 0).then_some(fe.charges as i32),
            card: (owner != NONE16).then_some(owner as usize),
            card_provided: (fe.flags & ENC_CARD_PROVIDED) != 0,
            encore: (fe.flags & ENC_ENCORE) != 0,
            effect_turn: if has_expiry { 1 } else { 0 },
            per_turn_limit: fe.per_turn_limit as i32,
            ..Default::default()
        };
        let saved_turn = e.turn;
        if has_expiry {
            e.turn = fe.expires_turn as i32 - 1;
        }
        let pushed_idx = if !eid.is_empty() {
            e.register_subscription(eid, opts).ok().flatten()
        } else {
            None
        };
        e.turn = saved_turn;
        if let Some(slot_idx) = pushed_idx {
            let em = &mut e.enchantments[slot_idx];
            em.count = fe.count as i32;
            em.charges = (fe.charges >= 0).then_some(fe.charges as i32);
            em.pending = (fe.flags & ENC_PENDING) != 0;
            em.registered_turn = fe.reg_turn as i32;
            em.fired_turn = fe.fired_turn as i32;
            em.fired_this_turn = fe.fired_this_turn as i32;
            em.count_turn = (fe.count_turn >= 0).then_some(fe.count_turn as i32);
            em.last_start_play_turn =
                (fe.last_start_turn >= 0).then_some(fe.last_start_turn as i32);
        } else {
            e.enchantments.push(crate::Enchant::default());
        }
    }

    // 7. Scheduled timers
    let prev_sched = std::mem::take(&mut e.scheduled);
    let mut used_sched = vec![false; prev_sched.len()];
    let ns = sim_sched_count(sim);
    for si in 0..ns {
        let fs = sim_sched_at(sim, si);
        let phase_is_end = fs.phase == 1;
        let eff_idx = fs.effect_idx as usize;
        let source = match fs.src {
            1 => Some("item"),
            2 => Some("gimmick"),
            3 => Some("drink"),
            4 => Some("card"),
            5 => Some("enchant"),
            _ => None,
        };
        let inline_row = (fs.effect_idx & crate::sim::master::EFF_INLINE_BIT != 0)
            .then(|| sim.round.inline_effect_rows[(fs.effect_idx & !crate::sim::master::EFF_INLINE_BIT) as usize].as_ref().ok())
            .flatten();
        let matched = prev_sched.iter().enumerate().position(|(pi, sc)| {
            !used_sched[pi]
                && sc.at == fs.at_turn as i32
                && sc.source.as_deref() == source
                && matches!(sc.phase, ScheduledPhase::End) == phase_is_end
                && if let Some(row) = inline_row {
                    matches!(&sc.effect, EffectBinding::Inline(e) if &e.row == row)
                } else {
                    matches!(sc.effect, EffectBinding::Master(m) if m == eff_idx)
                }
        });
        if let Some(pi) = matched {
            used_sched[pi] = true;
            e.scheduled.push(prev_sched[pi].clone());
        } else {
            let phase = if phase_is_end {
                ScheduledPhase::End
            } else {
                ScheduledPhase::Start
            };
            let binding = if let Some(row) = inline_row {
                EffectBinding::inline(row.clone())
            } else if eff_idx < e.master.effects_len() {
                EffectBinding::Master(eff_idx)
            } else {
                continue;
            };
            e.scheduled.push(Scheduled {
                at: fs.at_turn as i32,
                phase,
                effect: binding,
                source: source.map(Arc::from),
            });
        }
    }

    // 8. Played, probes, unsupported, context & selector state
    e.played.extend(sim.observer.played_detail.iter().cloned());
    if !sim.observer.unsupported.is_empty() {
        e.unsupported.extend(sim.observer.unsupported.iter().cloned());
    }
    e.x.unsupported_items.extend(sim.observer.unsupported_items.iter().cloned());
    e.x.unsupported_drinks.extend(sim.observer.unsupported_drinks.iter().cloned());
    e.x.deck_audit = sim.observer.deck_audit;
    e.x.auto_ended = sim.st.auto_ended;
    e.x.deferred_aggressive = sim.st.deferred_aggressive;
    let lp = sim.last_played();
    e.x.last_played_card = (lp != NONE16).then_some(lp as usize);
    e.x.turn_start_limit_turn = (sim.st.turn_start_limit_turn >= 0)
        .then_some(sim.st.turn_start_limit_turn as i32);
    e.x.full_power_payout_additive_paid_turn =
        (sim.st.fp_payout_paid_turn >= 0).then_some(sim.st.fp_payout_paid_turn as i32);
    e.x.next_uid = sim.observer.next_uid as i32;
    e.x.native_created_cursor = sim.observer.native_created_cursor;
    e.x.native_created_used = sim.observer.native_created_used;
    e.x.native_created_applied = sim.observer.native_created_applied;
    e.x.native_created_missing = sim
        .observer
        .native_created_missing
        .iter()
        .map(|(id, up, pos)| data!({"id": id.as_str(), "upgradeCount": *up, "position": pos.as_str()}))
        .collect();

    // Sync gimmick tracking arrays
    let ng = sim.round.gimmicks.len();
    if ng > 0 {
        e.x.gimmick_done.resize(ng, false);
        e.x.gimmick_turn_fired.resize(ng, false);
        e.x.gimmick_uses.resize(ng, None);
        for i in 0..ng {
            if i < 16 {
                e.x.gimmick_done[i] = (sim.st.gimmick_done & (1u16 << i)) != 0;
                e.x.gimmick_turn_fired[i] = (sim.st.gimmick_turn_fired & (1u16 << i)) != 0;
                e.x.gimmick_uses[i] =
                    (sim.st.gimmick_uses[i] >= 0).then_some(sim.st.gimmick_uses[i] as i32);
            } else if let Some(ov) = sim.overflow.as_deref() {
                let oi = i - 16;
                if oi < ov.extra_gimmick_done.len() {
                    e.x.gimmick_done[i] = ov.extra_gimmick_done[oi];
                }
                if oi < ov.extra_gimmick_turn_fired.len() {
                    e.x.gimmick_turn_fired[i] = ov.extra_gimmick_turn_fired[oi];
                }
                if oi < ov.extra_gimmick_uses.len() {
                    e.x.gimmick_uses[i] =
                        (ov.extra_gimmick_uses[oi] >= 0).then_some(ov.extra_gimmick_uses[oi] as i32);
                }
            }
        }
    }

    // Sync turn_used_support_cards
    e.x.turn_used_support_cards.clear();
    for (i, sc) in e.config.support_cards.iter().enumerate() {
        if i < sim.round.supports.len() {
            let idx = sim.round.supports[i].id_idx;
            if idx < 16 && (sim.st.turn_used_supports & (1u16 << idx)) != 0 {
                let id_cell = sc["supportCardId"].clone();
                if !e.x.turn_used_support_cards.contains(&id_cell) {
                    e.x.turn_used_support_cards.push(id_cell);
                }
            }
        }
    }

    // Sync pending_force_plays & pending_grows
    e.x.pending_force_plays.clear();
    for i in 0..sim.st.force_play_len as usize {
        let (c, fl) = sim.st.force_plays[i];
        e.x.pending_force_plays.push_back(ForcePlay {
            card: c as usize,
            free: (fl & 1) != 0,
            command_owned: (fl & 2) != 0,
        });
    }
    if let Some(ov) = sim.overflow.as_deref() {
        for &(c, fl) in &ov.extra_force_plays {
            e.x.pending_force_plays.push_back(ForcePlay {
                card: c as usize,
                free: (fl & 1) != 0,
                command_owned: (fl & 2) != 0,
            });
        }
    }
    e.x.pending_grows.clear();
    for i in 0..sim.st.pending_grows_len as usize {
        let (c, gidx, self_grant) = sim.st.pending_grows[i];
        if let Some(id_arc) = fm.grow_id_strs.get(gidx as usize) {
            e.x.pending_grows
                .push((c as usize, granted_operand(&e.master, id_arc, self_grant)));
        }
    }
    if let Some(ov) = sim.overflow.as_deref() {
        for &(c, gidx, self_grant) in &ov.extra_pending_grows {
            if let Some(id_arc) = fm.grow_id_strs.get(gidx as usize) {
                e.x.pending_grows
                    .push((c as usize, granted_operand(&e.master, id_arc, self_grant)));
            }
        }
    }

    if let Some(cursor) = sim.selector.native_history_cursor() {
        e.x.native_history_cursor = cursor;
    }
}

/// Project a transient, nested audit frame from the start-of-command baseline.
/// Its event buffers remain private to the in-flight simulation.
pub(crate) fn project_audit_snapshot<S: SelectDriver>(
    sim: &SimCore<AuditObserver, S>,
    baseline: &Engine,
    full: bool,
) -> Cell {
    let mut frame = baseline.clone();
    project_state(sim, Arc::make_mut(&mut frame.projection));
    frame.snapshot(full)
}

impl Engine {
    pub(crate) fn prepare_wire_sim(&mut self) -> &mut Result<Arc<WireSim>, Arc<str>> {
        if self.sim.is_none() {
            self.sim = Some(import_wire_sim(self).map(Arc::new).map_err(Arc::from));
        }
        self.sim.as_mut().unwrap()
    }

    fn wire_parts(&mut self) -> R<(&mut WireSim, &mut Arc<WireOverlay>)> {
        self.prepare_wire_sim();
        let core = self.sim.as_mut().unwrap().as_mut().map_err(|err| err.to_string())?;
        Ok((Arc::make_mut(core), &mut self.projection))
    }

    /// Read helpers may temporarily draw RNG for a random search predicate.
    /// Neither the draw nor its deck-audit bit belongs to the live command.
    fn query_wire<T>(&mut self, f: impl FnOnce(&mut WireSim) -> Result<T, FastErr>) -> R<T> {
        let (sim, _) = self.wire_parts()?;
        let rng = sim.st.rng;
        let audit = sim.observer.deck_audit;
        let result = f(sim).map_err(|err| sim.fast_err_to_string(err));
        sim.st.rng = rng;
        sim.observer.deck_audit = audit;
        result
    }

    fn transition<T>(
        &mut self,
        selector: WireSelectMode,
        f: impl FnOnce(&mut WireSim) -> Result<T, FastErr>,
    ) -> R<T> {
        let (sim, projection) = self.wire_parts()?;
        sim.selector = selector;
        if let Some(statuses) = sim.observer.statuses.as_mut() {
            statuses.rows = projection.statuses.clone();
        } else {
            sim.observer.statuses = Some(crate::sim::observer::WireStatuses::capture(&projection.statuses));
        }
        if projection.audit {
            sim.observer.enable_wire_audit(projection);
        }
        let result = f(sim).and_then(|value| sim.selector.verify_choices().map(|()| value));
        if projection.audit {
            sim.observer.disable_probes();
        }

        let wire = Arc::make_mut(projection);
        if wire.audit {
            wire.x.current_effect_id.clone_from(&sim.observer.current_effect_id);
        }
        project_state(sim, wire);
        let result = result.map_err(|err| {
            if let Some(prompt) = sim.selector.take_pending_prompt() {
                prompt.format_with(|candidate, id| {
                    if candidate.handle == NONE16 {
                        Card::fresh(id, i32::from(candidate.up)).to_cell()
                    } else {
                        wire.cards[candidate.handle as usize].to_cell()
                    }
                })
            } else {
                sim.fast_err_to_string(err)
            }
        });
        if let Some(h) = sim.selector.as_history() {
            wire.x.native_history_ended = h.history_ended;
            wire.x.move_targets = h.move_targets.clone();
            wire.x.hold_release_targets = h.hold_release_targets.clone();
        }
        sim.selector = WireSelectMode::Auto;
        let obs = &mut sim.observer;
        wire.probes.extend(obs.probes.drain(..).map(|probe| probe.to_wire_cell()));
        wire.audit_log.append(&mut obs.audit_log);
        obs.played_detail.clear();
        obs.applied_grows.clear();
        obs.granted_grows.clear();
        obs.dup_sources.clear();
        obs.unsupported.clear();
        obs.unsupported_items.clear();
        obs.unsupported_drinks.clear();
        result.and_then(|value| self.verify_strict_warnings().map(|()| value))
    }

    fn execute_wire(
        &mut self,
        selector: WireSelectMode,
        f: impl FnOnce(&mut WireSim) -> Result<(), FastErr>,
    ) -> R {
        self.transition(selector, |sim| match f(sim) {
            Err(FastErr::ScoreLimit) => Ok(()),
            other => other,
        })
    }
}

fn step_action(sim: &mut WireSim, action: i32) -> Result<(), FastErr> {
    match action {
        -1 => sim.end_turn_wire(false, true),
        i if i >= 0 => sim.play_card_wire(i as usize, false),
        i => sim.use_drink_wire((-2_i64 - i as i64) as usize),
    }
}

pub(crate) fn exec_step_via_sim(e: &mut Engine, action: i32) -> R {
    if action < -1 && (-2_i64 - action as i64) as usize >= e.drinks.len() {
        return Err("invalid drink slot".into());
    }
    let selector = build_wire_selector(e)?;
    e.execute_wire(selector, |sim| step_action(sim, action))
}

pub(crate) fn exec_can_play_card_via_sim(e: &mut Engine, index: usize) -> R<bool> {
    if index >= e.pools.hand.len() {
        return Ok(false);
    }
    e.query_wire(|sim| Ok(sim.can_play_card(index)))
}

pub(crate) fn exec_card_stats_via_sim(e: &mut Engine, c: C) -> R<CardCosts> {
    e.query_wire(|sim| sim.card_stats_wire(c as u16))
}

pub(crate) fn exec_fire_opening_via_sim(e: &mut Engine) -> R {
    let selector = build_wire_selector(e)?;
    e.execute_wire(selector, WireSim::fire_opening_audition_entry)
}

impl Engine {
    /// Replay a completed command without an explicit Select or a later observation.
    /// Compare `issued` against forced answers and ranked transfers, never use it to pick.
    pub fn replay_hosted_command(
        &mut self,
        action: i32,
        initial_deck_len: usize,
        issued: Option<Vec<Vec<usize>>>,
    ) -> R<HostedPicks> {
        self.replay_hosted(action, SilentHostedSelect::new(initial_deck_len, issued))
    }

    /// When eliminating possible deals, request evidence for an unobserved
    /// hand transfer. Ranking the choices cannot resolve a physical ambiguity.
    pub fn replay_hosted_probe(&mut self, action: i32, initial_deck_len: usize) -> R<()> {
        let mut driver = SilentHostedSelect::new(initial_deck_len, None);
        driver.audit_hand = true;
        self.replay_hosted(action, driver).map(|_| ())
    }

    fn replay_hosted(&mut self, action: i32, driver: SilentHostedSelect) -> R<HostedPicks> {
        if action < -1 && (-2_i64 - action as i64) as usize >= self.drinks.len() {
            return Err("invalid drink slot".into());
        }
        self.transition(WireSelectMode::SilentHosted(driver), |sim| {
            match step_action(sim, action) {
                Ok(()) | Err(FastErr::ScoreLimit) => (),
                Err(err) => return Err(err),
            }
            let WireSelectMode::SilentHosted(sh) = &sim.selector else { unreachable!() };
            Ok(sh.finish_facts())
        })
    }
}

pub(crate) fn exec_apply_command_via_sim(e: &mut Engine, command: &Cell) -> R {
    // Command metadata belongs to the projection; changing it is not a request
    // to discard the gameplay core. Rule-affecting writes update both below.
    if e.audit {
        let wire = Arc::make_mut(&mut e.projection);
        wire.audit_log.clear();
        wire.probes.clear();
        if let Some(v) = command.get("moveTargets") {
            wire.x.move_targets = MoveTargets::capture(v);
        }
        if let Some(v) = command.get("holdReleaseTargets") {
            wire.x.hold_release_targets = MoveTargets::capture(v);
        }
        if let Some(v) = command.get("choicesByPlay") {
            wire.x.choices_by_play = ChoicesByPlay::capture(v);
        }
        if let Some(v) = command.get("historyActions") {
            wire.x.history_actions = History::capture(v);
        }
        if let Some(v) = command.get("historyCursor") {
            wire.x.native_history_cursor = n(v);
        }
        if b(&command["resetBoundaryScore"]) {
            wire.boundary_card_score = 0;
            if let Some(Ok(sim)) = e.sim.as_mut() {
                Arc::make_mut(sim).st.boundary_card_score = 0;
            }
        }
        if wire.x.history_actions.recorded() {
            if let Some(ty) = command["historyType"].as_i64() {
                let mut h = HistoryReplaySelect {
                    history_actions: wire.x.history_actions.clone(),
                    history_cursor: wire.x.native_history_cursor,
                    history_ended: wire.x.native_history_ended,
                    ..Default::default()
                };
                let result = h.consume_history(ty as i32).map(|_| ());
                wire.x.native_history_cursor = h.history_cursor;
                wire.x.native_history_ended = h.history_ended;
                result?;
            }
        }
    }
    if let Some(choices) = command.get("selects") {
        e.set_choices(crate::replay::selects(choices)?);
    }

    match s(&command["op"]) {
        "play" => {
            let index = command["index"]
                .as_u64()
                .ok_or("play needs a hand index")? as usize;
            if b(&command["free"]) || b(&command["forced"]) {
                return Err("forced plays are engine-internal".into());
            }
            let recorded = b(&command["recorded"]);
            if recorded && !e.audit {
                return Err("recorded replay requires an audit board".into());
            }
            let selector = build_wire_selector(e)?;
            e.execute_wire(selector, |sim| sim.play_card_wire(index, recorded))
        }
        "end" => {
            if !e.audit {
                return e.step(-1);
            }
            e.end_turn(command)
        }
        "drink" => {
            e.use_drink(s(&command["id"]))
        }
        "item" if e.audit => {
            let id = s(&command["id"]);
            let selector = build_wire_selector(e)?;
            e.execute_wire(selector, |sim| sim.use_item_wire(id, command))
        }
        "finalize" if e.audit => {
            let wire = Arc::make_mut(&mut e.projection);
            let applied = wire.x.native_created_missing.is_empty()
                && wire.x.native_created_cursor >= wire.x.native_created_cards.len();
            wire.x.native_created_applied = applied;
            if let Some(Ok(sim)) = &mut e.sim {
                Arc::make_mut(sim).observer.native_created_applied = applied;
            }
            if let Some(choices) = e.take_selectors() {
                if !choices.is_empty() {
                    return Err(format!("used 0/{} Selects", choices.len()));
                }
            }
            e.verify_strict_warnings()
        }
        other => Err(format!("invalid engine command: {other}")),
    }
}

// ============================================================================
// Engine wire-facade read-only queries, opening helpers, and SimCore bridges
// (replaces the retired turn/effects/enchants/gauges/pools/growth modules)
// ============================================================================

fn ratio_id(r: &Cell) -> Option<&Arc<str>> {
    if let Cell::String(id) = r {
        return Some(id);
    }
    if let Cell::String(id) = &r["id"] {
        if !id.is_empty() {
            return Some(id);
        }
    }
    if let Cell::String(id) = &r["produceCardId"] {
        Some(id)
    } else {
        None
    }
}

impl Engine {
    // --- Read-only board & status queries ---
    #[inline]
    pub fn has(&self, kind: &str) -> bool {
        self.statuses.has(kind)
    }
    #[inline]
    pub fn status_value(&self, kind: &str) -> i32 {
        self.statuses.value(kind)
    }
    #[inline]
    pub fn status_turns(&self, kind: &str) -> i32 {
        self.statuses.turns(kind)
    }
    #[inline]
    pub fn count_statuses(&self, kind: &str) -> i32 {
        self.statuses.count(kind)
    }
    #[inline]
    pub fn debuff_blocks(&self) -> i64 {
        self.statuses.iter().map(Status::debuff_blocks).sum()
    }
    pub fn set_status_value(&mut self, kind: &str, value: i32, turns: Option<i32>) {
        let turn = self.turn;
        if kind == "playableValueAdd" {
            if let Some(i) = self.statuses.iter().position(|r| r.is_kind(kind)) {
                if value <= 0 { self.statuses.remove(i); }
                else {
                    let row = &mut self.statuses[i];
                    row.set_value(value);
                    if let Some(t) = turns { row.set_turns(t); }
                }
            } else if value > 0 {
                self.statuses.push(Status::new(kind, kind, value, turns.unwrap_or(1), Some(i64::from(turn))));
            }
        } else {
            write_counter(&mut self.statuses, kind, value, turns.unwrap_or(999), turn);
        }
    }
    pub fn set_status_turns(&mut self, kind: &str, turns: i32) {
        if !self.has(kind) { return; }
        if turns <= 0 {
            self.statuses.retain(|r| !r.is_kind(kind));
        } else {
            self.statuses.update_kind(kind, |rows| {
                for row in rows.iter_mut().filter(|r| r.is_kind(kind)) { row.set_turns(turns); }
            });
        }
    }
    #[inline]
    pub fn playable_this_turn(&self) -> i32 {
        self.play_count
            + (self.play_per_turn - self.base_plays_spent).max(0)
            + self.statuses.value_k(StatusKind::playableValueAdd)
    }
    #[inline]
    pub fn lesson_buff_multiple(&self) -> f32 {
        self.statuses.multiple("lessonBuffMultiple", true)
    }
    #[inline]
    pub fn lesson_add_multiple(&self) -> f32 {
        self.statuses.multiple("lessonParameterMultiple", false)
    }
    pub fn parameter_multiplier(&self) -> f32 {
        crate::sim::exec::parameter_display_permil(
            &self.config.settings, self.stance.ty, self.stance.step,
            |k| self.statuses.has_k(k), |k| self.statuses.value_k(k), |k| self.statuses.turns_k(k),
        )
    }
    pub fn permil_for_turn(&self, turn: i32) -> i32 {
        let permils = &self.config.turn_permils;
        permils.get(turn.wrapping_sub(1) as usize).copied().flatten()
            .unwrap_or_else(|| permils.last().map_or(1000, |p| p.unwrap_or_default()))
    }
    #[inline]
    pub fn score_of(&self) -> i32 {
        let base = if self.config.turn_scoring {
            self.turn_score
        } else {
            self.judge_parameter
        };
        let Some(w) = self.config.judge_weights else {
            return base;
        };
        let v = base as f64
            + self.parameter.vocal as f64 * w[0]
            + self.parameter.dance as f64 * w[1]
            + self.parameter.visual as f64 * w[2];
        (v + 0.5).floor() as i32
    }
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.turn > self.limit_turn
            || (self.limit_border > 0 && self.score_of() >= self.limit_border)
    }
    pub fn is_initial_card(&self, c: C) -> R<bool> {
        let card = self.card(c);
        initial_card_check(&self.master, card.id(), card.upgrade_count(), Some(card))
    }

    // --- Read-only customization & search helpers ---
    fn normalized_grow(&self, gid: &Cell) -> Cell {
        let row = self.master.grow(s(gid));
        if row.is_null() {
            return Cell::Null;
        }
        if !row["growType"].is_null() {
            return row.clone();
        }
        data!({
            "growEffectId": gid.clone(),
            "growType": row["effectType"].clone(),
            "value": n(&row["value"]),
            "effectId": row["playProduceExamEffectId"].clone(),
            "targetEffectIds": row["targetPlayProduceExamEffectIds"].clone(),
            "triggerId": row["playProduceExamTriggerId"].clone(),
            "targetTriggerIds": row["targetPlayProduceExamTriggerIds"].clone(),
            "movePositionType": row["playMovePositionType"].clone(),
            "statusEnchantId": row["produceCardStatusEnchantId"].clone(),
        })
    }
    pub(crate) fn custom_operands(&self, c: C) -> R<Cell> {
        let card = self.card(c);
        if let Some(ids) = card.captured_ids() {
            if ids.is_empty() {
                return Ok(Cell::Null);
            }
            let id = card.id();
            let up = card.upgrade_count();
            let count = card.customize_count();
            let strs: Vec<&str> = ids.iter().map(s).collect();
            let mut mods = Vec::with_capacity(ids.len());
            if let Ok(Some(rebound)) = self.master.rebind_grows(id, up, count, &strs) {
                for gid in rebound {
                    let m = self.normalized_grow(&Cell::from(gid));
                    if m.is_null() {
                        return Err(format!("unresolved captured grow {gid} on {id}"));
                    }
                    mods.push(m);
                }
            } else {
                for gid in ids {
                    let m = self.normalized_grow(gid);
                    if m.is_null() {
                        return Err(format!("unresolved captured grow {gid} on {id}"));
                    }
                    mods.push(m);
                }
            }
            return Ok(data!({"modifiers": Cell::array(mods), "ambiguous": false, "pinned": true}));
        }
        let id = card.id();
        let up = card.upgrade_count();
        let count = card.customize_count();
        if count == 0 || self.master.card(id, up).is_null() {
            return Ok(Cell::Null);
        }
        let pin = self
            .config
            .grow_pins
            .as_object()
            .filter(|pins| !pins.is_empty())
            .and_then(|pins| pins.get(&format!("{id}#{up}#{count}")))
            .and_then(Cell::as_array);
        if let Some(pin) = pin {
            let mut mods = Vec::with_capacity(pin.len());
            for g in pin {
                let m = self.normalized_grow(g);
                if m.is_null() {
                    return Err(format!("unresolved pinned grow {g} on {id}"));
                }
                mods.push(m);
            }
            return Ok(data!({"modifiers": Cell::array(mods), "ambiguous": false, "pinned": true}));
        }
        let custom = self
            .master
            .customization(id, up, count, card.customize_path(false));
        if count > 0 && b(&custom["ambiguous"]) {
            return Ok(data!({"modifiers": [], "ambiguous": true, "pinned": false}));
        }
        Ok(custom.clone())
    }
    pub fn custom_modifiers(&self, c: C) -> R<Cell> {
        let cell = self.custom_operands(c)?;
        if cell.is_null() {
            Ok(data!({"modifiers": [], "ambiguous": false, "pinned": false}))
        } else {
            Ok(cell)
        }
    }
    pub(crate) fn stamp_cards(&mut self) {
        let mut next = self.x.next_uid.max(1);
        for c in 0..self.cards.len() {
            if !self.cards[c].has_uid() {
                self.card_mut(c).set_uid(next);
                next += 1;
            }
        }
        self.x.next_uid = next;
    }

    // --- Read-only search evaluation (used by seedlock/opening/expanded.rs & tests) ---
    pub fn candidates_for(&mut self, row: &Cell) -> R<Vec<C>> {
        self.candidates_in(SearchView::raw(row))
    }
    pub(crate) fn candidates_in(&mut self, search: SearchView<'_>) -> R<Vec<C>> {
        let row = search.row;
        let pos = s(&row["cardPositionType"]);
        if has_text(pos, "RandomPool") || has_text(pos, "Pool") {
            let pool_id = row["produceCardRandomPoolId"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| s(&row["produceCardPoolId"]));
            let master = Arc::clone(&self.master);
            let cfg = Arc::clone(&self.config);
            let pool_row = master.row("ProduceCardPool", pool_id);
            let ratios = arr(&pool_row["produceCardRatios"]);
            let plan = cfg.plan_type.as_ref();
            let mut out = Vec::new();
            for r in ratios {
                let Some(id) = ratio_id(r) else { continue };
                let up = n(&r["upgradeCount"]);
                let copies = n(&r["ratio"]).max(0) as usize;
                if copies == 0 {
                    continue;
                }
                let card_row = master.card(id, up);
                if card_row.is_null() {
                    continue;
                }
                let card_plan = s(&card_row["planType"]);
                let plan_ok = card_plan.is_empty()
                    || card_plan.ends_with("Common")
                    || card_plan.ends_with("Unknown")
                    || plan.is_empty()
                    || card_plan == plan
                    || card_plan.ends_with(plan)
                    || cfg.plan_whitelist.iter().any(|w| w.as_ref() == id.as_ref());
                if !plan_ok
                    || cfg.card_blacklist.iter().any(|bl| bl.as_ref() == id.as_ref())
                {
                    continue;
                }
                if !search.matches_ticket(&master, id, up)? {
                    continue;
                }
                for _ in 0..copies {
                    let h = self.add_physical_card(Card::fresh(Arc::clone(id), up));
                    out.push(h);
                }
            }
            let limit = n(&row["limitCount"]);
            if limit > 0 {
                out.truncate(limit as usize);
            }
            return Ok(out);
        }
        let piles: Vec<&str> = if has_text(pos, "DeckAll") {
            vec!["hand", "deck", "grave", "lost", "hold"]
        } else if has_text(pos, "NotLost") {
            vec!["hand", "deck", "grave", "hold"]
        } else if has_text(pos, "DeckGrave") {
            vec!["deck", "grave"]
        } else if has_text(pos, "HandGrave") {
            vec!["hand", "grave"]
        } else if has_text(pos, "DeckHand") {
            vec!["deck", "hand"]
        } else if has_text(pos, "Hand") {
            vec!["hand"]
        } else if has_text(pos, "Grave") {
            vec!["grave"]
        } else if has_text(pos, "Lost") {
            vec!["lost"]
        } else if has_text(pos, "Hold") {
            vec!["hold"]
        } else {
            vec!["deck"]
        };
        let mut out = Vec::new();
        for p in piles {
            for &c in self.pools.get(p) {
                if search.matches_card(&self.master, self.card(c))? {
                    out.push(c);
                }
            }
        }
        let limit = n(&row["limitCount"]);
        if limit > 0 {
            out.truncate(limit as usize);
        }
        Ok(out)
    }
    pub fn search_count(&mut self, id: &str) -> R<i32> {
        let master = Arc::clone(&self.master);
        let sv = master.search_view(id);
        let hits = self.candidates_in(sv)?;
        if has_text(s(&sv.row["orderType"]), "Random") {
            for _ in 0..hits.len() {
                self.next_key();
            }
        }
        Ok(hits.len() as i32)
    }

    // --- Subscription & opening setup helpers ---
    pub fn register_enchant(&mut self, id: &str, opts: &Cell) -> R<Option<usize>> {
        self.register_subscription(id, opts.into())
    }
}

impl WireOverlay {
    pub(crate) fn register_subscription(
        &mut self,
        id: &str,
        opts: EnchantOptions<'_>,
    ) -> R<Option<usize>> {
        if id.is_empty() {
            return Ok(None);
        }
        let master = &self.master;
        let from_live = opts.live_trigger.is_some();
        let row = if from_live {
            &Cell::Null
        } else {
            master.enchant(id)
        };
        if row.is_null() && !from_live {
            return Ok(None);
        }
        let tid = opts
            .live_trigger
            .unwrap_or_else(|| s(&row["produceExamTriggerId"]));
        let tr = master.trigger(tid);
        let inputs = if tr.is_null() && from_live {
            TriggerInputs::captured(tid)
        } else {
            TriggerInputs::from_row(tr)
        };
        let from_item = opts.from_item;
        let reg = if from_item
            && arr(&tr["phaseTypes"])
                .iter()
                .any(|p| matches!(phase_name(s(p)), "ExamTurnInterval" | "ExamEndTurnInterval"))
        {
            0
        } else {
            self.turn
        };
        let watch = [
            ("exam_card_play_aggressive", "card_play_aggressive"),
            ("exam_parameter_buff", "parameter_buff"),
            ("exam_lesson_buff", "lesson_buff"),
            ("exam_review", "review"),
            ("exam_block", "block"),
            ("exam_full_power_point", "full_power_point"),
        ]
        .iter()
        .find(|(needle, _)| tid.contains(needle))
        .map_or("", |(_, watch)| *watch);
        let lower = tid.to_ascii_lowercase();
        let attr = lower
            .match_indices("lesson_")
            .find_map(|(i, _)| {
                ["vocal", "dance", "visual"]
                    .into_iter()
                    .find(|a| lower[i + 7..].starts_with(a))
            })
            .unwrap_or("");
        let sid = inputs.search_id;
        let sr = master.search(sid);
        let duration = opts.effect_turn;
        let expires = (duration > 0).then(|| {
            self.turn + duration
                - (from_live
                    || (!self.x.in_turn_end
                        && (self.x.in_turn_boundary
                            || self.x.in_turn_start
                            || self.x.turn_start_stance_transition))) as i32
        });
        let charges = opts.charges.or_else(|| {
            let c = n(&row["triggerCount"]);
            (c > 0).then_some(c)
        });
        let bind = |eid: &str| {
            if let Some(index) = master.effect_index(eid) {
                EnchantEffect::Bound(EffectBinding::Master(index))
            } else if let Some(resolved) = resolve_enchant_effect(master, eid, opts.captured_effects)
            {
                EnchantEffect::Bound(EffectBinding::inline(resolved))
            } else {
                EnchantEffect::Unknown(eid.into())
            }
        };
        let supplied = opts.effect_ids;
        let effects = if supplied.is_empty() {
            refs(&row["produceExamEffectIds"], "produceExamEffectId")
                .into_iter()
                .map(bind)
                .collect()
        } else {
            supplied.iter().map(|eid| bind(s(eid))).collect()
        };
        let fire_turns = opts.fire_turns.map(|turns| {
            turns
                .iter()
                .filter_map(|v| v.as_i64().and_then(|n| i32::try_from(n).ok()))
                .collect()
        });
        let mut fire_order = Vec::new();
        if let Some(table) = opts.fire_order.and_then(Cell::as_object) {
            for (key, rank) in table.iter() {
                let key: &str = key.as_ref();
                let Ok(turn) = key.parse::<i32>() else {
                    continue;
                };
                if !rank.is_null()
                    && !matches!(
                        key.as_bytes(),
                        [b'+', ..] | [b'0', _, ..] | [b'-', b'0', ..]
                    )
                {
                    fire_order.push((turn, n(rank)));
                }
            }
            fire_order.sort_unstable_by_key(|&(t, _)| t);
        }
        let field_sid = s(&tr["fieldStatusProduceCardSearchIds"][0]);
        let rule = EnchantRule {
            id: id.into(),
            trigger_id: tid.into(),
            phase: inputs.phase.into(),
            attribute: attr,
            value: inputs.value,
            from_item,
            from_drink: opts.from_drink,
            effects,
            grow_effect_ids: refs(&row["produceCardGrowEffectIds"], "id")
                .into_iter()
                .map(Into::into)
                .collect(),
            card: opts.card,
            card_provided: opts.card_provided,
            encore: opts.encore,
            per_turn_limit: opts.per_turn_limit,
            watch,
            lesson: s(&tr["lessonType"]).into(),
            field_status_type: tail(inputs.field_type).into(),
            field_status_value: inputs.field_value,
            field_status_search_id: field_sid.into(),
            field_status_search_idx: self.master.search_index(field_sid),
            play_search_id: sid.into(),
            play_search_idx: self.master.search_index(sid),
            play_search_is_self: sid.is_empty() || sr.is_null() || b(&sr["isSelf"]),
            expires_turn: expires,
            fire_turns,
            fire_order: fire_order.into_boxed_slice(),
            clauses: (!tr.is_null()).then(|| clauses(tr).map(TriggerClause::into_owned).collect()),
            has_negation: arr(&tr["fieldStatusCheckTypes"])
                .iter()
                .any(|v| s(v).ends_with("_Not")),
        };
        let slot = self.enchantments.len();
        self.enchantments.push(Enchant::new(rule, reg, charges));
        Ok(Some(slot))
    }
}

impl Engine {

    pub(crate) fn schedule_master(
        &mut self,
        delay: i32,
        effect: usize,
        source: Option<&str>,
        phase: &str,
    ) -> R {
        let at = self.turn + delay;
        self.scheduled.push(Scheduled {
            at,
            phase: ScheduledPhase::new(phase),
            effect: EffectBinding::Master(effect),
            source: source.map(Arc::from),
        });
        Ok(())
    }

    pub(crate) fn arm_card_growth(&mut self, cards: &[C]) -> R {
        for &c in cards {
            let card = self.card(c);
            let check = card.expected_growth_key();
            if card.growth_key() == Some(check as i64) {
                continue;
            }
            let up = card.upgrade_count();
            self.card_mut(c).set_growth_key(check);
            let custom = self.custom_operands(c)?;
            let card = &self.cards[c];
            let row = self.master.card(card.id(), up);
            let swap = arr(&custom["modifiers"])
                .iter()
                .find(|m| grow_type(m) == "CardStatusEnchantChange")
                .map(|m| &m["statusEnchantId"])
                .filter(|id| !s(id).is_empty());
            let Cell::String(eid) = swap.unwrap_or(&row["produceCardStatusEnchantId"]) else {
                continue;
            };
            let old: Arc<str> = Arc::from(card.growth_enchant());
            if eid.is_empty() || eid == &old {
                continue;
            }
            let erow = self.master.enchant(eid);
            if arr(&erow["produceCardGrowEffectIds"]).is_empty() {
                continue;
            }
            let eid = Arc::clone(eid);
            let initial = old.is_empty().then(|| card.initial_growth_counters(&eid));
            let old_count = n(&self.master.enchant(&old)["triggerCount"]);
            let mut prior = Enchant::default();
            if !old.is_empty() {
                for e in &mut self.enchantments {
                    if !e.is_null() && e.rule().card == Some(c) && e.rule().id.as_ref() == old.as_ref() {
                        let removed = e.take();
                        if prior.is_null() {
                            prior = removed;
                        }
                    }
                }
            }
            if let Some(i) = self.register_subscription(
                &eid,
                EnchantOptions {
                    card: Some(c),
                    card_provided: true,
                    ..Default::default()
                },
            )? {
                let turn = self.turn;
                let ench = &mut self.enchantments[i];
                if let Some(progress) = initial {
                    if let Some(count) = progress.phase {
                        ench.count = i32::from(count);
                        ench.count_turn = Some(turn);
                    }
                    if let Some(left) = &mut ench.charges {
                        *left = (*left - i32::from(progress.spent)).max(0);
                    }
                } else {
                    ench.inherit_progress(&prior, old_count);
                }
                ench.pending = false;
            }
            self.card_mut(c).set_growth_enchant(eid);
        }
        Ok(())
    }

    pub(crate) fn opening_item_effect_counts(&self, items: &Cell, status_effects: &Cell) -> Vec<Cell> {
        let Some(statuses) = status_effects.as_array() else {
            return Vec::new();
        };
        let mut groups: Vec<(String, Vec<&str>, Cell)> = Vec::new();
        for item in arr(items) {
            let item_id = item.as_str().unwrap_or_else(|| s(&item["id"]));
            for e in self.master.item_effects(item_id) {
                let count = n(&e["effectCount"]);
                if !s(&e["effectType"]).ends_with("ExamStatusEnchant") || count <= 0 {
                    continue;
                }
                let row = self.master.enchant(s(&e["produceExamStatusEnchantId"]));
                if row.is_null() {
                    continue;
                }
                let trig_id = s(&row["produceExamTriggerId"]);
                let ids = refs(&row["produceExamEffectIds"], "produceExamEffectId");
                if let Some((_, _, group)) = groups
                    .iter_mut()
                    .find(|(t, eff, _)| t == trig_id && *eff == ids)
                {
                    group["count"] = data!(n(&group["count"]) + count);
                } else {
                    let effects: Vec<_> = ids
                        .iter()
                        .map(|id| self.master.effect(id))
                        .filter(|e| !e.is_null())
                        .collect();
                    let group = data!({
                        "trigger": self.master.trigger(trig_id),
                        "count": count,
                        "remaining": 0,
                        "nativeCount": 0,
                        "effects": effects,
                    });
                    groups.push((trig_id.to_owned(), ids, group));
                }
            }
        }
        for st in statuses {
            let trig = s(&st["triggerId"]);
            for (t, ids, group) in &mut groups {
                if t == trig
                    && arr(&st["effects"])
                        .iter()
                        .map(|e| s(&e["id"]))
                        .eq(ids.iter().copied())
                {
                    group["remaining"] = data!(n(&group["remaining"]) + n(&st["uses"]).max(0));
                    group["nativeCount"] = data!(n(&group["nativeCount"]) + 1);
                    break;
                }
            }
        }
        groups.into_iter().map(|(_, _, g)| g).collect()
    }

    pub(crate) fn apply_entry_item_grows(&mut self, entry_grows: &Cell) -> R {
        let Some(entries) = entry_grows.as_object() else {
            return Ok(());
        };
        let master = Arc::clone(&self.master);
        let live: Vec<C> = self
            .pools
            .hand
            .iter()
            .chain(&self.pools.deck)
            .chain(&self.pools.grave)
            .chain(&self.pools.lost)
            .chain(&self.pools.hold)
            .copied()
            .collect();
        for (item, entry) in entries {
            let ids = arr(&entry["growIds"]);
            if ids.is_empty() {
                continue;
            }
            let mut mods = Vec::with_capacity(ids.len());
            for id in ids {
                let m = master.grow(s(id));
                if m.is_null() {
                    self.unmodeled(&format!("unresolved entry grow {id}"))?;
                    continue;
                }
                mods.push((s(id), m));
            }
            let mut lines = Vec::<(&str, i32)>::new();
            for target in arr(&entry["targets"]) {
                let id = s(&target["id"]);
                if id.is_empty() {
                    continue;
                }
                let passes = n(&target["passes"]).max(1);
                if let Some((_, v)) = lines.iter_mut().find(|(k, _)| *k == id) {
                    *v += passes;
                } else {
                    lines.push((id, passes));
                }
            }
            for (id, lines_cnt) in lines {
                let pool: Vec<C> = live
                    .iter()
                    .copied()
                    .filter(|&c| self.card(c).id() == id)
                    .collect();
                let copies = (pool.len() as i32).max(1);
                if lines_cnt % copies != 0 {
                    return Err(format!(
                        "ambiguous opening item growth: {item} grants {lines_cnt} lines across {copies} copies of {id}"
                    ));
                }
                for c in pool {
                    for _ in 0..lines_cnt / copies {
                        for &(gid, m) in &mods {
                            self.card_mut(c).mark_entry(gid);
                            let ty = grow_type(m);
                            let v = n(&m["value"]);
                            let signed = if ty.ends_with("Reduce") { -v } else { v };
                            match ty {
                                "LessonAdd" | "LessonReduce" => {
                                    self.card_mut(c).add_lesson_value(signed);
                                }
                                "LessonCountAdd" | "LessonCountReduce" => {
                                    self.card_mut(c).add_lesson_hits(signed);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn apply_setup_dynamic_grows(&mut self, initial_cards: &Cell) -> R {
        let initial: Option<HashMap<_, _>> = initial_cards
            .as_array()
            .map(|cards| cards.iter().map(|c| (&c["guid"], c)).collect());
        self.x.setup_dynamic_grows_from_initial = initial.is_some();
        let pool: Vec<_> = self
            .pools
            .hand
            .iter()
            .chain(&self.pools.deck)
            .chain(&self.pools.grave)
            .chain(&self.pools.lost)
            .chain(&self.pools.hold)
            .copied()
            .collect();
        let mut seen = HashSet::new();
        let master = Arc::clone(&self.master);
        for c in pool {
            if !seen.insert(c) {
                continue;
            }
            let card = self.card(c);
            let source = match &initial {
                None => card.dynamic_ids(),
                Some(by_guid) => match by_guid.get(&card.guid_cell()) {
                    Some(src) => arr(&src["dynamicGrowEffectIds"]),
                    None if card.dynamic_ids().is_empty() => continue,
                    None => {
                        return Err(format!(
                            "initial growth provenance missing card: {}",
                            card.guid_or_id()
                        ))
                    }
                },
            };
            let has_lesson_val = card.has_lesson_value_add() || card.lesson_value_add() != 0;
            let has_lesson_hit = card.has_lesson_hit_add() || card.lesson_hit_add() != 0;
            let entry = card.entry_ids();
            let mut value = None;
            let mut hits = None;
            for gid in source {
                if entry.contains(gid) {
                    continue;
                }
                let m = master.grow(s(gid));
                if m.is_null() {
                    if !self.strict {
                        continue;
                    }
                    return Err(format!("unresolved setup grow {gid}"));
                }
                let (target, delta) = match grow_type(m) {
                    "LessonAdd" if !has_lesson_val => (&mut value, n(&m["value"])),
                    "LessonReduce" if !has_lesson_val => (&mut value, -n(&m["value"])),
                    "LessonCountAdd" if !has_lesson_hit => (&mut hits, n(&m["value"])),
                    "LessonCountReduce" if !has_lesson_hit => (&mut hits, -n(&m["value"])),
                    _ => continue,
                };
                *target = Some(target.unwrap_or(0) + delta);
            }
            if let Some(v) = value {
                self.card_mut(c).add_lesson_value(v);
            }
            if let Some(h) = hits {
                self.card_mut(c).add_lesson_hits(h);
            }
        }
        Ok(())
    }

    pub(crate) fn apply_opening_item_grows(&mut self, items: &Cell, status_effects: &Cell) -> R {
        if self.turn != 1 {
            return Ok(());
        }
        let phase = |tr: &Cell, name: &str| arr(&tr["phaseTypes"]).iter().any(|v| s(v) == name);
        let mut to_apply: Vec<(Cell, bool)> = Vec::new();
        for group in self.opening_item_effect_counts(items, status_effects) {
            if phase(&group["trigger"], "ProduceExamPhaseType_ExamStartExam") {
                continue;
            }
            for _ in n(&group["remaining"])..n(&group["count"]) {
                for e in arr(&group["effects"])
                    .iter()
                    .filter(|e| s(&e["effectType"]) == "ProduceExamEffectType_ExamAddGrowEffect")
                {
                    to_apply.push((e.clone(), false));
                }
            }
        }
        let master = Arc::clone(&self.master);
        for st in arr(status_effects) {
            let id = s(&st["triggerId"]);
            let tr = master.trigger(id);
            if !phase(tr, "ProduceExamPhaseType_ExamTurnTimer")
                || tr["phaseValues"][0].as_i64() != Some(1)
                || n(&st["turnCount"]) < 1
            {
                continue;
            }
            for e in arr(&st["effects"])
                .iter()
                .map(|e| master.effect(s(&e["id"])))
                .filter(|e| s(&e["effectType"]) == "ProduceExamEffectType_ExamAddGrowEffect")
            {
                if !arr(&tr["fieldStatusTypes"]).is_empty()
                    || b(&tr["produceCardSearchId"])
                    || (b(&tr["lessonType"]) && !s(&tr["lessonType"]).ends_with("Unknown"))
                {
                    return Err(format!(
                        "opening timer growth needs initial trigger evidence: {id}"
                    ));
                }
                if !self.x.setup_dynamic_grows_from_initial {
                    return Err(format!(
                        "opening timer growth needs initial card provenance: {id}"
                    ));
                }
                to_apply.push((e.clone(), true));
            }
        }
        for (e, timer) in to_apply {
            if tail(s(&e["pickRangeType"])) != "All" {
                return Err(format!(
                    "opening {} growth needs uncaptured selection: {}",
                    if timer { "timer" } else { "item" },
                    s(&e["id"])
                ));
            }
            self.apply_effect_cell(&e, None)?;
        }
        Ok(())
    }

    // --- Thin SimCore-backed execution bridges (single rule kernel!) ---
    pub fn apply_status_enchant(
        &mut self,
        id: &str,
        value: i32,
        turns: i32,
        kind: &str,
        opts: &Cell,
    ) -> R {
        if b(&opts["snapshot"]) && !kind.is_empty() {
            // A capture describes a row, not a grant: tickOnGrant backdates
            // the capture clock and is distinct from turnStartGrant.
            let row = if id == kind || id.is_empty() { &Cell::Null } else { self.master.enchant(id) };
            let fallback = |v, key: &str, other: &str| {
                if v != 0 { return v }
                let n1 = n(&row[key]);
                if n1 != 0 { n1 } else { n(&row[other]) }
            };
            let amount = fallback(value, "effectValue1", "value");
            let duration = if turns == 0 && kind == "parameterBuff" { 0 }
                else { let t = fallback(turns, "effectTurn", "turn"); if t > 0 { t } else { 999 } };
            let grant = self.turn - i32::from(b(&opts["tickOnGrant"]));
            let mut status = Status::new(if id.is_empty() { kind } else { id }, kind, amount, duration, Some(i64::from(grant)));
            status.overlay(opts);
            self.statuses.push(status);
            return Ok(());
        }
        let Some(sk) = StatusKind::parse(kind) else {
            return Ok(());
        };
        let tick = b(&opts["tickOnGrant"]) || b(&opts["turnStartGrant"]) || b(&opts["itemGrant"]);
        let uses = n(&opts["uses"]) as i16;
        let search_idx = self
            .master
            .search_index(s(&opts["searchId"]))
            .map_or(NONE16, |i| i as u16);
        self.execute_wire(WireSelectMode::Auto, |sim|
            sim.apply_status_wire(sk, value, turns, uses, search_idx, tick))?;
        if b(&opts["itemGrant"]) {
            for row in Arc::make_mut(&mut self.projection).statuses.iter_mut().rev() {
                if row.is_k(sk) {
                    row.mark_item_grant();
                    break;
                }
            }
        }
        Ok(())
    }

    pub fn tick_statuses(&mut self) {
        let _ = self.execute_wire(WireSelectMode::Auto, |sim| {
            sim.tick_statuses_wire();
            Ok(())
        });
    }

    pub fn take_effect_play_count_buff(&mut self, c: C) -> R<i32> {
        self.transition(WireSelectMode::Auto, |sim| sim.take_effect_play_count_buff_wire(c as u16))
    }

    pub fn use_drink(&mut self, id: &str) -> R {
        let selector = build_wire_selector(self)?;
        self.execute_wire(selector, |sim| sim.use_drink_id(id))
    }

    pub fn fire_phase_enchants(&mut self, phases: &[&str], _event: &Cell) -> R {
        let parsed: Vec<PhaseKind> = phases.iter().map(|p| PhaseKind::parse(p)).collect();
        self.execute_wire(WireSelectMode::Auto, |sim| sim.fire_phase_wire(&parsed))
    }

    pub fn tick_triggers(&mut self, phase: &str, event: &Cell) -> R {
        self.fire_phase_enchants(&[phase], event)
    }

    pub(crate) fn fire_exam_start_enchants(&mut self) -> R {
        self.fire_phase_enchants(&["ProduceExamPhaseType_StartExamPlay"], &Cell::Null)
    }

    pub(crate) fn fire_turn_start_enchants(&mut self, event: &Cell) -> R {
        self.fire_phase_enchants(
            &[
                "ProduceExamPhaseType_ExamStartTurn",
                "ProduceExamPhaseType_ExamTurnTimer",
                "ProduceExamPhaseType_ExamTurnInterval",
            ],
            event,
        )
    }

    pub fn activate_enchant(&mut self, idx: usize) -> R {
        self.execute_wire(WireSelectMode::Auto, |sim| sim.activate_enchant_wire(idx))
    }

    pub(crate) fn apply_effect_cell(&mut self, row: &Cell, card: Option<C>) -> R {
        self.execute_wire(WireSelectMode::Auto, |sim|
            sim.apply_effect_cell_wire(row, card.map_or(NONE16, |c| c as u16)))
    }

    pub fn run_chain(&mut self, ids: &[Cell]) -> R {
        let master = Arc::clone(&self.master);
        self.execute_wire(WireSelectMode::Auto, |sim| {
            for id in ids {
                let row = master.effect(s(id));
                if !row.is_null() {
                    sim.apply_effect_cell_wire(row, NONE16)?;
                }
            }
            Ok(())
        })
    }

    pub fn take_scheduled_effects(&mut self, phase: &str) -> Vec<Scheduled> {
        let target_end = phase == "turnEnd";
        let mut due = Vec::new();
        let mut keep = Vec::new();
        for sc in std::mem::take(&mut self.scheduled) {
            let is_end = matches!(sc.phase, ScheduledPhase::End);
            if sc.at <= self.turn && is_end == target_end {
                due.push(sc);
            } else {
                keep.push(sc);
            }
        }
        self.scheduled = keep;
        due
    }

    pub fn fire_scheduled_effects(&mut self, due: &[Scheduled]) -> R {
        if due.is_empty() {
            return Ok(());
        }
        let master = Arc::clone(&self.master);
        self.execute_wire(WireSelectMode::Auto, |sim| {
            for sc in due {
                let row = sc.effect.view(&master).as_row();
                sim.apply_effect_cell_wire(row, NONE16)?;
            }
            Ok(())
        })
    }

    pub(crate) fn apply_turn_gimmicks(&mut self, phase: &str, _turn: i32, _gates: Option<&Cell>) -> R {
        let p = if phase == "turnEnd" { 1 } else { 0 };
        self.execute_wire(WireSelectMode::Auto, |sim| sim.apply_turn_gimmicks_wire(p))
    }

    pub(crate) fn check_support_card_upgrades(&mut self, cards: &[C]) -> R {
        let ids: Vec<u16> = cards.iter().map(|&c| c as u16).collect();
        self.execute_wire(WireSelectMode::Auto, |sim| sim.check_support_upgrades(&ids))
    }

    pub fn trigger_condition_met(&mut self, row: &Cell, _gates: Option<&Cell>) -> R<bool> {
        self.query_wire(|sim| sim.trigger_condition_met_wire(row))
    }

    pub fn can_play_card(&mut self, index: usize) -> R<bool> {
        exec_can_play_card_via_sim(self, index)
    }

    pub fn card_stats(&mut self, c: C) -> R<CardCosts> {
        exec_card_stats_via_sim(self, c)
    }

    pub fn end_turn(&mut self, opts: &Cell) -> R {
        let automatic = &opts["automatic"];
        let selector = build_wire_selector(self)?;
        self.execute_wire(selector, |sim| sim.end_turn_wire(b(automatic), automatic.as_bool() == Some(false)))
    }

    #[cfg(test)]
    pub(crate) fn play_card_forced_test(&mut self, index: usize) -> R {
        self.execute_wire(WireSelectMode::Auto, |sim| sim.play_card_inner(index, false, true, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn board(audit: bool) -> Engine {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceCard"] = data!([
            {"id":"paid","stamina":3},
            {"id":"pick","playEffects":[{"produceExamEffectId":"choose"}]}
        ]);
        tables["ProduceCardSearch"] = data!([{"id":"deck","cardPositionType":"ProduceCardPositionType_Deck"}]);
        tables["ProduceExamEffect"] = data!([{
            "id":"choose","effectType":"ProduceExamEffectType_ExamCardMove","produceCardSearchId":"deck",
            "movePositionType":"ProduceCardMovePositionType_Lost","pickRangeType":"ProducePickRangeType_Select",
            "pickCountMin":1,"pickCountMax":1
        },{"id":"focus","effectType":"ExamLessonBuff","effectValue1":4},
          {"id":"good","effectType":"ExamParameterBuff","effectTurn":3}]);
        let master = crate::Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap();
        Engine::new(Arc::new(master), data!({
            "audit":audit,"startTurn":1,"limitTurn":4,"playPerTurn":4,"stamina":10,"maxStamina":10,
            "autoEndTurn":false,"skipInitialTurnStart":true,
            "initialHand":[{"id":"paid"},{"id":"pick"},{"id":"paid"}],
            "deck":[{"id":"paid","guid":"a","capturedTag":17},{"id":"paid","guid":"b","lessonValueAdd":6}]
        })).unwrap()
    }

    #[test]
    fn wire_forks_rebase_on_public_scalar_and_nested_pool_mutation() {
        let mut root = board(false);
        let round = Arc::clone(&root.cached_wire_sim().unwrap().round);
        root.step(0).unwrap();
        let mut fork = root.clone();
        fork.pools.hand.swap(0, 1);
        fork.stamina = 2;
        assert!(!fork.can_play_card(0).unwrap());
        assert_eq!(fork.card_stats(fork.pools.hand[0]).unwrap().stamina, 3);
        assert_eq!(root.card_stats(root.pools.hand[0]).unwrap().stamina, 0);
        assert!(Arc::ptr_eq(&round, &root.cached_wire_sim().unwrap().round),
                "an untouched wire command and cost read must reuse the opening's compiled round");

        fork.block = 1;
        assert!(fork.can_play_card(0).unwrap());
        fork.step(0).unwrap();
        assert_eq!((fork.block, fork.stamina, fork.played.len()), (0, 0, 2));
        assert_eq!((root.block, root.stamina, root.played.len()), (0, 7, 1));
        fork.reset_from(&root);
        assert_eq!(fork.snapshot(true), root.snapshot(true));
        fork.step_with_selects(0, vec![vec![1]]).unwrap();
        assert_eq!(fork.snapshot(true)["pools"]["lost"][0]["guid"], data!("b"));
        assert!(root.pools.lost.is_empty());
    }

    #[test]
    fn wire_invalidated_import_reports_failure_without_reusing_old_gameplay() {
        let mut b = board(false);
        assert!(b.can_play_card(0).unwrap());
        let original = b.snapshot(true);
        let mut empty = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES {
            empty[name] = data!([]);
        }
        let other = crate::Master::from_pack(data!({"version":2,"rules":{},"tables":empty})).unwrap();
        let prior = std::mem::replace(&mut b.master, Arc::new(other));
        assert_eq!(b.step(0).unwrap_err(), "card form paid");
        assert_eq!(b.can_play_card(0).unwrap_err(), "card form paid");
        b.master = prior;
        assert_eq!(b.snapshot(true), original);
        b.step(0).unwrap();
        assert_eq!(b.stamina, 7);
    }

    #[test]
    fn wire_audit_selects_arbitrate_native_history_explicit_queue_and_move_targets() {
        let root = board(true);
        let play = data!({"op":"play","index":1,"moveTargets":[{"id":"paid"}],"selects":[[1]]});
        let mut explicit = root.clone();
        explicit.apply_command(&play).unwrap();
        assert_eq!(explicit.snapshot(true)["pools"]["lost"][0]["guid"], data!("b"));
        let mut missing = root.clone();
        let mut prompt = play.clone();
        prompt["selects"] = data!([]);
        let expected = Cell::array(root.pools.deck.iter().map(|&c| root.card(c).to_cell()).collect());
        for error in [
            missing.apply_command(&prompt).unwrap_err(),
            root.clone().replay_hosted_command(1, root.pools.deck.len(), None).unwrap_err(),
        ] {
            let menu: Cell = serde_json::from_str(error.strip_prefix("SELECT_REQUIRED ").unwrap()).unwrap();
            assert_eq!(menu["candidates"], expected);
        }

        let mut recorded = root.clone();
        let mut replay = play;
        replay["historyType"] = data!(1);
        replay["historyActions"] = data!([{"type":1},{"type":4,"indexes":[0]}]);
        assert_eq!(recorded.apply_command(&replay).unwrap_err(), "used 0/1 Selects");
        assert_eq!(recorded.native_history_cursor(), 2);
        assert_eq!(recorded.snapshot(true)["pools"]["lost"][0]["guid"], data!("a"));
        assert_eq!(root.clone().apply_command(&data!({"op":"finalize","selects":[[]]})).unwrap_err(),
                   "used 0/1 Selects");
    }

    #[test]
    fn wire_end_distinguishes_manual_end_from_auto_end_acknowledgment() {
        let mut b = board(true);
        b.auto_end_turn = true;
        b.play_per_turn = 1;
        b.step(0).unwrap();
        assert_eq!(b.turn, 2);
        for (command, expected) in [
            (data!({"op":"end"}), 2),
            (data!({"op":"end","automatic":true}), 2),
            (data!({"op":"end","automatic":false}), 3),
        ] {
            let mut branch = b.clone();
            branch.apply_command(&command).unwrap();
            assert_eq!(branch.turn, expected);
        }
    }

    #[test]
    fn scalar_rewrites_append_after_timed_grants_and_keep_prior_clocks() {
        let mut b = board(false);
        b.run_chain(&[Cell::from("focus"), Cell::from("good"), Cell::from("focus")]).unwrap();
        let observed = |e: &Engine| e.statuses.iter()
            .map(|s| (s.kind().to_owned(), s.value(), s.turns(), s.granted_turn()))
            .collect::<Vec<_>>();
        assert_eq!(observed(&b), [
            ("concentration".into(), 0, 999, 1),
            ("parameterBuff".into(), 0, 3, 1),
            ("concentration".into(), 8, 999, 1),
        ]);
        // Tick from a later turn. The two counter rows age independently
        // without consolidating or migrating across the timed grant.
        b.turn = 2;
        b.tick_statuses();
        assert_eq!(observed(&b), [
            ("concentration".into(), 0, 998, 1),
            ("parameterBuff".into(), 0, 2, 1),
            ("concentration".into(), 8, 998, 1),
        ]);
    }

    #[test]
    fn wire_unchanged_statuses_preserve_order_duplicate_counters_and_residuals() {
        let mut b = board(false);
        for row in [
            data!({"kind":"review","value":"2","turns":999}),
            data!({"kind":"unrecognized","value":0,"external":true}),
            data!({"kind":"review","value":1,"turns":999,"source":"item"}),
            data!({"kind":"concentration","value":0,"source":"initial"}),
        ] {
            b.statuses.push(Status::from_cell(&row));
        }
        let before = b.snapshot(true)["statuses"].clone();
        b.step(0).unwrap();
        assert_eq!(b.snapshot(true)["statuses"], before);
    }
}
