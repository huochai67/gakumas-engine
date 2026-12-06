//! Wire facade & cold `WireOverlay` connecting `Engine` (JSON/wire session API) directly to
//! `SimCore<AuditObserver, WireSelectMode>`.
//!
//! All rule execution (`step`, `step_with_selects`, `can_play_card`, `card_stats`,
//! `fire_opening_audition_entry`, `apply_command`, `replay_hosted_command`) executes exclusively
//! through `SimCore` and projects post-step state back into `Engine` while keeping
//! `Card::residual`, `Status::wire_extras`, and `StanceCounts::wire_extras` lossless.
use crate::context::{ForcePlay, MoveTargets};
use crate::enchant_state::{EffectBinding, Scheduled, ScheduledPhase};
use crate::enchants::EnchantOptions;
use crate::fast::exec::FastErr;
use crate::fast::master::{NONE16, NONE8};
use crate::fast::observer::{AuditCardMeta, AuditObserver, AuditProbe, NativeCreatedEntry};
use crate::fast::select::{
    ExplicitQueueSelect, HistoryReplaySelect, SelectDriver, SilentHostedSelect, WireSelectMode,
};
use crate::fast::state::{
    FastEnchant, SimCore, CARD_ENCORE_REG, CARD_HOLD_RELEASE, ENC_CARD_PROVIDED, ENC_DEAD,
    ENC_ENCORE, ENC_FROM_DRINK, ENC_FROM_ITEM, ENC_IS_OPENING, ENC_PENDING, LAYER_TICK_ON_GRANT,
    LAYER_USES_TRUTHY, MAX_ENCHANTS, MAX_LAYERS, MAX_SCHED,
};
use crate::replay::{ChoicesByPlay, History};
use crate::status::Kind as StatusKind;
use crate::{
    b, data, n, s, Attr, Card, CardCosts, Cell, Engine, Stance, Status, StatusList, C, R,
};
use std::sync::Arc;

pub(crate) type WireSim = SimCore<AuditObserver, WireSelectMode>;

/// Cold wire-only metadata overlay owned strictly outside `FastState` / `SimCore`.
/// Preserves lossless wire diagnostics and non-rule residual attachments across `SimCore` steps.
#[derive(Clone, Default)]
#[allow(dead_code)]
pub(crate) struct WireOverlay {
    pub(crate) unknown_statuses: Vec<Status>,
}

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
                guid: b(&row["guid"]).then(|| Arc::from(s(&row["guid"]))),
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
        let guid = card
            .guid_cell()
            .as_str()
            .filter(|s| !s.is_empty())
            .map(Arc::from);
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
            guid,
            fixed_deck_order: card.fixed_deck_order(),
            uid: card.has_uid().then(|| card.uid_val() as u32).unwrap_or(0),
            entry_grows,
            dynamic_grow_ids,
        });
    }
    obs
}

fn build_wire_selector(e: &mut Engine, force_history: bool) -> WireSelectMode {
    if e.x.history_actions.recorded()
        || force_history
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
            last_error: None,
        })
    } else if let Some(choices) = e.take_selectors() {
        let mut sel = ExplicitQueueSelect::default();
        sel.set_choices(choices);
        WireSelectMode::Explicit(sel)
    } else {
        WireSelectMode::Auto
    }
}

pub(crate) fn build_wire_sim(e: &Engine, sel: WireSelectMode) -> R<WireSim> {
    let obs = build_audit_observer(e);
    let mut sim = WireSim::try_from_engine_with(e, obs, sel)?;
    if e.strict {
        Arc::make_mut(&mut sim.round).strict = true;
    }
    Ok(sim)
}

fn audit_probe_to_cell(probe: &AuditProbe, master: &crate::Master) -> Cell {
    let played_guid = probe
        .played_guid
        .as_ref()
        .map_or(Cell::Null, |g| Cell::String(Arc::clone(g)));
    let effect_states = Cell::array(
        probe
            .effect_states
            .iter()
            .map(|opt| opt.as_ref().map_or(Cell::Null, |f| f.to_cell(master)))
            .collect(),
    );
    data!({
        "turn": probe.turn,
        "ordinal": probe.ordinal,
        "playedGuid": played_guid,
        "after": probe.after.to_cell(master),
        "effectStates": effect_states,
    })
}

fn sim_cards_len(sim: &WireSim) -> usize {
    sim.st.n_cards as usize
        + sim
            .overflow
            .as_deref()
            .map_or(0, |ov| ov.extra_cards.len())
}

fn sim_layer_count(sim: &WireSim) -> usize {
    sim.st.n_layers as usize
        + sim
            .overflow
            .as_deref()
            .map_or(0, |ov| ov.extra_layers.len())
}

fn sim_layer_at(sim: &WireSim, idx: usize) -> &crate::fast::state::FastLayer {
    if idx < MAX_LAYERS {
        &sim.st.layers[idx]
    } else {
        &sim.overflow.as_deref().unwrap().extra_layers[idx - MAX_LAYERS]
    }
}

fn sim_enchant_count(sim: &WireSim) -> usize {
    sim.st.n_enchants as usize
        + sim
            .overflow
            .as_deref()
            .map_or(0, |ov| ov.extra_enchants.len())
}

fn sim_enchant_at(sim: &WireSim, idx: usize) -> &FastEnchant {
    if idx < MAX_ENCHANTS {
        &sim.st.enchants[idx]
    } else {
        &sim.overflow.as_deref().unwrap().extra_enchants[idx - MAX_ENCHANTS]
    }
}

fn sim_enchant_owner(sim: &WireSim, ei: usize, fe: &FastEnchant) -> Option<C> {
    if fe.owner_card != NONE8 {
        Some(fe.owner_card as usize)
    } else {
        sim.overflow.as_deref().and_then(|ov| {
            ov.enchant_owners_ov
                .iter()
                .rev()
                .find(|&&(idx, _)| idx == ei)
                .map(|&(_, c)| c as usize)
        })
    }
}

fn sim_sched_count(sim: &WireSim) -> usize {
    sim.st.n_sched as usize
        + sim
            .overflow
            .as_deref()
            .map_or(0, |ov| ov.extra_sched.len())
}

fn sim_sched_at(sim: &WireSim, idx: usize) -> &crate::fast::state::FastSched {
    if idx < MAX_SCHED {
        &sim.st.sched[idx]
    } else {
        &sim.overflow.as_deref().unwrap().extra_sched[idx - MAX_SCHED]
    }
}

fn sync_scalar_status(
    rows: &mut Vec<Status>,
    prior: &[Status],
    kind: StatusKind,
    val: i32,
    default_turns: i32,
    grant_turn: i16,
    tick_on_grant: bool,
) {
    if val == 0 {
        return;
    }
    if let Some(prev) = prior.iter().find(|r| r.is_k(kind)) {
        let mut s = prev.clone();
        if s.value() != val {
            s.set_value(val);
        }
        if grant_turn > 0 && s.granted_turn_i64() != Some(i64::from(grant_turn)) {
            s.set_granted_turn_i64(i64::from(grant_turn));
        }
        if tick_on_grant && !s.ticks_on_grant() {
            s.mark_turn_start();
        }
        rows.push(s);
    } else {
        let mut s = Status::new_k(
            kind,
            val,
            default_turns,
            (grant_turn > 0).then_some(i64::from(grant_turn)),
        );
        if tick_on_grant {
            s.mark_turn_start();
        }
        rows.push(s);
    }
}

pub(crate) fn sync_engine_from_sim(sim: &WireSim, e: &mut Engine) {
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
    if let Some(ov) = sim.overflow.as_deref() {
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
        let mut card = if let Some(&(src, _)) = sim
            .observer
            .dup_sources
            .iter()
            .find(|&&(_, dst)| dst as usize == ci)
        {
            if (src as usize) < e.cards.len() {
                e.cards[src as usize].duplicate()
            } else {
                Card::fresh(
                    Arc::clone(&fm.form_ids[fc.form_idx as usize]),
                    fc.up as i32,
                )
            }
        } else {
            Card::fresh(
                Arc::clone(&fm.form_ids[fc.form_idx as usize]),
                fc.up as i32,
            )
        };
        if fc.cust_count != 0 && card.customize_count() != fc.cust_count as i32 {
            card.set_customize_count(fc.cust_count as i32);
        }
        if let Some(meta) = sim.observer.meta(ci as u16) {
            if let Some(ref g) = meta.guid {
                card.set_guid_arc(Arc::clone(g));
            }
            if meta.fixed_deck_order != 0 {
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

        if up_diff || base_up_diff || eff_lvl_diff || move_diff || hr_diff || enc_diff || ge_diff {
            let cm = e.card_mut(ci);
            if fc.base_up < 0 && cm.base_upgrade_count().is_some() {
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
    for &(c, gid) in &sim.observer.applied_grows {
        let ci = c as usize;
        if ci < e.cards.len() {
            if let Some(id_arc) = fm.grow_id_strs.get(gid as usize) {
                let g = e.master.grow(id_arc);
                let operand = data!({
                    "growEffectId": Cell::String(Arc::clone(id_arc)),
                    "growType": g["growType"].clone(),
                    "value": n(&g["value"]),
                    "effectId": "",
                });
                e.card_mut(ci).push_added_grow(operand);
            }
        }
    }

    // 5. Statuses (preserve unknown kinds + match existing rows to retain wire_extras / grant flags)
    let prior_rows: Vec<Status> = e.statuses.iter().cloned().collect();
    let mut next_rows: Vec<Status> = Vec::with_capacity(prior_rows.len() + 8);
    // Preserve unknown-kind rows verbatim
    for row in &prior_rows {
        if StatusKind::parse(row.kind()).is_none() {
            next_rows.push(row.clone());
        }
    }
    sync_scalar_status(
        &mut next_rows,
        &prior_rows,
        StatusKind::concentration,
        sim.st.concentration,
        999,
        0,
        false,
    );
    sync_scalar_status(
        &mut next_rows,
        &prior_rows,
        StatusKind::review,
        sim.st.review,
        999,
        sim.st.review_grant_turn,
        false,
    );
    sync_scalar_status(
        &mut next_rows,
        &prior_rows,
        StatusKind::enthusiastic,
        sim.st.aggressive,
        999,
        0,
        false,
    );
    sync_scalar_status(
        &mut next_rows,
        &prior_rows,
        StatusKind::playableValueAdd,
        sim.st.playable_add as i32,
        1,
        sim.st.playable_add_grant,
        sim.st.playable_add_tick,
    );

    let mut used_prior = vec![false; prior_rows.len()];
    let nl = sim_layer_count(sim);
    for li in 0..nl {
        let fl = sim_layer_at(sim, li);
        let Some(kind) = StatusKind::from_u8(fl.kind) else {
            continue;
        };
        let search_arc = (fl.search_idx != NONE16)
            .then(|| e.master.search_id_arc(fl.search_idx as usize))
            .flatten();
        let search_str = search_arc.as_deref().unwrap_or("");
        let tick = (fl.flags & LAYER_TICK_ON_GRANT) != 0;
        let uses_truthy = (fl.flags & LAYER_USES_TRUTHY) != 0;

        // Try to match an unused prior row of the same (kind, search_id, grant_turn, ticks_on_grant)
        // to preserve wire_extras / itemGrant / snapshot flags without leaking tick flags.
        let matched_idx = prior_rows.iter().enumerate().position(|(pi, r)| {
            !used_prior[pi]
                && r.is_k(kind)
                && r.search_id() == search_str
                && r.ticks_on_grant() == tick
                && (fl.grant_turn <= 0 || r.granted_turn() == fl.grant_turn as i32)
        });
        if let Some(pi) = matched_idx {
            used_prior[pi] = true;
            let mut row = prior_rows[pi].clone();
            if row.value() != fl.value {
                row.set_value(fl.value);
            }
            if row.turns() != fl.turns as i32 {
                row.set_turns(fl.turns as i32);
            }
            if fl.grant_turn > 0 && row.granted_turn_i64() != Some(i64::from(fl.grant_turn)) {
                row.set_granted_turn_i64(i64::from(fl.grant_turn));
            }
            if tick && !row.ticks_on_grant() {
                row.mark_turn_start();
            }
            if row.uses() != fl.uses as i32 || (uses_truthy && !row.uses_truthy()) {
                row.set_uses(i64::from(fl.uses));
            }
            if row.used() != fl.used as i32 {
                row.set_used(fl.used as i32);
            }
            next_rows.push(row);
        } else {
            next_rows.push(Status::from_fast_layer(
                kind,
                fl.value,
                fl.turns as i32,
                fl.grant_turn as i32,
                tick,
                fl.uses as i32,
                fl.used as i32,
                uses_truthy,
                search_arc,
            ));
        }
    }
    let mut new_statuses = StatusList::default();
    for row in next_rows {
        new_statuses.push(row);
    }
    e.statuses = new_statuses;

    // 6. Enchantments (update existing slots in-place; register newly appended runtime enchants)
    let old_ench_len = e.enchantments.len();
    let new_ench_len = sim_enchant_count(sim);
    for ei in 0..old_ench_len.min(new_ench_len) {
        let fe = sim_enchant_at(sim, ei);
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
        let fe = sim_enchant_at(sim, ei);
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
        let owner = sim_enchant_owner(sim, ei, fe);
        let has_expiry = fe.expires_turn != i16::MAX;
        let opts = EnchantOptions {
            from_item: (fe.flags & ENC_FROM_ITEM) != 0,
            from_drink: (fe.flags & ENC_FROM_DRINK) != 0,
            charges: (fe.charges >= 0).then_some(fe.charges as i32),
            card: owner,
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
        let is_inline = (eff_idx as u16 & crate::fast::master::EFF_INLINE_BIT) != 0;
        let matched = prev_sched.iter().enumerate().position(|(pi, sc)| {
            !used_sched[pi]
                && sc.at == fs.at_turn as i32
                && matches!(sc.phase, ScheduledPhase::End) == phase_is_end
                && if is_inline {
                    matches!(sc.effect, EffectBinding::Inline(_))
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
            let source = match fs.src {
                1 => Some(Arc::from("item")),
                2 => Some(Arc::from("gimmick")),
                3 => Some(Arc::from("drink")),
                4 => Some(Arc::from("card")),
                _ => None,
            };
            let binding = if eff_idx < e.master.effects_len() {
                EffectBinding::Master(eff_idx)
            } else {
                continue;
            };
            e.scheduled.push(Scheduled {
                at: fs.at_turn as i32,
                phase,
                effect: binding,
                source,
            });
        }
    }

    // 8. Played, probes, unsupported, context & selector state
    e.played.extend(sim.observer.played_detail.iter().cloned());
    if e.audit && !sim.observer.probes.is_empty() {
        for probe in &sim.observer.probes {
            e.probes.push(audit_probe_to_cell(probe, &e.master));
        }
    }
    if !sim.observer.unsupported.is_empty() {
        e.unsupported.extend(sim.observer.unsupported.iter().cloned());
    }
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
        let (c, gidx) = sim.st.pending_grows[i];
        if let Some(id_arc) = fm.grow_id_strs.get(gidx as usize) {
            e.x.pending_grows
                .push((c as usize, e.master.grow(id_arc).clone()));
        }
    }
    if let Some(ov) = sim.overflow.as_deref() {
        for &(c, gidx) in &ov.extra_pending_grows {
            if let Some(id_arc) = fm.grow_id_strs.get(gidx as usize) {
                e.x.pending_grows
                    .push((c as usize, e.master.grow(id_arc).clone()));
            }
        }
    }

    // Sync HistoryReplaySelect state back to e.x
    if let WireSelectMode::History(ref h) = sim.selector {
        e.x.history_actions = h.history_actions.clone();
        e.x.native_history_cursor = h.history_cursor;
        e.x.native_history_ended = h.history_ended;
        e.x.choices_by_play = h.choices_by_play.clone();
        e.x.move_targets = h.move_targets.clone();
        e.x.hold_release_targets = h.hold_release_targets.clone();
    }
}

fn finish_wire_result(sim: &mut WireSim, e: &mut Engine, res: Result<(), FastErr>) -> R {
    match res {
        Ok(()) | Err(FastErr::ScoreLimit) => {
            if let Err(err) = sim.selector.verify_choices() {
                let msg = sim.fast_err_to_string(err);
                sync_engine_from_sim(sim, e);
                return Err(msg);
            }
            sync_engine_from_sim(sim, e);
            e.verify_strict_warnings()
        }
        Err(err) => {
            let msg = sim.fast_err_to_string(err);
            sync_engine_from_sim(sim, e);
            Err(msg)
        }
    }
}

pub(crate) fn exec_step_via_sim(e: &mut Engine, action: i32) -> R {
    let sel = build_wire_selector(e, false);
    let mut sim = build_wire_sim(e, sel)?;
    let res = match action {
        -1 => sim.end_turn_wire(false, true),
        i if i >= 0 => sim.play_card_wire(i as usize, false),
        i => {
            let slot = (-2_i64 - i as i64) as usize;
            if slot >= e.drinks.len() {
                return Err("invalid drink slot".into());
            }
            sim.use_drink_wire(slot)
        }
    };
    finish_wire_result(&mut sim, e, res)
}

pub(crate) fn exec_can_play_card_via_sim(e: &mut Engine, index: usize) -> R<bool> {
    if index >= e.pools.hand.len() {
        return Ok(false);
    }
    let mut sim = build_wire_sim(e, WireSelectMode::Auto)?;
    Ok(sim.can_play_card(index))
}

pub(crate) fn exec_card_stats_via_sim(e: &mut Engine, c: C) -> R<CardCosts> {
    let mut sim = build_wire_sim(e, WireSelectMode::Auto)?;
    match sim.card_stats_wire(c as u16) {
        Ok(costs) => Ok(costs),
        Err(err) => Err(sim.fast_err_to_string(err)),
    }
}

pub(crate) fn exec_fire_opening_via_sim(e: &mut Engine) -> R {
    let sel = build_wire_selector(e, false);
    let mut sim = build_wire_sim(e, sel)?;
    let res = sim.fire_opening_audition_entry();
    finish_wire_result(&mut sim, e, res)
}

pub(crate) fn exec_replay_hosted_via_sim(
    e: &mut Engine,
    action: i32,
    initial_deck_len: usize,
    issued: Option<Vec<Vec<usize>>>,
) -> R<crate::search::HostedPicks> {
    let sel = WireSelectMode::SilentHosted(SilentHostedSelect::new(initial_deck_len, issued));
    let mut sim = build_wire_sim(e, sel)?;
    let res = match action {
        -1 => sim.end_turn_wire(false, true),
        i if i >= 0 => sim.play_card_wire(i as usize, false),
        i => {
            let slot = (-2_i64 - i as i64) as usize;
            if slot >= e.drinks.len() {
                return Err("invalid drink slot".into());
            }
            sim.use_drink_wire(slot)
        }
    };
    finish_wire_result(&mut sim, e, res)?;
    let WireSelectMode::SilentHosted(ref sh) = sim.selector else {
        unreachable!()
    };
    Ok(sh.finish_facts())
}

pub(crate) fn exec_apply_command_via_sim(e: &mut Engine, command: &Cell) -> R {
    let mut consumed_hist_type: Option<i32> = None;
    if e.audit {
        e.audit_log.clear();
        e.probes.clear();
        if let Some(v) = command.get("moveTargets") {
            e.x.move_targets = MoveTargets::capture(v);
        }
        if let Some(v) = command.get("holdReleaseTargets") {
            e.x.hold_release_targets = MoveTargets::capture(v);
        }
        if let Some(v) = command.get("choicesByPlay") {
            e.x.choices_by_play = ChoicesByPlay::capture(v);
        }
        if let Some(v) = command.get("historyActions") {
            e.x.history_actions = History::capture(v);
        }
        if let Some(v) = command.get("historyCursor") {
            e.x.native_history_cursor = n(v);
        }
        if b(&command["resetBoundaryScore"]) {
            e.boundary_card_score = 0;
        }
        if e.x.history_actions.recorded() {
            if let Some(ty) = command["historyType"].as_i64() {
                consumed_hist_type = Some(ty as i32);
            }
        }
    }
    if let Some(choices) = command.get("selects") {
        e.set_choices(crate::replay::selects(choices)?);
    }

    match s(&command["op"]) {
        "finalize" if e.audit => {
            if let Some(ty) = consumed_hist_type {
                let mut h = HistoryReplaySelect {
                    history_actions: e.x.history_actions.clone(),
                    history_cursor: e.x.native_history_cursor,
                    history_ended: e.x.native_history_ended,
                    ..HistoryReplaySelect::default()
                };
                h.consume_history(ty)?;
                e.x.native_history_cursor = h.history_cursor;
                e.x.native_history_ended = h.history_ended;
            }
            let applied = e.x.native_created_missing.is_empty()
                && e.x.native_created_cursor >= e.x.native_created_cards.len();
            e.x.native_created_applied = applied;
            return e.verify_strict_warnings();
        }
        _ => {}
    }

    let sel = build_wire_selector(e, e.audit);
    let mut sim = build_wire_sim(e, sel)?;
    if let Some(ty) = consumed_hist_type {
        if let Err(err) = sim.selector.consume_command_history(ty) {
            let msg = sim.fast_err_to_string(err);
            sync_engine_from_sim(&sim, e);
            return Err(msg);
        }
    }

    let res = match s(&command["op"]) {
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
            sim.play_card_wire(index, recorded)
        }
        "end" => {
            let automatic = e.audit && b(&command["automatic"]);
            sim.end_turn_wire(automatic, !automatic)
        }
        "drink" => {
            let id = s(&command["id"]);
            let slot = (0..sim.drinks_len())
                .find(|&i| sim.drink_id(i) == id && sim.drink_uses(i) > 0)
                .ok_or_else(|| format!("drink unavailable: {id}"))?;
            sim.use_drink_wire(slot)
        }
        "item" if e.audit => {
            let id = s(&command["id"]);
            sim.use_item_wire(id)
        }
        other => return Err(format!("invalid engine command: {other}")),
    };
    finish_wire_result(&mut sim, e, res)
}
