//! Shared neural feature extractor, `.gkds` binary dataset writer, and pure-Rust
//! zero-dependency `GKNet` Policy + Value inference (`.gknn`).
//!
//! Strict blind-play invariant: `extract_state` reads ONLY public-observable fields
//! (never RNG state, seed, future_deck, or deck ordering — deck is treated as an
//! unordered multiset pooled via DeepSets mean).
use crate::*;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

mod packed_avx;
mod policy;
pub use policy::PolicyWorkspace;

pub const GLOBAL_DIM: usize = 64;
pub const CARD_STATIC_DIM: usize = 20;
pub const CARD_DYN_DIM: usize = 8;
pub const CARD_FEAT_DIM: usize = CARD_STATIC_DIM + CARD_DYN_DIM; // 28
pub const DRINK_AUX_DIM: usize = 4;

pub const GKDS_MAGIC: &[u8; 8] = b"GKDS0001";
pub const GKDS2_MAGIC: &[u8; 8] = b"GKDS0002";
pub const GKNN_MAGIC: &[u8; 8] = b"GKNN0001";
pub const GKNN2_MAGIC: &[u8; 8] = b"GKNN0002";

#[inline]
fn ln1p_f(v: i32) -> f32 {
    (v.max(0) as f32).ln_1p()
}

#[inline]
fn fnv1a_hash_list(lists: &[&[String]]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for list in lists {
        for item in *list {
            for &b in item.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h ^= 0xff;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xaa;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Deterministic ID vocabularies & precomputed static card profiles from `Master`.
pub struct NnVocab {
    pub card_to_idx: HashMap<String, u16>,
    pub drink_to_idx: HashMap<String, u16>,
    pub ench_to_idx: HashMap<String, u16>,
    pub n_cards: usize,  // includes 0 = UNK
    pub n_drinks: usize, // includes 0 = UNK
    pub n_enchs: usize,  // includes 0 = UNK
    pub vocab_hash: u64,
    card_static: HashMap<String, Vec<(i32, [f32; CARD_STATIC_DIM])>>,
    /// Dense `FastMaster::forms` -> `vocab_card_id` lookup (O(1), zero string hashing).
    form_to_vocab_card: Box<[u16]>,
    /// Dense `FastMaster::forms` -> static card profile lookup (O(1), zero HashMap lookup).
    form_static: Box<[[f32; CARD_STATIC_DIM]]>,
    /// Dense `FastMaster::enchants` -> `vocab_ench_id` lookup (O(1), zero string hashing).
    ench_def_to_vocab: Box<[u16]>,
}

impl NnVocab {
    pub fn from_master(master: &Master) -> Self {
        let mut card_set = BTreeSet::new();
        for r in master.table("ProduceCard") {
            let id = s(&r["id"]);
            if !id.is_empty() {
                card_set.insert(id.to_owned());
            }
        }
        let mut drink_set = BTreeSet::new();
        for r in master.table("ProduceDrink") {
            let id = s(&r["id"]);
            if !id.is_empty() {
                drink_set.insert(id.to_owned());
            }
        }
        let mut ench_set = BTreeSet::new();
        for r in master.table("ProduceExamStatusEnchant") {
            let id = s(&r["id"]);
            if !id.is_empty() {
                ench_set.insert(id.to_owned());
            }
        }

        let card_list: Vec<String> = card_set.into_iter().collect();
        let drink_list: Vec<String> = drink_set.into_iter().collect();
        let ench_list: Vec<String> = ench_set.into_iter().collect();
        let vocab_hash = fnv1a_hash_list(&[&card_list, &drink_list, &ench_list]);

        let card_to_idx: HashMap<String, u16> = card_list
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), (i + 1) as u16))
            .collect();
        let drink_to_idx: HashMap<String, u16> = drink_list
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), (i + 1) as u16))
            .collect();
        let ench_to_idx: HashMap<String, u16> = ench_list
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), (i + 1) as u16))
            .collect();

        let mut card_static = HashMap::new();
        for r in master.table("ProduceCard") {
            let id = s(&r["id"]);
            if id.is_empty() {
                continue;
            }
            let up = n(&r["upgradeCount"]);
            let prof = compute_card_static(master, id, up, r);
            card_static.entry(id.to_owned()).or_insert_with(Vec::new).push((up, prof));
        }

        // Prebuild dense integer lookup tables aligned with `FastMaster` indices for zero-string SimCore extraction.
        let fm = master.fast();
        let mut form_to_vocab_card = Vec::with_capacity(fm.forms.len());
        let mut form_static = Vec::with_capacity(fm.forms.len());
        for (fi, cid) in fm.form_ids.iter().enumerate() {
            let vid = card_to_idx.get(cid.as_ref()).copied().unwrap_or(0);
            form_to_vocab_card.push(vid);
            let up = n(&master.form_row(fi)["upgradeCount"]);
            let mut st = [0.0f32; CARD_STATIC_DIM];
            if let Some(forms) = card_static.get(cid.as_ref()) {
                let find = |u: i32| forms.iter().rev().find(|(level, _)| *level == u);
                if let Some((_, prof)) = find(up).or_else(|| find(0)) {
                    st = *prof;
                }
            }
            form_static.push(st);
        }
        let ench_def_to_vocab: Vec<u16> = fm
            .enchant_ids
            .iter()
            .map(|eid| ench_to_idx.get(eid.as_ref()).copied().unwrap_or(0))
            .collect();

        Self {
            n_cards: card_to_idx.len() + 1,
            n_drinks: drink_to_idx.len() + 1,
            n_enchs: ench_to_idx.len() + 1,
            card_to_idx,
            drink_to_idx,
            ench_to_idx,
            vocab_hash,
            card_static,
            form_to_vocab_card: form_to_vocab_card.into_boxed_slice(),
            form_static: form_static.into_boxed_slice(),
            ench_def_to_vocab: ench_def_to_vocab.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn card_idx(&self, id: &str) -> u16 {
        self.card_to_idx.get(id).copied().unwrap_or(0)
    }

    #[inline]
    pub fn drink_idx(&self, id: &str) -> u16 {
        self.drink_to_idx.get(id).copied().unwrap_or(0)
    }

    #[inline]
    pub fn ench_idx(&self, id: &str) -> u16 {
        self.ench_to_idx.get(id).copied().unwrap_or(0)
    }

    fn card_features(&self, e: &mut Engine, c: C, playable: bool) -> (u16, [f32; CARD_FEAT_DIM]) {
        let card = e.card(c);
        let id = card.id();
        let up = card.upgrade_count();
        let cust = card.customize_count();
        let added_len = card.added_grows().len();
        let l_val = card.lesson_value_add();
        let l_hit = card.lesson_hit_add();
        let vocab_id = self.card_idx(id);

        let mut out = [0.0f32; CARD_FEAT_DIM];
        if let Some(forms) = self.card_static.get(id) {
            // Last master row wins, just as in the (id, upgrade) wire lookup.
            let form = |u| forms.iter().rev().find(|(level, _)| *level == u);
            if let Some((_, st)) = form(up).or_else(|| form(0)) {
                out[..CARD_STATIC_DIM].copy_from_slice(st);
            }
        }

        let stats = e.card_stats(c).unwrap_or_default();
        let buff_cost = stats.review + stats.concentration + stats.good + stats.excellent;

        out[20] = (up.clamp(0, 3) as f32) / 2.0;
        out[21] = (cust.clamp(0, 6) as f32) / 3.0;
        out[22] = (added_len.min(10) as f32) / 5.0;
        out[23] = (l_val.clamp(-30, 120) as f32) / 30.0;
        out[24] = (l_hit.clamp(-2, 6) as f32) / 3.0;
        out[25] = (stats.stamina.clamp(0, 30) as f32) / 15.0;
        out[26] = (buff_cost.clamp(0, 20) as f32) / 10.0;
        out[27] = if playable { 1.0 } else { 0.0 };
        (vocab_id, out)
    }

    pub(crate) fn global_features(e: &Engine) -> [f32; GLOBAL_DIM] {
        let mut g = [0.0f32; GLOBAL_DIM];
        let limit = e.limit_turn.max(1);
        let turn = e.turn.clamp(1, limit);
        let rem = (limit - turn).max(0);
        let score = e.score_of().max(0);

        // 0..8: turn & stage
        g[0] = turn as f32 / limit as f32;
        g[1] = (rem as f32 / 12.0).min(2.0);
        g[2] = if rem == 0 { 1.0 } else { 0.0 };
        g[3] = if rem <= 1 { 1.0 } else { 0.0 };
        g[4] = (limit as f32 / 16.0).min(2.0);
        g[5] = if e.limit_border > 0 { 1.0 } else { 0.0 };
        g[6] = if e.limit_border > 0 {
            (score as f32 / e.limit_border as f32).min(1.5)
        } else {
            0.0
        };
        g[7] = (turn as f32 / 12.0).min(2.0);

        // 8..11: plan one-hot
        let plan: &str = e.config.plan_type.as_ref();
        g[8] = if plan == "Plan1" { 1.0 } else { 0.0 };
        g[9] = if plan == "Plan2" { 1.0 } else { 0.0 };
        g[10] = if plan == "Plan3" { 1.0 } else { 0.0 };

        // 11..18: turn permils (score multipliers)
        let cur_p = e.permil_for_turn(turn).max(1) as f32;
        let next_p = if turn < limit {
            e.permil_for_turn(turn + 1).max(1) as f32
        } else {
            cur_p
        };
        let last_p = e.permil_for_turn(limit).max(1) as f32;
        let mut max_rem_p = cur_p;
        let mut sum_rem_p = 0.0f32;
        let mut rem_cnt = 0;
        for t in turn..=limit {
            let pt = e.permil_for_turn(t).max(1) as f32;
            if pt > max_rem_p {
                max_rem_p = pt;
            }
            sum_rem_p += pt;
            rem_cnt += 1;
        }
        let mean_rem_p = if rem_cnt > 0 {
            sum_rem_p / rem_cnt as f32
        } else {
            cur_p
        };
        let mut rem_at_peak = 0;
        for t in turn..=limit {
            if (e.permil_for_turn(t) as f32) >= max_rem_p * 0.98 {
                rem_at_peak += 1;
            }
        }
        g[11] = (cur_p / 10000.0).min(5.0);
        g[12] = (max_rem_p / 10000.0).min(5.0);
        g[13] = (cur_p / max_rem_p.max(1.0)).min(1.5);
        g[14] = (next_p / 10000.0).min(5.0);
        g[15] = (last_p / 10000.0).min(5.0);
        g[16] = (mean_rem_p / 10000.0).min(5.0);
        g[17] = (rem_at_peak as f32 / (rem_cnt.max(1) as f32)).min(1.0);

        // 18..28: resources & action economy
        let max_s = e.max_stamina.max(1) as f32;
        g[18] = (e.stamina as f32 / max_s).clamp(0.0, 1.5);
        g[19] = (e.stamina as f32 / 40.0).clamp(0.0, 2.0);
        g[20] = (max_s / 50.0).clamp(0.0, 2.0);
        g[21] = ln1p_f(e.block) / 6.0;
        g[22] = (e.block as f32 / 100.0).min(5.0);
        g[23] = (e.play_count as f32 / 4.0).min(3.0);
        g[24] = (e.remaining_plays() as f32 / 4.0).min(3.0);
        g[25] = ln1p_f(score) / 14.0;
        g[26] = ((score as f32).sqrt() / 1000.0).min(5.0);
        g[27] = (e.pools.hand.len() as f32 / 5.0).min(2.0);

        // 28..33: pool counts
        let total_drinks: i32 = e.drinks.iter().map(|d| d.uses.max(0)).sum();
        g[28] = (e.pools.deck.len() as f32 / 25.0).min(2.0);
        g[29] = (e.pools.grave.len() as f32 / 25.0).min(2.0);
        g[30] = (e.pools.hold.len() as f32 / 5.0).min(2.0);
        g[31] = (e.pools.lost.len() as f32 / 15.0).min(2.0);
        g[32] = (total_drinks as f32 / 4.0).min(2.0);

        // 33..47: core gauges & buffs
        let conc = e.status_value("concentration");
        let rev = e.status_value("review");
        let agg = e.status_value("enthusiastic");
        let zeal = e.status_value("zeal");
        let pb_t = e.status_turns("parameterBuff");
        let ex_t = e.status_turns("parameterBuffPerTurn");
        let fpp = e.full_power_point;
        g[33] = ln1p_f(conc) / 5.0;
        g[34] = ln1p_f(rev) / 5.0;
        g[35] = ln1p_f(agg) / 5.0;
        g[36] = ln1p_f(zeal) / 5.0;
        g[37] = ln1p_f(pb_t) / 4.0;
        g[38] = if pb_t > 0 { 1.0 } else { 0.0 };
        g[39] = ln1p_f(ex_t) / 4.0;
        g[40] = if ex_t > 0 { 1.0 } else { 0.0 };
        g[41] = ln1p_f(fpp) / 3.0;
        g[42] = (fpp.clamp(0, 10) as f32) / 10.0;
        g[43] = (e.full_power_point_sum as f32 / 20.0).min(3.0);
        g[44] = (conc as f32 / 30.0).min(5.0);
        g[45] = (rev as f32 / 30.0).min(5.0);
        g[46] = (agg as f32 / 30.0).min(5.0);

        // 47..54: stance
        g[47] = if e.stance.ty == 0 { 1.0 } else { 0.0 };
        g[48] = if e.stance.ty == 1 { 1.0 } else { 0.0 };
        g[49] = if e.stance.ty == 2 { 1.0 } else { 0.0 };
        g[50] = if e.stance.ty == 3 { 1.0 } else { 0.0 };
        g[51] = if e.stance.ty == 4 { 1.0 } else { 0.0 };
        g[52] = (e.stance.step as f32 / 2.0).min(2.0);
        g[53] = if e.has("stanceLock")
            || e.has("stanceLockConcentration")
            || e.has("stanceLockFullPower")
            || e.has("stanceLockPreservation")
        {
            1.0
        } else {
            0.0
        };

        // 54..64: multipliers & special flags
        g[54] = (e.lesson_add_multiple() - 1.0).clamp(-1.0, 4.0);
        g[55] = (e.lesson_buff_multiple() - 1.0).clamp(-1.0, 4.0);
        g[56] = (e.statuses.multiple("reviewMultiple", true) - 1.0).clamp(-1.0, 4.0);
        g[57] = (e.status_value("reviewCountAdd") as f32).min(4.0);
        g[58] = if e.has("effectPlayCountBuff") { 1.0 } else { 0.0 };
        g[59] = if e.has("staminaConsumptionDown") { 1.0 } else { 0.0 };
        g[60] = if e.has("staminaConsumptionAdd") { 1.0 } else { 0.0 };
        g[61] = (e.status_value("staminaConsumptionDownFix") as f32 / 3.0).min(3.0);
        g[62] = if e.has("slump") { 1.0 } else { 0.0 };
        g[63] = if e.has("pride") { 1.0 } else { 0.0 };
        g
    }

    /// Extract a strictly blind-play public feature snapshot from `Engine`.
    pub fn extract_state(&self, e: &mut Engine, legal_filter: Option<&[i32]>) -> ExtractedState {
        let g = Self::global_features(e);

        // Legal actions
        let legal_actions: Vec<i32> = if let Some(filt) = legal_filter {
            filt.to_vec()
        } else {
            let mut leg = Vec::with_capacity(12);
            for i in 0..e.pools.hand.len() {
                if e.can_play_card(i).unwrap_or(false) {
                    leg.push(i as i32);
                }
            }
            for (di, d) in e.drinks.iter().enumerate() {
                if d.uses > 0 {
                    leg.push(-2 - di as i32);
                }
            }
            leg.push(-1);
            leg
        };

        // Hand cards
        let hand_cs: Vec<C> = e.pools.hand.clone();
        let mut hand_ids = Vec::with_capacity(hand_cs.len());
        let mut hand_feats = Vec::with_capacity(hand_cs.len());
        for (i, &c) in hand_cs.iter().enumerate() {
            let playable = legal_actions.contains(&(i as i32));
            let (vid, feats) = self.card_features(e, c, playable);
            hand_ids.push(vid);
            hand_feats.push(feats);
        }

        // Deck / grave / hold cards (unordered multisets; mean-pooled in NN so order is irrelevant!)
        let deck_cs = e.pools.deck.clone();
        let grave_cs = e.pools.grave.clone();
        let hold_cs = e.pools.hold.clone();
        let mut extract_pool = |cs: Vec<C>| -> (Vec<u16>, Vec<[f32; CARD_FEAT_DIM]>) {
            let mut ids = Vec::with_capacity(cs.len());
            let mut fts = Vec::with_capacity(cs.len());
            for c in cs {
                let (vid, feats) = self.card_features(e, c, false);
                ids.push(vid);
                fts.push(feats);
            }
            (ids, fts)
        };
        let (deck_ids, deck_feats) = extract_pool(deck_cs);
        let (grave_ids, grave_feats) = extract_pool(grave_cs);
        let (hold_ids, hold_feats) = extract_pool(hold_cs);

        let mut drink_ids = Vec::new();
        for d in &e.drinks {
            let did = self.drink_idx(d.id());
            for _ in 0..d.uses.max(0) {
                drink_ids.push(did);
            }
        }

        let mut ench_ids = Vec::new();
        for en in e.enchantments.iter() {
            let eid = en.enchant_id();
            if !eid.is_empty() {
                ench_ids.push(self.ench_idx(eid));
            }
        }

        let mut legal_kinds = Vec::with_capacity(legal_actions.len());
        let mut legal_ids = Vec::with_capacity(legal_actions.len());
        let mut legal_hand_pos = Vec::with_capacity(legal_actions.len());
        for &act in &legal_actions {
            if act >= 0 {
                let pos = act as usize;
                legal_kinds.push(0u8);
                legal_ids.push(hand_ids.get(pos).copied().unwrap_or(0));
                legal_hand_pos.push(pos as u8);
            } else if act <= -2 {
                let slot = (-2_i64 - act as i64) as usize;
                let did = e.drinks.get(slot).map(|d| self.drink_idx(d.id())).unwrap_or(0);
                legal_kinds.push(1u8);
                legal_ids.push(did);
                legal_hand_pos.push(0u8);
            } else {
                legal_kinds.push(2u8);
                legal_ids.push(0u16);
                legal_hand_pos.push(0u8);
            }
        }

        ExtractedState {
            global: g,
            hand_ids,
            hand_feats,
            deck_ids,
            deck_feats,
            grave_ids,
            grave_feats,
            hold_ids,
            hold_feats,
            drink_ids,
            ench_ids,
            legal_actions,
            legal_kinds,
            legal_ids,
            legal_hand_pos,
        }
    }

    #[inline]
    pub(crate) fn card_features_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(
        &self,
        sim: &mut crate::sim::SimCore<O, S>,
        c: u16,
        playable: bool,
    ) -> (u16, [f32; CARD_FEAT_DIM]) {
        let (fi, up, cust, added_len, l_val, l_hit) = sim.card_nn_fields(c);
        let fidx = fi as usize;
        let vocab_id = self.form_to_vocab_card.get(fidx).copied().unwrap_or(0);
        let mut out = [0.0f32; CARD_FEAT_DIM];
        if let Some(st) = self.form_static.get(fidx) {
            out[..CARD_STATIC_DIM].copy_from_slice(st);
        }
        let (stamina_cost, buff_cost) = sim.card_nn_costs(c);
        out[20] = ((up as i32).clamp(0, 3) as f32) / 2.0;
        out[21] = ((cust as i32).clamp(0, 6) as f32) / 3.0;
        out[22] = ((added_len as usize).min(10) as f32) / 5.0;
        out[23] = ((l_val as i32).clamp(-30, 120) as f32) / 30.0;
        out[24] = ((l_hit as i32).clamp(-2, 6) as f32) / 3.0;
        out[25] = (stamina_cost.clamp(0, 30) as f32) / 15.0;
        out[26] = (buff_cost.clamp(0, 20) as f32) / 10.0;
        out[27] = if playable { 1.0 } else { 0.0 };
        (vocab_id, out)
    }

    #[inline]
    pub(crate) fn ench_vocab_id_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(
        &self,
        sim: &crate::sim::SimCore<O, S>,
        is_opening: bool,
        def_idx: u16,
    ) -> Option<u16> {
        if is_opening {
            let id = sim.nn_opening_enchant_id(def_idx);
            if id.is_empty() {
                None
            } else {
                Some(self.ench_idx(id))
            }
        } else {
            Some(self.ench_def_to_vocab.get(def_idx as usize).copied().unwrap_or(0))
        }
    }

    pub(crate) fn global_features_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(
        sim: &crate::sim::SimCore<O, S>,
    ) -> [f32; GLOBAL_DIM] {
        use crate::status::Kind as SK;
        let mut g = [0.0f32; GLOBAL_DIM];
        let limit = sim.limit_turn().max(1);
        let turn = sim.turn().clamp(1, limit);
        let rem = (limit - turn).max(0);
        let score = sim.score_of().max(0);
        let limit_border = sim.limit_border();

        // 0..8: turn & stage
        g[0] = turn as f32 / limit as f32;
        g[1] = (rem as f32 / 12.0).min(2.0);
        g[2] = if rem == 0 { 1.0 } else { 0.0 };
        g[3] = if rem <= 1 { 1.0 } else { 0.0 };
        g[4] = (limit as f32 / 16.0).min(2.0);
        g[5] = if limit_border > 0 { 1.0 } else { 0.0 };
        g[6] = if limit_border > 0 {
            (score as f32 / limit_border as f32).min(1.5)
        } else {
            0.0
        };
        g[7] = (turn as f32 / 12.0).min(2.0);

        // 8..11: plan one-hot (1=Plan1, 2=Plan2, 3=Plan3)
        let plan = sim.plan_code();
        g[8] = if plan == 1 { 1.0 } else { 0.0 };
        g[9] = if plan == 2 { 1.0 } else { 0.0 };
        g[10] = if plan == 3 { 1.0 } else { 0.0 };

        // 11..18: turn permils (score multipliers)
        let cur_p = sim.nn_permil_for_turn(turn).max(1) as f32;
        let next_p = if turn < limit {
            sim.nn_permil_for_turn(turn + 1).max(1) as f32
        } else {
            cur_p
        };
        let last_p = sim.nn_permil_for_turn(limit).max(1) as f32;
        let mut max_rem_p = cur_p;
        let mut sum_rem_p = 0.0f32;
        let mut rem_cnt = 0;
        for t in turn..=limit {
            let pt = sim.nn_permil_for_turn(t).max(1) as f32;
            if pt > max_rem_p {
                max_rem_p = pt;
            }
            sum_rem_p += pt;
            rem_cnt += 1;
        }
        let mean_rem_p = if rem_cnt > 0 {
            sum_rem_p / rem_cnt as f32
        } else {
            cur_p
        };
        let mut rem_at_peak = 0;
        for t in turn..=limit {
            if (sim.nn_permil_for_turn(t) as f32) >= max_rem_p * 0.98 {
                rem_at_peak += 1;
            }
        }
        g[11] = (cur_p / 10000.0).min(5.0);
        g[12] = (max_rem_p / 10000.0).min(5.0);
        g[13] = (cur_p / max_rem_p.max(1.0)).min(1.5);
        g[14] = (next_p / 10000.0).min(5.0);
        g[15] = (last_p / 10000.0).min(5.0);
        g[16] = (mean_rem_p / 10000.0).min(5.0);
        g[17] = (rem_at_peak as f32 / (rem_cnt.max(1) as f32)).min(1.0);

        // 18..28: resources & action economy
        let max_s = sim.max_stamina().max(1) as f32;
        let stam = sim.stamina();
        let blk = sim.block();
        g[18] = (stam as f32 / max_s).clamp(0.0, 1.5);
        g[19] = (stam as f32 / 40.0).clamp(0.0, 2.0);
        g[20] = (max_s / 50.0).clamp(0.0, 2.0);
        g[21] = ln1p_f(blk) / 6.0;
        g[22] = (blk as f32 / 100.0).min(5.0);
        g[23] = (sim.play_count() as f32 / 4.0).min(3.0);
        g[24] = (sim.remaining_plays() as f32 / 4.0).min(3.0);
        g[25] = ln1p_f(score) / 14.0;
        g[26] = ((score as f32).sqrt() / 1000.0).min(5.0);
        g[27] = (sim.hand_len() as f32 / 5.0).min(2.0);

        // 28..33: pool counts
        let total_drinks = sim.drinks_remaining();
        g[28] = (sim.deck_len() as f32 / 25.0).min(2.0);
        g[29] = (sim.grave_len() as f32 / 25.0).min(2.0);
        g[30] = (sim.hold_len() as f32 / 5.0).min(2.0);
        g[31] = (sim.lost_len() as f32 / 15.0).min(2.0);
        g[32] = (total_drinks as f32 / 4.0).min(2.0);

        // 33..47: core gauges & buffs
        let conc = sim.concentration();
        let rev = sim.review();
        let agg = sim.aggressive();
        let zeal = sim.zeal();
        let pb_t = sim.nn_layer_turns(SK::parameterBuff);
        let ex_t = sim.nn_layer_turns(SK::parameterBuffPerTurn);
        let fpp = sim.full_power_point();
        g[33] = ln1p_f(conc) / 5.0;
        g[34] = ln1p_f(rev) / 5.0;
        g[35] = ln1p_f(agg) / 5.0;
        g[36] = ln1p_f(zeal) / 5.0;
        g[37] = ln1p_f(pb_t) / 4.0;
        g[38] = if pb_t > 0 { 1.0 } else { 0.0 };
        g[39] = ln1p_f(ex_t) / 4.0;
        g[40] = if ex_t > 0 { 1.0 } else { 0.0 };
        g[41] = ln1p_f(fpp) / 3.0;
        g[42] = (fpp.clamp(0, 10) as f32) / 10.0;
        g[43] = (sim.full_power_point_sum() as f32 / 20.0).min(3.0);
        g[44] = (conc as f32 / 30.0).min(5.0);
        g[45] = (rev as f32 / 30.0).min(5.0);
        g[46] = (agg as f32 / 30.0).min(5.0);

        // 47..54: stance
        let st_ty = sim.stance_ty();
        g[47] = if st_ty == 0 { 1.0 } else { 0.0 };
        g[48] = if st_ty == 1 { 1.0 } else { 0.0 };
        g[49] = if st_ty == 2 { 1.0 } else { 0.0 };
        g[50] = if st_ty == 3 { 1.0 } else { 0.0 };
        g[51] = if st_ty == 4 { 1.0 } else { 0.0 };
        g[52] = (sim.stance_step() as f32 / 2.0).min(2.0);
        g[53] = if sim.nn_has_layer(SK::stanceLock)
            || sim.nn_has_layer(SK::stanceLockConcentration)
            || sim.nn_has_layer(SK::stanceLockFullPower)
            || sim.nn_has_layer(SK::stanceLockPreservation)
        {
            1.0
        } else {
            0.0
        };

        // 54..64: multipliers & special flags
        g[54] = (sim.nn_lesson_add_multiple() - 1.0).clamp(-1.0, 4.0);
        g[55] = (sim.nn_lesson_buff_multiple() - 1.0).clamp(-1.0, 4.0);
        g[56] = (sim.nn_review_multiple() - 1.0).clamp(-1.0, 4.0);
        g[57] = (sim.nn_layer_val(SK::reviewCountAdd) as f32).min(4.0);
        g[58] = if sim.nn_has_layer(SK::effectPlayCountBuff) { 1.0 } else { 0.0 };
        g[59] = if sim.nn_has_layer(SK::staminaConsumptionDown) { 1.0 } else { 0.0 };
        g[60] = if sim.nn_has_layer(SK::staminaConsumptionAdd) { 1.0 } else { 0.0 };
        g[61] = (sim.nn_layer_val(SK::staminaConsumptionDownFix) as f32 / 3.0).min(3.0);
        g[62] = if sim.nn_has_layer(SK::slump) { 1.0 } else { 0.0 };
        g[63] = if sim.nn_has_layer(SK::pride) { 1.0 } else { 0.0 };
        g
    }

    /// Extract a strictly blind-play public feature snapshot directly from `SimCore` (dense table lookups, zero string hashing per card).
    pub fn extract_state_sim<O: crate::sim::SimObserver, S: crate::sim::SelectDriver>(
        &self,
        sim: &mut crate::sim::SimCore<O, S>,
        legal_filter: Option<&[i32]>,
    ) -> ExtractedState {
        let g = Self::global_features_sim(sim);

        let legal_actions: Vec<i32> = if let Some(filt) = legal_filter {
            filt.to_vec()
        } else {
            let mut leg = Vec::with_capacity(12);
            let hn = sim.hand_len();
            for i in 0..hn {
                if sim.can_play_card(i) {
                    leg.push(i as i32);
                }
            }
            let nd = sim.drinks_len();
            for di in 0..nd {
                if sim.drink_uses(di) > 0 {
                    leg.push(-2 - di as i32);
                }
            }
            leg.push(-1);
            leg
        };

        let hn = sim.hand_len();
        let mut hand_ids = Vec::with_capacity(hn);
        let mut hand_feats = Vec::with_capacity(hn);
        for i in 0..hn {
            let c = sim.pool_card_at(0, i);
            let playable = legal_actions.contains(&(i as i32));
            let (vid, feats) = self.card_features_sim(sim, c, playable);
            hand_ids.push(vid);
            hand_feats.push(feats);
        }

        let extract_pool = |sim: &mut crate::sim::SimCore<O, S>, pi: usize| -> (Vec<u16>, Vec<[f32; CARD_FEAT_DIM]>) {
            let pn = sim.pool_len(pi);
            let mut ids = Vec::with_capacity(pn);
            let mut fts = Vec::with_capacity(pn);
            for i in 0..pn {
                let c = sim.pool_card_at(pi, i);
                let (vid, feats) = self.card_features_sim(sim, c, false);
                ids.push(vid);
                fts.push(feats);
            }
            (ids, fts)
        };
        let (deck_ids, deck_feats) = extract_pool(sim, 1);
        let (grave_ids, grave_feats) = extract_pool(sim, 2);
        let (hold_ids, hold_feats) = extract_pool(sim, 4);

        let mut drink_ids = Vec::new();
        let nd = sim.drinks_len();
        for di in 0..nd {
            let uses = sim.drink_uses(di).max(0);
            if uses > 0 {
                let did = self.drink_idx(sim.drink_id(di));
                for _ in 0..uses {
                    drink_ids.push(did);
                }
            }
        }

        let mut ench_ids = Vec::new();
        let ne = sim.nn_enchant_count();
        for i in 0..ne {
            if let Some((is_open, def_idx)) = sim.nn_enchant_ref(i) {
                if let Some(vid) = self.ench_vocab_id_sim(sim, is_open, def_idx) {
                    ench_ids.push(vid);
                }
            }
        }

        let mut legal_kinds = Vec::with_capacity(legal_actions.len());
        let mut legal_ids = Vec::with_capacity(legal_actions.len());
        let mut legal_hand_pos = Vec::with_capacity(legal_actions.len());
        for &act in &legal_actions {
            if act >= 0 {
                let pos = act as usize;
                legal_kinds.push(0u8);
                legal_ids.push(hand_ids.get(pos).copied().unwrap_or(0));
                legal_hand_pos.push(pos as u8);
            } else if act <= -2 {
                let slot = (-2_i64 - act as i64) as usize;
                let did = if slot < nd { self.drink_idx(sim.drink_id(slot)) } else { 0 };
                legal_kinds.push(1u8);
                legal_ids.push(did);
                legal_hand_pos.push(0u8);
            } else {
                legal_kinds.push(2u8);
                legal_ids.push(0u16);
                legal_hand_pos.push(0u8);
            }
        }

        ExtractedState {
            global: g,
            hand_ids,
            hand_feats,
            deck_ids,
            deck_feats,
            grave_ids,
            grave_feats,
            hold_ids,
            hold_feats,
            drink_ids,
            ench_ids,
            legal_actions,
            legal_kinds,
            legal_ids,
            legal_hand_pos,
        }
    }
}

fn compute_card_static(master: &Master, id: &str, up: i32, row: &Cell) -> [f32; CARD_STATIC_DIM] {
    let mut f = [0.0f32; CARD_STATIC_DIM];
    let cat = s(&row["category"]);
    f[0] = if cat.contains("Active") { 1.0 } else { 0.0 };
    f[1] = if cat.contains("Mental") { 1.0 } else { 0.0 };
    f[2] = if cat.contains("Trouble") { 1.0 } else { 0.0 };

    let rar = s(&row["rarity"]);
    f[3] = if rar.contains("Ssr") || rar.contains("Legend") {
        1.0
    } else if rar.contains("Sr") {
        0.67
    } else if rar.contains("R") {
        0.33
    } else {
        0.0
    };

    let move_pos = s(&row["playMovePositionType"]);
    f[4] = if b(&row["isEndTurnLost"]) || move_pos.ends_with("Lost") {
        1.0
    } else {
        0.0
    };
    f[5] = if move_pos.ends_with("Hold") || move_pos.ends_with("Hand") {
        1.0
    } else {
        0.0
    };

    let effs = master.card_effects(id, up);
    let mut lesson_val = 0i32;
    let mut lesson_hits = 0i32;
    let mut block = 0i32;
    let mut review = 0i32;
    let mut agg = 0i32;
    let mut conc = 0i32;
    let mut pbuff = 0i32;
    let mut fpp = 0i32;

    for ef in arr(&effs["effects"]) {
        let et = tail(s(&ef["effectType"]));
        let v1 = n(&ef["effectValue1"]);
        let cnt = n(&ef["effectCount"]).max(1);
        let turns = n(&ef["effectTurn"]);
        match et {
            "ExamLesson" | "ExamLessonFix" => {
                lesson_val += v1;
                lesson_hits += cnt;
            }
            "ExamLessonDependExamReview" => {
                f[8] = 1.0;
                lesson_hits += cnt;
            }
            "ExamLessonDependBlock" => {
                f[9] = 1.0;
                lesson_hits += cnt;
            }
            "ExamLessonDependExamCardPlayAggressive" => {
                f[10] = 1.0;
                lesson_hits += cnt;
            }
            "ExamBlock" | "ExamBlockFix" => block += v1 * cnt,
            "ExamReview" => review += v1 * cnt,
            "ExamCardPlayAggressive" => agg += v1 * cnt,
            "ExamLessonBuff" => conc += v1 * cnt,
            "ExamParameterBuff" | "ExamParameterBuffMultiplePerTurn" => {
                pbuff += turns.max(v1).max(1);
            }
            "ExamFullPowerPoint" => fpp += v1 * cnt,
            "ExamConcentration"
            | "ExamPreservation"
            | "ExamFullPower"
            | "ExamOverPreservation" => f[17] = 1.0,
            "ExamPlayableValueAdd"
            | "ExamCardDraw"
            | "ExamCardSearch"
            | "ExamCardDuplicate" => f[18] = 1.0,
            "ExamStatusEnchant"
            | "ExamStatusEnchantEncore"
            | "ExamCardSearchEffectPlayCountBuff"
            | "ExamCardGrow"
            | "ExamExtraTurn" => f[19] = 1.0,
            _ => {}
        }
    }
    f[6] = (lesson_val.clamp(0, 100) as f32) / 25.0;
    f[7] = (lesson_hits.clamp(0, 9) as f32) / 3.0;
    f[11] = (block.clamp(0, 45) as f32) / 15.0;
    f[12] = (review.clamp(0, 30) as f32) / 10.0;
    f[13] = (agg.clamp(0, 30) as f32) / 10.0;
    f[14] = (conc.clamp(0, 30) as f32) / 10.0;
    f[15] = (pbuff.clamp(0, 15) as f32) / 5.0;
    f[16] = (fpp.clamp(0, 20) as f32) / 10.0;
    f
}

#[derive(Debug, Clone)]
pub struct ExtractedState {
    pub global: [f32; GLOBAL_DIM],
    pub hand_ids: Vec<u16>,
    pub hand_feats: Vec<[f32; CARD_FEAT_DIM]>,
    pub deck_ids: Vec<u16>,
    pub deck_feats: Vec<[f32; CARD_FEAT_DIM]>,
    pub grave_ids: Vec<u16>,
    pub grave_feats: Vec<[f32; CARD_FEAT_DIM]>,
    pub hold_ids: Vec<u16>,
    pub hold_feats: Vec<[f32; CARD_FEAT_DIM]>,
    pub drink_ids: Vec<u16>,
    pub ench_ids: Vec<u16>,
    pub legal_actions: Vec<i32>,
    pub legal_kinds: Vec<u8>,
    pub legal_ids: Vec<u16>,
    pub legal_hand_pos: Vec<u8>,
}

#[cfg(test)]
mod feature_tests {
    use super::*;

    fn tables() -> Cell {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables
    }

    #[test]
    fn lesson_operands_change_payout_without_becoming_public_growth() {
        let mut tables = tables();
        tables["ProduceCard"] = data!([{"id":"hit","playEffects":[{"produceExamEffectId":"lesson"}]}]);
        tables["ProduceExamEffect"] = data!([{
            "id":"lesson","effectType":"ProduceExamEffectType_ExamLesson","effectValue1":4,"effectCount":1
        }]);
        tables["ProduceCardGrowEffect"] = data!([
            {"id":"value","effectType":"LessonAdd","value":3},
            {"id":"hits","effectType":"LessonCountAdd","value":1}
        ]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let vocab = NnVocab::from_master(&master);
        let mut wire = Engine::empty(master, &mut data!({"turnPermils":[1000],"noDraw":true}));
        wire.turn = 1;
        wire.limit_turn = 3;
        wire.play_per_turn = 2;
        let c = wire.add_card(data!({
            "id":"hit","lessonValueAdd":2,"customizeGrowEffectIds":["value","hits"],
            "addedGrows":[{"growType":"LessonAdd","value":10},{"growType":"LessonCountAdd","value":2}]
        }));
        wire.pools.hand.push(c);
        let mut sim = crate::sim::FastEngine::try_from_engine(&wire).unwrap();
        let before = vocab.extract_state_sim(&mut sim, None);
        assert_eq!(&before.hand_feats[0][22..25], &[2.0/5.0, 2.0/30.0, 0.0]);
        sim.step(0).unwrap();
        wire.step(0).unwrap();
        // (base 4 + visible 2 + intrinsic 3 + granted 10) × (1 + 1 + 2).
        assert_eq!((sim.score_of(), wire.score_of()), (76, 76));
        for after in [vocab.extract_state_sim(&mut sim, None), vocab.extract_state(&mut wire, None)] {
            assert_eq!(&after.grave_feats[0][22..25], &[2.0/5.0, 5.0/30.0, 1.0/3.0]);
        }
    }

    #[test]
    fn observing_random_cost_coupon_preserves_next_payment() {
        let mut tables = tables();
        tables["ProduceCard"] = data!([{"id":"card","stamina":6}]);
        tables["ProduceCardSearch"] = data!([{
            "id":"random_hand","cardPositionType":"Hand","orderType":"Random","limitCount":1
        }]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let vocab = NnVocab::from_master(&master);
        let mut wire = Engine::new(master, data!({
            "skipInitialTurnStart":true,"startTurn":1,"limitTurn":3,"stamina":20,"maxStamina":20,"randomState":12345,
            "initialHand":[{"id":"card"},{"id":"card"}]
        })).unwrap();
        wire.auto_end_turn = false;
        wire.statuses.push(Status::from_cell(&data!({
            "kind":"cardCostFix","searchId":"random_hand","turns":999,"uses":1,"value":0
        })));
        let mut observed = crate::sim::FastEngine::try_from_engine(&wire).unwrap();
        let mut control = observed.clone();
        let features = vocab.extract_state_sim(&mut observed, None);
        // Both cards see the same lottery; exactly one quotes the free payment.
        let free = features.hand_feats.iter().position(|f| f[25] == 0.0).unwrap();
        assert_eq!(features.hand_feats[1 - free][25], 6.0 / 15.0);
        assert_eq!(observed.rng(), control.rng());
        let start = observed.rng();
        observed.step(free as i32).unwrap();
        control.step(free as i32).unwrap();
        assert_ne!(observed.rng(), start, "a real payment resolves the lottery");
        assert_eq!(observed.rng(), control.rng());
        assert_eq!((observed.stamina(), control.stamina()), (20, 20));
    }
}

/// Streaming binary writer for `.gkds` training datasets.
pub struct GkdsWriter {
    w: BufWriter<File>,
    pub count: u64,
}

impl GkdsWriter {
    pub fn create(path: &Path, vocab: &NnVocab) -> R<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        w.write_all(GKDS_MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&(vocab.n_cards as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(vocab.n_drinks as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(vocab.n_enchs as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&vocab.vocab_hash.to_le_bytes())
            .map_err(|e| e.to_string())?;
        // Placeholder for n_samples at byte offset 28
        w.write_all(&0u64.to_le_bytes()).map_err(|e| e.to_string())?;
        Ok(Self { w, count: 0 })
    }

    pub fn write_sample(
        &mut self,
        st: &ExtractedState,
        chosen_idx: u8,
        final_ln_score: f32,
        cur_ln_score: f32,
        weight: f32,
    ) -> R<()> {
        let w = &mut self.w;
        for &x in &st.global {
            w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        let counts = [
            st.hand_ids.len().min(255) as u8,
            st.deck_ids.len().min(255) as u8,
            st.grave_ids.len().min(255) as u8,
            st.hold_ids.len().min(255) as u8,
            st.drink_ids.len().min(255) as u8,
            st.ench_ids.len().min(255) as u8,
            st.legal_actions.len().min(255) as u8,
            chosen_idx,
        ];
        w.write_all(&counts).map_err(|e| e.to_string())?;
        w.write_all(&final_ln_score.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&cur_ln_score.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&weight.to_le_bytes()).map_err(|e| e.to_string())?;

        let write_pool = |w: &mut BufWriter<File>,
                          ids: &[u16],
                          feats: &[[f32; CARD_FEAT_DIM]],
                          lim: usize|
         -> R<()> {
            for &id in ids.iter().take(lim) {
                w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            for row in feats.iter().take(lim) {
                for &v in row {
                    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
            Ok(())
        };
        write_pool(w, &st.hand_ids, &st.hand_feats, counts[0] as usize)?;
        write_pool(w, &st.deck_ids, &st.deck_feats, counts[1] as usize)?;
        write_pool(w, &st.grave_ids, &st.grave_feats, counts[2] as usize)?;
        write_pool(w, &st.hold_ids, &st.hold_feats, counts[3] as usize)?;
        for &id in st.drink_ids.iter().take(counts[4] as usize) {
            w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for &id in st.ench_ids.iter().take(counts[5] as usize) {
            w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        let n_leg = counts[6] as usize;
        w.write_all(&st.legal_kinds[..n_leg])
            .map_err(|e| e.to_string())?;
        for &id in &st.legal_ids[..n_leg] {
            w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.write_all(&st.legal_hand_pos[..n_leg])
            .map_err(|e| e.to_string())?;

        self.count += 1;
        Ok(())
    }

    pub fn finish(mut self) -> R<u64> {
        self.w.flush().map_err(|e| e.to_string())?;
        let mut f = self.w.into_inner().map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(28)).map_err(|e| e.to_string())?;
        f.write_all(&self.count.to_le_bytes())
            .map_err(|e| e.to_string())?;
        f.flush().map_err(|e| e.to_string())?;
        Ok(self.count)
    }
}

/// Streaming binary writer for `GKDS0002` counterfactual multi-world advantage datasets.
/// Identical to `GKDS0001` plus `n_leg` f32 advantage targets `A*(s, a_i) <= 0` per sample.
pub struct Gkds2Writer {
    w: BufWriter<File>,
    pub count: u64,
}

impl Gkds2Writer {
    pub fn create(path: &Path, vocab: &NnVocab) -> R<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        w.write_all(GKDS2_MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&(vocab.n_cards as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(vocab.n_drinks as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(vocab.n_enchs as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&vocab.vocab_hash.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&0u64.to_le_bytes()).map_err(|e| e.to_string())?;
        Ok(Self { w, count: 0 })
    }

    pub fn write_sample(
        &mut self,
        st: &ExtractedState,
        chosen_idx: u8,
        final_ln_score: f32,
        cur_ln_score: f32,
        weight: f32,
        adv_targets: &[f32],
    ) -> R<()> {
        let w = &mut self.w;
        for &x in &st.global {
            w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        let n_leg = st.legal_actions.len().min(255).min(adv_targets.len());
        let counts = [
            st.hand_ids.len().min(255) as u8,
            st.deck_ids.len().min(255) as u8,
            st.grave_ids.len().min(255) as u8,
            st.hold_ids.len().min(255) as u8,
            st.drink_ids.len().min(255) as u8,
            st.ench_ids.len().min(255) as u8,
            n_leg as u8,
            chosen_idx,
        ];
        w.write_all(&counts).map_err(|e| e.to_string())?;
        w.write_all(&final_ln_score.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&cur_ln_score.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&weight.to_le_bytes()).map_err(|e| e.to_string())?;

        let write_pool = |w: &mut BufWriter<File>,
                          ids: &[u16],
                          feats: &[[f32; CARD_FEAT_DIM]],
                          lim: usize|
         -> R<()> {
            for &id in ids.iter().take(lim) {
                w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            for row in feats.iter().take(lim) {
                for &v in row {
                    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
            Ok(())
        };
        write_pool(w, &st.hand_ids, &st.hand_feats, counts[0] as usize)?;
        write_pool(w, &st.deck_ids, &st.deck_feats, counts[1] as usize)?;
        write_pool(w, &st.grave_ids, &st.grave_feats, counts[2] as usize)?;
        write_pool(w, &st.hold_ids, &st.hold_feats, counts[3] as usize)?;
        for &id in st.drink_ids.iter().take(counts[4] as usize) {
            w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for &id in st.ench_ids.iter().take(counts[5] as usize) {
            w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.write_all(&st.legal_kinds[..n_leg])
            .map_err(|e| e.to_string())?;
        for &id in &st.legal_ids[..n_leg] {
            w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.write_all(&st.legal_hand_pos[..n_leg])
            .map_err(|e| e.to_string())?;
        for &adv in &adv_targets[..n_leg] {
            w.write_all(&adv.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        self.count += 1;
        Ok(())
    }

    pub fn finish(mut self) -> R<u64> {
        self.w.flush().map_err(|e| e.to_string())?;
        let mut f = self.w.into_inner().map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(28)).map_err(|e| e.to_string())?;
        f.write_all(&self.count.to_le_bytes())
            .map_err(|e| e.to_string())?;
        f.flush().map_err(|e| e.to_string())?;
        Ok(self.count)
    }
}

// ======================= Pure-Rust GKNet Inference =======================

struct LinearLayer {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>, // 8-output panels, then remaining scalar rows
    bias: Vec<f32>,   // [out_dim]
}

impl LinearLayer {
    // Pack once on load. Adjacent lanes represent different output neurons:
    // LLVM can vectorize the inner loop without reassociating any dot product.
    const LANES: usize = 8;

    fn from_rows(in_dim: usize, out_dim: usize, rows: Vec<f32>, bias: Vec<f32>) -> Self {
        let packed_rows = out_dim / Self::LANES * Self::LANES;
        let weight = if packed_rows == 0 {
            rows
        } else {
            let mut packed = Vec::with_capacity(rows.len());
            for r in (0..packed_rows).step_by(Self::LANES) {
                for i in 0..in_dim {
                    for lane in 0..Self::LANES {
                        packed.push(rows[(r + lane) * in_dim + i]);
                    }
                }
            }
            packed.extend_from_slice(&rows[packed_rows * in_dim..]);
            packed
        };
        Self { in_dim, out_dim, weight, bias }
    }

    #[inline]
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        let mut o = packed_avx::write_panels(&self.weight, &self.bias, x, out);
        while o + Self::LANES <= out.len() {
            let mut sums: [f32; Self::LANES] = self.bias[o..o + Self::LANES].try_into().unwrap();
            let panel = &self.weight[o * self.in_dim..(o + Self::LANES) * self.in_dim];
            for (&xi, weights) in x.iter().zip(panel.chunks_exact(Self::LANES)) {
                for lane in 0..Self::LANES {
                    sums[lane] += weights[lane] * xi;
                }
            }
            out[o..o + Self::LANES].copy_from_slice(&sums);
            o += Self::LANES;
        }
        for o in o..out.len() {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = self.bias[o];
            for i in 0..self.in_dim {
                sum += row[i] * x[i];
            }
            out[o] = sum;
        }
    }
}

struct LayerNorm {
    dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    #[inline]
    fn forward_inplace(&self, x: &mut [f32]) {
        let inv = 1.0 / self.dim as f32;
        let mean: f32 = x.iter().sum::<f32>() * inv;
        let var: f32 = x.iter().map(|&v| {
            let d = v - mean;
            d * d
        }).sum::<f32>() * inv;
        let inv_std = 1.0 / (var + 1e-5).sqrt();
        for i in 0..self.dim {
            x[i] = (x[i] - mean) * inv_std * self.weight[i] + self.bias[i];
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

struct ResBlock {
    fc1: LinearLayer,
    ln1: LayerNorm,
    fc2: LinearLayer,
    ln2: LayerNorm,
}

impl ResBlock {
    fn forward_inplace(&self, x: &mut [f32], buf: &mut [f32], out2: &mut [f32]) {
        self.fc1.forward(x, buf);
        self.ln1.forward_inplace(buf);
        silu_inplace(buf);
        self.fc2.forward(buf, out2);
        self.ln2.forward_inplace(out2);
        for i in 0..x.len() {
            x[i] = silu(x[i] + out2[i]);
        }
    }
}

/// The teacher and compact policy differ only in this state transform and its
/// projection into the shared action head.
struct StateTrunk {
    input: LinearLayer,
    norm: LayerNorm,
    blocks: [ResBlock; 2],
}

impl StateTrunk {
    fn read(r: &mut impl Read, input_dim: usize, width: usize) -> R<Self> {
        let input = read_linear(r, input_dim, width)?;
        let norm = read_ln(r, width)?;
        let mut block = || -> R<ResBlock> {
            Ok(ResBlock {
                fc1: read_linear(r, width, width)?,
                ln1: read_ln(r, width)?,
                fc2: read_linear(r, width, width)?,
                ln2: read_ln(r, width)?,
            })
        };
        Ok(Self { input, norm, blocks: [block()?, block()?] })
    }

    fn forward(&self, x: &[f32], h: &mut [f32], tmp: &mut [f32], out: &mut [f32]) {
        self.input.forward(x, h);
        self.norm.forward_inplace(h);
        silu_inplace(h);
        for block in &self.blocks { block.forward_inplace(h, tmp, out); }
    }
}

/// Pure-Rust zero-dependency `GKNet` Policy + Value network loaded from `.gknn`.
pub struct GkNet {
    // Identifies immutable encoder weights even if a later model reuses its address.
    cache_epoch: u64,
    pub n_cards: usize,
    pub n_drinks: usize,
    pub n_enchs: usize,
    pub vocab_hash: u64,
    pub emb_dim: usize,    // 32
    pub card_hid: usize,   // 64
    pub trunk_hid: usize,  // 256
    pub head_hid: usize,   // 64
    emb_card: Vec<f32>,    // [n_cards, emb_dim]
    emb_drink: Vec<f32>,   // [n_drinks, emb_dim]
    emb_ench: Vec<f32>,    // [n_enchs, emb_dim]
    card_enc: LinearLayer, // (emb_dim + CARD_FEAT_DIM) -> card_hid
    drink_enc: LinearLayer,// (emb_dim + DRINK_AUX_DIM) -> card_hid
    end_emb: Vec<f32>,     // [card_hid]
    trunk: StateTrunk,
    val_fc1: LinearLayer,  // trunk_hid -> head_hid
    val_fc2: LinearLayer,  // head_hid -> 1
    pol_state: LinearLayer,// trunk_hid -> head_hid
    pol_act: LinearLayer,  // card_hid -> head_hid
    pol_out: LinearLayer,  // head_hid -> 1 (GKNN0001) or 2 (GKNN0002: [logit, adv])
    pub has_adv_head: bool,
}

fn read_u32(r: &mut impl Read) -> R<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("read u32: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> R<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("read u64: {e}"))?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32_vec(r: &mut impl Read, len: usize) -> R<Vec<f32>> {
    let mut bytes = vec![0u8; len * 4];
    r.read_exact(&mut bytes)
        .map_err(|e| format!("read f32[{len}]: {e}"))?;
    let mut out = Vec::with_capacity(len);
    for ch in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

// Decode directly into the final tensor. A malformed, truncated file cannot
// trigger a speculative allocation for an entire enormous embedding table.
fn read_weights(r: &mut impl Read, len: usize) -> R<Vec<f32>> {
    let mut out = Vec::with_capacity(len.min(1 << 18));
    let mut buf = [0u8; 8192];
    while out.len() < len {
        let n = (len - out.len()).min(buf.len() / 4) * 4;
        r.read_exact(&mut buf[..n]).map_err(|e| format!("read {len} weights: {e}"))?;
        for bytes in buf[..n].chunks_exact(4) {
            let w = f32::from_le_bytes(bytes.try_into().unwrap());
            if !w.is_finite() { return Err("nonfinite neural weight".into()); }
            out.push(w);
        }
    }
    Ok(out)
}

fn read_linear(r: &mut impl Read, in_dim: usize, out_dim: usize) -> R<LinearLayer> {
    let weight = read_weights(r, out_dim * in_dim)?;
    let bias = read_weights(r, out_dim)?;
    Ok(LinearLayer::from_rows(in_dim, out_dim, weight, bias))
}

fn read_ln(r: &mut impl Read, dim: usize) -> R<LayerNorm> {
    let weight = read_weights(r, dim)?;
    let bias = read_weights(r, dim)?;
    Ok(LayerNorm { dim, weight, bias })
}

impl GkNet {
    pub fn load(path: &Path, expected_vocab_hash: Option<u64>) -> R<Self> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        Self::from_reader(f, path, expected_vocab_hash)
    }

    fn from_reader(mut f: impl Read, path: &Path, expected_vocab_hash: Option<u64>) -> R<Self> {
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)
            .map_err(|e| format!("read magic: {e}"))?;
        let has_adv_head = if &magic == GKNN_MAGIC {
            false
        } else if &magic == GKNN2_MAGIC {
            true
        } else {
            return Err(format!("invalid .gknn magic in {}", path.display()));
        };
        let n_cards = read_u32(&mut f)? as usize;
        let n_drinks = read_u32(&mut f)? as usize;
        let n_enchs = read_u32(&mut f)? as usize;
        let vocab_hash = read_u64(&mut f)?;
        if let Some(exp) = expected_vocab_hash {
            if exp != vocab_hash {
                return Err(format!(
                    ".gknn vocab hash mismatch (file={vocab_hash:#x}, master={exp:#x}); rebuild master/model"
                ));
            }
        }
        let emb_dim = read_u32(&mut f)? as usize;
        let card_hid = read_u32(&mut f)? as usize;
        let trunk_hid = read_u32(&mut f)? as usize;
        let head_hid = read_u32(&mut f)? as usize;

        // Vocab IDs are u16. Bound layer widths before computing tensor sizes
        // (including on 32-bit targets), not after allocating their payloads.
        if [n_cards, n_drinks, n_enchs].iter().any(|&n| !(1..=65536).contains(&n))
            || [emb_dim, card_hid, trunk_hid, head_hid].iter().any(|&d| !(1..=4096).contains(&d))
        {
            return Err("invalid .gknn dimensions".into());
        }
        let emb_card = read_weights(&mut f, n_cards * emb_dim)?;
        let emb_drink = read_weights(&mut f, n_drinks * emb_dim)?;
        let emb_ench = read_weights(&mut f, n_enchs * emb_dim)?;
        let card_enc = read_linear(&mut f, emb_dim + CARD_FEAT_DIM, card_hid)?;
        let drink_enc = read_linear(&mut f, emb_dim + DRINK_AUX_DIM, card_hid)?;
        let end_emb = read_weights(&mut f, card_hid)?;

        let trunk_in_dim = GLOBAL_DIM + card_hid * 5 + emb_dim * 2;
        let trunk = StateTrunk::read(&mut f, trunk_in_dim, trunk_hid)?;
        let val_fc1 = read_linear(&mut f, trunk_hid, head_hid)?;
        let val_fc2 = read_linear(&mut f, head_hid, 1)?;
        let pol_state = read_linear(&mut f, trunk_hid, head_hid)?;
        let pol_act = read_linear(&mut f, card_hid, head_hid)?;
        let pol_out = read_linear(&mut f, head_hid, if has_adv_head { 2 } else { 1 })?;

        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_MODEL: AtomicU64 = AtomicU64::new(1);
        Ok(Self {
            cache_epoch: NEXT_MODEL.fetch_add(1, Ordering::Relaxed),
            n_cards,
            n_drinks,
            n_enchs,
            vocab_hash,
            emb_dim,
            card_hid,
            trunk_hid,
            head_hid,
            emb_card,
            emb_drink,
            emb_ench,
            card_enc,
            drink_enc,
            end_emb,
            trunk,
            val_fc1,
            val_fc2,
            pol_state,
            pol_act,
            pol_out,
            has_adv_head,
        })
    }

    #[inline]
    fn encode_card(&self, vid: u16, feats: &[f32; CARD_FEAT_DIM], inp: &mut [f32], out: &mut [f32]) {
        let id = (vid as usize).min(self.n_cards - 1);
        let emb = &self.emb_card[id * self.emb_dim..(id + 1) * self.emb_dim];
        inp[..self.emb_dim].copy_from_slice(emb);
        inp[self.emb_dim..].copy_from_slice(feats);
        self.card_enc.forward(inp, out);
        silu_inplace(out);
    }

    /// Run a single forward pass, returning `(action_logits, predicted_ln_final_score)`.
    pub fn forward(&self, st: &ExtractedState) -> (Vec<f32>, f32) {
        let (logits, _advs, v) = self.forward_v2(st);
        (logits, v)
    }

    /// Run a single forward pass returning `(action_logits, action_advantages, predicted_ln_final_score)`.
    /// For `GKNN0001` models, `action_advantages` is zero-filled; for `GKNN0002`, it predicts
    /// calibrated relative blind-play advantage `A(s, a_i) = E[ln_score(s, a_i)] - max_j E[ln_score(s, a_j)]`.
    pub fn forward_v2(&self, st: &ExtractedState) -> (Vec<f32>, Vec<f32>, f32) {
        let ch = self.card_hid;
        let ed = self.emb_dim;
        let mut card_input = vec![0.0; ed + CARD_FEAT_DIM];

        // Encode hand cards & compute mean + max pool
        let mut hand_h: Vec<Vec<f32>> = Vec::with_capacity(st.hand_ids.len());
        let mut hand_mean = vec![0.0f32; ch];
        let mut hand_max = vec![f32::NEG_INFINITY; ch];
        if !st.hand_ids.is_empty() {
            let inv = 1.0 / st.hand_ids.len() as f32;
            for (i, &vid) in st.hand_ids.iter().enumerate() {
                let mut h = vec![0.0f32; ch];
                self.encode_card(vid, &st.hand_feats[i], &mut card_input, &mut h);
                for k in 0..ch {
                    hand_mean[k] += h[k] * inv;
                    if h[k] > hand_max[k] {
                        hand_max[k] = h[k];
                    }
                }
                hand_h.push(h);
            }
        } else {
            hand_max.fill(0.0);
        }

        let mut pool_mean = |ids: &[u16], feats: &[[f32; CARD_FEAT_DIM]]| -> Vec<f32> {
            let mut mean = vec![0.0f32; ch];
            if ids.is_empty() {
                return mean;
            }
            let inv = 1.0 / ids.len() as f32;
            let mut tmp = vec![0.0f32; ch];
            for (i, &vid) in ids.iter().enumerate() {
                self.encode_card(vid, &feats[i], &mut card_input, &mut tmp);
                for k in 0..ch {
                    mean[k] += tmp[k] * inv;
                }
            }
            mean
        };
        let deck_mean = pool_mean(&st.deck_ids, &st.deck_feats);
        let grave_mean = pool_mean(&st.grave_ids, &st.grave_feats);
        let hold_mean = pool_mean(&st.hold_ids, &st.hold_feats);

        // Drinks sum-pool
        let mut drink_pool = vec![0.0f32; ed];
        for &vid in &st.drink_ids {
            let id = (vid as usize).min(self.n_drinks - 1);
            let emb = &self.emb_drink[id * ed..(id + 1) * ed];
            for k in 0..ed {
                drink_pool[k] += emb[k];
            }
        }

        // Enchants mean-pool (with log-count scaling via mean * ln1p(len))
        let mut ench_pool = vec![0.0f32; ed];
        if !st.ench_ids.is_empty() {
            let scale = (st.ench_ids.len() as f32).ln_1p() / (st.ench_ids.len() as f32);
            for &vid in &st.ench_ids {
                let id = (vid as usize).min(self.n_enchs - 1);
                let emb = &self.emb_ench[id * ed..(id + 1) * ed];
                for k in 0..ed {
                    ench_pool[k] += emb[k] * scale;
                }
            }
        }

        // Concatenate trunk input
        let trunk_in_dim = GLOBAL_DIM + ch * 5 + ed * 2;
        let mut trunk_x = Vec::with_capacity(trunk_in_dim);
        trunk_x.extend_from_slice(&st.global);
        trunk_x.extend_from_slice(&hand_mean);
        trunk_x.extend_from_slice(&hand_max);
        trunk_x.extend_from_slice(&deck_mean);
        trunk_x.extend_from_slice(&grave_mean);
        trunk_x.extend_from_slice(&hold_mean);
        trunk_x.extend_from_slice(&drink_pool);
        trunk_x.extend_from_slice(&ench_pool);

        let mut h = vec![0.0f32; self.trunk_hid];
        let mut buf = vec![0.0f32; self.trunk_hid];
        let mut out2 = vec![0.0; self.trunk_hid];
        self.trunk.forward(&trunk_x, &mut h, &mut buf, &mut out2);

        // Value head
        let mut vh = vec![0.0f32; self.head_hid];
        self.val_fc1.forward(&h, &mut vh);
        silu_inplace(&mut vh);
        let mut v_out = [0.0f32; 1];
        self.val_fc2.forward(&vh, &mut v_out);
        let ln_value = v_out[0];

        // Policy head (factorized state + action)
        let mut s_proj = vec![0.0f32; self.head_hid];
        self.pol_state.forward(&h, &mut s_proj);

        let mut logits = Vec::with_capacity(st.legal_actions.len());
        let mut advs = Vec::with_capacity(st.legal_actions.len());
        let mut a_proj = vec![0.0f32; self.head_hid];
        let mut d_emb = vec![0.0f32; ch];
        let mut d_inp = vec![0.0f32; ed + DRINK_AUX_DIM];

        for i in 0..st.legal_actions.len() {
            let kind = st.legal_kinds[i];
            let act_vec: &[f32] = match kind {
                0 => {
                    let pos = st.legal_hand_pos[i] as usize;
                    if let Some(v) = hand_h.get(pos) {
                        v.as_slice()
                    } else {
                        &self.end_emb
                    }
                }
                1 => {
                    self.encode_drink(st.legal_ids[i], &st.global, &mut d_inp, &mut d_emb);
                    &d_emb
                }
                _ => &self.end_emb,
            };
            let [logit, adv] = self.policy_outputs(&s_proj, act_vec, &mut a_proj);
            logits.push(logit);
            advs.push(adv);
        }

        (logits, advs, ln_value)
    }

    /// Convert raw logits into log-probabilities (log-softmax) for safe blending.
    pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
        if logits.is_empty() {
            return Vec::new();
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = logits.iter().map(|&x| (x - max_l).exp()).sum();
        let lse = max_l + sum_exp.max(1e-20).ln();
        logits.iter().map(|&x| x - lse).collect()
    }
}

/// Read the first `limit` `ExtractedState` records from a `.gkds` file (for PyTorch <-> Rust parity verification).
pub fn read_gkds_samples(path: &Path, limit: usize) -> R<Vec<ExtractedState>> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(|e| format!("magic: {e}"))?;
    let has_adv = if &magic == GKDS_MAGIC {
        false
    } else if &magic == GKDS2_MAGIC {
        true
    } else {
        return Err(format!("invalid .gkds magic in {}", path.display()));
    };
    let _nc = read_u32(&mut f)?;
    let _nd = read_u32(&mut f)?;
    let _ne = read_u32(&mut f)?;
    let _vhash = read_u64(&mut f)?;
    let n_samples = read_u64(&mut f)? as usize;
    let want = limit.min(n_samples);

    let read_u16_vec = |f: &mut File, cnt: usize| -> R<Vec<u16>> {
        let mut buf = vec![0u8; cnt * 2];
        f.read_exact(&mut buf).map_err(|e| format!("read u16[{cnt}]: {e}"))?;
        Ok(buf.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    };
    let read_pool = |f: &mut File, cnt: usize| -> R<(Vec<u16>, Vec<[f32; CARD_FEAT_DIM]>)> {
        let ids = read_u16_vec(f, cnt)?;
        let flat = read_f32_vec(f, cnt * CARD_FEAT_DIM)?;
        let mut feats = Vec::with_capacity(cnt);
        for ch in flat.chunks_exact(CARD_FEAT_DIM) {
            let mut row = [0.0f32; CARD_FEAT_DIM];
            row.copy_from_slice(ch);
            feats.push(row);
        }
        Ok((ids, feats))
    };

    let mut out = Vec::with_capacity(want);
    for _ in 0..want {
        let g_vec = read_f32_vec(&mut f, GLOBAL_DIM)?;
        let mut global = [0.0f32; GLOBAL_DIM];
        global.copy_from_slice(&g_vec);
        let mut counts = [0u8; 8];
        f.read_exact(&mut counts).map_err(|e| format!("counts: {e}"))?;
        let _meta = read_f32_vec(&mut f, 3)?;
        let (hand_ids, hand_feats) = read_pool(&mut f, counts[0] as usize)?;
        let (deck_ids, deck_feats) = read_pool(&mut f, counts[1] as usize)?;
        let (grave_ids, grave_feats) = read_pool(&mut f, counts[2] as usize)?;
        let (hold_ids, hold_feats) = read_pool(&mut f, counts[3] as usize)?;
        let drink_ids = read_u16_vec(&mut f, counts[4] as usize)?;
        let ench_ids = read_u16_vec(&mut f, counts[5] as usize)?;
        let n_leg = counts[6] as usize;
        let mut legal_kinds = vec![0u8; n_leg];
        f.read_exact(&mut legal_kinds).map_err(|e| format!("legal_kinds: {e}"))?;
        let legal_ids = read_u16_vec(&mut f, n_leg)?;
        let mut legal_hand_pos = vec![0u8; n_leg];
        f.read_exact(&mut legal_hand_pos).map_err(|e| format!("legal_hand_pos: {e}"))?;
        if has_adv {
            let _adv = read_f32_vec(&mut f, n_leg)?;
        }
        let legal_actions: Vec<i32> = (0..n_leg as i32).collect();
        out.push(ExtractedState {
            global,
            hand_ids,
            hand_feats,
            deck_ids,
            deck_feats,
            grave_ids,
            grave_feats,
            hold_ids,
            hold_feats,
            drink_ids,
            ench_ids,
            legal_actions,
            legal_kinds,
            legal_ids,
            legal_hand_pos,
        });
    }
    Ok(out)
}
