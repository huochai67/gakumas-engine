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
    card_static: HashMap<(String, i32), [f32; CARD_STATIC_DIM]>,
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
            card_static.insert((id.to_owned(), up), prof);
        }

        Self {
            n_cards: card_to_idx.len() + 1,
            n_drinks: drink_to_idx.len() + 1,
            n_enchs: ench_to_idx.len() + 1,
            card_to_idx,
            drink_to_idx,
            ench_to_idx,
            vocab_hash,
            card_static,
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
        let id = card.id().to_owned();
        let up = card.upgrade_count();
        let cust = card.customize_count();
        let added_len = card.added_grows().len();
        let l_val = card.lesson_value_add();
        let l_hit = card.lesson_hit_add();
        let vocab_id = self.card_idx(&id);

        let mut out = [0.0f32; CARD_FEAT_DIM];
        if let Some(st) = self
            .card_static
            .get(&(id.clone(), up))
            .or_else(|| self.card_static.get(&(id, 0)))
        {
            out[..CARD_STATIC_DIM].copy_from_slice(st);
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

    /// Extract a strictly blind-play public feature snapshot from `Engine`.
    pub fn extract_state(&self, e: &mut Engine, legal_filter: Option<&[i32]>) -> ExtractedState {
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
    weight: Vec<f32>, // [out_dim, in_dim] row-major
    bias: Vec<f32>,   // [out_dim]
}

impl LinearLayer {
    #[inline]
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for (o, dst) in out.iter_mut().enumerate() {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = self.bias[o];
            for i in 0..self.in_dim {
                sum += row[i] * x[i];
            }
            *dst = sum;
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
    fn forward_inplace(&self, x: &mut [f32], buf: &mut [f32]) {
        self.fc1.forward(x, buf);
        self.ln1.forward_inplace(buf);
        silu_inplace(buf);
        let mut out2 = vec![0.0f32; x.len()];
        self.fc2.forward(buf, &mut out2);
        self.ln2.forward_inplace(&mut out2);
        for i in 0..x.len() {
            x[i] = silu(x[i] + out2[i]);
        }
    }
}

/// Pure-Rust zero-dependency `GKNet` Policy + Value network loaded from `.gknn`.
pub struct GkNet {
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
    trunk_in: LinearLayer, // (GLOBAL_DIM + 2*card_hid + 3*card_hid + 2*emb_dim) -> trunk_hid
    trunk_ln: LayerNorm,
    res1: ResBlock,
    res2: ResBlock,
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

fn read_linear(r: &mut impl Read, in_dim: usize, out_dim: usize) -> R<LinearLayer> {
    let weight = read_f32_vec(r, out_dim * in_dim)?;
    let bias = read_f32_vec(r, out_dim)?;
    Ok(LinearLayer {
        in_dim,
        out_dim,
        weight,
        bias,
    })
}

fn read_ln(r: &mut impl Read, dim: usize) -> R<LayerNorm> {
    let weight = read_f32_vec(r, dim)?;
    let bias = read_f32_vec(r, dim)?;
    Ok(LayerNorm { dim, weight, bias })
}

impl GkNet {
    pub fn load(path: &Path, expected_vocab_hash: Option<u64>) -> R<Self> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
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

        let emb_card = read_f32_vec(&mut f, n_cards * emb_dim)?;
        let emb_drink = read_f32_vec(&mut f, n_drinks * emb_dim)?;
        let emb_ench = read_f32_vec(&mut f, n_enchs * emb_dim)?;
        let card_enc = read_linear(&mut f, emb_dim + CARD_FEAT_DIM, card_hid)?;
        let drink_enc = read_linear(&mut f, emb_dim + DRINK_AUX_DIM, card_hid)?;
        let end_emb = read_f32_vec(&mut f, card_hid)?;

        let trunk_in_dim = GLOBAL_DIM + card_hid * 5 + emb_dim * 2;
        let trunk_in = read_linear(&mut f, trunk_in_dim, trunk_hid)?;
        let trunk_ln = read_ln(&mut f, trunk_hid)?;
        let res1 = ResBlock {
            fc1: read_linear(&mut f, trunk_hid, trunk_hid)?,
            ln1: read_ln(&mut f, trunk_hid)?,
            fc2: read_linear(&mut f, trunk_hid, trunk_hid)?,
            ln2: read_ln(&mut f, trunk_hid)?,
        };
        let res2 = ResBlock {
            fc1: read_linear(&mut f, trunk_hid, trunk_hid)?,
            ln1: read_ln(&mut f, trunk_hid)?,
            fc2: read_linear(&mut f, trunk_hid, trunk_hid)?,
            ln2: read_ln(&mut f, trunk_hid)?,
        };
        let val_fc1 = read_linear(&mut f, trunk_hid, head_hid)?;
        let val_fc2 = read_linear(&mut f, head_hid, 1)?;
        let pol_state = read_linear(&mut f, trunk_hid, head_hid)?;
        let pol_act = read_linear(&mut f, card_hid, head_hid)?;
        let pol_out = read_linear(&mut f, head_hid, if has_adv_head { 2 } else { 1 })?;

        Ok(Self {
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
            trunk_in,
            trunk_ln,
            res1,
            res2,
            val_fc1,
            val_fc2,
            pol_state,
            pol_act,
            pol_out,
            has_adv_head,
        })
    }

    #[inline]
    fn encode_card(&self, vid: u16, feats: &[f32; CARD_FEAT_DIM], out: &mut [f32]) {
        let id = (vid as usize).min(self.n_cards - 1);
        let emb = &self.emb_card[id * self.emb_dim..(id + 1) * self.emb_dim];
        let mut inp = [0.0f32; 64]; // emb_dim (32) + CARD_FEAT_DIM (28) = 60 <= 64
        let tot = self.emb_dim + CARD_FEAT_DIM;
        inp[..self.emb_dim].copy_from_slice(emb);
        inp[self.emb_dim..tot].copy_from_slice(feats);
        self.card_enc.forward(&inp[..tot], out);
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

        // Encode hand cards & compute mean + max pool
        let mut hand_h: Vec<Vec<f32>> = Vec::with_capacity(st.hand_ids.len());
        let mut hand_mean = vec![0.0f32; ch];
        let mut hand_max = vec![f32::NEG_INFINITY; ch];
        if !st.hand_ids.is_empty() {
            let inv = 1.0 / st.hand_ids.len() as f32;
            for (i, &vid) in st.hand_ids.iter().enumerate() {
                let mut h = vec![0.0f32; ch];
                self.encode_card(vid, &st.hand_feats[i], &mut h);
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

        let pool_mean = |ids: &[u16], feats: &[[f32; CARD_FEAT_DIM]]| -> Vec<f32> {
            let mut mean = vec![0.0f32; ch];
            if ids.is_empty() {
                return mean;
            }
            let inv = 1.0 / ids.len() as f32;
            let mut tmp = vec![0.0f32; ch];
            for (i, &vid) in ids.iter().enumerate() {
                self.encode_card(vid, &feats[i], &mut tmp);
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
        self.trunk_in.forward(&trunk_x, &mut h);
        self.trunk_ln.forward_inplace(&mut h);
        silu_inplace(&mut h);
        self.res1.forward_inplace(&mut h, &mut buf);
        self.res2.forward_inplace(&mut h, &mut buf);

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
        let mut l_out = [0.0f32; 2];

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
                    let did = (st.legal_ids[i] as usize).min(self.n_drinks - 1);
                    let emb = &self.emb_drink[did * ed..(did + 1) * ed];
                    d_inp[..ed].copy_from_slice(emb);
                    d_inp[ed] = st.global[0]; // turn / limit
                    d_inp[ed + 1] = st.global[1]; // rem_turns / 12
                    d_inp[ed + 2] = st.global[13]; // cur_permil / max_rem_permil
                    d_inp[ed + 3] = st.global[32]; // total_drinks / 4
                    self.drink_enc.forward(&d_inp, &mut d_emb);
                    silu_inplace(&mut d_emb);
                    &d_emb
                }
                _ => &self.end_emb,
            };
            self.pol_act.forward(act_vec, &mut a_proj);
            for k in 0..self.head_hid {
                a_proj[k] = silu(s_proj[k] + a_proj[k]);
            }
            if self.has_adv_head {
                self.pol_out.forward(&a_proj, &mut l_out[..2]);
                logits.push(l_out[0]);
                advs.push(l_out[1]);
            } else {
                self.pol_out.forward(&a_proj, &mut l_out[..1]);
                logits.push(l_out[0]);
                advs.push(0.0);
            }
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
