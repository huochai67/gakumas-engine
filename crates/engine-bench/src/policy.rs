//! Pure-Rust blind-play GNRPA + PIMC policy.
//!
//! Strictly consumes ONLY `publicObs` (UIObs v1) and public `loadout`.
//! Has zero access to true deck order, RNG seed, or judge internals.
pub mod replay_check;
mod power_history;
mod public_guard;
mod revealed_choice;
pub(crate) mod scalar_clock;
pub(crate) mod visible_charges;
mod visible_grants;
pub(crate) mod visible_timers;

use crate::problem::{round_to_step_enum, BenchMasterIndex};
use engine_core::nn::{GkNet, NnVocab};
use engine_core::{n, s, Cell, Engine, R};
use engine_corpus::capture::compile_gimmick_group;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Shared starting point for made-up worlds, independent of problem, slot, and judge.
pub(crate) const PUBLIC_TAPE_START: u32 = 0x574f_524c;

/// Loaded `GKNet` weights + matching `NnVocab` for zero-overhead inference across episodes.
pub struct NnBundle {
    pub net: GkNet,
    pub vocab: NnVocab,
}

impl std::fmt::Debug for NnBundle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NnBundle")
            .field("n_cards", &self.net.n_cards)
            .field("trunk_hid", &self.net.trunk_hid)
            .field("vocab_hash", &format_args!("{:#x}", self.net.vocab_hash))
            .finish()
    }
}

impl NnBundle {
    pub fn load(idx: &BenchMasterIndex, path: &Path) -> R<Arc<Self>> {
        let vocab = NnVocab::from_master(&idx.master);
        let net = GkNet::load(path, Some(vocab.vocab_hash))?;
        Ok(Arc::new(Self { net, vocab }))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PimcConfig {
    pub mode: String,
    pub budget_ms: u64,
    pub worlds: usize,
    pub threads: usize,
    pub level: u8,
    pub inner_iter: usize,
    #[serde(default = "default_nn_val_weight")]
    pub nn_val_weight: f32,
    #[serde(default = "default_nn_pol_weight")]
    pub nn_pol_weight: f32,
    #[serde(skip)]
    pub nn: Option<Arc<NnBundle>>,
    #[serde(skip)]
    pub step_cap_ms: u64,
}

fn default_nn_val_weight() -> f32 {
    0.20
}
fn default_nn_pol_weight() -> f32 {
    0.02
}

impl Default for PimcConfig {
    fn default() -> Self {
        Self {
            mode: "hybrid".into(),
            budget_ms: 300,
            worlds: 0, // 0 = auto dynamic scaling (24w@200ms, 32w@300ms, 64w@1000ms, 96w@2500ms)
            threads: 16,
            level: 2,
            inner_iter: 20,
            nn_val_weight: default_nn_val_weight(),
            nn_pol_weight: default_nn_pol_weight(),
            nn: None,
            step_cap_ms: 0,
        }
    }
}

impl PimcConfig {
    pub(crate) fn uses_seed(&self) -> bool {
        matches!(self.mode.as_str(), "seedlock" | "seedlock-fast")
    }
}

#[derive(Clone, Default)]
pub struct ObsTracker {
    pub total_consume_stamina: i32,
    pub stance_change_count: i32,
    pub stance_counts: [i32; 4], // concentration, preservation, fullPower, overPreservation
    pub full_power_point_sum: i32,
    prev_stamina: Option<i32>,
    prev_fpp: Option<i32>,
    prev_stance: Option<String>,
    cur_turn: i32,
    turn_start_score: i32,
    cur_score: i32,
    turn_start_status_names: HashSet<String>,
    turn_start_review_positive: bool,
    pending_selects: Vec<Vec<usize>>,
    // Shadow Engine tracking deterministic hidden counters (enchant interval counts,
    // per-turn fire limits, pending scheduled timers) strictly from publicObs + own actions.
    shadow_pre_action: Option<Engine>,
    shadow_action_code: Option<i32>,
    shadow_engine: Option<Engine>,
    missing_public_choice: Option<String>,
    observed_encores: engine_core::ObservedEncores,
    grant_ages: visible_grants::Grants,
    power_history: power_history::PowerHistory,
    commitment: engine_core::search::public_tree::commitment::Pending,
    priority_attempted: bool,
    stopping_attempted: bool,
    priority: Option<engine_core::search::public_tree::branch_policy::Program>,
    // Used only in explicitly seed-classified competition modes.
    episode_start: Option<Instant>,
    wire_step_ms: f64,
    wire_total_ms: f64,
    compute_ms: f64,
    pub seed_tracker: crate::seedlock::SeedTracker,
    public_guard: public_guard::PublicGuard,
}

#[derive(Default)]
pub(crate) struct ScreenRepair {
    rebound: bool,
    finite_repeats: usize,
    power_floor: i32,
}

impl ScreenRepair {
    fn annotate(&self, meta: &mut Value) {
        if self.rebound { meta["pastHoldResolved"] = true.into(); }
        if self.finite_repeats != 0 { meta["publicFiniteRepeats"] = self.finite_repeats.into(); }
        if self.power_floor != 0 { meta["publicPowerFloor"] = self.power_floor.into(); }
    }
}

fn finite_repeats(b: &Engine) -> usize {
    b.statuses.iter().filter(|s| s.is_kind("effectPlayCountBuff") && !s.search_id().is_empty()
        && (1..900).contains(&s.turns()) && s.uses() > s.used()).count()
}

impl ObsTracker {
    pub(crate) fn for_episode(start: Instant) -> Self {
        Self { episode_start: Some(start), ..Self::default() }
    }

    pub(crate) fn note_open_round_trip(&mut self, elapsed: Duration) {
        self.wire_total_ms += elapsed.as_secs_f64() * 1000.0;
    }

    pub(crate) fn note_round_trip(&mut self, elapsed: Duration) {
        let raw_ms = elapsed.as_secs_f64() * 1000.0;
        self.wire_total_ms += raw_ms;
        // Clamp transient multi-second TCP spikes for step-RTT diagnostics.
        let ms = raw_ms.min(320.0);
        self.wire_step_ms = if self.wire_step_ms == 0.0 { ms } else { 0.85 * self.wire_step_ms + 0.15 * ms };
    }

    fn fast_deadline(&mut self, obs: &Value, now: Instant, nominal_ms: u64, step_cap_ms: u64) -> Instant {
        let start = *self.episode_start.get_or_insert(now);
        // Budget strictly on pure algorithm compute time (~26.5s max compute/game, strictly < 30s)
        // by subtracting measured network transport wait (`wire_total_ms`). Locally and in unit
        // tests (`wire_total_ms == 0.0`), this reduces to exact episode wall-clock budgeting.
        let wall_ms = now.saturating_duration_since(start).as_secs_f64() * 1000.0;
        let used_ms = (wall_ms - self.wire_total_ms).max(self.compute_ms);
        let compute_budget_ms = 28_000.0;
        let room_ms = (compute_budget_ms - used_ms).max(0.0);
        let max_burst = if step_cap_ms > 0 { step_cap_ms.min(7800) } else { 7800 };
        let mut burst = nominal_ms.saturating_mul(16).clamp(1, max_burst);
        let turn = obs["exam"]["turn"].as_u64().unwrap_or(1).max(1);
        let limit = obs["exam"]["limit"].as_u64().unwrap_or(turn).max(turn);
        let turns_left = limit.saturating_sub(turn) + 1;
        // On mid-game turns (after First Lock has produced a cached plan), dynamically distribute
        // remaining compute room across remaining pre-tail turns (`turns_left - 3`, i.e. before
        // `rem == 2` exact 3-turn DFS) while keeping a 2.3s reserve for the exact endgame tail!
        if turn >= 2 && turns_left >= 4 && self.seed_tracker.has_locked_plan() {
            let tail_reserve = 2300.0_f64.min(room_ms * 0.45);
            let avail_ms = (room_ms - tail_reserve).max(0.0);
            let pre_tail = (turns_left.saturating_sub(3) as f64).max(1.0);
            let front_weight = if turn <= 5 { 1.25 } else { 1.08 };
            let paced = (avail_ms * front_weight / pre_tail).ceil() as u64;
            burst = burst.min(paced.max(150));
        }
        let cap_ms = (room_ms.floor() as u64).min(burst);
        now + Duration::from_millis(cap_ms)
    }

    pub fn turn_score(&self) -> i32 {
        (self.cur_score - self.turn_start_score).max(0)
    }

    pub fn observe(&mut self, obs: &Value) {
        let turn = obs
            .pointer("/exam/turn")
            .and_then(Value::as_i64)
            .unwrap_or(1) as i32;
        let score = obs
            .pointer("/num/score")
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let is_select = obs
            .get("legal")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(|x| x.get(0))
            .and_then(Value::as_str)
            == Some("select");
        if is_select && self.public_guard.public_parent { self.power_history.observe(obs); }

        self.cur_score = score;
        if turn != self.cur_turn && !is_select {
            self.cur_turn = turn;
            self.turn_start_score = score;
            self.turn_start_status_names.clear();
            self.turn_start_review_positive = false;
            if let Some(arr) = obs.get("status").and_then(Value::as_array) {
                for row in arr {
                    if let Some(nm) = row.get(0).and_then(Value::as_str) {
                        self.turn_start_status_names.insert(nm.to_owned());
                        if nm == "review" && row.get(1).and_then(Value::as_f64).unwrap_or(0.0) > 0.0 {
                            self.turn_start_review_positive = true;
                        }
                    }
                }
            }
        }

        if let Some(stam) = obs.pointer("/num/stamina").and_then(Value::as_i64) {
            let s = stam as i32;
            if let Some(prev) = self.prev_stamina {
                if s < prev {
                    self.total_consume_stamina += prev - s;
                }
            }
            self.prev_stamina = Some(s);
        }
        let cur_stance = obs
            .get("stance")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .map(str::to_owned);
        if let Some(ref st) = cur_stance {
            if self.prev_stance.as_deref() != Some(st.as_str()) {
                self.stance_change_count += 1;
                match stance_id(st) {
                    1 => self.stance_counts[0] += 1,
                    2 => self.stance_counts[1] += 1,
                    3 => self.stance_counts[2] += 1,
                    4 => self.stance_counts[3] += 1,
                    _ => {}
                }
            }
        }
        self.prev_stance = cur_stance;

        let mut cur_fpp = 0i32;
        if let Some(arr) = obs.get("status").and_then(Value::as_array) {
            for row in arr {
                if row.get(0).and_then(Value::as_str) == Some("full_power_point") {
                    if let Some(v) = row.get(1).and_then(Value::as_i64) {
                        cur_fpp += v as i32;
                    }
                }
            }
        }
        match self.prev_fpp {
            None => {
                self.full_power_point_sum = cur_fpp.max(0);
            }
            Some(prev) => {
                if cur_fpp > prev {
                    self.full_power_point_sum += cur_fpp - prev;
                }
            }
        }
        self.prev_fpp = Some(cur_fpp);
    }

    /// Record the chosen action for `obs` so subsequent root `Select` steps and the
    /// shadow belief-state tracker can advance deterministic internal counters.
    pub fn record_action(&mut self, obs: &Value, action: &Value) {
        self.missing_public_choice = None;
        if self.seed_tracker.initialized {
            self.seed_tracker.record_action(obs, action);
        }
        let op = action.get(0).and_then(Value::as_str).unwrap_or("");
        if self.public_guard.public_parent && op != "select" {
            if let Some(base) = self.shadow_engine.as_mut() {
                self.grant_ages.record(&base.master, obs, action);
                self.power_history.record(base, obs, action);
            }
        }
        if op == "select" {
            let picks: Vec<usize> = action
                .get(1)
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect())
                .unwrap_or_default();
            self.pending_selects.push(picks);
            if let (Some(pre), Some(code)) = (&self.shadow_pre_action, self.shadow_action_code) {
                self.advance_public_shadow(pre.clone(), code, self.pending_selects.clone());
            }
        } else {
            self.pending_selects.clear();

            // Advance shadow engine by the chosen action if available.
            self.shadow_pre_action = None;
            self.shadow_action_code = None;
            if let Some(base) = self.shadow_engine.take() {
                let code = match op {
                    "end" => Some(-1i32),
                    "play" => action.get(1).and_then(Value::as_i64).map(|x| x as i32),
                    "drink" => {
                        let slot = action.get(1).and_then(Value::as_u64).unwrap_or(0) as usize;
                        obs.get("drinks")
                            .and_then(Value::as_array)
                            .and_then(|a| a.get(slot))
                            .and_then(Value::as_str)
                            .and_then(|did| base.drinks.iter().position(|d| d.id() == did))
                            .map(|di| -2 - di as i32)
                    }
                    _ => None,
                };
                if let Some(c) = code {
                    self.shadow_pre_action = Some(base.clone());
                    self.shadow_action_code = Some(c);
                    self.advance_public_shadow(base, c, Vec::new());
                }
            }
        }
    }

    fn advance_public_shadow(&mut self, mut trial: Engine, code: i32, picks: Vec<Vec<usize>>) {
        match trial.step_with_selects(code, picks) {
            Ok(()) => self.shadow_engine = Some(trial),
            Err(e) => {
                self.shadow_engine = None;
                if e.starts_with("SELECT_REQUIRED ") { self.missing_public_choice = Some(e); }
            }
        }
    }

    // Past outcome only. The recovered fork donates counters; its deck order is never retained.
    fn apply_revealed_choice(&mut self, public: &mut Engine, obs: &Value) -> bool {
        let Some(error) = self.missing_public_choice.take() else { return false; };
        let (Some(pre), Some(code)) = (&self.shadow_pre_action, self.shadow_action_code) else { return false; };
        if let Some(replayed) = revealed_choice::restore(pre, code, &self.pending_selects, &error, obs) {
            engine_core::search::graft_shadow_counters(public, &replayed);
            return true;
        }
        false
    }

    fn bind_public_encores(&mut self, base: &mut Engine) -> usize {
        self.observed_encores.reconcile(base, self.shadow_pre_action.as_ref().zip(self.shadow_action_code))
    }

    pub(crate) fn reconcile_public_screen(&mut self, idx: &BenchMasterIndex, base: &mut Engine, obs: &Value) -> ScreenRepair {
        self.public_guard.public_parent = true;
        self.grant_ages.observe(obs);
        self.power_history.observe(obs);
        self.grant_ages.apply(base);
        let rebound = self.apply_revealed_choice(base, obs);
        self.bind_public_encores(base);
        visible_timers::reconcile(base, obs, &idx.visible_timers);
        let charges = idx.visible_charges.apply(base, obs, self.shadow_engine.as_ref());
        let power_floor = self.power_history.apply(base, obs);
        ScreenRepair { rebound, finite_repeats: if charges > 0 { finite_repeats(base) } else { 0 }, power_floor }
    }

    /// Re-anchor the shadow engine to the latest hydrated `publicObs` board.
    pub fn sync_shadow(&mut self, board: &Engine) {
        self.shadow_engine = Some(board.clone());
    }
}

pub(crate) fn hydrate_with_shadow(
    idx: &BenchMasterIndex,
    obs: &Value,
    loadout: &Value,
    tracked: &ObsTracker,
) -> R<(Engine, Vec<i32>, HashMap<i32, Value>)> {
    let (board_val, legal_int, int_to_obs) = build_board_spec(idx, obs, loadout, tracked);
    let board_cell: Cell = serde_json::from_value(board_val).map_err(|e| format!("decode board: {e}"))?;
    let mut engine = engine_core::search::hydrate_obs_engine(Arc::clone(&idx.master), board_cell)?;
    if let Some(ref shadow) = tracked.shadow_engine {
        engine_core::search::graft_shadow_counters(&mut engine, shadow);
    }
    Ok((engine, legal_int, int_to_obs))
}

#[derive(Debug, Clone)]
pub struct Decision {
    pub action: Value,
    pub meta: Value,
    pub elapsed_ms: f64,
    pub rollouts: u64,
    pub early_stop: bool,
}

fn stance_id(name: &str) -> i32 {
    match name {
        "Concentration" => 1,
        "Preservation" => 2,
        "FullPower" => 3,
        "OverPreservation" | "Leisurely" => 4,
        _ => 0,
    }
}

struct StatusSpec {
    kind: &'static str,
    duration_kind: bool,
    permil_float: bool,
}

fn status_spec(uobs_name: &str) -> Option<StatusSpec> {
    let s = |kind, duration_kind, permil_float| {
        Some(StatusSpec {
            kind,
            duration_kind,
            permil_float,
        })
    };
    match uobs_name {
        "lesson_buff" => s("concentration", false, false),
        "review" => s("review", false, false),
        "aggressive" => s("enthusiastic", false, false),
        "enthusiastic" => s("zeal", false, false),
        "anti_debuff" => s("antiDebuff", false, false),
        "parameter_buff" => s("parameterBuff", true, false),
        "parameter_buff_multiple" => s("parameterBuffPerTurn", true, false),
        "stance_lock" => s("stanceLock", true, false),
        "lesson_debuff" => s("lessonDebuff", false, false),
        "stamina_consumption_down" => s("staminaConsumptionDown", true, false),
        "stamina_consumption_add" => s("staminaConsumptionAdd", true, false),
        "stamina_consumption_down_fix" => s("staminaConsumptionDownFix", false, false),
        "stamina_consumption_add_fix" => s("staminaConsumptionAddFix", false, false),
        "block_restriction" => s("blockRestriction", true, false),
        "block_add_down" => s("blockAddDown", true, false),
        "block_add_down_fix" => s("blockAddDownFix", false, false),
        "stamina_recover_restriction" => s("staminaRecoverRestriction", true, false),
        "stamina_recover_add" => s("staminaRecoverAdd", false, false),
        "buff_consumption_add" => s("buffConsumptionAdd", true, false),
        "slump" => s("slump", true, false),
        "gimmick_parameter_debuff" => s("parameterDebuff", true, false),
        "card_draw_down" => s("drawDown", true, false),
        "lesson_parameter_multiple" => s("lessonParameterMultiple", false, true),
        "lesson_parameter_multiple_down" => s("lessonMultipleDown", false, true),
        "lesson_buff_multiple" => s("lessonBuffMultiple", false, true),
        "review_multiple" => s("reviewMultiple", false, true),
        "review_count_add" => s("reviewCountAdd", false, false),
        "full_power_lesson_multiple_add" => s("fullPowerLessonAdditive", false, true),
        "concentration_lesson_multiple_add" => s("concentrationLessonAdditive", false, true),
        "full_power_point_add" => s("fullPowerPointAddFix", false, false),
        "enthusiastic_add" => s("enthusiasticAddFix", false, false),
        "lesson_parameter_depend" => s("pride", true, false),
        "lesson_buff_gain_multiple" => s("lessonBuffAdditive", false, true),
        "parameter_buff_gain_multiple" => s("parameterBuffAdditive", false, true),
        "aggressive_gain_multiple" => s("aggressiveAddMultiple", false, true),
        "review_gain_multiple" => s("reviewAdditive", false, true),
        "lesson_buff_gain_fix" => s("lessonBuffAddFix", false, false),
        "aggressive_gain_fix" => s("aggressiveAddFix", false, false),
        "parameter_buff_gain_fix" => s("parameterBuffAddFix", false, false),
        "enthusiastic_gain_permil" => s("enthusiasticMultiple", false, true),
        "full_power_point_gain_permil" => s("fullPowerPointAdditive", false, true),
        "effect_play_count_buff" | "card_play_count_buff" | "double_card_effect" => {
            s("effectPlayCountBuff", false, false)
        }
        "uplifting" => s("uplifting", true, false),
        "review_gain_fix" | "review_add_fix" => s("reviewAddFix", false, false),
        "buff_consumption_down" => s("buffConsumptionDown", true, false),
        "stamina_consumption_add_down" => s("staminaConsumptionAddDown", true, false),
        "stamina_consumption_down_add" => s("staminaConsumptionDownAdd", true, false),
        "stamina_reduce_change" => s("staminaReduceChange", true, false),
        "block_add_down_restriction" => s("blockAddDownRestriction", true, false),
        "stance_lock_concentration" => s("stanceLockConcentration", true, false),
        "stance_lock_full_power" => s("stanceLockFullPower", true, false),
        "stance_lock_preservation" => s("stanceLockPreservation", true, false),
        "metamorphose_before" => s("metamorphoseBefore", true, false),
        "metamorphose_after" => s("metamorphoseAfter", true, false),
        "item_fire_limit_add" => s("itemFireLimitAdd", false, false),
        _ => None,
    }
}

fn loadout_item_enchant_ids(idx: &BenchMasterIndex, loadout: &Value) -> HashSet<String> {
    let mut out = HashSet::new();
    if let Some(pids) = loadout.get("produce_item_ids").and_then(Value::as_array) {
        for pidv in pids {
            let Some(pid) = pidv.as_str() else { continue; };
            for e in idx.master.item_effects(pid) {
                if s(&e["effectType"]).ends_with("ExamStatusEnchant") {
                    let eid = s(&e["produceExamStatusEnchantId"]);
                    if !eid.is_empty() {
                        out.insert(eid.to_owned());
                    }
                }
            }
        }
    }
    for field in ["main_item_enchant_ids", "lesson_start_enchant_ids"] {
        if let Some(eids) = loadout.get(field).and_then(Value::as_array) {
            for v in eids {
                if let Some(id) = v.as_str().filter(|x| !x.is_empty()) {
                    out.insert(id.to_owned());
                }
            }
        }
    }
    if let Some(mids) = loadout.get("memory_ability_ids").and_then(Value::as_array) {
        for midv in mids {
            let Some(mid) = midv.as_str() else { continue; };
            let Some(ma) = idx.mem_by_id.get(mid) else { continue; };
            let sk_id = s(&ma["skillId"]);
            let Some(sk) = idx.pskill_by_id.get(sk_id) else { continue; };
            for k in ["produceEffectId1", "produceEffectId2", "produceEffectId3"] {
                let pe_id = s(&sk[k]);
                if pe_id.is_empty() {
                    continue;
                }
                if let Some(pe) = idx.peffect_by_id.get(pe_id) {
                    let eid = s(&pe["produceExamStatusEnchantId"]);
                    if !eid.is_empty() {
                        out.insert(eid.to_owned());
                    }
                }
            }
        }
    }
    out
}

fn convert_uobs_card(idx: &BenchMasterIndex, raw: &Value) -> Value {
    let id = raw.get("id").and_then(Value::as_str).unwrap_or("");
    let u = raw.get("u").and_then(Value::as_i64).unwrap_or(0) as i32;
    let mut custs = Vec::new();
    if let Some(arr) = raw.get("c").and_then(Value::as_array) {
        for entry in arr {
            if let Some(pair) = entry.as_array() {
                let cid = pair.first().and_then(Value::as_str).unwrap_or("").to_owned();
                let cnt = pair.get(1).and_then(Value::as_i64).unwrap_or(1) as i32;
                if !cid.is_empty() {
                    custs.push((cid, cnt));
                }
            } else if let Some(obj) = entry.as_object() {
                let cid = obj.get("id").and_then(Value::as_str).unwrap_or("").to_owned();
                let cnt = obj
                    .get("customize_count")
                    .or_else(|| obj.get("count"))
                    .and_then(Value::as_i64)
                    .unwrap_or(1) as i32;
                if !cid.is_empty() {
                    custs.push((cid, cnt));
                }
            }
        }
    }
    let (customize_count, grow_ids) = idx.card_grows_for_customizes(&custs);
    let mut dyn_grows = Vec::new();
    if let Some(g_arr) = raw.get("g").and_then(Value::as_array) {
        for g in g_arr {
            if let Some(st) = g.as_str() {
                dyn_grows.push(Value::String(st.to_owned()));
            } else if let Some(pair) = g.as_array() {
                if let Some(st) = pair.first().and_then(Value::as_str) {
                    let cnt = pair.get(1).and_then(Value::as_i64).unwrap_or(1).clamp(1, 32);
                    for _ in 0..cnt {
                        dyn_grows.push(Value::String(st.to_owned()));
                    }
                }
            } else if let Some(st) = g.get("id").and_then(Value::as_str) {
                let cnt = g.get("count").and_then(Value::as_i64).unwrap_or(1).clamp(1, 32);
                for _ in 0..cnt {
                    dyn_grows.push(Value::String(st.to_owned()));
                }
            } else if g.is_object() {
                dyn_grows.push(g.clone());
            }
        }
    }
    let row = idx.master.card(id, u);
    let name = if row.is_null() {
        id.to_owned()
    } else {
        let nm = s(&row["name"]);
        if nm.is_empty() { id.to_owned() } else { nm.to_owned() }
    };
    serde_json::json!({
        "id": id,
        "name": name,
        "upgradeCount": u,
        "customizeCount": customize_count,
        "customizeGrowEffectIds": grow_ids,
        "dynamicGrowEffectIds": dyn_grows,
        "fixedDeckOrder": 0,
    })
}

fn build_board_spec(
    idx: &BenchMasterIndex,
    obs: &Value,
    loadout: &Value,
    tracked: &ObsTracker,
) -> (Value, Vec<i32>, HashMap<i32, Value>) {
    let ex = obs.get("exam").unwrap_or(&Value::Null);
    let nm = obs.get("num").unwrap_or(&Value::Null);

    let prod_id = ex
        .get("produce")
        .and_then(Value::as_str)
        .or_else(|| loadout.get("produce_id").and_then(Value::as_str))
        .unwrap_or("produce-008");
    let idol_id = ex
        .get("idol")
        .and_then(Value::as_str)
        .or_else(|| loadout.get("idol_card_id").and_then(Value::as_str))
        .unwrap_or("");
    let idol = idx.idol_by_id.get(idol_id);
    let plan_type = idol
        .and_then(|r| r["planType"].as_str())
        .map(|x| x.strip_prefix("ProducePlanType_").unwrap_or(x).to_owned())
        .unwrap_or_else(|| match ex.get("plan").and_then(Value::as_i64) {
            Some(1) => "Plan1".into(),
            Some(2) => "Plan2".into(),
            Some(3) => "Plan3".into(),
            _ => String::new(),
        });

    let setting_id = idx
        .produce_by_id
        .get(prod_id)
        .and_then(|r| r["examSettingId"].as_str())
        .unwrap_or("p_exam_setting-1");
    let setting_row = idx.setting_by_id.get(setting_id);
    let mut rules_map = Map::new();
    let mut draw_per_turn = 3i32;
    let mut turn_end_rec = 2i32;
    let mut hand_limit = 5i32;
    if let Some(sr) = setting_row {
        if let Some(fields) = sr.as_object() {
            for (k, v) in fields.iter() {
                if let Cell::Number(num) = v {
                    if let Some(i) = num.as_i64() {
                        rules_map.insert(k.to_owned(), Value::from(i));
                    } else if let Some(f) = num.as_f64() {
                        rules_map.insert(k.to_owned(), Value::from(f));
                    }
                } else if let Cell::Bool(bv) = v {
                    rules_map.insert(k.to_owned(), Value::Bool(*bv));
                }
            }
        }
        let d = n(&sr["turnStartDistribute"]);
        if d > 0 { draw_per_turn = d; }
        if !sr["examTurnEndRecoveryStamina"].is_null() {
            turn_end_rec = n(&sr["examTurnEndRecoveryStamina"]);
        }
        let hl = n(&sr["handLimit"]);
        if hl > 0 { hand_limit = hl; }
    }

    let step_str = ex
        .get("step")
        .and_then(Value::as_str)
        .or_else(|| loadout.get("round").and_then(Value::as_str))
        .unwrap_or("mid1");
    let step_enum = round_to_step_enum(step_str);
    let step_sel = loadout.get("step_select_number").and_then(Value::as_i64).map(|x| x as i32);
    let aud = idx.resolve_audition(prod_id, idol_id, step_enum, step_sel);
    let limit_border = aud.map(|r| n(&r["forceEndScore"]).max(0)).unwrap_or(0);
    let gimmick_id = aud.and_then(|r| r["produceExamGimmickEffectGroupId"].as_str()).unwrap_or("");
    let turn_gimmicks = compile_gimmick_group(&idx.master, gimmick_id);

    let turn = ex.get("turn").and_then(Value::as_i64).unwrap_or(1).max(1) as i32;
    let limit_turn = (ex.get("limit").and_then(Value::as_i64).unwrap_or(12) as i32).max(turn);
    let raw_types: Vec<String> = ex
        .get("types")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|v| match v.as_i64().unwrap_or(1) {
                    1 => "vocal".into(),
                    2 => "dance".into(),
                    _ => "visual".into(),
                })
                .collect()
        })
        .unwrap_or_default();
    let mut turn_targets = raw_types.clone();
    let last_t = raw_types.last().cloned().unwrap_or_else(|| "vocal".into());
    while turn_targets.len() < limit_turn as usize {
        turn_targets.push(last_t.clone());
    }
    let p_arr = ex.get("permil").and_then(Value::as_array);
    let b_vo = p_arr.and_then(|a| a.first()).and_then(Value::as_i64).unwrap_or(10000) as i32;
    let b_da = p_arr.and_then(|a| a.get(1)).and_then(Value::as_i64).unwrap_or(10000) as i32;
    let b_vi = p_arr.and_then(|a| a.get(2)).and_then(Value::as_i64).unwrap_or(10000) as i32;
    let turn_permils: Vec<i32> = turn_targets
        .iter()
        .map(|t| match t.as_str() {
            "vocal" => b_vo,
            "dance" => b_da,
            "visual" => b_vi,
            _ => 10000,
        })
        .collect();

    let support_cards: Vec<Value> = loadout
        .get("support_cards")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|raw| {
                    let (sid, permil) = if let Some(st) = raw.as_str() {
                        let (a, b) = st.split_once(':').unwrap_or((st, "0"));
                        (a.to_owned(), b.parse::<i32>().unwrap_or(0))
                    } else {
                        (
                            raw.get("support_card_id").and_then(Value::as_str).unwrap_or("").to_owned(),
                            raw.get("permil").and_then(Value::as_i64).unwrap_or(0) as i32,
                        )
                    };
                    let row = idx.support_by_id.get(&sid);
                    let search_id = row.and_then(|r| r["upgradeProduceCardSearchId"].as_str()).filter(|x| !x.is_empty());
                    let filter = row
                        .and_then(|r| r["produceCardUpgradeLessonParameterType"].as_str())
                        .map(|x| x.strip_prefix("ProduceParameterType_").unwrap_or(x).to_ascii_lowercase())
                        .filter(|x| !x.is_empty() && x != "unknown");
                    serde_json::json!({
                        "supportCardId": sid,
                        "produceCardUpgradePermil": permil,
                        "cardSearchId": search_id,
                        "filterParameterType": filter,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let stance_arr = obs.get("stance").and_then(Value::as_array);
    let stance_type = stance_arr
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .map(stance_id)
        .unwrap_or(0);
    let stance_step = if stance_type != 0 {
        stance_arr.and_then(|a| a.get(1)).and_then(Value::as_i64).unwrap_or(1).max(1) as i32
    } else {
        1
    };

    let mut fpp = 0i32;
    let mut gimmick_zeal = 0i32;
    let mut raw_statuses: Vec<Value> = Vec::new();
    let mut param_buff_idx: Option<usize> = None;
    let hosted_countdowns = obs["v"] == "uiobs.v2";
    if let Some(st_list) = obs.get("status").and_then(Value::as_array) {
        for st in st_list {
            let Some(name) = st.get(0).and_then(Value::as_str) else { continue; };
            let raw_val = st.get(1).and_then(Value::as_f64).unwrap_or(0.0);
            let raw_turns = st.get(2).and_then(Value::as_i64);
            if name == "full_power_point" {
                fpp += raw_val.round() as i32;
                continue;
            }
            if name == "enthusiastic" && raw_turns.is_none_or(|t| t < 0 || t > 999) {
                // UIObs reports turn-local Anomaly zeal (`熱意`, resets at turn end) with
                // `turns = -1`; store it in `gimmick_zeal`, NEVER as a 999-turn permanent status!
                gimmick_zeal += raw_val.round() as i32;
                continue;
            }
            if name == "extra_turn" {
                continue;
            }
            let Some(spec) = status_spec(name) else { continue; };
            let turns = match raw_turns {
                None => 999,
                Some(t) if t < 0 || t > 999 => 999,
                Some(t) => t as i32,
            };
            let val = if spec.permil_float {
                if raw_val.abs() < 50.0 {
                    (raw_val * 1000.0).round() as i32
                } else {
                    raw_val.round() as i32
                }
            } else {
                raw_val.round() as i32
            };
            let mid_turn_new = tracked.cur_turn == turn
                && (!tracked.turn_start_status_names.contains(name)
                    || (name == "review" && !tracked.turn_start_review_positive && val > 0));
            let (turns, granted_turn, turn_start_grant) = if hosted_countdowns && scalar_clock::uses_boundaries(spec.kind)
                && (1..900).contains(&turns) {
                let donor = tracked.shadow_engine.as_ref().filter(|_| {
                    st_list.iter().filter(|other| other[0].as_str() == Some(name)).nth(1).is_none()
                });
                scalar_clock::decode(turns, turn, spec.kind, donor)
            } else { (turns, if mid_turn_new { turn } else { turn - 1 }, !mid_turn_new) };
            if spec.kind == "parameterBuff" && turns > 0 {
                if let Some(p_i) = param_buff_idx {
                    if let Some(cur_t) = raw_statuses[p_i].get("turns").and_then(Value::as_i64) {
                        raw_statuses[p_i]["turns"] = Value::from(cur_t as i32 + turns);
                    }
                } else {
                    param_buff_idx = Some(raw_statuses.len());
                    raw_statuses.push(serde_json::json!({
                        "id": "parameterBuff",
                        "kind": "parameterBuff",
                        "value": val.max(1),
                        "turns": turns,
                        "grantedTurn": granted_turn,
                        "turnStartGrant": turn_start_grant,
                    }));
                }
            } else {
                let immunity = spec.kind == "antiDebuff";
                if immunity && val <= 0 { continue; }
                let mut row = serde_json::json!({
                    "id": spec.kind,
                    "kind": spec.kind,
                    "value": if immunity { 0 } else if spec.duration_kind && val == 0 { 1 } else { val },
                    "turns": turns,
                    "grantedTurn": granted_turn,
                    "turnStartGrant": turn_start_grant,
                });
                if immunity { row["uses"] = val.into(); }
                raw_statuses.push(row);
            }
        }
    }

    let item_ench_ids = loadout_item_enchant_ids(idx, loadout);
    let mut active_enchants = Vec::new();
    if let Some(el) = obs.get("ench").and_then(Value::as_array) {
        for row in el {
            let Some(eid) = row.get(0).and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                continue;
            };
            let rem_uses = row.get(1).and_then(Value::as_i64).filter(|&u| u >= 0).map(|u| u as i32);
            let rem_turns = row
                .get(2)
                .and_then(Value::as_i64)
                .filter(|&t| (0..=999).contains(&t))
                .map(|t| t as i32)
                .unwrap_or(0);
            let from_item = item_ench_ids.contains(eid)
                || eid.contains("pitem")
                || eid.contains("p_item")
                || eid.contains("hif_memory");
            active_enchants.push(serde_json::json!({
                "id": eid,
                "fromItem": from_item,
                "charges": rem_uses,
                "remTurns": rem_turns,
            }));
        }
    }

    let obs_drinks: Vec<String> = obs
        .get("drinks")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
        .unwrap_or_default();
    let mut dedup_ids: Vec<String> = Vec::new();
    let mut obs_slot_to_dedup: Vec<usize> = Vec::with_capacity(obs_drinks.len());
    for did in &obs_drinks {
        let u = if let Some(pos) = dedup_ids.iter().position(|x| x == did) {
            pos
        } else {
            dedup_ids.push(did.clone());
            dedup_ids.len() - 1
        };
        obs_slot_to_dedup.push(u);
    }

    let map_pool = |key: &str| -> Vec<Value> {
        obs.get(key)
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|c| convert_uobs_card(idx, c)).collect())
            .unwrap_or_default()
    };

    let plays = nm.get("plays").and_then(Value::as_i64).unwrap_or(0) as i32;
    let playable = nm.get("playable").and_then(Value::as_i64).unwrap_or(0) as i32;
    let research_whitelist = loadout
        .get("research_card_ids")
        .cloned()
        .unwrap_or_else(|| Value::Array(vec![]));
    let mut board = serde_json::json!({
        "planType": if plan_type.is_empty() { Value::Null } else { Value::String(plan_type) },
        "planIgnoreProduceCardWhiteList": research_whitelist,
        "rules": Value::Object(rules_map),
        "randomState": 1,
        "limitTurn": limit_turn,
        "limitBorder": limit_border,
        "drawPerTurn": draw_per_turn,
        "playPerTurn": 1,
        "turnEndStaminaRecovery": turn_end_rec,
        "handLimit": hand_limit,
        "stamina": nm.get("stamina").and_then(Value::as_i64).unwrap_or(0) as i32,
        "maxStamina": nm.get("max_stamina").and_then(Value::as_i64).unwrap_or(39) as i32,
        "initialHand": map_pool("hand"),
        "deck": map_pool("deck"),
        "grave": map_pool("grave"),
        "hold": map_pool("hold"),
        "lost": map_pool("lost"),
        "drinks": obs_drinks,
        "supportCards": support_cards,
        "turnTargets": turn_targets,
        "turnPermils": turn_permils,
        "attributePermils": { "vocal": b_vo, "dance": b_da, "visual": b_vi },
        "turnGimmicks": turn_gimmicks,
        "startTurn": turn,
        "skipInitialTurnStart": true,
        "statusEffects": [],
        "stance": { "type": stance_type, "step": stance_step },
        "stanceChangeCount": {
            "concentration": tracked.stance_counts[0],
            "preservation": tracked.stance_counts[1],
            "fullPower": tracked.stance_counts[2],
            "overPreservation": tracked.stance_counts[3],
            "total": tracked.stance_change_count,
        },
        "strict": false,
        "block": nm.get("block").and_then(Value::as_i64).unwrap_or(0) as i32,
        "judgeParameter": nm.get("score").and_then(Value::as_i64).unwrap_or(0) as i32,
        "turnScore": tracked.turn_score(),
        "playCount": plays,
        "basePlaysSpent": if plays > 0 && playable == 0 { 1 } else { 0 },
        "totalConsumeStamina": tracked.total_consume_stamina,
        "fullPowerPoint": fpp,
        "fullPowerPointSum": fpp.max(tracked.full_power_point_sum),
        "gimmickZeal": gimmick_zeal,
        "wantPlayableTotal": plays + playable,
        "rawStatuses": raw_statuses,
        "activeEnchants": active_enchants,
    });
    if tracked.seed_tracker.online_hosted || obs["v"] == "uiobs.v2" {
        board["hostedAudition"] = Value::Bool(true);
        board["extendLastTurnTarget"] = Value::Bool(true);
    }

    let mut legal_int = Vec::new();
    let mut seen_int = HashSet::new();
    let mut int_to_obs = HashMap::new();
    if let Some(leg) = obs.get("legal").and_then(Value::as_array) {
        for a in leg {
            let Some(op) = a.get(0).and_then(Value::as_str) else { continue; };
            let code = match op {
                "end" => -1i32,
                "play" => a.get(1).and_then(Value::as_i64).unwrap_or(0) as i32,
                "drink" => {
                    let slot = a.get(1).and_then(Value::as_i64).unwrap_or(0) as usize;
                    let dedup = obs_slot_to_dedup.get(slot).copied().unwrap_or(slot);
                    -2 - (dedup as i32)
                }
                _ => continue,
            };
            if seen_int.insert(code) {
                legal_int.push(code);
                int_to_obs.insert(code, a.clone());
            }
        }
    }
    (board, legal_int, int_to_obs)
}

fn select_heuristic_score(idx: &BenchMasterIndex, obs: &Value, a: &Value) -> f64 {
    let pool = obs
        .pointer("/select/cards")
        .and_then(Value::as_array)
        .or_else(|| obs.get("hand").and_then(Value::as_array));
    let destructive = obs
        .get("select")
        .map(|sel| {
            let txt = sel.to_string().to_ascii_lowercase();
            txt.contains("grave")
                || txt.contains("lost")
                || txt.contains("discard")
                || txt.contains("delete")
                || txt.contains("decklast")
        })
        .unwrap_or(false);
    let picks = a.get(1).and_then(Value::as_array);
    let mut sc = picks.map_or(0.0, |p| {
        if destructive {
            -(p.len() as f64) * 0.2
        } else {
            (p.len() as f64) * 0.2
        }
    });
    if let (Some(picks), Some(pool)) = (picks, pool) {
        for pi in picks {
            let Some(card) = pi.as_u64().and_then(|i| pool.get(i as usize)) else {
                continue;
            };
            let cid = card.get("id").and_then(Value::as_str).unwrap_or("");
            let up = card.get("u").and_then(Value::as_i64).unwrap_or(0) as i32;
            let cust = card.get("c").and_then(Value::as_array).map_or(0, Vec::len);
            let row = idx.master.card(cid, up);
            let rarity = s(&row["rarity"]);
            let r_pts = if rarity.contains("Ssr") || rarity.contains("Legend") {
                4.0
            } else if rarity.contains("Sr") {
                2.5
            } else if rarity.contains("R") {
                1.5
            } else {
                0.5
            };
            let is_trouble = s(&row["category"]).contains("Trouble");
            let card_val = if is_trouble {
                -5.0
            } else {
                r_pts + up as f64 * 1.2 + cust as f64 * 0.8
            };
            sc += if destructive { -card_val } else { card_val };
        }
    }
    sc
}

fn decide_select_heuristic(idx: &BenchMasterIndex, obs: &Value, legal: &[Value]) -> Value {
    let mut best = legal[0].clone();
    let mut best_score = f64::NEG_INFINITY;
    for a in legal {
        let sc = select_heuristic_score(idx, obs, a);
        if sc > best_score {
            best_score = sc;
            best = a.clone();
        }
    }
    best
}

fn next_world_seed(rng: &mut u32) -> u32 {
    if *rng == 0 { *rng = 0x574f_524c; }
    Engine::next_rand_u32(rng, 1);
    *rng
}

fn world_seeds(rng: &mut u32, count: usize) -> Vec<u32> {
    (0..count).map(|_| next_world_seed(rng)).collect()
}

fn decide_select_pimc(
    idx: &BenchMasterIndex,
    obs: &Value,
    tracked: &ObsTracker,
    legal: &[Value],
    world_rng: &mut u32,
    cfg: &PimcConfig,
    t0: Instant,
    budget_ms: u64,
) -> Decision {
    let mut search_rollouts = 0;
    if let (Some(parent_engine), Some(action_code)) = (&tracked.shadow_pre_action, tracked.shadow_action_code) {
        // Cap evaluated select options to 12 to keep rollouts deep per option.
        let mut ordered: Vec<(usize, f64)> = legal
            .iter()
            .enumerate()
            .map(|(i, a)| (i, select_heuristic_score(idx, obs, a)))
            .collect();
        ordered.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut pick_indices: Vec<usize> = Vec::new();
        if ordered.len() <= 12 {
            pick_indices.extend(ordered.iter().map(|x| x.0));
        } else {
            pick_indices.extend(ordered.iter().take(9).map(|x| x.0));
            for &(idx_low, _) in ordered.iter().rev().take(3) {
                if !pick_indices.contains(&idx_low) {
                    pick_indices.push(idx_low);
                }
            }
        }

        let mut cand_legal_idx = Vec::new();
        let mut cand_boards = Vec::new();
        for li in pick_indices {
            let picks: Vec<usize> = legal[li]
                .get(1)
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_u64().map(|x| x as usize))
                        .collect()
                })
                .unwrap_or_default();
            let mut choices = tracked.pending_selects.clone();
            choices.push(picks);
            let mut trial = parent_engine.clone();
            // A permissive shadow can finish a command after skipping a rule. Its
            // successor is not evidence for this Select, even if later play succeeds.
            if trial.step_with_selects(action_code, choices).is_ok()
                && trial.unsupported.len() == parent_engine.unsupported.len() {
                cand_legal_idx.push(li);
                cand_boards.push(trial);
            }
        }

        if cand_boards.len() >= 2 {
            // For pure NN modes (`nn` / `nn-1step`), score post-select states directly via Value Head (<1ms)!
            if (cfg.mode == "nn" || cfg.mode == "nn-1step") && cfg.nn.is_some() {
                let bundle = cfg.nn.as_ref().unwrap();
                let mut best_ci = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (ci, b) in cand_boards.iter().enumerate() {
                    let mut bc = b.clone();
                    let v = if bc.is_finished() {
                        (bc.score_of().max(1) as f32).ln()
                    } else {
                        let st = bundle.vocab.extract_state(&mut bc, None);
                        bundle.net.forward(&st).1
                    };
                    if v > best_v {
                        best_v = v;
                        best_ci = ci;
                    }
                }
                let chosen_li = cand_legal_idx[best_ci];
                return Decision {
                    action: legal[chosen_li].clone(),
                    meta: serde_json::json!({
                        "mode": "select-nn",
                        "candidates": cand_boards.len(),
                        "bestVal": best_v as f64,
                    }),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    rollouts: 0,
                    early_stop: false,
                };
            }

            let deck_len = cand_boards[0].pools.deck.len();
            let grave_len = cand_boards[0].pools.grave.len();
            let w_count = if deck_len <= 1 && grave_len == 0 {
                1
            } else {
                if cfg.worlds == 0 { cfg.threads.clamp(1, 8) } else { cfg.worlds.clamp(1, 16) }
            };
            let world_seeds = world_seeds(world_rng, w_count);
            let (winner, rollouts, _steps) = engine_core::search::eval_boards_across_worlds(
                &cand_boards,
                &world_seeds,
                if cfg.mode == "public-tree" || tracked.public_guard.public_parent {
                    budget_ms.saturating_sub(t0.elapsed().as_millis() as u64).clamp(1, 140)
                } else { budget_ms },
                cfg.threads,
                cfg.level,
                cfg.inner_iter,
            );
            if let Some((ci, geo)) = winner {
                return Decision {
                    action: legal[cand_legal_idx[ci]].clone(),
                    meta: serde_json::json!({
                        "mode": "select-pimc",
                        "candidates": cand_boards.len(),
                        "bestGeo": geo.round() as i64,
                    }),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    rollouts,
                    early_stop: false,
                };
            }
            search_rollouts = rollouts;
        }
    }

    let act = decide_select_heuristic(idx, obs, legal);
    Decision {
        action: act,
        meta: serde_json::json!({ "mode": "select-heuristic", "legal": legal.len() }),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        rollouts: search_rollouts,
        early_stop: false,
    }
}

#[cfg(test)]
#[test]
fn select_with_skipped_followup_uses_public_discard_not_a_terminal_quote() {
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
    use serde_json::json;
    let mut t = data!({});
    for &name in REQUIRED_TABLES { t[name] = data!([]); }
    t["ProduceCard"] = data!([{"id":"valuable","upgradeCount":0,"rarity":"Ssr"},
        {"id":"accident","upgradeCount":0,"category":"Trouble"}]);
    t["ProduceDrink"] = data!([{"id":"discard","produceDrinkEffectIds":["choose","unresolved"]}]);
    t["ProduceCardSearch"] = data!([{"id":"hand","cardPositionType":"ProduceCardPositionType_Hand"}]);
    t["ProduceExamEffect"] = data!([
        {"id":"choose","effectType":"ExamCardMove","produceCardSearchId":"hand","pickRangeType":"Select",
         "pickCountMin":1,"pickCountMax":1,"effectCount":1,"movePositionType":"ProduceCardMovePositionType_Grave"},
        {"id":"unresolved","effectType":"ExamCardMove","produceCardSearchId":"missing","effectCount":1}
    ]);
    let idx = BenchMasterIndex::build(Arc::new(Master::from_pack(data!({"version":2,"tables":t,"rules":{}})).unwrap()));
    let hand = json!([{"id":"valuable"},{"id":"accident"}]);
    let before = json!({"exam":{"turn":1,"limit":1,"types":[1],"permil":[1000,1000,1000],"plan":2},
        "num":{"score":100,"stamina":20,"max_stamina":20,"block":0,"plays":0,"playable":1},
        "hand":hand,"deck":[],"grave":[],"hold":[],"lost":[],"drinks":["discard"],"status":[],"legal":[["end"],["drink",0]]});
    let loadout = json!({});
    let mut tracker = ObsTracker::default();
    let (parent, _, _) = hydrate_with_shadow(&idx, &before, &loadout, &tracker).unwrap();
    for pick in [0, 1] {
        let mut branch = parent.clone();
        branch.step_with_selects(-2, vec![vec![pick]]).unwrap();
        assert_eq!(branch.card(*branch.pools.grave.last().unwrap()).id(), hand[pick]["id"].as_str().unwrap());
        assert!(branch.unsupported.len() > parent.unsupported.len());
    }
    tracker.shadow_pre_action = Some(parent);
    tracker.shadow_action_code = Some(-2);
    let prompt = json!({"select":{"cards":hand,"destination":"Grave"},"legal":[["select",[0]],["select",[1]]]});
    let cfg = PimcConfig { mode:"seedlock-fast".into(), budget_ms:100, threads:1, ..Default::default() };
    let d = decide_action(&idx, &prompt, &loadout, &mut tracker, &mut 17, &cfg).unwrap();
    assert_eq!(d.action, json!(["select",[1]]));
    assert_eq!(d.meta["mode"], "select-heuristic");
    assert!(d.meta.get("bestGeo").is_none());
    assert_eq!(d.rollouts, 0);
}

/// Choose one legal action strictly from `obs` + `loadout` using Rust GNRPA+PIMC.
pub fn decide_action(
    idx: &BenchMasterIndex,
    obs: &Value,
    loadout: &Value,
    tracked: &mut ObsTracker,
    world_rng: &mut u32,
    cfg: &PimcConfig,
) -> R<Decision> {
    let t0 = Instant::now();
    let res = decide_action_inner(idx, obs, loadout, tracked, world_rng, cfg, t0);
    tracked.compute_ms += t0.elapsed().as_secs_f64() * 1000.0;
    res
}

fn decide_action_inner(
    idx: &BenchMasterIndex,
    obs: &Value,
    loadout: &Value,
    tracked: &mut ObsTracker,
    world_rng: &mut u32,
    cfg: &PimcConfig,
    t0: Instant,
) -> R<Decision> {
    let Some(legal) = obs.get("legal").and_then(Value::as_array) else {
        return Err("obs missing legal actions".into());
    };
    if legal.is_empty() {
        tracked.commitment.clear();
        return Err("empty obs.legal".into());
    }
    let is_select = legal[0].get(0).and_then(Value::as_str) == Some("select");
    let fast = cfg.mode == "seedlock-fast";
    if !(cfg.mode == "public-tree" || fast && tracked.public_guard.retired()) || is_select || legal.len() == 1 {
        tracked.commitment.clear();
    }
    let deadline = fast.then(|| tracked.fast_deadline(obs, t0, cfg.budget_ms, cfg.step_cap_ms));
    let available = || deadline.map_or(cfg.budget_ms, |d|
        d.saturating_duration_since(Instant::now()).as_millis() as u64);
    if is_select {
        if cfg.uses_seed() && !tracked.public_guard.public_parent && tracked.seed_tracker.is_locked() {
            if let Some(action) = tracked.seed_tracker.planned_select(legal) {
                return Ok(Decision {
                    action, meta: serde_json::json!({ "mode": "seedlock-select" }),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0, rollouts: 0, early_stop: true,
                });
            }
        }
        if legal.len() == 1 {
            return Ok(Decision {
                action: legal[0].clone(),
                meta: serde_json::json!({ "mode": "forced-select" }),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                rollouts: 0,
                early_stop: true,
            });
        }
        let budget = if fast { (cfg.budget_ms / 2).min(200).min(available()) } else { cfg.budget_ms };
        if fast && budget < 20 {
            return Ok(Decision { action: decide_select_heuristic(idx, obs, legal),
                meta: serde_json::json!({"mode":"budget-select"}), elapsed_ms: t0.elapsed().as_secs_f64()*1000.0,
                rollouts: 0, early_stop: true });
        }
        return Ok(decide_select_pimc(idx, obs, tracked, legal, world_rng, cfg, t0, budget));
    }

    let (mut base, legal_int, int_to_obs) = hydrate_with_shadow(idx, obs, loadout, tracked)?;

    let nn = cfg.nn.as_ref().map(|b| engine_core::search::NnGuidance {
        net: &b.net, vocab: &b.vocab, val_weight: cfg.nn_val_weight, pol_weight: cfg.nn_pol_weight,
        advisor: None, priority: None, prior: None,
    });
    if fast && available() < 20 {
        tracked.commitment.clear();
        // An RTT spike can consume this screen's allowance, not disprove a seed. Keep
        // the action transcript current; do not schedule any scan, witness or cold solve.
        if tracked.seed_tracker.initialized && !tracked.public_guard.retired() {
            let was_locked = tracked.seed_tracker.is_locked();
            tracked.seed_tracker.sync_obs(idx, obs, loadout, &base, Some(0));
            if tracked.seed_tracker.failed {
                tracked.public_guard.retire(if was_locked { "public-contradiction" } else { "model-exhausted" });
            } else if let Some(board) = &tracked.seed_tracker.locked_engine {
                if !public_guard::agrees_with_screen(board, obs) {
                    tracked.public_guard.retire("public-contradiction");
                } else {
                    if obs["status"].is_array() { tracked.seed_tracker.sync_public_gauges(&base, obs["v"] == "uiobs.v2"); }
                    if let Some(d) = tracked.seed_tracker.decide_locked_action(obs, legal, 0, cfg, *world_rng, nn.as_ref()) {
                        tracked.public_guard.public_parent = false;
                        tracked.sync_shadow(&base);
                        let mut meta = serde_json::json!({"mode":"budget-route","planScore":d.score,"routeRepriced":d.repriced});
                        d.note_silent_suffix(&mut meta);
                        return Ok(Decision { action: d.action, meta,
                            elapsed_ms:t0.elapsed().as_secs_f64()*1000.0, rollouts:0, early_stop:true });
                    }
                }
            }
        } else if !tracked.seed_tracker.initialized {
            // No opening to replay if the first action was taken without a tracker.
            tracked.public_guard.retire("episode-budget");
        }
        if tracked.public_guard.retired() && tracked.seed_tracker.initialized { tracked.seed_tracker = Default::default(); }
        tracked.public_guard.public_parent = true;
        tracked.sync_shadow(&base);
        let (action, rollouts) = if legal.len() == 1 || legal_int.is_empty() { (legal[0].clone(), 0) } else {
            let res = if nn.is_some() {
                engine_core::search::pimc_search_on_board_nn(&base, &legal_int, &[], 1, 1, "nn", 1, 4, t0, nn.as_ref())?
            } else {
                engine_core::search::public_tree::choose(&base, &legal_int, next_world_seed(world_rng),
                    2, 1, 2, None, None)?
            };
            (int_to_obs.get(&n(&res["action"])).ok_or("budget policy returned unavailable action")?.clone(),
                res["rollouts"].as_u64().unwrap_or(0))
        };
        return Ok(Decision { action, meta: serde_json::json!({"mode":"budget-screen","publicCause":tracked.public_guard.reason().unwrap_or("episode-budget")}),
            elapsed_ms: t0.elapsed().as_secs_f64()*1000.0, rollouts, early_stop: true });
    }

    // Both seed modes use the public tracker; fast shares each decision between
    // synchronization and play rather than charging a separate opening budget.
    // Run `sync_obs` BEFORE screen-agreement checks so `seedlock` can resolve
    // unprompted Deck/DeckGrave holds, auto-recover false locks, and re-lock reshuffles.
    let retired_before = tracked.public_guard.retired();
    let previously_locked = tracked.seed_tracker.is_locked();
    if cfg.uses_seed() && (!fast || !retired_before) {
        // Reserve a genuine root comparison even when the resumable opening scan uses its slice.
        let scan_slice = fast.then(|| (cfg.budget_ms.saturating_mul(7) / 4).min(1400)
            .min(available().saturating_sub(cfg.budget_ms.min(180))));
        tracked.seed_tracker.sync_obs(idx, obs, loadout, &base, scan_slice);
        if fast && obs["status"].is_array() {
            tracked.seed_tracker.sync_public_gauges(&base, obs["v"] == "uiobs.v2");
        }
    }
    if fast && !retired_before {
        if tracked.seed_tracker.failed {
            tracked.public_guard.retire(if previously_locked { "public-contradiction" } else { "model-exhausted" });
        } else if tracked.seed_tracker.locked_engine.as_ref().is_some_and(|b| !public_guard::agrees_with_screen(b, obs)) {
            tracked.public_guard.retire("public-contradiction");
        }
    }
    let is_ismcts = cfg.mode == "ismcts";
    let public_cause = if cfg.mode == "public-tree" || is_ismcts {
        Some("screen")
    } else if fast {
        tracked.public_guard.reason()
    } else { None };
    if !retired_before && tracked.public_guard.retired() {
        // Stop updating the rejected prediction, its cache and any pending Select hints.
        tracked.seed_tracker = Default::default();
    }
    tracked.public_guard.public_parent = public_cause.is_some();
    let repair = if public_cause.is_some() { tracked.reconcile_public_screen(idx, &mut base, obs) } else { ScreenRepair::default() };
    tracked.sync_shadow(&base);
    // Elapsed includes UI hydration and any resumable opening scan.
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let step_budget_ms = if fast {
        available()
    } else if cfg.uses_seed() {
        cfg.budget_ms.saturating_sub(elapsed_ms).max(150)
    } else {
        cfg.budget_ms
    };

    if legal.len() == 1 {
        let mut meta = serde_json::json!({"mode":"forced","routeRepriced":false});
        if cfg.uses_seed() && public_cause.is_none() && tracked.seed_tracker.is_locked() {
            if fast {
                if tracked.seed_tracker.forecast_commands_left() != 0 {
                    if let Some(d) = tracked.seed_tracker.decide_locked_action(obs, legal, 0, cfg, *world_rng, nn.as_ref()) {
                        meta["routeRepriced"] = d.repriced.into();
                        d.note_silent_suffix(&mut meta);
                    }
                }
            } else { tracked.seed_tracker.advance_forced_plan(obs, &legal[0]); }
        }
        return Ok(Decision {
            action: legal[0].clone(),
            meta,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            rollouts: 0,
            early_stop: true,
        });
    }

    let mut nn_guidance = nn;
    if is_ismcts {
        if legal_int.is_empty() {
            return Ok(Decision {
                action: legal[0].clone(),
                meta: serde_json::json!({ "mode": "ismcts-empty-legal" }),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                rollouts: 0,
                early_stop: false,
            });
        }
        let fan_ms = engine_core::search::ismcts::fan_budget_ms(
            &base,
            &legal_int,
            cfg.budget_ms,
            cfg.step_cap_ms,
        );
        let remaining = fan_ms.saturating_sub(t0.elapsed().as_millis() as u64).max(25);
        let res = engine_core::search::ismcts::choose(
            &base,
            &legal_int,
            next_world_seed(world_rng),
            remaining,
            cfg.threads,
            cfg.worlds,
            nn_guidance.as_ref(),
        )?;
        let code = n(&res["action"]);
        let action = int_to_obs
            .get(&code)
            .ok_or_else(|| format!("ismcts returned unavailable action {code}"))?
            .clone();
        let rollouts = res["rollouts"].as_u64().unwrap_or(0);
        let early_stop = res["earlyStop"].as_bool().unwrap_or(false);
        let mut meta = serde_json::to_value(res).map_err(|e| e.to_string())?;
        meta["publicCause"] = Value::from("screen");
        meta["fanBudgetMs"] = Value::from(fan_ms);
        repair.annotate(&mut meta);
        return Ok(Decision {
            action,
            meta,
            rollouts,
            early_stop,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }
    if let Some(cause) = public_cause {
        let mut fit_info = None;
        let fit_allowance = if fast { available().min(cfg.budget_ms) }
            else { cfg.budget_ms.saturating_sub(t0.elapsed().as_millis() as u64) };
        if fit_allowance >= 320 || tracked.priority.is_some() {
            if let Some(g) = nn_guidance.as_mut().filter(|g| g.priority.is_none()) {
                if tracked.priority.as_ref().is_some_and(|p| p.calendar_expired(g.vocab,&base)) {
                    tracked.priority = None;
                }
                if g.prior.is_none() && g.advisor.is_none() && !tracked.priority_attempted
                    && base.turn <= 3 && base.limit_turn - base.turn >= 4 && fit_allowance >= 320 && cfg.threads >= 4
                    && legal_int.iter().filter(|&&a| a < -1).take(2).count() == 2 {
                    tracked.priority_attempted = true;
                    let begin = Instant::now();
                    let remaining = fit_allowance;
                    let fit = engine_core::search::public_tree::calendar_search::fit(&base,&legal_int,g,
                        *world_rng ^ 0x326e_819b, (remaining / 2).min(340), cfg.threads);
                    let accepted = fit.policy.is_some();
                    tracked.priority = fit.policy;
                    fit_info = Some((fit.rollouts, "agendaFit", serde_json::json!({"accepted":accepted,
                        "candidates":fit.candidates,"trainRows":fit.train_rows,"trainPairs":fit.train_pairs,"trainChanges":fit.train_changes,
                        "testWorlds":fit.test_worlds,"responsiveWorlds":fit.responsive,"validationChanges":fit.changes,
                        "relativeGain":fit.relative_gain,"relativeSE":fit.relative_se,"proposal":fit.proposal,
                        "rollouts":fit.rollouts,"steps":fit.steps,"ms":begin.elapsed().as_secs_f64()*1000.0})));
                }
                let target = if tracked.stopping_attempted { None } else {
                    engine_core::search::public_tree::episode::last_drink(g.vocab, &base, &legal_int)
                };
                if (!tracked.priority_attempted || target.is_some()) && g.prior.is_some() && g.advisor.is_none() && legal_int.len() >= 2
                    && cfg.budget_ms >= 320 && cfg.threads >= 4 && base.limit_turn - base.turn >= 3 {
                    tracked.priority_attempted = true;
                    tracked.stopping_attempted |= target.is_some();
                    let remaining = cfg.budget_ms.saturating_sub(t0.elapsed().as_millis() as u64);
                    let begin = Instant::now();
                    // Do not consume an extra draw from the ordinary root-racing tape.
                    let previous = engine_core::search::NnGuidance { priority: tracked.priority.as_ref(), ..*g };
                    let salt = if target.is_some() { 0x3195_76e1 } else { 0x6e19_8f2b };
                    let fit = engine_core::search::public_tree::episode::fit(&base, &legal_int, &previous, target,
                        *world_rng ^ salt, (remaining / 2).min(440), cfg.threads);
                    let accepted = fit.policy.is_some();
                    if let Some(p) = fit.policy { tracked.priority = Some(p); }
                    fit_info = Some((fit.rollouts, "episodeFit", serde_json::json!({"accepted":accepted,"targetDrink":target,
                        "trainingPaths":fit.paths,"exerciseOpportunities":fit.opportunities,"pricedExercises":fit.priced_exercises,
                        "trainingStates":fit.states,"trainingPairs":fit.pairs,"trainingRollouts":fit.training_rollouts,
                        "testWorlds":fit.test_worlds,"validationChanges":fit.changes,"rollouts":fit.rollouts,"steps":fit.steps,
                        "relativeGain":fit.relative_gain,"relativeSE":fit.relative_se,"ms":begin.elapsed().as_secs_f64()*1000.0})));
                }
                g.priority = tracked.priority.as_ref();
            }
        }
        // No candidate model enters this search, even during the discovery-turn guard.
        // Budget follows the irreversible choices on this screen, not the time spent on a lost line.
        let cap = if legal_int.len() >= 4 && legal_int.iter().any(|&a| a < -1) {
            if base.turn <= 3 { 210 } else { 175 }
        } else if base.limit_turn - base.turn <= 2 { 145 }
        else if legal_int.len() <= 2 { 85 } else { 130 };
        let cap = if nn_guidance.is_some() && base.limit_turn - base.turn > 2 && legal_int.len() >= 3
            && legal_int.iter().any(|&a| a >= 0) { cap + 40 } else { cap };
        let cap = if nn_guidance.is_some() && cfg.threads >= 4
            && base.limit_turn - base.turn > 2 && legal_int.len() >= 3 && legal_int.iter().any(|&a| a >= 0)
            { cap + if nn_guidance.as_ref().is_some_and(|g| g.prior.is_some()) { 70 } else { 95 } } else { cap };
        let remaining = if fast { available().min(cfg.budget_ms).min(cap) }
            else { cfg.budget_ms.saturating_sub(t0.elapsed().as_millis() as u64).clamp(1, cap) };
        let res = engine_core::search::public_tree::choose(&base, &legal_int, next_world_seed(world_rng),
            remaining, cfg.threads, cfg.worlds, nn_guidance.as_ref(),
            Some(&mut tracked.commitment))?;
        let code = n(&res["action"]);
        let action = int_to_obs.get(&code).ok_or_else(|| format!("public search returned unavailable action {code}"))?.clone();
        let mut rollouts = res["rollouts"].as_u64().unwrap_or(0);
        let early_stop = res["earlyStop"].as_bool().unwrap_or(false);
        let mut meta = serde_json::to_value(res).map_err(|e| e.to_string())?;
        meta["publicCause"] = Value::from(cause);
        if let Some((n, key, fit)) = fit_info {
            rollouts += u64::from(n);
            meta["rollouts"] = rollouts.into();
            meta[key] = fit;
        }
        repair.annotate(&mut meta);
        return Ok(Decision { action, meta, rollouts, early_stop, elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0 });
    }
    if fast && !tracked.seed_tracker.is_locked() && step_budget_ms >= 20 {
        let count = if cfg.worlds == 0 { cfg.threads.clamp(4, 24) } else { cfg.worlds.clamp(1, 32) };
        let until = Instant::now() + Duration::from_millis((step_budget_ms / 5).min(100));
        let proposals = tracked.seed_tracker.public_worlds(&base, count, *world_rng, until);
        if let [board] = proposals.as_slice() {
            // `seedlock-fast` is strictly Zero-NN (blind GKNet degrades clairvoyant open-info search).
            if let Some((action, rollouts, score)) = tracked.seed_tracker.price_single_witness(board, obs, legal,
                available().min(cfg.budget_ms.saturating_mul(2)), cfg, *world_rng, None) {
                return Ok(Decision { action, rollouts, early_stop: false, elapsed_ms: t0.elapsed().as_secs_f64()*1000.0,
                    meta: serde_json::json!({"mode":"belief-witness","witnessScore":score,
                        "unresolvedBank":tracked.seed_tracker.candidate_count()}) });
            }
        }
        if proposals.len() >= 2 {
            let codes = crate::seedlock::public_root_codes(&proposals[0], obs, legal);
            if !codes.is_empty() {
                let seeds = world_seeds(world_rng, proposals.len());
                let remaining = available().min(cfg.budget_ms.saturating_mul(2)).min(1000);
                let r = engine_core::search::choose_on_world_bank_with_auto_hold(
                    &proposals,
                    &seeds,
                    &codes,
                    remaining,
                    cfg.threads,
                    cfg.level,
                    cfg.inner_iter,
                    None,
                    "belief",
                    tracked.seed_tracker.online_auto_deck_hold(),
                )?;
                if let Some(action) = crate::seedlock::locked_code_to_obs_action(&proposals[0], n(&r["action"]), obs, legal) {
                    return Ok(Decision {
                        action, rollouts: r["rollouts"].as_u64().unwrap_or(0), early_stop: false,
                        meta: serde_json::to_value(r).map_err(|e| e.to_string())?,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    });
                }
            }
        }
    }

    if cfg.uses_seed() && tracked.seed_tracker.is_locked() {
        if !fast && tracked.seed_tracker.needs_post_reshuffle_averaging() {
            // After re-anchoring, keep the inferred current-cycle order but sample future RNG.
            if let Some(deck_locked_base) = tracked.seed_tracker.build_deck_locked_board(&base) {
                let w_count = if cfg.worlds > 0 { cfg.worlds } else { 32 };
                let w_seeds = world_seeds(world_rng, w_count);
                if !legal_int.is_empty() {
                    let ld_mode = if nn_guidance.is_some() { "locked-deck-nn" } else { "locked-deck" };
                    let search_t0 = Instant::now();
                    if let Ok(res_cell) = engine_core::search::pimc_search_on_board_nn(
                        &deck_locked_base,
                        &legal_int,
                        &w_seeds,
                        step_budget_ms,
                        cfg.threads,
                        ld_mode,
                        cfg.level,
                        cfg.inner_iter,
                        search_t0,
                        nn_guidance.as_ref(),
                    ) {
                        let chosen_code = n(&res_cell["action"]);
                        let action = int_to_obs
                            .get(&chosen_code)
                            .cloned()
                            .unwrap_or_else(|| legal[0].clone());
                        let rollouts = res_cell["rollouts"].as_u64().unwrap_or(0);
                        let early_stop = res_cell["earlyStop"].as_bool().unwrap_or(false);
                        return Ok(Decision {
                            action,
                            meta: serde_json::json!({
                                "mode": ld_mode,
                                "lockTurn": tracked.seed_tracker.lock_turn,
                                "worlds": w_count,
                                "rollouts": rollouts,
                            }),
                            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                            rollouts,
                            early_stop,
                        });
                    }
                }
            }
        }
        let s = next_world_seed(world_rng);
        let locked_nn = if fast { None } else { nn_guidance.as_ref() };
        if let Some(d) = tracked.seed_tracker.decide_locked_action(
            obs,
            legal,
            step_budget_ms,
            cfg,
            s,
            locked_nn,
        ) {
            let mut meta = serde_json::json!({
                "mode": if !fast { "seedlock-open" } else if d.reused { "route-cache" } else { "route-search" },
                "lockTurn": tracked.seed_tracker.lock_turn,
                "planScore": d.score,
                "rollouts": d.rollouts,
                "routeRepriced": d.repriced,
            });
            d.note_silent_suffix(&mut meta);
            return Ok(Decision {
                action: d.action,
                meta,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                rollouts: d.rollouts,
                early_stop: d.reused,
            });
        }
    }

    let deck_len = obs.get("deck").and_then(Value::as_array).map_or(0, Vec::len);
    let grave_len = obs.get("grave").and_then(Value::as_array).map_or(0, Vec::len);
    let deterministic = deck_len <= 1 && grave_len == 0;
    let w_count = if deterministic {
        1
    } else if fast && cfg.worlds == 0 {
        cfg.threads.clamp(2, 16)
    } else if cfg.worlds == 0 {
        // Dynamic world scaling with thinking budget (kills fixed-16w saturation at >=500ms).
        if cfg.budget_ms <= 250 {
            24
        } else if cfg.budget_ms <= 500 {
            32
        } else if cfg.budget_ms <= 1200 {
            64
        } else {
            96
        }
    } else {
        cfg.worlds.max(1)
    };
    let world_seeds = world_seeds(world_rng, w_count);

    if legal_int.is_empty() {
        return Ok(Decision {
            action: legal[0].clone(),
            meta: serde_json::json!({ "mode": "fallback-empty-legal" }),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            rollouts: 0,
            early_stop: false,
        });
    }

    let search_t0 = Instant::now();
    let eff_mode = if fast && step_budget_ms < 80 && cfg.nn.is_some() {
        "nn"
    } else if cfg.uses_seed() {
        if cfg.nn.is_some() { "nn-hybrid" } else { "hybrid" }
    } else {
        cfg.mode.as_str()
    };
    let rem_budget_ms = if fast {
        available().min(cfg.budget_ms).min(180)
    } else if cfg.uses_seed() {
        cfg.budget_ms.saturating_sub(t0.elapsed().as_millis() as u64).max(50)
    } else {
        step_budget_ms
    };
    let res_cell = engine_core::search::pimc_search_on_board_nn(
        &base,
        &legal_int,
        &world_seeds,
        rem_budget_ms,
        cfg.threads,
        eff_mode,
        cfg.level,
        cfg.inner_iter,
        search_t0,
        nn_guidance.as_ref(),
    )?;
    let chosen_code = n(&res_cell["action"]);
    let action = int_to_obs
        .get(&chosen_code)
        .cloned()
        .unwrap_or_else(|| legal[0].clone());
    let rollouts = res_cell["rollouts"].as_u64().unwrap_or(0);
    let early_stop = res_cell["earlyStop"].as_bool().unwrap_or(false);
    let meta: Value = serde_json::to_value(&res_cell).unwrap_or(Value::Null);
    Ok(Decision {
        action,
        meta,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        rollouts,
        early_stop,
    })
}

#[cfg(test)]
mod fidelity_diag {
    use super::*;
    use crate::judge::LocalJudge;
    use crate::problem::{load_cases, load_problems};
    use std::path::Path;

    fn status_summary(e: &Engine) -> Vec<String> {
        let snap = e.snapshot(false);
        let mut out: Vec<String> = engine_core::arr(&snap["statuses"])
            .iter()
            .map(|st| {
                format!(
                    "{}:v={},t={},g={},ts={}",
                    s(&st["kind"]),
                    n(&st["value"]),
                    n(&st["turns"]),
                    n(&st["grantedTurn"]),
                    engine_core::b(&st["turnStartGrant"]) as u8
                )
            })
            .collect();
        out.sort();
        out
    }

    fn ench_summary(e: &Engine) -> Vec<String> {
        let mut out: Vec<String> = e
            .enchantments
            .iter()
            .filter(|en| !en.enchant_id().is_empty())
            .map(|en| {
                format!(
                    "{}:u={:?},exp={:?}",
                    en.enchant_id(),
                    en.remaining_uses(),
                    en.expires_turn()
                )
            })
            .collect();
        out.sort();
        out
    }

    #[test]
    #[ignore]
    fn diagnose_worst_problems() {
        let master = Arc::new(
            engine_core::Master::open(Path::new(r"E:\code\gakumas-engine\data\master.gkmp"))
                .expect("load master.gkmp"),
        );
        let idx = BenchMasterIndex::build(master);
        let probs_vec = load_problems(Path::new(r"E:\code\gakumas-engine\data\bench\hif-problems.json"))
            .expect("load problems");
        let probs: HashMap<String, _> = probs_vec.into_iter().map(|p| (p.id.clone(), p)).collect();
        let cases = load_cases(Path::new(r"E:\code\gakumas-engine\data\bench\core.json")).expect("load cases");

        let target_ids = [
            "AS-A7TVEQAN",
            "AS-93WKA9BK",
            "AS-WDKWQYW5",
            "AS-DE36RWPS",
            "AS-4G377XCN",
            "AS-P8ZJTXNA",
        ];

        for pid in target_ids {
            let c = cases.iter().find(|x| x.id == pid && x.slot == 0).unwrap();
            let p = &probs[pid];
            let mut judge = LocalJudge::new(&idx, p, c.seed).unwrap();
            let loadout = judge.loadout.clone();
            let mut tracked = ObsTracker::default();
            let mut world_rng: u32 = 0x574f_524c;
            let cfg = PimcConfig {
                budget_ms: 150,
                worlds: 16,
                threads: 16,
                ..PimcConfig::default()
            };

            println!("\n==================== {pid}#0 ({} {}) ====================", p.plan, p.stage);
            let mut step = 0usize;
            let mut mismatch_steps = 0usize;
            let mut score_1step_diffs = 0usize;
            let mut max_1step_diff = 0i32;

            // Also test: 1-step diff AND true-engine shuffled-deck PIMC vs reconstructed PIMC!
            let mut judge_true_pimc = LocalJudge::new(&idx, p, c.seed).unwrap();

            while !judge.is_finished() && step < 120 {
                let obs = judge.public_obs();
                tracked.observe(&obs);

                let (mut recon, _legal_int, _map) =
                    hydrate_with_shadow(&idx, &obs, &loadout, &tracked).unwrap();

                let real = judge.engine_ref();
                let mut diffs = Vec::new();

                // Compare scalars
                if real.turn != recon.turn { diffs.push(format!("turn: real={} recon={}", real.turn, recon.turn)); }
                if real.limit_turn != recon.limit_turn { diffs.push(format!("limit_turn: real={} recon={}", real.limit_turn, recon.limit_turn)); }
                if real.limit_border != recon.limit_border { diffs.push(format!("limit_border: real={} recon={}", real.limit_border, recon.limit_border)); }
                if real.playable_this_turn() != recon.playable_this_turn() {
                    diffs.push(format!("playable: real={} recon={}", real.playable_this_turn(), recon.playable_this_turn()));
                }
                if real.base_plays_spent != recon.base_plays_spent {
                    diffs.push(format!("base_plays_spent: real={} recon={}", real.base_plays_spent, recon.base_plays_spent));
                }
                if real.turn_score != recon.turn_score {
                    diffs.push(format!("turn_score: real={} recon={}", real.turn_score, recon.turn_score));
                }
                if real.full_power_point_sum != recon.full_power_point_sum {
                    diffs.push(format!("fpp_sum: real={} recon={}", real.full_power_point_sum, recon.full_power_point_sum));
                }
                if real.total_consume_stamina != recon.total_consume_stamina {
                    diffs.push(format!("consume_stam: real={} recon={}", real.total_consume_stamina, recon.total_consume_stamina));
                }
                if real.stance_change_count.get("total") != recon.stance_change_count.get("total") {
                    diffs.push(format!("stance_cnt: real={} recon={}", real.stance_change_count.get("total"), recon.stance_change_count.get("total")));
                }
                if !real.scheduled.is_empty() {
                    diffs.push(format!("scheduled: real={} recon={}", real.scheduled.len(), recon.scheduled.len()));
                }

                let rs = status_summary(real);
                let cs = status_summary(&recon);
                if rs != cs {
                    let missing: Vec<_> = rs.iter().filter(|x| !cs.contains(x)).cloned().collect();
                    let extra: Vec<_> = cs.iter().filter(|x| !rs.contains(x)).cloned().collect();
                    if !missing.is_empty() || !extra.is_empty() {
                        diffs.push(format!("statuses miss={missing:?} extra={extra:?}"));
                    }
                }

                let re = ench_summary(real);
                let ce = ench_summary(&recon);
                if re != ce {
                    let mut rc: HashMap<&str, usize> = HashMap::new();
                    let mut cc: HashMap<&str, usize> = HashMap::new();
                    for x in &re { *rc.entry(x.as_str()).or_default() += 1; }
                    for x in &ce { *cc.entry(x.as_str()).or_default() += 1; }
                    let mut ediff = Vec::new();
                    for (k, &v) in &rc {
                        let cv = cc.get(k).copied().unwrap_or(0);
                        if cv != v { ediff.push(format!("-{k}(real={v},rec={cv})")); }
                    }
                    for (k, &v) in &cc {
                        if !rc.contains_key(k) { ediff.push(format!("+{k}(rec={v})")); }
                    }
                    diffs.push(format!("ench: {}", ediff.join(", ")));
                }

                if !diffs.is_empty() {
                    mismatch_steps += 1;
                    if mismatch_steps <= 6 {
                        println!("  [step {step} T{}] {}", real.turn, diffs.join(" | "));
                    }
                }

                let dec = decide_action(&idx, &obs, &loadout, &mut tracked, &mut world_rng, &cfg).unwrap();

                // 1-step score prediction check on non-select actions
                if dec.action[0].as_str() != Some("select") {
                    let action_code = match dec.action[0].as_str() {
                        Some("end") => -1,
                        Some("play") => dec.action[1].as_i64().unwrap() as i32,
                        Some("drink") => {
                            let slot = dec.action[1].as_u64().unwrap() as usize;
                            let obs_drinks: Vec<&str> = obs["drinks"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
                            let did = obs_drinks[slot];
                            let di = recon.drinks.iter().position(|d| d.id() == did).unwrap_or(0);
                            -2 - di as i32
                        }
                        _ => -1,
                    };
                    // Align RNG and deck order on recon to isolate state fidelity from RNG!
                    recon.rng = real.rng;
                    let mut r_trial = real.clone();
                    let mut c_trial = recon.clone();
                    let r_ok = r_trial.step_with_selects(action_code, Vec::new()).is_ok();
                    let c_ok = c_trial.step_with_selects(action_code, Vec::new()).is_ok();
                    if r_ok && c_ok {
                        let dsc = (r_trial.score_of() - c_trial.score_of()).abs();
                        if dsc > 0 {
                            score_1step_diffs += 1;
                            if dsc > max_1step_diff { max_1step_diff = dsc; }
                            if score_1step_diffs <= 3 {
                                let card_info = if action_code >= 0 {
                                    let rc = real.pools.hand.get(action_code as usize).map(|&c| real.card(c).to_cell());
                                    let cc = recon.pools.hand.get(action_code as usize).map(|&c| recon.card(c).to_cell());
                                    format!(" | real_card={rc:?} recon_card={cc:?}")
                                } else {
                                    String::new()
                                };
                                println!(
                                    "  [1-step DIFF @ step {step} T{} act={}] real_sc={} recon_sc={} (diff={}) | real_blk={} rec_blk={} | real_stam={} rec_stam={} | real_played={}{card_info}",
                                    real.turn, dec.action, r_trial.score_of(), c_trial.score_of(),
                                    r_trial.score_of() - c_trial.score_of(),
                                    r_trial.block, c_trial.block,
                                    r_trial.stamina, c_trial.stamina,
                                    real.played.len(),
                                );
                            }
                        }
                    }
                }

                tracked.record_action(&obs, &dec.action);
                judge.step(&dec.action).unwrap();
                step += 1;
            }

            // Now run True-State PIMC (same 150ms, 16 worlds, ONLY deck reshuffled + rng randomized, ZERO obs loss!)
            let mut rng2: u32 = 0x574f_524c;
            let mut steps2 = 0usize;
            while !judge_true_pimc.is_finished() && steps2 < 120 {
                let obs = judge_true_pimc.public_obs();
                let legal = obs["legal"].as_array().unwrap();
                let act = if legal.len() == 1 {
                    legal[0].clone()
                } else if legal[0][0].as_str() == Some("select") {
                    decide_select_heuristic(&idx, &obs, legal)
                } else {
                    // Use judge_true_pimc's exact engine directly, only reshuffling deck in worlds!
                    let base = judge_true_pimc.engine_ref();
                    let mut world_seeds = Vec::with_capacity(16);
                    for _ in 0..16 {
                        let _ = Engine::next_rand_u32(&mut rng2, 1);
                        world_seeds.push(rng2);
                    }
                    let mut leg_codes = Vec::new();
                    let mut code_to_act: HashMap<i32, Value> = HashMap::new();
                    for a in legal {
                        let op = a[0].as_str().unwrap();
                        let code = match op {
                            "end" => -1,
                            "play" => a[1].as_i64().unwrap() as i32,
                            "drink" => {
                                let obs_slot = a[1].as_u64().unwrap() as usize;
                                let mut cur = 0usize;
                                let mut di_found = 0usize;
                                for (di, d) in base.drinks.iter().enumerate() {
                                    let u = d.uses.max(0) as usize;
                                    if obs_slot < cur + u { di_found = di; break; }
                                    cur += u;
                                }
                                -2 - di_found as i32
                            }
                            _ => continue,
                        };
                        if !code_to_act.contains_key(&code) {
                            leg_codes.push(code);
                            code_to_act.insert(code, a.clone());
                        }
                    }
                    let chosen = engine_core::search::pimc_search_board(
                        base, &leg_codes, &world_seeds, 150, 16, "hybrid", 2, 20,
                    );
                    code_to_act.get(&chosen).cloned().unwrap_or_else(|| legal[0].clone())
                };
                judge_true_pimc.step(&act).unwrap();
                steps2 += 1;
            }

            println!(
                "SUMMARY {pid}#0: recon_pimc={} | true_state_pimc={} | mismatch_steps={mismatch_steps}/{step} | 1step_score_diffs={score_1step_diffs} (max_diff={max_1step_diff})",
                judge.score(),
                judge_true_pimc.score()
            );
        }
    }
}
