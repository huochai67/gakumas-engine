//! Recover a deterministic board from public evidence. Opening scans and replay
//! passes are resumable. Only an exhaustively verified singleton can be locked;
//! a sample of replay-valid worlds is never a certificate.

mod deal_index;
mod opening;
mod replay;
mod scan;
mod verify;
mod wire;

use crate::problem::BenchMasterIndex;
use engine_core::search::RecordedCommand;
use engine_core::Engine;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use replay::{diff_added_faces, extract_pool_faces, HistoryStep};
use scan::{advance, Turn1ScanState};
use wire::{replay_drink_slot, ReplayScreen, SimScreenCheck};
pub use wire::locked_code_to_obs_action;
pub(crate) use wire::{
    correct_public_gauges, obs_action_to_engine_code, public_face_difference, public_root_codes,
};

const LARGE_REPLAY_BANK: usize = 2048;
const OPENING_PASS_LIMIT: usize = 96 * 1024;
const SELECT_AUDIT_SLICE: Duration = Duration::from_millis(6);
// A forced three-Initial hand can leave >65k valid one-ticket votes. Keep
// the complete opening bank (~2 MiB of keys), or abstain on overflow.
const MAX_EXPANDED: u64 = 262_144;

fn opening_trace() -> bool {
    static TRACE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("GKBENCH_OPENING_TRACE").is_some());
    *TRACE
}

// Index in the actual price sampler's circular grid, not a candidate key.
#[inline]
pub(crate) fn price_grid_slot(n: usize, offset: u32, attempts: usize, ordinal: usize) -> usize {
    (offset as usize % n + ordinal * n / attempts) % n
}

/// Outcome of comparing the command actually completed on the wire against
/// the issued command. Inferred answers never become explicit wire history.
pub(crate) enum CommandReceipt {
    Unmatched,
    Confirmed,
    Implicit { prompts: usize },
}

#[derive(Clone, Default)]
pub struct SeedTracker {
    pub online_hosted: bool,
    pub initialized: bool,
    pub failed: bool,
    pub lock_turn: Option<i32>,
    pub locked_seed: Option<u32>,
    pub locked_burn: Option<u8>,
    pub locked_engine: Option<Engine>,
    template: Option<Engine>,
    scan_state: Option<Turn1ScanState>,
    // Public hand + deck exceeds the raw loadout: raw draw-stream evidence cannot authorize a lock.
    expanded_opening: bool,
    // Shared with the price-only draw index; the exhaustive scan owns its own reference.
    topup: Option<Arc<opening::Topup>>,
    // Static opening metadata for the proven draw filter and proposal index.
    deck_len: usize,
    draw_cnt: usize,
    id_map: HashMap<String, u16>,
    deck_id_idx: Vec<u16>,
    is_init_flags: Vec<u8>,
    has_any_init: bool,
    prev_obs_hold_faces: Vec<(String, i32)>,
    candidates: Vec<(u32, u8)>,
    history: Vec<HistoryStep>,
    replay_screens: Vec<ReplayScreen>,
    replay_cursor: usize,
    replay_hits: Vec<(u32, u8)>,
    replay_pass_screens: usize,
    replay_fresh_start: usize,
    // Proposals never replace the exhaustive bank or advance its cursor.
    price_seeds: Vec<(u32, u8)>,
    deal_index: Option<deal_index::DealIndex>,
    pub(crate) pending_action: Option<RecordedCommand>,
    locked_missing_prompt: Option<String>,
    pub scan_ms: f64,
}

impl SeedTracker {
    pub fn is_locked(&self) -> bool {
        self.locked_engine.is_some()
    }

    pub(crate) fn waiting_for_select(&self) -> bool {
        self.locked_missing_prompt.is_some()
    }

    pub(crate) fn online_auto_deck_hold(&self) -> Option<usize> {
        (self.online_hosted && self.deck_len > 0).then_some(self.deck_len)
    }

    pub(crate) fn sync_public_gauges(&mut self, public: &Engine, hosted_clock: bool) -> bool {
        self.locked_engine.as_mut().is_some_and(|e| correct_public_gauges(e, public, hosted_clock))
    }

    pub fn candidate_count(&self) -> usize {
        if self.locked_engine.is_some() {
            1
        } else {
            self.candidates.len()
        }
    }

    pub(crate) fn certified_screen(&self, obs: &Value) -> bool {
        !self.failed && self.pending_action.is_none() && !self.replay_screens.is_empty()
            && self.locked_seed.zip(self.locked_burn).is_some()
            && self.locked_engine.as_ref().is_some_and(|board|
                ReplayScreen::read(obs).is_some_and(|screen| screen.matches(board)))
    }

    /// A bounded sample of *already discovered* hypotheses, including when the opening
    /// scan is incomplete. Validate each against the public state after our own history.
    /// An incomplete bank is merely a proposal distribution, never evidence of a lock.
    pub(crate) fn public_worlds(&mut self, base: &Engine, count: usize, offset: u32, until: Instant) -> Vec<Engine> {
        let n = self.candidates.len();
        if self.failed || n == 0 || self.replay_screens.last().is_none_or(|s| s.turn != base.turn) { return Vec::new(); }
        let indexed = n > LARGE_REPLAY_BANK && (base.turn >= 2 || self.expanded_opening);
        let now = Instant::now();
        let narrow = if indexed {
            deal_index::DealIndex::update(self, now + until.saturating_duration_since(now) / 2)
        } else { Vec::new() };
        let mut seeds = Vec::with_capacity(count.min(n));
        let mut worlds = Vec::with_capacity(count.min(n));
        let mut opening = if n > OPENING_PASS_LIMIT && self.history.is_empty() {
            let check = SimScreenCheck::from_screen(&self.replay_screens[0]);
            self.template.as_ref().and_then(|tpl| {
                engine_core::sim::SimCore::try_from_engine_with(
                    tpl, engine_core::sim::NoopObserver, engine_core::sim::ExplicitQueueSelect::default()
                ).ok().map(|sim| (sim.clone(), sim, check))
            })
        } else { None };
        let mut sample = |bank: &[(u32, u8)]| {
            // A support upgrade on the first hand can leave only a tiny
            // fraction of the schedule/face matches. Spend the sample slice
            // on cheap rejections and keep the full verifier for positives.
            let attempts = bank.len().min(count * if opening.is_some() { 512 } else { 4 });
            for i in 0..attempts {
                if worlds.len() == count || Instant::now() >= until { break; }
                let ordinal = if attempts == count * 512 {
                    (i % count) * 512 + i / count
                } else { i };
                let key = bank[price_grid_slot(bank.len(), offset, attempts, ordinal)];
                if seeds.contains(&key) { continue; }
                if let Some((root, work, check)) = opening.as_mut() {
                    work.reset_state_from(root);
                    let mut rng = key.0.max(1);
                    for _ in 0..key.1 { advance(&mut rng); }
                    work.shuffle_deck_with_rng(rng);
                    if work.fire_opening_audition_entry().is_err() || !check.matches(work) { continue; }
                }
                if let Ok(e) = self.replay_public_checked(key.0, key.1, Some(until)) {
                    seeds.push(key);
                    worlds.push(e);
                }
            }
            worlds.len() == count || Instant::now() >= until
        };
        let fresh = self.replay_fresh_start.min(self.replay_hits.len());
        let mut done = sample(&self.replay_hits[fresh..]);
        if !done && indexed {
            done = sample(&self.price_seeds);
            if !done {
                done = sample(&narrow);
                if !done {
                    if let Some(index) = &self.deal_index { done = sample(index.hits()); }
                }
            }
        }
        if !done && !sample(&self.replay_hits[..fresh]) { sample(&self.candidates); }
        self.price_seeds = seeds;
        worlds
    }

    fn retire_replay(&mut self) {
        self.failed = true;
        self.locked_engine = None;
        self.locked_seed = None;
        self.locked_burn = None;
        self.lock_turn = None;
        self.candidates.clear();
        self.replay_hits.clear();
    }

    /// Settle the preceding wire command, then authenticate the next non-Select screen.
    /// `issued` is used only to compare receipts, never to pick a hidden answer.
    pub(crate) fn sync_obs(
        &mut self,
        idx: &BenchMasterIndex,
        obs: &Value,
        loadout: &Value,
        deadline: Instant,
        issued: Option<RecordedCommand>,
    ) -> CommandReceipt {
        if self.failed { return CommandReceipt::Unmatched; }
        let hold = extract_pool_faces(obs, "hold");
        let mut receipt = CommandReceipt::Unmatched;
        if let Some(RecordedCommand { action, selects }) = self.pending_action.take() {
            let revealed_hold = if selects.is_empty() {
                diff_added_faces(&self.prev_obs_hold_faces, &hold)
            } else { Vec::new() };
            let direct_hand_hold = self.online_hosted && !self.is_locked() && action >= 0 && selects.is_empty()
                && self.replay_screens.last().and_then(|s| s.hand.get(action as usize))
                    .is_some_and(|face| HistoryStep::hand_hold_effect(&idx.master, face));
            let step = HistoryStep { action, selects, revealed_hold, direct_hand_hold };
            let expected = issued.filter(|c| c.action == action).map(|c| c.selects);
            if let Some(missing) = self.locked_missing_prompt.take() {
                // Even on a cache-only step a receipt must be checked before
                // following an issued command. This never funds fresh search.
                let now = Instant::now();
                let cap = now + SELECT_AUDIT_SLICE;
                let until = if deadline <= now && expected.is_some() { cap } else { deadline.min(cap) };
                let Some((board, result)) = self.resolve_implicit(&step, &missing, obs, expected, until) else {
                    self.retire_replay();
                    return CommandReceipt::Unmatched;
                };
                self.locked_engine = Some(board);
                receipt = result;
            } else if expected.as_ref() == Some(&step.selects) {
                receipt = CommandReceipt::Confirmed;
            }
            self.history.push(step);
        }
        self.prev_obs_hold_faces = hold;
        if !self.initialized {
            self.setup_turn1_scan(idx, obs, loadout);
            if self.failed { return CommandReceipt::Unmatched; }
        }
        self.sync_verified(obs, deadline);
        if self.is_locked() { receipt } else { CommandReceipt::Unmatched }
    }

    /// On SELECT_REQUIRED the locked board stays at the parent until all picks are known.
    pub fn record_action(&mut self, obs: &Value, action: &Value) {
        if self.failed { return; }
        let op = action.get(0).and_then(Value::as_str).unwrap_or("");
        if op == "select" {
            let Some(command) = self.pending_action.as_mut() else { self.retire_replay(); return; };
            let picks = action.get(1).and_then(Value::as_array).into_iter().flatten()
                .filter_map(|v| v.as_u64().map(|x| x as usize)).collect();
            command.selects.push(picks);
        } else {
            let code = if let Some(board) = &self.locked_engine {
                obs_action_to_engine_code(board, obs, action)
            } else if let Some(tpl) = &self.template {
                if op == "drink" {
                    action.get(1).and_then(Value::as_u64).and_then(|slot| {
                        replay_drink_slot(obs.get("drinks")?.as_array()?, slot as usize,
                            tpl.drinks.iter().enumerate().map(|(di, d)| {
                                let code = -2 - di as i32;
                                let spent = self.history.iter().filter(|s| s.action == code).count() as i32;
                                (d.id(), d.uses - spent)
                            }))
                    })
                } else { obs_action_to_engine_code(tpl, obs, action) }
            } else { None };
            let Some(action) = code else { self.retire_replay(); return; };
            self.pending_action = Some(RecordedCommand { action, selects: Vec::new() });
        }
        if let (Some(mut trial), Some(command)) = (self.locked_engine.clone(), &self.pending_action) {
            match trial.step_with_selects(command.action, command.selects.clone()) {
                Ok(()) => {
                    self.locked_engine = Some(trial);
                    self.locked_missing_prompt = None;
                }
                Err(msg) if msg.starts_with("SELECT_REQUIRED ") => self.locked_missing_prompt = Some(msg),
                Err(_) => self.retire_replay(),
            }
        }
    }
}

#[cfg(test)]
mod tests;
