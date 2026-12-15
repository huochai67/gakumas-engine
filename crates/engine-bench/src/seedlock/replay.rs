//! Reproduce public command history on one candidate. An implicit choice
//! may be inferred only after its consequences have become observable.
use super::scan::{advance, next_rand};
use super::wire::{ReplayFace, ReplayScreen};
use super::{opening, CommandReceipt, SeedTracker, SELECT_AUDIT_SLICE};
use engine_core::{arr, Engine};
use serde_json::Value;
use std::collections::HashMap;
use std::time::Instant;

#[derive(Clone)]
pub(super) struct HistoryStep {
    pub(super) action: i32,
    pub(super) selects: Vec<Vec<usize>>,
    // A hand hold can be released at the next turn start before there is a
    // visible change in Hold. Classify the public play once, before scanning.
    pub(super) direct_hand_hold: bool,
    /// Cards newly observed in `obs.hold` immediately after an action that completed
    /// without emitting a `select` prompt (e.g. online auto-resolved Deck/DeckGrave holds).
    pub(super) revealed_hold: Vec<(String, i32)>,
}

impl HistoryStep {
    pub(super) fn hand_hold_effect(master: &engine_core::Master, face: &ReplayFace) -> bool {
        use engine_core::s;
        let row = master.card(&face.id, face.up);
        arr(&row["playEffects"]).iter().any(|play| {
            let effect = master.effect(s(&play["produceExamEffectId"]));
            s(&effect["movePositionType"]).rsplit('_').next() == Some("Hold")
                && s(&master.search(s(&effect["produceCardSearchId"]))["cardPositionType"])
                    .rsplit('_').next() == Some("Hand")
        })
    }

    // A reason to audit alternatives, never an answer. Another physical copy
    // or a later trigger could also explain the newly visible held face.
    pub(super) fn possible_silent_hand_hold(&self, before: &ReplayScreen) -> bool {
        // A temporary support upgrade may expire while this play ends the
        // turn. Match only the identity here. The full successor still has
        // to match the exact observed upgrade and modifiers.
        if self.direct_hand_hold { return true; }
        let [(id, _)] = self.revealed_hold.as_slice() else { return false };
        self.action >= 0 && self.selects.is_empty() && before.hand.iter().enumerate()
            .any(|(i, f)| i != self.action as usize && f.id.as_ref() == id)
    }
}

pub(super) fn extract_pool_faces(obs: &Value, key: &str) -> Vec<(String, i32)> {
    obs.get(key)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|c| {
                    let id = c.get("id").and_then(Value::as_str)?;
                    let up = c.get("u").and_then(Value::as_i64).unwrap_or(0) as i32;
                    Some((id.to_owned(), up))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Multiset difference `after - before`: cards newly added to a pool.
pub(super) fn diff_added_faces(before: &[(String, i32)], after: &[(String, i32)]) -> Vec<(String, i32)> {
    if after.len() <= before.len() {
        return Vec::new();
    }
    let mut rem: HashMap<(&str, i32), usize> = HashMap::new();
    for (id, up) in before {
        *rem.entry((id.as_str(), *up)).or_insert(0) += 1;
    }
    let mut added = Vec::new();
    for (id, up) in after {
        if let Some(cnt) = rem.get_mut(&(id.as_str(), *up)) {
            if *cnt > 0 {
                *cnt -= 1;
                continue;
            }
        }
        added.push((id.clone(), *up));
    }
    added
}

/// Match `revealed` target `(id, up)` cards against a `SELECT_REQUIRED` prompt's `candidates`.
pub(super) fn match_revealed_select_indices(prompt: &Value, revealed: &[(String, i32)]) -> Option<Vec<usize>> {
    let cands = prompt.get("candidates").and_then(Value::as_array)?;
    let min = prompt.get("min").and_then(Value::as_u64).unwrap_or(1) as usize;
    let max = prompt.get("max").and_then(Value::as_u64).unwrap_or(min as u64).max(min as u64) as usize;
    if revealed.is_empty() || max == 0 {
        return None;
    }
    let mut used = vec![false; cands.len()];
    let mut picks = Vec::new();
    for (want_id, want_up) in revealed {
        if picks.len() >= max {
            break;
        }
        // Prefer exact `(id, upgradeCount)` match; fallback to `id`-only match.
        let pos = cands
            .iter()
            .enumerate()
            .position(|(i, c)| {
                !used[i]
                    && c.get("id").and_then(Value::as_str) == Some(want_id.as_str())
                    && c.get("upgradeCount").and_then(Value::as_i64).unwrap_or(0) as i32 == *want_up
            })
            .or_else(|| {
                cands
                    .iter()
                    .enumerate()
                    .position(|(i, c)| !used[i] && c.get("id").and_then(Value::as_str) == Some(want_id.as_str()))
            });
        if let Some(idx) = pos {
            used[idx] = true;
            picks.push(idx);
        }
    }
    if picks.len() >= min && picks.len() <= max {
        Some(picks)
    } else {
        None
    }
}

/// A completed hosted command had either actual Select responses or none.
/// Without a response accept only forced answers and ranked transfers.
/// In bank verification newly observed hand transfers go through a separate audit.
pub(super) fn replay_step_resilient(eng: &mut Engine, step: &HistoryStep, hosted_deck_len: Option<usize>) -> bool {
    if let Some(n) = hosted_deck_len {
        return if step.selects.is_empty() {
            engine_core::search::replay_hosted_probe(eng, step.action, n).is_ok()
        } else {
            eng.step_with_selects(step.action, step.selects.clone()).is_ok()
        };
    }
    if step.revealed_hold.is_empty() {
        return eng.step_with_selects(step.action, step.selects.clone()).is_ok();
    }
    let orig = eng.clone();
    let mut sels = step.selects.clone();
    for _ in 0..2 {
        match eng.step_with_selects(step.action, sels.clone()) {
            Ok(()) => return true,
            Err(msg) => {
                let Some(json_str) = msg.strip_prefix("SELECT_REQUIRED ") else {
                    return false;
                };
                let Ok(prompt) = serde_json::from_str::<Value>(json_str) else {
                    return false;
                };
                let Some(picks) = match_revealed_select_indices(&prompt, &step.revealed_hold) else {
                    return false;
                };
                sels.push(picks);
                *eng = orig.clone();
            }
        }
    }
    eng.step_with_selects(step.action, sels).is_ok()
}


#[derive(Clone, Copy, Debug)]
pub(super) enum ReplayIssue {
    Rejected(&'static str),
    // Not a negative vote: at least one possible history remains unexamined
    // or more than one physical successor fits the same received screen.
    Unproven,
}

impl ReplayIssue {
    pub(super) fn reason(self) -> &'static str {
        match self { Self::Rejected(reason) => reason, Self::Unproven => "unresolved silent choice" }
    }
}

fn audit_one_select(parent: &Engine, action: i32, error: &str, screen: &ReplayScreen, limit: usize, deadline: Instant)
        -> Result<(Engine, usize), ReplayIssue> {
    use ReplayIssue::Unproven;
    if !parent.unsupported.is_empty() || Instant::now() >= deadline { return Err(Unproven); }
    let prompt: Value = serde_json::from_str(error.strip_prefix("SELECT_REQUIRED ").ok_or(Unproven)?).map_err(|_| Unproven)?;
    if prompt["ordinal"].as_u64() != Some(0) || prompt["min"].as_u64() != Some(1) || prompt["max"].as_u64() != Some(1) {
        return Err(Unproven);
    }
    let count = prompt["candidates"].as_array().ok_or(Unproven)?.len();
    if !(1..=limit).contains(&count) { return Err(Unproven); }
    let mut only = None;
    for i in 0..count {
        if Instant::now() >= deadline { return Err(Unproven); }
        let mut branch = parent.clone();
        branch.step_with_selects(action, vec![vec![i]]).map_err(|_| Unproven)?;
        if !branch.unsupported.is_empty() { return Err(Unproven); }
        if screen.matches(&branch) {
            if only.is_some() { return Err(Unproven); }
            only = Some((branch, i));
        }
    }
    if Instant::now() >= deadline { return Err(Unproven); }
    only.ok_or(ReplayIssue::Rejected("no matching Select"))
}

// This parent was already certified; its caller has no other key to eliminate.
fn resolve_past_select(parent: &Engine, action: i32, error: &str, obs: &Value, deadline: Instant) -> Option<(Engine, usize)> {
    if Instant::now() >= deadline || !parent.unsupported.is_empty() { return None; }
    audit_one_select(parent, action, error, &ReplayScreen::read(obs)?, 64, deadline).ok()
}


impl SeedTracker {
    #[cfg(test)]
    pub(super) fn replay_public(&self, seed: u32, burn: u8) -> Option<Engine> {
        self.replay_public_checked(seed, burn, None).ok()
    }

    // Action index and failure class only: the optional offline trace never emits
    // a candidate key or hidden queue, including when the whole bank disagrees.
    pub(super) fn replay_public_checked_into(
        &self,
        tpl: &Engine,
        board: &mut Engine,
        seed: u32,
        burn: u8,
        jump: Option<&opening::Jump>,
        deadline: Option<Instant>,
    ) -> Result<(), (usize, ReplayIssue)> {
        use ReplayIssue::{Rejected, Unproven};
        let (opening, after) = self.replay_screens.split_first().ok_or((0, Rejected("missing opening")))?;
        if after.len() != self.history.len() { return Err((after.len(), Rejected("history alignment"))); }
        board.reset_from(tpl);
        let mut rng = if let Some(j) = jump {
            j.state(seed.max(1))
        } else {
            let mut r = seed.max(1);
            for _ in 0..burn { advance(&mut r); }
            r
        };
        let n = board.pools.deck.len();
        for i in (1..n).rev() {
            let j = next_rand(&mut rng, (i + 1) as u32) as usize;
            board.pools.deck.swap(i, j);
        }
        board.rng = rng;
        board.fire_opening_audition_entry().map_err(|_| (0, Rejected("opening engine")))?;
        if !opening.matches(board) { return Err((0, Rejected("opening screen"))); }
        let hosted = self.online_auto_deck_hold();
        for (i, (step, screen)) in self.history.iter().zip(after).enumerate() {
            let before = &self.replay_screens[i];
            // Some hosted drinks silently tutor a card directly into the hand.
            // Audit the completed command, including all physical alternatives.
            let transfer = step.action < -1 && step.selects.is_empty() && screen.hand.len() > before.hand.len();
            if let Some(n) = hosted.filter(|_| transfer || step.possible_silent_hand_hold(before)) {
                let parent = board.clone();
                let result = if transfer {
                    // A forecast is never evidence for eliminating another seed.
                    board.step_with_selects(step.action, Vec::new())
                } else {
                    engine_core::search::replay_hosted_probe(board, step.action, n)
                };
                if let Err(error) = result {
                    let cap = Instant::now() + SELECT_AUDIT_SLICE;
                    let until = deadline.map_or(cap, |d| d.min(cap));
                    *board = audit_one_select(&parent, step.action, &error, screen, if transfer { 64 } else { 8 }, until)
                        .map_err(|e| (i + 1, e))?.0;
                    continue;
                }
                if !board.unsupported.is_empty() { return Err((i + 1, Unproven)); }
            } else if let Some(n) = hosted.filter(|_| step.selects.is_empty()) {
                if let Err(err) = engine_core::search::replay_hosted_probe(board, step.action, n) {
                    // An unclassified prompt (e.g. from a triggered effect)
                    // cannot eliminate a deal solely because it needs a choice.
                    let issue = if err.starts_with("SELECT_REQUIRED ") { Unproven } else { Rejected("command") };
                    return Err((i + 1, issue));
                }
            } else if !replay_step_resilient(board, step, hosted) {
                return Err((i + 1, Rejected("command/Select")));
            }
            if !screen.matches(board) { return Err((i + 1, Rejected("public screen"))); }
        }
        Ok(())
    }

    pub(super) fn replay_public_checked(&self, seed: u32, burn: u8, deadline: Option<Instant>) -> Result<Engine, (usize, ReplayIssue)> {
        let tpl = self.template.as_ref().ok_or((0, ReplayIssue::Rejected("missing template")))?;
        let mut board = tpl.clone();
        self.replay_public_checked_into(tpl, &mut board, seed, burn, None, deadline)?;
        Ok(board)
    }

    /// Consumes the tracker so a board reconstructed using *later* evidence
    /// cannot advance the live policy. Used only by offline replay diagnosis.
    pub(crate) fn diagnostic_root(mut self, prefix: usize, obs: &Value) -> Option<Engine> {
        if self.failed || !self.is_locked() || self.history.len() < prefix { return None; }
        let screen = ReplayScreen::read(obs)?;
        let board = if prefix == self.history.len() {
            self.locked_engine.take()?
        } else {
            self.history.truncate(prefix);
            self.replay_screens.truncate(prefix + 1);
            self.replay_public_checked(self.locked_seed?, self.locked_burn?, None).ok()?
        };
        screen.matches(&board).then_some(board)
    }


    pub(super) fn resolve_implicit(&self, step: &HistoryStep, missing: &str, obs: &Value,
        expected: Option<Vec<Vec<usize>>>, until: Instant) -> Option<(Engine, CommandReceipt)> {
        let parent = self.locked_engine.as_ref()?;
        let mut trial = parent.clone();
        let hosted = self.online_auto_deck_hold();
        let Some(n) = hosted.filter(|_| step.selects.is_empty()) else {
            return replay_step_resilient(&mut trial, step, hosted)
                .then_some((trial, CommandReceipt::Unmatched));
        };
        let single_index = expected.as_deref().and_then(|p| match p {
            [pick] => match pick.as_slice() { [i] => Some(*i), _ => None }, _ => None,
        });
        match engine_core::search::replay_hosted_command(&mut trial, step.action, n, expected) {
            Ok(facts) => {
                // The server's final tie break can differ on generated copies.
                // Reconstruct the already completed pick only when exactly one
                // physical branch matches the whole received screen. Retire
                // the old suffix even on a score tie.
                let ranked = facts.ranked_hold || facts.ranked_tutor;
                if ranked && !ReplayScreen::read(obs)?.matches(&trial) {
                    let (actual, _) = resolve_past_select(parent, step.action, missing, obs, until)?;
                    return Some((actual, CommandReceipt::Unmatched));
                }
                let receipt = if facts.matched_issued {
                    let extended = ranked || facts.prompts > 1;
                    CommandReceipt::Implicit { prompts: if extended { facts.prompts } else { 0 } }
                } else { CommandReceipt::Unmatched };
                Some((trial, receipt))
            }
            Err(_) => {
                let (board, index) = resolve_past_select(parent, step.action, missing, obs, until)?;
                let receipt = if single_index == Some(index) {
                    CommandReceipt::Implicit { prompts: 0 }
                } else { CommandReceipt::Unmatched };
                Some((board, receipt))
            }
        }
    }
}
