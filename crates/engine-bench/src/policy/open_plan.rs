//! Wire-facing rolling plan. Only the public command receipt can advance a cached
//! continuation; the solver never owns the episode's authenticated board.
use super::{next_world_seed, Decision, ObsTracker, PimcConfig};
use crate::seedlock::{locked_code_to_obs_action, public_root_codes, CommandReceipt};
use engine_core::search::{open::OpenDecisionSource, route, solve_open_route, RecordedCommand, SolveOptions};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

#[derive(Clone, Default)]
pub(crate) struct OpenPlan {
    pub(crate) issued: Option<RecordedCommand>,
    pub(crate) commands: VecDeque<RecordedCommand>,
    pub(crate) commands_at_search: usize,
    score: i32,
    proven: bool,
    searched_turn: Option<i32>,
    silent_prompts: usize,
}

impl OpenPlan {
    pub(crate) fn new(route: route::RouteResult, turn: i32) -> Self {
        Self {
            commands_at_search: route.commands.len(),
            commands: route.commands.into(),
            score: route.score,
            proven: route.exhaustive,
            searched_turn: Some(turn),
            ..Self::default()
        }
    }

    pub(crate) fn confirm(&mut self, receipt: CommandReceipt) {
        match receipt {
            CommandReceipt::Unmatched => *self = Self::default(),
            CommandReceipt::Confirmed => (),
            CommandReceipt::Implicit { prompts } => {
                self.silent_prompts = prompts;
                self.invalidate_price();
            }
        }
    }

    pub(crate) fn invalidate_price(&mut self) {
        self.proven = false;
        self.searched_turn = None;
    }

    pub(super) fn select(&mut self, pending: Option<&RecordedCommand>, legal: &[Value]) -> Option<Value> {
        if let (Some(sent), Some(issued)) = (pending, &self.issued) {
            if issued.action == sent.action && issued.selects.starts_with(&sent.selects) {
                if let Some(picks) = issued.selects.get(sent.selects.len()) {
                    let want = json!(["select", picks]);
                    if legal.contains(&want) { return Some(want); }
                }
            }
        }
        *self = Self::default();
        None
    }
}

impl ObsTracker {
    /// Reuse within a turn, re-optimize at turn boundaries and before early drinks.
    /// With no search allowance a corrected suffix must still pass a full replay.
    pub(crate) fn decide_open(&mut self, obs: &Value, legal: &[Value], available: u64,
        cfg: &PimcConfig, rng: &mut u32, start: Instant) -> Option<Decision> {
        let tracker = &self.seed_tracker;
        let board = tracker.locked_engine.as_ref()?;
        let hosted = tracker.online_auto_deck_hold();
        let plan = &mut self.open_plan;
        let warm = plan.commands.front().is_some_and(|c| {
            locked_code_to_obs_action(board, c.action, obs, legal).is_some()
        });
        let cache_only = available < 20 || legal.len() == 1;
        if cache_only && !warm { return None; }
        let mut repriced = false;
        if cache_only && plan.searched_turn.is_none() {
            if plan.commands_at_search <= plan.commands.len() || !tracker.certified_screen(obs) { return None; }
            let until = Instant::now() + Duration::from_millis(6);
            plan.score = route::replay_route_score_before(board, plan.commands.make_contiguous(), hosted, until)?;
            plan.searched_turn = Some(board.turn);
            repriced = true;
        }
        let same_turn = plan.searched_turn == Some(board.turn);
        let remaining = board.limit_turn - board.turn;
        let challenge = same_turn && remaining >= 4 && available >= 900
            && plan.commands.front().is_some_and(|cmd| cmd.action < -1);
        let reuse = warm && (cache_only || plan.proven || (same_turn && !challenge));
        let silent_prompts = std::mem::take(&mut plan.silent_prompts);
        let (source, rollouts) = if reuse {
            (OpenDecisionSource::PlanCache, 0)
        } else {
            let codes = public_root_codes(board, obs, legal);
            if codes.is_empty() { return None; }
            let budget_ms = self.budget.open_slice(cfg, available, tracker.online_hosted,
                board.turn, remaining, warm, challenge);
            let opts = SolveOptions {
                budget_ms, threads: cfg.threads, level: cfg.level, inner_iter: cfg.inner_iter,
                seed: next_world_seed(rng), ..SolveOptions::default()
            };
            let incumbent = if warm { std::mem::take(&mut plan.commands).into() } else { Vec::new() };
            let route = solve_open_route(board, opts, &codes, incumbent, hosted)?;
            let rollouts = route.rollouts;
            *plan = OpenPlan::new(route, board.turn);
            (if warm { OpenDecisionSource::PlanReplan } else { OpenDecisionSource::PlanSolve }, rollouts)
        };
        let command = plan.commands.pop_front()?;
        let action = locked_code_to_obs_action(board, command.action, obs, legal)?;
        plan.issued = Some(command);
        let mut meta = json!({
            "mode": source.as_str(), "lockTurn": tracker.lock_turn, "planScore": plan.score,
            "rollouts": rollouts, "routeRepriced": repriced, "provenOptimal": plan.proven,
        });
        if silent_prompts != 0 { meta["silentSuffixPrompts"] = silent_prompts.into(); }
        Some(Decision { action, meta, elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            rollouts, early_stop: reuse })
    }
}
