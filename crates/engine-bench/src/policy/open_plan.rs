//! Wire-facing rolling plan. Only the public command receipt can advance a cached
//! continuation; the solver never owns the episode's authenticated board.
use super::{next_world_seed, Decision, DecisionEvent, ObsTracker, PimcConfig};
use crate::seedlock::{locked_code_to_obs_action, public_root_codes, CommandReceipt};
use engine_core::search::{open::OpenDecisionSource, route, solve_ponder_route, solve_rolling_route, RecordedCommand, SolveOptions};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

#[derive(Clone, Default)]
pub(crate) struct OpenPlan {
    pub(crate) issued: Option<RecordedCommand>,
    pub(crate) commands: VecDeque<RecordedCommand>,
    pub(crate) commands_at_search: usize,
    score: i32,
    status: PlanStatus,
    searched_turn: Option<i32>,
    silent_prompts: usize,
    tentative: Option<PonderOffer>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PlanStatus {
    #[default]
    Active,
    // A background tie suppresses only other background jobs.
    PonderPaused,
    // Independent foreground searches agreed, but can still miss improvements.
    ForegroundPaused,
    Proven,
}

impl PlanStatus {
    fn can_replan(self) -> bool {
        matches!(self, Self::Active | Self::PonderPaused)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum PonderUpdate {
    None,
    Improved,
    Paused,
}

#[derive(Clone, Copy)]
pub(crate) struct PlanEvent {
    pub source: OpenDecisionSource,
    pub score: i32,
    pub status: PlanStatus,
    pub ponder: PonderUpdate,
}

impl PlanEvent {
    pub(crate) fn searched(self) -> bool {
        matches!(self.source, OpenDecisionSource::PlanSolve | OpenDecisionSource::PlanReplan)
    }

    fn meta(self, lock_turn: Option<i32>, rollouts: u64, repriced: bool, silent_prompts: usize) -> Value {
        let mut meta = json!({
            "mode": self.source.as_str(), "lockTurn": lock_turn, "planScore": self.score,
            "rollouts": rollouts, "routeRepriced": repriced, "provenOptimal": self.status == PlanStatus::Proven,
        });
        if self.status == PlanStatus::ForegroundPaused { meta["independentAgreement"] = true.into(); }
        match self.ponder {
            PonderUpdate::Improved => meta["ponderImproved"] = true.into(),
            PonderUpdate::Paused => meta["ponderPaused"] = true.into(),
            PonderUpdate::None => (),
        }
        if silent_prompts != 0 { meta["silentSuffixPrompts"] = silent_prompts.into(); }
        meta
    }
}

#[derive(Clone)]
enum PonderOffer {
    Improve(i32, Vec<RecordedCommand>),
    SamePrice,
}

#[cfg(test)]
#[test]
fn a_current_price_is_required_to_pause_replanning() {
    for status in [PlanStatus::ForegroundPaused, PlanStatus::PonderPaused, PlanStatus::Proven] {
        let mut plan = OpenPlan { status, searched_turn: Some(3), ..Default::default() };
        plan.confirm(CommandReceipt::Confirmed);
        assert!(plan.status == status);
        assert_eq!(plan.status.can_replan(), status == PlanStatus::PonderPaused);
        plan.confirm(CommandReceipt::Implicit { prompts: 1 });
        assert!(plan.status == PlanStatus::Active);
        assert!(plan.searched_turn.is_none());
        plan.status = status;
        plan.confirm(CommandReceipt::Unmatched);
        assert!(plan.status == PlanStatus::Active);
    }
}

impl OpenPlan {
    pub(crate) fn new(route: route::RouteResult, turn: i32, agreed: bool) -> Self {
        Self {
            commands_at_search: route.commands.len(),
            commands: route.commands.into(),
            score: route.score,
            status: if route.exhaustive { PlanStatus::Proven }
                else if agreed { PlanStatus::ForegroundPaused }
                else { PlanStatus::Active },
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

    pub(crate) fn offer(&mut self, quote: PonderQuote) {
        let PonderQuote { route, agreed } = quote;
        if route.commands.is_empty() { return; }
        if route.score > self.score {
            self.tentative = Some(PonderOffer::Improve(route.score, route.commands));
        } else if agreed && route.score == self.score && self.score > 0 {
            // Keep executing the incumbent on a tie, even if this search
            // reached its price with another sequence of actions.
            self.tentative = Some(PonderOffer::SamePrice);
        }
    }

    pub(crate) fn invalidate_price(&mut self) {
        self.tentative = None;
        self.status = PlanStatus::Active;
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
    pub(crate) fn decide_open(&mut self, obs: &Value, legal: &[Value], deadline: Instant,
        cfg: &PimcConfig, rng: &mut u32, start: Instant) -> Option<Decision> {
        let tracker = &self.seed_tracker;
        let board = tracker.locked_engine.as_ref()?;
        let hosted = tracker.online_auto_deck_hold();
        let plan = &mut self.open_plan;
        // A confirmed receipt and a legal first command are necessary but
        // insufficient. Replay again on the current authenticated board.
        let mut ponder = PonderUpdate::None;
        let offer = plan.tentative.take();
        let same_price = matches!(offer, Some(PonderOffer::SamePrice));
        if let Some(PonderOffer::Improve(score, commands)) = offer {
            if plan.status != PlanStatus::Proven && score > plan.score && tracker.certified_screen(obs)
                && commands.first().is_some_and(|c| locked_code_to_obs_action(board, c.action, obs, legal).is_some())
                && route::replay_route_score_before(board, &commands, hosted,
                    Instant::now() + Duration::from_millis(6)) == Some(score)
            {
                // Preserve searched_turn: a turn boundary still admits regular re-planning.
                plan.commands_at_search = commands.len();
                plan.commands = commands.into();
                plan.score = score;
                plan.status = PlanStatus::Active;
                ponder = PonderUpdate::Improved;
            }
        }
        let warm = plan.commands.front().is_some_and(|c| {
            locked_code_to_obs_action(board, c.action, obs, legal).is_some()
        });
        // A bounded replay can validate an existing line even after expiry.
        // It never grants a fresh slice or advances the public random tape.
        let available = deadline.saturating_duration_since(Instant::now()).as_millis() as u64;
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
        let reuse = warm && (cache_only || !plan.status.can_replan() || (same_turn && !challenge));
        // No change to foreground search eligibility. Only suppress future
        // pondering after the real screen and the remaining cached line agree.
        if same_price && reuse && plan.status == PlanStatus::Active
            && tracker.certified_screen(obs)
            && route::replay_route_score_before(board, plan.commands.make_contiguous(), hosted,
                Instant::now() + Duration::from_millis(6)) == Some(plan.score)
        {
            plan.status = PlanStatus::PonderPaused;
            ponder = PonderUpdate::Paused;
        }
        let silent_prompts = std::mem::take(&mut plan.silent_prompts);
        let (source, rollouts) = if reuse {
            (OpenDecisionSource::PlanCache, 0)
        } else {
            let codes = public_root_codes(board, obs, legal);
            if codes.is_empty() { return None; }
            let budget_ms = self.budget.open_slice(cfg, available, board.plan_type() == "Plan3",
                remaining, warm, challenge);
            let opts = SolveOptions {
                budget_ms, threads: cfg.threads, level: cfg.level, inner_iter: cfg.inner_iter,
                seed: next_world_seed(rng), ..SolveOptions::default()
            };
            let incumbent = if warm { std::mem::take(&mut plan.commands).into() } else { Vec::new() };
            let (route, paused) = solve_rolling_route(board, opts, &codes, incumbent, hosted, deadline)?;
            let rollouts = route.rollouts;
            *plan = OpenPlan::new(route, board.turn, paused);
            (if warm { OpenDecisionSource::PlanReplan } else { OpenDecisionSource::PlanSolve }, rollouts)
        };
        let command = plan.commands.pop_front()?;
        let action = locked_code_to_obs_action(board, command.action, obs, legal)?;
        plan.issued = Some(command);
        let event = PlanEvent { source, score: plan.score, status: plan.status, ponder };
        self.last_decision = DecisionEvent::Plan(event);
        let meta = event.meta(tracker.lock_turn, rollouts, repriced, silent_prompts);
        Some(Decision { action, meta, elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            rollouts, early_stop: !event.searched() })
    }
}

pub(crate) enum PonderRequest {
    Idle,
    Skipped,
    Run(PonderJob),
}

pub(crate) struct PonderQuote {
    pub route: route::RouteResult,
    pub agreed: bool,
}

/// Immutable predicted successor of a command already sent to the judge.
/// Its quote cannot be used until the next actual observation confirms it.
pub(crate) struct PonderJob {
    board: engine_core::Engine,
    incumbent: Vec<RecordedCommand>,
    opts: SolveOptions,
    hosted: usize,
}

impl PonderJob {
    pub(crate) fn run(self) -> Option<PonderQuote> {
        let mut actions: Vec<i32> = (0..self.board.pools.hand.len() as i32).collect();
        actions.push(-1);
        actions.extend((0..self.board.drinks.len() as i32).map(|i| -2 - i));
        solve_ponder_route(&self.board, self.opts, &actions, self.incumbent, Some(self.hosted))
            .map(|(route, agreed)| PonderQuote { route, agreed })
    }
}

impl ObsTracker {
    fn ponder_candidate(&self, ms: u64) -> Option<(&engine_core::Engine, usize)> {
        let plan = &self.open_plan;
        let pending = self.seed_tracker.pending_action.as_ref()?;
        if ms < 10 || !plan.status.can_replan() || plan.commands.len() < 3 || self.public_guard.public_parent
            || plan.issued.as_ref()? != pending || !pending.selects.is_empty()
            || self.seed_tracker.failed || self.seed_tracker.waiting_for_select()
        {
            return None;
        }
        let board = self.seed_tracker.locked_engine.as_ref()?;
        if board.is_finished() || board.turn >= board.limit_turn { return None; }
        Some((board, self.seed_tracker.online_auto_deck_hold()?))
    }

    pub(crate) fn ponder_job(&self, cfg: &PimcConfig, ms: u64, seed: u32) -> PonderRequest {
        let Some((board, hosted)) = self.ponder_candidate(ms) else { return PonderRequest::Idle; };
        let plan = &self.open_plan;
        if plan.status == PlanStatus::PonderPaused { return PonderRequest::Skipped; }
        PonderRequest::Run(PonderJob {
            board: board.clone(),
            incumbent: plan.commands.iter().cloned().collect(),
            opts: SolveOptions {
                budget_ms: ms, threads: cfg.threads, level: cfg.level, inner_iter: cfg.inner_iter,
                seed, ..Default::default()
            },
            hosted,
        })
    }
}
