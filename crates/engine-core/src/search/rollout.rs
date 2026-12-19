//! Sampling shared by open route search and the blind solver. A world vote
//! needs neither a route bank nor the ability to publish or import lines.
use super::*;
use crate::sim::{gnrpa_solve_fast_deadline, FastEngine};

pub(super) struct Rollout {
    pub(super) deadline: Instant,
    pub(super) prior: Option<(&'static prior::Model, f32)>,
    pub(super) zeal: Option<zeal::Timing>,
    pub(super) tempo: bool,
    pub(super) save_drinks: bool,
    pub(super) dates: Option<drink_timing::Timing>,
}

impl Rollout {
    #[inline]
    pub(super) fn bias(&self, b: &LiveSim, a: i32) -> f32 {
        let tempo = if self.tempo { drink_timing::tempo_bias(b, a) } else { 0.0 };
        let hold = if self.save_drinks && a < -1 {
            match b.limit_turn() - b.turn() {
                5.. => -3.0,
                ..=2 => 0.8,
                _ => 0.0,
            }
        } else {
            0.0
        };
        let stance = self.zeal.as_ref().map_or(0.0, |timing| timing.bias(b, a));
        stance + hold + (tempo + self.dates.as_ref().map_or(0.0, |d| d.bias(b, a)))
    }
}

/// Independent of where a world came from. In particular, a pre-lock vote
/// still uses the live Select driver when sampling from public DrawStrata.
#[derive(Clone, Copy)]
pub(super) enum WorldEvaluator {
    FastGnrpa { inner: usize },
    AnytimeVote { rounds: usize },
}

impl WorldEvaluator {
    pub(super) fn price(self, board: &FastEngine, deadline: Instant, seed: u32, actions: &[i32])
        -> (i32, i32, u64, u64)
    {
        if Instant::now() >= deadline { return (i32::MIN, -1, 0, 0); }
        match self {
            Self::FastGnrpa { inner } => gnrpa_solve_fast_deadline(board, deadline, 2, inner, seed, Some(actions))
                .map_or((i32::MIN, -1, 0, 0), |(rank, act, r, st)| (rank.score, act, r, st)),
            Self::AnytimeVote { rounds } => vote(board, deadline, seed, Some(actions), rounds),
        }
    }
}

/// Configuration for pricing a single hypothetical dealt exam world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WorldEvalConfig {
    /// Original 3-round NRPA vote using HIF `prior.tsv` scales `[1.15, 0.8, 1.45]`.
    LegacyV1,
    /// Unbiased + prior-assisted portfolio: always includes at least one
    /// `prior = None` (`tempo = true`) round so cards absent from `prior.tsv`
    /// are never systematically penalized against HIF-covered cards.
    Balanced {
        rounds: usize,
        prior_scale: f32,
        width: usize,
    },
}

/// Price one already-dealt hypothetical exam. Same bounded, Select-aware
/// portfolio as a short prelock vote, but without a forced opening move.
/// Unlike an anytime vote, a truncated work unit must not enter a paired mean.
pub fn evaluate_world(board: &FastEngine, seed: u32, deadline: Instant) -> R<Option<i32>> {
    evaluate_world_with(board, seed, deadline, WorldEvalConfig::LegacyV1)
}

/// Price one already-dealt hypothetical exam under an explicit [`WorldEvalConfig`].
pub fn evaluate_world_with(
    board: &FastEngine,
    seed: u32,
    deadline: Instant,
    cfg: WorldEvalConfig,
) -> R<Option<i32>> {
    if board.is_unsupported() || board.unmodeled_len() != 0 {
        return Err("unmodeled exam opening".into());
    }
    if Instant::now() >= deadline {
        return Ok(None);
    }
    if board.is_finished() {
        return Ok(Some(board.score_of()));
    }
    let _objective = ObjectiveGuard::enter(SearchObjective::MaxScore);
    let (score, _, _, _) = match cfg {
        WorldEvalConfig::LegacyV1 => vote(board, deadline, seed.max(1), None, 3),
        WorldEvalConfig::Balanced {
            rounds,
            prior_scale,
            width,
        } => vote_balanced(
            board,
            deadline,
            seed.max(1),
            rounds.max(1),
            prior_scale.max(0.0),
            width.max(2),
        ),
    };
    if Instant::now() >= deadline {
        Ok(None)
    } else if score == i32::MIN {
        Err("no complete terminal exam rollout".into())
    } else {
        Ok(Some(score))
    }
}

fn vote_balanced(
    board: &FastEngine,
    deadline: Instant,
    seed: u32,
    round_limit: usize,
    prior_scale: f32,
    width: usize,
) -> (i32, i32, u64, u64) {
    let root = board.clone_with_selector(live_selector(true));
    let mut arena = NrpaFastArena::new(&root, 2);
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let mut rank = LineRank::MIN;
    let mut action = -1;
    let mut rng = seed;
    let scales = [0.0, prior_scale, prior_scale * 0.6, prior_scale * 1.15];
    for round in 0..round_limit {
        if Instant::now() >= deadline {
            break;
        }
        let scale = scales[round % scales.len()];
        let rollout = Rollout {
            deadline,
            prior: (scale > 0.0).then(|| (&*prior::MODEL, scale)),
            zeal: zeal::Timing::new(&root, round),
            tempo: scale == 0.0,
            save_drinks: false,
            dates: None,
        };
        nrpa_portfolio_rec_fast::<true>(
            2, &root, &mut rng, &rollout, width, 1, 0.95, 1.0, None, &mut stats, &mut arena,
        );
        let line = &arena.level_bests[2];
        if line.rank > rank {
            rank = line.rank;
            action = line.first_action;
        }
    }
    (rank.score, action, stats.rollouts, stats.steps)
}

fn vote(board: &FastEngine, deadline: Instant, seed: u32, actions: Option<&[i32]>, round_limit: usize)
    -> (i32, i32, u64, u64)
{
    let root = board.clone_with_selector(live_selector(true));
    let mut arena = NrpaFastArena::new(&root, 2);
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let mut rank = LineRank::MIN;
    let mut action = -1;
    let mut rng = seed;
    for round in 0..round_limit {
        if Instant::now() >= deadline { break; }
        let scale = [1.15, 0.8, 1.45, 0.0][round % 4];
        let rollout = Rollout {
            deadline,
            prior: (scale > 0.0).then(|| (&*prior::MODEL, scale)),
            zeal: zeal::Timing::new(&root, round),
            tempo: scale == 0.0,
            save_drinks: false,
            dates: None,
        };
        let width = if round % 4 == 2 { 16 } else { 10 };
        nrpa_portfolio_rec_fast::<true>(
            2, &root, &mut rng, &rollout, width, 1, 0.95, 1.0, actions, &mut stats, &mut arena,
        );
        let line = &arena.level_bests[2];
        if line.rank > rank {
            rank = line.rank;
            action = line.first_action;
        }
    }
    (rank.score, action, stats.rollouts, stats.steps)
}
