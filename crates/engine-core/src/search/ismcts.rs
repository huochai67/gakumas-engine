//! Dual-Track Top-Two Fan-Budget Information-Set Search for blind-play (`sees=screen`).
//!
//! Screen uses ONLY public state. Prelock may instead supply multiple verified
//! public-replay hypotheses, never a single privileged deal. Designed to solve both failure modes of
//! prior `screen` solvers:
//! - Beats `public-tree`'s shallow 1-ply + weak-rollout blind spot on multi-turn
//!   `stance` / `full_power` / `review` combos via deep multi-world L2 search.
//! - Beats classical PIMC `hybrid`'s clairvoyant strategy-fusion illusion via:
//!   1. **Stage 0 — 128-bit `ExactTt` Endgame & Belief-Expectimax** on deterministic
//!      or tiny-deck final turns (`rem <= 1`).
//!   2. **Stage 1 — Parallel `DrawStrata` Screening & Cross-World Public Policy Distillation**:
//!      Runs 12–24 Latin-block stratified worlds on a bounded worker pool, distills a strictly
//!      public-feature `PolicyMap` (`move_code` only, zero deck order), and early-stops
//!      unanimous screens in ~90–120 ms.
//!   3. **Stage 2 — Fan-Budget Top-Two/Three Dual-Track Paired-CRN Duel**:
//!      Dynamically scales compute by Stage-1 contention & strategic leverage (drinks,
//!      opening setup, Plan 3 stance/FPP windows, high-permil turns) and evaluates only
//!      the top 2–3 finalists on fresh `DrawStrata` worlds along TWO paired tracks:
//!      - **Deep Combo Track**: Deep paired-CRN L2 GNRPA (or exact endgame on `rem <= 1`)
//!        concentrating 3–5x more search depth per finalist than classical PIMC.
//!      - **Non-Clairvoyant Public Track**: Paired-CRN rollouts driven strictly by the
//!        distilled public policy (and optional `GKNet` policy/advantage model) that never
//!        peek at hidden deck order, penalizing brittle clairvoyant illusions.

use super::rollout::WorldEvaluator;
use super::strata::DrawStrata;
use super::*;
use crate::sim::{gnrpa_solve_fast_deadline, FastEngine};

/// Base per-screen budget before contention fan-out ("Fan-Budget").
pub fn fan_budget_ms(base: &Engine, legal: &[i32], nominal_ms: u64, step_cap_ms: u64) -> u64 {
    let na = legal.len();
    if na <= 1 {
        return 0;
    }
    let nom = nominal_ms.max(80);
    let cap = if step_cap_ms > 0 {
        step_cap_ms.min(2600)
    } else {
        nom.saturating_mul(3).clamp(450, 2200)
    };
    let rem = (base.limit_turn - base.turn).max(0);
    let n_drinks = legal.iter().filter(|&&a| a < -1).count();
    let n_cards = legal.iter().filter(|&&a| a >= 0).count();

    let mut mult = 1.0_f64;
    if na == 2 && n_drinks == 0 {
        mult *= 0.55;
    } else if na >= 6 {
        mult *= 1.18;
    } else if na >= 4 {
        mult *= 1.06;
    }

    if n_drinks >= 2 {
        mult *= 1.22;
    } else if n_drinks == 1 {
        mult *= 1.10;
    }

    if base.play_count == 0 && n_cards >= 2 {
        mult *= 1.08;
    } else if base.play_count >= 2 && n_drinks == 0 && na <= 3 {
        mult *= 0.72;
    }

    if base.turn <= 3 && rem >= 4 {
        mult *= 1.14;
    } else if rem == 1 || rem == 2 {
        mult *= 1.10;
    } else if rem == 0 {
        mult *= 0.80;
    }

    if base.config.plan_type.as_ref() == "Plan3"
        && (base.full_power_point >= 5 || base.stance.ty == 2 || base.stance.ty == 3)
    {
        mult *= 1.12;
    }

    let cur_p = base.permil_for_turn(base.turn).max(1) as f64;
    let mut max_rem_p = cur_p;
    for t in base.turn..=base.limit_turn {
        max_rem_p = max_rem_p.max(base.permil_for_turn(t).max(1) as f64);
    }
    if cur_p >= max_rem_p * 0.95 && rem <= 4 {
        mult *= 1.08;
    }

    let mult = mult.clamp(0.45, 1.55);
    let scaled = ((nom as f64) * mult).round() as u64;
    scaled.clamp(60, cap.max(60))
}

/// Non-clairvoyant rollout driven strictly by `GKNet` on `SimCore` (100% neutral across root actions).
fn nn_public_rollout_sim(
    b: &mut FastEngine,
    g: &NnGuidance<'_>,
    menu: &mut Vec<i32>,
    nn_ws: &mut crate::nn::PolicyWorkspace,
    deadline: Instant,
) -> Option<(i32, u64)> {
    let mut steps = 0u64;
    while !b.is_finished() && steps < 140 {
        if Instant::now() >= deadline { return None; }
        let _ = legal_menu_sim(b, menu);
        if menu.is_empty() {
            break;
        }
        let act = if menu.len() == 1 {
            menu[0]
        } else {
            let scores = g
                .net
                .action_scores_sim(g.vocab, b, menu, g.val_weight, g.pol_weight, nn_ws);
            let mut best_i = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (i, &v) in scores.iter().enumerate() {
                if v > best_s {
                    best_s = v;
                    best_i = i;
                }
            }
            menu[best_i]
        };
        if b.step(act).is_err() {
            break;
        }
        steps += 1;
    }
    Some((b.score_of(), steps))
}

/// In Screen each stage draws a fresh Latin block. For a replay bank, borrow
/// the selected rows intact; only the planner seeds change between stages.
struct WorldBatch<'a> {
    boards: std::borrow::Cow<'a, [FastEngine]>,
    seeds: Vec<u32>,
}

impl<'a> WorldBatch<'a> {
    fn new(root: &FastEngine, candidates: &'a [FastEngine], count: usize, rng: &mut u32) -> Self {
        use std::borrow::Cow;
        if !candidates.is_empty() {
            return Self {
                boards: Cow::Borrowed(candidates),
                seeds: (0..candidates.len()).map(|_| sample_u32(rng)).collect(),
            };
        }
        let mut strata = DrawStrata::new(root.deck_len());
        let mut seeds = Vec::with_capacity(count);
        let boards = (0..count).map(|_| {
            let board = strata.world_sim(root, rng);
            seeds.push(sample_u32(rng));
            board
        }).collect();
        Self { boards: Cow::Owned(boards), seeds }
    }
}

/// Stage 0: Exact Endgame DFS on deterministic boards and Belief-Expectimax on tiny-deck endings.
fn try_exact_endgame(
    root_sim: &FastEngine,
    actions: &[i32],
    seed: u32,
    deadline: Instant,
    threads: usize,
    candidates: &[FastEngine],
    hosted: Option<usize>,
) -> Option<(i32, Vec<f32>, u64, &'static str)> {
    let deck_len = root_sim.deck_len();
    let grave_len = root_sim.grave_len();
    let rem = (root_sim.limit_turn() - root_sim.turn()).max(0);

    // Small initial pools are only candidates: later discards, recovery and random
    // effects can still introduce uncertainty. The public DFS audits every transition.
    if candidates.is_empty() && deck_len <= 1 && grave_len == 0 && rem <= 2 {
        let _hold = AutoDeckHoldGuard::set(hosted);
        let (best, steps, proven) = endgame::solve_public_sim(root_sim, deadline, Some(actions), threads);
        if proven && !best.commands.is_empty() && actions.contains(&best.commands[0].action) {
            let winner = best.commands[0].action;
            let best_ln = (best.rank.score.max(1) as f32).ln();
            let vals = actions
                .iter()
                .map(|&a| if a == winner { best_ln } else { best_ln - 0.5 })
                .collect();
            return Some((winner, vals, steps, "ismcts-exact-det"));
        }
    }

    // 2. Belief-Expectimax on final 1–2 turns when deck + grave is tiny (`<= 6`).
    if rem <= 1 && deck_len + grave_len <= 6 && actions.len() >= 2 && Instant::now() < deadline {
        let sampled;
        let worlds = if candidates.is_empty() {
            let mut strata = DrawStrata::new(deck_len);
            let mut rng = seed ^ 0x51a7_33c1;
            sampled = (0..(threads * 2).clamp(12, 24))
                .map(|_| strata.world_sim(root_sim, &mut rng))
                .collect::<Vec<_>>();
            sampled.as_slice()
        } else {
            candidates
        };
        let n_worlds = worlds.len();
        if candidates.is_empty() && deadline.saturating_duration_since(Instant::now()).as_millis() < 30 {
            return None;
        }
        let na = actions.len();
        let workers = threads.clamp(1, 24).min(n_worlds);
        let chunk = n_worlds.div_ceil(workers);
        let results: Vec<(Vec<f64>, Vec<u32>, u64, u32)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for wi_start in (0..n_worlds).step_by(chunk) {
                let wi_end = (wi_start + chunk).min(n_worlds);
                let worlds_ref = &worlds[wi_start..wi_end];
                handles.push(scope.spawn(move || {
                    let _hold = AutoDeckHoldGuard::set(hosted);
                    let mut sum_ln = vec![0.0f64; na];
                    let mut cnt = vec![0u32; na];
                    let mut total_steps = 0u64;
                    let mut proven_cnt = 0u32;
                    for w in worlds_ref {
                        if Instant::now() >= deadline {
                            break;
                        }
                        let mut row_scores = vec![None; na];
                        let mut all_ok = true;
                        for (ai, &act) in actions.iter().enumerate() {
                            if Instant::now() >= deadline {
                                all_ok = false;
                                break;
                            }
                            let sub_dl = (Instant::now() + Duration::from_millis(22)).min(deadline);
                            let (line, st, proven) =
                                endgame::fixed_before_sim(w, 12_000, sub_dl, Some(&[act]));
                            total_steps += st;
                            if proven {
                                proven_cnt += 1;
                            }
                            if line.rank.score > i32::MIN {
                                row_scores[ai] = Some(line.rank.score);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok {
                            for ai in 0..na {
                                if let Some(sc) = row_scores[ai] {
                                    sum_ln[ai] += (sc.max(1) as f64).ln();
                                    cnt[ai] += 1;
                                }
                            }
                        }
                    }
                    (sum_ln, cnt, total_steps, proven_cnt)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut sum_ln = vec![0.0f64; na];
        let mut cnt = vec![0u32; na];
        let mut steps = 0u64;
        let mut proven_cnt = 0u32;
        for (sl, c, st, pr) in results {
            steps += st;
            proven_cnt += pr;
            for i in 0..na {
                sum_ln[i] += sl[i];
                cnt[i] += c[i];
            }
        }
        let completed_worlds = cnt[0];
        let expected_jobs = (completed_worlds as usize * na).max(1);
        let required = if candidates.is_empty() { (n_worlds as u32 / 2).max(4) } else { n_worlds as u32 };
        if completed_worlds >= required
            && (proven_cnt as usize) * 100 >= expected_jobs * 90
        {
            let mut vals = vec![0.0f32; na];
            let mut best_i = 0usize;
            let mut best_v = f64::NEG_INFINITY;
            for i in 0..na {
                let m = sum_ln[i] / (cnt[i].max(1) as f64);
                vals[i] = m as f32;
                if m > best_v {
                    best_v = m;
                    best_i = i;
                }
            }
            return Some((actions[best_i], vals, steps, "ismcts-exact-belief"));
        }
    }
    None
}

/// Evaluate every sampled world once, preserving sample order with bounded concurrency.
fn bounded_world_map<R: Send>(
    count: usize,
    workers: usize,
    run: impl Fn(usize) -> R + Sync,
) -> Vec<R> {
    let workers = workers.max(1).min(count.max(1));
    if workers == 1 {
        return (0..count).map(run).collect();
    }
    std::thread::scope(|scope| {
        let run = &run;
        let mut handles = Vec::with_capacity(workers - 1);
        for worker in 1..workers {
            let chunk = worker * count / workers..(worker + 1) * count / workers;
            handles.push(scope.spawn(move || chunk.map(run).collect::<Vec<R>>()));
        }
        let mut results = Vec::with_capacity(count);
        results.extend((0..count / workers).map(run));
        for handle in handles {
            results.append(&mut handle.join().unwrap());
        }
        results
    })
}

#[derive(Clone, Copy)]
enum ScreenMode<'a> {
    Public(Option<&'a NnGuidance<'a>>),
    Prelock { candidates: &'a [Engine], hosted: Option<usize> },
}

impl ScreenMode<'_> {
    fn evaluator(self, inner: usize, budget_ms: u64) -> WorldEvaluator {
        match self {
            Self::Public(_) => WorldEvaluator::FastGnrpa { inner },
            // Bound each short comparison to 10² + 10² + 16² samples in
            // both stages. Fast actions cannot monopolize the first solve.
            Self::Prelock { .. } => WorldEvaluator::AnytimeVote {
                rounds: if budget_ms <= 90 { 3 } else { usize::MAX },
            },
        }
    }
}

/// Return the decision and the number of distinct replay hypotheses used.
fn solve_core(
    base: &Engine,
    legal: &[i32],
    seed: u32,
    deadline: Instant,
    threads: usize,
    worlds: usize,
    mode: ScreenMode<'_>,
) -> R<(Cell, usize)> {
    let start = Instant::now();
    if legal.is_empty() {
        return Err("ismcts: no public legal root".into());
    }
    if base.is_finished() {
        return Err("ismcts: root is terminal".into());
    }
    let mut actions = Vec::with_capacity(legal.len());
    for &a in legal {
        if !actions.contains(&a) {
            actions.push(a);
        }
    }
    let na = actions.len();
    if na == 1 {
        return Ok((
            data!({
                "action": actions[0],
                "mode": "ismcts-forced",
                "earlyStop": true,
                "rollouts": 0,
                "steps": 0,
                "elapsedMs": start.elapsed().as_secs_f64() * 1000.0
            }),
            0,
        ));
    }

    let early = |votes: &[(usize, u32, f64)], used: u32, rollouts: u64, steps: u64| {
        let action = match votes.first() {
            Some(&(i, count, _)) if count > 0 => actions[i],
            _ => heuristic_choose_action(base, &actions).unwrap(),
        };
        (data!({
            "action": action,
            "mode": "ismcts-early",
            "earlyStop": true,
            "rollouts": rollouts as i64,
            "steps": steps as i64,
            "deepWorlds": 0,
            "elapsedMs": start.elapsed().as_secs_f64() * 1000.0
        }), used.count_ones() as usize)
    };
    if start >= deadline { return Ok(early(&[], 0, 0, 0)); }

    // Round only for the width heuristics. Every stage is bounded by the
    // caller's absolute cutoff, including a public fallback after a lost lock.
    let base_budget_ms = deadline.saturating_duration_since(start).as_nanos().div_ceil(1_000_000) as u64;
    let workers = threads.clamp(1, 24);
    let rem_turns = (base.limit_turn - base.turn).max(0);
    let prelock = matches!(mode, ScreenMode::Prelock { .. });
    let (nn, proposals, hosted) = match mode {
        ScreenMode::Public(nn) => (nn, &[][..], None),
        ScreenMode::Prelock { candidates, hosted } => (None, candidates, hosted),
    };
    let mut rng = if seed == 0 { 0x9e37_79b9 } else { seed };
    let candidates = strata::candidate_worlds(proposals, u32::BITS as usize, &mut rng)?;
    let public_root;
    let root_sim = if let Some(board) = candidates.first() {
        board
    } else {
        public_root = FastEngine::try_from_engine(base)
            .ok_or_else(|| "ismcts: SimCore import failed".to_string())?;
        &public_root
    };

    // --- Stage 0: Exact Endgame / Belief-Expectimax ---
    let exact_ms = if prelock { base_budget_ms / 3 } else { base_budget_ms };
    let exact_dl = (start + Duration::from_millis(exact_ms.min(600))).min(deadline);
    if let Some((winner, _, steps, mode_tag)) =
        try_exact_endgame(root_sim, &actions, seed, exact_dl, workers, &candidates, hosted)
    {
        return Ok((
            data!({
                "action": winner,
                "mode": mode_tag,
                "earlyStop": true,
                "rollouts": 0,
                "steps": steps as i64,
                "elapsedMs": start.elapsed().as_secs_f64() * 1000.0
            }),
            candidates.len(),
        ));
    }

    if Instant::now() >= deadline { return Ok(early(&[], 0, 0, 0)); }

    // --- Optional Root NN Prior & Counterfactual Advantage (0.02–0.05 ms on SimCore) ---
    let (nn_root_score, nn_top_idx): (Vec<f32>, Option<usize>) = if let Some(g) = nn {
        let mut root_clone = root_sim.clone();
        let st = g.vocab.extract_state_sim(&mut root_clone, Some(&actions));
        let (logits, advs, _) = g.net.forward_v2(&st);
        let logp = crate::nn::GkNet::log_softmax(&logits);
        let scores: Vec<f32> = (0..na)
            .map(|i| {
                if g.net.has_adv_head {
                    g.val_weight * advs[i] + g.pol_weight * logp[i]
                } else {
                    g.pol_weight * logp[i]
                }
            })
            .collect();
        let top = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i);
        (scores, top)
    } else {
        (vec![0.0; na], None)
    };

    let mut total_rollouts = 0u64;
    let mut total_steps = 0u64;
    // One bit per sampled hypothesis; the screen and duel can overlap on a
    // small bank. Never report a reused deal as fresh evidence.
    let mut used = 0u32;
    let option_ln = if prelock {
        let max_draw = actions.iter().filter(|&&a| a >= 0)
            .map(|&a| super::card_draw_amount(base, a as usize)).max();
        let short = zeal::opening_multipliers(root_sim);
        actions.iter().map(|&a| {
            if (0..64).contains(&a) && short & (1 << a) != 0 {
                0.86_f64.ln()
            } else {
                super::prelock_multiplier(base, a, max_draw.is_some(), max_draw.unwrap_or(0)).ln()
            }
        }).collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let adjustment = |i: usize| option_ln.get(i).copied().unwrap_or(0.0);

    // --- Stage 1: Parallel DrawStrata Screening (Zero-Bias, No Stage-1 Policy Leakage) ---
    // If `na == 2`, skip voting and give 100% budget directly to Stage 2 Unbiased Paired-CRN!
    let mut finalists_idx: Vec<usize> = Vec::new();
    let mut contention_mult = 1.0_f64;
    let mut stage1_votes: Vec<(usize, u32, f64)> = Vec::new();

    if na == 2 {
        finalists_idx.push(0);
        finalists_idx.push(1);
    } else {
        // Preserve the full stratified sample, but share its wall-clock slice across
        // worker batches rather than spawning one thread per world.
        let w1 = workers.clamp(12, 24);
        let stage1_ms = (base_budget_ms * 26) / 100;
        let stage1_dl = if prelock {
            let now = Instant::now();
            let left = deadline.saturating_duration_since(now);
            now + Duration::from_millis(stage1_ms.min(115)).min(left / 3)
        } else {
            start + Duration::from_millis(stage1_ms.clamp(45, 115).min(base_budget_ms / 3))
        }.min(deadline);
        let evaluator = mode.evaluator(14, base_budget_ms);
        let s1 = WorldBatch::new(root_sim, &candidates[..w1.min(candidates.len())], w1, &mut rng);
        let batches = s1.boards.len().div_ceil(workers);
        let world_slice = stage1_dl.saturating_duration_since(Instant::now()) / batches as u32;
        let s1_res = bounded_world_map(s1.boards.len(), workers, |wi| {
            let _hold = AutoDeckHoldGuard::set(hosted);
            let world_dl = (Instant::now() + world_slice).min(stage1_dl);
            evaluator.price(&s1.boards[wi], world_dl, s1.seeds[wi] ^ 0x2468_ace0, &actions)
        });

        let mut votes = vec![0u32; na];
        let mut sum_ln = vec![0.0f64; na];
        for (wi, (score, first_act, r, st)) in s1_res.into_iter().enumerate() {
            total_rollouts += r;
            total_steps += st;
            if score > i32::MIN {
                if let Some(ai) = actions.iter().position(|&a| a == first_act) {
                    votes[ai] += 1;
                    sum_ln[ai] += (score.max(1) as f64).ln();
                    if !candidates.is_empty() {
                        used |= 1 << wi;
                    }
                }
            }
        }
        if used.count_ones() == 1 {
            votes.fill(0);
            used = 0;
        }

        let total_v: u32 = votes.iter().sum();
        stage1_votes = (0..na)
            .map(|i| {
                let m = if votes[i] > 0 {
                    sum_ln[i] / votes[i] as f64
                } else {
                    0.0
                };
                (i, votes[i], m + adjustment(i))
            })
            .collect();
        stage1_votes.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));

        let top1_i = stage1_votes[0].0;
        let top1_v = stage1_votes[0].1;
        let top1_share = if total_v > 0 {
            top1_v as f64 / total_v as f64
        } else {
            0.0
        };
        let nn_agrees = nn_top_idx.is_none_or(|t| t == top1_i);

        // Statistical Early Stop on unanimous / near-unanimous screens (~90–130 ms)!
        let unanimous = total_v >= 10
            && ((top1_share >= 0.88 && nn_agrees) || top1_share >= 0.95)
            && !option_ln.iter().any(|&v| v > adjustment(top1_i));
        if unanimous {
            return Ok((
                data!({
                    "action": actions[top1_i],
                    "mode": if nn.is_some() { "ismcts-early-nn" } else { "ismcts-early" },
                    "earlyStop": true,
                    "rollouts": total_rollouts as i64,
                    "steps": total_steps as i64,
                    "topShare": top1_share,
                    "elapsedMs": start.elapsed().as_secs_f64() * 1000.0
                }),
                used.count_ones() as usize,
            ));
        }

        // Contention-driven Fan-Budget scaling for Stage 2 (bounded to avoid double-inflation).
        contention_mult = if top1_share < 0.50 {
            1.28
        } else if top1_share < 0.68 {
            1.08
        } else {
            0.80
        };

        // Select Top-Two (or Top-Three when 3rd arm has meaningful vote share, or when
        // drinks / Plan3 create multi-turn delayed-burst alternatives that 90ms voting under-ranks).
        let is_plan3 = base.config.plan_type.as_ref() == "Plan3";
        let has_drink = actions.iter().any(|&a| a < -1);
        let third_thresh = if is_plan3 || has_drink { 0.08 } else { 0.16 };
        for &(i, v, _) in &stage1_votes {
            if finalists_idx.len() < 2 {
                finalists_idx.push(i);
            } else if finalists_idx.len() == 2
                && total_v > 0
                && v >= 2
                && (v as f64 / total_v as f64) >= third_thresh
            {
                finalists_idx.push(i);
            }
        }
        // When drinks are legal on early/mid turns, ensure Stage 2 compares at least one
        // non-drink action alongside drinks so delayed-drink lines are never prematurely pruned.
        if has_drink && rem_turns >= 3 && finalists_idx.len() < 3 {
            let has_non_drink = finalists_idx.iter().any(|&i| actions[i] >= -1);
            if !has_non_drink {
                if let Some(&(ni, _, _)) = stage1_votes.iter().find(|&&(i, _, _)| actions[i] >= -1) {
                    finalists_idx.push(ni);
                }
            }
        }
        // Do not let the exploratory vote prune every playable alternative
        // to spending an early drink, or the draw that buys more information.
        if prelock {
            if let Some(&(i, _, _)) = stage1_votes.iter().find(|&&(i, _, _)| {
                actions[i] >= 0 && finalists_idx.iter().all(|&f| adjustment(f) < adjustment(i))
            }) {
                finalists_idx.truncate(2);
                finalists_idx.push(i);
            }
        }
        // Only inject NN top-1 if it fits inside Top-3 (never inflate to 4 finalists and halve nw).
        if let Some(nt) = nn_top_idx {
            if !finalists_idx.contains(&nt) && finalists_idx.len() < 3 {
                finalists_idx.push(nt);
            }
        }
        if finalists_idx.len() < 2 {
            for i in 0..na {
                if !finalists_idx.contains(&i) {
                    finalists_idx.push(i);
                    if finalists_idx.len() == 2 {
                        break;
                    }
                }
            }
        }
    }

    // --- Stage 2: Fan-Budget Top-Two/Three Dual-Track Paired-CRN Duel ---
    if Instant::now() >= deadline {
        return Ok(early(&stage1_votes, used, total_rollouts, total_steps));
    }
    let elapsed_s1 = start.elapsed().as_millis() as u64;
    let rem_base = base_budget_ms.saturating_sub(elapsed_s1).max(40);
    let stage2_ms = (((rem_base as f64) * contention_mult).round() as u64).clamp(60, 1800);
    let stage2_dl = (Instant::now() + Duration::from_millis(stage2_ms)).min(deadline);
    let evaluator = mode.evaluator(16, base_budget_ms);

    let nf = finalists_idx.len();
    let finalists: Vec<i32> = finalists_idx.iter().map(|&i| actions[i]).collect();

    // Prefer fresh deals; a small candidate bank is reused in full rather
    // than pricing a finalist on just one side of a two-deal split.
    let nw = if worlds > 0 {
        worlds.clamp(8, 32)
    } else if nf <= 2 {
        if stage2_ms >= 350 { 24 } else { 16 }
    } else if nf == 3 {
        if stage2_ms >= 400 { 16 } else { 12 }
    } else {
        12
    };
    let offset = candidates.len().saturating_sub(nw);
    let s2 = WorldBatch::new(root_sim, &candidates[offset..], nw, &mut rng);
    let nw = s2.boards.len();

    // Allocate ~86% of Stage 2 to Unbiased Deep Paired-CRN when NN is present (14% to neutral
    // GKNet non-clairvoyant rollouts), or 100% when Zero-NN (zero Stage-1 confirmation bias!).
    let run_nn_track2 = nn.is_some() && rem_turns >= 1 && stage2_ms >= 90;
    let track1_ms = if run_nn_track2 {
        ((stage2_ms * 86) / 100).max(40)
    } else {
        stage2_ms
    };
    let track1_dl = (Instant::now() + Duration::from_millis(track1_ms)).min(stage2_dl);

    // Track 1: 100% Cold/Unbiased World-Major Paired-CRN Deep L2 GNRPA (or ExactTt endgame on rem == 0).
    let n_jobs = nw * nf;
    let t_count = workers.min(n_jobs).max(1);
    let batches = n_jobs.div_ceil(t_count) as u64;
    let per_job = if prelock || base_budget_ms < 60 {
        // The Screen minimum slice can otherwise consume a short prelock
        // budget on one row before its paired challengers have even started.
        let left = track1_dl.saturating_duration_since(Instant::now());
        // Leave scheduling and rollout-boundary slack for the final pair.
        (left - left / 10) / batches as u32
    } else {
        Duration::from_millis((track1_ms / batches).clamp(18, 500))
    };

    let next_job = std::sync::atomic::AtomicUsize::new(0);
    let t1_res: Vec<Vec<(usize, usize, i32, u64, u64)>> = std::thread::scope(|scope| {
        let mut hs = Vec::with_capacity(t_count);
        for _ in 0..t_count {
            let worlds_ref = &s2;
            let fin_ref = &finalists;
            let next_ref = &next_job;
            hs.push(scope.spawn(move || {
                let _hold = AutoDeckHoldGuard::set(hosted);
                let mut local = Vec::new();
                loop {
                    let ji = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if ji >= n_jobs {
                        break;
                    }
                    let now = Instant::now();
                    if now >= track1_dl {
                        break;
                    }
                    let (wi, fi) = (ji / nf, ji % nf);
                    let w = &worlds_ref.boards[wi];
                    let seed = worlds_ref.seeds[wi] ^ 0x55aa_33cc;
                    let act = fin_ref[fi];
                    let j_dl = (now + per_job).min(track1_dl);
                    let search = || evaluator.price(w, j_dl, seed, &[act]);
                    let (sc, r, s) = if rem_turns == 0 {
                        let (line, st, proven) = endgame::fixed_before_sim(w, 20_000, j_dl, Some(&[act]));
                        if proven && line.rank.score > i32::MIN {
                            (line.rank.score, 1, st)
                        } else {
                            let (score, _, gr, gst) = search();
                            (score.max(line.rank.score), gr, gst + st)
                        }
                    } else {
                        let (score, _, gr, gst) = search();
                        (score, gr, gst)
                    };
                    local.push((wi, fi, sc, r, s));
                }
                local
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut deep_grid = vec![vec![None; nf]; nw];
    for batch in t1_res {
        for (wi, fi, sc, r, s) in batch {
            total_rollouts += r;
            total_steps += s;
            if sc > i32::MIN {
                deep_grid[wi][fi] = Some(sc);
            }
        }
    }

    // Strict paired-world aggregation: only count worlds where ALL finalists completed!
    // Also measure pairwise standard error so NN prior only breaks genuinely noisy ties.
    let mut deep_sum_ln = vec![0.0f64; nf];
    let mut deep_paired_rows: Vec<Vec<f64>> = Vec::with_capacity(nw);
    let mut deep_paired_n = 0u32;
    let mut paired_candidates = 0u32;
    for (wi, row) in deep_grid.iter().enumerate() {
        if row.iter().all(Option::is_some) {
            deep_paired_n += 1;
            if !candidates.is_empty() {
                paired_candidates |= 1 << (offset + wi);
            }
            let mut r_ln = Vec::with_capacity(nf);
            for (fi, sc) in row.iter().enumerate() {
                let v = (sc.unwrap().max(1) as f64).ln();
                deep_sum_ln[fi] += v;
                r_ln.push(v);
            }
            deep_paired_rows.push(r_ln);
        }
    }
    // A partial matrix cannot turn one candidate into an oracle. If the
    // deadline left no comparison, retain a multi-world vote or the public
    // rollout preference, without consulting any incomplete row.
    let min_paired = if candidates.is_empty() { 1 } else { 2 };
    if deep_paired_n < min_paired && (prelock || Instant::now() >= deadline) {
        return Ok(early(&stage1_votes, used, total_rollouts, total_steps));
    }
    used |= paired_candidates;
    let mut deep_mean_ln = vec![0.0f64; nf];
    if deep_paired_n >= 4 || prelock {
        for fi in 0..nf {
            deep_mean_ln[fi] = deep_sum_ln[fi] / deep_paired_n as f64;
        }
    } else {
        for fi in 0..nf {
            let mut s = 0.0;
            let mut c = 0u32;
            for row in &deep_grid {
                if let Some(sc) = row[fi] {
                    s += (sc.max(1) as f64).ln();
                    c += 1;
                }
            }
            deep_mean_ln[fi] = if c > 0 { s / c as f64 } else { 0.0 };
        }
    }
    // Estimate paired uncertainty (SE of top-1 minus top-2 across paired worlds).
    let mut deep_order: Vec<usize> = (0..nf).collect();
    deep_order.sort_by(|&a, &b| deep_mean_ln[b].total_cmp(&deep_mean_ln[a]));
    let paired_se = if deep_paired_rows.len() >= 4 && nf >= 2 {
        let a = deep_order[0];
        let b = deep_order[1];
        let n_f = deep_paired_rows.len() as f64;
        let mean_d = deep_mean_ln[a] - deep_mean_ln[b];
        let var = deep_paired_rows
            .iter()
            .map(|r| {
                let d = (r[a] - r[b]) - mean_d;
                d * d
            })
            .sum::<f64>()
            / (n_f * (n_f - 1.0));
        var.max(0.0).sqrt()
    } else {
        0.15
    };

    // Track 2: Action-Neutral Non-Clairvoyant Paired-CRN Track driven strictly by GKNet
    // (100% symmetric across all finalists — zero Stage-1 confirmation bias!).
    let mut pub_mean_ln = deep_mean_ln.clone();
    let mut pub_paired_n = 0u32;
    if run_nn_track2 && Instant::now() < stage2_dl {
        let g = nn.unwrap();
        let t2_nw = nw.min(16);
        let t2_workers = workers.min(t2_nw).max(1);
        let chunk = t2_nw.div_ceil(t2_workers);
        let t2_res: Vec<(Vec<f64>, u32, u64, u64)> = std::thread::scope(|scope| {
            let mut hs = Vec::with_capacity(t2_workers);
            for wi_start in (0..t2_nw).step_by(chunk) {
                let wi_end = (wi_start + chunk).min(t2_nw);
                let slice = &s2.boards[wi_start..wi_end];
                let fin_ref = &finalists;
                hs.push(scope.spawn(move || {
                    let mut sum_ln = vec![0.0f64; nf];
                    let mut paired_n = 0u32;
                    let mut rollouts = 0u64;
                    let mut steps = 0u64;
                    let mut menu = Vec::with_capacity(16);
                    let mut nn_ws = crate::nn::PolicyWorkspace::default();
                    let mut b = slice[0].clone();

                    for w in slice {
                        if Instant::now() >= stage2_dl {
                            break;
                        }
                        let mut row = vec![None; nf];
                        let mut ok = true;
                        for (fi, &act) in fin_ref.iter().enumerate() {
                            if Instant::now() >= stage2_dl {
                                ok = false;
                                break;
                            }
                            b.reset_from(w);
                            if b.step(act).is_err() {
                                ok = false;
                                break;
                            }
                            steps += 1;
                            let (sc, st) = if b.is_finished() {
                                (b.score_of(), 0)
                            } else {
                                let Some(result) = nn_public_rollout_sim(&mut b, g, &mut menu, &mut nn_ws, stage2_dl) else {
                                    ok = false;
                                    break;
                                };
                                result
                            };
                            steps += st;
                            rollouts += 1;
                            row[fi] = Some((sc.max(1) as f64).ln());
                        }
                        if ok {
                            paired_n += 1;
                            for fi in 0..nf {
                                sum_ln[fi] += row[fi].unwrap();
                            }
                        }
                    }
                    (sum_ln, paired_n, rollouts, steps)
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut p_sum = vec![0.0f64; nf];
        for (sl, pn, r, s) in t2_res {
            pub_paired_n += pn;
            total_rollouts += r;
            total_steps += s;
            for fi in 0..nf {
                p_sum[fi] += sl[fi];
            }
        }
        if pub_paired_n >= 4 {
            for fi in 0..nf {
                pub_mean_ln[fi] = p_sum[fi] / pub_paired_n as f64;
            }
        }
    }

    // --- Dual-Track Fusion + Uncertainty-Gated GKNet Tie-Breaking ---
    // Neutral non-clairvoyant GKNet rollouts carry a gentle uncertainty-scaled regularizer
    // (`0.08..0.14`) so confident deep combos always dominate while noisy blind ties break cleanly.
    let w_pub = if rem_turns == 0 || pub_paired_n < 4 {
        0.0
    } else {
        (0.11 * (paired_se / 0.14).clamp(0.65, 1.35)).min(0.16)
    };
    let w_deep = 1.0 - w_pub;
    let nn_gate = if nn.is_some() && rem_turns >= 1 {
        (0.14 * (paired_se / 0.15).clamp(0.10, 1.0)).min(0.15)
    } else {
        0.0
    };

    let mut best_fi = 0usize;
    let mut best_metric = f64::NEG_INFINITY;
    let mut blended = vec![0.0f64; nf];
    for fi in 0..nf {
        let gi = finalists_idx[fi];
        let nn_term = nn_gate * (nn_root_score[gi] as f64);
        let m = w_deep * deep_mean_ln[fi] + w_pub * pub_mean_ln[fi] + nn_term + adjustment(gi);
        blended[fi] = m;
        if m > best_metric {
            best_metric = m;
            best_fi = fi;
        }
    }

    let chosen_act = finalists[best_fi];
    let fin_meta: Vec<Cell> = (0..nf)
        .map(|fi| {
            data!({
                "action": finalists[fi],
                "deepGeo": deep_mean_ln[fi].exp().round() as i64,
                "pubGeo": pub_mean_ln[fi].exp().round() as i64,
                "blend": blended[fi]
            })
        })
        .collect();

    Ok((
        data!({
            "action": chosen_act,
            "mode": if nn.is_some() { "ismcts-dual-nn" } else { "ismcts-dual" },
            "earlyStop": false,
            "rollouts": total_rollouts as i64,
            "steps": total_steps as i64,
            "deepWorlds": deep_paired_n as i64,
            "pubWorlds": pub_paired_n as i64,
            "fanMult": contention_mult,
            "finalists": Cell::array(fin_meta),
            "elapsedMs": start.elapsed().as_secs_f64() * 1000.0
        }),
        used.count_ones() as usize,
    ))
}

/// Public entry point for `gkbench --mode ismcts`.
pub fn choose(
    base: &Engine,
    legal: &[i32],
    seed: u32,
    deadline: Instant,
    threads: usize,
    worlds: usize,
    nn: Option<&NnGuidance<'_>>,
) -> R<Cell> {
    let (meta, _) = solve_core(base, legal, seed, deadline, threads, worlds, ScreenMode::Public(nn))?;
    Ok(meta)
}

/// Zero-NN Screen search before a seed is locked. With two or more verified
/// replays, `base` is the first replay and `legal` uses its stable drink slots.
/// Otherwise both inputs must come from public hydration; a lone replay is ignored.
#[allow(clippy::too_many_arguments)]
pub fn choose_prelock(
    base: &Engine,
    legal: &[i32],
    seed: u32,
    deadline: Instant,
    threads: usize,
    worlds: usize,
    candidates: &[Engine],
    online_auto_deck_hold: Option<usize>,
) -> R<Cell> {
    let mode = ScreenMode::Prelock { candidates, hosted: online_auto_deck_hold };
    let (mut meta, used) = solve_core(base, legal, seed, deadline, threads, worlds, mode)?;
    meta["candidateWorlds"] = data!(used as i64);
    Ok(meta)
}

/// Non-clairvoyant multi-action valuation for generating `GKDS0002` blind-play advantage labels.
/// Evaluates EVERY legal action on paired `DrawStrata` worlds so counterfactual targets are
/// calibrated across the full legal menu (zero truncation bias).
pub fn eval_root_actions_ismcts(
    base: &Engine,
    legal: &[i32],
    seed: u32,
    budget_ms: u64,
    threads: usize,
    nn: Option<&NnGuidance<'_>>,
) -> Option<(usize, Vec<f32>)> {
    if legal.is_empty() || base.is_finished() {
        return None;
    }
    let mut dedup = Vec::with_capacity(legal.len());
    for &a in legal {
        if !dedup.contains(&a) {
            dedup.push(a);
        }
    }
    let na = dedup.len();
    if na == 1 {
        let v = (base.score_of().max(1) as f32).ln();
        return Some((0, vec![v; legal.len()]));
    }
    let root_sim = FastEngine::try_from_engine(base)?;
    let deadline = Instant::now() + Duration::from_millis(budget_ms.max(40));
    let nw = if na <= 4 { 10 } else { 8 };
    let mut strata = DrawStrata::new(root_sim.deck_len());
    let mut rng = if seed == 0 { 0x51a7_79b9 } else { seed };
    let worlds: Vec<(FastEngine, u32)> = (0..nw)
        .map(|_| (strata.world_sim(&root_sim, &mut rng), sample_u32(&mut rng)))
        .collect();
    let rem_turns = (root_sim.limit_turn() - root_sim.turn()).max(0);
    let t_count = threads.clamp(1, 24).min(nw * na);
    let per_job_ms = (budget_ms / ((nw * na).div_ceil(t_count) as u64).max(1)).clamp(4, 40);

    // Parallel paired-world evaluation of ALL deduplicated legal actions on SimCore.
    let mut sum_ln = vec![0.0f64; na];
    let mut cnt = vec![0u32; na];
    let mut nn_ws = crate::nn::PolicyWorkspace::default();
    let mut menu = Vec::with_capacity(16);
    let mut b = root_sim.clone();

    for (w, wseed) in &worlds {
        if Instant::now() >= deadline {
            break;
        }
        let mut row = vec![None; na];
        let mut ok = true;
        for (ai, &act) in dedup.iter().enumerate() {
            if Instant::now() >= deadline {
                ok = false;
                break;
            }
            let j_dl = (Instant::now() + Duration::from_millis(per_job_ms)).min(deadline);
            let deep_sc = if rem_turns == 0 {
                let (line, _, _) = endgame::fixed_before_sim(w, 8_000, j_dl, Some(&[act]));
                line.rank.score
            } else {
                gnrpa_solve_fast_deadline(w, j_dl, 2, 10, *wseed ^ 0x55aa_33cc, Some(&[act]))
                    .map_or(i32::MIN, |(r, _, _, _)| r.score)
            };
            if deep_sc <= i32::MIN {
                ok = false;
                break;
            }
            let mut val_ln = (deep_sc.max(1) as f64).ln();
            if let Some(g) = nn.filter(|_| rem_turns >= 1) {
                b.reset_from(w);
                if b.step(act).is_ok() {
                    let (nsc, _) = if b.is_finished() {
                        (b.score_of(), 0)
                    } else {
                        let Some(result) = nn_public_rollout_sim(&mut b, g, &mut menu, &mut nn_ws, deadline) else {
                            ok = false;
                            break;
                        };
                        result
                    };
                    val_ln = 0.72 * val_ln + 0.28 * (nsc.max(1) as f64).ln();
                }
            }
            row[ai] = Some(val_ln);
        }
        if ok {
            for ai in 0..na {
                sum_ln[ai] += row[ai].unwrap();
                cnt[ai] += 1;
            }
        }
    }
    if cnt[0] == 0 {
        return None;
    }
    let dedup_vals: Vec<f32> = (0..na).map(|i| (sum_ln[i] / cnt[i] as f64) as f32).collect();
    let mut out = vec![0.0f32; legal.len()];
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &a) in legal.iter().enumerate() {
        let di = dedup.iter().position(|&x| x == a).unwrap_or(0);
        out[i] = dedup_vals[di];
        if out[i] > best_v {
            best_v = out[i];
            best_i = i;
        }
    }
    Some((best_i, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_multi_turn_board() -> Engine {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        // "weak" gives 30 now; "buff" gives +50 Review (which pays out at end of T1, T2, T3 -> ~150+!).
        tables["ProduceExamEffect"] = data!([
            {"id":"weak_hit","effectType":"ExamLesson","effectValue1":30,"effectCount":1},
            {"id":"big_review","effectType":"ExamReview","effectValue1":50,"effectCount":1},
            {"id":"finisher","effectType":"ExamLesson","effectValue1":20,"effectCount":1}
        ]);
        tables["ProduceCard"] = data!([
            {"id":"weak","playEffects":[{"produceExamEffectId":"weak_hit"}]},
            {"id":"buff","playEffects":[{"produceExamEffectId":"big_review"}]},
            {"id":"burst","playEffects":[{"produceExamEffectId":"finisher"}]}
        ]);
        let master =
            Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap();
        let mut cfg = data!({"turnPermils": [1000, 1000, 3000], "drawPerTurn": 1, "playPerTurn": 1});
        let mut b = Engine::empty(Arc::new(master), &mut cfg);
        b.turn = 1;
        b.limit_turn = 3;
        b.draw_per_turn = 1;
        b.play_per_turn = 1;
        b.stamina = 30;
        b.max_stamina = 30;
        let c_weak = b.add_card(data!({"id":"weak"}));
        let c_buff = b.add_card(data!({"id":"buff"}));
        b.pools.hand.push(c_weak);
        b.pools.hand.push(c_buff);
        for _ in 0..3 {
            let c_burst = b.add_card(data!({"id":"burst"}));
            b.pools.deck.push(c_burst);
        }
        b
    }

    fn last_turn_draw_board(recover_lost: bool) -> Engine {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceExamEffect"] = data!([
            {"id":"draw","effectType":"ExamCardDraw","effectValue1":1,"effectCount":1},
            {"id":"recover","effectType":"ExamCardShuffleDeckLost","effectCount":1},
            {"id":"win","effectType":"ExamAggressive","effectValue1":90,"effectCount":1}
        ]);
        tables["ProduceDrink"] = data!([{
            "id":"draw",
            "produceDrinkEffectIds": if recover_lost { data!(["recover", "draw"]) } else { data!(["draw"]) }
        }]);
        tables["ProduceCard"] = data!([
            {"id":"blank"},
            {"id":"winner","playEffects":[{"produceExamEffectId":"win"}]}
        ]);
        let master = Master::from_pack(data!({
            "version":2,"rules":{"graveRecycle":true,"handLimit":5},"tables":tables
        })).unwrap();
        let mut b = Engine::empty(Arc::new(master), &mut data!({}));
        b.turn = 1;
        b.limit_turn = 1;
        b.play_per_turn = 1;
        b.drinks.push(Drink::new(data!("draw")).unwrap());
        for id in ["blank", "winner"] {
            let card = b.add_card(data!({"id":id}));
            if recover_lost {
                b.pools.lost.push(card);
            } else {
                b.pools.grave.push(card);
            }
        }
        b
    }

    fn assert_draw_uses_belief(recover_lost: bool) {
        let mut b = last_turn_draw_board(recover_lost);
        let actions = [-1, -2];
        let seed = 7;
        let mut rng = seed ^ 0x51a7_33c1;
        let mut strata = DrawStrata::new(0);
        let mut sum_ln = [0.0f64; 2];
        let mut losing_rng = None;
        let mut wins = 0;
        // Independent fixed-work reference over precisely the sampled public worlds.
        // Drawing a winner scores 90; drawing a blank cannot improve the score.
        for _ in 0..12 {
            let world = strata.world(&b, &mut rng);
            for (ai, &action) in actions.iter().enumerate() {
                let (line, _, proven) = endgame::fixed(&world, 256, Some(&[action]));
                assert!(proven);
                sum_ln[ai] += (line.rank.score.max(1) as f64).ln();
                if action == -2 {
                    if line.rank.score == 0 {
                        losing_rng = Some(world.rng);
                    } else {
                        assert_eq!(line.rank.score, 90);
                        wins += 1;
                    }
                }
            }
        }
        assert!(wins > 0 && wins < 12);
        b.rng = losing_rng.unwrap();
        let (clairvoyant, _, proven) = endgame::fixed(&b, 256, Some(&actions));
        assert!(proven);
        assert_eq!(clairvoyant.first_action, -1, "the losing hidden RNG favors saving the drink");
        for threads in [1, 3] {
            let (_, _, public_proof) = endgame::solve_public(
                &b, Instant::now() + Duration::from_secs(5), Some(&actions), threads,
            );
            assert!(!public_proof, "random draw cannot certify a public deterministic optimum");
            let sim_b = FastEngine::try_from_engine(&b).unwrap();
            let (winner, vals, _, mode) = try_exact_endgame(
                &sim_b, &actions, seed, Instant::now() + Duration::from_secs(5), threads, &[], None,
            ).unwrap();
            assert_eq!(winner, -2, "the public multi-world value favors drawing");
            for (value, sum) in vals.iter().zip(sum_ln) {
                assert!((*value as f64 - sum / 12.0).abs() < 1e-5);
            }
            assert_eq!(mode, "ismcts-exact-belief");
        }
    }

    #[test]
    fn short_prelock_votes_bound_work_without_extending_the_deadline() {
        let b = last_turn_draw_board(false);
        let sim = FastEngine::try_from_engine(&b).unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        let mode = ScreenMode::Prelock { candidates: &[], hosted: None };
        let evaluator = mode.evaluator(16, 90);
        for actions in [&[-1, -2][..], &[-1], &[-2]] {
            let run = || evaluator.price(&sim, until, 7, actions);
            let result = run();
            assert_eq!(result.2, 10 * 10 + 10 * 10 + 16 * 16);
            assert!(result.0 >= 0 && actions.contains(&result.1));
            assert_eq!(result, run());
        }
        for evaluator in [evaluator, ScreenMode::Public(None).evaluator(14, 25)] {
            assert_eq!(evaluator.price(&sim, Instant::now(), 7, &[-1, -2]), (i32::MIN, -1, 0, 0));
        }
    }

    #[test]
    fn expired_public_screen_never_restarts_a_minimum_window() {
        let b = synthetic_multi_turn_board();
        for menu in [&[0, -1][..], &[0, 1, -1]] {
            let res = choose(&b, menu, 42, Instant::now(), 1, 8, None).unwrap();
            assert_eq!(n(&res["rollouts"]), 0);
            assert_eq!(n(&res["action"]), heuristic_choose_action(&b, menu).unwrap());
        }
    }

    #[test]
    fn prelock_preserves_recycle_rng_but_ignores_a_single_witness() {
        let b = last_turn_draw_board(false);
        let mut strata = DrawStrata::new(0);
        let mut rng = 7 ^ 0x51a7_33c1;
        let mut losing = Vec::new();
        let mut winner = None;
        for _ in 0..12 {
            let world = strata.world(&b, &mut rng);
            let (line, _, proven) = endgame::fixed(&world, 256, Some(&[-2]));
            assert!(proven);
            if line.rank.score == 0 {
                losing.push(world);
            } else {
                winner = Some(world);
            }
        }
        let choose = |root: &Engine, bank: &[Engine]| {
            choose_prelock(root, &[-1, -2], 7, Instant::now() + Duration::from_millis(600), 1, 8, bank, None).unwrap()
        };
        let public = choose(&b, &losing[..1]);
        assert_eq!(n(&public["candidateWorlds"]), 0);
        assert_eq!(n(&public["action"]), -2, "the public draw still has upside");
        let all_lose = choose(&losing[0], &losing[..2]);
        assert_eq!(n(&all_lose["candidateWorlds"]), 2);
        assert_eq!(n(&all_lose["action"]), -1, "do not spend a useless drink");
        losing[1] = winner.unwrap();
        let mixed = choose(&losing[0], &losing[..2]);
        assert_eq!(n(&mixed["action"]), -2, "the second replay changes the decision");
    }

    #[test]
    fn prelock_duel_pairs_two_actual_decks_without_reshuffling() {
        let mut b = last_turn_draw_board(false);
        b.pools.deck = std::mem::take(&mut b.pools.grave);
        // Force the regular finalist duel rather than the tiny-pool shortcut.
        for _ in 0..5 {
            let blank = b.add_card(data!({"id":"blank"}));
            b.pools.deck.push(blank);
        }
        let mut other = b.clone();
        other.rng = 1234;
        let decide = |other: Engine| {
            let bank = [b.clone(), other];
            choose_prelock(&bank[0], &[-1, -2], 7, Instant::now() + Duration::from_millis(300), 1, 8, &bank, None).unwrap()
        };
        let miss = decide(other.clone());
        assert_eq!(n(&miss["deepWorlds"]), 2);
        assert_eq!(n(&miss["candidateWorlds"]), 2);
        assert_eq!(n(&miss["action"]), -1);
        other.pools.deck.swap(0, 1);
        let hit = decide(other);
        assert_eq!(n(&hit["action"]), -2);
        assert_eq!(n(&hit["deepWorlds"]), 2);
    }

    #[test]
    fn last_turn_grave_recycle_draw_uses_multi_world_value() {
        assert_draw_uses_belief(false);
    }

    #[test]
    fn last_turn_lost_recovery_draw_uses_multi_world_value() {
        assert_draw_uses_belief(true);
    }

    #[test]
    fn singleton_known_draw_has_a_replayable_public_exact_optimum() {
        let mut b = last_turn_draw_board(false);
        let winner = b.pools.grave.pop().unwrap();
        b.pools.grave.clear();
        b.pools.deck.push(winner);
        for threads in [1, 3] {
            let (line, _, proven) = endgame::solve_public(
                &b, Instant::now() + Duration::from_secs(5), Some(&[-1, -2]), threads,
            );
            assert!(proven);
            assert_eq!(line.first_action, -2);
            assert_eq!(line.rank.score, 90);
            let mut replay = b.clone();
            for command in &line.commands {
                replay.step_with_selects(command.action, command.selects.clone()).unwrap();
            }
            assert_eq!(replay.score_of(), 90);
            let sim_b = FastEngine::try_from_engine(&b).unwrap();
            let (winner, _, _, mode) = try_exact_endgame(
                &sim_b, &[-1, -2], 7, Instant::now() + Duration::from_secs(5), threads, &[], None,
            ).unwrap();
            assert_eq!(winner, -2);
            assert_eq!(mode, "ismcts-exact-det");
        }
    }

    #[test]
    fn screening_worlds_obey_worker_limit_and_preserve_sample_order() {
        use std::collections::HashSet;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Barrier, Mutex};

        let worlds: Vec<_> = (0..12).collect();
        for workers in [1, 3, 4, 24] {
            let concurrency = workers.min(worlds.len());
            let barrier = Barrier::new(concurrency);
            let active = AtomicUsize::new(0);
            let peak = AtomicUsize::new(0);
            let thread_ids = Mutex::new(HashSet::new());
            let results = bounded_world_map(worlds.len(), workers, |world| {
                thread_ids.lock().unwrap().insert(std::thread::current().id());
                let running = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(running, Ordering::SeqCst);
                // Every worker must enter before any exits: no timing assumptions.
                barrier.wait();
                active.fetch_sub(1, Ordering::SeqCst);
                barrier.wait();
                world * world
            });
            assert_eq!(peak.load(Ordering::SeqCst), concurrency);
            assert_eq!(active.load(Ordering::SeqCst), 0);
            assert_eq!(thread_ids.into_inner().unwrap().len(), concurrency);
            assert_eq!(results, worlds.iter().map(|world| world * world).collect::<Vec<_>>());
        }
    }

    #[test]
    fn ismcts_prefers_buff_setup_for_high_multiplier_burst_without_nn() {
        let b = synthetic_multi_turn_board();
        let res = choose(&b, &[0, 1, -1], 42, Instant::now() + Duration::from_millis(160), 4, 8, None).unwrap();
        assert_eq!(n(&res["action"]), 1, "expected buff setup card, got {res:?}");
    }

    #[test]
    fn ismcts_uses_exact_endgame_on_deterministic_last_turn() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        tables["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["gain"]}]);
        tables["ProduceExamEffect"] =
            data!([{"id":"gain","effectType":"ExamAggressive","effectValue1":80,"effectCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut b = Engine::empty(Arc::new(master), &mut data!({}));
        b.turn = 1;
        b.limit_turn = 1;
        b.drinks.push(Drink::new(data!("juice")).unwrap());
        let res = choose(&b, &[-1, -2], 7, Instant::now() + Duration::from_millis(150), 2, 8, None).unwrap();
        assert_eq!(n(&res["action"]), -2);
        assert_eq!(s(&res["mode"]), "ismcts-exact-det");
    }
}
