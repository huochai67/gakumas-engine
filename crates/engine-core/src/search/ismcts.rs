//! Dual-Track Top-Two Fan-Budget Information-Set Search for blind-play (`sees=screen`).
//!
//! Strictly consumes ONLY public state (never touches RNG seed, `future_deck`, or
//! hidden deck ordering). Designed to simultaneously solve both failure modes of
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

use super::strata::DrawStrata;
use super::*;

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

/// Non-clairvoyant rollout driven strictly by `GKNet` (100% neutral across root actions).
fn nn_public_rollout(
    b: &mut Engine,
    policy: &PolicyMap,
    g: &NnGuidance<'_>,
    menu: &mut Vec<i32>,
    nn_ws: &mut crate::nn::PolicyWorkspace,
) -> (i32, u64) {
    let mut steps = 0u64;
    while !b.is_finished() && steps < 140 {
        let _ = legal_actions_into(b, menu);
        if menu.is_empty() {
            break;
        }
        let act = if menu.len() == 1 {
            menu[0]
        } else {
            let scores = g
                .net
                .action_scores(g.vocab, b, menu, g.val_weight, g.pol_weight, nn_ws);
            let ctx_fine = move_context::<false>(b);
            let mut best_i = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (i, &v) in scores.iter().enumerate() {
                let p_adj = if policy.is_empty() {
                    0.0
                } else {
                    0.03 * policy
                        .get(&move_key(b, menu[i], ctx_fine))
                        .copied()
                        .unwrap_or(0.0)
                };
                let s = v + p_adj;
                if s > best_s {
                    best_s = s;
                    best_i = i;
                }
            }
            menu[best_i]
        };
        if b.step(act).is_err() {
            break;
        }
        steps += 1;
        if b.select_fired {
            b.select_fired = false;
            LIVE_SELECT.with(|s| {
                if let Some(ctx) = s.borrow_mut().as_mut() {
                    ctx.recorded.clear();
                }
            });
        }
    }
    (b.score_of(), steps)
}

/// Stage 0: Exact Endgame DFS on deterministic boards and Belief-Expectimax on tiny-deck endings.
fn try_exact_endgame(
    base: &Engine,
    actions: &[i32],
    seed: u32,
    deadline: Instant,
    threads: usize,
) -> Option<(i32, Vec<f32>, u64, &'static str)> {
    let deck_len = base.pools.deck.len();
    let grave_len = base.pools.grave.len();
    let rem = (base.limit_turn - base.turn).max(0);

    // Small initial pools are only candidates: later discards, recovery and random
    // effects can still introduce uncertainty. The public DFS audits every transition.
    if deck_len <= 1 && grave_len == 0 && rem <= 2 {
        let (best, steps, proven) = endgame::solve_public(base, deadline, Some(actions), threads);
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
        let n_worlds = (threads * 2).clamp(12, 24);
        let mut strata = DrawStrata::new(deck_len);
        let mut rng = seed ^ 0x51a7_33c1;
        let worlds: Vec<Engine> = (0..n_worlds)
            .map(|_| strata.world(base, &mut rng))
            .collect();
        if deadline.saturating_duration_since(Instant::now()).as_millis() < 30 {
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
                                endgame::fixed_before(w, 12_000, sub_dl, Some(&[act]));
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
        if completed_worlds >= (n_worlds as u32 / 2).max(4)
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
fn bounded_world_map<T: Sync, R: Send>(
    worlds: &[T],
    workers: usize,
    run: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let workers = workers.max(1).min(worlds.len().max(1));
    if workers == 1 {
        return worlds.iter().map(run).collect();
    }
    std::thread::scope(|scope| {
        let run = &run;
        let mut handles = Vec::with_capacity(workers - 1);
        for worker in 1..workers {
            let chunk = &worlds[worker * worlds.len() / workers..(worker + 1) * worlds.len() / workers];
            handles.push(scope.spawn(move || chunk.iter().map(run).collect::<Vec<R>>()));
        }
        let mut results = Vec::with_capacity(worlds.len());
        results.extend(worlds[..worlds.len() / workers].iter().map(run));
        for handle in handles {
            results.append(&mut handle.join().unwrap());
        }
        results
    })
}

/// Core solver returning `(chosen_action, per_action_ln_values, metadata_cell)`.
fn solve_core(
    base: &Engine,
    legal: &[i32],
    seed: u32,
    budget_ms: u64,
    threads: usize,
    worlds: usize,
    nn: Option<&NnGuidance<'_>>,
) -> R<(i32, Vec<f32>, Cell)> {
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
        let sc_ln = (base.score_of().max(1) as f32).ln();
        return Ok((
            actions[0],
            vec![sc_ln],
            data!({
                "action": actions[0],
                "mode": "ismcts-forced",
                "earlyStop": true,
                "rollouts": 0,
                "steps": 0,
                "elapsedMs": start.elapsed().as_secs_f64() * 1000.0
            }),
        ));
    }

    let base_budget_ms = budget_ms.max(40);
    let workers = threads.clamp(1, 24);
    let rem_turns = (base.limit_turn - base.turn).max(0);

    // --- Stage 0: Exact Endgame / Belief-Expectimax ---
    let exact_dl = start + Duration::from_millis(base_budget_ms.min(600));
    if let Some((winner, vals, steps, mode_tag)) =
        try_exact_endgame(base, &actions, seed, exact_dl, workers)
    {
        return Ok((
            winner,
            vals,
            data!({
                "action": winner,
                "mode": mode_tag,
                "earlyStop": true,
                "rollouts": 0,
                "steps": steps as i64,
                "elapsedMs": start.elapsed().as_secs_f64() * 1000.0
            }),
        ));
    }

    // --- Optional Root NN Prior & Counterfactual Advantage (0.06–0.12 ms) ---
    let (nn_root_score, nn_top_idx): (Vec<f32>, Option<usize>) = if let Some(g) = nn {
        let mut root_clone = base.clone();
        let st = g.vocab.extract_state(&mut root_clone, Some(&actions));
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
    let mut rng = if seed == 0 { 0x9e37_79b9 } else { seed };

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
        let stage1_ms = ((base_budget_ms * 26) / 100).clamp(45, 115);
        let stage1_dl = start + Duration::from_millis(stage1_ms);
        let mut strata = DrawStrata::new(base.pools.deck.len());
        let s1_worlds: Vec<(Engine, u32)> = (0..w1)
            .map(|_| (strata.world(base, &mut rng), sample_u32(&mut rng)))
            .collect();

        let batches = w1.div_ceil(workers);
        let world_slice = stage1_dl.saturating_duration_since(Instant::now()) / batches as u32;
        let s1_res = bounded_world_map(&s1_worlds, workers, |(w, sd)| {
            let world_dl = (Instant::now() + world_slice).min(stage1_dl);
            search_world_gnrpa(w, *sd ^ 0x2468_ace0, world_dl, 2, 14, Some(&actions))
        });

        let mut votes = vec![0u32; na];
        let mut sum_ln = vec![0.0f64; na];
        for (line, st) in s1_res {
            total_rollouts += st.rollouts;
            total_steps += st.steps;
            if line.rank.score > i32::MIN {
                if let Some(ai) = actions.iter().position(|&a| a == line.first_action) {
                    votes[ai] += 1;
                    sum_ln[ai] += (line.rank.score.max(1) as f64).ln();
                }
            }
        }

        let total_v: u32 = votes.iter().sum();
        stage1_votes = (0..na)
            .map(|i| {
                let m = if votes[i] > 0 {
                    sum_ln[i] / votes[i] as f64
                } else {
                    0.0
                };
                (i, votes[i], m)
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
            && ((top1_share >= 0.88 && nn_agrees) || top1_share >= 0.95);
        if unanimous {
            let vals: Vec<f32> = (0..na)
                .map(|i| {
                    if votes[i] > 0 {
                        (sum_ln[i] / votes[i] as f64) as f32
                    } else {
                        (stage1_votes[0].2 - 0.5) as f32
                    }
                })
                .collect();
            return Ok((
                actions[top1_i],
                vals,
                data!({
                    "action": actions[top1_i],
                    "mode": if nn.is_some() { "ismcts-early-nn" } else { "ismcts-early" },
                    "earlyStop": true,
                    "rollouts": total_rollouts as i64,
                    "steps": total_steps as i64,
                    "topShare": top1_share,
                    "elapsedMs": start.elapsed().as_secs_f64() * 1000.0
                }),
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
    let elapsed_s1 = start.elapsed().as_millis() as u64;
    let rem_base = base_budget_ms.saturating_sub(elapsed_s1).max(40);
    let stage2_ms = (((rem_base as f64) * contention_mult).round() as u64).clamp(60, 1800);
    let stage2_dl = Instant::now() + Duration::from_millis(stage2_ms);

    let nf = finalists_idx.len();
    let finalists: Vec<i32> = finalists_idx.iter().map(|&i| actions[i]).collect();

    // Fresh disjoint DrawStrata worlds so Stage-1 selection has zero upward bias.
    let nw = if worlds > 0 {
        worlds.clamp(8, 32)
    } else if nf <= 2 {
        if stage2_ms >= 350 { 24 } else { 16 }
    } else if nf == 3 {
        if stage2_ms >= 400 { 16 } else { 12 }
    } else {
        12
    };
    let mut strata2 = DrawStrata::new(base.pools.deck.len());
    let s2_worlds: Vec<(Engine, u32)> = (0..nw)
        .map(|_| (strata2.world(base, &mut rng), sample_u32(&mut rng)))
        .collect();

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
    let jobs: Vec<(usize, usize)> = (0..nw)
        .flat_map(|wi| (0..nf).map(move |fi| (wi, fi)))
        .collect();
    let t_count = workers.min(n_jobs).max(1);
    let batches = n_jobs.div_ceil(t_count) as u64;
    let per_job_ms = (track1_ms / batches.max(1)).clamp(18, 500);

    let next_job = std::sync::atomic::AtomicUsize::new(0);
    let t1_res: Vec<Vec<(usize, usize, i32, u64, u64)>> = std::thread::scope(|scope| {
        let mut hs = Vec::with_capacity(t_count);
        for _ in 0..t_count {
            let jobs_ref = &jobs;
            let worlds_ref = &s2_worlds;
            let fin_ref = &finalists;
            let next_ref = &next_job;
            hs.push(scope.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let ji = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if ji >= jobs_ref.len() {
                        break;
                    }
                    let now = Instant::now();
                    if now >= track1_dl {
                        break;
                    }
                    let (wi, fi) = jobs_ref[ji];
                    let (w, wseed) = &worlds_ref[wi];
                    let act = fin_ref[fi];
                    let j_dl = (now + Duration::from_millis(per_job_ms)).min(track1_dl);
                    let (sc, r, s) = if rem_turns == 0 {
                        let (line, st, proven) = endgame::fixed_before(w, 20_000, j_dl, Some(&[act]));
                        if proven && line.rank.score > i32::MIN {
                            (line.rank.score, 1, st)
                        } else {
                            let (gline, gst) =
                                search_world_gnrpa(w, *wseed ^ 0x55aa_33cc, j_dl, 2, 16, Some(&[act]));
                            (gline.rank.score.max(line.rank.score), gst.rollouts, gst.steps + st)
                        }
                    } else {
                        let (gline, gst) =
                            search_world_gnrpa(w, *wseed ^ 0x55aa_33cc, j_dl, 2, 16, Some(&[act]));
                        (gline.rank.score, gst.rollouts, gst.steps)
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
    for row in &deep_grid {
        if row.iter().all(Option::is_some) {
            deep_paired_n += 1;
            let mut r_ln = Vec::with_capacity(nf);
            for (fi, sc) in row.iter().enumerate() {
                let v = (sc.unwrap().max(1) as f64).ln();
                deep_sum_ln[fi] += v;
                r_ln.push(v);
            }
            deep_paired_rows.push(r_ln);
        }
    }
    // Fallback to unpaired means if deadline cut off some rows.
    let mut deep_mean_ln = vec![0.0f64; nf];
    if deep_paired_n >= 4 {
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
        let empty_pol = PolicyMap::default();
        let t2_nw = nw.min(16);
        let t2_workers = workers.min(t2_nw).max(1);
        let chunk = t2_nw.div_ceil(t2_workers);
        let t2_res: Vec<(Vec<f64>, u32, u64, u64)> = std::thread::scope(|scope| {
            let mut hs = Vec::with_capacity(t2_workers);
            for wi_start in (0..t2_nw).step_by(chunk) {
                let wi_end = (wi_start + chunk).min(t2_nw);
                let slice = &s2_worlds[wi_start..wi_end];
                let fin_ref = &finalists;
                let pol_ref = &empty_pol;
                hs.push(scope.spawn(move || {
                    let mut sum_ln = vec![0.0f64; nf];
                    let mut paired_n = 0u32;
                    let mut rollouts = 0u64;
                    let mut steps = 0u64;
                    let mut menu = Vec::with_capacity(16);
                    let mut nn_ws = crate::nn::PolicyWorkspace::default();

                    for (w, wseed) in slice {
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
                            let mut b = w.clone();
                            b.select_live = true;
                            let mut r_rng = *wseed ^ 0x9e37_79b9;
                            let select_seed = sample_u32(&mut r_rng);
                            LIVE_SELECT.with_borrow_mut(|s| {
                                *s = Some(LiveSelectCtx::new(pol_ref, select_seed, None));
                            });
                            let _guard = LiveSelectGuard;
                            if b.step(act).is_err() {
                                ok = false;
                                break;
                            }
                            steps += 1;
                            let (sc, st) = if b.is_finished() {
                                (b.score_of(), 0)
                            } else {
                                nn_public_rollout(&mut b, pol_ref, g, &mut menu, &mut nn_ws)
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
        let m = w_deep * deep_mean_ln[fi] + w_pub * pub_mean_ln[fi] + nn_term;
        blended[fi] = m;
        if m > best_metric {
            best_metric = m;
            best_fi = fi;
        }
    }

    // Build per-action ln estimate vector across all `actions` (used by `GKDS0002` datagen).
    let floor_ln = blended
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        - 0.35;
    let mut per_action_ln = vec![floor_ln as f32; na];
    for &(i, v, m) in &stage1_votes {
        if v > 0 {
            per_action_ln[i] = m as f32;
        }
    }
    for fi in 0..nf {
        per_action_ln[finalists_idx[fi]] = blended[fi] as f32;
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
        chosen_act,
        per_action_ln,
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
    ))
}

/// Public entry point for `gkbench --mode ismcts`.
pub fn choose(
    base: &Engine,
    legal: &[i32],
    seed: u32,
    budget_ms: u64,
    threads: usize,
    worlds: usize,
    nn: Option<&NnGuidance<'_>>,
) -> R<Cell> {
    let (_, _, meta) = solve_core(base, legal, seed, budget_ms, threads, worlds, nn)?;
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
    let deadline = Instant::now() + Duration::from_millis(budget_ms.max(40));
    let nw = if na <= 4 { 10 } else { 8 };
    let mut strata = DrawStrata::new(base.pools.deck.len());
    let mut rng = if seed == 0 { 0x51a7_79b9 } else { seed };
    let worlds: Vec<(Engine, u32)> = (0..nw)
        .map(|_| (strata.world(base, &mut rng), sample_u32(&mut rng)))
        .collect();
    let rem_turns = (base.limit_turn - base.turn).max(0);
    let t_count = threads.clamp(1, 24).min(nw * na);
    let per_job_ms = (budget_ms / ((nw * na).div_ceil(t_count) as u64).max(1)).clamp(4, 40);

    // Parallel paired-world evaluation of ALL deduplicated legal actions.
    let mut sum_ln = vec![0.0f64; na];
    let mut cnt = vec![0u32; na];
    let mut nn_ws = crate::nn::PolicyWorkspace::default();
    let empty_pol = PolicyMap::default();
    let mut menu = Vec::with_capacity(16);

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
                let (line, _, _) = endgame::fixed_before(w, 8_000, j_dl, Some(&[act]));
                line.rank.score
            } else {
                let (line, _) = search_world_gnrpa(w, *wseed ^ 0x55aa_33cc, j_dl, 2, 10, Some(&[act]));
                line.rank.score
            };
            if deep_sc <= i32::MIN {
                ok = false;
                break;
            }
            let mut val_ln = (deep_sc.max(1) as f64).ln();
            if let Some(g) = nn.filter(|_| rem_turns >= 1) {
                let mut b = w.clone();
                b.select_live = true;
                let mut r_rng = *wseed ^ 0x9e37_79b9;
                let s_seed = sample_u32(&mut r_rng);
                LIVE_SELECT.with_borrow_mut(|s| {
                    *s = Some(LiveSelectCtx::new(&empty_pol, s_seed, None));
                });
                let _guard = LiveSelectGuard;
                if b.step(act).is_ok() {
                    let (nsc, _) = if b.is_finished() {
                        (b.score_of(), 0)
                    } else {
                        nn_public_rollout(&mut b, &empty_pol, g, &mut menu, &mut nn_ws)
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
            let (winner, vals, _, mode) = try_exact_endgame(
                &b, &actions, seed, Instant::now() + Duration::from_secs(5), threads,
            ).unwrap();
            assert_eq!(winner, -2, "the public multi-world value favors drawing");
            for (value, sum) in vals.iter().zip(sum_ln) {
                assert!((*value as f64 - sum / 12.0).abs() < 1e-5);
            }
            assert_eq!(mode, "ismcts-exact-belief");
        }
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
            let (winner, _, _, mode) = try_exact_endgame(
                &b, &[-1, -2], 7, Instant::now() + Duration::from_secs(5), threads,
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
            let results = bounded_world_map(&worlds, workers, |&world| {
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
        let res = choose(&b, &[0, 1, -1], 42, 160, 4, 8, None).unwrap();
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
        let res = choose(&b, &[-1, -2], 7, 150, 2, 8, None).unwrap();
        assert_eq!(n(&res["action"]), -2);
        assert_eq!(s(&res["mode"]), "ismcts-exact-det");
    }
}
