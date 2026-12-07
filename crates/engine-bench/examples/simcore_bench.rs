//! Standardized SimCore unification benchmark harness:
//! Measures:
//!   1. `FastState` size and active copy bytes
//!   2. 1T & 24T pure Rollout throughput (`Engine` vs `FastEngine`) on 6 HIF archetypes
//!   3. 1T & 24T GNRPA (500 ms avg) throughput (`FastEngine`)
//!   4. 16T Endgame exact DFS (`search::endgame_solve_board`) throughput
use engine_bench::{build_problem_engine, load_problems, BenchMasterIndex, BenchProblem};
use engine_core::sim::{gnrpa_solve_fast_engine, FastEngine, FastErr};
use engine_core::search::endgame_solve_board;
use engine_core::{Engine, Master};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[inline(always)]
fn xorshift64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

fn pick_six_archetypes(problems: &[BenchProblem]) -> Vec<(String, &BenchProblem)> {
    let mut picked: BTreeMap<String, &BenchProblem> = BTreeMap::new();
    for pass in 0..2 {
        for p in problems {
            if !p.core {
                continue;
            }
            let mech = p
                .raw
                .pointer("/scene/mechanic")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if mech.is_empty() || picked.contains_key(&mech) {
                continue;
            }
            if pass == 0 && p.stage != "hif.main2" {
                continue;
            }
            picked.insert(mech, p);
        }
    }
    picked.into_iter().collect()
}

/// Advance a board to a mid-game position (halfway through the exam) to match HIF 2nd-half benchmark.
fn advance_to_second_half(base: &Engine) -> Engine {
    let mut b = base.clone();
    let target_turn = (b.limit_turn / 2).max(1) + 1;
    let mut prng = 0x51a7_cafe_1234_5678u64;
    let mut guard = 0usize;
    while !b.is_finished() && b.turn < target_turn && guard < 120 {
        guard += 1;
        let mut legal = Vec::new();
        for i in 0..b.pools.hand.len() {
            if b.can_play_card(i).unwrap_or(false) {
                legal.push(i as i32);
            }
        }
        let act = if !legal.is_empty() {
            legal[(xorshift64(&mut prng) as usize) % legal.len()]
        } else {
            -1
        };
        if b.step(act).is_err() {
            break;
        }
    }
    b
}

/// Advance a board to the last 2 turns (`limit_turn - 1`) for exact endgame DFS benchmarking.
fn advance_to_endgame(base: &Engine) -> Engine {
    let mut b = base.clone();
    let target_turn = (b.limit_turn - 1).max(1);
    let mut prng = 0x7331_beef_9876_5432u64;
    let mut guard = 0usize;
    while !b.is_finished() && b.turn < target_turn && guard < 160 {
        guard += 1;
        let mut legal = Vec::new();
        for i in 0..b.pools.hand.len() {
            if b.can_play_card(i).unwrap_or(false) {
                legal.push(i as i32);
            }
        }
        let act = if !legal.is_empty() {
            legal[(xorshift64(&mut prng) as usize) % legal.len()]
        } else {
            -1
        };
        if b.step(act).is_err() {
            break;
        }
    }
    b
}

fn bench_rollout_fast(roots: &[FastEngine], threads: usize, dur_ms: u64) -> (f64, u64, u64) {
    let t0 = Instant::now();
    let deadline = t0 + std::time::Duration::from_millis(dur_ms);
    let stats: Vec<(u64, u64)> = std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            handles.push(sc.spawn(move || {
                let mut prng = (tid as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let mut work = roots[0].clone();
                let mut acts = Vec::with_capacity(28);
                let mut steps = 0u64;
                let mut rollouts = 0u64;
                let mut idx = tid % roots.len();
                while Instant::now() < deadline {
                    for _ in 0..32 {
                        work.reset_from(&roots[idx]);
                        idx = (idx + 1) % roots.len();
                        rollouts += 1;
                        let mut depth = 0usize;
                        while !work.is_finished() && depth < 120 {
                            acts.clear();
                            work.legal_actions(|a| acts.push(a), None);
                            let n_act = acts.len();
                            if n_act == 0 {
                                break;
                            }
                            let act = if n_act == 1 {
                                acts[0]
                            } else {
                                acts[(xorshift64(&mut prng) as usize) % n_act]
                            };
                            steps += 1;
                            depth += 1;
                            match work.step(act) {
                                Ok(()) => {}
                                Err(FastErr::ScoreLimit) | Err(_) => break,
                            }
                        }
                    }
                }
                (steps, rollouts)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let elapsed = t0.elapsed().as_secs_f64();
    let total_steps: u64 = stats.iter().map(|s| s.0).sum();
    let total_rollouts: u64 = stats.iter().map(|s| s.1).sum();
    (total_steps as f64 / elapsed, total_steps, total_rollouts)
}

fn bench_rollout_engine(roots: &[Engine], threads: usize, dur_ms: u64) -> (f64, u64, u64) {
    let t0 = Instant::now();
    let deadline = t0 + std::time::Duration::from_millis(dur_ms);
    let stats: Vec<(u64, u64)> = std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            handles.push(sc.spawn(move || {
                let mut prng = (tid as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let mut steps = 0u64;
                let mut rollouts = 0u64;
                let mut idx = tid % roots.len();
                let mut legal = Vec::with_capacity(28);
                while Instant::now() < deadline {
                    for _ in 0..8 {
                        let mut work = roots[idx].clone();
                        idx = (idx + 1) % roots.len();
                        rollouts += 1;
                        let mut depth = 0usize;
                        while !work.is_finished() && depth < 120 {
                            legal.clear();
                            for i in 0..work.pools.hand.len() {
                                if work.can_play_card(i).unwrap_or(false) {
                                    legal.push(i as i32);
                                }
                            }
                            for (si, d) in work.drinks.iter().enumerate() {
                                if d.uses > 0 {
                                    legal.push(-2 - si as i32);
                                }
                            }
                            legal.push(-1);
                            let act = legal[(xorshift64(&mut prng) as usize) % legal.len()];
                            steps += 1;
                            depth += 1;
                            if work.step(act).is_err() {
                                break;
                            }
                        }
                    }
                }
                (steps, rollouts)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let elapsed = t0.elapsed().as_secs_f64();
    let total_steps: u64 = stats.iter().map(|s| s.0).sum();
    let total_rollouts: u64 = stats.iter().map(|s| s.1).sum();
    (total_steps as f64 / elapsed, total_steps, total_rollouts)
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let master_path = root.join("data").join("master.gkmp");
    let hif_path = root.join("data").join("bench").join("hif-problems.json");
    let master = Arc::new(Master::open(&master_path).expect("open master.gkmp"));
    let idx = BenchMasterIndex::build(Arc::clone(&master));
    let problems = load_problems(&hif_path).expect("load hif-problems.json");
    let six = pick_six_archetypes(&problems);

    let mut eng_half: Vec<Engine> = Vec::new();
    let mut fast_half: Vec<FastEngine> = Vec::new();
    let mut endgame_boards: Vec<(String, Engine)> = Vec::new();
    let mut active_bytes_sum = 0usize;

    println!("=== SimCore Unification Benchmark ===");
    println!("FastState size: {} B", FastEngine::state_size());
    println!("6-Archetype HIF Boards:");
    for (ai, (mech, prob)) in six.iter().enumerate() {
        let seed = prob.seeds.first().copied().unwrap_or(42 + ai as u32);
        let (opening, _) = build_problem_engine(&idx, prob, seed).expect("build HIF problem");
        let half = advance_to_second_half(&opening);
        let eg = advance_to_endgame(&opening);
        let f_half = FastEngine::try_from_engine_diag(&half)
            .unwrap_or_else(|e| panic!("FastEngine import failed on {mech} {}: {e}", prob.id));
        let ab = f_half.active_copy_bytes();
        active_bytes_sum += ab;
        println!(
            "  [{mech:<14}] {} T{}/{} active_copy={} B ({:.2} KiB)",
            prob.id,
            half.turn,
            half.limit_turn,
            ab,
            ab as f64 / 1024.0
        );
        eng_half.push(half);
        fast_half.push(f_half);
        endgame_boards.push((format!("{mech}:{}", prob.id), eg));
    }
    println!(
        "Mean active_copy: {:.2} KiB\n",
        (active_bytes_sum as f64 / fast_half.len() as f64) / 1024.0
    );

    // 1. Pure Rollout throughput (1T & 24T)
    let (e1_rate, _, _) = bench_rollout_engine(&eng_half, 1, 1500);
    let (e24_rate, _, _) = bench_rollout_engine(&eng_half, 24, 1500);
    let (f1_rate, _, _) = bench_rollout_fast(&fast_half, 1, 1500);
    let (f24_rate, _, _) = bench_rollout_fast(&fast_half, 24, 1500);
    println!("--- Pure Rollout (6-Archetype HIF 2nd Half) ---");
    println!("  Engine     1T : {:>10.0} act/s ({:.2} M act/s)", e1_rate, e1_rate / 1e6);
    println!("  Engine    24T : {:>10.0} act/s ({:.2} M act/s)", e24_rate, e24_rate / 1e6);
    println!("  FastEngine 1T : {:>10.0} act/s ({:.2} M act/s)  [{:.2}x]", f1_rate, f1_rate / 1e6, f1_rate / e1_rate.max(1.0));
    println!("  FastEngine24T : {:>10.0} act/s ({:.2} M act/s)  [{:.2}x]\n", f24_rate, f24_rate / 1e6, f24_rate / e24_rate.max(1.0));

    // 2. GNRPA (500ms avg across 6 boards, 1T & 24T)
    println!("--- GNRPA (500 ms/board avg across 6 archetypes) ---");
    for &threads in &[1usize, 24usize] {
        let t0 = Instant::now();
        let mut total_steps = 0u64;
        let mut total_rollouts = 0u64;
        for (bi, fb) in fast_half.iter().enumerate() {
            let (_, _, _, r, st) =
                gnrpa_solve_fast_engine(fb, 500, threads, 2, 16, 1 + bi as u32, None)
                    .expect("gnrpa_solve_fast_engine must succeed");
            total_rollouts += r;
            total_steps += st;
        }
        let sec = t0.elapsed().as_secs_f64();
        let rate = total_steps as f64 / sec;
        println!(
            "  GNRPA {:>2}T : {:>10.0} act/s ({:.2} M act/s) | rollouts={} elapsed={:.2}s",
            threads,
            rate,
            rate / 1e6,
            total_rollouts,
            sec
        );
    }
    println!();

    // 3. Endgame Exact DFS (16T, 500ms/board across 6 archetypes)
    println!("--- Endgame Exact DFS (16T, last 2 turns) ---");
    let t0 = Instant::now();
    let mut total_nodes = 0u64;
    let mut proven_cnt = 0usize;
    for (name, eb) in &endgame_boards {
        let bt0 = Instant::now();
        let (score, nodes, proven) = endgame_solve_board(eb, 500, 16);
        let bsec = bt0.elapsed().as_secs_f64();
        total_nodes += nodes;
        if proven {
            proven_cnt += 1;
        }
        println!(
            "  [{name:<26}] score={score:>7} nodes={nodes:>8} proven={proven:<5} ({:.2} M nodes/s)",
            (nodes as f64 / bsec.max(1e-6)) / 1e6
        );
    }
    let eg_sec = t0.elapsed().as_secs_f64();
    let eg_rate = total_nodes as f64 / eg_sec.max(1e-6);
    println!(
        "  Endgame 16T TOTAL: {:>10.0} nodes/s ({:.2} M nodes/s) | proven={}/{}\n",
        eg_rate,
        eg_rate / 1e6,
        proven_cnt,
        endgame_boards.len()
    );
}
