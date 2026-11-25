//! Offline blind-play benchmark runner, open-info GNRPA oracle runner,
//! resumable JSONL logging, and `gakumas-bench` statistical reporting (`geo_vs_oracle ± SE`, W/T/L).
use crate::judge::LocalJudge;
use crate::policy::{decide_action, ObsTracker, PimcConfig};
use crate::problem::{build_problem_engine, BenchCase, BenchMasterIndex, BenchProblem};
use engine_core::{n, R};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeRow {
    pub id: String,
    pub slot: usize,
    #[serde(default)]
    pub seed: u32,
    #[serde(default)]
    pub plan: String,
    #[serde(default)]
    pub stage: String,
    pub score: i32,
    #[serde(default)]
    pub finished: bool,
    #[serde(default)]
    pub steps: usize,
    #[serde(default)]
    pub errors: usize,
    #[serde(default)]
    pub illegal: usize,
    #[serde(default)]
    pub over_steps: usize,
    #[serde(default)]
    pub rollouts: u64,
    #[serde(default)]
    pub elapsed_ms: f64,
    #[serde(default, rename = "stepMs")]
    pub step_ms: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub fn load_jsonl_rows(path: &Path) -> R<Vec<EpisodeRow>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut rows = Vec::new();
    for (ln, line) in BufReader::new(f).lines().enumerate() {
        let line = line.map_err(|e| format!("read {}:{}: {e}", path.display(), ln + 1))?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let row: EpisodeRow = serde_json::from_str(t)
            .map_err(|e| format!("parse {}:{}: {e}", path.display(), ln + 1))?;
        rows.push(row);
    }
    Ok(rows)
}

fn append_row(path: &Path, row: &EpisodeRow) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    serde_json::to_writer(&mut f, row).map_err(|e| e.to_string())?;
    f.write_all(b"\n").map_err(|e| e.to_string())?;
    Ok(())
}

/// Run offline blind-play evaluation on `cases` (supports `--resume` from an existing JSONL file).
pub fn run_offline_eval(
    idx: &BenchMasterIndex,
    problems: &HashMap<String, BenchProblem>,
    cases: &[BenchCase],
    cfg: &PimcConfig,
    step_limit_ms: Option<f64>,
    out_path: Option<&Path>,
    resume: bool,
) -> R<Vec<EpisodeRow>> {
    let mut existing = Vec::new();
    let mut done_keys: HashSet<(String, usize)> = HashSet::new();
    if let Some(p) = out_path {
        if resume && p.is_file() {
            existing = load_jsonl_rows(p)?;
            for r in &existing {
                done_keys.insert((r.id.clone(), r.slot));
            }
        } else if p.is_file() {
            fs::remove_file(p).map_err(|e| format!("clear {}: {e}", p.display()))?;
        }
    }

    let mut rows = existing;
    let total = cases.len();
    for (ci, c) in cases.iter().enumerate() {
        if done_keys.contains(&(c.id.clone(), c.slot)) {
            continue;
        }
        let Some(problem) = problems.get(&c.id) else {
            return Err(format!("problem `{}` not found in problem set", c.id));
        };
        let ep_t0 = Instant::now();
        let row = run_one_blind_episode(idx, problem, c, cfg, step_limit_ms);
        if let Some(p) = out_path {
            append_row(p, &row)?;
        }
        eprintln!(
            "[{:>3}/{total}] {}#{} ({} {}) score={:<7} steps={:<2} rollouts={:<7} {:.2}s{}",
            ci + 1,
            row.id,
            row.slot,
            row.plan,
            row.stage,
            row.score,
            row.steps,
            row.rollouts,
            ep_t0.elapsed().as_secs_f64(),
            row.error
                .as_deref()
                .map(|e| format!(" ERR={e}"))
                .unwrap_or_default()
        );
        rows.push(row);
    }
    Ok(rows)
}

fn run_one_blind_episode(
    idx: &BenchMasterIndex,
    problem: &BenchProblem,
    c: &BenchCase,
    cfg: &PimcConfig,
    step_limit_ms: Option<f64>,
) -> EpisodeRow {
    let t0 = Instant::now();
    let mut judge = match LocalJudge::new(idx, problem, c.seed) {
        Ok(j) => j,
        Err(e) => {
            return EpisodeRow {
                id: c.id.clone(),
                slot: c.slot,
                seed: c.seed,
                plan: c.plan.clone(),
                stage: c.stage.clone(),
                score: 0,
                finished: false,
                steps: 0,
                errors: 1,
                illegal: 0,
                over_steps: 0,
                rollouts: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                step_ms: Vec::new(),
                error: Some(e),
            };
        }
    };
    let loadout = judge.loadout.clone();
    let mut tracked = ObsTracker::default();
    let mut world_rng: u32 = 0x574f_524c;
    let mut step_ms = Vec::new();
    let mut rollouts = 0u64;
    let mut errors = 0usize;
    let mut illegal = 0usize;
    let mut over_steps = 0usize;
    let mut last_err = None;

    while !judge.is_finished() && step_ms.len() < 300 {
        let obs = judge.public_obs();
        tracked.observe(&obs);
        match decide_action(idx, &obs, &loadout, &mut tracked, &mut world_rng, cfg) {
            Ok(dec) => {
                step_ms.push((dec.elapsed_ms * 100.0).round() / 100.0);
                rollouts += dec.rollouts;
                if let Some(lim) = step_limit_ms {
                    if dec.elapsed_ms > lim {
                        over_steps += 1;
                    }
                }
                tracked.record_action(&obs, &dec.action);
                if let Err(e) = judge.step(&dec.action) {
                    illegal += 1;
                    errors += 1;
                    last_err = Some(e);
                    break;
                }
            }
            Err(e) => {
                errors += 1;
                last_err = Some(e);
                break;
            }
        }
    }

    EpisodeRow {
        id: c.id.clone(),
        slot: c.slot,
        seed: c.seed,
        plan: if c.plan.is_empty() { problem.plan.clone() } else { c.plan.clone() },
        stage: if c.stage.is_empty() { problem.stage.clone() } else { c.stage.clone() },
        score: judge.score(),
        finished: judge.is_finished(),
        steps: step_ms.len(),
        errors,
        illegal,
        over_steps,
        rollouts,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        step_ms,
        error: last_err,
    }
}

/// Run open-information GNRPA oracle upper bound (known deck order) across `cases`.
pub fn run_offline_oracle(
    idx: &BenchMasterIndex,
    problems: &HashMap<String, BenchProblem>,
    cases: &[BenchCase],
    budget_ms: u64,
    threads: usize,
    level: u8,
    inner_iter: usize,
    out_path: Option<&Path>,
    resume: bool,
) -> R<Vec<EpisodeRow>> {
    let mut existing = Vec::new();
    let mut done_keys: HashSet<(String, usize)> = HashSet::new();
    if let Some(p) = out_path {
        if resume && p.is_file() {
            existing = load_jsonl_rows(p)?;
            for r in &existing {
                done_keys.insert((r.id.clone(), r.slot));
            }
        } else if p.is_file() {
            fs::remove_file(p).map_err(|e| format!("clear {}: {e}", p.display()))?;
        }
    }

    let mut rows = existing;
    let total = cases.len();
    for (ci, c) in cases.iter().enumerate() {
        if done_keys.contains(&(c.id.clone(), c.slot)) {
            continue;
        }
        let Some(problem) = problems.get(&c.id) else {
            return Err(format!("problem `{}` not found", c.id));
        };
        let t0 = Instant::now();
        let row = match build_problem_engine(idx, problem, c.seed) {
            Ok((eng, _)) => {
                let sol = engine_core::search::gnrpa_solve_board(
                    &eng,
                    budget_ms,
                    threads,
                    level,
                    inner_iter,
                    c.seed ^ 0x9e37_79b9,
                );
                let score = n(&sol["score"]);
                let rollouts = sol["rollouts"].as_u64().unwrap_or(0);
                EpisodeRow {
                    id: c.id.clone(),
                    slot: c.slot,
                    seed: c.seed,
                    plan: if c.plan.is_empty() { problem.plan.clone() } else { c.plan.clone() },
                    stage: if c.stage.is_empty() { problem.stage.clone() } else { c.stage.clone() },
                    score,
                    finished: true,
                    steps: 1,
                    errors: 0,
                    illegal: 0,
                    over_steps: 0,
                    rollouts,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    step_ms: Vec::new(),
                    error: None,
                }
            }
            Err(e) => EpisodeRow {
                id: c.id.clone(),
                slot: c.slot,
                seed: c.seed,
                plan: c.plan.clone(),
                stage: c.stage.clone(),
                score: 0,
                finished: false,
                steps: 0,
                errors: 1,
                illegal: 0,
                over_steps: 0,
                rollouts: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                step_ms: Vec::new(),
                error: Some(e),
            },
        };
        if let Some(p) = out_path {
            append_row(p, &row)?;
        }
        eprintln!(
            "[oracle {:>3}/{total}] {}#{} ({}) score={:<7} rollouts={:<7} {:.2}s",
            ci + 1,
            row.id,
            row.slot,
            row.plan,
            row.score,
            row.rollouts,
            t0.elapsed().as_secs_f64()
        );
        rows.push(row);
    }
    Ok(rows)
}

#[derive(Debug, Clone, Serialize)]
pub struct GeoComparison {
    pub n: usize,
    pub geo: f64,
    pub se: f64,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
    pub mean_a: f64,
    pub mean_b: f64,
}

pub fn compute_geo(pairs: &[(i32, i32)]) -> GeoComparison {
    let mut logs = Vec::with_capacity(pairs.len());
    let (mut wins, mut ties, mut losses) = (0, 0, 0);
    let (mut sum_a, mut sum_b) = (0.0, 0.0);
    for &(a, b) in pairs {
        sum_a += a as f64;
        sum_b += b as f64;
        if a > 0 && b > 0 {
            logs.push((a as f64 / b as f64).ln());
        }
        if a > b {
            wins += 1;
        } else if a == b {
            ties += 1;
        } else {
            losses += 1;
        }
    }
    let n_log = logs.len();
    let (geo, se) = if n_log == 0 {
        (0.0, 0.0)
    } else {
        let mean = logs.iter().sum::<f64>() / n_log as f64;
        let g = mean.exp();
        let var = if n_log > 1 {
            logs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n_log - 1) as f64
        } else {
            0.0
        };
        (g, g * (var / n_log as f64).sqrt())
    };
    let n_f = pairs.len().max(1) as f64;
    GeoComparison {
        n: pairs.len(),
        geo,
        se,
        wins,
        ties,
        losses,
        mean_a: sum_a / n_f,
        mean_b: sum_b / n_f,
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((q * sorted.len() as f64).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

pub fn print_comparison_report(
    label: &str,
    rows: &[EpisodeRow],
    oracle: Option<&[EpisodeRow]>,
    baseline: Option<(&str, &[EpisodeRow])>,
) {
    let total = rows.len();
    let finished = rows.iter().filter(|r| r.finished).count();
    let errors: usize = rows.iter().map(|r| r.errors).sum();
    let illegal: usize = rows.iter().map(|r| r.illegal).sum();
    let over: usize = rows.iter().map(|r| r.over_steps).sum();
    let mean_score = if total > 0 {
        rows.iter().map(|r| r.score as f64).sum::<f64>() / total as f64
    } else {
        0.0
    };
    let mut all_ms: Vec<f64> = rows.iter().flat_map(|r| r.step_ms.iter().copied()).collect();
    all_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let total_rollouts: u64 = rows.iter().map(|r| r.rollouts).sum();

    println!("=== gkbench summary: {label} ===");
    println!(
        "episodes: {total} (finished={finished}, errors={errors}, illegal={illegal}, over={over}) | mean_score={mean_score:.1} | rollouts={total_rollouts}"
    );
    if !all_ms.is_empty() {
        println!(
            "step_ms:  p50={:.1} ms | p95={:.1} ms | max={:.1} ms (total_steps={})",
            percentile(&all_ms, 0.50),
            percentile(&all_ms, 0.95),
            all_ms.last().copied().unwrap_or(0.0),
            all_ms.len()
        );
    }

    let compare_against = |tag: &str, ref_rows: &[EpisodeRow]| {
        let ref_map: HashMap<(&str, usize), &EpisodeRow> = ref_rows
            .iter()
            .map(|r| ((r.id.as_str(), r.slot), r))
            .collect();
        let mut all_pairs = Vec::new();
        let mut by_plan: BTreeMap<String, Vec<(i32, i32)>> = BTreeMap::new();
        for r in rows {
            if let Some(rr) = ref_map.get(&(r.id.as_str(), r.slot)) {
                all_pairs.push((r.score, rr.score));
                let plan = if r.plan.is_empty() { rr.plan.clone() } else { r.plan.clone() };
                by_plan.entry(plan).or_default().push((r.score, rr.score));
            }
        }
        if all_pairs.is_empty() {
            println!("vs {tag}: 0 matched episodes");
            return;
        }
        let g = compute_geo(&all_pairs);
        println!(
            "vs {tag}: n={} | geo={:.4} ± {:.4} | W/T/L={}/{}/{} ({:.1}% W) | mean {:.0} vs {:.0}",
            g.n,
            g.geo,
            g.se,
            g.wins,
            g.ties,
            g.losses,
            g.wins as f64 * 100.0 / g.n as f64,
            g.mean_a,
            g.mean_b
        );
        for (plan, ps) in by_plan {
            let pg = compute_geo(&ps);
            println!(
                "  {plan:<6}: n={:<3} | geo={:.4} ± {:.4} | W/T/L={}/{}/{} | mean {:.0} vs {:.0}",
                pg.n, pg.geo, pg.se, pg.wins, pg.ties, pg.losses, pg.mean_a, pg.mean_b
            );
        }
    };

    if let Some(orc) = oracle {
        compare_against("oracle", orc);
    }
    if let Some((bname, base)) = baseline {
        compare_against(bname, base);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geo_comparison_math_is_exact() {
        let pairs = vec![(200, 100), (50, 100), (100, 100)];
        let g = compute_geo(&pairs);
        assert_eq!(g.n, 3);
        assert_eq!((g.wins, g.ties, g.losses), (1, 1, 1));
        assert!((g.geo - 1.0).abs() < 1e-9);
    }
}
