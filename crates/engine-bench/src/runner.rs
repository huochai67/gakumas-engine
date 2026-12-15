//! Offline blind-play benchmark runner, open-info GNRPA oracle runner,
//! resumable JSONL logging, and `gakumas-bench` statistical reporting (`geo_vs_oracle ± SE`, W/T/L).
use crate::judge::LocalJudge;
use crate::policy::{decide_action, Decision, ObsTracker, PimcConfig};
use crate::problem::{build_problem_engine, BenchCase, BenchMasterIndex, BenchProblem};
use engine_core::{n, R};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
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

fn open_trace(path: &Path, out: Option<&Path>) -> R<BufWriter<File>> {
    if out == Some(path) {
        return Err("--trace and --out must name different files".into());
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let file = File::options().write(true).create_new(true).open(path)
        .map_err(|e| format!("create new trace {}: {e}", path.display()))?;
    // Even previously nonexistent paths can alias (e.g. on case-insensitive filesystems).
    if let Some(out) = out.filter(|p| p.is_file()) {
        let canonical = |p: &Path| p.canonicalize().map_err(|e| format!("resolve {}: {e}", p.display()));
        if canonical(out)? == canonical(path)? {
            drop(file);
            fs::remove_file(path).map_err(|e| format!("remove empty trace {}: {e}", path.display()))?;
            return Err("--trace and --out must name different files".into());
        }
    }
    Ok(BufWriter::new(file))
}

// Borrow the exact pre-action UI fields, not engine state or the episode seed.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TraceStep<'a> {
    id: &'a str,
    slot: usize,
    policy: &'a str,
    step: &'a Value,
    turn: &'a Value,
    score: &'a Value,
    stamina: &'a Value,
    block: &'a Value,
    playable: &'a Value,
    stance: &'a Value,
    hand: &'a Value,
    drinks: &'a Value,
    status: &'a Value,
    legal: &'a Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    select: Option<&'a Value>,
    action: &'a Value,
    option_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<&'a Value>,
    #[serde(skip_serializing_if = "Value::is_null")]
    meta: &'a Value,
    elapsed_ms: f64,
    rollouts: u64,
    early_stop: bool,
}

fn write_trace_step(
    mut writer: impl Write,
    id: &str,
    slot: usize,
    policy: &str,
    obs: &Value,
    dec: &Decision,
) -> io::Result<()> {
    let action = &dec.action;
    let legal = &obs["legal"];
    let target = match action[0].as_str() {
        Some("play") => Some(&obs["hand"]),
        Some("drink") => Some(&obs["drinks"]),
        _ => None, // For select, action[1] indexes select.cards, including multi-picks.
    }
    .and_then(|pool| pool.get(usize::try_from(action[1].as_u64()?).ok()?));
    let row = TraceStep {
        id, slot, policy,
        step: &obs["i"],
        turn: &obs["exam"]["turn"],
        score: &obs["num"]["score"],
        stamina: &obs["num"]["stamina"],
        block: &obs["num"]["block"],
        playable: &obs["num"]["playable"],
        stance: &obs["stance"],
        hand: &obs["hand"],
        drinks: &obs["drinks"],
        status: &obs["status"],
        legal,
        select: obs.get("select"),
        action,
        option_index: legal.as_array().and_then(|a| a.iter().position(|candidate| candidate == action)),
        target,
        meta: &dec.meta,
        elapsed_ms: dec.elapsed_ms,
        rollouts: dec.rollouts,
        early_stop: dec.early_stop,
    };
    serde_json::to_writer(&mut writer, &row)?;
    writer.write_all(b"\n")
}

// Compare the public pre-action fields written by write_trace_step. Do not use
// solver metadata, a predicted terminal, or the trace's target as a substitute
// for the current judge's physical hand or ordered Select menu.
fn traced_action<'a>(c: &BenchCase, obs: &Value, row: &'a Value) -> R<&'a Value> {
    if row["id"].as_str() != Some(c.id.as_str()) || row["slot"].as_u64() != Some(c.slot as u64) {
        return Err("trace is not for the supplied case".into());
    }
    for (name, value) in [
        ("step", &obs["i"]), ("turn", &obs["exam"]["turn"]), ("score", &obs["num"]["score"]),
        ("stamina", &obs["num"]["stamina"]), ("block", &obs["num"]["block"]), ("playable", &obs["num"]["playable"]),
        ("stance", &obs["stance"]), ("hand", &obs["hand"]), ("drinks", &obs["drinks"]),
        ("status", &obs["status"]), ("legal", &obs["legal"]),
    ] {
        if row.get(name) != Some(value) { return Err(format!("different public field: {name}")); }
    }
    if row.get("select") != obs.get("select") { return Err("different public field: select".into()); }
    let action = &row["action"];
    if !obs["legal"].as_array().is_some_and(|menu| menu.contains(action)) {
        return Err("recorded action is not legal on this screen".into());
    }
    Ok(action)
}

/// Rejudge one complete local `eval --trace` without a solver or network.
/// The seed belongs to the explicit local case, never to a player or trace.
pub fn check_local_trace(idx: &BenchMasterIndex, problem: &BenchProblem, c: &BenchCase, path: &Path) -> R<Value> {
    if problem.id != c.id { return Err("problem and case differ".into()); }
    check_local_traces(idx, std::slice::from_ref(problem), std::slice::from_ref(c), path)
}

/// Stream one uninterrupted local evaluation in the same order as its cases.
/// Do not allow a missing suffix, a second episode for the same key, or
/// extra rows that the caller omitted from the case list.
pub fn check_local_traces(idx: &BenchMasterIndex, problems: &[BenchProblem], cases: &[BenchCase], path: &Path) -> R<Value> {
    if cases.is_empty() { return Err("trace-check requires at least one explicit local case".into()); }
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut rows = serde_json::Deserializer::from_reader(BufReader::new(f)).into_iter::<Value>();
    let by_id: HashMap<_, _> = problems.iter().map(|p| (p.id.as_str(), p)).collect();
    let mut seen = HashSet::new();
    let mut checked = Vec::with_capacity(cases.len());
    for c in cases {
        if !seen.insert((&c.id, c.slot)) { return Err(format!("duplicate case {}#{}", c.id, c.slot)); }
        let problem = by_id.get(c.id.as_str()).ok_or_else(|| format!("unknown local problem {}", c.id))?;
        checked.push(rejudge_one(idx, problem, c, &mut rows).map_err(|e| format!("{}#{}: {e}", c.id, c.slot))?);
    }
    if rows.next().is_some() { return Err("trace continues past final case".into()); }
    if checked.len() == 1 {
        return Ok(checked.pop().unwrap());
    }
    Ok(serde_json::json!({"schema":"local-blind-traces.v1", "episodes":checked}))
}

fn rejudge_one(
    idx: &BenchMasterIndex,
    problem: &BenchProblem,
    c: &BenchCase,
    rows: &mut impl Iterator<Item = serde_json::Result<Value>>,
) -> R<Value> {
    let mut judge = LocalJudge::new(idx, problem, c.seed)?;
    let (mut steps, mut selects) = (0usize, 0usize);
    while !judge.is_finished() {
        let row = rows.next().ok_or_else(|| format!("trace ends before terminal after {steps} steps"))?
            .map_err(|e| format!("trace at step {steps}: {e}"))?;
        let obs = judge.public_obs();
        let action = traced_action(c, &obs, &row).map_err(|e| format!("step {steps}: {e}"))?;
        judge.step(action).map_err(|e| format!("step {steps}: {e}"))?;
        selects += usize::from(action[0] == "select");
        steps += 1;
    }
    if steps == 0 { return Err("empty episode in trace".into()); }
    Ok(serde_json::json!({"schema":"local-blind-trace.v1","id":c.id,"slot":c.slot,
        "steps":steps,"selects":selects,"score":judge.score()}))
}

/// Run offline blind-play evaluation on `cases` (supports `--resume` from an existing JSONL file).
/// A decision trace requires a new file and a fresh (non-resumed) run.
/// Optional fixed NN opening turns produce counterfactual screen-policy evaluations from a shared prefix.
pub fn run_offline_eval(
    idx: &BenchMasterIndex,
    problems: &HashMap<String, BenchProblem>,
    cases: &[BenchCase],
    cfg: &PimcConfig,
    nn_prefix_turns: u32,
    step_limit_ms: Option<f64>,
    out_path: Option<&Path>,
    trace_path: Option<&Path>,
    resume: bool,
) -> R<Vec<EpisodeRow>> {
    cfg.validate()?;
    if trace_path.is_some() && resume {
        return Err("--trace cannot be combined with --resume; trace a fresh run".into());
    }
    let prefix = if nn_prefix_turns == 0 {
        None
    } else {
        if cfg.uses_seed() || cfg.nn.is_none() || resume {
            return Err("--nn-prefix-turns requires a fresh screen-policy run with --nn-model".into());
        }
        Some((nn_prefix_turns, PimcConfig {
            mode: "nn".into(), budget_ms: 10, worlds: 1, threads: 1, level: 1, inner_iter: 1,
            nn_val_weight: cfg.nn_val_weight, nn_pol_weight: cfg.nn_pol_weight, nn: cfg.nn.clone(),
            step_cap_ms: 0, episode_ms: cfg.episode_ms,
        }))
    };
    let mut trace = trace_path.map(|p| open_trace(p, out_path)).transpose()?;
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
        let row = run_one_blind_episode(idx, problem, c, cfg, prefix.as_ref(), step_limit_ms, trace.as_mut())
            .map_err(|e| format!("write trace for {}#{}: {e}", c.id, c.slot))?;
        if let Some(writer) = &mut trace {
            writer.flush().map_err(|e| format!("flush trace for {}#{}: {e}", c.id, c.slot))?;
        }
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
    prefix: Option<&(u32, PimcConfig)>,
    step_limit_ms: Option<f64>,
    mut trace: Option<&mut BufWriter<File>>,
) -> io::Result<EpisodeRow> {
    let t0 = Instant::now();
    let mut judge = match LocalJudge::new(idx, problem, c.seed) {
        Ok(j) => j,
        Err(e) => {
            return Ok(EpisodeRow {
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
            });
        }
    };
    let loadout = judge.loadout.clone();
    let mut tracked = ObsTracker::for_episode(t0);
    let mut world_rng = crate::policy::PUBLIC_TAPE_START;
    let mut step_ms = Vec::new();
    let mut rollouts = 0u64;
    let mut errors = 0usize;
    let mut illegal = 0usize;
    let mut over_steps = 0usize;
    let mut last_err = None;

    while !judge.is_finished() && step_ms.len() < 300 {
        let obs = judge.public_obs();
        tracked.observe(&obs);
        let policy = prefix.filter(|(n, _)| obs["exam"]["turn"].as_u64().is_some_and(|t| t <= u64::from(*n)))
            .map_or(cfg, |(_, nn)| nn);
        match decide_action(idx, &obs, &loadout, &mut tracked, &mut world_rng, policy) {
            Ok(dec) => {
                if let Some(writer) = trace.as_deref_mut() {
                    write_trace_step(writer, &c.id, c.slot, &policy.mode, &obs, &dec)?;
                }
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

    Ok(EpisodeRow {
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
    })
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
    fn invalid_policy_preserves_output_and_does_not_create_trace() {
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        let idx = BenchMasterIndex::build(std::sync::Arc::new(
            Master::from_pack(data!({"version":2,"tables":tables,"rules":{}})).unwrap()));
        let dir = std::env::temp_dir().join(format!("bench-preflight-{}-{}",
            std::process::id(), std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        fs::create_dir(&dir).unwrap();
        let out = dir.join("out.jsonl");
        let trace = dir.join("trace.jsonl");
        fs::write(&out, b"existing evaluation\n").unwrap();
        for (mode, message) in [("hybrid", "unsupported mode"), ("ismct", "unsupported mode"),
            ("nn", "requires --nn-model")] {
            let cfg = PimcConfig { mode: mode.into(), ..Default::default() };
            // Empty case sets must still reject configuration before clearing old output.
            let err = run_offline_eval(&idx, &HashMap::new(), &[], &cfg, 0, None,
                Some(&out), Some(&trace), false).unwrap_err();
            assert!(err.contains(message), "{err}");
            assert_eq!(fs::read(&out).unwrap(), b"existing evaluation\n");
            assert!(!trace.exists());
            let err = decide_action(&idx, &serde_json::json!({"legal":[["end"]]}),
                &Value::Null, &mut ObsTracker::default(), &mut 77, &cfg).unwrap_err();
            assert!(err.contains(message), "{err}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn multi_trace_checks_each_terminal_and_rejects_extras_reordering_or_missing_rows() {
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        use serde_json::json;
        let mut tables = data!({});
        for &key in REQUIRED_TABLES { tables[key] = data!([]); }
        tables["ProduceCard"] = data!([{"id":"a","upgradeCount":0}]);
        let idx = BenchMasterIndex::build(std::sync::Arc::new(
            Master::from_pack(data!({"version":2,"tables":tables,"rules":{"handLimit":5}})).unwrap()));
        let problem = BenchProblem {
            id:"synthetic".into(), name:String::new(), core:false, plan:"PLAN1".into(),
            stage:String::new(), turns:3, seeds:Vec::new(),
            loadout:json!({"deck_cards":["a","a","a","a"],"parameters":[100,120,130]}), raw:Value::Null,
        };
        let cases = [0, 1].map(|slot| BenchCase {
            id:problem.id.clone(), slot, seed:12 + slot as u32, plan:problem.plan.clone(), stage:String::new(),
        });
        let mut trace = Vec::new();
        let mut ends = Vec::new();
        let dec = Decision {
            action:json!(["end"]), meta:Value::Null, elapsed_ms:0.0, rollouts:0, early_stop:true,
        };
        for c in &cases {
            let mut judge = LocalJudge::new(&idx, &problem, c.seed).unwrap();
            while !judge.is_finished() {
                assert!(trace.len() < 100_000);
                write_trace_step(&mut trace, &c.id, c.slot, "test", &judge.public_obs(), &dec).unwrap();
                judge.step(&dec.action).unwrap();
            }
            ends.push(trace.len());
        }
        let path = std::env::temp_dir().join(format!("multi-trace-{}-{}.jsonl", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let check = |list: &[BenchCase]| check_local_traces(&idx, std::slice::from_ref(&problem), list, &path);
        fs::write(&path, &trace).unwrap();
        let full = check(&cases).unwrap();
        assert_eq!(full["episodes"].as_array().unwrap().len(), 2);
        assert_eq!(full["episodes"][1]["slot"], 1);
        assert!(check(&cases[..1]).unwrap_err().contains("past final case"));
        assert!(check(&cases[1..]).unwrap_err().contains("not for the supplied case"));
        assert!(check(&[cases[0].clone(), cases[0].clone()]).unwrap_err().contains("duplicate"));
        fs::write(&path, &trace[..ends[0]]).unwrap();
        assert!(check(&cases).unwrap_err().contains("before terminal"));
        assert_eq!(check_local_trace(&idx, &problem, &cases[0], &path).unwrap(), full["episodes"][0]);
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn trace_identifies_public_choices_without_episode_secrets() {
        use serde_json::json;
        let mut obs = json!({
            "i": 4, "exam": {"turn": 2}, "num": {"score": 30},
            "hand": [{"id":"a"}, {"id":"b","u":1}], "drinks": ["x"],
            "legal": [["play",1], ["drink",0], ["end"]],
            "deck": [{"id":"not-in-trace"}]
        });
        let record = |obs: &Value, action: Value, meta: Value| {
            let dec = Decision { action, meta, elapsed_ms: 2.5, rollouts: 11, early_stop: false };
            let mut line = Vec::new();
            write_trace_step(&mut line, "case", 3, "hybrid", obs, &dec).unwrap();
            assert_eq!(line.last(), Some(&b'\n'));
            serde_json::from_slice::<Value>(&line).unwrap()
        };
        let play = record(&obs, json!(["play",1]), json!({"mode":"forced"}));
        assert_eq!(play["target"], obs["hand"][1]);
        assert_eq!(play["optionIndex"], 0);
        assert_eq!(play["step"], 4);
        assert_eq!(play["score"], 30);
        assert_eq!(play["meta"]["mode"], "forced");
        assert!(play.get("deck").is_none() && play.get("seed").is_none());
        let drink = record(&obs, json!(["drink",0]), Value::Null);
        assert_eq!(drink["target"], "x");
        assert_eq!(drink["optionIndex"], 1);
        assert!(drink.get("meta").is_none());
        let end = record(&obs, json!(["end"]), Value::Null);
        assert!(end.get("target").is_none());
        obs["select"] = json!({"min":1, "max":2, "cards":[{"id":"c"},{"id":"d"}]});
        obs["legal"] = json!([["select",[0]], ["select",[1]], ["select",[0,1]]]);
        let select = record(&obs, json!(["select",[0,1]]), Value::Null);
        assert_eq!(select["optionIndex"], 2);
        assert_eq!(select["select"]["cards"], obs["select"]["cards"]);
        let case = BenchCase { id:"case".into(), slot:3, seed:17, plan:String::new(), stage:String::new() };
        assert_eq!(traced_action(&case, &obs, &select).unwrap(), &select["action"]);
        // All candidate index arrays and all scalar totals still match. The same
        // answer no longer chooses the same entities in the same order.
        obs["select"]["cards"].as_array_mut().unwrap().swap(0, 1);
        assert!(traced_action(&case, &obs, &select).is_err());
        assert_eq!(select["action"], obs["legal"][2]);
    }


    #[test]
    fn geo_comparison_math_is_exact() {
        let pairs = vec![(200, 100), (50, 100), (100, 100)];
        let g = compute_geo(&pairs);
        assert_eq!(g.n, 3);
        assert_eq!((g.wins, g.ties, g.losses), (1, 1, 1));
        assert!((g.geo - 1.0).abs() < 1e-9);
    }

    #[test]
    fn nn_extract_sim_hif_parity() {
        use crate::{load_cases, load_problems};
        use std::sync::Arc;
        let mp = std::path::Path::new("../../data/master.gkmp");
        let pp = std::path::Path::new("../../data/bench/hif-problems.json");
        let cp = std::path::Path::new("../../data/bench/dev.json");
        if !mp.exists() && !pp.exists() && !cp.exists() {
            eprintln!("HIF NN parity fixture not installed");
            return;
        }
        let master = Arc::new(engine_core::Master::open(mp).unwrap());
        let idx = BenchMasterIndex::build(Arc::clone(&master));
        let probs = load_problems(pp).unwrap();
        let cases = load_cases(cp).unwrap();
        let vocab = engine_core::nn::NnVocab::from_master(&master);
        for case in cases.iter().take(10) {
            let prob = probs.iter().find(|p| p.id == case.id).expect("unknown HIF test problem");
            let (mut eng, _) = build_problem_engine(&idx, prob, case.seed).unwrap();
            let mut sim = engine_core::sim::FastEngine::try_from_engine(&eng).unwrap();
            for step_no in 0.. {
                assert!(step_no < 1024, "{}#{} failed to reach a terminal state", case.id, case.slot);
                let ea = vocab.extract_state(&mut eng, None);
                let sa = vocab.extract_state_sim(&mut sim, None);
                for i in 0..ea.global.len() {
                    assert!(
                        (ea.global[i] - sa.global[i]).abs() <= 1e-5,
                        "{}#{} step {step_no} global[{i}]: eng={} sim={}",
                        case.id, case.slot, ea.global[i], sa.global[i]
                    );
                }
                assert_eq!(ea.hand_ids, sa.hand_ids, "{}#{} step {step_no} hand_ids", case.id, case.slot);
                assert_eq!(ea.deck_ids, sa.deck_ids, "{}#{} step {step_no} deck_ids", case.id, case.slot);
                assert_eq!(ea.grave_ids, sa.grave_ids, "{}#{} step {step_no} grave_ids", case.id, case.slot);
                assert_eq!(ea.hold_ids, sa.hold_ids, "{}#{} step {step_no} hold_ids", case.id, case.slot);
                assert_eq!(ea.drink_ids, sa.drink_ids, "{}#{} step {step_no} drink_ids", case.id, case.slot);
                assert_eq!(ea.ench_ids, sa.ench_ids, "{}#{} step {step_no} ench_ids", case.id, case.slot);
                assert_eq!(ea.legal_actions, sa.legal_actions, "{}#{} step {step_no} legal_actions", case.id, case.slot);
                assert_eq!(ea.legal_kinds, sa.legal_kinds, "{}#{} step {step_no} legal_kinds", case.id, case.slot);
                assert_eq!(ea.legal_ids, sa.legal_ids, "{}#{} step {step_no} legal_ids", case.id, case.slot);
                assert_eq!(ea.legal_hand_pos, sa.legal_hand_pos, "{}#{} step {step_no} legal_hand_pos", case.id, case.slot);
                for (name, ef, sf) in [
                    ("hand", &ea.hand_feats, &sa.hand_feats),
                    ("deck", &ea.deck_feats, &sa.deck_feats),
                    ("grave", &ea.grave_feats, &sa.grave_feats),
                    ("hold", &ea.hold_feats, &sa.hold_feats),
                ] {
                    assert_eq!(ef.len(), sf.len(), "{}#{} step {step_no} {name} len", case.id, case.slot);
                    for (ci, (a, b)) in ef.iter().zip(sf.iter()).enumerate() {
                        for j in 0..a.len() {
                            assert!((a[j] - b[j]).abs() <= 1e-5,
                                "{}#{} step {step_no} {name}[{ci}][{j}]: eng={} sim={}",
                                case.id, case.slot, a[j], b[j]);
                        }
                    }
                }
                assert_eq!(eng.is_finished(), sim.is_finished(), "{}#{} step {step_no} finished", case.id, case.slot);
                if eng.is_finished() {
                    break;
                }
                let act = ea.legal_actions[0];
                eng.step(act).unwrap_or_else(|err| panic!("{}#{} step {step_no} wire action {act}: {err}", case.id, case.slot));
                sim.step(act).unwrap_or_else(|err| panic!("{}#{} step {step_no} sim action {act}: {err:?}", case.id, case.slot));
            }
        }
    }
}
