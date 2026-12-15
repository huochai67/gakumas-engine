//! Online Hosted Evaluation client for `https://gakumas.wiki` (`gakumas-bench`).
//!
//! Anti-spam & safety guardrails:
//!   - Reads `GKBENCH_TOKEN` from environment ONLY; never writes or logs the token.
//!   - `--mode dev` (default) locks a single reusable debug `mergeKey` (`gakumas-engine-pimc-dev`,
//!     fixed params, capped to <= 4 episodes by default) so repeated alignment checks overwrite
//!     one single dev row without polluting the leaderboard.
//!   - `--mode formal` requires explicit `confirm_formal = true`, a non-empty `family`, and `label`.
//!   - Automatically clamps local think budget to leave safe RTT headroom below `step_seconds`.
use crate::policy::{decide_action, ObsTracker, PimcConfig};
use crate::problem::BenchMasterIndex;
use crate::runner::EpisodeRow;
use engine_core::R;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

pub const DEFAULT_BASE_URL: &str = "https://gakumas.wiki";

#[derive(Debug, Clone)]
pub struct HostedConfig {
    pub base_url: String,
    pub mode: String, // "dev" | "formal"
    pub confirm_formal: bool,
    pub set: String,
    pub label: String,
    pub family: String,
    pub seeds: usize,
    pub step_seconds: f64,
    /// Optional seed-mode whole-episode target including network requests.
    pub wall_ms: u64,
    pub max_episodes: usize,
    pub only: Vec<String>,
    pub resume_eval_id: Option<String>,
    pub pimc: PimcConfig,
}

fn read_token() -> R<String> {
    let tok = std::env::var("GKBENCH_TOKEN")
        .map_err(|_| "GKBENCH_TOKEN environment variable is required for hosted eval".to_owned())?;
    let trimmed = tok.trim();
    if trimmed.is_empty() {
        return Err("GKBENCH_TOKEN is empty".into());
    }
    Ok(trimmed.to_owned())
}

fn api_request(
    agent: &ureq::Agent,
    base_url: &str,
    token: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> R<Value> {
    let url = format!("{}{}", base_url.trim_end_matches('/'), path);
    let backoffs_ms = [200u64, 500, 1200];
    let max_attempts = backoffs_ms.len() + 1;
    let mut last_err = String::new();

    for attempt in 0..max_attempts {
        let req = agent
            .request(method, &url)
            .set("Authorization", &format!("Bearer {token}"));
        let resp = match body {
            Some(b) => req.send_json(b.clone()),
            None => req.call(),
        };
        match resp {
            Ok(r) => {
                let text = r
                    .into_string()
                    .map_err(|e| format!("{method} {path} read body: {e}"))?;
                return serde_json::from_str(&text)
                    .map_err(|e| format!("{method} {path} invalid JSON: {e} ({text})"));
            }
            Err(ureq::Error::Status(code, r)) => {
                let text = r.into_string().unwrap_or_default();
                last_err = format!("{method} {path} -> HTTP {code}: {text}");
                let retryable = matches!(code, 429 | 502 | 503 | 504);
                if retryable && attempt + 1 < max_attempts {
                    eprintln!(
                        "Transient HTTP {code} on {method} {path}, retrying ({}/{})...",
                        attempt + 1,
                        max_attempts - 1
                    );
                    std::thread::sleep(Duration::from_millis(backoffs_ms[attempt]));
                    continue;
                }
                return Err(last_err);
            }
            Err(ureq::Error::Transport(e)) => {
                last_err = format!("{method} {path} transport error: {e}");
                if attempt + 1 < max_attempts {
                    eprintln!(
                        "Transient transport error on {method} {path} ({e}), retrying ({}/{})...",
                        attempt + 1,
                        max_attempts - 1
                    );
                    std::thread::sleep(Duration::from_millis(backoffs_ms[attempt]));
                    continue;
                }
                return Err(last_err);
            }
        }
    }
    Err(last_err)
}

// Only the local Hosted JSONL has request clocks. Its flattened episode fields
// remain the same ones read by resume and the common offline comparison tools.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct HostedReceipt<'a> {
    #[serde(flatten)]
    row: &'a EpisodeRow,
    eval_id: &'a str,
    open_request_ms: f64,
    step_request_ms: &'a [f64],
    #[serde(skip_serializing_if = "Option::is_none")]
    seed_search: Option<&'a SeedSearch>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ponder: Option<&'a PonderLog>,
}

/// Local telemetry only. No candidate keys, deck orders or unplayed commands.
#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct SeedSearch {
    first_lock_turn: Option<i32>,
    last_plan_score: Option<i64>,
    first_plan_score: Option<i64>,
    search_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    agreement_at_search: Option<usize>,
    before_plan_ms: f64,
    scan_ms: f64,
    retired: bool,
}

impl SeedSearch {
    fn observe(&mut self, tracker: &ObsTracker, decision: &crate::Decision) {
        self.scan_ms = self.scan_ms.max(tracker.seed_tracker.scan_ms);
        if let Some(turn) = tracker.seed_tracker.lock_turn {
            self.first_lock_turn.get_or_insert(turn);
        } else if self.first_lock_turn.is_some() {
            self.retired = true;
        }
        if let Some(score) = decision.meta["planScore"].as_i64() {
            self.first_plan_score.get_or_insert(score);
            self.last_plan_score = Some(score);
            self.search_count += usize::from(!decision.early_stop);
            if decision.meta["independentAgreement"] == true {
                self.agreement_at_search.get_or_insert(self.search_count);
            }
        } else if self.first_plan_score.is_none() {
            self.before_plan_ms += decision.elapsed_ms;
        }
    }
}

/// Time spent improving an already issued route while a response is in
/// flight. Report both clocks so overlap is charged once as computation.
#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct PonderLog {
    attempts: usize,
    improved: usize,
    pauses: usize,
    skipped: usize,
    search_ms: f64,
    overlap_ms: f64,
    rollouts: u64,
}

impl PonderLog {
    fn account(&mut self, sent: Instant, received: Instant, start: Instant, end: Instant) {
        self.attempts += 1;
        self.search_ms += end.duration_since(start).as_secs_f64() * 1000.0;
        self.overlap_ms += end.min(received).saturating_duration_since(start.max(sent)).as_secs_f64() * 1000.0;
    }
}

// Send the chosen command immediately. The worker has no network handle and
// only searches the successor predicted by an already authenticated model.
// It cannot send actions, alter the PRNG of the player, or outlive this step.
fn send_and_ponder(
    job: Option<crate::policy::open_plan::PonderJob>,
    log: &mut PonderLog,
    send: impl FnOnce() -> R<Value>,
) -> (R<Value>, Duration, Option<(engine_core::search::route::RouteResult, bool)>) {
    let Some(job) = job else {
        let sent = Instant::now();
        return (send(), sent.elapsed(), None);
    };
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            let start = Instant::now();
            let quote = job.run();
            (start, Instant::now(), quote)
        });
        let sent = Instant::now();
        let result = send();
        let received = Instant::now();
        let (start, end, quote) = worker.join().unwrap();
        log.account(sent, received, start, end);
        (result, received.duration_since(sent), quote)
    })
}

/// Predict remaining HTTP time from this episode alone. The target is soft:
/// a pending request can outlast it and a completed run still needs a reply
/// for every legal command. Never extend the user's compute allowance.
struct WallTarget {
    target: Duration,
    spent: Duration,
    step: Option<Duration>,
}

impl WallTarget {
    fn new(target_ms: u64, opening: Duration) -> Self {
        Self {
            target: Duration::from_millis(target_ms),
            spent: opening,
            step: None,
        }
    }

    fn observe(&mut self, elapsed: Duration) {
        self.spent = self.spent.saturating_add(elapsed);
        self.step = Some(self.step.map_or(elapsed, |old| {
            // Charge an outlier in full for this request, but avoid predicting
            // that same network stall on every future play.
            let clipped = elapsed.min(old.saturating_mul(2));
            old.saturating_mul(3).saturating_add(clipped) / 4
        }));
    }

    fn ponder_ms(&self, cap: u64, wall: Duration, overlap_ms: f64) -> u64 {
        if self.target.is_zero() || wall >= self.target { return 0; }
        let active_ms = wall.saturating_sub(self.spent).as_millis() as u64;
        let headroom = cap.saturating_sub(active_ms).saturating_sub(overlap_ms.ceil() as u64)
            .saturating_sub(125);
        let estimated = self.step.unwrap_or_default().as_millis() as u64;
        (estimated.saturating_mul(4) / 5).min(65).min(headroom)
    }

    /// A long sequence of public decisions may already have consumed the
    /// ordinary opening floor. Keep a little room for certification and a
    /// first solve, bounded across the entire opening. The wall clock only
    /// tightens the configured compute budget, never extends it.
    fn decision_ms(&self, cap: u64, obs: &Value, tracker: &ObsTracker, elapsed: Duration) -> u64 {
        let plan = &tracker.open_plan;
        let nominal = self.compute_ms(cap, obs, plan.commands.len());
        if self.target.is_zero() || nominal >= cap || !tracker.seed_tracker.initialized
            || tracker.seed_tracker.failed || plan.commands_at_search != 0
        {
            return nominal;
        }
        // Once the policy retires the replay model it clears the tracker.
        // Never advance this ceiling as commands or requests accumulate.
        let ceiling = (self.target / 4).min(Duration::from_millis(1100));
        let used = elapsed.saturating_sub(self.spent);
        let protect = (used.saturating_add(Duration::from_millis(320))).min(ceiling);
        nominal.max(cap.min(protect.as_millis() as u64))
    }

    fn compute_ms(&self, cap: u64, obs: &Value, cached_commands: usize) -> u64 {
        if self.target.is_zero() {
            return cap;
        }
        let estimate = if cached_commands > 0 {
            // Hosted normally resolves Selects within a command. If an actual
            // prompt arrives the next estimate includes its observed cost.
            cached_commands.min(300) as u32
        } else {
            let exam = &obs["exam"];
            let turn = exam["turn"].as_u64().unwrap_or(1);
            let limit = exam["limit"].as_u64().unwrap_or(10);
            let turns = limit.saturating_sub(turn).min(99) as u32 + 1;
            3 * turns + 2
        };
        let expected = self.step.unwrap_or(Duration::from_millis(60));
        // Leave time to solve once even when a long command count or high
        // latency suggests the target will be difficult to reach.
        let fraction = if cached_commands == 0 { 60 } else { 78 };
        // Reserving the mean alone leaves little room for correlated RTT
        // changes. Return the extra slack as each actual response arrives.
        let count = f64::from(estimate);
        let padding = (0.8 * count.sqrt()).min(0.2 * count);
        let reserve = expected.mul_f64(count + padding).min(self.target / 100 * fraction);
        // Final replies include persistence work. Reserve a little extra
        // for that long tail, distinct from the CPU scheduling allowance.
        let final_reply = (self.target / 30).min(Duration::from_millis(180));
        let compute = self.target.saturating_sub(self.spent.saturating_add(reserve).saturating_add(final_reply));
        // A slow open followed by a few stalls can eat even the unreserved
        // 40%. Without a route that would force the cheap screen policy for
        // the rest of the episode. Protect a small cumulative allowance for
        // inference and one solve. EpisodeBudget still subtracts prior work.
        let floor = if cached_commands == 0 {
            (self.target.as_millis() / 7).min(750) as u64
        } else {
            0
        };
        cap.min((compute.as_millis() as u64).max(floor).max(1))
    }
}

/// A new hosted run gets a distinct server-side eval. Never let stale
/// (problem, slot) keys from another log silently skip the new evaluation.
/// Keep the raw attempts in the journal, retry unfinished slots on resume.
fn prior_receipts(path: Option<&Path>, resume: Option<&str>) -> R<(Vec<EpisodeRow>, bool)> {
    let Some(path) = path else { return Ok((Vec::new(), false)); };
    if !path.try_exists().map_err(|e| format!("{}: {e}", path.display()))? {
        return Ok((Vec::new(), false));
    }
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() { return Err(format!("expected a file at {}", path.display())); }
    if meta.len() == 0 { return Ok((Vec::new(), false)); }
    let Some(expected) = resume else {
        return Err(format!("{} contains prior results. Use a fresh --out for a new evaluation or --resume <eval-id> to continue one.", path.display()));
    };
    #[derive(serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Logged {
        eval_id: Option<String>,
        #[serde(flatten)]
        row: EpisodeRow,
    }
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut completed = HashSet::new();
    let mut rows = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() { continue; }
        let Logged { eval_id, row } = serde_json::from_str(line)
            .map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
        if eval_id.as_deref().is_some_and(|id| id != expected) || row.seed != 0 {
            return Err(format!("{}:{} belongs to a different run", path.display(), i + 1));
        }
        if row.finished {
            if !completed.insert((row.id.clone(), row.slot)) {
                return Err(format!("duplicate finished receipt {}#{}", row.id, row.slot));
            }
            rows.push(row);
        }
    }
    Ok((rows, !text.ends_with('\n')))
}

/// Older clients did not attach the evaluation id to each receipt. Compare
/// those, too, against the judge before resuming or reporting a combined run.
fn match_completed(rows: &[EpisodeRow], info: &Value) -> R<()> {
    let Some(done) = info["done"].as_array() else { return Ok(()); };
    let scores: HashMap<_, _> = done.iter().filter_map(|d| {
        Some(((d["id"].as_str()?, d["slot"].as_u64()?), d["score"].as_f64()?))
    }).collect();
    for row in rows {
        if scores.get(&(row.id.as_str(), row.slot as u64)) != Some(&f64::from(row.score)) {
            return Err(format!("receipt {}#{} does not match the completed slots in the requested evaluation", row.id, row.slot));
        }
    }
    Ok(())
}

pub fn run_hosted_eval(
    idx: &BenchMasterIndex,
    cfg: &HostedConfig,
    out_path: Option<&Path>,
) -> R<Vec<EpisodeRow>> {
    cfg.pimc.validate()?;
    if cfg.wall_ms > 0 && !cfg.pimc.uses_seed() {
        return Err("--wall-ms is available only for seedlock-fast".into());
    }
    let (mut rows, mut needs_separator) = prior_receipts(out_path, cfg.resume_eval_id.as_deref())?;
    let token = read_token()?;
    let is_dev = cfg.mode == "dev";
    if !is_dev && !cfg.confirm_formal {
        return Err(
            "formal hosted eval writes permanent leaderboard rows; pass `--confirm-formal` explicitly"
                .into(),
        );
    }

    let step_seconds = if is_dev { 5.0 } else { cfg.step_seconds };
    // Clamp local thinking budget for safe single-step network RTT headroom (leaves >=2.2s under step=10s).
    let max_safe_ms = ((step_seconds * 1000.0) - 1800.0).max(200.0) as u64;
    let mut pimc = cfg.pimc.clone();
    pimc.step_cap_ms = max_safe_ms.min(7800);
    if pimc.budget_ms > max_safe_ms {
        eprintln!(
            "Clamping local PIMC budget {}ms -> {}ms to leave RTT headroom under step_seconds={}",
            pimc.budget_ms, max_safe_ms, step_seconds
        );
        pimc.budget_ms = max_safe_ms;
    }

    let label = if is_dev {
        "gakumas-engine-pimc-dev".to_owned()
    } else {
        cfg.label.clone()
    };
    let family = if cfg.family.is_empty() && pimc.uses_seed() {
        "gakumas-engine-seedlock".to_owned()
    } else if cfg.family.is_empty() {
        "gakumas-engine-pimc".to_owned()
    } else {
        cfg.family.clone()
    };
    let seeds = if is_dev { 1 } else { cfg.seeds.max(1) };

    let mut builder = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout(Duration::from_secs(60));
    if let Ok(proxy_url) = std::env::var("HTTPS_PROXY")
        .or_else(|_| std::env::var("https_proxy"))
        .or_else(|_| std::env::var("HTTP_PROXY"))
        .or_else(|_| std::env::var("http_proxy"))
    {
        if !proxy_url.trim().is_empty() {
            if let Ok(proxy) = ureq::Proxy::new(proxy_url.trim()) {
                builder = builder.proxy(proxy);
            }
        }
    }
    let agent = builder.build();

    let (eval_id, slots): (String, Vec<Value>) = if let Some(ref eid) = cfg.resume_eval_id {
        let info = api_request(&agent, &cfg.base_url, &token, "GET", &format!("/api/evals/{eid}"), None)?;
        match_completed(&rows, &info)?;
        let mut pending = info
            .get("pending")
            .or_else(|| info.get("slots"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if pending.is_empty() {
            // `GET /api/evals/:id` returns `{done: [{id, slot, score}], set, seeds_per_problem, total}`.
            // Reconstruct remaining `(id, slot)` pairs from the set's core problem list minus `done`.
            let mut server_done: HashSet<(String, usize)> = HashSet::new();
            if let Some(done_arr) = info.get("done").and_then(Value::as_array) {
                for d in done_arr {
                    if let Some(pid) = d.get("id").and_then(Value::as_str) {
                        let sl = d.get("slot").and_then(Value::as_u64).unwrap_or(0) as usize;
                        server_done.insert((pid.to_owned(), sl));
                    }
                }
            }
            let set_name = info
                .get("set")
                .and_then(Value::as_str)
                .unwrap_or(&cfg.set)
                .to_owned();
            let spp = info
                .get("seeds_per_problem")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(seeds);
            let mut prob_ids: Vec<String> = if !cfg.only.is_empty() {
                cfg.only.clone()
            } else {
                let sets_val = api_request(&agent, &cfg.base_url, &token, "GET", "/api/sets", None)?;
                let mut found = Vec::new();
                if let Some(arr) = sets_val.as_array() {
                    if let Some(s_obj) = arr
                        .iter()
                        .find(|x| x.get("set").and_then(Value::as_str) == Some(set_name.as_str()))
                    {
                        if let Some(core_arr) = s_obj.get("core").and_then(Value::as_array) {
                            for v in core_arr {
                                if let Some(pid) = v.as_str() {
                                    found.push(pid.to_owned());
                                }
                            }
                        }
                    }
                }
                found
            };
            prob_ids.shrink_to_fit();
            for pid in prob_ids {
                for sl in 0..spp {
                    if !server_done.contains(&(pid.clone(), sl)) {
                        pending.push(serde_json::json!({ "id": pid, "slot": sl }));
                    }
                }
            }
        }
        eprintln!("Resumed hosted eval={eid}, pending_slots={}", pending.len());
        (eid.clone(), pending)
    } else {
        let mut params = if is_dev {
            // Fixed params so repeated dev checks always merge into the exact same single row!
            serde_json::json!({ "channel": "dev", "engine": "gakumas-engine" })
        } else {
            serde_json::json!({
                "mode": pimc.mode,
                "worlds": pimc.worlds,
                "budget_ms": pimc.budget_ms,
                "threads": pimc.threads,
                "level": pimc.level,
                "inner_iter": pimc.inner_iter,
                "nn": pimc.nn.is_some(),
                "nn_val_weight": pimc.nn_val_weight,
                "nn_pol_weight": pimc.nn_pol_weight,
            })
        };
        if !is_dev && pimc.uses_seed() {
            params["episode_ms"] = pimc.episode_ms.into();
            if cfg.wall_ms > 0 { params["wall_ms"] = cfg.wall_ms.into(); }
        }
        let sees_str = if pimc.uses_seed() { "seed" } else { "screen" };
        let (summary_str, detail_arr) = if pimc.mode == "ismcts" {
            (
                "Screen-only Dual-Track Fan-Budget ISMCTS with ExactTt endgame and optional GKNet-v3",
                vec![
                    "Strictly consumes UIObs v1/v2 public observation and opening loadout only; zero seed or hidden deck access.".to_owned(),
                    format!("DrawStrata Latin-block determinization, 128-bit ExactTt endgame, parallel screening, unbiased deep Paired-CRN finalist verification, and optional GKNet-v3 neutral prior/tie-breaker ({} nominal ms, {} workers).", pimc.budget_ms, pimc.threads),
                ],
            )
        } else if pimc.mode == "seedlock-fast" {
            (
                "Seedlock with paired public worlds, a self-play policy and parallel route search",
                vec![
                    "Seed track. Match the public turn schedule, opening hand and subsequent observations. Compare actions on paired hypotheses until exhaustive replay leaves one deal.".to_owned(),
                    "A small policy fitted to non-core self-play guides nested rollouts. After certification, workers exchange verified terminal routes, retime drinks and repair suffixes at turn boundaries.".to_owned(),
                    if cfg.wall_ms > 0 {
                        format!("{} ms target per episode including HTTP, {} ms compute cap, {} workers. Search during HTTP is counted against the compute cap. Remaining HTTP time is estimated from this episode.", cfg.wall_ms, pimc.episode_ms, pimc.threads)
                    } else {
                        format!("{} ms local compute per episode including inference, {} search workers. HTTP time is measured separately.", pimc.episode_ms, pimc.threads)
                    },
                ],
            )
        } else {
            (
                "Pure-Rust GKNet single-pass screen-only policy/advantage network",
                vec![
                    "Strictly consumes UIObs v1/v2 public observation and opening loadout only; zero seed or hidden deck access.".to_owned(),
                    format!("Single-pass pure-Rust GKNet inference (w_val={}, w_pol={}).", pimc.nn_val_weight, pimc.nn_pol_weight),
                ],
            )
        };
        let mut eval_body = serde_json::json!({
            "set": cfg.set,
            "label": label,
            "algo": format!("external:{label}"),
            "step_seconds": step_seconds,
            "seeds": seeds,
            "params": params,
            "about": {
                "family": family,
                "summary": summary_str,
                "detail": detail_arr,
                "sees": sees_str,
            },
        });
        if !cfg.only.is_empty() {
            eval_body
                .as_object_mut()
                .unwrap()
                .insert("only".into(), serde_json::json!(cfg.only));
        }
        let ev = api_request(&agent, &cfg.base_url, &token, "POST", "/api/evals", Some(&eval_body))?;
        let eid = ev
            .get("eval")
            .and_then(Value::as_str)
            .ok_or("POST /api/evals missing `eval` id")?
            .to_owned();
        let all_slots = ev
            .get("slots")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        eprintln!(
            "Created hosted eval={eid} mode={} label={label} total_slots={}",
            cfg.mode,
            all_slots.len()
        );
        (eid, all_slots)
    };

    let cap = if cfg.max_episodes > 0 {
        cfg.max_episodes
    } else if is_dev {
        4
    } else {
        slots.len()
    };
    let run_slots = &slots[..slots.len().min(cap)];

    let done_keys: HashSet<_> = rows.iter().map(|r| (r.id.clone(), r.slot)).collect();

    for (si, slot_obj) in run_slots.iter().enumerate() {
        let prob_id = slot_obj.get("id").and_then(Value::as_str).unwrap_or("").to_owned();
        let slot_num = slot_obj.get("slot").and_then(Value::as_u64).unwrap_or(0) as usize;
        if done_keys.contains(&(prob_id.clone(), slot_num)) {
            continue;
        }
        let ep_t0 = Instant::now();
        let open = api_request(
            &agent,
            &cfg.base_url,
            &token,
            "POST",
            &format!("/api/evals/{eval_id}/episodes"),
            Some(&serde_json::json!({ "id": prob_id, "slot": slot_num })),
        )?;
        let open_elapsed = ep_t0.elapsed();
        let mut request_log = out_path.map(|p| (p, open_elapsed, Vec::new()));
        let ep_id = open
            .get("episode")
            .and_then(Value::as_str)
            .ok_or("POST episodes missing `episode` id")?
            .to_owned();
        let mut obs = open.get("obs").cloned().unwrap_or(Value::Null);
        let loadout = open.get("loadout").cloned().unwrap_or(Value::Null);
        let mut tracked = ObsTracker::for_episode(ep_t0);
        let mut pace = WallTarget::new(cfg.wall_ms, open_elapsed);
        let mut current = pimc.clone();
        let mut ponder = PonderLog::default();
        let mut previous_ponder_ms = 0.0;
        if pimc.mode == "seedlock-fast" {
            tracked.note_round_trip(open_elapsed);
        }
        tracked.seed_tracker.online_hosted = true;
        // Public comparisons must not depend on an evaluation's slot number,
        // even as a source of artificial randomness. Match LocalJudge's tape.
        let mut world_rng = crate::policy::PUBLIC_TAPE_START;
        let mut step_ms = Vec::new();
        let mut total_rollouts = 0u64;
        let mut final_score = 0i32;
        let mut seed_search = pimc.uses_seed().then(SeedSearch::default);
        let mut over_steps = 0;
        let mut finished = false;
        let mut err_msg = None;

        for _ in 0..300 {
            tracked.observe(&obs);
            let cap = pimc.episode_ms.saturating_sub(ponder.overlap_ms.ceil() as u64).max(1);
            current.episode_ms = pace.decision_ms(cap, &obs, &tracked, ep_t0.elapsed());
            let mut dec = match decide_action(idx, &obs, &loadout, &mut tracked, &mut world_rng, &current) {
                Ok(d) => d,
                Err(e) => {
                    let _ = api_request(&agent, &cfg.base_url, &token, "DELETE", &format!("/api/episodes/{ep_id}"), None);
                    err_msg = Some(e);
                    break;
                }
            };
            step_ms.push((dec.elapsed_ms * 100.0).round() / 100.0);
            if let Some(stats) = &mut seed_search { stats.observe(&tracked, &dec); }
            total_rollouts += dec.rollouts;
            if dec.meta["ponderImproved"] == true { ponder.improved += 1; }
            if dec.meta["ponderPaused"] == true { ponder.pauses += 1; }
            if previous_ponder_ms > 0.0 { dec.meta["previousPonderMs"] = previous_ponder_ms.into(); }
            tracked.record_action(&obs, &dec.action);
            let spare_ms = pace.ponder_ms(pimc.episode_ms, ep_t0.elapsed(), ponder.overlap_ms);
            let job = if tracked.skipped_ponder(spare_ms) {
                ponder.skipped += 1;
                None
            } else if spare_ms >= 10 {
                let seed = world_rng.wrapping_add((step_ms.len() as u32).wrapping_mul(0x9e37_79b9));
                tracked.ponder_job(&pimc, spare_ms, seed)
            } else { None };
            let before_ponder = ponder.search_ms;
            let (response, elapsed, quote) = send_and_ponder(job, &mut ponder, || api_request(
                &agent,
                &cfg.base_url,
                &token,
                "POST",
                &format!("/api/episodes/{ep_id}/step"),
                Some(&serde_json::json!({
                    "action": dec.action,
                    "meta": dec.meta,
                    "client_ms": ((dec.elapsed_ms + previous_ponder_ms) * 100.0).round() / 100.0,
                })),
            ));
            previous_ponder_ms = ponder.search_ms - before_ponder;
            if pimc.uses_seed() && response.is_ok() {
                tracked.note_round_trip(elapsed);
                pace.observe(elapsed);
            }
            if let Some((_, _, steps)) = &mut request_log { steps.push(elapsed.as_secs_f64() * 1000.0); }
            if let Some((route, agreed)) = quote {
                total_rollouts += route.rollouts;
                ponder.rollouts += route.rollouts;
                tracked.open_plan.offer(route, agreed);
            }
            let rep = match response {
                Ok(v) => v,
                Err(e) => {
                    let _ = api_request(&agent, &cfg.base_url, &token, "DELETE", &format!("/api/episodes/{ep_id}"), None);
                    err_msg = Some(e);
                    break;
                }
            };
            if rep.get("done").and_then(Value::as_bool).unwrap_or(false) {
                over_steps = rep.pointer("/final/over_steps").or_else(|| rep.get("over_steps"))
                    .and_then(Value::as_u64).unwrap_or(0) as usize;
                finished = true;
                final_score = rep
                    .pointer("/final/score")
                    .or_else(|| rep.get("score"))
                    .and_then(Value::as_i64)
                    .unwrap_or(0) as i32;
                break;
            }
            obs = rep.get("obs").cloned().unwrap_or(Value::Null);
        }

        let row = EpisodeRow {
            id: prob_id.clone(),
            slot: slot_num,
            seed: 0,
            plan: String::new(),
            stage: String::new(),
            score: final_score,
            finished,
            steps: step_ms.len(),
            errors: usize::from(err_msg.is_some()),
            illegal: 0,
            over_steps,
            rollouts: total_rollouts,
            elapsed_ms: ep_t0.elapsed().as_secs_f64() * 1000.0,
            step_ms,
            error: err_msg,
        };
        if let Some((p, open, requests)) = request_log {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .map_err(|e| e.to_string())?;
            let receipt = HostedReceipt {
                row: &row,
                eval_id: &eval_id,
                open_request_ms: open.as_secs_f64() * 1000.0,
                step_request_ms: &requests,
                seed_search: seed_search.as_ref(),
                ponder: (cfg.wall_ms > 0).then_some(&ponder),
            };
            if needs_separator {
                f.write_all(b"\n").map_err(|e| e.to_string())?;
                needs_separator = false;
            }
            serde_json::to_writer(&mut f, &receipt).map_err(|e| e.to_string())?;
            f.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        eprintln!(
            "[hosted {:>3}/{}] {}#{} score={:<7} steps={:<2} {:.2}s{}",
            si + 1,
            run_slots.len(),
            row.id,
            row.slot,
            row.score,
            row.steps,
            ep_t0.elapsed().as_secs_f64(),
            row.error.as_deref().map(|e| format!(" ERR={e}")).unwrap_or_default()
        );
        rows.push(row);
    }

    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_search_cannot_spend_the_same_time_twice() {
        let ms = Duration::from_millis;
        let start = Instant::now();
        let mut log = PonderLog::default();
        log.account(start, start + ms(60), start + ms(5), start + ms(40));
        log.account(start + ms(10), start + ms(60), start, start + ms(100));
        log.account(start, start + ms(60), start + ms(70), start + ms(80));
        assert_eq!(log.attempts, 3);
        assert_eq!((log.overlap_ms, log.search_ms), (85.0, 145.0));
        let mut pace = WallTarget::new(5000, ms(200));
        pace.observe(ms(50));
        assert_eq!(pace.ponder_ms(2000, ms(2100), log.overlap_ms), 0);
        assert_eq!(pace.ponder_ms(3000, ms(2100), log.overlap_ms), 40);
        assert_eq!(pace.ponder_ms(8000, ms(5100), 0.0), 0);
        assert_eq!(WallTarget::new(0, ms(100)).ponder_ms(2000, ms(500), 0.0), 0);
    }

    #[test]
    fn wall_target_debits_actual_http_once_and_never_extends_compute() {
        let obs = serde_json::json!({"exam":{"turn":2, "limit":10}});
        let ms = Duration::from_millis;
        let mut pacing = WallTarget::new(5000, ms(200));
        assert_eq!(pacing.compute_ms(5000, &obs, 0), 2634);
        pacing.observe(ms(50));
        assert_eq!(pacing.compute_ms(5000, &obs, 32), 2757);
        assert_eq!(pacing.compute_ms(2000, &obs, 32), 2000);
        assert_eq!(pacing.compute_ms(5000, &obs, 100), 5000 - 250 - 3900 - 167);
        pacing.observe(ms(600));
        assert_eq!(pacing.step, Some(Duration::from_micros(62_500)));
        assert_eq!(pacing.compute_ms(5000, &obs, 20), 2509);
        pacing.observe(ms(6000));
        assert_eq!(pacing.compute_ms(5000, &obs, 1), 1);
        assert_eq!(WallTarget::new(0, ms(6000)).compute_ms(5000, &obs, 0), 5000);
    }

    #[test]
    fn slow_open_does_not_starve_the_first_plan_or_renew_its_budget() {
        let ms = Duration::from_millis;
        let obs = serde_json::json!({"exam":{"turn":3, "limit":12}});
        let mut pacing = WallTarget::new(5000, ms(1166));
        pacing.observe(ms(99));
        pacing.observe(ms(418));
        assert_eq!(pacing.compute_ms(5000, &obs, 0), 714);
        for delay in [105, 406, 408, 515] {
            pacing.observe(ms(delay));
            assert_eq!(pacing.compute_ms(5000, &obs, 0), 714);
        }
        assert_eq!(pacing.compute_ms(300, &obs, 0), 300);
        assert_eq!(pacing.compute_ms(5000, &obs, 30), 1);
        assert_eq!(WallTarget::new(20_000, ms(21_000)).compute_ms(5000, &obs, 0), 750);
    }

    #[test]
    fn long_opening_can_finish_without_replenishing_the_whole_episode() {
        // Nine moves on turn one of a twelve-turn exam spent the ordinary
        // 600 ms floor before the next screen could certify a plan.
        let ms = Duration::from_millis;
        let obs = serde_json::json!({"exam":{"turn":1, "limit":12}});
        let mut pace = WallTarget::new(4200, ms(292));
        let mut tracker = ObsTracker::default();
        for rtt in [75, 74, 188, 52, 54, 57, 56, 56, 57] {
            pace.observe(ms(rtt));
        }
        let elapsed = pace.spent + ms(599);
        assert_eq!(pace.compute_ms(3000, &obs, 0), 600);
        assert_eq!(pace.decision_ms(3000, &obs, &tracker, elapsed), 600);
        tracker.seed_tracker.initialized = true;
        assert_eq!(pace.decision_ms(3000, &obs, &tracker, elapsed), 919);
        assert_eq!(pace.decision_ms(650, &obs, &tracker, elapsed), 650);
        assert_eq!(pace.decision_ms(3000, &obs, &tracker, pace.spent + ms(220)), 600);
        for stall in [200, 2000, 3000] {
            pace.observe(ms(stall));
            assert_eq!(pace.decision_ms(3000, &obs, &tracker, pace.spent + ms(599)), 919);
            assert_eq!(pace.decision_ms(3000, &obs, &tracker, pace.spent + ms(1300)), 1050);
        }
        tracker.seed_tracker.failed = true;
        assert_eq!(pace.decision_ms(3000, &obs, &tracker, pace.spent + ms(700)), 600);
        tracker.seed_tracker.failed = false;
        tracker.open_plan.commands_at_search = 12;
        assert_eq!(pace.decision_ms(3000, &obs, &tracker, pace.spent + ms(700)), 600);
        tracker.open_plan.commands_at_search = 0;
        assert_eq!(WallTarget::new(0, ms(0)).decision_ms(3000, &obs, &tracker, elapsed), 3000);
        assert_eq!(WallTarget::new(9000, ms(8700)).decision_ms(3000, &obs, &tracker, ms(9900)), 1100);
    }

    #[test]
    fn receipt_tracks_lock_and_loss_without_exporting_candidates() {
        let mut stats = SeedSearch::default();
        let mut tracker = ObsTracker::default();
        let mut d = crate::Decision {
            action: serde_json::json!(["end"]),
            meta: serde_json::json!({}),
            elapsed_ms: 35.0,
            rollouts: 0,
            early_stop: true,
        };
        stats.observe(&tracker, &d);
        tracker.seed_tracker.scan_ms = 21.5;
        tracker.seed_tracker.lock_turn = Some(2);
        tracker.seed_tracker.locked_seed = Some(1_234_567);
        d.meta = serde_json::json!({"planScore":71});
        d.early_stop = false;
        stats.observe(&tracker, &d);
        d.meta["planScore"] = 90.into();
        d.early_stop = true;
        stats.observe(&tracker, &d);
        tracker.seed_tracker = Default::default();
        d.meta = serde_json::json!({});
        stats.observe(&tracker, &d);
        let v = serde_json::to_value(&stats).unwrap();
        assert_eq!(v, serde_json::json!({
            "firstLockTurn":2, "beforePlanMs":35.0, "scanMs":21.5, "retired":true,
            "firstPlanScore":71, "lastPlanScore":90, "searchCount":1
        }));
        d.early_stop = false;
        d.meta = serde_json::json!({"planScore":91, "independentAgreement":true});
        stats.observe(&tracker, &d);
        stats.observe(&tracker, &d);
        assert_eq!(serde_json::to_value(stats).unwrap()["agreementAtSearch"], 2);
    }

    #[test]
    fn fresh_log_cannot_skip_a_new_eval_and_resume_retries_incomplete_rows() {
        let path = std::env::temp_dir().join(format!("seedlock-log-{}.jsonl", std::process::id()));
        let mut log = OpenOptions::new().create_new(true).write(true).open(&path).unwrap();
        writeln!(log, "{}", serde_json::json!({"id":"A","slot":0,"score":100,"finished":true})).unwrap();
        write!(log, "{}", serde_json::json!({"evalId":"same","id":"B","slot":0,"score":0,"finished":false})).unwrap();
        drop(log);
        assert!(prior_receipts(Some(&path), None).is_err());
        assert!(prior_receipts(Some(&path), Some("wrong")).is_err());
        let (rows, needs_separator) = prior_receipts(Some(&path), Some("same")).unwrap();
        assert!(needs_separator);
        assert_eq!(rows.len(), 1);
        let mut info = serde_json::json!({"done":[{"id":"A","slot":0,"score":100.0}]});
        match_completed(&rows, &info).unwrap();
        info["done"][0]["score"] = 80.into();
        assert!(match_completed(&rows, &info).is_err());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn invalid_hosted_policy_precedes_token_network_and_output() {
        const CHILD: &str = "GAKUMAS_PREFLIGHT_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "hosted::tests::invalid_hosted_policy_precedes_token_network_and_output",
                    "--nocapture"])
                .env(CHILD, "1").env_remove("GKBENCH_TOKEN").output().unwrap();
            assert!(result.status.success(), "{}\n{}", String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr));
            return;
        }
        assert!(std::env::var_os("GKBENCH_TOKEN").is_none());
        use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        let idx = BenchMasterIndex::build(std::sync::Arc::new(
            Master::from_pack(data!({"version":2,"tables":tables,"rules":{}})).unwrap()));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let dir = std::env::temp_dir().join(format!("hosted-preflight-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let out = dir.join("out.jsonl");
        fs::write(&out, b"existing evaluation\n").unwrap();
        for (mode, message) in [("hybrid", "unsupported mode"), ("nn", "requires --nn-model")] {
            let cfg = HostedConfig {
                base_url: format!("http://{}", listener.local_addr().unwrap()),
                mode: "dev".into(), confirm_formal: false, set: "test".into(),
                label: String::new(), family: String::new(), seeds: 1, step_seconds: 5.0,
                wall_ms: 0, max_episodes: 1, only: Vec::new(), resume_eval_id: None,
                pimc: PimcConfig { mode: mode.into(), ..Default::default() },
            };
            let err = run_hosted_eval(&idx, &cfg, Some(&out)).unwrap_err();
            assert!(err.contains(message), "{err}");
            assert_eq!(fs::read(&out).unwrap(), b"existing evaluation\n");
            assert_eq!(listener.accept().unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
