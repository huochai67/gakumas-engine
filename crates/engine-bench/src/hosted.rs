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
use crate::runner::{load_jsonl_rows, EpisodeRow};
use engine_core::R;
use serde_json::Value;
use std::collections::HashSet;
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
    open_request_ms: f64,
    step_request_ms: &'a [f64],
}

pub fn run_hosted_eval(
    idx: &BenchMasterIndex,
    cfg: &HostedConfig,
    out_path: Option<&Path>,
) -> R<Vec<EpisodeRow>> {
    cfg.pimc.validate()?;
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
    let family = if cfg.family.is_empty() {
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
        let params = if is_dev {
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
                "Public replay seed inference, paired terminal root pricing and resource-timed route search",
                vec![
                    "Seed track. Blockwise schedule/hand matching and public replay only; no private judge handle.".to_owned(),
                    format!("Independent deals confirm public root choices; locked workers cross setup/conversion policies and retime individual drink uses. Only replayed terminal routes are kept. Wall-clock admission includes transport; nominal {} ms, {} workers.", pimc.budget_ms, pimc.threads),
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

    let mut done_keys: HashSet<(String, usize)> = HashSet::new();
    let mut rows = Vec::new();
    if let Some(p) = out_path {
        if p.is_file() {
            rows = load_jsonl_rows(p)?;
            for r in &rows {
                done_keys.insert((r.id.clone(), r.slot));
            }
        }
    }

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
        if pimc.mode == "seedlock-fast" {
            tracked.note_open_round_trip(open_elapsed);
        }
        tracked.seed_tracker.online_hosted = true;
        // Public comparisons must not depend on an evaluation's slot number,
        // even as a source of artificial randomness. Match LocalJudge's tape.
        let mut world_rng = crate::policy::PUBLIC_TAPE_START;
        let mut step_ms = Vec::new();
        let mut total_rollouts = 0u64;
        let mut final_score = 0i32;
        let mut finished = false;
        let mut err_msg = None;

        for _ in 0..300 {
            tracked.observe(&obs);
            let dec = match decide_action(idx, &obs, &loadout, &mut tracked, &mut world_rng, &pimc) {
                Ok(d) => d,
                Err(e) => {
                    let _ = api_request(&agent, &cfg.base_url, &token, "DELETE", &format!("/api/episodes/{ep_id}"), None);
                    err_msg = Some(e);
                    break;
                }
            };
            step_ms.push((dec.elapsed_ms * 100.0).round() / 100.0);
            total_rollouts += dec.rollouts;
            tracked.record_action(&obs, &dec.action);
            let track_rtt = pimc.mode == "seedlock-fast";
            let sent = (track_rtt || request_log.is_some()).then(Instant::now);
            let response = api_request(
                &agent,
                &cfg.base_url,
                &token,
                "POST",
                &format!("/api/episodes/{ep_id}/step"),
                Some(&serde_json::json!({
                    "action": dec.action,
                    "meta": dec.meta,
                    "client_ms": (dec.elapsed_ms * 100.0).round() / 100.0,
                })),
            );
            if let Some(sent) = sent {
                let elapsed = sent.elapsed();
                if track_rtt && response.is_ok() { tracked.note_round_trip(elapsed); }
                if let Some((_, _, steps)) = &mut request_log { steps.push(elapsed.as_secs_f64() * 1000.0); }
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
            over_steps: 0,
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
            let receipt = HostedReceipt { row: &row, open_request_ms: open.as_secs_f64() * 1000.0, step_request_ms: &requests };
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
                max_episodes: 1, only: Vec::new(), resume_eval_id: None,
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
