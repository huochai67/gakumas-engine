//! Online Hosted Evaluation client for `https://gakumas.wiki` (`gakumas-bench`).
//!
//! Anti-spam & safety guardrails:
//!   - Reads `GKBENCH_TOKEN` from environment ONLY; never writes or logs the token.
//!   - `--mode dev` (default) locks a single reusable debug `mergeKey` (`gakumas-engine-pimc-dev`,
//!     fixed params, capped to <= 4 episodes by default) so repeated alignment checks overwrite
//!     one single dev row without polluting the leaderboard.
//!   - `--mode formal` requires explicit `confirm_formal = true`, a non-empty `family`, and `label`.
//!   - Automatically clamps local think budget to leave safe RTT headroom below `step_seconds`.
mod journal;
mod ponder;
use journal::{match_completed, prior_receipts, HostedReceipt, SeedSearch};
use ponder::PonderLog;
use crate::policy::{decide_action, ObsTracker, PimcConfig};
use crate::problem::BenchMasterIndex;
use crate::runner::EpisodeRow;
use engine_core::R;
use serde_json::Value;
use std::collections::HashSet;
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
    // Starting an eval, claiming a slot and playing a command all change
    // server state. If the reply is lost, another POST may play the same
    // slot on a *different* hand. Only repeat idempotent operations.
    let max_attempts = if matches!(method, "GET" | "DELETE") { backoffs_ms.len() + 1 } else { 1 };
    let endpoint = if path.starts_with("/api/episodes/") {
        if path.ends_with("/step") { "/api/episodes/:id/step" } else { "/api/episodes/:id" }
    } else { path };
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
                    .map_err(|e| format!("{method} {endpoint} read body: {e}"))?;
                return serde_json::from_str(&text)
                    .map_err(|e| format!("{method} {endpoint} invalid JSON: {e}"));
            }
            Err(ureq::Error::Status(code, r)) => {
                // The response may quote the private episode handle or request.
                let _ = r.into_string();
                last_err = format!("{method} {endpoint} -> HTTP {code}");
                let retryable = matches!(code, 429 | 502 | 503 | 504);
                if retryable && attempt + 1 < max_attempts {
                    eprintln!(
                        "Transient HTTP {code} on {method} {endpoint}, retrying ({}/{})...",
                        attempt + 1,
                        max_attempts - 1
                    );
                    std::thread::sleep(Duration::from_millis(backoffs_ms[attempt]));
                    continue;
                }
                return Err(last_err);
            }
            Err(ureq::Error::Transport(e)) => {
                // ureq's Display includes the full URL. Keep only the error category.
                last_err = format!("{method} {endpoint} transport error: {:?}", e.kind());
                if attempt + 1 < max_attempts {
                    eprintln!(
                        "Transient {last_err}, retrying ({}/{})...",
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

// UIObs carries the zero-based decision index. A response for a later
// decision cannot be authenticated as the successor of our command.
fn check_next_step(reply: &Value, sent: usize) -> R<()> {
    if let Some(index) = reply.pointer("/obs/i") {
        if index.as_u64() != Some(sent as u64) {
            return Err(format!("expected observation {sent}, received {index}; no action resent"));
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
        let mut request_log = out_path.map(|p| (p, Vec::new()));
        let ep_id = open
            .get("episode")
            .and_then(Value::as_str)
            .ok_or("POST episodes missing `episode` id")?
            .to_owned();
        let mut obs = open.get("obs").cloned().unwrap_or(Value::Null);
        let loadout = open.get("loadout").cloned().unwrap_or(Value::Null);
        let mut tracked = ObsTracker::for_hosted(ep_t0, cfg.wall_ms, open_elapsed);
        let mut current = pimc.clone();
        let mut ponder = PonderLog::default();
        let mut previous_ponder_ms = 0.0;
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
            current.episode_ms = tracked.foreground_ms(pimc.episode_ms, &obs);
            let predicted = SeedSearch::forecast(&tracked);
            let mut dec = match decide_action(idx, &obs, &loadout, &mut tracked, &mut world_rng, &current) {
                Ok(d) => d,
                Err(e) => {
                    let _ = api_request(&agent, &cfg.base_url, &token, "DELETE", &format!("/api/episodes/{ep_id}"), None);
                    err_msg = Some(e);
                    break;
                }
            };
            step_ms.push((dec.elapsed_ms * 100.0).round() / 100.0);
            if let Some(stats) = &mut seed_search {
                stats.observe(&tracked, &dec, step_ms.len() - 1, &obs, predicted);
            }
            total_rollouts += dec.rollouts;
            if dec.meta["ponderImproved"] == true { ponder.improved += 1; }
            if dec.meta["ponderPaused"] == true { ponder.pauses += 1; }
            if previous_ponder_ms > 0.0 { dec.meta["previousPonderMs"] = previous_ponder_ms.into(); }
            tracked.record_action(&obs, &dec.action);
            let spare_ms = tracked.ponder_ms(pimc.episode_ms);
            let job = if tracked.skipped_ponder(spare_ms) {
                ponder.skipped += 1;
                None
            } else if spare_ms >= 10 {
                let seed = world_rng.wrapping_add((step_ms.len() as u32).wrapping_mul(0x9e37_79b9));
                tracked.ponder_job(&pimc, spare_ms, seed)
            } else { None };
            let reply = ponder.send(job, || api_request(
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
            previous_ponder_ms = reply.search_ms;
            tracked.note_round_trip(reply.elapsed, reply.overlap);
            if let Some((_, steps)) = &mut request_log { steps.push(reply.elapsed.as_secs_f64() * 1000.0); }
            if let Some((route, agreed)) = reply.quote {
                total_rollouts += route.rollouts;
                ponder.rollouts += route.rollouts;
                tracked.open_plan.offer(route, agreed);
            }
            let rep = match reply.response {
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
                if let Some(steps) = rep.pointer("/final/decisions") {
                    if steps.as_u64() != Some(step_ms.len() as u64) {
                        err_msg = Some(format!("server finished with {steps} commands for {} decisions", step_ms.len()));
                    }
                }
                final_score = rep
                    .pointer("/final/score")
                    .or_else(|| rep.get("score"))
                    .and_then(Value::as_i64)
                    .unwrap_or(0) as i32;
                break;
            }
            if let Err(e) = check_next_step(&rep, step_ms.len()) {
                let _ = api_request(&agent, &cfg.base_url, &token, "DELETE", &format!("/api/episodes/{ep_id}"), None);
                err_msg = Some(e);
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
        if let Some((path, requests)) = request_log {
            let receipt = HostedReceipt {
                row: &row,
                eval_id: &eval_id,
                open_request_ms: open_elapsed.as_secs_f64() * 1000.0,
                step_request_ms: &requests,
                seed_search: seed_search.as_ref(),
                ponder: (cfg.wall_ms > 0).then_some(&ponder),
            };
            receipt.append(path, &mut needs_separator)?;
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
        if !row.finished {
            eprintln!("Unfinished slot {}#{}. Resume evaluation {eval_id} to retry unfinished slots.", row.id, row.slot);
        }
        rows.push(row);
    }

    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn never_repeat_a_post_with_an_uncertain_result() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;

        // Emulate a judge that already applied the POST but dropped its
        // reply, and a gateway that returned 502 after forwarding it.
        for status in [None, Some("502 Bad Gateway")] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let root = format!("http://{}", listener.local_addr().unwrap());
            let agent = ureq::AgentBuilder::new().timeout(Duration::from_millis(800)).build();
            std::thread::scope(|scope| {
                let worker = scope.spawn(|| {
                    let (mut socket, _) = listener.accept().unwrap();
                    socket.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                    let mut input = BufReader::new(&socket);
                    let mut len = None;
                    loop {
                        let mut line = String::new();
                        assert_ne!(input.read_line(&mut line).unwrap(), 0);
                        if line == "\r\n" { break; }
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            len = Some(v.trim().parse::<usize>().unwrap());
                        }
                    }
                    let mut body = vec![0; len.unwrap()];
                    input.read_exact(&mut body).unwrap();
                    let request: Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(request["action"], serde_json::json!(["play", 1]));
                    if let Some(code) = status {
                        write!(socket, "HTTP/1.1 {code}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                    }
                });
                let action = serde_json::json!({"action":["play",1]});
                let result = api_request(&agent, &root, "fixture", "POST", "/api/episodes/private-name/step", Some(&action));
                worker.join().unwrap();
                let error = result.unwrap_err();
                assert!(!error.contains("private-name"));
                assert!(error.contains(if status.is_none() { "transport error" } else { "HTTP 502" }));
            });
            listener.set_nonblocking(true).unwrap();
            assert_eq!(listener.accept().unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
        }
    }

    #[test]
    fn never_use_an_out_of_sequence_observation_for_the_next_play() {
        assert!(check_next_step(&serde_json::json!({"obs":{"i":3}}), 3).is_ok());
        assert!(check_next_step(&serde_json::json!({"obs":{}}), 3).is_ok());
        for index in [2, 4] {
            assert!(check_next_step(&serde_json::json!({"obs":{"i":index}}), 3).is_err());
        }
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
