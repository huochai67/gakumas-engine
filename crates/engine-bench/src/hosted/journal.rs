//! Append-only local episode receipts. Resume only against matching scores.
use crate::policy::{open_plan::{PlanStatus, PonderRequest, PonderUpdate}, DecisionEvent, SeedEvent};
use crate::EpisodeRow;
use engine_core::R;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::Duration;

// Only the local Hosted JSONL has request clocks. Its flattened episode fields
// remain the same ones read by resume and the common offline comparison tools.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct HostedReceipt<'a> {
    #[serde(flatten)]
    pub(super) row: &'a EpisodeRow,
    pub(super) eval_id: &'a str,
    pub(super) open_request_ms: f64,
    pub(super) step_request_ms: &'a [f64],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) seed_search: Option<&'a SeedSearch>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) ponder: Option<&'a PonderLog>,
}

impl HostedReceipt<'_> {
    pub(super) fn append(&self, path: &Path, needs_separator: &mut bool) -> R<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        // Build a complete line before appending. In particular a serialization
        // failure cannot leave a partial receipt that blocks the next resume.
        let mut line = Vec::new();
        if *needs_separator {
            line.push(b'\n');
        }
        serde_json::to_writer(&mut line, self).map_err(|e| e.to_string())?;
        line.push(b'\n');
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut file| file.write_all(&line))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        *needs_separator = false;
        Ok(())
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Loss {
    // First observation that could no longer be authenticated, zero based.
    step: usize,
    turn: Option<i64>,
    reason: Option<&'static str>,
    predicted_score: Option<i32>,
    observed_score: Option<i64>,
}

/// Local telemetry only. No candidate keys, deck orders or unplayed commands.
#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct SeedSearch {
    first_lock_turn: Option<i32>,
    last_plan_score: Option<i32>,
    first_plan_score: Option<i32>,
    search_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    agreement_at_search: Option<usize>,
    before_plan_ms: f64,
    scan_ms: f64,
    retired: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    loss: Option<Loss>,
}

impl SeedSearch {
    pub(super) fn observe(&mut self, event: SeedEvent, elapsed_ms: f64, step: usize, obs: &Value) {
        self.scan_ms = self.scan_ms.max(event.scan_ms);
        if let Some(turn) = event.lock_turn {
            self.first_lock_turn.get_or_insert(turn);
        } else if self.first_lock_turn.is_some() && !self.retired {
            self.retired = true;
            self.loss = Some(Loss {
                step,
                turn: obs["exam"]["turn"].as_i64(),
                reason: match event.decision {
                    DecisionEvent::Public(cause) => Some(cause),
                    _ => None,
                },
                predicted_score: event.predicted_score,
                observed_score: obs["num"]["score"].as_i64(),
            });
        }
        if let DecisionEvent::Plan(plan) = event.decision {
            self.first_plan_score.get_or_insert(plan.score);
            self.last_plan_score = Some(plan.score);
            self.search_count += usize::from(plan.searched());
            if plan.status == PlanStatus::ForegroundPaused {
                self.agreement_at_search.get_or_insert(self.search_count);
            }
        } else if self.first_plan_score.is_none() {
            self.before_plan_ms += elapsed_ms;
        }
    }
}

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct PonderLog {
    attempts: usize,
    improved: usize,
    pauses: usize,
    skipped: usize,
    search_ms: f64,
    overlap_ms: f64,
    rollouts: u64,
}

impl PonderLog {
    pub(super) fn observe(&mut self, decision: DecisionEvent, request: &PonderRequest) {
        if let DecisionEvent::Plan(plan) = decision {
            match plan.ponder {
                PonderUpdate::Improved => self.improved += 1,
                PonderUpdate::Paused => self.pauses += 1,
                PonderUpdate::None => (),
            }
        }
        if matches!(request, PonderRequest::Skipped) { self.skipped += 1; }
    }

    pub(super) fn account(&mut self, search_ms: Option<f64>, overlap: Duration, rollouts: u64) {
        // Count completed workers, including those that returned no quote.
        let Some(search_ms) = search_ms else { return; };
        self.attempts += 1;
        self.search_ms += search_ms;
        self.overlap_ms += overlap.as_secs_f64() * 1000.0;
        self.rollouts += rollouts;
    }
}

/// A new hosted run gets a distinct server-side eval. Never let stale
/// (problem, slot) keys from another log silently skip the new evaluation.
/// Keep the raw attempts in the journal, retry unfinished slots on resume.
pub(super) fn prior_receipts(path: Option<&Path>, resume: Option<&str>) -> R<(Vec<EpisodeRow>, bool)> {
    let Some(path) = path else {
        return Ok((Vec::new(), false));
    };
    if !path.try_exists().map_err(|e| format!("{}: {e}", path.display()))? {
        return Ok((Vec::new(), false));
    }
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("expected a file at {}", path.display()));
    }
    if meta.len() == 0 {
        return Ok((Vec::new(), false));
    }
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
        if line.trim().is_empty() {
            continue;
        }
        let Logged { eval_id, row } =
            serde_json::from_str(line).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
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
pub(super) fn match_completed(rows: &[EpisodeRow], info: &Value) -> R<()> {
    let Some(done) = info["done"].as_array() else {
        return Ok(());
    };
    let scores: HashMap<_, _> = done
        .iter()
        .filter_map(|d| Some(((d["id"].as_str()?, d["slot"].as_u64()?), d["score"].as_f64()?)))
        .collect();
    for row in rows {
        if scores.get(&(row.id.as_str(), row.slot as u64)) != Some(&f64::from(row.score)) {
            return Err(format!(
                "receipt {}#{} does not match the completed slots in the requested evaluation",
                row.id, row.slot
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receipt_tracks_lock_and_loss_without_exporting_candidates() {
        use crate::policy::open_plan::PlanEvent;
        use engine_core::search::open::OpenDecisionSource::{PlanCache, PlanReplan, PlanSolve};
        let mut stats = SeedSearch::default();
        let mut event = SeedEvent {
            decision: DecisionEvent::Public("awaiting-lock"), lock_turn: None,
            scan_ms: 0.0, predicted_score: None,
        };
        stats.observe(event, 35.0, 0, &Value::Null);
        event.scan_ms = 21.5;
        event.lock_turn = Some(2);
        let mut plan = PlanEvent { source: PlanSolve, score: 71, status: PlanStatus::Active, ponder: PonderUpdate::None };
        event.decision = DecisionEvent::Plan(plan);
        stats.observe(event, 50.0, 1, &Value::Null);
        plan.source = PlanCache;
        plan.score = 90;
        plan.ponder = PonderUpdate::Improved;
        event.decision = DecisionEvent::Plan(plan);
        stats.observe(event, 0.2, 2, &Value::Null);
        let mut ponder = PonderLog::default();
        ponder.observe(event.decision, &PonderRequest::Idle);
        event.decision = DecisionEvent::Public("public-contradiction");
        event.lock_turn = None;
        event.predicted_score = Some(56);
        event.scan_ms = 0.0;
        let obs = serde_json::json!({"exam":{"turn":3}, "num":{"score":54}});
        stats.observe(event, 25.0, 3, &obs);
        stats.observe(event, 25.0, 4, &Value::Null);
        let v = serde_json::to_value(&stats).unwrap();
        assert_eq!(
            v,
            serde_json::json!({
                "firstLockTurn":2, "beforePlanMs":35.0, "scanMs":21.5, "retired":true,
                "loss":{"step":3,"turn":3,"reason":"public-contradiction","predictedScore":56,"observedScore":54},
                "firstPlanScore":71, "lastPlanScore":90, "searchCount":1
            })
        );
        plan.status = PlanStatus::PonderPaused;
        plan.ponder = PonderUpdate::Paused;
        event.decision = DecisionEvent::Plan(plan);
        stats.observe(event, 0.2, 5, &Value::Null);
        ponder.observe(event.decision, &PonderRequest::Skipped);
        ponder.account(Some(35.0), Duration::from_millis(35), 53);
        ponder.account(Some(100.0), Duration::from_millis(50), 0);
        ponder.account(Some(10.0), Duration::ZERO, 12);
        ponder.account(None, Duration::ZERO, 0);
        assert_eq!(serde_json::to_value(ponder).unwrap(), serde_json::json!({
            "attempts":3, "improved":1, "pauses":1, "skipped":1,
            "searchMs":145.0, "overlapMs":85.0, "rollouts":65
        }));
        plan.source = PlanReplan;
        plan.status = PlanStatus::ForegroundPaused;
        plan.ponder = PonderUpdate::None;
        event.decision = DecisionEvent::Plan(plan);
        stats.observe(event, 40.0, 6, &Value::Null);
        assert_eq!(serde_json::to_value(stats).unwrap()["agreementAtSearch"], 2);
    }

    #[test]
    fn fresh_log_cannot_skip_a_new_eval_and_resume_retries_incomplete_rows() {
        let path = std::env::temp_dir().join(format!("seedlock-log-{}.jsonl", std::process::id()));
        let mut log = OpenOptions::new().create_new(true).write(true).open(&path).unwrap();
        writeln!(log, "{}", serde_json::json!({"id":"A","slot":0,"score":100,"finished":true})).unwrap();
        write!(log, "{}", serde_json::json!({"evalId":"same","id":"B","slot":0,"score":0,"finished":false}))
            .unwrap();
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
        let mut retry = rows[0].clone();
        retry.id = "B".to_owned();
        let receipt = HostedReceipt {
            row: &retry,
            eval_id: "same",
            open_request_ms: 12.0,
            step_request_ms: &[],
            seed_search: None,
            ponder: None,
        };
        let mut gap = needs_separator;
        receipt.append(&path, &mut gap).unwrap();
        assert!(!gap);
        let (rows, newline) = prior_receipts(Some(&path), Some("same")).unwrap();
        assert_eq!(rows.len(), 2);
        assert!(!newline);
        assert_eq!(rows[1].id, "B");
        fs::remove_file(path).unwrap();
    }
}
