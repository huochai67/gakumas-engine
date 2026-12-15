//! Append-only local episode receipts. Resume only against matching scores.
use super::ponder::PonderLog;
use crate::{EpisodeRow, ObsTracker};
use engine_core::R;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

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
    reason: Option<String>,
    predicted_score: Option<i32>,
    observed_score: Option<i64>,
}

/// Local telemetry only. No candidate keys, deck orders or unplayed commands.
#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct SeedSearch {
    first_lock_turn: Option<i32>,
    last_plan_score: Option<i64>,
    first_plan_score: Option<i64>,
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
    // A pending Select has no unique predicted successor yet.
    pub(super) fn forecast(tracker: &ObsTracker) -> Option<i32> {
        let seed = &tracker.seed_tracker;
        if seed.waiting_for_select() {
            return None;
        }
        Some(seed.locked_engine.as_ref()?.score_of())
    }

    pub(super) fn observe(
        &mut self,
        tracker: &ObsTracker,
        decision: &crate::Decision,
        step: usize,
        obs: &Value,
        predicted_score: Option<i32>,
    ) {
        self.scan_ms = self.scan_ms.max(tracker.seed_tracker.scan_ms);
        if let Some(turn) = tracker.seed_tracker.lock_turn {
            self.first_lock_turn.get_or_insert(turn);
        } else if self.first_lock_turn.is_some() && !self.retired {
            self.retired = true;
            self.loss = Some(Loss {
                step,
                turn: obs["exam"]["turn"].as_i64(),
                reason: decision.meta["publicCause"].as_str().map(str::to_owned),
                predicted_score,
                observed_score: obs["num"]["score"].as_i64(),
            });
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
        let mut stats = SeedSearch::default();
        let mut tracker = ObsTracker::default();
        let mut d = crate::Decision {
            action: serde_json::json!(["end"]),
            meta: serde_json::json!({}),
            elapsed_ms: 35.0,
            rollouts: 0,
            early_stop: true,
        };
        stats.observe(&tracker, &d, 0, &Value::Null, None);
        tracker.seed_tracker.scan_ms = 21.5;
        tracker.seed_tracker.lock_turn = Some(2);
        tracker.seed_tracker.locked_seed = Some(1_234_567);
        d.meta = serde_json::json!({"planScore":71});
        d.early_stop = false;
        stats.observe(&tracker, &d, 0, &Value::Null, None);
        d.meta["planScore"] = 90.into();
        d.early_stop = true;
        stats.observe(&tracker, &d, 0, &Value::Null, None);
        tracker.seed_tracker = Default::default();
        d.meta = serde_json::json!({"publicCause":"public-contradiction"});
        let obs = serde_json::json!({"exam":{"turn":3}, "num":{"score":54}});
        stats.observe(&tracker, &d, 3, &obs, Some(56));
        stats.observe(&tracker, &d, 4, &Value::Null, None);
        let v = serde_json::to_value(&stats).unwrap();
        assert_eq!(
            v,
            serde_json::json!({
                "firstLockTurn":2, "beforePlanMs":35.0, "scanMs":21.5, "retired":true,
                "loss":{"step":3,"turn":3,"reason":"public-contradiction","predictedScore":56,"observedScore":54},
                "firstPlanScore":71, "lastPlanScore":90, "searchCount":1
            })
        );
        d.early_stop = false;
        d.meta = serde_json::json!({"planScore":91, "independentAgreement":true});
        stats.observe(&tracker, &d, 0, &Value::Null, None);
        stats.observe(&tracker, &d, 0, &Value::Null, None);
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
