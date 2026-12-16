//! Offline contest orchestration. Only owned, serialized game data crosses this boundary.
mod audit;
mod battle;
pub mod model;
mod optimize;
mod simulation;

use engine_core::{native_auto::NativeAuto, Master, R};
use model::{PvpRules, Request};
use serde_json::Value;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

struct Context<'a> {
    master: Arc<Master>,
    ai: Option<NativeAuto>,
    deadline: Instant,
    cancelled: &'a (dyn Fn() -> bool + Sync),
}

impl Context<'_> {
    fn check(&self) -> R<()> {
        if (self.cancelled)() {
            return Err("contest cancelled".into());
        }
        if Instant::now() >= self.deadline {
            return Err("contest time budget exceeded".into());
        }
        Ok(())
    }
}

/// Plain pvp_state, a CLI `call` response, or a CLI `eval` response.
pub fn unpack_capture(value: &mut Value) -> R<()> {
    if value["ok"] == false || value["data"]["ok"] == false {
        return Err("cannot import a failed pvp_state response".into());
    }
    if let Some(data) = value.get_mut("data") {
        *value = data
            .get_mut("result")
            .map(Value::take)
            .unwrap_or_else(|| data.take());
    }
    Ok(())
}

/// Normalize transport envelopes once, before a caller selects a local Master.
/// The JSON stays owned until it is moved into the typed request on the worker.
pub struct Input(Value);

impl Input {
    pub fn new(mut input: Value) -> R<Self> {
        let fields = input
            .as_object_mut()
            .ok_or("expected a contest request object")?;
        let mode = fields.entry("mode").or_insert_with(|| "simulate".into());
        if !matches!(
            mode.as_str(),
            Some("simulate" | "play" | "predict" | "replay" | "verify" | "optimize")
        ) {
            return Err(format!("unknown contest mode {mode}"));
        }
        if !fields.contains_key("snapshot") {
            return Err("missing contest snapshot".into());
        }
        for field in ["snapshot", "preview", "rules"] {
            if let Some(value) = fields.get_mut(field) {
                unpack_capture(value)?;
            }
        }
        if let Some(rules) = fields.get_mut("rules") {
            if let Some(inner) = rules.get_mut("rules") {
                *rules = inner.take();
            }
        }
        Ok(Self(input))
    }

    pub fn master_hash(&self) -> R<&str> {
        let request = &self.0;
        let snapshot = &request["snapshot"];
        fn hash<'a>(source: &'a Value, label: &str) -> R<&'a str> {
            source["masterHash"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("missing {label}.masterHash"))
        }
        let expected = match request["mode"].as_str() {
            Some("predict" | "replay" | "verify") => hash(&snapshot["battle"], "snapshot.battle")?,
            _ => hash(&snapshot["rules"], "snapshot.rules")?,
        };
        for (source, name) in [
            (&snapshot["battle"], "snapshot.battle"),
            (&snapshot["rules"], "snapshot.rules"),
            (&request["rules"], "rules"),
            (&request["preview"]["rules"], "preview.rules"),
        ] {
            if !source.is_null() && hash(source, name)? != expected {
                return Err(format!("{name}.masterHash differs from contest snapshot"));
            }
        }
        Ok(expected)
    }
}

fn parse(input: Input) -> R<Request> {
    let req: Request =
        serde_json::from_value(input.0).map_err(|e| format!("invalid contest request: {e}"))?;
    if req.mode == "verify" {
        if req.preview.is_none() || req.rival.is_none() || req.rules.is_some() {
            return Err(
                "verify requires --preview and --rival, and uses the preview's rules".into(),
            );
        }
    } else if req.preview.is_some() {
        return Err("--preview is only valid for verify".into());
    }
    if !(1..=65536).contains(&req.samples) {
        return Err("samples must be 1..65536".into());
    }
    if !(1..=64).contains(&req.threads) {
        return Err("threads must be 1..64".into());
    }
    if !(1..=3600000).contains(&req.budget_ms) {
        return Err("budgetMs must be 1..3600000".into());
    }
    if !(1..=4096).contains(&req.candidate_limit) {
        return Err("candidateLimit must be 1..4096".into());
    }
    if req
        .rival
        .as_deref()
        .is_some_and(|s| !matches!(s, "high" | "middle" | "low"))
    {
        return Err("rival must be high, middle or low".into());
    }
    Ok(req)
}

fn validate<'a>(master: &Master, req: &'a Request) -> R<&'a PvpRules> {
    let snapshot = &req.snapshot;
    let historical = matches!(req.mode.as_str(), "predict" | "replay" | "verify");
    if !historical && req.rules.is_some() {
        return Err("preview must use the rules captured with the lineups".into());
    }
    let rules = if let Some(preview) = &req.preview {
        if preview.battle.is_some() {
            return Err("verify requires a pre-match preview, not a second result".into());
        }
        preview.rules.as_ref().ok_or("missing preview.rules")?
    } else {
        req.rules
            .as_ref()
            .or(snapshot.rules.as_ref())
            .ok_or("contest rules missing; import a matching rules snapshot")?
    };
    if rules.master_hash.is_empty() || master.master_version() != Some(rules.master_hash.as_str()) {
        return Err("contest masterHash differs from the loaded master pack".into());
    }
    if rules.app_version.is_empty()
        || rules.config_id.is_empty()
        || master.row("ExamSetting", &rules.exam_setting_id).is_null()
    {
        return Err("missing contest version, config or exam setting".into());
    }
    if req.mode != "replay" && rules.search_version != "V2" {
        return Err(format!(
            "unsupported native auto search {}",
            rules.search_version
        ));
    }
    if let Some(captured) = &snapshot.rules {
        if captured.master_hash != rules.master_hash
            || captured.app_version != rules.app_version
            || captured.config_id != rules.config_id
            || captured.exam_setting_id != rules.exam_setting_id
        {
            return Err("incompatible captured and supplied contest rules".into());
        }
    }
    if !matches!(rules.stages.len(), 1 | 3)
        || !(0..=1000).contains(&rules.exam_battle_first_rank_bonus_permil)
    {
        return Err("invalid contest stage count or first-place bonus".into());
    }
    for (i, stage) in rules.stages.iter().enumerate() {
        if stage.stage < 1
            || stage.stage as usize > rules.stages.len()
            || !(1..=64).contains(&stage.turn)
            || [stage.vocal, stage.dance, stage.visual]
                .iter()
                .any(|v| !(0..=1000000).contains(v))
            || rules.stages[..i].iter().any(|s| s.stage == stage.stage)
        {
            return Err(format!("invalid contest stage {}", stage.stage));
        }
    }
    if historical {
        let battle = snapshot
            .battle
            .as_ref()
            .ok_or("completed contest battle required")?;
        if !battle.is_valid_version
            || battle.master_hash != rules.master_hash
            || battle.app_version != rules.app_version
            || battle.exam_setting_id != rules.exam_setting_id
            || battle.stages.len() != rules.stages.len()
        {
            return Err("battle version or stage count differs from contest rules".into());
        }
    } else if snapshot.battle.is_some() {
        return Err("a completed battle is not a lineup preview".into());
    }
    Ok(rules)
}

/// One CPU-only job, one bounded executor. Never return rates for a partial batch.
pub fn run(master: Arc<Master>, input: Input, cancelled: &(dyn Fn() -> bool + Sync)) -> R<Value> {
    let start = Instant::now();
    let req = parse(input)?;
    let rules = validate(&master, &req)?;
    let mut ctx = Context {
        master,
        cancelled,
        deadline: start + Duration::from_millis(req.budget_ms),
        ai: None,
    };
    ctx.check()?;
    if req.mode != "replay" {
        ctx.ai = Some(NativeAuto::load(&ctx.master)?);
    }
    ctx.check()?;
    let workers = match req.mode.as_str() {
        "play" => 1,
        "replay" | "predict" | "verify" => req.threads.min(18),
        _ => req.threads.min(req.samples),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .stack_size(8 * 1024 * 1024)
        .build()
        .map_err(|e| format!("contest workers: {e}"))?;
    let mut output = pool.install(|| match req.mode.as_str() {
        "replay" | "predict" | "verify" => audit::run(&ctx, &req, rules),
        _ => simulation::run(&ctx, &req),
    })?;
    ctx.check()?;
    output["mode"] = Value::from(req.mode.as_str());
    output["masterHash"] = Value::from(rules.master_hash.as_str());
    output["experimental"] = Value::from(req.mode != "replay");
    output["elapsedMs"] = Value::from(start.elapsed().as_millis() as u64);
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn wrapped_captures_never_borrow_another_revision_or_hide_an_error() {
        let mut req = json!({
            "mode":"predict",
            "snapshot":{"ok":true,"data":{"result":{"battle":{"masterHash":"past"}}}},
            "rules":{"data":{"rules":{"masterHash":"now"}}}
        });
        assert!(Input::new(req.clone())
            .unwrap()
            .master_hash()
            .unwrap_err()
            .contains("rules.masterHash"));
        req["rules"]["data"]["rules"]["masterHash"] = json!("past");
        assert_eq!(
            Input::new(req.clone()).unwrap().master_hash().unwrap(),
            "past"
        );
        req["snapshot"]["data"]["result"]["rules"] = json!({"masterHash":"stale"});
        assert!(Input::new(req.clone())
            .unwrap()
            .master_hash()
            .unwrap_err()
            .contains("snapshot.rules"));
        req["snapshot"]["data"]["result"]["battle"]["masterHash"] = Value::Null;
        assert!(Input::new(req)
            .unwrap()
            .master_hash()
            .unwrap_err()
            .contains("battle.masterHash"));

        let mut req = json!({"snapshot":{"ok":false,"data":{"rules":{"masterHash":"a"}}}});
        assert!(Input::new(req.clone()).is_err());
        req["snapshot"]["ok"] = json!(true);
        assert_eq!(Input::new(req.clone()).unwrap().master_hash().unwrap(), "a");
        req["snapshot"]["data"]["rules"]["masterHash"] = json!(" ");
        assert!(Input::new(req).unwrap().master_hash().is_err());
        let pair = Input::new(json!({"mode":"verify","rival":"high",
            "snapshot":{"battle":{"masterHash":"past"}},"preview":{"rules":{"masterHash":"now"}}}))
        .unwrap();
        assert!(pair.master_hash().unwrap_err().contains("preview.rules"));
    }

    #[test]
    fn reject_impossible_batches_before_creating_workers() {
        for (key, value) in [
            ("samples", 0),
            ("samples", 65537),
            ("threads", 65),
            ("candidateLimit", 0),
            ("budgetMs", 0),
        ] {
            let mut request = json!({"mode":"simulate", "snapshot":{"rivals":[]}});
            request[key] = value.into();
            assert!(parse(Input::new(request).unwrap())
                .unwrap_err()
                .contains(key));
        }
    }
}
