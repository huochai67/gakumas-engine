//! Local fixed-seed cases only. A search score is not a result until the same
//! commands, including every Select, finish in the public-command LocalJudge.
pub mod order;

use super::{card_cell_to_uobs, LocalJudge};
use crate::{BenchCase, BenchMasterIndex, BenchProblem, EpisodeRow};
use engine_core::{nn::{GkNet, NnVocab}, search::{route, NnGuidance, RecordedCommand}, Engine, R};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, fs::File, io::{BufWriter, Write}, path::Path, time::Instant};

fn agrees(model: &Engine, obs: &Value) -> bool {
    obs["exam"]["turn"].as_i64() == Some(i64::from(model.turn))
        && obs["num"]["score"].as_i64() == Some(i64::from(model.score_of()))
        && obs["num"]["stamina"].as_i64() == Some(i64::from(model.stamina))
        && obs["num"]["block"].as_i64() == Some(i64::from(model.block))
        && obs["deck"].as_array().is_some_and(|d| d.len() == model.pools.deck.len())
        // The route uses positional play commands: a replacement or reorder is
        // not permission to play the old slot. Compare growth and upgrades too.
        && obs["hand"].as_array().is_some_and(|h| h.len() == model.pools.hand.len() &&
            h.iter().zip(&model.pools.hand).all(|(visible,&c)| *visible == card_cell_to_uobs(&model.card_at(c).to_cell())))
}

fn submit_wire(judge: &mut LocalJudge, obs: &Value, action: &Value) -> R<()> {
    if !obs["legal"].as_array().is_some_and(|legal| legal.contains(action)) {
        return Err(format!("wire action {action} not offered at step {}", judge.step_index));
    }
    judge.step(action)
}

fn submit(judge: &mut LocalJudge, obs: &Value, action: Value, log: &mut Vec<Value>) -> R<()> {
    submit_wire(judge, obs, &action)?;
    log.push(action);
    Ok(())
}

fn replay(model: &mut Engine, judge: &mut LocalJudge, commands: Vec<RecordedCommand>, quoted: i32, mut log: Vec<Value>) -> R<Vec<Value>> {
    log.reserve(commands.len() + commands.iter().map(|c| c.selects.len()).sum::<usize>());
    for (i, cmd) in commands.into_iter().enumerate() {
        if judge.is_finished() { return Err(format!("command {i} after terminal")); }
        let obs = judge.public_obs();
        if !agrees(model, &obs) { return Err(format!("command {i}: public screen differs before submission")); }
        let wire = match cmd.action {
            -1 => json!(["end"]),
            slot if slot >= 0 => json!(["play",slot]),
            code => {
                let slot = (-2_i64-i64::from(code)) as usize;
                let drink = model.drinks.get(slot).filter(|d| d.uses > 0).ok_or_else(|| format!("command {i}: spent or absent drink"))?;
                let ui: usize = model.drinks[..slot].iter().map(|d| d.uses.max(0) as usize).sum();
                if obs["drinks"][ui].as_str() != Some(drink.id()) { return Err(format!("command {i}: drink slot differs")); }
                json!(["drink",ui])
            }
        };
        submit(judge, &obs, wire, &mut log)?;
        for picks in &cmd.selects {
            if judge.pending.is_none() { return Err(format!("command {i}: recorded Select not requested")); }
            let obs = judge.public_obs();
            submit(judge, &obs, json!(["select",picks]), &mut log)?;
        }
        if judge.pending.is_some() { return Err(format!("command {i}: unanswered Select")); }
        model.step_with_selects(cmd.action, cmd.selects)?;
        if !model.unsupported.is_empty() || !judge.engine.unsupported.is_empty() {
            return Err(format!("command {i}: unsupported rule"));
        }
    }
    if !judge.is_finished() || !model.is_finished() || model.score_of() != quoted || judge.score() != quoted {
        return Err(format!("route did not reach quoted terminal {quoted}; model={}, judge={}", model.score_of(), judge.score()));
    }
    Ok(log)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PublicPrefix {
    actions: Vec<Value>,
    planning_tape: u32,
}

fn apply_prefix(judge: &mut LocalJudge, actions: &[Value]) -> R<()> {
    for action in actions {
        if judge.is_finished() { return Err("public prefix continues past terminal".into()); }
        let obs = judge.public_obs();
        submit_wire(judge, &obs, action)?;
        if !judge.engine.unsupported.is_empty() { return Err("unsupported rule in public prefix".into()); }
    }
    if judge.pending.is_some() { return Err("public prefix ends with an unanswered Select".into()); }
    if judge.is_finished() { return Err("public prefix leaves no continuation".into()); }
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Resumed {
    prefix_steps: usize,
    planning_tape: u32,
    obs: Value,
}

#[derive(Serialize)]
struct Verified<'a> {
    schema: &'static str,
    #[serde(flatten)] row: &'a EpisodeRow,
    #[serde(skip_serializing_if = "Option::is_none")]
    resumed: Option<Resumed>,
    actions: Vec<Value>,
}

/// Each input `seed` supplies a complete local opening. No observation-to-seed
/// operation, hosted client, or slot lookup belongs on this path.
#[allow(clippy::too_many_arguments)]
pub fn run(idx: &BenchMasterIndex, problems: &HashMap<String, BenchProblem>, cases: &[BenchCase],
           budget_ms: u64, threads: usize, level: u8, inner: usize, model: Option<&Path>, public_prefix: Option<&Path>, out: &Path) -> R<Vec<EpisodeRow>> {
    if cases.is_empty() || budget_ms == 0 || !(1..=32).contains(&threads) || !(1..=2).contains(&level) || !(4..=32).contains(&inner) {
        return Err("route repair needs explicit cases, a positive budget, 1..32 workers, level 1..2 and inner 4..32".into());
    }
    let mut prefix = public_prefix.map(|path| -> R<PublicPrefix> {
        if cases.len() != 1 { return Err("a public prefix requires exactly one local case".into()); }
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| format!("read {}: {e}", path.display()))
    }).transpose()?;
    let checkpoint = model.map(|p| -> R<_> {
        let vocab = NnVocab::from_master(&idx.master);
        Ok((GkNet::load(p, Some(vocab.vocab_hash))?, vocab))
    }).transpose()?;
    let guidance = checkpoint.as_ref().map(|(net,vocab)| NnGuidance { net, vocab, val_weight:0.20, pol_weight:0.02, advisor:None, priority:None, prior:None });
    let file = File::create_new(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    let mut writer = BufWriter::new(file);
    let mut rows = Vec::with_capacity(cases.len());
    for c in cases {
        let problem = problems.get(&c.id).ok_or_else(|| format!("unknown problem {}", c.id))?;
        let start = Instant::now();
        let mut judge = LocalJudge::new(idx, problem, c.seed)?;
        let (actions, tape, resumed) = match prefix.take() {
            Some(p) => {
                apply_prefix(&mut judge, &p.actions).map_err(|e| format!("{}#{}: {e}", c.id, c.slot))?;
                let receipt = Resumed { prefix_steps:p.actions.len(), planning_tape:p.planning_tape, obs:judge.public_obs() };
                (p.actions, p.planning_tape, Some(receipt))
            }
            None => (Vec::new(), c.seed ^ 0x9e37_79b9, None),
        };
        let mut expected = judge.engine.clone();
        let result = route::solve_opening(&mut expected, budget_ms, threads, level, inner, tape, guidance.as_ref())
            .ok_or_else(|| format!("{}#{}: no executable complete route", c.id, c.slot))?;
        let actions = replay(&mut expected, &mut judge, result.commands, result.score, actions).map_err(|e| format!("{}#{}: {e}", c.id, c.slot))?;
        let row = EpisodeRow { id:c.id.clone(), slot:c.slot, seed:c.seed, plan:problem.plan.clone(), stage:problem.stage.clone(),
            score:judge.score(), finished:true, steps:actions.len(), errors:0, illegal:0, over_steps:0, rollouts:result.rollouts,
            elapsed_ms:start.elapsed().as_secs_f64()*1000., step_ms:Vec::new(), error:None };
        let schema = if resumed.is_some() { "local-explicit-prefix-route-v1" } else { "local-explicit-route-v1" };
        serde_json::to_writer(&mut writer, &Verified { schema, row:&row, resumed, actions }).map_err(|e| e.to_string())?;
        writer.write_all(b"\n").and_then(|()| writer.flush()).map_err(|e| e.to_string())?;
        rows.push(row);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests;
