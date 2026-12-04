//! Audit an existing explicit local result. Only the unissued suffix may be edited.
use super::*;
use engine_core::search::route::work_probe::order;
use std::{io::BufReader, path::PathBuf};

#[derive(Deserialize)]
struct Receipt {
    schema: String, id: String, slot: usize, seed: u32, score: i32, finished: bool,
    steps: usize, actions: Vec<Value>, resumed: Option<Resumed>,
}

fn restore(judge: &mut LocalJudge, actions: &[Value]) -> R<Vec<RecordedCommand>> {
    let mut native: Vec<RecordedCommand> = Vec::with_capacity(actions.len());
    for a in actions {
        if judge.is_finished() { return Err("source continues past terminal".into()); }
        let obs = judge.public_obs();
        let args = a.as_array().ok_or("invalid wire action")?;
        let op = args.first().and_then(Value::as_str).ok_or("missing wire op")?;
        if op == "select" {
            let picks = Vec::<usize>::deserialize(&a[1]).map_err(|e| e.to_string())?;
            native.last_mut().ok_or("orphan Select")?.selects.push(picks);
        } else {
            native.push(RecordedCommand { action:judge.native_code(op,args)?, selects:Vec::new() });
        }
        submit_wire(judge, &obs, a)?;
        if !judge.engine.unsupported.is_empty() { return Err("unsupported source command".into()); }
    }
    Ok(native)
}

#[derive(Clone, Copy)]
pub enum Mode { Adjacent, ChargeRetime, TurnRewrite, FundedTrace }

// Project only already published clock, inventory and legal buttons. This is
// an unmodified wire replay, not a quotation for a counterfactual move.
fn funded_trace(mut judge: LocalJudge, r: &Receipt, n: usize) -> R<Value> {
    let start = r.resumed.as_ref().ok_or("funded trace needs an explicit resumed route")?;
    let (prefix, suffix) = r.actions.split_at(n);
    let mut screens = Vec::with_capacity(suffix.len());
    for a in suffix {
        if judge.is_finished() { return Err("funded trace continues past settlement".into()); }
        let mut obs = judge.public_obs();
        submit_wire(&mut judge, &obs, a)?;
        if !judge.engine.unsupported.is_empty() { return Err("unmodeled rule during funded trace".into()); }
        let turn = obs["exam"]["turn"].take();
        let limit = obs["exam"]["limit"].take();
        let page = obs.as_object_mut().ok_or("missing public screen")?;
        page.retain(|k,_| matches!(k.as_str(), "hand" | "drinks" | "legal" | "select"));
        page.insert("turn".into(), turn);
        page.insert("limit".into(), limit);
        screens.push(obs);
    }
    if !judge.is_finished() || judge.score() != r.score { return Err("funded trace did not settle at its source score".into()); }
    let mut trace = json!({"schema":"local-funded-clock.v1","id":r.id,"slot":r.slot,"localInput":r.seed,
        "planningTape":start.planning_tape,"prefix":prefix,"suffix":suffix,"resume":start.obs,"steps":r.steps});
    trace["screens"] = Value::Array(screens);
    Ok(trace)
}

fn audit(idx: &BenchMasterIndex, problem: &BenchProblem, r: &Receipt, mode: Mode) -> R<Value> {
    let n = match (r.schema.as_str(), &r.resumed) {
        ("local-explicit-route-v1", None) => 0,
        ("local-explicit-prefix-route-v1", Some(p)) => p.prefix_steps,
        _ => return Err("expected an explicit local route receipt with matching prefix metadata".into()),
    };
    if !r.finished || r.steps != r.actions.len() || n >= r.steps { return Err("incomplete source receipt".into()); }
    let (prefix,suffix) = r.actions.split_at(n);
    let spawn = || -> R<_> {
        let mut j = LocalJudge::new(idx,problem,r.seed)?;
        apply_prefix(&mut j,prefix)?;
        Ok(j)
    };
    let mut original = spawn()?;
    if r.resumed.as_ref().is_some_and(|p| p.obs != original.public_obs()) { return Err("source resume screen differs".into()); }
    if matches!(mode, Mode::FundedTrace) { return funded_trace(original, r, n); }
    let root = original.engine.clone();
    let mut root_mask = Vec::new();
    if matches!(mode, Mode::TurnRewrite) {
        let obs = original.public_obs();
        for wire in obs["legal"].as_array().ok_or("missing judge root menu")? {
            let args = wire.as_array().ok_or("invalid root action")?;
            let op = args.first().and_then(Value::as_str).ok_or("missing root op")?;
            root_mask.push(original.native_code(op,args)?);
        }
    }
    let native = restore(&mut original,suffix)?;
    if original.pending.is_some() || !original.is_finished() || original.score() != r.score { return Err("source terminal differs".into()); }
    let native_len = native.len();
    let mut bids = Vec::new();
    let settle = |score, head: &[RecordedCommand], tail: &[RecordedCommand]| {
        let mut j = spawn()?;
        let mut b = j.engine.clone();
        let mut planned = Vec::with_capacity(head.len()+tail.len());
        planned.extend_from_slice(head);
        planned.extend_from_slice(tail);
        replay(&mut b,&mut j,planned,score,prefix.to_vec())
    };
    let (schema, counts) = if matches!(mode, Mode::TurnRewrite) {
        let counts = order::turn::measure(&root,&root_mask,native,r.score,|arm,pivot,score,head,tail| {
            let actions = settle(score,head,tail)?;
            bids.push(json!({"arm":arm,"pivot":pivot,"score":score,"actions":actions}));
            Ok(())
        })?;
        ("local-turn-rewrite-v1", json!(counts))
    } else if matches!(mode, Mode::ChargeRetime) {
        let counts = order::retime::measure(&root,native,r.score,|movement,score,head,tail| {
            let actions = settle(score,head,tail)?;
            bids.push(json!({"move":movement,"score":score,"actions":actions}));
            Ok(())
        })?;
        ("local-charge-retime-v1", json!(counts))
    } else {
        let counts = order::measure(&root,native,r.score,|pivot,score,head,tail| {
            let actions = settle(score,head,tail)?;
            bids.push(json!({"pivot":pivot,"score":score,"actions":actions}));
            Ok(())
        })?;
        ("local-adjacent-order-v1", json!(counts))
    };
    Ok(json!({"schema":schema,"id":r.id,"slot":r.slot,"seed":r.seed,"prefix":prefix,
        "planningTape":r.resumed.as_ref().map(|p| p.planning_tape),"originalScore":r.score,"originalSteps":r.steps,
        "nativeSuffix":native_len,"counts":counts,"improvements":bids}))
}

pub fn run(idx: &BenchMasterIndex, problems: &HashMap<String,BenchProblem>, receipts: &[PathBuf], out: &Path, mode: Mode) -> R<usize> {
    let file = File::create_new(out).map_err(|e| format!("create {}: {e}",out.display()))?;
    let mut writer = BufWriter::new(file);
    let mut count = 0;
    for path in receipts {
        let file = File::open(path).map_err(|e| format!("open {}: {e}",path.display()))?;
        for row in serde_json::Deserializer::from_reader(BufReader::new(file)).into_iter::<Receipt>() {
            let r = row.map_err(|e| format!("{}: {e}",path.display()))?;
            let p = problems.get(&r.id).ok_or_else(|| format!("unknown local problem {}",r.id))?;
            let result = audit(idx,p,&r,mode).map_err(|e| format!("{} {}#{}: {e}",path.display(),r.id,r.slot))?;
            serde_json::to_writer(&mut writer,&result).map_err(|e| e.to_string())?;
            writer.write_all(b"\n").map_err(|e| e.to_string())?;
            count += 1;
        }
    }
    writer.flush().map_err(|e| e.to_string())?;
    Ok(count)
}
