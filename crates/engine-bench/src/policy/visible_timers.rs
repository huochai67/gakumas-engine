use engine_core::{arr, n, s, Cell, Engine, Master};
use serde_json::Value;
use std::{collections::HashMap, sync::Arc};

/// A wire row names one payload, not its creating timer or its source. Only
/// classify IDs whose *every* timer producer in this pack is a singleton at
/// turn start. A compound producer can have siblings the row doesn't describe.
/// A payload may itself be a timer: its own children aren't pending yet.
#[derive(Default)]
pub(crate) struct TimerCatalog {
    max_delay: HashMap<Arc<str>, i32>,
}

impl TimerCatalog {
    pub(crate) fn new(master: &Master) -> Self {
        let mut catalog = Self::default();
        for row in master.table("ProduceExamEffect") {
            // The core accepts both spellings when binding pack rows.
            let field = |lower: &str, upper: &str| {
                let v = &row[lower];
                if v.is_null() { &row[upper] } else { v }
            };
            let text = |lower: &str, upper: &str| {
                let v = &row[lower];
                if s(v).is_empty() { &row[upper] } else { v }
            };
            let ty = s(text("effectType", "EffectType"));
            let start = match ty.strip_prefix("ProduceExamEffectType_").unwrap_or(ty) {
                "ExamEffectTimer" => true,
                "ExamEffectTimerEndTurn" => false,
                _ => continue,
            };
            let chain = arr(field("chainProduceExamEffectIds", "ChainProduceExamEffectIds"));
            let payloads = if chain.is_empty() {
                std::slice::from_ref(text("chainProduceExamEffectId", "ChainProduceExamEffectId"))
            } else {
                chain
            };
            let turns = n(field("effectTurn", "EffectTurn"));
            let delay = if turns == 0 { n(field("effectValue1", "EffectValue1")) } else { turns }.max(1);
            for payload in payloads {
                let Cell::String(id) = payload else { continue };
                if id.is_empty() || master.effect(id).is_null() {
                    continue;
                }
                let limit = catalog.max_delay.entry(Arc::clone(id)).or_insert(0);
                if !start || payloads.len() != 1 {
                    *limit = -1;
                } else if *limit >= 0 {
                    *limit = (*limit).max(delay);
                }
            }
        }
        catalog.max_delay.retain(|_, limit| *limit > 0);
        catalog
    }

    fn decode<'a>(&self, turn: i32, row: &'a Value) -> Option<Row<'a>> {
        let [remaining, effect, flag] = row.as_array()?.as_slice() else { return None };
        let id = effect.as_str()?;
        let limit = *self.max_delay.get(id)?;
        let delay = i32::try_from(remaining.as_i64()?).ok()?;
        if flag.as_u64() != Some(0) || !(1..=limit).contains(&delay) { return None; }
        Some(Row { id, at: turn.checked_add(delay)?, slot: Slot::Free })
    }
}

#[derive(PartialEq)]
enum Slot { Free, Exact, Used }

struct Row<'a> {
    id: &'a str,
    at: i32,
    slot: Slot,
}

/// In uiobs.v2 the block-dependent payload counts 3, 2, 1 on turns 3, 4,
/// 5 after its four-turn ExamEffectTimer was played on turn 2. It disappears
/// on turn 6. The third field is always zero in the verified captures; don't
/// decode it as a phase or a source. End-of-turn and unknown shapes stay opaque.
/// Missing shadow metadata is not recoverable from a row alone.
pub(super) fn reconcile(board: &mut Engine, obs: &Value, catalog: &TimerCatalog) -> bool {
    if board.scheduled.is_empty() || obs["v"].as_str() != Some("uiobs.v2")
        || obs["exam"]["turn"].as_i64() != Some(i64::from(board.turn)) {
        return false;
    }
    let Some(rows) = obs["timers"].as_array() else { return false };
    // Empty and singleton observations don't need heap storage. Validate the
    // whole list before using absence as negative evidence.
    match rows.as_slice() {
        [] => reconcile_rows(board, catalog, &mut []),
        [wire] => {
            let Some(row) = catalog.decode(board.turn, wire) else { return false };
            reconcile_rows(board, catalog, &mut [row])
        }
        wires => {
            let mut expected = Vec::with_capacity(wires.len());
            for wire in wires {
                let Some(row) = catalog.decode(board.turn, wire) else { return false };
                expected.push(row);
            }
            reconcile_rows(board, catalog, &mut expected)
        }
    }
}

fn reconcile_rows(board: &mut Engine, catalog: &TimerCatalog, expected: &mut [Row<'_>]) -> bool {
    if board.scheduled.is_empty() { return false; }
    let board = &mut **board;
    let master = &board.master;
    // Reserve exact matches first: an earlier, wrongly timed duplicate must
    // not consume the slot for a later timer that already has the right turn.
    if !expected.is_empty() {
        for event in &board.scheduled {
            if let Some((at, id)) = event.start_master_payload(master) {
                if let Some(r) = expected.iter_mut().find(|r| r.slot == Slot::Free && r.at == at && r.id == id) {
                    r.slot = Slot::Exact;
                }
            }
        }
    }
    let before = board.scheduled.len();
    let mut retimed = false;
    board.scheduled.retain_mut(|event| {
        let Some((at, id)) = event.start_master_payload(master) else { return true };
        if !catalog.max_delay.contains_key(id) { return true; }
        if let Some(r) = expected.iter_mut().find(|r| r.slot == Slot::Exact && r.at == at && r.id == id) {
            r.slot = Slot::Used;
            return true;
        }
        let mut free = expected.iter_mut().filter(|r| r.slot == Slot::Free && r.id == id);
        let Some(r) = free.next() else { return false };
        if free.any(|other| other.at != r.at) {
            // Distinct due turns and indistinguishable payloads: no basis for
            // assigning a stale record's hidden metadata to one of these rows.
            return false;
        }
        event.reschedule_at(r.at);
        retimed = true;
        r.slot = Slot::Used;
        true
    });
    retimed || before != board.scheduled.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{data, master_pack::REQUIRED_TABLES};
    use serde_json::json;

    fn fixture() -> (Engine, TimerCatalog) {
        let mut tables = data!({});
        for &table in REQUIRED_TABLES { tables[table] = data!([]); }
        tables["ProduceExamEffect"] = data!([
            {"id":"gain","effectType":"ExamAggressive","effectValue1":11},
            {"id":"later","effectType":"ExamEffectTimer","effectValue1":1,"chainProduceExamEffectId":"gain"},
            {"id":"outer","effectType":"ExamEffectTimer","effectValue1":4,"chainProduceExamEffectId":"later"},
            {"id":"hidden","effectType":"ExamAggressive","effectValue1":7},
            {"id":"end","effectType":"ExamEffectTimerEndTurn","effectValue1":1,"chainProduceExamEffectId":"hidden"},
            {"id":"also_start","effectType":"ExamEffectTimer","effectValue1":1,"chainProduceExamEffectId":"hidden"}
        ]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let catalog = TimerCatalog::new(&master);
        let board = Engine::new(master, data!({"startTurn":4,"skipInitialTurnStart":true})).unwrap();
        (board, catalog)
    }

    fn obs(timers: Value) -> Value {
        json!({"v":"uiobs.v2","exam":{"turn":4},"timers":timers})
    }

    fn fire(board: &mut Engine, phase: &str) {
        let due = board.take_scheduled_effects(phase);
        board.fire_scheduled_effects(&due).unwrap();
    }

    #[test]
    fn explicit_empty_cancels_observable_score_but_retains_ambiguous_phases() {
        let (mut board, catalog) = fixture();
        board.run_chain(&[data!("later"), data!("end"), data!("also_start")]).unwrap();
        assert!(reconcile(&mut board, &obs(json!([])), &catalog));
        assert!(!reconcile(&mut board, &obs(json!([])), &catalog));
        board.turn = 5;
        fire(&mut board, "turnStart");
        assert_eq!(board.judge_parameter, 7);
        fire(&mut board, "turnEnd");
        assert_eq!(board.judge_parameter, 14);
    }

    #[test]
    fn exact_duplicates_win_before_retiming_and_nested_payloads_still_fire() {
        let (mut board, catalog) = fixture();
        // Due 8, 5, 5 (simulated in this order). Public multiset says 5 and 6.
        board.run_chain(&[data!("outer")]).unwrap();
        board.turn = 1;
        board.run_chain(&[data!("outer"), data!("outer")]).unwrap();
        board.turn = 4;
        let visible = obs(json!([[1,"later",0],[2,"later",0]]));
        assert!(reconcile(&mut board, &visible, &catalog));
        assert!(!reconcile(&mut board, &visible, &catalog));
        assert_eq!(board.scheduled.len(), 2);
        board.turn = 5;
        fire(&mut board, "turnStart");
        assert_eq!(board.judge_parameter, 0);
        board.turn = 6;
        fire(&mut board, "turnStart");
        assert_eq!(board.judge_parameter, 11);
        board.turn = 7;
        fire(&mut board, "turnStart");
        assert_eq!(board.judge_parameter, 22);
        assert!(board.scheduled.is_empty());
    }

    #[test]
    fn duplicate_wire_slots_do_not_fabricate_missing_sources() {
        let (mut board, catalog) = fixture();
        let visible = obs(json!([[1,"gain",0],[1,"gain",0]]));
        board.run_chain(&[data!("later")]).unwrap();
        assert!(!reconcile(&mut board, &visible, &catalog));
        board.run_chain(&[data!("later"), data!("later")]).unwrap();
        assert!(reconcile(&mut board, &visible, &catalog));
        board.turn = 5;
        fire(&mut board, "turnStart");
        assert_eq!(board.judge_parameter, 22);
    }

    #[test]
    fn unsupported_or_missing_wire_list_does_not_cancel_pending_effects() {
        let (mut board, catalog) = fixture();
        board.run_chain(&[data!("later")]).unwrap();
        for observation in [json!({"v":"uiobs.v2","exam":{"turn":4}}),
            obs(json!([[1,"later",0],[1,"gain",1]])), obs(json!([[1,"hidden",0]])),
            obs(json!([[1,"unknown",0]])), obs(json!([[2,"gain",0]]))] {
            assert!(!reconcile(&mut board, &observation, &catalog));
        }
        board.turn = 5;
        fire(&mut board, "turnStart");
        assert_eq!(board.judge_parameter, 11);
    }
}
