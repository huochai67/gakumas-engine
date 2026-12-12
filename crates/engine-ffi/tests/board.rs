use engine_core::master_pack::REQUIRED_TABLES;
use gakumas_engine::*;
use serde_json::{json, Value};
use std::ffi::{c_char, CStr};

struct Handle(*mut Board);

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { ge_board_close(self.0) };
    }
}

fn error() -> String {
    unsafe { CStr::from_ptr(ge_last_error()).to_string_lossy().into_owned() }
}

fn read_json(p: *const c_char) -> Value {
    assert!(!p.is_null(), "{}", error());
    serde_json::from_slice(unsafe { CStr::from_ptr(p).to_bytes() }).unwrap()
}

impl Handle {
    fn inputs(extra: Value) -> (Vec<u8>, Vec<u8>) {
        let mut tables = json!({});
        for &name in REQUIRED_TABLES {
            tables[name] = json!([]);
        }
        tables["ProduceExamEffect"] = json!([
            {"id":"gain", "effectType":"ProduceExamEffectType_ExamLesson", "effectValue1":7,"effectCount":1},
            {"id":"create", "effectType":"ProduceExamEffectType_ExamCardCreateId", "targetProduceCardId":"token","movePositionType":"ProduceCardMovePositionType_Hand","pickCountMin":1,"pickCountMax":1}
        ]);
        tables["ProduceDrink"] = json!([{"id":"tea","produceDrinkEffectIds":["gain"]}]);
        tables["ProduceItemEffect"] = json!([{"id":"gain","effectType":"ProduceExamEffectType_ExamLesson","effectValue1":13,"effectCount":1}]);
        tables["ProduceItem"] = json!([{"id":"pass","produceItemEffectIds":["gain"]}]);
        tables["ProduceCard"] = json!([{"id":"create","stamina":0,"playEffects":[{"produceExamEffectId":"create"}]},{"id":"token","stamina":0}]);
        let pack = serde_json::to_vec(&json!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap();
        let mut opts = json!({"startTurn":1,"limitTurn":3,"playPerTurn":2,"noDraw":true,"autoEndTurn":false,"strict":true,"turnScoring":true,"turnTargets":["vocal","vocal","vocal"],"turnPermils":[1000,1000,1000],"attributePermils":{"vocal":1000,"dance":1000,"visual":1000},"stamina":20,"maxStamina":20});
        opts.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let bytes = serde_json::to_vec(&opts).unwrap();
        (pack, bytes)
    }

    fn open(extra: Value) -> Self {
        let (pack, bytes) = Self::inputs(extra);
        unsafe {
            let m = ge_master_open_bytes(pack.as_ptr(), pack.len() as u32);
            assert!(!m.is_null(), "{}", error());
            let p = ge_board_open(m, bytes.as_ptr(), bytes.len() as u32);
            ge_master_close(m);
            assert!(!p.is_null(), "{}", error());
            Self(p)
        }
    }

    fn state(&self) -> Value { read_json(unsafe { ge_state(self.0) }) }
    fn command(&self, cmd: &Value) -> *const c_char {
        let bytes = serde_json::to_vec(cmd).unwrap();
        unsafe { ge_command(self.0, bytes.as_ptr(), bytes.len() as u32) }
    }
}

#[test]
fn indexed_drink_uses_one_input_row_and_fork_observes_the_same_state() {
    let parent = Handle::open(json!({"drinks":[{"id":"tea","uses":2,"label":"wire residue"}]}));
    let child = Handle(unsafe { ge_board_fork(parent.0) });
    assert!(!child.0.is_null(), "{}", error());
    assert_eq!(unsafe { ge_step(child.0, -2) }, 0, "{}", error());
    assert_eq!(unsafe { ge_score(child.0) }, 7);
    let snapshot = child.state();
    assert_eq!(snapshot["score"], 7);
    assert_eq!(snapshot["drinks"][0], json!({"id":"tea","uses":0,"label":"wire residue"}));
    assert_eq!(parent.state()["drinks"][0]["uses"], 1);
    assert_eq!(unsafe { ge_step(child.0, -2) }, -1);
    assert_eq!(child.state(), snapshot);
    assert_eq!(read_json(parent.command(&json!({"op":"drink","id":"tea"})))["state"], snapshot);
}

#[test]
fn repeated_rows_are_real_uses_and_id_only_replay_allows_an_empty_inventory() {
    let b = Handle::open(json!({"drinks":vec!["tea"; 130]}));
    let actions = [-2; 130];
    assert_eq!(unsafe { ge_line(b.0, actions.as_ptr(), actions.len() as u32) }, 0, "{}", error());
    let state = b.state();
    assert_eq!(state["drinks"][0]["uses"], 0);
    assert_eq!(state["score"], 130 * 7);
    let no_inventory = Handle::open(json!({}));
    assert_eq!(read_json(no_inventory.command(&json!({"op":"drink","id":"tea"})))["state"]["score"], 7);
    assert!(no_inventory.command(&json!({"op":"drink","id":"unknown"})).is_null());
    assert!(error().contains("not in master"), "{}", error());
}

#[test]
fn open_solve_returns_a_complete_long_line_without_advancing_the_handle() {
    let board = Handle::open(json!({
        "limitTurn":121, "drinks":["tea"],
        "turnTargets":vec!["vocal";121], "turnPermils":vec![1000;121]
    }));
    let before = board.state();
    let result = read_json(unsafe { ge_gnrpa_solve(board.0, 60, 2, 1, 4, 123) });
    assert_eq!(board.state(), before);
    assert_eq!(result["score"], 7);
    let actions: Vec<i32> = serde_json::from_value(result["actions"].clone()).unwrap();
    assert_eq!(actions.len(), 122);
    assert_eq!(result["selects"], json!(vec![json!([]); actions.len()]));
    assert_eq!(unsafe { ge_line(board.0, actions.as_ptr(), actions.len() as u32) }, 0, "{}", error());
    assert_eq!(unsafe { ge_finished(board.0) }, 1);
    assert_eq!(unsafe { ge_score(board.0) }, 7);
}

#[test]
fn strict_native_creation_fails_at_the_step_not_at_snapshot_time() {
    let b = Handle::open(json!({"audit":true,"nativeCreatedCards":[],"initialHand":[{"id":"create"}]}));
    assert_eq!(unsafe { ge_step(b.0, 0) }, -1);
    assert!(error().contains("missing native created-card identity for token#0"), "{}", error());
    assert_eq!(b.state()["nativeCreatedApplied"], false);
}

#[test]
fn item_command_resolves_its_own_effect_table_not_the_same_named_exam_row() {
    let b = Handle::open(json!({"audit":true}));
    assert_eq!(read_json(b.command(&json!({"op":"item","id":"pass"})))["state"]["score"], 13);
    assert!(b.command(&json!({"op":"item","id":"missing"})).is_null());
    assert!(error().contains("item missing not in master data"), "{}", error());
}

#[test]
fn direct_opening_and_ffi_agree_on_drink_inventory() {
    for (rows, uses) in [(json!([{"id":"tea","uses":2}]), 1), (json!(vec!["tea"; 130]), 130)] {
        let opts = json!({"drinks":rows});
        let wire = Handle::open(opts.clone());
        let (pack, bytes) = Handle::inputs(opts);
        let mut core = engine_core::sim::FastEngine::from_opening_cell(
            std::sync::Arc::new(engine_core::Master::from_bytes(&pack).unwrap()),
            serde_json::from_slice(&bytes).unwrap(),
        ).unwrap();
        assert_eq!(core.drink_uses(0), uses);
        for _ in 0..uses {
            core.step(-2).unwrap();
            assert_eq!(unsafe { ge_step(wire.0, -2) }, 0, "{}", error());
        }
        assert_eq!(core.score_of(), 7 * uses);
        assert_eq!(wire.state()["score"], core.score_of());
        assert!(core.step(-2).is_err());
        assert_eq!(unsafe { ge_step(wire.0, -2) }, -1);
    }
}
