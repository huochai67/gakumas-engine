use super::*;
use crate::problem::ProblemRuntimeMeta;
use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
use std::sync::Arc;

fn fixture() -> LocalJudge {
    let mut tables = data!({});
    for &name in REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceDrink"] = data!([{"id":"water"},{"id":"tea","produceDrinkEffectIds":["pick"]}]);
    tables["ProduceExamEffect"] = data!([{"id":"pick","effectType":"ExamCardMove","produceCardSearchId":"hand",
        "pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"movePositionType":"ProduceCardMovePositionType_Grave","effectCount":1}]);
    tables["ProduceCardSearch"] = data!([{"id":"hand","cardPositionType":"ProduceCardPositionType_Hand"}]);
    tables["ProduceCard"] = data!([{"id":"a","upgradeCount":0},{"id":"b","upgradeCount":0}]);
    let m = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
    let engine = Engine::new(Arc::new(m), data!({"startTurn":1,"limitTurn":1,"skipInitialTurnStart":true,
        "stamina":20,"maxStamina":20,"initialHand":[{"id":"a"},{"id":"b"}],"drinks":["water","water","tea"]})).unwrap();
    LocalJudge { engine, meta:ProblemRuntimeMeta { produce_id:String::new(), idol_card_id:String::new(),
        plan_num:1, obs_step:String::new(), turn_types_int:vec![1], permils:[1000;3] }, loadout:Value::Null, step_index:0, pending:None }
}
fn cmd(action:i32, selects:Vec<Vec<usize>>) -> RecordedCommand { RecordedCommand { action, selects } }

#[test]
fn expands_drink_slots_and_sends_exactly_the_prompted_pick() {
    let mut j = fixture(); let mut m = j.engine.clone();
    let wire = replay(&mut m, &mut j, vec![cmd(-3,vec![vec![1]]),cmd(-1,vec![])], 0, Vec::new()).unwrap();
    assert_eq!(wire, [json!(["drink",2]),json!(["select",[1]]),json!(["end"])]);
    assert_eq!((j.engine.drinks[0].uses,j.engine.drinks[1].uses), (2,0));
    assert!(j.is_finished());
}

#[test]
fn missing_and_extra_selects_are_not_absorbed_by_the_next_command() {
    let mut j = fixture(); let mut m = j.engine.clone();
    let err = replay(&mut m,&mut j,vec![cmd(-3,vec![]),cmd(-1,vec![])],0,Vec::new()).unwrap_err();
    assert!(err.contains("unanswered Select") && j.step_index==1 && j.pending.is_some());
    let mut j = fixture(); let mut m = j.engine.clone();
    let err = replay(&mut m,&mut j,vec![cmd(-3,vec![vec![0],vec![1]]),cmd(-1,vec![])],0,Vec::new()).unwrap_err();
    assert!(err.contains("not requested") && j.step_index==2 && !j.is_finished());
}

#[test]
fn equal_counters_and_hand_size_do_not_authorize_a_stale_slot() {
    let mut j = fixture(); let mut m = j.engine.clone();
    m.pools.hand.swap(0,1);
    let err = replay(&mut m,&mut j,vec![cmd(0,vec![])],0,Vec::new()).unwrap_err();
    assert!(err.contains("public screen differs"));
    assert_eq!(j.step_index,0);
}

#[test]
fn a_legal_sequence_must_reach_the_quoted_terminal() {
    let mut j = fixture(); let mut m = j.engine.clone();
    assert!(replay(&mut m,&mut j,vec![cmd(-3,vec![vec![1]])],0,Vec::new()).unwrap_err().contains("terminal"));
    let mut j = fixture(); let mut m = j.engine.clone();
    assert!(replay(&mut m,&mut j,vec![cmd(-1,vec![])],7,Vec::new()).unwrap_err().contains("terminal"));
    assert!(j.is_finished());
}

#[test]
fn prefix_requires_the_actual_public_pick_before_continuing() {
    let mut incomplete = fixture();
    assert!(apply_prefix(&mut incomplete, &[json!(["drink",2])]).unwrap_err().contains("unanswered Select"));
    let mut judge = fixture();
    let prefix = vec![json!(["drink",2]), json!(["select",[1]])];
    apply_prefix(&mut judge, &prefix).unwrap();
    assert_eq!(judge.engine.drinks[1].uses, 0);
    assert_eq!(judge.engine.pools.hand.len(), 1);
    let mut model = judge.engine.clone();
    let full = replay(&mut model, &mut judge, vec![cmd(-1,vec![])], 0, prefix).unwrap();
    assert_eq!(full, [json!(["drink",2]), json!(["select",[1]]), json!(["end"])]);
}
