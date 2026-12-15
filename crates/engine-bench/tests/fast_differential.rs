//! Per-action compatibility with the independent pre-SimCore Engine at 015c753.
//! The offline recorder applies 925e1b7's manual affordability rule to legacy
//! menus. Neither this test nor the recorder derives expectations from SimCore.
#[path = "fixtures/legacy_cases.rs"]
mod legacy_cases;

use engine_core::sim::{ExplicitQueueSelect, NoopObserver, SimCore};
use engine_core::Engine;
use legacy_cases::*;
use std::collections::BTreeMap;
use std::path::Path;

type Core = SimCore<NoopObserver, ExplicitQueueSelect>;
const GOLDEN: &str = include_str!("fixtures/rollouts_015c753.ndjson");

fn core_state(s: &Core, copies: &mut Copies) -> State {
    let ordered = piles(copies, (0..5).map(|p| (0..s.pool_len(p)).map(move |i| {
        let h = s.pool_card_at(p, i);
        (usize::from(h), s.card_id_of(h), s.card_up_of(h), s.card_cust_of(h))
    })));
    let (ty, step) = s.stance();
    State(s.score_of(), s.stamina(), s.block(), ty.into(), step.into(), s.turn(), s.rng(), s.is_finished(), ordered)
}

fn facade_state(e: &Engine, copies: &mut Copies) -> State {
    let ordered = piles(copies, ["hand", "deck", "grave", "lost", "hold"].map(|p| {
        e.pools.get(p).iter().map(|&h| {
            let c = e.card_at(h);
            (h, c.id(), c.upgrade_count(), c.customize_count())
        })
    }));
    State(e.score_of(), e.stamina, e.block, e.stance.ty, e.stance.step, e.turn, e.rng, e.is_finished(), ordered)
}

fn compare(gold: &Board, mut e: Engine) -> Result<usize, String> {
    // Use a real non-observing core with the recorded explicit command stream.
    // The wire facade must independently satisfy the same legacy checkpoints.
    let mut sim = Core::try_from_engine_with(&e, NoopObserver, ExplicitQueueSelect::default())
        .map_err(|err| format!("import rejected: {err}"))?;
    let mut sim_copies = Copies::default();
    let mut wire_copies = Copies::default();
    let mut expected = &gold.1;
    let mut menu = Vec::new();
    let mut after = None;
    for i in 0..=gold.2.len() {
        for (name, actual) in [
            ("core", core_state(&sim, &mut sim_copies)),
            ("facade", facade_state(&e, &mut wire_copies)),
        ] {
            if actual != *expected {
                return Err(format!("checkpoint {i} after {after:?}: {name} {actual:?}, legacy {expected:?}"));
            }
        }
        let Some(Step(legal, action, selects, error, state)) = gold.2.get(i) else {
            if !expected.7 || i == 0 { return Err("empty or nonterminal legacy rollout".into()); }
            return Ok(i);
        };
        if expected.7 { return Err(format!("step {i} follows terminal state")); }
        menu.clear();
        sim.legal_actions(|a| menu.push(a), None);
        if menu != *legal || !legal.contains(action) {
            return Err(format!("step {i} action={action}: legal menu {menu:?}, legacy {legal:?}"));
        }
        let core = sim.step_with_selects(*action, selects.clone()).err();
        let wire = e.step_with_selects(*action, selects.clone()).err();
        if core != *error || wire != *error || sim.is_unsupported() {
            return Err(format!("step {i} action={action} selects={selects:?}: core={core:?}, facade={wire:?}, unsupported={}, legacy={error:?}", sim.is_unsupported()));
        }
        after = Some(action);
        expected = state;
    }
    unreachable!()
}

fn golden() -> BTreeMap<String, Board> {
    let mut map = BTreeMap::new();
    for row in GOLDEN.lines() {
        let board: Board = serde_json::from_str(row).expect("malformed 015c753 golden");
        assert!(map.insert(board.0.clone(), board).is_none(), "duplicate golden board");
    }
    assert_eq!(map.len(), 1 + N_CAPTURE + N_MECHANIC * N_SEED);
    map
}

fn real_gate(full: bool, mut gold: BTreeMap<String, Board>) {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let mut failures = Vec::new();
    let (mut hif, mut captures, mut steps) = (0, 0, 0);
    real_boards(&data, full, |id, e, _| {
        let board = gold.remove(&id).unwrap_or_else(|| panic!("duplicate or unknown source board: {id}"));
        match compare(&board, e) {
            Ok(n) => {
                steps += n;
                if id.starts_with("hif:") { hif += 1; } else { captures += 1; }
            }
            Err(reason) => failures.push(format!("{id}: {reason}")),
        }
    });
    assert!(failures.is_empty(), "{} incompatible boards:\n{}", failures.len(), failures.join("\n"));
    assert_eq!(hif, if full { N_MECHANIC * N_SEED } else { N_MECHANIC });
    assert_eq!(captures, if full { N_CAPTURE } else { 24 });
    assert_eq!(steps, if full { 9_481 + 731 } else { 633 }, "completed legacy actions");
    if full { assert_eq!(gold.into_keys().collect::<Vec<_>>(), ["portable"]); }
}

#[test]
fn fast_diff_lightweight_hif_and_corpus() {
    let gold = golden();
    // A clean checkout has no master or user captures. It must still execute a
    // complete multi-turn historical fixture, not vacuously return success.
    assert_eq!(compare(&gold["portable"], portable()).expect("portable legacy rollout"), 9);
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    if ["master.gkmp", "review-compact.gkc", "bench/hif-problems.json"].iter().any(|p| data.join(p).exists()) {
        real_gate(false, gold);
    }
}

#[test]
#[ignore = "requires review-compact.gkc, master.gkmp and HIF problems"]
fn fast_diff_full_571_corpus_and_hif_6_archetypes() {
    real_gate(true, golden());
}
