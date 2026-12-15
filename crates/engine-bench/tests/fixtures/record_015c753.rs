//! Offline only. Never run this against HEAD: SimCore is the system under test.
//! In a clean checkout of 015c753d9a1aad6a910c36972a595b34ca804e1c, copy this
//! file and legacy_cases.rs to crates/engine-bench/examples/, then run:
//! cargo run --release -p engine-bench --example record_015c753 -- <data-dir> <new-output-file>
//! The recorder applies the manual affordability rule introduced in 925e1b7
//! using the standalone legacy engine's own price calculation. The legacy
//! checkout stays unmodified. Omit the additional check to reproduce the
//! original pre-925e1b7 fixture.
//! SHA-256 of inputs: master.gkmp 808144a39f4ca4a52b4d019f9fe6cfb115233505a03c12a438c94aad64022320,
//! review-compact.gkc 21f79ae71c3e0d1edd9203b79f0f7fcf4139fd2b49b4b442506db72a23fc6755,
//! bench/hif-problems.json 61b96e7ee86070c07fcdfa4250beb17841c7a68f5be74d6e0173fb33d91fddba.
mod legacy_cases;
use engine_core::Engine;
use legacy_cases::*;
use std::{io::Write, path::Path};
// This module of the standalone legacy executor does not exist after unification.
// A copy of this example placed in the current workspace must not build a recorder.
const _: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../engine-core/src/turn.rs"));

fn state(e: &Engine, copies: &mut Copies) -> State {
    let ordered = piles(copies, ["hand", "deck", "grave", "lost", "hold"].map(|p| {
        e.pools.get(p).iter().map(|&h| {
            let c = e.card_at(h);
            (h, c.id(), c.upgrade_count(), c.customize_count())
        })
    }));
    State(e.score_of(), e.stamina, e.block, e.stance.ty, e.stance.step, e.turn, e.rng, e.is_finished(), ordered)
}

fn next(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn record(label: String, mut e: Engine, seed: u64) -> Board {
    let mut copies = Copies::default();
    let opening = state(&e, &mut copies);
    let mut steps = Vec::new();
    let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
    while !e.is_finished() {
        assert!(steps.len() < 160, "unfinished {label} at step limit");
        let mut menu = Vec::new();
        for i in 0..e.pools.hand.len() {
            if !e.can_play_card(i).unwrap_or_else(|err| panic!("{label} card {i}: {err}")) { continue; }
            // 015c753 checked these resources only in hosted mode. Since
            // 925e1b7, native menus must check them too. Do not turn on hosted
            // mode, which would also change unrelated triggers and Selects.
            let cost = e.clone().card_stats(e.pools.hand[i]).unwrap();
            if cost.full_power > 0 && cost.full_power > e.full_power_point { continue; }
            if cost.aggressive > 0 && cost.aggressive > e.status_value("enthusiastic") { continue; }
            menu.push(i as i32);
        }
        for (i, d) in e.drinks.iter().enumerate() {
            if d.uses > 0 { menu.push(-2 - i as i32); }
        }
        menu.push(-1);
        let n = menu.len() - usize::from(menu.len() > 1 && next(&mut rng) % 10 != 0);
        let action = menu[(next(&mut rng) % n as u64) as usize];
        let mut choices = Vec::new();
        let error = loop {
            // Select errors may be raised after payment. Probe only on a fork.
            let mut after = e.clone();
            let result = after.step_with_selects(action, choices.clone());
            if let Some(prompt) = result.as_ref().err().and_then(|s| s.strip_prefix("SELECT_REQUIRED ")) {
                let p: serde_json::Value = serde_json::from_str(prompt).unwrap();
                assert_eq!(p["ordinal"].as_u64().unwrap(), choices.len() as u64);
                let len = p["candidates"].as_array().unwrap().len();
                let count = p["max"].as_i64().unwrap().max(0) as usize;
                // Take a rotating, ordered, valid subset, including explicit empty menus.
                let start = (next(&mut rng) % len.max(1) as u64) as usize;
                let mut pick: Vec<_> = (0..count.min(len)).map(|k| (start + k) % len).collect();
                pick.sort_unstable();
                choices.push(pick);
            } else {
                e = after;
                break result.err();
            }
        };
        if let Some(err) = &error {
            assert!(err == "score-limit-reached" && e.is_finished(), "{label} step {} act={action} unexpected error: {err}", steps.len());
        }
        steps.push(Step(menu, action, choices, error, state(&e, &mut copies)));
    }
    assert!(!steps.is_empty(), "{label} unexpectedly has no actions");
    Board(label, opening, steps)
}

fn main() {
    let mut args = std::env::args_os().skip(1);
    let data = args.next().expect("data directory");
    let path = args.next().expect("output file");
    assert!(args.next().is_none());
    let mut boards = Vec::new();
    boards.push(record("portable".into(), portable(), 19));
    real_boards(Path::new(&data), true, |id, e, seed| boards.push(record(id, e, seed)));
    assert_eq!(boards.len(), 1 + N_CAPTURE + N_MECHANIC * N_SEED);
    let mut file = std::io::BufWriter::new(std::fs::File::create_new(path).unwrap());
    for b in boards {
        serde_json::to_writer(&mut file, &b).unwrap();
        writeln!(file).unwrap();
    }
    file.flush().unwrap();
}
