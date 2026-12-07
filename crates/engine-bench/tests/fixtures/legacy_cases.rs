// Shared by the consumer and the offline 015c753 recorder: only inputs and the
// evidence encoding, never a rule, action-selection policy, or expected result.
use engine_bench::{build_problem_engine, load_problems, BenchMasterIndex};
use engine_core::{data, Engine, Master};
use engine_corpus::{extract_clean_opening, GkcArchive};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

pub const N_CAPTURE: usize = 571;
pub const N_MECHANIC: usize = 6;
pub const N_SEED: usize = 4;

// Tuple records keep thousands of checkpoints compact. Scalars stay readable:
// score, stamina, block, stance type/step, turn, RNG, finished, ordered piles.
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct State(pub i32, pub i32, pub i32, pub i32, pub i32, pub i32, pub u32, pub bool, pub String);
#[derive(Serialize, Deserialize)]
pub struct Step(pub Vec<i32>, pub i32, pub Vec<Vec<usize>>, pub Option<String>, pub State);
#[derive(Serialize, Deserialize)]
pub struct Board(pub String, pub State, pub Vec<Step>);

// Wrapping an allocator handle in a golden would pin internal scratch cards.
// Name physical copies in order of first appearance; length-delimit every pile
// and card ID. Subsequent swaps of previously seen same-form copies are visible.
#[derive(Default)]
pub struct Copies(BTreeMap<usize, u32>);
pub fn piles<'a>(copies: &mut Copies, piles: impl IntoIterator<Item = impl ExactSizeIterator<Item = (usize, &'a str, i32, i32)>>) -> String {
    let mut hash = Sha256::new();
    for pile in piles {
        hash.update((pile.len() as u32).to_le_bytes());
        for (handle, id, up, cust) in pile {
            let next = copies.0.len() as u32;
            hash.update(copies.0.entry(handle).or_insert(next).to_le_bytes());
            hash.update((id.len() as u32).to_le_bytes());
            hash.update(id.as_bytes());
            hash.update(up.to_le_bytes());
            hash.update(cust.to_le_bytes());
        }
    }
    let bytes: [u8; 16] = hash.finalize()[..16].try_into().unwrap();
    format!("{:032x}", u128::from_be_bytes(bytes))
}

pub fn portable() -> Engine {
    let mut tables = data!({});
    for &name in engine_core::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceCard"] = data!([
        {"id":"note","stamina":2,"playEffects":[{"produceExamEffectId":"hit"}]},
        {"id":"rest","playEffects":[{"produceExamEffectId":"shield"}]}
    ]);
    tables["ProduceExamEffect"] = data!([
        {"id":"hit","effectType":"ExamAggressive","effectValue1":13,"effectCount":1},
        {"id":"shield","effectType":"ExamBlock","effectValue1":3,"effectCount":1}
    ]);
    let master = Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap();
    Engine::new(Arc::new(master), data!({"startTurn":1,"limitTurn":5,"stamina":19,"playPerTurn":2,
        "drawPerTurn":2,"randomState":12345,"initialHand":[{"id":"note"},{"id":"rest"}],
        "deck":[{"id":"note"},{"id":"rest"},{"id":"note"}]})).unwrap()
}

/// Visit each required opening exactly once. A failed load/import is never an
/// invitation to move on to the next board. HIF labels include the actual seed.
pub fn real_boards(data: &Path, full: bool, mut visit: impl FnMut(String, Engine, u64)) {
    let master = Arc::new(Master::open(&data.join("master.gkmp")).expect("read data/master.gkmp"));
    let idx = BenchMasterIndex::build(Arc::clone(&master));
    let problems = load_problems(&data.join("bench/hif-problems.json")).expect("load HIF problems");
    let mut picked = BTreeMap::new();
    for main2_only in [true, false] {
        for p in &problems {
            if p.core && (!main2_only || p.stage == "hif.main2") {
                if let Some(m) = p.raw.pointer("/scene/mechanic").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                    picked.entry(m).or_insert(p);
                }
            }
        }
    }
    assert_eq!(picked.len(), N_MECHANIC, "HIF mechanics");
    for (ai, (mech, p)) in picked.into_iter().enumerate() {
        for r in 0..if full { N_SEED } else { 1 } {
            let seed = p.seeds.get(r).copied().unwrap_or(1001 + ai as u32 * 31 + r as u32);
            let label = format!("hif:{mech}:{}:{seed}", p.id);
            let (eng, _) = build_problem_engine(&idx, p, seed).unwrap_or_else(|e| panic!("{label}: {e}"));
            visit(label, eng, 0xa000 + ai as u64 * 17 + r as u64);
        }
    }
    let arc = GkcArchive::open(&data.join("review-compact.gkc")).expect("open review-compact.gkc");
    assert_eq!(arc.entries.len(), N_CAPTURE, "review-compact capture count");
    for (ci, entry) in arc.entries.iter().enumerate().take(if full { N_CAPTURE } else { 24 }) {
        let label = format!("capture:{}", entry.id);
        let bundle = arc.read_bundle(&entry.id).unwrap_or_else(|e| panic!("{label}: {e}"));
        let opts = extract_clean_opening(&bundle, &master).unwrap_or_else(|e| panic!("{label}: {e}"));
        let eng = Engine::new(Arc::clone(&master), opts).unwrap_or_else(|e| panic!("{label}: {e}"));
        visit(label, eng, 0xb000 + ci as u64);
    }
}
