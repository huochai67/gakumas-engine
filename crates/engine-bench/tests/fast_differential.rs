//! Phase 0 differential fuzzing guardrail:
//! Compares `FastEngine` against `Engine` step-by-step across `data/review-compact.gkc`
//! and 6-archetype HIF samples in `data/bench/hif-problems.json`.
use engine_bench::{build_problem_engine, load_problems, BenchMasterIndex};
use engine_core::fast::{FastEngine, FastErr};
use engine_core::{Engine, Master};
use engine_corpus::{extract_clean_opening, GkcArchive};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn next_u64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

#[derive(Default)]
struct DiffOutcome {
    imported: usize,
    import_rejected: usize,
    exec_unsupported: usize,
    rollouts_completed: usize,
    steps_compared: usize,
    mismatches: Vec<String>,
}

fn compare_board_rollout(
    label: &str,
    root: &Engine,
    prng_seed: u64,
    out: &mut DiffOutcome,
) {
    let mut fast = match FastEngine::try_from_engine_diag(root) {
        Ok(f) => {
            out.imported += 1;
            f
        }
        Err(_) => {
            out.import_rejected += 1;
            return;
        }
    };
    fast.set_strict_select_replay(true);
    let mut eng = root.clone();
    let mut prng = prng_seed ^ 0x9e37_79b9_7f4a_7c15;
    if prng == 0 {
        prng = 0xdead_beef_cafe_babe;
    }

    let mut acts_buf = [0i32; 28];
    let mut sels = Vec::new();
    for step_idx in 0..160 {
        if fast.is_finished() != eng.is_finished() {
            out.mismatches.push(format!(
                "{label} step={step_idx}: finished mismatch fast={} eng={}",
                fast.is_finished(),
                eng.is_finished()
            ));
            return;
        }
        if fast.is_finished() {
            break;
        }
        let (n_act, _) = fast.legal_actions(&mut acts_buf, None);
        if fast.is_unsupported() {
            out.exec_unsupported += 1;
            return;
        }
        if n_act == 0 {
            out.mismatches.push(format!("{label} step={step_idx}: FastEngine returned 0 legal actions while unfinished"));
            return;
        }
        // Prefer playing cards/drinks over immediately ending turn so trajectories exercise real mechanics.
        let non_end: Vec<i32> = acts_buf[..n_act].iter().copied().filter(|&a| a != -1).collect();
        let act = if !non_end.is_empty() && (next_u64(&mut prng) % 10) != 0 {
            non_end[(next_u64(&mut prng) as usize) % non_end.len()]
        } else {
            acts_buf[(next_u64(&mut prng) as usize) % n_act]
        };

        let f_res = fast.step_recording_selects(act, &mut sels);
        if matches!(f_res, Err(FastErr::Unsupported)) || fast.is_unsupported() {
            out.exec_unsupported += 1;
            return;
        }
        let e_res = eng.step_with_selects(act, sels.clone());
        match (&f_res, &e_res) {
            (Ok(()), Ok(())) => {}
            (Err(FastErr::ScoreLimit), Err(msg)) if msg == "score-limit-reached" => {}
            _ => {
                out.mismatches.push(format!(
                    "{label} step={step_idx} act={act} sels={sels:?}: res mismatch fast={f_res:?} eng={e_res:?}"
                ));
                return;
            }
        }
        out.steps_compared += 1;

        let mut diffs = Vec::new();
        if fast.score_of() != eng.score_of() {
            diffs.push(format!("score fast={} eng={}", fast.score_of(), eng.score_of()));
        }
        if fast.stamina() != eng.stamina {
            diffs.push(format!("stamina fast={} eng={}", fast.stamina(), eng.stamina));
        }
        if fast.block() != eng.block {
            diffs.push(format!("block fast={} eng={}", fast.block(), eng.block));
        }
        let e_stance = (eng.stance.ty as i8, eng.stance.step as i8);
        if fast.stance() != e_stance {
            diffs.push(format!("stance fast={:?} eng={:?}", fast.stance(), e_stance));
        }
        if fast.turn() != eng.turn {
            diffs.push(format!("turn fast={} eng={}", fast.turn(), eng.turn));
        }
        if fast.rng() != eng.rng {
            diffs.push(format!("rng fast={} eng={}", fast.rng(), eng.rng));
        }
        if fast.hand_len() != eng.pools.hand.len() {
            diffs.push(format!("hand_len fast={} eng={}", fast.hand_len(), eng.pools.hand.len()));
        }
        if fast.deck_len() != eng.pools.deck.len() {
            diffs.push(format!("deck_len fast={} eng={}", fast.deck_len(), eng.pools.deck.len()));
        }
        if fast.grave_len() != eng.pools.grave.len() {
            diffs.push(format!("grave_len fast={} eng={}", fast.grave_len(), eng.pools.grave.len()));
        }
        if fast.lost_len() != eng.pools.lost.len() {
            diffs.push(format!("lost_len fast={} eng={}", fast.lost_len(), eng.pools.lost.len()));
        }
        if fast.hold_len() != eng.pools.hold.len() {
            diffs.push(format!("hold_len fast={} eng={}", fast.hold_len(), eng.pools.hold.len()));
        }
        if !diffs.is_empty() {
            out.mismatches.push(format!(
                "{label} step={step_idx} act={act} T{}: {}",
                eng.turn,
                diffs.join(", ")
            ));
            return;
        }
    }
    if fast.score_of() != eng.score_of() {
        out.mismatches.push(format!(
            "{label} terminal score mismatch fast={} eng={}",
            fast.score_of(),
            eng.score_of()
        ));
        return;
    }
    out.rollouts_completed += 1;
}

fn select_six_hif_archetype_problems(
    problems: &[engine_bench::BenchProblem],
) -> Vec<(String, &engine_bench::BenchProblem)> {
    let mut picked: BTreeMap<String, &engine_bench::BenchProblem> = BTreeMap::new();
    // Prefer core `hif.main2` problems first for each mechanic, then fallback to any core problem.
    for pass in 0..2 {
        for p in problems {
            if !p.core {
                continue;
            }
            let mech = p
                .raw
                .pointer("/scene/mechanic")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if mech.is_empty() || picked.contains_key(&mech) {
                continue;
            }
            if pass == 0 && p.stage != "hif.main2" {
                continue;
            }
            picked.insert(mech, p);
        }
    }
    picked.into_iter().collect()
}

/// Default lightweight differential test: runs 6 HIF archetypes + 24 captures from `review-compact.gkc`.
#[test]
fn fast_diff_lightweight_hif_and_corpus() {
    let root = repo_root();
    let master_path = root.join("data").join("master.gkmp");
    if !master_path.exists() {
        eprintln!("skipping fast_diff_lightweight_hif_and_corpus: {} not found", master_path.display());
        return;
    }
    let master = Arc::new(Master::open(&master_path).expect("open master.gkmp"));
    let mut out = DiffOutcome::default();

    // 1. 6 HIF archetypes
    let hif_path = root.join("data").join("bench").join("hif-problems.json");
    if hif_path.exists() {
        let idx = BenchMasterIndex::build(Arc::clone(&master));
        let problems = load_problems(&hif_path).expect("load hif-problems.json");
        let six = select_six_hif_archetype_problems(&problems);
        assert_eq!(six.len(), 6, "expected 6 HIF archetypes");
        for (ai, (mech, prob)) in six.iter().enumerate() {
            let seed = prob.seeds.first().copied().unwrap_or(101 + ai as u32);
            let (eng, _) = build_problem_engine(&idx, prob, seed).expect("build HIF problem");
            compare_board_rollout(
                &format!("hif:{mech}:{}", prob.id),
                &eng,
                0x1000 + ai as u64,
                &mut out,
            );
        }
    }

    // 2. First 24 captures from review-compact.gkc
    let corpus_path = root.join("data").join("review-compact.gkc");
    if corpus_path.exists() {
        let arc = GkcArchive::open(&corpus_path).expect("open review-compact.gkc");
        for (ci, entry) in arc.entries.iter().take(24).enumerate() {
            let bundle = arc.read_bundle(&entry.id).expect("read bundle");
            if let Ok(cell) = extract_clean_opening(&bundle, &master) {
                if let Ok(eng) = Engine::new(Arc::clone(&master), cell) {
                    compare_board_rollout(
                        &format!("corpus:{}", entry.id),
                        &eng,
                        0x2000 + ci as u64,
                        &mut out,
                    );
                }
            }
        }
    }

    assert!(
        out.mismatches.is_empty(),
        "Differential mismatches ({}):\n{}",
        out.mismatches.len(),
        out.mismatches.iter().take(10).cloned().collect::<Vec<_>>().join("\n")
    );
    assert!(out.steps_compared > 0, "expected at least one step compared");
}

/// Heavy differential fuzz test (`#[ignore]`):
/// Compares ALL 571 captures in `data/review-compact.gkc` + 6 HIF archetypes (4 seeds each)
/// step-by-step between `FastEngine` and `Engine`.
#[test]
#[ignore = "heavy full-corpus 571 + HIF 6-archetype differential fuzz"]
fn fast_diff_full_571_corpus_and_hif_6_archetypes() {
    let root = repo_root();
    let master_path = root.join("data").join("master.gkmp");
    let corpus_path = root.join("data").join("review-compact.gkc");
    let hif_path = root.join("data").join("bench").join("hif-problems.json");
    assert!(master_path.exists(), "missing {}", master_path.display());
    assert!(corpus_path.exists(), "missing {}", corpus_path.display());
    assert!(hif_path.exists(), "missing {}", hif_path.display());

    let master = Arc::new(Master::open(&master_path).expect("open master.gkmp"));
    let mut hif_out = DiffOutcome::default();

    // 1. HIF 6 archetypes × 4 rollouts each
    let idx = BenchMasterIndex::build(Arc::clone(&master));
    let problems = load_problems(&hif_path).expect("load hif-problems.json");
    let six = select_six_hif_archetype_problems(&problems);
    assert_eq!(six.len(), 6, "expected 6 HIF archetypes");
    for (ai, (mech, prob)) in six.iter().enumerate() {
        for r in 0..4u64 {
            let seed = prob
                .seeds
                .get(r as usize)
                .copied()
                .unwrap_or(1001 + (ai as u32) * 31 + r as u32);
            let (eng, _) = build_problem_engine(&idx, prob, seed).expect("build HIF problem");
            compare_board_rollout(
                &format!("hif:{mech}:{}:r{r}", prob.id),
                &eng,
                0xA000 + (ai as u64) * 17 + r,
                &mut hif_out,
            );
        }
    }

    // 2. Full 571 captures in review-compact.gkc
    let arc = GkcArchive::open(&corpus_path).expect("open review-compact.gkc");
    let mut corpus_out = DiffOutcome::default();
    let mut corpus_loaded = 0usize;
    let mut import_err_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (ci, entry) in arc.entries.iter().enumerate() {
        let bundle = arc.read_bundle(&entry.id).expect("read bundle");
        let Ok(cell) = extract_clean_opening(&bundle, &master) else {
            continue;
        };
        let Ok(eng) = Engine::new(Arc::clone(&master), cell) else {
            continue;
        };
        corpus_loaded += 1;
        if let Err(reason) = FastEngine::try_from_engine_diag(&eng) {
            let key = reason.split('=').next().unwrap_or(&reason).to_string();
            *import_err_counts.entry(key).or_insert(0) += 1;
        }
        compare_board_rollout(
            &format!("corpus:{}", entry.id),
            &eng,
            0xB000 + ci as u64,
            &mut corpus_out,
        );
    }

    eprintln!(
        "HIF 6-archetype diff: imported={}/{} rejected={} unsup={} completed={} steps={} mismatches={}",
        hif_out.imported,
        hif_out.imported + hif_out.import_rejected,
        hif_out.import_rejected,
        hif_out.exec_unsupported,
        hif_out.rollouts_completed,
        hif_out.steps_compared,
        hif_out.mismatches.len(),
    );
    eprintln!(
        "Corpus review-compact diff: entries={} loaded={} imported={} rejected={} unsup={} completed={} steps={} mismatches={}",
        arc.entries.len(),
        corpus_loaded,
        corpus_out.imported,
        corpus_out.import_rejected,
        corpus_out.exec_unsupported,
        corpus_out.rollouts_completed,
        corpus_out.steps_compared,
        corpus_out.mismatches.len(),
    );
    if !import_err_counts.is_empty() {
        eprintln!("Corpus import rejection breakdown: {import_err_counts:?}");
    }

    assert!(
        hif_out.mismatches.is_empty(),
        "HIF mismatches ({}):\n{}",
        hif_out.mismatches.len(),
        hif_out.mismatches.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
    assert!(
        corpus_out.mismatches.is_empty(),
        "Corpus mismatches ({}):\n{}",
        corpus_out.mismatches.len(),
        corpus_out.mismatches.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
}
