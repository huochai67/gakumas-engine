//! High-throughput parallel training data generator (`.gkds`) for `GKNet`.
//!
//! Strictly excludes `core == true` problems by default so Dev-60 and H.I.F Core-120
//! remain 100% zero-leakage held-out evaluation sets!
use crate::problem::{build_problem_engine, BenchMasterIndex, BenchProblem};
use crate::policy::{hydrate_with_shadow, ObsTracker, PimcConfig};
use crate::LocalJudge;
use engine_core::search::NnGuidance;
use engine_core::nn::{ExtractedState, Gkds2Writer, GkdsWriter, NnVocab};
use engine_core::{arr, n, Engine, R};
use engine_corpus::{extract_clean_opening, GkcArchive};
use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct GenDataConfig {
    pub seeds_per_problem: usize,
    pub oracle_budget_ms: u64,
    pub threads: usize,
    pub include_core: bool,
    pub include_suboptimal_value_ratio: f32, // fraction of extra noisy episodes for Value diversity
    pub strong_route: bool, // allocate multiple OpenGNRPA workers per teacher episode
}

impl Default for GenDataConfig {
    fn default() -> Self {
        Self {
            seeds_per_problem: 32,
            oracle_budget_ms: 160,
            threads: 24,
            include_core: false,
            include_suboptimal_value_ratio: 0.15,
            strong_route: false,
        }
    }
}

struct SampleRec {
    state: ExtractedState,
    chosen_idx: u8,
    final_ln: f32,
    cur_ln: f32,
    pol_weight: f32,
}

fn deterministic_train_seed(id: &str, slot: usize, salt: u32) -> u32 {
    let mut h: u32 = 0x811c_9dc5 ^ salt;
    for b in id.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h ^= ((slot as u32).wrapping_add(1)).wrapping_mul(0x9e37_79b9);
    if h == 0 { 1 } else { h }
}

fn solve_and_extract_engine(
    base_eng: Engine,
    vocab: &NnVocab,
    seed: u32,
    budget_ms: u64,
    pol_weight: f32,
) -> Option<(Vec<SampleRec>, i32)> {
    let res = engine_core::search::gnrpa_solve_board(
        &base_eng,
        budget_ms,
        1, // 1 thread per exam; 24 exams run in parallel across outer pool!
        2,
        16,
        seed ^ 0x5a5a_1234,
    );
    let final_score = n(&res["score"]);
    if final_score <= 0 {
        return None;
    }
    let actions: Vec<i32> = arr(&res["actions"]).iter().map(n).collect();
    let selects_arr = arr(&res["selects"]);
    if actions.is_empty() {
        return None;
    }
    let final_ln = (final_score.max(1) as f32).ln();

    // Replay the exact winning trajectory from Turn 1, extracting strictly public features
    // at every non-trivial decision step (`legal_actions.len() >= 2`).
    let mut eng = base_eng;
    let mut out = Vec::with_capacity(actions.len());
    for (step_i, &act) in actions.iter().enumerate() {
        if eng.is_finished() {
            break;
        }
        let st = vocab.extract_state(&mut eng, None);
        if st.legal_actions.len() >= 2 {
            if let Some(pos) = st.legal_actions.iter().position(|&a| a == act) {
                let cur_ln = (eng.score_of().max(1) as f32).ln();
                out.push(SampleRec {
                    state: st,
                    chosen_idx: pos as u8,
                    final_ln,
                    cur_ln,
                    pol_weight,
                });
            }
        }
        let step_sels: Vec<Vec<usize>> = selects_arr
            .get(step_i)
            .map(|row| {
                arr(row)
                    .iter()
                    .map(|sel| arr(sel).iter().map(|v| n(v).max(0) as usize).collect())
                    .collect()
            })
            .unwrap_or_default();
        if eng.step_with_selects(act, step_sels).is_err() {
            return None;
        }
    }
    Some((out, final_score))
}

fn solve_strong_route_and_extract(
    mut base_eng: Engine,
    vocab: &NnVocab,
    seed: u32,
    budget_ms: u64,
    inner_threads: usize,
    pol_weight: f32,
) -> Option<(Vec<SampleRec>, i32)> {
    let orig = base_eng.clone();
    let rr = engine_core::search::route::solve_opening(
        &mut base_eng,
        budget_ms,
        inner_threads,
        2,
        16,
        seed ^ 0x5a5a_1234,
        None,
    )?;
    let final_score = rr.score;
    if final_score <= 0 || rr.commands.is_empty() {
        return None;
    }
    let final_ln = (final_score.max(1) as f32).ln();
    let mut eng = orig;
    let mut out = Vec::with_capacity(rr.commands.len());
    for cmd in &rr.commands {
        if eng.is_finished() {
            break;
        }
        let st = vocab.extract_state(&mut eng, None);
        if st.legal_actions.len() >= 2 {
            if let Some(pos) = st.legal_actions.iter().position(|&a| a == cmd.action) {
                let cur_ln = (eng.score_of().max(1) as f32).ln();
                out.push(SampleRec {
                    state: st,
                    chosen_idx: pos as u8,
                    final_ln,
                    cur_ln,
                    pol_weight,
                });
            }
        }
        if eng.step_with_selects(cmd.action, cmd.selects.clone()).is_err() {
            return None;
        }
    }
    Some((out, final_score))
}

fn generate_one_episode(
    idx: &BenchMasterIndex,
    vocab: &NnVocab,
    problem: &BenchProblem,
    seed: u32,
    budget_ms: u64,
    pol_weight: f32,
    strong_route: bool,
    inner_threads: usize,
) -> Option<(Vec<SampleRec>, i32)> {
    let (base_eng, _meta) = build_problem_engine(idx, problem, seed).ok()?;
    if strong_route && pol_weight > 0.0 {
        solve_strong_route_and_extract(base_eng, vocab, seed, budget_ms, inner_threads, pol_weight)
    } else {
        solve_and_extract_engine(base_eng, vocab, seed, budget_ms, pol_weight)
    }
}

fn engine_deck_fingerprint(e: &Engine) -> String {
    let mut cards: Vec<String> = e
        .pools
        .hand
        .iter()
        .chain(e.pools.deck.iter())
        .chain(e.pools.grave.iter())
        .chain(e.pools.hold.iter())
        .chain(e.pools.lost.iter())
        .map(|&c| {
            let card = e.card(c);
            format!("{}:{}", card.id(), card.upgrade_count())
        })
        .collect();
    cards.sort();
    cards.join(",")
}

/// Generate a high-diversity `.gkds` dataset directly from a `.gkc` real leaderboard capture archive
/// (e.g. `examcapture-full.gkc`), filtering by `source.json`'s `producerLevel >= min_plv` and
/// strictly excluding any capture whose ID or sorted deck multiset matches any `core == true`
/// problem in `exclude_problems` (zero Core-120 / Dev-60 leakage!).
#[allow(clippy::too_many_arguments)]
pub fn generate_corpus_training_dataset(
    idx: &BenchMasterIndex,
    corpus_path: &Path,
    exclude_problems: &[BenchProblem],
    cfg: &GenDataConfig,
    min_plv: i32,
    min_score: i32,
    min_turns: i32,
    limit: Option<usize>,
    out_path: &Path,
) -> R<(u64, usize)> {
    let t0 = Instant::now();
    let vocab = Arc::new(NnVocab::from_master(&idx.master));
    let arc = GkcArchive::open(corpus_path)?;

    // Build strict Core-120 exclusion fingerprints
    let mut core_ids: HashSet<String> = HashSet::new();
    let mut core_fps: HashSet<String> = HashSet::new();
    for p in exclude_problems.iter().filter(|p| p.core) {
        core_ids.insert(p.id.clone());
        if let Ok((eng, _)) = build_problem_engine(idx, p, 1) {
            core_fps.insert(engine_deck_fingerprint(&eng));
        }
    }

    // Pre-filter on index metadata and deterministically shuffle so `--limit` covers ALL characters/plans evenly!
    let mut eligible_indices: Vec<usize> = arc
        .entries
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            e.meta.limit_turn >= min_turns && e.meta.score.unwrap_or(0) >= min_score
        })
        .map(|(i, _)| i)
        .collect();
    // Deterministic Fisher-Yates shuffle
    let mut shuf_rng: u32 = 0x2026_1125;
    for i in (1..eligible_indices.len()).rev() {
        let j = Engine::next_rand_u32(&mut shuf_rng, (i + 1) as u32) as usize;
        eligible_indices.swap(i, j);
    }

    let max_keep = limit.unwrap_or(eligible_indices.len());
    let t_count = cfg.threads.clamp(1, 32);
    eprintln!(
        "Generating corpus GKDS: archive={} total={} -> index_pass(turns>={}, score>={})={} | filter: producerLevel>={} | target_keep={} (excluding {} core IDs / {} core deck fps), oracle={}ms + {}% noisy, threads={}",
        corpus_path.display(),
        arc.entries.len(),
        min_turns,
        min_score,
        eligible_indices.len(),
        min_plv,
        max_keep,
        core_ids.len(),
        core_fps.len(),
        cfg.oracle_budget_ms,
        (cfg.include_suboptimal_value_ratio * 100.0).round() as i32,
        t_count,
    );
    if eligible_indices.is_empty() {
        return Err("no corpus entries matched index filter".into());
    }

    let mut writer = GkdsWriter::create(out_path, &vocab)?;
    let done_cnt = Arc::new(AtomicUsize::new(0));
    let kept_cnt = Arc::new(AtomicUsize::new(0));
    let skipped_plv = Arc::new(AtomicUsize::new(0));
    let skipped_core = Arc::new(AtomicUsize::new(0));
    let mut total_ok_eps = 0usize;
    let mut sum_score = 0.0f64;

    // Stream in chunks of 512 entries to keep memory bounded while saturating all 24 cores.
    let chunk_sz = 512usize;
    for chunk in eligible_indices.chunks(chunk_sz) {
        if kept_cnt.load(Ordering::Relaxed) >= max_keep {
            break;
        }
        let vocab_ref = Arc::clone(&vocab);
        let done_ref = Arc::clone(&done_cnt);
        let kept_ref = Arc::clone(&kept_cnt);
        let skip_plv_ref = Arc::clone(&skipped_plv);
        let skip_core_ref = Arc::clone(&skipped_core);
        let core_ids_ref = &core_ids;
        let core_fps_ref = &core_fps;
        let budget = cfg.oracle_budget_ms;
        let noisy_mod = if cfg.include_suboptimal_value_ratio > 0.01 {
            ((1.0 / cfg.include_suboptimal_value_ratio).round() as usize).max(2)
        } else {
            0
        };

        let chunk_out = arc.par_for_each(t_count, Some(chunk), |entry, bundle| -> R<Vec<(Vec<SampleRec>, i32)>> {
            let mut eps = Vec::new();
            if kept_ref.load(Ordering::Relaxed) >= max_keep {
                return Ok(eps);
            }
            if core_ids_ref.contains(&entry.id) {
                skip_core_ref.fetch_add(1, Ordering::Relaxed);
                done_ref.fetch_add(1, Ordering::Relaxed);
                return Ok(eps);
            }
            // Fast producerLevel filter from `source.json` BEFORE parsing 4MB `events.jsonl`!
            if min_plv > 0 {
                let plv = bundle
                    .file("source.json")
                    .and_then(|b| serde_json::from_slice::<serde_json::Value>(b).ok())
                    .and_then(|v| v.get("producerLevel").and_then(|x| x.as_i64()))
                    .unwrap_or(0) as i32;
                if plv < min_plv {
                    skip_plv_ref.fetch_add(1, Ordering::Relaxed);
                    done_ref.fetch_add(1, Ordering::Relaxed);
                    return Ok(eps);
                }
            }
            if let Ok(cell) = extract_clean_opening(&bundle, &idx.master) {
                if let Ok(base_eng) = Engine::new(Arc::clone(&idx.master), cell) {
                    let fp = engine_deck_fingerprint(&base_eng);
                    if core_fps_ref.contains(&fp) {
                        skip_core_ref.fetch_add(1, Ordering::Relaxed);
                        done_ref.fetch_add(1, Ordering::Relaxed);
                        return Ok(eps);
                    }
                    let sd = deterministic_train_seed(&entry.id, 0, 0x3333_4444);
                    if noisy_mod > 0 && (sd as usize) % noisy_mod == 0 {
                        let sd_n = deterministic_train_seed(&entry.id, 1, 0x9999_aaaa);
                        if let Some(ep_n) =
                            solve_and_extract_engine(base_eng.clone(), &vocab_ref, sd_n, 15, 0.0)
                        {
                            eps.push(ep_n);
                        }
                    }
                    if let Some(ep) = solve_and_extract_engine(base_eng, &vocab_ref, sd, budget, 1.0)
                    {
                        eps.push(ep);
                        kept_ref.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            let d = done_ref.fetch_add(1, Ordering::Relaxed) + 1;
            if d % 1000 == 0 || kept_ref.load(Ordering::Relaxed) == max_keep {
                let k = kept_ref.load(Ordering::Relaxed);
                eprintln!(
                    "  [corpus-datagen scanned={d} kept={k}/{max_keep}] skip_plv={} skip_core={} elapsed={:.1}s ({:.1} kept/s)",
                    skip_plv_ref.load(Ordering::Relaxed),
                    skip_core_ref.load(Ordering::Relaxed),
                    t0.elapsed().as_secs_f64(),
                    k as f64 / t0.elapsed().as_secs_f64().max(0.01)
                );
            }
            Ok(eps)
        })?;

        for res_eps in chunk_out {
            if let Ok(eps) = res_eps {
                for (recs, sc) in eps {
                    total_ok_eps += 1;
                    sum_score += sc as f64;
                    for rec in recs {
                        writer.write_sample(
                            &rec.state,
                            rec.chosen_idx,
                            rec.final_ln,
                            rec.cur_ln,
                            rec.pol_weight,
                        )?;
                    }
                }
            }
        }
    }

    let n_samples = writer.finish()?;
    eprintln!(
        "Corpus GKDS complete: {} samples from {} episodes (kept={}, skip_plv={}, skip_core={}) | mean_score={:.0} | {:.1}s -> {}",
        n_samples,
        total_ok_eps,
        kept_cnt.load(Ordering::Relaxed),
        skipped_plv.load(Ordering::Relaxed),
        skipped_core.load(Ordering::Relaxed),
        if total_ok_eps > 0 { sum_score / total_ok_eps as f64 } else { 0.0 },
        t0.elapsed().as_secs_f64(),
        out_path.display()
    );
    Ok((n_samples, total_ok_eps))
}

struct AdvSampleRec {
    state: ExtractedState,
    chosen_idx: u8,
    cur_ln: f32,
    adv_targets: Vec<f32>,
}

fn generate_one_adv_episode(
    mut eng: Engine,
    vocab: &NnVocab,
    seed: u32,
    worlds_per_step: usize,
    ms_per_action_world: u64,
) -> Option<(Vec<AdvSampleRec>, i32)> {
    let mut rng = if seed == 0 { 0x1234_5678 } else { seed };
    let mut recs: Vec<AdvSampleRec> = Vec::with_capacity(36);
    let mut steps = 0usize;
    while !eng.is_finished() && steps < 120 {
        let st = vocab.extract_state(&mut eng, None);
        if st.legal_actions.is_empty() {
            break;
        }
        let chosen_act = if st.legal_actions.len() == 1 {
            st.legal_actions[0]
        } else {
            // Sample `worlds_per_step` fresh reshuffled worlds (strictly non-clairvoyant!)
            let mut wseeds = Vec::with_capacity(worlds_per_step);
            for _ in 0..worlds_per_step {
                let _ = Engine::next_rand_u32(&mut rng, 1);
                wseeds.push(if rng == 0 { 1 } else { rng });
            }
            let ln_geos = engine_core::search::eval_actions_fast_pimc(
                &eng,
                &st.legal_actions,
                &wseeds,
                ms_per_action_world,
                2,
                10,
            );
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in ln_geos.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            if best_v > 0.0 {
                let advs: Vec<f32> = ln_geos
                    .iter()
                    .map(|&v| {
                        if v > 0.0 {
                            (v - best_v).clamp(-3.0, 0.0)
                        } else {
                            -3.0
                        }
                    })
                    .collect();
                let cur_ln = (eng.score_of().max(1) as f32).ln();
                recs.push(AdvSampleRec {
                    state: st.clone(),
                    chosen_idx: best_i as u8,
                    cur_ln,
                    adv_targets: advs,
                });
            }
            st.legal_actions[best_i]
        };
        if eng.step(chosen_act).is_err() {
            break;
        }
        steps += 1;
    }
    let final_score = eng.score_of();
    if !eng.is_finished() || final_score <= 0 || recs.is_empty() {
        return None;
    }
    Some((recs, final_score))
}

/// Blind-play counterfactual advantage episode labeled by `ismcts::eval_root_actions_ismcts`
/// strictly from public UIObs screens (`reconcile_public_screen`, zero deck/seed peeking).
fn generate_ismcts_adv_episode(
    idx: &BenchMasterIndex,
    problem: &BenchProblem,
    episode_seed: u32,
    mut planner_rng: u32,
    step_ms: u64,
    vocab: &NnVocab,
    guide: Option<&NnGuidance<'_>>,
) -> Option<(Vec<AdvSampleRec>, i32)> {
    let mut judge = LocalJudge::new(idx, problem, episode_seed).ok()?;
    let mut tracked = ObsTracker::default();
    let mut recs = Vec::with_capacity(36);
    for _ in 0..1024 {
        if judge.is_finished() {
            break;
        }
        let obs = judge.public_obs();
        tracked.observe(&obs);
        let options = obs.get("legal")?.as_array()?;
        let first = options.first()?;
        if first.get(0)?.as_str()? == "select" {
            let i = Engine::next_rand_u32(&mut planner_rng, options.len() as u32) as usize;
            tracked.record_action(&obs, &options[i]);
            judge.step(&options[i]).ok()?;
            continue;
        }
        let (mut base, legal, actions) =
            hydrate_with_shadow(idx, &obs, &problem.loadout, &tracked).ok()?;
        tracked.reconcile_public_screen(idx, &mut base, &obs);
        tracked.sync_shadow(&base);
        let mut code = *legal.first()?;
        if legal.len() > 1 {
            if legal.len() > usize::from(u8::MAX) {
                return None;
            }
            let st = vocab.extract_state(&mut base, Some(&legal));
            let _ = Engine::next_rand_u32(&mut planner_rng, 1);
            if let Some((best, mut values)) = engine_core::search::ismcts::eval_root_actions_ismcts(
                &base,
                &legal,
                planner_rng,
                step_ms,
                1,
                guide,
            ) {
                let top = values[best];
                code = legal[best];
                for v in &mut values {
                    *v = (*v - top).clamp(-3.0, 0.0);
                }
                recs.push(AdvSampleRec {
                    state: st,
                    chosen_idx: best as u8,
                    cur_ln: (base.score_of().max(1) as f32).ln(),
                    adv_targets: values,
                });
            }
        }
        let action = actions.get(&code)?;
        tracked.record_action(&obs, action);
        judge.step(action).ok()?;
    }
    (judge.is_finished() && !recs.is_empty()).then(|| (recs, judge.score()))
}

/// Generate on-policy blind-play counterfactual multi-world advantage dataset (`GKDS0002`)
/// strictly from non-core problems (zero Core-120 / Dev-60 leakage!).
#[allow(clippy::too_many_arguments)]
pub fn generate_adv_training_dataset(
    idx: &BenchMasterIndex,
    problems: &[BenchProblem],
    seeds_per_problem: usize,
    worlds_per_step: usize,
    ms_per_action_world: u64,
    threads: usize,
    nn_model: Option<&Path>,
    ismcts_ms: Option<u64>,
    out_path: &Path,
) -> R<(u64, usize)> {
    let t0 = Instant::now();
    if seeds_per_problem == 0 || worlds_per_step == 0 || !(1..=32).contains(&threads) {
        return Err("expected positive seeds/worlds and 1..=32 workers".into());
    }
    if ismcts_ms.is_none() && ms_per_action_world == 0 {
        return Err("GNRPA needs a positive --ms-per-slice (or pass --ismcts-ms)".into());
    }
    let vocab = Arc::new(NnVocab::from_master(&idx.master));
    let net = nn_model.map(|path| engine_core::nn::GkNet::load(path, Some(vocab.vocab_hash))).transpose()?;
    if let Some(net) = &net {
        if !net.has_adv_head || (net.n_cards, net.n_drinks, net.n_enchs) !=
            (vocab.n_cards, vocab.n_drinks, vocab.n_enchs) {
            return Err("terminal policy labels require a GKNN0002 model matching the master vocabulary".into());
        }
    }
    let cfg = PimcConfig::default();
    let guide = net.as_ref().map(|net| NnGuidance {
        net, vocab: &vocab, val_weight: cfg.nn_val_weight, pol_weight: cfg.nn_pol_weight,
    });
    let core_ids: HashSet<_> = problems.iter().filter(|p| p.core).map(|p| p.id.as_str()).collect();
    let filtered: Vec<_> = problems.iter().filter(|p| !core_ids.contains(p.id.as_str())).collect();
    if filtered.is_empty() {
        return Err("no non-core problems for counterfactual advantage datagen".into());
    }
    let (episode_salt, planner_salt) = (
        if net.is_some() { 0x549c_ba71 } else { 0x7777_8888 },
        0xc812_3df9,
    );
    let mut tasks = Vec::new();
    for (pi, p) in filtered.iter().enumerate() {
        for slot in 0..seeds_per_problem {
            let sd = deterministic_train_seed(&p.id, slot, episode_salt);
            let planner_seed = deterministic_train_seed(&p.id, slot, planner_salt);
            tasks.push((pi, sd, planner_seed));
        }
    }
    let total_tasks = tasks.len();
    let t_count = threads.min(total_tasks);
    eprintln!("GKDS0002 noncore families={}, episodes={total_tasks}, worlds={worlds_per_step}, workers={t_count}",
              filtered.len());
    if let Some(ims) = ismcts_ms {
        eprintln!("paired ISMCTS counterfactual labeling: {ims}ms/step (nn={})", nn_model.is_some());
    } else {
        eprintln!("paired GNRPA: {ms_per_action_world}ms/(action*world)");
    }

    let mut writer = Gkds2Writer::create(out_path, &vocab)?;
    let done_eps = Arc::new(AtomicUsize::new(0));
    let mut total_ok = 0usize;
    let mut sum_score = 0.0f64;

    for chunk in tasks.chunks(128) {
        let local_next = AtomicUsize::new(0);
        let mut chunk_res = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(t_count);
            for _ in 0..t_count {
                let vocab_ref = Arc::clone(&vocab);
                let done_ref = Arc::clone(&done_eps);
                let next_ref = &local_next;
                let filt_ref = &filtered;
                let guide = guide.as_ref();
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let k = next_ref.fetch_add(1, Ordering::Relaxed);
                        if k >= chunk.len() {
                            break;
                        }
                        let (pi, seed, planner_seed) = chunk[k];
                        let p = filt_ref[pi];
                        let ep = if let Some(ims) = ismcts_ms {
                            generate_ismcts_adv_episode(
                                idx,
                                p,
                                seed,
                                planner_seed,
                                ims,
                                &vocab_ref,
                                guide,
                            )
                        } else {
                            build_problem_engine(idx, p, seed).ok().and_then(|(eng, _)| generate_one_adv_episode(
                                eng,
                                &vocab_ref,
                                seed ^ 0x4242_1337,
                                worlds_per_step,
                                ms_per_action_world,
                            ))
                        };
                        if let Some(ep) = ep { local.push((k, ep)); }
                        let d = done_ref.fetch_add(1, Ordering::Relaxed) + 1;
                        if d % 100 == 0 || d == total_tasks {
                            eprintln!(
                                "  [adv-datagen {:>4}/{total_tasks}] elapsed={:.1}s ({:.1} ep/s)",
                                d,
                                t0.elapsed().as_secs_f64(),
                                d as f64 / t0.elapsed().as_secs_f64().max(0.01)
                            );
                        }
                    }
                    local
                }));
            }
            handles.into_iter().flat_map(|h| h.join().expect("datagen worker panicked")).collect::<Vec<_>>()
        });
        chunk_res.sort_unstable_by_key(|(k, _)| *k);
        for (_, (recs, sc)) in chunk_res {
            total_ok += 1;
            sum_score += sc as f64;
            let final_ln = (sc.max(1) as f32).ln();
            for rec in recs {
                writer.write_sample(
                    &rec.state,
                    rec.chosen_idx,
                    final_ln,
                    rec.cur_ln,
                    1.0,
                    &rec.adv_targets,
                )?;
            }
        }
    }
    let n_samples = writer.finish()?;
    eprintln!(
        "GKDS0002 complete: {} counterfactual states from {}/{} episodes | mean_score={:.0} | {:.1}s -> {}",
        n_samples,
        total_ok,
        total_tasks,
        if total_ok > 0 { sum_score / total_ok as f64 } else { 0.0 },
        t0.elapsed().as_secs_f64(),
        out_path.display()
    );
    Ok((n_samples, total_ok))
}

pub fn generate_training_dataset(
    idx: &BenchMasterIndex,
    problems: &[BenchProblem],
    cfg: &GenDataConfig,
    out_path: &Path,
) -> R<(u64, usize)> {
    generate_training_dataset_from(idx, problems, cfg, out_path, 0)
}

/// Generate a disjoint range of local teacher games while retaining the
/// standard non-core filter and deterministic per-problem training tape.
pub fn generate_training_dataset_from(
    idx: &BenchMasterIndex,
    problems: &[BenchProblem],
    cfg: &GenDataConfig,
    out_path: &Path,
    offset: usize,
) -> R<(u64, usize)> {
    let t0 = Instant::now();
    let vocab = Arc::new(NnVocab::from_master(&idx.master));
    let filtered: Vec<&BenchProblem> = problems
        .iter()
        .filter(|p| cfg.include_core || !p.core)
        .collect();
    if filtered.is_empty() {
        return Err("no eligible training problems after core filter".into());
    }

    let mut tasks: Vec<(usize, u32, u64, f32)> = Vec::new();
    let extra_noisy = ((cfg.seeds_per_problem as f32) * cfg.include_suboptimal_value_ratio)
        .round()
        .max(0.0) as usize;
    if cfg.seeds_per_problem == 0 || offset.checked_add(cfg.seeds_per_problem.max(extra_noisy))
        .is_none_or(|n| n > u32::MAX as usize)
    {
        return Err("need a positive training count and an offset within the u32 seed tape".into());
    }
    for (pi, p) in filtered.iter().enumerate() {
        for slot in 0..cfg.seeds_per_problem {
            let sd = deterministic_train_seed(&p.id, offset + slot, 0x1111_2222);
            tasks.push((pi, sd, cfg.oracle_budget_ms, 1.0));
        }
        for slot in 0..extra_noisy {
            let sd = deterministic_train_seed(&p.id, offset + slot, 0x9999_aaaa);
            // Very short 15ms noisy trajectory: teaches Value head suboptimal states (pol_weight=0.0).
            tasks.push((pi, sd, 15, 0.0));
        }
    }

    let total_tasks = tasks.len();
    eprintln!(
        "Generating GKDS dataset: problems={} (include_core={}), episodes={} (oracle={}ms + {}% noisy value eps), threads={}, vocab=(cards={}, drinks={}, enchs={}, hash={:#x})",
        filtered.len(),
        cfg.include_core,
        total_tasks,
        cfg.oracle_budget_ms,
        (cfg.include_suboptimal_value_ratio * 100.0).round() as i32,
        cfg.threads,
        vocab.n_cards,
        vocab.n_drinks,
        vocab.n_enchs,
        vocab.vocab_hash,
    );

    let mut writer = GkdsWriter::create(out_path, &vocab)?;
    let done_eps = Arc::new(AtomicUsize::new(0));
    let next_idx = Arc::new(AtomicUsize::new(0));
    let inner_threads = if cfg.strong_route {
        if cfg.threads >= 16 { 6 } else if cfg.threads >= 8 { 4 } else { 2 }
    } else {
        1
    };
    let t_count = (cfg.threads / inner_threads).clamp(1, 32).min(total_tasks);
    let strong_route = cfg.strong_route;

    // Process in chunks of 512 episodes so memory stays tiny while all 24 cores stay 100% saturated.
    let batch_size = 512usize;
    let mut total_ok_eps = 0usize;
    let mut sum_score = 0.0f64;

    for chunk in tasks.chunks(batch_size) {
        let local_next = AtomicUsize::new(0);
        let chunk_res: Vec<Vec<(Vec<SampleRec>, i32)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(t_count);
            for _ in 0..t_count {
                let vocab_ref = Arc::clone(&vocab);
                let done_ref = Arc::clone(&done_eps);
                let next_ref = &local_next;
                let filt_ref = &filtered;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let k = next_ref.fetch_add(1, Ordering::Relaxed);
                        if k >= chunk.len() {
                            break;
                        }
                        let (pi, seed, budget, pw) = chunk[k];
                        if let Some(ep) = generate_one_episode(idx, &vocab_ref, filt_ref[pi], seed, budget, pw, strong_route, inner_threads) {
                            local.push(ep);
                        }
                        let d = done_ref.fetch_add(1, Ordering::Relaxed) + 1;
                        if d % 500 == 0 || d == total_tasks {
                            eprintln!(
                                "  [datagen {:>5}/{total_tasks}] elapsed={:.1}s ({:.1} ep/s)",
                                d,
                                t0.elapsed().as_secs_f64(),
                                d as f64 / t0.elapsed().as_secs_f64().max(0.01)
                            );
                        }
                    }
                    local
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let _ = next_idx.fetch_add(chunk.len(), Ordering::Relaxed);

        for thread_eps in chunk_res {
            for (recs, sc) in thread_eps {
                total_ok_eps += 1;
                sum_score += sc as f64;
                for rec in recs {
                    writer.write_sample(
                        &rec.state,
                        rec.chosen_idx,
                        rec.final_ln,
                        rec.cur_ln,
                        rec.pol_weight,
                    )?;
                }
            }
        }
    }

    let n_samples = writer.finish()?;
    eprintln!(
        "GKDS complete: {} samples from {}/{} episodes | mean_score={:.0} | {:.1}s -> {}",
        n_samples,
        total_ok_eps,
        total_tasks,
        if total_ok_eps > 0 { sum_score / total_ok_eps as f64 } else { 0.0 },
        t0.elapsed().as_secs_f64(),
        out_path.display()
    );
    Ok((n_samples, total_ok_eps))
}
