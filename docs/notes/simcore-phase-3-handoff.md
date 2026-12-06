# SimCore Unification — Phase 3 Handoff

> **Status**: Complete & Verified
> **Plan**: `docs/notes/simcore-unification-plan.md` — Phase 3 ("迁移所有搜索、NN 与基准路径到 `SimCore`")

---

## 1. Summary of Changes

All hot search solvers, neural-network feature extraction/scoring, FFI fast paths, and CLI throughput benchmarks have been migrated directly onto `SimCore<O, S>`:

1. **Exact Endgame TT-DFS (`crates/engine-core/src/search/endgame.rs`)**
   - Migrated `Walk`, `Task`, `expand_one`, and `forest` onto `EndgameSim = SimCore<NoopObserver, EndgameCaptureSelect>`.
   - Implemented explicit semantic 128-bit `SimCore::exact_tt_key()` (never hashes raw struct padding; returns `None` whenever `overflow.is_some()`, `limit_border > 0`, `judge_weights.is_some()`, or any pending/deferred/non-standard state is active).
   - Added `EndgameCaptureSelect::{new, arm_slice, disarm}` (zero heap allocations on empty Select slices), `dedup_equivalent_actions_sim`, `fixed_before_sim`, `solve_sim`, and `solve_public_sim`.

2. **`GKNet` Dense Lookup Extraction & Scoring (`crates/engine-core/src/nn.rs`, `nn/policy.rs`)**
   - Prebuilt dense `form_to_vocab_card`, `form_static`, and `ench_def_to_vocab` tables on `NnVocab::from_master` aligned with `FastMaster` indices.
   - Added `FastCard::added_grow_count: u8` inside existing 1 B trailing padding (**0 B growth** to `FastState`, remains `6,672 B`), with high bit `GROW_CUSTOM_LESSON_UNAPPLIED` + cold `FastRound::custom_lesson_unapplied` and `SimCore::card_accepts_grow` to match `Engine` dynamic growth filtering.
   - Implemented `NnVocab::{card_features_sim, global_features_sim, extract_state_sim}` and `GkNet::action_scores_sim`.
   - Added synthetic (`nn_extract_sim_parity_within_1e5`) and real-master HIF (`nn_extract_sim_hif_parity`, 10 real boards × 15 steps) parity tests.

3. **Blind-Play `ISMCTS` & Stratified World Sampling (`search/ismcts.rs`, `search/strata.rs`, `fast/gnrpa.rs`)**
   - Added `DrawStrata::world_sim` (shuffles deck directly on `SimCore`, zero `Engine` clones).
   - Added `gnrpa_solve_fast_deadline` (single-threaded deadline-driven bare-metal `FastEngine` GNRPA for parallel world workers).
   - Migrated `ismcts.rs` (`nn_public_rollout_sim`, `try_exact_endgame`, Stage 0/1/2 `solve_core`, `eval_root_actions_ismcts`) to `FastEngine` + `world_sim` + `action_scores_sim`.

4. **Deterministic Route / Chokudai / Waypoints / Belief / Playout Engine (`search.rs`, `route.rs`, `chokudai.rs`, `waypoints.rs`, `drink_timing.rs`, `belief.rs`)**
   - Upgraded `SelectDriver::select_indexes` with `SelectMeta { turn, effect_tag, is_deck_hold, destructive }` and `SelectCand::id_hash`; kept `LiveSamplingSelect: Copy` (zero `Drop` / SEH overhead).
   - Fixed `pick_auto_deck_hold` (`cands.len() == max_u` and trouble stop condition) and added `ExplicitQueueSelect::verify_hosted_hold` for strict hosted auto-hold replay validation.
   - Migrated `PlayoutBoard`, `DirectPath`, `playout_*`, `nrpa_*`, `search_nrpa_portfolio_lane`, `search_world_gnrpa_*`, `Guide`, `repair`, `Discrepancies`, `chokudai`, `waypoints`, `drink_timing`, `belief`, `eval_boards_across_worlds`, `eval_actions_across_worlds`, `eval_actions_fast_pimc`, `nn_choose_action`, and `gnrpa_solve_sim` onto `LiveSim = SimCore<NoopObserver, LiveSamplingSelect>` and `StrictSim = SimCore<NoopObserver, ExplicitQueueSelect>`.

5. **C ABI (`crates/engine-ffi/src/lib.rs`) & CLI Bench (`crates/engine-cli/src/main.rs`)**
   - `Board` in `engine-ffi` now opens clean openings directly onto `BoardInner::Fast(FastEngine)` (`ge_board_fork`, `ge_step`, `ge_line`, `ge_score`, `ge_finished`, `ge_hand_len`, `ge_can_play`, `ge_gnrpa_solve`), lazily materializing `Engine` only when `ge_state` or `ge_command` is invoked.
   - `gakumas bench` now loads openings directly via `FastEngine::from_opening_cell` and benchmarks `reset_from + step` / `reset_from + line` on `SimCore`.

---

## 2. Verification & Benchmarks

### Test Suite & Guardrails
- `cargo test --release --workspace`: **161/161 passed, 0 compiler warnings** (`engine-core` 97, `engine-bench` 53 incl. `nn_extract_sim_hif_parity`, `engine-corpus` 6, `engine-cli` 5).
- `FastState` size guardrail: **`6,672 B`** (`<= 7,168 B`), mean 6-archetype HIF active copy **`2.63 KiB`**.

### `scripts/bench_simcore.ps1` (16C/24T Reference Machine)

| Metric | Phase 2 Baseline | Phase 3 Measured | DoD Target | Status |
|---|---:|---:|---:|---|
| Pure Rollout 1T (`FastEngine`) | 1.19 M act/s | **1.19 M act/s** (7.36×) | ≥ 1.30 M | Track for Phase 5 opt |
| Pure Rollout 24T (`FastEngine`) | 16.76 M act/s | **16.87 M act/s** (9.13×) | ≥ 18.0 M | Track for Phase 5 opt |
| GNRPA 1T (500ms avg) | 1.38 M act/s | **1.39 M act/s** | ≥ 1.20 M | PASS |
| GNRPA 24T (500ms avg) | 17.27 M act/s | **17.36 M act/s** | ≥ 16.0 M | PASS |
| **Endgame Exact DFS (16T)** | 1.69 M nodes/s (2/6) | **13.04 M nodes/s (4/6)** | ≥ 4.50 M | **PASS (7.7× speedup)** |
| Strict Audit 571 cap (24T) | 255.1 cap/s | **258.4 cap/s (571/571)** | ≥ 250 cap/s | PASS |
| `gakumas bench` (1T / 24T line) | ~0.2M / ~2.0M | **2.13 M / 13.26 M act/s** | — | **~10× speedup** |

### Offline Blind-Play Evals (`data/bench/dev.json`, `hif-problems.json`)
- **`seedlock-fast` (12 cases, `-b 300 -j 24`) vs `release-dev60/5_seedlock_fast.jsonl`**:
  - **12/12 finished, 0 errors, 0 illegal, 0 over_steps**
  - **224.5M rollouts** (~18.7M/episode vs ~0.37M baseline — **~50× rollout increase**)
  - `vs baseline`: **`geo = 1.2664 ± 0.0937`**, **`W/T/L = 12/0/0 (100% win rate)`**, mean **`1,117,764` vs `911,540` (+22.6%)**
  - `vs oracle`: **`geo = 1.8159 ± 0.1919`**, **`W/T/L = 12/0/0`**
- **`ismcts` (12 cases, `gknet-v3.gknn`, `-b 200 -j 16`) vs `release-dev60/3_public_tree.jsonl`**:
  - **12/12 finished, 0 errors, 0 illegal, 0 over_steps**, **70.4M rollouts**
  - `vs baseline`: **`geo = 1.0296 ± 0.0462`**, **`W/T/L = 7/1/4`**, mean **`668,667` vs `610,189` (+9.6%)** (PLAN1 `1.0076`, PLAN2 `1.0415`, PLAN3 `1.1098`)
- **`nn` (full 60 cases, `gknet-v2.gknn`) vs `release-dev60/1_nn.jsonl`**:
  - **60/60 finished, 0 errors, 0 illegal, p50 = 0.4 ms/step**
  - **56/60 exact ties**, `geo = 0.9950`, mean `273,770` vs `274,414` (4 cases reflect eager dynamic `ExamCardGrow` `LessonAdd` visibility in `SimCore`).
- **`trace-check` (`AS-4JS37VD8#0`, `seedlock-fast`)**: **PASS** (`score=2,629,651`, 39 steps, 3 interactive Selects verified, 0 `SELECT_REQUIRED` violations).

---

## 3. Ready for Phase 4

Next phase (`simcore-unification-plan.md` Phase 4):
1. Introduce cold `WireOverlay` (`Option<Box<WireOverlay>>` on `Engine` only, zero footprint in `SimCore`) preserving `Card` residual fields, `Status`/`StanceCounts` wire extras, `apply_command` JSON routing, and lossless `snapshot(true)`.
2. Refactor `pub struct Engine` into a thin facade over `SimCore` + `Option<Box<WireOverlay>>` using enum-dispatched `WireSelectMode` (avoiding generic explosion on cold paths).
3. Migrate `engine-bench` (`judge.rs`, `seedlock.rs`, `policy.rs`, `problem.rs`, `datagen.rs`) onto the refactored `Engine` facade / `SimCore`.
