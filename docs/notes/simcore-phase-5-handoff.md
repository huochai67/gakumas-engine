# SimCore Unification — Phase 5 Final Handoff & Definition of Done Sign-Off

**Date**: 2026-12-06  
**Plan**: [simcore-unification-plan.md](./simcore-unification-plan.md) — Phase 5 ("退役旧执行器并完成目录收口") & Section 6 DoD  
**Base Commit**: `59f3427` (Phase 4)

---

## 1. Summary of Changes

Phase 5 completes the Option C `SimCore` unification, deleting all duplicate legacy rule executors, promoting `sim/` with domain-split execution modules, optimizing the `FastEngine` rollout hot path, and signing off every Section 6 Definition of Done gate:

1. **Retired All 6 Duplicate Legacy Rule Executors (~8,729 LOC Deleted)**:
   - Deleted `crates/engine-core/src/{turn,effects,enchants,gauges,pools,growth}.rs` and legacy TLS select hooks (`SILENT_REPLAY`, `implicit_hosted_pick`, `sample_select_live`, `is_deck_hold_select`, `pick_online_auto_deck_hold`, `select_effect_tag`, `select_candidate_code`, `select_stop_code`) in `search.rs`, legacy `endgame::capture` in `search/endgame.rs`, and unused legacy selector fields in `model.rs`.
   - Extracted read-only master-row views into `crates/engine-core/src/master_views.rs` (`EffectProgram`, `EffectView`, `BaseCosts`, `CardCosts`, `pays_stamina`, `grow_type`, `CardFilter`, `SearchView`, `matches_form_pure`, `matches_form_static`, `initial_card_check`, `EnchantOptions`, `TriggerInputs`, `clauses`, `resolve_enchant_effect`).
   - Consolidated read-only `Engine` query helpers, opening grow helpers, and thin `SimCore`-delegating facade bridges in `crates/engine-core/src/wire.rs` (zero duplicate rule execution).
   - Fixed subtle wire round-trip parity bugs caught during Dev-60 verification:
     - `Engine::playable_this_turn()` now uses `play_count + (play_per_turn - base_plays_spent).max(0) + playableValueAdd` (fixing phantom `+1 playableValueAdd` hydration on extra-play steps).
     - `Engine::score_of()` honors `config.judge_weights`.
     - `sync_engine_from_sim()` syncs `e.parameter`, `Card::support_upgrades` (preserving `CARD_HAS_SUPPORT` across wire round-trips), and full `applied_grows` fields.
     - `SimCore::fire_opening_audition_entry()` uses `tick_phase(PhaseKind::StartPlay, EVT_NONE)` for hosted openings and fires `ExamStartTurn`/`ExamTurnTimer`/`StartExamPlay` in registration order.
   - Migrated 12 behavioral regression tests from deleted legacy files into `crates/engine-core/src/sim/tests.rs` and pruned all dead helpers across `lib.rs`, `card.rs`, `config.rs`, `enchant_state.rs`, `master.rs`, `master_views.rs`, `model.rs`, `replay.rs`, `search.rs`, `status.rs`.

2. **Promoted `crates/engine-core/src/fast/` → `crates/engine-core/src/sim/` & Split `exec.rs` into 9 Domain Submodules**:
   - `crates/engine-core/src/sim/{mod,master,state,observer,select,overflow,bootstrap,gnrpa,tests}.rs`
   - `crates/engine-core/src/sim/exec/{mod,gauges,search_match,enchants,pools,growth,effects,turn,accessors}.rs`
   - Kept backwards-compatible re-export `pub use sim as fast;` in `crates/engine-core/src/lib.rs` while updating workspace crate imports (`engine-core`, `engine-corpus`, `engine-bench`, `engine-ffi`, `engine-cli`, `simcore_bench.rs`) to `sim::`.

3. **Hot-Path Optimization of `SimCore` Rollout Execution (+29% 1T / +25% 24T)**:
   - `sim/exec/enchants.rs`: `#[inline(always)]` empty-phase early-return wrappers for `fire_phase` and `tick_phase` (avoiding 56 B `PhaseEvt` construction and cross-function calls when `phase_masks[ph] == 0`), `#[inline(always)]` `fire_watch`, and single-clause fast path in `enchant_condition_holds`.
   - `sim/exec/pools.rs`: `#[inline(always)]` wrappers for `apply_card_move_trigger` and `revert_support_upgrades`, `move_cards_detached_one` (skipping redundant 5-pile scans after `!card_in_any_pile`), `discard_hand_fast` (direct `hand -> grave` without double 5-pile scans), and guarding `apply_custom_up_variant`/`arm_card_growth_one` behind `if upgraded` in `check_support_upgrades`.
   - `sim/exec/search_match.rs` & `accessors.rs`: bitmask-guarded pure-integer fast paths (`STAM_MULT_MASK`, `STAM_FIX_MASK`, `BUFF_COST_MASK`) in `can_play_card_no_limit` and `card_stats`, hoisted `cardPlayLimit` check out of `legal_actions` hand loop, single-pass `capture_gate`, and `#[inline(always)]` `check_trigger_idx` with single-clause fast path.
   - `sim/exec/turn.rs` & `gauges.rs`: `#[inline(always)]` fast-empty wrappers for `drain_force_plays`, `fire_scheduled`, `take_effect_play_count_buff`, `apply_turn_gimmicks`, and `flush_aggressive_hooks`, plus bitmask-guarded integer fast paths in `add_review`, `add_concentration`, `add_aggressive`, `add_fpp`, and `calc_add_param`.

4. **Documentation Updates**:
   - Updated [README.md](../../README.md) and [docs/README.md](../README.md) with the unified `SimCore<O, S>` architecture, measured benchmarks, and Phase 0–5 handoff links.

---

## 2. Final Section 6 Definition of Done Verification Matrix

All measurements taken on the 16C/24T reference machine (Intel Core i7-13700HX, Windows x64, `--release`).

| # | DoD Criterion | Target | Final Measured Result | Status |
|---|---|---|---|---|
| **1** | Workspace release build & unit tests | 100% pass, **0 warnings** | **152/152 PASS** (`engine-core` 88, `engine-bench` 53, `engine-corpus` 6, `engine-cli` 5), **0 compiler warnings** | **PASS** |
| **2a** | Strict audit (`data/review-compact.gkc`, 24T) | **571/571 clean EXACT**, ≥ 250 cap/s | **571/571 clean EXACT** (`2.27 s`, **251.5 cap/s**) | **PASS** |
| **2b** | Strict audit (`data/examcapture-full.gkc`, 24T) | **22,845/22,845 clean EXACT** | **22,845/22,845 clean EXACT** (`179.32 s`, **127.4 cap/s**, +8.8% vs pre-unification 117.1 cap/s) | **PASS** |
| **3a** | `FastState` L1 guardrail | `<= 7,168 B` | **`6,672 B`** (mean 6-archetype HIF active copy **`2.56 KiB`**) | **PASS** |
| **3b** | Pure Rollout 1T / 24T (`FastEngine`, 6 HIF 2nd half) | ≥ **1.30 M** / ≥ **18.0 M** act/s | **1.47 M act/s (1T)** / **19.60 M act/s (24T)** (+13.4% / +8.9% above target) | **PASS** |
| **3c** | GNRPA 1T / 24T (500 ms avg, 6 HIF archetypes) | ≥ **1.20 M** / ≥ **16.0 M** act/s | **1.61 M act/s (1T)** / **19.57 M act/s (24T)** (+34.0% / +22.3% above target) | **PASS** |
| **3d** | Endgame Exact DFS (16T, last 2 turns) | ≥ **4.50 M** nodes/s | **13.35 M nodes/s**, 4/6 proven (**2.97×** target) | **PASS** |
| **3e** | CLI `gakumas bench` (8 openings, 24T `fork+line`) | — | **2.97 M (1T) / 15.02 M (24T) act/s** (**15.2×** vs pre-unification 985K act/s) | **PASS** |
| **4a** | Dev-60 `seedlock-fast` (`-b 500 -j 24`, full 60 eps) | ≥ baseline, 0 errors/illegal | **60/60 finished, 0 err/illegal**, **1.80B rollouts**, mean **`1,038,864`** vs `756,062` (+37.4%), `geo_vs_base = 1.2964 ± 0.0529` (**54W/2T/4L**), `geo_vs_oracle = 2.1442 ± 0.1487` (**59W/0T/1L**) | **PASS** |
| **4b** | Dev-60 `ismcts` (`gknet-v3`, `-b 300 -j 24`, full 60 eps) | ≥ baseline, 0 errors/illegal | **60/60 finished, 0 err/illegal**, **794.8M rollouts**, mean **`467,710`** vs `406,252` (+15.1%), `geo_vs_base = 1.0368 ± 0.0509` (30W/1T/29L), `geo_vs_oracle = 1.0605 ± 0.0675` (**35W/0T/25L**) | **PASS** |
| **4c** | Dev-60 `nn` (`gknet-v2` & `gknet-v3`, full 60 eps) | ≥ baseline, 0 errors/illegal | `gknet-v2`: **60/60**, mean **`274,797`** vs `274,414` (52/60 exact ties, `p50=0.3ms`); `gknet-v3`: **60/60**, mean **`299,853`**, `geo_vs_oracle = 0.6918 ± 0.0425`, `p50=0.4ms` | **PASS** |
| **4d** | `gkbench trace-check` (PLAN1 / PLAN2 / PLAN3) | 0 failures, 0 `SELECT_REQUIRED` | **PASS** on `AS-23D5RE8A#0` (`24,064`, 21 steps), `AS-K46XXQEY#0` (`3,717,195`, 33 steps), `AS-4JS37VD8#0` (`3,128,299`, 39 steps, 3 interactive Selects verified) | **PASS** |
| **5** | Single source of truth | Only `SimCore` executor retained | All 6 legacy rule executors deleted; 100% of audit, search, NN, FFI, CLI, and `Engine` wire sessions run on `SimCore<O, S>` | **PASS** |

---

## 3. Unification Commit Trail (Phases 0–5)

- **Phase 0 (`baa200c`)**: L1 guardrail (`size_of::<FastState>() <= 7168`), synthetic differential fuzz suite, `simcore_bench.rs`, `scripts/bench_simcore.ps1`.
- **Phase 1 (`7991314`)**: Cold `OverflowState` & `OverflowPools`, zero capacity limits, 100% pure-integer rule completeness.
- **Phase 2 (`a393f66`)**: `SimCore<O, S>`, `SimObserver`, `SelectDriver`, direct JSON bootstrap, and 22,845/22,845 strict audit on `SimCore`.
- **Phase 3 (`a6f9d46`)**: Search solvers (`endgame`, `ismcts`, `strata`, `route`, `chokudai`, `waypoints`, `drink_timing`, `belief`), `GKNet` dense lookup, `engine-ffi`, and `gakumas bench` migrated to `SimCore`.
- **Phase 4 (`59f3427`)**: `WireOverlay` and `SimCore`-backed `Engine` execution facade (`wire.rs`).
- **Phase 5 (this commit)**: Legacy rule executors deleted, `fast/` promoted to `sim/` with 9-file `sim/exec/` split, hot-path rollout optimization, documentation updated, and full Section 6 DoD verified.
