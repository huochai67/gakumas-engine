# SimCore Unification — Phase 2 Handoff (`SimObserver`, `SelectDriver`, Direct Bootstrap & Strict Corpus Audit)

Date: 2026-12-06
Plan: [simcore-unification-plan.md](simcore-unification-plan.md)
Previous Phase: [simcore-phase-1-handoff.md](simcore-phase-1-handoff.md) (`7991314`)

## 1. Objectives & Summary

Phase 2 generalizes the hot kernel into `SimCore<O: SimObserver = NoopObserver, S: SelectDriver = AutoSelect>` (keeping `pub type FastEngine = SimCore<NoopObserver, AutoSelect>;`), implements direct JSON/`Cell` opening bootstrap without constructing a legacy `Engine`, and migrates `engine-corpus` strict native auditing directly onto `SimCore<AuditObserver, HistoryReplaySelect>`.

Key outcomes:
1. **Zero-Cost `SimObserver` (`crates/engine-core/src/fast/observer.rs`)**:
   - Compile-time gated via `const ENABLED: bool` and ZST associated types (`PlayGuard = ()`, `EffectPre = ()`) on `NoopObserver`, preserving zero MSVC SEH unwind overhead and zero `FastState` size growth (`size_of::<FastState>() = 6,672 B`).
   - `AuditObserver` provides typed `AuditFrame`, `AuditCardSnap`, `AuditProbe`, `NativeCreatedEntry`, per-card `guid`/`fixed_deck_order`/`uid`/`dynamic_grow_ids`, `effect_states`, `terminal_effect_state`, `native_created_applied`, and `unsupported` tracking without allocating JSON `Cell` trees inside the hot execution kernel.
2. **Zero-Cost `SelectDriver` (`crates/engine-core/src/fast/select.rs`)**:
   - Compile-time gated via `const HAS_CUSTOM_SELECT: bool` / `const HAS_MOVE_TARGETS: bool` and ZST `SavedTargets = ()` on `AutoSelect`.
   - Implements all 5 concrete strategies: `AutoSelect`, `LiveSamplingSelect`, `EndgameCaptureSelect`, `ExplicitQueueSelect` (`SELECT_REQUIRED`, min/max/shortage validation, `used X/Y Selects` check), and `HistoryReplaySelect` (authoritative native `historyActions` cursor, `choicesByPlay`, `moveTargets`, `holdReleaseTargets`, auto-select tie-breaking).
3. **Direct Opening Bootstrap (`crates/engine-core/src/fast/bootstrap.rs`)**:
   - `SimCore::<O, S>::from_opening_cell(master, opts)` constructs boards directly from capture/contest/hosted opening JSON without instantiating or running legacy `Engine`.
   - Typed audit commands (`play_audit`, `drink_audit`, `end_turn_audit`, `finalize_audit`, `apply_audit_command`) and `SimCore<O, ExplicitQueueSelect>::step_with_selects`.
4. **Strict Corpus Audit Migration (`crates/engine-corpus/src/audit.rs`)**:
   - `audit_one_log` now executes entirely on `SimCore<AuditObserver, HistoryReplaySelect>` with typed `AuditFrame` comparison (zero per-card `String` formatting on passing pools and direct `Value -> Cell` conversion).
   - Passes **571 / 571** (`data/review-compact.gkc`) and **22,845 / 22,845** (`data/examcapture-full.gkc`) clean EXACT.

## 2. Modified & Added Files

- Added [observer.rs](../../crates/engine-core/src/fast/observer.rs) — `SimObserver` trait, `NoopObserver`, `AuditObserver`, `AuditFrame`, `AuditCardSnap`, `AuditProbe`.
- Added [select.rs](../../crates/engine-core/src/fast/select.rs) — `SelectDriver` trait and all 5 concrete drivers (`AutoSelect`, `LiveSamplingSelect`, `EndgameCaptureSelect`, `ExplicitQueueSelect`, `HistoryReplaySelect`).
- Added [bootstrap.rs](../../crates/engine-core/src/fast/bootstrap.rs) — `SimCore::from_opening_cell`, audit command entry points, and `step_with_selects`.
- Updated [mod.rs](../../crates/engine-core/src/fast/mod.rs) — exported `SimCore`, `FastEngine`, observer/select types, and `bootstrap`.
- Updated [master.rs](../../crates/engine-core/src/fast/master.rs) — added `FastMaster::form_ids`/`form_id_str`, `CustomUpVariant` + `FastRound::compile_custom_variant`, `FastRound::drink_ids`/`auto_select`/`select_plan_three`/`select_effect_type`/`card_custom_raw`, and fixed `FORM_IS_ACT`/`FORM_IS_MEN`/`FORM_IS_TRB` to trust non-empty master `category`.
- Updated [state.rs](../../crates/engine-core/src/fast/state.rs) — parameterized `SimCore<O, S>`, added `capture_audit_frame`, `copy_piles_u16`, `take_last_error`, public read accessors, `CustomUpVariant` import, and `PlayCardLesson`/`PlayCardSkill` presence threshold alignment.
- Updated [exec.rs](../../crates/engine-core/src/fast/exec.rs) — parameterized `impl<O, S> SimCore<O, S>`, wired `SimObserver` and `SelectDriver` hooks, extended `Copy` `FastErr`, added `apply_custom_up_variant` on upgrade/revert, and fixed subtle rule divergences uncovered by the 22,845-capture audit.
- Updated [master.rs](../../crates/engine-core/src/master.rs) — added `PlayCardLesson` / `PlayCardSkill` to `compile_trigger_clauses` presence list.
- Updated [gnrpa.rs](../../crates/engine-core/src/fast/gnrpa.rs), [replay.rs](../../crates/engine-core/src/replay.rs), [selection.rs](../../crates/engine-core/src/selection.rs) — supporting visibility & `FastErr` arms.
- Updated [audit.rs](../../crates/engine-corpus/src/audit.rs) — migrated `audit_one_log` to `SimCore<AuditObserver, HistoryReplaySelect>` with typed `AuditFrame` comparison.
- Updated [tests.rs](../../crates/engine-core/src/fast/tests.rs) — added 6 Phase 2 `SimCore` Select & Audit regression tests covering recorded select counts/order, duplicate/out-of-range rejection, explicit min/max/`SELECT_REQUIRED`/unused-select enforcement, `Shortage` recorded vs interactive bounds, ended recorded history, and native-created identity application.

## 3. Subtle Rule Divergences Fixed via Full 22,845-Capture Strict Audit

Running the entire 22,845-capture real-game corpus directly on `SimCore` uncovered and resolved 6 subtle edge cases:
1. **Temporary upgrade eligibility & revert (`hski_11t_373298740`)**: `can_temp_upgrade` now checks base `up=0` upgradeability (matching `pools.rs:527`), `exec_card_upgrade` pops a support upgrade layer at max level, and `revert_support_upgrades` normalizes `effect_levels`/`base_up` even when `CARD_HAS_SUPPORT` is unset.
2. **Customized cards upgraded by support/effect (`12` captures)**: Precompiled `CustomUpVariant` per `(grown_slot, up)` on `FastRound` so upgrading (`#1 -> #2`) and reverting (`#2 -> #1`) rebinds `EffectChange`, `PlayEffectTriggerChange`, `EffectAdd`, `PlayTriggerChange`, `PlayMovePositionChange`, and `CardStatusEnchantChange` with zero runtime `Cell` allocation.
3. **Hand arrival force-play drain (`3` `kllj` Encore captures)**: `apply_card_move_trigger` now flushes aggressive hooks and drains non-command-owned force plays immediately on `MOVE_TRIG_HAND` (matching `pools.rs:1357-1360`), and `exec_force_play_search` / `pop_force_play` properly distinguish `command_owned` (`in_play_card || in_turn_end`).
4. **Card category vs ID heuristic (`3` Plan 3 `めちゃかわプリ` captures)**: `p_card-03-act-2_073` contains `"-act-"` in its ID while its master `category` is `ProduceCardCategory_MentalSkill`; `FastMaster` now trusts non-empty `category` before falling back to ID substrings, and `PlayCardLesson`/`PlayCardSkill` clauses use presence threshold `1`.
5. **Opening card growth arming (`3` `review-compact` captures)**: `CardStatusEnchantChange` overrides and restored-snapshot cards are armed cleanly after snapshot restoration without skipping enchant registration.

## 4. Verification Results

- **Full Strict Corpus Audits (`gakumas audit -j 24`)**:
  - `data/review-compact.gkc`: **571 / 571 clean EXACT -> PASS** (2.24–2.27s, **251.0–254.8 cap/s**).
  - `data/examcapture-full.gkc`: **22,845 / 22,845 clean EXACT -> PASS** (183.92s, 124.2 cap/s).
- **Workspace release tests (`cargo test --release --workspace`)**:
  - **0 compiler warnings** across all 5 crates.
  - **159 / 159 passed** (`engine-core`: 96, `engine-bench`: 52, `engine-corpus`: 6, `engine-cli`: 5; 1 ignored study).
- **Benchmark (`scripts/bench_simcore.ps1`)**:
  - `FastState` size: **6,672 B** (`<= 7,168 B` guardrail — 0 B growth vs Phase 1); mean HIF active copy: **2.63 KiB**.
  - Pure Rollout `FastEngine` 1T / 24T: **1.19 M act/s** (7.16× vs `Engine`) / **16.76 M act/s** (8.97× vs `Engine`).
  - GNRPA (500ms/board, 6 archetypes) 1T / 24T: **1.39 M act/s** / **17.36 M act/s**.
  - Endgame Exact DFS (16T, last 2 turns): **1.69 M nodes/s** (still on legacy `Engine` until Phase 3).

## 5. Next Phase (Phase 3)

Proceed to **Phase 3: Migrate Hot Search Stack & `GKNet` to `SimCore`**:
- `search/endgame.rs`: Migrate exact DFS worker stack to `SimCore<NoopObserver, EndgameCaptureSelect>` with semantic `exact_tt_key() -> Option<(u64, u64)>` (target: 16T ≥ **4.5M–5M+ nodes/s**).
- `search/route.rs`: Run Chokudai MAP-Elites, dual-island GNRPA, L2 drink calendar, and waypoints on `SimCore<NoopObserver, LiveSamplingSelect>` + `ExplicitQueueSelect` verification.
- `nn.rs`: Prebuild dense integer lookup tables in `NnVocab` and implement `extract_state_sim(&SimCore)` (parity `<= 1e-5` vs `Engine`).
- `search/ismcts.rs`: Migrate `DrawStrata`, screening, search, and NN rollout continuation to `SimCore`.
- `engine-ffi` & `gakumas bench`: Switch `ge_board_*` internals & bench harness to `SimCore`.
