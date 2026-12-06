# SimCore Unification — Phase 1 Handoff (Zero-Limit Overflow & 100% Rule Completeness)

Date: 2026-12-06
Plan: [simcore-unification-plan.md](simcore-unification-plan.md)
Previous Phase: [simcore-phase-0-handoff.md](simcore-phase-0-handoff.md) (`baa200c`)

## 1. Objectives & Summary

Phase 1 eliminates **every capacity ceiling** and **every rule gap** between `FastEngine` and `Engine` so that `FastEngine` is a true 100% semantic superset of `Engine`'s rule execution — without increasing `FastState`'s L1-resident footprint or allocating on normal boards.

Key outcomes:
1. **Cold `OverflowState` (`crates/engine-core/src/fast/overflow.rs`)**:
   - Stored as `overflow: Option<Box<OverflowState>>` on `FastEngine` (NOT inside `FastState`), keeping `size_of::<FastState>() = 6,672 B` (within the 7,168 B compile-time L1 guardrail; +8 B from Phase 0 for `PhaseKind::ExamStatusChange`).
   - 99.99% of normal games keep `overflow == None` (zero heap allocation, zero SEH/Drop overhead on hot paths).
   - Transparently absorbs every capacity limit: `> 64` cards (`extra_cards`), `handLimit / holdLimit > 16` or `> 64` pile sizes (`OverflowPools`), `> 48` status layers (`extra_layers`), `> 48` enchants (`extra_enchants`, `enchant_owners_ov`, `extra_phase_present`), `> 16` scheduled timers (`extra_sched`), `> 8` drinks (`extra_drinks`), `> 16` gimmicks (`extra_gimmick_*`), `future_deck`, `> 16` transient queues (`extra_phase_queue`, `saved_phase_queues`, `extra_pending_arrivals`, `extra_deferred_after`, `extra_force_plays`, `extra_pending_grows`), dynamic runtime search grows (`dyn_search_grows`), post-play `*Reduce` grows (`post_play_grows`), and `unmodeled: Vec<String>`.
2. **100% Rule Completeness & Native Integer Search**:
   - **Zero `crate::Card` in `fast/`**: Replaced `FastRound::grown_cards: Vec<Arc<crate::Card>>` with pure integer `FastEffectMeta`, `FastSearchMeta`, `FastMaster::groups`, `FastMaster::search_static_form_bits`, and `FastRound::card_search_grows`.
   - **Zero `SearchPos::Other`**: `parse_search_pos` matches `pools.rs:588-613` identically (unrecognized positions default to `Deck`).
   - **Added `PhaseKind::ExamStatusChange`** (phase 25, `PHASE_COUNT = 26`) and fired it on status grant in `apply_status`.
   - **Added missing `GrowKind` variants**: `LessonReduce`, `LessonCountReduce`, `BlockReduce`, `ReviewReduce`, `AggressiveReduce`, `LessonBuffReduce`, `FullPowerPointReduce`, `CardStatusEnchantChange`, with post-play payout semantics matching `Engine::apply_grow_modifier` (`turn.rs` / `growth.rs` / `gauges.rs`).
   - **Added `EffectBinding::Inline` & `EnchantEffect::Unknown`** via `EFF_INLINE_BIT = 0x8000` and `FastRound::inline_effects` (covering inline enchant effects, inline scheduled timers, and inline gimmick effects).
   - **Unified `plan_code` interning**: Replaced the hardcoded 4-plan cap with interned `FastMaster::plan_ids` (0=Common, 1..3=Plan1..3, 4..254=custom, 255=empty), supporting arbitrary plans in `ProduceCardPool` fresh pools.
   - **Unified `strict` / `unmodeled` semantics**: `FastEngine::record_unmodeled` mirrors `Engine::unmodeled` (`strict = false` records message and continues `Ok(())`; `strict = true` records message and returns `Err(FastErr::Unsupported)`). No capacity-based or rule-gap `FastErr::Unsupported` returns remain in `fast/exec.rs`.
   - **`FastRound::from_config` is now infallible** (removed all `Option` rejections for `> 32` turns, `> 16` supports/gimmicks, `> 8` drinks, or inline gimmick effects).

## 2. Modified & Added Files

- Added [overflow.rs](../../crates/engine-core/src/fast/overflow.rs) — `OverflowPools` and `OverflowState`.
- Updated [mod.rs](../../crates/engine-core/src/fast/mod.rs) — registered `pub(crate) mod overflow;`.
- Updated [pools.rs](../../crates/engine-core/src/pools.rs) — exposed `pub(crate) fn matches_form_static` for `FastMaster::search_static_form_bits`.
- Updated [enchant_state.rs](../../crates/engine-core/src/enchant_state.rs) — exposed `InlineEffect::row` as `pub(crate)` for inline effect compilation.
- Updated [master.rs](../../crates/engine-core/src/fast/master.rs) — `EFF_INLINE_BIT`, `ExamStatusChange`, Reduce grows, `FastEffectMeta`/`FastSearchMeta` cold metadata slices, interned `plan_ids`/`groups`, inline first-32 `turn_targets`/`turn_permils` with overflow slices, infallible `FastRound::from_config`.
- Updated [state.rs](../../crates/engine-core/src/fast/state.rs) — `overflow: Option<Box<OverflowState>>` on `FastEngine`, cold-outlined overflow accessors, full import of overflow pools/cards/layers/enchants/drinks/sched/gimmicks/`future_deck`/`pending_force_plays`/`pending_grows`/`EffectBinding::Inline`/`EnchantEffect::Unknown`, removed all capacity rejections.
- Updated [exec.rs](../../crates/engine-core/src/fast/exec.rs) — overflow-aware execution across layers, searches, enchants, draws, moves, grows, effects, drinks, force-plays, scheduled timers, gimmicks, and turn boundaries; SEH-free hot paths (`fire_phase`, `tick_phase`, `play_command`, `end_turn_body`, `move_cards`, `fire_scheduled`, `exec_effect`, `card_in_search`, `search_count_idx`).
- Updated [gnrpa.rs](../../crates/engine-core/src/fast/gnrpa.rs) — overflow-aware card/hand/drink accessors with zero-cost `overflow.is_none()` fast path.
- Updated [tests.rs](../../crates/engine-core/src/fast/tests.rs) — updated R4 (60 enchants) & R5 (`handLimit = 17`) to assert overflow parity with `Engine`, and added 4 new Phase 1 differential tests:
  - `p1_overflow_cards_hand_hold_drinks_layers_sched_and_future_deck`
  - `p1_overflow_force_plays_and_deferred_after_match_engine`
  - `p1_inline_effects_runtime_grows_reduce_grows_and_status_change_phase`
  - `p1_strict_vs_non_strict_unmodeled_parity`

## 3. Subtle Semantic Findings & Hot-Path Lessons

1. **Runtime `ExamAddGrowEffect` vs `customizeGrowEffectIds`**: `Engine::add_grow_effects` (`growth.rs:747`) and `grant_self_grows` (`enchants.rs:1200`) push `{"growType", "value", "effectId": ""}` without target/effect/trigger/enchant IDs. `EffectAdd`/`EffectChange`/`PlayTriggerChange`/`PlayEffectTriggerChange`/`CardStatusEnchantChange` only rewrite play rules when coming from `customizeGrowEffectIds`.
2. **`*Reduce` grow semantics in `Engine`**: `RootGrows::collect` (`turn.rs:38-68`) only folds `*Add` grows into root operands. `BlockReduce` falls through to `apply_grow_modifier` -> `calculate_add_block(-v, 1.0)` which returns `0`; `LessonReduce`, `LessonCountReduce`, `ReviewReduce`, `AggressiveReduce`, `LessonBuffReduce`, and `FullPowerPointReduce` execute in `apply_grow_modifier` **after** root effects (modeled in `OverflowState::post_play_grows`).
3. **Windows MSVC SEH & hot-path allocation hygiene**:
   - Putting `Drop`-bearing types (`Vec`, `SmallU16`, `SmallUsize`) on the stack of hot functions (`fire_phase`, `tick_phase`, `play_command`, `end_turn_body`, `move_cards`, `exec_effect`) triggers MSVC `__CxxFrameHandler3` unwind overhead. Outlining overflow paths into `#[cold] #[inline(never)]` functions and keeping plain `Copy` stack arrays on the normal path recovered >10% throughput (from 1.12M -> 1.24M 1T, 16.52M -> 17.76M 24T).
   - `record_dyn_search_grow` must only spill to `OverflowState` when `hosted_audition` is true and the grow introduces a genuinely new play effect or `effectGroupId`, avoiding heap allocation on every Full Power rollout.

## 4. Verification Results

- **Workspace release tests (`cargo test --release --workspace`)**:
  - **0 compiler warnings** across all 5 crates.
  - `engine-core`: **90 passed, 0 failed** (1 ignored study).
  - `engine-bench`: **52 passed, 0 failed** + `fast_differential` lightweight **1 passed**.
  - `engine-corpus`: **6 passed, 0 failed**.
  - `engine-cli`: **5 passed, 0 failed**.
- **Full differential test (`cargo test --release -p engine-bench --test fast_differential -- --ignored --nocapture`)**:
  - `HIF 6-archetype diff`: **24/24 imported, 0 rejected, 0 unsup, 740 steps, 0 mismatches**.
  - `review-compact.gkc` diff: **571/571 imported, 0 rejected, 0 unsup, 9,495 steps, 0 mismatches**.
- **Benchmark (`scripts/bench_simcore.ps1`)**:
  - `FastState` size: **6,672 B** (`<= 7,168 B` guardrail); mean HIF active copy: **2.63 KiB**.
  - Pure Rollout `FastEngine` 1T / 24T: **1.23–1.24 M act/s** (7.57× vs `Engine` 1T) / **17.15–17.76 M act/s** (9.16–9.22× vs `Engine` 24T).
  - GNRPA (500ms/board, 6 archetypes) 1T / 24T: **1.42–1.44 M act/s** / **17.55–17.68 M act/s**.
  - Endgame Exact DFS (16T, last 2 turns): **1.73 M nodes/s** (proven 2/6, still on legacy `Engine` until Phase 3).
  - 571-capture strict audit (24T): **571/571 clean EXACT** (2.21s, **258.4 cap/s**).

## 5. Next Phase (Phase 2)

Proceed to **Phase 2: `SimObserver` & `SelectDriver` + Corpus Strict Audit Migration**:
- Introduce `pub struct SimCore<O: SimObserver = NoopObserver, S: SelectDriver = AutoSelect>` (retaining `type FastEngine = SimCore<NoopObserver, AutoSelect>`).
- Implement `SimObserver` (`NoopObserver` ZST / `AuditObserver`) and all 5 `SelectDriver` strategies (`AutoSelect`, `LiveSamplingSelect`, `EndgameCaptureSelect`, `ExplicitQueueSelect`, `HistoryReplaySelect`).
- Implement `SimCore::from_opening_cell` to boot directly from opening/capture JSON without constructing a legacy `Engine`.
- Migrate `engine-corpus/src/audit.rs` to execute strict corpus audits directly on `SimCore<AuditObserver, HistoryReplaySelect>`.
- Verify **571/571** (`review-compact.gkc`) and **22,845/22,845** (`examcapture-full.gkc`) clean EXACT with zero rollout throughput regression.
