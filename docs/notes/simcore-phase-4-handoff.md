# SimCore Unification — Phase 4 Handoff (`WireOverlay` + `SimCore`-Backed `Engine` Facade)

**Date**: 2026-12-06  
**Plan**: [simcore-unification-plan.md](./simcore-unification-plan.md) — Phase 4  
**Base Commit**: `a6f9d46` (Phase 3)

---

## 1. Summary of Changes

Phase 4 completes the rule-kernel convergence for the wire/JSON `Engine` facade so **100% of runtime rule execution** across the entire repository executes through `SimCore<O, S>` (zero calls to the legacy `Engine` rule executor during `step`, `step_with_selects`, `can_play_card`, `card_stats`, `fire_opening_audition_entry`, `apply_command`, or `search::replay_hosted_command`):

1. **Cold `WireOverlay` & `wire.rs` Facade (`crates/engine-core/src/wire.rs`)**:
   - Introduced `WireSim = SimCore<AuditObserver, WireSelectMode>` (single cold monomorphization for wire/JSON sessions) and cold `WireOverlay` outside `FastState` (0 bytes added to `FastState`).
   - Implemented `build_wire_sim` and `sync_engine_from_sim`, losslessly projecting scalars, pools, `future_deck`, drinks, cards (preserving `Arc` sharing, `Card::residual`, `guid`, `fixedDeckOrder`, `addedGrows`, hosted `record_grow_grant`), statuses (preserving unknown-kind wire rows, `Status::wire_extras`, `ticks_on_grant`, `grant_clock`), `StanceCounts::wire_extras`, enchantments (in-place counter updates + exact `expires_turn` reconstruction for runtime registrations), scheduled timers (preserving `EffectBinding::Inline` and master bindings), `played`, audit `probes`, `unsupported`, `deck_audit`, `gimmick_*`, `turn_used_support_cards`, and `HistoryReplaySelect` cursor/targets.
   - Implemented `exec_step_via_sim`, `exec_can_play_card_via_sim`, `exec_card_stats_via_sim`, `exec_fire_opening_via_sim`, `exec_apply_command_via_sim`, and `exec_replay_hosted_via_sim`.

2. **`WireSelectMode` & `AuditObserver` Wire Hooks (`fast/select.rs`, `fast/observer.rs`, `fast/exec.rs`, `fast/master.rs`)**:
   - Added `SilentHostedSelect` (eliminating TLS hooks for `search::replay_hosted_command`) and cold enum `WireSelectMode { Auto, History(HistoryReplaySelect), Explicit(ExplicitQueueSelect), SilentHosted(SilentHostedSelect) }`.
   - Extended `SimObserver` (zero-cost no-op on `NoopObserver`) with `on_deck_audit`, `deck_audit_flags`, `clear_deck_audit`, `set_in_support_upgrade_roll`, `on_rng_draw`, `on_grow_applied`, `on_grow_granted`, and full `on_card_played` details (`up`, `stamina_cost`, `review_cost`, `free`, `forced`).
   - Added `SimCore::fire_opening_audition_entry`, `card_stats_wire`, `use_item_wire`, `play_card_wire`, `end_turn_wire`, `use_drink_wire`, and `FastMaster::grow_id_strs`.
   - Fixed three subtle rule-parity edge cases uncovered during wire routing:
     - `FastMaster`: mark `ExamCardMove` with a non-empty unresolved `produceCardSearchId` as `EffectOp::Unsupported` so `unsupported` diagnostics match legacy `effects.rs`.
     - `SimCore::create_copies_fast`: handle `pick_shortage` + original ticket-rank restoration in the `pick_is_random` branch to match `pools.rs` bit-for-bit.
     - `SimCore::fire_opening_audition_entry`: pass `EVT_NONE` (not `PhaseEvt::default()`) to phase dispatches.

3. **Zero-Regression Wire Routing (`model.rs`, `turn.rs`, `growth.rs`, `search.rs`, `card.rs`, `status.rs`, `master.rs`)**:
   - Routed `Engine::step`, `Engine::step_with_selects`, `Engine::fire_opening_audition_entry`, `Engine::apply_command`, `Engine::can_play_card`, `Engine::card_stats`, and `search::replay_hosted_command` directly through `crate::wire`.
   - Added `p4_wire_facade_lossless_residual_and_snapshot_keys` in `fast/tests.rs` verifying lossless `Card::residual`, `Status::wire_extras`, `StanceCounts::wire_extras`, `apply_command`, and all `snapshot(true)` JSON keys.

---

## 2. Verification Results

| Gate | Result |
|------|--------|
| `cargo test --release --workspace` | **162/162 PASS** (`engine-core` 98, `engine-bench` 53, `engine-corpus` 6, `engine-cli` 5), **0 compiler warnings** |
| `FastState` size guardrail | **6,672 B** (`<= 7,168 B`), mean HIF active copy **2.56 KiB** |
| Strict audit (`data/review-compact.gkc`, 24T) | **571/571 clean EXACT** (`254.6 cap/s`, 2.24s) |
| GNRPA (`scripts/bench_simcore.ps1`, 500ms avg) | **1.38 M act/s (1T)** / **16.94 M act/s (24T)** |
| Endgame Exact DFS (16T, last 2 turns) | **12.87 M nodes/s**, 4/6 proven |
| `gkbench eval` + `gkbench trace-check` (`AS-23D5RE8A#0`, `seedlock-fast`) | **PASS** (`score=24064`, 21 steps, 3.77M rollouts, 0 errors/illegal) |

---

## 3. Next Phase (Phase 5)

1. Retire duplicate legacy rule executors (`turn.rs`, `effects.rs`, `enchants.rs`, `gauges.rs`, `pools.rs`, `growth.rs` execution code and legacy `search.rs` TLS select hooks), retaining only shared data/wire helpers and migrating valuable behavioral tests to public `Engine`/`SimCore` APIs.
2. Promote `crates/engine-core/src/fast/` -> `crates/engine-core/src/sim/` and split `exec.rs` cleanly into domain submodules (`sim/exec/{mod,turn,effects,enchants,gauges,pools,growth,search_match,accessors}.rs`).
3. Optimize the `FastEngine` pure-rollout hot path to exceed Section 6 DoD targets (**1T ≥ 1.30M act/s**, **24T ≥ 18.0M act/s**).
4. Update `README.md` and `docs/README.md`, run the complete Section 6 Definition of Done matrix (including 22,845/22,845 `examcapture-full.gkc` audit and full Dev-60 `nn` / `seedlock-fast` / `ismcts` evals), write `docs/notes/simcore-phase-5-handoff.md`, and commit Phase 5.
