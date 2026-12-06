# SimCore 统一架构 Phase 0 交接文档：护栏与自动化差分基准

> 对应计划：`docs/notes/simcore-unification-plan.md` Phase 0
> 状态：**已完成并通过全部验收门禁**

---

## 一、本阶段交付清单

1. **编译期 L1 体积护栏**（`crates/engine-core/src/fast/tests.rs`）
   - 新增静态断言：`const _: () = assert!(std::mem::size_of::<FastState>() <= 7168);`
   - 当前实测 `std::mem::size_of::<FastState>() = 6,664 B`（HIF 6 流派中盘平均活跃拷贝 **2.62 KiB**）。
2. **双层级自动化差分模糊测试**
   - **默认轻量合成 Fuzz**（`crates/engine-core/src/fast/tests.rs::p0_synthetic_differential_fuzz_matches_engine_step_by_step`）：覆盖架势、多层 buff、饮料、附魔、定时器、造牌、随机搜索、动态成长与 Select 交互，16 组随机种子逐动作比对 `score`、`stamina`、`block`、`stance`、`turn`、`rng` 与 5 大牌堆长度。
   - **默认轻量实盘差分**（`crates/engine-bench/tests/fast_differential.rs::fast_diff_lightweight_hif_and_corpus`）：覆盖 `hif-problems.json` 6 大流派核心题 + `review-compact.gkc` 前 24 局，随 `cargo test` 默认执行（~0.7s）。
   - **重度全量差分**（`crates/engine-bench/tests/fast_differential.rs::fast_diff_full_571_corpus_and_hif_6_archetypes`，`#[ignore]`）：覆盖 `review-compact.gkc` 全量 **571 局** + `hif-problems.json` **6 流派 × 4 种子（24 局）**，逐动作严格对齐 `step_recording_selects` vs `step_with_selects`。
3. **标准化基准测试脚本与压测入口**
   - 新增 `crates/engine-bench/examples/simcore_bench.rs` 与 `scripts/bench_simcore.ps1`。
   - 新增 `engine_core::search::endgame_solve_board` 公开基准入口与 `FastEngine::set_strict_select_replay`。
   - 一键输出 `FastState` 尺寸/活跃拷贝、1T/24T 纯 Rollout（`Engine` vs `FastEngine`）、1T/24T GNRPA（500ms 均值）、16T 尾局精确 DFS 与 571 局严格审计耗时。

---

## 二、Phase 0 顺带发现并修复的 2 处真实缺陷

1. **附魔过期回合偏差**（`crates/engine-core/src/fast/exec.rs`、`master.rs`、`state.rs`）
   - 合成差分 Fuzz 捕获到 `FastEngine::register_enchant` 在 `effect_turn == 0` 时误回退到 `ProduceExamStatusEnchant["effectTurn"]`（`def.default_turns`），而旧 `Engine::register_enchant`（`enchants.rs:586`）仅使用效果自身的 `opts.effect_turn`。
   - 修复：统一改为仅使用 `effect_turn`，并移除未使用的 `FastEnchantDef::default_turns`。
2. **中盘支持卡临时升级空槽导致导入失败**（`crates/engine-core/src/fast/state.rs`）
   - `Engine::release_search_card` 回收支持卡临时升级副本时会写入 `Card::default()` 空槽并记录在 `e.x.spare_search_cards`。旧版 `FastEngine::try_from_engine_diag` 未跳过此类空槽，导致任何已打出过支持卡升级牌的中盘局面均导入失败并静默回退至慢速 `Engine`。
   - 修复：导入 `e.cards` 时对 `card.id().is_empty() && e.x.spare_search_cards.contains(&ci)` 填入 `FastCard::default()` 占位，保持句柄索引完全一致。

---

## 三、Phase 0 实测性能基线（Baseline）

测试环境：Release profile (`lto = "thin"`, `codegen-units = 1`, `opt-level = 3`)，运行命令 `powershell -ExecutionPolicy Bypass -File scripts/bench_simcore.ps1`。

| 指标项 | 基线实测值 | 备注 |
|---|---:|---|
| `size_of::<FastState>()` | **6,664 B** | 静态断言上限 `7,168 B` |
| HIF 6 流派中盘平均活跃拷贝 | **2.62 KiB** | 2,578–2,942 B |
| 纯 Rollout — `Engine` 1T / 24T | **0.16 M** / **1.94 M act/s** | 6 流派 HIF `hif.main2` T7/12 |
| 纯 Rollout — `FastEngine` 1T / 24T | **1.28 M** / **18.67 M act/s** | 相对 `Engine` 提速 **7.83× / 9.61×** |
| GNRPA（500ms/局，6 流派均值）1T / 24T | **1.50 M** / **19.50 M act/s** | 24T 3.01s 内完成 3,256,576 rollouts |
| 尾局精确 DFS（16T，最后 2 回合） | **1.77 M nodes/s** | 当前仍运行于旧 `Engine`（proven=2/6） |
| 571 局严格审计（24T，`review-compact.gkc`） | **261.0 cap/s**（2.19s） | 571/571 clean EXACT（当前运行于旧 `Engine`） |

---

## 四、验收门禁核对

- `cargo test --release --workspace`：**150 passed, 0 failed, 0 compiler warnings**（`engine-bench` 52 + 1、`engine-cli` 5、`engine-core` 86、`engine-corpus` 6）。
- `cargo test --release -p engine-bench --test fast_differential -- --ignored --nocapture`：
  - HIF 6 流派：24/24 导入成功，0 拒绝，0 `Unsupported`，740 步逐动作比对 **0 差异**。
  - `review-compact.gkc`：571/571 导入成功，0 拒绝，0 `Unsupported`，9,495 步逐动作比对 **0 差异**。
- `gakumas audit data\review-compact.gkc -m data\master.gkmp -j 24`：**571/571 clean EXACT**。

---

## 五、Phase 1 交接要点

进入 **Phase 1（清零规则缺口与固定容量上限）** 前的现状与关键约束：
1. `fast/exec.rs` 当前仍有 43 处 `FastErr::Unsupported`，`fast/state.rs` 有 28 处导入拒绝点（分类见主计划第三节）。
2. 引入冷路径 `Option<Box<OverflowState>>` 时，**严禁**将 `OverflowState` 字段放入 `FastState` 活跃拷贝区；必须放在 `FastEngine` 上，保证 `size_of::<FastState>() <= 7168` 且热路径仅增加一次可预测的 `None` 分支。
3. 清理 `exec.rs` L843/L845/L868 对旧 `crate::Card` 的回退构造，并在 Phase 1 结束前重跑 `scripts/bench_simcore.ps1` 确认 24T Rollout 吞吐 ≥ **18.0M act/s**。
