# `gakumas-engine` 五大固化算法路线与版本迭代日志

> **署名说明**：
> - **引擎核心与观测层保真底座**：**Neon & Astra** 共同完成
> - **v0 初始基线**：**Astra**
> - **v1 – v5.1**（PIMC / GKNet-v2 / `nn` / `hybrid` / `seedlock`）：**Neon**
> - **v6+**（`seedlock-fast` / `public-tree` 与后续保真及调度优化）：**Neon & Astra** 共同完成
>
> 完整历史研究快照（v6–v26 离线探索代码、实验笔记与一次性分析脚本）归档于 Git 分支 **`archive/v6-v26-research`**；主线 `main` 固化保留 **公共模拟器/观测层保真修复 + 5 条正交算法路线 + 离线明牌/回放诊断工具**，`Engine` 热路径零多余字段。

---

## 一、五大固化算法路线与标准命令预设

| # | 路线名称 | `--mode` / `--pimc-mode` | 赛道 (`sees`) | 署名 | 核心解题思路 |
|---|---|---|---|---|---|
| **1** | **Pure NN（纯网络快打）** | `nn` / `nn-1step` | `screen` | **Neon** (`v3`) | 零搜索，直接由 GKNet-v2 优势头/策略头选牌 |
| **2** | **NN-Hybrid PIMC (v3)** | `hybrid` | `screen` | **Neon** (`v1–v3`) | 独立随机世界 + GNRPA/NN 混合搜索求均分 |
| **3** | **Public-Tree（主力）** | **`public-tree`** | **`screen`** | **Neon & Astra** (`v6–v21`) | 同未来配对赛跑 + 下回合重决策前瞻 + 多瓶饮料计划 + 尾局条件分支图 + 跨屏前缀承诺校验 |
| **4** | **Seedlock-Exact (v5.1)** | `seedlock` | `seed` | **Neon** (`v4–v5.1`) | 公开观测锁种 + 每步全预算 16 线程 GNRPA + `≤2T` 精确尾局 DFS |
| **5** | **Seedlock-Fast (v6+)** | **`seedlock-fast`** | **`seed`** | **Neon & Astra** (`v6+`) | 公开观测锁种 + 整局可执行路线缓存与局部修线 + 公开量校准 + 错锁自动退守 `public-tree` |

### 标准复现命令

```powershell
# 1. Pure NN (screen)
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode nn --nn-model data\nn\gknet-v2.gknn -j 16

# 2. NN-Hybrid PIMC v3 (screen)
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode hybrid --nn-model data\nn\gknet-v2.gknn --budget-ms 300 --worlds 0 -j 16

# 3. Public-Tree (screen 主力，Hosted 请将 --mode 改为 --pimc-mode)
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode public-tree --nn-model data\nn\gknet-v2.gknn --budget-ms 800 --worlds 64 -j 16

# 4. Seedlock-Exact v5.1 (seed)
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode seedlock --nn-model data\nn\gknet-v2.gknn --budget-ms 800 -j 16

# 5. Seedlock-Fast v6+ (seed 路线修线，失锁自动退守 public-tree)
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode seedlock-fast --nn-model data\nn\gknet-v2.gknn --budget-ms 800 -j 16

# 附：离线显式明牌修线 & 单步回放核验
.\target\release\gakumas.exe gkbench oracle --route-repair -p data\bench\hif-problems.json -m data\master.gkmp -c <cases.json> --nn-model data\nn\gknet-v2.gknn --budget-ms 800 -j 16 -o <out.jsonl>
.\target\release\gakumas.exe gkbench replay-check <replay.json> -p data\bench\hif-problems.json -m data\master.gkmp
```

---

## 二、本地 Dev-60 五路线统一评测（`1922e38`，i7-13700HX，`-j 16`）

同一批 60 局固定种子开局（PLAN1 / PLAN2 / PLAN3 各 20 局，全 5 路线均 `60/60 finished, 0 Err, 0 Illegal, 0 Over`）：

| 路线 | 赛道 | 署名 | 算术均分 | PLAN1 / PLAN2 / PLAN3 | `geo vs nn` | 单步 `p50 / p95 / max` | 均时 / 局 |
|---|---|---|---:|---|---:|---|---:|
| **1. `nn`** | `screen` | Neon | `274,414` | `231,383 / 302,370 / 289,488` | `1.000×` | `0.5 / 0.7 / 2.1 ms` | `0.02 s` |
| **2. `hybrid` (`-b 300`)** | `screen` | Neon | `446,234` | `366,842 / 426,861 / 544,999` | `1.503×` | `301.8 / 302.9 / 304.9 ms` | `8.85 s` |
| **3. `public-tree` (`-b 800 -w 64`)** | `screen` | Neon & Astra | `406,252` | `398,565 / 357,305 / 462,884` | `1.480×` | `131.1 / 346.4 / 537.4 ms` | `4.82 s` |
| **4. `seedlock` (`-b 800`)** | `seed` | Neon | **`807,051`** | `550,739 / 668,349 / 1,202,066` | `2.403×` | `801.3 / 802.5 / 2336.7 ms` | `22.37 s` |
| **5. `seedlock-fast` (`-b 800`)** | `seed` | Neon & Astra | **`756,062`** | `553,871 / 765,198 / 949,117` | `2.393×` | **`2.8`** `/ 1041.8 / 2401.3 ms` | **`6.43 s`** |

---

## 三、完整版本迭代日志（v0 → v26+）

### v0 初始基线 — Astra
- **v0**（`d7ac942`）：搭建纯 Rust 考试仿真引擎、`MasterPack`（`.gkmp`）、语料归档容器（`.gkc`）、严格审计器与基础多线程求解框架。

### v1 – v5.1 — Neon
- **v1**（`40fcaeb`, `fc87313`）：`engine-bench` / `gkbench` 盲牌评测套件、UIObs 动态成长/重复附魔/ShadowTracker 对齐、根 `Select` PIMC 与 Hosted 容错重试。
- **v2**（`facf309`, `ce27bde`）：细粒度 `move_code`、阶段偏置、NRPA 重启、CRN 配对世界、IS-GNRPA 与 Hosted `--resume` 断点续传。
- **v3**（`649f708`）：引入 **GKNet-v2** 反事实优势网络与 `nn-hybrid` PIMC。
- **v4**（`193c5b3`）：加入 Stage 4 PRNG 种子锁定（`seedlock`）+ 明牌 GNRPA，切入 `sees=seed` 赛道。
- **v5.1**（`4afcaec`, `084420b`）：修复 `pools.rs` `Shortage <= 0` 的 `next_key()` 消耗；新增 `≤2T` 精确尾局 DFS、T1/T2 升级感知锁种、`root_filter` 与预算防翻倍修复；新增 `scripts/gkbench_watch.py`。

### v6 – v21 精华合入主线与保真收口 — Neon & Astra
- **v6 (`seedlock-fast`)**：
  - 路线缓存与检查点局部修线（`search/route.rs`）、GKNet 完整起点、公开状态量校准（`sync_public_gauges`）、`gkbench replay-check`、`BaseCosts` 预编译与 `custom_operands` 合并优化。
- **v7 – v10 (`public-tree` 奠基)**：
  - 建立独立纯屏幕规划器 `public-tree`（分层抽牌 `strata` + 同未来多臂配对赛跑 + 错锁自动退役守卫 `public_guard`）；
  - 修复事后保留牌追认（`pastHoldResolved`）、`uiobs.v2` `timers` 到期回合同步（`visible_timers`）、公开充能（`visible_charges`）与再演附魔实体/次数恢复（`ExamStatusEnchantEncore`）；
  - 引入饮料/资源时机组合（`resource`/`portfolio`）、两步公开前缀（`sequence`）与下回合重决策前瞻（`lookahead`）。
- **v11 – v13 & v21**：
  - 合入末两回合公开条件分支图（`contingent`）、多瓶饮料联合日历（`calendar_search`）、可见增益年龄校准（`visible_grants`）、跨屏前缀承诺校验（`commitment`/`continuation_duel`）及公开转姿态付款记账修复（`power_history`）。
- **v6.1+ 主线保真与调度收口**（`1fdd905`, `0c671ff`, `1922e38`）：
  - 引入 `ProduceExamBattleNpcGroup` 精确计算 NPC 数量与开局 burn 列表，完善锁种扫描；
  - 对齐 `Deck`/`DeckGrave -> Hold` 无提示自动保留规则（`AutoDeckHoldGuard`，零热路径开销）与无提示保留的弹性重放；
  - 升级预锁 `belief` 策略（GKNet 教师先验暖启 GNRPA + 非全知根 `Select` + 基于 Master 的早期饮料保留/手牌空间守卫）；
  - 修复 Anomaly（Plan 3）当回合 `gimmick_zeal`（熱意）在观测重建中被永久化及公开量同步双倍叠加的缺陷，并同步补齐本地 `LocalJudge` 的 `gimmick_zeal` 输出；
  - 优化 `seedlock-fast` 开局扫种、预锁前瞻保底与首锁冷启动预算分配。

### 离线探索分支（v14 – v26，归档于 `archive/v6-v26-research`）
- 包括 `actor_duel`（双策略对抗、蒸馏切换、全菜单重估、嵌套重搜、六步规则、同回合策略树、主得分牌/下回合资产估值尺/两回合租约、投资停时与融合出价）与 `phase_fit`（阶段/覆盖库/占据度直优训练）及量化审计。
- 上述实验分支保存在 `archive/v6-v26-research`，主线保持轻量与零警告编译。
