# `gakumas-engine` 求解架构与版本迭代日志

> **署名说明**：
> - **引擎核心与观测层保真底座**：**Neon & Astra** 共同完成
> - **v0 初始基线**：**Astra**
> - **v1 – v5.1**（PIMC / GKNet-v2 / `nn` / 早期 `hybrid` & `seedlock`）：**Neon**
> - **v6+**（`seedlock-fast` / `ismcts`、`GKNet-v3` 与后续保真及调度优化）：**Neon & Astra** 共同完成
>
> 当前主线的 seed 策略为 [Seedlock-Fast v21](seedlock-v21.md)。[v11 至 v21 对照与版本记录](seedlock-short-budget.md) 单独维护。早期研究代码可查 Git 标签 `v0.3.2` 和分支 `archive/v6-v26-research`。下文方案名中的数字有时是研究序号，线上版本以完整 label 和评测号为准。

---

## 一、保留算法路线与标准命令预设

| # | 路线名称 | `--mode` / `--pimc-mode` | 赛道 (`sees`) | 署名 | 核心解题思路 |
|---|---|---|---|---|---|
| **1** | **Seedlock-Fast（`seed`）** | **`seedlock-fast`** | **`seed`** | **Neon & Astra** | 公开重放恢复牌序。锁种前 ISMCTS 使用多个候选世界，候选不足时按公开牌堆采样；唯一认证后用 OpenGNRPA 滚动重规划，失锁退回纯 Screen。 |
| **2** | **ISMCTS Dual-Track（`screen` 唯一主力）** | **`ismcts`** | **`screen`** | **Neon & Astra** (`v0.3.2`) | `DrawStrata` 分层并发筛选 + Fan-Budget 动态扩时 + 无确认偏误双轨 Paired-CRN + `GKNet-v3` 中立续演与不确定度门控 + 128-bit `ExactTt` / Belief-Expectimax |
| **3** | **Pure NN（纯网络快打）** | **`nn`** | `screen` | **Neon** (`v3 / v0.3.2`) | 零搜索（`< 0.5 ms/step`），直接由 `GKNet` 反事实优势头与策略头选牌 |

### 标准复现命令

```powershell
# 1. Seedlock-Fast v21（seed 赛道，内置条件策略表）
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\seed-probe.json --mode seedlock-fast --episode-ms 5000 --budget-ms 500 -j 24

# 2. ISMCTS Dual-Track + GKNet-v3（screen 赛道主力，Hosted 请将 --mode 改为 --pimc-mode）
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode ismcts --nn-model data\nn\gknet-v3.gknn --budget-ms 300 -j 24

# 3. Pure NN（纯网络快打）
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode nn --nn-model data\nn\gknet-v3.gknn

# 附：离线显式明牌修线 & 单步回放核验
.\target\release\gakumas.exe gkbench oracle --route-repair -p data\bench\hif-problems.json -m data\master.gkmp -c <cases.json> --budget-ms 800 -j 16 -o <out.jsonl>
.\target\release\gakumas.exe gkbench replay-check <replay.json> -p data\bench\hif-problems.json -m data\master.gkmp
```

---

## 二、历史归档：本地 Dev-60 五路线统一评测（`v0.2.0` `1922e38`，i7-13700HX，`-j 16`）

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

### `seedlock-fast` Zero-NN 状态图演进（`v0.3.1` / 线上 `gakumas-engine-seedlock-v10-chokudai`，Run ID `18512d8c626f`）
- **彻底解耦 Zero-NN（`policy.rs`）**：`seedlock-fast` 在预锁 `belief`、单证人定价与锁种明牌求解中严格禁用盲打 `GKNet`（仅在极少数失锁退守 `public-tree` 盲打屏幕规划器时保留可选 NN），消除盲打网络对明牌连携的负向拖累。
- **128-bit 精确尾局置换表（`endgame.rs`, `card.rs`, `status.rs`, `enchant_state.rs`, `model.rs`）**：为并行精确尾局 DFS 新增 100% 声音的 128-bit 状态指纹（`StatusList::exact_hash` 跨种类无关序、同种类保序，`Card::exact_gameplay_hash` / `Enchantments::exact_hash` / 前沿去重），在不损失精确最优证明的前提下折叠等价换序子树，并提供严格截止时间版本 `endgame::fixed_before`。
- **回合边界状态图 Chokudai + MAP-Elites + DAG 支配剪枝（`search/route/chokudai.rs`, `route.rs`）**：在双岛 `local_ti == 5` 部署无 NN 回合边界状态图求解器，按 `(剩余饮料, 姿态/FPP 或核心 Buff 档位, Hold/牌堆相位)` 行为分桶防早盘坍塌，定价前做 DAG 支配预检，并用在线自适应 `PolicyMap` + `rem <= 1` 精确尾局 DFS 定价，与同岛 LNS 精修双向协同。
- **首锁全根 Sequential Halving（`route.rs`）**：首锁（`budget_ms >= 4000`）在 Island 1 `local_ti == 2, 10` 上对全部去重合法根动作做第一阶段均等独立 L2 探针，第二阶段对优选非主岛根做 L3 深挖后解锁全部替代根做 LNS/Discrepancies 精修，根治早盘根节点坍塌。
- **实测对比（i7-13700HX, `-b 500 -j 24`, Zero-NN）**：
  - **线上 Hosted Formal Core-120 × 2（240 局，`gakumas-engine-seedlock-v10-chokudai`, Run ID `18512d8c626f`）**：Mean 提升至 **`1,468,003`**（较 `v0.3.0` / `v9` 的 `1,447,706` **`+20,297` / `+1.40%`**，总榜跃升至 **`#6`**），**`Geo = 0.861`**（距 `#1` 仅 `0.09%`，直面对决 `111W-115L-14T`），`240/240` 完赛、`0/0` Err/Ov、纯算法均时 `24.20 s`（最大 `28.02 s`）、本地 `p50 = 0.8 ms` / 榜端 `p50ms = 76 ms`；
  - 本地高分难题 `hard12`（12 局，含全部主要落后榜一的高分 `stance`/`review` 局）：均分由 `6,017,367.5` 提升至 **`6,473,115.7`（`+7.57%`）**，几何均值 **`+3.07%`**（`AS-AXME8QK2#0` `10.52M` `+343万`、`AS-3ZT8ZKB6#0` `9.57M` `+170万`、`AS-WNK6ARRZ#0` `9.72M` `+163万`、`AS-BZXB28YJ#1` `9.58M` `+63万`，`12/12` 锁种、`max = 28.03s`、`0 Err/Illegal/Over`）；
  - 全量 `Dev-60`（60 局）：`PLAN2` 创下新高 **`867,677`（`+3.05%` vs `v0.3.0`）**，`60/60` 锁种、`p50 = 1.1 ms`、`max = 28.02s`、`0 Err/Illegal/Over`；全工作区 **292 项单元测试零警告通过**，`review.gkc` **571/571 严格回放审计 EXACT PASS**。

### `screen` 赛道新主力：`ismcts` Dual-Track Fan-Budget + `GKNet-v3`（线上 `gakumas-engine-ismcts-gknet-v3`，Run ID `a6a6c434e3d5`）
- **核心求解器（`search/ismcts.rs`, `policy.rs`, `hosted.rs`）**：复用公开屏幕保真校准 `reconcile_public_screen` 与拉丁方分层抽牌 `DrawStrata`：
  - **Stage 0（128-bit `ExactTt` 精确尾局 / Belief-Expectimax）**：确定性残局并行 `endgame::solve` 秒解，末 1–2 回合小牌库（`deck+grave <= 6`）经 `≥90% proven` 门槛做精确期望求解；
  - **Stage 1（并发分层筛选 + 统计早停）**：12–24 核单波次分层筛选 Top-2/3，早中盘有饮料时强制保留非饮料候选，全票/近全票（`≥88%` 且 NN 同意或 `≥95%`）在 ~60–115 ms 早停；
  - **Stage 2（Fan-Budget 无确认偏误双轨配对）**：按 Stage-1 分歧度与局面杠杆动态扩时，轨道 1 在全新 `DrawStrata` 世界上 100% 冷启动无偏深搜 Paired-CRN，轨道 2 采用 100% 动作中立的 `GKNet-v3` 非全知续演与按配对标准误 `paired_se` 门控的贝叶斯平局破冰。
- **新一代零泄露大脑 `GKNet-v3`（`datagen.rs`, `main.rs`, `data/nn/gknet-v3.gknn`）**：
  - 新增 `gen-data --strong-route`（调用 `v0.3.1` 强路线求解器产出 `102,099` 高分轨迹，`mean=817k`）与 `gen-adv-data --ismcts-ms`（盲打全菜单配对反事实优势，`32,541` 训练 + `3,377` 独立 family 验证）；
  - 合并全部 `1,062,998` 条严格非 Core-120 样本训练 `trunk_hid=384` 模型并经独立验证集 `--cost-ranking` 精调（`va_deployed_regret=0.03692`, `va_vmae=0.261`），通过 Rust/PyTorch `1e-6` 级对齐校验；纯网络裸打 `Dev-60` 提升 **`+13.07%`**（`274k -> 310k`）、`Hard-15` Geo **`+9.72%`（11W–4L）**。
- **线上 Hosted Formal Core-120 × 2（240 局，`sees=screen`, `-b 300 -j 24`）**：
  - **`652,021` Mean / `0.454` Geo（总榜 `#4`，`240/240`, `0/0` Err/Ov，本地 `p50 = 364.6 ms` / `max = 530.9 ms`）**；
  - 同题同种 240 局较原主力 `public-tree`（`615,067`）提升 **`+36,954 (+6.01%)`、`Geo = 1.0260×`、`124W-112L-4T`**（其中 `full_power` **`+22.0% / Geo 1.216×`**、`review` **`+19.8%`**、`stance` **`+9.1% / Geo 1.056×`**），较 `nn-hybrid` 提升 **`+77,212 (+13.43%)`、`Geo = 1.0706×`、`143W-95L-2T`**；全工作区 **294 项单元测试零警告通过**，`review.gkc` **571/571 EXACT PASS**。

### `v0.5.0`：`SimCore<O, S>` 单内核统一与搜索加速（`490aaf2` → `v0.5.0`）
- **仓库收口与边界加固（`v0.4.0` `490aaf2`、`v0.4.1` `f0083e3`）**：精简收敛至 `seedlock-fast`、`ismcts`、`nn` 三条路线与 `engine-ffi` 动态库，修复支付回调手牌移除、搜索与归档边界问题。
- **`SimCore<O, S>` 单内核统一（`015c753` → `b16b477..bda3ae2`）**：将 `seedlock-fast`、`ismcts`、`endgame`、`GKNet`、`engine-ffi` 与严格审计全面统一到单一零分配内核 `crates/engine-core/src/sim/`，退役全部 6 个旧规则执行器（详情与验收见 [simcore-unification.md](simcore-unification.md)）。
- **配对 Dev-60 纯引擎收益（`015c753` 旧 `Engine` vs `bda3ae2` `SimCore`，相同求解器、预算与 `oracle-core.jsonl`，`-j 24`）**：
  - **`seedlock-fast`（`-b 500`）**：`geo_vs_oracle` 由 `2.0296` 提升至 **`2.1340`（`+5.14%`，配对 `38W-16L-6T`）**，算术均分 `978.7k → ~1,038.9k`（`+6.15%`），60 局总 Rollout 算力 `208.5M → ~1.80B`（**~8.6×**）；
  - **`ismcts` + `GKNet-v3`（`-b 300`）**：`geo_vs_oracle` 由 `1.0447` 提升至 **`1.0857`（`+3.92%`，配对 `34W-25L-1T`）**；
  - **`nn`（`GKNet-v2` / `GKNet-v3`）**：`0.6878` / `0.7007`（**60/60 逐局完全一致**，`p50 = 0.4 ms`）。

### `v0.5.1`（`Seedlock-Fast Next`）：零分配全栈、精确分层尾局与在线 Cholesky 价值预筛（线上 `gakumas-engine-seedlock-v11-simcore`，Run ID `9c7fdab07e5d`）
- **核心架构升级（`ab93652..4320f0d`，完整规划与配对消融见 [seedlock-fast-next-experiments.md](seedlock-fast-next-experiments.md) 与 [seedlock-fast-next-log.md](seedlock-fast-next-log.md)）**：
  - **Endgame 2.0（`endgame.rs`）**：解封 500M 步上限，引入 Hybrid Turn-Boundary 精确分层 DAG、2M 槽无锁 2-Way 128-bit 共享 TT 与饮料优先排序，`rem <= 2` 精确完证提速 **25×–125×**；
  - **全链路 100% 零分配搜索（`search.rs`, `route.rs`, `chokudai.rs`, `drink_timing.rs`, `waypoints.rs`, `belief.rs`）**：24 核全车道与 3 阶段预锁 `belief`（保留跨世界 `warm_fast` donor、`DEPTHS=14`、`worlds=32` 及爆发/加出牌/额外回合饮料 `0.86` 预锁保护）全面迁至稀疏 2048 槽 `PortfolioFastPolicy` + `FastPlayoutScratch`；
  - **裸 `SimCore` 开局候选池预筛（`seedlock.rs`）**：非顶抽/插牌扩库大池锁种直连裸核预筛，消除数百万候选池失锁；
  - **零 NN 在线 15 维 Cholesky Ridge 价值函数（`chokudai.rs`）**：完全不依赖外部权重，在局内实时以本局 rollout 拟合 15×15 正规方程 $\hat{V}_{\text{game}}(s_t)$，以同等 rollout 成本预筛 `+55%` 回合子节点并保留 4 槽新颖生态位。
- **本地与线上实测验收**：
  - **合并 90 局（`Dev-60` + 零重叠 `Gen-30`，vs 干净全速 `v0.5.0`）**：`geo_vs_oracle` **`2.2326 → 2.3057 (+3.28%)`**（其中零重叠 `Gen-30` **`+8.81%`**）、`mean` **`+5.95%`**、配对 **`49W-13T-28L` (+21)**、`90/90` 锁种；
  - **线上 Hosted Formal Core-120 × 2（240 局，`sees=seed`, `-b 500 -j 24`, 直连）**：**Mean = `1,553,935.6`**（较 `v10-chokudai` **`+85,933 / +5.85%`**，配对 **`125W-41T-74L`**，相对 Geo **`1.0440× (+4.40%)`**），总 Rollout 达 **`83.58 亿`**（`10.69×` vs `v10-chokudai`），**`240/240` 完赛、`0/0` Err/Ov**，纯计算均时 **`23.92 s`**（最大 `28.02 s`），本地单步 `p50 = 0.9 ms`。

### `v0.6.0`：Seedlock-Fast v12 至 v21

主线在 `69b683d` 上合入短预算算法。锁种前用多世界配对比较，锁种后共用明牌求解器。v21 继承 v19 的批量筛选、前缀复用与工作量限制，以及 v20 的三层集中修正。默认每局给 5 秒本地计算，HTTP 等待不占搜索额度。默认无需加载 GKNet。网络计时、精确复演和失锁诊断见[技术交接](seedlock-v21.md)，逐题比较和历史取舍见[实验记录](seedlock-short-budget.md)。
