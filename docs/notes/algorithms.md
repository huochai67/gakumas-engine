# `gakumas-engine` 五大固化算法路线与版本迭代日志

> 完整历史研究快照（v6–v26 全部实验代码、笔记、CSV 与一次性分析脚本）已零丢失归档于 Git 分支 **`archive/v6-v26-research`**。
> 主线 `main` 固化保留 **公共模拟器/观测层保真修复 + 5 条正交算法路线 + 离线明牌/回放诊断工具**，`Engine` 热路径零多余字段。

---

## 一、五大固化算法路线与标准命令预设

| # | 路线名称 | `--mode` / `--pimc-mode` | 赛道 (`sees`) | 核心解题思路 | 代表成绩 |
|---|---|---|---|---|---|
| **1** | **Pure NN（纯网络快打）** | `nn` / `nn-1step` | `screen` | 零搜索，直接由 GKNet-v2 优势头/策略头选牌 | 本地极速基线（`p50 < 1ms`） |
| **2** | **NN-Hybrid PIMC (v3)** | `hybrid` | `screen` | 独立随机世界 + GNRPA/NN 混合搜索求均分 | Core120×3 `579,653` / `10.56s`（旧 `screen` #1） |
| **3** | **Public-Tree（主力）** | **`public-tree`** | **`screen`** | 同未来配对赛跑 + 下回合重决策前瞻 + 多瓶饮料计划 + 尾局条件分支图 + 跨屏前缀承诺校验 | **Core120×3 `625,173` / `6.37s` / `0 Err 0 Ov`**（**`screen` 1/24**，全榜 7/32） |
| **4** | **Seedlock-Exact (v5.1)** | `seedlock` | `seed` | 公开观测锁种 + 每步全预算 16 线程 GNRPA + `≤2T` 精确尾局 DFS | 4 难局 dev `2,188,927` / `88.37s` |
| **5** | **Seedlock-Fast (v6/E)** | **`seedlock-fast`** | **`seed`** | 公开观测锁种 + 整局可执行路线缓存与局部修线 + 公开量校准 + 错锁自动退守 `public-tree` | 原 4 难局 dev **`2,408,626` / `10.60s`**（快 v5.1 **8.34×**） |

### 标准复现命令

```powershell
# 1. Pure NN (screen)
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c data\bench\dev.json --mode nn --nn-model data\nn\gknet-v2.gknn -j 16

# 2. NN-Hybrid PIMC v3 (screen)
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c data\bench\dev.json --mode hybrid --nn-model data\nn\gknet-v2.gknn --budget-ms 300 --worlds 0 -j 16

# 3. Public-Tree 旗舰 (screen #1 配置，Hosted 请将 --mode 改为 --pimc-mode)
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c data\bench\dev.json --mode public-tree --nn-model data\nn\gknet-v2.gknn --budget-ms 800 --worlds 64 -j 16

# 4. Seedlock-Exact v5.1 (seed)
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c data\bench\dev.json --mode seedlock --nn-model data\nn\gknet-v2.gknn --budget-ms 3000 -j 16

# 5. Seedlock-Fast v6/E (seed 冲冠候选，失锁自动退守 public-tree)
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c data\bench\dev.json --mode seedlock-fast --nn-model data\nn\gknet-v2.gknn --budget-ms 800 -j 16

# 附：离线显式明牌修线 & 单步回放核验
.\target\release\gakumas.exe gkbench oracle --route-repair -p data\bench\hif-problems.json -m data\master.gkmp -c <cases.json> --nn-model data\nn\gknet-v2.gknn --budget-ms 800 -j 16 -o <out.jsonl>
.\target\release\gakumas.exe gkbench replay-check <replay.json> --screen -p data\bench\hif-problems.json -m data\master.gkmp
```

---

## 二、正式榜核心里程碑（H.I.F. Template）

| 版本 / Run | 赛道 | 局数 (N) | Mean Score | `p50ms` / 均时 | Err / Ov | 关键变化 |
|---|---|---:|---:|---:|---:|---|
| `pimc-v1-300ms` (`e5a3c3c0594f`) | `screen` | 347 | 493,838 | 625ms | 0 / 0 | 首个 Rust PIMC 线上全量版本 |
| `pimc-v2` (`436f70b61801`) | `screen` | 360 | 557,127 | 343ms | 0 / 3 | 细粒度 `move_code` + CRN 配对世界 + IS-GNRPA |
| `gknet-v3` (`afdac84f89ae`) | `screen` | 360 | 579,653 | 344ms / 10.56s | 0 / 1 | 引入 GKNet-v2 反事实优势网络，首次登顶 `screen` #1 |
| **`public-c3`** (`dee8ce0ad153`) | **`screen`** | **360** | **625,173** | **179ms / 6.37s** | **0 / 0** | **`public-tree` 登顶 `screen` 1/24**（vs `gknet-v3` **+7.85%**, `Geo=1.0436`, 198W-161L-1T，均时 −39.6%；vs `UINet-Ver2.1` **+5.76%**, `Geo=1.0848`, 209W-151L-0T） |

> 逐槽成绩单见 [gkbench-public-tree-core120x3.csv](gkbench-public-tree-core120x3.csv)。

---

## 三、完整版本迭代日志（v0 → v26）

### 主线已提交基石（v0 – v5.1）
- **v0 / v1** (`d7ac942`, `40fcaeb`, `fc87313`)：独立 Rust 引擎立项、`gkbench` CLI、UIObs 动态成长/重复附魔/ShadowTracker 对齐与根 `Select` PIMC。
- **v2** (`facf309`, `ce27bde`)：细化 `move_code`、阶段偏置、NRPA 重启、CRN 配对世界、IS-GNRPA 与 Hosted `--resume` 断点续传。
- **v3** (`649f708`)：引入 **GKNet-v2** 反事实优势网络与 `nn-hybrid` PIMC（360 槽 `579,653`）。
- **v4** (`193c5b3`)：加入 Stage 4 PRNG 种子锁定 (`seedlock`) + 明牌 GNRPA，切入 `sees=seed` 赛道。
- **v5.1** (`4afcaec`, `084420b`)：修复 `pools.rs` `Shortage <= 0` 的 `next_key()` 消耗（H.I.F Final T1 33/33 步零漂移）；新增 `≤2T` 精确尾局 DFS、T1/T2 升级感知锁种、`root_filter` 与预算防翻倍修复；新增 `scripts/gkbench_watch.py`。

### 核心演进与 `public-tree` 登顶（v6 – v21 精华合入主线）
- **v6 (`A`–`E`, `seedlock-fast`)** — 详见证据 [gkbench-v6.md](gkbench-v6.md)：
  - 路线缓存与检查点局部修线（`search/route.rs`）、GKNet 完整起点、公开状态量校准（`sync_public_gauges`）、`gkbench replay-check`、`BaseCosts` 预编译与 `custom_operands` 合并优化。
  - 原 4 难局 dev 达到 **`2,408,626` / `10.60s`**（比 v5.1 快 8.34×）；新 4 盲测暴露 `B8`（`ほっと緑茶` 无 `Select` 自动保留）与 `8CC`（T2 错锁恢复）两项待修课题。
- **v7 – v10 (`F`–`P`, `public-tree` 奠基)**：
  - 建立独立纯屏幕规划器 `public-tree`（分层抽牌 `strata` + 同未来多臂配对赛跑 + 错锁自动退役守卫 `public_guard`）；
  - 修复事后保留牌追认 (`pastHoldResolved`)、`uiobs.v2` `timers` 到期回合同步 (`visible_timers`)、公开充能 (`visible_charges`) 与再演附魔实体/次数恢复 (`ExamStatusEnchantEncore`)；
  - 引入饮料/资源时机组合 (`resource`/`portfolio`)、两步公开前缀 (`sequence`) 与 **v10 `P` 下回合重决策前瞻 (`lookahead`)**。
- **v11 – v13 (`Q`–`AC`)**：
  - 合入末两回合公开条件分支图 (`contingent`)、多瓶饮料联合日历 (`calendar_search`)、可见增益年龄校准 (`visible_grants`) 与跨屏前缀承诺校验 (`commitment`/`continuation_duel`)。
- **v21 (`AS`)**：
  - 修复公开转姿态时被收益掩盖的资源/付款记账偏差（`power_history`）。
- **收尾验证与正式登顶**：
  - `oracle --route-repair` 显式明牌复核 v6 修线器（本地 4 局 +9.77% vs 普通 GNRPA）；
  - 冻结版 `public-tree` 跑完正式 Core120×3 (`dee8ce0ad153`)，以 **`625,173` / `6.37s/局` / `0 Err 0 Ov`** 登顶 **`sees=screen` 1/24**。

### 离线探索分支（v14 – v26，归档于 `archive/v6-v26-research`）
- 包括 `actor_duel`（双策略对抗 `AE`/`AG`、蒸馏切换 `AH`、全菜单重估 `AI`、嵌套重搜 `AL`、六步规则 `AN`、同回合策略树 `AR`、主得分牌/下回合资产估值尺/两回合租约 `AW`–`BA`、投资停时与融合出价 `BD`–`BE`）与 `phase_fit`（阶段/覆盖库/占据度直优训练 `AP`/`BB`/`BF`/`BG`）及量化审计 `AT`/`AU`。
- 这些分支在离线独立验证上未能跨越研究门控，因此从 `main` 剥离以保持主线编译轻量（`gakumas.exe` 体积减少 25%，`engine-core` 精简 ~1.4 万行）；如需复现或继续挖掘，直接检出 `archive/v6-v26-research`。
