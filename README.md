# gakumas-engine

纯 Rust 实现的《学园偶像大师》（Gakumas）离线考试仿真引擎、高压缩语料归档容器（`.gkc`）、严格回放审计器、多线程求解器（GNRPA / PIMC / Public-Tree / Seedlock）与 C ABI 动态库。

> **协作署名**：引擎核心与保真底座由 **Neon & Astra** 共同完成；评测与求解路线中，**v0** 由 **Astra** 编写，**v1–v5.1**（`nn` / `hybrid` / `seedlock`）由 **Neon** 编写，**v6+**（`seedlock-fast` / `public-tree` 与观测层保真修复）由 **Neon & Astra** 共同完成。

---

## 目录结构

```text
gakumas-engine/
├── Cargo.toml                  # Rust Workspace
├── LICENSE                     # MIT License
├── include/
│   └── gakumas_engine.h        # C ABI 头文件 (ge_*)
├── docs/
│   ├── README.md               # 文档索引
│   ├── notes/                  # 固化算法路线与版本迭代日志
│   └── reference/              # 游戏底层机制与规则审计参考
├── bench/
│   └── dev60.json              # Dev-60 固定用例与种子清单（60 局，不含外部题干数据）
├── scripts/
│   └── gkbench_watch.py        # 评测查询、成绩对比与回放辅助脚本
└── crates/
    ├── engine-core/            # 考试状态机、MasterPack (.gkmp) 编译/加载、GKNet 推理、GNRPA/PIMC/Public-Tree 求解器
    ├── engine-corpus/          # .gkc Zstd 语料容器、ProduceHistory protobuf 解码、开局提取与严格审计
    ├── engine-bench/           # gakumas-bench 盲牌评测套件（本地 Judge、策略调度、Oracle/对比器、Hosted 客户端）
    ├── engine-ffi/             # C ABI 动态库 (cdylib: gakumas_engine)
    └── engine-cli/             # 统一命令行工具 `gakumas`
```

---

## 五大固化算法路线

主线 `main` 固化保留 **5 条正交求解路线**，共享同一套规则引擎与观测层保真底座（完整迭代日志与复现命令见 [docs/notes/algorithms.md](docs/notes/algorithms.md)；离线探索分支归档于 `archive/v6-v26-research`）：

| # | 路线名称 | `--mode` / `--pimc-mode` | 赛道 (`sees`) | 署名 | 核心思路 |
|---|---|---|---|---|---|
| **1** | **Pure NN（纯网络快打）** | `nn` / `nn-1step` | `screen` | **Neon** (`v3`) | 零搜索，由 GKNet-v2 反事实优势头与策略头直接选牌 |
| **2** | **NN-Hybrid PIMC** | `hybrid` | `screen` | **Neon** (`v1–v3`) | 独立随机世界采样 + GKNet-v2 与多线程 GNRPA 混合搜索 |
| **3** | **Public-Tree** | `public-tree` | `screen` | **Neon & Astra** (`v6–v21`) | 分层抽牌 + 同未来多臂配对赛跑 + 下回合重决策前瞻 + 饮料计划 + 尾局条件分支图 + 跨屏承诺校验 |
| **4** | **ISMCTS Dual-Track（`screen` 新主力）** | **`ismcts`** | **`screen`** | **Neon & Astra** | 拉丁方分层并发筛选 + Fan-Budget 动态扩时 + 无确认偏误 Top-Two/Three 深搜双轨 + `GKNet-v3` (`trunk=384`) 动作中立非全知续演与不确定度门控 + 128-bit `ExactTt` 精确尾局 / Belief-Expectimax |
| **5** | **Seedlock-Exact** | `seedlock` | `seed` | **Neon** (`v4–v5.1`) | 公开观测恢复 32-bit PRNG 种子 + 每步全预算多线程明牌 GNRPA + `≤2T` 精确尾局 DFS |
| **6** | **Seedlock-Fast（`seed` 主力）** | **`seedlock-fast`** | **`seed`** | **Neon & Astra** (`v6+ / v0.3.1`) | 公开观测锁种 + 100% Zero-NN + 正交双岛（无偏 vs 延迟饮料 L3/L4）+ 回合边界 Chokudai MAP-Elites + 首锁全根 Sequential Halving + L2 饮料日历 + 早期饮料局内复核 + 纯计算 ≤ 28s 预算管家 + 128-bit 精确置换表尾局 DFS |

> 另注：**v0** 初始基线由 **Astra** 编写；完整版本迭代与各阶段明细见 [docs/notes/algorithms.md](docs/notes/algorithms.md)。

### 本地 Dev-60 五路线同题同种对照（`1922e38`，i7-13700HX，`-j 16`）

60 局固定开局（PLAN1 / PLAN2 / PLAN3 各 20 局，全 5 路线共 300 局、9,704 步，全部 `0 Err / 0 Illegal / 0 Over`）：

| 路线 | 赛道 | 署名 | 算术均分 | PLAN1 / PLAN2 / PLAN3 | `geo vs nn` | 单步 `p50 / p95 / max` | 均时 / 局 |
|---|---|---|---:|---|---:|---|---:|
| **1. `nn`** | `screen` | Neon | `274,414` | `231,383 / 302,370 / 289,488` | `1.000×` | `0.5 / 0.7 / 2.1 ms` | `0.02 s` |
| **2. `hybrid` (`-b 300`)** | `screen` | Neon | `446,234` | `366,842 / 426,861 / 544,999` | `1.503×` | `301.8 / 302.9 / 304.9 ms` | `8.85 s` |
| **3. `public-tree` (`-b 800 -w 64`)** | `screen` | Neon & Astra | `406,252` | `398,565 / 357,305 / 462,884` | `1.480×` | `131.1 / 346.4 / 537.4 ms` | `4.82 s` |
| **4. `seedlock` (`-b 800`)** | `seed` | Neon | **`807,051`** | `550,739 / 668,349 / 1,202,066` | `2.403×` | `801.3 / 802.5 / 2336.7 ms` | `22.37 s` |
| **5. `seedlock-fast` (`-b 800`)** | `seed` | Neon & Astra | **`756,062`** | `553,871 / 765,198 / 949,117` | `2.393×` | **`2.8`** `/ 1041.8 / 2401.3 ms` | **`6.43 s`** |

> 说明：`public-tree` 在 Dev-60 上对 `hybrid` 为 **33W–27L** 且单局提速 **1.84×**；`seedlock-fast` 在 `v0.2.0` 同等 `800ms` 预算下达到 `seedlock` **99.6%** 的几何均比（`geo = 0.9956`，PLAN1/PLAN2 反超）而整局速度提升 **3.48×**（`p50 = 2.8 ms`）。
>
> **最新 `v0.3.1` 发布版（Zero-NN `seedlock-fast` Chokudai + TT-Endgame + SH / 线上 `gakumas-engine-seedlock-v10-chokudai`，Run ID `18512d8c626f`，`-b 500 -j 24`，100% 无 NN）**：线上 Hosted Core-120 × 2（240 局正式榜）提升至 **`1,468,003`** 均分（较 `v0.3.0` / `v9` 的 `1,447,706` 再涨 **`+20,297` / `+1.40%`**，总榜跃升至 **`#6`**）、**`Geo = 0.861`**（距榜一 `0.862` 仅 `0.09%`，直面对决 `111W-115L-14T`）、`0/0` Err/Ov（纯算法均时 `24.20 s` / 最大 `28.02 s`，`p50 = 0.8 ms`）；本地高分难题 `hard12` 均分 **`6,473,116`（`+7.57%` vs `v0.3.0`）**。详见 [docs/notes/algorithms.md](docs/notes/algorithms.md) 与 [docs/notes/seedlock-fast-v10.md](docs/notes/seedlock-fast-v10.md)。
>
> **最新 `screen` 赛道突破（`ismcts` Dual-Track Fan-Budget + `GKNet-v3` / 线上 `gakumas-engine-ismcts-gknet-v3`，Run ID `a6a6c434e3d5`，`-b 300 -j 24`）**：线上 Hosted `sees=screen` Core-120 × 2（240 局正式榜）刷新历史最高至 **`652,021`** 均分（同题同种 240 局较原主力 `public-tree` `615,067` **`+36,954 / +6.01%`**、`Geo = 1.0260×`、`124W-112L-4T`，跃居全站 **`#4`**；其中 `full_power` **`+22.0% / Geo 1.216×`**、`review` **`+19.8%`**、`stance` **`+9.1% / Geo 1.056×`**）、**`Geo = 0.454`**、`240/240` 完赛、`0/0` Err/Ov（本地 `p50 = 364.6 ms` / `max = 530.9 ms`）；纯网络 `GKNet-v3`（`trunk_hid=384`，`1.06M` 零 Core-120 泄露样本）在 `Dev-60` 裸打提升 **`+13.07%`**（`274k -> 310k`）。

---

## 数据存储格式

- **`.gkmp`（MasterPack v2）**：直接从 YAML（`gakumasu-diff`）或 JSON（`gakumas-master`）编译为单个 Zstd 压缩规则包，内置 SHA-256 校验与枚举规范化（`11.74 MiB` → **`0.25 MiB`**，冷加载约 **50–79 ms**）。
- **`.gkc`（Gakumas Capture Archive v1）**：单文件 Zstd 顺序语料容器 + 尾部压缩索引，支持无损还原（SHA-256 逐文件校验）与 `--compact` 精简模式；打包与审计采用「单顺序读线程 + 多并行计算线程」流水线。
- **`.gko`（Clean Openings）**：由 `corpus extract-openings` 生成的 Zstd 压缩 JSONL，仅保留纯净开局输入，剥离结算分与对局日志，供求解器评测与训练使用。

---

## 构建与常用命令

```powershell
# 编译 release（生成 target/release/gakumas.exe 与 gakumas_engine.dll）
cargo build --release --workspace

# 运行全部单元测试
cargo test --release --workspace
```

### 1. 编译 MasterPack（`.gkmp`）

```powershell
# 从 YAML（gakumasu-diff）或 JSON（gakumas-master）目录编译规则包
.\target\release\gakumas.exe master build <path-to-gakumasu-diff> -o data\master.gkmp
.\target\release\gakumas.exe master info data\master.gkmp
```

### 2. 语料打包、检视与严格审计（`.gkc` / `.gko`）

```powershell
# 无损打包原始采集目录（--compact 可选精简模式）
.\target\release\gakumas.exe corpus pack <path-to-examcapture> -o data\corpus.gkc
.\target\release\gakumas.exe corpus info data\corpus.gkc
.\target\release\gakumas.exe corpus unpack data\corpus.gkc -o tmp\restored --id <capture-id>

# 提取纯净开局集（.gko）
.\target\release\gakumas.exe corpus extract-openings data\corpus.gkc -m data\master.gkmp -o data\openings.gko

# 多线程严格回放审计（支持 .gkc 归档或原始目录）
.\target\release\gakumas.exe audit data\corpus.gkc -m data\master.gkmp -j 24 --report data\audit.jsonl
```

### 3. 开放信息求解与吞吐基准

```powershell
# 开放信息多线程 GNRPA 求解（支持 .gkc / 原始目录 / 开局 JSON）
.\target\release\gakumas.exe solve data\review.gkc -m data\master.gkmp --id <capture-id> --budget-ms 500 -j 8

# 多线程 fork+step / fork+line 引擎吞吐测试
.\target\release\gakumas.exe bench data\review.gkc -m data\master.gkmp --openings 8 --reps 400 --threads 1,6,12,24
```

### 4. `gakumas-bench` 盲牌评测与 Hosted 客户端（`gkbench`）

内置严格信息隔离的本地 Judge（`obs.deck` 规范化排序，策略层不可见真实牌序与种子）、5 条固化求解路线、Oracle 上限生成、统计对比器（`geo_vs_oracle ± SE`、配对胜率、按流派分层、分位耗时）、单步回放保真核验（`replay-check`）及 Hosted 评测客户端（从环境变量 `GKBENCH_TOKEN` 读取凭证）：

```powershell
# 1. 本地离线盲牌评测（--mode 可选 nn | hybrid | public-tree | seedlock | seedlock-fast）
#    仓库已内置 bench\dev60.json；请将自行准备的 master.gkmp、题集 JSON 与 gknet-v2.gknn 置于 data\ 下
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode public-tree --nn-model data\nn\gknet-v2.gknn --budget-ms 800 --worlds 64 -j 16 --oracle data\bench\oracle-core.jsonl -o data\bench\dev-public-tree.jsonl

# 2. 本地显式明牌 Oracle / 修线求解
.\target\release\gakumas.exe gkbench oracle --route-repair -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --nn-model data\nn\gknet-v2.gknn --budget-ms 800 -j 16 -o data\bench\oracle-dev.jsonl

# 3. 统计对比与单步录像核验
.\target\release\gakumas.exe gkbench compare data\bench\dev-public-tree.jsonl --oracle data\bench\oracle-core.jsonl
.\target\release\gakumas.exe gkbench replay-check <replay.json> -p data\bench\hif-problems.json -m data\master.gkmp

# 4. Hosted 评测客户端（默认 --mode dev 最多 4 局；正式提交需显式传 --mode formal --confirm-formal）
.\target\release\gakumas.exe gkbench hosted -m data\master.gkmp --mode dev --set hif --pimc-mode seedlock-fast --nn-model data\nn\gknet-v2.gknn --budget-ms 800 -j 16
```

---

## 引擎性能实测

测试环境：Intel Core i7-13700HX（16C / 24T）、Windows x64、Rust release 构建。

### 语料存储与严格审计（实机采集样本池）

| 样本池 / 指标 | 实测结果 |
|---|---|
| 规则包 `.gkmp` | **0.25 MiB**（冷加载 ~50–79 ms） |
| 全量 22,845 条无损归档（`examcapture-full.gkc`） | 原始 **91,466.26 MiB（~89.3 GiB）→ 715.59 MiB（127.8×）**，索引冷开 **51.3 ms** |
| 全量 22,845 条严格审计（`-j 24`） | **`22,845 / 22,845 clean EXACT`**，耗时 **195.16 s（117.1 cap/s）** |
| 571 条精简归档（`.gkc --compact`） | **11.47 MiB / 1 文件**，严格审计 **2.58 s（221.3 cap/s，`571/571 clean EXACT`）** |
| 571 条纯净开局包 `.gko` | **0.64 MiB**（3.46 s 提取，0 跳过） |

### 多线程仿真吞吐（`bench`，8 开局，53,600 动作/轮）

| 线程数 | `fork+step` (act/s) | `fork+line` (act/s) |
|---:|---:|---:|
| 1 | 81,626 | 92,905 |
| 6 | 346,217 | 428,032 |
| 12 | 555,246 | 719,347 |
| 24 | **728,892** | **985,319** |

---

## C ABI（`include/gakumas_engine.h`）

`engine-ffi` 编译产物为 `target/release/gakumas_engine.dll`（Linux 为 `libgakumas_engine.so`），导出符号统一使用 `ge_*` 前缀：

- 规则加载：`ge_master_open_path`、`ge_master_open_bytes`、`ge_master_close`
- 棋盘推演：`ge_board_open`、`ge_board_fork`、`ge_board_close`、`ge_hand_len`、`ge_can_play`、`ge_step`、`ge_line`、`ge_score`、`ge_finished`
- 诊断与搜索：`ge_state`、`ge_command`、`ge_gnrpa_solve`、`ge_pimc_search`、`ge_last_error`

---

## 文档索引

更多算法设计、版本日志与游戏底层机制审计资料，见 [docs/README.md](docs/README.md)。

---

## 开源协议

本项目采用 [MIT License](LICENSE) 开源（游戏素材、卡面及主数据版权归各自权利人所有，本仓库仅包含引擎、工具与求解器代码）。
