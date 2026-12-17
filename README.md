# gakumas-engine

纯 Rust 实现的《学园偶像大师》（Gakumas）离线考试仿真引擎、高压缩语料归档容器（`.gkc`）、严格回放审计器、多线程求解器（`seedlock-fast` / `ismcts` / `GKNet`）与 C ABI 动态库。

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
│   ├── notes/                  # 引擎架构总结、求解算法路线与版本迭代日志
│   └── reference/              # 游戏底层机制与规则审计参考
├── bench/
│   ├── dev60.json              # Dev-60 固定用例与种子清单（60 局，不含外部题干数据）
│   ├── seed-probe.json         # seed 赛道 12 局本地短测
│   └── seed-replays.csv        # 锁种与命令预测的回放清单
├── scripts/
│   ├── bench_simcore.ps1       # SimCore 六流派核心基准一键脚本
│   ├── gkbench_watch.py        # 评测查询、成绩对比与回放辅助脚本
│   ├── seedlock_report.py      # 核验回执与配对成绩，导出成绩表
│   ├── seedlock_view.py        # 生成本地逐局交互报告
│   ├── seedlock_pgo.py         # 本机 PGO 构建
│   ├── train_seed_prior.py     # 用非核心题的自我对弈训练先验
│   └── train_gknet.py          # GKNet 训练与导出脚本
└── crates/
    ├── engine-core/            # 单内核 SimCore<O, S> 考试状态机（sim/ + wire 兼容门面）、MasterPack (.gkmp)、GKNet 推理、Seedlock/ISMCTS/GNRPA/Exact-DFS 求解器
    ├── engine-deck/            # 培育技能卡奖励决策：对多套可能的终考卡组做配对 Mean 估值
    ├── engine-contest/         # 竞技场单局、成组胜率、战报核对与有限编队搜索
    ├── engine-contest-model/   # 赛前阵容、规则和战报的共享数据契约
    ├── engine-corpus/          # .gkc Zstd 语料容器、ProduceHistory protobuf 解码、开局提取与严格审计（直连 SimCore<AuditObserver, HistoryReplaySelect>）
    ├── engine-bench/           # gakumas-bench 盲牌评测套件（本地 Judge、策略调度、Oracle/对比器、Hosted 客户端）
    ├── engine-ffi/             # C ABI 动态库 (cdylib: gakumas_engine，热路径直连 SimCore)
    └── engine-cli/             # 统一命令行工具 `gakumas`
```

---

## 竞技场离线模拟

使用 Pilot 导出的 `pvp_state` 快照和同版本规则包。预测需包含 `ProduceExamAutoEvaluation`、`ProduceExamAutoGrowEffectEvaluation` 和 `ProduceExamAutoResourceEvaluation` 等原生自动出牌表。资源条件表可以为空，但缺表或含不支持的自动评分规则时拒绝预测。它复现参赛角色的有限视野策略，不是为玩家找高分路线的求解器。估算不能视为已知下一场结果。

```powershell
gakumas contest preview.json -m master.gkmp --mode play --rival high --seed 42
gakumas contest preview.json -m master.gkmp --mode simulate --samples 128 --seed 42 -j 8
gakumas contest inventory.json -m master.gkmp --mode optimize --rival middle --candidate-limit 64
gakumas contest battle.json -m master.gkmp --mode replay
gakumas contest battle.json -m master.gkmp --mode predict --rules preview.json
gakumas contest battle.json -m master.gkmp --mode verify --preview preview.json --rival high
```

`replay` 使用实录指令核对计分；`predict` 以战报入场数据盲算。没有赛季规则时用 `--rules` 指定同版本预览。`verify` 则从对应赛前预览及对手位置重建入场数据，按战报角色种子盲算；`inputExact` 统计入场数据匹配数，`aligned` 还要求全部出牌、属性分、舞台结算和比赛胜负一致。校验不通过时退出码为 1。

`simulate` 按整场比赛联合采样，各对手复用同组种子。`optimize` 对已知策略的组合初筛，最多取 3 支候选队，与基线使用独立于搜索的种子流复评。返回的 `baselineWinRate` 和 `winRate` 使用请求的种子与场次，不保证全局最优；`unknownStrategyPairs` 是缺少策略的配对数。超时不输出部分样本的胜率。

## 核心求解路线

主线提供两条比赛路线和纯网络模式，三者共享同一套规则引擎和观测接口。版本沿革与历史测试见[算法索引](docs/notes/algorithms.md)。

| # | 路线名称 | `--mode` / `--pimc-mode` | 赛道 (`sees`) | 署名 | 核心思路 |
|---|---|---|---|---|---|
| **1** | **Seedlock-Fast v21** | **`seedlock-fast`** | **`seed`** | **Neon & Astra** | 用多个公开候选比较首招。全池唯一认证后采用 OpenGNRPA、回合前缀束搜索和后缀修补。默认每局 5 秒计算预算，HTTP 等待单独计时。 |
| **2** | **ISMCTS Dual-Track（`screen` 唯一主力）** | **`ismcts`** | **`screen`** | **Neon & Astra** (`v0.3.2`) | 拉丁方分层抽牌 `DrawStrata` + 并发筛选与统计早停 + Fan-Budget 动态扩时 + 无确认偏误 Top-Two/Three 深搜双轨 + `GKNet-v3` (`trunk=384`) 动作中立非全知续演与不确定度门控 + 128-bit `ExactTt` 精确尾局 / Belief-Expectimax |
| **3** | **Pure NN（纯网络快打）** | **`nn`** | `screen` | **Neon** (`v3 / v0.3.2`) | 零搜索（`< 0.5 ms/step`），直接由 `GKNet` 反事实优势头与策略头选牌 |

> 完整历史五路线对比数据（`v0.2.0`–`v0.3.2`）见 [docs/notes/algorithms.md](docs/notes/algorithms.md) 与 [docs/notes/seedlock-fast-v10.md](docs/notes/seedlock-fast-v10.md)。

**Seed 赛道从这里开始**　[运行、算法和限制](docs/notes/seedlock-v21.md) · [迭代记录和逐版对照](docs/notes/seedlock-short-budget.md) · [线上逐局表](docs/notes/seedlock-hosted.csv) · [本地逐局表](docs/notes/seedlock-probe.csv)

`seedlock-fast` 与 `ismcts` 共用盲牌求解器。只有一个抽样候选时继续按公开牌池分层采样。锁定后保留已验证的完整路线，收到矛盾画面时撤销并退回公开决策。权重表随程序编译，运行 seed 模式无需 Python 或外部模型。下文旧版性能数据保留原测试口径。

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

# 用迁移前的动作、菜单、状态和牌序验收当前内核（需要本地实机归档和 HIF 题集）
cargo test --release -p engine-bench --test fast_differential fast_diff_full_571_corpus_and_hif_6_archetypes -- --ignored --exact
```

### 3. 开放信息求解与吞吐基准

```powershell
# 开放信息多线程 GNRPA 求解（支持 .gkc / 原始目录 / 开局 JSON）
.\target\release\gakumas.exe solve data\review.gkc -m data\master.gkmp --id <capture-id> --budget-ms 500 -j 8

# 同一批真实开局对比 350ms / 5000ms（--with-fast 加测 AutoSelect 基线；每条路线严格回放）
.\target\release\gakumas.exe open-bench data\examcapture-full.gkc -m data\master.gkmp --cases 12 --sample-seed 20261212 --short-ms 350 --long-ms 5000 -j 1 --with-fast > data\bench\open.jsonl

# 多线程 fork+step / fork+line 引擎吞吐测试
.\target\release\gakumas.exe bench data\review.gkc -m data\master.gkmp --openings 8 --reps 400 --threads 1,6,12,24
```

`open-bench` 按 ID 排序后固定种子抽取开局（默认至少 10 回合），不把人类操作或结算分交给搜索。`--jobs` 是并发局数，`-j` 是每局线程数；独立计时用 `--jobs 1`。标准输出为逐局 JSONL，标准错误输出首招变化、含二次选牌的路线变化、有效分胜负平及几何平均分比（分数加 1）。固定种子复现抽样和探索顺序，墙钟截止时的搜索量会浮动。

`OpenGnrpaSession` 在预算不变或降低时沿用匹配的缓存路线；提高 `budget_ms` 会在下个决策点重新搜索。比较独立预算时请从同一个快照分别调用 `solve_open_snapshot` 或使用两个新会话。相同首招不代表相同终局分数；`provenOptimal` 只表示根局面已穷举证明。

模拟「気まぐれ」时，`ExamSetting.produceExamPanicStaminaCandidates` 的顺序和重复值都会影响体力费用。明牌调用方应从每回合发牌完成、尚未出牌时开始传入快照，并在同一场考试中复用 `OpenGnrpaSession`。会话按卡牌 GUID 保留当回合已抽取的费用。仅有出牌后的单帧快照时，剩余手牌的原始位置和随机费用无法可靠还原。

### 培育奖励选卡（`deck`）

`gakumas deck reward.json -m data/master.gkmp --samples 144 -j 12 --budget-ms 8700` 对同一菜单的所有候选使用相同的未来抽取顺序、考试洗牌和探索随机数。输出 `choice` 为 `candidates` 的零基下标，`means` 为终考算术均分，`samples` 为完整配对数。预算耗尽只使用已完成的连续样本，不切换选卡算法。

输入为 `engine_deck::Context`：`produceId`、发牌前的 `exam`、`deck`、`guaranteedCards`、`candidates`、`producerLevel`、本局禁用和排除的 `blocked` ID 数组，以及剩余机会 `future`（每天最多一个 `lesson`、`spLesson`、`event`、`shop` 或 `midterm`）。卡片给出 `id`、`upgradeCount`，有改造时附上 `customizeCount` 和 `customizeGrowEffectIds`。仅使用可见信息；剩余机会是构筑容量估计，不代表实际掉落。考试中饮料生成技能的规则与培育获取限制相互独立。

### 4. `gakumas-bench` 盲牌评测与 Hosted 客户端（`gkbench`）

内置严格信息隔离的本地 Judge（`obs.deck` 规范化排序，策略层不可见真实牌序与种子）、3 种精简求解模式（`ismcts` / `seedlock-fast` / `nn`）、Oracle 上限生成、统计对比器（`geo_vs_oracle ± SE`、配对胜率、按流派分层、分位耗时）、单步回放保真核验（`replay-check`）及 Hosted 评测客户端（从环境变量 `GKBENCH_TOKEN` 读取凭证）：

```powershell
# 1. 本地离线盲牌评测（--mode 可选 ismcts | seedlock-fast | nn）
#    仓库已内置 bench\dev60.json；请将自行准备的 master.gkmp、题集 JSON 与 gknet-v3.gknn 置于 data\ 下
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode ismcts --nn-model data\nn\gknet-v3.gknn --budget-ms 300 -j 24 -o data\bench\dev-ismcts.jsonl

#    seed 赛道 v21，默认计算预算 5 秒。用 bench/seed-probe.json 可以先测 12 局
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\seed-probe.json --mode seedlock-fast --episode-ms 5000 --budget-ms 500 -j 24 -o data\bench\dev-seedlock-fast.jsonl

#    纯网络快打（<0.5ms/step）
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode nn --nn-model data\nn\gknet-v3.gknn -o data\bench\dev-nn.jsonl

# 2. 本地显式明牌 Oracle / 修线求解
.\target\release\gakumas.exe gkbench oracle --route-repair -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --budget-ms 800 -j 16 -o data\bench\oracle-dev.jsonl

# 3. 统计对比与单步录像核验
.\target\release\gakumas.exe gkbench compare data\bench\dev-ismcts.jsonl --oracle data\bench\oracle-core.jsonl
.\target\release\gakumas.exe gkbench replay-check <replay.json> -p data\bench\hif-problems.json -m data\master.gkmp

# 4. Hosted 评测客户端（默认 --mode dev 最多 4 局；正式提交需显式传 --mode formal --confirm-formal）
.\target\release\gakumas.exe gkbench hosted -m data\master.gkmp --mode dev --set hif --pimc-mode ismcts --nn-model data\nn\gknet-v3.gknn --budget-ms 300 -j 24
.\target\release\gakumas.exe gkbench hosted -m data\master.gkmp --mode dev --set hif --pimc-mode seedlock-fast --family gakumas-engine-seedlock --episode-ms 5000 --wall-ms 0

# 5. 从已核验的表格生成本地交互报告，打开 data/seedlock-results.html
python scripts/seedlock_view.py
```

---

## 引擎架构与性能实测

规则执行集中在单一内核 **`SimCore<O, S>`**（`crates/engine-core/src/sim/`）。搜索使用 `FastEngine = SimCore<NoopObserver, AutoSelect>`；常见棋盘使用内联存储（`FastState = 7,112 B <= 7,168 B` 静态护栏），越过内联容量后自动切入冷态 `OverflowState`。`Engine`（`wire.rs`）和 C ABI 保留同一份命令边界状态与无损 `WireOverlay` 线协议投影，`ge_state` / `ge_command` 不从开局重新播放动作。

以下数据在 Windows x64、16 核 / 24 线程、Rust `--release` 下测得；规则回归以迁移前 `015c753` 生成的独立逐步轨迹作对照。完整验收矩阵与对标数据见 [SimCore 统一总结报告](docs/notes/simcore-unification.md)。

### 语料存储与严格审计（实机采集样本池）

| 样本池 / 指标 | 实测结果 |
|---|---|
| 规则包 `.gkmp` | **0.25 MiB**（冷加载 ~50–81 ms） |
| 全量 22,845 条无损归档（`examcapture-full.gkc`） | 原始 **91,466.26 MiB（~89.3 GiB）→ 715.59 MiB（127.8×）**，索引冷开 **51.3 ms** |
| 全量 22,845 条严格审计（`-j 24`） | **`22,845 / 22,845 clean EXACT`**，**54.37 s，420.2 cap/s**（较迁移前提速 **3.59×**） |
| 571 条精简归档（`.gkc --compact`，`-j 24`） | **`571 / 571 clean EXACT`**，**0.66 s，863.8 cap/s**（11.47 MiB） |
| 571 条纯净开局包 `.gko` | **0.64 MiB**（3.46 s 提取，0 跳过） |

### `SimCore` 核心吞吐基准（6 大流派 HIF）

| 基准项 | 1T | 24T / 16T | 备注 |
|---|---:|---:|---|
| `SimCore::step()` 全程 `reset+line`（HIF `main2`） | **2.50 M act/s**（399 ns） | **25.16 M act/s**（24T） | 较迁移前 `Engine` **18.3× (1T) / 15.7× (24T)**；`Engine` 门面亦提速至 **283k / 2.70M** |
| 纯 Rollout（`FastEngine`，HIF 下半场） | **1.49 M act/s** | **20.62 M act/s**（24T） | `FastState = 7,112 B`，平均活跃拷贝 **2.72 KiB**（`scripts/bench_simcore.ps1`） |
| GNRPA（500 ms/局均值，HIF 下半场） | **1.65 M act/s** | **20.14 M act/s**（24T） | 常规菜单复用内联缓冲，超出内联容量自动溢出枚举全部动作 |
| 尾局精确 DFS（末 2 回合） | — | **12.70 M nodes/s**（16T） | 128-bit 语义 `ExactTt`，4/6 完证 |
| CLI `gakumas bench`（8 开局，`fork+step` / `fork+line`） | **2.65 M / 2.94 M** | **14.28 M / 15.46 M**（24T） | 端到端命令行基准（`data\review.gkc`） |

### Dev-60 配对算法增益（`015c753` 旧 `Engine` vs `SimCore`，相同求解器与 `oracle-core.jsonl`）

| 路线 | 迁移前 `geo_vs_oracle` | 统一后 `geo_vs_oracle` | 提升 / 配对战绩 |
|---|---:|---:|---|
| `seedlock-fast`（`-b 500 -j 24`） | `2.0296` | **`2.1340`** | **`+5.14%`**（`38W-16L-6T`，算力 ~8.6×） |
| `ismcts` + `GKNet-v3`（`-b 300 -j 24`） | `1.0447` | **`1.0857`** | **`+3.92%`**（`34W-25L-1T`） |
| `nn`（`GKNet-v2` / `GKNet-v3`） | `0.6878` / `0.7007` | **`0.6878` / `0.7007`** | **60/60 逐局完全一致**（`p50 = 0.4 ms`） |

---

## C ABI（`include/gakumas_engine.h`）

`engine-ffi` 编译产物为 `target/release/gakumas_engine.dll`（Linux 为 `libgakumas_engine.so`），导出符号统一使用 `ge_*` 前缀：

- 规则加载：`ge_master_open_path`、`ge_master_open_bytes`、`ge_master_close`
- 棋盘推演：`ge_board_open`、`ge_board_fork`、`ge_board_close`、`ge_hand_len`、`ge_can_play`、`ge_step`、`ge_line`、`ge_score`、`ge_finished`
- 诊断与搜索：`ge_state`、`ge_command`、`ge_gnrpa_solve`、`ge_pimc_search`（路由至 `ismcts::choose`）、`ge_last_error`

---

## 文档索引

更多算法设计、版本日志与游戏底层机制审计资料，见 [docs/README.md](docs/README.md)。

---

## 开源协议

本项目采用 [MIT License](LICENSE) 开源（游戏素材、卡面及主数据版权归各自权利人所有，本仓库仅包含引擎、工具与求解器代码）。
