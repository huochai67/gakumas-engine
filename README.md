# gakumas-engine

独立纯 Rust 离线考试仿真引擎、高压缩语料归档容器、严格审计器与多线程求解器（GNRPA + PIMC）。

本仓库是从原 JS/Node 混合架构中彻底解耦的 **breaking-change 重设计版本**：
- **零 Node.js / V8 依赖**：Master 编译、语料打包、严格审计、求解器与基准测试全部在纯 Rust 内完成。
- **彻底消除硬盘 I/O 瓶颈**：引入单文件 Zstd 容器 `.gkc` 与「单顺序读线程 + 多并行计算线程」流水线，将散落目录 + 明文 JSONL 压缩 **100×–150×**，消除 NTFS 小文件元数据与机械盘随机寻道抖动。
- **内置多线程求解器 & 简洁 C ABI**：支持开放信息冲分求解（`GNRPA`）与盲打不完全信息搜索（`PIMC`），同时导出 `gakumas_engine.dll` / `libgakumas_engine.so` 供外部语言调用。

---

## 目录结构

```text
gakumas-engine/
├── Cargo.toml                  # Rust Workspace
├── include/
│   └── gakumas_engine.h        # 新版 C ABI 头文件 (ge_*)
└── crates/
    ├── engine-core/            # 核心状态机、MasterPack (.gkmp) 编译器/加载器、GNRPA/PIMC 求解器
    ├── engine-corpus/          # .gkc Zstd 语料归档、ProduceHistory protobuf 解码、开局提取、纯 Rust 严格审计
    ├── engine-bench/           # gakumas-bench 盲牌评测套件（本地 Judge、PIMC 策略、Oracle/统计对比、Hosted 客户端）
    ├── engine-ffi/             # C ABI 动态库 (cdylib: gakumas_engine)
    └── engine-cli/             # 统一命令行工具 `gakumas`
```

---

## 新版数据存储格式

### 1. `.gkmp` — MasterPack v2（规则包）

直接从原始 JSON（`gakumas-master/*.json`）或 YAML（`gakumasu-diff/*.yaml`）编译为单个 Zstd 压缩二进制包，内置 SHA-256 校验与字段/枚举规范化：

```text
[0..4]   magic            = "GKMP"
[4..8]   version          = 2 (u32 LE)
[8..12]  flags            = 1 (bit 0 = zstd)
[12..16] uncompressed_len = u32 LE
[16..48] sha256           = [u8; 32]
[48..]   payload          = Zstd 压缩规则表 + 默认 ExamSetting 常量
```

- 实测：`11.74 MiB` 规则数据 → **`0.25 MiB`（46.9×）**，冷加载仅 **~50 ms**。

### 2. `.gkc` — Gakumas Capture Archive v1（语料容器）

将数万个 `examcapture/<id>/` 子目录打包为单一顺序容器文件，尾部附带 Zstd 压缩索引：

```text
[0..4]    magic        = "GKC1"
[4..8]    flags        = u32 LE (bit 0 = compact 模式)
[8..16]   entry_count  = u64 LE
[16..24]  index_offset = u64 LE
[24..32]  index_len    = u64 LE
[32..index_offset]     顺序存放的 Zstd 压缩单样本帧（内含该目录全部文件与 SHA-256）
[index_offset..]       Zstd 压缩尾部索引（id / offset / compressed_len / raw_len / sha256 / meta）
```

- **默认无损模式**：逐字节保留目录内全部文件（`events.jsonl`、`history.pb`、`source.json`、`status.json`、`input.json`、`result.json`），支持 `corpus unpack` 逐字节无损还原 + SHA-256 校验。
- **`--compact` 精简模式**：丢弃严格审计不消费的内部诊断检查点（如 `PhaseChange`、`SeparateActivity`、`SeparateTrigger`），保留 100% 严格审计证据，审计再提速 ~40%。
- **I/O 模型**：
  - 打包（`corpus pack`）：**1 个顺序读线程 → 有界队列（限内存）→ N 个并行 Zstd 压缩线程 → 1 个顺序写线程**。
  - 审计（`audit`）：按物理文件偏移升序 **1 个顺序流读线程 → N 个并行解压与审计线程**，零随机寻道、零目录回写。

### 3. `.gko` — Clean Openings（纯净求解开局集）

由 `corpus extract-openings` 生成的 Zstd 压缩 JSONL，每行 `{ "id": ..., "opening": { ... } }`，**剥离全部结算分、对局日志和 post-pop 答案状态**，仅供求解器、基准测试与 RL 训练使用。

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
# 从 YAML（gakumasu-diff）或 JSON（gakumas-master）目录直接编译
.\target\release\gakumas.exe master build E:\code\GakumasAuto\tools\exam-sim\gakumasu-diff -o data\master.gkmp
.\target\release\gakumas.exe master info data\master.gkmp
```

### 2. 打包 / 检视 / 还原语料库（`.gkc`）

```powershell
# 无损打包原始采集目录（单读多算，机械盘友好）
.\target\release\gakumas.exe corpus pack E:\DMM\gakumas\BepInEx\examcapture -o data\corpus.gkc

# 精简打包（保留全部严格审计证据，体积更小、审计更快）
.\target\release\gakumas.exe corpus pack E:\DMM\gakumas\BepInEx\examcapture -o data\corpus-compact.gkc --compact

# 毫秒级检视索引（不解压任何帧）
.\target\release\gakumas.exe corpus info data\corpus.gkc

# 按 ID 或全量无损还原（带 SHA-256 校验）
.\target\release\gakumas.exe corpus unpack data\corpus.gkc -o tmp\restored --id <capture-id>

# 提取纯净开局集（.gko）
.\target\release\gakumas.exe corpus extract-openings data\corpus.gkc -m data\master.gkmp -o data\openings.gko
```

### 3. 纯 Rust 严格审计

```powershell
# 审计 .gkc 归档（推荐；结果写单份 JSONL，不污染原始目录）
.\target\release\gakumas.exe audit data\corpus.gkc -m data\master.gkmp -j 12 --report data\audit.jsonl

# 也支持直接审计原始目录（自动走单读线程 + 多计算线程）
.\target\release\gakumas.exe audit E:\DMM\gakumas\BepInEx\examcapture-replay-review -m data\master.gkmp -j 12
```

### 4. 求解与吞吐基准

```powershell
# 开放信息多线程 GNRPA 求解（支持 .gkc / 原始目录 / 开局 JSON）
.\target\release\gakumas.exe solve data\review.gkc -m data\master.gkmp --id <capture-id> --budget-ms 500 -j 8

# 多线程 fork+step / fork+line 吞吐测试
.\target\release\gakumas.exe bench data\review.gkc -m data\master.gkmp --openings 8 --reps 400 --threads 1,6,12,24
```

### 5. `gakumas-bench` 盲牌评测套件（`gkbench`）

内置严格信息隔离的本地盲牌 Judge（`obs.deck` 规范化排序，策略层无法看到真实牌序与种子）、纯 Rust GNRPA+PIMC 策略、Oracle 上限生成、统计对比器（`geo_vs_oracle ± SE`、配对胜率、按流派分层、分位耗时）以及带防刷屏护栏的 `gakumas.wiki` Hosted 评测客户端：

```powershell
# 1. 本地离线盲牌评测（支持 --resume 断点续跑、--oracle / --baseline 自动出统计报告）
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c data\bench\dev.json --budget-ms 300 --worlds 16 -j 16 --out data\bench\dev-300ms.jsonl --oracle data\bench\oracle-core.jsonl --baseline data\bench\v0-dev.jsonl

# 2. 生成本地明牌 GNRPA Oracle 上限
.\target\release\gakumas.exe gkbench oracle -p data\bench\hif-problems.json -m data\master.gkmp -c data\bench\dev.json --budget-ms 1500 -j 16 -o data\bench\oracle-dev.jsonl

# 3. 任意两份 JSONL 结果统计对比
.\target\release\gakumas.exe gkbench compare data\bench\dev-300ms.jsonl --oracle data\bench\oracle-core.jsonl --baseline data\bench\v0-dev.jsonl

# 4. 线上 Hosted 对齐验证（默认 --mode dev 锁定单一 mergeKey 最多 4 局，不污染榜单；读取环境变量 GKBENCH_TOKEN）
.\target\release\gakumas.exe gkbench hosted -m data\master.gkmp --mode dev --set hif --budget-ms 3000 --worlds 16 -j 16

# 5. 正式榜单提交（必须显式传 --mode formal --confirm-formal）
.\target\release\gakumas.exe gkbench hosted -m data\master.gkmp --mode formal --confirm-formal --set hif --seeds 8 --label gakumas-engine-pimc-v1 --family gakumas-engine-pimc --budget-ms 3000 --worlds 16 -j 16 --out data\bench\hosted-v1.jsonl
```

#### 主线固化的 5 条算法路线

主线保留 5 条互相正交、共享同一套模拟器与观测层保真修复的解题路线（完整定位、命令预设与 v0–v26 迭代日志见 [docs/notes/algorithms.md](docs/notes/algorithms.md)；v7–v26 未晋级离线研究代码与原始实验报告归档在分支 `archive/v6-v26-research`）：

| 路线 | `--mode` / `--pimc-mode` | 赛道 (`sees`) | 核心思路 | 推荐配置 & 代表成绩 |
|---|---|---|---|---|
| **1. 纯网络快打** | `nn` / `nn-1step` | `screen` | 零搜索，GKNet-v2 优势/策略头直接出牌 | `--nn-model data/nn/gknet-v2.gknn`（`<10ms/步`） |
| **2. NN-Hybrid PIMC (v3)** | `hybrid` | `screen` | 独立随机世界 + GNRPA/NN 混合搜索 | 360 槽 `579,653` / `10.56s`（旧 `screen` #1） |
| **3. Public-Tree（主力）** | **`public-tree`** | **`screen`** | 同未来配对赛跑 + 下回合重决策前瞻 + 公开策略/饮料计划 | `--nn-model data/nn/gknet-v2.gknn --budget-ms 800 --worlds 64 -j 16`<br>Core120×3 **[`dee8ce0ad153`](https://gakumas.wiki/api/runs/template-hif-gakumas-engine-public-c3-20261127t031855z-huochai67-dee8ce0ad153)**：**`625,173` / `6.37s` / `0 Err 0 Ov`**（**`screen` 1/24**，全榜 7/32） |
| **4. Seedlock-Exact (v5.1)** | `seedlock` | `seed` | 锁种后每步全预算 GNRPA + `≤2T` 精确尾局 DFS | 4 难局 dev `2,188,927` / `88.37s` |
| **5. Seedlock-Fast (v6/E)** | **`seedlock-fast`** | **`seed`** | 锁种 + 整局路线复用/局部修线 + 公开量校准 + 错锁自动退守 `public-tree` | `--nn-model data/nn/gknet-v2.gknn --budget-ms 800 -j 16`<br>原 4 难局 dev **`2,408,626` / `10.60s`**（见 [gkbench-v6.md](docs/notes/gkbench-v6.md)） |

> 离线明牌求解器与诊断工具：
> - 显式本地种子修线：`gkbench oracle --route-repair -c <cases.json> --nn-model data/nn/gknet-v2.gknn -p <problems> -m <master> -o <new.jsonl>`
> - 单步录像保真核对：`gkbench replay-check <replay.json> [--screen] -m <master> -p <problems>`
> - 榜单查询与回放拉取：`python scripts/gkbench_watch.py lb|run|compare|replay`
> - 正式 Core120×3 逐槽明细：[docs/notes/gkbench-public-tree-core120x3.csv](docs/notes/gkbench-public-tree-core120x3.csv)

---

## 实测数据（Windows x64, 24 逻辑核, Rust 1.99.1 release）

### 571 条 Review 语料池（源盘：WD Blue 1TB 7200rpm SATA HDD）

| 项目 | 旧方案（散目录 + Node/FFI） | 新方案（`.gkc` + 纯 Rust） | 提升 |
|---|---:|---:|---:|
| 规则包体积 | 11.56 MiB JSON | **0.25 MiB `.gkmp`** | **46.9×** |
| 语料占用体积（无损） | 1,515.69 MiB / 3,426 文件 | **14.44 MiB / 1 文件** | **104.9×** |
| 语料占用体积（精简） | 1,515.69 MiB / 3,426 文件 | **11.47 MiB / 1 文件** | **132.1×** |
| 571 条严格审计（无损） | 4.61 s（需热缓存） | **3.59 s**（`571/571 clean EXACT`） | 零寻道 / 零 V8 |
| 571 条严格审计（精简） | 4.61 s | **2.58 s（221.3 cap/s）**（`571/571 clean EXACT`） | **1.79×**（按此推算全量 22,845 条约 **~103 秒**） |
| 571 条纯净开局包 `.gko` | — | **0.64 MiB**（3.46 s 提取，0 跳过） | — |

### 纯 Rust 引擎吞吐（`bench`，8 开局，53,600 动作/轮）

| 线程数 | `fork+step` (act/s) | `fork+line` (act/s) |
|---:|---:|---:|
| 1 | 81,626 | 92,905 |
| 6 | 346,217 | 428,032 |
| 12 | 555,246 | 719,347 |
| 24 | **728,892** | **985,319** |

---

## C ABI（`include/gakumas_engine.h`）

`engine-ffi` 编译产物为 `target/release/gakumas_engine.dll`，前缀统一为 `ge_*`：
- 规则加载：`ge_master_open_path`（直接传 `.gkmp` 路径或源目录）、`ge_master_open_bytes`、`ge_master_close`
- 棋盘操作：`ge_board_open`、`ge_board_fork`、`ge_board_close`、`ge_hand_len`、`ge_can_play`、`ge_step`、`ge_line`、`ge_score`、`ge_finished`
- 诊断与搜索：`ge_state`、`ge_command`、`ge_gnrpa_solve`、`ge_pimc_search`、`ge_last_error`
