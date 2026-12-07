# `SimCore<O, S>` 单内核统一：终版架构总结与验收报告

> **状态**：**已完成并全部通过 DoD 验收**（发布版本：**`v0.5.0`**，实施计划见 [simcore-unification-plan.md](simcore-unification-plan.md)）  
> **最终交付提交**：`b16b477`..`bda3ae2`（黄金对照基线：`015c753`）  
> **参考环境**：Windows x64、16C / 24T Intel CPU、Rust `--release`（`lto = "thin"`, `codegen-units = 1`, `-C target-cpu=native`）

---

## 一、核心成果

在保持 **22,845 局全量实机严格回放审计 100% `clean EXACT`** 的前提下，彻底退役了原 `Engine` 的 6 个平行规则执行器（`turn/effects/enchants/gauges/pools/growth.rs`，净删 ~8.7k 行重复规则逻辑），将全部搜索、神经网络推理、严格审计、线协议门面（`Engine`）、C ABI（`engine-ffi`）与 CLI 基准收口到单一规则真相内核 **`SimCore<O: SimObserver, S: SelectDriver>`**：

- **单一规则真相**：`crates/engine-core/src/sim/` 为仓库唯一规则执行实现，不存在第二套效果/回合/附魔代码。
- **裸金属搜索吞吐**：`SimCore::step()` 全程吞吐达 **2.50M act/s（1T，399 ns/step）/ 25.16M act/s（24T）**，较迁移前 `Engine` 提速 **15.7×–29.2×**；6 大流派 HIF 下半场纯 Rollout **20.62M act/s（24T）**、GNRPA **20.14M act/s（24T）**、尾局精确 DFS **12.70M nodes/s（16T）**，全面超越 C++ `GKMSMainWheel`。
- **线协议门面与审计双提速**：保留完整 `WireOverlay` 投影的 `Engine::step()` 也较迁移前提速 **~2.0×**（1T `282.7k` / 24T `2.70M act/s`）；22,845 局全量严格审计由 `195.2 s` 降至 **`54.37 s`（420.2 cap/s，3.59×）**。
- **算法端纯引擎收益**：相同求解器、预算与 Oracle 下，Dev-60 `seedlock-fast` 几何均值提升 **`+5.14%`**（`2.0296 → 2.1340`，`38W/6T/16L`，Rollout 算力 **~8.6×**），`ismcts`（GKNet-v3）提升 **`+3.92%`**（`1.0447 → 1.0857`，`34W/1T/25L`），`nn`（v2/v3）逐局零误差一致。

---

## 二、终版架构与目录布局

```text
crates/engine-core/src/
├── sim/                        # 唯一规则内核 SimCore<O, S>（lib.rs 保留 pub use sim as fast; 兼容别名）
│   ├── mod.rs                  # 公开导出 SimCore / FastEngine / FastState / FastMaster / Observer / Select
│   ├── master.rs               # CompiledMaster 全整型稠密规则表、位图过滤与动态 CustomUp 扩展
│   ├── state.rs                # 7,112 B 紧凑 FastState、活跃前缀拷贝与 128-bit 语义置换表指纹
│   ├── overflow.rs             # 冷路径 OverflowState / OverflowPools（常规对局恒为 None，消除硬容量上限）
│   ├── observer.rs             # 零成本 SimObserver（NoopObserver ZST / AuditObserver）
│   ├── select.rs               # 零成本 SelectDriver（Auto / LiveSampling / Endgame / HistoryReplay / StrictWire）
│   ├── bootstrap.rs            # 直接从 JSON/Cell 构盘与审计重放入口
│   ├── gnrpa.rs                # 零分配裸金属 GNRPA / NRPA 引擎
│   ├── tests.rs                # L1 体积护栏、R1–R12 回归、合成差分 Fuzz 与语义测试
│   ├── audit_probe_tests.rs    # AuditObserver / 审计探针专项回归测试
│   └── exec/                   # 按领域拆分的 9 个规则执行子模块
│       ├── mod.rs              # 核心调度与公共宏/辅助
│       ├── turn.rs             # 回合生命周期、出牌/喝饮料入口、强制出牌与定时触发
│       ├── effects.rs          # 效果执行器与 Select 评估（含 effects/tests.rs）
│       ├── enchants.rs         # 附魔阶段触发、条件校验与监听钩子
│       ├── gauges.rs           # 好印象/干劲/好调/指针/全力/体力/得分数值与取整守卫
│       ├── pools.rs            # 牌堆流转、洗牌、抽牌、生成卡池与援护卡升级
│       ├── growth.rs           # 成长条目累加与动态改写
│       ├── search_match.rs     # 实体卡与卡池搜索匹配、出牌合法性与费用计算
│       └── accessors.rs        # 状态查询、合法动作枚举与热路径位图快路径
├── wire.rs                     # WireOverlay 与 SimCore 驱动的 Engine 兼容门面（无损残差、snapshot/apply_command）
├── master_views.rs             # 只读 Master 行视图（供构盘、策略与门面共享）
├── search/                     # 全部直连 SimCore：endgame / ismcts / strata / belief / route / chokudai / waypoints / drink_timing
└── nn.rs                       # GKNet 稠密数组查表特征提取（零字符串查找）
```

**冷热分离与边界设计**：
- **热路径（搜索 / NN / CLI 基准）**：使用 `FastEngine = SimCore<NoopObserver, AutoSelect>`（及 `LiveSamplingSelect`、`EndgameSelect`），`NoopObserver` 为 ZST，单态化后 100% 死代码消除；常规棋盘 `overflow == None`，`reset_from` 仅拷贝活跃前缀（HIF 6 流派均值 **2.72 KiB**）。
- **冷路径（严格审计 / Judge / Hosted / C ABI）**：
  - `engine-corpus` 严格审计直连 `SimCore<AuditObserver, HistoryReplaySelect>`，配合 [audit_json.rs](../../crates/engine-corpus/src/audit_json.rs) 的精确 JSON token 切片驻留，消除相邻 checkpoint 的重复反序列化；
  - `Engine` 门面内部持有 `SimCore` 与 `WireOverlay`（残差字段、非规范扩展键、`snapshot(true)`、`apply_command`）；
  - `engine-ffi` 在命令边界直接维护 `Engine`（`ge_state` / `ge_command` 不做开局重放），热路径 `ge_board_fork` / `ge_step` / `ge_line` / `ge_gnrpa_solve` 直接驱动 `SimCore`。

---

## 三、演进提交链路

| 阶段 | 提交 | 核心交付 |
|---|---|---|
| 基线锚点 | `015c753` | 合并 `archive/fast` 与 `v0.4.1` 修复；作为跨代黄金差分回归基线（**禁止 rebase 改写**） |
| 规划蓝图 | `02ef1a5` | 落地 [simcore-unification-plan.md](simcore-unification-plan.md) 方案 C 架构与六阶段验收门禁 |
| Phase 0 | `b16b477` | `size_of::<FastState>() <= 7168` 静态护栏、双层差分 Fuzz 套件、`simcore_bench` 与 [bench_simcore.ps1](../../scripts/bench_simcore.ps1) |
| Phase 1 | `5e8da87` | 冷态 `OverflowState` / `OverflowPools` 消除容量硬上限，补齐纯整型规则完备性 |
| Phase 2 | `a06aab7` | 泛型 `SimCore<O, S>`、`SimObserver`、`SelectDriver`、直接 JSON 构盘与全量严格审计迁移 |
| Phase 3 | `4b069e1` | `endgame`、`ismcts`、`seedlock-fast` (`route`/`chokudai`/`belief`/`strata`)、`GKNet`、`engine-ffi` 与 `gakumas bench` 全量迁移至 `SimCore` |
| Phase 4 | `c593f2a` | `WireOverlay` 与 `SimCore` 驱动的 `Engine` 兼容门面（[wire.rs](../../crates/engine-core/src/wire.rs)） |
| Phase 5 | `110960a` | 退役全部 6 个旧执行器、晋升 `fast/` → `sim/` 并拆分 9 个 `sim/exec/` 子模块、热路径内联与位图快路径优化 |
| 终版加固 | `bda3ae2` | 修复 `SimCore` 语义/NN/Select 细节对齐、收口 `engine-ffi` 命令边界、新增 `audit_json.rs` 驻留提速 3.3×、补齐 `015c753` 独立黄金轨迹回归 |

---

## 四、最终验收门禁矩阵（`HEAD` `bda3ae2`）

| # | 验收门禁（DoD） | 目标要求 | 实测结果 | 结论 |
|---|---|---|---|---|
| **1** | 全工作区编译与单测 | 100% 通过，**0 warnings** | **188 passed, 0 failed, 2 ignored, 0 warnings**（`engine-core` 115, `engine-bench` 53, `fast_differential` 1, `engine-corpus` 9, `engine-cli` 5, `engine-ffi` 5） | **PASS** |
| **2a** | 跨代黄金差分回归（`015c753` 对照） | 全量一致 | `fast_diff_full_571_corpus_and_hif_6_archetypes` **PASS（9.03 s）**：571 条实机 + 24 局 HIF 共 **10,223 步**，校验合法菜单、显式 Select、分数、体力、格挡、姿态、回合、RNG 与有序物理牌堆 | **PASS** |
| **2b** | 严格审计（`review-compact.gkc`, 24T） | `571/571 clean EXACT`，≥ 250 cap/s | **`571/571 clean EXACT`**，`0.66 s`（**863.8 cap/s**） | **PASS** |
| **2c** | 严格审计（`examcapture-full.gkc`, 24T） | `22,845/22,845 clean EXACT`，≥ 250 cap/s | **`22,845/22,845 clean EXACT`**，`54.37 s`（**420.2 cap/s**，较迁移前 `195.16 s` 提速 **3.59×**） | **PASS** |
| **3a** | `FastState` L1 体积护栏 | `<= 7,168 B` | **`7,112 B`**（剩余 `56 B` 余量；HIF 6 流派平均活跃拷贝 **`2.72 KiB`**） | **PASS** |
| **3b** | 纯 Rollout（6 流派 HIF 下半场） | 1T ≥ 1.30M / 24T ≥ 18.0M act/s | **1.49M act/s (1T)** / **20.62M act/s (24T)** | **PASS** |
| **3c** | GNRPA（500 ms 均值，6 流派） | 1T ≥ 1.20M / 24T ≥ 16.0M act/s | **1.65M act/s (1T)** / **20.14M act/s (24T)** | **PASS** |
| **3d** | 尾局精确 DFS（16T，末 2 回合） | ≥ 4.50M nodes/s | **12.70M nodes/s**，4/6 完证（**2.82×** 门槛） | **PASS** |
| **4a** | Dev-60 配对评测（同 Oracle / 模型） | `geo_vs_oracle` ≥ 迁移前，0 err/illegal | `seedlock-fast` **`+5.14%`**，`ismcts` **`+3.92%`**，`nn` v2/v3 **100% 一致**，全部 60/60 零错误 | **PASS** |
| **4b** | 录像与回放保真 | 0 失败、0 `SELECT_REQUIRED` | `trace-check`（60 局 / 1,896 步 / 30 Select）与 `replay-check`（3 局公开 Hosted / 84 命令）全部 **PASS** | **PASS** |
| **5** | 单一规则真相 | 仅保留一套执行器 | 6 个旧执行器全部删除，`FastErr::Unsupported` 由 43 处收敛至 3 处（均为缺失 Master 效果数据错误） | **PASS** |

---

## 五、性能实测详表

### 5.1 `Engine::step()` vs `SimCore::step()`（6 大流派 HIF `main2` 完整考试）

| 路径 | `reset+line` 1T (单步延迟) | `reset+line` 24T | `reset+step` 1T | `reset+step` 24T | 全程 Rollout 1T | 全程 Rollout 24T |
|---|---:|---:|---:|---:|---:|---:|
| 迁移前 `Engine` (`f0083e3`) | 137.0k (`7,301 ns`) | 1.60M | 104.1k | 775.6k | 154.1k | 1.70M |
| 统一后 `Engine` 门面 (`bda3ae2`) | **282.7k** (`3,537 ns`, **2.06×**) | **2.70M** (**1.68×**) | **166.6k** (**1.60×**) | **1.04M** (**1.34×**) | **291.6k** (**1.89×**) | **2.93M** (**1.72×**) |
| 统一后 `SimCore` 裸核 (`bda3ae2`) | **2.50M** (`399 ns`, **18.29×**) | **25.16M** (**15.68×**) | **2.20M** (**21.14×**) | **22.66M** (**29.22×**) | **1.52M** (**9.89×**) | **19.85M** (**11.68×**) |

### 5.2 对比 C++17 原生引擎 `GKMSMainWheel`（同机 16C / 24T，6 大流派 HIF）

| 指标 | `GKMSMainWheel` (`gkmscore.dll`) | `gakumas-engine` (`SimCore`, `bda3ae2`) | 倍率 |
|---|---:|---:|---:|
| 单棋盘状态体积 | `332,280 B` | **`7,112 B`**（活跃拷贝 **`2.72 KiB`**） | **46.7× 更小** |
| 规则冷加载时间 | `454.1 ms` | **`80.9 ms`**（`.gkmp`） | **5.6× 更快** |
| 纯 Rollout（1T / 24T） | `1.08M` / `14.01M act/s` | **`1.49M`** / **`20.62M act/s`** | **1.38× / 1.47×** |
| GNRPA（500 ms，1T / 24T） | `917.5k` / `11.73M act/s` | **`1.65M`** / **`20.14M act/s`** | **1.80× / 1.72×** |
| 尾局精确 DFS（16T，末 2 回合） | `4.16M nodes/s` | **`12.70M nodes/s`** | **3.05×** |

### 5.3 Dev-60 配对算法增益（同 `(id, slot, seed)`、同 Master/模型、`oracle-core.jsonl`）

| 路线 | 迁移前 `015c753` `geo_vs_oracle` | 统一后 `bda3ae2` `geo_vs_oracle` | 变化 | 配对 W/T/L | 备注 |
|---|---:|---:|---:|---:|---|
| `seedlock-fast` (`-b 500 -j 24`) | `2.0296` | **`2.1340`** | **`+5.14%`** | **38 / 6 / 16** | 算术均分 `978.7k → ~1,038.9k (+6.15%)`，总 Rollout `208.5M → ~1.80B (~8.6×)` |
| `ismcts` + `GKNet-v3` (`-b 300 -j 24`) | `1.0447` | **`1.0857`** | **`+3.92%`** | **34 / 1 / 25** | 60/60 完赛，0 错误/非法 |
| `nn` (`GKNet-v2`) | `0.6878` | **`0.6878`** | `0.00%` | 0 / 60 / 0 | Mean `273,770`，`p50 = 0.4 ms` |
| `nn` (`GKNet-v3`) | `0.7007` | **`0.7007`** | `0.00%` | 0 / 60 / 0 | Mean `308,890`，`p50 = 0.4 ms` |

---

## 六、后续维护护栏与复现命令

1. **`FastState` 体积护栏**：当前 `size_of::<FastState>() = 7,112 B`，距离静态断言上限 `7,168 B` 仅余 **56 字节**（见 [sim/tests.rs](../../crates/engine-core/src/sim/tests.rs)）。后续新增非热路径或低频字段应放入 `OverflowState` 或 `WireOverlay`，禁止破坏 L1 驻留预算。
2. **保留黄金对照锚点**：`015c753` 为 `fast_differential` 跨代黄金轨迹对照锚点，切勿通过 `rebase` 改写该提交之前的历史。
3. **常用回归与基准命令**：

```powershell
# 全工作区单元测试
cargo test --release --workspace

# 571 条实机 + 24 局 HIF 跨代黄金差分回归（10,223 步）
cargo test --release -p engine-bench --test fast_differential fast_diff_full_571_corpus_and_hif_6_archetypes -- --ignored --exact

# 六流派 SimCore 核心基准（Rollout / GNRPA / 尾局 Exact DFS / 严格审计）
.\scripts\bench_simcore.ps1

# 全量 22,845 局严格审计
.\target\release\gakumas.exe audit data\examcapture-full.gkc -m data\master.gkmp -j 24
```
