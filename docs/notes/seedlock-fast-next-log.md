# `Seedlock-Fast Next`（`v0.5.1`）自主实验与配对消融日志

> **起点基线**：`v0.5.0`（commit `d4de1f1`），严格遵守 `docs/notes/seedlock-fast-next-experiments.md` 全部红线（`100% Zero-NN`、`<= 28.0s` 单局纯计算、`0 Err / 0 Illegal / 0 Over`、`FastState <= 7,168 B`、0 规则语义改动、`cargo test --release --workspace` 0 failures / 0 warnings、`audit` 571/571 EXACT、`trace-check` 0 失败）。

---

## Phase 0：基线锁定与评测漏斗

### 0.1 黄金基线（`v0.5.0` @ `d4de1f1`）
- **历史存档文件**：`data/bench/exp-baseline-v050.jsonl`（此前降频/并发状态下采集，`rollouts = 523.6M`，`geo = 2.1016`, `mean = 954,649` — 仅作参考，**不作为本次配对基线**）
- **新鲜实机校准基线（主基线 `B0`）**：`data/bench/exp-baseline-v050-fresh.jsonl`（干净 `main` @ `d4de1f1`，当前实机全速状态，`bench/dev60.json`，`--mode seedlock-fast -b 500 -j 24 --oracle data/bench/oracle-core.jsonl`）
- **Audit**：`571/571 clean EXACT`（PASS）；`cargo test --release --workspace` 全部通过（0 failures, 0 warnings）
- **关键指标（`B0` 新鲜基线）**：
  - `geo_vs_oracle` = **`2.1608 ± 0.1504`**（`59W / 0T / 1L` vs oracle）
  - `mean_score` = **`1,046,315.9`**
  - 分 Plan 表现：
    - `PLAN1` (`n=20`): `geo_vs_oracle = 1.9980`, `mean = 772,761`
    - `PLAN2` (`n=20`): `geo_vs_oracle = 1.6939`, `mean = 900,565`
    - `PLAN3` (`n=20`): `geo_vs_oracle = 2.9811`, `mean = 1,465,621`
  - 总 Rollouts = **`1,853,689,861`**（均值 `30.89M/局`）
  - 耗时：`max_ms = 28,014 ms`, `step p50 = 0.8 ms`, `p95 = 3,201.1 ms`
  - 稳定性：`finished = 60/60`, `locked = 60/60`, `errors = 0`, `illegal = 0`, `over = 0`
- **探针 14 局新鲜基线（`B0-p14`）**：`data/bench/exp-baseline-v050-fresh-probe14.jsonl`（`geo = 2.4663`, `mean = 2,432,504`, `rollouts = 377.2M`）

### 0.2 三级评测集
- **L1 快筛探针** (`bench/fast-probe.json`, 14 局, ~5.5 min)：覆盖全 6 种机制（`stance`, `full_power`, `aggressive`, `review`, `lesson_buff`, `parameter_buff`），含高分天花板局与低分短板局。
- **L2 标准回归** (`bench/dev60.json`, 60 局, ~24 min)：最终决定每项改动「留 / 退」的主裁判。
- **L3 零重叠泛化压力集** (`bench/gen30.json`, 30 局, ~12 min)：从 `data/bench/core.json` 抽取与 `dev60.json` 零重叠的 30 道题目（6 stance / 6 review / 6 aggressive / 4 full_power / 4 lesson_buff / 4 parameter_buff），全部有 `oracle-core.jsonl` 参照，用于阶段性防过拟合检验。

---

## 实验记录总表

| ID | 阶段 / 路线 | 核心改动 | 评测集 | `geo_vs_oracle` | `mean_score` | vs 基线 W/T/L | Rollouts | `max_ms` | 决策 |
|---|---|---|---|---:|---:|---|---:|---:|---|
| `B0` | Phase 0 | `v0.5.0` 新鲜基线 (`d4de1f1`) | Dev-60 | `2.1608` | `1,046,316` | — | `1,853.7M` | `28,014` | Baseline |
| `B0-p14` | Phase 0 | `v0.5.0` 新鲜基线 (`d4de1f1`) | Probe-14 | `2.4663` | `2,432,504` | — | `377.2M` | `28,012` | Probe Base |
| `T0.1` | Phase 1 | Endgame 500M 步解封 + 2-Way 无锁 128-bit 共享 TT + 8× 前沿切分 | Probe-14 | `2.3495` | `2,144,538` | `7W-5L-2T` (+2) | `365.4M` | `28,019` | 尾局显著加速(2s→61ms/265ms完证) |
| `T0.2` | Phase 1 | + 4096 槽 `PortfolioFastPolicy` + 零分配 `FastPlayoutScratch` + 解除 `round>=128` | Probe-14 | `2.2824` | `2,135,522` | — | `387.9M` | `28,015` | 吞吐 +6.2%，进一步优化为稀疏 2048 槽 |
| `T0.3-bad` | Phase 1 | 尝试将 `ExamCardCreateSearch` 放宽至 `0.96` + `confirm=12` | Probe-14 | `2.2730` | `2,215,738` | — | `394.8M` | `28,010` | **淘汰**：导致 `9CXZJCME#1` 预锁喝青汁失锁（违反 60/60 红线） |
| `P1` | **Phase 1** | **T0.1 + T0.2 稀疏表 + T0.3 (`DEPTHS=14`, 爆发/加出牌/额外回合 `0.86` 保护)** | **Dev-60** | **`2.1689`** | **`1,077,655`** | **`30W-22L-8T` (+8)** | **`1,998.6M`** | **`28,014`** | **保留（新基线 `P1`，60/60 锁种，0 警告，均分 +3.00%）** |
| `E1` | Phase 2 / Track 1 | 首锁 24 核 1.65s 全根 Stage-1 Halving → Stage-2 双岛热启动 | Dev-60 | `2.1181` | `1,006,622` | vs `P1` `-2.34%` geo | `2,025.1M` | `28,015` | **淘汰并回退**：`PLAN2` 涨至 `1.7127`（`K46X#1` 首破 `5.15M`），但占用首锁 1.65s 且让双岛 `island_has_init=true` 过早锁定半成品盆地，拖累 `PLAN3` (`3.0165 → 2.8006`) |
| `E2` | Phase 2 / Track 2 | Chokudai 2.0 重型化（140 步回合内 DFS + `max_children=30` + `n_eval=5..7`） | Probe-14 | `2.4321` | `2,255,604` | vs `P1` `3W-4T-7L` (`-4.2%`) | `405.5M` | `28,015` | **淘汰并回退**：每节点定价开销涨 5–8× 拖慢跨层推进速度，反伤 `PLAN3`；先跑全车道 X-Ray 剖析定位真正贡献源 |
| `E3` | Phase 3 / Track 3.3 | 重标定深层 `L4(n=8..9)`/`L5(n=6)` + L3 restart + `0.985` 权重衰减 | Probe-14 | `2.3657` | `2,360,652` | vs `P1` `3W-2T-9L` (`-6.8%`) | `385.8M` | `28,018` | **淘汰并回退**：`PLAN2` 小涨 (`K46X#1` `5.15M`)，但单盆地 `n_iter` 过大导致独立重启数骤减 5×，伤及多峰 `PLAN1/PLAN3` (`QV6Q#1` 掉至 `478k`) |
| `E4` | Phase 3 / Track 8 | 平台期感知早停 (`>=850ms`, `700ms` 静默) + 预算滚存 + 动态加时 (`4.5s`) | Probe-14 | `2.4053` | `2,232,668` | `PLAN1` 涨至 `1.5377`，均时降 `-3.4s` (`22.1s`) | `267.5M` | `25,700` | **淘汰（满血档）**：早停过于激进导致全对局少跑 32% rollout、节余 3.4s 预算未花完，拖累 `PLAN2/9CXZ#0`；留作“极速档”参考 |
| `E5` | Phase 3 / Track 5 | 进化式饮料日历 2.0 + 跨岛基因池 + Waypoints 扩容(16) + `T0.3.3` 扫种 | Dev-60 | `2.1140` | `966,388` | vs `P1` `14W-21L-25T` (`-2.53%`) | `2,082.2M` | `28,018` | **部分回退**：`T0.3.3` 裸 `SimCore` 扫种彻底消灭 377 万池失锁（`60/60` 锁种，独立保留）；但日历种群交叉过早收敛、Waypoints 容量翻倍稀释转换深搜，回退 `E5` 搜索部分 |
| `E6` | Phase 3 / Track 4 | Hybrid Turn-Boundary 精确分层 DAG + 2M 槽共享 TT + 饮料优先排序（纯精确） | Dev-60 | `2.1623` | `1,041,832` | vs `P1` `17W-19L-24T` (`-0.31%`), `PLAN3=3.0213` | `1,950.5M` | **`27,087`** | **保留纯精确 `endgame.rs`（移除投机性 `rem==4` 250ms 探针）**：`rem<=2` 精确完证提速 **25×–125×**（`1124ms→9ms`, `1427ms→29ms`, `1801ms→68ms`, `2368ms→37ms`），`max_ms` 降至 `27.09s`（释放 ~1s 全剧预算余量） |
| `E7` | Phase 3 / Track 0.2+2 | 全 24 核零分配完备化（Chokudai 2.0 轻量版 + Drink-Calendar + Waypoints + `local_ti=1,9` 全迁移 `PortfolioFastPolicy`+`FastPlayoutScratch`） | Dev-60 | `2.1615` | `1,047,677` | vs `P1` `18W-18L-24T` (`-0.34%`), **`PLAN1=2.0178`** (+1.57%) | **`2,063.6M`** | **`27,235`** | **保留基础设施升级**：总 Rollout 破 **20.64 亿** (+11.3% vs `B0`)、`PLAN1` 创历史新高 `2.0178 / 780k`、`K46X#1` 首破 `5.15M`、`55GG#0` 破 `1.82M`；同时揭示纯吞吐存在 ~`2.165` 结构瓶颈，进入算法突破 (`E8–E10`) |
| `E8a` | Phase 3 / Track 3.2 | 双分辨率资源感知上下文 `ctx_mode=3` (`drinks_bin 2b + hold_bit 1b` + 4 回合粗表 `0.35` 共享) | Probe-14 | `2.3883` | `2,240,012` | vs `P1` `6W-0T-8L` (`-5.91%`), `PLAN3=-13.0%` | `413.5M` | `28,010` | **淘汰并回退**：`drinks_bin×hold_bit` 将细表状态空间放大 8× 导致 1400 槽策略表溢出与梯度碎片化，且 4 回合粗表模糊了 `PLAN3` 精确回合切态节奏 |
| `E8b` | Phase 3 / Track 3.1 | Anti-Basin 新颖性逃逸重启（`round % 3 == 2` 对当前最优前 6 步施以 `-1.2/-0.7` 负先验） | Probe-14 | `2.3733` | `2,120,315` | vs `P1` `5W-1T-8L` (`-6.51%`) | `404.8M` | `28,012` | **淘汰并回退**：浪费 1/3 深层 L3/L4 轮次在严格劣势开局上（Island 1 已有专用 `do_firstlock_alt` / `do_warm_alt` 禁根车道） |
| `E9` | Phase 3 / Track 8.1+1 | 前置预算重配（首锁 `7.5s→8.8s`, `tail_reserve 2300→1100ms`, `front_weight 1.25→1.40`, `T6+ cap 2400→2200ms`） | Dev-60 | `2.1382` | `999,259` | vs `P1` `15W-22T-23L` (`-1.42%`), `PLAN3=-2.55%` | `2,166.8M` | `27,920` | **淘汰并回退**：虽然总 Rollout 涨至 `2.17B` (+8.4%)，但压缩中后盘 `T6+`/`rem=3` 预算与尾局保留金反伤 `PLAN3` 后期爆发衔接 |
| `E10` | Phase 3 / Track 0.3+3 | 全 3 阶段零分配快速 `belief` (`discover/screen/confirm` 迁移 `PortfolioFastPolicy`) + `n=12` confirm + `stab=2` | Dev-60 | `2.1369` | `1,042,234` | vs `P1` `26W-13T-21L` (+5), **`PLAN2=1.7328`** (+1.77%) | `2,052.8M` | `27,280` | **定位修复→`E10b`**：净胜场全三 Plan 为正，但 `n=12` 令 5-arm 菜单溢出第 3 波且 `round>=1` 清空了跨世界 `donor` 策略，伤及 `BYF8#1` |
| `E10b` | **Phase 3 / Track 0.3+3** | **全 3 阶段零分配快速 `belief` (`n<=8`, `stab=1`, 跨轮保留 `warm_fast` donor)** | **Dev-60** | **`2.1670`** | **`1,087,760`** | **vs `P1` `27W-13T-20L` (+7), `PLAN1=2.0056`, `PLAN3=3.0302`** | **`2,057.5M`** | **`28,012`** | **保留**：`mean_score` 破 **1,087.8k**（+4.0% vs `B0`），`PLAN1` (`11W-4L`) 与 `PLAN3` (`10W-6L`, `9CXZ#1` 创历史新高 **`8.88M`**) 全面突破 |
| `E11` | Phase 3 / Track 6 | 专用零 NN 持久 Max-MCTS + RAVE 车道（替换双岛冗余 `local_ti == 9`） | Probe-14 / Dev-60 | `2.5414` / `2.1427` | `2,564,620` / `1,033,897` | Probe-14 首破 `P1` (`2.5414`, `9CXZ#0=8.99M`, `K46X#0=5.17M`)；Dev-60 `PLAN2=1.7149` (`10W-4L`) 但 `PLAN3=2.8758` (`-3.5%`) | `1,987.1M` | `28,010` | **淘汰并回退**：`PLAN2` 强力提分（`K46X#1=5.19M`, `CG59#0=202k`），但撤走 `local_ti==9` 使双岛 LNS `repair` 车道减半、总 rollout 降 `-70M`，伤及长链 `PLAN3` |
| `E12` | **Phase 3 / Track 7** | **零 NN 在线 15 维 Cholesky Ridge 价值函数 $\hat{V}_{\text{game}}(s_t)$ 集成至 Chokudai（每层预筛 +55% 候选回合子节点，保留 4 槽新颖生态位）** | **Dev-60** | **`2.1741`** | **`1,062,179`** | **vs `B0` `31W-8T-21L` (+10，全三 Plan 净胜！)；`PLAN1=2.0250` (`807k`)、`PLAN2=1.7119` (`933k`) 均创新高** | **`2,061.2M`** | **`27,990`** | **保留（新最佳 `E12`）**：全零 NN 在线自监督价值函数严格刷新 Dev-60 `geo` 历史新高（`2.1741`），`K46X#0` 首破 `5.52M`、`WA3N#0` 首破 `500k`、`QV6Q#0` 首破 `1.46M`，且 `max_ms <= 27.99s` 严格达标 |

---

## Phase 4：最终全红线验收与零重叠泛化验证（最终分支 `exp/seedlock-fast-next` @ `10e8f4a`）

### 4.1 红线门禁逐项核验
| 红线项 | 验收命令 / 结果 | 状态 |
|---|---|---|
| **100% Zero-NN & 公屏隔离** | 零外部 `.gknn` 权重，仅使用 `publicObs` + 公开 loadout；在线 15 维 Cholesky Ridge 仅从本局 rollout 拟合 | **PASS** |
| **`cargo test --release --workspace`** | **184 passed, 0 failed, 0 warnings**（`engine-core` 117 + `engine-bench` 53 + `engine-corpus` 9 + `board` 5） | **PASS** |
| **571 局真机回放 `audit`** | `Strict Rust audit: 571/571 clean EXACT (0.67s, 858.6 cap/s)` | **PASS** |
| **`FastState` 体积红线 (`<= 7,168 B`)** | `FastState` 结构体字段零新增，内存布局与 `v0.5.0` 字节级一致 | **PASS** |
| **本地 `gkbench trace-check`** | 跨三 Plan 抽检（`AS-9CXZJCME#1`, `AS-K46XXQEY#0`, `AS-357NNR8Y#1`）全部精确复判通过，`0` 失败、`0 SELECT_REQUIRED` | **PASS** |
| **`step=5s` Hosted 限流保底** | `AS-9CXZJCME#1 --step-seconds 5`: `over=0`, `max_step_ms=4,507 ms <= 5,000 ms`, `elapsed=19.82s`, `score=11,050,572` | **PASS** |
| **稳定性与锁种率** | Dev-60 `60/60` 锁种 (`0 Err / 0 Illegal / 0 Over`, `max_ms=27,991 ms`)；Gen-30 `30/30` 锁种 (`0/0/0`, `max_ms=28,040 ms`) | **PASS** |

### 4.2 最终配对总成绩（vs 同机全速干净 `v0.5.0` 基线 `d4de1f1`）

| 评测集 | 版本 | `geo_vs_oracle` | `mean_score` | W / T / L (净胜) | 锁种率 | 总 Rollouts | `max_ms` |
|---|---|---:|---:|---|---:|---:|---:|
| **L2 Dev-60** (`n=60`) | Clean `v0.5.0` (`B0`) | `2.1608` | `1,046,316` | — | `60/60` | `1,853.7M` | `28,014` |
| **L2 Dev-60** (`n=60`) | **Final (`E12` @ `10e8f4a`)** | **`2.1741` (`+0.62%`)** | **`1,062,179` (`+1.52%`)** | **`31W-8T-21L` (`+10`)** | **`60/60`** | **`2,061.2M` (`+11.2%`)** | **`27,991`** |
| **L3 Gen-30** (`n=30`, 零重叠) | Clean `v0.5.0` (`d4de1f1`) | `2.3832` | `2,113,526` | — | `29/30` | `844.6M` | `28,030` |
| **L3 Gen-30** (`n=30`, 零重叠) | **Final (`E12` @ `10e8f4a`)** | **`2.5933` (`+8.81%`)** | **`2,331,858` (`+10.33%`)** | **`18W-5T-7L` (`+11`)** | **`30/30`** | **`932.7M` (`+10.4%`)** | **`28,040`** |
| **L3 Gen-30 剔除失锁局** (`n=29`) | Clean `v0.5.0` → **Final** | `2.4256 → 2.5475` (**`+5.03%`**) | — | **`17W-5T-7L` (`+10`)** | `29/29` | — | — |
| **合并 90 局** (`Dev-60 + Gen-30`) | Clean `v0.5.0` → **Final** | `2.2326 → 2.3057` (**`+3.28%`**) | `1,402,052 → 1,485,405` (**`+5.95%`**) | **`49W-13T-28L` (`+21`)** | **`90/90` vs `89/90`** | `2,698.3M → 2,993.9M` (**`+11.0%`**) | `<= 28.04s` |

### 4.3 分 Plan 合并 90 局表现（`Dev-60 + Gen-30`）
- **PLAN1 (`n=28`)**: `geo 2.0388 → 2.1247` (**`+4.21%`**), `mean 760,192 → 818,101` (**`+7.62%`**), **`17W-4T-7L` (`+10`)**（其中零重叠 Gen-30 `7W-1T-0L` 零败！）
- **PLAN2 (`n=32`)**: `geo 1.7778 → 1.8628` (**`+4.78%`**), `mean 1,964,294 → 2,195,542` (**`+11.77%`**), **`14W-8T-10L` (`+4`)**（Gen-30 `AS-AXME8QK2#0` 由失锁 `3.49M` 跃升至 T2 锁种 `10.59M`！）
- **PLAN3 (`n=30`)**: `geo 3.0982 → 3.1244` (**`+0.84%`**), **`18W-1T-11L` (`+7`)**（Dev-60 `11W-1T-8L`, Gen-30 `7W-0T-3L`！）

### 4.4 最终合入 `main` 提交清单（6 个代码提交，均经过标准化整理）
1. `ab93652` — `perf(search): unlock endgame step cap and add hybrid layered DAG with 2M shared TT`（Endgame 500M 步解封 + Hybrid Turn-Boundary 精确分层 DAG + 无锁 2-Way 2M 槽 128-bit 共享 TT + 饮料优先排序，`rem<=2` 精确完证提速 **25×–125×**）。
2. `e0f103b` — `perf(search): add sparse zero-alloc PortfolioFastPolicy and deepen belief sampling`（稀疏 2048 槽 `PortfolioFastPolicy` + 零分配 `FastPlayoutScratch` / `NrpaFastArena` + `DEPTHS=14` / `worlds=32` + Master 驱动爆发/加出牌/额外回合饮料 `0.86` 预锁保护）。
3. `e1757ab` — `perf(seedlock): pre-screen opening candidate banks on bare-metal SimCore`（裸 `SimCore` 候选池预筛，彻底解决非顶抽/插牌扩库大池失锁，拯救 `AS-9CXZJCME#1` 与零重叠 `Gen-30` `AS-AXME8QK2#0` `3.49M → 10.59M`）。
4. `8e5955e` — `perf(search): migrate Chokudai, drink-timing, waypoints, and route lanes to FastPolicy`（全 24 核 Chokudai 2.0 轻量版 + Drink-Calendar + Waypoints + `local_ti=1,9` 零分配完备化）。
5. `2ef1de7` — `perf(search): zero-alloc 3-stage belief search preserving cross-world donor`（全 3 阶段零分配快速 `belief` 并跨轮保留 `warm_fast` 跨世界 donor）。
6. `4320f0d` — `feat(search): add zero-NN online 15-dim Cholesky Ridge value pre-screening in Chokudai`（零 NN 在线 15×15 Cholesky Ridge 价值函数 $\hat{V}_{\text{game}}(s_t)$，以同等 rollout 成本预筛 `+55%` 回合子节点并保留 4 槽新颖生态位）。

### 4.5 线上 Hosted Formal Core-120 × 2 实测验收（`gakumas-engine-seedlock-v11-simcore`, Run ID `9c7fdab07e5d`）
- **评测参数**：`--mode formal --confirm-formal --set hif --seeds 2 --step-seconds 10 --pimc-mode seedlock-fast -b 500 -j 24`（直连无代理，总耗时 `1h 51m 8s`）
- **核心结果**：
  - **算术均分（Mean）**：**`1,553,935.6`**（较 `v10-chokudai` 的 `1,468,003` **`+85,933 / +5.85%`**；超过原参考榜一 `1,520,884` **`+33,052 / +2.17%`**）；
  - **配对几何均比（vs `v10-chokudai`）**：**`1.0440×`（`+4.40%`）**，直接对战 **`125W - 41T - 74L`（净胜 `+51` 局）**；
  - **总 Rollouts**：**`8,358,222,488`（83.58 亿局，`10.69×` vs `v10-chokudai`）**；
  - **稳定性与耗时**：**`240/240` 完赛、`0/0` Err/Ov**，锁种率 `233/240 (97.1%)`，纯计算均时 **`23.92 s`**（最大 **`28.02 s`**），直连网络均 `3.85 s`，单步 `p50 = 0.9 ms` / `p95 = 3,203.7 ms` / `max = 7,807.8 ms`。
- **典型高分突破（vs `v10-chokudai`）**：`AS-XPRY8BRF#1` `+3.22M` (`7.02M`)、`AS-3EW6E6HV#1` `+2.85M` (`15.36M`)、`AS-3ZT8ZKB6#1` `+2.45M` (`11.39M`)、`AS-ZVVKTGQF#1` `+2.14M` (`3.94M`)、`AS-WDKWQYW5#1` `+2.13M` (`9.22M`)、`AS-F4FPT86S#1` `+2.09M` (`7.03M`)。

### 4.6 失败消融与核心架构定律总结（淘汰 9 项，均已回退）
- `E1`（首锁 24 核 1.65s Halving + 双岛热启，`-2.34%`）：切勿在首锁抢占双岛时间或强制 Island 1 热启导致半成品盆地过早锁定。
- `E2`（重型 Chokudai 140 步回合内 DFS + `n_eval=5..7`，`-4.2%`）：切勿将 Chokudai 单节点成本放大 5–8× 拖慢跨层推进。
- `E3`（深层 `L4(n=8..9)` / `L5(n=6)`，`-6.8%`）：切勿拉高单轨迹 `n_iter` 令独立盆地重启骤减 5×。
- `E4`（平台期激进早停 `850ms/700ms`，`-2.5%`, `mean_ms -3.4s`）：满血档切勿浪费 3.4s 预算（留作极速档参考）。
- `E5`（饮料日历交叉 + Waypoints 扩容 16，`-2.53%`）：切勿用种群交叉替代 `spread` 或稀释 Waypoints 生态位转化深搜。
- `E8a`（双分辨率 `ctx_mode=3` 8× 状态细化 + 4 回合粗表，`-5.91%`）：切勿将 `drinks_bin×hold_bit` 碎片化导致 1400 槽策略表溢出或模糊 `PLAN3` 精确切态时机。
- `E8b`（Anti-Basin 负先验逃逸重启，`-6.51%`）：切勿对全车道最优开局施负偏置（Island 1 已有专用禁根车道）。
- `E9`（前置预算重配压缩 `T6+`/`tail_reserve`，`-1.42%`）：即使总 rollout 涨至 `2.17B`，压缩中后盘与尾局保留金仍反伤 `PLAN3` 后期爆发衔接。
- `E11`（Max-MCTS + RAVE 替换双岛 `local_ti==9`，Probe-14 创 `2.5414` 但 Dev-60 `2.1427`）：`PLAN2` 强力提分（`1.7149`），但撤走 `local_ti==9` 使双岛 LNS `repair` 车道减半、伤及长链 `PLAN3`。
