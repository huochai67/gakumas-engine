# `Seedlock-Fast Next` 实验需求文档（基于 `SimCore v0.5.0` 算力跃升）

> **文档用途**：供 `/goal` 长程自主实验会话执行的研发需求书与消融规范。  
> **基线版本**：`v0.5.0`（`SimCore<O, S>` 单内核统一，24T 纯 Rollout `20.62M act/s`、GNRPA `20.14M act/s`、16T 尾局 Exact DFS `12.70M nodes/s`，Dev-60 `seedlock-fast` 吞吐较旧引擎提升 **~8.6×**，`geo_vs_oracle = 2.1340` / Mean `~1,038.9k`）。  
> **核心前提**：底层引擎已经完成跨代加速，但 `seedlock-fast` 上层求解器（`route.rs` / `chokudai.rs` / `endgame.rs` / `waypoints.rs` / `drink_timing.rs` / `belief.rs` / `seedlock.rs`）的算法结构、搜索深度与硬上限几乎仍停留在旧引擎时代。本次实验的目标是**彻底释放 8.6×（乃至 15×+）算力红利，大胆探索在旧引擎上算不动的新搜索范式，将 `seedlock-fast` 推向下一个数量级**。

---

## 一、不可逾越的硬性红线（Guardrails）

所有实验无论多大胆，最终合入分支前必须 100% 满足以下全部红线：

1. **公平性与赛道合规（`set=hif, kind=template, sees=seed`）**
   - 严格仅消费公开观测（`publicObs`）与公开出战配置，禁止读取裁判私有种子、题目 ID 查表作弊或外部代码。
   - 保持 **100% Zero-NN**（不加载任何外部预训练 `.gknn` 权重文件；允许局内零外挂的在线统计/在线轻量回归）。
2. **严格算力与延迟契约**
   - 单局纯算法计算上限保持 **`<= 28.0s`**（Hosted `step=10s` 下 `0` 超时；保留 `step=5s` 自适应夹紧）。
   - 全量测试集 **`0` Err / `0` Illegal / `0` Over**，锁种率不低于基线（Dev-60 须保持 **`60/60`**）。
   - `FastState` L1 体积静态护栏不可破坏（`size_of::<FastState>() <= 7,168 B`）；如新增搜索辅助状态，放在搜索侧结构体而非污染 `FastState`。
3. **规则零污染与全量回归**
   - 严禁修改任何游戏规则语义；每次保留改动前必须通过：
     - `cargo test --release --workspace`（0 failures, 0 warnings）
     - `.\target\release\gakumas.exe audit data\review-compact.gkc -m data\master.gkmp -j 24`（`571/571 clean EXACT`）或现有 review 语料审计
     - 本地 `trace-check`（0 失败、0 `SELECT_REQUIRED`）
4. **严格消融纪律（避免盲目堆砌）**
   - **单一变量验证**：每个实验独立立项、记录精确基线与实验组配对对比（同 `(id, slot, seed)`）；
   - **达标才留，不及预期果断回退**：不得因为“想法很酷”保留掉分或增加方差的改动；所有尝试（包括失败实验与失败原因）均须记录到实验日志（可另建 `docs/notes/seedlock-fast-next-log.md` 或附在工作分支报告中）。

---

## 二、评测基准与北极星目标（North Star）

### 2.1 三级评测漏斗（快筛 → 全量 → 高分压力）

| 漏斗层级 | 题目集与命令 | 用途 | 耗时 |
|---|---|---|---|
| **L1 快速探针** | 从 `bench/dev60.json` 抽取的高分/难题子集（建议构建 12–16 局临时 JSON，重点覆盖 `PLAN3` 指针/全力与高分 `review` 局） | 单项灵感快速试错与超参初筛 | ~4–6 分钟 |
| **L2 标准回归（主裁判）** | `bench/dev60.json`（60 局全量，`--mode seedlock-fast -b 500 -j 24`，对照 `data/bench/oracle-core.jsonl`） | 决定每项改动「留 or 退」的最终准绳 | ~25 分钟 |
| **L3 泛化压力集（防过拟合）** | 从 `data/bench/hif-problems.json` 抽取与 `dev60.json` **零重叠**的 24–40 局（覆盖 `stance`/`review`/`full_power`/`aggressive`/`lesson_buff`/`parameter_buff`） | 阶段性防过拟合验证（仅对阶段里程碑跑） | ~12–18 分钟 |

标准主评测命令：

```powershell
# 1. 基线采集（请先在干净 HEAD 上跑一次并锁定 baseline jsonl！）
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode seedlock-fast -b 500 -j 24 --oracle data\bench\oracle-core.jsonl -o data\bench\exp-baseline-v050.jsonl

# 2. 候选版本对比（配合 compare 与 trace-check）
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode seedlock-fast -b 500 -j 24 --oracle data\bench\oracle-core.jsonl -o data\bench\exp-cand.jsonl
.\target\release\gakumas.exe gkbench compare data\bench\exp-cand.jsonl --baseline data\bench\exp-baseline-v050.jsonl --oracle data\bench\oracle-core.jsonl
```

### 2.2 量化目标

| 指标 | `v0.5.0` 基线 | 保底目标（Pass） | 冲刺目标（Stretch） |
|---|---:|---:|---:|
| **Dev-60 `geo_vs_oracle`** | `2.1340` | **`>= 2.20` (`+3.1%`)** | **`>= 2.26+` (`+6.0%+`)** |
| **Dev-60 算术均分（Mean）** | `~1,038,900` | **`>= 1,090,000` (`+5%`)** | **`>= 1,140,000+` (`+10%+`)** |
| **配对胜率 vs `v0.5.0`** | — | 净胜 `>= +12` 局，无百万级崩盘退化 | 净胜 `>= +20` 局，三大 Plan 全面正收益 |
| **尾局 `proven_optimal` 率** | 基线实测记录 | 显著提升（`rem == 2/3` 完证率翻倍） | 部分 `rem == 3/4` 常规完证，反哺前盘时间 |
| **单局纯计算最大耗时** | `<= 28.0s` | 严格 `<= 28.1s` | 严格 `<= 28.1s`，且均时有所下降或算力利用率更高 |

---

## 三、实验路线图：从“解封底座”到“天马行空”

整个实验规划为 **Track 0 – Track 8** 共 9 条路线。`/goal` 代理应**先完成 Track 0 建立超级底座**，再对 Track 1–8 进行大胆探索、交叉组合与严格配对消融。允许代理在实验过程中根据中间诊断数据（如哪些局仍被压制、哪些车道产出最高）**自行发明 Track 9+ 的衍生算法**！

---

### Track 0：地基解封——拆掉旧引擎时代的所有人为锁喉（必做，预期立竿见影）

现有代码中有多处为旧引擎（~2M act/s）设置的低上限，在 `SimCore`（~20M act/s）下已造成严重算力浪费：

- **T0.1 解放精确尾局 DFS 上限与置换表**（`crates/engine-core/src/search/endgame.rs`）
  - 现状：`solve_sim` 硬编码 `cap = 8_000_000`（`endgame.rs:265`），16–24T 下 **~0.5s 就撞上限强退**，哪怕 `slice` 还有 1 秒余量；每线程 `TT_CAP = 262_144`（`endgame.rs:18`）几十毫秒即爆满并停止写入。
  - 需求：
    1. 将 `solve_sim` 的步数硬上限提升至 `>= 200_000_000`（或改为纯 `deadline` 控制，保留单测使用的 `fixed` 步数版）；
    2. 升级 `ExactTt`：扩容至 `1M–4M` 槽位，或改用**固定大小开放寻址/直接映射替换表（Direct-Mapped / 2-Way Replacement TT，永远覆盖更浅/更旧项，零 `HashMap` 膨胀与分配）**；
    3. 探索**跨线程共享无锁/分片 TT**（如 64 个分片或原子打包 `(key_hi ^ val, data)` 的 lock-free table），消除 24 线程之间的重复子树展开。
- **T0.2 零分配裸金属 `FastPolicy` 全面接管 `route.rs` / `search.rs`**
  - 现状：`crates/engine-core/src/sim/gnrpa.rs` 已实现零分配固定槽位 `FastPolicy` + `fast_exp_neg` + 复用 `FastSeq`，但 `search.rs` 的 `playout_portfolio` 与 `nrpa_portfolio_rec` 仍在每局堆分配 `commands` / `PolicySequence`、查询 `HashMap<u64, f32>`、调用标准 `.exp()`，且 `search.rs:1272` 存在 `round >= 128` 截断。
  - 需求：
    1. 将零分配开放寻址 `FastPolicy`（按需支持 2048/4096 槽位防溢出）、`fast_exp_neg` 与线程本地复用 `commands`/`seq` 缓冲区引入 `playout_portfolio` 及 `nrpa_portfolio_rec`；
    2. 解除 `round >= 128` 提前退场限制（改为纯 `deadline` 控制）；
    3. 压测验证 24T `route::improve_route` 端到端 rollout 吞吐再提升 **1.4×–2.0×**。
- **T0.3 预锁 `belief.rs` 扩容 + 开局扫种直连 `SimCore` + T1 饮料分级精修**
  - 现状：`belief.rs:63` 硬编码 `DEPTHS = 10`（最多 512 rollout，现 20ms 即跑完空转）；`policy.rs:1488` 最多采样 24 世界；`seedlock.rs:1725` 的 `replay_public_checked_into` 仍跑在带 `WireOverlay` 的 `Engine` 门面上。
  - 需求：
    1. 将 `belief.rs` 的 `DEPTHS` 放宽至 `13–14`（支持到 4,096–8,192 trials），并将采样世界数扩展至 `32–64`，让 1,000ms 预锁窗口吃满算力；
    2. 落地 `seedlock-fast-v10.md` 已定位的 T1 `belief_confirm_mult` 精修（区分有限回合增伤/加出牌爆发饮料 vs 适合早盘的 `ExamCardCreateSearch` 生成牌饮料）；
    3. 将 `seedlock.rs` 全池扫种验证热路径迁至裸 `SimCore`，大幅压缩百万级候选池锁种耗时。

---

### Track 1：首锁核武器——全局多阶段并行 Halving（Macro-Turn 全根防坍塌）

**针对痛点**：首锁 7.5s 是全场杠杆最高的节点，但目前仅在 Island 1 的 2 条线程上做简陋 Sequential Halving，其余 22 核极易集体坍塌到随机 rollout 均值虚高的 1–2 个根动作上（导致百万分级别的盆地错失）。

**大胆方案**：
- 利用 `SimCore` 单核 200ms 即可跑 **5,000–10,000 次 rollout** 的能力，把首锁 7.5s 改造成 **24 核全员协同的 3 阶段锦标赛**：
  - **Stage 1（前 ~1.5s，广度无死角扫描）**：
    - 不仅限于 1 步根动作，可实验**展开到第 1 回合全部去重 Macro-Turn 结局**（或全部去重合法根 × `{无偏, 延迟饮料}` 两种策略先验）；
    - 24 核均匀平铺到所有候选分支，每支跑独立深层 L2/L3 FastPolicy NRPA；
    - 关键创新：**按“峰值分 + 上分位分”而非均值排名**，保护高方差、高上限的蓄力/爆发开局！
  - **Stage 2（中间 ~2.5s，Top-K 深度对决）**：
    - 淘汰下位分支，保留 **Top-3 异质候选**（强制保证至少包含 1 个「未喝爆发饮料」或「异根」分支），每个分支分配 8 核混合车道（L3 + LNS + 日历 + Chokudai）；
  - **Stage 3（最后 ~3.5s，终极双岛精修）**：
    - 晋级 Top-2 正交盆地（冠军主线 vs 最强异根/延迟饮料线），24 核（12+12）进入极限精修（L4 + 深度 LNS + Path Relinking）。
- 同样机制可做轻量化版本应用于 **早中盘高杠杆换回合节点**（如 `turn <= 5` 且仍持有 `>= 2` 瓶饮料时，前 400ms 先做全根快速海选再进精修）。

---

### Track 2：状态图 2.0——全核协同 Macro-Turn DAG + MAP-Elites Beam-Chokudai

**针对痛点**：旧版 `chokudai.rs` 受限于旧引擎算力，每层上限仅 256 节点、`n_eval = 2`（高方差随机定价）、且回合内仅展开 1–2 步后用贪心策略凑合结束，导致它只是个“添头车道”。

**大胆方案**：把状态图求解器升级成与 NRPA 分庭抗礼的**第二主力范式**：
1. **回合内完备微型展开（Exact Intra-Turn Macro-Action Generator）**
   - 单回合内一般只出 1–4 张牌 + 0–2 瓶饮料。用微型有界 DFS（如每节点最多展开 120–300 步）配合 `macro_dag_key` 自动合并同回合内的换序等价路径，**一次性枚举出该回合所有非支配的“回合末状态”**！
   - 彻底解决“必须先喝过牌饮料 → 再切换姿态 → 再打出特定连携牌”这种随机 rollout 极难碰巧抽中的回合内精密配合。
2. **高信噪比节点定价（Mini-NRPA + Exact-Tail Pricing）**
   - 每个回合末新状态不再只用 `n_eval = 2` 次随机模拟，而是调用零分配 `FastPolicy` 跑 **mini-L1/L2 NRPA（24–64 次 rollout，耗时仅 ~1–2ms）**，或复用跨层自适应 continuation policy 跑 8–16 次带不同温度/饮料偏置的评估；
   - 一旦推进到 `rem <= 1`（或小分支 `rem == 2`），直接调用 `endgame::fixed_before_sim`（放宽步数到 `10k–30k`）给出**确定性精确收官分**！
3. **高分辨率 MAP-Elites + 资源支配剪枝（Dominance Pruning）**
   - 将 `MAX_NODES_PER_LAYER` 扩至 `1024–4096`，`NICHE_CAP` 扩至 `4–8`；
   - 行为分桶细化为：`(剩余饮料掩码, 姿态/FPP 或 核心Buff档位, 关键牌在Hold/牌库相位, 体力档位)`，保证“憋饮料流”“早铺垫流”“连携保底流”各占山头互不挤兑；
   - **前沿并行推进**：尝试给状态图分配 **4–6 核共享/分片推进同一张全对局 DAG**（生产者-消费者并行展开与定价），并把图上发现的高分前缀实时喂给 LNS/Waypoints 车道精修。

---

### Track 3：超越标准 NRPA——Beam-NRPA、分层双分辨率策略与真·深层 L4/L5

**针对痛点**：标准 NRPA 每层只向唯一 `best` 做 `adapt`，且旧版 `L4(n=5, stab=3)`（1,875 局）在 `SimCore` 上仅需 **~50–70ms**，实际上退化成了浅层高频重启，没有把多出来的 8.6× 算力转化为真正的递归深度与抗早熟能力。

**大胆方案**：
1. **Beam-NRPA（行为异质多精英递归退火）**
   - 在 Level 2 / Level 3 / Level 4 递归层，不再只保存 1 条 `best`，而是维护一个 **Beam（`B = 2..4`）的精英集合**，要求入选 Beam 的路线在行为指纹（如喝饮料回合向量、关键回合姿态）上互不相同（或在分数极接近时保留多样性）；
   - 每轮递归从 Beam 中轮询/锦标赛选择精英对应的策略继续下探，彻底治愈 NRPA 的早熟坍塌！
2. **Hierarchical Dual-Resolution Policy（粗细双表叠加采样）**
   - 每次采样与 `adapt` 同时读写两张轻量 `FastPolicy` 表：
     $$w(s, a) = w_{\text{coarse}}(\text{phase}, \text{stance}, a) + w_{\text{fine}}(\text{turn}, \text{stance}, \text{play\_count}, \text{drink\_mask}, a)$$
   - `SimCore` 每回合单核能跑数万次 rollout，足以撑起包含 `drink_mask` / `hold_nonempty` 的超精细上下文，而粗表保证冷启动阶段仍能极速跨回合泛化。
3. **重标定递归深度（Deep L4 / L5）+ 熵正则 / 温度退火**
   - 重新标定深度车道：实验 `L4(n_iter=8..10, stab=3)` 与首锁专用的 **`L5(n_iter=4..5, stab=2)`**；
   - 在 `adapt` 引入轻微权重衰减（L2 decay，如每次更新乘以 `0.985`）或动态温度调度（早轮高温探索 `T=1.25`，尾轮低温榨取 `T=0.75`），防止策略 logits 过早锁死在 `±12`。

---

### Track 4：精确求解 2.0——向 4–5 回合精确证明冲锋 + Turn-Boundary Exact DP + 中盘 Exact-Tail Hybrid

**针对痛点**：尾局是最容易丢失几十万分细节（换序、保留牌、最后两回合饮料卡点）的区域；且一旦提前 1–2 个回合完成 `proven_optimal`，后面所有步 `0ms` 满分收官，省下的 2–4 秒可以全部反哺前盘！

**大胆方案**：
1. **Exact DFS 强力加速（100% 声音无损剪枝）**
   - **同回合可交换纯增益饮料强制升序剪枝**：同一回合内连续喝纯数值/状态增益类饮料（不抽牌、不洗牌、不改变手牌）时，若满足可交换条件，强制按槽位升序消费，直接把 $k!$ 分支砍成 $1$！
   - **轻量动作排序（Move Ordering）**：优先展开高预期收益动作（如主动爆发牌、低耗过牌），快速抬高下界并提升 TT 命中效率；
   - 尝试向 **`rem == 4`（最后 5 回合）** 发射有界精确探针（特别是手牌数小 / 剩余饮料少时）。
2. **Turn-Boundary Exact Layered DAG（末 3–4 回合分层精确动态规划）**
   - 彻底跳出 DFS 思维！对于最后 3–4 回合，采用 **回合分层 BFS + 128-bit `exact_tt_key` 精确合并**：
     - 第 $t$ 层所有存活的唯一状态，在 24 核上并行做回合内展开，生成第 $t+1$ 层的回合初状态；
     - 用并发/分片哈希表按 `exact_tt_key` 对第 $t+1$ 层状态做精确去重（仅保留同 key 下得分最高的路径前缀）；
     - 在多过牌、多出牌、多饮料的 `stance`/`review` 尾局中，同一回合末状态往往有成千上万条等价换序路径，分层 Exact DAG 可实现**指数级状态压缩**，攻克纯 DFS 永远搜不完的 4 回合残局！（可设安全节点上限如每层 `500k` 节点，超限无缝退回 Beam/DFS。）
3. **Exact-Tail Hybrid（精确尾局嵌套进中盘搜索）**
   - 在 `Discrepancies::restart`、`waypoints.rs` 和 `Chokudai` 的 rollout/修线过程中，只要状态推进到 `rem <= 1`（或手牌+饮料少时的 `rem == 2`），直接调用毫秒级 `endgame::fixed_before_sim` 替代随机 rollout 收官！
   - 效果：中盘决策不再被“前 8 回合打得天衣无缝，结果最后 2 回合随机 rollout 乱打掉了一半分数”的尾局噪声误杀！

---

### Track 5：天马行空 · 跨盆地基因重组（Global Memetic Pool & Multi-Cut Path Relinking）

**针对痛点**：目前 Island 0 和 Island 1 彻底老死不相往来，且 `waypoints.rs` 仅维护每线程 8 个 Setup、固定在单个 `cut_turn` 切一刀。很多超级高分路线其实是“盆地 A 的前期铺垫 + 盆地 B 的中后期爆发方式”的组合体。

**大胆方案**：
1. **全局行为多样性基因池（Cross-Island Behavioral Archive）**
   - 在 `improve_lanes` 中建立一个跨线程共享的轻量级 `Archive`（容量 32–64 条完整已验证 `Guide`），按行为特征 `(饮料使用回合向量, 关键回合姿态序列, 首动作)` 分桶，只保留每个行为生态位的最高分冠军。
2. **Multi-Cut Path Relinking（多切点基因杂交车道）**
   - 专门分出 2 条工作线程做 **路线杂交专家**：
     - 随机抽取两个不同生态位的高分父本 $A$（前段强）和 $B$（后段强）；
     - 选取切点回合 $t \in [2, T-2]$，从 $A$ 在回合 $t$ 的精确状态出发，注入 $B$ 在回合 $[t, T]$ 的粗+细 `Policy` 先验，再叠加 20–50ms 的窗口 LNS / L2 FastPolicy NRPA 进行“缝合手术”；
     - 一旦杂交产出超越双亲的超级后代，立即反哺给主岛与 Archive！
3. **种群式饮料日历进化器（Evolutionary Drink Calendar 2.0）**
   - 升级 `drink_timing.rs`：不再是单线程盲猜一份日历跑完扔掉，而是维护一个 **24–32 份饮料排期（每瓶饮料精确到目标回合 + 捆绑爆发标记）的进化种群**，用 `SimCore` 高速 mini-L2 NRPA 评估每份日历的真实上限，进行锦标赛选择、两日历交叉（Crossover）与局部平移变异（`t ± 1`），系统性找到最优多瓶饮料叠加爆发窗！

---

### Track 6：天马行空 · 单人确定性 DAG-MCTS（Zero-NN SP-MCTS + Max-Backup + RAVE）

**针对痛点**：旧引擎 `v7` 试过 `sp_mcts` 被淘汰，核心原因是当时每秒 rollout 太少导致树太浅、叶节点估计方差大。但在 `SimCore` 20M+ act/s 和 2.72 KiB 活跃状态拷贝下，**单人极值组合优化 MCTS（SP-MCTS / Max-MCTS）** 值得重新验证！

**大胆方案**：
- 在 24 核中辟出 2–4 条专用异构车道（或作为独立实验模式对比），实现 **Macro-Turn DAG-MCTS**：
  - **节点粒度**：以“回合边界状态”或单步动作为节点，按 `macro_dag_key` 自动合并为 DAG；
  - **单人组合优化专用公式（区别于双人胜率 UCT）**：
    - 回传值采用 **极值与高分位混合（Max-Backup + Soft-Max / Power-Mean）**，因为这是确定性单人寻优，目标是找最高分轨迹而不是最高平均分！
    - 探索项采用 **SP-UCT（带方差项 $D$）+ AMAF/RAVE**，并允许对已证明完结的子树打 `solved` 标记永久剪枝；
  - **叶节点评估**：用 1 次带自适应 `FastPolicy` 的 rollout + 轻量局部爬山（或 mini-L1 4–8 次 rollout）替代纯随机 rollout，极大降低叶节点方差；
  - **多线程协作**：采用 Root Parallelization 或带 Virtual Loss 的 Tree Parallelization，并与 NRPA/LNS 共享最优路线。

---

### Track 7：天马行空 · 零外挂“本局专属”在线自举价值函数（Online In-Game Value Distillation）

**核心脑洞**：严格遵守 **Zero-NN（0 外部权重文件）**，但既然 `SimCore` 在首锁前 0.5 秒就能在同一把确定性考试里跑出 **25 万+ 条真实完整轨迹**，每条轨迹上的每个回合末状态 $s_t$ 及其最终得分 $R$ 都是**针对本局牌库、本局发牌顺序、本局遗物和本局审查基准的 100% 精准训练数据**！

**大胆方案**：
- **极速在线特征提取（零堆分配，16–24 维手工数值特征）**：
  - 如：`turn_progress`, `score_norm`, `review`, `concentration`, `enthusiastic`, `param_buff_turns`, `fpp`, `stance_onehot`, `drinks_left_by_role`, `stamina_ratio`, `hand_active_cnt`, `hold_cnt`, `remaining_permil_sum` 等；
- **微秒级在线岭回归 / 加权线性回归（Online Ridge Regression via Cholesky on 20×20 matrix）**：
  - 首锁前 400ms 顺手收集搜索线程产生的 `(phi(s_t), log(final_score))` 样本（侧重高分分位样本加权，拟合“上界潜力”而非平庸均值！）；
  - 求解一个 $20 \times 20$ 线性方程组只需 **< 0.1 ms**！得到一个**本局专属的瞬时潜力估值函数 $\hat{V}_{\text{game}}(s_t)$**（单次推理 **~20 ns**，比一次 rollout 快 **1000 倍**！）；
- **三大赋能场景**：
  1. **给 Chokudai / Beam Search 做预筛（Pre-Scoring）**：每回合展开出上百个 Macro-Turn 子节点时，先用 $\hat{V}_{\text{game}}(s)$ 在微秒内筛选 Top-K 潜力节点，再把宝贵的 rollout 定价集中到最有希望的节点上；
  2. **给 Exact DFS 做强力 Move Ordering**；
  3. **给 LNS / Waypoints 挑选高潜力重搜切点**。

---

### Track 8：智能算力经济学——平台期早停、预算滚存与高杠杆动态加时

**针对痛点**：在 `SimCore` 8.6× 算力下，大量普通局在前 300–600ms 就已经完全收敛，后面 2 秒几乎零增益；而真正决定总分天花板的超高分 `stance`/`review` 局在首锁和关键中盘回合依然渴望更多算力。

**大胆方案**：
1. **平台期感知早停 + 预算滚存（Plateau Early-Stop & Budget Banking）**
   - 当本回合搜索已超过最小保护时间（如 `>= 350ms`），且双岛 `global_best` 在最近 `>= 400ms`（或连续 `>= 150k` 次 rollout）内无任何提升、且两岛首动作已达成一致时，**触发平台期早停**；
   - 省下来的时间自动留在 `fast_deadline` 的整局 `28,000ms` 预算池中，供后续高杠杆回合动态透支使用！
2. **高杠杆局面动态加时（Leverage-Aware Burst）**
   - 当检测到以下高杠杆信号时，放宽当回合 `burst` 上限（如从 `2.4s/3.2s` 临时上浮至 `4.5s–5.5s`，仍严守单步 `step_cap_ms` 与整局 `28s`）：
     - 双岛当前冠军得分差距很大或首动作激烈分歧；
     - 当前回合处于「手握 ≥2 瓶爆发饮料且临近高倍率回合 / FullPower 临界点」；
     - 上一回合刚出现重大路线反转（`new_score > old_score * 1.05`），说明刚踏入新盆地，值得趁热打铁深挖！
3. **（可选探索）双档性能画像报告**
   - 在最终总结报告中，顺便给出最终胜出算法在 **满血档（28s）** 与 **极速档（如 12s / 15s）** 下的 Dev-60 表现，评估是否能做到“用一半时间反超 `v0.5.0`”。

---

## 四、推荐给 `/goal` 会话的自主执行节奏

为保证高命中率与可复现性，建议 `/goal` 按以下阶段推进（可在过程中根据实测数据动态调整优先级）：

1. **Phase 0：锁定黄金基线与快速探针集（预计 30 分钟）**
   - 确认工作区干净、编译 `--release`、跑通单测与 `audit`；
   - 在干净基线上跑一次 `bench/dev60.json` 保存 `exp-baseline-v050.jsonl`，并分析得分分布、各 Plan 均分、尾局 `proven_optimal` 比例、哪些局落后 Oracle 或仍有巨大潜能；
   - 抽出 12–16 局代表性难题建立临时 `fast-probe.json`（用于 5 分钟快速筛查灵感）。
2. **Phase 1：Track 0 地基解封（逐项消融，预计 2–3 小时）**
   - 依次实现并验证 `T0.1`（Endgame 解放 + TT 升级）、`T0.2`（`FastPolicy` 零分配接管 `route.rs`）、`T0.3`（`belief.rs` 扩容 + 饮料分级 + `SimCore` 扫种）；
   - 在 `Dev-60` 上确立新的 **Phase 1 强化基线**。
3. **Phase 2：主力算法突破——Track 1（首锁并行 Halving）+ Track 2（Chokudai 2.0）+ Track 4（Exact 2.0 / Exact-Tail / Layered Exact DAG）**
   - 每个 Track 先在 `fast-probe` 快筛参数与可行性，有效立即上 `Dev-60` 严格配对验收；
   - 重点观察高分 `PLAN3`（指针/全力）与 `review` 局是否出现百万级突破。
4. **Phase 3：天马行空与异构融合——Track 3（Beam-NRPA / 双表）+ Track 5（基因重组 Path Relinking）+ Track 6（DAG-MCTS）+ Track 7（在线自举价值函数）+ Track 8（预算滚存早停）**
   - 大胆原型化、快速验证、冷酷淘汰：任何在 `fast-probe` 无明确收益的原型不恋战，立刻记录原因并切换下一个方向；
   - 将所有通过 `Dev-60` 检验的胜出模块进行**车道配比联合调优**（24 核最优组合）。
5. **Phase 4：终极验收与防过拟合验证**
   - 在 **L2 `Dev-60`（60 局）** + **L3 零重叠泛化压力集（24–40 局）** 上双盲验证最终候选版本；
   - 跑通全量验收门禁：`cargo test --release --workspace`（0 warnings）、`audit` 100% EXACT、`trace-check` 0 失败、`FastState <= 7,168 B`、`0 Err / 0 Illegal / 0 Over`、`max <= 28.1s`；
   - 产出完整实验报告（含逐项消融表、淘汰实验复盘、各机制分项提升、与 `v0.5.0` 的配对胜负表）。

---

## 五、给 `/goal` 代理的特别提示

- **善用数据说话**：每次大改动前先打诊断日志（例如统计各车道 `publish` 胜出次数、`endgame` 完证率与平均耗时、首锁各根得分分布、Chokudai 实际推进到第几层、平台期占比），**用 Profiling 发现真正瓶颈，而不是盲猜**。
- **注意多线程缓存与锁争用**：24 核下任何共享哈希表/全局 `Mutex` 都可能引发缓存行乒乓（回顾 `v8.1` 的教训）；共享结构务必低频同步（如仅在发现新纪录或回合边界同步）或使用无锁/分片设计。
- **大胆假设，小心求证**：允许在同一套 24 核框架里做极其大胆的异构组合（例如：首锁先做全根并行 Halving → 切入“正交双岛 + Beam-NRPA + Macro-Turn Chokudai 2.0 + Path Relinking 杂交池 + 在线自举价值预筛 + 末 3–4 回合 Layered Exact DAG”），最终一切以 **Dev-60 + 泛化集的配对 `geo_vs_oracle` 与零超时稳定性** 为唯一裁判！
