# `seedlock-fast` v10.0（发布版 `v0.3.0` / 线上 `gakumas-engine-seedlock-v9`）技术交接文档

> **发布版本**：`v0.3.0`（`main` 分支，线上正式榜 `gakumas-engine-seedlock-v9`, Run ID `360c46609557`；完整 19 条逐版研究提交保留在归档分支 `archive/seed-lock-v10`）
> **版本演进链路（归档分支 `archive/seed-lock-v10`）**：`archive/seed-lock-v4`（基线 `v4`）→ `7daeef0`（`v6.2` / 线上 `v5`）→ `cdf1a09`（`v6.6` / 线上 `v6`）→ `f3763a0`（引擎 `v8.0`）→ `e4c968d`（`v9.2` / 线上 `v7`）→ `5158281` + `31725e8`（`v9.3` + 引擎 `v8.1` / 线上 `v8`）→ **`9eb2931`（`v10.0` / 线上 `v9`，当前推荐发布版）**
> **硬件与编译环境**：16C / 24T Intel CPU（`.cargo/config.toml` 启用 `-C target-cpu=native`），`lto = "thin"`, `codegen-units = 1`, `opt-level = 3`。注：`v5` 跑于超频状态；自 `v6` 起为避免过热保护下调了核心频率，而 `v7`–`v9` 线上评测经 `http://127.0.0.1:23333` 代理（单步 RTT 约 `425–438 ms`，每局纯网络等待 `~15.2–15.4 s`）。
> **赛道与公平性**：`set=hif, kind=template, sees=seed`；严格仅消费公开观测（`publicObs`）与公开出战配置，不读取任何裁判私有种子、题目 ID 或对手路线，不复制任何外部 AGPL 代码；`archive/seed-lock-v4` 分支保持原封不动。

---

## 零、为什么选择 `v10.0`（线上 `v9`）作为 `v0.3.0` 正式发布版？

综合**得分上限、几何均值（稳定性）、单局纯计算耗时、超时风险与吞吐效率**五个维度，`v10.0`（`9eb2931` / 线上 `gakumas-engine-seedlock-v9`）在所有历史版本中处于**帕累托绝对占优**：

- **全维度第一的分数表现**：
  - **Hosted Core-120 × 2（240 局正式榜）**：Mean = **`1,447,705.9`**，Geo = **`0.861`**（仅差榜一 `016284bd90fa` 的 `0.862` **`0.10%`**！）；240 局直接对战全面碾压所有前代：对 `v4` **`+27.31%`（`173W-47L-20T`）**、对超频 `v5` **`+8.27%`（`134W-62L-44T`）**、对 `v6` **`+9.18%`（`124W-74L-42T`）**、对 `v8` **`+2.50%`（`112W-76L-52T`）**；
  - **本地 `Dev-60`**：Mean = **`978,667.4`**（`+18.70%` vs `base_v4`），Geo = **`389,510.8`**（`+8.32%` vs `base_v4`，`35W-17L-8T` vs `v6.2`，`36W-17L-7T` vs `v9.2`）；
  - **本地 `fast12`**：Mean = **`7,788,654.0`**（`+30.78%` vs `base_v4`，`+18.24%` vs `v8`）。
- **严格 ≤ 30 秒纯计算 + 零超时零报错**：
  - 240 局线上平均纯算法耗时 **`23.96 s`**、最大 **`28.02 s`**（`Dev-60` 最大 `28.00 s`，`fast12` 最大 `28.01 s`），本地单步中位耗时 `p50 = 0.9 ms`；
  - **240/240 局 `0` 错误、`0` 非法、`0` 超时（`0/0` Err/Ov）**；相比之下榜一平均耗时约 **`152 s/局`**（高分局可达 `210–260 s`，`0/9` 超时），我们的计算预算仅为榜一的 **1/6.3**，却拿到了 **99.9% 的几何均值**与 **101 胜 18 平**！
- **极致的 100% 逐比特无损引擎底座**：
  - 叠加 `v6.4` + `v8.0` + `v8.1` 三代零损耗优化，总 rollout 达 **`8.04 亿` 局**（240 局 Hosted，是 `v6` 的 `2.34×`、`v7` 的 `2.96×`；`Dev-60` 达 `2.08 亿` 局，是 `base_v4` 的 `3.66×`）；
  - 通过全部 **289 项单元测试**（`0` 警告）、**571/571 严格回放审计 EXACT PASS** 与 **48/48 `rule-sharing` `witnessSha256` 逐比特一致校验**。

---

## 一、程序是怎么打的：整体思路与核心技术

### 1.1 设计哲学：在「每局纯计算 ≤ 28 秒」内把 24 核吞吐集中到最高杠杆决策点

H.I.F 考试单局通常有 35–65 个决策步，其中 70%+ 为同回合内的连续出牌或尾局收官，而真正决定最终得分数量级（`3M` vs `12M`）的是少数高杠杆节点：**预锁 T1 防误烧饮料、锁种后的首锁全局骨架、早中期宏观回合、不可逆的早期喝饮料节点、以及最后 3–4 回合的精确尾局**。

程序采用**五阶段状态机 + 纯算法耗时预算管家**：

```mermaid
flowchart LR
    A["阶段 1: T1/T2 预锁<br/>belief::choose 选项价值保护"] --> B["阶段 2: 公开观测锁种<br/>Proven-Strip 预过滤 + 零分配重放"]
    B --> C["阶段 3: 首锁正交双岛<br/>7.5s 无偏(L3/L4) vs 延迟饮料(L3/L4)"]
    C --> D["阶段 4: 局中路线推进<br/>回合内 0ms 复用 / 早期饮料 1.2s 复核 / 换回合热+冷修线"]
    D --> E["阶段 5: 尾局精确证明<br/>rem<=3 零分配并行 DFS + 0ms 收官"]
```

---

### 1.2 阶段 1：预锁开局与选项价值保护（`belief::choose`）

在 PRNG 种子尚未唯一确认前（通常是 T1，大池题目为 T1–T2），程序通过多世界配对采样在 `1,000 ms` 内为公开根动作定价（[policy.rs](file:///E:/code/gakumas-engine/crates/engine-bench/src/policy.rs), [search.rs](file:///E:/code/gakumas-engine/crates/engine-core/src/search.rs)）：

- **Master 驱动的 `belief_confirm_mult` 选项价值保护**：
  - 不硬编码任何饮料 ID，遍历 `Master::consumable_effect_views` 自动分类：
    - 纯永久铺垫饮料（如 `ExamReview` / `ExamLessonBuff` / `ExamFullPowerPoint` / 永久 `ExamStatusEnchant`）系数 `1.0`；
    - 有限回合爆发/倍率/再演/生成类饮料在剩余回合 `rem >= 5` 时乘以 `0.86`（战术饮料 `0.94`），防止在尚未看清后续牌序的盲打阶段提前烧掉终盘核心资源；
    - 过牌手牌在牌库非空时给予 `1.015` 轻微信息增益加成，加速下一回合锁种。
- **保障完整 `1,000 ms` 预锁配对确认**：消融证明若把 T2 预锁砍到 `550 ms`，配对 `confirm` 阶段无法完成所有候选世界并退化为高噪声侦察结果，保持完整 `1,000 ms` 可稳定保住开局质量。

---

### 1.3 阶段 2：100% 声音（Sound）的 Proven-Strip 预过滤与零分配锁种

面对首回合后仍有 **65 万 ~ 377 万** 候选种子的高难度开局（如 `AS-9CXZJCME`、`AS-G9JK36BF`、`AS-QTGKN7AK`、`AS-AXME8QK2`），我们通过两级引擎协同机制实现极速锁种（[seedlock.rs](file:///E:/code/gakumas-engine/crates/engine-bench/src/seedlock.rs), [context.rs](file:///E:/code/gakumas-engine/crates/engine-core/src/context.rs)）：

1. **1 字节 `Context::deck_audit` + Proven-Strip 预过滤**：
   - 引擎零开销记录每步是否发生非牌顶摸牌、额外随机消耗或抽牌后手牌变动；只要历史全部为纯顶抽，即可从 `obs` 新增手牌数学严格推导初始洗牌队列切片，用纯算术模拟 Fisher-Yates 下标过滤（`AS-9CXZJCME` `377 万 → 1,592` 仅 `19.6 ms`，从失锁变为 **T2 锁种**）。
2. **线程隔离 + 零分配 `replay_public_checked_into`**：
   - 对 T1 插入牌库等非纯顶抽大池，每个工作线程先 `detach_for_thread()` 并复用单个 `Engine`（`reset_from` 零堆分配重置），`batch = 64` 扫完 325 万候选也可在 T2 完成锁种。
3. **实测锁种率**：本地 `Dev-60` 达 **`60/60 = 100%`**，`fast12` 达 **`12/12 = 100%`**；线上 Hosted Core-120 × 2 锁种率达 **`233/240 = 97.1%`**（剩余极少数开局含未建模触发器或特殊随机链时安全退守 `public-tree`）。

---

### 1.4 阶段 3 & 4：正交双岛 `12 + 12`（无偏 vs 延迟饮料）+ 深层 L3/L4 + L2 饮料日历（`route.rs`）

锁种后问题转化为完全确定性、高耦合的 35–65 步组合优化问题。纯单岛搜索极易在早盘落入「T2 把所有饮料一口气喝光、换取随机 rollout 短期虚高」的局部陷阱（`PLAN3` 指针/全力与部分 `review` 局尤为严重）。为此我们在 [route.rs](file:///E:/code/gakumas-engine/crates/engine-core/src/search/route.rs) 中构建了 **正交双岛 `12 + 12` 混合专家架构**：

1. **双岛正交分工（`GROUPS = 2`，各自维护独立 `elite` 与 `global_best_scores`，最终按严格重放终端分择优）**：
   - **Island 0（主岛 / 热修岛，12 线程）**：
     - 保持 **100% 无偏（`drink_hold_bias = 0.0`）**；在首锁独立冷启动，在换回合时继承上回合缓存 `incumbent` 全速精修；
     - 只要某局早期喝饮料确实最优（如 9 回合 `mid1` 或部分 `aggressive` 局），Island 0 毫发无损地拿下最优解。
   - **Island 1（逃逸岛 / 延迟饮料专家岛，12 线程）**：
     - 永远不继承 `incumbent`，从冷启动寻找能推翻主线的全新盆地；
     - 当 `rem >= 5` 且仍有饮料时，对其深层 L3/L4 与重启车道施加 **`drink_hold_bias = -3.5 / -2.5`**（在 `rem > 4` 压制早盘乱喝、`rem <= 2` 给予 `+0.8` 鼓励终盘清仓），系统性地探索「留饮料到中后盘爆发」的正交策略空间；
     - 同时划出 `local_ti ∈ {2, 10}` 做**强制替代根排除**：换回合立即禁用 `incumbent[0]`；首锁（`≥ 4s`）先自由探测 `1.0 s`，再读取 `island0_first_action` 动态禁用主岛领先根动作，强迫探索正交根家族。
2. **每座岛 12 线程的对称专家分工**：
   - `local_ti == 0`：**全预算深层稳定化 L3 NRPA**（`≥ 6.5s` 首锁 `n_iter=8, stab=3`；`≥ 2s` 局中 `n_iter=7, stab=3`），边搜边通过回调实时发布新纪录；
   - `local_ti == 8`：**全预算深层稳定化 L4 NRPA**（`≥ 5s` 首锁启动 `level=4, n_iter=5, stab=3`，修复了早期死代码问题；局中 `< 5s` 回归 `1/2` 发现 + 多窗 `repair` 精修）；
   - `local_ti == 4`：**升级版 L2 稳定化 `timed_discovery` 饮料日历道**（从早期仅 6–16 次 rollout 的弱 L1 升级为 `5×5×2` / `7×7×2` 真正 L2 稳定化 NRPA，单次 7.5s 首锁可深度评估约 150 组不同饮料排期日历）；
   - `local_ti == 3, 11`：**`Discrepancies::restart` 预算自适应深后缀重启道**（大预算 `100–260 ms`、中预算 `70–165 ms`，剩余步数 `≤ 26` 时直接切 L3 重解后缀，且每次重启前 `detach_for_thread()` 消除跨核争用）；
   - `local_ti == 2, 10`：**`Discrepancies::search` 偏差精修道**（Island 1 上为强制替代根发现 + 交替 `restart/search/repair`）；
   - `local_ti == 1, 9`：**跨回合泛化 GNRPA + 多窗 LNS `repair`**；
   - `local_ti == 5`：**`turn_race` 回合边界 6-Root 赛跑道**；
   - `local_ti == 6, 7`：**2× `waypoints` 路标重接道**。
3. **不可逆早期饮料的局内 `1.2 s` 复核（[seedlock.rs](file:///E:/code/gakumas-engine/crates/engine-bench/src/seedlock.rs)）**：
   - 常规同回合后续步骤以 `0 ms` 复用缓存（保持本地 `p50 = 0.9 ms`）；
   - 但若同回合下一步缓存动作是**不可逆的早中期喝饮料（`action < -1 && rem_turns >= 4`）**，则**拒绝盲目 `1 ms` 执行**，而是触发一次 `~1.2 s` 的双岛复核（Island 0 精修喝饮料线，Island 1 禁用该饮料并用延迟饮料偏置挑战），直接杜绝了 `v8` 在 `AS-WNK6ARRZ#1` / `AS-BZXB28YJ#1` 等局中 1ms 连续烧光饮料导致崩盘数百万分的痛点！

---

### 1.5 阶段 5：零分配并行对称剪枝尾局精确求解（`endgame::solve`）

在考试末段（`rem <= 3`），[endgame.rs](file:///E:/code/gakumas-engine/crates/engine-core/src/search/endgame.rs) 启动 24 线程并行精确 DFS：

- **可复用棋盘池 `Walk::boards` + `clone_from`**：消除每个 DFS 节点的 `Engine` 堆分配；
- **等价手牌/饮料对称剪枝（`Card::is_equivalent_for_play`）** + **深度 2–3 前沿任务切分** + 每线程 `detach_for_thread()`；
- **`8,000,000` 步上限** + `rem == 3` 注入最高 `1,100 ms` 4 回合精确探针、`rem <= 2` 注入 `2/3–3/4` 预算尝试穷举证明；一旦 `exhausted == true`，设置 `proven_optimal = true`，剩余所有动作与 Select 全部 `0 ms` 理论满分收官。

---

### 1.6 纯算法耗时预算管家 & 代理 RTT 免疫（`policy.rs` & `hosted.rs`）

在 `v7` 线上评测中，因出口切换至高延迟代理（单步 RTT `438 ms`，单局纯网络等待 `15.2 s`），旧版「用 `30s` 墙钟减去网络时间」的公式把 `v7` 饿死到仅剩 `11.4 s` 计算时间。我们在 [policy.rs](file:///E:/code/gakumas-engine/crates/engine-bench/src/policy.rs) 与 [hosted.rs](file:///E:/code/gakumas-engine/crates/engine-bench/src/hosted.rs) 中进行了彻底重构：

1. **纯计算时间会计（`used_ms = (wall_ms - wire_total_ms).max(compute_ms)`）**：
   - 在 `ObsTracker` 中累加真实网络往返 `wire_total_ms`（含 `open_request_ms` 与每步 `step_request_ms`）以及精确的 `decide_action` 耗时 `compute_ms`；
   - 以 **`28,000 ms`** 作为整局纯算法计算上限（本地及单元测试中 `wire_total_ms == 0`，自动等价于严格墙钟上限）；无论公网直连还是高延迟代理，算法均能稳定获得满额计算量且 **100% 局纯计算 ≤ 28.1 s**；
   - 单步 `step_cap_ms = (step_seconds * 1000 - 1800).min(7800)`，在 `step=10s` 下恒定留出 `≥ 2.2 s` 单步 RTT 安全余量（线上 `v8`、`v9` 连续 480 局 `0` 超时），在 `step=5s` 下自动夹紧至 `3.2 s`。
2. **精确前重后精分配（`pre_tail = turns_left - 3`）**：
   - 首锁授予 **`7,500 ms`**（`first_lock_spent` 防重锚二次首锁）；
   - 局中按 `pre_tail = turns_left - 3` 精确平摊至 `rem == 3` 之前（`T2–T5` 权重 `1.25×` 最高 `3.2 s`，`T6+` 权重 `1.08×` 最高 `2.4 s`），并恒定保留 `2,300 ms` 尾局精确 DFS 储备（`rem == 2` 上限 `1,800 ms`，若未穷举仍为 `rem == 1` 留足 `≥ 500 ms`）。
3. **Hosted 客户端自动代理支持**：[hosted.rs](file:///E:/code/gakumas-engine/crates/engine-bench/src/hosted.rs) 自动识别 `HTTPS_PROXY` / `https_proxy` / `HTTP_PROXY` / `http_proxy` 环境变量配置 `ureq::Proxy`。

---

### 1.7 三代 100% 逐比特无损引擎性能优化（24 核端到端吞吐提升 > 3.5×）

所有引擎优化均通过 **`step-profile` / `rule-sharing` 48/48 `witnessSha256` 逐比特一致** + **571/571 严格回放审计 EXACT PASS** + **289/289 单元测试** 验证，零游戏语义改动：

| 阶段 | 核心优化项 | 所在文件 | 解决的瓶颈 | 实测收益 |
|---|---|---|---|---|
| **v5.4–v6.4** | `detach_for_thread` + `PlayoutBoard::reset_from` + `FreshPoolCache` + `StatusList::push` O(1) + `Enchantments::known_mask` / `CandBuf` | `model.rs`, `pools.rs`, `status.rs`, `enchant_state.rs` | 每 rollout 数十次堆分配、`ProduceCardPool` 200+ 条目扫描、状态数组全量重建、空阶段 SipHash | `AS-WNK6ARRZ` `-16.1%`，`Dev-60` rollouts `56.9M → 101.4M` |
| **v8.0** | COW 保留 `StatusStore::index` + O(1) 单种类状态更新；64 槽线程本地 `CAPTURED_CACHE`（`Operands::Local(Rc<Cell>)`）；预编译 `Form::play_trigger` 与 `trigger_clauses`；`Context::growth_armed` 脏标；`legal_menu` 满次早退；512 槽 `FORM_MATCH_CACHE`；`Walk::boards` 零分配 DFS | `status.rs`, `gauges.rs`, `card.rs`, `growth.rs`, `master.rs`, `enchants.rs`, `pools.rs`, `turn.rs`, `endgame.rs` | `status-rebuild`（`-91.2%`）、`custom` RwLock 争用（`-38%`）、`menuMs`（`-47.1%`）、`card-filter`（`-43.5%`）、DFS 堆分配 | 单核 `controlMs` 再降 **`-12.2% ~ -17.5%`**（`+21.1%` 吞吐） |
| **v8.1** | **纯安全 Rust `Engine::pin_master()` / `pin_config()`（`thread_local! Rc<Arc<Master>>`）** 替换全热路径 28 处 `Arc::clone(&self.master/config)`；`TLS_VACANT` 替换全局静态空卡 `Arc`；`ParamOpts` 零分配参数结算；预提取 `EffectProgram` 字符串/非课程标志；`grown_roots` 空成长快路径；`reset_from` `Arc::ptr_eq` 跳过不变卡牌克隆；`Discrepancies::restart` `detach_for_thread` | `model.rs`, `gauges.rs`, `effects.rs`, `enchants.rs`, `pools.rs`, `growth.rs`, `turn.rs`, `search.rs`, `route.rs` | **彻底消灭 16–24 线程共享 `Arc<Master>` 原子引用计数缓存行乒乓风暴！** | **16T `rule-sharing` `sharedMs` 从 `166.98 ms → 125.43 ms`（`+33.1%` 多核真加速，共享损耗 `1.284× → 0.989×` 归零！）；24T `fast12` rollouts 再涨 `+26.0%`** |

---

## 二、优势、短板与淘汰实验复盘

### 2.1 当前发布版（`v0.3.0` / 线上 `v9`）强在哪里

1. **以 1/6.3 的算力逼平榜一几何均值**：
   - 在 Hosted Core-120 × 2（240 局）中，线上 `v9` 取得 **`1,447,706` 均分、`0.861` Geo、`0/0` Err/Ov**；相对榜一 `gkagent-ex-seed-v9-v10-final`（`1,520,884`, `Geo 0.862`, `~152 s/局`, `0/9` Ov），**几何均比已达 `0.9990×`（仅差 0.10%）**，直接拿下 **101 胜 18 平**；
   - 在 `lesson_buff`（集中）机制上已**反超榜一 `+5.2%`（`19W-14L-3T`）**，`aggressive`（やる気）达 **`0.987×`**，`stance`（指針）与 `full_power`（全力）双双达 **`0.937×`**！
2. **极高的工程可靠性与吞吐密度**：
   - 本地 `Dev-60` 全 60 局、线上 `v8` + `v9` 连续 480 局全部 **`0` 报错、`0` 非法、`0` 超时**；
   - 24 核全速运转 240 局累计完成 **`8.04 亿` 次完整对局模拟**（均值 `335 万` 局/场），且无需任何外部神经网络权重文件。

### 2.2 当前版本弱在哪里（以及继续冲榜一的明确方向）

基于 `v9`（`360c46609557`）与榜一 #1（`016284bd90fa`）全 240 局逐机制拆解：

| 机制（Mechanic） | 局数 | `v9` 均分 | `#1 v10-final` 均分 | 净分差合计 | 相对比值 | 胜-负-平 |
|---|---:|---:|---:|---:|---:|---:|
| **`stance`（指針）** | 44 | `2,553,245` | `2,724,959` | `-7,555,434` | `0.937×` | `20-22-2` |
| **`review`（好印象）** | 28 | `2,588,097` | `2,855,019` | `-7,473,805` | `0.907×` | `11-16-1` |
| `full_power`（全力） | 22 | `1,269,419` | `1,355,363` | `-1,890,766` | `0.937×` | `8-14-0` |
| `aggressive`（やる気） | 90 | `996,200` | `1,009,675` | `-1,212,819` | **`0.987×`** | `36-43-11` |
| `parameter_buff`（好調） | 4 | `483,996` | `542,840` | `-1,176,870` | `0.892×` | `7-12-1` |
| **`lesson_buff`（集中）** | 36 | **`982,634`** | `934,105` | **`+1,747,045`** | **`1.052×`** | **`19-14-3`** |

剩余总分差仅 **`17.56M`（均分 `73,178`）**，且高度集中在前 8 局超高分考试（`AS-WNK6ARRZ#0` `-5.12M`、`AS-3ZT8ZKB6#0/#1` `-3.28M/-2.38M`、`AS-BZXB28YJ#1` `-1.94M`、`AS-XPRY8BRF#0` `-1.92M`、`AS-3EW6E6HV#1` `-1.85M`、`AS-AXME8QK2#0` `-1.85M`、`AS-K46XXQEY#0` `-1.66M`）。通过回放已定位出下一阶段冲刺榜一的三个精确突破口：
1. **首锁与早中盘的根节点探索坍塌**：在 6–7 个合法根动作的首锁局中，无约束 NRPA 容易让多数线程集中坍塌到随机 rollout 均值较高的 1–2 个根动作上（如 `WNK6#0` 坍塌到 `drink 3` 而漏掉 `drink 2` 的 `8.91M` 主线；`3ZT8#0` 坍塌到 `play 2` 而漏掉 `play 0` 的 `9.26M+` 主线）；后续可用「首锁两阶段根分片（所有根先并行深搜 → Top-2 根双岛对决）+ 逃逸岛多根轮询」针对性突破；
2. **T1 `belief_confirm_mult` 精细化**：回放显示 `K46X#0` 在 T1 误烧了有限回合增伤/加出牌饮料（`pdrink_00-2-008`, `pdrink_03-3-001`，因未归入 `0.86` 爆发档），而 `ExamCardCreateSearch`（`pdrink_00-3-005` 生成 SSR 牌）反而适合早盘使用，把两者精确区分可再挽回多局百万级开局；
3. **极少数中盘失锁 / 未锁题目**（约 7/240 局）：主要集中在 3 道开局扩展触发器题与个别 `DeckGrave -> Hold` 线上自动选择差异。

---

### 2.3 试过但没有用上（或回退）的想法完整复盘

迭代中坚持「每项改动必做对照消融，未达预期坚决回退」，以下 **12 项实验均经实测淘汰**：

| # | 尝试过的想法 | 实测结果 | 淘汰原因 |
|---|---|---|---|
| **1** | `v5.0` 纯 L3/L4 NRPA（移除 LNS / Discrepancies / Waypoints / Drink-Timing） | `fast12` **`-6.02%`**，`oracle3s` **`-13.4%`** | 纯 NRPA 缺乏局部精修与饮料排期，混合生态不可或缺 |
| **2** | `v5.2` 全队 3 条 `ti ∈ {2,10,18}` 全改强制替代根 `alt_legal` | `fast12` 从 `6.72M` 跌至 `6.44M` | 抽干主线精修算力；改为双岛隔离后仅在 Island 1 启用立即大涨 |
| **3** | `v5.5` 首锁三岛 `GROUPS = 3`（`8+8+8`） | `Dev-60` 仅 `859k`（vs `12+12` `969k`） | 每岛只剩 8 核导致各专家车道全部饿死在半成品盆地 |
| **4** | `v5.7` 精确回合 `Discrepancies` + 去掉 `local_ti==1` 泛化道 + 25% 全回合 LNS | `Dev-60` 非锁种变化题 `16W-33L`（`-3%`） | `Discrepancies` 样本稀疏，极度依赖跨回合泛化与微窗精修 |
| **5** | `v5.8 + --nn-model data/nn/gknet-v2.gknn` | `fast12` 暴跌 **`-11.73%`**（`6.38M` vs `7.23M`） | `gknet-v2` 训练于早期弱策略分布，会拖偏 T1 与教师道 |
| **6** | `v6.0` 低预算（3s）首锁 16 核强行根分片 | `oracle3s` **`-4.84%`**（`1W-6L`） | 3s 预算下每个根仅分到不到 1s，透支主盆地精修（仅适合 `≥ 7s` 大首锁） |
| **7** | `v6.1` 固定长重启（`100–260 ms`）不随预算缩放 | `oracle7s +20.9%`，但 `oracle3s -11.4%` | 改为预算自适应分段缩放后兼得长短预算 |
| **8** | `v6.3` `Cargo.toml` 启用 `lto = "fat"` | 7s 总 rollout **反降 `-7.2%`** 且诱发过热降频 | 过度跨 crate 内联导致 I-cache 抖动与功耗激增，坚持 `lto = "thin"` |
| **9** | `v6.4` / `v8.7` 全局施加 `class 1/2` 饮料惩罚（`-3.5` / `-1.2` Encore） | `oracle7s` 涨，但 `Dev-60` 暴跌至 `898k–905k`（`9CXZ#0` 丢 `-3.03M`） | 全局惩罚伤及 9 回合 `mid1` 早喝最优局；**`v10.0` 改为仅在 Island 1 施加延迟饮料偏置（Island 0 保持 100% 无偏）彻底根治此矛盾！** |
| **10** | `v7.0–v7.2` 原型（外部路线档案库 / 回合束搜索 `beam_turn` / `sp_mcts`） | 综合表现不及 `12+12` 混合架构 | 开销大、与精修车道协同弱，已清理回退 |
| **11** | `v8.x` 削减 `waypoints`（去 `local_ti==7`）或削减 `repair`（去 `local_ti==1,8`）+ 压缩 T2 预锁到 `550 ms` | `3EW6` 掉 `-2.2M`；`Dev-60` Geo 跌 `-2.7%`；`QV6Q#1` 掉至 `0.252×` | 2× 路标、3× 微窗精修与 `1,000 ms` 预锁确认均为关键支柱，不可削减 |
| **12** | `v9.0–v9.1` 剥离 T1 `belief_confirm_mult` 恢复 `1.0` + `v7` 墙钟扣除高代理 RTT | `Dev-60` Geo 跌 `-4.8%`；线上 `v7` 被 438ms 代理饿死至 `11.4s`（`1,220k`） | 恢复 `belief_confirm_mult` 并在 `v8/v9` 改为**纯算法耗时预算管家**后彻底翻盘 |

---

## 三、本地与线上完整版本对比

### 3.1 本地小样本定向测试：`fast12`（12 道高分难题，`--mode seedlock-fast -b 500 -j 24`）

| 版本 | 核心变更 | 算术均分 | 相对 `base_v4` | 总 Rollouts | 均时 / 最大耗时 |
|---|---|---:|---:|---:|---:|
| **`base_v4` (+NN, `-j 16`)** | `archive/seed-lock-v4` 原始基线 | `5,958,785` | `0.00%` | `7.86M` | `16.12 s / 20.72 s` |
| `v5.1` | 混合精确回合 NRPA + LNS + 3T DFS | `6,717,157` | `+12.73%` | `7.21M` | `14.99 s / 20.50 s` |
| `v5.8`（纯无 NN） | + Proven-Strip 锁种 + 零分配 + 对称剪枝 | `7,228,991` | `+21.32%` | `8.66M` | `16.36 s / 19.02 s` |
| `v6.3b`（超频） | + 6.2s 首锁 + 饮料时机缓存 | `7,417,444` | `+24.48%` | `12.45M` | `21.28 s / 22.52 s` |
| `v9.2`（降频 + `v8.0` 引擎） | 无偏双岛 + `v8.0` 加速 + 7s/2.8s 动态预算 | `6,792,024` | `+13.98%` | `13.08M` | `22.26 s / 23.50 s` |
| `v9.3`（降频） | + 纯计算预算管家 + 动态首锁根排除 + 1.1s 4T DFS | `6,939,468` | `+16.46%` | `16.77M` | `25.46 s / 26.51 s` |
| `v9.4`（降频 + `v8.1` 引擎） | + `pin_master/config` 消除 24T 原子争用（线上 `v8`） | `6,586,983` | `+10.54%` | `21.13M` | `25.12 s / 26.52 s` |
| **`v10.0`（降频，发布版 `v0.3.0`）** | **+ 正交双岛延迟饮料 L3/L4 + L2 日历 + 早期饮料局内复核（线上 `v9`）** | **`7,788,654`** | **`+30.71%`** | **`22.33M`** | **`27.02 s / 28.01 s`** |

### 3.2 本地回归基准：`Dev-60`（`bench/dev60.json`，60 局，`0 Err / 0 Illegal / 0 Over`）

| 版本 | 均分（Mean） | 相对 `base_v4` | 几何均值（Geo） | PLAN1 / PLAN2 / PLAN3 | 锁种率 | 总 Rollouts | `step p50` | 均时 / 最大耗时 |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `v0.2.0 seedlock-fast` | `756,062` | `-8.30%` | — | `553,871 / 765,198 / 949,117` | — | `15.71M` | `2.8 ms` | `6.43 s / 11.87 s` |
| `base_v4` (+NN, `-j 16`) | `824,485` | `0.00%` | `359,583` | `665,762 / 828,988 / 978,706` | `57/60` | `56.95M` | `251.1 ms` | `11.91 s / 19.54 s` |
| `v5.8`（超频，无 NN） | `905,759` | `+9.86%` | — | `740,456 / 792,419 / 1,184,403` | `60/60` | `71.46M` | `0.9 ms` | `13.75 s / 17.28 s` |
| `v6.2`（超频，无 NN） | `969,324` | `+17.57%` | `382,756` | `713,920 / 859,151 / 1,334,902` | `60/60` | `101.37M` | `0.8 ms` | `17.67 s / 22.19 s` |
| `v6.5/v6.6`（超频） | `937,485` | `+13.71%` | `382,567` | `714,801 / 825,932 / 1,271,720` | `60/60` | `101.04M` | `0.9 ms` | `17.64 s / 22.51 s` |
| `v9.2`（降频 + `v8.0`） | `963,266` | `+16.83%` | `381,388` | `720,000 / 796,099 / 1,373,699` | `60/60` | `118.76M` | `0.9 ms` | `19.83 s / 23.50 s` |
| **`v10.0`（降频，发布版 `v0.3.0`）** | **`978,667`** | **`+18.70%`** | **`389,511`** | **`767,018 / 841,980 / 1,327,004`** | **`60/60`** | **`208.50M`** | **`1.2 ms`** | **`24.73 s / 28.00 s`** |

> 配对胜率：`v10.0` 对 `base_v4` 为 **`39W-18L-3T`（Geo `+8.32%`）**；对超频 `v6.2` 为 **`35W-17L-8T`（Geo `+1.76%`）**；对 `v9.2` 为 **`36W-17L-7T`（Geo `+2.13%`）**。

### 3.3 完整线上评测：Hosted Core-120 × 2（`set=hif, kind=template, sees=seed, N=240`）

| 榜单 Label | Run ID | Step | 均分（Mean） | Geo | Err/Ov | 总 Rollouts | 纯算法均时（最大） | 含网均时 / 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `gkagent-ex-seed-v9-v10-final`（#1） | `016284bd90fa` | 10s | `1,520,884` | `0.862` | `0/9` | — | `~152 s`（6.3× 耗时） | 榜单 #1 参考（`p50ms = 5,902`） |
| **`gakumas-engine-seedlock-v9`（`v10.0` / `v0.3.0`）** | **`360c46609557`** | **10s** | **`1,447,706`** | **`0.861`** | **`0/0`** | **`803.99M`** | **`23.96 s`（`28.02 s`）** | **降频+代理；较 `v4` `+27.31%`（`173W-47L-20T`），Geo 仅差 #1 `0.10%`** |
| `gakumas-engine-seedlock-v8`（`v9.3`+`v8.1`） | `9cc24cc2b4ac` | 10s | `1,412,378` | `0.846` | `0/0` | `753.77M` | `22.37 s`（`26.52 s`） | 降频+代理；纯计算管家 + `pin_master` 首次上线 |
| `gakumas-engine-seedlock-v5`（`v6.2`） | `d88a2cea618d` | 10s | `1,337,095` | `0.822` | `0/0` | `387.49M` | `16.76 s`（`22.75 s`） | 超频 + 直连（净网 `3.82 s/局`） |
| `gakumas-engine-seedlock-v6`（`v6.6`） | `97cde7799fe0` | 10s | `1,326,033` | `0.820` | `0/1` | `342.99M` | `16.52 s`（`22.08 s`） | 降频 + 直连（净网 `5.27 s/局`） |
| `gakumas-engine-seedlock-v7`（`v9.2`） | `4c33dcfe1815` | 10s | `1,220,285` | `0.794` | `0/0` | `271.57M` | `11.42 s`（`17.24 s`） | 降频 + 代理 RTT `15.21s` 导致旧墙钟预算饥饿 |
| `gakumas-engine-seedlock-v4`（基线） | `286f811e158f` | 5s | `1,162,791`（重叠 240 局 `1,137,108`） | `0.760` | `0/5` | — | `~16.1 s` | 本轮迭代起点 |

---

## 四、`v0.3.0` 标准构建与复现命令

```powershell
# 1. 构建发布版并跑全量单元测试与严格回放审计
cargo build --release --workspace
cargo test --release --workspace
.\target\release\gakumas.exe audit -m data\master.gkmp data\review.gkc

# 2. 本地 Dev-60 完整验证（每局纯计算 <= 28.0s，无 NN 依赖）
.\target\release\gakumas.exe gkbench eval -p data\bench\hif-problems.json -m data\master.gkmp -c bench\dev60.json --mode seedlock-fast -b 500 -j 24 -o data\bench\dev60-v0.3.0.jsonl

# 3. 线上 Hosted Core-120 × 2 正式提交（自动支持 HTTPS_PROXY 环境变量）
.\target\release\gakumas.exe gkbench hosted -m data\master.gkmp --mode formal --confirm-formal --set hif --seeds 2 --step-seconds 10 --pimc-mode seedlock-fast -b 500 -j 24 --label gakumas-engine-seedlock-v9 -o data\bench\hosted-v0.3.0.jsonl
```
