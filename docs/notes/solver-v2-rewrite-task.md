# exam-sim `solve` 重写任务文档（多预算挡位 × 全 PL 等级覆盖）

> 状态：原始规划稿（不是当前实现清单）。实际采用/未采用的方案、测试口径与逐局结果见[求解器 v2 交接](solver-v2-handoff.md)。  
> 目标模块：`tools/exam-sim/lib/solve/`、`tools/exam-sim/cli.js`、`webui/lib/exam-solver.js`、`webui/lib/task-runner.js`  
> 参考基线：[`notes/engine-and-solver-design.md`](engine-and-solver-design.md)（2026-11-08 重写版，`cf10893` / `27d5a94`）与 2026-11-24 全量采集池（22,845/22,845 clean `EXACT`）

---

## 1. 任务背景与核心目标

### 1.1 上一版求解器的主要局限
1. **验证样本偏小且严重偏向高 PL 终盘卡组**
   - 上次重写基于旧 1,711 池抽样（开发集 32 场、验证集 45 场、终审未见集 14 场），单场波动容易掩盖局部退步（如旧非真人中位数下降、Plan1 真人中位数仅 `0.755×`）。
   - 游戏内卡牌存在 **`unlockProducerLevel`（制作人等级解锁上限）**。高 PL 终盘卡组依赖大量高级 SSR 引擎、常驻附魔、再动循环与特别指导；中低 PL 卡组（以及培育前期课程/中间考试）卡池朴素、体力紧缺、分支因子小、且常伴随 `limitBorder`（分数上限/达标线），两类牌局的瓶颈和估值权重差异显著。
   - 当前 22,845 场 `EXACT` 池虽已大幅扩充，但来源全部为 `leaderboard-replay`，天然偏向高 PL，需要显式按 `unlockProducerLevel` 分层并补齐中低 PL 场景覆盖。
2. **围绕单一 10 秒预算硬编码，无法在不同场景下达到最优**
   - `lib/solve/index.js` 写死了宽度阶梯 `2→4→8→16→32→64`、固定第 4 轮插入 `cautious` 以及默认 `nodeBudget = 200000`。
   - 短预算下：Node 启动 + Master YAML 加载 + 窄束试探会吃掉大量时间，还没进入高性价比的终局修补就超时。
   - 长预算下：容易撞上 `200000` 节点上限提前停止，或在单一 `valuation` 偏见下反复扩宽同一类路线；同时多 Worker 启动各自全量加载 YAML 开销过大。
   - WebUI / 自动培育调用（`webui/lib/exam-solver.js`、`task-runner.js`）仍沿用旧参数（`weights="greedy"`、`beamWidth=192` 且每出一张牌全盘重算），与新求解器脱节。

### 1.2 本次重写目标
1. **构建覆盖低/中/高 PL 解锁档位、三流派（Plan1/2/3）与多种考试形态的大规模正交分层基准集**，避免过拟合高 PL 终盘样本。
2. **设计并实现三个场景化预算挡位（`fast` / `standard` / `strong`）**，通过成本感知调度、热路径提速、估值补强与异构多核组合，使每个挡位在对应时间预算内达到实测 Pareto 最优：
   - **快速（`fast`）**：培育日常课程、低 PL 简单局、实机实时每步重算、批量初筛。
   - **常规（`standard`）**：默认考试/竞赛离线规划，追求单位时间最高边际收益（Anytime 拐点）。
   - **加强（`strong`）**：高难 Final、冲榜、Plan1/3 长链复杂卡组及基准参考上界标定。
3. **统一 CLI、库接口与 WebUI/自动打牌的预算挡位接入**，在保持全部 soundness 门禁不退步的前提下提升全分层得分与延迟可控性。

---

## 2. 硬性红线（所有阶段必须遵守）

- **输入严格隔离**：求解只能使用开局输入、`MainStart` 状态、开场已发生成长与支援锁；严禁读取录像操作、后续触发时刻、生成卡身份或录像成绩用于剪枝、选路或早停。
- **100% 完整终局与独立回放校验**：只接受到达真实终局（`isFinished()`）的路线；返回前必须在全新克隆的初始引擎上独立 `replayLine` 并比对终局分数、卡池、RNG 与状态；禁止用启发式估值冒充成绩。
- **不做有损状态合并**：严禁重新引入遗漏 RNG、卡牌成长、附魔计数或延迟回调的棋盘指纹合并；任何动作去重必须有严格确定性等价证明。
- **`unsupported` 显式报错**：遇到未实现引擎效果必须显式报错，绝不静默忽略后宣称更高分；失败样本保留在成功率与胜场分母内。
- **开发/验证严格隔离**：Dev 集用于调优与消融；Unseen 验证集按开局特征哈希分层冻结，**进入最终验收前冻结运行时代码**，禁止按结果回挑样本。
- **延迟与吞吐分开测**：挡位延迟（P50/P95/Max）必须在无并发争抢的串行运行中实测，不得用多进程并发跑批的时间冒充单次延迟。

---

## 3. 阶段拆解与任务清单

### Milestone 0：样本池普查与分层基准集构建
**目标**：摸清 22,845 场现有池的 `unlockProducerLevel` 与复杂度分布，建立具备统计代表性的 Dev + Unseen 样本集。

- [ ] **M0.1 编写样本池画像脚本**（`tools/exam-sim/scripts/` 或 `cli.js` 辅助子命令）
  - 统计全部 22,845 场 `EXACT` 样本的开局元信息（**不读取 `result.json` 分数与出牌日志**）：
    - 流派：`Plan1 / Plan2 / Plan3`
    - 阶段与回合数：`AuditionMid1 / AuditionMid2 / AuditionFinal`、`limitTurn`、`limitBorder`
    - 卡组解锁等级画像：剔除角色固有卡与支援卡后，计算牌组 `max(unlockProducerLevel)`、`p75(unlockProducerLevel)`、升级率与定制率（按 `PL≤20`、`21~35`、`36~50`、`51+` 分档）
    - 决策复杂度画像：饮料数量、含 Select 卡占比、含再动（`PlayableValueAdd`）/ 抽牌 / 附魔卡占比
  - 输出分布报表，确认低/中 PL 样本在现有池中的实际缺口。
- [ ] **M0.2 补齐低/中 PL 与 `limitBorder` 场景样本**
  - 优先从现有池中的 `AuditionMid1` 与低 `max(unlockProducerLevel)` 局抽取低配样本。
  - 若低 PL（如 `PL≤25`）或带 `limitBorder` 课程样本不足：
    - 补充被动采集（`passive capture`）得到的真实低 PL 培育课程/考试快照；
    - 可选构造一组严格合法的 `unlockProducerLevel ≤ L` 受控合成基准集（单独标记为 `synthetic-pl`，仅用于不同挡位间相对加强档保留率对比，不混入真人胜率统计）。
- [ ] **M0.3 冻结新版分层样本清单（JSON manifest）**
  - 去重键：`(characterId, seed, limitTurn, setupRng, deckSignature)`，确保同一开局不跨集出现。
  - 按 `Plan × PL档 × 阶段/复杂度` 正交分层，固定 SHA-256 排序抽样：
    - `dev-set`：**80~120 场**（日常迭代、Profile、消融）
    - `val-set`（中间验证，可选）：**40~60 场**
    - `unseen-set`（终审冻结）：**150~200 场**
  - **验收标准**：清单可复现、与旧 32/45/14 集的关系明确标注，所有样本通过引擎 `EXACT` 校验且无元数据泄露。

---

### Milestone 1：基线 Anytime 曲线与性能热点测绘
**目标**：用数据而不是拍脑袋确定三个预算挡位的时长拐点，并量化当前性能瓶颈。

- [ ] **M1.1 采集现版求解器 Anytime 曲线**
  - 在 `dev-set` 上运行当前 `solve`（放开默认 `nodeBudget` 限制至足够大），记录每个样本在 `0.2s / 0.5s / 1s / 2s / 3s / 5s / 10s / 20s / 30s` 时刻的 incumbent 得分与累计节点数。
  - 按 `Plan (1/2/3)` 与 `PL 档 (低/中/高)` 分别汇总相对 30s 得分的保留率中位数与 P10。
  - 据此拍板 `fast` / `standard` / `strong` 的默认纯搜索时间目标（预期参考：`fast ≈ 0.5~1.0s`、`standard ≈ 3~6s`、`strong ≈ 15~30s`，以实测拐点为准）。
- [ ] **M1.2 CPU 与内存热点 Profile**
  - 使用 Node `--cpu-prof` 分别采集低 PL 短局、高 PL Plan1 长局、高 PL Plan3 多 Select/饮料局的火焰图。
  - 量化耗时占比：
    - 进程启动 + Master YAML 加载耗时
    - `valuation.js`（`deckProfile`、`effectsOf`、`customModifiers`、正则匹配）占比
    - `engine.clone()` / `playCard()` / `actionVariants()` 占比
    - `worker.js` 启动与 `Master.load()` 开销
- [ ] **M1.3 输出基线报告**
  - 产出基线数据表作为后续每个 Milestone 消融对比的统一锚点。

---

### Milestone 2：热路径提速与轻量化并行底座
**目标**：在不改变规则语义的前提下，显著提高单位时间内的有效搜索吞吐量，并消除短预算冷启动与多 Worker 启动税。

- [ ] **M2.1 `Master` 静态卡效特征预编译（消除 `valuation.js` 热路径开销）**
  - 涉及文件：`tools/exam-sim/lib/master.js`、`tools/exam-sim/lib/solve/valuation.js`
  - 将每张卡基础静态特征（按 `id + upgradeCount + customizeKey` 缓存）预编译为纯数值结构体（`lesson`, `hits`, `growth`, `amplify`, `converters`, `cost`, `recovery` 等），消除热路径中的 `cardEffects` 重复查找与正则替换（`/^(?:ProduceExamEffectType_|...)/` 全部改为预解析常量/整数枚举）。
  - 对 `deckProfile(engine)` 仅动态叠加 `addedGrows` 与当前附魔列表，避免每步反复解析不可变字段。
- [ ] **M2.2 动作展开热路径优化与安全确定性去重**
  - 涉及文件：`tools/exam-sim/lib/solve/actions.js`、`tools/exam-sim/lib/solve/round.js`
  - 为**无 Select 触发的常规出牌**提供零 `JSON.stringify`/无队列分配快路径。
  - **严格等价手牌去重**：同回合中若存在多张手牌满足 `id / upgradeCount / customizeCount / addedGrows / lessonValueAdd / lessonHitAdd / 临时状态` 完全一致、且当回合不存在槽位下标依赖效果，仅展开其中首张，避免低 PL 基础卡重复组合浪费预算（需编写专项单测验证等价性边界）。
  - **搜索树穷尽早停**：当外层与内层均未触发剪枝且所有合法路径已完全覆盖时提前返回 `stopped: 'proven-exhausted'`，避免低 PL 短局空耗至 deadline。
- [ ] **M2.3 预算口径分离与轻量化 Worker 传输**
  - 涉及文件：`tools/exam-sim/lib/solve/engine-spec.js`、`parallel.js`、`worker.js`、`cli.js`
  - 明确区分 `searchBudgetMs`（纯搜索时间，库内/WebUI 直接使用）与 `wallBudgetMs`（CLI 进程总预算）；CLI 回放预留时间改为自适应（而非硬编码 `-100ms`）。
  - `worker.js` 支持接收父进程打包的**本局最小 Master 子集**（仅包含本局涉及的卡、饮料、道具、效果、触发器、成长、考场规则行），避免每个 Worker 重复解析全量 YAML，将 Worker 启动开销降至 `< 50ms` 量级。
- [ ] **验收标准**：同等时间预算下有效节点吞吐量提升 ≥ 2×（以 M1 Profile 为基线）；单测与全量回放一致性 100% 通过。

---

### Milestone 3：估值模型升级（覆盖低 PL、Plan1、饮料与 `limitBorder`）
**目标**：补齐 `valuation.js` 在中低 PL、Plan1 爆发时机、饮料留存和分数上限场景下的结构性盲区。

- [ ] **M3.1 近端精确抽牌窗口（Top-of-Deck Lookahead）**
  - 涉及文件：`tools/exam-sim/lib/solve/valuation.js`
  - 拆分未来估值为两段：
    - **近端确定段（当前手牌 + 未来 1~2 回合可确定抽到的 `pools.deck` 顶部牌）**：结合对应回合的精确目标属性倍率与体力/元气预算直接估算可执行价值与爆发条件；
    - **远端均值段（剩余更远回合）**：保留并复用改良后的卡组平均化复利与转换器模型。
  - 重点验证对 Plan1 留牌/蓄力爆发及低 PL 体力规划的改善。
- [ ] **M3.2 未消耗饮料的保留期权价值（Drink Option Value）**
  - 为当前仍剩余次数的饮料赋予动态保留价值：根据饮料效果族（再动/抽牌/倍率/回复/转换）结合剩余最高属性倍率回合与剩余回合数估算期权价值，修正“开局盲目喝光饮料”的估值偏差。
- [ ] **M3.3 `limitBorder` 感知与达标后次级目标**
  - 当考场存在 `limitBorder > 0` 时：
    - 估值将预期总分钳制在 `limitBorder` 以内，避免低级课程因过度追求无上限滚雪球而错过回合内兑现；
    - 终局排序在双方均触及 `limitBorder`（分数打平）时，支持可配置的次级比较器（如默认更少回合/更高剩余体力，用于培育实战省体力）；
    - 当找到已达到 `limitBorder` 且满足次级目标早停条件的路线时可提前结束。
- [ ] **M3.4 Plan1 资源阈值细化与三视角估值谱系**
  - 细化 `parameterBuff`（好调）的断档风险与溢出截断（超出剩余回合数的层数按低边际计价，绝好调 `parameterBuffPerTurn` 除外），以及集中/好印象费用卡的可支付阈值评估。
  - 扩展内置估值通道谱系，覆盖三种风格：
    - `cautious`（低 `futureScale`，偏立即兑现与稳健保底）
    - `general`（均衡标准估值）
    - `setup`（高 `futureScale` / 强化成长与常驻附魔安装价值，专攻 Plan1/Plan3 前期重蓄力牌组）
- [ ] **验收标准**：在 `dev-set` 上做逐项消融（A/B），每项保留需有跨分层净正收益且不恶化 P10 下界；新增 `solver-valuation` 单元测试覆盖近端牌堆、饮料保留、`limitBorder` 与三视角差异。

---

### Milestone 4：多挡位预算调度器与搜索策略重写
**目标**：将固定 10s 阶梯替换为按预算挡位自适应调度的通用搜索框架，让快速/常规/加强各尽其用。

- [ ] **M4.1 定义一等预设配置 `PRESETS`**（`tools/exam-sim/lib/solve/presets.js`）
  - 统一导出 `fast` / `standard` / `strong` 三个预设及参数覆盖规则（显式 `--budget` / `--nodes` / `--workers` / `--beam` 仍可覆盖默认项）：
    - **`fast`**：单线程；默认纯搜索预算（按 M1 拐点定，约 `0.5~1.0s`）；`nodeBudget = Infinity`；跳过冗余极窄试探，采用 `greedy (多视角快速保底) → 1~2 轮精选窄束 → 短后缀定向修补`；低 `tacticalWidth` / `selectTopK`。
    - **`standard`**：默认单线程（或按配置可选 2 Worker）；默认预算（按 M1 拐点定，约 `3~6s`）；完整运行 `diverse`/`blend` + `general`/`cautious`/`setup` 通道 + 决策熵定向 LNS。
    - **`strong`**：默认多 Worker 异构组合（如 4~8 线程，共享统一 deadline）；默认预算（约 `15~30s`）；宽束 + 多视角组合 + **中盘窗口 LNS（重搜中盘关键段再接窄束补全）** + **关键分歧层轻量化 Rollout 校验**。
- [ ] **M4.2 成本感知 Anytime 调度器**（重写 `lib/solve/index.js`）
  - 启动阶段用极低开销拿到 `finishByEnding` + 多视角 `greedyCompletion` 合法保底。
  - 根据实测的 `msPerParent`、剩余时间与剩余回合 `left`，动态规划后续每一轮的 `(width, tacticalWidth, selectTopK, planCap)`，避免在预算末期开启不可能完成的过宽轮次。
  - 当总预算充裕时不再在固定 `level >= 3` 后无事可做，而是进入迭代大邻域搜索（LNS）持续压榨剩余预算直至收敛或截止。
- [ ] **M4.3 决策熵驱动的精准 LNS（替代机械后缀遍历）**
  - 为 incumbent 路线的每个回合打分记录“重搜价值”（候选动作数、是否存在饮料/Select/再动、是否处于高倍率属性回合前夕）。
  - 优先对高自由度/高杠杆回合发起局部重搜，跳过只有唯一合法动作的回合。
  - `strong` 挡位支持**双端窗口 LNS**：除后缀修补外，允许从中间某回合 `t_start` 重搜 `W` 个回合后再用窄束/贪心补全至终局，用于突破前期蓄力方向锁死。
- [ ] **M4.4 回合内动作排序与饮料/Select 分支控制**（优化 `round.js` + `actions.js`）
  - 针对多再动 + 多饮料组合爆炸，对回合内动作做轻量化启发预排序，避免低价值饮料排列把核心出牌顺序挤出 `tacticalWidth`。
  - Select 候选生成（`selectionChoices`）结合动作意图（检索/弃牌/保留池）与当前局势上下文排序，提升前 `selectTopK` 候选命中率。
- [ ] **M4.5 加强档多 Worker 异构策略编排**（优化 `parallel.js` + `worker.js`）
  - 不同 Worker 分工差异化（而非简单重复同一搜索）：例如主束搜索（`general`）、保守通道（`cautious`）、蓄力通道（`setup`）、LNS/中盘重搜 worker、以及带关键层 Rollout 的 worker；共享统一 deadline，实时流式上报 incumbent，父进程独立回放终验。
- [ ] **验收标准**：在 `dev-set` 上 `fast < standard < strong` 呈现清晰单调提升，且每个挡位在同等时间预算下均显著优于旧版直接传 `--budget`。

---

### Milestone 5：接口统一、实机对齐与冻结终审验证
**目标**：打通 CLI / 批量评测 / WebUI 全部入口，并在冻结的 `unseen-set` 上完成严格验收与文档更新。

- [ ] **M5.1 CLI 与评测工具适配**
  - `tools/exam-sim/cli.js`：`solve`、`exam`、`bench` 新增 `--preset fast|standard|strong`（默认 `standard`），保留 `--budget` / `--nodes` / `--workers` 覆盖；JSON 输出增加 `preset`、`searchElapsedMs`、`wallElapsedMs`、`stopped` 与阶段 trace。
  - `lib/solve/bench.js` / `exam-runner.js`：支持一次运行对比多个挡位（如 `--presets fast,standard,strong`），自动按 `Plan × PL档` 分组输出汇总表。
- [ ] **M5.2 对齐 WebUI 与自动打牌调用**
  - 涉及文件：`webui/lib/exam-solver.js`、`webui/lib/task-runner.js`、`webui/server.js`
  - 移除旧版硬编码的 `weights: "greedy"`、`beamWidth: 192`、`nodeBudget: 30000`。
  - 根据对局类型选择预设：常规培育课程默认 `fast`，关键考试默认 `standard`，WebUI 手动求解支持用户切换 `fast / standard / strong`。
  - 在 `task-runner.js` 自动打牌循环中增加**计划缓存复用**：若执行一手后实机状态（手牌、体力、元气、RNG、状态）与预演一致，直接执行本回合/后续计划的下一手，仅在分歧或新开局时触发重算。
- [ ] **M5.3 冻结代码执行 Unseen 终审验收**
  - 冻结全部运行时代码，在 M0.3 冻结的 `unseen-set`（150~200 场）上串行无干扰实测旧版基线（同时间预算）vs 新版 `fast` / `standard` / `strong`。
  - 全量运行 `npm --prefix tools/exam-sim test` 及新增回归测试。
- [ ] **M5.4 文档更新**
  - 更新 `tools/exam-sim/README.md` 与 `tools/exam-sim/notes/engine-and-solver-design.md`，记录新版三挡位设计、PL 分层验证口径、最终数据表及已知边界。

---

## 4. 终审验收指标矩阵（汇报模板）

最终验收必须按 **`挡位 × Plan (1/2/3) × PL解锁档位 (低/中/高)`** 拆表汇报，不允许只给单一全局平均值：

| 维度 / 挡位 | 完整且回放一致 | 相对录像得分比（中位数 / P25） | 相对 `strong` 保留率（中位数 / P10） | 相对旧版同预算提升（胜/平/负 & 均值） | 纯搜索耗时（P50 / P95 / Max） | 提前收敛率 |
|---|---:|---:|---:|---:|---:|---:|
| `fast` | 100%* | — | 目标 ≥ 90% / P10 ≥ 75% | 显著优于旧版同预算 | 严控在预算内 | 记录 |
| `standard` | 100%* | 显著优于旧版 10s 或同分更省时 | 目标 ≥ 97% / P10 ≥ 90% | 净正提升且不降 P25 | 严控在预算内 | 记录 |
| `strong` | 100%* | 全面高于旧版，重点拉升 Plan1 | 100%（参考上界） | 明显突破单估值天花板 | 严控在预算内 | 记录 |

> *注：若仍存在极少数触发引擎未支持效果的新路线，必须显式计入失败并单列原因，不从分母剔除。

---

## 5. 风险点与应对预案

| 风险点 | 具体影响 | 应对措施 |
|---|---|---|
| CLI 冷启动耗时侵占 `fast` 预算 | Node + YAML 加载耗去 0.5~1s，导致 CLI `fast` 几乎无时间搜索 | 区分纯搜索预算与进程墙钟；考虑 Master 预编译二进制/JSON 快缓存或常驻求解服务供高频调用 |
| 现有 22,845 池低 PL 样本过少 | 难以真实检验低解锁等级卡组的绝对胜率 | 先用 M0.1 普查摸底；不足部分结合 `AuditionMid1` + 真实低 PL 被动捕获 + 受控合成集（用 `strong` 作上界）补齐 |
| 同卡去重破坏 Soundness | 某张看似相同的卡实际上受手牌位置/UID/附魔指向影响 | 去重前严格校验卡实例全部可变字段与是否存在位置/指向性附魔；用全量单测 + 独立回放兜底 |
| 估值过度复杂反而拖慢吞吐 | 新估值更准但慢 3 倍，反而削弱 `fast` 挡位表现 | 先完成 M2 热路径预编译再叠 M3 估值；每项新特征必须同时测“单次调用耗时”和“固定时间下的最终得分” |
| 多 Worker 并发测试互相抢 CPU | 验收时并发跑多场导致每场真实算力缩水，数据失真 | 延迟与 `strong` 质量验收一律串行逐场测量；并发批跑仅用于粗筛或回归连通性检查 |
