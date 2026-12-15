# gakumas-engine 架构契约

适用于整个仓库。改动前先确定规则、证据、决策和调度分别由谁负责。下列约束优先于历史实验中的做法。若需求必须打破契约，先说明冲突、替代方案和验证方法，获得明确同意后再同步修改契约、实现与测试。不要用模式开关绕过边界。

## 1. 一个规则内核，两个搜索器，一个恢复器

**`seedlock-fast` 是会话策略，不是第三个搜索器。锁种前用 Screen，认证后用 OpenGNRPA，证伪后退回纯 Screen。** `nn` 是单独的公开信息零搜索模式。

| 职责 | 归属 | 边界 |
|---|---|---|
| 规则执行 | [`engine-core/src/sim/`](crates/engine-core/src/sim/) 的 `SimCore<O, S>` | 唯一执行回合、效果、费用、合法性、计分、牌堆和游戏 RNG 的内核。`Engine` / `WireOverlay` 负责构盘与协议投影，不再实现一套规则。 |
| 盲牌决策 | [`search/ismcts.rs`](crates/engine-core/src/search/ismcts.rs) | 统一世界采样、根动作筛选、配对比较与聚合。不同单世界估值器通过 [`WorldEvaluator`](crates/engine-core/src/search/rollout.rs) 选择，不复制根搜索，不调用 Open 的线程或路线管理。 |
| 明牌决策 | [`search.rs`](crates/engine-core/src/search.rs) 与 [`search/route/`](crates/engine-core/src/search/route/) | 普通明牌、锁后滚动规划与后台搜索共用 `search_open_sim`。束搜索、修补、重启是候选生成策略，共用路线验证、排名与精确尾局。 |
| 种子恢复 | [`engine-bench/src/seedlock.rs`](crates/engine-bench/src/seedlock.rs) 与 `seedlock/` | `SeedTracker` 只维护公开证据、估值样本和认证棋盘。不选动作、不持有搜索计划、不决定整局预算。 |
| 会话调度 | [`policy.rs`](crates/engine-bench/src/policy.rs) 与 [`policy/`](crates/engine-bench/src/policy/) | `ObsTracker` 负责阶段切换和动作回执，`OpenPlan` 管理已发命令、后缀和报价，`EpisodeBudget` 管理时间，`HostedSession` 管理请求期间的搜索。 |
| 输入输出 | `engine-corpus`、`engine-bench` 的 Judge / Hosted、`engine-cli`、`engine-ffi` | 分别负责语料与审计、裁判与传输、命令行、C ABI。不得为入口另写规则或求解器。`engine-core` 不依赖这些上层 crate。 |

- 规则差异通过 `RuleProfile`、`SelectDriver` 和 `SimObserver` 表达。相同环境下，裁判、公开重建和候选模板必须采用相同的选牌约束。Local 的 64 项组合上限不得套到 Native 或 Hosted；自动选牌、显式选牌、搜索和重放都要遵守各自菜单。
- `sim/exec` 提供通用状态和效果语义，不依赖搜索策略、线程角色或比赛模式。某种机制是否值得加权、分配搜索通道属于 `search/`。共享采样和特征放在共同上层，不让 Screen 穿透 Open 的私有模块。
- 规则变化必须保持物理卡牌身份、重复项、触发顺序、随机数消耗、浮点取整和可见投影一致。内联容量不是规则上限；溢出走冷路径，不能静默截断。修改 C ABI 时同步维护 [头文件](include/gakumas_engine.h) 和调用方。

## 2. 信息边界与锁种认证

策略只读公开编成、截至当前的观测和己方已执行命令。真实种子、未公开牌序、裁判句柄、后续画面、参考路线和结算分不得进入决策。搜索随机流独立于游戏 RNG，不得由题号、格子或真实种子派生。离线诊断、Oracle 和训练标签不得回流到实战。

| 当前证据 | 允许的行为 |
|---|---|
| 普通 Screen | 从公开牌池用 `DrawStrata` 采样，使用 `FastGnrpa`；不启动种子恢复。 |
| 锁前有至少两个不同且通过公开历史复演的候选 | 用完整候选世界做配对估值，保留各自牌序和 RNG。不得以单个完成的样本决定候选间比较。 |
| 锁前只有零个或一个未认证候选 | 从公开棋盘重新分层采样，不能用孤例充当明牌。锁前仍使用 `AnytimeVote`，不要求和普通 Screen 出同一招。 |
| 全池唯一且完整复演通过 | 仅此时可把认证棋盘交给 OpenGNRPA。没有可执行后缀时走公开决策，不能沿用旧计划的 Select。 |
| 证伪或恢复模型失效 | 清空认证、计划和后台报价，本局余下阶段只用普通 Screen；预算不足时选当前合法的公开启发式动作。 |

认证入口是 [`seedlock/verify.rs`](crates/engine-bench/src/seedlock/verify.rs)。候选身份为 `(seed, burn)`。必须扫完规定区间、对齐最新公开历史、排除其他候选，再严格复演唯一幸存者。**抽样不是认证，未验证不是已排除。**

- 预筛只能用可证明的必要条件排除矛盾。`DealIndex` 和定价短名单只用于提议样本，不得缩小认证全集。超时、未完成分片、截断或不支持的分支必须保留不确定性，无法保全候选时放弃恢复。
- 父命令和按序发生的 Select 是一个执行单元。意图不是回执；隐式选择有歧义时只能由后继公开画面唯一确认物理分支。公开数值纠正只能改可见量，保留隐藏身份和 RNG，并使旧报价失效。

## 3. 路线、并行与时间

- 出手前映射回当前 `obs.legal`。后缀只随确认的父命令推进。跨棋盘复用或接收外部路线时，严格检查首招、逐步合法性、全部 Select、终局和报价；不完整或跳过未知规则的轨迹没有有效终局价，不能当成零分。
- 线程的继承、导入、策略与投票资格统一由 [`LaneSpec`](crates/engine-core/src/search/route/anytime/coordination.rs) 派生。继承旧解或可导入共享路线的线程不投独立票。每条独立通道只占一票；只有已验证的完整续演可以投票，最终更高报价使旧共识失效。
- **同分暂停不是最优证明。** 前台暂停、后台暂停和根穷举证明分开表达。只有当前根在适用目标、完整合法菜单下穷举完成，才能报告 `provenOptimal`；尾段证明不能上推到根。
- 扫描、复演采样、Select、锁前估值、证伪回退、锁后搜索共同受整局余量和单步上限约束。向下传递绝对 `Instant` 截止时间，子窗口只可缩短。最低搜索窗不得续期；耗尽后只允许必要的有界回执核验与缓存复价，不得启动新搜索或推进探索随机流。
- `--wall-ms 0` 禁用后台搜索。启用时，后台只能在已发命令的预测后继上工作，不得发请求或修改实盘。实际回执、画面、菜单和整段重放都匹配后才可采纳报价。计算用时按端到端减 HTTP 再加重叠搜索，重叠只计一次。
- 会话产生类型化事件，Hosted 负责传输与计时，Journal 只记录。不得反读 `Decision.meta` 的 JSON 字段或猜测 `early_stop` 来恢复业务状态。线上 POST 不盲目重发，恢复评测须核对评测身份与已完成回执。

## 4. 改动与验收

1. **重构与调参分开。** 默认保持搜索目标、权重、随机数消费顺序、预算和停止条件。改变决策或停止时机必须单独说明并做对照。不得按题号、种子或已知答案特判，不得用缩短预算、放宽认证、减少合法动作或修改黄金结果掩盖退化。
2. **保护热路径。** 常规仿真、采样和修补复用线程私有缓冲与活动状态，避免逐步 JSON、字符串查找、整盘复制和不必要分配。前缀缓存仅在同根、同过滤、同特征及偏置下有效；不得跨越未重放的 Select 或复用学习后的采样结果。
3. **先验有契约。** 训练只用允许的非核心样本。特征顺序、量化、分桶或数据编码变化时，同步维护 [训练器](scripts/train_seed_prior.py)、[推理端](crates/engine-core/src/search/prior.rs)、模型版本与语义指纹、[双端边界样本](crates/engine-core/src/search/prior_cases.json)。未知动作走启发式；先验不能改变合法性、认证或得分。
4. **按改动选验证。** 跑受影响模块及调用方的测试。规则改动做独立逐步差分；信息边界改动覆盖孤例、部分扫描、歧义 Select 和失锁；调度改动覆盖预算耗尽、报价失效、独立投票及 HTTP 重叠。不得用待测实现重生成自己的预期结果。
5. **得分与性能一起验收。** 搜索或调度变化先用 `bench/seed-probe.json`，早停变化加 `bench/seed-clock24.json`，合并按 `(id, slot, seed)` 去重。与改前二进制同机、同规则包、同题种、同预算、同线程、同构建类型交错串行运行。用 `gkbench trace-check` 独立复判，以裁判实分而非计划报价比较。报告均分、配对几何均比、胜平负、计算耗时和异常；区分同根吞吐与整局早停。披露波动、退化与未测范围，不把小样本外推为榜单结论。

常用入口：`cargo test --release --locked -p engine-core search::`、`cargo test --release --locked -p engine-bench --lib`、`cargo test --release --locked -p engine-bench --test fast_differential fast_diff_lightweight`、`python -m unittest scripts.test_seedlock`。有本地规则包时用 `cargo test --release --locked -p engine-bench --test hidden_order -- --ignored` 验证公开信息隔离。

构建、PGO、轨迹与离线回放命令见 [Seedlock 技术交接](docs/notes/seedlock-v21.md)，规则差分依据见 [SimCore 统一报告](docs/notes/simcore-unification.md)。缺少本地数据时明确注明。默认离线验证；未经用户授权不创建线上评测或提交动作。凭证、原始回放和本机构建产物不得提交。
