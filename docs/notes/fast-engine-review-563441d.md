# `563441d` 审核：FastEngine 与 GNRPA 路线重放

> **历史归档状态**：本报告为针对提交 `563441d` 的历史静态代码审查。所列全部阻断项与规则偏差（R1–R12）已在 `894edf1` 与 `015c753` 中修复并合入主线；原 `fast/` 实现现已演进并统一为 `crates/engine-core/src/sim/`（见 [simcore-unification.md](simcore-unification.md)）。下文保留原始审查文本，其中旧文件路径与行号均指向历史提交 `563441d`。

**结论：不建议按当前实现合入。** `FastEngine::clone` 在正常求解路径上构造了未完整初始化的 Rust 值。独立于这一问题，快速路径还会返回原 `Engine` 无法重放的路线，或在已接受的局面上越界 panic。暂时关闭快速求解入口可以隔离这些风险，但不能修复普通 `Engine` 的状态层回归（R12）。

审核对象：`563441dc7739a376fc2eb0fbd4c4c673a8873008`，父提交 `490aaf2`。以下是该版本的**静态代码审查**；行号均指向被审提交。未运行测试、Miri 或性能基准。提交说明中的 571/571 捕获对齐是作者报告的结果，不是本次复测，也不能证明求解器输出的每条路线均可重放。

## 阻断项

### R1 · P0：克隆返回未完整初始化的 `FastState`

[fast/state.rs:373–385](../../crates/engine-core/src/fast/state.rs#L373-L385) 在 `MaybeUninit<FastState>` 上创建 `&mut FastState`，调用 `copy_active_from` 后直接 `assume_init()`。复制只覆盖头部和活动数组前缀；未使用的 `FastCard` 槽仍是完整类型的一部分，其中包含 `MovePos` 枚举。活动长度为零不等于其余槽位已初始化。每个 [GNRPA worker](../../crates/engine-core/src/fast/gnrpa.rs#L314-L318) 都会克隆根状态，因此不需要异常输入即可进入这条路径。

**修复：** 初次构造直接完整克隆 `self.st`；只对已经有效初始化的目标使用活动前缀复制。用含空尾部、非空尾部的根状态覆盖克隆和随后扩容的路径，并用 Miri 检查；分数对齐不能作为内存安全证据。

### R2 · P1：返回了动作，但没有返回使动作成立的 Select 选择

[fast/exec.rs:3372–3388](../../crates/engine-core/src/fast/exec.rs#L3372-L3388) 直接选定实体卡；[search.rs:2306–2311](../../crates/engine-core/src/search.rs#L2306-L2311) 却给每条命令写入 `selects: Vec::new()`。例如手里有两张牌，效果要求选择一张弃置：快速路径已经移动了一张，原引擎收到同一动作和空选择序列时会返回 [`SELECT_REQUIRED`](../../crates/engine-core/src/model.rs#L583-L599)。这不是搜索策略优劣，而是返回的命令不足以产生所声称的终局。

**修复：** 按提示顺序记录每个菜单的实际候选索引，包括必选以及显式选择零张。未实现记录前，遇到交互式 Select 应返回 `Unsupported`。可复用[同一饮料先保留、再弃置的现有用例](../../crates/engine-core/src/search/endgame.rs#L525-L554)，把局面放在不走尾盘 DFS 的回合，确保验证的是快速路径。

### R3 · P1：没有合法首步时绕过 `root_filter`

[fast/exec.rs:4347–4350](../../crates/engine-core/src/fast/exec.rs#L4347-L4350) 在过滤结果为空时填入 `-1`（结束回合）。空手牌、`root_filter = [0]` 的局面没有符合约束的首步，却可以返回以 `-1` 开头的路线。应返回空菜单并让该分支无解；只有过滤器允许 `-1` 时才能选择结束回合。

### R4、R5 · P1：导入上限与运行时缓冲容量不一致

| 编号 | 能通过导入的局面 | 执行后果及修复边界 |
|---|---|---|
| R4 | 33 个无所有者、均可在同一 `ExamEndTurn` 阶段触发的附魔；[导入上限为 48](../../crates/engine-core/src/fast/state.rs#L9-L13)。 | [`fire_phase`](../../crates/engine-core/src/fast/exec.rs#L1723-L1730) 只有 32 个候选槽，[写入第 33 个](../../crates/engine-core/src/fast/exec.rs#L1775-L1792)时越界。候选和后续队列都应容纳所有已接纳项，或显式回退；不能只修 panic 后再由队列静默截断。 |
| R5 | `handLimit = 17`、当前手牌 16 张、牌库至少一张；[导入只检查当前长度](../../crates/engine-core/src/fast/state.rs#L525-L531)。 | 效果再抽一张时，[`draw`](../../crates/engine-core/src/fast/exec.rs#L2105-L2131) 按配置算出一个空位，写入固定数组 `hand[16..17]` 时越界。应在导入或增大手牌的操作前拒绝无法表示的状态；把抽牌数截成零会改变规则。 |

## 规则与分数偏差

下表每行给出一个可直接转为差分测试的局面。除 R12 外，参照的是同一输入下普通 `Engine` 的动作和状态，而非快速求解器自己的评分。

| 编号 | 触发局面 | 预期与实际差异 |
|---|---|---|
| R6 · P1 | [强制出牌](../../crates/engine-core/src/fast/exec.rs#L3085-L3102)：`p_card-03-men-100_015`，Hold 中两张牌，`PickRangeType_All` 且搜索无数量上限。 | [原实现](../../crates/engine-core/src/turn.rs#L835-L841)用 `0` 表示不设上限，依序执行两张；快速路径用 `sr.limit.max(1)` 只选一张，漏掉第二张的效果。 |
| R7 · P1 | [导入成长费用](../../crates/engine-core/src/fast/state.rs#L771-L781)：一张牌有 `CostReviewAdd(7)`，玩家好印象为零，其余费用可付。 | [普通引擎](../../crates/engine-core/src/growth.rs#L1014-L1033)计入 7 点费用；快速导入未处理该加价，落入 `Other` 后忽略，可能推荐不可支付的牌。未支持的费用类型应回退，而不是按零计价。 |
| R8 · P1 | [实体卡搜索](../../crates/engine-core/src/fast/exec.rs#L805-L817)：基础形态不含 `ExamBlock`，成长后新增该效果，再按效果搜索。 | 快速路径只检查改造次数和基础形态缓存，漏掉成长后的实体卡。已有[实体卡与卡池候选须区别处理的用例](../../crates/engine-core/src/pools.rs#L1915-L1927)；应将它扩展到快速路径。 |
| R9 · P1 | [按搜索数结算](../../crates/engine-core/src/fast/exec.rs#L959-L965)：普通牌堆三个匹配项、`limitCount = 1`，效果为 `ExamEffectPerSearchCount`。 | 快速路径返回 3 而不是 1，连锁效果多执行两次。若 `orderType` 为 `Random`，还遗漏了[原实现按全部候选消耗的 RNG](../../crates/engine-core/src/pools.rs#L670-L686)。测试要比较效果次数和 RNG 状态。 |
| R10 · P1 | [延长 `zeal`](../../crates/engine-core/src/fast/exec.rs#L2835-L2839)：`gimmick_zeal > 0` 时触发 `ExamEnthusiasticTurnAdd`，跨回合后再打加分牌。 | [普通引擎](../../crates/engine-core/src/enchants.rs#L1436-L1448)先转成有限时长状态再延长；快速路径直接返回成功，回合边界清掉加成。反向情况同样重要：[导入已有 `zeal`](../../crates/engine-core/src/fast/state.rs#L910-L912) 只求和值，原本该到期的加成反而持续。两种起点应分别覆盖。 |
| R11 · P1 | [新建卡池](../../crates/engine-core/src/fast/exec.rs#L3254-L3274)：池中唯一的通用卡在 `produceCardBlackList` 中；另设仅有跨计划白名单卡的对照局面。 | 快速路径只按计划过滤，前者会造出禁卡，后者会漏掉 `planIgnoreProduceCardWhiteList` 允许的卡。[普通引擎](../../crates/engine-core/src/pools.rs#L555-L570)同时考虑这两份清单。 |
| R12 · P2 | [普通引擎状态写入](../../crates/engine-core/src/gauges.rs#L263-L294)：连续调用 `set_status_value("parameterBuff", 1, …)`，时长依次为 2、3。 | `audit=true` 保留旧层并追加新层，总时长 5；`audit=false` 覆写旧层，总时长 3。读取总时长的效果因此可能因审计开关而改变得分。关闭快速路径不能规避此问题。 |

## 修复验收

1. **内存安全与容量：** R1 的克隆检查通过；R4、R5 的输入要么完整执行，要么显式回退，均不得 panic、丢附魔或少抽牌。
2. **路线可重放：** 从同一根局面复制普通 `Engine`，用快速求解器返回的 `actions[i]` 和 `selects[i]` 逐步调用 `step_with_selects`，不补选、不改动作。校验首步属于 `root_filter`、每步成功、确实到达终局，最后比较分数、饮料余量、体力和回合。无合法首步时不得返回成功路线。
3. **防止偏差被终局分数抵消：** R6–R11 使用同一初态、同一动作做单步对照，分别比较牌堆顺序、资源、状态时长或 RNG，再比较终局分数。R12 单独对比普通引擎的审计与非审计模式。
4. **区分修复与回退：** 针对每个用例注明预期走快速执行还是 `Unsupported` 回退，避免所有用例实际只跑了普通引擎却被计为快速路径覆盖。上述条件满足后，再比较吞吐量。
