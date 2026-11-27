# コンテスト回放的记分/增益审计（2026-09-30 深夜）

现场：`$GAKUMAS_BEPINEX/gakumas-contest/20260930-030345/events.jsonl`
考试：`hrnm`，`examType=Contest`，`stepType=AuditionMid1`，`limitTurn=10`，K=7（`calibrateK` 标定），
10 回合 16 手（`cli.js audit-effects --k 7 --exam hrnm`）。

## 1. 好調 = 单一池（本次的决定性修改）

`ExamParameterBuff` 在日志里是**一个数**（剩余回合）：

| 回合 | 日志行 | 事件 |
|---|---|---|
| T4 | `0 → 3` | `parameter_buff-02` |
| T5 | `3 → 7` | `天賦の才`（+4） |
| T6 | `5 → 8 → 11` | 一手内两次授予 |

独立状态栈（每条授予一个 status，各自减 1、短的那条到期就整段消失）在 T7 起把总和从 10 掉到 6，
而池模型只按回合 -1。**行为证据**（不依赖数值口径）：T8 打出 `破竹の勢い`
（`playProduceExamTriggerId = e_trigger-none-parameter_buff_up-8`，
`fieldStatusTypes=[ProduceExamFieldStatusType_ParameterBuffUp]`，`fieldStatusValues=[8]`，
文本「好調が8ターン以上の場合、使用可」）⇒ 当时 gauge ≥ 8。栈模型给 6（拒打 ⇒ 回放停在 T6），
池模型给 9（合法）。改成池后 16 手全部走完，T5/T6/T7 的好調 gauge 逐手相符。

改动：`lib/engine/enchants.js applyStatusEnchant()` —— `kind === 'parameterBuff'` 时把 `turns` 加到既有池
（`value` 取 max），不再 push 新 status。

## 2. 记分公式（定案）

`審査値 += ceil(gain × permil_turn / 1000)`，`permil_turn` = 该回合ターン类型的 `{attr}BonusPermil`
（本盘 T1/T4/T5/T6/T10 = 27750 visual，T2/T7/T9 = 18530 dance，T3/T8 = 7780 vocal）。

两条 100% 命中（无任何其它效果参与）：

| 手 | 引擎 gain | 计算 | 日志 |
|---|---|---|---|
| T3 `アピールの基本` | 15 | 15×7.78 = 116.7 → 117 | 117 |
| T3 `サポート` | 12 | 12×7.78 = 93.4 → 94 | 94 |

其余 5 手的差全部可以写成「同公式 + 另一个整数 gain」：

| 手 | 日志審査値 | ⇒ 隐含 gain | 引擎 gain | 引擎偏差 |
|---|---|---|---|---|
| T4 `シュプレヒコール` | 306 | 11 | 12 | +1 |
| T6 `挑戦` | 1582 | 57 | 59 | +2 |
| T6 `シュプレヒコール`（两次带 8‰ 的 `AddBuff`） | 1500 = 750+750 | 27×2 | 30×2 | +3/次 |
| T7 `試行錯誤`（「パラメータ+8（2回）」） | 1520 = 760+760 | 41×2 | 56×1 | −26/合并 |
| T9 `アピールの基本` | 927 | 50 | 53 | +3 |

⇒ 误差在**参数增益链**（lesson/パラメータ 效果语义），不在记分模型。

日志里 `AddBuff:ExamLessonBuff` 的观测：T4 一手 `5 → 10`、T5 `10 → 13`、T6 `12 → 14`、`14 → 19`、
`19 → 24`、T7 `12 → 14`、`14 → 19`、T9 `19 → 24`、T10 `24 → 26` —— 是**加算型 lesson 加成**的累计。
`試行錯誤` 的 +8 在 T7 按 ×5.125 结算（41），既非平加 8，也非引擎当前的 ×7 且只结算 1 次。

## 3. 权威表里的逐回合倍率表（线索，暂未接入）

* `ProduceExamBattleConfig`（680 行）：`Id`、`Turn`、`Vocal/Dance/Visual`（观众数）、
  `ProduceExamBattleScoreConfigId`、`{attr}Excellent/{attr}Bad`。
* `ProduceExamBattleScoreConfig`（4329 行）：`Id`、`Parameter`（阈值）、`VocalPermil/DancePermil/VisualPermil`。
* コンテスト相关：`p_exam_battle_score_config-competition_pre_stage{1,2,3}`、`...-competition_static`
  （6 档阈值，`p=1800/3600` …）、赛季表 `...-contest-season_027/029`（`p=2500` 处强势属性 27750‰）。
* 本盘考试的 `{vocal,dance,visual}BonusPermil = 7780/18530/27750` 用「ターン类型取用」已精确复现
  T1–T3，故先保持现口径，把查表列为后续线索（多属性考试/正式赛季可能需要）。
* 赛季表 p=2500 的强势属性值恰为 27750‰，与本次 `visualBonusPermil` 同值 —— 值得在正式赛季考场复核。

## 4. 未解项

* T4 `距離感` 费用分摊：日志体力 `37 → 38`（+1），引擎 +4（4 点全走 `blockableCost`）。
  日志口径是「1 点被元気吸收、3 点走体力」。`CalculateDamage` 的位移已反编译在案，独立跟。

## 5. 增益链的下一步线索（本轮实测，尚未定案）

把每手的隐含 gain 除以卡面的参数值（`deck` 行 `upgradeCount/customizeCount` 已知，卡面文本取 master）：

| 手 | 卡面值 | 隐含 gain | 比值 |
|---|---|---|---|
| T3 `アピールの基本`（+9） | 9 | 15 | **1.667** |
| T4 `シュプレヒコール+`（+6，`集中消費3`） | 6 | 11 | 1.833 |
| T6 `挑戦`（+25，要好調） | 25 | 57 | 2.28 |
| T6 `シュプレヒコール+` | 6 | 27 | 4.5 |
| T7 `試行錯誤`（+8 2回） | 8 | 41 | 5.125 |
| T9 `アピールの基本` | 9 | 50 | 5.56 |

比值单调增长 ⇒ 乘数来自**累积状态**（集中/lesson 系 + 好調 ×1.5 + stance 倍率），不是固定系数。
`p_exam_setting-1` 的 stance 倍率（权威行）：集中 step1 ×2.0 / step2 ×2.5，温存 step1 ×0.5 / step2 ×0.25，
全力 ×3.0；`examParameterBuffPermil = 1500`（好調 ×1.5）。T3 的 1.667 与这些都不合 ⇒ 仍缺一项
（候选：`ExamLessonBuff` 的实际语义——日志里它按 `5→10→13→14→19→24→26` 递增，形态像**集中计数**而非
倍率；以及 contest 特有的补正）。引擎当前 gain 与隐含 gain 的差是 ±1–3 的**整数点**（T9：引擎 53 vs
隐含 50），说明只差一两个状态点的累积口径，不是公式形状问题。

判定入口（离线即可）：`lib/engine/gauges.js calculateAddingParameter()` 打印 `value / 集中 / lessonAddMultiple /
stanceMul / buff` 五项，与上表逐手对齐即可定位。

## 6. 结论：五处 審査値 差 = 两张卡各缺一条「非体力コスト」+ 多次效果被并成一次（2026-09-30 深夜）

上一节把差定位到「引擎的 集中 比现场高 1–2」。本轮把差额的来源定成了两条**可复现的引擎缺陷**，
修完后同一场 16 手的 `審査値` **逐手全中**（`check-contest-effects.js` 只剩 1 条体力分摊 + 好調/使用数
的 gauge 口径差）。

### (1) 集中コスト（`costType = ExamCostType_ExamLessonBuff`）完全没有实现

权威 master 行：`p_card-01-act-2_001#0 costValue=3`（卡面「集中消費3」）、`#1 costValue=2`。
现场日志的**绝对值**把实际消费钉死在 1：

| 事件 | 日志 | 推理 |
|---|---|---|
| T3 两手 gain 15 / 12 | `Parameter 0→117 / 117→211` | 集中 = 6（15 = 6+9，12 = 6+6，均无好調） |
| T4 `シュプレヒコール+` | `Parameter 211→517` = 306 = 11×27.75 | 11 = (6−c)+6 ⇒ **c = 1** |
| T4 `距離感+` | `ExamLessonBuff 5→10` | 6−1+5 = 10 ✓ |
| T5 `天賦の才+` | `ExamLessonBuff 10→13` | 10+3 = 13 ✓ |
| T6 `挑戦` / `シュプレヒコール+` | 1582 / 1500 | 57 = (13+25)×1.5 ✓；27 = ((13−1)+6)×1.5 ✓ |
| T7 `試行錯誤` / T9 `アピールの基本` | 1520 / 927 | 41 = (19+8)×1.5 ✓；50 = (24+9)×1.5 ✓ |

c = 1（不是 master 的 2）的原因也在 master 里：该副本 `customizeCount=1`，候选 grow 是
`g_effect-cost_lesson_buff_reduce-1`（`CostLessonBuffReduce` value 1）与一个 effect_add。引擎对**歧义
特别指導**不猜，若现场只保留 `customizeCount`，检查器可显式用 `--infer-customize` 枚举
`ProduceCardCustomize` 的合法组合；这会被报告为 `EXACT(inferred)`，不伪装成 capture 自带输入。

实现：`lib/engine/gauges.js cardStats()` 增加 `concentrationCost`（`costType` 判定 + `CostLessonBuffReduce`
grow 递减），`playCard()` 在**效果之前**扣（卡自身的パラメータ gain 读的是扣后值），并在不足时拒绝出牌
（与好印象コスト同形），`forecast().playable` 同步。

### (2) 「パラメータ+N（M回）」被并成一次增益

`ExamLesson` 的执行器写的是 `addParameter(v1(e) * count(e))`，而其余 `ExamLessonDepend*` 执行器早就是
`for (i < count(e)) addParameter(gain)`。现场日志给出裁决：T7 `試行錯誤`（+8（2回））在 dance 回合写下
**两条** `Parameter 3599→4359 / 4359→5119`，各 760 = 41×18.53 ⇒ 41 = ceil((19+8)×1.5) 两次，
而不是 ceil((19+16)×1.5) = 53。改为逐次结算后 T7 全中。

### (3) 修完后的现场对拍

```
plays compared: 29 gauges | mismatches 1 | absolute-offset shifts 4 | ...
DIFF T 4 p_card-01-ido-3_017  gauges 2 -> stamina log 1 engine 5        <- 未解（见下）
DIFF T 6 p_card-01-men-3_006  ... playableValueAdd (absolute offset) log 1 engine 2
DIFF T 6 p_card-01-act-2_001  ... parameterBuff (absolute offset) log 11 engine 13 | playableValueAdd log 2 engine 4
DIFF T 7 p_card-01-men-2_037  ... playableValueAdd (absolute offset) log 1 engine 1
```

* 五项 審査値 差（T4/T6/T6/T7/T9）**全部消失**。
* 剩余 1 条硬差 = T4 `距離感+` 的体力净变化（log +1，engine +5）。master：`ExamStaminaRecoverFix 5`、
  卡费 4（`stamina`），温存系 stamina 倍率（`examPreservationStaminaMultiplePermil1/2 = 500/250`）在案。
  ⇒ 恢复/收费的顺序与倍率还没吻合，列为独立项（`CalculateDamage` 位移已在 `out_full.c`）。
* 好調（+2）与使用数（+1/+2）的 offset 漂移：两者的**增量**都对，漂移出现在回合边界——
  日志把回合开始的效果（`次のターン` 计时器、回合状态 tick）记在后一张牌的 cell 里，而好調池每回合的
  -1 与 `天賦の才+` 的 `ExamEffectTimer`（下回合 +1 使用数）在两侧的**归属时机**不同。
  这是口径差不是数值差，但仍是待收紧项（已由检查器的 `absolute-offset shifts` 单列，不混进 mismatches）。

## 7. 竞赛有限生命周期与回合末体力口径（2026-10-01）

两项实现已按竞赛现场证据收紧：

1. `ExamStatusEnchant` 的有限 `effectTurn` 现在作为未来触发次数传入 enchant 注册；显式的道具 `effectCount` 与卡源 `triggerCount` 仍优先。无限值（`-1`/`0`）不设上限。
2. 竞赛回放、竞赛检查器与 `lib/run-setup.js` 的回合末体力恢复默认值为 `0`。`hrnm@10` 的 T5 `距離感+` 体力行因此与现场对齐；master 默认不由此改写。

验证：

```text
hrnm@10 seed=238470158 K=7: 37 gauges, mismatches 0; v1184/d5192/vi10686 = game 17062
kcna@10 seed=941707359 K=7: 30 gauges, mismatches 0; v353/d7370/vi28583 = game 36306
```

命令均使用 `--deck-from-log --infer-customize --json`，输入为 `20261001-025952` 竞赛采集，未启动游戏。

## 8. 百分比体力回復上限：旧日志推断已撤销（2026-10-07 更正）

2026-10-01 曾由 battle-log `Stamina 38→43` 推断 `ExamStaminaRecoverMultiple` 不截断。这是效果量日志，不是执行后的实际体力；不能据此证明越过 `maxStamina`。

`20261007-144451` hrnm（seed `1181937243`）的原生 post-pop checkpoint 证明百分比恢复同样截断：最大体力 42，恢复后体力仍为 42。引擎统一使用 capped `recoverStamina`，删除 uncapped 路径；回归同时覆盖恢复上限、后续体力依存得分与恢复禁止状态。

## 9. 新采集的洗牌态与检索移动修正（2026-10-02）

新采集 `20261002-010120` 暴露了两处会把整条牌流错开的模拟器缺陷：

1. `setUpExam.randomStateSeq` 是 `SetUpExam` 暴露的**洗牌入口**状态，不是洗牌完成后的状态。它满足
   `x^K(seed)`（例如 `hrnm@10 / seed=1509260170`：`K=7`、状态 `3715494179`）。回放现在从该状态直接执行
   Fisher–Yates，并把洗牌后的 RNG 位置传给后续效果；旧实现先回退牌长步数，首手以外的牌流因此错误。
2. `ExamCardMove` 的 `pickCountMin/Max=0/0` 不代表只移动一张。`p_card_search-ssr-random-deck_grave-3`
   的 search row 有 `limitCount=3`，天賦の才现场也记录了 3 张 `CardAdd -> DeckFirst`。处理器现在在效果行没有显式
   张数时使用 search row 的 `limitCount`，并保留非 Random 移动的 1 次 RNG 消耗。

证据：`hrnm@10 / seed=1509260170` 的 T2–T5 抽牌与引擎逐项一致；T1 是预发手牌，`--dump-hand` 的 draw trace 按既有口径不记录它。
该行的 forced draw 从 9 降到 4。规则回归 `check-re-rules.js` 通过新增的 search-limit handler case；新采集全量
`check-captures.js --json` 仍显示 6/18 clean `EXACT`、9/18 `FORCED`、3/18 `DIVERGES`，所以墓地回收和剩余
中途效果差异仍是未决项，不能把这批数据宣称为全量验收通过。

## 10. 好印象回合边界与道具发動回数（2026-10-02）

两处状态生命周期现在按执行点处理：

1. `endTurn()` 先以当前回合的好印象结算回合末審査值，再在进入下一回合后消耗 1 点；因此没有出牌的空回合也会消耗，下一回合首牌读到的是衰减后的值。衰减不再在 `playCard()` 内延迟，也不需要检查器人为修正 delta。
2. `ExamItemFireLimitAdd` 既保留状态池供后续 `useItem()` 注册预算读取，也立即给已注册且有限次数的 `fromItem` enchant 增加剩余 charges；无限次数 enchant 不受影响。

验证：`check-re-rules.js` 通过回合末好印象、空回合衰减与已注册/后注册道具两组回归；`hrnm@10 / seed=238470158 / K=7` 的竞赛效果检查为 36 个 gauge、0 个 mismatch，模型与真值均为 `17062`（vocal/dance/visual = `1184/5192/10686`）。

## 11. 全力入场成长与回合边界卡源附魔（2026-10-03）

`hmsz@8 / seed=1789936154` 暴露了两个相互叠加的时序点：自动全力入场也必须触发卡源的 `ExamStanceChangeCountInterval`，而過剰温存→全力的主动技能 `LessonAdd +10` 要在入场回合的当前牌结算后才对后续牌生效。前者让 `総合芸術+++` 的 `+20` 在回合边界计数，后者避免 T5 当前牌被提前加成。

引擎现在使用 `p_card_search-active_skill-deck_all` 绑定目标范围，并在下一次 `endTurn()` 的当前牌离手后应用成长。该场检查结果：26 gauges、0 mismatches；模型与现场均为 `27100`（vocal/dance/visual = `20571/4648/1881`）。

## 12. MainStart 特別指導输入与回合依赖修正

竞赛 `examCheckpoint` 的 MainStart 池快照可能把已成长卡的 `customizeGrowEffectIds` 写成空占位，而且原生复制卡可能换 GUID。`lib/contest-replay.js` 现在先按 GUID 精确合并，再对唯一的 `{id, upgradeCount, customizeCount, fixedDeckOrder}` 输入回退；多个不同成长候选仍保持未解析，不猜路径。

`LessonDependBlockAndSearchCount` 的检索数在一次原生 ceil 前合并：`ceil(block × rate × matchingLostCount)`，不是每张 Lost 卡分别 ceil。`jsna@12 / seed=1538826183` 的 T8/T10/T12 回合窗口因此从 `959/1986/6766` 对齐到现场的 `958/1984/6682`，最终 `78278 = 78278`。

## 13. 追加回合与好印象边界

当前 capture 的原生顺序证明 `ExamExtraTurn` 只延长 horizon，不抑制下一回合的 `ReviewStatusEffect.SpendTurn`：`hrnm@12 / seed=293571850` 的 T2 `私がスター+` 后，T2 末好印象 8 在 T3 首卡前读为 7。引擎移除 `_extraTurnPending` 的免衰减分支后，该场从 `53354` 对齐到 **`52928 = 52928`**；规则回归同步改为验证额外回合边界正常衰减。旧的 `seed=1458564991` 记录把该边界误记为免衰减，现不再作为当前语义证据。


## 14. 有限附魔回合数

有限 `EffectTurn=N` 的 `ExamStatusEnchant` 包含授予回合，预算为 `N+1` 次触发；显式 `EffectCount` 仍优先。`hski@10 / seed=412657879` 的 upgrade-1 `EffectTurn=5` 因此覆盖 T4–T9 六个回合末 lesson，现场与模型最终均为 `12962`。

当前 2026-10-03 contest capture 的严格结果：`check-captures.js --json` 统计 **5 EXACT / 7 FORCED / 0 DIVERGES**（12 条带 native battle log 的 replay）。命令退出 1 是因为 FORCED 与未覆盖的输入仍存在；FORCED/DIVERGES 不是通过，剩余场次的牌流、回收或其它现场输入差异仍需单独证据。

## 15. 道具 StartPlay 触发回合绑定（2026-10-04）

竞赛 battle log 的 `Item` cell 是道具 enchant 实际触发回合的原生身份。回放器此前只在属性倍率不明确时传入这些回合；无 lesson 条件的 `StartPlay` 道具会因此在首张牌上提前触发。`lib/contest-replay/effects.js` 现在始终把 capture 中记录的 `Item`/卡内 Item detail 回合传给 `fireTurns`，仍只注册每个道具一次，不复制道具效果。

对 `jsna@10 / seed=590561692` 的当前 capture，首个 `pitem_00-3-264-0` 的卡移动从 T1 错触发修正为现场 T3；逐回合牌流在 T1–T5 对齐，forced draw 从 5 降到 2。T6 之后仍有墓地回收/牌流差异，故没有把该场标成 EXACT。

## 16. 同名卡的特別指導身份与元気獲得禁止时点（2026-10-04）

`battleLog` 的 Card cell 只记录卡 ID 与 upgrade，不能区分同名同等级但特別指導不同的卡。`lib/contest-replay/effects.js` 现在读取同一 sequence 的首个 `Main` checkpoint 作为每回合手牌身份提示；若回放把另一张副本抽进手牌，会从 deck/grave/hold/lost 交换匹配副本后再执行。路径不唯一时不猜成长组合。

已确认两项时序：

1. 捕捉到的 `LessonAdd` / `LessonCountAdd` 是卡的固有特別指導，必须在该卡自己的 lesson effect 前合并，且不能在 effect 后再次应用。`jsna@10 / seed=590561692` 的 T8 `p_card-01-act-2_059`（`+3`、次数 `+1`）现场输出两条相等 Parameter 行；此前引擎只输出一条，下一张同名卡错误地继承成长。
2. `ExamBlockRestriction` 的状态行虽携带 `effectTurn=2`，现场该卡的下一回合仍可再次获得元気；引擎将其作为当前回合剩余时间的限制，并在回合边界清除。

验证：`check-re-rules.js` 通过；该场 `check-contest-effects.js --json` 为 36 gauges、0 mismatches，model/game 均为 `17312`（vocal/dance/visual = `7716/6203/3393`）。仍有 1 次 forced draw，因此这是效果对拍通过，不是牌流全量验收。

## 17. 原生开场快照与异步日志身份收紧（2026-10-04）

`MainStart` 现在只有在显式 sequence 命中且五个卡池都完整时才可用于回放；无 sequence 的多快照、缺池、非空 Grave/Lost/Hold、RNG/分数/状态差异都会保留快照，不再静默退回重建牌堆。checkpoint 卡复制保留 `guid`、`customizeGrowEffectIds`、`dynamicGrowEffectIds`，并把原生开场的状态附魔、好印象/やる気/集中、全力值和分属性審査値带入回放。

详细日志 UI 会异步发布同一 native identity 的多个快照。`examsOf().logs` 仍保留原始事件用于 coverage；回放、效果检查、诊断脚本和 contest state 生成器改用每个 identity 最丰富且序号最新的一份，避免中间空快照被当成真值。显式 result identity 捕获失败不再按 seed/character 旧兼容路径猜配。

`lib/run-setup.js` 与效果检查共用同一 sequence 的 MainStart 选择，生成的 state 使用原生 hand/deck/grave/lost/hold、RNG、钱包和已生效状态；只有快照与重建牌堆等价时才回退到 shuffle 结果。

`ExamCardMove` 的 search `limitCount < 1` 现在表示无上限；捕获停止后 native identity map 释放，battleResults 写入失败也不会被标记为已写入。


## 18. 出牌完成后的 post-pop 逐牌池对照（2026-10-05）

`lib/contest-replay/effects.js` 现在按同一 `sequenceId` 的 `UseHand` 顺序分组 `play-command-post-pop`，取每组最后一条快照，与 `engine.playCard()` 后的 RNG、资源、分属性審査値和五个卡池顺序比较。快照只作为 native 真值诊断，不注入引擎；`mismatches` 仍只统计既有 battle-log gauge 差异，新增 `postPop*` 字段独立报告牌流/状态差异。

对 `20261005-022805/sequence-7`（`hrnm@10`, seed `5298910`）的离线 smoke：17/17 次出牌有 post-pop 对照，首个分歧是 T5 第 2 张 `p_card-01-men-3_034` 后的 `deck` 前缀；native 为 `心のアルバム+ → 距離感+`，引擎为反向顺序。后续審査値差异由该牌流分歧继续传播。此证据把原先 T6 之后的“卡不在牌池”追溯到第一处分歧，但不把该场误报为 EXACT。

原生 Main/ post-pop 卡对象可能把已成长卡的 grow 数组写成空占位；手牌 hint 只在输入中存在唯一成长候选时回填，路径不唯一仍 fail-closed。

## 19. ExamCardMove 的预搜索 RNG 位置修正（2026-10-05）

第 18 节的 T5 牌池反转已定位并修复：`ExamCardMove` 现在先用不消耗 RNG 的候选存在性查询确认搜索非空，再在 `pickCards` 前执行原生预搜索 RNG。普通非 `Random` 移动消耗 1 次；`p_card_search-ssr-random-deck_grave-3` 额外消耗 1 次；空搜索与 `pickRangeType=Random` 不重复扣除。`candidatesFor(row, true)` 只用于存在性判断，不改变实际候选排序。

同一离线场 `20261005-022805/sequence-7`（`hrnm@10`, seed `5298910`）重新执行 `check-contest-effects.js --exam hrnm --limit 10 --seed 5298910 --infer-customize`：17/17 个 `post-pop` 对照、0 个牌池差异、0 个 gauge mismatch；model/game 总分均为 `11038`，属性均为 `vocal 491 / dance 3633 / visual 6914`。规则回归 `check-re-rules.js` 同时覆盖普通、SSR 额外、空候选和 `Random` 不重复四条边界。

该结果只证明上述固定 capture 的可达回放；其余 capture 的既有未决差异仍按各自检查结果记录，不据此扩展为全量竞赛验收。

## 20. 原生道具触发顺序、机关热意与竞赛设置收口（2026-10-05）

本轮把三类原生输入差异接回模拟器：

1. `MainStart.statusEffects` 已注册的道具附魔不再丢失 battle log 的真实触发回合。检查器按 `pitem_*` 的 master `ExamStatusEnchant` 反解到 trigger，传入 `fireTurns`；同一回合内再按 Item cell 的原生顺序传入 `fireOrder`，`firePhaseEnchants()` 按该顺序执行。jsna@12 的「初星ライト（紫）」因此不再在 T5 多发动一次；同一场 T8/T12 的 `元気の20%` 道具在固定元気+2 后计算，窗口分也对齐。
2. `ExamGimmickEnthusiastic` 在同一回合按原生累加，不再覆盖前一笔；ssmk@8 T6 的 `8 -> 13` 与 lesson 热意基数均对齐。回合边界仍清零。
3. `ExamExtraTurn` 只延长 horizon；下一回合照常执行好印象 `SpendTurn`。多场完整 Contest capture 的原生 TurnEnd→TurnStart 检查点均无通用体力回复，
   因此 checker 与 `make-contest-state.js` 不再把 `ExamSetting.examTurnEndRecoveryStamina=2` 应用到 Contest；显式牌/道具恢复仍执行。

当前 `20261005-133820/events.jsonl` 的离线结果：**263 gauges、0 battle-log mismatches、6/6 native battle-log settlements EXACT**；总分分别为 `9076/54332/50512/52928/16073/12121`，每场三属性分割也完全一致。post-pop 仍是独立诊断口径（110 次中 100 个状态/卡对象差异，主要是 checkpoint 时序与原生 GUID 缺失），不计入上述 battle-log 验收。

规则回归新增机关热意同回合累加/边界清零与 ExtraTurn 正常衰减断言；未把 post-pop 诊断噪声误写成计分失败。

## 21. 全量采集池 527/527 EXACT 收口（2026-10-20）

本轮把采集池从 526/527 推到 **527/527**，并修掉一处会让 `check-captures.js` 假通过的门禁漏洞。

1. **验收门禁修正**（`lib/contest-replay/audit.js`）：`c9a3b3a` 引入的
   `(certified && !stopped && !forced && !forcedReplay && !poolSwaps) ? 'EXACT' : 'DIVERGES'`
   让「总分与属性分吻合但存在逐手 gauge mismatch」的场次也判 EXACT，等于把 per-play 对拍降级成总分对拍。
   已恢复为 `mismatches || postPopMismatches → DIVERGES`。证据：`kllj_10t_197624600_4e1e` 在修复后的
   引擎上仍是 `DIVERGES`（score log 6821 / engine 3920），修 checker 后转 EXACT。
2. **道具 cell 合并归属**（`lib/contest-replay/effects.js` 新增 `splitChainedItemDetails`）：一个 Card cell 的
   `Item` detail 可能携带**多次发动**。`kllj_10t_197624600_4e1e` T9 的 act 卡 cell 同时记录了道具
   `pitem_01-3-346-1` 的两轮 `(Block,Parameter)`，而真正触发第二轮的「眠気」卡 cell 只有 `Message 変化なし`；
   实机 checkpoint（seq 6967/6981）显示道具**每次出牌各发动一次**（含 Trouble），引擎本身是对的，是日志
   把第二次发动合并进了前一个 cell。判据是**数值链**：重复段 r+1 的 `before` 等于 r 的 `after`（`CardAdd` /
   `Message` / `CardDraw` / `TurnAdd` 这类不可加值的行跳过）。语料普查：246 个重复行型 item detail 中
   只有这 1 个是链式的，其余（含 hrnm 1552845239 / 821469001 的多 detail 单轮）不受影响。
3. **其余引擎对齐**：好印象回合末 payout 走完整 `CalculateAddingParameter` 链（集中/熱意加算后再乘系数）而非
   诊断用 `parameterMultiplier()`；`lessonAddMultiple()` 按 float32 逐项累加；StartPlay 强制出牌延迟到回合开始
   序列结束再结算（`drainPendingForcePlays`）；道具开场成长改由 Item cell 的 `CardGrow` 记录回放
   （`applyEntryItemGrows`）；支援卡升级的每回合「已升级集合」从 `SupportCardUpgrade` checkpoint 载入。
4. **两条回合/直接効果判据**（本轮 604 样本全绿的最后两处）：
   - 「直接効果でやる気増加後」的状态变化拍只由**直接効果**的 やる気 增益开启——触发 enchant 自身造成的增益
     （`_activeEnchant` 非空）不再开拍。`hume@12 21285687` T2 的 `sup-3_178` 出牌只有 mental_skill 出牌触发的 +1，
     实机不在这一拍跑 `ido-100_046` 的 mental-skill 送牌，引擎曾提前一拍发动并吃掉随机数。
   - 使用数追加的「本回合有效」按**入手时机**判：回合开始序列（StartTurn enchant / 边界 / 抽牌补牌）发的
     在**本回合末**清掉；回合中的出牌发放则留到下一回合末。`ttmr@10 1636335875` T2 开场就有的 使用数追加
     在 T3 开头已消失，而 `hrnm@10 1424830277` 的 T2 出牌发放（uid14）活进 T3。

当前结果（`$GAKUMAS_EXAM_DIR` = `<BEPInEx>/examcapture`，604 个样本）：

- `node tools/exam-sim/cli.js audit --all -j 8` → **ACCEPTANCE 100% replayed log rows clean EXACT -> PASS**。

两处修改都只提升判据强度或修正日志归属，没有放宽任何验收条件。

## 22. 全量采集池 1711/1711 严格 EXACT（2026-11-08）

本节记录当前验收口径；前文的旧样本数量、诊断性强制牌流与日志触发排程仅是历史调查记录，不用于当前严格门禁。

### 样本处置与验收

原池 1713 个样本中，以下两个缺少原生 battle log，完整目录原样移至相邻的
`<BepInEx>/examcapture-replay-incomplete/`，不删除证据：

- `shro_12t_1758359050_569c`
- `ttmr_15t_1726682840_e8e1`

其余 1711 个完整样本全部保留。实际执行：

```bash
node --max-old-space-size=512 tools/exam-sim/cli.js audit --all -j 4 --save-report
```

结果：`ACCEPTANCE (prediction gate): 1711/1711 replayed log rows clean EXACT -> PASS`，
退出码 0；4 workers 耗时 26.2 秒。各样本的 `audit.json` 已更新，具备来源元数据的样本同时更新
`source.json.audit`。逐手 gauge、全部 post-pop 对照、五类卡池顺序、RNG、总分与三属性分门禁均保留；
没有启用强制换牌、从结果推导成长或跳过失败行。

### 输入、执行顺序与数值对齐

| 范围 | 当前实现与原生约束 |
|---|---|
| 原始回放输入 | `history.js` 解析 ProduceHistory 内的 ExamActions，以 audition、角色、种子、回合数唯一匹配；保留 UseHand、Drink、TurnEnd、Select 的完整有序游标，包括空选择。错序不得消费后续选择。MainStart 已包含的开场选择与移动效果预算随初始边界同步。 |
| 缺失历史的旧采集 | 自身历史优先；仅缺失时检查同池同角色/种子/回合数的相邻采集。比较规范化初始输入、setup RNG 和所有有序 pre-pop 命令输入，以初始牌组槽位对应重新生成的 GUID。只忽略采集信封字段、支援卡非考试 levelLimit 和技能 ID 排列；未知卡身份、输入差异或多个历史冲突均拒绝恢复。旧 `jsna_12t_2139179463_4551` 因输入等价恢复选择，不删除样本、不复制结果状态。 |
| 移动与选牌 | 原始选择下标指向候选序列；随机抽选遵循原生排序与 RNG 消耗。跨牌池移动先按来源池分组，再插入目标池。Hand/Hold 移动效果在到达时触发，同一张卡每回合只执行一次；弃牌重抽立即结算到达效果，不等下一次出牌。删除离手时补触发的旧路径。 |
| 生成与支援升级 | 手牌满时生成卡直接进入 DeckFirst，不触发 Hand 到达效果或支援骰；批量生成先插入溢出后缀，保留顺序，再处理可入手前缀。每次合法移动按原生恢复临时支援升级；由附魔引出的卡源到达效果使用自己的支援 RNG 上下文。 |
| 成长与消耗 | 卡牌成长先合并到原有数值操作数，再执行倍率、取整与触发钩子；BlockAdd 不给没有元气效果的卡凭空生成效果。费用、全力值、姿态成长与成长使用次数遵循原生的作用范围和生效时点。 |
| 状态与附魔 | 持续时间、重复结算次数、同类状态累加、姿态锁定、全力进入/离开回调及机关条件快照按原生顺序执行。附魔计数的递增条件与效果阶段的整除触发判定分开，不用后验状态改写前置判定。 |
| float32 边界 | 状态倍率按插入顺序逐项 float32 累加；在原生要求的位置截断/向上取整。例如好印象 `105 × 1.2f` 为 `126.0000076f`，原生结算为 127。 |
| 显示日志归属 | 饮料之后的 MoveCard 数值归饮料，不并入前一张卡。错位的卡前附魔 detail 只有在捕获 UID、最近状态快照、master 触发条件共同证明当前卡不匹配且下一张卡匹配时才重新归属；不修改 gauge 比较。 |

### 原生证据与回归

复用 `tmp/ghidra-task/work/gakumas.gpr` 的已分析 `GameAssembly.dll`，使用现有
`DecompileTargets.java`、`-readOnly -noanalysis`，未重新导入或重建用户工程。
本轮关键函数包括 `PickCardPositionListImpl`、`ExamPlayLogSimulator.OnEffectSelectParameterAsync`、
`ExamSequence.InsertMoveEffect`（`0x1824EE7B0`）、`ExamCardData.SpendTurn`（`0x18266FED0`）、
`ExamCardMoveController.MoveCard`（`0x182675400`）及 `AddCard`（`0x182672760`）。

离线行为回归位于 `tests/native-boundaries.test.cjs` 与 `tests/replay-history.test.cjs`；
`npm test` 同时运行这些回归和既有模块加载冒烟。覆盖来源池分组、生成溢出/RNG、重抽到达时点、
每回合移动预算、成长操作数、float32 取整、protobuf 边界及严格历史恢复；不依赖实机进程或私有样本文件。
最终执行 `npm.cmd --prefix tools/exam-sim test`：44/44 通过，模块加载输出 `modules ok`，退出码 0。

## 23. 扩充样本池的规则与原生边界对齐

本轮样本池固定为 `E:/DMM/gakumas/BepInEx/examcapture` 的 22,845 个目录，来源均为
`leaderboard-replay`。采集目录只读：不移动、删除或改写样本，不保存 `audit.json` 或改写
`source.json.audit`，不使用 pins、诊断强制对齐或 `--skip-incomplete`。结果文件单独写入
`tmp/tools/exam-sim/audit-aligned-*`；空场次、执行异常和证据缺口均保留在分母中。

### 规则来源

默认加载器先验证完整性与版本一致性。实机 `gakumas-master` 只有部分表时，整源回退到内置
YAML；显式指定的不完整源直接报错，不跨目录、格式或版本补表。当前内置源为
`gakumasu-diff` 提交 `edc305aac3ac0204806c96164ce36fb795ba81e1`，对应本池实际回放执行版本
`3.6.0 / f97e43eb`，`master-info` 识别 309 张表。原始排行榜记录的历史版本不能替代实际
执行版本。卡牌与成长必须来自真实 Master 行，不再从成长 ID 编造缺失规则。

### 已对齐的原生行为

| 范围 | 原生约束与实现 |
|---|---|
| 分数上限与终局 | 输入 `limitBorder > 0` 时逐击钳制分数；原生 `0x286AE30` 检查队列中是否仍有待执行 `PlayEffect`（谓词 `0x28881F0`），不是按卡牌/饮料/计时器类型截断。已排队载荷仍须执行，后继指令是否执行取决于队列边界。正常末回合新增回合须生效。搜索与独立回放共用终局判定。 |
| 末卡日志缺口 | 分数封顶可中断 Turn play 摘要。仅在原生 pre-use 卡牌身份/强化、Card 触发序号、同回合 ExamEnd 及无后继使用/移牌共同证明时恢复末卡；UseHand/UsePool 的 post-pop 不算额外动作。 |
| 原生状态恢复 | 开局快照已是实现后的状态，不再次套用倍率、合并、触发钩子或反减益。蜕变按原生类和剩余回合恢复前后阶段；低迷、热意与计时附魔按原生状态恢复。计时器来源与延迟分别验证；能证明来源但不能唯一确定延迟时，不猜触发回合。 |
| 数值与成长 | 同类倍率按原生剩余持续时间匹配兼容实例，保留 float32 插入顺序；蜕变分别修改已有增益操作数与审查倍率。自定义成长按购买路径重绑定当前强化等级，替换旧操作数贡献并保留已耗次数。持续时间成长在每个根效果/重复之前顺序计算，每步至少为 1，不在授予后重复延长。 |
| 固定费用与课程加算 | 相容的固定费用覆盖合并剩余次数，保留原实例的优先级。课程固定加算的授予与结算共用原生 `IsLessonIconValueEffectType`（`0xF2F4E0`）的 10 类型白名单；纯比例 `ExamLessonDependExamReview` 等不继承该加算。效果类型按实际执行载荷保存与恢复，不借用卡牌名称或外层效果类型。 |
| 开场道具与成长来源 | 同场次 `post-setup / ExamStandBy` 的原始卡牌 GUID 与成长列表区分既有成长和第一回合新增成长。按开场道具前缀→初始动态成长→已触发的开场道具/计时根顺序重建；计时根须有精确 Master 载荷和已推进的原生计数，缺少来源时显式失败。不会读取未来目标、分数或触发回合。 |
| 生命周期与显式输入 | 主动 `endTurn({automatic:false})` 先按当前恢复限制恢复体力，再执行回合末工作；自动耗尽不恢复。上一动作自动换回合不能吞掉新回合的显式空回合输入。支持剩余 0 次边界的原生回合末计时器；热意延期只延长现有池，不预先延长以后新获得的热意；好调依赖效果在没有好调时不结算。 |
| 禁用与触发条件 | 出牌限制按 Master 搜索条件和持续时间生效；元气封印重复授予累加到共享回合池。好调、指针、出牌状态和减耗等存在性条件的 0 表示存在，而非数值 `>=0`；`ConcentrationUp` 指集中指针阶段，不是集中 Buff。 |
| 指针固定与全力 | 全力到期不被指针固定阻止；若锁定禁止重新进入全力，不消耗入场所需的全力值，也不能继续触发仅全力时生效的道具。 |
| 再演与直接来源 | 状态变化触发通过来源附魔执行，Target/isSelf 使用授予者 GUID。每回合出牌间隔从订阅建立后的后续出牌计数；强制牌可继续排入强制牌。普通自身 Lost 移动可触发订阅，附魔载荷造成的 Lost 不递归触发同类订阅。直接やる気增长先执行状态变化钩子，再执行间隔触发；道具、机关与附魔不能冒充直接来源。 |
| 可抵消全力值下降 | 每次下降先消耗反减益，再判断全力值是否为空；仅降低当前值，不改变累计获得值，也不创建可恢复或定时状态。普通下降是否可抵消由 `examFullPowerPointReduceCancelDisable` 决定。 |
| 比例やる気增长 | 百分比增长跳过获得量加成，参数须贯穿效果上下文；普通获得量仍应用加成。 |
| 手札到达与支援卡 | All 移牌和单张移牌均经过原生手札到达支援判定；是否消耗随机数取决于可强化性、属性/步骤、已使用支援及搜索条件，不取决于 pickCount。回合抽牌的到达效果等待 Hold 释放完成；全力退出附魔即使立即重入全力也会执行。支援强化、复原及临时等级变化立即刷新成长操作数。 |
| 开场指针计数 | 从本场 MainStart 之前的原生累计计数与指针变化恢复分类计数；同类阶段提升不重复计数，不能把后续指针变化倒灌到初始状态。道具与附魔来源不触发仅直接变化适用的卡牌成长，包括指定指针与间隔订阅。有限订阅即使次数耗尽仍累计间隔计数，支援强化增加次数后沿用累计计数。 |
| 日志归属与比较 | 严格回放不注入后验 `fireTurns/fireOrder`。合并明细仅凭同场次 GUID 命令、唯一状态 UID、次数或原生移动/载荷证明重新归属；新订阅还须证明在本牌根效果处创建。无 UID 的前置得分/持续时间行须由下一 GUID 的唯一前置区间和执行前快照证明，不能借用后续根效果结果。不改数值行或引擎状态，不确定时保留原始差异。 |
| 强化来源与开场基底 | 只有同场次、目标 GUID 明确且相邻手札等级实际增加的 `SupportCardUpgrade` 能证明临时支援层；开场新建卡同样适用。普通永久强化不能仅因 Input/MainStart 等级不同就当成临时层，离手时只撤销已证明的支援层。 |
| 候选池与效果分组 | `NotLost` 原生顺序为 Hand→Deck→Grave→Hold→Playing；`DeckAll` 在 Grave 与 Hold 之间加入 Lost，同样包含脱离五类池的 Playing。移牌先移除选中对象，再判断容量与溢出；拒绝执行仍须保留合法搜索准备阶段的 RNG 消耗。效果组搜索取可执行卡牌效果及成长新增组，不取描述性卡牌标签。 |
| 回合属性输入 | 旧采集将初始 `TurnTypeList` 截断为 8 项；缺失尾部由初始种子/配置重建并校验已捕获前缀，不按相等倍率猜属性。完整输入列表优先；无法唯一重建时显式失败，不使用未来分数或动作修复日程。 |
| 开场累计体力消耗 | 从同场次最后一个 `post-setup / ExamStandBy` 至首次 T1 MainStart，逐次累加已观察到的体力下降；恢复不抵销累计消耗。该计数贯穿状态加载、生产入口与严格回放，净体力未变也不能丢弃；已知基线但中间记录缺少体力时拒绝部分推算。 |
| 条件快照与回调批次 | StartPlay 条件在 TurnDraw/到达效果完成后统一判定，先锁定整批资格再执行同批载荷。出牌后间隔条件在根效果后、MovePlayCard/Lost 回调前判定，载荷在 Lost 与同级出牌后效果之后执行。回合末强制牌须等待全部订阅、预约、机关和到达回调完成，不能从同批抽牌中提前出队。 |

### 代表性原生证据

- `hmsz_9t_1552959337_1f894093…`：`6218966→6218967` 在锁定期间退出全力并保留 10 点全力值。
  旧实现保留全力，误触发「いつもの持ち物+」，多算 1064；原生最终分为 3581。
- `hrnm_12t_1753969968_ce2224ad…`：T2 MainStart `4063918` 尚无减耗，道具仍有 2 次。
  饮料之前不能触发减耗条件抽牌，否则后续手牌与 RNG 发生分歧。
- `ssmk_11t_293729037_70a4e8af…`：风扇 UID1 在 T11 `6918922` 消耗 `2→1`，T12
  `6918946` 消耗 `1→0`；T12 `6918950→6918951` 得分 `98509→104265`，随后体力 `15→13`。
  显示日志把后一轮数值合入 T11，原生次数和命令确定其真正归属；不是让引擎提前触发来迎合日志。
- `amao_9t_1068561039_7cd7cc8b…`：末卡 `1353366→1353368` 得分 `815→900` 后仍完成元气尾效果；多效果末卡的比较点是最后一个实际执行的 PlayEffect 之前，不是首次封顶之前。
- `hmsz_10t_1355728865_85b40687…`：`494468→494481` 的直接好印象增长由 UID9 触发，随后 UsePool 明确指定授予再演的 `ido-3_208` GUID，不是当前增长来源 `men-2_111`。
- `kcna_12t_1024684758_532a5864…`：`314011` 首张牌建立 UID19，`314030`、`314045` 两张后续牌之后，`314059` 才执行再演；不能使用全局回合出牌序号。
- `hski_10t_1060190515_dc614492…`：主动 TurnEnd `6878876` 时体力 8，TurnEnd PhaseChange `6878877` 已恢复至 10，随后 `6878882→6878897` 再演观察到 10。
- `jsna_10t_1510972652_8128b4a4…`：`5410293→5410298` 当前全力值 `6→4`，累计仍为 6；当前原生 `0x182806C80` / `0x18282C8D0` 证明 effectTurn 不参与执行，反减益先于空值检查。
- `hski_10t_1700133968_54002c8f…`：`2446509→2446511` 在普通获得量 +50% 状态下，比例やる気增长仍为 `68→102`，不是 119。
- `amao_12t_1664453924_691460e9…`：同一次道具的好调 `3→7` 与集中 `7→10` 不是两次重复触发；链周期同时比较明细类型与 effectType。
- `amao_12t_1665790207_643ad9d1…`：UID16 的卡牌使用触发错误显示在 `TurnStartFullPowerTrigger`；`4837760→4837761` 的同 GUID 原生预卡牌效果区间证明全力值 `17→18` 属于当前牌。只移动已证明的日志明细，不写入引擎状态。
- `amao_12t_112694136_b7687688…`：`12070250` 开场卡牌仅有 +25，计时 UID1 再加 4；当前牌内新增的 +2 延迟到后续使用。`ceil((7+25+4+5)×2.5)=103`，按 18.4 倍得到 1896。
- `amao_9t_1003627275_332424dc…`：原始同 GUID 卡牌无动态成长，开场道具 +9 与记忆 +2 后元数据只保留 +9；不能把这份 MainStart 列表当成完整运行期成长账本。
- `shro_10t_1112264940_a054388a…`：T6 `5185008→5185009` 在全力退出并重入时，道具将原 GUID 的 `ido-3_144` 从 Lost 移至 Hold，之后回手并由支援强化；不能压掉退出回调。
- `kcna_10t_287404454_521c3b32…`：`4740291→4740293` 的 All Hold→Hand 到达消耗三次支援随机数。当前原生 `GetInsertEffectResultTriggerCommand` RVA `0x2863A20` 的 HandAdd 分支检查可强化性和支援条件，无 pickCount 门禁。
- `hski_12t_1669636447_68199fed…`：开场温存进入次数影响 T4 机关 +500‰ 和 T6 的第二次进入门禁；T5 两击各 1191，而非 794。T4 道具计时器 `4800453→4800454` 不授予 `act-2_067` 的直接指针变化成长，修正了迟至 T11 才显现的额外 +7。
- `amao_12t_112694136_b7687688…`：T2 末卡自动进入 T3 后，原始历史 `12070473` 明确结束空的 T3。生产入口必须消费这一输入，不能让 `_autoEnded` 冗余调用保护将其吞掉。
- `hski_10t_2131300568…`：初始属性权重 `323/414/556` 与种子重建的日程匹配已捕获 8 项，T9 为 Dance、T10 为 Visual；Vocal/Dance 倍率同为 13310，按倍率猜 Vocal 会将支援随机数消耗从 7 次错算成 3 次。
- `hski_9t_2095916750…`：`1595037` 的 act2001 自身好调为 `24→27`；下一 men0003 的单一前置区间才产生 `27→28`，首次见于根效果执行前的 `1595052`。这行显示在前一张卡的自身明细中，不能因此让其提前生效。
- `ttmr_9t_1118733419…`：`12181246` 的附魔确实将 acc0002 GUID `30dca69c-c993-492c-b59c-aa520cfb9090` 从 Deck 移至 Lost；集中在 `12181244→12181246→12181248` 保持 11。差异来自触发来源门禁，不是候选池缺卡。
- `fktn_12t_1735054331…`：末卡后 `4618304` 好印象 11、得分 612954，`4618317` 结算 +280 得 613234。描述性 Block 标签不能让 act100_010 误触发好印象 +1；原生效果组来自 `0x2A20570→0x27EBDA0` 的可执行效果投影。
- `shro_9t_308902367…`：开场 `6012687` 体力 33，`6012694` 降至 31，`6012701` MainStart 仍为 31。MainStart 之前已消耗的 2 点须进入后续累计消耗课程计算，不能仅恢复剩余体力。
- `ttmr_9t_687718790…`、`ttmr_12t_950760954…`、`ttmr_12t_366680005…`：根效果后的好调分别为 17、19、20，Lost 回调后变为 21、21、22；原生仍执行此前已满足条件的间隔课程。不能用 Lost 回调后的值重新判断资格。
- `hski_12t_1192511066…`：T10 末卡后为 46642，回合末订阅先结算 +1213，随后 `3910047` 才开始强制牌，强制牌结束时为 64591。只比较整个批次的得分会漏掉错误的回调顺序。
- `ttmr_9t_1490114229…`：同 UID10 的无限次数订阅在 T6 `11232282` 好调为 49，衰减后的 T7 Lost 回调在 `11232303` 达到 50。跨回合合并明细须同时证明两张卡的 GUID 移动、相同载荷与精确前后值，不能把后一轮增长重复算入前牌。
- `hmsz_12t_423104169…`：T12 热意 `307→517`；原生 `0x281B6F0` 从 `1.0f` 开始逐实例执行 DIVSS/ADDSS。倍率 `100/1200/1500‰` 得到 `3.80000019f`，`ceil((10+36+9)×倍率)=210`，不是先合计倍率所得的 209；五击各 25019，最终 237253。修正的是倍率累加，不是补终分。

### 已执行验证

2026-11-24，当前完整采集池 **22845/22845 clean EXACT（100%）**，退出码 0，耗时
1568.819 秒。逐目录枚举全部样本，未使用 diagnostic、skip-incomplete、pins、强制卡池或
RNG 修复；采集目录保持只读，报告只写入仓库 `tmp`。此前定向集合的 2024 份样本也全部纳入本轮。

| 计划 | 采集数 | clean EXACT |
|---|---:|---:|
| Plan1 | 7920 | 7920 |
| Plan2 | 8484 | 8484 |
| Plan3 | 6441 | 6441 |

- `DIFFERS / DIVERGES / STOP` 均为 0；空采集、跳过、未完成审计均为 0。
- 完整结果：`tmp/tools/exam-sim/audit-aligned-2026-11-24T10-01-53-439Z/{summary.json,results.jsonl}`。
- 集成回归 `node --test tools/exam-sim/tests/*.test.cjs` 首轮为 415/417，通过项之外的两项是
  新夹具缺少合法起始好印象/元气。修正夹具而不改变断言，并新增热意 float32 消费回归后，
  `node --test tools/exam-sim/tests/native-scalar-wave5.test.cjs` 为 **19/19 通过，0 跳过**；
  其余 399 项已在集成检查中通过。最后的引擎修正随后通过上面的完整采集池复验。
- `buildRun → fromCapture` 使用原始开场来源和完整 protobuf 输入序列，包含中途饮料、
  Select 及显式空回合；不追加终局动作。下列三个完整回放均消费全部输入、自行到达终局，
  `unsupported=[]`，总分与三个属性分全部等于原生结果。

| 角色 / 种子 | 原始输入数 | 饮料数 | 总分 | Vocal | Dance | Visual |
|---|---:|---:|---:|---:|---:|---:|
| amao / 112694136 | 26 | 1 | 56859 | 40708 | 2025 | 14126 |
| kllj / 1651774295 | 25 | 4 | 115865 | 10738 | 18659 | 86468 |
| shro / 308902367 | 14 | 0 | 4575 | 3060 | 1011 | 504 |

## 24. Review 池的历史命令执行语义（2026-11-24）

review 池此前为 **553 EXACT / 18 STOP**，没有数值分歧；18 个 STOP 之前的数值与 post-pop 比较均一致。
9 个停止在资源不足检查，另 9 个停止在使用条件检查。对应原生轨迹均已执行 UseHand、费用处理、
MovePlayCard 和完整 post-pop，说明这些检查错误地把交互准入施加给了已记录命令。

### 共享执行契约与原生依据

当前 3.6.0 `GameAssembly.dll` 的 RVA：

- `ValidateUseHandCard` `0x27DFDC0` 是交互准入，检查可用性、禁用检索、次数和费用足额；
  `ValidateSingleCardCost` 为 `0x27DF7A0`。不能把这一层当成历史命令执行器。
- `ExecuteCardCommandImpl` `0x2861AE0` 在 `0x2861CAA` 排入卡牌使用触发；
  `0x2861D0E` 调用 `IsPlayable`，不满足则跳到 `0x2862011`，只省略卡牌主效果列表。
  使用次数、after-play、移牌和后续命令仍执行。
- `ConsumeCardCost` `0x2860680` 不因资源不足拒绝命令；`ConsumeValue` `0x2818E40`
  与 `ConsumeTurn` `0x2818C80` 将扣除后的值钳到零。
- `ConsumeReview` `0x2818B50` 把实际 `before-after` 加入累计消耗，不记无法支付的部分。
  但 `ConsumeCardCost` 的 `0x2860839` 消耗回调按请求的正费用派发，即使实际扣除为零也不能省略。
  `ConsumeBuffCost` 没有变化时省略的是状态差分记录，不是这条独立回调。

`engine/turn.js` 增加单次调用选项 `{ recorded: true }`，由三个历史回放调用点显式传入。
共享支付、根效果判断、回调、移牌及自动结束回合逻辑不另建一套；正常出牌与求解器仍使用原有准入。
记录模式既不赋予 `free` / `forced`，也不向开场状态写入全局豁免。好印象、集中累计消耗和集中费用日志
只记录实际支付量；没有补资源、改 RNG、挪牌、样本 ID 分支或放宽严格比较。

### 代表性证据

- `shro / 1744004463`：T1 `2884775` 的 `act-3_031` 无好调仍进入 UseHand；
  `2884777` 元气 `8→1`，没有卡牌自身根 PlayEffect；集中触发 `5→6`，
  `2884784` 移牌，`2884787` post-pop 得分仍为 227。
- `amao / 1690732333`：T6 `men-2_037` 费用为好调 2，但只有 1；`972301` 将其扣至零，
  后续根效果与触发照常执行，`972311` 移牌，`972314` 完成 post-pop。不能拒绝，也不能补足费用。
- `hmsz / 345578824`：T7 `act-3_039` 元气不足 7，`4950843` 体力仍 `33→32`；
  主效果不执行，`4950847→4950850` 仍完成移牌与 post-pop，得分保持 19109。
- `amao / 1382877094`：集中费用 3、当前集中 0，`8504826→8504829` 支付后仍为零，
  命令继续执行；不能把零支付误判为整个消耗回调不存在。

### 已执行验证

- `npm test --prefix tools/exam-sim`：**425/425 通过，0 失败、0 跳过**，模块冒烟通过。
  新增 7 项消费行为回归，覆盖条件不满足时的费用/after-play/移牌/自动换回合、部分与零资源支付、
  零支付的消耗回调、实际累计消耗驱动的后续得分，以及记录权限不泄漏到下一次出牌或求解器。
- review 池逐目录严格审计：**571/571 clean EXACT，退出码 0**，13.481 秒。
  原 18 个 STOP 全部通过；`DIFFERS / DIVERGES / STOP`、空采集、跳过、worker 错误均为 0。
  报告：`tmp/tools/exam-sim/review-recorded-2026-11-24T15-07-31-391Z/{summary.json,results.jsonl}`。
- 原主池在本次变更后重新逐目录严格审计：**22845/22845 clean EXACT，退出码 0**，
  1550.102 秒，8 workers；`DIFFERS / DIVERGES / STOP`、空采集、跳过、worker 错误均为 0。
  未启用诊断修复，全部 22845 个目录均进入验收分母。
  报告：`tmp/tools/exam-sim/main-recorded-2026-11-24T15-08-18-388Z/{summary.json,results.jsonl}`。
- 独立生产路径 `buildRun → fromCapture` 只从原始开场构造，直接消费 protobuf 输入，
  不注入后续状态、不追加终局动作。三个代表样本均消费全部输入、自行到达终局，
  `unsupported=[]`，总分和三属性分均等于原生结果。结果保存在同目录 `production-inputs.json`。

| 角色 / 种子 | 原始输入数 | 饮料数 | 总分 | Vocal | Dance | Visual |
|---|---:|---:|---:|---:|---:|---:|
| amao / 1690732333 | 23 | 1 | 16343 | 5118 | 2966 | 8259 |
| shro / 1744004463 | 19 | 3 | 7123 | 3957 | 1980 | 1186 |
| ssmk / 464056356 | 17 | 3 | 21085 | 1882 | 15756 | 3447 |

这些结果对齐的是**当前原生回放**，不证明当前原生分数等于历史榜单分数。
review 的 571 个样本原本均因二者不一致而隔离，其中 206 个历史与执行版本相同；
离线 EXACT 不能据此取消隔离或断言上游差异原因。全部采集文件保持只读，未迁移样本，
未写 `audit.json` 或 `source.json.audit`；本轮报告只写仓库 `tmp`。

