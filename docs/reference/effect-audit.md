# 效果三方对照审计：master 权威值 × engine 实现 × 反编译（单局实测）

范围：单局实际用到的**全部效果**——12 张卡（含本次实际使用的升级版本）、3 条道具直接効果、3 条考试机关。
目标：找出 engine（`lib/engine.js` / `lib/effects.js` / `lib/live-rules.js` / `lib/master.js`）与出货实现不一致的地方。
**本报告只读审计，未改动任何代码文件，未启动游戏。**

## 0. 方法与判定口径

| 项 | 口径 |
|---|---|
| master 权威（卡面数值/体力/费用/描述） | `$GAKUMAS_WIKI_DATA/p-cards/*.json`（`upgrades[].stamina/forceStamina/costType/costValue/descriptions`） |
| master 权威（效果行/trigger/enchant/gimmick） | 游戏内导出 `tools/exam-sim/data/*.json`（`ProduceCard`/`ProduceExamEffect`/`ProduceExamTrigger`/`ProduceExamStatusEnchant`/`ProduceItemEffect`/`ProduceCardGrowEffect`/`ExamSetting`）；字段级 wiki×master 一致性已由 `notes/master-crosscheck.md` §2.1 逐行核对（45/45 相同），本报告不再重复 |
| 反编译 | `tools/ghidra-re/out_full.c`：`Campus.InGame.Exam.<X>EffectExecutor$$ExecuteEffect` 及其调用的工具函数（地址为 VA，行号为 out_full.c 行号） |
| 引擎入口 A（卡牌效果） | `playCard` → `applyEffect`（engine.js:1053 / 746）→ `lib/effects.js` 注册表 |
| 引擎入口 B（道具/机关） | `live-rules.compile()`（live-rules.js:214）把 gimmick 行与 passive 编成 `turnGimmicks` 钩子，由 `applyTurnGimmicks`（engine.js:498）在 `turnEnd`/`turnStart`/`onAggressive` 触发；单局实测走的就是这条（`run-setup.js:73-77`：`statusEffects: []`、`items: []`，即引擎自带的 enchant 注册路径 `registerEnchant`/`fireStatusChangeTriggers`（engine.js:841/900）在单局实测中**完全不执行**） |
| 结论枚举 | `一致` / `不一致(引擎值 vs 应为)` / `未实现` / `未找到证据` |
| 不确定标注 | `[推断]` = 由 RE 代码结构推出但本局无实机采样可判；`[未验证]` = 引擎注释声称已由实机钉住，本次未复算 |

**本局实测锚点**（字段 turn/block/stamina/ent(やる気)/rev(好印象)/judge）：

```
i=1 T1 stam35 ec1                       (夏夜に咲く思い出+ 出牌)
i=2 T1 block11 ent6                     (イメトレ+ 効果)
i=3 T1 block22 stam29 ent10             (ふさわしい、私 発動後)
i=4 T2 block22                          i=5 T2 block20 rev11
i=7 T2 block42 stam25 ent21             i=8 T2 block42 stam23 ent21 rev16
i=9 T2 block62 stam23 ent24 rev16 judge117     ← T2 结束
i=14 T3 ent38 block89                  i=16 T4 stam25 ent43
i=17 T5 ent45 (T4 机关 +2 已生效)        i=18 T5 block133
i=23 T7 ent56                           i=25 T7 block188 ent60
i=30 T9 ent69                           i=31 T9 judge+3404 = round(247×13.78)（T9 机关）
i=45 T13 judge74653（终局）
```

---

## A. 12 张卡（含本次实际升级版本）

### A.1 夏夜に咲く思い出+　`p_card-00-sup-3_152` upgradeCount=1（wiki: stamina 4 / Unknown:0 / Lost）

| 效果 | master 行与值 | engine 实现 | 反编译 | 结论 |
|---|---|---|---|---|
| 卡自身：手牌去向 | `playMovePositionType=Lost` | `playCard` 用 `row.playMovePositionType`（engine.js:1117-1123）→ `moveCard`（engine.js:694） | 未展开（`ExamCardMoveController`） | 一致 |
| 费用 | `stamina=4`、`costType=Unknown` | `cardStats`（engine.js:1248-1260）→ `row.stamina`=4 | `CalculateBuffCost` 0x182431F90（out_full.c:117696） | 一致（实机 i=1 stam 39→35） |
| `ExamCardMove` | `e_effect-exam_card_move-p_card_search-deck_grave-p_card-00-acc-0_002-lost-random-1_1`：`produceCardSearchId=p_card_search-deck_grave-p_card-00-acc-0_002`（该 search 行 `produceCardIds=[p_card-00-acc-0_002]`、`cardPositionType=DeckGrave`）、`movePositionType=Lost`、`pickCountMin=Max=1` | effects.js:110-111：`ctx.movePlayedCard(movePos(e))` → engine.js:727 **把「打出的这张卡」移到 Lost** | `CardMoveEffectExecutor` 0x182449EC0（out_full.c:136200-136219）：`GetSearchCardList(produceCardSearchId, pickCountMin, pickCountMax, …)` → `ExamCardMoveController.MoveCard(该列表, movePositionType, 9, …)`，即**移动被搜索到的卡（眠気）**，与本卡自身无关 | **不一致**：引擎移动 夏夜 自己（且与 `playMovePositionType=Lost` 重复、幂等无效）；应为「山札/捨札里的 1 张`眠気` → 除外(Lost)」 |
| `ExamPlayableValueAdd` | `e_effect-exam_playable_value_add-01`：`effectCount=1`、`effectValue1=0` | effects.js:98-100：`applyStatusEnchant('playableValueAdd', count(e)=1, 1, …)` | `PlayableValueAddEffectExecutor` 0x182457960（out_full.c:147320）；ctor 读 **field 4 = effectCount**（out_full.c:147404+）→ `TryAddPlayableValueAddStatus(1)` | 一致（引擎取 count 正确；`effectCount` 才是数值来源，`effectValue1=0` 无关） |
| `ExamStatusEnchant` | `e_effect-exam_status_enchant-inf-enchant-p_card-00-sup-3_152-enc01`（`effectTurn=-1`）→ `enchant-p_card-00-sup-3_152-enc01`：trigger `e_trigger-exam_play_count_interval-5`（phaseValues=[5]）、inner `e_effect-exam_lesson-0004-01`(v1=4,count=1) | effects.js:138-139 → `registerEnchant`（engine.js:841）；计数在 `playCard` 里 `tickTriggers('ProduceExamPhaseType_ExamPlayCountInterval')`（engine.js:1125），授予回合不计（`pending`，engine.js:866-867） | `StatusEnchantEffectExecutor` 0x18245C490（out_full.c:151425）：按 enchant 行解析 effect 列表后 `TryAddTriggerEffectStatus(..., phase, ...)` → 阶段计数触发 | 一致（结构）；**未实现**：该行 `effectValue1/effectCount` 在 RE 里作为触发次数上下限传入（out_full.c:151495-151505），本行两者皆 0 ⇒ 无差异，但引擎完全忽略这两个字段 |
| inner `ExamLesson` +4 | `e_effect-exam_lesson-0004-01`(v1=4,count=1) | effects.js:49-50：`addParameter(v1*count)` | `LessonEffectExecutor` 0x182454510（out_full.c:144875）：`for i<effectCount: AddParameter(CalculateAddingParameter(effectValue1))` | 一致（count=1；见 D-9 的一般性差异） |

### A.2 イメトレ+　`p_card-02-men-2_008` up=1（wiki: stamina 4）

| 效果 | master 值 | engine | RE | 结论 |
|---|---|---|---|---|
| `ExamBlock` | `e_effect-exam_block-0011` v1=11 | effects.js:62-63 → `calculateAddBlock(11)`（engine.js:247-265） | `BlockEffectExecutor` 0x182448010（out_full.c:134767）→ `CalculateAddBlock` wrapper 0x182431690 → body 0x1824316C0（out_full.c:117328）：`v<1→0`、`元気獲得禁止→0`、`+ ceil(GetAggressive×rate)`（helper `FUN_18095ab58` = ceil） | 一致（实机 i=3 block 11，やる気 0） |
| `ExamCardPlayAggressive` | `e_effect-exam_card_play_aggressive-0005` v1=5 | effects.js:125-137 → `addAggressive(5)`（engine.js:277-282） | `AggressiveEffectExecutor` 0x182446440（out_full.c:133318）→ `TryAddAggressiveStatus` 0x18246B000（out_full.c:174379）：`ceil((ΣAggressiveAdditiveFix + value) × GetAggressiveAdditiveMultiple)`，**不乘 effectCount** | 一致（本行 count=0；全表 16 行 `ExamCardPlayAggressive` 均 count=0） |
| 特別指導 grow | `ProduceCardGrowEffect` 行 `g_effect-aggressive_add-1` = `ProduceCardGrowEffectType_AggressiveAdd, value=1` | engine.js:1200-1218 `applyGrowModifier`：`AggressiveAdd → addAggressive(v)`；pins 经 `customModifiers`（engine.js:1228）注入 | RE：grow 由卡牌数据附加，未见独立执行器（grow 在 RE 中并入卡效果路径） | 一致（实机 i=3 ent 6 = 5+1） |

### A.3 冒険心+　`p_card-02-men-2_101` up=1（wiki: stamina 2）

| 效果 | master 值 | engine | RE | 结论 |
|---|---|---|---|---|
| `ExamReview` | `e_effect-exam_review-0007` v1=7 | effects.js:142-143 → `addReview(7)`（engine.js:405-414） | `ReviewEffectExecutor` 0x182458C60（out_full.c:148244）→ `TryAddReviewStatus` 0x18246FA20（out_full.c:178534）：`ceil((ΣReviewAdditiveFix + v) × GetReviewAdditiveMultiple)` | 一致形状；取整为 `Math.round`（engine.js:407）vs RE `ceil` → 见 D-3（本局实机 i=5 rev 11 = ceil(7×1.5)=10.5→11 ✓ 两种取整同值） |
| `ExamPlayableValueAdd` | `…-01` count=1 | 同 A.1 | 同 A.1 | 一致 |
| `ExamCardDraw` | `e_effect-exam_card_draw-0001` v1=1 | effects.js:102-103 → `draw(max(1, v1))`（engine.js:611） | `DrawEffectExecutor` 0x18244B120（out_full.c:137824） | 一致 [未验证]（README §3.9 声称手牌/山札/lost/randomState 与实机逐位一致） |
| `ExamCardCreateId` | `e_effect-exam_card_create_id-p_card-00-acc-0_002-0-deck_random-1_1`：`targetProduceCardId=p_card-00-acc-0_002`(眠気)、`movePositionType=DeckRandom`、`pickCountMin=Max=1` | effects.js:153-154 → `createCardById(id,'DeckRandom')`（engine.js:669-687）：张数固定 1，位置 `rng.nextInt(deck.length)` | `CardCreateIdEffectExecutor` 0x182449130（out_full.c:135654）：张数 = `GetPickCountMinMax(effectValue1,effectValue2,effectCount,searchId)`（min≠max 时消耗一次 RNG），位置经 `ExamCardMoveController.AddCard(..., movePositionType)` | 一致（min==max==1 ⇒ 不消耗计数 RNG ✓）；落点 RNG **未找到证据**（`AddCard` 未反编译，引擎按实机钉的 `nextInt(len)`） |

### A.4 止められない想い　`p_card-02-men-2_056` up=0（wiki: forceStamina 4）

| 效果 | master | engine | RE | 结论 |
|---|---|---|---|---|
| 费用 | `stamina=0, forceStamina=4, costType=Unknown` | `cardStats`：`(row.stamina\|0) \|\| (row.forceStamina\|0)` = 4（engine.js:1249） | `CalculateBuffCost` 0x182431F90 | 一致（实机 T2 stam 29→25） |
| `ExamCardPlayAggressive` 3 | `…-0003` v1=3 | effects.js:125 → `addAggressive(3)` | 0x182446440 → 0x18246B000 | 一致（实机 i=4→i=7 10→15 = +5 = ceil(3×1.5)） |
| `ExamReview` 3 | `…-0003` v1=3 | effects.js:142 → `addReview(3)` | 0x182458C60 → 0x18246FA20 | 一致（实机 rev 11→16 = +5 = ceil(3×1.5)） |
| `ExamPlayableValueAdd` 1 | `…-01` count=1 | 同 A.1 | 同 A.1 | 一致 |

### A.5 意識の基本　`p_card-02-men-0_012` up=0（wiki: stamina 2 / Grave）

| 效果 | master | engine | RE | 结论 |
|---|---|---|---|---|
| `ExamBlock` 1 | `e_effect-exam_block-0001` v1=1 | effects.js:62 → `calculateAddBlock(1)` | BlockEffectExecutor 0x182448010 | 一致（取整/时序见 D-1、D-3） |
| `ExamCardPlayAggressive` 2 | `e_effect-exam_card_play_aggressive-0002` v1=2 | effects.js:125 → `addAggressive(2)` | AggressiveEffectExecutor 0x182446440 | 一致（实机 i=8→i=9 ent 21→24 = +3 = ceil(2×1.5)） |

### A.6 ゆめみごこち+　`p_card-02-men-2_057` up=1（wiki: costType ExamReview:1）

| 效果 | master | engine | RE | 结论 |
|---|---|---|---|---|
| 好印象费用 1 | `costType=ExamCostType_ExamReview, costValue=1` | `cardStats`：`reviewCost = /ExamReview/.test(costType) ? costValue : 0`（engine.js:1264-1265）；`playCard` 里校验并扣减、计入 `reviewConsumptionSum`（engine.js:1071-1076） | 未在 RE 中定位到「好印象コスト」校验点 | 一致（形状与实机一致：T4 出牌后 rev 29→28；机制细节 `未找到证据`） |
| `ExamCardPlayAggressive` 5 | `…-0005` v1=5 | effects.js:125 | 0x182446440 | 一致 |
| `ExamPlayableValueAdd` 1 | `…-01` | effects.js:98 | 0x182457960 | 一致 |
| 手牌去向 Grave | `playMovePositionType=Grave` | engine.js:1117-1123 | — | 一致 |

### A.7 私は、決して+　`p_card-02-ido-3_140` up=1（wiki: stamina 4 / Trigger aggressive_up-9）

| 效果 | master | engine | RE | 结论 |
|---|---|---|---|---|
| 使用条件 | `playProduceExamTriggerId=e_trigger-none-card_play_aggressive_up-9`（`fieldStatusTypes=[CardPlayAggressiveUp]`, `fieldStatusValues=[9]`, `fieldStatusCheckTypes=[]`） | `playCondition`（engine.js:597-616）：`have >= need`；不满足则 `playCard` 抛错（engine.js:1082） | 判定口径 `Unknown ⇒ ≥N`（`notes/master-crosscheck.md` §2.3/§4.3 + 实机） | 一致 |
| `ExamLessonValueMultipleDependReviewOrAggressive` (プライド5ターン) | `e_effect-exam_lesson_value_multiple_depend_review_or_aggressive-05`（v1=v2=0，**effectTurn=5**）；倍率/上限来自 `ExamSetting p_exam_setting-1`：`…MultiplePermil=20`、`…MaxPermil=500`（= RE 的 `setting[0x2c]`/`setting[0x2d]`，JSON 行内 1-based 第 44/45 字段） | effects.js:151-152 → `applyStatusEnchant('pride', turns(e)=5, 5, 'pride')`；判定在 `lessonPermil()`（engine.js:314-324）：`lesson = 1000 + ΣlessonParameterMultiple + min(cap, gauge×per)`，其中 **`gauge = Math.max(好印象, やる気)`**（engine.js:319） | `LessonDependReviewOrAggressiveEffectExecutor` 0x182453E20（out_full.c:144540）只登记状态(回合=effectTurn)；数值在 `CalculateAddingParameter` 0x182431950（out_full.c:117548-117570）：`iVar12 = Math.Min(GetReview, GetAggressive)`，`fVar26 = Math.Min(setting[45]/1000, setting[44]/1000 × iVar12)` | **不一致**：引擎用 **max**，出货实现用 **min**（引擎自带注释也写「min(好印象,やる気)」，与代码相反）。本局影响见 D-2 |
| `ExamPlayableValueAdd` 1 | `…-01` count=1 | effects.js:98 | 0x182457960 | 一致 |
| `ExamReview` 9 | `e_effect-exam_review-0009` v1=9 | effects.js:142 → `addReview(9)` | 0x182458C60 | 一致（实机 i=11→i=12 rev 16→30：+9×1.5=13.5→14 ✓ 与 `ceil` 一致） |
| `ExamCardDraw` 1 | `…-01` v1=1 | effects.js:102 | 0x18244B120 | 一致 |

### A.8 私がスター+　`p_card-02-men-3_002` up=1（wiki: costType ExamReview:1）

| 效果 | master | engine | RE | 结论 |
|---|---|---|---|---|
| `ExamExtraTurn` | `e_effect-exam_extra_turn` | effects.js:155-156 → `addExtraTurn(1)`（engine.js:818）：`limitTurn += 1` | `ExtraTurnEffectExecutor` 0x18244CB30（out_full.c:139108）：**先 `RemainTurn += 1`，再 `AddExtraTurn(1)`** | 一致（半等价：引擎用「上限+1」代替「残り回合+1」，因引擎时钟是绝对回合号；实机本局 12→13 回合 ✓ i=36 remainTurn 2→3、i=43-45 turn13） |
| `ExamPlayableValueAdd` 1 | `…-01` | effects.js:98 | 0x182457960 | 一致 |
| `ExamCardDraw` 1 | `…-01` | effects.js:102 | 0x18244B120 | 一致 |
| 好印象费用 1 | `ExamReview:1` | 同 A.6 | — | 一致 |

### A.9 アイコンタクトの基本　`p_card-02-act-0_037` up=0（wiki: forceStamina 3 / Trigger aggressive_up-3）

| 效果 | master | engine | RE | 结论 |
|---|---|---|---|---|
| `ExamLessonDependBlock`(1000‰, count=1) | `e_effect-exam_lesson_depend_block-1000-01`：v1=1000, v2=0, count=1 | effects.js:118-124：`gain = Math.round(block×v1/1000 − 1e-4)`；循环 count 次 `addParameter(gain)`；再 `block = max(0, round((1−v2/1000)×block))` | `LessonDependBlockEffectExecutor` 0x182452C00（out_full.c:143691）：`iVar6=block`；`dVar11 = FUN_18095ab58(block×v1/1000 − ε)`（=ceil）；循环 `effectCount` 次 `AddParameter(CalculateAddingParameter(dVar11))`；`block = FUN((1−FloatFromPermil(v2))×block)` | **不一致（取整）**：应为 `ceil`，引擎用 `Math.round`（effects.js:121）；本行 v1=1000、block 为整数 ⇒ 本局同值 |
| 费用/条件 | forceStamina 3；trigger `aggressive_up-3` ⇒ やる気 ≥ 3 | `cardStats` / `playCondition` | — | 一致 |

### A.10 あのときの約束+　`p_card-02-act-3_045` up=1（wiki: costType ExamReview:3 / Trigger aggressive_up-3）

| 效果 | master | engine | RE | 结论 |
|---|---|---|---|---|
| `ExamBlockAddMultipleAggressive` 20/500‰ count=1 | `e_effect-exam_block_add_multiple_aggressive-0020-0500-01`：v1=20, v2=500, count=1 | effects.js:68-69：`add = calculateAddBlock(v1, 1+v2/1000)`（**只算一次**），循环 count 次 `addBlock(add)` | `BlockAddMultipleAggressiveEffectExecutor` 0x182447560（out_full.c:134129）：`fVar11=FloatFromPermil(v2)`；`uVar5 = CalculateAddBlock(v1, fVar11+1.0)`（一次）；循环 `effectCount` 次 `AddBlockFix(uVar5)` | 一致（逐行等价） |
| `ExamLessonDependBlock` 1500‰ | `e_effect-exam_lesson_depend_block-1500-01` | effects.js:118-124 | 0x182452C00 | 一致（取整差异见 A.9） |
| `ExamLessonDependExamCardPlayAggressive` 2500‰ | `e_effect-exam_lesson_depend_exam_card_play_aggressive-2500-01`：v1=2500, v2=0, count=1 | effects.js:144-150：`gain = Math.round(やる気×v1/1000 − 1e-4)`；循环 count 次 `addParameter`；`setStatusValue('enthusiastic', max(0, round((1−v2/1000)×やる気)))` | `LessonDependExamAggressiveEffectExecutor` 0x1824530E0（out_full.c:143923）：`ceil(やる気×v1/1000 − ε)`；循环 count 次 `AddParameter(CalculateAddingParameter(...))`；`SetAggressive(ceil((1−FloatFromPermil(v2))×やる気))`，且「值未变则不写」 | 一致（v2=0 ⇒ 写回同值；取整差异同上） |
| 效果执行顺序 | `playEffects` 顺序 = [BlockAddMultipleAggressive, LessonDependBlock, LessonDependExamCardPlayAggressive] | `master.js:200-224` 按 `effectGroupIds` 重排 → engine 实际顺序 = **[LessonDependBlock, LessonDependExamCardPlayAggressive, BlockAddMultipleAggressive]**（`master.cardEffects` 输出已确认） | — | **与 master 顺序不一致（有意）**：engine 注释给出实机依据（元気 x150% 换算读到的是加成前的元気）。属「已用实机钉住的偏离」，非缺陷；但需注意这是**唯一**被引擎重排的卡 |
| 好印象费用 3 / 条件 やる気≥3 | `ExamReview:3` / `aggressive_up-3` | `cardStats` / `playCondition` | — | 一致 |

### A.11 届いて！+　`p_card-02-act-3_039` up=1（wiki: forceStamina 1 / Trigger block_up-7）

| 效果 | master | engine | RE | 结论 |
|---|---|---|---|---|
| `ExamLessonDependBlock` 4000‰/1000‰ | `e_effect-exam_lesson_depend_block-4000-1000-01`：v1=4000, v2=1000, count=1 | effects.js:118-124：gain=round(block×4)；随后 `block = max(0, round((1−1.0)×block)) = 0` | 0x182452C00：`ceil(block×4 − ε)`；`block = ceil((1−1.0)×block) = 0`，且 `iVar6==iVar10` 时不写 | 一致（元気清零语义 ✓；取整差异见 A.9） |
| 条件 block≥7 | `e_trigger-none-block_up-7` | `playCondition` | — | 一致（实机 T1 元気0 时该卡确实没被打出） |

### A.12 眠気　`p_card-00-acc-0_002` up=0

| 项 | master | engine | 结论 |
|---|---|---|---|
| 效果 | `playEffects` 空、无 trigger、无 enchant | `cardEffects` → 空效果集；出牌只扣体力(0) | 一致（实机 T4/T7/T10/T13 它被抽到手但从未被打出，回合末按 `playMovePositionType=Lost` 丢弃） |
| 手牌去向 | `Lost` | engine.js:1117-1123 / endTurn 未出牌处理 engine.js:1340-1344 | 一致 |

---

## B. 三条考试内直接効果（道具）

三条道具的 master 链（wiki 描述 ↔ `ProduceItemEffect` ↔ `ProduceExamStatusEnchant`）已由 `notes/master-crosscheck.md` §3 核对完毕（3/3 逐字符相同），本节只审**引擎是否逐项落地**。
引擎侧路径：`compilePassives`（live-rules.js:147-197）把 `capture.passives` 编成 `when/turn/every/condition/apply` 钩子，由 `applyTurnGimmicks('onAggressive'/'turnStart')` 触发（engine.js:498-510、440-449）。

### B.1 ふさわしい、私　`pitem_02-3-164-0`

| 项 | master 权威 | engine | 反编译 / 实机 | 结论 |
|---|---|---|---|---|
| trigger | `e_trigger-exam_status_change-block_up-7-exam_card_play_aggressive`：`phaseTypes=[ExamStatusChange]`、`fieldStatusTypes=[BlockUp]`、`fieldStatusValues=[7]`、`effectTypes=[ExamCardPlayAggressive]` | `compilePassives`：id 含 `card_play_aggressive` ⇒ `when='onAggressive'`（live-rules.js:155）；条件来自 `conditionFromTriggerId`（live-rules.js:203-212，**capture 未带结构化 trigger**，故不走 `structuredCondition`）→ `block >= 7` | 口径 `Unknown⇒≥`；enchant 描述「元気が7以上」 | 一致 |
| 次数 | `ProduceItemEffect` `p_item_effect-exam_status_enchant-inf-02-enchant-pitem_02-3-164-0-enc01`：`effectCount=2`、`effectTurn=-1`；实机 `uses=2, isCountLimited=true` | `left = isCountLimited ? uses : Infinity`（live-rules.js:166），`apply` 里 `left -= 1` | — | 一致（实机：T1 只花 1 次；引擎探针同样 T1 花 1 次、T2 花第 2 次） |
| やる気+4 | `e_effect-exam_card_play_aggressive-0004` v1=4 | `actionFromRow`（live-rules.js:131）→ `addEnthusiastic(4)`（engine.js:420-428） | `TryAddAggressiveStatus` 0x18246B000：`ceil((ΣAggressiveAdditiveFix + v) × GetAggressiveAdditiveMultiple)` | **不一致（低）**：`addEnthusiastic` 额外叠加 **熱意**修正（`enthusiasticAddFix`/`enthusiasticMultiple`）且用 `Math.round`（engine.js:426），RE 只读 やる気 系修正且用 `ceil`。本局无熱意修正 ⇒ 数值无差异；实机 i=7 的 +6 = ceil(4×1.5) ✓ |
| 元気+1 | `e_effect-exam_block-0001` v1=1 | live-rules.js:132 → `addBlock(calculateAddBlock(1))` | `CalculateAddBlock` 0x1824316C0 | 一致（实机 i=3 block 22 = 11 + (1+10)：该 +1 在**自身 やる気+4 之后**求值 ⇒ 引擎的 action 顺序 [aggressive, block, stamina]（master `produceExamEffectIds` 顺序）与之相符） |
| 体力消費2 | `e_effect-exam_stamina_reduce_fix-0002` v1=2 | live-rules.js:137 → `stamina = max(0, stamina−2)` | `StaminaReduceFixEffectExecutor` 0x18245B910（out_full.c:150855）+ `ReduceStaminaFix` 0x18243F9D0（out_full.c:127424）：`stamina = clamp(stamina−2, 0, maxStamina)`；**成功后若 好調(Uplifting) ≥1 则 `ReduceUplifting(1)`**（out_full.c:150868-150880） | 方向/数值 一致；**未实现**：RE 的「固定体力消耗同时 -1 回合好調」副作用（[推断] 本局全程无好調 ⇒ 无影响；good-condition 相关无实机采样） |

### B.2 天川ラーメン巡り　`pitem_00-3-010-0`

| 项 | master 权威 | engine | 实机 | 结论 |
|---|---|---|---|---|
| trigger | `e_trigger-exam_start_turn-lesson_vocal`：`phaseTypes=[ExamStartTurn]`、`lessonType=ProduceStepLessonType_LessonVocal` | live-rules.js:154 ⇒ `when='turnStart'`；`attr='vocal'`（live-rules.js:159）⇒ 条件 `e.currentTargetParameter()==='vocal'` | T4 是首个 vocal 回合 | **一致（本局）**；「レッスン = 回合目标属性」是引擎的**假设**，游戏是否用另一套 lesson 序列 **未找到证据**（本局无反例） |
| 次数 | `effectCount=1`；实机 `uses=1` | `left=1` | — | 一致 |
| 效果 | `e_effect-exam_playable_value_add-01`（count=1） | live-rules.js:128 → `applyStatusEnchant('playableValueAdd', 1, 1, …)`（**turns=1**，与 `UsePlayableValueAddCount` 的「当回合消费」语义一致） | — | 一致 |
| 触发时点 | 回合开始 | `applyTurnGimmicks('turnStart', turn)` 仅由 `endTurn` 在 `turn += 1` 之后调用（engine.js:1312） | — | **未实现**：**第 1 回合的 `turnStart` 永不触发**（构造函数与 `run()` 均无该调用）。本局 T1=dance ⇒ 无影响；若首回合为 vocal，天川会漏发 |

### B.3 寝心地は良好　`pitem_02-3-262-0`

| 项 | master 权威 | engine | RE / 实机 | 结论 |
|---|---|---|---|---|
| trigger | `e_trigger-exam_status_change-exam_card_play_aggressive-lesson_dance`：`phaseTypes=[ExamStatusChange]`、`effectTypes=[ExamCardPlayAggressive]`、`lessonType=LessonDance`（**无 fieldStatus 条件**） | `when='onAggressive'`；`attr='dance'`；`cond` 回退为 `always`（`conditionFromTriggerId` 的正则要求 `-card_play_aggressive_<up/down>-N`，本 id 不匹配 ⇒ 只有 lesson 条件） | — | 一致（实机：T1(dance) 触发；T2/T3 的 やる気增益带 ×1.5） |
| 次数 | `effectCount=1`；实机 `uses=1` | `left=1` | — | 一致 |
| 好印象増加量増加+50%(2ターン) | `e_effect-exam_review_additive-0500-02`：v1=500, **effectTurn=2** | live-rules.js:133 → `applyStatusEnchant('reviewAdditive', 500, turns=2, …)`；`addReview` 用 `(fix+v)×(1+Σ‰/1000)`（engine.js:407） | `ReviewAdditiveEffectExecutor` 0x182457B20（out_full.c:147514）→ `TryAddReviewAdditiveStatus`；`TryAddReviewStatus` 0x18246FA20 用 `ceil((ΣFix+v)×multiple)` | 一致（取整差异见 D-3）。实机 i=5 rev 11 = ceil(7×1.5) ✓ |
| やる気増加量増加+50%(2ターン) | `e_effect-exam_aggressive_additive-0500-02`：v1=500, **effectTurn=2** | live-rules.js:134 → `applyStatusEnchant('aggressiveAddMultiple', 500, 2, …)`；`aggressiveAddMultiple()` = `1 + Σ/1000`（engine.js:274） | `AggressiveAdditiveEffectExecutor` 0x182445C50（out_full.c:132987）→ `TryAddAggressiveAdditiveStatus`；`GetAggressiveAdditiveMultiple` 0x182461360（out_full.c:158808） | 一致（实机 i=4→i=9：10→15→21→24，即 ceil(3×1.5)、ceil(4×1.5)、ceil(2×1.5)） |
| **`_isTurnLimited` / `effectTurn` 语义** | `effectTurn=2`（可变长状态）；道具 enchant 自身 `effectTurn=-1` = レッスン中（永久） | `applyStatusEnchant`（engine.js:730-739）：`raw>0 → duration=raw`，否则 **999**（把 -1/0 一律当永久）；`tickStatuses`（engine.js:744-747）**对所有状态** `turns-=1` 并删除 `≤0` | `ExamStatusEffectBase.SetTurn`：`t<0 ⇒ _isTurnLimited=false`（永不递减）；`SpendTurn` 只递减 `_isTurnLimited==true` 的状态（`notes/re-turn-loop.md` §5 已复核） | **不一致（模型层）**：引擎无法表达 `IsTurnLimited=false`；`turns=0` 的行会被引擎当永久（游戏是「登记即 0 回合」）。本局用到的状态回合数均为 1/2/5 且非 0 ⇒ 数值路径未触发；但**递减时点**见 D-6 |

---

## C. 三条考试机关

从 capture/plan 取机关，结构化真值（master `ProduceExamGimmickEffectGroup`，已由 `notes/master-crosscheck.md` §4.3 定位：组 `p_exam_gimmick-tower_001-exam_card_play_aggressive-0001-stage_001` 恰好 3 行）。

| # | 机关 | 结构化真值（master） | 引擎实际路径 | 反编译 | 结论 |
|---|---|---|---|---|---|
| 1 | T4「やる気が5以上の場合、以降、ターン終了時、やる気+2」 | `fieldStatusTypes=[CardPlayAggressiveUp]`, `values=[5]`, `checkTypes=[Unknown]` ⇒ **≥5**；effect `e_effect-exam_status_enchant-inf-…-enc01`(turn=-1) → enchant `…-enc01`：trigger `e_trigger-exam_end_turn` → inner `e_effect-exam_card_play_aggressive-0002`(v1=2) | 文本分支（live-rules.js:236-239）：`when='turnEnd'`、`every:true`、条件 `ent >= 5`、`apply: addEnthusiastic(2)` | inner 效果走 `AggressiveEffectExecutor` 0x182446440 → `TryAddAggressiveStatus` 0x18246B000 | 条件/阈值/时点 **一致**；**apply 用 `addEnthusiastic`（含熱意修正 + Math.round）而 RE 只走 やる気 修正 + ceil** ⇒ 本局无熱意 ⇒ 数值一致。实机 i=16→i=17 ent 43→45 = +2 ✓（T4 回合末） |
| 2 | T7「やる気が17以下の場合、不調5ターン」 | `fieldStatusTypes=[CardPlayAggressiveUp]`, `values=[**18**]`, `checkTypes=[**Not**]` ⇒ **< 18 ≡ ≤17**；effect `e_effect-exam_gimmick_parameter_debuff-05`（**effectTurn=5**） | 文本分支（live-rules.js:240-244）：`when='turnStart'`、`once:true`、条件 `ent <= 17`、`apply: applyStatusEnchant('slump', 0, 5, 'slump')` | `GimmickParameterDebuffEffectExecutor` 0x18244F320（out_full.c:140940）→ `TryAddParameterDebuffStatus` ⇒ **`ParameterDebuffStatusEffect`**；`CalculateAddingParameter` 对它做 **×(setting[0x24]=`examGimmickParameterDebuffPermil`=667)/1000**（out_full.c:117520-117530）；而「参数归零」只对 **`SlumpStatusEffect`** 生效（`IsSlump` 0x182468F30 vs `IsParameterDebuff` 0x182468BE0，out_full.c:172295 / 171667 是两个不同查找） | **不一致**：引擎把 T7 当成「参数归零的 slump」；出货行为是「参数 ×0.667 的 ParameterDebuff」。阈值换算（Not/18 ⇔ ≤17）与回合数（5）**一致**。本局影响 **0**（i=23/24/25 的 やる気 56-59 ≥18 ⇒ 从未触发） |
| 3 | T9「元気が75以上の場合、以降、ターン終了時、元気の100%分パラメータ上昇」 | `fieldStatusTypes=[BlockUp]`, `values=[75]`, `checkTypes=[Unknown]` ⇒ **≥75**；effect `…-enc02` → enchant `…-enc02`：trigger `e_trigger-exam_end_turn` → inner `e_effect-exam_lesson_depend_block-1000-01`(v1=1000) | 文本分支（live-rules.js:245-248）：`when='turnEnd'`、`every:true`、条件 `block >= 75`、`apply: addBlockPercentParameter(1000)`（engine.js:487-495，内部 `Math.round` + `addParameter`） | `LessonDependBlockEffectExecutor` 0x182452C00：`ceil(block×1000/1000 − ε)` → `CalculateAddingParameter` → `AddParameter` | 条件/阈值/时点 **一致**；取整差异见 D-3（本局 block 为整数 ⇒ 同值）。实机 i=30→i=31 judge +3404 = round(247×13.78)=3403.66→3404 ✓ |

**phase 触发时点（`applyTurnGimmicks` engine.js:498-510）**：`endTurn`（engine.js:1295）内的顺序 = 采样 → **好印象回分**（1308） → `turnEnd` 机关（1302） → `tickStatuses`（1315） → `turn += 1` → `turnStart` 机关（1312） → 定时器 → 清手牌/抽牌。即：
- T4/T9 的「ターン終了時」在**当回合末**结算 ✓（与 RE 的 `e_trigger-exam_end_turn` 一致）；
- T7 的「ターン開始時」在**新回合开始**结算 ✓；
- 唯一缺口：第 1 回合的 `turnStart` 永不触发（见 B.2）。

---

## D. 不一致 / 未实现 汇总（按对终局得分的影响粗排）

> 影响排序依据：a) 是否改变本局实际的 元気/やる気/パラメータ 轨迹（终局分数 74653 直接由它们构成）；b) 是否改变牌堆顺序（间接改变整局）；c) 本局是否真的触发。

| 优先级 | 项 | 引擎现状 | 应为 | 证据 |
|---|---|---|---|---|
| **1（最高）** | **「直接効果」增加 元気/やる気 后的读取时序（晚一拍）** | 引擎在**每次出牌末尾**统一结算一批（`flushAggressiveHooks` engine.js:440-449 → `applyTurnGimmicks('onAggressive')`）。探针（本报告 §F）对 T2 得到 block **66**、ent 24；`意識の基本` 的 `ExamBlock` 读到的是含 ふさわしい 加成后的 やる気 | 实机 T2：block 22→**20**→42→**62**、ent 10→15→21→24，即由「直接効果でやる気増加後」触发的 enchant/机关所加的 やる気，对**卡自身效果的读取晚一拍**（道具自己的效果立即生效） | 实机采样：i=4(block22) i=5(block20) i=7(block42) i=9(block62)；T5 同形态：卡 `意識の基本` 读到 43（元気 89→133=+44=1+43）而 plan 同刻 45。**机制部分定位**：(a) `TryAddAggressiveStatus(int value, ExamEffectCalculateContext context, bool isFix = False)`（dump.cs:128933）的 `isFix` 在所有 `ExamCardPlayAggressive` 调用点都是 **false**（`AggressiveEffectExecutor` 0x182446440，out_full.c:133344），即 ふさわしい 的 +4 确实以 **+6** 入库（与面板 15→21 相符），引擎那条「道具的自身增加立即生效」是对的；`isFix=true` 只出现在 `AggressiveValueMultipleEffectExecutor` 0x182446D50（out_full.c:133796，自身已先乘）。(b) 状态值本身没有 pending 字段：`GetAggressive` 0x182461670 只返回 `*(int*)(status+0x28)`（out_full.c:159113-159140），`TryAddAggressiveStatus` 也只是整数累加（out_full.c:174460-174470）。(c) **唯一找到的读路径差异**：`GetAggressive(bool isUse = True)` → `GetEffectEnumerableSafe<T>(bool isAllowAddUseList = False)`（dump.cs:128921 / 128665）——`CalculateAddBlock` 传 **1**（out_full.c:117374）、`CalculateAddingParameter` 传 **1**（117552），而各 effect executor 传 **0**（133341/133222/133344，用于 UI 前后差）。卡片公式读到 19/43（面板 21/45）必须由「该 getter 枚举到哪些状态」或「面板读的是另一个字段」解释 ⇒ `GetEffectEnumerableSafe` 的 `isAllowAddUseList` 语义是下一步要解的点 |
| **1b（最高）** | **卡片的 体力コスト 有一部分由 元気 支付（元気钱包）** | `cardStats`（engine.js:1248-1281）/`playCard`（engine.js:1063-1080）只扣 `stamina`；`blockConsumptionSum` 永远不由コスト喂入 | 出货实现：`ExamEffectUtility.CalculateDamage` 0x182432140（out_full.c:117741-117900）算出 `Vector2Int(Max(0, cost − Block), cost − Max(0, cost − Block))`，由 `ExamEffectUtility.DamageStamina(int value, bool isIgnoreBlock, ctx)` @0x182435B70（dump.cs:123061；out_full.c:119766-119840）执行：`SetBlock(Block − high32, isConsumption:1)`（→ 计入 `BlockConsumptionSumCount`，正是 あのときの約束+/T9 机关要读的「元気消費合計」）+ `set_Stamina(Stamina − low32)`；`isIgnoreBlock=true` 时 `Block` 不参与（out_full.c:117762-117768 把 `iVar6` 置 0） | **不一致**：实机 T2 体力 29→23 = **−6**，而三张卡的成本合计 2+4+2 = **8** ⇒ 恰好 2 点由 元気 支付（block 22→20 ✓）；T1 全部走 体力，是因为两次支付发生时 `Block` 仍为 0（夏夜 在其出牌开始时支付；イメトレ+ 在**自己出牌开始时**支付，尚未加自己的 +11）⇒ 「只扣体力」的模型能复现 T1、必然错 T2/T3（T3 的 −4 同源）。**未找到证据**：普通出牌的支付调用点在未反编译的 `ExamSequence.<ExecuteCommandImplAsync>d__111`（`notes/re-turn-loop.md` §7.1），实机数据反推 `isIgnoreBlock=false` |
| **2（高）** | **プライド 的 gauge 取 min 而非 max** | engine.js:319 `Math.max(好印象, やる気)` | `Math.Min(GetReview, GetAggressive)`（`CalculateAddingParameter` 0x182431950，out_full.c:117556-117570） | 本局 プライド 窗口 T3–T7：review 30→24、ent 24→60。min 下 T7 的 lesson 系数 = min(500, 24×20) = **480**，引擎给 **500**（+4%）；T3–T6 两侧都被 500 上限吃掉 ⇒ 差异只在 T7（及其后的 review 回分）。引擎注释写的是 min，代码是 max ⇒ **明显笔误型不一致** |
| **3（中）** | **`ceil` vs `Math.round`：参数/元気 换算与 好印象 增益** | engine.js:957（`calculateAddingParameter`）、engine.js:987（`addParameter` 的 ×倍率）、engine.js:255（元気増加量ダウン）、engine.js:489（元気→参数）、effects.js:121/147/184/191/269/275/280/286（各 Depend* 折算）、engine.js:407（好印象增加量倍率）全部用 `Math.round`；`addEnthusiastic`（engine.js:426）亦 `Math.round` | `FUN_18095ab58(x − ε)`，即 **ceil**（同一 helper 在 `calculateAddBlock` 0x1824316C0 与 `TryAddAggressiveStatus` 0x18246B000 处由 `ReExecutors` 逐条反汇编确认；实机 `notes/re-turn-loop.md` §3 用 好印象 16×7.27=116.32→**117** 钉死 ceil） | 实机锚点：i=5 rev 11 = ceil(7×1.5)；i=29→31 的 3403.66→3404。本局用到的系数全是 1.0/1.5/4.0 且基数为整数 ⇒ **当前路径多数与 ceil 同值**（`.5` 时 JS `Math.round` 也向上），差异只在「小数部分 ∈ (0,0.5)」时（如 プライド 的 480‰、34×1.06 之类）。属**系统性写法差异**，随时可能因换卡/换机关而显形 |
| **4（中）** | **`ExamCardMove` 移动对象错** | effects.js:110 `ctx.movePlayedCard(movePos(e))` — 移动打出的卡 | `CardMoveEffectExecutor` 0x182449EC0：`GetSearchCardList(produceCardSearchId,…)` → 移动**被搜索到的卡** | 夏夜に咲く思い出+ 的行带 `produceCardSearchId=p_card_search-deck_grave-p_card-00-acc-0_002`（= 眠気，位置 DeckGrave）+ `pickCountMin/Max=1`。**本局影响 0**：夏夜只在 T1(i=1) 打出，而眠気 由 冒険心+ 在 T2 才生成；但一旦夏夜在有眠気时打出，引擎会漏掉一次「眠気→Lost」，**改变牌堆内容与后续抽牌** |
| **5（中）** | **T7 不調 的语义** | live-rules.js:243 施加 `kind='slump'` ⇒ `calculateAddingParameter` 直接 `return 0`（engine.js:950-953） | 应为 `ParameterDebuffStatusEffect`：参数 ×(`examGimmickParameterDebuffPermil`=667)/1000 | out_full.c:140940 / 117520-117530 / 172295 vs 171667。**本局影响 0**（阈值未满足 ⇒ 从未触发），但换一场考试（やる気 低）会整体少算参数 |
| **6（中）** | **回合状态过期模型 / 期限计数时点** | `tickStatuses`（engine.js:744-747）对**所有**状态 `turns−1`、`≤0` 即删；`applyStatusEnchant` 把 `turns≤0` 当 999 | 只有 `_isTurnLimited==true` 的递减；`SetTurn(t<0)` ⇒ 永久 | `notes/re-turn-loop.md` §5（`ExamStatusEffectBase.SpendTurn` 0x18245FC20 / `SetTurn` 0x18245FC00）。**本局后果**：探针显示 寝心地は良好 授予的 `aggressiveAddMultiple(×1.5)` 在**T2 结束时即被删除**，故引擎 T3 的 やる気增益不再 ×1.5；而实机 T3 的 やる気 24→38（+14，i=12→i=14）在「T3 无 ×1.5」假设下最多只能凑出 +10 ⇒ **实机很可能 T3 仍带 ×1.5**（`[推断]`，两种分解 ceil(5×1.5)+ceil(1×1.5)+4 或 ceil((5+1)×1.5)+4 都要求它仍在）。若成立，引擎的 2 回合窗口比实机少 1 回合 |
| **7（中）** | **第 1 回合的 `turnStart` 效果不触发** | 唯一调用点 engine.js:1312（`endTurn` 内 `turn += 1` 之后）；构造函数与 `run()` 均不调用 | 游戏的 TurnStart 阶段在 T1 同样执行 ⇒ T1 的 `ExamStartTurn` 触发应生效 | 引擎代码路径事实。本局影响 0（T1=dance，天川只在 vocal 触发；首个 vocal T4 由 `endTurn(turn=3)` 正确触发） |
| **8（低）** | **やる気增益走 `addEnthusiastic` 而非 `addAggressive`** | live-rules.js:131（ふさわしい +4）与 :239（T4 机关 +2）用 `addEnthusiastic`（含 `enthusiasticAddFix`/`enthusiasticMultiple`，`Math.round`） | `TryAddAggressiveStatus` 0x18246B000 只读 `AggressiveAdditiveFix` + `GetAggressiveAdditiveMultiple`，且 `ceil` | 本局 plan 的 `enthusiasticMultiple=1` ⇒ **无差异**；同引擎内「卡用 addAggressive / 道具机关用 addEnthusiastic」的不一致本身也是隐患 |
| **9（低）** | **卡效果执行顺序被引擎重排** | `master.js:200-224` 按 `effectGroupIds` 排序 ⇒ あのときの約束+ 实际顺序 [LessonDependBlock, LessonDependExamCardPlayAggressive, BlockAddMultipleAggressive]，与 master `playEffects` 顺序不同 | 未在 RE 中定位到顺序决定点 | 引擎注释给出实机依据（元気×150% 换算读到加成前的元気）。**属有意偏离，不列为缺陷**，但本局唯一受影响的是 あのときの約束+ |
| **10（等价）** | `× effectCount` 用在 `ExamCardPlayAggressive`/`ExamReview`/`ExamBlock` 上 | effects.js:125、142、62（`v1 × count`） | 上述执行器的 ctor 只读 field 2（effectValue1），不乘 count | master `data/ProduceExamEffect.json`：`ExamCardPlayAggressive` 16 行、`ExamReview` 18 行、`ExamBlock` 60 行，**effectCount 全为 0** ⇒ 引擎 `count(e)` 回退为 1 ⇒ 完全等价（非真实差异） |
| **11（等价）** | `ExamLesson` 先求和再乘倍率 | effects.js:49-50 `addParameter(v1 × count)` | `LessonEffectExecutor` 0x182454510 循环 count 次、每次各自 `CalculateAddingParameter` | 本局唯一用例（夏夜 enchant 的 `…-0004-01`）count=1 ⇒ 等价 |
| **12（等价）** | `addExtraTurn` 用 `limitTurn += 1` | engine.js:818 | `RemainTurn += 1` + `AddExtraTurn(1)` | 时钟口径不同但等价（本局实测 12→13 回合，与实机 `remainTurn` 2→3 一致） |

### D 附：本局**没有**命中的不支持的 effect 类型

探针运行 T1/T2 全流程后：`engine.unsupported = []`、`gimmickNotes(unhandled) = []`、`unsupportedGrows = []`。即本局用到的效果类型 100% 有实现（不代表实现正确，见上表）。

---

## E. 未找到证据 / 不确定（不得当结论使用）

1. **「直接効果でやる気增加后」的 enchant 批处理精确时序 + 卡片公式的读值来源**（D-1）——除「元気钱包」（D-1b，已定位机制）之外，卡片 `ExamBlock` 读到 19/43 而面板为 21/45 还差 2：候选只有 `GetEffectEnumerableSafe<T>(isAllowAddUseList)` 的枚举差异（0x1824316C0 传 true）或「面板读的是 preview 字段」（`SetBlockDifference(preview, current, currentStamina)`，dump.cs:122325）。`GetEffectEnumerableSafe` 未解码。
2. **`ExamCardMoveController.AddCard/MoveCard`**（`CardCreateId` 的 DeckRandom 落点 RNG、`ExamCardMove` 的 pick 顺序）未反编译 ⇒ 引擎的 `rng.nextInt(deck.length)`、以及「ExamCardMove 是否消耗 RNG」均为**实机钉住的假设**。
3. **`lessonType` 的运行时判定序列**（B.2）：引擎假设 = 回合目标属性（`turnTargets`），RE 中未找到 `ProduceExamTrigger.lessonType` 的运行时比较点；本局无反例。
4. **`StaminaReduceFix` 的「-1 回合好調」副作用**（B.1）本局无好調 ⇒ 无实机采样；其触发是否受 `ExamSetting` 某字段门控 **未找到证据**。
5. **好印象费用的校验点**（A.6/A.8 `ExamCostType_ExamReview`）未在 RE 中定位。
6. **`examTurnEndRecoveryStamina=2` 的实机口径**（`notes/master-crosscheck.md` §4.1.1 已列为未定；本报告 i=31、i=33 各见 +2，但回合边界多数不见 +2）。
7. **T3 的 やる気 +14 的精确分解**（D-6 的实机依据）——两种分解都要求 ×1.5 仍在 T3 生效，但无法排除第三种机制。

---

## F. 复核用探针（本报告事实来源，非交付代码）

为验证「引擎对本局 T1/T2 的输出」，临时脚本以 `buildRun` 建引擎，并按实机顺序出牌：

```
T1 start              turn=1 block=0  stam=39 ent=0  rev=0  play=0/1
after 夏夜に咲く思い出+   turn=1 block=0  stam=35 ent=0  rev=0  play=1/2
after イメトレ+         turn=2 block=22 stam=29 ent=10 rev=0  play=0/1   ← 实机 i=3 完全一致 (22/29/10)
T2 after 冒険心+        block=22 stam=27 ent=10 rev=11                    ← 实机 rev 11 ✓ (i=5)
T2 after 止められない想い  block=44 stam=21 ent=21 rev=16                  ← 实机 block 42 / ent 21 / rev 16
T2 after 意識の基本      block=66 stam=19 ent=24 rev=16  (回合自动结束)      ← 实机 block 62 / ent 24 ✓
statuses 末尾: aggressiveAddMultiple / reviewAdditive 已消失 (T2 末被 tickStatuses 删除)
```

结论：**引擎的 やる気 轨迹与实机逐点一致（0→6→10→15→21→24）；元気 轨迹从 T2 起分叉**：实机 22→20→42→62（其中 22→20 = 冒険心+ 的 2 点成本由 元気 支付，见 D-1b；42→62 的 +20 = 卡片公式读到 やる気 19），引擎 22→22→44→66。⇒ 「复现 74653」的两个必修点：**D-1b（元気钱包，确定）** 与 **D-1 的读值差 2（机制未完全定位）**；D-2/D-3/D-6 是次要偏差。

---

*审计方式：只读。引擎侧全部结论给出 `file:line`；master 侧给出表名+行 id（受字段级 wiki×master 一致性由 `master-crosscheck.md` 背书）；反编译侧给出 `0xVA` + `out_full.c:line`。实机侧一律引用实机采样的下标（i=）。*
