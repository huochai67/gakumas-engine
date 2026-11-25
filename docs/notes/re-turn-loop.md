# 培育考试 RE 复核报告：使用数 / 回合结束结算 / 分数累加 / 追加回合 / 状态递减

范围：把游戏真实规则从反编译产物搬进 `tools/exam-sim`。本报告**只读**，不改任何代码文件。
证据约定：`文件:行号` + 函数名 @VA（ImageBase 0x180000000 的绝对地址）。找不到就写「未找到/不确定」，不猜。
反编译来源：`tools/ghidra-re/out_full.c`（批量）、`tools/ghidra-re/out_p*.c`（定点），头注释格式 `// ===== Type$$Method @ 0xVA =====`。

---

## 1. 每回合出牌次数（使用数）

| # | 结论 | 证据 |
|---|---|---|
| 1a | **基础 = 1 次/回合**，硬编码常量，不在 master 字段里。本回合"还能打几张" = `(IsTurnCardPlayEnd ? 0 : 1) + GetPlayableValueAddCount()`。同一算式也作为规则特征暴露给预测/自动出牌 | `ExamSequence$$ExecuteCardCommandImpl` @0x18249AD80，out_full.c:239956-239959：`bVar5 = get_IsTurnCardPlayEnd(); ... *(uint *)(lVar15 + 0x90) = (bVar5 ^ 1) + iVar7;`（lVar15 = `ExamEffectCalculateContext`，0x90 = `RemainCanPlayCardCount`，get/set 见 out_full.c:57802/57838）。同一算式：`ExamRuleCalculator$$Evaluate` @0x1824AF340，out_full.c:260513-260516 |
| 1b | 追加（使用数追加）= **一条状态**（`PlayableValueAddStatusEffect`），不是计数器：`TryAddPlayableValueAddStatus(n)` 把 `Count += n` 合并进同一状态（不叠多条），创建时 `_isTurnLimited = true`、`_turn = 1` → **每回合初随 turn-limited 状态 -1 归零 → 被移除 = 每回合重置** | `ExamStatusEffectCollection$$TryAddPlayableValueAddStatus` @0x18246F200，out_full.c:178058-178110（`+0x28` = Count，合并分支）；`GetPlayableValueAddCount` @0x1824659D0，out_full.c:166420-166445（FirstOrDefault 后取 `+0x28`）；`ExamEffectUtility$$AddPlayableValueAdd` @0x1824311F0，out_full.c:117050-117130 |
| 1b' | 出牌消耗：若追加数 > 0 先扣追加（`Count--`，减到 0 移除该状态），追加耗尽后下一张才吃掉基础那 1 张 | `ExamStatusEffectCollection$$UsePlayableValueAddCount` @0x182473630，out_full.c:181986-182060（`Count--`；到 0 时 `RemoveStatusEffect` + 谓词 `DisplayClass140_0$UsePlayableValueAddCount_b__0`）；调用点 out_full.c:117100-117105 |
| 1b'' | 回合已结束（`IsTurnCardPlayEnd == true`）时再获得"使用数追加" → **立刻重开本回合**：`set_IsTurnCardPlayEnd(false)` + `UsePlayableValueAddCount()` | `ExamEffectUtility$$AddPlayableValueAdd` @0x1824311F0，out_full.c:117110-117128 |
| 1c | **"预算耗尽 → 回合自动结束"不在出牌函数里**，而在命令栈驱动循环：`ExamCommandStack.IsEmpty() && Phase == Main(6) && IsTurnCardPlayEnd` → `AddPhaseCommand()`（压入下一阶段 = TurnEnd）。计数由 `PlayCardCountIncrement` 维护（`ExamCardPlayCount++`、`TurnCardPlayCount++`） | 自动结束：`ExamSequence.<ExecuteCommandListImplAsync>d__110$$MoveNext` @0x1824C2B30，out_p0.c:225-236。计数：`ExamParameterModel$$PlayCardCountIncrement` @0x182489280，out_full.c:207949-207960。**"把 IsTurnCardPlayEnd 置 true" 的具体语句在 `ExamSequence.<ExecuteCommandImplAsync>d__111$$MoveNext` @0x1824BAE30 内，该函数 Ghidra 反编译超时失败**（out_p0.c:2-3：`// !! decompile failed: ... process: timeout`）→ 精确语句**未找到** |
| 1d | `GetCardForecast.isTurnEnd` **不是**简单读当前引擎：它 `ExamSequence.DeepCopy(new ExamEmptySequenceHandler())` 造影子序列，`SetForecastCalculationMode` + `SetForecastGimmickCalculationMode` / `SetForecastEnchantCalculationMode`，在影子上推进阶段（必要时 `AddPhaseCommand(seq, 7)`=TurnEnd 连推多回合），最后把**影子序列**的 `IsTurnCardPlayEnd` 写入返回体的 `ExamEffectAffectData.IsTurnEnd (0x40)` | `ExamScreenPresenter$$GetCardForecast` @0x182527B10：DeepCopy out_p0.c:71328-71332、SetForecastCalculationMode 71344、写 IsTurnEnd(0x40) 于 out_p0.c:71635-71641、EvaluateScore(0x44) 71690-71692、`SetForecastEnchantCalculationMode` 71823；影子推回合 `AddPhaseCommand(seq,7,0)` 见 `ExamScreenPresenter$$IsGimmickTriggerForecastValid` @0x182529460，out_p0.c:72672-72675 |

**与现实现差异**
- `lib/engine.js:68` `playPerTurn = opts.playPerTurn ?? 1`（基础 1 一致）；`playableThisTurn()` = `playPerTurn + statusValue('playableValueAdd')`（engine.js:445-446）与 1a/1b 一致。
- engine.js:1045（strict 抛错）、engine.js:1108（`playCount >= playableThisTurn()` → `endTurn()` + `_autoEnded`）与 1c 语义一致。
- 差异点：engine 把"追加"当**数值**累加，且用 999 当"长期"（engine.js:132 的 baseline 状态）。游戏侧"使用数追加"是 `_turn=1 / _isTurnLimited=true` 的短命状态，**会自动过期**；engine 不会自动清（`tickStatuses` 见 §5）。
- 差异点：`ExamSetting p_exam_setting-1` 有 `fullPowerPlayableValueAdd = 1`（绝好调时使用数 +1）。engine 无此路（未验证其在代码中的挂点）→ **不确定**。

---

## 2. 回合结束的结算顺序

### 2.1 阶段机（`ExamSequence.<ExamLoopTaskAsync>d__94$$MoveNext` @0x1824A7520）

| case | 阶段 | out_full.c 行 |
|---|---|---|
| 1 | ExamStart | 251115 |
| 2 | TurnStart | 251189 |
| 3 | TurnStartAfter | 251690 |
| 4 | TurnStartDraw | 251771 |
| 5 | MainStart | 251963 |
| 6 | Main | 252317 |
| 7 | **TurnEnd** | 252360 |
| 8 | ExamEnd | 252528 |

TurnStart(2) 内部顺序（out_full.c:251189-251689）：
`RemainTurn -= 1`(251197-251199) → `CurrentTurn += 1`(251265) → `SpendInitialTurn`(251274) / **`SpendTurn`（状态回合递减）**(251318) → `UnsetFullPower`(251476) / `ConsumeFullPowerPoint`(251494) → `ClearTurnState`**(251461)** → 机关 `GetCurrentEffectGroup`(251530) → `IsEndExam` 判定(251597)。

### 2.2 TurnEnd(7) 内部顺序（out_full.c:252360-252527）

按压入命令的先后：

| 顺序 | 内容 | 行 / 函数 |
|---|---|---|
| (a) | `ExamStatusEffectCollection.GetPhaseEffectList(..., 5, ...)` —— 阶段 = `ExamEndTurn` 的 enchant/trigger 效果（本题三条"直接効果"走这里） | out_full.c:252379，`GetPhaseEffectList` @0x1824654F0（out_full.c:165830，LINQ `Where(e => e._phase == param)` 实现） |
| (b) | `GetEndTurnIntervalEffectList` —— "N 回合后"类计时器 | out_full.c:252408，@0x1824628D0（out_full.c:162282） |
| (c) | `GetEndTurnTimerEffectList` | out_full.c:252434，@0x182462990（out_full.c:162489） |
| (d) | `ExamSequence.GetTriggerEffectListCommand` —— 通用触发器（机关 gimmick 走这里） | out_full.c:252457 |
| (e) | `ExamPlayCommand.CreateTurnCheckCommand` —— 回合检查命令 | out_full.c:252472，@0x182490730（out_full.c:227638） |

### 2.3 好印象（Review）回合结束效果

| 子问题 | 结论 | 证据 |
|---|---|---|
| 好印象**不**自己回分 | `ReviewStatusEffect.SpendTurn` 只做三件事：`_turn--`（+回调）、把 1 次"减少量"记入 `AddReviewConsumptionSumCount`、返回。**完全没有加算参数/分数的代码** | `ReviewStatusEffect$$SpendTurn` @0x182475D60，out_full.c:184867-184900（`*(int *)(param_1 + 0x14) -= 1`；`Max(iVar3 - iVar1, 0)` → `ExamParameterModel$$AddReviewConsumptionSumCount`) |
| 好印象**有**回合结束回分（规则） | 「好印象」= ターン終了時にパラメータ[好印象]分上昇 / ターン開始時に好印象が1減少（本局实测吻合：T2 好印象16 → 得分 +117 = ceil(16×7.27)，T3 好印象30 → +1267） | 规则文本：`ProduceDescriptionLabel`（wiki 副本 `$GAKUMAS_WIKI_DATA/`，`Label_ExamReview_Exam`）。实测验证 |
| 回分的**代码位置：未找到**。唯一实现路径必须是 `ExamEffectUtility.AddParameter / AddParameterFix`，因为只有它们会走 `CalcCurrentTurnBattleBonus`（×本回合目标属性倍率）×`AddJudgeParameter`（计入審査値）；而 `GetReview` 在本 corpus 的**全部** 40 个调用点都落在具名效果执行器/工具/预测器里，没有任何"回合结束回分"处理器（见 §3 证据清单） | 负证据：`awk` 扫描 out_full.c 全部 `GetReview(` 调用点，所在函数依次为 `ExamExtensions$$IsFieldStatusTriggerStatusEffect`、`ExamEffectUtility$$CalculateAddingParameter`、`ConsumeBuffCost`、`GetEffectWarning`、`AggressiveDependReviewEffectExecutor`、`BlockDependReviewEffectExecutor`、`LessonDependExamReviewEffectExecutor`、`LessonDependReviewAndSearchCountEffectExecutor`、`ReviewDependAggressive/Block/ReviewConsumptionSumEffectExecutor`、`ReviewEffectExecutor`、`ReviewPerSearchCountEffectExecutor`、`ReviewReduce(Cancellable)EffectExecutor`、`ReviewValueMultipleEffectExecutor`、`ExamRuleCalculator$$Evaluate`。最可能的宿主 `ExamSequence.<ExecuteCommandImplAsync>d__111$$MoveNext` @0x1824BAE30 **反编译超时**（out_p0.c:2-3） |

顺带：`LessonDependExamReviewEffectExecutor$$ExecuteEffect` @0x182453420（out_full.c:144064-144132）是**"消费好印象换参数"**的效果（先 `GetReview`→`round(review×permil)`→循环 `CalculateAddingParameter`+`AddParameter`，再把好印象写成 `round((1-效果‰)×review)`，`SetStatusDifference(0x1f, …)`），**不是**基础回分规则；master 中引用它的行只有 item/card/tower 专属 enchant（`ProduceExamStatusEnchant.json`，共 19 行，trigger 全是 `exam_end_turn-*` / 卡牌专属），**没有任何 produce 全局行**。

### 2.4 未打出的手牌去向

| 结论 | 证据 |
|---|---|
| 出手时：按卡自身 `playMovePositionType` 进 grave 或 lost，并置回合标记 `IsTurnCardGrave (0x308)` / `IsTurnCardLost (0x320)`；这些标记在 `ClearTurnState` 里被重置 | `ClearTurnState` @0x182486D50，out_full.c:205425（0x308）、205425-205440（0x320）；工厂 `ExamMoveCardCommand$$CreateGrave` 0x182486980 / `CreateLost` 0x182485E20 / `CreateLostGrave` 0x1824863B0 |
| 回合结束时的"剩余手牌处理"具体语句**未找到**。TurnEnd(7) 本身只压 5 类命令（§2.2），没有"把手里剩下的卡移走"的直接调用；抽牌阶段是 `CreateTurnDrawCommand`（out_full.c:227638 @0x182490790，在 TurnStartDraw(4) 由 out_full.c:251772 压入），"先清手牌再抽"应由该命令/`ExamCardMoveController.ResetHand` 完成，但 `ExamCardMoveController$$ResetHand`、`ExamCommandType.TurnCheck` 的处理器都**未反编译** | 负证据：`grep ExamCardMoveController__ResetHand|DrawCard` 在 `*.c` 中无任何 `=====` 定义 | 
| 现实现 | engine.js:1316-1321：手牌整拨清空，每张按 `playMovePositionType`（缺省时 `isEndTurnLost` ⇒ Lost）送 grave/lost，然后 `draw(drawPerTurn)`。**与"按卡属性去 grave/lost"一致**，但"未打出的手牌是否一定有 Lost 例外"未从代码验证 → **不确定** |

### 2.5 抽牌（turnStartDistribute）

| 结论 | 证据 |
|---|---|
| 抽牌数 = `ExamSetting.turnStartDistribute - GetStartTurnDrawDown()`，下限 0 | `ExamParameterModel$$GetDrawCount` @0x182487C90，out_full.c:206667-206700 |
| `p_exam_setting-1` 的 `turnStartDistribute = 3`、`handLimit = 5`、`examTurnEndRecoveryStamina = 2` | `data/ExamSetting.json`（id `p_exam_setting-1`）；实测 `settingId = "p_exam_setting-1"` |
| 抽牌在 TurnStartDraw(4) 阶段压入命令 | out_full.c:251771-251772 → `CreateTurnDrawCommand` @0x182490790（out_full.c:227638） |
| 现实现 | engine DEFAULTS 的 `handLimit:5`、`turnEndStaminaRecovery` 与 master 一致；drawPerTurn 需外部给 3（engine.js 由 opts 传入） |

---

## 3. 分数（審査値 judgeParameter）累加

| 子问题 | 结论 | 证据 |
|---|---|---|
| 3a 入口 | 参数只能经两个入口进分：`AddParameterFix(value, ctx)` 与 `AddParameter(value, ctx)`。两者流程：`IsSlump()` → 值置 0（**不調时参数获得为 0**，仅 `AddParameter` 有）→ `IsBattle(ExamType)` 时 `value = CalcCurrentTurnBattleBonus(value)`（×倍率）→ clamp int.Max → 参数上限裁剪 → `AddJudgeParameter(model, value)` | `AddParameter` @0x182431190，out_full.c:116915-116990（不調置 0 于 116939-116945；battle bonus 116959-116963；AddJudgeParameter 调用 116974）；`AddParameterFix` @0x182430F00，out_full.c:116793-116880（**无**不調置 0） |
| 3a 落账 | `AddJudgeParameter` 只做整数加：总量 `JudgeParameter (0x220) += v`、`CurrentTurnTotalAddParameter (0x680) += v`；**且仅当 `IsBattle`** 才按 `GetCurrentParameterType()` 的 1/2/3 分属性写入 `JudgeParameterVocal (0x570)` / `JudgeParameterDance (0x58c)` / `JudgeParameterVisual (0x5a8)` | `AddJudgeParameter` @0x1824843B0，out_full.c:202270-202400 |
| 3b 属性 | 属性由 `GetCurrentParameterType()` 决定：`IsBattle` → `TurnTargetStatusParameterTypeList (0x560)[CurrentTurn (0x144) - 1]`（**本回合目标属性**，索引做了 [0, count-1] 裁剪）；非 battle（Lesson/Seminar）→ 按 `ProduceStepType (0x128)` 分组返回 1/2/3 | `GetCurrentParameterType` @0x182487970，out_full.c:206211-206345；`ExamExtensions$$IsBattle` @0x180DD3A90（out_full.c:37907）= `(ExamType-1 & ~7)==0 && ExamType!=3 || ExamType==9` → 即 `Audition(1)/Contest(2)/SeminarAudition(4)/Tower(5)/Angya(6)/TourManual(7)/TourAuto(8)/Competition(9)` 为 battle，`Lesson(0)/Seminar(3)` 否（`ExamType` 枚举见 `dump.cs:133560-133573`） |
| 3b 倍率 | 倍率 = **该属性自己的** permil（`vocalBonusPermil (0x4b0)` / `danceBonusPermil (0x4cc)` / `visualBonusPermil (0x4e8)`），选出方式 = `GetCurrentParameterType()` → 所以实际是"**用本回合目标属性的倍率**"。写入端：`SetStatusParameterBonusPermil(vocal, dance, visual)` 在 `LoadExam`（out_full.c:245228）与 `SetUpExam`（out_full.c:246856）各调一次 | `CalcCurrentTurnBattleBonus` @0x182485350，out_full.c:203836-203890（按 type 选 +0x4b0/+0x4cc/+0x4e8，`× permil/1000` 后 `FUN_18095ab58(x-ε)`）；`SetStatusParameterBonusPermil` @0x18248B6C0，out_full.c:212685-212765。**倍率的读取点只有 `CalcCurrentTurnBattleBonus` 与 out_full.c:229872-229890 一处**（后者所在函数为分数/judge 管线，未展开） |
| 取整 | **逐次向上取整**：每次 ×倍率 后 `FUN_18095ab58(x - ε)`（ε≈1e-4）。实测印证：好印象 16×7.27 = 116.32 → **117**（若不是 ceil 而是 round 应为 116） | out_full.c:203885-203889；实测吻合 |
| 3d 最终分字段 | 模型侧 = `ExamParameterModel.JudgeParameter`（`get` @0x18248E320）；分属性 = `JudgeParameterVocal/Dance/Visual`；考试结束判定用总量 `JudgeParameter` | `ExamSequence$$IsEndExam` @0x1824A4B10，out_full.c:244875-244880（`ExamParameterModel.get_JudgeParameter(...) 比较目标值`）；`SetJudgeParameter` @0x18248ADA0（out_full.c:211233，从存档恢复） |
| 4 分数与回合目标 | 每回合的"目标属性列表"由 `CalcTurnParameterType` 从 `IReadOnlyList<(ProduceParameterType,int)> (0x558)` **按权重分配**（`(float)w * (n-3) / Σw` 等）填入 `0x560` | `CalcTurnParameterType` @0x182485470，out_full.c:203900-203990 |
| 5 倍率来源 | 三属性 permil 不在 `ExamSetting p_exam_setting-1` 里（该行无 permil 字段），也不在 `data/*.json` 字面出现（grep `28150` 无命中）→ 由运行时按 `ProduceExamBattleScoreConfig`（`parameter_/vocalPermil_/dancePermil_/visualPermil_`，data/ProduceExamBattleScoreConfig.json）**插值计算**：`PvpRateUnitUtility.CalcParameterBonusPermils(...)` / `GetPermil(param, smallParam, largeParam, smallPermil, largePermil)` | `dump.cs:683045-683077`；`data/ProduceExamBattleScoreConfig.json`。**该计算函数在反编译 corpus 中的调用点未找到**（produce 路径的 caller 未反编译）→ **不确定** |

**与现实现差异**
- engine 的 review 回分公式 `ceil(review × permil(target) × lessonPermil / 10^6)`（engine.js:1282-1290）与"×倍率→ceil"链条**顺序上等价**，但游戏是"先算出参数值（可含 集中/好調/プライド 修正）→ 再 ×倍率 → ceil"，engine 把两个乘数合并后只 ceil 一次 → **可能差 1**。
- engine 的 `reviewScore` 走 `currentTargetParameter()` ✓ 与 3b（目标属性）一致。
- engine 对"不調时参数获得=0"（`AddParameter` 116939-116945）**未实现**（`parameterBuff` 只是负倍率）→ 差异。
- engine 无 `AddParameterFix`（不受不調影响）与 `AddParameter`（受不調影响）的区别 → 差异。
- engine 的 `AddJudgeParameter` 分属性写入仅在 battle 生效；engine 始终按卡自身属性写入 → 若将来支持 Lesson/Seminar 会错。

---

## 4. 回合数与追加回合（ExamExtraTurn）

| 结论 | 证据 |
|---|---|
| `RemainTurn` 初值 = `LimitTurn`：`SetUpExam` 里连续两次从同一字段 `setupData + 0x38` 写入 `LimitTurn (0x6c)` 与 `RemainTurn (0x80)`；`LoadExam` 从存档恢复（`+0x8c`→LimitTurn、`+0x90`→RemainTurn） | `SetUpExam` @0x1824A36A0，out_full.c:246692-246696；`LoadExam` @0x1824A1D80，out_full.c:245145-245147 |
| 每回合开始 `RemainTurn -= 1`（TurnStart(2)） | out_full.c:251197-251199 |
| 追加回合效果：**先 `RemainTurn += 1`，再 `AddExtraTurn(1)`**（两个计数器都动） | `ExtraTurnEffectExecutor$$ExecuteEffect` @0x18244CB30，out_batch8.c:172-230（`+1` 于 out_batch8.c:195，`AddExtraTurn` 于 out_batch8.c:199）；`AddExtraTurn` @0x182484140（out_full.c:202082-202210） |
| 结束条件：`RemainTurn < 1` → ExamEnd（在 TurnStart 之后判定） | `ExamSequence$$IsEndExam` @0x1824A4B10，out_full.c:244875-244880 |
| 现实现 | engine 以 `this.turn > this.limitTurn` 收尾（engine.js:1303），没有 `RemainTurn`/`ExtraTurn` 两个独立计数器 → 追加回合只能靠 `limitTurn` 手工加；**差异**。另外 `--extra-turn` 类效果（`ExamExtraTurn` 提升）在 effects.js 中的处理未逐一核对 → **不确定** |

---

## 5. 状态（StatusEffect）的回合递减规则

| 子问题 | 结论 | 证据 |
|---|---|---|
| 基类字段 | `_turn` @+0x14（int）、`_isTurnLimited` @+0x10（bool，兜底默认 true） | `dump.cs:119329-119332`（`ExamStatusEffectBase`：`private bool <IsTurnLimited>k__BackingField; // 0x10`、`private int <Turn>k__BackingField; // 0x14`）；`get_IsTurnLimited` @0x180A878B0、`get_Turn` @0x180A8F650 |
| **谁每回合 -1** | 只有 `_isTurnLimited == true` 的状态：`SpendTurn` 里 `if (isTurnLimited) _turn -= 1;` | `ExamStatusEffectBase$$SpendTurn` @0x18245FC20，out_full.c:156885-156900 |
| SetTurn 的特殊约定 | `SetTurn(t)`: 写 `_turn = t`；**若 `t < 0` 则 `_isTurnLimited = false`**（= "长期/无限"状态用负数表示，且不再递减） | `ExamStatusEffectBase$$SetTurn` @0x18245FC00，out_full.c:156868-156881 |
| 加/减回合 | `AddTurn` @0x18245FA20（out_full.c:156724）、`ReduceTurn` @0x18245FB80（out_full.c:156840，`Max(0, _turn - n)`） | 同上 |
| 集合级递减 | `ExamStatusEffectCollection.SpendTurn` 顺序严格为：① `RemoveEndTurnTimerTriggeredStatus()`；② `IncrementEnchantPhaseCount(ctx, [0x16, 0x2b])`（推进 enchant 的阶段计数）；③ 逐条 `ExamStatusEffectExtensions.SpendTurn`（即状态 -1）；④ 遍历 `GetUniqueTypeList()` 调 `UpdateUniqueStatus` 回调 | `ExamStatusEffectCollection$$SpendTurn` @0x18246A540，out_full.c:173828-173900；`RemoveEndTurnTimerTriggeredStatus` @0x182469540（out_full.c:172669）；`IncrementEnchantPhaseCount` @0x18243BB90（out_full.c:124008）；`UpdateUniqueStatus` @0x182472DB0（out_full.c:181445） |
| 回合边界 | `ClearTurnState`（每回合初、`SpendTurn` 之前 251318 / 251461）重置：`IsTurnCardGrave (0x308)`、`IsTurnCardLost (0x320)`、`IsTurnCardPlayEnd (0x2b8)`、`TurnCardPlayCount (0x2d0)`、`TurnUseSupportCardIdList (0x388)`、`DrawCardGuidList (0x718)`、`IsTurnNoDraw (0x73c)`，并调 `ExamStatusEffectCollection.ClearTurnState`（状态自身的回合重置钩子） | `ExamParameterModel$$ClearTurnState` @0x182486D50，out_full.c:205380-205525；`ExamStatusEffectCollection$$ClearTurnState` @0x182460550（out_full.c:157838）；`PlayCardLimitPlayableValueAddStatusEffect$$ClearTurnState` @0x182474DE0（out_full.c:183656，把 `0x44 = 0x40`） |
| 好印象的建成 | `TryAddReviewStatus`：合并式，写 `_turn = value`（好印象的"值"就存在 `_turn`），并在创建时 `_isTurnLimited = true`（因此"好印象"每回合 -1，同时它数值本身随 TurnStart 递减） | `ExamStatusEffectCollection$$TryAddReviewStatus` @0x18246FA20（out_full.c:178534）；配合 §2.3 的 `ReviewStatusEffect$$SpendTurn` |
| "长期"状态的写法 | 创建时 `_turn = -1`（或 SetTurn 传负数）⇒ `_isTurnLimited=false` ⇒ 永远不减。`ExamStatusEffectBase$$ClearTurnState` @0x180995930 为默认空实现 | out_full.c:551（`ClearTurnState` = 空）；`SetTurn` 见上 |
| 相关字段名（`ProduceExamStatusEnchant` / `ProduceExamStatusEffect`） | 现存的 "使用数追加" 有**两个**状态类：`PlayableValueAddStatusEffect`（`TryAddPlayableValueAddStatus`，见 §1）与 `PlayCardLimitPlayableValueAddStatusEffect`（`SpendCount`/`ShouldMerge`/`ClearTurnState`，配合 `ExamPlayCardLimitPlayableValueAddEffectExecutor` @0x18244C8A0，out_batch8.c:108-160）。二者计数语义不同（前者是"本回合多打几张"，后者是"某张卡的可出次数上限"） | out_full.c:181986-183700；out_batch8.c:108-160 |
| 现实现 | `engine.js:728-730` `tickStatuses()`：**所有**状态 `turns -= 1`、`turns <= 0` 一律移除；"长期"用 `999` 代替（engine.js:132）。→ 与 §5 的"只有 `_isTurnLimited` 递减、且 `_turn<0` 表示永久"**语义不同**：engine 无法表达 `IsTurnLimited=false` 的永久状态，也不支持 `SetTurn(-1)`；`playableValueAdd` 这类追加状态在 engine 中若给 `turns=999` 就**永不清零**（游戏里是每回合清零）。**这是本次复核里最需要修的模型差异** |

---

## 6. 差异汇总（按影响排序）

| 优先级 | 项目 | 游戏 | 现实现（engine.js 行号） |
|---|---|---|---|
| 高 | 状态过期模型 | `_isTurnLimited` 才 -1；`_turn<0` = 永久；`ClearTurnState` 钩子 | `tickStatuses` 全部 -1 / 移除；永久靠 `999`（728-730, 132） |
| 高 | 使用数追加 | 短命状态（`_turn=1`）每回合重置；`IsTurnCardPlayEnd` 时再获得会重开回合 | 数值累加，无自动过期（445-446, 1108；117110-117128 未对应） |
| 中 | 不調时参数获得 = 0 | `AddParameter` 里 `IsSlump()` ⇒ 0（116939-116945） | 未实现 |
| 中 | ceil 次数 | 参数值 ceil 一次（含集中/好調/プライド）→ ×倍率 → 再 ceil（203885-203889） | 合并成一个乘数后单次 ceil（1282-1290） |
| 中 | 追加回合 | `RemainTurn += 1` + `ExtraTurn += 1`（out_batch8.c:195-199） | 无独立计数器，只用 `turn > limitTurn`（1303） |
| 中 | 好印象回分位置 | 未找到（候选 d__111，超时）；但必须是 `AddParameter` 路径 → 会受 集中/好調/プライド/不調 影响 | 独立公式，未过任何状态修正 |
| 低 | 出牌属性/倍率归属 | 属性 = 本回合目标属性；倍率 = 该属性 permil（battle 时） | review 用了目标属性 ✓，但卡效果参数按卡自身属性写 |
| 低 | 抽牌数 | `turnStartDistribute - GetStartTurnDrawDown()`（206667-206700） | 外部传 `drawPerTurn`；`GetStartTurnDrawDown` 无对应 |

---

## 7. 未找到 / 不确定清单（不得当结论使用）

1. **`IsTurnCardPlayEnd = true` 的置位语句**：唯一宿主 `ExamSequence.<ExecuteCommandImplAsync>d__111$$MoveNext` @0x1824BAE30 反编译**超时**（out_p0.c:2-3）。
2. **好印象回合结束回分的代码位置**：同上（d__111）；本报告仅给出"必经 `AddParameter` 路径"的推理（§2.3/§3）。
3. **`ExamCommandType.TurnCheck` 的处理器**内容（`CreateTurnCheckCommand` @0x182490730 只压命令，处理在 d__111）。
4. **"回合结束时剩余手牌移出 pool"的具体代码**：`ExamCardMoveController.ResetHand/DrawCard`、`ExamCommandType.TurnDraw` 的处理均未反编译；`grep ExamCardMoveController__*` 在 corpus 无定义。
5. **`ExamPlayableValueAdd` base=1 之外是否还有别的基础值来源**（如 `fullPowerPlayableValueAdd`）：`p_exam_setting-1` 有该字段 = 1，但 corpus 中未找到其读取点。
6. **三属性 permil（13780/28150/7270）的 produce 计算调用点**：`PvpRateUnitUtility.CalcParameterBonusPermils`（dump.cs:683045）在 corpus 中无调用点；data 里也无字面值（grep `28150` 无命中）。
7. **回合目标属性列表的随机性**：`CalcTurnParameterType` @0x182485470 的权重分配逻辑只读到一半（out_full.c:203900-203990），是否再用 RNG 打散未验证。
8. **`ExamStatusEffectCollection.SpendTurn` 中 `0x16 / 0x2b` 两个 enchant 阶段号的枚举名**：未对照 `dump.cs` 的 `ProduceExamPhaseType` 逐一确认。
9. `GetPhaseEffectList` 内部过滤 = `_phase == param`（out_full.c:165830-165930 的 LINQ `Where`），但**各效果的 `_phase` 赋值来源**（enchant master 还是代码）未追。
10. ~~`TryAddPlayableValueAddStatus` 的字段偏移~~ **已复核确认**：out_full.c:178058-178110 —— `PlayableValueAddStatusEffect` 创建时 `+0x10 = true`（`_isTurnLimited`）、`+0x14 = 1`（`_turn`）、`+0x28 = n`（`Count`）；已存在则 `+0x28 += n`。前置门槛 `ExamStatusEffectCollection$$IsBlockAddStatus(collection, 0xe, ctx)`（状态类型 0xe = 使用数追加；被"元気獲得禁止"类状态挡住时不生效）。`GetPlayableValueAddCount` out_full.c:166420-166445 也确认取 `FirstOrDefault` 的 `+0x28`。

---

## 附录 A. 关键函数/VA 速查

| 名称 | VA | 位置 |
|---|---|---|
| `ExamSequence.<ExamLoopTaskAsync>d__94$$MoveNext`（阶段机） | 0x1824A7520 | out_full.c:249986+ |
| `ExamSequence.<ExecuteCommandListImplAsync>d__110$$MoveNext`（自动结束回合） | 0x1824C2B30 | out_p0.c:6-236 |
| `ExamSequence.<ExecuteCommandImplAsync>d__111$$MoveNext`（**超时**） | 0x1824BAE30 | out_p0.c:2-3 |
| `ExamSequence$$ExecuteCardCommandImpl`（可出数） | 0x18249AD80 | out_full.c:239956 |
| `ExamSequence$$IsEndExam` | 0x1824A4B10 | out_full.c:244875 |
| `ExamPlayCommand$$CreateTurnDrawCommand` | 0x182490790 | out_full.c:227638 |
| `ExamPlayCommand$$CreateTurnCheckCommand` | 0x182490730 | out_full.c:227638 附近 |
| `ExamParameterModel$$GetDrawCount` | 0x182487C90 | out_full.c:206667 |
| `ExamParameterModel$$ClearTurnState` | 0x182486D50 | out_full.c:205380 |
| `ExamParameterModel$$PlayCardCountIncrement` | 0x182489280 | out_full.c:207949 |
| `ExamParameterModel$$GetCurrentParameterType` | 0x182487970 | out_full.c:206211 |
| `ExamParameterModel$$CalcTurnParameterType` | 0x182485470 | out_full.c:203900 |
| `ExamParameterModel$$CalcCurrentTurnBattleBonus` | 0x182485350 | out_full.c:203836 |
| `ExamParameterModel$$AddJudgeParameter` | 0x1824843B0 | out_full.c:202239 |
| `ExamParameterModel$$SetStatusParameterBonusPermil` | 0x18248B6C0 | out_full.c:212685 |
| `ExamEffectUtility$$AddParameter` | 0x182431190 | out_full.c:116915 |
| `ExamEffectUtility$$AddParameterFix` | 0x182430F00 | out_full.c:116793 |
| `ExamEffectUtility$$CalculateAddingParameter` | 0x182431950 | out_full.c:117551 |
| `ExamEffectUtility$$AddPlayableValueAdd` | 0x1824311F0 | out_full.c:117050 |
| `ExamStatusEffectCollection$$GetPlayableValueAddCount` | 0x1824659D0 | out_full.c:166420 |
| `ExamStatusEffectCollection$$UsePlayableValueAddCount` | 0x182473630 | out_full.c:181986 |
| `ExamStatusEffectCollection$$TryAddPlayableValueAddStatus` | 0x18246F200 | out_full.c:178058 |
| `ExamStatusEffectCollection$$TryAddReviewStatus` | 0x18246FA20 | out_full.c:178534 |
| `ExamStatusEffectCollection$$SpendTurn` | 0x18246A540 | out_full.c:173828 |
| `ExamStatusEffectCollection$$GetPhaseEffectList` | 0x1824654F0 | out_full.c:165830 |
| `ExamStatusEffectBase$$SetTurn` / `SpendTurn` | 0x18245FC00 / 0x18245FC20 | out_full.c:156868 / 156885 |
| `ReviewStatusEffect$$SpendTurn` | 0x182475D60 | out_full.c:184867 |
| `LessonDependExamReviewEffectExecutor$$ExecuteEffect` | 0x182453420 | out_full.c:144064 |
| `ExtraTurnEffectExecutor$$ExecuteEffect` | 0x18244CB30 | out_batch8.c:172 |
| `ExamScreenPresenter$$GetCardForecast` | 0x182527B10 | out_p0.c:71048 |
| `ExamScreenPresenter$$IsGimmickTriggerForecastValid` | 0x182529460 | out_p0.c:72595 |
| `ExamSequence$$SetUpExam` / `LoadExam` | 0x1824A36A0 / 0x1824A1D80 | out_full.c:246xxx / 245xxx |
| `ExamExtensions$$IsBattle` | 0x180DD3A90 | out_full.c:37907 |
