# 考试效果族：反编译语义 vs `lib/effects.js`

对象：本局 12 张牌 + 3 条直接効果（道具）会触发的 16 个效果族。
证据：`tools/ghidra-re/out_full.c`（行号）+ 函数名/VA（`tools/ghidra-re/rva2name.txt` 核对）+ `il2cppdumper/dump.cs` / `il2cpp-index/interop-index.txt`（签名）+ `data/*.json`（master 行）+ 解密二进制原始字节（常量）。
**不改任何代码**；下面凡未在代码里落实的一律写「未确认」。

---

## 0. 公共件（后面所有公式都引用它们）

| 名称 | VA / 行号 | 事实 |
|---|---|---|
| `ExamEffectUtility.CalculateAddBlock`（4 参核心） | 0x1824316C0 / out_full.c:117328-117426 | `if v<1 → 0`；`元気獲得禁止 → 0`；`add = v + ceil(やる気 × rate)`；再套 `元気増加量ダウン`(setting) / `(固定)`；`Max(0,·)` |
| 同上 3 参封装 | 0x182431690 / 117308-117322 | 只是 `rate=1` 透传 |
| `ExamEffectUtility.CalculateAddingParameter` | 0x182431950 / 117447-117650（封装 0x182431920/117426） | `不調→0`；`base = Max(0, ceil(集中×集中強化) + (熱意 − 低下) + v_flat)`；`gain = ceil(base × 好調項 × レッスン係数 × (プライド項+パラメータ上昇量増加) × バフ項 × アイドル状態項 − 1e-4)`，上限 0x7fffffff（117590-117650） |
| `FUN_18095ab58` | 0x18095ab58（反汇编实读，`0x18095ab58`–`0x18095ac19`） | **Math.Ceiling**：尾数截断，丢位则 `addsd 1.0` |
| `FUN_18095d4c8` | 0x18095d4c8（同上形状） | **Math.Floor**：负小数加载 −1.0，正数不加 1 |
| `CalcUtility.FloatFromPermil` | 0x18167F540 / disasm `0x18167f540`–`0x18167f54f` | `(float)i / 1000.0f` |
| `_DAT_1882d9c74` | 0x1882d9c74 | `1.0f`（DLL 字节实读） |
| `_DAT_1882d9ed4` | 0x1882d9ed4 | `1000.0f`（‰ 基准） |
| `_DAT_1882dab20` | 0x1882dab20 | `1e-4f`（取整容差） |
| 考试 RNG 状态 | `ExamParameterModel + 0x77c` | `GetRandomInt()` 0x182487DE0 / 206744（xorshift：`t=s^(s<<13); t^=t>>17; state=t^(t<<5); return s\|0x80000000`）；带范围版 0x182487E10 / 206761 = `hi32((max-min)*s)+min`；`ctx.GetRandomInt()` 0x18242DF40 / 114048 读**同一字段** |
| `ExamStatusEffectCollection.GetEffectEnumerableSafe<T>` | 0x183376180（disasm `0x183376180`–`0x18337621a`） | `GetEffectListSafe → OfType<T> → ToArray`；`flag!=0` 只是 `AddRecentlyUseEffectUidList` 记账，**不过滤、不改值** |
| `ExamEffectUtility.CreateExecutor` | 0x182433520 / 118621+（switch 在 119195-119560） | effectType → executor 的唯一映射；例：`case 0x7d (125)` → `LessonDependExamAggressiveEffectExecutor`（119211-119215） |
| `ExamEffectUtility.AffectEffect` | 0x1824315D0 / 117276-117302 | 所有效果执行的入口：`CreateExecutor → ExecuteEffect` |

> 效果**列表顺序** = master 数组顺序（`produceExamEffectIds`），`AffectEffect` 逐个执行、无重排。这是下面所有「顺序」结论的依据。

---

## 1. `ExamBlock` — BlockEffectExecutor @ 0x182448010

证据：out_full.c:134767-134800（构造 0x182448040）。

```
before = ParameterModel.get_Block()
add    = CalculateAddBlock(effectValue1, ctx, 1.0)   // 134784-134793
AddBlockFix(add, ctx)                               // 134796
diff(3, before, Block)
```
- `block += effectValue1 + ceil(やる気 × 1.0)`，`effectValue1<1 → 0`，受 元気獲得禁止 / 元気増加量ダウン 影响。
- 本局 master 行：`e_effect-exam_block-0001` v1=1（=「元気+1」，sleep髪/私がスター++/止められない想い+++ 用）。

与引擎（effects.js:62 + engine.js:265-283）：**语义一致**。微差：引擎 `Math.ceil(eag*rate - 1e-6)`，游戏该项**无** 1e-4 容差（117390-117394）；引擎 元気増加量ダウン 用 `Math.round(add*(1000-down)/1000+1e-4)`，游戏用 `FUN_18095d4c8`（**floor**）+1e-4（117398-117414）。本局无该状态，未触发。

## 2. `ExamCardPlayAggressive` — AggressiveEffectExecutor @ 0x182446440

证据：out_full.c:133318-133356。

```
before = GetAggressive(collection, flag=0)          // 133336
ok     = TryAddAggressiveStatus(collection, effectValue1, ctx, skip=0)   // 133344（无 count 循环）
diff(0x2a, before, GetAggressive(...))
```
`TryAddAggressiveStatus` 0x18246B000 / 174379-174524 内部公式（174434-174510）：

```
if (IsBlockAddStatus(0x2a)) return 0                 // 该状态被禁
if (skip == 0)                                       // param_4==0
    v = ceil( (Σ AggressiveAdditiveFix 之和 + effectValue1) × GetAggressiveAdditiveMultiple() )
entry = 同一 AggressiveStatusEffect 的 +0x28；entry == null ? 新建(+0x28=v) : (+0x28 += v, <0 则 0)
```
- **没有 count 循环**（v1 单次）；master 里 16 条 `ExamCardPlayAggressive` 全为 `effectCount=0`（已审表）。
- 与引擎（engine.js:292-305 `addAggressive`）：公式一致（ceil + 固定加算 + ‰倍率）。差异：引擎 `v1*count`（count=0→1，无实际影响）；引擎另有 `_deferredAggressive`/`delayMode` 把 enchant 刚加的 やる気 从**本次 play 的 card block 公式**里扣除（engine.js:271、294-313）——反编译里**不存在**这种扣除（见 §17.4），属引擎自造，风险点。

## 3. `TryAddAggressiveStatus` 的存储（0x18246B000）与读取（`GetAggressive` 0x182461670）

- 读取：`GetEffectEnumerableSafe<AggressiveStatusEffect>(flag) → FirstOrDefault → [+0x28]`（函数体 159113-159130；反汇编 `0x182461721`–`0x182461746` 就是 `Enumerable$$FirstOrDefault` 后 `mov eax,[rax+0x28]`）。
- **只有一个字段/一个条目**，flag 只影响「最近使用 uid」记账（§0）→ 没有 committed / pending 双值。
- 4 个调用点：AggressiveDependReview 0x1824460B0、AggressiveEffectExecutor 0x182446440、AggressivePerSearchCount 0x182446630 都传 `skip=0`（out_full.c:133226 / 133344 / 133461）；**只有** `AggressiveValueMultipleEffectExecutor` 0x182446D50 传 `skip=1`（133796，因为它是 `やる気 += ceil(やる気×v1‰)`，见 133785-133791）。
- 也可直接**写绝对值**：`SetAggressive` 0x18246A080，唯一调用者是 `LessonDependExamAggressive`（144015）→ 即 §7 的扣减不经过 増加量 加成。
- 其它读取者：`CalculateAddBlock`(117374)、`CalculateAddingParameter`(117552)、`ValidateCardCost`(113722)、`ConsumeBuffCost`(118456/118548)、`GetEffectWarning`(121852)、`ExamRuleCalculator.Evaluate`(260465，机关条件用)。

## 4. `ExamReview` — ReviewEffectExecutor @ 0x182458C60

证据：out_full.c:148244-148300（单次调用在 148268-148272）。

```
TryAddReviewStatus(collection, effectValue1, ctx, skip=0)   // 单次，无 count 循环
```
`TryAddReviewStatus` 0x18246FA20 / 178534-178680：

```
if (IsBlockAddStatus(...)) return 0                        // 178547
if (skip == 0):                                            // 178566
    v = ceil( (Σ ReviewAdditiveFix + effectValue1) × GetReviewAdditiveMultiple() )   // 178608-178635
entry = ReviewStatusEffect；空 → 新建(+0x14=v，v<0 则置 inactive)；否则 +0x14 += v    // 178640-178670
```
- 好印象**本身不是分数**：该函数只写状态值；回合结算另见「另一份报告」。
- master：`ExamReview` 18 行全 `effectCount=0`。
- 与引擎（engine.js:453-466 `addReview`）：差异两点——① 游戏用 **ceil**（FUN_18095ab58），引擎用 `Math.round`；② 引擎对**负值**关闭増加量（`mods = value>=0 && ...`），游戏只在 `skip==1` 时关闭（178566）。③ 引擎 `v1*count`（本表 count=0，无影响）。

## 5. `ExamReviewAdditive` — ReviewAdditiveEffectExecutor @ 0x182457B20

证据：out_full.c:147514-147545。

```
mulBefore = GetReviewAdditiveMultiple(collection, flag=0)        // 147527
TryAddReviewAdditiveStatus(collection, effectValue1, effectValue2, ctx)   // 147531
diff(0xb1, mulBefore, GetReviewAdditiveMultiple(collection))     // 147543-147548（以 ‰ 记录）
```
- 只**登记**一条「好印象増加量増加」状态（值 = v1‰，回合 = `effectTurn`），自身不动好印象。
- master：`e_effect-exam_review_additive-0500-02` v1=500 turn=2 =「好印象増加量増加+50%（2ターン）」。
- 引擎（effects.js:215 `applyStatusEnchant(...,'reviewAdditive')`）：一致。
- 注：`ReviewAdditiveEffectExecutor` **使用 `effectTurn` (ctor slot 5) 作回合**；`GetReviewAdditiveMultiple` 的逐条项是否恰为 Σ‰/1000 未逐指令解码（**部分未确认**），但与本局的 3→5 / 4→6（§17.4）自洽。

## 6. `ExamAggressiveAdditive` — AggressiveAdditiveEffectExecutor @ 0x182445C50（**不是** 0x18244C200）

证据：out_full.c:132987-133020；VA 核对 `rva2name.txt:235457`。

```
mulBefore = GetAggressiveAdditiveMultiple(collection,0)
TryAddAggressiveAdditiveStatus(collection, effectValue1, effectValue2, ctx)
diff(0xb0, before, after)   // ‰
```
- `0x18244C200` 是 **EnthusiasticMultipleEffectExecutor**（`rva2name.txt:235536`），题面把两者搞混了。
- master：`e_effect-exam_aggressive_additive-0500-02` v1=500 turn=2。
- 引擎（effects.js:226）：一致；`GetAggressiveAdditiveMultiple` 的传入值只在 **やる気 增益**上生效（§2/§17.6）。

## 7. `ExamLessonDependBlock` — LessonDependBlockEffectExecutor @ 0x182452C00

证据：out_full.c:143691-143790（逐行）。

```
iVar10 = effectValue1 ; iVar6 = Block
X = ceil( Block × (effectValue1/1000) − 1e-4 )          // 143707-143713, FUN_18095ab58
for (k = 0; k < effectCount; k++)                        // 143716-143725（重算的是参数管线，不是元気）
    param += CalculateAddingParameter(X)
Y = ceil( (1 − FloatFromPermil(effectValue2)) × Block )  // 143730-143739（用**最初的** Block）
if (Y != Block) SetBlock(Y) + diff                     // 143741-143790
```
**答 Q1：** 是 `param += CalculateAddingParameter(ceil(元気×v1/1000))`；元気 按 `ceil((1−v2/1000)×元気)` 扣减（采用**进入本效果时**的元気，一次性、在 count 次加参数**之后**）；count 次**不重算元気**（循环体内只有 `CalculateAddingParameter(X)`+`AddParameter`，143716-143725），但每次都会**重跑参数管线**（好調/集中/倍率在每次迭代都生效）。
- 本局 届いて！+：v1=4000 v2=1000 → 元気=0（ceil(0)=0）。
- 与引擎（effects.js:118-124）：一致（`Math.ceil(before*v1/1000-1e-4)`、循环 addParameter、`before` 只取一次）。**差异**：引擎收尾用 `Math.round((1-v2/1000)*before)`，游戏用 **ceil**（143736-143739）→ v2≠1000 时可能差 1；v2>1000 时游戏未做 `Max(0,·)`（引擎做了，**引擎更保守**，游戏行为未确认）。

## 8. `ExamLessonDependExamCardPlayAggressive`（effectType=125）— LessonDependExamAggressiveEffectExecutor @ 0x1824530E0

类型→执行器映射证据：`dump.cs:703800-703801`（`ExamLessonDependExamCardPlayAggressive = 125`）+ `out_full.c:119211-119215`（`case 0x7d` → 该类）。

证据：out_full.c:143923-144035。

```
a = GetAggressive(collection, flag=1)                    // 143940（**当前 やる気 总值**）
X = ceil( a × (effectValue1/1000) − 1e-4 )               // 143945-143950
for (k = 0; k < effectCount; k++) param += CalculateAddingParameter(X)   // 143952-143962
Y = ceil( (1 − FloatFromPermil(effectValue2)) × a )      // 143968-143975
if (Y != a) SetAggressive(collection, Y) + diff(0x2a)    // 143987-144020
```
**答 Q2：** 用的是**当前 やる気 存量**（`GetAggressive` 读 `AggressiveStatusEffect[+0x28]`，143940），**不是**任何「本次考试累计やる気増加量」。反证：没有任何累计计数字段参与（143923-144035 内只出现 `GetAggressive`/`SetAggressive`）；且扣减走 `SetAggressive`（绝对写回，**不**加 増加量 加成，对比 §3）。
- 与引擎（effects.js:144-150）：语义正确（`statusValue('enthusiastic')` 就是引擎的 やる気 键）；差异：引擎扣减用 `Math.round`（应用 ceil）、加算用 `Math.round(before*v1/1000-1e-4)`（应用 ceil）。

## 9. `ExamBlockAddMultipleAggressive` — BlockAddMultipleAggressiveEffectExecutor @ 0x182447560

证据：out_full.c:134129-134220。

```
rate = 1.0 + FloatFromPermil(effectValue2)                        // 134155-134160
add  = CalculateAddBlock(effectValue1, ctx, rate)                 // 134162-134164（**循环外只算一次**）
for (k = 0; k < effectCount; k++) AddBlockFix(add, ctx) + diff    // 134166-134215
```
**答 Q3：** 加的是**元気**，每次的增量 = `effectValue1 + ceil(やる気 × (1 + v2/1000))`（经 元気増加量ダウン/禁止 修正、`Max(0,·)`），共 `effectCount` 次；`effectValue2` 是**‰ 倍率**（`FloatFromPermil`）不是固定值。v1=20,v2=500 时每次 `20 + ceil(やる気×1.5)`。**循环内不重算 やる気**（整个循环用同一个 `add`）。
- 与引擎（effects.js:68）：**完全一致**（先算一次，再 count 次 `addBlock`）。✓

## 10. `ExamCardDraw` — DrawEffectExecutor @ 0x18244B120

证据：out_full.c:137824-137850。

```
ExamCardMoveController.DrawCard(controller, effectValue1, ctx, true)   // 137845-137847
```
- 抽牌数 = **`effectValue1`**（不是 count）。本局/全表 `exam_card_draw` 行 v1=1。
- 与引擎（effects.js:103）：差异 `Math.max(1, v1 || count)`——v1=0 时引擎会抽 1 张而游戏抽 0 张。
- 牌库空时的洗牌回补路径：**未确认**（`DrawCard` 0x182626530 未被本批反编译收录；沿调用图深度 5 未发现 RNG 调用点，属弱证据，不下结论）。

## 11. `ExamPlayableValueAdd` — PlayableValueAddEffectExecutor @ 0x182457960

证据：out_full.c:147320-147370；ctor 147410-147430（slot 4 = `effectCount` → `+0x10`）。

```
before = GetPlayableValueAddCount()
TryAddPlayableValueAddStatus(collection, effectCount, ctx)      // 147340
diff(0x0e, before, after)
```
- 数量 = **effectCount**（master `e_effect-exam_playable_value_add-01` v1=0, count=1 → +1）。本 turn 有效。
- 尾部 `IsTurnCardPlayEnd`（147380-147390）之后的动作**未确认**（本次未读到尾）。
- 与引擎（effects.js:98）：一致（用 count(e)）。

## 12. `ExamStatusEnchant` — StatusEnchantEffectExecutor @ 0x18245C490

证据：out_full.c:151425-151520；ctor 0x18245C890 / 151600-151640。

```
ctor: +0x10 = IExamEffect[2]  = EffectValue1
      +0x14 = IExamEffect[5]  = EffectTurn          （turn 上限）
      +0x18 = IExamEffect[4]  = EffectCount         （次数上限）
      +0x20 = IExamEffect[0x17] = ProduceStatusEffect(from produceExamStatusEnchantId)
ExecuteEffect(151488-151515, 卡牌侧分支 151425-151480):
      effectList = ProduceExamEffectIds.Select(CreateExecutor).ToList()
      ctxt = 0xffffffff if EffectTurn  < 1 else EffectTurn
      cnt  = 0xffffffff if EffectCount < 1 else EffectCount
      TryAddTriggerEffectStatus(collection, trigger, effectList, originType=1, ctx,
                                EffectTurn, EffectCount, EffectValue1,
                                ExamStatusEffectType=0x1f (=31=TriggerEffect), ...)
```
- 即：挂一条 **TriggerEffect 状态**（phase/条件取自 `produceExamTriggerId`），效果体来自 `produceExamEffectIds`，`turn/count` 为上限（<1 → ∞）。
- **本局两条直接効果的「uses」不在这张表**，而在**道具效果行** `ProduceItemEffect`：
  - ふさわしい、私 `p_item_effect-exam_status_enchant-inf-02-...` → `effectTurn=-1, effectCount=2`（id 命名 `inf-02` = turn∞ / count2）。
  - 天川ラーメン巡り・寝心地は良好 `...-inf-01-...` → `turn=-1, count=1`。
  ⇒ 与 parent 观察的 uses=2 / uses=1 一致（master 证据，非推测）。
- 夏夜に咲く思い出+ 的 enchant：`enchant-p_card-00-sup-3_152-enc01` → 触发器 `e_trigger-exam_play_count_interval-5`（`phaseTypes=[ExamPlayCountInterval]`, `phaseValues=[5]`），效果 `["e_effect-exam_lesson-0004-01"]` = **`ExamLesson` v1=4 count=1**（见 §17.4）。
- 三条道具 enchant 的具体内容（master 实读）：
  | 道具 | trigger | effects（顺序） |
  |---|---|---|
  | ふさわしい、私 | `e_trigger-exam_status_change-block_up-7-exam_card_play_aggressive`（phase=ExamStatusChange(13), fieldStatus=BlockUp≥7, effectTypes=[ExamCardPlayAggressive]） | `exam_card_play_aggressive-0004`(やる気+4) → `exam_block-0001`(元気+1) → `exam_stamina_reduce_fix-0002`(体力消費2) |
  | 天川ラーメン巡り | `e_trigger-exam_start_turn-lesson_vocal`（phase=ExamStartTurn(4), lessonType=LessonVocal） | `exam_playable_value_add-01` |
  | 寝心地は良好 | `e_trigger-exam_status_change-exam_card_play_aggressive-lesson_dance`（phase=ExamStatusChange, effectTypes=[ExamCardPlayAggressive], lessonType=LessonDance） | `exam_review_additive-0500-02` → `exam_aggressive_additive-0500-02` |
- 引擎：`registerEnchant(statusId(e))`（effects.js:138）+ 道具层 `engine.registerEnchant(se.triggerId, {...})`（engine.js:149/173/189）。**是否落实 item 行的 turn/count 上限未确认**（需读 live-rules.js，本次未读）——这是本局 uses=2 的关键点，建议核对。

## 13. `ExamCardMove` — CardMoveEffectExecutor @ 0x182449EC0

证据：out_full.c:136200-136220；`GetSearchCardList` 签名 `interop-index.txt:161611`；`MoveCard` 签名 `:201792`。

```
list = GetSearchCardList(search@+0x10, pickRangeType@+0x18, pickCountMin@+0x1c, pickCountMax@+0x20,
                         pickCountType@+0x24, search2@+0x28, ctx, null, false, false)   // 136208
ExamCardMoveController.MoveCard(controller, list, movePositionType@+0x30, 9, ctx, false)  // 136213-136216
```
（第 4 参 9 = `ProduceExamEffectType_ExamCardMove`，`dump.cs:703656-703657`。）

**答 Q5：**
- 本局行 `e_effect-exam_card_move-p_card_search-deck_grave-p_card-00-acc-0_002-lost-random-1_1`：
  - 搜索 = `p_card_search-deck_grave-p_card-00-acc-0_002`：`cardPositionType = ProduceCardPositionType_DeckGrave`、`produceCardIds=[p_card-00-acc-0_002]`（=**眠気**，Trouble/レッスン中1回，`playEffects: []`）。
  - 即「从**山札∪捨札**里找 **眠気**」，不涉及打出的那张牌（打出的牌走向由 `ProduceCard.playMovePositionType` 决定：冒険心+ = `Lost`）。
  - id 命名规则实锤：`<searchId>-<pickRangeType>-<min>_<max>`——同族对照 `...-deck_all-random-2_2`、`...-starter-all-0_0`。
  - `pickRangeType = ProducePickRangeType_Random(2)`、`pickCountMin=Max=1`、`pickCountType=Unknown(0)`、`movePositionType = ProduceCardMovePositionType_Lost(6)`。
- **是否消耗考试 RNG：是。** `PickCardPositionListImpl` 0x18243EEA0 的 `pickRangeType==Random(2)` 分支**无条件**抽一次 `GetRandomInt(min, max+1)`（out_full.c:127168-127173，取 `ExamParameterModel+0x10`），随后逐个候选生成随机键 `<PickCardPositionListImpl>b__3` 0x18245DA40 → `ctx.GetRandomInt()`（153407-153413）→ 共 **1 + 候选数** 次抽取。本局候选 1（冒険心+ 生 1 张眠気）⇒ 约 2 次。`GetPickCountMinMax` 0x1824388D0 / 121863-121935。
- `MoveCard` 本体（0x182627F00）**没有** RNG 调用（该函数可达调用图 1305 个目标内无 RNG 符号）。
- 与引擎（effects.js:110-118）：**差异**——引擎按 `pickCountMax` 取固定张、**不消耗 RNG、不做随机排序**；本局结果张数相同（1 张），但 RNG 流会随之发散（影响后续抽牌/生成位置）。

## 14. `ExamCardCreateId` — CardCreateIdEffectExecutor @ 0x182449130

证据：out_full.c:135654-135720；ctor 字段 `interop-index.txt:162455-162464`。

```
(min,max) = GetPickCountMinMax(pickCountMin@+0x10, pickCountMax@+0x14, pickCountType@+0x18, search2@+0x20, ctx)
count = (min != max) ? ctx.GetRandomInt(min, max+1) : min      // 135680-135687
data  = InGameResolver.GetProduceCardData(targetCardId@+0x28, targetUpgradeCount@+0x30)
list  = Enumerable.Repeat(data, count)                          // 135688-135695
→ 之后按 movePositionType@+0x38 落位（本局 = DeckRandom）
```
- **只有 min≠max 才抽 RNG**（与 §13 的 Random 选位相反）。
- 本局行 `e_effect-exam_card_create_id-p_card-00-acc-0_002-0-deck_random-1_1`：count 固定 1、位置 `DeckRandom`。
- 与引擎（effects.js:160-161 `createCardById(..., 'DeckRandom')`）：本行结果一致；一般行差异：引擎固定 1 张、丢弃 min/max 与 RNG。

## 15. `ExamExtraTurn` — ExtraTurnEffectExecutor @ 0x18244CB30

证据：out_full.c:139108-139150。

```
RemainTurn += 1 ; AddExtraTurn(1) ; diff(ExtraTurn/RemainTurn)     // 139125-139140
```
- **恒 +1**，忽略 `effectValue1/count`（master `e_effect-exam_extra_turn`: v1=0,count=0）。
- 与引擎（effects.js:155 + engine.js:806 `engine.limitTurn += n|0 || 1`，n=1）：一致。✓

## 16. `ExamCardUpgrade` — UpgradeEffectExecutor @ 0x18245E8F0

证据：out_full.c:154687-154890（应用段 154864-154882）。

```
list = GetSearchCardList(search@+0x10, pickRangeType@+0x18, min@+0x1c, max@+0x20, countType@+0x24, search2@+0x28, ctx, pred, ...)   // 154760
foreach pos in list:
    if (pos.Card.IsUpgradableRaw == false) skip                       // 154864-154867
    copy = pos.Card.DeepCopy(); ParameterModel.AddLogRemovedCard(copy) // 154870-154876
    pos.Card.SetTemporaryUpgrade()                                     // 154879（signature 无参：interop-index.txt:201173）
```
- 效果 = 对匹配且**仍可强化**的每张卡 +1 级「レッスン中強化」（临时），并把原卡记入 removed-log。
- 引擎现用 `Master.cardCanUpgrade(cardId, upgradeCount)` 对精确 `ProduceCard` 级别检查下一等级：已知无下一行的卡跳过；旧/合成输入缺少精确行时保持兼容性。因此原先的“无条件 +1”差异已收窄，但 `IsUpgradableRaw` 本身仍未直接在 dump 中解析。

## 17. `ExamLessonValueMultipleDependReviewOrAggressive`（プライド）— 0x182431950 内嵌项

证据：CreateExecutor 映射 + 计算内嵌处 out_full.c:117556-117575。

```
if (IsLessonParameterMultipleDependReviewOrAggressive):
    n    = min(GetReview(), GetAggressive())
    per  = setting[0x2c] ; cap = setting[0x2d]
    fVar26 = min( cap/1000 , (per/1000) × n )
最终倍率项 = (fVar26 + GetLessonParameterMultiple())      // 117585-117640
```
- 与引擎（engine.js `lessonPermil()`：`1000 + lessonParameterMultiple + min(cap, gauge*per)`）：**等价** ✓（默认值 20/500 是引擎兜底，实际应以 `ExamSetting` 为准）。
- 另注：`LessonDependReviewOrAggressiveEffectExecutor` 0x182453E20 / 144540-144580 只是**登记**该状态（`TryAddLessonParameterMultipleDependReviewOrAggressiveStatus`，diff 0xb5）。

---

## 18. 与 `lib/effects.js` 的差异汇总

| # | 效果 | 反编译语义 | 引擎现状 | 判定 |
|---|---|---|---|---|
| 1 | ExamBlock | `v + ceil(やる気×1.0)`，无容差 | 同公式 + `-1e-6`；ダウン步用 `Math.round`（应 floor） | 一致（微差，本局未触发） |
| 2 | ExamCardPlayAggressive | `ceil((Σfix+v)×Σ‰)`，单次 | 同公式；但 `v1*count` + `_deferredAggressive` 扣除机制 | 公式一致；扣除机制**无 RE 依据** |
| 3 | ExamReview | `ceil((Σfix+v)×Σ‰)` | `Math.round` + 负值关闭加成 | **取整差异**（ceil vs round） |
| 4 | ExamReviewAdditive / ExamAggressiveAdditive | 只登记状态（v1‰ / effectTurn） | 同 | 一致 |
| 5 | ExamLessonDependBlock | 元気扣减用 **ceil** | `Math.round` | **取整差异**（v2≠1000‰ 时） |
| 6 | ExamLessonDependExamCardPlayAggressive | 当前 やる気；`SetAggressive`；ceil | 语义对；取整用 round | **取整差异** |
| 7 | ExamBlockAddMultipleAggressive | 循环外算一次，count 次加同一值 | 同 | 一致 ✓ |
| 8 | ExamCardDraw | `DrawCard(effectValue1)` | `Math.max(1, v1 or count)` | 边界差异（v1=0 时多抽 1） |
| 9 | ExamPlayableValueAdd | `effectCount` | 同 | 一致 ✓ |
| 10 | ExamStatusEnchant | 状态注册 + item 行 turn/count 上限（本局 2 次 / 1 次） | 注册 enchant；上限实现**未确认** | **待核对** |
| 11 | ExamCardMove | Random 选位消耗 RNG（1+候选数） | 不消耗 RNG、按 max 固定取 | **RNG 差异** |
| 12 | ExamCardCreateId | min≠max 才抽 RNG；count 张 | 固定 1 张、无 RNG | 一般行差异（本行等价） |
| 13 | ExamExtraTurn | 恒 +1，两处计数 | 同 | 一致 ✓ |
| 14 | ExamCardUpgrade | 仅 `IsUpgradableRaw` 的卡 +1 | 已知精确 master 级别有下一行时 +1；无下一行时跳过；未知行兼容放行 | **部分收口，原生门槛待核对** |
| 15 | ExamLesson | count 次 `param += CAP(v1)` | 一次 `addParameter(v1*count)` | count>1 时**差异**（非线性管线） |
| 16 | プライド項 | `min(cap, per×min(好印象,やる気))` | 等价 | 一致 ✓ |

取整总则（值得写进引擎注释）：**游戏统一用 `FUN_18095ab58 = Math.Ceiling`**（やる気增益、好印象增益、元気公式的やる気项、CAP 总和、LessonDepend 的两个 ×‰ 步）；`FUN_18095d4c8 = Math.Floor` 只出现在「元気増加量ダウン」的扣除与 UI diff 里。

---

## 19. 未确认 / 风险清单

1. `ExamStatusEnchant` 的 **item 行 turn/count 上限**是否在引擎落实（本局 ふさわしい、私 = 2 次，天川・寝心地 = 1 次）。需读 `lib/live-rules.js` + `engine.registerEnchant`。
2. `DrawCard`（0x182626530）在**牌库空**时是否重洗（未收录反编译；调用图扫描为弱证据）。
3. `PlayableValueAdd` 尾部 `IsTurnCardPlayEnd` 之后的行为（147380-147400 未读完）。
4. `GetReviewAdditiveMultiple` / `GetAggressiveAdditiveMultiple` 的**逐条**求和项未逐指令解码（行为与 Σ‰/1000 自洽，但未 100% 钉死）。
5. `LessonDependBlock` 在 `effectValue2 > 1000` 时的元気符号（游戏未 `Max(0,·)`，引擎做了）。
6. 本局 T2「やる気 面板 21 / 元気公式读到 19」的 2 点差：**代码层面无法产生**（单字段、无 skip 分支、无第二储备），最可能是采样错拍；建议用「每回合只打 1 张牌 + 每次效果前后各采样一次」的实录来钉死（见给 `ExamFix` 的答复）。

## 20. 当前完善项（2026-10-05）

* `ExamCardUpgrade` 使用 `Master.cardCanUpgrade()` 的精确下一等级行过滤已满级/level0-only 卡；`IsUpgradableRaw` 本身仍未直接反编译，因此 handler 保持 `verified:false`。
* `ExamForcePlayCardSearchWithCost` 复用检索但以 `free=false` 进入 `playCard` 正常支付路径；`ExamEffectPerSearchCount` 按搜索候选数执行 chain。后者唯一可达行的游戏文案固定了当前行为，但 executor `0x18244B220` 未反编译，仍保持 `verified:false`。
* `MasterDump.cs` 将无 Id 的内联 protobuf 消息投影为对象；`lib/master.js` 归一化 PascalCase/trailing-underscore 字段与 effect/phase/lesson 枚举。旧 dump 的 null card-effect payload 进入 `unresolved`，不再静默丢效果。
* 直接证据：`check-re-rules.js` exit 0；竞赛 `hrnm@10/seed=5298910` 17/17 post-pop、0 mismatch、总分 `11038 == 11038`；插件 Release build 0 warning/0 error。