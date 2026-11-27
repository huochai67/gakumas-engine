# master 数据交叉核对报告：wiki 发行版 × exam-sim/data（+ 单局实机佐证）

- 核对对象：`$GAKUMAS_WIKI_DATA/`（用户指定权威副本）↔ `tools/exam-sim/data/*.json`（游戏内 master 导出）
- 范围：A 本局 12 张牌（含全部 upgradeCount）、B 三条考试内直接効果（道具）、C 本场考试配置（ExamSetting / ProduceExamBattleConfig / Gimmick）
- 本报告只读；未修改任何代码或数据文件。
- 结论标注：`✓一致` / `✗不一致` / `未找到` / `未确定`（附判定依据）

## 0. 关键结论（摘要）

1. **卡牌表零数值差异**：12 张牌 × 45 个 (id, upgradeCount) 行，wiki 与 `ProduceCard` 在所有可核对字段（name/rarity/planType/category/stamina/forceStamina/costType/costValue/**整条 produceDescriptions 序列**）**逐条完全一致**，无任何数值或描述差异。
2. **唯一系统性字段差异是 wiki 自己没导出的字段**：wiki `upgrades[].movePositionType` 在**全 1732 条** upgrade 上都是空串 `""`，无法与 master `playMovePositionType`(Lost/Grave) 对齐；但 wiki 卡面文与 master 的 Lost/Grave 完全自洽（Lost ⇔ 出现「レッスン中1回」，Grave ⇔ 不出现；45/45 行验证通过）。
3. `playProduceExamTriggerId` 一一对应且语义可用数值解释：`e_trigger-none-card_play_aggressive_up-N` = やる気≥N 才可使用（`fieldStatusValues=[N]`），`e_trigger-none-block_up-N` = 元気≥N 才可使用；与卡面文「やる気がN以上の場合、使用可」严格一致。
4. 本局 12 张牌**没有**任何 grow effect / status enchant / moveEffect 行（`playEffects` 里的效果值就是全部机制）；描述行里的 `ExamDescriptionType_Customize*` 标记只是「该数字可被自定义改变」的渲染标记，wiki 侧同样如此（两边一致）。
5. **道具**：wiki 的道具描述 = master `ProduceExamStatusEnchant` 描述 + `（レッスン内N回）` 后缀，三例逐字符相等（去标签后）；`EffectCount`(=使用次数) 分别 2/1/1，`EffectTurn=-1`（レッスン中不限回合）。注意 master `ProduceItem.produceDescriptions_` 在**全 1075 行都是 null**（未导出），必须走 `ProduceItemEffect → ProduceExamStatusEnchant` 链。
6. **本场三条机关可精确定位**：同一组 id `p_exam_gimmick-tower_001-exam_card_play_aggressive-0001-stage_001` 下的 3 行分别对应单局实测的 T4 / T7 / T9 三条机关（文本逐字一致），且实测 plan 已记录同一 id —— 这是归到 `tower_001` 家族的硬证据。
7. **ExamSetting 字段完整性**：`p_exam_setting-1` 的 48 个字段值与 dump.cs 的 protobuf 字段号/声明顺序一致；但导出**缺 1 个字段**：`ExamFullPowerPointReduceCancelDisable`（protobuf field 55，bool，`dump.cs:976299`）。README §3.10 的索引锚点 `[4]=examBlockAddDownPermil(667)`、`[9]=fullPowerPlayableValueAdd(1)` 成立（指 JSON 行内 1-based 位置，**不是** protobuf 字段号）。
8. **ProduceExamBattleConfig 未能唯一锁定**：实测采样没记录 config id，且没有任何已导出表引用它（我扫了 17 张表的全部键）。只能由机关组 id 前缀锁定家族 `tower_001`；该家族 `turn_=12` 的行有 **50** 条（全表 `turn_=12` 共 239 条）。此为**未确定**项，不是不一致。

## 1. 数据源与方法

| 项 | 值 | 证据 |
|---|---|---|
| wiki 版本 | octoRevision 64 / translationTag v2.3.47 / masterEtag `W/"d2d96559…72e0f"` / 生成于 2026-09-27T06:38Z | `20260927/data/meta.json` |
| wiki 计数 | idolCards 153 / supportCards 204 / produceItems 1075 / produceCards 454 | 同上 `meta.json:counts` |
| master 导出 | `data/` 共 **17 张**表 JSON（另有 `manifest.json`）；manifest（generatedAt 2026-09-27T16:07:12Z）只登记了 **8 张「请求了但本客户端不存在」**的表：ExamBattleSetting / ExamScoreSetting / ExamParameterScore / ProduceExamBattleScore / ExamBattleParameter / ExamSettingScore / ExamParameterBonusSetting / ExamParameterBonusConfig（均 `MasterManager has no '…Master'`） | `data/manifest.json` |
| 集合级一致性 | 卡 id 集合 454=454（差集为空）；卡行数 1732=1732；道具 id 集合 1075=1075（差集为空） | wiki `p-cards/`,`p-items/` ↔ `ProduceCard.json`,`ProduceItem.json` |
| 客户端签名/字段顺序 | `tools/il2cppdumper/dump.cs`（ExamSetting 类 976196 起；Gimmick 958202；Trigger 958704；Effect 957653） | |
| 实机佐证 | 单局实测采样与 plan（T1 快照、47 采样） | |

## 2. A. 本局 12 张牌（45 个 id+upgradeCount 行）

### 2.1 字段级一致性（逐行比对，45/45）

| 字段 | wiki 侧 | master 侧 (`ProduceCard.json`) | 结果 |
|---|---|---|---|
| name | `upgrades[i].name.ja`（含「+」） | `name` | ✓ 45/45 相同 |
| rarity / planType / category | `upgrades[i].*` | 同名字段 | ✓ 45/45 相同 |
| stamina | `upgrades[i].stamina` | `stamina` | ✓ 45/45 相同（例：イメトレ 4/4/3/2；夏夜に咲く思い出 7/4/3/2） |
| forceStamina | `upgrades[i].forceStamina` | `forceStamina` | ✓ 45/45 相同 |
| costType / costValue | `upgrades[i].costType/costValue` | `costType/costValue` | ✓ 45/45 相同（例 あのときの約束 `ExamCostType_ExamReview:3`） |
| descriptions | `upgrades[i].descriptions[]`（type/targetId/text.ja） | `produceDescriptions[]`（produceDescriptionType/targetId/text） | ✓ **整条序列逐元素相同**（0 处 diff，去 `<nobr>` 后字符串相等） |
| movePositionType | `upgrades[i].movePositionType` | `playMovePositionType` | **✗ 不可比**：wiki 全 1732 条均为 `""`；master 为 `Lost`/`Grave`。见 2.3 |
| （wiki 无字段） | — | `playProduceExamTriggerId`,`playEffects`,`moveEffectTriggerType`,`moveProduceExamEffectIds`,`isEndTurnLost`,`produceCardStatusEnchantId`,`isRestrict`,… | wiki 未导出 ⇒ `未找到` 对照（master 侧已解析列于 2.2） |

### 2.2 逐卡数值（wiki 与 master 一致，故合并为一列；`playEffects` 为 master 解析结果）

| 卡 (id) | 版本 | stamina | forceStamina | cost | movePos(master) | master 解析效果（playEffects） | 使用条件 trigger | wiki 卡面文（去标签） |
|---|---|---|---|---|---|---|---|---|
| p_card-02-ido-3_140 | 私は、決して | 6 | 0 | Unknown:0 | Lost | ExamLessonValueMultipleDependReviewOrAggressive 05・使用数追加+1・ExamReview 8・ExamCardDraw 1 | none-card_play_aggressive_up-9 | やる気が9以上の場合、使用可プライド（5ターン）スキルカード使用数追加+1好印象+8スキルカードを引く重複不可レッスン中1回 |
| p_card-02-ido-3_140 | 私は、決して+ | 4 | 0 | Unknown:0 | Lost | ExamLessonValueMultipleDependReviewOrAggressive 05・使用数追加+1・ExamReview 9・ExamCardDraw 1 | none-card_play_aggressive_up-9 | やる気が9以上の場合、使用可プライド（5ターン）スキルカード使用数追加+1好印象+9スキルカードを引く重複不可レッスン中1回 |
| p_card-02-ido-3_140 | 私は、決して++ | 4 | 0 | Unknown:0 | Lost | ExamLessonValueMultipleDependReviewOrAggressive 05・使用数追加+1・ExamReview 11・ExamCardDraw 1 | none-card_play_aggressive_up-9 | やる気が9以上の場合、使用可プライド（5ターン）スキルカード使用数追加+1好印象+11スキルカードを引く重複不可レッスン中1回 |
| p_card-02-ido-3_140 | 私は、決して+++ | 4 | 0 | Unknown:0 | Lost | ExamLessonValueMultipleDependReviewOrAggressive 05・使用数追加+1・ExamReview 13・ExamCardDraw 1 | none-card_play_aggressive_up-9 | やる気が9以上の場合、使用可プライド（5ターン）スキルカード使用数追加+1好印象+13スキルカードを引く重複不可レッスン中1回 |
| p_card-02-men-2_008 | イメトレ | 4 | 0 | Unknown:0 | Lost | ExamBlock 7・ExamCardPlayAggressive 4 |  | 元気+7やる気+4レッスン中1回 |
| p_card-02-men-2_008 | イメトレ+ | 4 | 0 | Unknown:0 | Lost | ExamBlock 11・ExamCardPlayAggressive 5 |  | 元気+11やる気+5レッスン中1回 |
| p_card-02-men-2_008 | イメトレ++ | 3 | 0 | Unknown:0 | Lost | ExamBlock 11・ExamCardPlayAggressive 5 |  | 元気+11やる気+5レッスン中1回 |
| p_card-02-men-2_008 | イメトレ+++ | 2 | 0 | Unknown:0 | Lost | ExamBlock 11・ExamCardPlayAggressive 5 |  | 元気+11やる気+5レッスン中1回 |
| p_card-02-men-2_101 | 冒険心 | 3 | 0 | Unknown:0 | Lost | ExamReview 6・使用数追加+1・ExamCardDraw 1・ExamCardCreateId p_card-00-acc-0_002-0-deck_random-1_1 |  | 好印象+6スキルカード使用数追加+1スキルカードを引く眠気を山札のランダムな位置に生成重複不可レッスン中1回 |
| p_card-02-men-2_101 | 冒険心+ | 2 | 0 | Unknown:0 | Lost | ExamReview 7・使用数追加+1・ExamCardDraw 1・ExamCardCreateId p_card-00-acc-0_002-0-deck_random-1_1 |  | 好印象+7スキルカード使用数追加+1スキルカードを引く眠気を山札のランダムな位置に生成重複不可レッスン中1回 |
| p_card-02-men-2_101 | 冒険心++ | 1 | 0 | Unknown:0 | Lost | ExamReview 7・使用数追加+1・ExamCardDraw 1・ExamCardCreateId p_card-00-acc-0_002-0-deck_random-1_1 |  | 好印象+7スキルカード使用数追加+1スキルカードを引く眠気を山札のランダムな位置に生成重複不可レッスン中1回 |
| p_card-02-men-2_101 | 冒険心+++ | 0 | 0 | Unknown:0 | Lost | ExamReview 7・使用数追加+1・ExamCardDraw 1・ExamCardCreateId p_card-00-acc-0_002-0-deck_random-1_1 |  | 好印象+7スキルカード使用数追加+1スキルカードを引く眠気を山札のランダムな位置に生成重複不可レッスン中1回 |
| p_card-02-act-3_039 | 届いて！ | 0 | 1 | Unknown:0 | Lost | ExamLessonDependBlock 3200/1000 | none-block_up-7 | 体力消費1元気が7以上の場合、使用可元気の320%分パラメータ上昇させ、元気を0にする重複不可レッスン中1回 |
| p_card-02-act-3_039 | 届いて！+ | 0 | 1 | Unknown:0 | Lost | ExamLessonDependBlock 4000/1000 | none-block_up-7 | 体力消費1元気が7以上の場合、使用可元気の400%分パラメータ上昇させ、元気を0にする重複不可レッスン中1回 |
| p_card-02-act-3_039 | 届いて！++ | 0 | 1 | Unknown:0 | Lost | ExamLessonDependBlock 4200/1000 | none-block_up-7 | 体力消費1元気が7以上の場合、使用可元気の420%分パラメータ上昇させ、元気を0にする重複不可レッスン中1回 |
| p_card-02-act-3_039 | 届いて！+++ | 0 | 1 | Unknown:0 | Lost | ExamLessonDependBlock 4600/1000 | none-block_up-7 | 体力消費1元気が7以上の場合、使用可元気の460%分パラメータ上昇させ、元気を0にする重複不可レッスン中1回 |
| p_card-02-act-3_045 | あのときの約束 | 0 | 0 | ExamReview:3 | Lost | ExamBlock 14・ExamLessonDependBlock 1400・ExamLessonDependExamCardPlayAggressive 2000 | none-card_play_aggressive_up-3 | 好印象消費3やる気が3以上の場合、使用可元気+14元気の140%分パラメータ上昇やる気の200%分パラメータ上昇重複不可レッスン中1回 |
| p_card-02-act-3_045 | あのときの約束+ | 0 | 0 | ExamReview:3 | Lost | ExamBlockAddMultipleAggressive 20/500・ExamLessonDependBlock 1500・ExamLessonDependExamCardPlayAggressive 2500 | none-card_play_aggressive_up-3 | 好印象消費3やる気が3以上の場合、使用可元気+20（やる気効果を1.5倍適用）元気の150%分パラメータ上昇やる気の250%分パラメータ上昇重複不可レッスン中1回 |
| p_card-02-act-3_045 | あのときの約束++ | 0 | 0 | ExamReview:3 | Lost | ExamBlockAddMultipleAggressive 20/500・ExamLessonDependBlock 1700・ExamLessonDependExamCardPlayAggressive 3000 | none-card_play_aggressive_up-3 | 好印象消費3やる気が3以上の場合、使用可元気+20（やる気効果を1.5倍適用）元気の170%分パラメータ上昇やる気の300%分パラメータ上昇重複不可レッスン中1回 |
| p_card-02-act-3_045 | あのときの約束+++ | 0 | 0 | ExamReview:3 | Lost | ExamBlockAddMultipleAggressive 20/1000・ExamLessonDependBlock 1900・ExamLessonDependExamCardPlayAggressive 3000 | none-card_play_aggressive_up-3 | 好印象消費3やる気が3以上の場合、使用可元気+20（やる気効果を2倍適用）元気の190%分パラメータ上昇やる気の300%分パラメータ上昇重複不可レッスン中1回 |
| p_card-00-sup-3_152 | 夏夜に咲く思い出 | 7 | 0 | Unknown:0 | Lost | ExamCardMove p_card_search-deck_grave-p_card-00-acc-0_002-lost-random-1_1・使用数追加+1・状態付与 enchant-p_card-00-sup-3_152-enc01(turn -1) |  | ランダムな山札か捨札の眠気を除外に移動スキルカード使用数追加+1以降、スキルカードを5回使用するごとに、パラメータ+4重複不可レッスン中1回 |
| p_card-00-sup-3_152 | 夏夜に咲く思い出+ | 4 | 0 | Unknown:0 | Lost | ExamCardMove p_card_search-deck_grave-p_card-00-acc-0_002-lost-random-1_1・使用数追加+1・状態付与 enchant-p_card-00-sup-3_152-enc01(turn -1) |  | ランダムな山札か捨札の眠気を除外に移動スキルカード使用数追加+1以降、スキルカードを5回使用するごとに、パラメータ+4重複不可レッスン中1回 |
| p_card-00-sup-3_152 | 夏夜に咲く思い出++ | 3 | 0 | Unknown:0 | Lost | ExamCardMove p_card_search-deck_grave-p_card-00-acc-0_002-lost-random-1_1・使用数追加+1・状態付与 enchant-p_card-00-sup-3_152-enc01(turn -1) |  | ランダムな山札か捨札の眠気を除外に移動スキルカード使用数追加+1以降、スキルカードを5回使用するごとに、パラメータ+4重複不可レッスン中1回 |
| p_card-00-sup-3_152 | 夏夜に咲く思い出+++ | 2 | 0 | Unknown:0 | Lost | ExamCardMove p_card_search-deck_grave-p_card-00-acc-0_002-lost-random-1_1・使用数追加+1・状態付与 enchant-p_card-00-sup-3_152-enc01(turn -1) |  | ランダムな山札か捨札の眠気を除外に移動スキルカード使用数追加+1以降、スキルカードを5回使用するごとに、パラメータ+4重複不可レッスン中1回 |
| p_card-02-men-2_057 | ゆめみごこち | 0 | 0 | ExamReview:2 | Grave | ExamCardPlayAggressive 4・使用数追加+1 |  | 好印象消費2やる気+4スキルカード使用数追加+1重複不可 |
| p_card-02-men-2_057 | ゆめみごこち+ | 0 | 0 | ExamReview:1 | Grave | ExamCardPlayAggressive 5・使用数追加+1 |  | 好印象消費1やる気+5スキルカード使用数追加+1重複不可 |
| p_card-02-men-2_057 | ゆめみごこち++ | 0 | 0 | ExamReview:1 | Grave | ExamCardPlayAggressive 6・使用数追加+1 |  | 好印象消費1やる気+6スキルカード使用数追加+1重複不可 |
| p_card-02-men-2_057 | ゆめみごこち+++ | 0 | 0 | ExamReview:1 | Grave | ExamCardPlayAggressive 7・使用数追加+1 |  | 好印象消費1やる気+7スキルカード使用数追加+1重複不可 |
| p_card-02-men-2_056 | 止められない想い | 0 | 4 | Unknown:0 | Lost | ExamCardPlayAggressive 3・ExamReview 3・使用数追加+1 |  | 体力消費4やる気+3好印象+3スキルカード使用数追加+1重複不可レッスン中1回 |
| p_card-02-men-2_056 | 止められない想い+ | 0 | 4 | Unknown:0 | Lost | ExamCardPlayAggressive 4・ExamReview 5・使用数追加+1 |  | 体力消費4やる気+4好印象+5スキルカード使用数追加+1重複不可レッスン中1回 |
| p_card-02-men-2_056 | 止められない想い++ | 0 | 3 | Unknown:0 | Lost | ExamCardPlayAggressive 4・ExamReview 5・使用数追加+1 |  | 体力消費3やる気+4好印象+5スキルカード使用数追加+1重複不可レッスン中1回 |
| p_card-02-men-2_056 | 止められない想い+++ | 0 | 3 | Unknown:0 | Lost | ExamBlock 1・ExamCardPlayAggressive 4・ExamReview 5・使用数追加+1 |  | 体力消費3元気+1やる気+4好印象+5スキルカード使用数追加+1重複不可レッスン中1回 |
| p_card-02-men-3_002 | 私がスター | 0 | 0 | ExamReview:2 | Lost | ターン追加+1・使用数追加+1 |  | 好印象消費2ターン追加+1スキルカード使用数追加+1重複不可レッスン中1回 |
| p_card-02-men-3_002 | 私がスター+ | 0 | 0 | ExamReview:1 | Lost | ターン追加+1・使用数追加+1・ExamCardDraw 1 |  | 好印象消費1ターン追加+1スキルカード使用数追加+1スキルカードを引く重複不可レッスン中1回 |
| p_card-02-men-3_002 | 私がスター++ | 0 | 0 | ExamReview:1 | Lost | ExamBlock 1・ターン追加+1・使用数追加+1・ExamCardDraw 1 |  | 好印象消費1元気+1ターン追加+1スキルカード使用数追加+1スキルカードを引く重複不可レッスン中1回 |
| p_card-02-men-3_002 | 私がスター+++ | 0 | 0 | ExamReview:1 | Lost | ExamBlock 5・ターン追加+1・使用数追加+1・ExamCardDraw 1 |  | 好印象消費1元気+5ターン追加+1スキルカード使用数追加+1スキルカードを引く重複不可レッスン中1回 |
| p_card-02-men-0_012 | 意識の基本 | 2 | 0 | Unknown:0 | Grave | ExamBlock 1・ExamCardPlayAggressive 2 |  | 元気+1やる気+2 |
| p_card-02-men-0_012 | 意識の基本+ | 2 | 0 | Unknown:0 | Grave | ExamBlock 2・ExamCardPlayAggressive 3 |  | 元気+2やる気+3 |
| p_card-02-men-0_012 | 意識の基本++ | 2 | 0 | Unknown:0 | Grave | ExamBlock 4・ExamCardPlayAggressive 3 |  | 元気+4やる気+3 |
| p_card-02-men-0_012 | 意識の基本+++ | 2 | 0 | Unknown:0 | Grave | ExamBlock 7・ExamCardPlayAggressive 3 |  | 元気+7やる気+3 |
| p_card-02-act-0_037 | アイコンタクトの基本 | 0 | 3 | Unknown:0 | Lost | ExamLessonDependBlock 1000 | none-card_play_aggressive_up-3 | 体力消費3やる気が3以上の場合、使用可元気の100%分パラメータ上昇レッスン中1回 |
| p_card-02-act-0_037 | アイコンタクトの基本+ | 0 | 2 | Unknown:0 | Lost | ExamLessonDependBlock 1200 | none-card_play_aggressive_up-3 | 体力消費2やる気が3以上の場合、使用可元気の120%分パラメータ上昇レッスン中1回 |
| p_card-02-act-0_037 | アイコンタクトの基本++ | 0 | 1 | Unknown:0 | Lost | ExamLessonDependBlock 1200 | none-card_play_aggressive_up-3 | 体力消費1やる気が3以上の場合、使用可元気の120%分パラメータ上昇レッスン中1回 |
| p_card-02-act-0_037 | アイコンタクトの基本+++ | 0 | 0 | Unknown:0 | Lost | ExamLessonDependBlock 1200 | none-card_play_aggressive_up-3 | やる気が3以上の場合、使用可元気の120%分パラメータ上昇レッスン中1回 |
| p_card-00-acc-0_002 | 眠気 | 0 | 0 | Unknown:0 | Lost |  |  | レッスン中1回 |

> 注：2.2 表「使用条件 trigger」列是 master `playProduceExamTriggerId` 去掉 `e_trigger-` 前缀后的简写（空 = 无使用条件）；「master 解析效果」列的数值即 `playEffects[i].produceExamEffectId` 指向的 `ProduceExamEffect.effectValue1` / `effectCount`。

### 2.3 逐项确认（含题目点名的小项）

| 题目点 | 结论 | 证据 |
|---|---|---|
| イメトレ 每级 ExamBlock = 7/11/11/11 | ✓ | `ProduceExamEffect` `e_effect-exam_block-0007/-0011/-0011/-0011`（v1=7/11/11/11）；卡面文同 |
| 夏夜に咲く思い出 stamina = 7/4/3/2 | ✓ | `ProduceCard` id=`p_card-00-sup-3_152` 各 upgradeCount 的 `stamina`；wiki 同值 |
| 私は、決して 好印象 8/9/11/13 + プライド5ターン | ✓ | `e_effect-exam_review-0008/-0009/-0011/-0013`；`e_effect-exam_lesson_value_multiple_depend_review_or_aggressive-05`（`effectTurn=5`）；trigger `e_trigger-none-card_play_aggressive_up-9`(fieldStatusValues=[9]) |
| 冒険心 生成眠気 | ✓ | `e_effect-exam_card_create_id-p_card-00-acc-0_002-0-deck_random-1_1`（山札ランダム位置） |
| 届いて！ 元気消費 | ✓（含 [推断]） | `e_effect-exam_lesson_depend_block-3200-1000-01`：v1=3200→「元気の320%」、v2=1000→卡面文「元気を0にする」（id 尾码 1000 与 v2=1000 一致，且 v2=0 的同类效果 `…-1400-01` 卡面文无「元気を0」）|
| あのときの約束+++ 元気+20(やる気効果2倍) | ✓ | `e_effect-exam_block_add_multiple_aggressive-0020-1000-01`（v2=1000；+=1.5倍档 500）。500⇔「1.5倍」、1000⇔「2倍」在 4 个 upgrade 上一致 |
| 夏夜 的 `enchant-p_card-00-sup-3_152-enc01` | ✓ 存在且两侧一致 | `ProduceExamStatusEnchant`(id=…-enc01) → trigger `e_trigger-exam_play_count_interval-5` → `e_effect-exam_lesson-0004-01`(+4)，与卡面文「5回ごとに+4」一致 |
| customize 路径 / grow 效果 | 未找到（wiki 侧无表）；master 侧本局 12 张牌 **0 条** grow | wiki `data/` 下只有 characters/idol-cards/p-cards/p-items/support-cards，无 ProduceCardCustomize/GrowEffect 表；`ProduceCard` 本局 45 行的 `produceCardStatusEnchantId`、`moveProduceExamEffectIds`、含 `ProduceCardGrowEffectType_*` 的描述行均为空/Unknown |
| movePositionType ⇔ 卡面「レッスン中1回」 | ✓ 自洽 45/45 | master `playMovePositionType=…_Lost` 的行卡面均有「レッスン中1回」；`…_Grave`（ゆめみごこち/意識の基本）的行均无。无一处例外 |
| 描述文本承诺的效果 vs 数据行 | ✓ 一致 | 每个 upgrade 的卡面数值都等于其 `playEffects` 解析值（见 2.2 两列）；trigger 的 `fieldStatusValues` 也等于卡面阈值 |

## 3. B. 三条考试内直接効果（道具）

先在 `p-items/` 按名字找到（`名前` 精确匹配；`ふさわしい、私+` = `pitem_02-3-164-1` 是另一张卡，本局用的是**无加号**版）：
`ふさわしい、私`→`pitem_02-3-164-0`；`天川ラーメン巡り`→`pitem_00-3-010-0`；`寝心地は良好`→`pitem_02-3-262-0`。
实机交叉：`statusEffects[]` 三条状态的名字/文本/triggerId/effects/uses 与下表完全对应（`uses` 2/1/1）。

| 道具 | wiki 值（`p-items/*.json` 描述，去标签） | exam-sim/data 值（ProduceItemEffect → ProduceExamStatusEnchant 链） | 是否一致 | 备注 |
|---|---|---|---|---|
| **ふさわしい、私** `pitem_02-3-164-0` | 直接効果でやる気が増加後、元気が7以上の場合、やる気+4元気+1体力消費2（レッスン内2回） | ProduceItem.produceItemEffectIds_ = <code>p_item_effect-exam_status_enchant-inf-02-enchant-pitem_02-3-164-0-enc01</code><br>→ ProduceItemEffect: effectType=ExamStatusEnchant, effectCount=<b>2</b>, effectTurn=<b>-1</b><br>→ ProduceExamStatusEnchant <code>enchant-p_item_effect_02-3-164-0-enc01</code><br>&nbsp;&nbsp;trigger=<code>e_trigger-exam_status_change-block_up-7-exam_card_play_aggressive</code><br>&nbsp;&nbsp;effects=<br>&nbsp;&nbsp;· card_play_aggressive-0004 [v1=4]<br>&nbsp;&nbsp;· block-0001 [v1=1]<br>&nbsp;&nbsp;· stamina_reduce_fix-0002 [v1=2]<br>enchant 描述：直接効果でやる気が増加後、元気が7以上の場合、やる気+4元気+1体力消費2 | **✓**（wiki 描述 == enchant 描述 + `（レッスン内N回）`，去标签后逐字符相等，3/3） | EffectCount=使用次数；EffectTurn=-1=レッスン中；wiki 自身不导出 trigger/effect id |
| **天川ラーメン巡り** `pitem_00-3-010-0` | 【ボーカルレッスン・ボーカルターンのみ】ターン開始時、スキルカード使用数追加+1（レッスン内1回） | ProduceItem.produceItemEffectIds_ = <code>p_item_effect-exam_status_enchant-inf-01-enchant-pitem_00-3-010-0-enc01</code><br>→ ProduceItemEffect: effectType=ExamStatusEnchant, effectCount=<b>1</b>, effectTurn=<b>-1</b><br>→ ProduceExamStatusEnchant <code>enchant-p_item_effect_00-3-010-0-enc01</code><br>&nbsp;&nbsp;trigger=<code>e_trigger-exam_start_turn-lesson_vocal</code><br>&nbsp;&nbsp;effects=<br>&nbsp;&nbsp;· playable_value_add-01 [v1=0,cnt=1]<br>enchant 描述：【ボーカルレッスン・ボーカルターンのみ】ターン開始時、スキルカード使用数追加+1 | **✓**（wiki 描述 == enchant 描述 + `（レッスン内N回）`，去标签后逐字符相等，3/3） | EffectCount=使用次数；EffectTurn=-1=レッスン中；wiki 自身不导出 trigger/effect id |
| **寝心地は良好** `pitem_02-3-262-0` | 【ダンスレッスン・ダンスターンのみ】直接効果でやる気が増加後、好印象増加量増加+50%（2ターン）やる気増加量増加+50%（2ターン）（レッスン内1回） | ProduceItem.produceItemEffectIds_ = <code>p_item_effect-exam_status_enchant-inf-01-enchant-pitem_02-3-262-0-enc01</code><br>→ ProduceItemEffect: effectType=ExamStatusEnchant, effectCount=<b>1</b>, effectTurn=<b>-1</b><br>→ ProduceExamStatusEnchant <code>enchant-p_item_effect_02-3-262-0-enc01</code><br>&nbsp;&nbsp;trigger=<code>e_trigger-exam_status_change-exam_card_play_aggressive-lesson_dance</code><br>&nbsp;&nbsp;effects=<br>&nbsp;&nbsp;· review_additive-0500-02 [v1=500,turn=2]<br>&nbsp;&nbsp;· aggressive_additive-0500-02 [v1=500,turn=2]<br>enchant 描述：【ダンスレッスン・ダンスターンのみ】直接効果でやる気が増加後、好印象増加量増加+50%（2ターン）やる気増加量増加+50%（2ターン） | **✓**（wiki 描述 == enchant 描述 + `（レッスン内N回）`，去标签后逐字符相等，3/3） | EffectCount=使用次数；EffectTurn=-1=レッスン中；wiki 自身不导出 trigger/effect id |

### 3.1 触发条件语义（与卡牌 trigger 同一套）

| trigger id | 表字段（`ProduceExamTrigger.json`） | 含义 | 与 wiki 文对照 |
|---|---|---|---|
| `e_trigger-exam_status_change-block_up-7-exam_card_play_aggressive` | phaseTypes=[ExamStatusChange] fieldStatusTypes=[BlockUp] fieldStatusValues=[7] effectTypes=[ExamCardPlayAggressive] | 「直接効果でやる気が増加後、元気が7以上の場合」 | ✓ 与 wiki/enchant 描述逐字相符 |
| `e_trigger-exam_start_turn-lesson_vocal` | phaseTypes=[ExamStartTurn] lessonType=LessonVocal | 「ターン開始時（ボーカルレッスン/ターンのみ）」 | ✓ |
| `e_trigger-exam_status_change-exam_card_play_aggressive-lesson_dance` | phaseTypes=[ExamStatusChange] effectTypes=[ExamCardPlayAggressive] lessonType=LessonDance | 「直接効果でやる気が増加後（ダンスレッスン/ターンのみ）」 | ✓ |

### 3.2 需要注意的两处「看似差异」

- **`ProduceItem.produceDescriptions_` 全表为 null**（1075/1075 行），道具描述不在 ProduceItem 里；wiki 的描述 = `ProduceItemEffect.produceExamStatusEnchantId` 指向的 enchant 描述 + `（レッスン内{EffectCount}回）`。模拟器若直接读 `ProduceItem.produceDescriptions` 会拿不到文字（`lib/master.js:104-116` 已按链解析，无需改动）。
- **同名 enchant 有两份**：`enchant-pitem_02-3-164-0-enc01`（效果分割符为「・」）与 `enchant-p_item_effect_02-3-164-0-enc01`（无「・」，被 `ProduceItemEffect` 实际引用，也是 wiki 文本来源）；两者 `produceExamTriggerId` 与 `produceExamEffectIds` 完全相同（ふさわしい、私/寝心地は良好 均已核对），差异只在描述分隔符 ⇒ **不是数据冲突**。
- ふさわしい、私 的 `体力消費2` 是**追加消耗**（`e_effect-exam_stamina_reduce_fix-0002`, v1=2），不是减免：与卡面文「体力消費2」一致（[推断]：该效果类型无其它出处）。

## 4. C. 本场考试配置

### 4.1 `ExamSetting` / `p_exam_setting-1`

**wiki 侧：`未找到`** —— 20260927 发行版 `data/` 只有 characters.json / idol-cards/ / p-cards/ / p-items/ / support-cards/，`grep -rl "exam_setting"` 0 命中（`grep -ril "gimmick|exam_battle"` 的命中只是卡/道具描述里的普通文本）。故本节的「wiki 值」列一律记 `未找到`，核对改为 **master ↔ dump.cs 字段定义 ↔ 实机采样**。

| 字段（题目点名） | wiki 值 | exam-sim/data 值 (`ExamSetting.json` id=`p_exam_setting-1`) | 是否一致 | 备注 / 实机对照 |
|---|---|---|---|---|
| `turnStartDistribute` | 未找到 | **3** | ✓（与 dump.cs 字段对应；wiki 无对照） | 回合开始发牌数；开局发牌 = 3 张 ✓ |
| `examTurnEndRecoveryStamina` | 未找到 | **2** | ✓（与 dump.cs 字段对应；wiki 无对照） | **实机采样无法确证**：见 4.1.1 |
| `handLimit` | 未找到 | **5** | ✓（与 dump.cs 字段对应；wiki 无对照） | 实测手牌数上限符合 |
| `holdLimit` | 未找到 | **2** | ✓（与 dump.cs 字段对应；wiki 无对照） | 无实机对照数据 |
| `examParameterBuffPermil` | 未找到 | **1500** | ✓（与 dump.cs 字段对应；wiki 无对照） | 好調 ×1.5 |
| `examConcentrationLessonValueMultiplePermil` | 未找到 | **2000** | ✓（与 dump.cs 字段对应；wiki 无对照） | 集中 ×2.0（另有 `…Permil1/2`=2000/2500 分步） |
| `examFullPowerLessonValueMultiplePermil` | 未找到 | **3000** | ✓（与 dump.cs 字段对应；wiki 无对照） | 絶好調 ×3.0 |
| `examBlockAddDownPermil` | 未找到 | **667** | ✓（与 dump.cs 字段对应；wiki 无对照） | 元気増加ダウン乘区（README §3.10 索引锚点 [4]） |
| `fullPowerPlayableValueAdd` | 未找到 | **1** | ✓（与 dump.cs 字段对应；wiki 无对照） | 全力入場 +1 使用数（README §3.10 索引锚点 [9]） |

其余与本场相关的同表值（供引擎核对）：`examGimmickParameterDebuffPermil`=667（不調乘区，对应 T7 机关）、`examStaminaConsumptionDownPermil`=500、`examStaminaConsumptionAddPermil`=1000、`examStaminaConsumptionAddDownPermil`=1250、`examStaminaConsumptionDownAddPermil`=600、`examStaminaReduceChange`=1、`examParameterBuffMultiplePerTurnPermil`=100、`examBuffConsumptionDownPermil`=500、`examBuffConsumptionAddPermil`=1000、`produceExamPanicStaminaCandidates`=[1..15]、`examLessonValueMultipleDependReviewOrAggressive(…Multiple)=20/(…Max)=500`（← 私は、決して 的 `…-05` 效果正走这一对）。

#### 4.1.1 `examTurnEndRecoveryStamina=2` 的实机对账（**未确定**）

- 47 条采样里体力总共只有 4 次 +2：序号 15→16、21→22、30→31、32→33；回合边界（序号 3→4、9→10、14→15、22→23、28→29、39→40、42→43）体力全部不变。
- 其中 15→16 之间（18:08:22→18:08:26，T4 内）唯一的出牌是 `ゆめみごこち+`（`stamina=0`、`costType=ExamReview:1`，见 2.2）⇒ 该 +2 **不可能来自出牌消耗**，是一次真实回复（[推断] 即回合结算回复）。
- 但其余多数回合看不到 +2，说明采样粒度（2s 间隔、部分 4–8s 空档）不足以判定「每回合 +2」。结论：**不能证实 2，也不能证实 README §97 的「本场实测为 0」**；需按「出牌体力消耗总和 + 结算时机」逐回合对账（ReTurnLoop 范围）。

#### 4.1.2 字段完整性（发现 1 处缺字段）

逐字段与 `dump.cs`（`ExamSetting` 类，976196 起）比对：

| 项 | 结果 |
|---|---|
| protobuf 字段（dump 声明 47+2 重复字段=49）↔ JSON 48 键 | JSON 顺序 = `dump.cs` 声明顺序（id=field1、ExamStaminaConsumptionDownPermil=field3 … 与 JSON 内第 2 个字段一致） |
| **缺字段** | `ExamFullPowerPointReduceCancelDisable`（**protobuf field 55**，`private bool`, `dump.cs:976299`）在 `ExamSetting.json` 中**不存在**；其余字段齐全 |
| 非 protobuf 私有成员 | `_examBattleConditionThresholdMultipleScore`（Nullable<int>，无 FieldNumber，运行时缓存，不进 master） |
| README §3.10 的索引锚点 | 成立但**口径不同**：README 的 `[4]=examBlockAddDownPermil`、`[9]=fullPowerPlayableValueAdd` 对应 **JSON 行内第 4/9 个字段（1-based，id 计为 1）**；对应的 protobuf 字段号其实是 5 和 10（`dump.cs:976207`=`ExamBlockAddDownPermilFieldNumber = 5`、`976217`=`FullPowerPlayableValueAddFieldNumber = 10`）。若后续代码按 protobuf 字段号取值会错位，需按此口径复述 |

### 4.2 `ProduceExamBattleConfig`（**未能唯一锁定行**，只锁定家族）

| 项 | 结果 | 证据 |
|---|---|---|
| wiki 侧 | `未找到` | wiki 发行版无 exam 表（同 4.1） |
| 是否记录了 config id | **否** | 仅含 `settingId=p_exam_setting-1`、`limitTurn=12`、`seed`；无 `battle_config` 字样 |
| 是否有表引用 config id | **无** | 扫描 `data/*.json` 全部 17 张表的键，只有 `ExamSetting.examGimmickParameterDebuffPermil` 命中 gimmick/exam 关键词；`ExamSetting` 也没有指向 config 的字段 ⇒ 考试→config 的映射表**不在本次导出**里（很可能在未导出的 produce/tower master） |
| 可锁定的家族 | `tower_001` | 由 4.3 的机关组 id 前缀 `p_exam_gimmick-tower_001-…` 得到（同一批次机关） |
| 该家族 `turn_=12` 的行 | **50 条**（全表 `turn_=12` 共 239 条；全表 turn 直方图 {4:3,6:6,8:25,9:125,10:25,11:32,12:239,14:25,15:10,16:25,17:10,18:85,20:60,25:10}） | `ProduceExamBattleConfig.json` |

字段语义（[推断]，依据：全部 960 组非零 triple 都满足 `Bad < 正常 < Excellent`，0 例外）：`turn_`=回合上限；`vocal_/dance_/visual_`=该属性「普通」判定线；`*Excellent_/*Bad_`=上/下档线；`produceExamBattleScoreConfigId_` 指向 `ProduceExamBattleScoreConfig`（`parameter_`,`vocalPermil_`,`dancePermil_`,`visualPermil_`）。

候选行示例（家族 `tower_001` ∩ `turn_=12`，取前 8 条）：

| id | turn | vocal | dance | visual | Excellent(v,d,vi) | Bad(v,d,vi) |
|---|---|---|---|---|---|---|
| `p_exam_battle_config-tower_001-1014_1239_1502-1173_1434_1737-turn_12` | 12 | 1014 | 1239 | 1502 | 1173,1434,1737 | 914,1139,1402 |
| `p_exam_battle_config-tower_001-1030_343_914-1519_506_1351-turn_12` | 12 | 1030 | 343 | 914 | 1519,506,1351 | 930,243,814 |
| `p_exam_battle_config-tower_001-1030_503_755-1519_743_1115-turn_12` | 12 | 1030 | 503 | 755 | 1519,743,1115 | 930,403,655 |
| `p_exam_battle_config-tower_001-1030_755_503-1519_1115_743-turn_12` | 12 | 1030 | 755 | 503 | 1519,1115,743 | 930,655,403 |
| `p_exam_battle_config-tower_001-1064_1301_1576-1217_1487_1802-turn_12` | 12 | 1064 | 1301 | 1576 | 1217,1487,1802 | 964,1201,1476 |
| `p_exam_battle_config-tower_001-1092_902_738-1512_1248_1021-turn_12` | 12 | 1092 | 902 | 738 | 1512,1248,1021 | 992,802,638 |
| `p_exam_battle_config-tower_001-1126_1877_751-1412_2063_868-turn_12` | 12 | 1126 | 1877 | 751 | 1412,2063,868 | 1026,1777,651 |
| `p_exam_battle_config-tower_001-1182_1970_788-1504_2100_900-turn_12` | 12 | 1182 | 1970 | 788 | 1504,2100,900 | 1082,1870,688 |

> 结论：**未确定**（不等于不一致）。要落地「判定线」需要在实机侧补记 battle config id（`exam_plan`/`exam_state` 层已有能力），或导出 produce/tower 侧引用表。

### 4.3 本场三条机关（`ProduceExamGimmickEffectGroup`）

**已精确定位**：三条机关同属一个分组 id `p_exam_gimmick-tower_001-exam_card_play_aggressive-0001-stage_001`，该 id 在表中**恰好 3 行**，与实测的 3 条机关一一对应（文本逐字相同）。
实测 plan 已记录同一 id 与同一组条件/effect id ⇒ 硬证据链闭合。

| # | 行 id | startTurn | fieldStatusType | fieldStatusValue | checkType | isPositive | produceExamEffectId | 表内描述 | 实测记录 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `p_exam_gimmick-tower_001-exam_card_play_aggressive-0001-stage_001` | **4** | ProduceExamFieldStatusType_CardPlayAggressiveUp | **5** | ProduceExamTriggerCheckType_Unknown | true | `e_effect-exam_status_enchant-inf-enchant-tower_001-exam_card_play_aggressive-0001-stage_001-enc01` | やる気が5以上の場合、以降、ターン終了時、やる気<nobr>+2</nobr> | やる気が5以上の場合、以降、ターン終了時、やる気+2 |
| 2 | `p_exam_gimmick-tower_001-exam_card_play_aggressive-0001-stage_001` | **7** | ProduceExamFieldStatusType_CardPlayAggressiveUp | **18** | ProduceExamTriggerCheckType_Not | false | `e_effect-exam_gimmick_parameter_debuff-05` | やる気が17以下の場合、不調<nobr>5ターン</nobr> | やる気が17以下の場合、不調5ターン |
| 3 | `p_exam_gimmick-tower_001-exam_card_play_aggressive-0001-stage_001` | **9** | ProduceExamFieldStatusType_BlockUp | **75** | ProduceExamTriggerCheckType_Unknown | true | `e_effect-exam_status_enchant-inf-enchant-tower_001-exam_card_play_aggressive-0001-stage_001-enc02` | 元気が75以上の場合、以降、ターン終了時、元気の<nobr>100%</nobr>分パラメータ上昇 | 元気が75以上の場合、以降、ターン終了時、元気の100%分パラメータ上昇 |

| # | 二次展开（effect → enchant → trigger → 数值） | 与实测的对照 |
|---|---|---|
| 1 | `e_effect-exam_status_enchant-inf-….enc01`(ExamStatusEnchant, effectTurn=**-1**=以降) → `ProduceExamStatusEnchant enchant-tower_001-…-enc01`：trigger `e_trigger-exam_end_turn`，effects [`e_effect-exam_card_play_aggressive-0002`(**v1=2**)]，描述「ターン終了時、やる気+2」 | ✓ T4 / 机关[0] |
| 2 | `e_effect-exam_gimmick_parameter_debuff-05`(ExamGimmickParameterDebuff, **effectTurn=5**) ，不調乘区来自 `ExamSetting.examGimmickParameterDebuffPermil=667` | ✓ T7 / `gimmicks[1]` |
| 3 | `e_effect-exam_status_enchant-inf-….enc02`(effectTurn=-1) → `enchant-tower_001-…-enc02`：trigger `e_trigger-exam_end_turn`，effects [`e_effect-exam_lesson_depend_block-1000-01`(**v1=1000**)]，描述「ターン終了時、元気の100%分パラメータ上昇」 | ✓ T9 / `gimmicks[2]` |

**条件数值口径（重要，可复用到引擎）**：`fieldStatusCheckType=Unknown` ⇒ 「≥ fieldStatusValue」（やる気≥5、元気≥75）；`fieldStatusCheckType=Not` ⇒ 「< fieldStatusValue」，因此表值 **18** 对应卡面文「17以下」（阈值+1）。同一口径在卡牌 trigger 上也成立（`e_trigger-none-block_up-7` fieldStatusValues=[7] ⇔ 「元気が7以上」）。

> 注：`p_e_gim-…-produce-00X-hard-first` 家族里也有文本形似的「やる気が5以上の場合、やる気+2」行，但其 `startTurn=6` 且描述**没有**「以降、ターン終了時」；本场判定只能用 `tower_001` 那组（三行全部逐字对上 3/3）。

## 5. 未找到 / 未确定 清单（不要当成「不一致」）

| 项 | 状态 | 原因 | 补数据的方式 |
|---|---|---|---|
| wiki 侧 exam 相关全部（ExamSetting / ProduceExamBattleConfig / Gimmick / Trigger / Effect / StatusEnchant / ItemEffect） | 未找到 | 20260927 发行版不含这些表（`grep -ril "exam_setting|exam_battle|gimmick"` 只命中描述文本） | 需要 wiki 侧新增 exam 表，或接受 master 导出为唯一权威 |
| wiki `upgrades[].movePositionType` | 未找到（空） | wiki 生成器未填充该字段（1732/1732 为空串） | 用 master `playMovePositionType`；相关性已由卡面文验证 |
| wiki 侧 customize / grow 表 | 未找到 | 发行版无 ProduceCardCustomize / ProduceCardGrowEffect 等价表 | 直接看 master（本局 12 张牌无 grow 行） |
| 本场 `ProduceExamBattleConfig` 具体行 | 未确定 | 未记录 id，且无表引用 | 实机补记 config id，或导出 produce/tower 侧引用表 |
| 每回合目标属性序列（turnTargets: dance/visual/…） | 未找到（来源） | 17 张已导出表里没有任何 turn-target 相关字段（键名扫描 `target|turnType|audition` 仅命中 ProduceCard/Effect/GrowEffect 的无关字段） | 需导出 produce step / tower master |
| `ExamFullPowerPointReduceCancelDisable`(field 55) | 未导出 | `ExamSetting.json` 无该键 | 从二进制补导（`dump.cs:976299` 有定义） |
| `examTurnEndRecoveryStamina` 实机口径 | 未确定 | 采样粒度不足（见 4.1.1） | 逐回合体力对账 |

## 6. 对 exam-sim 的含义（仅结论，未改任何代码）

1. 卡牌/道具的**数值与文本层不需要修正**：本局 12 张牌 45 行的所有数值、`playEffects` 链、描述文本都与 wiki 权威副本一致；道具的 `EffectCount/EffectTurn` 也与 wiki 的「レッスン内N回」一致。
2. `movePositionType` 不要读 wiki 字段（恒空），读 master `playMovePositionType`；判定「レッスン中1回」的可靠代理是 `playMovePositionType==Lost`（45/45 自洽）——注意这与描述文本里的 `Label_ProduceCardMovePositionType_Lost` 也一致。
3. 卡片/道具**触发条件的阈值口径**：`fieldStatusValues` 在 `CheckType=Unknown` 时表示「≥」，在 `Not` 时表示「<（即阈值-1 才是卡面文里的数字）」；卡牌的 `e_trigger-none-*_up-N` 同样是「≥N 才可使用」。
4. `ProduceItem.produceDescriptions` 永远为空；文字必须走 `ProduceItemEffect → ProduceExamStatusEnchant`（`lib/master.js:104-116` 已如此）。同时注意同道具存在两份 enchant（`enchant-pitem-*` 带「・」/`enchant-p_item_effect-*` 实际被引用），效果链相同、仅描述分隔符不同。
5. `ExamSetting` 需补 **field 55** `ExamFullPowerPointReduceCancelDisable`（全力値減少キャンセル無効）。若引擎按「索引」读 ExamSetting，请沿用 README §3.10 的口径（JSON 行内 1-based 位置，`[4]`=examBlockAddDownPermil, `[9]`=fullPowerPlayableValueAdd），不要与 protobuf 字段号（5/10）混用。
6. 机关（gimmick）可用「组 id = 同一场考试」这一事实直接按组取行：本场 = `p_exam_gimmick-tower_001-exam_card_play_aggressive-0001-stage_001` 的 3 行；`startTurn` 即生效回合，`isPositive` 即正/负机关，二次展开经 `ProduceExamStatusEnchant` 的 `e_trigger-exam_end_turn` 得到「ターン終了時」语义。
7. `examTurnEndRecoveryStamina=2` 与 README §97「本场实测为 0」冲突：本报告的采样证据（4.1.1）既不能证明 2 也不能证明 0，建议以「逐回合体力对账」定案，而不是保留 README 的绝对值结论。

---
生成方式：脚本逐行比对（wiki JSON ↔ master JSON），未改动任何仓库文件。所有实测采样引用为冻结实录，未启动游戏。
