# 考试状态机数值模型与回合生命周期

本文档记录《学园偶像大师》（Gakumas）考试规则状态机的底层数值模型、取整规则、回合生命周期与关键状态机制，对应 `crates/engine-core` 的规则实现。

---

## 1. 数值核心与取整规则

基于出货版 `GameAssembly.dll`（Unity IL2CPP x64）反编译核对与实机回放审计，考试计算具有以下核心特征：

1. **单精度浮点（IEEE 754 `f32`）运算**：
   乘法与比例缩放均在单精度浮点寄存器中完成，若直接使用 `f64` 会产生边界舍入偏差。`engine-core` 严格复现单精度算术。
2. **向上取整与 `1e-4` 容差守卫**：
   - **元气增加（`CalculateAddBlock`）**：`ceil(やる気 × rate)`，无容差减项。
   - **参数/属性增益（`CalculateAddingParameter`）**：按顺序累乘好调倍率（1.5× 或附魔加成）、集中加算值、姿态倍率与机关衰减后，执行带 `1e-4` 守卫的向上取整：`ceil(value - 1e-4)`，防止单精度浮点表示误差把整数结果向上多进 1。
   - **体力消耗与状态费用（`CalculateDamage` / `CalculateBuffCost`）**：按姿态倍率（集中 ×2、温存 ×0.5/0.25、过剩温存 ×0）与消费增减修正后向上取整。
   - **审查值换算（`AddJudgeParameter`）**：根据当回合目标属性的审查倍率（`BonusPermil`，千分比）执行 `ceil(gain × permil / 1000)`。

---

## 2. 回合生命周期状态机

每个考试回合严格按照以下四个阶段推进：

1. **TurnStart（回合开始）**：
   - 剩余回合数递减，当前回合号递增。
   - 结算各状态持续回合（`SpendTurn`：好调、不调、消费增减、使用数追加等剩余回合减 1）。
   - 判定全力值（`FullPowerPoint`）：若累计达到 10 点则自动消耗 10 点进入「全力」姿态，并把此前暂存（Hold）区的卡牌移入手牌。
   - 触发当回合机关（Gimmick）及 `ExamStartTurn` 阶段附魔。
2. **TurnStartDraw（回合初抽牌）**：
   - 弃置上一回合残留手牌至弃牌堆（Grave）。
   - 从牌堆顶（下标 0）连续抽取指定张数（常规为 3 张，受手牌上限 `handLimit = 5` 约束）。若牌堆抽空，则将弃牌堆洗混后回收为新牌堆。
3. **Main（出牌阶段）**：
   - 每回合基础出牌次数为 1 次，加上 `PlayableValueAdd`（使用数追加）状态赋予的额外次数。
   - 出牌前校验体力/元气、集中（`ExamLessonBuff`）、好印象（`ExamReview`）与好调回合费用：体力消耗优先由元气（Block）吸收，直接扣体力的费用（`forceStamina`）绕过元气直扣体力。
   - 按 Master 表 `playEffects` 顺序依次执行效果，并触发 `CardPlay` / `AfterCardPlay` 相关附魔。
4. **TurnEnd（回合结束）**：
   - 触发 `ExamEndTurn` 阶段的附魔与 P 道具效果。
   - 持有好印象（`ExamReview`）时按其值结算审查值；状态消耗的是持续回合，不是每回合把好印象值减 1。
   - 恢复回合末固定体力（由 `ExamSetting.examTurnEndRecoveryStamina` 决定：常规培育为 2，竞技场为 0）；回合末清零当回合 `gimmick_zeal`（熱意）。

---

## 3. 关键状态与成长机制

- **好调（`ParameterBuff`）采用单池累加**：多次获得好调时，剩余回合数直接累加到同一状态池中，每回合统一减 1（详见 [contest-score-audit.md](contest-score-audit.md) §1）。
- **集中（`LessonBuff`）加算池与消费**：集中作为加算型参数增益，支持作为出牌前置费用（`ExamCostType_ExamLessonBuff`）在效果执行前扣除。
- **特别指导（Customize）与动态成长（Grow）**：
  - `PlayEffectTriggerChange` 会改写卡牌指定 `playEffects` 行的触发条件（例如将「好印象 15 以上」降为「好印象 10 以上」）；
  - `EffectChange` 直接替换对应效果行；
  - 动态成长效果（`ProduceCardGrowEffect`）作用在具体卡牌实例上，跨回合保留但不跨同名卡牌副本共享。
