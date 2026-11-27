# 考试发牌 PRNG 与洗牌机制逆向笔记

本文档记录《学园偶像大师》（Gakumas）考试发牌与洗牌机制的完整逆向结论、洗牌前随机数消耗来源、反汇编 RVA 索引及机器码闭环验证结果。命令行工具用法见 [`../seed/README.md`](../seed/README.md)。

---

## 1. 发牌与洗牌全链路

```text
UserProduceProgress.ExamSeedValue (uint32)
        │  （构建考试数据时写入 ExamData.Seed）
        ▼
ExamData.Seed (uint32, +0x14)          ExamData.DeckList (ExamCardData[], +0x48)
        │                                        │  培育常规考试按卡牌 master number 升序排列
        ▼                                        ▼
ExamParameterModel.SetRandom(seed) ──► _random (uint32, +0x77C) = seed（原样写入，无种子混淆）
        │
        │  洗牌前消耗 K 次随机数（见 §1.5：抽取各回合目标属性与 NPC 参数浮动）
        ▼
ExamSequence.<ExamLoopTaskAsync>d__94.MoveNext
        ├─ 0x24a826e  _deck.Shuffle(context)                      ← 开局洗牌
        └─ 0x24a82a7  _futureDeckList.ForEach(p => p.Shuffle(ctx)) ← 追加牌堆洗牌
        │
        ▼
   反向下行 Fisher–Yates：下标 i 从 n-1 递减至 1，j = GetRandomInt(0, i+1)，交换 deck[i] 与 deck[j]
        │
        ▼
   抽牌：CardPoolModel.RemoveCardTop() = List.RemoveAt(0)  → 列表下标 0 即为牌堆顶
```

---

## 2. 核心算法还原

### 2.1 PRNG：裸 `xorshift32` 与 Lemire 乘移位

`ExamParameterModel` 内部随机状态为单个无符号 32 位整数 `_random`（偏移 `+0x77C`）。`SetRandom(seed)` 直接将种子写入 `_random`，不做任何哈希或混淆：

```text
s = seed                       # 0x248b410
s ^= (s << 13) & 0xFFFFFFFF
s ^= (s >> 17)
s ^= (s << 5)  & 0xFFFFFFFF
```

有参重载 `GetRandomInt(min, max)`（RVA `0x2487e10`）使用**状态推进前**的旧值 `s_old` 执行 Lemire 无除法高位乘取模，随后推进一次 `xorshift32`：

```text
j = min + (((uint64)(max - min) * s_old) >> 32)
s = xorshift32(s_old)
```

无参重载 `GetRandomInt()`（RVA `0x2487de0`）推进逻辑相同，仅将返回值异或 `0x80000000`，发牌路径不调用该重载。

### 2.2 洗牌算法：反向下行 Fisher–Yates（`CardPoolModel<T>::Shuffle`，RVA `0x3c20300`）

```text
n = deck.Count
if n <= 1: return              # 牌数不超过 1 时不消耗随机数
for i = n - 1 down to 1:
    j = GetRandomInt(0, i + 1) # j ∈ [0, i]
    swap(deck[i], deck[j])
```

总共消耗 `n - 1` 次随机数（包含 `i = 1` 时从 `{0, 1}` 中抽取并交换的最后一步）。

### 2.3 固定顺位卡分支（`ExamCardPoolModel.Shuffle`，RVA `0x247d470`）

洗牌前先检查牌池属性 `IsFixedOrder`（RVA `0x247d710`）：
- 若牌池中存在 `FixedDeckOrder != 0` 的卡牌，则直接调用 `List.Sort` 按 `ExamCardData.FixedDeckOrder` 排序，**不调用 Fisher–Yates，也不消耗任何随机数**。
- 否则调用基类 `CardPoolModel<T>::Shuffle` 执行上述反向下行 Fisher–Yates 洗牌。

### 2.4 抽牌方向与开局进手牌效果

- `CardPoolModel<T>::RemoveCardTop()`（RVA `0x3c1f0a0`）等价于 `List.RemoveAt(0)`，即洗牌后列表下标 `0` 为牌堆顶，常规抽牌按 `0, 1, 2, ...` 顺序依次取出。
- **开局自动进手牌效果**：带有「試験・ステージ開始時手札に入る」（如「アイドル魂」）的卡牌会在洗牌完成后被直接从牌堆中间移入手牌。因此校验洗牌结果时，不应简单假设「洗牌后数组 = 手牌拼接山札」，而应检验**「洗牌后数组剔除当前手牌多重集后，剩余元素顺序与山札完全一致」**。

### 2.5 洗牌前随机消耗步数 `K`

在 `ExamSequence.SetUpExam` 中，`SetRandom(seed)` 与 `_deck.Shuffle` 之间存在两处随机流消费者：

| 调用点 RVA | 方法名 | 随机消耗说明 |
|---|---|---|
| `0x24a4118` | `ExamParameterModel.CalcTurnParameterType` (`0x2485470`) | 抽取各回合目标属性（Vocal / Dance / Visual），当候选池剩余项大于 3 时每次迭代消耗 1 次随机数 |
| `0x24a4196` | `ExamParameterModel.CalculateAuditionNpc` (`0x2485970`) | 抽取试镜 NPC 各属性数值浮动，每次迭代消耗 1 次随机数 |

因此洗牌起点的随机状态为 `x^K(seed)`。对于同一考试配置（回合数上限、属性池长度、NPC 数量相同），`K` 为固定常数。当 `GakumasCapture` 捕获了 `SetUpExam` 结束时的 `randomStateSeq` 时，模拟器可直接使用该状态作为洗牌起点，无需枚举或标定 `K`。

---

## 3. 实机闭环与存档恢复核对（2026-09-25 实测）

| 核对项 | 实测结论 |
|---|---|
| Presenter 侧与 Model 侧牌池顺序 | 逐位完全一致（`ExamSequence.get_DeckList` 与 `ExamDataStore.DeckList` 指向同一底层模型列表） |
| 游戏 UI「所持スキルカード」展示顺序 | 仅为 UI 展示排序，不等于底层抽牌池顺序；实际抽牌严格遵循 `modelDeck` 下标顺序 |
| 中途读档恢复后的 `seed` 变化 | `ExamSequence.LoadExam` 会用存档中保存的当前随机状态调用 `SetRandom`，因此恢复后 `get_Seed` 返回的是存档时刻的 `randomState`，随机流保持连续且牌堆不会重洗 |

**实机闭环样本验证**：
- 初始种子 `seed = 0x6d3b605b`，`SetUpExam` 捕获洗牌前牌组 `capturedDeck` 共 17 张牌。
- 开局洗牌后活体状态 `randomState = 0x029cf7b4`，恰好等于 `x^163(seed)`（其中洗牌前消耗 `K = 147` 步，17 张牌洗牌消耗 `16` 步）。
- 洗牌结果中下标 `0`、`1` 为常规抽牌，下标 `7`（「アイドル魂」）因开局效果进入手牌，其余 14 张与实机 `modelDeck` 逐张完全吻合。

---

## 4. 三层机器码验证证据

1. **反汇编逐指令转录**：对照 §5 的指令序列实现 Python 与 JavaScript 双端模型。
2. **`native-check`（叶函数直接执行）**：从脱壳 `GameAssembly.dll` 截取 `ExamParameterModel::GetRandomInt`（RVA `0x2487e10`–`0x2487e51`，共 `0x42` 字节纯计算指令）写入可执行内存页，通过 `ctypes` 直接调用并与模型对比，**200,000 次随机用例 0 偏差**。
3. **`shuffle-native-check`（Unicorn 全函数仿真）**：将 `CardPoolModel<T>::Shuffle`（`0x3c20300`）、`List<T>::get_Item`（`0x4a7a9f0`）、`List<T>::set_Item`（`0x4be1e70`）及接口分发的 `GetRandomInt`（`0x2487e10`）加载至 Unicorn x86-64 模拟器中执行，**20,000 副随机牌组（0～40 张）洗牌结果与 `(min, max)` 参数序列 0 偏差**。

---

## 5. 反汇编 RVA 与核心指令索引

> 以下 RVA 基于 2026-09 构建的脱壳镜像（ImageBase `0x180000000`）；版本更新后可用 `tools/il2cpp-re/scripts/find_names.py` 重新定位。

| RVA | 符号名称 | 作用说明 |
|---|---|---|
| `0x24a3a31` | `ExamSequence.SetUpExam` | 读取 `examData.Seed`（`+0x14`）并调用 `Parameter.SetRandom` |
| `0x248b410` | `ExamParameterModel.SetRandom` | `mov [rdi+0x77c], esi`，将种子原样写入 `_random` |
| `0x2487de0` | `ExamParameterModel.GetRandomInt()` | 无参重载：返回 `s ^ 0x80000000` 并推进 `xorshift32` |
| `0x2487e10` | `ExamParameterModel.GetRandomInt(min, max)` | 区间随机：`min + high32((max - min) * s_old)`，随后推进状态 |
| `0x248e6c0` | `ExamParameterModel.get_RandomState` | 读取 `[rcx+0x77c]` 当前随机状态 |
| `0x24a826e` | `ExamSequence.<ExamLoopTaskAsync>d__94.MoveNext` | 调用 `_deck.Shuffle(ctx)` |
| `0x247d470` | `ExamCardPoolModel.Shuffle` | 若 `IsFixedOrder` 为真则按 `FixedDeckOrder` 排序，否则执行基类洗牌 |
| `0x3c20300` | `CardPoolModel<T>::Shuffle` | 反向下行 Fisher–Yates 洗牌实现（`i = n - 1 … 1`） |
| `0x3c1f0a0` | `CardPoolModel<T>::RemoveCardTop` | `List.RemoveAt(0)`，从下标 0 抽取牌堆顶 |
| `0x2485470` | `ExamParameterModel.CalcTurnParameterType` | 洗牌前抽取各回合目标属性 |
| `0x2485970` | `ExamParameterModel.CalculateAuditionNpc` | 洗牌前抽取试镜 NPC 属性浮动 |

**`GetRandomInt(min, max)` 核心汇编（RVA `0x2487e10`）**：

```nasm
mov  r9d, [rcx+0x77c]      ; 读取当前状态 s
sub  r8d, edx              ; r8d = max - min
mov  r10d, [rcx+0x77c]     ; r10d = s_old（供乘法使用）
shl  r9d, 0xd
xor  r9d, [rcx+0x77c]
mov  eax, r9d
shr  eax, 0x11
xor  r9d, eax
mov  eax, r9d
shl  eax, 5
xor  eax, r9d
mov  [rcx+0x77c], eax      ; 写回推进后的新状态
mov  eax, r8d
imul rax, r10              ; (max - min) * s_old
shr  rax, 0x20             ; 取高 32 位
add  eax, edx              ; 加上 min
ret
```
