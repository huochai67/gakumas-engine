# 方案 C 实施方案：单内核 `SimCore<O>` + 零成本 `Observer` 外壳统一架构

> **文档状态（历史实施蓝图）**：本方案已于提交 `b16b477`..`bda3ae2`（Phase 0–5 + 终版加固）全部实施完成并通过 DoD 验收。下文保留立项时的基线盘点与设计规划，终版架构、模块布局与验收实测请直接查阅 [simcore-unification.md](simcore-unification.md)。

> 目标：在不损失 **22,845 局全量实机严格回放审计保真度** 且不回退 **`FastEngine`（18.6M act/s / 24T）L1 级吞吐** 的前提下，彻底消除 `Engine`（~15.7k 行）与 `FastEngine`（~8.5k 行）两套平行规则实现，让 `seedlock-fast`、`ismcts`、`endgame`、`GKNet` 与 `engine-ffi` 全链路共享唯一规则真相内核。

---

## 一、背景与现状盘点

合并 `archive/fast`（提交 `015c753`）后，`engine-core` 内并存两套独立规则执行器：

| 维度 | 普通 `Engine` | `FastEngine`（`crates/engine-core/src/fast/`） |
|---|---|---|
| **代码规模** | ~15,716 行（`turn/effects/enchants/gauges/pools/growth/status/card/model`） | ~8,464 行（`master/state/exec/gnrpa/tests`） |
| **当前调用方** | `seedlock-fast`（`route.rs`）、`ismcts`、`endgame`、`nn.rs`、`engine-corpus` 审计、`engine-bench` Judge、`engine-ffi`、`gakumas bench` | 仅 `search.rs::gnrpa_solve_board_filtered` 一处 |
| **24T 纯 Rollout 吞吐** | 1.98M act/s（1T: 185.7k） | **18.60M act/s**（1T: 1.35M，已反超 C++ `GKMSMainWheel` 1.33×） |
| **单态体积 / 拷贝** | 栈 1,304 B + 20+ 堆 `Vec`/`Arc` | 栈 **6,664 B**（活跃拷贝 **2.38–2.55 KiB**，L1 常驻） |
| **审计 / 回放钩子** | 8 个文件共 82 处（`audit` / `probes` / `audit_log` / `history_actions` / `choices_by_play` / `native_created`） | 无（`try_from_engine` 拒绝 `audit` 与 `has_selector()`） |
| **当前回退边界** | 无损兼容全部线协议与任意规模对局 | 导入期 28 处拒绝条件 + 执行期 **43 处 `FastErr::Unsupported`** |

### 核心矛盾

1. **双引擎维护成本高且易静默漂移**：任何规则更新或边界修复（如 `v0.4.1` 的支付回调手牌移除、`fast-engine-review-563441d.md` 的 R6–R11）都必须同步修改两套实现。
2. **主力搜索路径尚未受益**：`seedlock-fast`、`ismcts` 和 `endgame` 占线上/离线评测 95% 以上算力，当前仍运行在 `Engine` 上。
3. **不能直接把 `Engine` 字段塞回 `FastEngine`**：动态 `Cell`、残差字段、字符串枚举和堆容器一旦进入热状态，会立即破坏 `FastState` 的 6.6 KiB 紧凑布局与零分配特性。

---

## 二、目标架构设计

核心原则：**单一规则真相（Single Source of Truth）+ 关注点彻底分离 + 泛型零成本抽象**。

```mermaid
flowchart TD
    subgraph ReadOnly["只读编译层（冷加载一次，Arc 共享）"]
        MP[".gkmp MasterPack"] --> RawMaster["Master 原始元数据表<br/>(bootstrap / snapshot / UIObs)"]
        RawMaster --> CM["CompiledMaster<br/>(全整型稠密数组 + 位图索引)"]
        RawMaster --> RD["RoundDesc<br/>(不可变回合配置 + 动态合成卡/内联附魔表)"]
    end

    subgraph Core["唯一规则内核 SimCore&lt;O: SimObserver, S: SelectDriver&gt;"]
        SS["SimState (~6.6 KiB 平坦 POD)<br/>零堆分配 / 活跃前缀拷贝"]
        OV["overflow: Option&lt;Box&lt;OverflowState&gt;&gt;<br/>常规对局恒为 None，超限按需分配"]
        EX["唯一规则执行器 exec.rs<br/>turn / effects / enchants / gauges / pools / growth"]
        CM --> EX
        RD --> EX
        SS --> EX
        OV --> EX
    end

    subgraph HotPath["热路径单态化（零审计开销，18M+ act/s）"]
        EX --> SearchCore["SimCore&lt;NoopObserver, SearchSelect&gt;"]
        SearchCore --> GNRPA["GNRPA / route.rs (seedlock-fast)"]
        SearchCore --> Endgame["endgame.rs (128-bit Exact TT DFS)"]
        SearchCore --> ISMCTS["ismcts.rs + nn.rs 直读 SimState"]
        SearchCore --> FFI["engine-ffi / gakumas bench"]
    end

    subgraph ColdPath["前端与审计外壳（无损线协议保真）"]
        EX --> AuditCore["SimCore&lt;AuditObserver, ReplayOrStrictSelect&gt;"]
        WO["WireOverlay (残差 Cell / 未知拼写 / 展示卡面)"] --> EngineFacade["Engine 兼容门面"]
        AuditCore --> EngineFacade
        EngineFacade --> Corpus["engine-corpus 严格回放审计 (22,845 局)"]
        EngineFacade --> Judge["engine-bench LocalJudge / Hosted / snapshot()"]
    end
```

### 2.1 四大核心构件

#### 1. `SimState` + `Option<Box<OverflowState>>`（守住 L1 预算的同时消除容量硬上限）

- **热态不膨胀**：保持 `size_of::<SimState>() <= 7,168` 字节（通过编译期静态断言锁死），活跃拷贝维持在 **~2.4 KiB**；继续使用已初始化目标上的 `reset_from` 活跃前缀拷贝（严禁 `MaybeUninit` 构造，遵循 R1）。
- **冷态溢出槽**：在 `SimCore`（而非 `SimState` 活跃拷贝区）上增加 `overflow: Option<Box<OverflowState>>`：
  - 99.99% 的正常对局（`cards <= 64`、`hand/hold <= 16`、`enchants <= 48`、`layers <= 48`、`sched <= 16`）中 `overflow` 为 `None`，热路径仅需 1 次极易预测的分支检查（`unlikely`），`reset_from` 在两者皆 `None` 时零开销；
  - 极端合成用例或未来新活动超限时自动切入 `OverflowState`（`Vec` 扩展区），**彻底消灭固定容量上限导致的 `Unsupported` 或截断**。

#### 2. `RoundDesc`（不可变回合上下文扩展）

将目前分散在 `Engine::config` 与 `FastRound` 的静态只读信息收敛到 `Arc<RoundDesc>`：
- 回合规则配置、属性倍率、gimmick、support 升级表、黑白名单；
- **内联/动态规则表**（解决 `EffectBinding::Inline`、动态 `GrowKind::EffectAdd/EffectChange/PlayTriggerChange`）：当开局或运行期出现未在 `CompiledMaster` 中预编译的内联效果或成长改写卡面时，通过 `Arc::make_mut` 追加到 `RoundDesc` 局部扩展槽（写时复制，搜索克隆仅复制 `Arc` 或同线程本地克隆无锁引用）。

#### 3. 零成本 `SimObserver` Trait（把 82 处审计钩子从热循环剥离）

```rust
pub trait SimObserver {
    const RECORD_PLAYED: bool = false;
    const TRACK_DECK_AUDIT: bool = false;

    #[inline(always)] fn on_deck_audit(&mut self, _flag: u8) {}
    #[inline(always)] fn on_probe(&mut self, _kind: ProbeEvent) {}
    #[inline(always)] fn on_audit_log(&mut self, _entry: AuditEvent) {}
    #[inline(always)] fn on_card_played(&mut self, _rec: PlayedRecord) {}
    #[inline(always)] fn on_card_created(&mut self, _card_idx: u16, _form_idx: u16) {}
    #[inline(always)] fn on_unmodeled(&mut self, _msg: &str) -> Result<(), String> { Ok(()) }
}
```

- **`NoopObserver`**（ZST）：所有方法为空且 `#[inline(always)]`，编译器单态化后 100% 死代码消除，零指令、零内存。
- **`AuditObserver`**：封装 `probes: Vec<Cell>`、`audit_log: Vec<Cell>`、`played: Vec<Played>`、`deck_audit: u8`、`native_created_cards`、`unsupported: Vec<String>` 与 `strict: bool`。

#### 4. 零成本 `SelectDriver` Trait（统一 5 种 Select 语义）

将当前分散在 `model.rs::select_indexes`、`search.rs::sample_select_live`、`endgame.rs::capture` 和 `fast/exec.rs::resolve_select` 的选择逻辑统一抽象为 trait：

```rust
pub trait SelectDriver {
    fn select(
        &mut self,
        st: &SimState,
        cm: &CompiledMaster,
        candidates: &[u16],
        min: usize,
        max: usize,
        effect_idx: u16,
        out_indices: &mut [usize; 64],
    ) -> Result<Option<usize>, FastErr>;
}
```

5 种零开销具体实现：
1. **`AutoSelect`**（无交互，按 `evaluate_card_select` / 默认策略自动选，供纯 rollout）
2. **`LiveSamplingSelect`**（供 GNRPA / `route.rs` 采样并可选记录 `selects: Vec<Vec<usize>>`）
3. **`EndgameCaptureSelect`**（供 `endgame.rs` 捕获菜单 `(n, lo, hi)` 与 `AutoDeckHold` 固定选）
4. **`ExplicitQueueSelect`**（严格按调用方传入的 `Vec<Vec<usize>>` 校验越界/重复/上下界，缺选返回 `SELECT_REQUIRED`）
5. **`HistoryReplaySelect`**（供 `engine-corpus` 实机 `history_actions` / `choices_by_play` 回放，保留权威索引与 `Shortage` 语义）

---

## 三、现有 43 处 `Unsupported` 与 28 处导入拒绝的清零方案

盘点 `crates/engine-core/src/fast/exec.rs`（43 处）与 `state.rs`（28 处）的全部缺口，归为 4 类并逐一给出清除策略：

| 类别 | 涉及数量 | 典型代码位置 | 统一后的解决方式 |
|---|---:|---|---|
| **A. 固定容量上限** | 执行 24 处 + 导入 10 处 | `exec.rs`: L295(`MAX_LAYERS`), L1894/L2009/L2122(`MAX_ENCHANTS`), L2520–L2659/L3400/L3442/L3563(`MAX_CARDS`/`hand`/`hold`), L1816/L2287/L3268/L3309/L3347/L4096(临时队列) | 引入冷路径 `Option<Box<OverflowState>>`；常规局零分配，超限时无缝转入溢出区，彻底取消容量拒绝 |
| **B. 未原生编译规则** | 执行 11 处 + 导入 9 处 | `exec.rs`: L903/L938(`is_fresh_pool`), L1022/L3460(`plan==4`), L2127(`PhaseKind::Other`), L2734(`GrowKind::EffectAdd/EffectChange/PlayTriggerChange`), L2748/L3415(`EffectOp::Unsupported`), L3246/L3319 | 1) `CompiledMaster` 补齐 `fresh_pool` 索引与全部已知 `PhaseKind`/`EffectOp`/`Plan4`；2) 动态卡面改写与内联附魔/定时效果编译进 `RoundDesc` 局部扩展槽；3) 真正未知的新版本效果走 `Observer::on_unmodeled`（`strict` 报错，非 `strict` 记录并跳过，与旧 `Engine` 语义一致） |
| **C. 旧 `Card` 回退匹配** | 执行 3 处 | `exec.rs`: L843, L845, L868（构造 `crate::Card` 调 `search_view_at`） | 把剩余卡面过滤条件（动态 ID、自定义卡面、成长追加效果/组）完全原生化为 `CompiledSearch` 整型位运算，斩断 `fast/` 对旧 `Card`/`Cell` 的依赖 |
| **D. 审计/回放/挂起状态** | 导入 9 处 | `state.rs`: L528(`audit`), L529(`selector`), L530(`future_deck`), L542–L544(`pending_*`, `native_created_cards`) | 1) `audit`/`native_created_cards` 交由 `AuditObserver`；2) `selector` 交由 `SelectDriver`；3) `future_deck`、`pending_force_plays`、`pending_grows` 放入 `OverflowState`（常规局 `None`） |

---

## 四、分阶段实施路线图

遵循「**每阶段独立可测、可合入、可回滚、永不破坏审计与性能基线**」原则，拆分为 6 个阶段：

### Phase 0：固化护栏与自动化差分基准（前置必备）

**目标**：建立不可绕过的回归防线，确保后续任何改动不会引入规则漂移或性能倒退。

- **改动内容**：
  1. 在 `crates/engine-core/src/fast/tests.rs` 新增编译期静态断言：`const _: () = assert!(std::mem::size_of::<FastState>() <= 7168);`
  2. 新增差分模糊测试（`#[ignore]` 重度版 + 默认轻量版）：对 `review-compact.gkc`（571 局）与 `hif-problems.json` 6 流派样本，逐动作比对 `FastEngine` 与 `Engine` 的 `score`、`stamina`、`block`、`stance`、`turn`、`rng`、各牌堆长度与终局得分。
  3. 固化基准脚本（1T/24T Rollout、GNRPA、尾局 DFS、571 局审计耗时），记录 baseline。
- **验收门禁**：148+ 测试全绿、571/571 语料差分 0 差异。

---

### Phase 1：清零规则缺口与固定容量上限

**目标**：让 `FastEngine`（改名准备为 `SimCore`）的规则表达能力达到 `Engine` 的 **100% 超集**，不再因规则或容量问题回退。

- **改动内容**：
  1. **补齐 `CompiledMaster` 与 `RoundDesc`**：
     - 实现 `is_fresh_pool` 整型索引与匹配；
     - 支持 `EffectBinding::Inline`（开局/运行期编译内联 `Cell` 效果为 `CompiledEffect` 并注册到 `RoundDesc::inline_effects`）；
     - 支持运行期 `GrowKind::EffectAdd / EffectChange / PlayEffectTriggerChange / PlayTriggerChange`（通过 `RoundDesc::custom_plays` 局部扩展槽）；
     - 清除 `exec.rs` L843/L845/L868 对 `crate::Card` 的回退构造，完全原生化物理卡搜索匹配。
  2. **引入冷路径 `Option<Box<OverflowState>>`**：
     - 承接超限牌堆、超限附魔/状态层、`future_deck`、中途挂起队列；
     - 为所有 24 处容量边界补充溢出路径单元测试（如 80 张卡、`handLimit = 20`、60 个附魔、嵌套延迟出牌）。
  3. **未知规则降级语义对齐**：
     - 真正未建模的未来游戏新效果，不再简单返回 `FastErr::Unsupported` 丢弃整局，而是按 `strict` 模式决定报错或记录后继续执行（与 `Engine::unmodeled` 对齐）。
- **验收门禁**：
  - `FastErr::Unsupported` 调用点清零（或仅保留显式内部不变量错误）；
  - 571/571 `review-compact.gkc` 与 6 大流派 HIF 样本导入成功率 **100%**、差分 0 偏差；
  - 24T Rollout 吞吐 ≥ **18.0M act/s**（性能回退 < 3%）。

---

### Phase 2：抽离 `SimObserver` 与 `SelectDriver`，打通严格审计

**目标**：让新内核原生支持 `audit`、实机回放与全部 `Select` 模式，在不依赖旧执行器的前提下通过全量 22,845 局实机审计。

- **改动内容**：
  1. 定义 `SimObserver`（`NoopObserver` / `AuditObserver`）和 `SelectDriver`（5 种策略），将原 `Engine` 中 8 个文件共 82 处审计/回放钩子按语义迁入 `SimCore::exec`。
  2. 实现 `SimCore::from_opening_cell(master, opts)` 直接从开局 JSON/`Cell` 构盘（不再经过旧 `Engine` 中转），并在 `AuditObserver` 上完整产出 `probes`、`audit_log`、`native_created_applied`、`native_history_cursor`、`score_by_attr`。
  3. 在 `engine-corpus/src/audit.rs` 中新增 `--simcore`（或切换开关）直接用 `SimCore<AuditObserver, HistoryReplaySelect>` 跑严格审计。
- **验收门禁**：
  - `gakumas audit data\review-compact.gkc -m data\master.gkmp -j 24` → **571 / 571 clean EXACT**；
  - `gakumas audit data\examcapture-full.gkc -m data\master.gkmp -j 24` → **22,845 / 22,845 clean EXACT**（预期审计速度从 117 cap/s 提升至 **300+ cap/s**）；
  - `SimCore<NoopObserver, AutoSelect>` 24T 吞吐与 Phase 1 持平（零抽象税验证）；
  - `v0.4.1` 全部 Select 边界测试（越界、重复、Shortage、空历史、支付回调移牌）在 `SimCore` 上 100% 通过。

---

### Phase 3：主力搜索栈与 `GKNet` 全量切入 `SimCore`

**目标**：释放 8–10× 性能红利到所有核心业务路径，消除 `try_from_engine` 转换税。

按 ROI 从高到低依次迁移 5 个模块：

1. **`search/endgame.rs`（尾局精确 DFS）**：
   - 将 DFS 工作节点栈从 `Vec<Engine>` 改为复用 `Vec<SimCore<NoopObserver, EndgameCaptureSelect>>`（配合 `reset_from`，彻底解决旧 `Engine::clone_from` 退化问题）；
   - 实现 `SimState::exact_tt_key() -> Option<(u64, u64)>`（覆盖全部非得分状态与活跃前缀，排除 `judge_parameter / turn_score / score_by_attr / boundary_card_score`）；
   - 预期效果：16T 尾局 DFS 从 1.38M → **5M+ nodes/s**（反超 `GKMSMainWheel` 4.16M）。
2. **`search/route.rs`（`seedlock-fast` 主力）**：
   - Chokudai MAP-Elites、双岛 GNRPA、L2 饮料日历、waypoints 全程运行在 `SimCore<NoopObserver, LiveSamplingSelect>` 上；
   - 仅在最终返回命令前验证 `step_with_selects`（由 `SimCore<NoopObserver, ExplicitQueueSelect>` 完成）。
3. **`nn.rs`（`GKNet` 特征提取）**：
   - 重写 `NnVocab` 预建 `form_idx -> vocab_card_id`、`drink_idx -> vocab_drink_id`、`enchant_def_idx -> vocab_ench_id` 稠密映射表；
   - `extract_state(&SimCore)` 变为纯数组查表（零字符串查找），特征提取预计提速 **3–5×**。
4. **`search/ismcts.rs`（`screen` 赛道主力）**：
   - `DrawStrata` 世界采样、并发筛选、双轨深搜、NN 动作中立续演全量切至 `SimCore`。
5. **`engine-ffi` 与 `gakumas bench`**：
   - `ge_board_*` 内部句柄切至 `SimCore`；`ge_board_fork` 速度提升 10×+。

- **验收门禁**：
  - `gkbench eval`（Dev-60 `seedlock-fast`、`ismcts`、`nn`）全量通过，得分不低于基线（预期同时间预算下因算力翻倍明显提升）；
  - `nn` 特征提取 parity 测试误差 `<= 1e-5`（与原 `Engine` 逐元素一致）；
  - `gkbench trace-check` 与 `replay-check` 100% 通过。

---

### Phase 4：构建 `WireOverlay` 并把 `Engine` 降级为兼容门面

**目标**：让 `engine-bench`（205 处引用）、`LocalJudge`、`snapshot(true)`、`apply_command` 全部运行在 `SimCore` 之上，使旧执行器彻底失去调用方。

- **改动内容**：
  1. 设计 `WireOverlay`（仅在需要无损线协议/JSON 导出的 `Engine` 门面上存在，`SimCore` 内部无此字段）：
     - 保留 `Card` 残差字段、`Status` / `StanceCounts` 非规范 `wire_extras`、`apply_command` JSON 路由、`snapshot(true)` 序列化器。
  2. 将 `pub struct Engine` 重构为对 `SimCore<AuditObserver, ...>` + `Option<Box<WireOverlay>>` 的薄包装，保留对外稳定方法签名（或迁移 `engine-bench` 的直接字段访问为只读访问器，例如 `e.hand()`、`e.status_value(Kind::Review)` 等，解耦内部表示）。
  3. 迁移 `engine-bench` 中 `judge.rs`、`seedlock.rs`、`policy.rs`、`problem.rs`、`datagen.rs` 的全部调用。
- **验收门禁**：
  - `engine-bench` 52 个单元测试、`engine-cli` 5 个、`engine-corpus` 6 个全部绿灯；
  - `ge_state` / `ge_command` / `snapshot(true)` JSON 输出与迁移前逐键等价。

---

### Phase 5：退役旧执行器并完成目录收口

**目标**：删除双份规则实现，代码库净减约 **10,000–12,000 行**冗余代码。

- **改动内容**：
  1. 删除旧 `Engine` 的重复规则实现（原 `turn.rs`、`effects.rs`、`enchants.rs`、`gauges.rs`、`pools.rs`、`growth.rs`、`status.rs` 中已被 `SimCore` 完全接管的执行路径）；仅保留 `bootstrap`（JSON 构盘）与 `wire`（`snapshot` / `Cell` 编解码）。
  2. 将 `crates/engine-core/src/fast/` 正式晋升并按职责拆分为 `crates/engine-core/src/sim/{master,state,exec,observer,select,overflow,gnrpa}.rs`（把 4,672 行的 `exec.rs` 按 `turn / effects / enchants / gauges / pools / growth` 拆分模块，提升长期可读性与增量编译速度）。
  3. 更新 `README.md` 与 `docs/README.md` 中的架构说明和实测基准数据。
- **验收门禁**：执行下方完整 DoD 检查表。

---

## 五、关键技术风险与控制对策

| 风险项 | 具体表现 | 防控对策 |
|---|---|---|
| **1. `SimState` 体积膨胀导致 L1 击穿** | 引入审计/溢出/动态特性后不小心把字段塞进 `SimState` 导致拷贝从 2.4 KiB 涨到 10+ KiB | 编译期 `const assert!(size_of::<SimState>() <= 7168)` + 每 Phase 必跑 `rust_bench` 24T Rollout，回退超 3% 即阻断合入 |
| **2. 泛型单态化导致编译变慢 / 二进制膨胀** | 过度泛型化（如 `O × S` 产生十几种组合）会拉长 `thin LTO` 编译时间 | 严格限制公开热组合仅 3–4 组（`<Noop, Auto>`、`<Noop, Live>`、`<Noop, Endgame>`、`<Audit, History>`）；冷路径（如 `WireSession`）使用枚举分发 `enum SelectMode` 而非新增泛型组合 |
| **3. 128-bit 精确置换表声音性（Soundness）漏洞** | `SimState` 含填充字节或未清零尾部字节导致哈希错判，或漏算 `OverflowState` 字段导致错误剪枝 | `exact_tt_key` **按语义字段显式 feed**（严禁直接对结构体原始内存字节哈希），存在 `overflow.is_some()` 或非常规状态时直接返回 `None` 禁用剪枝；沿用 `endgame.rs` 现有 TT 正确性测试并扩充随机反例测试 |
| **4. 审计/线协议无损残差丢失** | 某些实机 JSON 含有非规范字段（如字符串数字、未知扩展键），纯整型内核无法保存 | `WireOverlay` 旁路保留残差；仅当字段被内核真实改写时才清除对应残差，保持与当前 `Card::residual`、`StanceCounts::wire_extras` 完全一致 |
| **5. `exec.rs` 单文件过大（4,672 行）维护困难** | 合并后所有规则都集中在一个文件里，审阅和增量编译痛苦 | Phase 5 按领域拆分为 `sim/{turn,effects,enchants,gauges,pools,growth,search_match}.rs`，通过 `impl<O: SimObserver, S: SelectDriver> SimCore<O, S>` 分文件组织 |
| **6. 内存安全回归（UB / 越界）** | 固定数组下标算术在复杂连锁效果下出现越界 | 保持零 `unsafe`（或极少数经 Miri 验证的明确边界，如 `FastPolicy::new_boxed`）；CI 对核心状态机测试集跑 `cargo +nightly miri test` |

---

## 六、最终验收门禁矩阵（Definition of Done）

所有 Phase 完成后，必须同时满足以下全部指标：

1. **零警告构建与全量单测**
   - `cargo test --release --workspace` 100% 通过，0 compiler warnings。
2. **实机全量严格审计保真**
   - `gakumas audit data\review-compact.gkc -m data\master.gkmp -j 24` → `571 / 571 clean EXACT`；
   - `gakumas audit data\examcapture-full.gkc -m data\master.gkmp -j 24` → `22,845 / 22,845 clean EXACT`。
3. **性能指标守恒与超越（16C/24T 参考机）**
   - 纯 Rollout（6 大流派 HIF 本战下半场）：1T ≥ **1.30M act/s**，24T ≥ **18.0M act/s**；
   - GNRPA（500ms 均值）：1T ≥ **1.20M act/s**，24T ≥ **16.0M act/s**；
   - 尾局精确 DFS（16T）：≥ **4.5M nodes/s**；
   - 严格审计吞吐（24T）：≥ **250 cap/s**。
4. **盲牌与锁种评测无退化**
   - Dev-60 `seedlock-fast`、`ismcts`、`nn` 三条主力路线离线评测 `geo_vs_oracle` ≥ 合并前基线，0 `replay-check` 失败，0 `SELECT_REQUIRED` 违约。
5. **单一真相达成**
   - 仓库内仅保留一套规则执行器，无第二份平行效果/回合/附魔实现。
