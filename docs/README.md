# 文档索引

## 一、引擎架构与演进（`docs/notes/`）

- [notes/simcore-unification.md](notes/simcore-unification.md)：**`SimCore<O, S>` 单内核统一终版总结与验收报告**——模块布局、冷热分离（`FastState` + `OverflowState` + `WireOverlay`）、Phase 0–5 提交链路、DoD 全量验收矩阵、`SimCore::step()` vs `Engine::step()` 与 C++ `GKMSMainWheel` 吞吐对比，以及配对 Dev-60 收益。
- [notes/simcore-unification-plan.md](notes/simcore-unification-plan.md)：方案 C 立项蓝图（历史设计规划与六阶段验收门禁定义；已于 `b16b477..bda3ae2` 全部实施完成）。
- [notes/fast-engine-review-563441d.md](notes/fast-engine-review-563441d.md)：针对早期提交 `563441d` 的 FastEngine 与 GNRPA 历史静态代码审查（所列 R1–R12 已在 `894edf1` / `015c753` 修复，现归档留存）。

## 二、求解算法与版本日志（`docs/notes/`）

- [Seedlock-Fast v21 交接](notes/seedlock-v21.md) 介绍运行方式、三档预算、锁种和搜索实现、计时、测试及失败处理。
- [v11 到 v21 的实验和成绩](notes/seedlock-short-budget.md) 记录各版选择、未保留的实验、可比条件和线上核验结果。逐题表包括 [线上 240 局](notes/seedlock-hosted.csv)、[本地 12 局](notes/seedlock-probe.csv)、[早停 24 局](notes/seedlock-clock.csv) 和 [锁前估值](notes/seedlock-opening.csv)。
- [notes/algorithms.md](notes/algorithms.md)：主线保留求解路线（`seedlock-fast` / `ismcts` / `nn`）、署名归属（Astra / Neon）、标准复现命令、历史五路线对照与 `v0 → Seedlock-Fast Next` 完整版本迭代日志。
- [notes/seedlock-fast-next-experiments.md](notes/seedlock-fast-next-experiments.md)：基于 `SimCore v0.5.0` 算力跃升的 `Seedlock-Fast Next` 9 路线实验需求文档与验收红线。
- [notes/seedlock-fast-next-log.md](notes/seedlock-fast-next-log.md)：`Seedlock-Fast Next` 完整配对消融日志（`Dev-60` / 零重叠 `Gen-30` / 线上 Hosted Core-120 × 2 `v11-simcore` `1,553,935.6` Mean 与 9 项淘汰实验复盘）。
- [notes/seedlock-fast-v10.md](notes/seedlock-fast-v10.md)：`seedlock-fast v10.0`（`v0.3.0` / 线上 `gakumas-engine-seedlock-v9`）完整技术交接文档——正交双岛延迟饮料 L3/L4、L2 饮料日历、早期饮料局内复核、纯算法耗时预算管家、三代逐比特无损优化与淘汰实验复盘（完整中间研究提交归档于 `archive/seed-lock-v10`）。

## 三、游戏底层机制与规则审计参考（`docs/reference/`）

以下文档记录仿真引擎底层数值、PRNG、回合状态机与效果执行语义的核对依据：

- [reference/engine-numerical-model.md](reference/engine-numerical-model.md)：考试状态机单精度数值模型、取整守卫、回合生命周期与成长机制。
- [reference/re-seed-and-shuffle.md](reference/re-seed-and-shuffle.md)：考试发牌 PRNG（Xorshift32）与洗牌机制逆向结论。
- [reference/re-turn-loop.md](reference/re-turn-loop.md)：回合循环、使用数、得分累加、追加回合与状态递减复核。
- [reference/re-executors.md](reference/re-executors.md)：16 类核心效果族语义核对。
- [reference/effect-audit.md](reference/effect-audit.md)：Master 数值 × 引擎实现 × 反编译三方对照审计。
- [reference/contest-score-audit.md](reference/contest-score-audit.md)：竞技场回放记分与增益结算审计。
- [reference/master-crosscheck.md](reference/master-crosscheck.md)：Master 数据表字段交叉核对报告。
