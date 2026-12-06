# 文档索引

## 一、算法路线与版本日志（`docs/notes/`）

- [notes/algorithms.md](notes/algorithms.md)：主线五大固化算法路线、署名归属（Astra / Neon）、标准复现命令、本地 Dev-60 五路线评测对照与 `v0 → v26+` 版本迭代日志。
- [notes/seedlock-fast-v10.md](notes/seedlock-fast-v10.md)：**`v0.3.0` 发布版（`seedlock-fast v10.0` / 线上 `gakumas-engine-seedlock-v9`）**完整技术交接文档——正交双岛延迟饮料 L3/L4、L2 饮料日历、早期饮料局内复核、纯算法耗时预算管家、三代 100% 逐比特无损引擎优化、淘汰实验复盘与本地/线上全版本对照（完整中间研究提交归档于 `archive/seed-lock-v10`）。
- [notes/fast-engine-review-563441d.md](notes/fast-engine-review-563441d.md)：`563441d` 的 FastEngine 与 GNRPA 静态审核：克隆安全、路线重放、规则偏差及修复验收。
- [notes/simcore-unification-plan.md](notes/simcore-unification-plan.md)：方案 C 实施方案——单内核 `SimCore<O, S>` + 零成本 `Observer`/`SelectDriver` 外壳统一架构、43 处 `Unsupported` 清零清单与 6 阶段迁移路线图（各阶段交付记录：[Phase 0](notes/simcore-phase-0-handoff.md) / [Phase 1](notes/simcore-phase-1-handoff.md) / [Phase 2](notes/simcore-phase-2-handoff.md) / [Phase 3](notes/simcore-phase-3-handoff.md) / [Phase 4](notes/simcore-phase-4-handoff.md) / [Phase 5 终验](notes/simcore-phase-5-handoff.md)）。

## 二、游戏底层机制与规则审计参考（`docs/reference/`）

以下文档记录仿真引擎底层数值、PRNG、回合状态机与效果执行语义的核对依据：

- [reference/engine-numerical-model.md](reference/engine-numerical-model.md)：考试状态机单精度数值模型、取整守卫、回合生命周期与成长机制。
- [reference/re-seed-and-shuffle.md](reference/re-seed-and-shuffle.md)：考试发牌 PRNG（Xorshift32）与洗牌机制逆向结论。
- [reference/re-turn-loop.md](reference/re-turn-loop.md)：回合循环、使用数、得分累加、追加回合与状态递减复核。
- [reference/re-executors.md](reference/re-executors.md)：16 类核心效果族语义核对。
- [reference/effect-audit.md](reference/effect-audit.md)：Master 数值 × 引擎实现 × 反编译三方对照审计。
- [reference/contest-score-audit.md](reference/contest-score-audit.md)：竞技场回放记分与增益结算审计。
- [reference/master-crosscheck.md](reference/master-crosscheck.md)：Master 数据表字段交叉核对报告。
