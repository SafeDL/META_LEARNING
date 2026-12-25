# 论文补充实验计划

更新于 2026 年 12 月 25 日。`RQ1–RQ5` 的任务级统计已可由 `paper_statistics` 全量复算。当前论文只保留一项补充实验 E1，不新增物理仿真，不修改冻结方法（冻结摘要 `05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a`）。

## E1　族间动态门控对照（`family_only_gate`）

**目的。** 创新二的核心机制是两层对称 `Fixed-Share` 门控。现有消融只能说明门控整体有用，不能区分收益来自在多个历史来源之间识别出最相近的系统，还是来自历史族整体向目标分支让权。`frozen_init_gate`（两者都不动态）与完整方法（两者都动态）之间缺少只开族间切换的对照，补上后构成 2×2 分解，直接决定创新二在正文中的表述。

**设置。**

- 队列沿用 `mechanism_calibration` 的三类封存任务：宽域低碰撞率 43 项 / 17 块；范式错配 74 项 / 20 块（平台 A 48/12，平台 B 非学习 8/3，平台 B 学习 18/5）；自然驾驶联合 GMM 48 项（有碰撞主队列 42/8，真稀疏层 20/7）。
- 种子 11、23、37、53、71，共同前缀 20，共 825 个任务–种子对，沿用既有离线模型、`QueryLedger` 单向揭示与 `sys.addaudithook` 隔离。
- 干预：保持 $M+2$ 条分支的残差拟合与预测矩不变，历史族内部固定为均权 $1/M$。以历史族等权混合的碰撞概率 $p_{\mathrm{hist}}=\frac1M\sum_m p_m$ 为历史族预测，用同样的纯碰撞对数似然与两层对称 `Fixed-Share`（$\pi=(1/2,1/4,1/4)$，$\eta=4/\min(T,200)$）只在历史族、`shared_target`、`raw_target` 三者之间更新权重，再按 $(W_{\mathrm{hist}}/M,\dots,W_{\mathrm{hist}}/M,w_{\mathrm{shared}},w_{\mathrm{raw}})$ 展开后用 `reducible_lq` 打分。
- 实现放在独立模块，不改动 `posterior.py`、`selection.py`、`ledger.py` 与冻结配置。
- 资源：纯 `CPU`，无 `GPU`，每进程约 0.8 GB 内存，12–16 并发约 10–18 分钟。

**自检。**

- 平台 B 学习目标层仅剩 1 个历史源（$M=1$），该层 90 条轨迹上 `family_only_gate` 必须与完整方法逐步一致。
- 每条账本由独立 `NumPy` 复算权重与采集分，最大误差小于 `1e-12`；`new_physical_calls = 0`，`nonfinite = 0`。

**输出。** 配对统计沿用整块 `bootstrap` 10,000 次、种子 202，并列两项差值：

| 差值 | 回答的问题 |
|---|---|
| 完整方法 − `family_only_gate` | 历史来源之间分源识别的净贡献 |
| `family_only_gate` − `frozen_init_gate` | 历史族与目标分支之间切换的净贡献 |

指标为 `AURC`、`R(100)`、`R_UU(100)`、`Cluster Recall@100`、`NLL@20` 与范式错配的负迁移任务比例。结果追加到 `mechanism_calibration` 报告，并按 `EXPERIMENTS.md` 规范写入。两项贡献孰大孰小，均据实写入创新二的表述，不为结果调整参数。

**不运行 E1 时的写法。** 按已有四臂拆解，创新二表述为“跨范式失配时降低负迁移（10.81%，固定初始门控 18.92%）并改善冷启动校准”，不单独宣称历史族内分源识别的增益。

## 校验命令

在 `metadrive` 环境从仓库根目录执行。

```powershell
python -B -m experiments.manifold_transfer.paper_statistics
```
