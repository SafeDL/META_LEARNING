# 实验执行、复算与证据

[当前实验计划](../docs/current_experiments.md)规定历史留出校准、双平台配对评估与同谱系复测的执行顺序。下方命令用于核验已封存的 HRT-JF 结果。

实验层将候选库、控制器、物理采集与测试算法连接起来。采集端保存场景坐标及原生闭环响应，评估端持有完整目标真值，选择器按次得到所选场景的碰撞与 RSS 反馈。所有比较共享候选顺序、预算和初始反馈。 [算法说明](../testing_methods/README.md) · [结果索引](../results/README.md)

## 封存结果复现

在仓库根目录运行。两条命令均从已发布矩阵复算双平台配对结果和 48 项固定套件统计，并按发布清单核对报告、图件及回放 GIF 的摘要。`--check-ledgers` 额外校验全量账本与外部模型。

```sh
python -B -m experiments.joint_likelihood
python -B -m experiments.joint_likelihood --check-ledgers
```

[正式发布清单](../results/unified_ablation/completion.json)

## 按职责查找模块

| 职责 | 入口 |
|---|---|
| 风险流形迁移 | [历史留出折](manifold_transfer/folds.py) · [评估端数据读取](manifold_transfer/banks.py) · [付费账本与复核](manifold_transfer/ledger.py) · [配对统计](manifold_transfer/statistics.py) |
| 冻结候选与物理执行 | [场景定义](scenarios.py) · [HighwayEnv 候选采样](formal_scenarios.py) · [执行库](executions.py) · [HighwayEnv 采集](highway_collection.py) · [MetaDrive 采集和资格](metadrive_transfer/README.md) |
| 付费权限、可续跑与反馈 | [QueryLedger 与子进程协议](query.py) · [账本恢复](resume.py) · [轨迹 RSS](rss.py) |
| 历史校准与少反馈评估 | [历史留出校准](joint_likelihood/calibration.py) · [原生库与历史上下文](joint_likelihood/evaluation.py) · [物理证据索引](../results/README.md) |
| 配对发现、消融与回归 | [双平台配对评估](evaluation/README.md) · [固定套件回归](regression/README.md) · [机制诊断与开销](diagnostics/README.md) · [配对统计](paired_statistics.py) · [预测指标](prediction_metrics.py) |
| 结果图与原生画面 | [绘图和回放说明](plotting/README.md) |

HighwayEnv 数据采集、能力验收和控制时钟由相同的 20 Hz 物理 / 5 Hz 决策约定约束。常规 CPU 选例使用单线程工作进程，标准化 Pooled GP 以 float64 在单卡 CUDA 上逐任务运行。[调度](parallel.py) · [资源报告](../results/unified_ablation/supplement/resource_summary.md)
