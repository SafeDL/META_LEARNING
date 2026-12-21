# 实验执行、复算与论文图件

本目录将逻辑场景定义、被测控制器、原生物理执行库、查询账本隔离、双平台配对评估与论文科研图件串联成完整可复现实验流水线。所有比较在同任务、同随机种子下严格共享候选测试用例池、共同初始化前缀、查询预算与隔离反馈协议。 [算法说明](../testing_methods/README.md) · [结果索引](../results/README.md)

## 按职责查找模块

| 职责 | 入口 |
|---|---|
| 主评估与 RQ1–RQ5 流水线 | [历史留出折](manifold_transfer/folds.py) · [评估端读库](manifold_transfer/banks.py) · [付费账本](manifold_transfer/ledger.py) · [主评估](manifold_transfer/evaluate.py) · [配对汇总](manifold_transfer/paired_reports.py) · [升级竞赛](manifold_transfer/upgrade_contest.py) |
| 回归测试与大规模扩展 | [HighwayEnv 回归](manifold_transfer/regression_recent.py) · [MetaDrive 回归](manifold_transfer/metadrive_regression.py) · [Lazy-Nyström 扩展](manifold_transfer/lazy_nystrom_scaling.py) · [等时控制测速](manifold_transfer/timing_bench.py) |
| 自然驾驶暴露、高维与稳健性 | [自然驾驶密度校准](manifold_transfer/naturalistic_exposure.py) · [暴露倾斜采集](manifold_transfer/exposure_tilt.py) · [6D→21D 应力测试](manifold_transfer/high_dim_stress.py) · [噪声与稀释测试](manifold_transfer/noise_robustness.py) · [独立审计](manifold_transfer/robustness_audit.py) |
| 冻结候选与原生执行 | [场景参数域](scenarios.py) · [HighwayEnv 采样](formal_scenarios.py) · [执行库](executions.py) · [HighwayEnv 采集](highway_collection.py) · [MetaDrive 采集与准入](metadrive_transfer/README.md) |
| 查询隔离与连续安全裕度 | [QueryLedger 隔离协议](query.py) · [账本恢复](resume.py) · [轨迹 RSS 裕度](rss.py) · [配对统计](paired_statistics.py) · [预测指标](prediction_metrics.py) |
| IEEE 顶刊图件与原生回放 | [绘图与回放说明](plotting/README.md)（`python -B -m experiments.plotting.manuscript` 与锁定 `MetaDrive` 回放器） |

`HighwayEnv` 采集、能力验收与控制时钟遵循 20 Hz 物理 / 5 Hz 决策约定；`MetaDrive` 采用锁定 `MetaDrive 0.4.3 + Panda3D 1.10.13` 原生 10 Hz 仿真时钟。
