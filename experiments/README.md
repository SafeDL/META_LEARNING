# 实验入口

论文实验从 [manifold_transfer/evaluate.py](manifold_transfer/evaluate.py) 开始。查看结果可直接打开 [论文报告](../results/README.md)。选例算法在 [主方法](../testing_methods/manifold_transfer/selection.py) 中，评估端独占真值库，每个方法只接收已付费的反馈。

| 一级目录 | 用途 | 常用入口 |
|---|---|---|
| [manifold_transfer/](manifold_transfer/) | 运行论文主实验、消融与机制验证 | [冻结配置](manifold_transfer/lock.py) · [配对汇总](manifold_transfer/summarize_all.py) · [机制与校准](manifold_transfer/mechanism_calibration.py) |
| [collection/](collection/) | 准备场景、采集轨迹和验收公开策略 | [交互场景](collection/interactive/) · [MetaDrive](collection/metadrive/README.md) · [公开 ADS](collection/public_ads/qualify.py) |
| [low_rate/](low_rate/README.md) | 建立低碰撞率场景库，完成盲筛和付费反馈转换 | [场景设计](low_rate/design.py) · [入库](low_rate/confirmation_bank.py) · [反馈通道](low_rate/matrix.py) |
| [comparisons/](comparisons/) | 复核既有比较协议、同谱系回归与成本诊断 | [配对对照](comparisons/evaluation/README.md) · [联合似然校准](comparisons/joint_likelihood/calibration.py) · [回归](comparisons/regression/README.md) · [诊断](comparisons/diagnostics/README.md) |
| [plotting/](plotting/README.md) | 绘制论文静图与双平台回放 | [图件索引](../figures/README.md) |

## 按论文问题查找

| 问题 | 实验脚本 |
|---|---|
| 限定预算能发现多少碰撞 | [历史留出](manifold_transfer/folds.py) · [读库](manifold_transfer/banks.py) · [查询账本](manifold_transfer/ledger.py) · [冷启动](manifold_transfer/cold_start.py) · [等时比较](manifold_transfer/timing_bench.py) |
| 策略更新后如何回归 | [HighwayEnv](manifold_transfer/regression_recent.py) · [MetaDrive](manifold_transfer/metadrive_regression.py) · [Lazy-Nyström](manifold_transfer/lazy_nystrom_scaling.py) |
| 哪部分历史信息值得迁移 | [消融](manifold_transfer/ablation.py) · [机制分离与多步校准](manifold_transfer/mechanism_calibration.py) · [架构错配](manifold_transfer/mismatch.py) · [源库稀释](manifold_transfer/dilution_stress.py) |
| 自然驾驶分布和高维条件下表现如何 | [自然驾驶 GMM](manifold_transfer/naturalistic_gmm_eval.py) · [暴露倾斜](manifold_transfer/exposure_tilt.py) · [高维测试](manifold_transfer/high_dim_stress.py) · [噪声稳健性](manifold_transfer/noise_robustness.py) |

根目录的共享模块定义 [场景](scenarios.py)、[HighwayEnv 参数域](formal_scenarios.py)、[原生采集](highway_collection.py)、[查询隔离](query.py)、[RSS 裕度](rss.py) 与 [来源核验](source_registration.py)。在仓库根目录用 `python -B -m experiments.<子包>.<模块>` 运行相应入口。采集、训练和复算需要不同输入，先核对脚本的运行说明。
