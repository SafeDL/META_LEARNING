# 论文结果与复算资料

先读 [双平台主结果](reports/discovery/benchmark_summary.md) 和 [机制与校准实验](reports/mechanisms/mechanism_calibration.md)。论文报告集中在 **[reports/](reports/)**，按研究问题分组。每份报告的同名机器可读结果保存在本地 `manifold_transfer/`，主汇总与等时测速为 JSON，其余为压缩 JSON。

| 研究问题 | 报告 |
|---|---|
| 失效发现与效率 | [主结果](reports/discovery/benchmark_summary.md) · [配对比较](reports/discovery/paired.md) · [MetaDrive 完整基准](reports/discovery/platform_b_expansion.md) · [冷启动](reports/discovery/cold_start.md) · [等时测速](reports/discovery/controlled_timing.md) |
| 回归测试 | [HighwayEnv](reports/regression/regression_recent.md) · [MetaDrive](reports/regression/metadrive_regression.md) · [新增碰撞](reports/regression/regression_novelty.md) · [大规模回归](reports/regression/regression_scaling.md) · [Lazy-Nyström](reports/regression/lazy_nystrom_scaling.md) |
| 方法机制 | [表示与先验分离、源组成、多步校准](reports/mechanisms/mechanism_calibration.md) · [消融](reports/mechanisms/ablations.md) · [平台 B 消融](reports/mechanisms/platform_b_ablations.md) · [采集对比](reports/mechanisms/contest.md) · [门控](reports/mechanisms/antihijack.md) · [筛查](reports/mechanisms/route_screen.md) · [策略比较](reports/mechanisms/upgrade_contest.md) |
| 失配与稳健性 | [失配](reports/robustness/mismatch.md) · [门控](reports/robustness/mismatch_gating.md) · [源库稀释](reports/robustness/dilution_stress.md) · [噪声](reports/robustness/noise_robustness.md) · [高维](reports/robustness/high_dim_stress.md) |
| 自然驾驶与筛查 | [四域 GMM 基准](reports/naturalistic/naturalistic_gmm_benchmark.md) · [被动暴露](reports/naturalistic/naturalistic_exposure.md) · [倾斜采集](reports/naturalistic/exposure_tilt.md) · [法规场景与停止裁决](reports/naturalistic/standard_benchmark.md) |

## 哪些材料随 Git 保存

- 26 份报告、[冻结配置](manifold_transfer/calibration_frozen.json)及摘要、[图件数据与审校](manifold_transfer/figures/)、[来源凭据](provenance/README.md)和 [SAC 验收记录](lifelong_transfer/qualification/continuous_sac/acceptance.json)及其四份原始 GIF。
- [平台 B 盲筛](manifold_transfer/platform_b_expansion/admission_audit.json)、[回归准入](manifold_transfer/metadrive_regression/admission_audit.json)、[初次筛查](manifold_transfer/standard_benchmark/admission_audit.json)、[对称筛查](manifold_transfer/symmetric_benchmark/admission_audit.json)与 [自然驾驶建库摘要](manifold_transfer/naturalistic_gmm/bank_summary.json)。停止裁决与负结果保留。
- [论文静图与场景回放](../figures/README.md) 放在仓库顶层，和数据分开管理。

## 本地复算依赖

以下目录包含原生执行、模型或付费查询，路径由既有登记与账本引用。克隆仓库可以查看论文报告和图件，重算实验需另外具备相应的本地资料。清理前核对 [清洁规范](../docs/CLEAN.md)。

### 复算范围

主汇总依赖的 8 份来源文件均可核对摘要。以下缺口影响逐笔复核。

- `manifold_transfer/inputs.json.gz` 登记的 8,996 份文件中，当前本地有 5,534 份与原摘要一致。缺少的 3,462 份文件和 4 个反应式交通执行库均属于 `unified_ablation/`，影响旧对照复算和从头汇总。
- 长预算回归、噪声与高维实验保留了压缩汇总，缺少 `robustness_audit.py` 所需的分任务回执。法规场景保留准入登记、停止裁决和核验结果，原始逐场景执行面板未随附。

| 本地路径 | 复算用途 |
|---|---|
| `manifold_transfer/` | 任务账本、离线留出模型、主汇总、错配、机制校准、自然驾驶与跨版本测试 |
| `k_shot_adaptation/`、`public_ads/`、`dqn_continual_learning/` | HighwayEnv 历史与目标原生库、跨架构策略、DQN 续训与验收 |
| `low_rate/` | MetaDrive 低碰撞率场景、路网几何、盲筛和原生执行库 |
| `lifelong_transfer/` | 联合似然模型、历史对照、SAC 验收轨迹和回归资料 |
| `policy_regression/`、`unified_ablation/` | 固定套件、策略版本、同一用例的跨版本执行与历史核验依据 |
