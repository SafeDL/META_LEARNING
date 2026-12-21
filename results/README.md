# 实验结果与证据索引

本目录保存全部封存登记、双平台原生闭环执行库、冻结校准参数、付费查询账本、自然驾驶密度校准结果与论文图件审校记录。执行清理前须按 [清洁规范](../docs/CLEAN.md) 核对受保护资产。 [论文静态图件](../figures/manuscript/) · [场景回放目录](../figures/scene_replays/README.md)

| 实验主题 | 核心结果与证据目录 |
|---|---|
| 双平台主发现与效率（RQ1，74 项任务） | [总览报告](manifold_transfer/summary_rq1_to_rq4.md) · [全量主评估](manifold_transfer/evaluation.json.gz) · [平台 B 完整扩充](manifold_transfer/platform_b_expansion.json.gz) · [极短冷启动](manifold_transfer/cold_start.md) · [等时测速](manifold_transfer/controlled_timing.md) |
| 跨平台版本回归测试（RQ2，36 项任务） | [HighwayEnv 回归](manifold_transfer/regression_recent.md) · [MetaDrive 回归](manifold_transfer/metadrive_regression.md) · [Lazy-Nyström 扩展](manifold_transfer/lazy_nystrom_scaling.md) · [回归新颖性](manifold_transfer/regression_novelty.md) |
| 模块消融与架构错配（RQ3–RQ4） | [主消融](manifold_transfer/ablations.md) · [平台 B8 消融](manifold_transfer/b8_ablations.md) · [升级竞赛](manifold_transfer/upgrade_contest.md) · [源库稀释](manifold_transfer/dilution_stress.md) · [架构错配与门控](manifold_transfer/mismatch_gating.md) |
| 自然驾驶暴露、高维与稳健性（RQ5） | [被动自然暴露](manifold_transfer/naturalistic_exposure.md) · [闭环暴露倾斜](manifold_transfer/exposure_tilt.md) · [6D→21D 高维应力](manifold_transfer/high_dim_stress.md) · [噪声稳健性](manifold_transfer/noise_robustness.md) · [对称法规筛查审计](manifold_transfer/standard_benchmark.md) |
| 论文图件源数据与自动审校 | [图件审校目录](manifold_transfer/figures/)（12 组 `300 dpi PNG` 审校与源数据 JSON + `metadrive_replay_catalog.json`） |
| 受保护原生执行库与模型权重 | [HighwayEnv 同范式库](k_shot_adaptation/physical/) · [修订 DQN 库](dqn_continual_learning/) · [跨架构公开 ADS 库](public_ads/physical/) · [MetaDrive 封存库](low_rate/) · [平台 B 扩充原生库](manifold_transfer/platform_b_expansion/native/) · [溯源核验](provenance/README.md) |
