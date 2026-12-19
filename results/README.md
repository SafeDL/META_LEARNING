# 实验结果与证据索引

正式发布包括双平台五种子矩阵、四策略固定套件账本、21 张 300 dpi PNG 和 8 段论文场景回放 GIF。在项目根目录执行 `python -B -m experiments.joint_likelihood --check-ledgers` 可复算配对结果并核对 8,748 条登记引用、7,758 份唯一账本和 8 份 HighwayEnv 外部对照模型。 [发布清单](unified_ablation/completion.json) · [论文图件](../figures/manuscript/) · [回放图注](../figures/scene_replays/README.md)

| 实验 | 正式报告与证据 |
|---|---|
| HighwayEnv 少反馈预测与预算发现 | [48 项任务的五种子配对结果](unified_ablation/comparative_evaluation/highway/paired_results.md) · [外部对照模型](unified_ablation/comparative_evaluation/highway/models/) · [封存对照账本](lifelong_transfer/joint_likelihood/) |
| MetaDrive 少反馈预测与预算发现 | [24 项任务的配对结果](unified_ablation/comparative_evaluation/metadrive/paired_results.md) · [24 与 19 项任务敏感性](unified_ablation/comparative_evaluation/metadrive/sensitivity.md) · [初始物理库](metadrive_transfer/physical/) · [扩建物理库与权重](unified_ablation/metadrive_extension/) |
| 四策略固定套件回归 | [48 项配对结果](unified_ablation/fixed_suite_regression/paired_results.md) · [PPO](policy_regression/fixed_suite/) · [Continual DQN](dqn_continual_learning/policy_regression/) · [Social Attention DDQN](public_ads/policy_regression/) · [Continuous SAC](unified_ablation/fixed_suite_regression/policy_regression/) |
| 策略身份与原生执行 | [HighwayEnv 同范式原生执行库](k_shot_adaptation/physical/) · [公开目标原生执行库](public_ads/physical/) · [公开 ADS 准入](public_ads/qualification/README.md) |
| 联合反馈、覆盖与计算开销 | [RSS 门控](unified_ablation/comparative_evaluation/rss_gate.json) · [预登记效率裁决](unified_ablation/five_seed_confirmation/gate.json) · [独立物理核测速](unified_ablation/blind_validation/timing/summary.json) · [补充实验和资源](unified_ablation/supplement/summary.md) · [图件数据和审校](unified_ablation/manuscript_evidence/) |

采集日志与原生轨迹共存。HighwayEnv 基础库保留 `manifest.json`、`calls.jsonl` 和无损压缩的 `attempt_costs.jsonl.gz`。Continuous SAC 已完成原生库的 `calls.jsonl` 保留逐次费用。 [来源与身份核验](provenance/README.md)
