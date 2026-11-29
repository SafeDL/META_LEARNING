# E03 动态权重对碰撞概率预测的作用

在四个场景、八个 ADS 组成的 32 个任务中，两种模型使用同样的历史来源和目标反馈。两版都持续适配目标模型，冻结版保留初始混合权重，动态版按各分支在揭晓前给真实结果的概率更新权重。在同一批 1,800 个留出候选上，动态权重使 32 个任务的少反馈 NLL 全部降低。[逐任务概率评分](../dqn_continual_learning/weight_adaptation/reports/probability_scores.csv) · [统一 12-ADS 校准与权重图](../../figures/lifelong_transfer/calibration_and_weights.png) · [公开三目标 E03 结果](../public_ads/weight_adaptation/README.md)

| 预测对象 | 指标 | 冻结权重 | 动态权重 | 动态减冻结，95% 配对区间 | 改善任务 |
|---|---|---:|---:|---:|---:|
| 少反馈留出候选 | NLL | 0.27876 | 0.24900 | −0.02976 [−0.03712, −0.02414] | 32/32 |
| 少反馈留出候选 | Brier | 0.07541 | 0.06883 | −0.00658 [−0.01002, −0.00402] | 31/32 |
| 下一次查询 | NLL | 0.19019 | 0.16019 | −0.03000 [−0.03294, −0.02713] | 31/32 |
| 下一次查询 | Brier | 0.04799 | 0.04337 | −0.00462 [−0.00586, −0.00354] | 31/32 |

NLL 和 Brier 越低越好。少反馈成绩在 K 为 5、10、20、50 时先于任务内等权平均。下一次查询评分逐条使用揭晓前的预测。每个 ADS 内四个场景等权，再按 ADS 整体重采样 10,000 次。例外分别是侧向侵入 DQN 的留出 Brier 增加 0.00299，以及受限切入 PPO 两项查询前评分均上升。留出 NLL 是登记指标，另外三项是同一批记录的补充分析。[配对评分与区间](../dqn_continual_learning/weight_adaptation/reports/probability_summary.json)

在主动选例任务中，200 次查询时动态版比冻结版平均多发现 1.00 个碰撞，95% 配对区间为 [−0.22, 2.44]。本消融支持权重更新改善碰撞概率预测；碰撞发现数量的独立增益仍不确定。完整方案的预算收益见 E02。[消融主指标](../dqn_continual_learning/weight_adaptation/reports/paired_summary.json) · [预算实验](../budget_discovery/README.md)

每个任务均复算动态对照的已付费前缀、预测与选例顺序。修订 DQN 的四个任务重新执行，另七个目标复用已封存记录。补充 RSS 分析使用同一组 64,000 条物理响应和 12,800 条已选记录。[32 个配对的核验](../dqn_continual_learning/weight_adaptation/reports/completion.json) · [RSS 首次命中](../dqn_continual_learning/weight_adaptation/reports/rss_discovery/paired_summary.json) · [低裕度覆盖与分类评分](../dqn_continual_learning/weight_adaptation/reports/weight_effectiveness/paired_summary.json)
