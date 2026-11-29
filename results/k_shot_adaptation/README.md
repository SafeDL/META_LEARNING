# E01 历史响应与少反馈下的碰撞风险预测

四个场景各有八个目标 ADS。每个目标获得 5、10、20、50 条共同反馈时，本文方法相对 Target-only GP 的平均负对数似然（NLL）降低 0.2563，排名前 100 的候选覆盖的碰撞比例提高 16.38 个百分点。两项指标在四个场景的配对区间均高于零。[论文队列逐任务指标](../dqn_continual_learning/k_shot_adaptation/reports/main_results/prediction/metrics.csv) · [配对区间及全部 K](../dqn_continual_learning/k_shot_adaptation/reports/main_results/prediction/prediction_summary.json)

| 场景 | NLL 降低，95% 配对区间 | 前 100 名的碰撞召回增益，百分点 |
|---|---:|---:|
| 跟车制动 | 0.2974 [0.2949, 0.2998] | 36.47 [33.85, 38.34] |
| 受限切入 | 0.2761 [0.1967, 0.3810] | 20.67 [11.17, 30.29] |
| 切出露障碍 | 0.1471 [0.1117, 0.1892] | 6.81 [0.49, 14.32] |
| 侧向侵入 | 0.3048 [0.2726, 0.3319] | 1.58 [0.78, 2.73] |
| 四场景等权 | 0.2563 [0.2382, 0.2777] | 16.38 [12.81, 20.12] |

排序收益集中于反馈稀缺阶段。K 为 5、10、50、100、200 时，相对 Target-only GP 的平均召回增益依次为 23.40、22.65、7.42、2.77、1.92 个百分点。相对 Pooled historical GP，少反馈时 NLL 平均降低 0.1007 [0.0096, 0.2222]，召回平均提高 0.47 [−1.30, 2.46] 个百分点。跟车制动的 Pooled 模型取得更低的 NLL。实际查询中发现了多少碰撞由 E02 评价。[预算发现结果](../budget_discovery/README.md)

**配对与数据。** 历史训练按场景独立进行，每场景八个历史 ADS 各提供 500 例。每个目标有 2,000 个坐标，种子 11 划定 200 条共同反馈和 1,800 条评价记录。三种方法在 K 为 0、5、10、20、50、100、200 时保存预测，共 96 条适配轨迹、672 个指标行、19,200 次逻辑查询。少反馈结果先在同一任务内平均四个 K，再在 ADS 内平均场景。区间按八个 ADS 整体重采样 10,000 次，种子 1301。[登记计划](../../docs/experiment_plan.md) · [独立复算](../dqn_continual_learning/k_shot_adaptation/reports/main_results/prediction/completion.json)

修订目标 DQN 在原登记坐标重新执行四场景共 8,000 例。当前论文队列使用 16,000 条历史与 64,000 条目标响应，七个其他目标和八个历史来源复用原记录。初始队列的 8,000 条目标 DQN 仍用于核验早期执行身份与研究起点。成本表分别列出逻辑查询、原物理执行、CPU 主存和 CUDA 显存。[DQN 物理响应](../dqn_continual_learning/k_shot_adaptation/physical/target/) · [当前成本表](../dqn_continual_learning/k_shot_adaptation/reports/main_results/prediction/costs.csv) · [历史来源和训练模型](models/adaptive_mixture/)

**论文插图。** 统一 12-ADS 留出集预测增益热图与动态权重校准曲线见 [预测热图](../../figures/lifelong_transfer/prediction_gain_heatmaps.png) 与 [校准与权重](../../figures/lifelong_transfer/calibration_and_weights.png)。
