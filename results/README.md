# 实验结果索引

本目录保存正式物理执行库、响应迁移模型、付费查询账本、独立复算报表与来源凭据。HighwayEnv 的统一队列覆盖 8 个同范式 ADS 和 4 个跨范式 ADS，原版 E01–E05 的完整配对结果见[结果说明](lifelong_transfer/README.md)与[统计总表](lifelong_transfer/reports/summary.json)。[统一实验计划](../docs/experiment_plan.md)

联合似然复算在历史库中校准权重。两平台的五种子裁决支持保留碰撞与 RSS 联合反馈，E04 和 E05 沿用该配置。各平台的付费账本保存复算结果和续跑位置。 [历史池校准](lifelong_transfer/joint_likelihood/evidence_weights.json) · [五种子裁决](lifelong_transfer/joint_likelihood/rss_gate_replication.json) · [HighwayEnv 配对统计](lifelong_transfer/joint_likelihood/rss_replication.json) · [HighwayEnv 账本](lifelong_transfer/joint_likelihood/paid/) · [MetaDrive 结果索引](metadrive_transfer/README.md)

公开三目标队列的逐项结果可直接查阅[发现曲线](public_ads/budget_discovery/reports/discovery_curves.csv)、[响应区域](public_ads/budget_discovery/reports/response_regions.csv)、[概率评分](public_ads/weight_adaptation/reports/paired_scores.csv)、[权重轨迹](public_ads/weight_adaptation/reports/weight_trajectories.csv)和[跨任务配对差值](public_ads/knowledge_accumulation/reports/paired_differences.csv)。覆盖 12 个 ADS 的正式插图见[统一图集](../figures/lifelong_transfer/)。

| 目录 | 职责 |
|---|---|
| [lifelong_transfer/](lifelong_transfer/README.md) | **统一 12-ADS 主实验与持续迁移总汇**：`Continuous SAC` 准入、12-ADS 的 E01–E03 全矩阵与局部可信度／`Risk-UCB` 消融、3 策略 E04 固定套件回归（36 任务）、E05-A/B/C 三线持续演化（608 位置）及[统一统计总表](lifelong_transfer/reports/summary.json) |
| [k_shot_adaptation/](k_shot_adaptation/README.md) | E01 基础库：四场景 16,000 条正式历史执行库、原八目标物理库、冻结共享风险模型（`SharedPrivateKernel`）、原队列 K-shot 结果及 16 个正式 ADS 驾驶能力证据 |
| [budget_discovery/](budget_discovery/README.md) | E02 基础库：原八目标队列 200 次预算碰撞发现、ScenarioFuzz／配对系统历史代理模型、响应区域分解与复算报告 |
| [weight_adaptation/](weight_adaptation/README.md) | E03 基础库：原八目标队列动态与冻结混合权重的配对预测、主动选例对照与 RSS 发现分析 |
| [knowledge_accumulation/](knowledge_accumulation/README.md) | E05 基础库：四场景、原八目标队列的任务间归档与朴素共享模型更新（作为 E05-C 退化对照基准） |
| [public_ads/](public_ads/README.md) | 跨架构目标库：三项公开离散策略（24,000 次）与 `Continuous SAC`（8,000 次）正式物理执行库、公开队列 E01–E03／E05、[驾驶准入](public_ads/qualification/README.md)及 [Social Attention DDQN 固定套件回归](public_ads/policy_regression/README.md) |
| [policy_regression/fixed_suite/](policy_regression/fixed_suite/README.md) | E04 PPO 固定套件：四场景 PPO 五版本（`h0`、`R0–R3`）共 40,000 条套件真值、套件外修复链与五方法 60 条选测回放 |
| [dqn_continual_learning/](dqn_continual_learning/README.md) | 修订 DQN（`Continual DQN`）：基础策略与场景内等价动作监督修复链、8,000 条正式目标物理库、八目标 [发布凭据](dqn_continual_learning/publication.json) 及 [60 条固定套件回归](dqn_continual_learning/policy_regression/README.md) |
| [scene_design/braking/](scene_design/braking/README.md)、[scene_design/interaction/](scene_design/interaction/README.md) | 跟车制动与切入、切出、侧侵四类场景的参数域开发核验、坐标排除清单及同坐标合法避撞／次生碰撞机理参考 |
| [scene_replays/safe/](scene_replays/safe/README.md)、[scene_replays/collision/](scene_replays/collision/README.md) | 四类场景、八类 ADS 的历史与目标随机 Safe 回放（64 条）及危险碰撞代表回放（64 条）索引 |
| [provenance/](provenance/README.md) | 源码维护核验凭据与公共驾驶接口登记 |

开发档案保持原执行身份，不混入正式训练或评价。正式响应绑定物理坐标、控制器、权重、环境种子与 20 Hz／5 Hz 时钟；完整目标真值仅由评估端持有，测试方法仅通过付费账本读取已揭示反馈。600 dpi 正式 PNG 插图与轨迹回放 GIF 按研究主题保存于根目录 [figures/](../figures/)。
