# 失效发现和回归对照

各基线使用登记的候选域、共同初始化和预算。高风险预测在固定留出集比较，主动发现按原生碰撞计数，固定套件回归依据同一轮验证真值计量。 [双平台主结果](../../results/reports/discovery/benchmark_summary.md) · [回归测试](../../results/reports/regression/)

## 风险预测与预算发现

| 对照 | 实际设计 |
|---|---|
| Huang-BO-RF、HyperBO、ATSLG | [近年文献基线与统一选例接口](recent.py) |
| 历史响应对照 | [联合反馈](joint_selection.py) · [扩展对照](supplemental_selection.py) · [排序先验](rank_prior.py) · [静态先验](static_prior.py) |
| Target-only GP | 在原始特征上以当前已付费的联合反馈拟合目标 GP。标准化强对照使用 50 步和学习率 0.01。[联合 GP](response_baselines/standardized_gp.py) · [公平配置](../../experiments/comparisons/evaluation/fair_controls.py) |
| Standardized Pooled GP | 在冻结表征上合并场景内历史碰撞–RSS 与已付费目标反馈，按重复具体场景聚合精确似然，CUDA float64 执行。[响应基线](response_baselines/README.md) |
| RGPE-Mean 与 RGPE-EI | 历史来源与目标分别建单输出 GP，以已付费点排序损失分配集成权重，对目标分支用留一排名。适应目标为碰撞加上有界的负 RSS 裕度项，分别以预测均值和期望改进选例。 [RGPE](rgpe.py) |
| ScenarioFuzz | 历史轨迹构建节点与边的图注意力风险模型，结合预测过滤、驾驶反馈和全局–局部变异搜索登记候选。 [场景图搜索](scenario_fuzz/README.md) |
| 配对系统主动评估 | 历史核平滑风险代理和 MC Dropout 目标代理经局部残差校正后形成候选排序，按支持互信息和聚类分批选例。 [主动配对代理](paired_system_active_evaluation/README.md) |
| Static prior 与 Random | 静态先验按零反馈时的分来源混合碰撞概率排序；随机选择使用固定种子不放回。[静态先验入口](../../experiments/comparisons/evaluation/metadrive_controls.py) · [随机查询](response_baselines/collision.py) |
| MetaDrive 树模型 | GBDT 与 Random Forest 使用封存历史和已付费反馈；Source-mean ensemble 分历史来源拟合再作均值和目标残差校正。 [平台对照](../../experiments/collection/metadrive/external_baselines.py) |

## 固定套件回归

| 对照 | 实际设计 |
|---|---|
| DETOUR | Ward 欧氏分层聚类结合已知碰撞邻近度，在共同初始化后给出静态顺序。 [DETOUR](detour/README.md) |
| Birchler | 选择到已执行集合的平均标准化欧氏距离最大的候选。 [Birchler 贪心](birchler_greedy/README.md) |
| SDC-Scissor | 合并准入的同谱系历史及已付费目标碰撞标签，以过采样平衡后重拟合 L2 Logistic 回归。 [SDC-Scissor](sdc_scissor/README.md) |
| SPECTRE | 基于五近邻估计风险与裕度，联合驾驶需求和候选多样性，通过五目标 IBEA 排序固定套件。 [SPECTRE](spectre/README.md) |

四项外部排序方法覆盖全部 48 套件。Global weighting、Legacy LocalRel 和 Two-Stage 在原三种策略上提供额外封存对照。 [固定套件复测协议](../../experiments/comparisons/regression/README.md)
