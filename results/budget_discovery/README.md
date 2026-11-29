# E02 固定预算下的碰撞发现

在四个场景、八个目标 ADS 上，每个任务限 200 次查询。本文方法平均找到 157.88 个不同碰撞用例，Target-only GP 找到 136.34 个。配对差为 21.53 [13.69, 28.88] 个。对 1 到 200 次查询的累计发现数取平均，本文方法的曲线比 Target-only GP 高 10.20 [6.96, 13.23] 个。括号为按 ADS 整体重采样的 95% 配对区间。[任务结果](../dqn_continual_learning/budget_discovery/reports/task_results.csv) · [配对统计](../dqn_continual_learning/budget_discovery/reports/paired_summary.json)

| 方法 | 200 次查询找到的碰撞数 | 累计发现曲线平均高度 |
|---|---:|---:|
| Ours method | 157.88 | 77.14 |
| Pooled historical GP | 150.78 | 73.85 |
| ScenarioFuzz | 137.72 | 68.41 |
| Target-only GP | 136.34 | 66.94 |
| 固定历史排序 | 122.56 | 62.06 |
| 配对系统主动评估 | 58.75 | 29.57 |
| Random | 54.66 | 28.23 |

四个场景分别建模，八目标等权。每个目标沿用 E01 的 2,000 个候选，七种方法使用相同的首批 20 个用例，再根据各自可见的信息选择后续 180 个。一次查询取得该坐标的碰撞及 RSS 响应，目标完整真值只供评估。32 个场景–目标任务形成 224 条轨迹、44,800 次逻辑查询。修订 DQN 的 28 条轨迹重新运行，其余 196 条来自相同条件的已完成记录。[比较条件](../../docs/experiment_plan.md) · [对照与执行审计](../dqn_continual_learning/budget_discovery/reports/completion.json) · [逐任务资源成本](../dqn_continual_learning/budget_discovery/reports/costs.csv)

## 响应区域与研究判断

在八个目标均碰撞的区域，本文方法相对 Target-only GP 平均多发现 21.53 个。在目标响应有分歧的区域，两种方法平均均为 70.84 个，差值 0.00 [−8.84, 9.03]。相同区域里，本文方法相对固定历史排序平均多发现 13.03 [1.06, 28.75] 个，相对 Pooled historical GP 多发现 20.00 [8.22, 36.38] 个。Pooled 在共同碰撞区域找到的数量较多。区域按评估端八个目标的标签划分，查询过程中不可见。[区域划分与配对结果](../dqn_continual_learning/budget_discovery/reports/regional_summary.json)

修订 DQN 单独比较，跟车、切入、切出和侧侵四个场景，本文方法分别找到 169、199、195、196 个碰撞，Target-only GP 分别为 165、198、197、180。切出少找到 2 个，侧侵多找到 16 个。在跟车制动的 173 个碰撞用例中，两种方法均找回绝大部分，Random 找到 13 个。跟车上相邻 DQN 版本沿用相同权重，仍可用该场景衡量不同查询方法的效率。[逐任务发现数与库内召回](../dqn_continual_learning/budget_discovery/reports/task_results.csv) · [DQN 驾驶版本](../dqn_continual_learning/README.md)

## 各目标碰撞总量与召回率

每格为 2,000 个物理用例中的碰撞数和比例。每个场景的八个目标使用相同坐标，合计分母为 16,000。历史来源仍各有 500 个坐标。历史和目标从相同整数参数域不放回抽样，二者坐标隔离，历史控制配置或策略权重也与目标不同。修订 DQN 的身份由论文队列的发布凭据确定。[历史库统计](../k_shot_adaptation/reports/history_quality/summary.json) · [采样协议](../../experiments/formal_scenarios.py) · [论文队列](../dqn_continual_learning/publication.json)

| 目标 ADS | 跟车制动 | 受限切入 | 切出露障碍 | 侧向侵入 |
|---|---:|---:|---:|---:|
| IDM/MOBIL | 162（8.10%） | 343（17.15%） | 62（3.10%） | 1,031（51.55%） |
| FVDM | 211（10.55%） | 418（20.90%） | 215（10.75%） | 1,056（52.80%） |
| Linear MPC | 162（8.10%） | 149（7.45%） | 138（6.90%） | 845（42.25%） |
| Nonlinear trajectory | 167（8.35%） | 229（11.45%） | 356（17.80%） | 996（49.80%） |
| UCT | 187（9.35%） | 177（8.85%） | 93（4.65%） | 642（32.10%） |
| Beam | 163（8.15%） | 236（11.80%） | 63（3.15%） | 888（44.40%） |
| PPO | 173（8.65%） | 484（24.20%） | 1,836（91.80%） | 1,281（64.05%） |
| DQN | 173（8.65%） | 1,939（96.95%） | 1,531（76.55%） | 1,114（55.70%） |
| 八目标合计 | 1,398（8.74%） | 3,975（24.84%） | 4,294（26.84%） | 7,853（49.08%） |

C(200) 除以 200 衡量选中用例中的碰撞比例；除以库中全部碰撞数，得到同一策略在该套件上的碰撞召回率。例如切出场景的 PPO 有 1,836 个碰撞，本文方法在 200 次查询找到 199 个，命中率为 99.5%，库内召回率为 10.84%。即使每次都命中，要找回 90% 也至少需要 1,653 次查询。固定预算实验报告实际发现数量；固定套件回归逐个查询至达到规定召回率。[逐目标预算与召回率](../dqn_continual_learning/budget_discovery/reports/task_results.csv)

本文方法在 32 个任务中有 8 个于 200 次内找回至少 90% 的碰撞；Pooled 为 8 个，Target-only 和 ScenarioFuzz 各 6 个，固定历史排序 3 个，配对系统方法和 Random 均为 0 个。有 17 个任务仅按碰撞总数就需要超过 200 次查询，计入共同初始化后有 19 个。

## 论文插图

统一 12-ADS 逐目标累计碰撞发现曲线与三区域失效组成图见 [逐 ADS 发现曲线](../../figures/lifelong_transfer/discovery_by_ads.png) 与 [失效区组成](../../figures/lifelong_transfer/discovery_region_composition.png)。

## 驾驶案例

按预登记规则，在完整 32 个 Ours／Target-only 任务中，以 ΔC(200) 选择最大、最小增益任务，并列按场景及 ADS ID；在对应实际查询中选择首条另一方法在预算内未查询的碰撞。以下分别说明收益最大与最小任务中的实际驾驶过程，查询碰撞数、原始轨迹及区域归属均已核对。

| 任务 | Ours C(200) | Target-only C(200) | ΔC(200) |
|---|---:|---:|---:|
| 受限切入 × Linear MPC | 145 | 69 | +76 |
| 切出露障碍 × Nonlinear trajectory | 71 | 88 | −17 |

受限切入案例中，自车初速 20 m/s，切入车速度 8 m/s，初始纵向净距 7 m，计划横移时长 1 s。自车初期直行加速，0.45 s 的轨迹帧开始记录 −8 m/s² 制动，0.8 s 与切入车发生原生碰撞。Ours 在第 56 次查询发现该点，查询前碰撞概率为 0.779，历史来源总权重为 0.768；Target-only 在 200 次预算内未查询该点。同一坐标在八个目标上均碰撞，属于共同碰撞区域。该记录具体展示了短间距、高逼近速度和快速横移下的碰撞，以及历史风险线索对应的一次选例。见[原始执行](../k_shot_adaptation/physical/target/cut_in_onset/target_linear_mpc/executions/001496.json.gz)和[Ours 查询记录](budget/target_linear_mpc/cut_in_onset/11/full/result.json.gz)。

切出案例中，自车初速 31 m/s，左后车初始中心间距 38 m，障碍中心初距 97 m，前车计划横移时长 2 s。障碍在 1.3 s 首次进入观测；自车曾向左偏移，随后返回障碍所在车道，4.55 s 与静态障碍相撞。Target-only 在第 37 次查询发现该点，Ours 在 200 次预算内未查询。同一坐标仅在 Nonlinear trajectory、PPO、DQN 三个目标上碰撞，属于目标响应不同区域。该任务保留本文方法少发现 17 条碰撞的负结果，展示共同危险线索之外仍需覆盖的响应差异。见[原始执行](../k_shot_adaptation/physical/target/cut_out_rear_gap/target_nonlinear_trajectory/executions/001431.json.gz)和[Target-only 查询记录](budget/target_nonlinear_trajectory/cut_out_rear_gap/11/target_only/result.json.gz)。
