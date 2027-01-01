# 论文图件

| 目录 | 读者用途 | 内容 |
|---|---|---|
| [manuscript/](manuscript/) | 正文定量图与框架图 | 图 1、4–13 的脚本导出版本，另存一张分布诊断图，均为 300 dpi PNG |
| [methods/](methods/) | 方法图原件 | 图 2、3 与当前正文嵌入图逐字节一致，保留 600 dpi PNG 和原有宽高比 |
| [supplementary/](supplementary/) | 案例与机制复核 | [S1 八例发现曲线](supplementary/case_discovery.png)、[S2 反馈前后配对分析](supplementary/feedback_transfer.png)、[S3 四域自然驾驶执行](supplementary/naturalistic_simulator_executions.png) |
| [scene_replays/](scene_replays/README.md) | 查看某个测试用例如何发生碰撞 | [HighwayEnv](scene_replays/highway/) 4 段与 [MetaDrive](scene_replays/metadrive/) 33 段原生记录回放 |

下表按中文修订稿 v14 的实际图号排列。正文共 13 张图，补图 S1–S3 单列。图 1 的稿内版为 2160 × 1078，脚本导出版为 2160 × 1395。校稿以正文嵌入版为准，勿直接覆盖。

| 正文图 | 主要证据 |
|---|---|
| [1　跨系统风险迁移框架](manuscript/framework_overview.png) | 历史系统和目标系统各自提供哪些信息，如何选择下一次测试 |
| [2　共享表征与分源先验](methods/shared_risk_representation.png) | 相同未碰撞标签下不同的 RSS 裕度，以及各历史系统对同一新用例给出的先验偏移和不确定性 |
| [3　二值反馈闭环](methods/binary_feedback_loop.png) | 查询前保存预测，查询后用同一标签更新残差和分支权重 |
| [4　双平台环境与任务](manuscript/closed_loop_evaluation_tasks.png) | 八类交通交互与 74 项任务的碰撞稀疏程度 |
| [5　有限预算碰撞发现](manuscript/discovery_and_efficiency.png) | 累计召回、关键预算命中数、等时收益 |
| [6　历史风险迁移](manuscript/parameter_space_transfer_grid.png) | 切入场景中四个阶段的真实预测与查询落点 |
| [7　版本回归](manuscript/cross_platform_regression.png) | 残留、修复和新增碰撞，达到 90% 召回所需的查询次数 |
| [8　共享表征与分源先验](manuscript/ablations_and_contest.png) | RSS、排序与五组条件消融 |
| [9　主动选例](manuscript/acquisition_tradeoff.png) | 查询分布、探索奖励和碰撞簇覆盖 |
| [10　动态门控与负迁移](manuscript/dilution_and_mismatch.png) | 正常与错配历史下的分支权重和负迁移任务数 |
| [11　自然驾驶分布](manuscript/naturalistic_datasets_and_results.png) | 四域航拍、参数分布及独立录像验证 |
| [12　少样本验证](manuscript/naturalistic_exposure.png) | 自然驾驶分布下的留出预测与冷启动发现 |
| [13　噪声与高维](manuscript/robustness_and_highdim.png) | 反馈扰动、输入梯度和冗余特征 |

[综合轮廓](manuscript/distribution_and_radar_profiles.png) 单独用于诊断，不在正文图序内。子图 (a) 在估计密度和四分位数前将 59 个值截断到 0.86。[七种方法的原始任务均值](../results/manifold_transfer/figure_data/feedback_evidence.json)见 `nll_at_20_by_task`。

## 正文图的读法

[双平台环境与任务分布](manuscript/closed_loop_evaluation_tasks.png) 的每个散点表示一项准入的目标 ADS 与功能场景组合。纵轴为候选池碰撞用例总数与测试预算之比，采用对数刻度。虚线下方的 43 项预算稀疏任务包含 HighwayEnv 17 项和 MetaDrive 26 项。[逐任务数据](../results/manifold_transfer/figure_data/closed_loop_evaluation_tasks_data.json) 保留全池计数、预算、控制范式和真值来源摘要。

[有限预算下的碰撞发现效率](manuscript/discovery_and_efficiency.png) 分平台展示六种方法的累计召回率。灰色区域为共同的前 20 次随机测试，曲线下方给出相应预算的平均碰撞数及本文方法减 HyperBO 的差值。两平台纵轴刻度不同。下排比较全量和预算稀疏任务的 AURC 增益，并区分实测与四种假设成本下的等时命中差。[关键预算数据](../results/manifold_transfer/figure_data/discovery_checkpoints.csv) · [逐步曲线和区间](../results/manifold_transfer/figure_data/discovery_and_efficiency_data.json) · [来源与复算](../experiments/plotting/README.md)

[历史风险迁移与序贯碰撞发现](manuscript/parameter_space_transfer_grid.png) 以切入场景、目标 Linear-MPC 和种子 11 展示一次完整的测试过程。子图 a 对照同一批历史用例在 FVDM-Lane 和 UCT 上的真实响应。子图 b–e 显示模型使用全部 8 套历史档案，在 0、20、50、100 次目标反馈后的[概率快照](../results/manifold_transfer/figure_data/linear_mpc_transfer_snapshots.json)。子图 f 以全池碰撞频率检验实际选例，重合用例按完整编号匹配。GP50 原始回执缺失，[绘图点位](../results/manifold_transfer/figure_data/linear_mpc_gp50_queries.json) 来自在同一封存原生库上的独立回放。重放新增物理执行 0 次，仅用于重绘。[分箱和命中明细](../results/manifold_transfer/figure_data/parameter_space_transfer_grid_data.json) · [复算说明](../experiments/plotting/README.md)

图 6 的 b、c 采用相同视角和概率轴的阶梯曲面。顶面颜色和高度均表示模型对同一格候选的平均预测碰撞概率。虚线把第 21 个用例的单例预测（星号）与该格 19 个候选的均值（空心圆）相连。20 次反馈后，单例预测从 57.0% 升至 77.6%，格均值从 38.4% 降至 28.4%。标记保留实际车距，速度方向仅在原格内移动以减少遮挡。第 21 个用例在 b 中为事后标记。

## 补充分析

[补图 S1　八个案例的逐次碰撞发现](supplementary/case_discovery.png) 与图 4 一一对应。种子均为 11，金星标出图中案例首次被本文方法选中的时点，横轴包含共同的前 20 次随机测试。子图右上角按本文方法、HyperBO 的顺序给出前 100 次命中数。八例中有 4 项多、2 项相同、2 项少。匝道合流少 11 例，高速交织少 15 例。案例按轨迹展示需要选定，不能用来估计整体胜率。HyperBO 有 7 条、严格无历史有 4 条来自封存库的独立重放。[逐步数据和来源](../results/manifold_transfer/figure_data/case_discovery_data.json)

[补图 S2　历史排序与 20 次反馈后的适配](supplementary/feedback_transfer.png) 在固定留出集上比较同一模型获得目标反馈前后的表现。每项任务先对五个种子取均值。每条细线代表一项任务，粗线先在每套 ADS 内对场景等权，再对 ADS 等权。淡色半提琴展示任务均值的分布。

| 任务范围 | 随机抽取 20 例的期望命中 | 零反馈排序前 20 名 | 反馈后排序前 20 名 | NLL 变化 | 排序改善 / 持平 / 下降 |
|---|---:|---:|---:|---|---|
| 全部 74 项，20 套 ADS | 4.25 | 14.30 | 16.25 | 0.4023 → 0.2004 | 32 / 32 / 10 |
| 预算稀疏 43 项，17 套 ADS | 1.48 | 13.82 | 15.69 | 0.2583 → 0.1099 | 24 / 14 / 5 |

全部 74 项任务的 NLL 均下降。32 项排序持平的任务前后都达到 20/20。用未舍入值计算，前 20 名平均新增 1.96 例碰撞，按 ADS 整块配对重采样的 95% 区间为 1.15–2.82 例。比如 FVDM-Lane 切出任务从 2.0 升至 18.8，COptiDICE 匝道合流则从 15.4 降至 11.2。这些数值只评价候选排序，实际付费查询的命中数见图 5 和 S1。[370 条配对记录](../results/manifold_transfer/figure_data/feedback_evidence.json) · [逐任务均值及配对区间](../results/manifold_transfer/figure_data/feedback_transfer_data.json)

[补图 S3　四域自然驾驶执行图](supplementary/naturalistic_simulator_executions.png) 将 highD、exiD、inD 与 rounD 各一项原生碰撞帧、同帧俯视图与相同任务的召回曲线并排展示。区别于 S1 的累计命中数，此图的纵轴为累计命中数除以该任务全池碰撞数。[案例数据](../results/manifold_transfer/figure_data/naturalistic_simulator_executions_data.json)

## 场景回放

主基准按“平台 / 场景 / ADS.gif”存放。MetaDrive 另有六个自然驾驶场景，按数据域与功能场景存放在 [naturalistic_gmm/](scene_replays/metadrive/naturalistic_gmm/)。代表案例直接引用任务文件，每段只保留一份。图件的 [数据与审校记录](../results/manifold_transfer/figure_data/) 由 [绘图脚本](../experiments/plotting/README.md) 同步生成。
