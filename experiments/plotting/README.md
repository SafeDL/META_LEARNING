# 论文图件与场景回放

论文写作期间优先复用现有图件。新绘、重绘、修改或生成预览图前，须说明用途和改动范围并取得用户批准。更改排版或替换原图须另获授权。详见[项目不变量](../../docs/INVARIANTS.md)。

脚本生成的论文静态图统一为 183 mm 双栏宽、`300 dpi PNG`（严禁导出 PDF/SVG，严禁横向误差棒森林图与表格型大矩阵色块图）。定量、框架、风险迁移与自然驾驶图读取 `results/manifold_transfer/` 与 `natural_dataset/`，绘图源数据、审校记录、回放索引及 MetaDrive 原生视图数组（NPZ）保存在 [figure_data/](../../results/manifold_transfer/figure_data/)。成品 PNG 和 GIF 位于仓库顶层的 [figures/](../../figures/README.md)。场景回放仅读取封存轨迹与锁定地图几何，零物理步进。 [PNG 导出](export.py) · [正式图件](../../figures/manuscript/) · [回放目录](../../figures/scene_replays/README.md)

[图 2](../../figures/methods/shared_risk_representation.png) 与[图 3](../../figures/methods/binary_feedback_loop.png) 为作者提供的方法示意图。两图与当前中文稿嵌入的 600 dpi 原件一致。批量绘图不改写这两张原图。图 1 的脚本版与稿内版高度不同，沿用稿内版校稿。

| 入口 | 输出或用途 |
|---|---|
| `python -B -m experiments.plotting.manuscript` | 按正文顺序生成图 1 和图 4–13，并生成补图 S1、S2。源数据和审校记录写入 `results/manifold_transfer/figure_data/`。 |
| `python -B -m experiments.plotting.manuscript.closed_loop_evaluation_tasks` | [双平台环境与任务分布](manuscript/closed_loop_evaluation_tasks.py) 读取封存的 HighwayEnv 轨迹及[四组 MetaDrive 原生视图](../../results/manifold_transfer/figure_data/metadrive_contact_views.npz)与回放索引。[数据核对](manuscript/evaluation_tasks.py) 按 74 项准入任务汇总全池真值，并与五个种子的评估记录核对。仅生成静图、源数据与审校记录。 |
| `python -B -m experiments.plotting.manuscript.discovery_traces` | [逐次碰撞反馈核验](manuscript/discovery_traces.py) 使用本地回执、真值和累计序列重建 [2,220 条轨迹](../../results/manifold_transfer/figure_data/discovery_traces.json)。如本地缺少独立重放回执，可加 `--replay-missing`，只补齐 HyperBO、ATSLG 和 HighwayEnv 严格无历史方法缺少的运行。 |
| `python -B -m experiments.plotting.manuscript.discovery_data` | [按目标 ADS 整块等权汇总](manuscript/discovery_data.py)，输出[逐步召回率、命中数、配对增益和等时结果](../../results/manifold_transfer/figure_data/discovery_statistics.json)及[关键预算读数](../../results/manifold_transfer/figure_data/discovery_checkpoints.csv)。仅依赖已核验的轨迹和正式汇总，无需重放。 |
| `python -B -m experiments.plotting.manuscript.discovery_performance` | 单独绘制 [Fig. 5 有限预算下的碰撞发现效率](../../figures/manuscript/discovery_and_efficiency.png)。两平台分别显示累计召回率和关键预算的碰撞数，下排显示全量与预算稀疏任务的 AURC 增益和共同时间窗内的命中差。 |
| `python -B -m experiments.plotting.manuscript.transfer_snapshots` | [重放单个切入案例](manuscript/transfer_snapshots.py)，需本地历史档案、冻结模型、原始回执与真值库。核对前 100 次选择、预测、采集分数、门控权重及第 21 次查询前的 1,980 个候选概率，导出[四个阶段的逐例快照](../../results/manifold_transfer/figure_data/linear_mpc_transfer_snapshots.json)。 |
| `python -B -m experiments.plotting.manuscript.transfer_surfaces` | [Fig. 6 历史风险迁移与序贯碰撞发现](../../figures/manuscript/parameter_space_transfer_grid.png) 直接读取四个阶段的概率快照，无需重新训练或启动仿真。b、c 使用同一正投影和 0–100% 概率轴。每个台阶对应一个 3 m × 2 m/s 分箱，保留原始均值，不做平滑。第 21 个用例的星号仅用于事后对照。 |
| [图 7 策略换权](manuscript/discovery_regression.py) | 仅评估端按用例编号比较 PPO 的 R0 与 R1。两平台均使用全部 18 项真实换权任务，按策略谱系汇总残留、新增及达到 90% 召回的查询数。 |
| [图 8 共享表征与分源先验](manuscript/ablations_mismatch.py) | 读取双平台主结果、离线 RSS 消融和同骨架干预。前 20 次查询后，在平台 A、B 分别固定留出 1,800、1,100 例。全量移除离线 RSS 的 Top20 按 370 行封存记录调用原配对统计函数复算。五组条件下的两个 AURC 差值分别以原始特征残差、仅保留嵌入为对照，不能相加。 |
| `python -B -m experiments.plotting.manuscript.acquisition_case` | [图 9 查询证据](manuscript/acquisition_case.py) 在冻结的 Decision-Transformer 切入任务上单独重放三种对照，与本文方法原回执核对共同前缀，验证 200 次查询、AURC 与簇召回。[图 9](manuscript/acquisition.py) 的探索奖励由实际入选用例的 score 减 center 得到。 |
| [图 10 动态门控](manuscript/ablations_mismatch.py) | 逐查询配对 18 项学习型任务的全源与单源分支权重。按任务比较 4 种门控相对严格无历史方法的负迁移次数，区分三组分母。图中源数为端到端错配压测的名义值。 |
| `python -B -m experiments.plotting.manuscript.naturalistic_evidence` | [重建图 11、12 的数据](manuscript/naturalistic_evidence.py)。需要本地 highD 缓存、exiD 录像轨迹与原始查询账本。日常绘图读取已导出的分箱计数和曲线。 |
| [图 11 场景分布](manuscript/naturalistic_overview.py) | highD 切入宽域样本取标准基准 wide 评估池，exiD 合流取平台 B 匝道宽域目标池。切入维度反变换至录像单位。两场景横、纵分箱分别为 1 m × 0.4 m/s 和 1 m × 0.16 s。留出验证使用合流、交叉口和无保护左转的 21 项配对任务。 |
| [图 12 自然驾驶结果](manuscript/naturalistic_robustness.py) | 分开读取 48 项固定留出 NLL、5 次前缀的 100 条轨迹、20 次前缀的六场景发现及 42 项和 20 项的整块配对区间。 |
| [图 13 标签噪声与冗余特征](manuscript/naturalistic_robustness.py) | 43 项任务各自平均 5 个配对种子，在无噪和边界翻转条件下逐项连接。侧面密度使用高斯核与 Scott 带宽，绘制至样本极值。菱形按 17 套 ADS 等权，三种扰动分别减自身无噪结果。梯度范围使用四个场景的最小值和最大值，其他区间按 ADS 整块配对计算。 |
| `cache\metadrive_agents\runtime\Scripts\python.exe -B -m experiments.plotting.manuscript.metadrive_replays` | 使用锁定的 `MetaDrive 0.4.3 + Panda3D 1.10.13` 零步进重建 26 项平台 B 任务和 1 个环岛案例的 GIF、图 4 的四组原生视图及索引 `metadrive_replay_catalog.json`。整批重建还需恢复环岛筛查案例 105 的原始轨迹，详见[回放说明](../../figures/scene_replays/README.md#metadrive-回放生成命令)。 |
| `python -B -m experiments.plotting.manuscript.highway_replays` | 从四个主基准案例生成 20 Hz 双视角 GIF。 |
| `cache\metadrive_agents\runtime\Scripts\python.exe -B -m experiments.plotting.manuscript.naturalistic_gmm_replays` | 六段四域回放、[自然驾驶执行图](../../figures/supplementary/naturalistic_simulator_executions.png)和索引。运行环境见 [回放说明](../../figures/scene_replays/README.md)。 |
| `python -B -m experiments.plotting.manuscript.case_discovery` | [补图 S1](../../figures/supplementary/case_discovery.png) 将图 4 的八个案例与图 5 的逐步序列按平台、场景、ADS 和种子 11 配对。逐项核对原回执摘要、用例编号及碰撞反馈。回执中的 hits 是本次查询前的读数，星号位于命中后的台阶。 |
| `python -B -m experiments.plotting.manuscript.feedback_evidence` | [复算补图 S2](manuscript/feedback_evidence.py)。每个场景对其共同目标候选池调用冻结模型，仅输入候选特征、历史档案和初始门控。20 次反馈后的概率直接取原回执的第 21 次查询前快照。核对第 1、21 次预测以及全部 370 条正式 NLL、Brier 和 Top20。同步导出综合轮廓诊断所用七种方法未经截断的 74 项任务均值。 |
| `python -B -m experiments.plotting.manuscript.feedback_transfer` | [补图 S2](../../figures/supplementary/feedback_transfer.png) 读取固定留出集的[逐种子记录](../../results/manifold_transfer/figure_data/feedback_evidence.json)。HighwayEnv 每次留出 1,800 例，MetaDrive 留出 1,100 例。随机期望等于 20 乘以该留出集的碰撞比例。半提琴以 Scott 带宽估计任务均值的密度，仅绘制到样本极值。区间按 ADS 整块配对自助重采样 10,000 次，种子 202。 |
| `python -B -m experiments.plotting.manuscript.rich_profiles` | 单独绘制分布与雷达诊断图。图中 NLL 分布截断到 0.86，仅用于诊断，不随正文批量导出。 |
| [export.py](export.py) · [style.py](style.py) · [animation.py](animation.py) | 共享 `Matplotlib Agg` 导出、对齐与文本碰撞检查、双栏排版样式及 GIF 编码工具。 |

### 切入案例的预测与投影

重放保留原 200 次预算下的采集策略，隔离进程只通过账本依次读取前 100 次二值反馈。每个阶段都在同一批 2,000 个候选上求预测概率，其中已测用例仅用于投影。评估端在隔离进程结束后核对全池标签和 GP50 点位。首轮预测排序前 200 个用例包含 138 个碰撞，属于事后排序检查。实际前 100 次测试中本文方法命中 78 例。

每格宽 3 m、高 2 m/s，相对速度、切入时长和方向按格内实际用例分布汇总。a 和 f 对碰撞标签取均值，b–e 对逐例预测概率取均值。白格表示没有观测。重合点只在格内错开。第 21 个用例的标注是该用例的预测概率。d 和 e 的底图分别为第 50 和 100 次反馈后的后验，点色表示实际选例顺序。f 按完整候选编号匹配第 21–100 次查询，GP50 点位沿用独立回放文件，旧文件中的 b 是原图的面板编号。

### 有限预算碰撞发现数据

每条轨迹的 `collisions` 按查询顺序记录 0 或 1。1,060 条来自原始回执，920 条来自隔离重放，另有 240 条 HighwayEnv 的 Standardized Pooled GP 轨迹来自封存累计命中数的一阶差分。重放记录另存查询索引。核验时逐次比对可用账本、全池真值和前 20 次共同随机测试，并检查全部轨迹的第 100 次与终点命中数、召回阈值、AUC、AURC 和五档原始完成次数下的命中数。

各任务先取五种子均值，各 ADS 在准入场景内等权，最后按 ADS 等权。召回率分母是本任务的全池碰撞数，AURC 从第 21 次算至对应平台预算上限。CSV 的命中差按本文方法减对照计算，区间采用配对 ADS 整块自助法（10,000 次，种子 202）。双平台共同比较仅到第 180 次。等时分析始终使用原实验的共同时间窗。
