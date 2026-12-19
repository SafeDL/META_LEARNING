# 双平台低碰撞率实验

[先导登记](../../results/low_rate/registration.json)只覆盖盲筛体检，确认场景和正式评估各自登记。下列命令记录原实验流程。重新生成登记需要与原摘要一致的 `docs/paper_revision_consensus.md`。已封存的任务范围、门控与账本摘要见[完成清单](../../results/low_rate/completion.json)。

## 运行环境

在仓库根目录用 PowerShell 设置本地运行环境。依赖使用项目固定的 HighwayEnv 和 MetaDrive 安装。下列命令只适用于本研究目录。

```powershell
$env:PYTHONPATH = 'cache/metadrive_agents/metadrive;cache/metadrive_agents/OSRL;cache/metadrive_agents/physics_runtime;cache/highway_agents/dependencies'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$python = 'cache/metadrive_agents/runtime/Scripts/python.exe'
& $python -B -m pytest -q tests/experiments/test_low_rate.py tests/experiments/test_low_rate_md.py tests/experiments/test_low_rate_planners.py tests/experiments/test_rank_prior.py
& $python -B -m experiments.low_rate.design
& $python -B -m experiments.low_rate.highway_qualification
& $python -B -m experiments.low_rate.md_cold
& $python -B -m experiments.low_rate.planner_checks
```

新登记包含两个先导、两个备选、各方向调整坐标和 PCG64 种子。所有字段由后缀标明物理单位。两个平台按 0.01 单位的整数刻度抽样，依次轮换左右车道或三种路线。HighwayEnv 用保险杠间隙。MetaDrive 将到达时差转换为米并按厘米取整。每个场景每档每个控制器共享 200 个坐标。任何已查看开发点、体检点、预留档和物理等价点均排除在以后正式库之外。

## 体检

```powershell
& $python -B -m experiments.low_rate.screen_sequence highway --workers 16
& $python -B -m experiments.low_rate.screen_sequence metadrive --workers 8
```

每个平台只运行一个调度器。已完成的档位先复核登记和原生文件摘要，按 gate.json 的 next_step 进入下一档。中断时先查进程和错误日志，确认对应任务终止，再按原始场景和档位用 highway_screen 或 md_screen 的 --scene、--level 与 --workers 续采，最后重新运行调度器。若报告 diagnose，先排查物理问题。备选耗尽后须盲登记同类候选。未通过验收的控制器不能加入名单。[新增规划器验收](../../results/low_rate/qualification/planners/)为两平台独立考核，两个规划器都通过了复验，只从新登记的候选开始加入。

- [HighwayEnv 验收](../../results/low_rate/qualification/highway/)采用五项独立驾驶课程。每例保存 20 Hz 原生轨迹和 5 Hz 决策，按 ego.crashed 计分。
- [MetaDrive 开发诊断](../../results/low_rate/qualification/metadrive/lifecycle/)发现相同初态下热复用 Bullet 世界会改变轨迹。原始 md_qualification 回执仅供诊断。[隔离验证](../../results/low_rate/qualification/metadrive/isolated/)采用每例重建环境、同一车辆角色顺序和两套互斥开发点中的第二套。物理步长为 0.02 s，轨迹、碰撞时间和接触对象集合按 0.1 s 环境步记录，使用全轨迹 RSS。多车接触保留同一环境步内全部自车对方，单列背景互撞。IPPO 未通过制动测试，禁用来源对调。
- [体检输出](../../results/low_rate/screen/)按场景和档位保存 registration.json、native/、trials.json.gz、resources.json 与 gate.json。退出原因由物理有效性、历史并集及合格目标数决定。体检不运行任何选例器。

前置相邻车场景触发 SAC 非碰撞越界检查。[四条件复现](../../results/low_rate/screen/ramp_with_leading_passer/base/diagnosis/review.json)以原有 89 次越界为条件，不能据此估计全域越界率。重放原生实线判定后保留失败场景，按历史并集依次核查两档。后续分层候选按新登记调整同步到达、超车及延迟到达的采样比例，固定使用从后方接近的相邻车。

```powershell
& $python -B -m experiments.low_rate.ramp_review
foreach ($level in 'open','open_more') {
    & $python -B -m experiments.low_rate.md_screen --scene ramp_with_leading_passer --level $level
    & $python -B -m experiments.low_rate.screen_gate ramp_with_leading_passer $level
}
& $python -B -m experiments.low_rate.ramp_replacement
```

## MD-S1 先导建库

[分层匝道体检](../../results/low_rate/screen/stratified_ramp/ramp_arrival_strata/base/gate.json)的历史并集为 41/200。全部四个低率核心目标进入[先导登记](../../results/low_rate/pilot/ramp_arrival_strata/registration.json)。同步到达、超车、延迟到达三层分别占 18%、6%、76%。同一采样器用于 800 个历史点和另外 1,200 个目标点。三条路径按类别编码，其他六个物理量按预登记域缩放。历史与目标均使用独立环境，原生文件按 split、ADS 和公共索引定位。

```powershell
& $python -B -m experiments.low_rate.ramp_bank --workers 10
& $python -B -m experiments.low_rate.ramp_models
```

建库程序按历史、目标顺序执行，每个分库独立核验。只有历史核验成功后才能开始离线训练。两种模型分别保存核参数、逐点先验、时间和内存回执。若实测非零低率目标不足三项，先按相同质量条件追加独立批次。原有四项目标继续保留，先导不计入独立确认结果。

## 先导对照与独立计分

在历史分库核验后执行图模型训练。CPU 和 CUDA 评估在原生分库和联合模型齐备后即可分别启动。图对照在其风险网络完整训练后启动。每组仅运行一个调度器，恢复前先核实原进程已经退出。

```powershell
& $python -B -m pytest -q tests/experiments/test_low_rate_matrix.py tests/experiments/test_merge_strata.py
& $python -B -m experiments.low_rate.ramp_controls
& $python -B -m experiments.low_rate.ramp_matrix cpu --workers 10
& $python -B -m experiments.low_rate.ramp_matrix cuda --workers 1
& $python -B -m experiments.low_rate.ramp_matrix graph --workers 3
```

[评估登记](../../results/low_rate/pilot/ramp_arrival_strata/evaluation/registration.json)规定四个目标各五种子，13 个主动发现方法与 12 个固定预测方法，共 500 份账本。随机排序只评发现。固定预测和主动发现独立计费。严格无史分支不接收历史尺度或训练模型。GP50 采用相同的原始核初始化及原有历史 RSS 标准化。仅在线使用 RSS 的分支保留纯碰撞历史块，在线启用双通道，使用零中心和单位尺度。ScenarioFuzz 只用公开的三车路线与参数构图，训练按历史坐标分组留出，主动执行后可用已付费的安全行驶质量分数。

[体检与训练链分析](../../results/low_rate/audit/drivers/summary.md)包括两个完整 HighwayEnv 体检档的动作回放和 MetaDrive 历史源交集。新增的 HighwayEnv 候选先冻结 [分层域](../../results/low_rate/screen/merge_strata/registration.json)。只有原候选和备选都失败并完成必要的物理诊断，才允许启动补充体检。

```powershell
& $python -B -m experiments.low_rate.driver_audit
& $python -B -m experiments.low_rate.action_review
& $python -B -m experiments.low_rate.pilot_coverage metadrive
& $python -B -m experiments.plotting.driver_review
& $python -B -m experiments.low_rate.merge_screen --register-only
& $python -B -m experiments.low_rate.merge_follow --workers 16
& $python -B -m experiments.low_rate.merge_models --workers 4
& $python -B -m experiments.low_rate.merge_matrix graph --workers 3
& $python -B -m experiments.low_rate.merge_matrix cpu --workers 10
& $python -B -m experiments.low_rate.merge_matrix cuda --workers 1
```

merge_follow 等待初始体检全部结束后按准入结果继续，必要时启动补充体检。若原备选存在背景碰撞，逐案核对碰撞身份和原生轨迹，并把未涉及自车的前车与并线车互撞证据写入该档的 physical_review.json。其余物理异常需单独诊断。先导建库时全部已查看坐标和预留体检坐标均排除。HighwayEnv 图模型可在历史分库核验和历史安全列提取完成后开始，两个平台的合池对照只占用一张卡，依次运行。

## 存量证据与开发

```powershell
& $python -B -m experiments.low_rate.regression_audit
& $python -B -m experiments.low_rate.cohort_audit
& $python -B -m experiments.low_rate.evidence
& $python -B -m experiments.low_rate.w1_audit
& $python -B -m experiments.low_rate.w1_joint --workers 3
& $python -B -m experiments.low_rate.rank_development
& $python -B -m experiments.low_rate.rank_active
& $python -B -m experiments.low_rate.history_factorial --workers 6
& $python -B -m experiments.low_rate.development_results w1
& $python -B -m experiments.low_rate.development_results factorial
& $python -B -m experiments.plotting.low_rate_regression
```

前三条命令在新目录生成[审计结果](../../results/low_rate/audit/summary.md)。固定套件按登记校验权重、历史来源、模型、账本及共同前缀，复算 Q90、实际查询次数、500 次召回与 AUC、前 100 次新增命中。双平台主表按原生标签、目标库、账本和回执逐项核验。旧 U2 计时裁决保留。两条 rank 命令只读取 W1 的历史响应，用四次留一来源和双向坐标划分进行固定预测与独立主动轨迹验证，独立于新场景的物理筛选。

[W1 复算](../../results/low_rate/audit/w1/review.json)中的 passed 直接继承旧准入决定。旧修订矩阵的 1,680 份回执复算误差为零。旧文档在归档包内按原始字节比对。旧 sealed_hrt_jf 使用 adaptive_transfer 的空间先验和局部切换，不能充当统一主臂的结果。[单独登记](../../results/low_rate/development/w1_joint/registration.json)的开发对照沿用原 W1 坐标、原生反馈与预算，重新从四源历史拟合统一 HRT-JF，并比较严格无史、GP50 和去掉来源分量但保留已训练表征的配置。六个目标均已用于开发。

[真实换权配对图](../../figures/low_rate/fixed_suite.png)展示 HRT-JF 减各对照的差值。每条竖线标记各策略均值的实际范围。外部方法按 18 项和 3 个策略配对，内部对照按 16 项与 2 个策略配对。图件复算输入及图像摘要见[审校数据](../../results/low_rate/figures/fixed_suite.json)。

[共识与分歧模型](../../testing_methods/history_transfer/rank_prior.py)供开发验证。输入为冻结公开坐标及分来源的全池概率，严格无史配置拒绝历史输入。固定物理核只通过付费数据条件更新。等方差退化和无史旁路见单元测试，尚未取得独立发现成绩。

双平台[历史留一实验](../../results/low_rate/development/history_factorial/registration.json)只读取 W1 与 MD-S1 的历史库。每平台 4 个来源各留一，400 点拟合，其余 400 点评估，交换两折后重复。每折和种子有三条固定序列账本，分别限制为无史、只返回碰撞、返回联合反馈。另有 13 条主动轨迹，各付费 180 次。合计 1,280 份回执。早期 W1 开发脚本向纯碰撞模型返回了未使用的 RSS，当前登记重新执行并检查选例顺序。无适配的平均秩只计排序指标。

## 先导结果复核

在完成一个平台的 CPU 组和覆盖复核后执行。将 metadrive 替换为 highway 可复核另一平台。末条完整计分命令要求三组全部完成。专用 MetaDrive 回放只读取已存原生位姿。

```powershell
& $python -B -m experiments.low_rate.pilot_results metadrive --cpu-only
& $python -B -m experiments.low_rate.pilot_roles metadrive
& $python -B -m experiments.low_rate.score_ablation metadrive --workers 4
& $python -B -m experiments.low_rate.source_ablation metadrive --workers 5
& $python -B -m experiments.low_rate.branch_review metadrive
& $python -B -m experiments.low_rate.branch_review w1
& $python -B -m experiments.plotting.low_rate_pilot metadrive
& $python -B -m experiments.plotting.low_rate_replay
& $python -B -m experiments.low_rate.pilot_results metadrive
& $python -B -m experiments.low_rate.resources
```

[CPU 配对统计](../../results/low_rate/pilot/ramp_arrival_strata/evaluation/cpu/paired.json)与[按角色命中](../../results/low_rate/pilot/ramp_arrival_strata/evaluation/cpu/roles.md)只覆盖先导 CPU 组。固定预测按共同序列评估 1,100 个未查询点，逐个核查 HRT-JF 与 Joint greedy 的概率一致性。另行登记的 score_ablation 对同一模型仅将 RSS 分支评分权重设为零，保留在线联合条件更新。此项属于事后机制分析。

[匝道 CPU 结果解读](../../results/low_rate/pilot/ramp_arrival_strata/evaluation/cpu/summary.md)、[W1 开发对照](../../results/low_rate/development/w1_joint/summary.md)与[历史留一分析](../../results/low_rate/development/history_factorial/summary.md)分开报告。source_ablation 去掉来源分量，保留联合模型的历史训练。branch_review 逐步读取成对账本，核查权重、排序重合和选例交集。

HW-S2 的 [PPO 与 DQN 同坐标分析](../../results/low_rate/audit/drivers/highway_merge/registration.json)在目标库采集前登记。以下三步分别对应建库登记之后、目标库覆盖合格之后和 CPU 全组通过之后。

```powershell
& $python -B -m experiments.low_rate.lineage_impact register
& $python -B -m experiments.low_rate.lineage_impact native
& $python -B -m experiments.low_rate.lineage_impact summarize
& $python -B -m experiments.low_rate.branch_review highway
& $python -B -m experiments.low_rate.strata_review highway_merge
& $python -B -m experiments.low_rate.strata_review ramp_arrival_strata
& $python -B -m experiments.plotting.low_rate_merge_replay
```

[并线 CPU 配对结果](../../results/low_rate/pilot/highway_merge/evaluation/cpu/summary.md)按两对实测换权、碰撞对象和压力层拆分。[同坐标 DQN 回放](../../figures/low_rate/highway/replay.png)取微调后新增碰撞的最小索引，车辆位置取自原生 20 Hz 记录，查询曲线取自[付费账本索引](../../results/low_rate/figures/merge_replay.json)。回放不推进仿真。

branch_review 需要先完成对应平台的 source_ablation。strata_review 仅在评估端复算已通过的组，补齐 GPU 和图模型后重新汇总。[分层分解](../../results/low_rate/pilot/ramp_arrival_strata/evaluation/strata.md)保留实际共同前缀和后续的层次顺序，用前缀后各层剩余碰撞比例计算同层随机抽样的期望命中。该分解受实际反馈轨迹影响，不能视作新方法的对照实验。

[发现与删失](../../figures/low_rate/metadrive/curves.png)、[配对差值](../../figures/low_rate/metadrive/effects.png)、[总命中与支撑外召回](../../figures/low_rate/metadrive/totals.png)、[固定预测](../../figures/low_rate/metadrive/fixed.png)、[组件](../../figures/low_rate/metadrive/components.png)的输入和审校摘要见[先导图件清单](../../results/low_rate/figures/metadrive.json)。区间按 ADS 整块重抽 10,000 次，先导作描述性解读。失效案例[同帧回放](../../figures/low_rate/metadrive/replay.png)使用 MD-S1 的 md_ppo_hist 候选 108，含种子 11 的查询曲线。[原生文件与付费账本](../../results/low_rate/figures/ramp_replay.json)记录五个种子结果。图中菱形标记对应候选的实际查询。该例由事后支撑外遗漏分析选取。

## 六场确认的静态准备

```powershell
& $python -B -m experiments.low_rate.route_checks
& $python -B -m experiments.low_rate.confirmation_design
& $python -B -m experiments.low_rate.confirmation_screen check
& $python -B -m pytest -q (Get-ChildItem tests/experiments/test_low_rate*.py).FullName tests/experiments/test_merge_strata.py tests/experiments/test_rank_prior.py
```

[地图检查](../../results/low_rate/geometry/metadrive.json)核对路线、冲突点、对向和横穿投影。数值域草案为六个主场景及六个备选各生成基础域、两档向外和两档向内坐标。每条路径最多实际采用基础域和两个调整档。上述静态检查既不调用策略也不产生确认体检结果。两个先导完成后统一登记再采集。

将两个平台各自完整配对计分后，按下列顺序执行。体检由各平台独立调度。diagnose 和 replace 都会保留该槽位全部已完成档位，继续其它独立槽位。正式建库前再逐条核对筛选顺序、物理文件和八场任务总数。任一槽位未通过或总数不足则保留原表，补登记后再进入建库。

```powershell
& $python -B -m experiments.low_rate.confirmation_screen register
& $python -B -m experiments.low_rate.reactive_storage --workers 16
& $python -B -m experiments.low_rate.confirmation_screen metadrive --workers 10
& $python -B -m experiments.low_rate.confirmation_bank register
& $python -B -m experiments.low_rate.confirmation_bank highway --workers 16
& $python -B -m experiments.low_rate.confirmation_bank metadrive --workers 10
```

HighwayEnv 体检由 reactive_storage 调用原体检入口。[补充登记](../../results/low_rate/confirmation/reactive_storage.json)只对双切入每帧的反应式跟驰标志在执行结束后转为 Python 布尔值，保留原生动作、碰撞、时钟及原坐标。首次运行在写文件时失败，没有可核验的完成回执。

正式建库前按[原登记](../../results/low_rate/confirmation/registration.json)核查各档位。[补充候选](../../results/low_rate/confirmation/replacements/)以槽位内 ordinal 指定顺序。每个候选包含前序门限摘要、排查依据、物理域、各档坐标和采样种子。按目录名指定 `$name`，运行 `& $python -B -m experiments.low_rate.replacement_screen $name --workers 10`。所有体检按平台分批执行，不运行选择器。原始档与补充档的坐标一并排除出正式库。无信号交叉口基础档的到达时刻核查可用 `& $python -B -m experiments.low_rate.crossing_review two_vehicle_unsignalized_intersection base` 复算，仅在记录中车身中心穿过冲突平面后定义实测到达时刻。

各槽位历史库通过核验后，用 `$slot` 指定登记中的槽位名。prepare 完成后两条历史训练命令可以并行。coverage 在六场原生建库全部完成后统一执行一次。若任一槽位需补充体检，保留原表，先补充再公开成绩。CPU 与 CUDA 组需要完成历史联合模型并登记图模型，graph 组还需图模型训练通过核验。所有场景的 CUDA 任务逐个执行。

```powershell
& $python -B -m experiments.low_rate.confirmation_models $slot prepare --workers 4
& $python -B -m experiments.low_rate.confirmation_models $slot models
& $python -B -m experiments.low_rate.confirmation_models $slot graph
& $python -B -m experiments.low_rate.confirmation_evaluation coverage
& $python -B -m experiments.low_rate.confirmation_shutdown cpu --slot $slot --workers 10
& $python -B -m experiments.low_rate.confirmation_shutdown cuda --slot $slot --workers 1
& $python -B -m experiments.low_rate.confirmation_shutdown graph --slot $slot --workers 3
```

六场三组都完成后执行 `& $python -B -m experiments.low_rate.confirmation_results`。按任务内种子、ADS 内场景和 ADS 等权顺序汇总。确认对比同一平台内配对，两平台合计四个主检验与六个 RSS 效应检验分别做 Holm 校正。零分母的召回不作填补，完整保留绝对命中数。

也可用以下批调度替代上面逐场的模型准备、训练、覆盖核验及三组评估。批调度跳过已有完成记录的组。在 Windows 上，[退出等待登记](../../results/low_rate/confirmation/banks/shutdown.json)将关闭管道后的自然退出等待延长至 120 秒。

```powershell
& $python -B -m experiments.low_rate.confirmation_schedule train
& $python -B -m experiments.low_rate.confirmation_evaluation coverage
& $python -B -m experiments.low_rate.confirmation_schedule evaluate --cpu-workers 14 --graph-workers 3
```

## 复算与交付

在已有回执和上文先导、回放及复测图件的工作区，可直接执行下列命令。无需启动原生采集或训练。仅复核最终清单时运行 completion，读取八场回执并核对图件摘要与分辨率。统计复算需要两平台全部对照到齐。

```powershell
& $python -B -m experiments.low_rate.confirmation_results
& $python -B -m experiments.low_rate.physical_report
& $python -B -m experiments.low_rate.driver_sensitivity
& $python -B -m experiments.low_rate.resources
& $python -B -m experiments.plotting.low_rate_pilot highway
& $python -B -m experiments.plotting.low_rate_pilot metadrive
& $python -B -m experiments.plotting.low_rate_confirmation
& $python -B -m experiments.low_rate.completion
& $python -B -m pytest -q (Get-ChildItem tests/experiments/test_low_rate*.py).FullName tests/experiments/test_merge_strata.py tests/experiments/test_rank_prior.py tests/experiments/test_source_channels.py tests/experiments/test_ds_jrt.py
```

[四项研究问题与证据](../../results/low_rate/summary.md) · [确认、先导及合并敏感性表](../../results/low_rate/confirmation/results.md) · [资源清单](../../results/low_rate/resources.md) · [完成核验](../../results/low_rate/completion.json)
