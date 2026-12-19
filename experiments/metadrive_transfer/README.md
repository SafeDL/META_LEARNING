# MetaDrive 策略接口审计

## 正式补充实验

基础库使用 4 个历史来源和 4 个目标 ADS。加入 IDM 后形成三拓扑的历史封存矩阵。当前 HRT-JF 通过弯道与 AIM 教师扩展为 6 个目标、4 种拓扑，共 24 个任务。场景、权重和参数域来自[配对验收记录](../../results/metadrive_transfer/qualification/paired_interactions.json.gz)与[坐标冻结清单](../../results/metadrive_transfer/scene_design/frozen_coordinates.json)。各阶段依序执行，物理建库可从已审计的 50 回合块恢复。权重与代码钉住的来源在资格记录中。DI-drive 的源码和公开权重由 [适配器](../../controllers/metadrive/macro_dqn.py)登记。

```powershell
$mdPython = 'python'
$env:PYTHONPATH = 'cache/metadrive_agents/metadrive;cache/metadrive_agents/OSRL'
& $mdPython -B -m experiments.metadrive_transfer.prepare_sources --formal-candidates
& $mdPython -B -m experiments.metadrive_transfer.qualification
& $mdPython -B -m experiments.metadrive_transfer.scene_design
& $mdPython -B -m experiments.metadrive_transfer.physical
```

冻结模型和五种子配对回放见[双平台配对评估](../evaluation/README.md)。各入口核对候选协议、模型身份与物理库摘要，再复用已完成的任务。

正式复算从冻结历史库、共享编码器和公开候选坐标重建各来源的后验，核对选择器实际使用的缓存，并独立重算用于历史风险分区的碰撞概率。

## 原三拓扑外部对照与封存诊断

单模型协议把 AIM PPO 教师加入原三拓扑。下列入口先核对权重、冻结历史名单和三场景资格配对，在每个拓扑的 24 个开发点上试算，再按原坐标补采每个拓扑的 1,000 个目标执行。准入与资源记录见 [AIM 冻结名单](../../results/unified_ablation/metadrive_extension/scene_design/aim_teacher.json)、[开发试算](../../results/unified_ablation/metadrive_extension/scene_design/aim_development_audit.json)和[正式物理块校验](../../results/unified_ablation/metadrive_extension/physical/aim_audit.json)。

```powershell
& $mdPython -B -m experiments.metadrive_transfer.aim_teacher pilot
& $mdPython -B -m experiments.metadrive_transfer.aim_teacher collect
```

新增目标在五个共同前缀上运行 ScenarioFuzz、GBDT、Random Forest、Source-mean ensemble、Random 和 Static prior。原三拓扑使用封存的分类器与静态先验，弯道使用其阶段一联合核在零反馈时的混合碰撞概率排序。六项均以 100 次查询为预算，输出到 [Stage 2 发现账本目录](../../results/unified_ablation/metadrive_extension/metadrive/paid/discovery)。

```powershell
& $mdPython -B -m experiments.evaluation.metadrive_controls ramp_merge roundabout_yield unsignalized_intersection
& $mdPython -B -m experiments.evaluation.metadrive_controls curve_following --methods scenario_fuzz --workers 2 --train-curve-fuzz
& $mdPython -B -m experiments.evaluation.metadrive_summary
```

弯道 ScenarioFuzz 使用四个历史来源，按坐标分组留出 20% 做验证。训练在 CPU 单线程完成 1,000 轮后保存验证损失最低的权重。已有权重时，入口核对路线图、历史输入与训练配置后复用。最后一条命令从物理库和付费账本复算 1,680 份回放，写出[四拓扑配对结果](../../results/unified_ablation/metadrive_extension/paired_results.md)。

ScenarioFuzz 沿用 HighwayEnv 的训练参数和变异选例逻辑，用固定路网与公开初始状态构图，驾驶质量分数从已付费的 10 Hz 轨迹重算。GBDT 和 Random Forest 使用封存历史与已付费反馈，以模型成员的预测分歧辅助选例。多源平均为每个历史源拟合一个随机森林，平均碰撞概率后以付费响应拟合 L2 正则化逻辑残差。四项对照共用 20 条初始化反馈、100 次查询预算和五个种子。 [对照实现](external_baselines.py) · [封存结果](../../results/metadrive_transfer/README.md)

Gate 1 的空路通过线为自车驶过参考冲突点后再行进 5 米。按 ADS × 拓扑核验期间，至少半数配对完成空路通过，所有空路回合在通过线前无越界，且至少半数有车配对有可见交通与有效交互证据。到达通过线后的越界照常记录。Gate 2 以拓扑为单位核验碰撞与非碰撞样本均存在、越界少于半数、背景车在指定路线附近行驶、RSS 独立复算一致。模型端沿用统一的 RSS 响应协议。弯道采集按自车参考线的切向与法向分解车身和速度，远离风险时将归一化裕度上限裁剪为 10。

## HRT-JF 弯道扩建

`curve_following` 使用原生 `SC` 路网。自车跟随同车道的前车，路线变体分别经过内侧和中间车道。两车的初始纵向位置以各自车道圆弧中点为参照，坐标字段与原三种拓扑一致。冻结的 300 个历史点、1,000 个目标点和 30 个开发点按数值互斥，抽取时排除了原三种拓扑的全部已登记坐标。[弯道路由](../../simulator/metadrive/scenario/adapters/curve.py) · [坐标登记](../../results/unified_ablation/metadrive_extension/curve_following/registration.json)

沿用本页的 MetaDrive 解释器和 `PYTHONPATH`。开发试算使用官方 PPO 的 6 对空路和有车工况。Gate 1 核对每种策略两次独立执行的轨迹摘要，Gate 2 为每种策略检查 24 个独立开发点的越界率、背景车路线和 RSS 复算误差，并要求弯道总体同时包含碰撞与非碰撞。正式采集使用通过资格审查的名单，每 50 回合发布一个块。[开发审计](../../results/unified_ablation/metadrive_extension/curve_following/development_audit.json) · [冻结名单](../../results/unified_ablation/metadrive_extension/curve_following/frozen_coordinates.json)

```powershell
& $mdPython -B -m experiments.metadrive_transfer.curve_collection pilot
& $mdPython -B -m experiments.metadrive_transfer.curve_collection qualification
& $mdPython -B -m experiments.metadrive_transfer.curve_collection formal
```

## 开发核验

默认运行清单含 MetaDrive 官方 PPO 专家、TS2C 行为克隆教师、CoPO 路口策略和 CCPPO 环岛策略。以下命令准备四份冻结权重，检查接口并复核默认路线驾驶。接口命令返回 0 表示接口核验通过。正式研究按 ADS 与功能拓扑组合核验 15 秒窗口内的局部交互和反馈质量。[接口记录](../../results/metadrive_transfer/qualification/retained_interfaces.json) · [配对交互验收记录](../../results/metadrive_transfer/qualification/paired_interactions.json.gz)

```powershell
$python = 'python'
& $python -m experiments.metadrive_transfer.prepare_sources
& $python -m experiments.metadrive_transfer.gate_zero
& $python -m experiments.metadrive_transfer.road_interfaces --full-route
```

执行环境使用 Python 3.10、PyTorch 2.5.0、NumPy 2.2.6、Gymnasium 0.29.1，以及 MetaDrive 发布提交声明的 Panda3D 1.10.13 和 panda3d-gltf 0.13。MetaDrive 与 OSRL 使用来源清单固定的源码，SB3 使用当前 Python 环境中的安装包。在当前 Python 环境安装 Panda3D 依赖。MetaDrive 的 `metadrive/assets/version.txt` 须为 0.4.3。OSRL 推理使用训练仓库的网络代码，在上述 PyTorch 环境加载作者发布的权重。导入 CDT 作者评测模块所需的日志依赖为 fast-safe-rl 0.1.0、tianshou 0.5.0 和 wandb 0.19.11。

每个回合重新调用 `controllers.metadrive.load_visible_policy(profile_id)` 创建策略实例。观测来自环境原生 LiDAR、路线导航和自车状态。接口回放在固定的 SC 地图、种子 19 下运行，物理步长 0.02 秒，每 5 步决策一次。两个独立进程比较全幕观测和动作摘要。官方 PPO 专家另与上游 NumPy 实现逐步核对送入环境的动作。

## 权重身份与验收口径

[MetaDrive 原生驾驶策略与仿真闭环核验](native_policies.md)给出四份保留权重的到达时间、观测适配和其余权重的筛选原因。如需复算原八份权重的筛选，先运行 `prepare_sources --all-sources`、`verify_candidates` 对应的 Python 模块，再运行 `road_interfaces --all-candidates`，加 `--full-route` 可复算完整路线。

- 来源清单的 `retained` 字段指定默认加载的四份权重。正式交互任务名单按实验协议另行冻结。其余条目保留开发候选与原登记席位的来源证据。PyPI 0.4.3 对应的发布提交为 `b908149e`，相邻的 Git 标签 `MetaDrive-0.4.3` 指向源码内部版本仍为 0.4.2.3 的提交。[来源清单](../../controllers/metadrive/sources.json)
- AIM 的 PPO 和 TS2C 的 SAC 文件分别是这两个研究的训练教师。AIM 发布的 `metadrive_ppo_20m_steps.zip` 在 SB3 元数据中记录 `num_timesteps=9600000`、种子 0。两者按历史候选权重进行接口检查。前者有与 AIM 目标共享教师的谱系关系，后者采用 RLlib。正式历史库的四个来源为 MetaDrive PPO、TS2C BC、CoPO 路口策略和 COptiDICE。[冻结名单](../../results/metadrive_transfer/scene_design/frozen_coordinates.json) · [AIM](https://github.com/metadriverse/AIM) · [TS2C](https://github.com/metadriverse/TS2C)
- CPQ 与 CDT 使用 OSRL 公开的 `OfflineMetadrive-easysparse-v0`、代价阈值 10、训练种子 0 的最终权重。CDT 全程开发回放使用配置中的首个条件（300、10）和实际发生的奖励、DSRL 代价递推。CPQ 与 CDT 的记录用于开发核验，正式名单见[冻结场景清单](../../results/metadrive_transfer/scene_design/frozen_coordinates.json)。[OSRL](https://github.com/liuzuxin/OSRL)
- FISOR 作者在回复权重请求时说明未保存检查点。所钉住的 `metadrive_imitation` 分支提供驾驶训练入口。[作者答复](https://github.com/ZhengYinan-AIR/FISOR/issues/7)
- SRL-NBC 的公开模型由策略头给出动作分布，证书头输出用于训练的独立预测。原版驾驶环境另外限制相邻动作变化幅度。正式评估中的护栏目标采用 AIM PPO 与可见状态下的 RSS 规则。[目标名单](../../results/metadrive_transfer/README.md#场景与-ads) · [策略和证书头](https://github.com/jjyyxx/srlnbc/blob/main/srlnbc/models/tf/safety_certificate_fcnet.py)

Gate 0 检查闭环接口。Gate 1 在独立开发坐标上用有车与无车工况核验局部驾驶和交互。Gate 2 核验碰撞标签、终止原因与 RSS 裕度，再冻结正式坐标。默认路线的到达时间和进度用作驾驶行为描述。

## 三类架构与双平台配对回放

在上述固定运行环境中执行以下命令，另需 HighwayEnv 1.9.1。准备命令校验 CDT 权重和训练配置，从 ASAP-RL 作者评估包恢复指定环岛权重。回放命令在独立子进程中执行 16 种控制器与道路组合，每组复核两次并核对整幕摘要。MetaDrive 四条默认路线限时 100 秒。两个平台还各运行两种单车道工况，分别为空路静止起步行驶 60 米、前方 30 米有停驻车辆时驾驶 12 秒。[驾驶结果与适配说明](native_policies.md) · [逐次回放](../../results/metadrive_transfer/qualification/architecture_replays.json)

```powershell
& $mdPython -B -m experiments.metadrive_transfer.prepare_sources --architectures
& $mdPython -B -m experiments.metadrive_transfer.architecture_replays
```
