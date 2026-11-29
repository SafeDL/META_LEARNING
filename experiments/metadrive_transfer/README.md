# MetaDrive 策略接口审计

## 正式补充实验

正式实验使用 4 个历史源和 4 个目标 ADS。场景、权重和参数域来自[配对验收记录](../../results/metadrive_transfer/qualification/paired_interactions.json.gz)与[坐标冻结清单](../../results/metadrive_transfer/scene_design/frozen_coordinates.json)。各阶段依序执行，物理建库可从已审计的 50 回合块恢复。权重与代码钉住的来源在资格记录中。DI-drive 的源码和公开权重由 [适配器](../../controllers/metadrive/macro_dqn.py)登记。

```powershell
$mdPython = 'cache/metadrive_agents/runtime/Scripts/python.exe'
$env:PYTHONPATH = 'cache/metadrive_agents/physics_runtime;cache/metadrive_agents/metadrive;cache/metadrive_agents/stable-baselines3;cache/metadrive_agents/OSRL'
& $mdPython -B -m experiments.metadrive_transfer.prepare_sources --formal-candidates
& $mdPython -B -m experiments.metadrive_transfer.qualification
& $mdPython -B -m experiments.metadrive_transfer.scene_design
& $mdPython -B -m experiments.metadrive_transfer.physical
& $mdPython -B -m experiments.metadrive_transfer.evaluate train
& $mdPython -B -m experiments.metadrive_transfer.evaluate evaluate
& $mdPython -B -m experiments.metadrive_transfer.report
```

三类场景的目标核生成后，可运行 `& $mdPython -B -m experiments.metadrive_transfer.evaluate evaluate-ready`，提前完成随机、仅目标 GP 和汇集历史 GP。完整评估核对这些账本的冻结配置、所用模型及物理库摘要后沿用已完成任务。

正式复算从冻结历史库、共享编码器和公开候选坐标重建各来源的后验，核对选择器实际使用的缓存，并独立重算用于历史风险分区的碰撞概率。

## 联合反馈与局部可信度补充实验

以下命令使用相同的 `$mdPython` 与 `PYTHONPATH`。IDM 采集只追加 3,000 条目标记录，三次纯碰撞训练只读原有历史坐标和车车碰撞标签。可以并行采集和训练，三类拓扑训练使用分别独立的模型目录。评估续跑会核对已完成账本的坐标、物理块、模型和协议身份。

```powershell
& $mdPython -B -m experiments.metadrive_transfer.idm_extension
& $mdPython -B -m experiments.metadrive_transfer.incremental joint
& $mdPython -B -m experiments.metadrive_transfer.collision_only ramp_merge
& $mdPython -B -m experiments.metadrive_transfer.collision_only roundabout_yield
& $mdPython -B -m experiments.metadrive_transfer.collision_only unsignalized_intersection
& $mdPython -B -m experiments.metadrive_transfer.incremental collision
& $mdPython -B -m experiments.metadrive_transfer.incremental_report
& $mdPython -B -m experiments.metadrive_transfer.figures
```

纯碰撞评估在选择器启动前移除非碰撞反馈，历史先验与目标适配共同固定跨输出载荷为零。机制诊断复用冻结的 GP 推断、适配和采集函数，分别切换遗忘、空间局部校正、目标权重保底及不确定性探索。原有 HighwayEnv 方法入口和封存的 MetaDrive 联合反馈模型仍用于原基线。配对复算逐任务检查共同前缀、公开坐标、账本反馈、权重与采集分数，并读取 HighwayEnv 已封存的线性 MPC 记录。

Gate 1 的空路通过线为自车驶过参考冲突点后再行进 5 米。按 ADS × 拓扑核验期间，至少半数配对完成空路通过，所有空路回合在通过线前无越界，且至少半数有车配对有可见交通与有效交互证据。到达通过线后的越界照常记录。Gate 2 以拓扑为单位核验碰撞与非碰撞样本均存在、越界少于半数、背景车在指定路线附近行驶、RSS 独立复算一致。模型端沿用统一的 RSS 响应协议。弯道采集按自车参考线的切向与法向分解车身和速度，远离风险时将归一化裕度上限裁剪为 10。

## 开发核验

默认运行清单含 MetaDrive 官方 PPO 专家、TS2C 行为克隆教师、CoPO 路口策略和 CCPPO 环岛策略。以下命令准备四份冻结权重，检查接口并复核默认路线驾驶。接口命令返回 0 表示接口核验通过。正式研究按 ADS 与功能拓扑组合核验 15 秒窗口内的局部交互和反馈质量。[接口记录](../../results/metadrive_transfer/qualification/retained_interfaces.json) · [实验协议](../../docs/metadrive_experiment_plan.md)

```powershell
$python = 'cache/metadrive_agents/runtime/Scripts/python.exe'
& $python -m experiments.metadrive_transfer.prepare_sources
& $python -m experiments.metadrive_transfer.gate_zero
& $python -m experiments.metadrive_transfer.road_interfaces --full-route
```

执行环境使用 Python 3.10、PyTorch 2.5.0、NumPy 2.2.6、Gymnasium 0.29.1，以及 MetaDrive 发布提交声明的 Panda3D 1.10.13 和 panda3d-gltf 0.13。仿真子进程从缓存中的源码导入 MetaDrive、SB3 和 OSRL。本机的 `physics_runtime` 提供固定的 Panda3D 运行库。MetaDrive 的 `metadrive/assets/version.txt` 须为 0.4.3，当前缓存通过目录链接使用本机已有的同版资源。OSRL 推理使用训练仓库的网络代码，在上述 PyTorch 环境加载作者发布的权重。导入 CDT 作者评测模块所需的日志依赖为 fast-safe-rl 0.1.0、tianshou 0.5.0 和 wandb 0.19.11。

每个回合重新调用 `controllers.metadrive.load_visible_policy(profile_id)` 创建策略实例。观测来自环境原生 LiDAR、路线导航和自车状态。接口回放在固定的 SC 地图、种子 19 下运行，物理步长 0.02 秒，每 5 步决策一次。两个独立进程比较全幕观测和动作摘要。官方 PPO 专家另与上游 NumPy 实现逐步核对送入环境的动作。

## 无交通环岛的俯视回放

运行以下命令可生成[官方 PPO](../../figures/metadrive_transfer/qualification/roundabout_md_ppo_expert.gif)和 [TS2C 的 BC 教师](../../figures/metadrive_transfer/qualification/roundabout_ts2c_bc_teacher.gif)的完整路线 GIF。两段使用相同种子、起终点、固定俯视机位和 10 帧/秒的仿真原速。导出时逐一核对本次闭环的观测与动作摘要、终止事件和两次已存的[全程记录](../../results/metadrive_transfer/qualification/retained_full_route_replays.json)。

```powershell
& cache/metadrive_agents/runtime/Scripts/python -B -m experiments.metadrive_transfer.render_replay
```

## 权重身份与验收口径

[MetaDrive 原生驾驶策略与仿真闭环核验](native_policies.md)给出四份保留权重的到达时间、观测适配和其余权重的筛选原因。如需复算原八份权重的筛选，先运行 `prepare_sources --all-sources`、`verify_candidates` 对应的 Python 模块，再运行 `road_interfaces --all-candidates`，加 `--full-route` 可复算完整路线。

- 来源清单的 `retained` 字段指定默认加载的四份权重。正式交互任务名单按实验协议另行冻结。其余条目保留开发候选与原登记席位的来源证据。PyPI 0.4.3 对应的发布提交为 `b908149e`，相邻的 Git 标签 `MetaDrive-0.4.3` 指向源码内部版本仍为 0.4.2.3 的提交。[来源清单](../../controllers/metadrive/sources.json)
- AIM 的 2,000 万步 PPO 和 TS2C 的 SAC 文件分别是这两个研究的训练教师。两者按历史候选权重进行接口检查。前者有与 AIM 目标共享教师的谱系关系，后者采用 RLlib。两者的正式历史来源资格待定。[AIM](https://github.com/metadriverse/AIM) · [TS2C](https://github.com/metadriverse/TS2C)
- CPQ 与 CDT 使用 OSRL 公开的 `OfflineMetadrive-easysparse-v0`、代价阈值 10、训练种子 0 的最终权重。CDT 全程开发回放使用配置中的首个条件（300、10）和实际发生的奖励、DSRL 代价递推。正式协议对额外反馈输入的准入仍待确定。[OSRL](https://github.com/liuzuxin/OSRL)
- FISOR 作者在回复权重请求时说明未保存检查点。所钉住的 `metadrive_imitation` 分支提供驾驶训练入口。[作者答复](https://github.com/ZhengYinan-AIR/FISOR/issues/7)
- SRL-NBC 的公开模型由策略头给出动作分布，证书头输出用于训练的独立预测。原版驾驶环境另外限制相邻动作变化幅度。计划中所写的“运行时神经障碍证书护栏”需要单独确认。[策略和证书头](https://github.com/jjyyxx/srlnbc/blob/main/srlnbc/models/tf/safety_certificate_fcnet.py)

Gate 0 检查闭环接口。Gate 1 在独立开发坐标上用有车与无车工况核验局部驾驶和交互。Gate 2 核验碰撞标签、终止原因与 RSS 裕度，再冻结正式坐标。默认路线的到达时间和进度用作驾驶行为描述。

## 三类架构与双平台配对回放

在上述固定运行环境中执行以下命令，另需 HighwayEnv 1.9.1。准备命令校验 CDT 权重和训练配置，从 ASAP-RL 作者评估包恢复指定环岛权重。回放命令在独立子进程中执行 16 种控制器与道路组合，每组复核两次并核对整幕摘要。MetaDrive 四条默认路线限时 100 秒。两个平台还各运行两种单车道工况，分别为空路静止起步行驶 60 米、前方 30 米有停驻车辆时驾驶 12 秒。[驾驶结果与适配说明](native_policies.md) · [逐次回放](../../results/metadrive_transfer/qualification/architecture_replays.json)

```powershell
& cache/metadrive_agents/runtime/Scripts/python.exe -B -m experiments.metadrive_transfer.prepare_sources --architectures
& cache/metadrive_agents/runtime/Scripts/python.exe -B -m experiments.metadrive_transfer.architecture_replays
```
