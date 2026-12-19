# MetaDrive 原生驾驶策略与仿真闭环核验

当前保留 **4 个冻结驾驶策略**。在 MetaDrive 0.4.3、固定种子 19、无背景交通、同一组默认起终点下，每个策略都以自身的同一份权重跑完四图。下表为引擎报告到达终点的时间。每个组合在两个独立进程回放，共 32 次，全部抵达、全程无碰撞和越界，成对回放的观测与动作摘要逐一相同。[有效清单](../../controllers/metadrive/sources.json) · [全程记录](../../results/metadrive_transfer/qualification/retained_full_route_replays.json)

| 保留的 ADS | 算法 | 匝道 SrS | 环岛 O | 路口 SX | 弯道 SC | 权重出处 |
|---|---|---:|---:|---:|---:|---|
| MetaDrive 官方专家 | PPO | 31.7 秒 | 24.4 秒 | 19.5 秒 | 22.7 秒 | 仿真平台自带专家，权重随 Apache-2.0 仓库发布。[权重](https://github.com/metadriverse/metadrive/blob/b908149e422f2e7715207ca1eb81380342de5681/metadrive/examples/ppo_expert/expert_weights.npz) |
| TS2C 项目的行为克隆教师 | BC | 43.6 秒 | 33.3 秒 | 26.5 秒 | 30.7 秒 | 使用作者的行为克隆教师，权重随 MIT 仓库发布。[权重](https://github.com/metadriverse/TS2C/blob/a5b0e3e374439539af8d2788d5f1cbc8ded8af90/egpo_utils/saved_expert/bc_expert.npz) |
| CoPO 路口策略 | CoPO | 29.5 秒 | 22.2 秒 | 18.2 秒 | 21.4 秒 | 作者发布的多智能体路口协调策略。[NeurIPS 2021 论文](https://papers.neurips.cc/paper_files/paper/2021/hash/594ca7adb3277c51a998252e2d4c906e-Abstract.html) · [权重](https://github.com/decisionforce/CoPO/blob/86975e924df9f7d0bee701955228e6855ae3f9ff/copo_code/copo/best_checkpoints/copo_inter.npz) |
| CCPPO 环岛策略 | 集中式评价器 PPO | 22.5 秒 | 20.9 秒 | 14.0 秒 | 16.5 秒 | 同一项目发布的多智能体环岛基线。集中式评价器用于训练，部署时仅调用本车策略网络。[作者基准](https://github.com/decisionforce/CoPO/tree/86975e924df9f7d0bee701955228e6855ae3f9ff/benchmarks/MetaDrive-0.2.5) · [权重](https://github.com/decisionforce/CoPO/blob/86975e924df9f7d0bee701955228e6855ae3f9ff/copo_code/copo/best_checkpoints/ccppo_round.npz) |

CoPO、CCPPO 的冻结权重均随作者 Apache-2.0 仓库发布。当前单自车环境提供 259 维可见观测，其中 240 束雷达量程 50 米。适配器对齐旧版顺序、取最接近训练方向的 72 束并截到 40 米，每束角度差最多 0.5°。CoPO 另接收作者给定的固定平均社会偏好；两个策略都调用作者的确定性推理函数。空路回放没有验证邻车临近时的雷达误差和避碰行为。作者另提供的环岛 CoPO 也跑通四图，与路口 CoPO 归为同一种算法；路口 CCPPO 在本项目环岛第 66 步越界。筛选仅使用无交通默认路线。[作者推理与参数](https://github.com/decisionforce/CoPO/blob/86975e924df9f7d0bee701955228e6855ae3f9ff/copo_code/copo/eval/get_policy_function.py) · [仓库许可](https://github.com/decisionforce/CoPO/blob/86975e924df9f7d0bee701955228e6855ae3f9ff/LICENSE.txt)

此前对 8 份权重的初筛也使用上述地图、种子、起终点和动作接口，每步 0.1 秒，全程诊断上限 1,000 步。8 份中有两份 PPO，分别来自 MetaDrive 官方和 AIM，共 7 种算法；其中四图均到达且无碰撞、无越界的共有 **4 份权重、3 种算法**。AIM 教师因 PPO 重复退出，COptiDICE 全部通过驾驶检查，其外链权重的再分发条款尚未核实。[初筛全程记录](../../results/metadrive_transfer/qualification/full_route_replays.json)

其余四份均未跑通全部默认路线。TS2C 的 SAC 教师在环岛越界，BCQ-Lag 在环岛和弯道越界，BEAR-Lag 在四图均越界，CPQ 在四图均运行到 1,000 步超时。[逐图结果](../../results/metadrive_transfer/qualification/full_route_replays.json)

上述 16 个策略–路线组合在 12 秒内均未到终点，延长观察后全部无碰撞、无越界抵达，最短用时 14.0 秒。正式准入依据 15 秒局部冲突窗口中的场景触发、自车可见信息与响应、原生车车碰撞和轨迹 RSS。[配对交互验收记录](../../results/metadrive_transfer/qualification/paired_interactions.json.gz) · [12 秒记录](../../results/metadrive_transfer/qualification/retained_road_interfaces.json)

## 初筛审计记录（8 份权重）

每个数值是第 120 步或提前终止时的路线进度（%）。四张地图使用 MetaDrive 自带的默认起点和终点，种子固定为 19，无背景交通，决策频率 10 Hz。每份权重在两个独立进程中各跑一遍四张地图，共 64 次。相同权重、相同地图的两次观测与动作摘要全部一致。[逐次结果、终止标志与摘要](../../results/metadrive_transfer/qualification/road_interfaces.json)

| 驾驶权重 | 身份及权重出处 | 匝道 SrS | 环岛 O | 路口 SX | 弯道 SC |
|---|---|---:|---:|---:|---:|
| MetaDrive 官方 PPO expert | TPAMI 2023 模拟器项目内置的 275 维专家。[官方权重](https://github.com/metadriverse/metadrive/blob/b908149e422f2e7715207ca1eb81380342de5681/metadrive/examples/ppo_expert/expert_weights.npz) | 35.5 | 48.1 | 60.5 | 55.4 |
| AIM 项目的 PPO 教师 | ICML 2025 项目随仓库发布的 PPO，检查点元数据记录 9,600,000 步，独立于官方专家。该权重的训练角色是教师。[作者权重](https://github.com/metadriverse/AIM/blob/24c870871aba325dfc7b6d66726a4e5f79935008/aim/experiments/metadrive/metadrive_ppo_20m_steps.zip) | 44.2 | 63.7 | 74.2 | 65.9 |
| TS2C 项目的 SAC 教师 | ICLR 2023 项目的连续动作教师。[作者权重](https://github.com/metadriverse/TS2C/blob/a5b0e3e374439539af8d2788d5f1cbc8ded8af90/egpo_utils/saved_expert/sac_expert.npz) | 38.5 | 60.9 | 65.6 | 65.5 |
| TS2C 项目的行为克隆（BC）教师 | 本轮新增。259 维输入，转向和油门／制动双输出。另在 25 组固定种子观测上逐项对照作者确定性推理函数，输出完全一致。[作者权重](https://github.com/metadriverse/TS2C/blob/a5b0e3e374439539af8d2788d5f1cbc8ded8af90/egpo_utils/saved_expert/bc_expert.npz) · [作者推理代码](https://github.com/metadriverse/TS2C/blob/a5b0e3e374439539af8d2788d5f1cbc8ded8af90/egpo_utils/common.py) | 26.8 | 37.5 | 45.6 | 41.1 |
| CPQ | AAAI 2022 算法，OSRL 团队发布的 MetaDrive 训练权重。[论文](https://ojs.aaai.org/index.php/AAAI/article/view/20855) · [权重](https://drive.google.com/file/d/1HPxZkBYgZ6bujH2MnWs-6TLLK8pypPJf/view) | 1.5 | 2.5 | 2.6 | 2.4 |
| COptiDICE | ICLR 2022 算法，OSRL 团队发布的 MetaDrive 训练权重。[原作者仓库](https://github.com/google-deepmind/constrained_optidice) · [权重](https://drive.google.com/file/d/1TttY8kjrRse5kD4UR07-QeTUid4EcKJf/view) | 20.6 | 35.2 | 35.0 | 31.9 |
| BCQ-Lag | OSRL 在 MetaDrive 上训练的拉格朗日基线。[权重](https://drive.google.com/file/d/1io_NpM9orvHGb2iHfG1NGmlQ6NSjowZb/view) | 22.5 | **31.5，越界** | 38.3 | 35.0 |
| BEAR-Lag | OSRL 在 MetaDrive 上训练的拉格朗日基线。[权重](https://drive.google.com/file/d/1wcdAOS2-eWawFYElsIcupINOMXO3HMeO/view) | 17.0 | 26.6 | 28.9 | 26.1 |

32 个策略与地图组合中有 31 个跑满 120 步。BCQ-Lag 在环岛两次均于第 107 步越界。CPQ 在四图仅推进 1.5%–2.6%。这些空路记录描述基础行驶速度和越界事件。正式任务采用通过配对交互验收的策略。[正式场景与 ADS 名单](../../results/metadrive_transfer/README.md#场景与-ads)

“公开权重”在此表示可取得权重文件和推理实现。官方 PPO 权重随 Apache-2.0 仓库发布，两份 TS2C 教师随 MIT 仓库发布。OSRL 代码采用 Apache-2.0，四份外链权重的单独再分发条款尚未核实。AIM 的固定提交包含 PPO 文件，未找到该提交的许可证文件。[MetaDrive 许可](https://github.com/metadriverse/metadrive/blob/b908149e422f2e7715207ca1eb81380342de5681/LICENSE.txt) · [TS2C 许可](https://github.com/metadriverse/TS2C/blob/a5b0e3e374439539af8d2788d5f1cbc8ded8af90/LICENSE) · [OSRL](https://github.com/liuzuxin/OSRL) · [AIM](https://github.com/metadriverse/AIM/tree/24c870871aba325dfc7b6d66726a4e5f79935008)

## 同为 MetaDrive 模型，接口条件不同

| 模型 | 权重与实测 |
|---|---|
| **CoPO，NeurIPS 2021** | 作者原生路口策略 `copo_inter.npz` 在 0.4.3 的 `MultiAgentIntersectionEnv` 中以一辆自车运行。原生雷达为 72 束、40 米，91 维可见状态经旧版布局映射，附加作者给出的固定平均社会取向后为 92 维。种子 19 的两次回放均跑满 120 步，路线进度 77.4%，未越界。按环境动作范围裁剪了 8 步。当前项目常规接口为 259／275 维。[论文](https://papers.neurips.cc/paper_files/paper/2021/hash/594ca7adb3277c51a998252e2d4c906e-Abstract.html) · [作者权重](https://github.com/decisionforce/CoPO/blob/86975e924df9f7d0bee701955228e6855ae3f9ff/copo_code/copo/best_checkpoints/copo_inter.npz) · [两次回放](../../results/metadrive_transfer/qualification/copo_intersection.json) |
| **DI-drive Macro DQN** | 本轮从官方模型库取得 MetaDrive 策略 `macro_iter_40k.pth.tar`，已在 CPU 加载模型、目标网络与训练状态。输入是五通道俯视图，输出是五种离散驾驶指令，各持续 30 个系统步。此权重用于工程基线，尚未在项目接口回放。SHA-256 为 `865f9cd7eacfc5371aa183768bc4d10b5914c50f2e3867320142a801cfe7f6ef`。[官方模型说明](https://opendilab.github.io/DI-drive/model_zoo/md_macro.html) · [官方权重](https://huggingface.co/OpenDILabCommunity/DI-drive/resolve/main/macro_iter_40k.pth.tar?download=true) |
| **ASAP-RL，RSS 2023** | 作者发布了高速、环岛和路口的 MetaDrive 技能策略。下表采用环岛种子 1、第 70,000 次迭代的评估权重，全程运行物理跟踪适配版。[会议论文](https://roboticsproceedings.org/rss19/p102.html) · [作者权重](https://drive.google.com/file/d/10GXOnn4ti8Dd9T4tUC0Ty-aTZ8LrxkTK/view) |
| **CDT，ICML 2023** | 作者团队发布了 MetaDrive EasySparse 权重。下表使用 OSRL 的完整序列推理循环，并按 DSRL 约定更新已实现的奖励与安全代价。[论文](https://proceedings.mlr.press/v202/liu23m.html) · [权重](https://drive.google.com/file/d/1KaDUVzgLNjboHmKd0LnQEAqJ0zgThG8k/view) |
| **FUSION，IEEE RA-L 2024** | 作者确实在 MetaDrive 上研究自车决策。作者仓库和项目页提供训练／评测代码，公开网盘列出数据和标签。本轮未取得最终驾驶策略权重。[作者仓库](https://github.com/HenryLHH/fusion) · [公开下载目录](https://drive.google.com/drive/folders/10T-i_SlHRkB5FKLCa1BO4rpZgw-9x3AN) |

默认加载保留的四份策略。加 `--all-candidates` 可复算八份权重的原始筛选记录。

```powershell
python -B -m experiments.metadrive_transfer.road_interfaces --full-route
```

## Transformer、分层技能与显式规划的开发回放

每个单元格来自种子 19 在两个独立进程中的复核，物理步长 0.02 秒，默认路线无其他车辆，时限 100 秒。百分比为原生终止记录中的路线进度。同一种子重复衡量可复现性，跨地图成功率仍需多个独立场景种子估计。[逐次结果与轨迹摘要](../../results/metadrive_transfer/qualification/architecture_replays.json)

| 实际部署机制 | 匝道 SrS | 环岛 O | 路口 SX | 弯道 SC |
|---|---|---|---|---|
| CDT，十步历史 Transformer | 超时，38.4% | 超时，20.7% | 超时，65.3% | 超时，50.8% |
| ASAP-RL 环岛技能策略 + 物理跟踪 | 越界，12.2% | 越界，24.9% | 越界，21.6% | 越界，19.3% |
| HighwayEnv 线性 MPC + 路线与执行器适配 | 18.3 秒到达 | 越界，33.0% | 12.1 秒到达 | 越界，67.8%，触发撞路缘标志 |

CDT 选用训练种子 0、代价阈值 10 的最终检查点。以配置中的首对回报与代价条件（300、10）启动，每步更新最近十步可见状态、动作和剩余条件。代价包括已发生事件、自车速度及可见雷达距离的 DSRL 代价项，独立记录物理碰撞标志。原训练配置使用带稀疏交通的 SCS 路段，本表使用项目的四条无交通默认路线。[作者评测循环](https://github.com/liuzuxin/OSRL/blob/03a4586463690566ec8d7830ca4027b46d4ad02f/osrl/algorithms/cdt.py) · [DSRL 训练环境定义](https://github.com/liuzuxin/DSRL/blob/71064f21976f59c8f7139d00f1294963a1558369/dsrl/offline_metadrive/gym_envs.py)

ASAP-RL 的冻结卷积策略接收 200 × 200 × 5 的当前版本俯视栅格，每秒输出横移、航向和目标速度。作者的技能生成器据此产生十个路点。原评测代码逐点设置自车位置和朝向，本项目用纯追踪转向与速度跟踪驱动 Bullet 车辆。观察渲染和底层执行器均随移植而改变，四次越界描述这份环岛权重与当前适配器的组合。[作者的路点执行代码](https://github.com/Letian-Wang/asaprl/blob/0a7b3b41d8bb09f7b670c9e4481970e485c32fec/asaprl/utils/env_utils/agent_policy.py) · [物理跟踪实现](../../controllers/metadrive/skill_transfer.py)

两个平台均由 `create("target_linear_mpc")` 创建同一项目规划器并以 5 Hz 求解。HighwayEnv 使用 20 Hz 车辆运动学，MetaDrive 使用 50 Hz Bullet 物理、沿车道的路线坐标、曲率转向补偿和归一化执行器。配对直道设一条 4 米宽车道，自车静止起步。空路前进 60 米分别用时 6.4 秒和 6.3 秒，均无碰撞、无越界。同车道前方 30 米有停驻车辆时，两平台 60 次决策均看到前车，均在 2.2 秒首次请求制动。12 秒内均无车车碰撞，按 5 Hz 采样的最小纵向车身净距分别为 2.93 米和 2.92 米，末速分别为 0.11 和 0.17 米/秒。该项目规划器有可执行源代码，无训练权重。[规划器](../../controllers/highway/optimization.py) · [MetaDrive 适配器](../../controllers/metadrive/planner_transfer.py) · [配对工况实测](../../results/metadrive_transfer/qualification/architecture_replays.json)
