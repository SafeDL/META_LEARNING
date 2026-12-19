# 已发表驾驶模型与公开权重核验

四条默认路线的初筛通过者包括 MetaDrive 官方 PPO 专家、TS2C 的行为克隆教师、CoPO 路口策略和 CCPPO 环岛基线。后两者在多智能体 MetaDrive 上训练，均作为单车策略完成四图复核。[初筛实测](native_policies.md) · [正式场景与 ADS](../../results/metadrive_transfer/README.md#场景与-ads)

按“论文提出的模型、实际发布的权重、权重能接收的观测”逐项核对。以下三篇期刊论文均取得了作者发布的完整检查点。其中两篇发表于 IEEE TPAMI。三份权重都需要图像，当前 MetaDrive 协议提供的是 259 或 275 维可见状态。下文单列在本项目接口上实际运行过的策略。论文中的性能均由原作者报告。

## 期刊论文和作者权重

| 模型 | 论文中的性能证据 | 下载内容与本地核验 | 接入 MetaDrive 的条件 |
|---|---|---|---|
| **TransFuser**，Chitta 等，IEEE TPAMI 2023（2022 年在线发表） | CARLA Longest6，表 1。三次评测的驾驶分为 **47.30 ± 5.72**，同表 LAV 为 32.74 ± 1.45，专家为 76.91 ± 2.23。 | 从作者发布的四种方法归档中取出 TransFuser 的 `model_seed1_39.pth` 和对应 `args.txt`。CPU 加载得到 2,316 个张量条目，含图像编码器、路径点解码器和输出层。 | 原模型融合前向摄像头与激光雷达点云，预测路径点并用控制器跟踪。当前状态向量无法提供这些输入。[论文表 1](https://www.cvlibs.net/publications/Chitta2022PAMI.pdf) · [代码和评测入口](https://github.com/autonomousvision/transfuser/tree/2022) · [作者权重包](https://s3.eu-central-1.amazonaws.com/avg-projects/transfuser/models_2022.zip) |
| **HPP**，Liu 等，IEEE TPAMI 2025 | nuScenes 规划评测中，作者报告在相同 BEV 感知条件下，相比 UniAD 平均 L2 误差低 **5.9%**。该指标衡量预测轨迹误差。 | 作者的 `epoch_20.pth` 含 3,131 个模型状态条目，可在 CPU 加载。文件内训练配置标明 nuScenes、多摄像头、`use_lidar=False` 和 `PlanningHeadMultiMode`，含自车规划头。 | 该文件对应 nuScenes 视觉规划。论文另有使用特权感知的 CARLA 实验，不能用该实验给这个权重标注闭环成绩。[期刊论文](https://doi.org/10.1109/TPAMI.2025.3526936) · [作者论文与分平台设置](https://arxiv.org/html/2402.02426) · [作者权重](https://entuedu-my.sharepoint.com/:u:/g/personal/haochen002_e_ntu_edu_sg/EYc77N5AYNlAmBcOvY0HKD8BrmBIAFZF2RDNh1uhjVY1sw?e=xcuhv3&download=1) |
| **PolarPoint-BEV / XPlan-N**，Feng 与 Sun，IEEE Transactions on Intelligent Vehicles 2024 | 表 V 的 CARLA Town02、Town05 闭环评测中，XPlan-N 驾驶分为 **60.41 ± 3.31**，TCP 为 53.10 ± 2.18。XPlan-N 的路线完成率为 **92.62 ± 0.96%**。 | 从归档选取最终 `XPlan-N.ckpt`。作者网络严格匹配全部 298 个状态条目。在 CPU 上输入一张合成的 900 × 256 RGB 图和一组导航量，得到 4 个二维路径点，控制头输出有限的转向、油门和制动值。 | 需要前视 RGB、自车速度、局部导航目标和高层指令。单次网络推理已验证，尚无项目内闭环驾驶成绩。[期刊论文](https://doi.org/10.1109/TIV.2024.3361093) · [代码](https://github.com/lab-sun/PolarPoint-BEV) · [作者权重](https://drive.google.com/file/d/1jKBGd5nwtHNjDoT114CoiO1lSBj6tds9/view) |

两篇 CARLA 论文的路线、交通设置和对照组不同，表内数字只用于各自论文中的比较。TransFuser 归档含多个种子，表 1 给出论文方法的统计量。上述核验确认权重公开可下载。TransFuser 和 PolarPoint-BEV 仓库标注 MIT；本次未核实三个外部权重下载包各自独立的再分发许可。[TransFuser 仓库](https://github.com/autonomousvision/transfuser) · [PolarPoint-BEV 仓库](https://github.com/lab-sun/PolarPoint-BEV) · [HPP 仓库](https://github.com/georgeliu233/HPP)

| 核验的检查点 | 字节数 | SHA-256 |
|---|---:|---|
| TransFuser `model_seed1_39.pth` | 673,362,276 | `71520f0f6d89ff0d31e9a5fb9c74e9614d7ff994800f81b572f81c4133d25e20` |
| HPP `epoch_20.pth` | 1,268,154,852 | `b6049c301e6beb7469b5d24166e9842f31f41105410b3a39c09a26a9ed15b3b6` |
| XPlan-N `XPlan-N.ckpt` | 331,095,293 | `752ff93d40edb3ee39389d626374a912e37323ca7f569937444faff8b114f556` |

## 与当前 MetaDrive 实验直接相关的权重

| 模型 | 发表出处及权重身份 | 本地核验 |
|---|---|---|
| **MetaDrive 官方 PPO expert** | IEEE TPAMI 2023 的模拟器配套专家。论文贡献是仿真平台，仓库随代码提供专家权重。[期刊论文](https://doi.org/10.1109/TPAMI.2022.3190471) · [官方权重](https://github.com/metadriverse/metadrive/blob/b908149e422f2e7715207ca1eb81380342de5681/metadrive/examples/ppo_expert/expert_weights.npz) | 275 维输入，两个独立进程各运行 120 步，送入环境的动作与官方确定性实现逐步一致。 |
| **COptiDICE** | 原算法发表于 ICLR 2022。MetaDrive 权重由 OSRL 基准团队训练和发布。[原作者说明](https://github.com/google-deepmind/constrained_optidice) · [MetaDrive 权重](https://drive.google.com/file/d/1TttY8kjrRse5kD4UR07-QeTUid4EcKJf/view) | 259 维输入，严格加载完整模型，两次各 120 步的观测与动作摘要相同。 |
| **CPQ** | 原算法发表于 **AAAI 2022**。MetaDrive 权重由 OSRL 基准团队训练和发布。[会议论文](https://ojs.aaai.org/index.php/AAAI/article/view/20855) · [MetaDrive 权重](https://drive.google.com/file/d/1HPxZkBYgZ6bujH2MnWs-6TLLK8pypPJf/view) | 259 维输入，两次各 120 步回放一致，已有原队列的接口记录。 |
| **BCQ-Lag、BEAR-Lag** | OSRL / DSRL 基准实现的两个拉格朗日基线。基准论文发表于 2024 年 Journal of Data-centric Machine Learning Research。不能将这两个变体分别登记为两篇提出新驾驶模型的顶刊论文。[基准论文](https://data.mlr.press/assets/pdf/v01-12.pdf) · [BCQ-Lag 权重](https://drive.google.com/file/d/1io_NpM9orvHGb2iHfG1NGmlQ6NSjowZb/view) · [BEAR-Lag 权重](https://drive.google.com/file/d/1wcdAOS2-eWawFYElsIcupINOMXO3HMeO/view) | 均严格加载完整模型，并完成两次各 120 步的回放。 |
| **CDT** | ICML 2023，作者团队发布对应 MetaDrive 权重。[会议论文](https://proceedings.mlr.press/v202/liu23m.html) · [权重](https://drive.google.com/file/d/1KaDUVzgLNjboHmKd0LnQEAqJ0zgThG8k/view) | 作者的完整序列评测循环已在当前四图运行，各图在 100 秒时超时，终点进度 20.7%–65.3%。[闭环记录](../../results/metadrive_transfer/qualification/architecture_replays.json) |
| **CoPO 与项目基线** | NeurIPS 2021。作者仓库内有 CoPO、IPPO、CCPPO 和 CL 在五种交通环境训练的 20 份权重。[会议论文](https://papers.neurips.cc/paper_files/paper/2021/hash/594ca7adb3277c51a998252e2d4c906e-Abstract.html) · [固定提交权重](https://github.com/decisionforce/CoPO/tree/86975e924df9f7d0bee701955228e6855ae3f9ff/copo_code/copo/best_checkpoints) | 20 份权重均已前向检查。路口 CoPO 接收 92 维输入（含固定社会取向），环岛 CCPPO 接收 91 维可见状态。两者均已在本项目单自车四图独立回放至终点。[全程记录](../../results/metadrive_transfer/qualification/retained_full_route_replays.json) |
| **ASAP-RL** | RSS 2023。作者另行发布了用于直接评估的技能策略，覆盖高速、环岛、路口。[会议论文](https://roboticsproceedings.org/rss19/p102.html) · [作者评估权重包](https://drive.google.com/file/d/10GXOnn4ti8Dd9T4tUC0Ty-aTZ8LrxkTK/view) | 已用环岛第 70,000 次迭代权重、原技能生成器及物理跟踪器在四图持续决策。该组合在默认路线均越界，结束时间为 24.4–27.2 秒。[权重摘要与闭环记录](../../results/metadrive_transfer/qualification/architecture_replays.json) |

本次新增的 COptiDICE、BCQ-Lag 和 BEAR-Lag 均选用公开的 `OfflineMetadrive-easysparse-v0`、训练种子 0、代价阈值 10 的最终权重。MetaDrive 0.4.3 在无交通的 SC 地图上固定种子 19，各模型各启动两个独立进程。沿用项目已有的旧版可见观测映射；BCQ-Lag 内部包含随机采样，两个进程使用相同随机种子。三个模型的动作均在合法范围内，各自两次的观测和动作摘要一致。120 步时，路线进度依次为 **31.90%、35.01%、26.15%**，三者均未越界，也均未到终点。四种拓扑的后续空路复核记录见[逐策略路线结果](native_policies.md)。[权重、配置与 SHA-256](../../controllers/metadrive/osrl_candidates.json) · [逐次回放记录](../../results/metadrive_transfer/qualification/candidate_replays.json) · [原队列接口记录](../../results/metadrive_transfer/qualification/interface_audit.json)

后续四图全程核验中，COptiDICE 在全部默认路线上抵达终点，CPQ 四图均超时。最终保留范围及各权重的完整记录见[原生策略清单](native_policies.md)。

## 未列为成品驾驶策略的检索结果

- DIPP 项目的作者在权重请求中说明了数据政策限制。CurricuVLM 已发表在 Transportation Research Part C，公开发布页可下载 DenseTNT、专家数据和场景数据，其中 DenseTNT 用于周围交通预测。本次没有取得这两项工作的最终自车策略权重。[DIPP 作者答复](https://github.com/MCZhi/DIPP/issues/22) · [CurricuVLM 仓库](https://github.com/zihaosheng/CurricuVLM) · [发布文件](https://github.com/zihaosheng/CurricuVLM/releases/tag/v0.0.0)
