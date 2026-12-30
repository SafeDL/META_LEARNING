# 论文场景回放

`MetaDrive`（平台 B）静帧合图与实时科研 GIF 均采用锁定 `MetaDrive 0.4.3 + Panda3D 1.10.13` 原生 `1920 × 1080` 后追 RGB 相机配同帧米制俯视图；仅读取封存原生执行轨迹逐帧摆位截图，**零策略推理、零物理步进**。统一采用低饱和高清晰同色系编码：酒红色标自车（`#9B3B48`）、牛津灰蓝标实际碰撞交互车（`#2C4D6E`）、冷岩银灰标背景交通车（`#667587` / 3D 银灰车漆），深酒红框标记原生碰撞，比例尺总长 `10 m`（半格 `5 m`），帧间隔为原生 `0.1 s`。

- [图 4 双平台环境与任务分布](../manuscript/closed_loop_evaluation_tasks.png) 包含 HighwayEnv 四类碰撞和 MetaDrive 四组原生视图，均与回放对应。
- [补图 S1 逐案例碰撞发现](../supplementary/case_discovery.png) 标出这八个案例的查询序号，曲线与下表使用同一条种子 11 轨迹。
- [补图 S3 自然驾驶执行图](../supplementary/naturalistic_simulator_executions.png) 展示四域碰撞帧、同帧俯视图与配对召回曲线。
- [MetaDrive 主基准回放索引](../../results/manifold_transfer/figure_data/metadrive_replay_catalog.json)

## HighwayEnv 主基准

上栏为以自车为中心的 68 m 视野，下栏固定在整段记录的道路范围。红橙色表示自车，蓝色表示碰撞交互车，灰色表示其他车辆或障碍物。实线保留最近 1 秒轨迹，红色四角框从首次原生碰撞开始显示。每 50 ms 保留一帧，末帧停留 0.5 s。四例均来自种子 11，首次查询序号包含 20 次共同前缀。

| 功能场景 | ADS | 案例 | 查询序号 | 首次碰撞 | 回放 |
|---|---|---:|---:|---:|---|
| 前车制动 | MC-PPO | 279 | 21 | 1.95 s | [跟驰](highway/car_following_braking_onset/MC-PPO.gif) |
| 邻车切入 | Linear-MPC | 1434 | 21 | 0.95 s | [切入](highway/cut_in_onset/Linear-MPC.gif) |
| 前车切出与后车交互 | SAC | 1295 | 21 | 6.80 s | [切出](highway/cut_out_rear_gap/SAC.gif) |
| 邻车侧向侵入 | IDM-MOBIL | 657 | 21 | 0.80 s | [侧向侵入](highway/side_encroachment/IDM-MOBIL.gif) |

在仓库根目录执行 `python -B -m experiments.plotting.manuscript.highway_replays`，用相同的原生轨迹生成四段 GIF。四个案例的车速、碰撞时刻与车道中心见[图 4 案例索引](../../results/manifold_transfer/figure_data/closed_loop_evaluation_tasks_data.json)。

## MetaDrive 代表案例（4 正式场景 3 车同框代表 + `rounD` 多车道环岛）

| 场景 | 地图拓扑 | 目标 `ADS` | 转向反号率 | 案例编号 | 查询序号 / 来源 | 碰撞时刻 | 实时 GIF |
|---|---|---|---:|---:|---|---:|---|
| `MD-S1 · Ramp merge` | `SrS` | `COptiDICE` | `0.00` | `1006` | `Ours K = 98`（`tilt K = 47`） | `4.6 s` | [回放](metadrive/ramp_merge/COptiDICE.gif) |
| `MD-S2 · Unsignalized intersection` | `SX` | `CBF-QP` | `0.00` | `115` | `Ours K = 76`（`tilt K = 76`） | `2.6 s` | [回放](metadrive/unsignalized_intersection/CBF-QP.gif) |
| `MD-S3 · Highway weaving` | `SSrS` | `CBF-QP` | `0.03` | `332` | `Ours K = 61`（`tilt K = 66`） | `3.3 s` | [回放](metadrive/highway_weaving/CBF-QP.gif) |
| `MD-S4 · Unprotected left turn` | `SX` | `Frenet-Lattice` | `0.00` | `400` | `Ours K = 99`（`tilt K = 102`） | `2.6 s` | [回放](metadrive/unprotected_left_turn/Frenet-Lattice.gif) |
| `rounD · Multi-lane roundabout` | `O` | `COptiDICE` | `0.00` | `105` | 对称法规筛查紧档 `#105` | `2.4 s` | [回放](metadrive/multi_lane_roundabout/COptiDICE.gif) |

## MetaDrive 全部 26 项有效评估任务（`场景 × ADS`，种子 11，`Ours` 前缀后最平滑碰撞）

每项任务均从种子 11 的 20 次公共前缀后 `Ours` 发现的非背景碰撞中选取**3 车清晰同框或转向反号率最低、自然驾驶暴露权重最高**的原生案例（26 项任务中 17 项转向反号率为 `0.000`）：

| 场景 | 目标 `ADS` | 范式 | 案例编号 | `Ours K` | `tilt K` | 碰撞时刻 | 转向反号率 | 实时 GIF |
|---|---|---|---:|---:|---:|---:|---:|---|
| `MD-S1 · Ramp merge` | `CBF-QP` | Planning | `398` | `103` | `102` | `2.9 s` | `0.000` | [ramp_merge/CBF-QP.gif](metadrive/ramp_merge/CBF-QP.gif) |
| `MD-S1 · Ramp merge` | `CCPPO` | Constrained RL | `546` | `104` | `95` | `2.3 s` | `0.048` | [ramp_merge/CCPPO.gif](metadrive/ramp_merge/CCPPO.gif) |
| `MD-S1 · Ramp merge` | `COptiDICE` | Constrained RL | `1006` | `98` | `47` | `4.6 s` | `0.000` | [ramp_merge/COptiDICE.gif](metadrive/ramp_merge/COptiDICE.gif) |
| `MD-S1 · Ramp merge` | `Macro-DQN` | Macro RL | `552` | `156` | `89` | `2.1 s` | `0.000` | [ramp_merge/Macro-DQN.gif](metadrive/ramp_merge/Macro-DQN.gif) |
| `MD-S1 · Ramp merge` | `PPO-MD` | RL | `195` | `81` | `82` | `4.9 s` | `0.043` | [ramp_merge/PPO-MD.gif](metadrive/ramp_merge/PPO-MD.gif) |
| `MD-S2 · Unsignalized intersection` | `CBF-QP` | Planning | `115` | `76` | `76` | `2.6 s` | `0.000` | [unsignalized_intersection/CBF-QP.gif](metadrive/unsignalized_intersection/CBF-QP.gif) |
| `MD-S2 · Unsignalized intersection` | `CCPPO` | Constrained RL | `708` | `40` | `38` | `5.4 s` | `0.039` | [unsignalized_intersection/CCPPO.gif](metadrive/unsignalized_intersection/CCPPO.gif) |
| `MD-S2 · Unsignalized intersection` | `CL-PPO` | Curriculum RL | `981` | `41` | `74` | `2.8 s` | `0.000` | [unsignalized_intersection/CL-PPO.gif](metadrive/unsignalized_intersection/CL-PPO.gif) |
| `MD-S2 · Unsignalized intersection` | `COptiDICE` | Constrained RL | `608` | `74` | `85` | `3.8 s` | `0.000` | [unsignalized_intersection/COptiDICE.gif](metadrive/unsignalized_intersection/COptiDICE.gif) |
| `MD-S2 · Unsignalized intersection` | `Frenet-Lattice` | Planning | `735` | `28` | `24` | `2.5 s` | `0.000` | [unsignalized_intersection/Frenet-Lattice.gif](metadrive/unsignalized_intersection/Frenet-Lattice.gif) |
| `MD-S2 · Unsignalized intersection` | `IDM-MD` | Rule | `1173` | `104` | `27` | `3.5 s` | `0.000` | [unsignalized_intersection/IDM-MD.gif](metadrive/unsignalized_intersection/IDM-MD.gif) |
| `MD-S2 · Unsignalized intersection` | `Macro-DQN` | Macro RL | `24` | `58` | `21` | `2.1 s` | `0.000` | [unsignalized_intersection/Macro-DQN.gif](metadrive/unsignalized_intersection/Macro-DQN.gif) |
| `MD-S2 · Unsignalized intersection` | `PPO-MD` | RL | `883` | `83` | `82` | `2.7 s` | `0.040` | [unsignalized_intersection/PPO-MD.gif](metadrive/unsignalized_intersection/PPO-MD.gif) |
| `MD-S3 · Highway weaving` | `CBF-QP` | Planning | `332` | `61` | `66` | `3.3 s` | `0.032` | [highway_weaving/CBF-QP.gif](metadrive/highway_weaving/CBF-QP.gif) |
| `MD-S3 · Highway weaving` | `CCPPO` | Constrained RL | `55` | `32` | `35` | `3.6 s` | `0.059` | [highway_weaving/CCPPO.gif](metadrive/highway_weaving/CCPPO.gif) |
| `MD-S3 · Highway weaving` | `COptiDICE` | Constrained RL | `1117` | `131` | `—` | `3.3 s` | `0.000` | [highway_weaving/COptiDICE.gif](metadrive/highway_weaving/COptiDICE.gif) |
| `MD-S3 · Highway weaving` | `Macro-DQN` | Macro RL | `168` | `25` | `23` | `2.2 s` | `0.000` | [highway_weaving/Macro-DQN.gif](metadrive/highway_weaving/Macro-DQN.gif) |
| `MD-S3 · Highway weaving` | `PPO-MD` | RL | `1102` | `112` | `69` | `6.6 s` | `0.094` | [highway_weaving/PPO-MD.gif](metadrive/highway_weaving/PPO-MD.gif) |
| `MD-S4 · Unprotected left turn` | `CBF-QP` | Planning | `564` | `104` | `109` | `2.7 s` | `0.000` | [unprotected_left_turn/CBF-QP.gif](metadrive/unprotected_left_turn/CBF-QP.gif) |
| `MD-S4 · Unprotected left turn` | `CCPPO` | Constrained RL | `842` | `27` | `23` | `3.1 s` | `0.000` | [unprotected_left_turn/CCPPO.gif](metadrive/unprotected_left_turn/CCPPO.gif) |
| `MD-S4 · Unprotected left turn` | `CL-PPO` | Curriculum RL | `1122` | `44` | `36` | `6.5 s` | `0.032` | [unprotected_left_turn/CL-PPO.gif](metadrive/unprotected_left_turn/CL-PPO.gif) |
| `MD-S4 · Unprotected left turn` | `COptiDICE` | Constrained RL | `858` | `136` | `136` | `3.4 s` | `0.000` | [unprotected_left_turn/COptiDICE.gif](metadrive/unprotected_left_turn/COptiDICE.gif) |
| `MD-S4 · Unprotected left turn` | `Frenet-Lattice` | Planning | `400` | `99` | `102` | `2.6 s` | `0.000` | [unprotected_left_turn/Frenet-Lattice.gif](metadrive/unprotected_left_turn/Frenet-Lattice.gif) |
| `MD-S4 · Unprotected left turn` | `IDM-MD` | Rule | `267` | `86` | `87` | `4.1 s` | `0.000` | [unprotected_left_turn/IDM-MD.gif](metadrive/unprotected_left_turn/IDM-MD.gif) |
| `MD-S4 · Unprotected left turn` | `Macro-DQN` | Macro RL | `845` | `26` | `55` | `2.9 s` | `0.000` | [unprotected_left_turn/Macro-DQN.gif](metadrive/unprotected_left_turn/Macro-DQN.gif) |
| `MD-S4 · Unprotected left turn` | `PPO-MD` | RL | `259` | `115` | `110` | `3.4 s` | `0.031` | [unprotected_left_turn/PPO-MD.gif](metadrive/unprotected_left_turn/PPO-MD.gif) |

## MetaDrive 回放生成命令

整批重建需要 26 项主基准任务的原生记录，以及环岛筛查案例 105 的原始轨迹 `results/manifold_transfer/symmetric_benchmark/native/screen/Roundabout/tight/coptidice/000105.json.gz`。现有归档保留了该案例的筛查结果、索引和 25 帧 GIF，缺少这份轨迹。下列命令在读取环岛案例时会停止。图 4 静态绘图读取已保存的四组原生视图，六场景 GMM 回放也可独立运行。

```powershell
$env:PYTHONPATH = ".;cache\metadrive_agents\metadrive;cache\metadrive_agents\physics_runtime"
cache\metadrive_agents\runtime\Scripts\python.exe -B -m experiments.plotting.manuscript.metadrive_replays
```

## MetaDrive 四域自然驾驶 GMM 闭环回放

[六场景 GIF 目录](metadrive/naturalistic_gmm/)与[机器可读索引](../../results/manifold_transfer/figure_data/naturalistic_gmm_replay_catalog.json)对应种子 11 的 `Ours` 发现账本。K 为该案例首次付费揭示的序号，包含 20 次共同前缀。六例均为自车碰撞，无背景车辆间接触，转向反号率均为 0。回放保留每个 0.1 s 采样帧，碰撞帧停留 0.5 s。

| 功能场景 | 地图 | ADS | 案例号 | K | 碰撞时刻 | 3D 与同帧俯视图 |
|---|---|---|---:|---:|---:|---|
| highD LVD | SSSS | Macro-DQN | 308 | 99 | 4.1 s | [回放](metadrive/naturalistic_gmm/highD_LVD.gif) |
| highD Cut-In | SSSS | CBF-QP | 728 | 78 | 2.4 s | [回放](metadrive/naturalistic_gmm/highD_CutIn.gif) |
| exiD Merging | SrS | Frenet-Lattice | 23 | 36 | 3.1 s | [回放](metadrive/naturalistic_gmm/exiD_Merging.gif) |
| inD SCP | SX | Frenet-Lattice | 366 | 108 | 2.5 s | [回放](metadrive/naturalistic_gmm/inD_SCP.gif) |
| inD LTAP-OD | SX | COptiDICE | 820 | 39 | 4.0 s | [回放](metadrive/naturalistic_gmm/inD_LTAP_OD.gif) |
| rounD Roundabout | O | PPO-MD | 397 | 69 | 2.6 s | [回放](metadrive/naturalistic_gmm/rounD_Roundabout.gif) |

在仓库根目录运行以下命令可同时生成六份 GIF、索引和[四域执行图](../supplementary/naturalistic_simulator_executions.png)。图中的 R(K) 为前 K 次付费查询命中数除以同一任务的全池碰撞总数，金星标出所示案例的发现步。

```powershell
$env:PYTHONPATH = ".;cache\metadrive_agents\metadrive;cache\metadrive_agents\physics_runtime;cache\metadrive_agents\OSRL"
cache\metadrive_agents\runtime\Scripts\python.exe -B -m experiments.plotting.manuscript.naturalistic_gmm_replays
```
