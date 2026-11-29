# 随机 Safe 执行回放与合理性复核

四类当前选定场景、八类 ADS、历史与目标各抽一条，共 64 条已执行记录。固定随机种子为 20261115；按场景登记顺序及各结果表的 ADS 顺序，从文件名排序后的 Safe 集合中均匀抽取，不按净距或画面效果换样。Safe 沿用原记录：无原生碰撞、无已记录违规，且完整运行 14 s（跟车）或 10 s（其余三类）。逐例原始路径、参数、可选记录数和复算值见 [summary.json](summary.json)。

本次没有新增仿真执行、训练或正式评估。GIF 全部来自原始 20 Hz 轨迹，逐帧保留位置、车身尺寸、航向及控制，每帧 50 ms，末帧停留 500 ms；已核对所有 GIF 帧的像素与时长。主视图横纵坐标等比例，下方总览另设纵向比例，以显示视窗外车辆；空心车身及星号表示该帧未被 ADS 看见，物理参与者仍保留。

## 检查结果

逐帧复算了所有参与者的车身多边形、车间重叠、道路余量、原生自行车积分、控制范围、0.05 s 时钟和可见车辆集合；重新确认事件发生并完成。64 条记录共 14,144 帧均通过。已目视检查全部 64 条记录的初始、事件或显露、最近接近与结束关键帧，并对两条极小净距记录及 UCT／Beam 的侧移过程加密查看帧序列。

| 场景 | 抽查记录 | 物理帧 | 最小车身净距 | 最小自车道路余量 |
|---|---:|---:|---:|---:|
| 单车道跟车制动 | 16 | 4,496 | 2.0001 m | 0.1229 m |
| 受限空间切入 | 16 | 3,216 | 0.0355 m | 0.9418 m |
| 前车切出露障碍 | 16 | 3,216 | 0.0343 m | 0.7176 m |
| 相邻车辆侧向侵入 | 16 | 3,216 | 0.6300 m | 0.9480 m |

这些检查支持原记录在既定时段内的无碰撞、无越界标签。驾驶表现还存在以下差别：

- 跟车主要通过制动减速避撞；两条非线性规划记录同时出现车道内偏移，目标第 101 号记录最小道路余量仅 0.1229 m。原档案含优化器迭代越界后裁剪警告，目标 78 次、历史 83 次；实际施加的控制及车辆积分通过复算，警告仍在原始记录和本次索引中保留。
- 切入目标 PPO 第 013 号记录持续加速、较晚侧移，2.8 s 与切入车的最小净距为 0.0355 m。该例属于险过，不能解释为有充分安全余量。见 [GIF](../../../figures/scene_replays/safe/cut_in_onset/target_ppo.gif)和[加密关键帧](../../../figures/scene_replays/safe/cut_in_onset/target_ppo_near_miss_frames.png)。
- 切出目标 Beam 第 061 号记录反复侧移，7.1 s 经过障碍时净距仅 0.0343 m，同样属于险过。UCT／Beam 的部分抽样记录在结束时仍偏离车道中心，不能由 Safe 标签推断驾驶平顺性或持续稳定性。见 [Beam GIF](../../../figures/scene_replays/safe/cut_out_rear_gap/target_beam.gif)及[加密关键帧](../../../figures/scene_replays/safe/cut_out_rear_gap/target_beam_near_miss_frames.png)。
- 侧向侵入包含保持速度使较慢后车落后、减速让较快侵入车先行，以及侧移让出车道等安全过程。部分较低冲突点无需明显避让即无碰撞；UCT／Beam 仍有持续侧移或换道未稳定的表现。

单条随机 Safe 记录用于检查场景与执行合理性，不估计整个参数域的安全率。完整时段内无碰撞不等于 RSS 始终满足，也不等于舒适、稳定或具有足够余量；不据此修改碰撞标签或控制器。

## GIF 索引

下表每格分别链接目标 T 与历史 H 的 GIF，数字为原始记录编号。每个 GIF 的完整参数和逐例复算值保存在 summary.json。各场景目录同时保留目标、历史各两张关键帧总览 PNG。

| ADS | 跟车制动 | 受限切入 | 切出露障碍 | 侧向侵入 |
|---|---|---|---|---|
| IDM/MOBIL | [T 045](../../../figures/scene_replays/safe/car_following_braking_onset/target_idm_mobil.gif) / [H 088](../../../figures/scene_replays/safe/car_following_braking_onset/history_idm_mobil.gif) | [T 016](../../../figures/scene_replays/safe/cut_in_onset/target_idm_mobil.gif) / [H 004](../../../figures/scene_replays/safe/cut_in_onset/history_idm_mobil.gif) | [T 048](../../../figures/scene_replays/safe/cut_out_rear_gap/target_idm_mobil.gif) / [H 075](../../../figures/scene_replays/safe/cut_out_rear_gap/history_idm_mobil.gif) | [T 018](../../../figures/scene_replays/safe/side_encroachment/target_idm_mobil.gif) / [H 003](../../../figures/scene_replays/safe/side_encroachment/history_idm_mobil.gif) |
| FVDM | [T 003](../../../figures/scene_replays/safe/car_following_braking_onset/target_fvdm_lane.gif) / [H 024](../../../figures/scene_replays/safe/car_following_braking_onset/history_fvdm_lane.gif) | [T 026](../../../figures/scene_replays/safe/cut_in_onset/target_fvdm_lane.gif) / [H 004](../../../figures/scene_replays/safe/cut_in_onset/history_fvdm_lane.gif) | [T 126](../../../figures/scene_replays/safe/cut_out_rear_gap/target_fvdm_lane.gif) / [H 005](../../../figures/scene_replays/safe/cut_out_rear_gap/history_fvdm_lane.gif) | [T 019](../../../figures/scene_replays/safe/side_encroachment/target_fvdm_lane.gif) / [H 001](../../../figures/scene_replays/safe/side_encroachment/history_fvdm_lane.gif) |
| Linear MPC | [T 070](../../../figures/scene_replays/safe/car_following_braking_onset/target_linear_mpc.gif) / [H 053](../../../figures/scene_replays/safe/car_following_braking_onset/history_linear_mpc.gif) | [T 006](../../../figures/scene_replays/safe/cut_in_onset/target_linear_mpc.gif) / [H 019](../../../figures/scene_replays/safe/cut_in_onset/history_linear_mpc.gif) | [T 111](../../../figures/scene_replays/safe/cut_out_rear_gap/target_linear_mpc.gif) / [H 087](../../../figures/scene_replays/safe/cut_out_rear_gap/history_linear_mpc.gif) | [T 022](../../../figures/scene_replays/safe/side_encroachment/target_linear_mpc.gif) / [H 023](../../../figures/scene_replays/safe/side_encroachment/history_linear_mpc.gif) |
| Nonlinear trajectory | [T 101](../../../figures/scene_replays/safe/car_following_braking_onset/target_nonlinear_trajectory.gif) / [H 026](../../../figures/scene_replays/safe/car_following_braking_onset/history_nonlinear_trajectory.gif) | [T 029](../../../figures/scene_replays/safe/cut_in_onset/target_nonlinear_trajectory.gif) / [H 017](../../../figures/scene_replays/safe/cut_in_onset/history_nonlinear_trajectory.gif) | [T 024](../../../figures/scene_replays/safe/cut_out_rear_gap/target_nonlinear_trajectory.gif) / [H 069](../../../figures/scene_replays/safe/cut_out_rear_gap/history_nonlinear_trajectory.gif) | [T 018](../../../figures/scene_replays/safe/side_encroachment/target_nonlinear_trajectory.gif) / [H 030](../../../figures/scene_replays/safe/side_encroachment/history_nonlinear_trajectory.gif) |
| UCT | [T 114](../../../figures/scene_replays/safe/car_following_braking_onset/target_uct.gif) / [H 106](../../../figures/scene_replays/safe/car_following_braking_onset/history_uct.gif) | [T 003](../../../figures/scene_replays/safe/cut_in_onset/target_uct.gif) / [H 005](../../../figures/scene_replays/safe/cut_in_onset/history_uct.gif) | [T 047](../../../figures/scene_replays/safe/cut_out_rear_gap/target_uct.gif) / [H 001](../../../figures/scene_replays/safe/cut_out_rear_gap/history_uct.gif) | [T 002](../../../figures/scene_replays/safe/side_encroachment/target_uct.gif) / [H 003](../../../figures/scene_replays/safe/side_encroachment/history_uct.gif) |
| Beam | [T 103](../../../figures/scene_replays/safe/car_following_braking_onset/target_beam.gif) / [H 101](../../../figures/scene_replays/safe/car_following_braking_onset/history_beam.gif) | [T 001](../../../figures/scene_replays/safe/cut_in_onset/target_beam.gif) / [H 031](../../../figures/scene_replays/safe/cut_in_onset/history_beam.gif) | [T 061](../../../figures/scene_replays/safe/cut_out_rear_gap/target_beam.gif) / [H 049](../../../figures/scene_replays/safe/cut_out_rear_gap/history_beam.gif) | [T 014](../../../figures/scene_replays/safe/side_encroachment/target_beam.gif) / [H 028](../../../figures/scene_replays/safe/side_encroachment/history_beam.gif) |
| PPO | [T 095](../../../figures/scene_replays/safe/car_following_braking_onset/target_ppo.gif) / [H 111](../../../figures/scene_replays/safe/car_following_braking_onset/history_ppo.gif) | [T 013](../../../figures/scene_replays/safe/cut_in_onset/target_ppo.gif) / [H 023](../../../figures/scene_replays/safe/cut_in_onset/history_ppo.gif) | [T 070](../../../figures/scene_replays/safe/cut_out_rear_gap/target_ppo.gif) / [H 080](../../../figures/scene_replays/safe/cut_out_rear_gap/history_ppo.gif) | [T 030](../../../figures/scene_replays/safe/side_encroachment/target_ppo.gif) / [H 029](../../../figures/scene_replays/safe/side_encroachment/history_ppo.gif) |
| DQN | [T 118](../../../figures/scene_replays/safe/car_following_braking_onset/target_dqn.gif) / [H 114](../../../figures/scene_replays/safe/car_following_braking_onset/history_dqn_native.gif) | [T 020](../../../figures/scene_replays/safe/cut_in_onset/target_dqn.gif) / [H 023](../../../figures/scene_replays/safe/cut_in_onset/history_dqn_native.gif) | [T 030](../../../figures/scene_replays/safe/cut_out_rear_gap/target_dqn.gif) / [H 078](../../../figures/scene_replays/safe/cut_out_rear_gap/history_dqn_native.gif) | [T 030](../../../figures/scene_replays/safe/side_encroachment/target_dqn.gif) / [H 015](../../../figures/scene_replays/safe/side_encroachment/history_dqn_native.gif) |

UCT／Beam 的完整侧移过程见[切出帧序列](../../../figures/scene_replays/safe/cut_out_rear_gap/planner_motion_frames.png)和[侵入帧序列](../../../figures/scene_replays/safe/side_encroachment/planner_motion_frames.png)。

## 复现

入口为 [replay_safe_scenes.py](../../../experiments/plotting/replay_safe.py)，仅读取当前开发档案并覆盖本目录索引与所属回放图；不会调用仿真执行入口。

```powershell
python -B -m experiments.plotting.replay_safe
```
