# 单车道跟车制动场景

当前采用 `critical_following` 参数域与 `car_following_braking_onset` 身份，场景设计和开发覆盖检查通过，作为后续正式跟车实验的固定设置。原生证据位于 [critical_following/](critical_following/)，正式采集、训练和方法评估保持暂停。

## 参数与执行

单条直车道宽 4 m，仅有自车、前车，两车均长 5 m、宽 2 m。前车始终可见，初始无重叠，初速为自车初速减逼近速度；从 0 s 起恒减速至停稳并保持停止，无制动力爬升。安全轨迹运行 14 s，原生物理 20 Hz、控制 5 Hz。

| 独立参数 | 整数范围 |
|---|---:|
| 自车初速 | 20–34 m/s |
| 逼近速度 | 0–12 m/s |
| 车身净距 | 12–60 m |
| 前车减速度大小 | 4–8 m/s² |

四维独立组成 47,775 个整数坐标。开发固定 128 个互异坐标：16 角点、中心和种子 41011 的 Sobol 内部点，历史与目标共用该组。全部已查看的 383 个坐标由[冻结协议](critical_following/protocol.json)保存，正式历史、目标采样均排除；原始执行凭据不因代码整理而改写。

## 开发结果

每个配置执行 128 次，合计 2,048 次。下表可避撞数表示已有同坐标原生参考成功避撞的碰撞次数。

| ADS | 目标碰撞／安全 | 历史碰撞／安全 | 已确认可避撞碰撞，目标／历史 |
|---|---:|---:|---:|
| IDM/MOBIL | 13／115 | 13／115 | 1／1 |
| FVDM | 15／113 | 15／113 | 3／3 |
| Linear MPC | 13／115 | 13／115 | 1／1 |
| Nonlinear trajectory | 13／115 | 13／115 | 1／1 |
| UCT | 17／111 | 19／109 | 5／7 |
| Beam | 13／115 | 13／115 | 1／1 |
| PPO | 13／115 | 13／115 | 1／1 |
| DQN | 13／115 | 13／115 | 1／1 |

共 222 次碰撞、1,826 条安全记录，全部碰撞对象为前车。2,048 条记录、522,748 个物理帧通过独立核验；响应、动作、时钟和原始身份见[完整结果](critical_following/summary.json)及各 ADS 子目录。

全部 16 个配置有 13 个共同碰撞坐标，贡献 208 次碰撞；目标组还存在 5 个碰撞标签因算法而异的坐标。FVDM、UCT 已表现出额外失效区域，其他配置也有不同控制轨迹与碰撞时刻，后续在固定新坐标上观察差异范围。

## 可避撞性与失效机制

整个整数域中，91.464% 坐标在立即直线最大制动下至少有 0.25 m 余量，8.316% 的直线制动距离不足。冻结协议的原始字段 `physically_unavoidable_fraction` 仅指直线制动不足，不证明全动作空间不可避撞，也不用于筛选正式坐标。

共同第 40 号坐标为自车 24 m/s、逼近速度 7 m/s、净距 18 m、前车减速度 8 m/s²。全部 16 个配置在此碰撞，目标碰撞时刻为 2.50–2.90 s；直线最大制动仍有 0.11 m 间距缺口。

[联合参考](critical_following/joint_reference/040_policy.json.gz)保持 8 m/s² 制动并作合法车道内转向，只根据可见自车状态、尺寸与车道几何规划，不读取前车未来、脚本或 ADS 输出。侧向加速度上限 5.5 m/s²、车身道路余量至少 0.05 m；相同动力学和时钟下无碰撞，最小车身净距 0.1671 m、道路余量 0.0500 m，运行满 14 s。实现为 [braking_reference.py](../../../experiments/scene_design/references.py)，[主参考协议](critical_following/joint_reference/protocol.json)要求最小车身净距至少 0.1 m。

[附加平滑参考](critical_following/joint_reference/040_smooth.json.gz)限制转向请求变化为每 0.2 s 不超过 0.1 rad，仍无碰撞、最小净距 0.0580 m；该额外检查采用 0.05 m 净距要求，主参考证据保留。两条参考均位于原车道内，横向位移诊断不表示跨线。

FVDM 的[第 86 号轨迹](critical_following/target_fvdm_lane/086.json.gz)为自车 32 m/s、逼近速度 11 m/s、净距 38 m、前车减速度 8 m/s²。初始最大制动，随后低速阶段减弱制动力，4.7 s 追尾；[同坐标直线参考](critical_following/reference/086.json.gz)持续最大制动，未碰撞、最小净距 1.29 m。

实际回放：[FVDM GIF](../../../figures/scene_design/braking/target_fvdm_critical_collision.gif)、[关键帧](../../../figures/scene_design/braking/target_fvdm_critical_collision_frames.png)、[联合参考 GIF](../../../figures/scene_design/braking/joint_braking_reference.gif)、[关键帧](../../../figures/scene_design/braking/joint_braking_reference_frames.png)。回放与保存轨迹逐帧一致。

## 使用与计量

当前场景开发计量为 2,090 次物理执行：2,048 次 ADS 开发、35 次直线参考、3 次联合参考、2 次必要回归、2 次原生回放。档案复算不新增物理执行，开发响应不作为正式训练或评价数据。

只读核验见 [check_braking_scene.py](../../../experiments/scene_design/check_braking.py)，正式采样和任务见[实验入口](../../../experiments/README.md)，数量与验收见[实验计划](../../../docs/experiment_plan.md)。
