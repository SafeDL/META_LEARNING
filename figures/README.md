# 论文图件

| 目录 | 读者用途 | 内容 |
|---|---|---|
| [manuscript/](manuscript/) | 排版正文与补充材料 | 13 张 300 dpi PNG，包括 [框架图](manuscript/framework_overview.png)、[HighwayEnv 碰撞合图](manuscript/highway_collision_scenes.png) 和 [MetaDrive 碰撞合图](manuscript/metadrive_collision_scenes.png) |
| [scene_replays/](scene_replays/README.md) | 查看某个测试用例如何发生碰撞 | [HighwayEnv](scene_replays/highway/) 4 段与 [MetaDrive](scene_replays/metadrive/) 33 段原生记录回放 |

静图文件按研究内容命名，研究问题的顺序可以在论文中调整。

| 内容 | 图件 |
|---|---|
| 发现与回归 | [失效发现与效率](manuscript/discovery_and_efficiency.png) · [跨平台回归](manuscript/cross_platform_regression.png) |
| 方法机制 | [消融与采集策略](manuscript/ablations_and_contest.png) · [源库稀释与失配](manuscript/dilution_and_mismatch.png) |
| 自然驾驶与稳健性 | [自然驾驶暴露](manuscript/naturalistic_exposure.png) · [噪声与高维测试](manuscript/robustness_and_highdim.png) |

[参数空间图](manuscript/parameter_space_transfer_grid.png) 的子图 b 使用 Linear-MPC 切入场景、种子 11。GP50 原始回执缺失，[绘图点位](../results/manifold_transfer/figures/linear_mpc_gp50_queries.json) 来自在同一封存原生库上的独立回放。前 100 次查询命中 50 例，新增物理执行 0 次。仅用于重绘，不进入原实验统计或成本合计。

主基准按“平台 / 场景 / ADS.gif”存放。MetaDrive 另有六个自然驾驶场景，按数据域与功能场景存放在 [naturalistic_gmm/](scene_replays/metadrive/naturalistic_gmm/)。代表案例直接引用任务文件，每段只保留一份。图件的 [数据与审校记录](../results/manifold_transfer/figures/) 由 [绘图脚本](../experiments/plotting/README.md) 同步生成。
