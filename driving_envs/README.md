# 双平台驾驶环境与路线几何

本包连接被测控制器和外部仿真平台。HighwayEnv 与 MetaDrive 分别提供底层物理引擎。批量采集和论文评估由 [experiments/](../experiments/README.md) 调度。

| 平台 | 本包负责 | 运行入口 |
|---|---|---|
| [HighwayEnv](highway/README.md) | [CollisionWorld](highway/collision_env.py) 组织车辆、碰撞与 20 Hz 动力学，[可见观测](highway/observation.py) 交给 5 Hz 控制器，另含训练与修复环境 | [原生采集](../experiments/highway_collection.py) |
| [MetaDrive](metadrive/README.md) | [路线几何](metadrive/scenario/route_geometry.py) 与 [拓扑适配](metadrive/scenario/adapters/) 将车道路网转换成场景路线 | [轨迹执行](../experiments/collection/metadrive/rollout.py) · [主基准准入](../experiments/manifold_transfer/platform_b_expand.py) |

两平台各自使用原生动力学和碰撞判定。RSS 裕度由轨迹派生，主方法只在离线历史建模时使用该响应。封存回放读取已有轨迹，渲染不推进物理时钟。原生执行次数和账本揭示次数分开记录。

驾驶决策逻辑位于 [controllers/](../controllers/README.md)。查看已有碰撞请直接打开 [场景回放](../figures/scene_replays/README.md)。
