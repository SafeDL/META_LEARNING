# MetaDrive 非直道拓扑闭环仿真

本目录提供 MetaDrive 0.4.3 平台的地图令牌化、路线与几何解析、Frenet 运动控制、安全约束及轨迹失效评价基础组件。正式跨仿真器实验使用 `ramp_merge`、`roundabout_yield`、`unsignalized_intersection` 三类拓扑。[MetaDrive 补充实验与验收计划](../../docs/metadrive_experiment_plan.md)

| 目录 | 职责 |
|---|---|
| [scenario/](scenario/)、[map/](map/) | 将场景参数解析为 MetaDrive 道路、路线、车道与车辆配置 |
| [control/](control/)、[safety/](safety/) | 执行背景/对抗交通控制与运动学安全投影 |
| [context/](context/)、[failure/](failure/)、[evaluation/](evaluation/) | 提取轨迹状态、判定原生碰撞与统计预算指标 |
| [configs/](configs/)、[tests/](tests/) | 地图几何目录与纯单元测试回归检查 |

驾驶控制器基类与注册表位于 [controllers/metadrive/](../../controllers/metadrive/)，执行需安装 `metadrive-simulator==0.4.3`。运行纯单元测试：

```powershell
python -B -m pytest simulator/metadrive/tests -q
```
