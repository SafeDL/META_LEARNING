# MetaDrive 路线几何

正式实验覆盖匝道汇入、环岛让行、无信号交叉口和弯道跟车四种拓扑。场景执行使用 MetaDrive 0.4.3 的原生道路与车辆动力学，碰撞取引擎的 `crash_vehicle` 事件，RSS 裕度由同一次执行的轨迹计算。 [实验运行说明](../../experiments/metadrive_transfer/README.md)

- [route_geometry.py](scenario/route_geometry.py) 从原生车道采样中心线，计算弧长、投影及沿路线的运动量。
- [adapters/](scenario/adapters/) 定义环岛、无信号交叉口和弯道路线。匝道汇入路线由[场景模块](../../experiments/metadrive_transfer/scenes.py)定义。
- [rollout.py](../../experiments/metadrive_transfer/rollout.py) 执行场景并采集原生事件。[feedback.py](../../experiments/metadrive_transfer/feedback.py) 计算 RSS 裕度。

在项目根目录运行路线几何单元测试。

```sh
python -B -m pytest tests/simulator/metadrive -q
```
