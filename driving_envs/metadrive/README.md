# MetaDrive 路线几何

主基准覆盖匝道汇入、无信号交叉口、高速交织和无保护左转。环岛用于法规筛查与自然驾驶实验。场景执行使用 MetaDrive 0.4.3 的原生道路与车辆动力学，碰撞取引擎的 `crash_vehicle` 事件，RSS 裕度由同一次执行的轨迹计算。 [实验运行说明](../../experiments/collection/metadrive/README.md)

- [route_geometry.py](scenario/route_geometry.py) 从原生车道采样中心线，计算弧长、投影及沿路线的运动量。
- [adapters/](scenario/adapters/) 定义环岛、无信号交叉口和弯道路线。匝道汇入路线由[场景模块](../../experiments/collection/metadrive/scenes.py)定义。
- [rollout.py](../../experiments/collection/metadrive/rollout.py) 执行场景并采集原生事件。[feedback.py](../../experiments/collection/metadrive/feedback.py) 计算 RSS 裕度。

在项目根目录运行路线几何单元测试。

```sh
python -B -m pytest tests/driving_envs/metadrive -q
```
