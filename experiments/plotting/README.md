# 论文图件与场景回放

论文静态图统一为 183 mm 双栏宽、`300 dpi PNG`（严禁导出 PDF/SVG，严禁横向误差棒森林图与表格型大矩阵色块图）。定量、框架、3D/高维流形与自然驾驶图读取 `results/manifold_transfer/` 与 `natural_dataset/`，源数据与自动审校 JSON 分置于 `results/manifold_transfer/figures/`；场景回放仅读取封存轨迹与锁定地图几何，零物理步进。 [PNG 导出](export.py) · [正式图件](../../figures/manuscript/) · [回放目录](../../figures/scene_replays/README.md)

| 入口 | 输出或用途 |
|---|---|
| `python -B -m experiments.plotting.manuscript` | 生成 11 张 IEEE 顶刊双栏 `300 dpi PNG` 主图（框架图、`RQ1–RQ5`、3D/6D 参数流形转移图、`highD/exiD/inD/rounD` 航拍示意图与结果、小提琴/六维雷达/分组梯度谱图、`HighwayEnv` 碰撞场景合图），审校与源数据写入 `results/manifold_transfer/figures/`。 |
| `cache\metadrive_agents\runtime\Scripts\python.exe -B -m experiments.plotting.manuscript.metadrive_replays` | 使用锁定 `MetaDrive 0.4.3 + Panda3D 1.10.13` 按地图拓扑分组零步进回放全部 26 项有效平台 B `(场景 × ADS)` 任务及 `rounD` 多车道环岛案例，输出 26 段分任务 GIF、5 段主展示 GIF、[metadrive_collision_scenes.png](../../figures/manuscript/metadrive_collision_scenes.png)、纯 `MetaDrive 3D` 自然驾驶执行图 [naturalistic_simulator_executions.png](../../figures/manuscript/naturalistic_simulator_executions.png) 及回放索引 `metadrive_replay_catalog.json`。 |
| [export.py](export.py) · [style.py](style.py) · [animation.py](animation.py) | 共享 `Matplotlib Agg` 导出、对齐与文本碰撞检查、双栏排版样式及 GIF 编码工具。 |
