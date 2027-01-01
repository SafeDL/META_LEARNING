# 自动化测试套件

在仓库根目录激活 `metadrive` 环境。使用 `python -B -m pytest --collect-only -q` 检查用例集合，使用 `python -B -m pytest <路径>` 运行指定模块。[项目总览](../README.md) · [pytest 配置](../pyproject.toml)

| 测试目录 | 覆盖范围 |
|---|---|
| [manifold_transfer/](manifold_transfer/) | 流形先验与残差后验、双平台准入、外部基线、惰性 Nyström、自然驾驶与稳健性实验。[重放测试](manifold_transfer/test_evidence_replay.py) 覆盖反馈隔离、回执复用和封存条件，[复算依赖测试](manifold_transfer/test_paper_dependencies.py) 核对对照来源与原始计时 |
| [experiments/reporting/](experiments/reporting/) | 整块重采样配对区间、[逐步碰撞召回与等时命中核验](experiments/reporting/test_discovery_curves.py)、IEEE `300 dpi PNG` 导出与文本碰撞审计、[正文图、补图与双平台回放契约](experiments/reporting/test_manuscript_figures.py)与 GIF 时钟核验 |
| [experiments/manifold_transfer/](experiments/manifold_transfer/) | 匹配对照、门控与训练耦合、离线监督、协方差、历史留一裁决、回溯、回归与计时。合成测试权重写入 pytest 临时目录。 |
| [scripts/](scripts/) | Colab 快照与数据卷、隔离解包、分片回执及模拟器环境打包，使用合成夹具 |
| [baselines/](baselines/) | Target-only / Pooled GP、RGPE、ScenarioFuzz、固定套件回归与驾驶质量测试 |
| [history_transfer/](history_transfer/) | 历史联合似然对照、局部可信度与留出校准校验 |
| [controllers/](controllers/) | 统一决策接口、规划/搜索/学习控制器契约与 [MetaDrive 公开策略接口](controllers/test_metadrive_published.py) |
| [driving_envs/](driving_envs/) | HighwayEnv 原生时钟、遮挡观测与场景交互，以及 [MetaDrive](driving_envs/metadrive/) 轨迹规划、失效判定与控制器注册 |
| [experiments/](experiments/) | 场景参数域、RSS 裕度、查询账本隔离、断点恢复、来源登记与并行调度 |
| [experiments/scene_design/](experiments/scene_design/) | 正式逻辑场景参数域、互斥具体场景隔离与已冻结避撞证据 |
| [experiments/collection/](experiments/collection/) · [experiments/transfer/](experiments/transfer/) · [experiments/regression/](experiments/regression/) | 驾驶能力准入、原生执行归档、付费轨迹复算与同谱系回归修复链 |
