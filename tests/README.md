# 自动化测试套件

在仓库根目录的 `metadrive` 环境中，使用 `python -B -m pytest --collect-only -q` 检查全库用例集合，使用 `python -B -m pytest <路径>` 运行指定模块测试。[项目总览](../AGENTS.md) · [pytest 配置](../pyproject.toml)

| 测试目录 | 覆盖范围 |
|---|---|
| [manifold_transfer/](manifold_transfer/) | 主方法流形先验/残差后验、双平台评估、平台 B8 银行与名册核验、最新外部基线、Lazy-Nyström 扩展、自然驾驶暴露、高维与稳健性、对称法规基准审计 |
| [experiments/reporting/](experiments/reporting/) | 整块重采样配对区间、IEEE `300 dpi PNG` 导出与文本碰撞审计、[论文现役 13 图 + 全量 MetaDrive GIF 契约](experiments/reporting/test_manuscript_figures.py)与 GIF 时钟核验 |
| [baselines/](baselines/) | Target-only / Pooled GP、RGPE、ScenarioFuzz、固定套件回归与驾驶质量测试 |
| [history_transfer/](history_transfer/) | 历史联合似然对照、局部可信度与留出校准校验 |
| [controllers/](controllers/) | 统一决策接口、规划/搜索/学习控制器契约与 [MetaDrive 公开策略接口](controllers/test_metadrive_published.py) |
| [simulator/](simulator/) | HighwayEnv 原生时钟、遮挡观测与场景交互，以及 [MetaDrive](simulator/metadrive/) 轨迹规划、失效判定与控制器注册 |
| [experiments/](experiments/) | 场景参数域、RSS 裕度、查询账本隔离、断点恢复、来源登记与并行调度 |
| [experiments/scene_design/](experiments/scene_design/) | 正式逻辑场景参数域、互斥具体场景隔离与已冻结避撞证据 |
| [experiments/collection/](experiments/collection/) · [experiments/transfer/](experiments/transfer/) · [experiments/regression/](experiments/regression/) | 驾驶能力准入、原生执行归档、付费轨迹复算与同谱系回归修复链 |
