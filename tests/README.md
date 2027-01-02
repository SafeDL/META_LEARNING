# 自动化测试套件

在仓库根目录使用 Python 3.10 及以上版本。运行整套测试前，先按[实验入口](../experiments/README.md)核对本地数据和运行环境。测试发现规则见 [pytest 配置](../pyproject.toml)。

```powershell
conda activate metadrive
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
python -B -m pytest --collect-only -q
python -B -m pytest -q
```

在 CUDA 环境运行确定性测试时，先设置上述环境变量再启动 Python。单独测试一个模块可用 `python -B -m pytest -q <路径>`。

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
| [experiments/benchmark_validation/](experiments/benchmark_validation/) | 新自然驾驶池准入、重抽设计、耦合交通与原生回放核验 |
| [experiments/scene_design/](experiments/scene_design/) | 正式逻辑场景参数域、互斥具体场景隔离与已冻结避撞证据 |
| [experiments/collection/](experiments/collection/) · [experiments/transfer/](experiments/transfer/) · [experiments/regression/](experiments/regression/) | 驾驶能力准入、原生执行归档、付费轨迹复算与同谱系回归修复链 |

## 运行环境与来源核验

`tests/driving_envs/__init__.py` 使路线测试以 `tests.driving_envs.metadrive` 导入，避免测试包占用模拟器的顶层名称 `metadrive`。

本地具备锁定运行环境后，使用以下命令在 `MetaDrive 0.4.3` 和 `Panda3D 1.10.13` 下核验原生场景、缓存诊断与策略加载。该命令覆盖普通环境中因版本条件跳过的用例。

```powershell
& .\cache\metadrive_agents\runtime\Scripts\python.exe -B -m pytest -q --import-mode=importlib `
    tests/experiments/benchmark_validation/test_naturalistic_pool.py `
    tests/experiments/benchmark_validation/test_coupled_traffic.py `
    -k "native or cached_diagnostic or coptidice_staged_checkout"
```

遇到 `Changed bank inputs` 或 `Changed bank protocol` 时，先用 `source_contract_matches` 核对 `naturalistic_gmm_bank.code_hashes()` 与 `results/manifold_transfer/naturalistic_gmm/bank_registration.json` 中的 `code_sha256`，再检查模型、先导登记与环境版本。若工作区源码已变更，在隔离目录用登记版本复测，保留现有修改、原始登记和回执。
