# 多源历史风险流形迁移自动驾驶闭环失效测试

项目研究如何利用多个自动驾驶系统（ADS）的历史测试档案，在有限闭环仿真预算下发现目标系统的碰撞用例。历史库和目标库采用相同的逻辑场景，具体用例互不重合。测试期间禁止在目标用例上补测历史系统。双平台宽域基准覆盖 74 项任务、20 套目标 ADS。四域自然驾驶条件切片有 48 项任务，其中 42 项存在碰撞。两组分别统计。

## 核心方法概览

1. **分离迁移两类历史知识。** 用历史碰撞标签与连续 `RSS` 安全裕度学习跨系统共享的场景风险表征，并为每个来源单独估计失效先验。
2. **根据目标反馈调整迁移权重。** 在线仅使用目标系统的原生碰撞反馈更新残差模型。两层对称 `Fixed-Share` 门控根据查询前的预测表现调整各分支权重，纯目标分支的先验份额不随历史源增多而下降。

选例实验考察探索奖励如何影响碰撞发现和碰撞簇覆盖。概率预测与门控使用完整后验方差，探索奖励使用可约残差方差与分支均值分歧，并随剩余预算退火。长预算回归另有惰性 Nyström 加速实现。

## 论文证据

主方法维持历史留一裁决选定的冻结配置。固定预算下以共同前缀后的 AURC 评价发现效率，同时报告参数空间碰撞簇覆盖。换权回归分开统计残留与新增碰撞。自然驾驶条件切片与宽域暴露加权分别检验分布变化和选例目标变化。

[主实验与补充材料取数](results/README.md) · [实验入口](experiments/README.md) · [图件与稿件图号](figures/README.md)

## 目录结构

| 目录 | 职责说明 |
|---|---|
| [testing_methods/](testing_methods/README.md) | 所提流形迁移核心算法（离线流形先验、在线残差后验、主动搜索与 Nyström 加速）及外部对比基线 |
| [experiments/](experiments/README.md) | 逻辑场景参数空间、查询账本隔离、双平台（HighwayEnv / MetaDrive）评估、自然驾驶校准与论文图件脚本 |
| [controllers/](controllers/README.md) | 被测 ADS 控制器登记、实现、冻结权重与运行时契约 |
| [driving_envs/](driving_envs/README.md) | HighwayEnv 与 MetaDrive 驾驶环境封装、原生动力学、遮挡观测与路线几何 |
| [natural_dataset/](natural_dataset/README.md) | 四域自然驾驶数据集（`highD`、`exiD`、`inD`、`rounD`）说明与已封存预处理观测输入边界 |
| [results/](results/README.md) | 正式实验报告（按研究问题分组）、冻结配置、准入审计、来源凭据与本地原生真值库索引 |
| [figures/](figures/README.md) | 论文正式 `300 dpi PNG` 静态图件与双平台零步进场景回放 GIF |
| [scripts/](scripts/) | 本机与 Colab 间的隔离打包、非破坏性传输与分片核验，按[工作流](docs/colab_workflow.md)使用 |
| [tests/](tests/README.md) | 数值正确性、查询隔离、账本核验、配对统计、来源登记与图件契约测试 |

## 环境与常用命令

在仓库根目录使用 Python 3.10 及以上版本。运行测试后，具备本地封存资料的工作区可用最后一条命令只读复算论文统计。

```powershell
conda activate metadrive
python -B -m pytest -q
python -B -m experiments.manifold_transfer.paper_statistics
```

复算范围和原始回执缺口见 [结果索引](results/README.md)。复算不会启动重放、训练或物理仿真。保留 `cache/` 下的策略依赖、锁定运行时和实验登记清单，以及 `results/` 下未纳入 Git 的原生真值、模型和付费回执。

## 论文图件

在 `metadrive` 环境按正文图序导出图 1、4–13 及补图 S1、S2，同步输出源数据与排版审校 JSON。图 2、3 使用作者原图，S3 随原生回放单独生成。常规出图使用封存的原生视图，无需启动 Panda3D。

```powershell
python -B -m experiments.plotting.manuscript
```

MetaDrive 原生画面回放使用锁定的 `MetaDrive 0.4.3 + Panda3D 1.10.13` 运行时，渲染时不推进物理状态。

```powershell
cache\metadrive_agents\runtime\Scripts\python.exe -B -m experiments.plotting.manuscript.metadrive_replays
cache\metadrive_agents\runtime\Scripts\python.exe -B -m experiments.plotting.manuscript.naturalistic_gmm_replays
```

## 研究与维护

[研究路线](docs/RESEARCH.md) · [实验记录](docs/EXPERIMENTS.md) · [项目不变量](docs/INVARIANTS.md) · [清洁规范](docs/CLEAN.md)
