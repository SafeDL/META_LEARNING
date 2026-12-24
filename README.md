# 多源历史风险流形迁移自动驾驶闭环失效测试

本项目围绕**多源历史响应风险流形迁移、在线残差适配与有限预算主动失效发现/回归测试**，在标准逻辑场景固定、具体场景（测试用例）严格互斥且禁止补测历史系统的条件下，利用多个自动驾驶系统（ADS）的历史测试档案，在受限仿真查询预算与共同物理时间窗内高效发现目标 ADS 的高风险碰撞用例。

## 核心方法概览

1. **离线风险流形与分源先验提炼：** 联合建模历史来源的原生碰撞标签与连续 `RSS` 安全裕度，学习跨系统共享的风险表征与各来源专属的失效先验，通过逐点边际先验接口规避多源合池偏差。
2. **在线单通道残差适配与对称门控：** 在线阶段仅接入目标原生碰撞反馈，采用两层对称 `Fixed-Share` 门控动态分配历史迁移族与纯目标分支族（共享表征目标分支与原始特征目标分支）的权重，保持退路先验份额不随历史源数量增加而被稀释。
3. **异方差先验块金解耦的有限视野主动搜索：** 保留完整分支后验方差用于碰撞概率预测与门控评分，仅以可约在线残差方差与跨源风险分歧构造潜风险空间的探索奖励，并随剩余预算退火以兼顾早期碰撞发现与参数空间碰撞簇覆盖；长预算回归场景提供可选的惰性低秩加速后端。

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
| [tests/](tests/README.md) | 数值正确性、查询隔离、账本核验、配对统计、来源登记与图件契约测试 |

## 环境与常用命令

- **常规测试与定量分析：** 在仓库根目录使用 Python 3.10 及以上版本与 `metadrive` 环境执行：

  ```powershell
  conda activate metadrive
  python -B -m pytest -q
  ```

- **论文静态图件导出：** 生成 11 张非 Panda3D 的 `300 dpi PNG` 主图并同步输出源数据与排版审校 JSON：

  ```powershell
  python -B -m experiments.plotting.manuscript
  ```

- **MetaDrive 3D 场景回放渲染：** 使用锁定的 `MetaDrive 0.4.3 + Panda3D 1.10.13` 运行时进行零步进原生画面回放：

  ```powershell
  cache\metadrive_agents\runtime\Scripts\python.exe -B -m experiments.plotting.manuscript.metadrive_replays
  cache\metadrive_agents\runtime\Scripts\python.exe -B -m experiments.plotting.manuscript.naturalistic_gmm_replays
  ```

- **维护规范：** 清理与命名遵循 [docs/CLEAN.md](docs/CLEAN.md)，长期约束与对外表述规范遵循 [docs/INVARIANTS.md](docs/INVARIANTS.md)，研究路线与实验记录分别见 [docs/RESEARCH.md](docs/RESEARCH.md) 和 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。
