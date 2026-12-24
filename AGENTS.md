# 多源历史风险流形迁移自动驾驶闭环失效测试

## 1. 项目与目录

本项目围绕**多源历史响应风险流形迁移、在线残差适配与有限预算主动失效发现/回归测试**，利用多个自动驾驶系统（ADS）的历史测试档案，在受限仿真查询预算下高效发现目标 ADS 的高风险与高自然驾驶暴露碰撞测试用例。

| 入口 | 职责与维护边界 |
|---|---|
| [testing_methods/](testing_methods/README.md) | 所提流形迁移核心算法（离线流形先验、在线残差后验、主动搜索与 Nyström 加速）及外部对比基线 |
| [experiments/](experiments/README.md) | 逻辑场景参数空间、查询账本隔离、双平台（HighwayEnv / MetaDrive）评估、自然驾驶校准与论文图件 |
| [controllers/](controllers/README.md) · [driving_envs/](driving_envs/README.md) | 被测 ADS 控制器、原生动力学、遮挡观测与闭环轨迹执行记录 |
| [natural_dataset/](natural_dataset/README.md) | 四域自然驾驶数据与已封存预处理观测数组（供论文复算与联合 GMM 校准读取） |
| [tests/](tests/README.md) | 数值正确性、查询隔离、账本核验、配对统计与论文图件契约测试 |
| [results/](results/README.md) | 封存登记、双平台原生真值库、模型权重、付费查询账本、自然驾驶密度与图件审校记录（清理前核对 [清洁规范](docs/CLEAN.md)） |
| [figures/](figures/README.md) | 论文正式 `300 dpi PNG` 静态图件与双平台零步进轨迹回放 GIF |

## 2. 环境与常用检查

- 在仓库根目录使用 Python 3.10 及以上版本，常规测试与定量绘图使用 `conda activate metadrive` 环境（`python -B -m pytest ...`）。
- `MetaDrive` 3D 回放与原生画面渲染使用锁定的 `cache\metadrive_agents\runtime\Scripts\python.exe`（`MetaDrive 0.4.3 + Panda3D 1.10.13`）。
