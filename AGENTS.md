# 多源历史响应迁移与联合反馈自动驾驶失效测试

## 1. 项目与目录

HRT-JF 利用多个自动驾驶系统（ADS）的历史响应，在有限查询预算下发现目标 ADS 的碰撞用例
| 入口 | 职责与维护边界 |
|---|---|
| [testing_methods/](testing_methods/README.md) | HRT-JF、对照方法与共享推断逻辑 |
| [experiments/](experiments/README.md) | 场景库、查询隔离、校准、评估与证据核验 |
| [controllers/](controllers/README.md) · [simulator/](simulator/README.md) | ADS 控制器、原生动力学、观测与执行记录 |
| [tests/](tests/README.md) | 按模块选择数值、接口、账本与统计测试 |
| [results/](results/README.md) | 保存登记、原生真值、权重、付费账本和报告。清理前先按[清洁规范](docs/CLEAN.md)核对受保护文件 |
| [figures/](figures/) | 按用途存放静态图、截图和回放动画。绘图数据与审校记录留在对应结果目录 |

## 2. 环境与常用检查

在仓库根目录使用 Python 3.10 及以上版本。测试使用 `conda activate metadrive` 环境。