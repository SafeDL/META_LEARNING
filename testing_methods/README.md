# 失效发现与回归测试核心算法

本目录实现多源历史风险流形迁移框架与全部外部对比/消融方法。各方法在有限具体场景候选池中按序选择测试用例，并以仿真平台原生碰撞为发现目标；评估进程持有完整目标真值，选择器仅接收公开场景参数、获准开放的历史档案以及 [QueryLedger](../experiments/query.py) 逐次揭示的目标反馈。

| 位置 | 职责 |
|---|---|
| [manifold_transfer/](manifold_transfer/) | **现役主方法**：离线风险流形先验与在线残差适配（[posterior.py](manifold_transfer/posterior.py)）、统一测试选例入口（[selection.py](manifold_transfer/selection.py)）、多策略主动搜索与自然驾驶倾斜采集（[search.py](manifold_transfer/search.py)）、Lazy-Nyström 低秩扩展（[scaling.py](manifold_transfer/scaling.py)） |
| [baselines/](baselines/README.md) | 外部文献与工程对照：Huang-BO-RF、HyperBO、ATSLG、RGPE-Mean、ScenarioFuzz、Target-only / Pooled GP 及回归排序基线（SDC-Scissor、DETOUR、SPECTRE、Birchler） |
| [adaptive_transfer/](adaptive_transfer/) | 跨源迁移核构造与共享表示辅助模块 |
| [common/](common/) | 历史响应档案、来源指纹、域校验、Newton–Laplace 推断与 Gauss–Hermite 概率积分 |
| [history_transfer/](history_transfer/README.md) | 历史联合似然推断基线与兼容共享模块（供历史账本复核与基线对比调用） |
| [selection.py](selection.py) | 共同初始化前缀校验与统一查询执行接口 |

[实验入口](../experiments/README.md) · [正式结果与证据](../results/README.md)
