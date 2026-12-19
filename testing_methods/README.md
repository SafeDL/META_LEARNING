# 失效发现与回归选例算法

各方法在有限候选库中确定执行顺序，并以原生碰撞为发现目标。评估进程持有完整候选真值，选择器子进程接收公开坐标、获准开放的历史档案以及 [QueryLedger](../experiments/query.py) 已揭示的目标反馈。

| 位置 | 职责 |
|---|---|
| [history_transfer/](history_transfer/README.md) | HRT-JF 的共享–专属双输出核、分来源后验、冻结表征残差、查询前边际似然加权和碰撞选例 |
| [baselines/](baselines/README.md) | 纯目标与池化 GP、RGPE、场景图搜索、主动代理和固定套件排序等比较方法 |
| [common/response.py](common/response.py) | 历史响应档案、来源指纹、域校验和核平滑风险代理 |
| [common/gp_classifier.py](common/gp_classifier.py) · [common/gp_laplace.py](common/gp_laplace.py) · [common/classification.py](common/classification.py) | 分类核与阻尼 Newton–Laplace 推断、碰撞概率的 Gauss–Hermite 求积 |
| [selection.py](selection.py) | 共同前缀校验与静态排序的统一查询入口 |

[实验入口](../experiments/README.md) · [正式结果与证据](../results/README.md)
