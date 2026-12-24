# 有限预算失效选例方法

本文提出的方法是 **多源历史风险流形迁移**。正式选例入口为 [manifold_transfer/selection.py 的 select](manifold_transfer/selection.py)，论文表格标为 `Ours`，实验记录使用 `manifold`。复现实验配置见 [lock.py](../experiments/manifold_transfer/lock.py)。

| 阅读顺序 | 对应实现 |
|---|---|
| 1. 离线学习跨系统共享的风险表示，分别建立各源的风险先验 | [历史核与来源先验](history_transfer/joint_likelihood.py) · [历史训练](history_transfer/joint_learning.py) |
| 2. 用已付费的目标碰撞反馈适配残差与来源权重 | [Model](manifold_transfer/posterior.py) · [Gate](manifold_transfer/selection.py) |
| 3. 区分预测不确定性与可通过查询减少的不确定性，决定下一次查询 | [decompose、acquire 与 select](manifold_transfer/selection.py) |

[manifold_transfer/](manifold_transfer/) 还包含 [消融](manifold_transfer/ablations.py)、[主动搜索变体](manifold_transfer/search.py) 和 [低秩扩展](manifold_transfer/scaling.py)。**对比方法统一从 [baselines/](baselines/README.md) 查找**，包括外部基线和本项目的静态先验、联合反馈与排序先验对照。

## 共用组件

[common/](common/) 提供响应档案、数值推断和概率积分。[selection.py](selection.py) 校验初始化前缀并处理并列选择。[history_transfer/](history_transfer/README.md) 提供共用核与推断模块。[adaptive_transfer/online.py](adaptive_transfer/online.py) 仅决定何时更新后验。这两个包的导入路径写入了冻结的后验源码，均不代表单独参评的方法。
