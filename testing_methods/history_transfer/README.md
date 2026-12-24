# 共享–专属联合似然基础模块

本目录提供多源历史响应迁移框架所复用的共享–专属双输出深度核、条件后验与历史留出校准基础组件，供 [主方法](../manifold_transfer/) 和 [基线](../baselines/) 共同调用。

| 环节 | 实现模块 |
|---|---|
| 共享–专属双输出核 | 共享过程与专属过程采用 Matérn-5/2 核；历史原生碰撞采用 Bernoulli 观测，历史连续 RSS 裕度采用 Gaussian 观测。[shared_private.py](shared_private.py) · [joint_likelihood.py](joint_likelihood.py) · [inference.py](inference.py) |
| 历史留出校准 | 留出一个历史 ADS 并从其余历史来源同步剔除对应验证具体场景，按留出碰撞 NLL 校准离线核与权重参数。[calibration.py](../../experiments/comparisons/joint_likelihood/calibration.py) |
| 冻结表征残差适配 | 冻结离线共享映射，基于已付费反馈对低维残差核参数执行精确阻尼 Newton–Laplace 推断。[joint_learning.py](joint_learning.py) · [inference.py](inference.py) |
| 对照选择器与测试 | [joint_selection.py](../baselines/joint_selection.py) · [supplemental_selection.py](../baselines/supplemental_selection.py) · [tests/history_transfer/](../../tests/history_transfer/) |
