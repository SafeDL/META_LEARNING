# 同谱系策略更新固定套件回归

本目录封装 HighwayEnv 同谱系策略演进（`PPO`、`DQN`、`Social-DDQN`、`SAC`）固定测试套件（2,000 个具体场景，20 次共同初始化前缀）的原生执行归档、相邻检查点哈希区分、付费账本回放与指标计算（`Q90`、`AUC@500`、早期新增碰撞 `new@100`），供 [experiments/manifold_transfer/regression_recent.py](../../manifold_transfer/regression_recent.py) 与 [lazy_nystrom_scaling.py](../../manifold_transfer/lazy_nystrom_scaling.py) 统一调用。

| 模块 | 职责 |
|---|---|
| [matrix.py](matrix.py) · [statistics.py](statistics.py) | 固定套件回归调度与配对统计接口 |
| [ppo_reference.py](ppo_reference.py) | PPO 演进检查点封存账本对账 |
| [sac_regression.py](sac_regression.py) · [sac_repair.py](sac_repair.py) · [sac_suite.py](sac_suite.py) | SAC 修复演进链、固定套件封存与单响应核构建 |
| [fixed_inputs.py](fixed_inputs.py) · [fixed_replay.py](fixed_replay.py) · [fixed_report.py](fixed_report.py) | 固定套件具体场景冻结、付费回放账本与指标评分接口 |
| [dqn_learning.py](dqn_learning.py) · [dqn_evaluation.py](dqn_evaluation.py) · [repair.py](repair.py) | DQN 修复演进、重演与原生响应采集 |
| [run_fixed.py](run_fixed.py) · [execution.py](execution.py) · [audit.py](audit.py) · [preflight.py](preflight.py) · [protocol.py](protocol.py) · [queries.py](queries.py) | 固定套件计量执行、预检门控、可续跑查询与审计 |
