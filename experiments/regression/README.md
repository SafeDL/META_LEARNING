# 同谱系策略更新固定套件回归

PPO、Continual DQN、Social Attention DDQN 和 Continuous SAC 每种包含四场景、三轮复测。相邻版本以检查点摘要区分权重是否更新。原生库固定 2,000 个坐标，HRT-JF 和外部对照共用任务前缀。回放停止于达到 90% 当前碰撞召回并完成至少 500 次查询，另报告前 100 次发现的本轮新增碰撞。[四策略正式结果](../../results/unified_ablation/fixed_suite_regression/paired_results.md)

| 模块 | 职责 |
|---|---|
| [matrix.py](matrix.py) · [statistics.py](statistics.py) | 四策略 48 项固定套件回归统一调度与配对统计汇总 |
| [ppo_reference.py](ppo_reference.py) | PPO 首轮修复参考对账（与封存 Two-Stage 账本配对比较） |
| [sac_regression.py](sac_regression.py) · [sac_repair.py](sac_repair.py) · [sac_suite.py](sac_suite.py) | Continuous SAC 策略修复链、固定套件封存与单响应核训练 |
| [fixed_inputs.py](fixed_inputs.py) · [fixed_replay.py](fixed_replay.py) · [fixed_report.py](fixed_report.py) | 固定套件坐标冻结、付费回放账本与指标评分接口 |
| [dqn_learning.py](dqn_learning.py) · [dqn_evaluation.py](dqn_evaluation.py) · [repair.py](repair.py) | Continual DQN 修复、重演与原生响应采集 |
| [run_fixed.py](run_fixed.py) · [execution.py](execution.py) · [audit.py](audit.py) · [preflight.py](preflight.py) · [protocol.py](protocol.py) · [queries.py](queries.py) | 固定套件计量执行、预检门控、可续跑查询与审计 |

```powershell
python -B -m experiments.regression.matrix --sealed-only --workers 6
python -B -m experiments.regression.matrix --workers 8
python -B -m experiments.regression.ppo_reference
```
