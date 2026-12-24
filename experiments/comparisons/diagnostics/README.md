# 机制诊断、反应式交通与计算开销

本目录承接论文的机理分析、反应式交通泛化检验、独立物理核测速与资源汇总，并在只读核验后生成补充总览。[现行效率对比](../../../results/reports/discovery/controlled_timing.md)

| 模块 | 职责 |
|---|---|
| [mechanisms.py](mechanisms.py) | 历史覆盖归因、分支数缩放、在线参数敏感性与显式/隐式梯度对照 |
| [reactive_traffic.py](reactive_traffic.py) | 脚本交通与反应式 IDM 切入对比门控、物理采集与冻结模型评估 |
| [timing.py](timing.py) · [timing_diagnosis.py](timing_diagnosis.py) | 温启动早期发现与物理核绑定的显式/隐式求解耗时、Newton 迭代统计 |
| [resources.py](resources.py) | 汇总离线训练、在线自适应与 GPU 显存开销（不重跑模型） |
| [verification.py](verification.py) | 核验 32 个阶段一模型、全部补充实验账本与报告后写出总览 |

```powershell
python -B -m experiments.comparisons.diagnostics.timing_diagnosis
python -B -m experiments.comparisons.diagnostics.resources
python -B -m experiments.comparisons.diagnostics.verification
```
