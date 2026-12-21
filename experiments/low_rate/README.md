# 低碰撞率逻辑场景建库与平台 B 封存真值接口

本目录提供平台 B（`MetaDrive`）核心低碰撞率功能场景的参数域定义、互斥具体场景抽样、盲筛登记、空路能力核验与原生执行银行读取接口，供 [experiments/manifold_transfer/](../manifold_transfer/) 复算与扩展基准调用。[实验总览](../README.md) · [结果索引](../../results/README.md)

| 模块 | 职责 |
|---|---|
| [design.py](design.py) · [confirmation_design.py](confirmation_design.py) · [merge_design.py](merge_design.py) | 逻辑场景参数域、分层压力抽样与互斥具体场景登记 |
| [metadrive.py](metadrive.py) · [confirmation_bank.py](confirmation_bank.py) · [route_checks.py](route_checks.py) | 锁定 `MetaDrive 0.4.3` 场景路线生成、原生执行采集与封存真值读取 |
| [highway.py](highway.py) · [merge_bank.py](merge_bank.py) · [merge_strata.py](merge_strata.py) | HighwayEnv 扩展交互场景参数与分层真值校验接口 |
| [scoring.py](scoring.py) · [matrix.py](matrix.py) · [ramp_models.py](ramp_models.py) | 历史支撑划分支撑掩码、模型加载与配对评分工具 |
