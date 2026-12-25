# 双平台配对评估与公平对照辅助模块

本目录衔接冻结先验模型、双平台原生执行库与外部对照回放逻辑。少反馈预测采用共同反馈顺序与固定留出集，主动发现采用共同初始化前缀与固定预算，供 [experiments/manifold_transfer/](../../manifold_transfer/) 统一调度与账本复算。[实验总览](../../README.md) · [算法总览](../../../testing_methods/README.md)

| 模块 | 职责 |
|---|---|
| [blind_target.py](blind_target.py) · [confirmation.py](confirmation.py) · [cohort_scoring.py](cohort_scoring.py) · [replay.py](replay.py) | 跨范式目标验收回放、配对统计评分与账本复核 |
| [timing.py](timing.py) | 测量 HighwayEnv 预热后第 21–50 次查询的选择和适配耗时，供五种子配对评估核验 |
| [fair_controls.py](fair_controls.py) · [ablation_replay.py](ablation_replay.py) · [cohort_results.py](cohort_results.py) | Target-only GP（50 步）、Standardized Pooled GP 与消融对照回放及汇总 |
| [metadrive_replay.py](metadrive_replay.py) · [metadrive_controls.py](metadrive_controls.py) · [metadrive_sensitivity.py](metadrive_sensitivity.py) · [metadrive_summary.py](metadrive_summary.py) | MetaDrive 封存执行库回放、非 GP 对照接口与敏感性复算 |
