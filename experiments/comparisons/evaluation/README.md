# 双平台配对评估与公平对照辅助模块

本目录保留原配对协议的验收、计时、评分和账本核验工具。少反馈预测采用共同反馈顺序与固定留出集，主动发现采用共同初始化前缀与固定预算。论文的正式对照由 [banks.py](../../manifold_transfer/banks.py) 登记，HighwayEnv 的 GP50、Standardized Pooled GP 和 RGPE-Mean 通过 [highway_baselines.py](../../manifold_transfer/highway_baselines.py) 隔离重放。复算论文主表可直接运行 [统计检查](../../manifold_transfer/paper_statistics.py)，无需运行本目录的旧对照实验。

| 模块 | 职责 |
|---|---|
| [blind_target.py](blind_target.py) · [confirmation.py](confirmation.py) · [cohort_scoring.py](cohort_scoring.py) · [replay.py](replay.py) | 跨范式目标验收回放、配对统计评分与账本复核 |
| [timing.py](timing.py) | 测量 HighwayEnv 预热后第 21–50 次查询的选择和适配耗时，供五种子配对评估核验 |
| [fair_controls.py](fair_controls.py) · [ablation_replay.py](ablation_replay.py) · [cohort_results.py](cohort_results.py) | Target-only GP（50 步）、Standardized Pooled GP 与消融对照回放及汇总 |
| [metadrive_replay.py](metadrive_replay.py) · [metadrive_controls.py](metadrive_controls.py) · [metadrive_sensitivity.py](metadrive_sensitivity.py) · [metadrive_summary.py](metadrive_summary.py) | MetaDrive 封存执行库回放、非 GP 对照接口与敏感性复算 |
