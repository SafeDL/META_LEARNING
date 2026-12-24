# MetaDrive 平台采集、准入与轨迹核验

本目录管理锁定 `MetaDrive 0.4.3 + Panda3D 1.10.13` 运行时的初始化、道路拓扑配置（`SrS`、`SX`、`SSrS`、`O`）、冲突路线生成、原生闭环轨迹执行与连续 `RSS` 安全裕度独立复算。[实验总览](../../README.md) · [MetaDrive 科研回放](../../../figures/scene_replays/README.md)

| 模块 | 职责 |
|---|---|
| [gate_zero.py](gate_zero.py) · [scenes.py](scenes.py) | 锁定物理运行时初始化、固定种子拓扑构造与冲突路线出生配置 |
| [rollout.py](rollout.py) · [feedback.py](feedback.py) · [audit_feedback.py](audit_feedback.py) | 原生闭环执行、包络净距测量与离线轨迹 `RSS` 裕度逐帧复算 |
| [qualification.py](qualification.py) · [external_baselines.py](external_baselines.py) | 被测 ADS 空路能力准入与平台对照接口 |
