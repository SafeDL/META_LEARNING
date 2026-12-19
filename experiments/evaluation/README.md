# 双平台配对评估与公平对照

本目录衔接冻结模型、原生执行库和论文的目标任务。少反馈预测使用共同反馈顺序和固定留出集，主动发现使用共同前缀和固定查询预算。HighwayEnv 为 12 ADS × 4 场景，MetaDrive 为 6 ADS × 4 拓扑。[历史迁移实现](../../testing_methods/history_transfer/README.md) · [全量只读核验](../README.md#封存结果复现)

### 低碰撞率和剩余发现空间的只读复算

从仓库根目录运行 `python -B -m experiments.evaluation.discovery_headroom`。仅用 Python 标准库和已有统计函数。核对双平台五臂的 1,800 份发现回执、各自账本和共同前缀，按候选库碰撞率、场景与 HighwayEnv 来源家族分解结果。另从回归汇总复算实质换权任务及含新增碰撞子集。仅输出到终端，不运行选择器。该分析使用评估端的完整库计数，不能作为在线输入。

`low` 为非零且低于 10%，`other` 为至少 10%，`zero` 单列。`RSS mask` 复用原稀疏预测掩码。各分组有重叠。`D`、`D50`、`AUC` 分别为 HRT-JF 相对 50 步 GP 的终态、前 50 次命中和发现曲线面积差。`room_H`、`room_GP` 是扣除 20 次共同初始化后各自距理论命中上限的差。`vs_offline` 比较联合预训练后仅在线使用碰撞的版本。

## 盲测与双平台复现

Continuous SAC 的前瞻盲测按场景、种子和反馈模式保存发现与预测账本。[盲测](blind_target.py) · [门控裁决](confirmation.py) · [配对评分](cohort_scoring.py) · [基础回放](replay.py)

```powershell
python -B -m experiments.evaluation.blind_target
```

## 共用候选的 GP 对照与消融

公平 GP 使用联合模式冻结权重和历史 RSS 标准化。Target-only GP 在原始特征上只拟合付费目标响应，强对照每个前缀优化 50 步。Standardized Pooled GP 合并历史与付费目标响应，CUDA 单任务串行执行六标量十步适配。两个平台均报告仅碰撞在线更新、冻结权重和同一联合模型的均值贪心。[公平 GP 对照](fair_controls.py) · [消融](ablation_replay.py) · [RGPE](rgpe.py) · [汇总](cohort_results.py) · [敏感性](metadrive_sensitivity.py)

```powershell
$highway = 'car_following_braking_onset', 'cut_in_onset', 'cut_out_rear_gap', 'side_encroachment'
$metadrive = 'ramp_merge', 'roundabout_yield', 'unsignalized_intersection', 'curve_following'
foreach ($scene in $metadrive) {
    python -B -m experiments.evaluation.metadrive_replay $scene
}
foreach ($mode in 'target_only_unfrozen_50', 'standardized_pooled_gp') {
    python -B -m experiments.evaluation.fair_controls $mode @highway
    python -B -m experiments.evaluation.fair_controls $mode @metadrive
}
foreach ($platform in 'highway', 'metadrive') {
    python -B -m experiments.evaluation.ablation_replay $platform
}
python -B -m experiments.evaluation.metadrive_controls ramp_merge roundabout_yield unsignalized_intersection --methods static_prior --unified-static
python -B -m experiments.evaluation.metadrive_sensitivity
python -B -m experiments.evaluation.cohort_results highway
python -B -m experiments.evaluation.cohort_results metadrive
python -B -m experiments.evaluation.cohort_results finalize
```

MetaDrive 扩建及弯道非 GP 对照依赖资格、坐标冻结、物理库和逐拓扑回放。[平台建库](../metadrive_transfer/README.md) · [逐拓扑回放](metadrive_replay.py) · [非 GP 对照](metadrive_controls.py) · [扩建结果复算](metadrive_summary.py)
