# 论文图件与场景回放

论文静态图统一为 183 mm 双栏宽、300 dpi PNG。示意图、定量结果和场景回放有独立生成入口。共用的导出程序使用 Matplotlib Agg 核查面板边缘、文字字号、越界和重叠，并记录 PNG 的像素尺寸与分辨率。静态画面读取封存数据，动画沿用各平台的记录时钟。 [PNG 导出](export.py) · [正式图件](../../figures/manuscript/)

| 入口 | 输出或用途 |
|---|---|
| `python -B -m experiments.plotting.low_rate_confirmation` | 六场独立确认的发现曲线、配对差、总命中与支撑外召回、固定预测、组件图。[先导、复测与回放命令](../low_rate/README.md) · [低率实验结果与图件](../../results/low_rate/summary.md) · [审校数据](../../results/low_rate/figures/) |
| `python -B -m experiments.plotting.paper_figures` | 读取 ATBD 与稀疏碰撞场景的封存结果，生成六张主图和 `figures/paper/README.md` 索引。 |
| `python -B -m experiments.plotting.schematics` | 历史迁移动机和 RSS 场景几何两张 PNG。[示意图入口](schematics.py) |
| `python -B -m experiments.plotting.evaluation` | 双平台预测、发现、消融、固定套件回归和诊断等 16 张定量 PNG。[定量图入口](evaluation/__main__.py) |
| `python -B -m experiments.plotting.replays` | 两张平台场景图、一张配对关键帧图和八段带记录时序的 GIF。 [回放入口](replays/__main__.py) · [回放图注](../../figures/scene_replays/README.md) |
| `python -B -m experiments.plotting.discovery_evidence` | 从完整付费账本、原生执行和正式报告提取定量绘图数据。 [证据提取](discovery_evidence.py) |

示意图需要 `matplotlib` 与 `Pillow`。定量图在实验环境中读取配对矩阵、紧凑绘图证据及 HighwayEnv 封存执行库。场景回放使用 [MetaDrive 的固定环境](../metadrive_transfer/README.md) 和两平台的封存执行库。 [记录读取](replays/data.py) · [米制地图](replays/artwork.py) · [HighwayEnv 原生二维画面](replays/highway_camera.py) · [MetaDrive 原生相机](replays/metadrive_camera.py)

| 阅读主题 | 对应图件 |
|---|---|
| 少反馈预测与预算发现 | [HighwayEnv 预测](../../figures/manuscript/risk_prediction.png) · [MetaDrive 预测](../../figures/manuscript/metadrive_risk_prediction.png) · [HighwayEnv 发现](../../figures/manuscript/highway_discovery.png) · [MetaDrive 发现](../../figures/manuscript/metadrive_discovery.png) · [外部对照](../../figures/manuscript/external_controls.png) |
| 联合反馈与负迁移诊断 | [消融](../../figures/manuscript/joint_feedback_ablation.png) · [权重与 NLL](../../figures/manuscript/weight_and_nll_evolution.png) · [覆盖分析](../../figures/manuscript/coverage_attribution.png) · [反应式交通与开销](../../figures/manuscript/reactive_traffic_and_scaling.png) |
| 回归复测与原生场景 | [固定套件复测](../../figures/manuscript/fixed_suite_regression.png) · [关键帧配对](../../figures/manuscript/collision_keyframes.png) · [回放图注](../../figures/scene_replays/README.md) |

更新正式图件后登记新图件和审校摘要，再做只读核验。

```sh
python -B -m experiments.joint_likelihood --write-manifest
python -B -m experiments.joint_likelihood --check-ledgers
```

## 自适应迁移扩展图件

两条 Stage 3 正式回放和物理库齐备后，使用 `python -B -m experiments.adaptive_transfer.release verify` 复核新证据，再用 `seal` 发布 `results/adaptive_transfer/completion.json`。封存程序核对回执、付费账本与物理库摘要，并由完整回执重算配对统计。已封存的 `results/unified_ablation/` 清单供追溯。

图源数据和审校 JSON 写入 `results/adaptive_transfer/manuscript_evidence/`。[证据封存入口](../adaptive_transfer/release.py)
