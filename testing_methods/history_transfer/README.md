# HRT-JF 的历史先验与在线失效发现

HRT-JF 对每种场景离线拟合一次共享–专属双输出深度核，再分别对各历史 ADS 的闭环记录条件化。在线选择器接收公开候选坐标、分来源后验以及当前任务的已付费反馈。原生碰撞标签定义失效，轨迹派生 RSS 距离裕度提供同次执行的连续观测。 [论文稿](../../manuscript/中文修订稿_v10.docx)

| 环节 | 实际设计 |
|---|---|
| 分来源联合先验 | 共享过程与两个专属过程使用 Matérn-5/2 核。碰撞采用 Bernoulli 观测，历史标准化 RSS 采用 Gaussian 观测。每个来源保留候选逐点双通道均值和 2×2 协方差块，跨通道项乘以共享加载的绝对值，保持两边际块。 [共享–专属核](shared_private.py) · [似然与先验](joint_likelihood.py) · [联合后验](inference.py) |
| 历史留出校准 | 每折留出一个历史 ADS，并从其他各来源排除该折的 51 个验证坐标。按平均下一次碰撞 NLL 选择训练权重 `lambda_r` 和序贯评分权重 `lambda_w`，封存值均为 0.1。 [校准入口](../../experiments/joint_likelihood/calibration.py) · [冻结权重](../../results/lifelong_transfer/joint_likelihood/evidence_weights.json) |
| 在线目标残差 | 共享表征冻结，对已付费前缀每次从基础核重新拟合六个标量，执行十步 Adam。深度特征残差学习率为 0.003，原始特征纯目标分支为 0.01，计算精度为 float64。 [训练与残差适配](joint_learning.py) · [参数定义](inference.py) |
| 分支评分与选例 | 两条纯目标分支分别使用深度和原始特征。历史组、深度纯目标和原始纯目标的初始权重为 0.675、0.225 和 0.100。按查询前碰撞与加权 RSS 边际对数似然更新分支权重。Risk-UCB 使用组内预测方差与分支间分歧，均值贪心使用同一联合模型。 [选择器](joint_selection.py) |
| 同谱系固定套件 | 相邻轮次的历史输入与固定候选坐标隔离。评估端按当前碰撞召回确定终止位置，并与前代原生标签比较以识别新增碰撞。[回归入口](../../experiments/regression/matrix.py) · [配对统计](../../experiments/regression/statistics.py) |

`supplemental_selection.py` 实现放宽在线参数及历史覆盖干预。隐式梯度和显式梯度共用同一证据定义，查询顺序和耗时按同负载诊断比较。 [补充选择器](supplemental_selection.py) · [隐式证据报告](../../results/unified_ablation/supplement/diagnostics/implicit_evidence.md) · [参数敏感性](../../results/unified_ablation/supplement/diagnostics/online_parameters.md)

```sh
python -B -m pytest tests/history_transfer -q
python -B -m experiments.joint_likelihood --check-ledgers
```
