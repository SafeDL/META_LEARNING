# 论文结果与复算资料

先读 [双平台主结果](reports/discovery/benchmark_summary.md) 和 [机制与校准实验](reports/mechanisms/mechanism_calibration.md)。论文报告集中在 **[reports/](reports/)**，按研究问题分组。每份报告的同名机器可读结果保存在本地 `manifold_transfer/`，主汇总与等时测速为 JSON，其余为压缩 JSON。

| 研究问题 | 报告 |
|---|---|
| 失效发现与效率 | [主结果](reports/discovery/benchmark_summary.md) · [配对比较](reports/discovery/paired.md) · [MetaDrive 完整基准](reports/discovery/platform_b_expansion.md) · [冷启动](reports/discovery/cold_start.md) · [等时测速](reports/discovery/controlled_timing.md) |
| 回归测试 | [HighwayEnv](reports/regression/regression_recent.md) · [MetaDrive](reports/regression/metadrive_regression.md) · [新增碰撞](reports/regression/regression_novelty.md) · [大规模回归](reports/regression/regression_scaling.md) · [Lazy-Nyström](reports/regression/lazy_nystrom_scaling.md) |
| 方法机制 | [表示与先验分离、源组成、多步校准](reports/mechanisms/mechanism_calibration.md) · [消融](reports/mechanisms/ablations.md) · [平台 B 消融](reports/mechanisms/platform_b_ablations.md) · [采集对比](reports/mechanisms/contest.md) · [门控](reports/mechanisms/antihijack.md) · [筛查](reports/mechanisms/route_screen.md) · [策略比较](reports/mechanisms/upgrade_contest.md) |
| 负迁移与来源干扰 | [失配](reports/robustness/mismatch.md) · [门控](reports/robustness/mismatch_gating.md) · [源库稀释](reports/robustness/dilution_stress.md) |
| 自然驾驶与筛查 | [四域 GMM 基准](reports/naturalistic/naturalistic_gmm_benchmark.md) · [被动暴露](reports/naturalistic/naturalistic_exposure.md) · [倾斜采集](reports/naturalistic/exposure_tilt.md) · [法规场景与停止裁决](reports/naturalistic/standard_benchmark.md) |
| 宽域基准补充实验 | [噪声](reports/robustness/noise_robustness.md) · [高维](reports/robustness/high_dim_stress.md) |

## 两项算法创新与选例实验如何核对

| 论文主张 | 直接检验 | 适用范围 |
|---|---|---|
| 共享表征与分源失效先验分别迁移 | [同骨架干预](reports/mechanisms/mechanism_calibration.md) 分别只保留嵌入、改用原始特征残差。[离线消融](reports/mechanisms/ablations.md) 检查去除历史 RSS 的影响 | 分开报告宽域低碰撞率、范式错配和自然驾驶队列，结合四源配比判断来源组成的影响 |
| 历史联合反馈与目标碰撞反馈的非对称适配 | [门控干预](reports/mechanisms/mechanism_calibration.md) 对照固定初始权重、纯贝叶斯更新与族间动态门控。[失配分层](reports/robustness/mismatch_gating.md) 比较目标碰撞反馈与在线裕度门控 | 同时查看[源库稀释](reports/robustness/dilution_stress.md)、负迁移和最差任务，按队列区分显著差异与区间跨零的结果 |
| 选例实验检验探索奖励中排除历史先验方差的影响 | [采集消融](reports/mechanisms/ablations.md) 对照完整方差、潜均值贪心和概率上置信界，结合[平台 B 消融](reports/mechanisms/platform_b_ablations.md) 核对 | 用[终步干预与多步校准](reports/mechanisms/mechanism_calibration.md) 区分选例效果和概率预测质量，用[主结果](reports/discovery/benchmark_summary.md) 核对预算内收益 |

## 哪些材料随 Git 保存

- 26 份报告、[冻结配置](manifold_transfer/calibration_frozen.json)及摘要、[绘图数据、审校记录与回放索引](manifold_transfer/figure_data/)、[来源凭据](provenance/README.md)和 [SAC 验收记录](lifelong_transfer/qualification/continuous_sac/acceptance.json)及其四份原始 GIF。
- [受控计时](manifold_transfer/controlled_timing.json) 保存逐查询计时和命中曲线。[固定顺序预测开销](manifold_transfer/fixed_prediction_costs.json) 从原始主汇总逐字段提取平台 A、B 的两张资源表，并登记原文件和八份来源的 SHA-256。该表只能复现原始开销汇总，不能还原每次计时。
- [平台 B 盲筛](manifold_transfer/platform_b_expansion/admission_audit.json)、[回归准入](manifold_transfer/metadrive_regression/admission_audit.json)、[初次筛查](manifold_transfer/standard_benchmark/admission_audit.json)、[对称筛查](manifold_transfer/symmetric_benchmark/admission_audit.json)与 [自然驾驶建库摘要](manifold_transfer/naturalistic_gmm/bank_summary.json)。停止裁决与负结果保留。
- [论文静图与场景回放](../figures/README.md) 放在仓库顶层，和数据分开管理。

## 本地复算依赖

以下目录包含原生执行、模型或付费查询，路径由既有登记与账本引用。克隆仓库可以查看论文报告和图件，重算实验需另外具备相应的本地资料。清理前核对 [清洁规范](../docs/CLEAN.md)。

### 复算范围

在仓库根目录执行 `python -B -m experiments.manifold_transfer.paper_statistics`，可核对下表中的统计结果（从任务级记录重算各研究整块配对统计，并对 `F3b` 封存敏感性汇总与两轮盲筛停止摘要执行一致性核验）。双平台主基准包含 74 项任务、370 个任务与种子的组合，按 20 个 ADS 整块等权统计。独立重放时另行记录查询顺序、耗时与来源摘要。命令及环境见 [实验入口](../experiments/README.md)。

| 研究问题 | 可以复算或核对的内容 | 逐笔复核与重放范围 |
|---|---|---|
| RQ1 失效发现与效率 | 主表、基线、冷启动、整块检验、等时窗 | 本文方法的 370 份主动发现账本完整。核对 71,400 次查询，用累计命中和任务碰撞总数复算出合并 AURC 0.43482。外部对照和冷启动另有缺口 |
| RQ2 换权回归 | 双平台各 18 项真实换权任务、新增碰撞、长预算与低秩加速 | HighwayEnv 的选例序列与相邻版本真值可核对 Q90、AUC@500 和 new@100。MetaDrive 的原生记录、权重和任务指标保留，缺原始选例回执 |
| RQ3 机制与消融 | 表征和先验分离、门控、采集准则、多步校准 | 机制实验可核对 7,485 份完整查询账本（`F1` 3,300 + `F2` 1,920 + `F3a` 1,440 + `family_only_gate` 825；另有 `F3b` 210 条终步单步决策重建记录存于封存汇总，以及原 20 臂中 17 臂 4,080 条轨迹的分位盒复算）。原消融保留任务级记录和反馈摘要，部分选择器回执未保留 |
| RQ4 失配与负迁移 | 范式留出、分层门控、极端稀释和受损任务 | 保留子集模型与任务级结果。部分失配参照只能核对封存指标，需要原始回执才能复核完整顺序 |
| RQ5 自然驾驶分布 | 联合 GMM、历史源配比、被动暴露与倾斜采集 | 联合 GMM 可核对 8,640 份账本，主动暴露对照保留 215 份回执。另一个法规场景基准两轮盲筛均停止，正式任务数为零，未保留完整逐场景面板 |
| 宽域基准补充实验 | 噪声和高维配对结果 | 任务级统计可复算，分别缺 4,515、1,820 份逐笔回执 |

### 原始回执与重放的区别

[原始对照核验](../experiments/manifold_transfer/receipt_audit.py) 按登记的文件 SHA-256 核对原件。[稳健性核验](../experiments/manifold_transfer/robustness_audit.py) 检查回执数量、反馈摘要和账本内部一致性。**文件数与轨迹数不能相加**，一条轨迹可能有独立的结果和账本文件，也可能被多份报告复用。缺少原件时，即使统计复算通过，原件审计仍会失败。

- 原始 `manifold_transfer/inputs.json.gz` 登记 8,996 个文件。本地 5,534 个文件与登记摘要一致，缺少 3,462 个。其中 **2,400 个涉及正式基线**，包括 GP50、Standardized Pooled GP 的结果与账本各 960 个文件，RGPE-Mean 的结果 480 个文件。另有 960 个内部联合对照文件、2 个旧回归文件、100 个补充反应式交通文件及单列的 4 个反应式交通执行库缺失。后者均不参与 74 项主基准选例。
- **RQ1 按主动发现轨迹核对。** `naturalistic_exposure.json.gz` 另存主实验的 4,790 条轨迹摘要，包含本文方法和各平台适用对照。本地匹配 2,810 份原件，其中本文方法 370/370。缺少的 1,980 份对照原件中，720 份是上面三项基线各 240 份，另有 Huang-BO-RF、HyperBO、ATSLG 各 340 份和 HighwayEnv 严格无历史 240 份。三项基线的发现指标、共同前缀及原始回执摘要仍可交叉核对，两项 GP 另有 960 对结果与账本摘要可与独立成本记录核对。
- **RQ2 按换权回归轨迹核对。** `lazy_nystrom_scaling.json.gz` 与 `metadrive_regression.json.gz` 各登记 10 种方法或推断变体。HighwayEnv 匹配 72/180 份原件，来自四项回归对照。本文方法的 18 份原始回执缺失，`mechanism_diagnostics.json` 另存完整的 14,165 次选例顺序、累计命中、新增命中与权重。MetaDrive 匹配 0/900 份原件，其中本文方法 90 份。76 份执行库索引、80,000 条原生记录和 135 条空路记录已核对。两平台受控串行计时另缺 12 和 30 份原件。`regression_scaling` 的 66 份回执只覆盖该项长预算干预，有些轨迹也用于低秩对比。

### 已暂停的全量重放范围

以下 17,087 条轨迹是原队列的覆盖范围。原全量队列保持暂停，已完成的定向补充实验归档见[实验记录](../docs/EXPERIMENTS.md)，已有的独立回执和原件分别核验。按[队列说明](../experiments/README.md#缺失回执的隔离重放)查看运行状态。

| 范围 | 原队列轨迹数 | 范围说明 |
|---|---:|---|
| RQ1 主对照 | 2,700 | 1,980 条主动发现、720 条固定顺序预测，含 480 条合并 GP |
| RQ1 冷启动 | 2,040 | 340 个任务与种子组合，每个组合六种方法 |
| RQ2 换权回归 | 1,026 | HighwayEnv 126 条含 18 条长预算秩变体。保留四项原始对照的 72 份回执。MetaDrive 900 条 |
| RQ2 独立串行重测 | 45 | HighwayEnv 15 条含 3 条长预算秩变体，MetaDrive 30 条 |
| RQ3 消融 | 2,841 | 发现 2,805 条，换权 36 条 |
| RQ4 失配及门控 | 2,100 | 1,360 条原始任务失配对照、740 条门控干预。扩展平台已有的失配回执不重复运行 |
| 补充实验 | 6,335 | 噪声 4,515 条、高维 1,820 条 |

独立重放的回执保存在本地 `manifold_transfer/paid/` 和 `manifold_transfer/replay/`，例如 `paid/highway_baselines/`。整阶段通过后，`replay/` 下的索引登记回执路径、文件摘要、查询次数、账本摘要和封存来源。两处均未纳入 Git，须保留未完成阶段已落盘的回执。

`paid_feedback_hash` 包含逐次揭示耗时 `wall_s`。核对同一账本时检查摘要，比较两次运行时逐步核对共同前缀、选例、反馈、停止条件和任务指标。缺少原始序列时，只能核对仍有原件支撑的内容。部分回归和稳健性入口会原位发布报告，独立重放须隔离输出并跳过发布，原始计时与重放计时分列。

### 仍被使用的本地资料

| 本地路径 | 复算用途 |
|---|---|
| `manifold_transfer/` | 任务账本、离线留出模型、主汇总、错配、机制校准、自然驾驶与跨版本测试 |
| `k_shot_adaptation/`、`public_ads/`、`dqn_continual_learning/` | HighwayEnv 历史与目标原生库、跨架构策略、DQN 续训与验收 |
| `low_rate/` | MetaDrive 低碰撞率场景、路网几何、盲筛和原生执行库 |
| `lifelong_transfer/` | 共用历史核、联合似然模型、HighwayEnv 正式对照、SAC 验收轨迹和回归资料 |
| `policy_regression/`、`unified_ablation/fixed_suite_regression/` | 固定套件、策略版本、同一用例的跨版本执行及四项回归对照 |
| `unified_ablation/manuscript_evidence/` | [累计命中曲线](unified_ablation/manuscript_evidence/discovery_curves.json.gz)可交叉核对 HighwayEnv 的 GP50 和合并 GP 各 240 条发现轨迹，不重复计入主基准 |
| `manifold_transfer/initial_diagnosis/` | 独立的初始诊断、负结果与原始裁决引用的材料 |
