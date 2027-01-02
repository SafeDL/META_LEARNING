# 论文结果与复算资料

先读 [双平台主结果](reports/discovery/benchmark_summary.md) 和 [机制与校准实验](reports/mechanisms/mechanism_calibration.md)。论文报告集中在 **[reports/](reports/)**，按研究问题分组。26 份报告的机器可读结果保存在本地 `manifold_transfer/`，主汇总与等时测速为 JSON，其余为压缩 JSON。补表 S13–S18 的输入与回执另列在下文。

| 研究问题 | 报告 |
|---|---|
| 失效发现与效率 | [主结果](reports/discovery/benchmark_summary.md) · [配对比较](reports/discovery/paired.md) · [MetaDrive 完整基准](reports/discovery/platform_b_expansion.md) · [冷启动](reports/discovery/cold_start.md) · [等时测速](reports/discovery/controlled_timing.md) |
| 回归测试 | [HighwayEnv](reports/regression/regression_recent.md) · [MetaDrive](reports/regression/metadrive_regression.md) · [新增碰撞](reports/regression/regression_novelty.md) · [大规模回归](reports/regression/regression_scaling.md) · [Lazy-Nyström](reports/regression/lazy_nystrom_scaling.md) |
| 方法机制 | [表示与先验分离、源组成、多步校准](reports/mechanisms/mechanism_calibration.md) · [消融](reports/mechanisms/ablations.md) · [平台 B 消融](reports/mechanisms/platform_b_ablations.md) · [采集对比](reports/mechanisms/contest.md) · [门控](reports/mechanisms/antihijack.md) · [筛查](reports/mechanisms/route_screen.md) · [策略比较](reports/mechanisms/upgrade_contest.md) |
| 负迁移与来源干扰 | [失配](reports/robustness/mismatch.md) · [门控](reports/robustness/mismatch_gating.md) · [源库稀释](reports/robustness/dilution_stress.md) |
| 自然驾驶与筛查 | [四域 GMM 基准](reports/naturalistic/naturalistic_gmm_benchmark.md) · [被动暴露](reports/naturalistic/naturalistic_exposure.md) · [倾斜采集](reports/naturalistic/exposure_tilt.md) · [法规场景与停止裁决](reports/naturalistic/standard_benchmark.md) |
| 宽域基准补充实验 | [噪声](reports/robustness/noise_robustness.md) · [高维](reports/robustness/high_dim_stress.md) |

## 按用途查找结果

| 用途 | 目录 | 主要内容 |
|---|---|---|
| 论文报告 | [reports/](reports/) | 正文和主基准的 26 份报告，按研究问题分组 |
| 主实验和确认实验 | `manifold_transfer/` | 主汇总、模型、付费账本和图件审校数据。`benchmark_validation/` 分为新自然驾驶池、重抽和多车耦合三组 |
| HighwayEnv 建库 | `k_shot_adaptation/` | 具体场景、历史与目标原生执行、控制器资格核验 |
| 公开策略建库 | `public_ads/` | 跨架构公开策略的能力验收、物理执行和版本回归 |
| MetaDrive 建库 | `low_rate/` | 路网几何、低碰撞率盲筛及原生执行 |
| 持续训练 DQN | `dqn_continual_learning/` | 初始策略、修复版本、原生真值与回归查询 |
| 历史迁移对照 | `lifelong_transfer/` | 共用历史核、联合似然模型、SAC 验收及回归资料 |
| 固定套件回归 | `policy_regression/` | 版本登记、同一用例的跨版本执行与付费反馈 |
| 回归对照与交叉核验 | `unified_ablation/` | `fixed_suite_regression/` 的回归对照和 `manuscript_evidence/` 的累计命中曲线。后者覆盖 GP50 与合并 GP 各 240 条发现轨迹 |
| 来源与迁移登记 | [provenance/](provenance/README.md) | 已封存输入的路径变更、代码来源和核验依据 |

已登记的建库目录和 `p0_upgrade/` 沿用原路径，复算脚本、账本及输入清单按这些路径核对来源。新实验的源码、测试与结果采用相同的研究用途名称，阶段编号留在实验记录中。

## 正式结果的选用

同一实验只引用一份正式结果。先核对冻结协议、候选池、策略权重、任务、种子、预算与统计口径。满足准入条件、回执核验通过且覆盖完整的结果中，以最后封存的一版为准。若新版只覆盖部分任务，继续使用已核验的完整版本。若同一条件下读数冲突，暂停引用争议项并核查原始记录。

主基准从上表取数。配对比较采用 `reports/discovery/paired.md` 的 378 条主动轨迹，冻结配置摘要以 `05755dd6` 开头。`manifold_transfer/initial_diagnosis/paired.md` 的 408 条轨迹使用早期配置 `642bb483`，仅用于追溯初始诊断。盲筛、冒烟和独立重放分开登记，不重复计入正式样本。

## 两项算法创新与选例实验如何核对

| 论文主张 | 直接检验 | 适用范围 |
|---|---|---|
| 共享表征与分源失效先验分别迁移 | [同骨架干预](reports/mechanisms/mechanism_calibration.md) 分别只保留嵌入、改用原始特征残差。[离线消融](reports/mechanisms/ablations.md) 检查去除历史 RSS 的影响 | 分开报告宽域低碰撞率、范式错配和自然驾驶队列，结合四源配比判断来源组成的影响 |
| 历史联合反馈与目标碰撞反馈的非对称适配 | [门控干预](reports/mechanisms/mechanism_calibration.md) 对照固定初始权重、纯贝叶斯更新与族间动态门控。[失配分层](reports/robustness/mismatch_gating.md) 比较目标碰撞反馈与在线裕度门控 | 同时查看[源库稀释](reports/robustness/dilution_stress.md)、负迁移和最差任务，按队列区分显著差异与区间跨零的结果 |
| 选例实验检验探索奖励中排除历史先验方差的影响 | [采集消融](reports/mechanisms/ablations.md) 对照完整方差、潜均值贪心和概率上置信界，结合[平台 B 消融](reports/mechanisms/platform_b_ablations.md) 核对 | 用[终步干预与多步校准](reports/mechanisms/mechanism_calibration.md) 区分选例效果和概率预测质量，用[主结果](reports/discovery/benchmark_summary.md) 核对预算内收益 |

## 补充材料的取数范围

补表 S1–S12 结合正文各研究问题的协议、模型与逐任务结果复核。S13–S18 使用本地 `manifold_transfer/p0_upgrade/` 下的独立结果。下表路径相对于该目录。带编号的名称沿用冻结登记。复算时保留原始文件，另选空目录接收新输出。

| 补表 | 本地证据 | 取数边界 |
|---|---|---|
| [S13](manifold_transfer/p0_upgrade/p0_1_matched_controls/summary.md) | `p0_1_matched_controls/summary.json.gz` | 980 个任务与种子组合。B0–B5 是自建对照。错配中 339 份重放与原始摘要分列。 |
| [S14](manifold_transfer/p0_upgrade/p0_2_gate_and_coupling/summary.md) | `p0_2_gate_and_coupling/` 下的 `summary.json.gz`、`recovery.json` | 四级门控、训练耦合与来源复制。保留中断时间下限、已恢复行、原始账本和逐次计时。 |
| [S15](manifold_transfer/p0_upgrade/p0_3_offline_supervision/summary.md) | `p0_3_offline_supervision/summary.json.gz` | 目标任务 980 个组合、历史留一 480 个折与种子组合。历史选型和既有池回溯分列。 |
| [S16](manifold_transfer/p0_upgrade/p0_4_full_covariance/summary.md) · [自然驾驶补充](manifold_transfer/p0_upgrade/p0_4_full_covariance/rq5_backfill_summary.md) | `p0_4_full_covariance/` 下的 `summary.json.gz`、`t1.json`、`rq5_backfill_summary.json.gz` | 全协方差、逐点近似误差界、自然驾驶补充。保留 `paid/` 与 `run_smoke.json`，汇总单列了其中的 600 次查询。 |
| [S17](manifold_transfer/p0_upgrade/phase2a_contest/phase2a_decision.md) | `phase2a_contest/phase2a_decision.json`、`stage_r_u1v2/summary.json.gz` | 96 折中 91 个主折、95 个有效折。协同改进方案通过 12/13 项门槛，错配 AURC 增量 0.258 pp 低于 0.50 pp。两种位置奖励方案均未晋升。维持 A00，既有池回溯仅作补充。 |
| [S18](manifold_transfer/p0_upgrade/p2_3_timing/summary.md) | `p2_1_naturalistic/summary.json.gz`、`p2_2_regression/summary.json.gz`、`p2_3_timing/summary.json.gz` | 自然驾驶条件分布、回归近似与全量锁线程计时。计时覆盖 2,776 条轨迹、1,072,648 次在线查询，与原先小样本单槽和并发计时分列。 |

**分片原件。** `phase2a_contest/receipts/` 存放历史留一裁决的 24 个分片。`retrospective_receipts/` 存放回溯、自然驾驶和回归共 23 个分片，对应 980、126 和 1,891 个调度单元。每组保留 `progress.json` 和 `shards/` 下成对的压缩回执、完成标记。调度单元数不能直接当作独立任务数。每个标记记录硬件、时间、输入与代码快照摘要。两次运行的原始代码包未在本机找到，分片身份按已封存的裁决或汇总核对，不能以当前代码包代替原包。

**输入范围。** 2026 年 12 月 31 日的本机冒烟只检验接口与分片设计，完整运行以回传回执为准。回溯共登记 11,926 项读取依赖，历史和目标输入清单分别含 32,249 和 356,765 个文件。`cache/colab_bundle/` 下的 `rmt-win-base-history`、`rmt-win-base-targets` 与两份分片任务清单是本地核验依赖。单线程调度估算、冒烟运行与正式实测计时分开。`phase2b_smoke/verified/` 下的回溯、自然驾驶、回归三例分别查询 720、180、48 次。三份 `audit.json` 记录本机实测 33.82、9.19、3.14 秒，新增物理调用均为零。`rmt-win-phase2b/manifest.json` 中的 23 片调度估算合计约 365 分钟，不得用于论文耗时比较。

**回归口径。** 平台 A 的 5 种子重复独立于原登记种子 81001。平台 B 共 90 条长序列，5 条达标用量超过 200 次，4 条在达标前用过低秩预测，3 条的 Q90 改变。首次调用低秩预测为第 202 次决策，刷新次数不能替代实际使用次数。

**回溯摘要差异。** 在 980 条匹配记录中，SAC 跟车制动错配任务的种子 11 有两份不同的付费摘要。总表以 `91b43ae0ae16ef71` 开头，本地对照和逐笔回执以 `2fad07cae831d9fe` 开头。目标库和主要指标一致，摘要差异原因未确认。两值分别保存在回溯行的 `sealed_hash` 与 `local_receipt_hash`，不得合并或覆盖。

### 后续确认实验

以下路径均相对于 `manifold_transfer/`。各项确认实验单独报告，主基准仍按原冻结名单计数。

| 实验 | 正式取数文件 | 适用范围 |
|---|---|---|
| B2 加回退机制 | `p0_upgrade/p0_1b_b2_fallback/summary.json.gz` | 既有池 980 条、新池 480 条。该对照单列，S13 的 B2 仍用原定义。 |
| [P3-1 新自然驾驶池](manifold_transfer/benchmark_validation/naturalistic_pool/agg/summary.md) | `benchmark_validation/naturalistic_pool/agg/summary.json.gz` | 480 个配对前缀。以实验根目录的 `admission_matrix_full.json` 和汇总中的 `admission_matrix` 核对最终准入。`cached_screen.json` 仅记录追加训练前的筛查。 |
| [P3-2 重抽灵敏度](manifold_transfer/benchmark_validation/resampling/agg/summary.md) | `benchmark_validation/resampling/agg/summary.json.gz` | 3 个场景、4 种重抽条件、5 次重复，合计 2,100 个配对前缀、2,268,000 次付费查询。历史与目标子抽均取原池的 80%。 |
| [P3-3 多车耦合](manifold_transfer/benchmark_validation/coupled_traffic/agg/tight-summary.md) | `benchmark_validation/coupled_traffic/agg/tight-summary.json.gz` | 按收紧后的门槛筛查 16 项，准入 7 项，5 个种子共 35 份回执。早期盲筛按原门槛保存。 |

## Git 跟踪范围

`results/` 默认忽略本地大库、模型、逐例轨迹、付费账本、日志和可再生成的中间件。Git 按路径放行正式报告、冻结配置及指定的核验材料。上表另有 10 份补充报告可纳入版本管理，分别为补表部分的 7 份和确认实验的 3 份。`git ls-files -- results` 查看已跟踪文件，`git ls-files --others --exclude-standard -- results` 查看尚未暂存的新文件，`git check-ignore -v -- <文件>` 可定位忽略规则。

- 26 份报告、[冻结配置](manifold_transfer/calibration_frozen.json)及摘要、[绘图数据、审校记录与回放索引](manifold_transfer/figure_data/)、[来源凭据](provenance/README.md)和 [SAC 验收记录](lifelong_transfer/qualification/continuous_sac/acceptance.json)及其四份原始 GIF。
- [受控计时](manifold_transfer/controlled_timing.json) 保存逐查询计时和命中曲线。[固定顺序预测开销](manifold_transfer/fixed_prediction_costs.json) 从原始主汇总逐字段提取平台 A、B 的两张资源表，并登记原文件和八份来源的 SHA-256。该表只能复现原始开销汇总，不能还原每次计时。
- [平台 B 盲筛](manifold_transfer/platform_b_expansion/admission_audit.json)、[回归准入](manifold_transfer/metadrive_regression/admission_audit.json)、[初次筛查](manifold_transfer/standard_benchmark/admission_audit.json)、[对称筛查](manifold_transfer/symmetric_benchmark/admission_audit.json)与 [自然驾驶建库摘要](manifold_transfer/naturalistic_gmm/bank_summary.json)。停止裁决与负结果保留。
- [论文静图与场景回放](../figures/README.md) 放在仓库顶层，和数据分开管理。

## 本地复算依赖

以下目录包含原生执行、模型或付费查询，路径由既有登记与账本引用。克隆仓库可以查看论文报告和图件，重算实验需另外具备相应的本地资料。清理前核对 [清洁规范](../docs/CLEAN.md)。

### 复算范围

在仓库根目录执行 `python -B -m experiments.manifold_transfer.paper_statistics`，可核对下表中的统计结果（从任务级记录重算各研究整块配对统计，并对 `F3b` 封存敏感性汇总与两轮盲筛停止摘要执行一致性核验）。该命令不覆盖补表 S13–S18 的新增对照和计时。双平台主基准包含 74 项任务、370 个任务与种子的组合，按 20 个 ADS 整块等权统计。独立重放时另行记录查询顺序、耗时与来源摘要。命令及环境见 [实验入口](../experiments/README.md)。

| 研究问题 | 可以复算或核对的内容 | 逐笔复核与重放范围 |
|---|---|---|
| RQ1 失效发现与效率 | 主表、基线、冷启动、整块检验、等时窗 | 本文方法的 370 份主动发现账本完整。核对 71,400 次查询，用累计命中和任务碰撞总数复算出合并 AURC 0.43482。外部对照和冷启动另有缺口 |
| RQ2 换权回归 | 双平台各 18 项真实换权任务、新增碰撞、长预算与低秩加速 | HighwayEnv 可用诊断序列与相邻版本真值核对 Q90、AUC@500 和 new@100。MetaDrive 保留原生记录、权重和任务指标。两平台原始回执均有缺口，详见下文 |
| RQ3 机制与消融 | 表征和先验分离、门控、采集准则、多步校准 | 机制实验可核对 7,485 份完整查询账本（`F1` 3,300 + `F2` 1,920 + `F3a` 1,440 + `family_only_gate` 825；另有 `F3b` 210 条终步单步决策重建记录存于封存汇总，以及原 20 臂中 17 臂 4,080 条轨迹的分位盒复算）。原消融保留任务级记录和反馈摘要，部分选择器回执未保留 |
| RQ4 失配与负迁移 | 范式留出、分层门控、极端稀释和受损任务 | 保留子集模型与任务级结果。部分失配参照只能核对封存指标，需要原始回执才能复核完整顺序 |
| RQ5 自然驾驶分布 | 联合 GMM、历史源配比、被动暴露与倾斜采集 | 联合 GMM 可核对 8,640 份账本，主动暴露对照保留 215 份回执。另一个法规场景基准两轮盲筛均停止，正式任务数为零，未保留完整逐场景面板 |
| 宽域基准补充实验 | 噪声和高维配对结果 | 任务级统计可复算，分别缺 4,515、1,820 份逐笔回执 |

### 原始回执与重放的区别

[原始对照核验](../experiments/manifold_transfer/receipt_audit.py) 按登记的文件 SHA-256 核对原件。[稳健性核验](../experiments/manifold_transfer/robustness_audit.py) 检查回执数量、反馈摘要和账本内部一致性。**文件数与轨迹数不能相加**，一条轨迹可能有独立的结果和账本文件，也可能被多份报告复用。缺少原件时，即使统计复算通过，原件审计仍会失败。

- 原始 `manifold_transfer/inputs.json.gz` 登记 8,996 个文件。本地 5,534 个文件与登记摘要一致，缺少 3,462 个。其中 **2,400 个涉及正式基线**，包括 GP50、Standardized Pooled GP 的结果与账本各 960 个文件，RGPE-Mean 的结果 480 个文件。另有 960 个内部联合对照文件、2 个旧回归文件、100 个补充反应式交通文件及单列的 4 个反应式交通执行库缺失。后者均不参与 74 项主基准选例。
- **RQ1 按主动发现轨迹核对。** `naturalistic_exposure.json.gz` 另存主实验的 4,790 条轨迹摘要，包含本文方法和各平台适用对照。本地匹配 2,810 份原件，其中本文方法 370/370。缺少的 1,980 份对照原件中，720 份是上面三项基线各 240 份，另有 Huang-BO-RF、HyperBO、ATSLG 各 340 份和 HighwayEnv 严格无历史 240 份。三项基线的发现指标、共同前缀及原始回执摘要仍可交叉核对，两项 GP 另有 960 对结果与账本摘要可与独立成本记录核对。
- **RQ2 按换权回归轨迹核对。** `lazy_nystrom_scaling.json.gz` 与 `metadrive_regression.json.gz` 各登记 10 种方法或推断变体。HighwayEnv 匹配 72/180 份原件，来自四项回归对照。本文方法的 18 份原始回执缺失，`mechanism_diagnostics.json` 另存完整的 14,165 次选例顺序、累计命中、新增命中与权重。MetaDrive 匹配 0/900 份原件，其中本文方法 90 份。76 份执行库索引、80,000 条原生记录和 135 条空路记录已核对。两平台受控串行计时另缺 12 和 30 份原件。`regression_scaling` 登记的 66 份长预算干预回执在 `paid/regression_scaling/` 实存 0 份（54 条任务轨迹、12 条串行计时）。四项回归对照的 72 份原件属于复用来源，不填补这 66 份缺口。

**持续训练 DQN 的原生轨迹缺口。** `dqn_continual_learning/policy_regression/side_encroachment/truth/second_repair_policy/000799.json.gz` 为 0 字节。`sealed.json` 保留 2,000 条反馈，其余 1,999 份轨迹与登记场景、反馈一致。当前文件集无法重现原始 `execution_sha256`。相邻版本同编号用例的独立实测耗时不同，不能替换原件。该场景 R2 与 R1 权重相同，按登记排除在平台 A 的 18 项换权任务之外。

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
