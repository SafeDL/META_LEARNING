# 实验入口

论文主方法为 **多源历史风险流形迁移**，由 [select](../testing_methods/manifold_transfer/selection.py) 选例。评估端独占真值库，每个方法只接收已付费的反馈。研究范围见[研究路线](../docs/RESEARCH.md)，样本与统计口径见[项目不变量](../docs/INVARIANTS.md)。各项结论与证据覆盖范围见[结果索引](../results/README.md)。

## 目录分工与结果位置

| 实验目录 | 主要结果位置 | 常用入口 |
|---|---|---|
| [manifold_transfer/](manifold_transfer/) | `results/manifold_transfer/` 保存封存输入和复算结果，`results/reports/` 按研究问题组织正式报告 | [冻结配置](manifold_transfer/lock.py) · [配对汇总](manifold_transfer/summarize_all.py) · [机制与校准](manifold_transfer/mechanism_calibration.py) |
| [benchmark_validation/](benchmark_validation/) | `results/manifold_transfer/benchmark_validation/` 下三组确认实验与脚本同名 | [新自然驾驶池](benchmark_validation/naturalistic_pool.py) · [重抽灵敏度](benchmark_validation/resampling.py) · [多车耦合](benchmark_validation/coupled_traffic.py) |
| [collection/](collection/) | `results/k_shot_adaptation/`、`results/public_ads/` 保存场景、原生轨迹及策略验收记录 | [交互场景](collection/interactive/) · [MetaDrive](collection/metadrive/README.md) · [公开 ADS](collection/public_ads/qualify.py) |
| [low_rate/](low_rate/README.md) | `results/low_rate/` 保存盲筛、场景登记与原生执行库 | [场景设计](low_rate/design.py) · [入库](low_rate/confirmation_bank.py) · [反馈通道](low_rate/matrix.py) |
| [comparisons/](comparisons/) | `results/lifelong_transfer/`、`results/policy_regression/` 等保存历史对照和策略回归证据 | [配对对照](comparisons/evaluation/README.md) · [联合似然校准](comparisons/joint_likelihood/calibration.py) · [回归](comparisons/regression/README.md) |
| [plotting/](plotting/README.md) | `results/manifold_transfer/figure_data/` 保存源表和审校记录，`figures/` 保存成品 | [图件索引](../figures/README.md) |

`experiments/` 顶层的共享模块定义 [场景](scenarios.py)、[HighwayEnv 参数域](formal_scenarios.py)、[原生采集](highway_collection.py)、[查询隔离](query.py)、[RSS 裕度](rss.py) 与 [来源核验](source_registration.py)。在仓库根目录用 `python -B -m experiments.<子包>.<模块>` 运行相应入口。采集、训练和复算需要不同输入，先核对脚本的运行说明。

## 按论文问题查找

| 问题 | 实验脚本 |
|---|---|
| RQ1 限定预算能发现多少碰撞 | [历史留出](manifold_transfer/folds.py) · [读库](manifold_transfer/banks.py) · [查询账本](manifold_transfer/ledger.py) · [冷启动](manifold_transfer/cold_start.py) · [等时比较](manifold_transfer/timing_bench.py) |
| RQ2 策略更新后如何回归 | [HighwayEnv](manifold_transfer/regression_recent.py) · [MetaDrive](manifold_transfer/metadrive_replay.py) · [新增碰撞](manifold_transfer/regression_novelty.py) · [长预算](manifold_transfer/regression_scaling.py) · [Lazy-Nyström](manifold_transfer/lazy_nystrom_scaling.py) |
| RQ3 表征、分源先验、门控和采集准则各有何作用 | [消融](manifold_transfer/ablation.py) · [机制分离与多步校准](manifold_transfer/mechanism_calibration.py) · [族间动态门控](manifold_transfer/family_only_gate.py) · [采集比较](manifold_transfer/upgrade_contest.py) |
| RQ4 历史失配或干扰源增多时如何退化 | [范式错配](manifold_transfer/mismatch.py) · [门控分层](manifold_transfer/paired_reports.py) · [源库稀释](manifold_transfer/dilution_stress.py) |
| RQ5 自然驾驶分布下能否保持发现效率 | [自然驾驶 GMM](manifold_transfer/naturalistic_gmm_eval.py) · [被动暴露](manifold_transfer/naturalistic_exposure.py) · [倾斜采集](manifold_transfer/exposure_tilt.py) |
| 宽域基准补充实验 | [噪声稳健性](manifold_transfer/noise_robustness.py) · [高维测试](manifold_transfer/high_dim_stress.py) |

## 复核论文结果

在仓库根目录激活 `metadrive` 环境。[测试说明](../tests/README.md)列出常规检查与锁定运行时的用法。具备本地封存资料时，优先运行以下只读检查。它从任务和种子记录复算各研究问题的配对统计，并核对主汇总全文、机制数据与停止裁决。它不会启动训练、选例或仿真。

```powershell
python -B -m experiments.manifold_transfer.paper_statistics
```

| 用途 | 入口与输入 |
|---|---|
| 单独复算主表 | [summarize_all](manifold_transfer/summarize_all.py) 核验八份封存来源，重算配对差值、区间、检验与等时窗。固定顺序预测的原始开销单独读取 |
| 核对原始回执 | [receipt_audit](manifold_transfer/receipt_audit.py) 核对原始对照文件，并按发现与换权回归的回执摘要统计各方法的原件覆盖情况。[robustness_audit](manifold_transfer/robustness_audit.py) 检查长预算回归、暴露、噪声和高维实验。任一必需回执缺失时，相关命令以非零状态退出 |
| 在封存真值库上重放 | [evaluate](manifold_transfer/evaluate.py) 覆盖 68 项发现任务的五个种子及 18 项真实换权任务。[expansion_replay](manifold_transfer/expansion_replay.py) 负责其余 6 项发现任务。合并后按 74 项任务、20 个 ADS 块统计 |

[回执模块](manifold_transfer/receipts.py) 负责整理选择器输出、付费反馈、账本摘要与新增物理执行次数。[HighwayEnv 三项基线](manifold_transfer/highway_baselines.py) 的独立回执保存在 `results/manifold_transfer/paid/highway_baselines/`。固定套件回归由评估端决定何时停止，复用已有回执时仍逐笔核验。

## 补充实验与裁决

| 用途 | 实现 |
|---|---|
| S13–S14 匹配对照、门控与训练耦合 | [同权限与同容量对照](manifold_transfer/p0_matched_controls.py) · [嵌套门控与耦合](manifold_transfer/p0_gate_and_coupling.py) |
| S15–S16 离线监督和协方差 | [单因素干预与历史响应面](manifold_transfer/p0_offline_supervision.py) · [完整协方差与误差界](manifold_transfer/p0_full_covariance.py) |
| S17 历史留一裁决与既有池回溯 | [历史竞赛](manifold_transfer/phase2a_contest.py) · [回溯](manifold_transfer/stage_r_u1v2.py) |
| S18 自然驾驶、回归和实测开销 | [自然驾驶](manifold_transfer/p2_1_naturalistic.py) · [回归拆解](manifold_transfer/p2_2_regression.py) · [锁线程计时](manifold_transfer/p2_3_timing.py) |

[分片汇总入口](manifold_transfer/phase2b_colab.py)先核对[输入与模型](manifold_transfer/phase2b_inputs.py)，再按[配对统计规则](manifold_transfer/phase2b_summary.py)处理历史竞赛后的回溯、自然驾驶和回归。离线复算依赖 `cache/colab_bundle/` 中的任务清单及两套输入摘要。冒烟测试用 `smoke --out-dir` 指向临时目录，切勿将试跑结果写进正式汇总目录。

### 只读核对历史裁决与回溯汇总

在仓库根目录用下列 PowerShell 命令将新输出写入独立临时目录。历史留一进程只允许读取登记历史输入，先把该批历史回执单独复制到临时目录。回溯使用封存记录中的分片实现摘要，聚合器与分片执行器分别登记。

```powershell
$base = 'results/manifold_transfer/p0_upgrade'
$work = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString('N')))
Copy-Item -LiteralPath "$base/phase2a_contest/receipts" -Destination "$work/history" -Recurse
python -B -m experiments.manifold_transfer.phase2a_contest aggregate --shards-dir "$work/history" --out-dir "$work/decision"
python -B -m experiments.manifold_transfer.phase2b_colab aggregate --shards-dir "$base/retrospective_receipts" --out-root "$work/replay" --code-sha256 cebc0cf8a1df95ab74250a5ecd23a27fa595b9463b35e34638a95bd4d2610d83 --expected-impl-sha256 ccdfbcd0d8a52afec05a9865fed8539c40eebbd34627d59b68fa71244641a535
```

裁决比对 `phase2a_decision.json` 的内容和原始摘要。回溯按相同子目录比对三份解压后的 `summary.json.gz`，包括来源、分母、逐项误差和整块统计。两次聚合均无需启动仿真。

## 确认实验的独立复算

`<名称>_design.py` 定义场景和抽样设计，`<名称>.py` 执行各阶段并聚合，`coupled_traffic_env.py` 提供原生环境。对应测试位于 [tests/experiments/benchmark_validation/](../tests/experiments/benchmark_validation/)。

新自然驾驶池的目标采集分片用 SHA-256 关联准入矩阵。聚合时从盲筛记录重建矩阵，逐片核对摘要，将完整矩阵写入 `summary.json.gz`。只有在覆盖全部登记场景、未指定 ADS 且不分片时，目标采集才另存 `admission_matrix.json`。

本机具备封存资料时，可用以下命令只读输入并把复算结果写到临时目录。逐项对照原目录 `agg/` 中解压后的 JSON、付费摘要与报告正文。多车耦合按正式收紧门槛聚合。

```powershell
$base = 'results/manifold_transfer/benchmark_validation'
$work = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString('N')))
python -B -m experiments.benchmark_validation.naturalistic_pool --stage aggregate --input-dir "$base/naturalistic_pool" --out-dir "$work/naturalistic_pool"
python -B -m experiments.benchmark_validation.resampling --stage aggregate --input-dir "$base/resampling" --out-dir "$work/resampling"
python -B -m experiments.benchmark_validation.coupled_traffic --stage aggregate --level tight --input-dir "$base/coupled_traffic" --out-dir "$work/coupled_traffic"
```

新任务使用独立的 `--out-dir`。重抽和多车耦合在未指定输出目录与 `COLAB_OUT_DIR` 时写入 `results/runs/benchmark_validation/<名称>/`。历史 Colab 清单与当时的代码快照配套使用，新清单采用上面的模块名。

## 缺失回执的隔离重放

**全量队列已暂停。** 论文定向补充实验已完成并归档至[实验记录](../docs/EXPERIMENTS.md)。在仓库根目录运行以下只读命令，查看各阶段进程、最近一次日志的通过与失败数，或已封存索引的回执数。未封存的试运行记录需直接核对文件。

```powershell
python -B -m experiments.manifold_transfer.evidence_queue
```

[回放队列](manifold_transfer/evidence_queue.py) 的 `--run` 会启动或续跑全量队列，覆盖[双平台主对照](manifold_transfer/evidence_replay.py)、[换权回归](manifold_transfer/evidence_regression.py)、[冷启动、失配、消融与稳健性对照](manifold_transfer/evidence_controls.py)。合并 GP 需要 CUDA。并行阶段结束后逐条重测串行计时，新测耗时单列。禁止补测历史 ADS。

日志在 `results/manifold_transfer/replay/logs/`。阶段失败时保留已有文件，检查相应的 `.err` 日志和 `.log` 中的 `FAILED` 行。续跑会读取现有回执，复核其输入、选例和反馈。只有全部任务通过才封存该阶段索引。`--audit` 只读核查整套队列的索引、文件和账本。原始回执覆盖率由 `receipt_audit` 单独报告。
