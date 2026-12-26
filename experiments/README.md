# 实验入口

论文主方法为 **多源历史风险流形迁移**，由 [select](../testing_methods/manifold_transfer/selection.py) 选例。评估端独占真值库，每个方法只接收已付费的反馈。查看结论请打开 [论文报告与复算范围](../results/README.md)。

## 复核论文结果

在仓库根目录激活 `metadrive` 环境。具备本地封存资料时，优先运行以下只读检查。它从任务和种子记录复算各研究问题的配对统计，并核对主汇总全文、机制数据与停止裁决。它不会启动训练、选例或仿真。

```powershell
python -B -m experiments.manifold_transfer.paper_statistics
```

| 用途 | 入口与输入 |
|---|---|
| 单独复算主表 | [summarize_all](manifold_transfer/summarize_all.py) 核验八份封存来源，重算配对差值、区间、检验与等时窗。固定顺序预测的原始开销单独读取 |
| 核对原始回执 | [receipt_audit](manifold_transfer/receipt_audit.py) 核对原始对照文件，并按发现与换权回归的回执摘要统计各方法的原件覆盖情况。[robustness_audit](manifold_transfer/robustness_audit.py) 检查长预算回归、暴露、噪声和高维实验。任一必需回执缺失时，相关命令以非零状态退出 |
| 在封存真值库上重放 | [evaluate](manifold_transfer/evaluate.py) 覆盖 68 项发现任务的五个种子及 18 项真实换权任务。[expansion_replay](manifold_transfer/expansion_replay.py) 负责其余 6 项发现任务。合并后按 74 项任务、20 个 ADS 块统计 |

[回执模块](manifold_transfer/receipts.py) 负责整理选择器输出、付费反馈、账本摘要与新增物理执行次数。[HighwayEnv 三项基线](manifold_transfer/highway_baselines.py) 的独立回执保存在 `results/manifold_transfer/paid/highway_baselines/`。固定套件回归由评估端决定何时停止，复用已有回执时仍逐笔核验。

## 缺失回执的隔离重放

**全量队列已暂停。** 论文定向补充实验已完成并归档至[实验记录](../docs/EXPERIMENTS.md)。在仓库根目录运行以下只读命令，查看各阶段进程、最近一次日志的通过与失败数，或已封存索引的回执数。未封存的试运行记录需直接核对文件。

```powershell
python -B -m experiments.manifold_transfer.evidence_queue
```

[回放队列](manifold_transfer/evidence_queue.py) 的 `--run` 会启动或续跑全量队列，覆盖[双平台主对照](manifold_transfer/evidence_replay.py)、[换权回归](manifold_transfer/evidence_regression.py)、[冷启动、失配、消融与稳健性对照](manifold_transfer/evidence_controls.py)。合并 GP 需要 CUDA。并行阶段结束后逐条重测串行计时，新测耗时单列。禁止补测历史 ADS。

日志在 `results/manifold_transfer/replay/logs/`。阶段失败时保留已有文件，检查相应的 `.err` 日志和 `.log` 中的 `FAILED` 行。续跑会读取现有回执，复核其输入、选例和反馈。只有全部任务通过才封存该阶段索引。`--audit` 只读核查整套队列的索引、文件和账本。原始回执覆盖率由 `receipt_audit` 单独报告。

## 目录分工

| 一级目录 | 用途 | 常用入口 |
|---|---|---|
| [manifold_transfer/](manifold_transfer/) | 运行论文主实验、消融与机制验证 | [冻结配置](manifold_transfer/lock.py) · [配对汇总](manifold_transfer/summarize_all.py) · [机制与校准](manifold_transfer/mechanism_calibration.py) |
| [collection/](collection/) | 准备场景、采集轨迹和验收公开策略 | [交互场景](collection/interactive/) · [MetaDrive](collection/metadrive/README.md) · [公开 ADS](collection/public_ads/qualify.py) |
| [low_rate/](low_rate/README.md) | 建立低碰撞率场景库，完成盲筛和付费反馈转换 | [场景设计](low_rate/design.py) · [入库](low_rate/confirmation_bank.py) · [反馈通道](low_rate/matrix.py) |
| [comparisons/](comparisons/) | 复核既有配对比较、计时与同谱系回归 | [配对对照](comparisons/evaluation/README.md) · [联合似然校准](comparisons/joint_likelihood/calibration.py) · [回归](comparisons/regression/README.md) |
| [plotting/](plotting/README.md) | 绘制论文静图与双平台回放 | [图件索引](../figures/README.md) |

## 按论文问题查找

| 问题 | 实验脚本 |
|---|---|
| RQ1 限定预算能发现多少碰撞 | [历史留出](manifold_transfer/folds.py) · [读库](manifold_transfer/banks.py) · [查询账本](manifold_transfer/ledger.py) · [冷启动](manifold_transfer/cold_start.py) · [等时比较](manifold_transfer/timing_bench.py) |
| RQ2 策略更新后如何回归 | [HighwayEnv](manifold_transfer/regression_recent.py) · [MetaDrive](manifold_transfer/metadrive_replay.py) · [新增碰撞](manifold_transfer/regression_novelty.py) · [长预算](manifold_transfer/regression_scaling.py) · [Lazy-Nyström](manifold_transfer/lazy_nystrom_scaling.py) |
| RQ3 表征、分源先验、门控和采集准则各有何作用 | [消融](manifold_transfer/ablation.py) · [机制分离与多步校准](manifold_transfer/mechanism_calibration.py) · [族间动态门控](manifold_transfer/family_only_gate.py) · [采集比较](manifold_transfer/upgrade_contest.py) |
| RQ4 历史失配或干扰源增多时如何退化 | [范式错配](manifold_transfer/mismatch.py) · [门控分层](manifold_transfer/paired_reports.py) · [源库稀释](manifold_transfer/dilution_stress.py) |
| RQ5 自然驾驶分布下能否保持发现效率 | [自然驾驶 GMM](manifold_transfer/naturalistic_gmm_eval.py) · [被动暴露](manifold_transfer/naturalistic_exposure.py) · [倾斜采集](manifold_transfer/exposure_tilt.py) |
| 宽域基准补充实验 | [噪声稳健性](manifold_transfer/noise_robustness.py) · [高维测试](manifold_transfer/high_dim_stress.py) |

根目录的共享模块定义 [场景](scenarios.py)、[HighwayEnv 参数域](formal_scenarios.py)、[原生采集](highway_collection.py)、[查询隔离](query.py)、[RSS 裕度](rss.py) 与 [来源核验](source_registration.py)。在仓库根目录用 `python -B -m experiments.<子包>.<模块>` 运行相应入口。采集、训练和复算需要不同输入，先核对脚本的运行说明。
