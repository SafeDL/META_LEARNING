# 全仓冗余文件分级清理计划

> **状态：仅规划待审阅，尚未执行任何删除。** 本计划依据 `docs/CLEAN.md`（单一有效版本、依赖核验、正式产物与过程文件分置、冗余清退）编制；所有体积与引用关系均于 2026 年 12 月 23 日通过全仓递归扫描及 `experiments / testing_methods / controllers / simulator / tests` Python 源码与测试依赖核验得出。
> 待您确认要执行的清理级别（如 `A`、`A + B1`、`A + B1 + 指定 C 项`）后，再逐项安全删除并运行全仓 `pytest` 回归核验。

---

## 0. 全仓磁盘占用与文件规模实测盘点

| 目录 / 文件 | 文件数 | 实测占用 | 定位说明 |
|---|---:|---:|---|
| `natural_dataset/` | — | `18,063.31 MB` | 四域真实航拍原始数据集（`highD / exiD / inD / rounD`），**只读永久保留** |
| `results/` | `540,435` | `12,620.52 MB` | 历次实验封存库、模型权重、汇总报告与大量过程性逐笔回执（**主清理对象**） |
| `cache/` | `9,159` | `804.35 MB` | 锁定 `MetaDrive 0.4.3 + Panda3D` 与 `HighwayEnv` 运行时（仅 `pytest/` 可清） |
| `.git/` | — | `247.58 MB` | Git 对象库（本轮统一提交后可无损 `git gc` 瘦身） |
| `figures/` | `55` | `171.07 MB` | 13 张 `300 dpi PNG` 论文主图（`7.90 MB`）+ 42 份科研回放 GIF（`163.18 MB`） |
| `docs/` | `33` | `93.28 MB` | 核心文档（`0.17 MB`）+ `docs/references/` 参考文献 PDF（`93.12 MB`） |
| `controllers/` | `59` | `15.49 MB` | 现役被测与历史控制器实现及轻量权重 |
| `manuscript/` | `2` | `14.92 MB` | 旧版文稿与评审报告，需用户确认去留 |
| `tests/` · `experiments/` · `testing_methods/` · `process_dataset/` · `simulator/` | — | `5.62 MB` | 源码、测试与数据处理脚本（核心资产） |

其中 `results/` 内部九大子目录占用分布：`manifold_transfer/` **`5,929.94 MB`（`225,983` 文件）**、`unified_ablation/` `1,763.90 MB`、`low_rate/` `1,251.05 MB`、`k_shot_adaptation/` `1,146.90 MB`、`public_ads/` `877.07 MB`、`policy_regression/` `701.31 MB`、`dqn_continual_learning/` `628.96 MB`、`lifelong_transfer/` `321.35 MB`、`provenance/` `0.04 MB`。

---

## 1. A 级：零风险、零测试与图件依赖（立即可清，预计释放约 `1.60 GB` / `120,000+` 小文件）

下列路径均为**已被无损压缩汇总报告或审计 JSON 完整取代的过程性筛查/临时文件**，已核实无任何现役 `pytest`、绘图脚本或回放渲染器直接读取：

| 候选清理路径 | 文件数 | 释放体积 | 依赖核验与同目录严保白名单 |
|---|---:|---:|---|
| `results/manifold_transfer/p2_standard_benchmark/native/` | `20,592` | `290.48 MB` | `code=0, tests=0`；**严保**同目录 `natural/`（`naturalistic_gmm.py` 依赖）、`registration.json`、`admission_audit.json`（`test_standard_benchmark_and_novelty.py` 依赖） |
| `results/manifold_transfer/symmetric_benchmark/native/` | `59,489` | `727.19 MB` | `tests=0`（两轮预登记盲筛已停止并封存摘要）；**严保**同目录 `admission_audit.json`、`registration.json`、`spawn_clearance.json.gz`、`verification.json`、`natural/` |
| `results/manifold_transfer/platform_b_expansion/screen/` 与 `isolated/` | `11,522` | `68.53 MB` | `code=0, tests=0`；**严保**同目录 `native/`（`metadrive_replays.py` 与 `expansion_replay.py` 依赖）、`paid/`、`decisions/`、`admission_audit*.json`、`registration*.json` |
| `results/low_rate/screen/`、`development/`、`qualification/` | `28,588` | `511.13 MB` | `tests=0`；**严保** `confirmation/`、`pilot/`、`audit/`、`geometry/`、`registration.json`、`completion.json`、`resources.*`、`summary.md` |
| `cache/pytest/` | `5` | `0.08 MB` | 历史 pytest 临时缓存 |
| 外部会话临时目录 `%TEMP%\rq5_*` 与本会话 `scratch\codex_rq5\` | — | 视残留而定 | Codex 历史运行日志与临时提示词（不在 Git 仓库内） |
| `docs/current_experiments.md` | `1` | `< 0.01 MB` | 已完成计划正文已清空，仅留待命索引（如需连同文件一并移除可勾选删除） |

> 注：以上 `results/manifold_transfer/symmetric_benchmark/native/` 仅被其自身已停止的采集/复算脚本字符串引用，现役 `pytest` 全部只读 `registration.json`、`admission_audit.json` 与 `verification.json`。

---

## 2. B 级：已汇入无损汇总账本的过程性逐笔回执（按 B1 / B2 分档，预计释放 `3.85–4.26 GB`）

### 2.1 B1 档（建议第二批清理，约 `3.70 GB` / `57,000+` 文件）

1. **`results/unified_ablation/` 下早期开发/过程子目录（合计 `1,491.80 MB`，`18,027` 文件）：**
   - 拟清：`single_seed_probe/`（`36.32 MB`）、`blind_validation/`（`32.51 MB`）、`five_seed_confirmation/`（`294.34 MB`）、`supplement/`（`564.64 MB`）、`rgpe/`（`29.80 MB`）、`comparative_evaluation/`（`534.21 MB`）。
   - **严保：** `fixed_suite_regression/`（`271.93 MB`，`RQ2` 回归依赖）、`manuscript_evidence/`（`0.14 MB`）、`completion.json`（`summarize_all.py` 依赖）。
   - *风险提示：* 若未来不再从原始单步回执重跑 `summarize_all.py`，可安全清理；所有汇总数值均已封存于 `docs/EXPERIMENTS.md` §4–§6 与 `results/manifold_transfer/summary_rq1_to_rq4.json`。

2. **`results/manifold_transfer/paid/` 中零图件依赖的逐笔回执子目录（合计约 `2.57 GB`）：**
   - 拟清（对应结论与统计均已完整无损保存在顶层 `*.json.gz` 与 `*.md` 报告中）：
     - `dilution_stress/`（`858.07 MB`）、`upgrade_contest/`（`593.66 MB`）、`ablations/`（`324.01 MB`）、`noise_robustness/`（`307.49 MB`）、`regression_novelty/`（`209.99 MB`）、`mismatch_gating/`（`102.53 MB`）、`mismatch/`（`95.29 MB`）、`high_dim_stress/`（`87.33 MB`）、`cold_start/`（`79.99 MB`）、`metadrive_regression/`（`78.52 MB`）、`expansion_ablations/`（`36.16 MB`）、`regression_scaling/`（`20.04 MB`）、`hyperbo/`（`15.44 MB`）、`atslg/`（`12.75 MB`）、`huang_bo_rf/`（`10.37 MB`）、`strict_A/`（`18.44 MB`）、`lazy_nystrom_scaling/`（`5.30 MB`）、`regression_recent/`（`4.79 MB`）、`regression/`（`4.54 MB`）、`reactive/`（`2.42 MB`）。
   - **严格白名单保护（图件/回放脚本直接读取，禁止删除）：**
     - `paid/A/`（`28.86 MB`，`highway_replays.py` 与 `rq_visuals.py` 读取）
     - `paid/B/`（`7.81 MB`，`metadrive_replays.py` 与 `rq_visuals.py` 读取）
     - `paid/exposure_tilt/` 与 `paid/naturalistic_exposure/`（共 `188.93 MB`，可仅保留种子 `11` 或整体保留以防 `rq_visuals.py` 与 `metadrive_replays.py` 读取失败）

3. **`results/manifold_transfer/naturalistic_gmm/native/`（`12,600` 文件，`144.83 MB`）：**
   - `RQ5-S1b` 摸底原生单步文件，统计结论已封存于 `pilot_summary.json` 与 `pilot_report.md`。
   - **注意：** `tests/manifold_transfer/test_naturalistic_gmm.py` 抽检读取 `highD_LVD/target_linear_mpc/0000.json.gz` 与 `highD_CutIn/target_linear_mpc/0000.json.gz`（第 348、382 行）。清理时须**保留这两份抽检样例**（合计 `< 0.1 MB`），或同步移除对应 2 处抽检测试。

### 2.2 B2 档（建议论文录用定稿后再清，`413.47 MB` / `961` 文件）

- `results/manifold_transfer/naturalistic_gmm/paid/`（`961` 文件，`413.47 MB`）：全部统计与配对区间已无损聚合至 `results/manifold_transfer/naturalistic_gmm_benchmark.json.gz`（`8.54 MB`），但 `test_naturalistic_gmm.py` 的 `test_complete_paid_ledgers_and_numpy_audits` 会逐笔重开这 `961` 份账本做 `NumPy` 独立复算；投稿审稿期间建议保留以备审稿人复现质疑。

---

## 3. C 级：需用户逐项拍板的历史稿件、顶层诊断散文件、代码精简与 Git 瘦身

| 候选对象 | 规模 | 处置建议与风险说明 |
|---|---:|---|
| `manuscript/中文修订稿_v10.docx`、`manuscript/顶刊论文初稿评审与打磨路线.pdf` | `14.92 MB` | 旧版论文草稿与评审材料；若已另存备份，请确认是否删除或移出仓库 |
| `results/manifold_transfer/` 顶层过程 CSV/诊断 JSON（`gates.csv 9.63 MB`、`contest_pairs.csv 8.31 MB`、`losses.csv 1.64 MB`、`contrasts.csv 0.78 MB`、`mechanism_diagnostics.json 12.87 MB`、`route_screen.{md,json.gz} 0.08 MB`） | `33.31 MB` | 仅在重跑 `summarize_all.py` 或旧诊断脚本时读取；请确认是否随 B1 档一并清除 |
| `results/manifold_transfer/{initial_diagnosis/, antihijack.*, summary_rq1_to_rq4.json}` | `38.68 MB` | 被 `test_evaluation.py` 或 `test_platform_b_expansion.py` 间接引用；**现阶段保留**，仅在重构测试后考虑精简 |
| `results/manifold_transfer/p2_metadrive_regression/{MD-S1..MD-S4/, empty/}` | `695.61 MB` | 已完成 `RQ2` 平台 B 真实换权回归并汇总于 `metadrive_regression.json.gz`；若不再重跑 `RQ2` 物理级复核，可清理逐笔原生文件而仅保留 `checkpoints/、models/、admission_audit.json、empty.json、protocol.json` |
| `experiments/plotting/manuscript/` 中已被新版四域 `GMM` 逻辑替代的旧 `tilt` 绘图死分支 | — | 待统一确认后按 `docs/CLEAN.md` 第 6 条原位精简，消除死代码 |
| `.git/` 对象库 | `247.58 MB` | 待本轮代码、文档、3 张主图与 6 份 GIF 统一提交后执行安全无损的 `git gc --aggressive --prune=now` |

---

## 4. D 级：永久受保护核心资产清单（严禁删除或改动）

1. **原始自然驾驶数据集与数据处理脚本：** `natural_dataset/`（`18.06 GB`）、`process_dataset/`。
2. **冻结校准锚点与现役核心代码：** `results/manifold_transfer/{calibration_frozen.json, calibration_frozen.sha256, decision_summary.txt}`、`testing_methods/`、`controllers/`、`simulator/`、`experiments/`（含 `naturalistic_gmm*.py`）、`tests/`。
3. **锁定双运行时环境：** `cache/metadrive_agents/`、`cache/highway_agents/`。
4. **全部正式报告、封存汇总与图件/回放资产：**
   - `results/manifold_transfer/*.{md,json.gz}`（除 C 级确认项外全部保留，尤其是 `naturalistic_gmm_benchmark.{md,json.gz}`、`evaluation.json.gz`、`platform_b_expansion.json.gz`、`b8_ablations.json.gz`、`dilution_stress.json.gz`、`mismatch_gating.json.gz`、`metadrive_regression.json.gz`、`regression_recent.json.gz`、`exposure_tilt.json.gz`、`naturalistic_exposure.json.gz`、`high_dim_stress.json.gz`、`noise_robustness.json.gz`）；
   - `results/manifold_transfer/naturalistic_gmm/{banks/, models/, gmm_models.json.gz, empty_road_audit.json, bank_registration.json, bank_summary.json, pilot_registration.json, pilot_summary.json, pilot_report.md}`（以及 B2 档确认前的 `paid/`）；
   - `results/manifold_transfer/figures/`（全部审校 JSON、源数据 JSON 与两份回放目录索引）；
   - `results/{k_shot_adaptation/, public_ads/, dqn_continual_learning/, policy_regression/, lifelong_transfer/, provenance/}` 与 `results/low_rate/{confirmation/, pilot/, audit/, geometry/, registration.json}`（`highway_replays.py`、`metadrive_replays.py`、`rq_visuals.py`、历史核权重与回归测试共用）；
   - `figures/manuscript/`（13 张 `300 dpi PNG`）、`figures/scene_replays/`（42 份 GIF 及 `README.md`）。
5. **核心规范与文献文档：** `docs/{RESEARCH.md, EXPERIMENTS.md, INVARIANTS.md, CLEAN.md, hil_experiments.md, references/}`。

---

## 5. 清理执行后的强制回归验证命令

每完成任一级别清理，须立即执行以下验证确认零破坏：

```powershell
# 1. 全量单元测试与图件/账本契约验收（零缓存、零 __pycache__）
$env:PYTHONDONTWRITEBYTECODE="1"
F:\anaconda3\envs\metadrive\python.exe -B -m pytest -p no:cacheprovider tests/ -q

# 2. 检查核心锁定文件零误改与 Git 工作区整洁
git status -s
Get-ChildItem -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue
```

*(若执行了 B1 中 `naturalistic_gmm/native/` 清理且未保留 2 份抽检样例，或执行了 B2 `naturalistic_gmm/paid/` 清理，须先同步更新 `tests/manifold_transfer/test_naturalistic_gmm.py` 对应依赖用例再验收。)*
