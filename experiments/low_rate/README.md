# 低碰撞率逻辑场景建库与平台 B 封存真值接口

本目录提供平台 B（`MetaDrive`）核心低碰撞率功能场景的参数域定义、互斥具体场景抽样、盲筛登记、空路能力核验与原生执行库读取接口，供 [experiments/manifold_transfer/](../manifold_transfer/) 复算与扩展基准调用。[实验总览](../README.md) · [结果索引](../../results/README.md)

| 模块 | 职责 |
|---|---|
| [design.py](design.py) · [confirmation_design.py](confirmation_design.py) · [merge_strata.py](merge_strata.py) | 逻辑场景参数域、分层压力抽样与互斥具体场景登记 |
| [metadrive.py](metadrive.py) · [confirmation_bank.py](confirmation_bank.py) · [route_checks.py](route_checks.py) | 锁定 `MetaDrive 0.4.3` 场景路线生成、原生执行采集与封存真值读取 |
| [highway.py](highway.py) · [merge_bank.py](merge_bank.py) · [merge_strata.py](merge_strata.py) | HighwayEnv 扩展交互场景参数与分层真值校验接口 |
| [scoring.py](scoring.py) · [matrix.py](matrix.py) · [ramp_models.py](ramp_models.py) | 历史支撑范围与掩码、模型加载与配对评分工具 |

## 历史基线核验

[evidence.py](evidence.py) 从本地 `results/low_rate/audit/` 读取双平台的八份核验表和 `fixed_suite.json`，汇总 6,600 份发现与预测回执及 348 份回归回执。同目录的 `w1/review.json` 保存未通过门限的原始裁决。

`resources.json` 和 `completion.json` 分别登记了 [resources.py](resources.py) 和 [completion.py](completion.py) 的源码摘要。后者使用 [physical_report.py](physical_report.py) 的场景名称。完整重建还需要各轮盲筛的原始轨迹、开发对照和原版图件。仅有汇总文件时，可核对现存摘要，无法重建全部采集成本。

### 历史报告的取数路径

以下路径均相对于 `results/low_rate/`。`completion.json` 的 `registers` 登记了 14 项输入，现存 12 项的 SHA-256 与登记一致。缺失的两项为 `development/w1_joint/summary.json` 和 `development/history_factorial/gate.json`。

| 报告 | 可核对的内容与范围 |
|---|---|
| `confirmation/physical.md` | 在同目录 `physical.json` 的 `tiers` 中按 `screen/<场景>/<级别>` 查 22 组筛查摘要、入选标记和开销。6 组入选。汇总保留了裁决依据，原始轨迹仍需从采集记录核验。 |
| `confirmation/banks/driver_sensitivity.md` | 同名 JSON 的 `groups` 按平台与分组给出层分配差 `between` 和层内差 `within`。报告引用的 Highway 先导分解文件缺失。`pilot/ramp_arrival_strata/evaluation/strata.md` 仅说明匝道先导的分层方法。 |
| `pilot/ramp_arrival_strata/evaluation/cpu/summary.md` | 同目录 `gate.json` 登记了 `trials.json.gz` 中的 420 份回执，`roles.json` 记录接触角色。`paired.json` 标明尚缺 `pooled` 和 `scenario_fuzz`。原始回放图和审校文件仍缺失。 |
