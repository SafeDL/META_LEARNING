# ATBD 封存回放

## Stage A 底座裁剪

从仓库根目录用安装了 PyTorch 和项目依赖的 Python 执行。第一条命令只读核对封存检查点、主动发现与预测对照、固定套件回执。第二条命令执行新选择器的封存回放。

```powershell
python -B -m experiments.atbd.stage_a --preflight
python -B -m experiments.atbd.stage_a --workers 12
```

回放使用种子 11 和 23 的共同反馈前缀、封存候选库与 5、10、20、50 次反馈的预测指标。两种干净底座均启用连续 RSS 联合适配和只按碰撞更新的组平衡 Fixed-Share。切入和切出场景额外配对比较封存原核。固定套件按既有评估端的终止规则复算，并报告第 201 到 500 次查询的碰撞数。

主动发现与预测使用同一场景历史库，切入和切出的两个检查点各自使用相同的 RSS 标准化。固定套件的原核基于同谱系 h0 数据，重训核基于该场景的跨 ADS 历史库。回归归因的单位是完整检查点及其 RSS 标准化。

登记、付费账本和裁决写入 `results/atbd/stage_a/`。相同登记可以沿已保存的查询前缀继续。报告给出两套候选检查点配置，优先评估重训检查点，另评估在预登记归因场景使用封存原核的配置。局部切换须在两个平台的两种种子上均取得发现数的正向配对区间，且四条回归链的 Q90 均不增加。只有通过发现、预测、RSS 和固定套件门槛的配置才可锁定底座。

三条 SAC 切出回归完成后，在两种检查点下分别恢复条件碰撞证据，单独估计该开关的影响。其余设置沿用 Clean-Global。配对结果写入 `results/atbd/checkpoint_attribution/`。

```powershell
python -B -m experiments.atbd.evidence_attribution --workers 4
```

两项回放结束后运行 `python -B -m experiments.atbd.confirmation`，复核回执和配对统计并发布 `results/atbd/stage_a/gate.json`。计划记录第 200 次查询之后的 SAC 长尾停滞，门控要求三轮均在该阶段前达到 90% 召回，并同时报告相对封存 Q90 的各轮差值与逐轮追平检查。

当前开发底座由 `python -B -m experiments.atbd.stage_a_review` 复算封存回执后锁定。该命令读取原裁决、配对回执和 SAC 归因，单独写入 `results/atbd/stage_a/engineering_review.json`。底座读取时校验八个封存条件高斯检查点的文件摘要和历史档案指纹。

使用 `python -B -m experiments.atbd.seed_check --workers 6` 在种子 37 上交叉核验重训核的 Clean-Global，覆盖 MetaDrive 四场景和 HighwayEnv 切入、切出两场景。结果写入 `results/atbd/seed_check/`，Stage A 的 11、23 配对裁决沿用原登记口径。

历史库校准的折构造位于 `history_folds.py`。同一场景的不同历史来源共享数值坐标。每个折同时留出待验证控制器的整条谱系和一半数值坐标，训练侧的其余来源统一排除该坐标半区，两半互换复核。分折只用历史来源身份和坐标。

## 历史留出折与 CMD 标定

`fold_replay.replay_fold` 接收已拟合的连续 RSS 双输出检查点。读取时校验训练半区指纹和 RSS 标准化。发现回放与预测回放共用前 20 次反馈，分别记录 50 次查询的碰撞发现和固定留出集上 0、5、10、20、50 次反馈的预测分数。Top-50 可区分排序的条件单独记录，单类别预测折仍提供 NLL。该回放用于历史校准，正式 Stage A 裁决沿用现有双平台与固定套件口径。

ATBD 的 [决策模块](../../testing_methods/atbd/decision.py) 和 [付费选择器](../../testing_methods/atbd/online.py) 支持关闭任一机制，对应两类 Unknown-Unknown：`cmd` 针对有裕度先兆的 Type-I，历史信任被撤回的质量只移交物理 `raw` 分支，反事实证据为单侧折叠正态超额门控 $e=g_{\text{scene}}\sqrt{\rho_{\text{raw}}}\operatorname{erf}((Z-z_\alpha)_+/(s_Z\sqrt2))$，$Z\le z_\alpha$ 或 `raw` 的 RSS 潜方差缩减比 $\rho_{\text{raw}}=0$（未被付费点覆盖）时恒为 0，共同前缀（前 20 次反馈）内不启用。校准风险只在 `raw` 风险高于历史时接收质量（$\kappa^{\text{risk}}=e\,\mathbb I[\bar p_{\text{raw}}>\bar p_{\text{hist}}]$），主动采集在乐观上推后的 `raw` 风险高于历史时释放证据（$\kappa^{\text{acq}}=e\,\mathbb I[p^{+}_{\text{raw}}>\bar p_{\text{hist}}]$）；`beta_escape`（默认 `0.85`）针对无先兆的 Type-II，只把物理 `raw` 分支的对数几率沿其归一化潜标准差上推，采集量是后验风险与 `raw` 乐观增量之和，恒在 [0, 1]；系数随主动预算余弦退火（`Decision.effective_beta`，发现取预算 $B$，固定套件回归经 `exploration_horizon` 取评估窗口 `500`，`anneal_escape=False` 可关闭）。每个分支导出六个矩：碰撞概率、其认知方差、RSS 均值、RSS 预测方差、以条件化前先验潜方差归一化的碰撞潜标准差（取值 [0, 1]，与在线 `log_scale` 无关）、RSS 潜方差缩减比 $\rho$（取值 [0, 1]）。仅当 $g_{\text{scene}}>0$ 且已过共同前缀时才计算 RSS 协方差。查询记录保存 Fixed-Share 的全局权重、有效权重与相关分支矩，供 `receipt_audit.py` 以 `1e-12` 容差独立复算。

用 `python -B -m experiments.atbd.cmd_calibration preflight --platform highway --scene cut_out_rear_gap` 只读核验该场景的历史谱系、坐标半区、训练侧 RSS 尺度及评价集划分。取得正式离线评估授权后，将 `preflight` 换成 `run` 可标定该场景。两个平台各四个场景分别运行。

方案 A 使用与在线 `raw` 分支相同的双输出基础核和原始特征，深度核重训次数为零。每折先在训练侧各历史源上拟合基础核的全部 10 个标量超参（8 轮，Adam 学习率 `0.05`，对数参数夹逼于初值 ±3，MAP 先验标准差 `2.0`），再仅在第 20 与第 50 个付费前缀上导出 RSS 预测，第 5、10 次未适配的前缀不入标定。`sigma_floor`、`z_alpha` 与非退化参考样本的谱系等权标准差 `z_scale` 取自两个稳定期检查点，非退化参考样本在每个谱系内按 `raw` 的 RSS 支撑度加权（全零则等权）；`scene_gate` 取第 50 次预测下各谱系 $Z$ 与退化量 Spearman 相关为正的谱系比例，仅当相关中位数为正才启用，否则为 0。结果写入 `results/atbd/cmd_calibration/<platform>/<scene>/summary.json.gz`，含每折拟合标量。

跨范式实验的四源汇总记录各查询预算的碰撞数、支撑外召回和配对效应。[E2 封存汇总](../../results/atbd/cross_paradigm/summary.json)

## 高维非单调多车博弈基准（Scheme 1 · `interactive/`）

两平台的交互场景使用 [Pilot](interactive/pilot.py) 冻结准入条件，再由 [benchmark](interactive/benchmark.py) 完成采集、标定和配对评估。

```powershell
# 阶段 1：Selector-Blind 40 点 Pilot 与 Gate P1 冻结
python -B -m experiments.atbd.interactive.pilot --platform highway --round 2 --workers 20
python -B -m experiments.atbd.interactive.pilot --platform metadrive --round 2 --workers 12
python -B -m experiments.atbd.interactive.pilot --analyze --freeze-gate-p1

# 阶段 2 & 3：物理库采集、离线先验训练、Centered-CMD 标定、5 种子盲确认与测速
python -B -m experiments.atbd.interactive.benchmark collect --platform all --stage 0 --workers 20
python -B -m experiments.atbd.interactive.benchmark train-prior --stage 0
python -B -m experiments.atbd.interactive.benchmark calibrate-cmd --stage 0
python -B -m experiments.atbd.interactive.benchmark stage3-eval --workers 16
python -B -m experiments.atbd.interactive.benchmark stage3-summarize
python -B -m experiments.atbd.interactive.benchmark stage3-timing
```

产物存放于 `results/atbd/interactive/{pilot,stage2,stage3}/`。已有回归套件按任务记录检查点是否换权、各方法的查询数和新增碰撞数。[交互基准配对结果](../../results/atbd/interactive/stage3/gate_p3_summary.md) · [固定套件回归](../../results/atbd/interactive/stage3/fixed_regression_g4.json) · [W1 稀疏基准入口](interactive/README.md)
