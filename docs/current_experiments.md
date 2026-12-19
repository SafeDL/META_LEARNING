# 当前实验计划（面向 Codex 执行）

> 本文件是 `docs/RESEARCH.md` 当前技术框架的实验计划，由 Codex 按步骤递进执行。
> **范围声明：只执行阶段 0 与阶段 1。阶段 2（`highD` / `inD` / `Waymo`）与阶段 3（`CARLA` / `HIL` / 缩比实车）本次不执行。Codex 完成阶段 1 后立即停止并汇报。**
> **本计划不设任何性能数值门限。** 各步骤只检查工程与数学正确性、隔离合规和结果披露完整性；效果好坏由用户依据真实数字决定继续、精简或调整。
> **数据组织原则：** 不区分“新实验 / 旧实验”。凡对论文有益、设计合理的已封存数据统一合并，按 `RQ1–RQ4` 组织；设计不合理的数据退出主实验（见 1.4）。
> **状态约定：** `已完成` 的步骤与资产禁止重跑、禁止覆盖；`待执行` 的步骤按顺序递进，遇“暂停点”立即停止汇报。

## 0. 目标、环境与不做清单

**目标：** 在严格遵守 `docs/INVARIANTS.md` 的前提下，按 `docs/RESEARCH.md` 的统一问题建模落地“离线知识提炼 → 在线知识甄别与止损 → 主动边界突破”三段式闭环：离线双输出风险流形与三层解耦知识表征、在线信号非对称解耦的单通道共享残差与先验权重零自由参数对称非稀释层次门控、逐点先验传递模型下异方差先验块金解耦（`reducible_lq`）的有限视野潜空间主动搜寻。步骤 0.0、0.1、0.1b 留一定标，步骤 0.2 主评估与 3 个新基线，以及**步骤 0.3 `RQ3` 消融 / $t_0=5$ 冷启动 / `RQ4` 范式错配 / P1 受控单槽计时**均已完成并穿过冻结校验；剩余路径严格收敛为：**1.1 平台 B 扩充 2 个目标 `ADS` → 1.2 全证据汇总与待确认清单**。不再新增任何留一试错轮次。

**场景层次与核心测试前提：** 功能场景与逻辑场景（参数空间与交通交互结构）保持不变，每次复测使用的具体场景（测试用例）互不相同。历史档案与待测候选集中的具体场景互不重合，且禁止在待测具体场景上补跑历史 `ADS`。

**硬件与环境基准：**

| 项目 | 配置 |
|---|---|
| CPU | `Intel i9-14900K`（24 核 / 32 线程） |
| 内存 | 127.7 GB |
| GPU | `RTX 4090 D`（24 GB） |
| 磁盘 | `F:` 剩余约 428.5 GB |
| Python | `conda run -n metadrive`，Python 3.10+ |
| 并发 | 子进程固定 `torch.set_num_threads(1)`，CPU 并发 12–16 workers；采用多进程（非受 GIL 限制的线程）；`Pooled GP` 类 CUDA 臂串行 |

**不做清单：**

1. 不执行阶段 2 与阶段 3。
2. 不修改已封存的原生真值库与外部基线回执。
3. 不修改 `docs/RESEARCH.md`、`docs/EXPERIMENTS.md`、`docs/INVARIANTS.md`、`docs/CLEAN.md`。
4. 不原地改动被 `registration.json` 以 SHA-256 锁定的文件（见 3.2）。
5. 不纳入、不补采 1.4 退出清单中的任何数据。
6. 本次不自动删除任何旧代码或旧结果，只在步骤 1.2 的汇报中列出待确认清单。
7. 不再运行、不再扩展任何含仿射校准或局部门控的臂。

## 1. 论文可用数据：合并清单与退出清单

### 1.1 纳入论文主实验的合并数据（全部为已封存原生真值库）

| 论文角色 | 数据 | 规模与构成 | 封存位置 |
|---|---|---|---|
| `RQ1` 平台 A：高速公路标准冲突 | `HighwayEnv`，4 个功能场景 | 12 个目标 `ADS` × 4 场景 = 48 项任务；8 个全范式历史源，每源每场景 500 点；每目标 2,000 点，预算 200，5 个种子 | 见 1.2 |
| `RQ1` 平台 B：城市交叉口与匝道合流低碰撞率 | `MetaDrive`（物理 50 Hz，动作 10 Hz），4 个多车功能场景 | 当前 20 项任务（确认 16 + 先导 4），步骤 1.1 后扩至 28 项；4 个混合历史源（`RouteMPC` 1 + 强化学习 3），每场景历史 800 点、目标 1,200 点，预算 180（含共同前 20 点），5 个种子 | 见 1.3 |
| `RQ2` 同谱系策略迭代回归 | `HighwayEnv` 固定套件中**真实更换权重**的轮次 | **主评估仅 18 项**：`PPO` 12、持续训练 `DQN` 4、`Continuous SAC` 2；运行至 $\max(500,Q_{90})$；其中 15 项确有新增碰撞。30 项未换权对照无新增碰撞，且单轮选例墙钟合计约 14,426 CPU 秒，**已从常规主评估与消融中压缩移除**，仅在最终汇总需要时作为附录补跑 | `results/unified_ablation/fixed_suite_regression/`、`results/policy_regression/`、`results/dqn_continual_learning/` |
| `RQ3` 解耦消融 | 复用平台 A、平台 B、`RQ2` 三类库 | 零新增仿真；“无离线 `RSS`”臂直接复用已存纯碰撞离线核（平台 A `results/lifelong_transfer/joint_likelihood/models/<scene>/collision_only/`，平台 B 各场景 `models/collision/`），无需重训 | 同上 |
| `RQ3` 动力学稳健性补充 | `HighwayEnv` 反应式背景交通切入 | 4 个目标 × 2,000 点 × 5 个种子 | `results/unified_ablation/supplement/reactive_traffic/`（含 `physical`、`paid`、`paired_results.json`、`paired_results.md`、`pilot_gate.json`） |
| `RQ4` 受控范式错配 | 与 `RQ1` 同一套真值库，仅改历史档案 | 零新增物理仿真；因果配对，待测具体场景集合与随机种子不变 | 同 `RQ1` |

**外部基线与工程对照（存量回执直接读取，不重算；2022–2025 新基线与平台 A 缺失对照于步骤 0.2 补跑，零新增物理仿真；仅步骤 1.1 的新增目标需在全部基线上补跑）。** 按 `docs/INVARIANTS.md` 第 11 条严格区分三类归属，论文与报告中不得混淆：

| 归属 | 基线与来源状态 | 适用 |
|---|---|---|
| 自动驾驶领域已发表方法 | `Huang-BO-RF`（Huang, Sun, Tian, *IEEE T-ITS* 2025，步骤 0.2 新增）、`ATSLG`（Feng et al., *IEEE T-ITS* 2022，步骤 0.2 新增）、`ScenarioFuzz`（存量）；回归选择类 `SDC-Scissor`、`SPECTRE`、`DETOUR`、`Birchler`（存量） | `RQ1`、`RQ2`（`ATSLG` 兼入 `RQ4`） |
| 通用元学习 / 贝叶斯优化已发表方法的领域移植 | `HyperBO`（Wang et al., *JMLR* 2024，步骤 0.2 新增）、`RGPE-Mean`（存量） | `RQ1`（`HyperBO` 兼入 `RQ4`） |
| 本文自建规范工程对照 | `GP50`、严格无历史（平台 A 步骤 0.2 补跑、平台 B 存量）、`Standardized Pooled GP`、静态先验、随机 | `RQ1`、`RQ4` |

首轮主评估与历史留一中留存的内部演化回执仅作工程审计与复用，**不得作为对照方法进入论文正文、图表与论文式报告**。

### 1.2 平台 A 的目录与目标清单

- **4 个场景：** `car_following_braking_onset`（急刹跟车）、`cut_in_onset`（切入）、`cut_out_rear_gap`（前车切出）、`side_encroachment`（侧方侵占）。
- **8 个历史源**（位于 `results/k_shot_adaptation/physical/history/<scene>/`）：

  | 决策范式 | 历史源（规范名 / 目录键） |
  |---|---|
  | 规则 `rule` | `IDM-MOBIL (Hist)`（`history_idm_mobil`）、`FVDM-Lane (Hist)`（`history_fvdm_lane`） |
  | 优化 `optimization` | `Linear-MPC (Hist)`（`history_linear_mpc`）、`Nonlinear-MPC (Hist)`（`history_nonlinear_trajectory`） |
  | 搜索 `search` | `UCT (Hist)`（`history_uct`）、`Beam-Search (Hist)`（`history_beam`） |
  | 学习 `learning` | `PPO (Hist)`（`history_ppo`）、`DQN (Hist)`（`history_dqn_native`） |

- **12 个目标 `ADS`（规范名 / 目录键）：**

  | 来源目录 | 目标（规范名 / 目录键） | 范式 |
  |---|---|---|
  | `results/k_shot_adaptation/physical/target/<scene>/` | `IDM-MOBIL`（`target_idm_mobil`）、`FVDM-Lane`（`target_fvdm_lane`） | 规则 |
  | 同上 | `Linear-MPC`（`target_linear_mpc`）、`Nonlinear-MPC`（`target_nonlinear_trajectory`） | 优化 |
  | 同上 | `UCT`（`target_uct`）、`Beam-Search`（`target_beam`） | 搜索 |
  | 同上 | `PPO`（`target_ppo`）、`DQN`（`target_dqn`） | 学习 |
  | `results/public_ads/physical/target/<scene>/` | `SAC`（`continuous_sac`，前瞻盲测）、`Decision-Transformer`（`decision_transformer`，依赖 `DQN` 示范轨迹）、`MC-PPO`（`online_mc_ppo`）、`Social-DDQN`（`social_attention_ddqn`） | 学习 |

- **离线模型的目录差异（务必注意）：** 平台 A 的 `results/lifelong_transfer/joint_likelihood/models/<scene>/joint/` 只含 `target_kernel.pt` 与 `historical_encoder.pt`，**不含 `prior.json.gz`**；各历史源先验需调用 `testing_methods/history_transfer/joint_likelihood.py` 中的 `build_sources`，结合历史真值与候选池实时导出。平台 B 各场景 `models/joint/` 下已有 `target_kernel.pt`、`prior.json.gz`、`receipt.json`，可直接加载。
- **平台 A 碰撞密度（实测）：** 目标库碰撞数 $M$ 中位数 350，48 项中 31 项 $M\ge T=200$（`side_encroachment` 全部 12 项饱和）。饱和任务上单靠一个高危簇即可填满预算，报告须按 $M\ge T$ 与 $M<T$ 分层（见步骤 0.2）。

### 1.3 平台 B 的目录映射与完整 8 套 `ADS` / 26 项准入矩阵（目录名与场景名不一致，勿找错）

| 标签 | 实际场景 | 目录 | 合格目标（规范名；`✓`=准入，`—`=盲筛淘汰） |
|---|---|---|---|
| `MD-S1` 匝道到达分层合流 | `ramp_arrival_strata` | `results/low_rate/pilot/ramp_arrival_strata/` | `CCPPO`、`PPO-MD`、`Macro-DQN`、`CBF-QP`、`COptiDICE`（5 项；`CL-PPO`/`Frenet-Lattice`/`IDM-MD` 未过盲筛） |
| `MD-S2` 无信号交叉口（反向到达序） | `two_vehicle_unsignalized_intersection_reverse_order` | `results/low_rate/confirmation/banks/two_vehicle_unsignalized_intersection/` | `CCPPO`、`CL-PPO`、`PPO-MD`、`Macro-DQN`、`COptiDICE`、`Frenet-Lattice`、`CBF-QP`、`IDM-MD`（8 项全通过） |
| `MD-S3` 错开到达织入 | `weaving_split_arrival` | `results/low_rate/confirmation/banks/two_vehicle_t_junction_merge/` | `CCPPO`、`PPO-MD`、`Macro-DQN`、`CBF-QP`、`COptiDICE`（5 项；`CL-PPO`/`Frenet-Lattice`/`IDM-MD` 未过盲筛） |
| `MD-S4` 顺序冲突左转 | `left_turn_sequential_conflicts` | `results/low_rate/confirmation/banks/two_vehicle_unprotected_left_turn/` | `CCPPO`、`CL-PPO`、`PPO-MD`、`Macro-DQN`、`COptiDICE`、`Frenet-Lattice`、`CBF-QP`、`IDM-MD`（8 项全通过） |

完整 8 套目标（目录键对照）：`CCPPO`（`ccppo_round`）、`CL-PPO`（`cl_inter`）、`PPO-MD`（`md_ppo_hist`）、`Macro-DQN`（`di_drive_macro_dqn`）、`COptiDICE`（`coptidice`）、`Frenet-Lattice`（`frenet_lattice`）、`CBF-QP`（`cbf_qp`）、`IDM-MD`（`md_idm_policy`）；历史源：`Route-MPC (Hist)`（`target_linear_mpc`，规划）、`PPO-Expert (Hist)`（`md_ppo_expert`）、`CoPO (Hist)`（`copo_inter`）、`SAC-MD (Hist)`（`md_sac_hist`）。对外主报告与论文正文按 `docs/INVARIANTS.md` 第 13 条统一合并汇报为完整 8 块 / 26 项（`5 学习 + 3 规划`），仅在审计存档中保留两轮准入与先导/确认分库溯源。

### 1.4 退出论文主实验的数据（本次严禁纳入评测或补采）

1. **多车低率 `HighwayEnv` 28 项（`HW-S2/S3/S4/S5`）。** 历史库只有 4 个经典源、没有强化学习源，违背“历史档案覆盖目标决策范式”的前提，学习型目标因此相对 `GP50` 为 −4.51 个百分点；目标中还含两对同预训练谱系的微调权重。`HighwayEnv` 的主基准由平台 A 承担，不再补采。
2. **早期 `MetaDrive` 24 项（`results/unified_ablation/metadrive_extension/` 等）。** 历史源只有 4 个纯学习型，缺规划源（`Linear MPC` 任务 −10.2 例），已由平台 B 的混合历史取代。
3. **开发与停机诊断库。** 7–9 月早期探针（`PEARL`、`FBRT`、`CG-BRT`）、`ATBD` 初筛、宽域稀疏 `W1`（已降级为已查看开发库，且缺强化学习源）。

退出的数据仍保留在磁盘，不删除；只是不进入论文主表与本计划的任何评测。

## 2. 阶段性裁决与精简依据

1. **历史铁律：在线增加自由度几乎都会反噬。** 在 100–200 次稀疏二值反馈下，多项在线复杂改动（`CG-BRT`、`Tobit`、`CMD`、`DS-JRT` 22 个候选、`rank_prior`）要么空转要么受损。稳定起作用的是“离线分来源双输出先验 + 在线单通道残差高斯过程 + 对称非稀释层次门控”。
2. **步骤 0.0 裁决（已完成，96 个零泄露留一折 × 5 种子 × 12 臂）：**
   - 局部门控净负面：平台 A（$M\ge3$）第 20 次 `NLL` 显著变差 +0.0025；平台 B 的 `AURC`、$R(100)$ 全面为负。**永久删除。**
   - 逐源仿射校准近零噪声：平台 A `@k0` 显著为负，其余区间跨零。**永久删除。**
   - 极简核 `core` 单条轨迹墙钟平台 A 由 115.1 s 降至 5.6–5.9 s（约 20×），平台 B 由 76.0 s 降至 2.8 s（约 27×）。
   - 线性退火的潜空间探索（$\kappa>0$）在 `core` 上随 $\kappa$ 增大单调改善，低碰撞折（$M\le20$）增益最大，高碰撞折（$M>60$）近零。
3. **步骤 0.1 裁决（已完成，96 折 × 5 种子 × 12 臂，墙钟 2,266.08 s，复算误差 `9.24e-14`）：**
   - **唯一对称非稀释层次先验大胜且减少超参：** $w_0=q_{\mathrm{share}}=(1/2,1/4,1/4)$、$K=4$ 的 `d_sym_k4` 在 $M\ge3$ 综合秩 `0.13636` 断层第 1（$M\ge1$ 并列第 1）；相对耦合保底 `coupled_k4` 全库 91 折 `AURC` 显著提升 `+0.00156`，平台 B 28 折四项发现指标全部统计显著胜出（`AURC +0.00347`、`R(100) +0.00703`、`AURC@100 +0.00387`、`R_UU(100) +0.00693`，4/4 ADS 块全正），且在平台 B 上四项指标同步显著打赢将 $w_0$ 单独设为 $(2/3,1/6,1/6)$ 的双先验方案 `lq_050`，直接省去一组人为超参。
   - **终步归零调度显著胜出：** 单因素对比 `lq_050` 与不归零线性调度 `lq_linear`，在平台 A 63 折上四项核心发现指标全部统计显著胜出（0 负）。
   - **淘汰两项复杂采集组件：** `lq_cluster`（$\omega_{\mathrm{cov}}$）在平台 B 显著输给纯贪心 `greedy`（`R(100) -0.00413`、`R_UU -0.00594`）且选例慢 3 倍；`oc_100`（凸组合期权）全场垫底（12/12，最差折暴跌 −20.4 个百分点）。**两者永久删除。**
4. **步骤 0.1b 终验裁决与永久定标（已完成，96 折 × 5 种子 × 6 新臂，墙钟 1,373.63 s，最大复算误差 `9.24e-14`，零目标接触）：**
   - **采纳方案 A（`reducible_lq`）并永久锁死唯一配置：** $\pi=w_0=q_{\mathrm{share}}=(1/2,1/4,1/4),\,K=4,\,\kappa_0=0.5$ 叠加仅可约在线残差认知方差（`reducible_lq`，零新增超参、同轮选例仅 `+0.026 s`）以 5 臂综合秩 `0.0625` / 8 臂综合秩 `0.1786` 断层第 1；相对 `d_sym_k4`，全库 91 折 `R(100) +0.001143`（`[+0.000009, +0.002235]`，18/68/5）、全库 95 折 `R(100) +0.001095`、平台 B 28 折 `R(100) +0.003102`（`[+0.001535, +0.004228]`）与 `R_UU(100) +0.003677`（`[+0.001166, +0.005712]`）、`B-Covered` 24 折 `R(100) +0.002875`（6/18/0 零负）均 95% 区间严格 > 0；`B-Mismatched` 4 折全面优于 `d_sym_k4`（`+0.20 pp AURC / +0.45 pp R(100) / +0.64 pp R_UU`），平台 A 63 折持平略优（唯一微瑕为 `history_beam/0` 单簇 1 种子回落使全库 `Cluster Recall@100` 差 `−0.00186` 跨零）。
   - **永久淘汰 `branch_lq` 与 `mix_quantile`：** 两者在全库 91 折输给纯贪心 `greedy_sym`，在 `cut_out_rear_gap/history_beam/0` 上 `R(100)` 分别暴跌 `−20 pp` 与 `−36 pp`，在 `B-Mismatched` 反而劣于 `d_sym_k4` 且 `mix_quantile` 慢近 2 倍。同时证伪“换混合分位数可免费抹平完全错配探索代价”的设想，完全错配下探索相对贪心的 `~2.6 pp` 代价属小样本纯目标冷启动固有权衡，如实披露为适用边界。
   - **先验结构敏感性铁证：** `(1/2,1/4,1/4)` 显著击败教科书平坦均匀 `flat_uniform` $1/(M+2)$（全库 91 折 `AURC +0.001466`、`R_UU +0.001933`、`Top20 +0.046` 均 95% 区间严格 > 0；平台 B 28 折全部 5 项发现指标严格 > 0；`B-Mismatched` `R_UU +1.52 pp` 4/4 全胜）；相对三组等权 `prior_third` `(1/3,1/3,1/3)` 全库发现指标统计无差，但冷启动校准全库压倒性更优（`NLL −0.003711` 79/91 胜、`Brier −0.000502` 68/91 胜）且平台 A 全面占优。
5. **步骤 0.2 主评估与 2022–2025 顶刊新基线验收结论（已完成，禁止重跑，严禁回调定标）：**
   - **工程与冻结完整性：** 完成 `branch_lq` / `mix_quantile` 剪枝与 $t_0$ 泛化，5 种子留一抽检 `max_drift=0`，写入 `calibration_frozen.{json,sha256}`（`05755dd67dbec6cf...`）；新增 `testing_methods/baselines/recent.py` 与 `experiments/manifold_transfer/{priors,lock}.py`（`sys.addaudithook(historical_io)` 物理隔离），`pytest` 45 passed；378 条主动轨迹（A 240 + B 100 + 真实换权 18 + 反应式 20），0 新增物理仿真，复算最大误差 `7.82e-14`，非有限浮点 0，显存 0。
   - **主效用与校准全面胜出（仅用目标纯二值在线反馈）：** 相比初版原型，方案 A 跨库小幅全面提升（A `AURC +0.13 pp / NLL -0.0054`、B `AURC +0.16 pp / R(100) +0.55 pp`、回归 `Q90 -11.81`、反应式 `C +1.65`）。平台 A（48 项）`Oracle` 效率 `81.96%`，95% 区间严格击败 `Huang-BO-RF (+10.73 pp*)`、`ATSLG (+2.33 pp*)`、`HyperBO (+2.26 pp*)`、`RGPE-Mean (+3.26 pp*)`、`strict (+8.84 pp*)`、`GP50 (+6.09 pp*)`，`NLL 0.245` 全线显著领先，对称 4 项 `Holm` 中 `A/strict` $p=0.00195$、`A/gp50` $p=0.00293$；低碰撞率合并层（37 项，15 块）`AURC 0.5820` 胜 `Huang-BO-RF (+6.10 pp*)`、`ATSLG (+3.69 pp*)`、`HyperBO (+3.02 pp*)`、`RGPE-Mean (+3.83 pp*)`、`strict (+7.82 pp*)`、`GP50 (+5.39 pp*)`；平台 B（20 项，6 块）`AURC 0.6886` 显著胜全部 10 个对照（`+3.23 pp*` 至 `+22.27 pp*`）且全部五档共同时间窗全胜，`B/strict` 与 `B/gp50` Holm $p=0.0625$ 达 6 块天花板；真实换权 18 项 `Q90=766.14` 相对公开基线压降 `34.9%–53.4%*`，$\ge 5\text{ s/sim}$ 等时全面反超 `+86.3*` 至 `+191.1*`；反应式交通 4 项 `C` 显著胜 `RGPE-Mean (+20.85*)` 与 `GP50 (+19.30*)`。
   - **如实记录的 4 处边界与批次备注：**（i）平台 A（含饱和层）`Cluster Recall@100` 负于每步吃在线目标 `RSS` 且无退火探索的 `HyperBO (-7.53 pp*)` / `Huang-BO-RF (-4.48 pp*)`（在复杂多簇 `MD-S2` 上本文反超 `+8.79 / +16.70 pp`），体现精准高命中收割与广度撒网的权衡；（ii）平台 B 仅在 `MD-S3`（规划历史源仅 3 例碰撞且目标自身 `AUROC(-rss, collision)=0.96`）落后于在线吃目标 `RSS` 的 `Huang-BO-RF` / `HyperBO`；（iii）平台 A `manifold` 实测 `wall_s=26.75 s`（`selection_s=18.13 s`）受 `ThreadPoolExecutor(16)` 与 18 条重型回归长轨迹同槽并发争抢显著拉长（轻并发留一仅 `2.12 s`、初版原型 `10.37 s`、后跑平台 B 仅 `5.45 s`），叠加 8 个 `0.16–0.39 s/sim` 超轻量策略致平台 A 实测与 `0.5 s` 共同窗负于冻结单分支 `HyperBO`/`ATSLG`（而在 4 个 `1.8–14.1 s/sim` 规划器与 `15/30 s` 档全面反超）；（iv）`RQ2` 15 项新增 `new@100=4.56` 高于 `DETOUR (3.35)`、`Birchler (3.71)`、`SPECTRE (2.92)`，略低于 `SDC-Scissor (5.03, -0.47, 7/4/4, CI [-2.75, +1.33])` 统计持平。
6. **平台 A 采样比与高密度饱和分层：** 平台 A 留一池仅 250 点、目标库 31/48 项 $M\ge T=200$，高密度饱和任务上探索项被稀释，主评估须按饱和层（$M\ge T$）与低碰撞率多簇层（$M<T$）分层呈现。
7. **高维策略与测试性价比：** 不在小样本在线阶段引入 `ARD`（在线仅有个位数碰撞正例，自由度增加易过拟合）。人工拼接无关白噪声既耗时（重跑 `GP50` / `RGPE` 需额外 30–60 分钟）又易因未给 `GP50` 开 `ARD` 遭公平性质疑，因此**将该压力测试从必跑主流程移入第 7 节可选扩展**。
8. **长尾并发与视野口径：** 回归库单条最长轨迹约 1,767 秒，主评估与回归消融必须按**最慢任务优先（`LPT`）跨臂混合提交**；同时 `RQ2` 预算上限为 2000，必须把切换率有效视野与探索退火窗显式锁定在合理尺度（见 4.2、4.3）。

## 3. 执行红线与工程约束

1. **遵守 `INVARIANTS.md`：** 目标真值、全库碰撞率、碰撞对象和支撑划分仅评估端可见；选择器只能经 `QueryLedger` 与 `run_isolated` 单向获取已付费反馈；共同前 20 点；种子 `[11, 23, 37, 53, 71]`；`ADS` 整块 `bootstrap` 10,000 次、种子 202；全部报告胜/平/负与最差任务。
2. **不破坏哈希锁：** `results/low_rate/**/registration.json` 与 `results/lifelong_transfer/joint_likelihood/calibration_protocol.json` 锁定了 `testing_methods/history_transfer/{inference.py, shared_private.py, joint_learning.py}` 等文件，禁止原地修改它们与已封存真值库、外部基线回执。
3. **独立新包：**

   | 用途 | 路径 |
   |---|---|
   | 方法实现 | `testing_methods/manifold_transfer/` |
   | 评测驱动 | `experiments/manifold_transfer/` |
   | 结果 | `results/manifold_transfer/` |
   | 测试 | `tests/manifold_transfer/` |

   新包直接加载封存的 `target_kernel.pt`，不引入概率空间 `Risk-UCB` 或在线 `RSS` 门控。已有外部基线读取存量回执配对比较，不重算。
4. **命名与代码风格（`CLEAN.md`）：** 路径与文件名不含版本号、日期、阶段码。代码保持零兼容层、少抽象，默认参数集中在脚本常量或配置文件，不堆冗余命令行开关；不另建独立的清理报告文件。
5. **多维成本核算与缺失处理（`INVARIANTS.md` 第 5–6 条）：** 分别记录原生执行次数、等效仿真时长、适配耗时、选例耗时、实测墙钟、`CPU` 主存峰值与 `GPU` 显存峰值；并行重叠时长不直接累加；中断与不可核验消耗单列。全库零碰撞任务保留绝对命中数、召回率记为未定义；预算内未达 $Q_{50}$ / $Q_{90}$ 的按右删失处理并报告达成比例；实测极值范围不得当作置信区间。
6. **验收原则：** 只设工程与数学正确性、隔离合规的硬检查；不设任何性能数值门限。每个汇报节点如实给出基线与改后读数、样本量、差值、区间、胜/平/负、最差任务及负结果。
7. **不对目标库调参：** 超参只能在历史来源留一折上定标；步骤 0.1b 冻结并记录 SHA-256 后永久锁死定标，严禁在看到目标库结果后回头回调超参（仅允许在步骤 0.3 发现某组件零/负增益时由用户决定整块删减该模块并复核）。
8. **对外口径与术语规范（`INVARIANTS.md` 第 10、11 条）：** 严格使用“功能场景 / 逻辑场景 / 具体场景（测试用例）”描述测试对象，严禁用非专业词汇代指测试用例；内部演化回执不进入论文式表格，基线按 1.1 的三类归属分列。

## 4. 方法实现规格（`testing_methods/manifold_transfer/`）

### 4.1 离线先验复用

加载离线联合训练的 `StandardizedJointKernel`（`target_kernel.pt`）。取冻结共享特征 $z(x)=\mathrm{base.features}(x)$ 及其距离矩阵 $D_\phi$，取原始物理特征距离 $D_{\mathrm{raw}}$；取各来源碰撞通道潜先验均值 $\mu_{m,0}(x)$ 与方差 $v_{m,0}(x)$（先验张量的 `means[:, :, 0]` 与 `blocks[:, :, 0, 0]`）。平台 A 的先验按 1.2 的说明用 `build_sources` 导出，平台 B 直接读 `prior.json.gz`。主基准沿用已冻结的 96 个留一核与封存离线核，不推倒重训。

### 4.2 在线单通道共享残差与唯一对称非稀释层次门控

分支共 $M+2$ 条：$M$ 个历史分支（先验为 $\mu_{m,0}$，不做逐源仿射）、`shared_target`（冻结流形纯目标）、`raw_target`（原始物理特征纯目标）。

1. **单通道纯碰撞：** 在线只用原生碰撞（协方差维度 $2N\to N$），所有分支共享 1 套 `shared` 残差核与 1 套 `raw` 残差核；`shared` 核按 `lr=0.003`、`raw` 核按 `lr=0.01` 分组优化；复用 `testing_methods/common/gp_laplace.py` 与隐式微分接口，温启动，按 `adaptation_due` 节奏更新。
2. **全局 `Fixed-Share` 门控**（已在 `testing_methods/manifold_transfer/selection.py` 内独立实现，不继承 `adaptive_transfer/selection.py`）：权重按查询前纯碰撞伯努利对数似然递推；采用**先验权重零自由参数**的两层对称最大熵二叉树先验 $\pi=w_0=q_{\mathrm{share}}=(1/2,\,1/4,\,1/4)$——顶层按无差别原则平分“可由历史迁移”($1/2$，组内 $M$ 源均分 $\frac{1}{2M}$) 与“纯目标拟合”($1/2$)，纯目标层再平分“共享流形有效”(`shared_target`, $1/4$) 与“流形失配退回原始物理空间”(`raw_target`, $1/4$)，由此锁定切换至目标族 / 原始空间的常数编码代价 $\ln 2$ / $\ln 4$，彻底消除历史源数 $M$ 引发的多重性稀释（`Gate` 另支持 `w0=share_target=None` 展开为教科书平坦均匀 `flat_uniform` 即每分支 $\frac{1}{M+2}$，专供步骤 0.1b 稳健性核验与 `RQ3` 稀释消融）。
3. **有效参考视野与切换率：** 锁定 $K=4$ 与 $\eta=4/T_{\mathrm{ref}}$，其中有效参考预算 $T_{\mathrm{ref}}=\min(T,200)$（平台 A 取 200、平台 B 取 180、`RQ2` 回归锚定 200，防止 $\eta$ 缩水 10 倍锁死逃逸），与 $\eta=O(1/T_{\mathrm{ref}})$ 理论尺度严格一致。
4. 单元测试已覆盖权重逐步归一化、平坦均匀与对称层次展开、逐分支下界 $\ge \eta q_{\mathrm{share}}$ 成立。

### 4.3 有限视野异方差先验块金解耦去压缩潜空间主动搜寻（已锁定方案 A：`reducible_lq`）

直接使用各分支单通道 `Laplace` 潜后验均值 $\mu_m^{(t)}(x)$ 与方差 $\sigma_m^{2,(t)}(x)$，**不经过 `logistic_moments` 的概率空间方差**。由于离线源向在线阶段传递逐点边际先验 $(\mu_{m,0}(x),v_{m,0}(x))$（避免存储 $O(M|\mathcal{U}_0|^2)$ 稠密协方差矩阵并支持黑盒先验接口），在诱导核函数 $K_m(x,x')=K_{\mathrm{res}}(x,x')+v_{m,0}(x)\mathbf{1}_{x=x'}$ 下，任何未测候选 $x\notin\mathcal{P}_t$ 的预测方差均满足精确正交分解：

$$\sigma_m^{2,(t)}(x)=v_{m,0}(x)+\tilde\sigma_m^{2,(t)}(x),\quad \tilde\sigma_m^{2,(t)}(x)=\big(\sigma_m^{2,(t)}(x)-v_{m,0}(x)\big)_+\ge 0$$

其中历史分支的离线先验方差 $v_{m,0}(x)$（`model.extra[:, ix]`，纯目标分支恒为 $0$）等价于历史稀疏区引入的**异方差不可约先验块金**（无法经邻域目标查询缩减），仅保留于预测概率与门控似然校准（维持 `NLL`/`Brier` 无偏），不在探索项中重复计入；探索项只合成可通过目标查询缩减的在线残差认知方差 $\tilde\Sigma_{\mathrm{within}}=\sum_m w_m\tilde\sigma_m^2$ 与跨源分歧方差 $\Sigma_{\mathrm{dis}}=\sum_m w_m(\mu_m-\mu_{\mathrm{mix}})^2$：

$$a_t(x)=\mu_{\mathrm{mix}}^{(t)}(x)+\kappa_0\lambda_t\sqrt{\tilde\Sigma_{\mathrm{within}}^{(t)}(x)+\Sigma_{\mathrm{dis}}^{(t)}(x)}$$

锁定 $\kappa_0=0.5$、$t_0=\mathrm{len}(\mathrm{initial})$（主协议 $t_0=20$；步骤 0.3 极短冷启动子实验 $t_0=5$）、有效退火窗 $T_{\mathrm{decay}}=\min(T,500)$，当 $t_0<t\le T_{\mathrm{decay}}$ 时 $\lambda_t=\sqrt{(T_{\mathrm{decay}}-t)/(T_{\mathrm{decay}}-t_0)}$，当 $t>T_{\mathrm{decay}}$ 时 $\lambda_t=0$（终步严格归零）。

**代码保留与前缀泛化边界：** 冻结前从 `selection.py`、`ledger.py` 与 `tests/manifold_transfer/` 彻底删除已淘汰的 `branch_lq` 与 `mix_quantile`，仅保留正式方法 `reducible_lq`，以及专供 `RQ3` 机理消融的 `latent_quantile`（对应 `full_var_lq` 臂，未剥离 $v_{m,0}$）、`greedy`（对应 `latent_greedy` 臂）与 `Gate` 的 `flat_uniform`；同时将 `selection.py`、`posterior.py`（`fit(paid, labels, warmup=t0)`）与 `ledger.py` 中硬编码的前缀长度 `20` 统一泛化为 `t0 = len(initial)`（当 `len(initial)==20` 时必须逐位浮点零漂移）。步骤 0.3 另在 `RQ3` 消融脚本中接入 `prob_ucb`（`torch_moments` 混合概率均值 + $\kappa_0\lambda_t\sqrt{\mathrm{Var}_{\mathrm{prob}}}$）、`lse_straddle`（$1.96\sqrt{\tilde\Sigma_{\mathrm{within}}+\Sigma_{\mathrm{dis}}}-|\mu_{\mathrm{mix}}|$）与 `online_rank_rss`。

**独立失效簇覆盖率 `Cluster Recall@100`（评估端指标，选择器不可见）：** 在评估端复用 `experiments/low_rate/scoring.py` 已登记的历史支撑半径 $\rho$（去重历史碰撞点中位最近邻距离），对目标碰撞具体场景按归一化参数空间内连接半径 **$1.5\rho$** 的单链接连通分量聚类（实测平台 B 全 20 项均为 3–13 簇、平台 A 四场景均稳健多簇，零全空退化）；将至少含 2 个碰撞点的连通分量记为一簇，前 100 次付费查询至少命中 1 个碰撞点的簇占全部簇的比例即 `Cluster Recall@100`。若极稀疏折的簇数为 0 则该指标记为未定义，并报告簇数 $\le 1$ 的任务数。

## 5. 阶段 0：零物理仿真验证

### 前置资产【已完成，只复用，禁止重跑】

- `results/manifold_transfer/history/` 下 96 个零泄露历史留一离线核（`target_kernel.pt`、`training.json`），平台 A 32 单元 + 平台 B 16 单元，每单元两个方向。
- 480 条留一审计回执 `joint.json.gz`（仅供工程审计，不进入论文）。
- 首轮主评估诊断：`calibration_frozen.{json,sha256}`、`paired.{md,json.gz}`、`evaluation.json.gz`、`inputs.json.gz`（已于步骤 0.1 移入 `results/manifold_transfer/initial_diagnosis/`）。

### 步骤 0.0 历史留一技术路线试金石【已完成】

96 折 × 5 种子 × 12 臂，墙钟 2,820 s，产出 `experiments/manifold_transfer/route_screen.py`、`results/manifold_transfer/route_screen.{md,json.gz}`；0 个 `NaN` / `Inf`；全程未读取目标库。拍板结论见第 2 节：**删除逐源仿射校准与局部门控，锁定 `core` 主干，探索项保留。**

### 步骤 0.1 代码剪枝、首轮归档与零泄露 12 臂正交竞选【已完成，禁止重跑】

已完成主干剪枝（`posterior.py` 131 行、`selection.py` 120 行，`pytest` 14 passed）、首轮归档至 `results/manifold_transfer/initial_diagnosis/`，并在 96 个零泄露留一折上完成 12 臂 × 5 种子 = 5,760 条轨迹（墙钟 2,266.08 s，单进程主存峰值 585.4 MiB，显存 0，最大复算误差 `9.24e-14`，零目标接触），产出 `results/manifold_transfer/contest.{md,json.gz}` 与 `contest_pairs.csv`。核心裁决见第 2 节第 3–4 条：**锁定对称非稀释层次门控骨架 `d_sym_k4`（$\pi=(1/2,1/4,1/4),K=4$），永久淘汰 `lq_cluster`、`oc_100`、`lq_linear`**；尚未冻结配置。

### 步骤 0.1b 抗异方差劫持与先验结构 6 臂终验【已完成，已拍板方案 A，禁止重跑】

已通过 `experiments/manifold_transfer/antihijack.py`（内置 `sys.addaudithook(history_only)` 强制零目标读取）在 96 折 × 5 种子上完成 6 臂 = 2,880 条轨迹（墙钟 1,373.63 s，单进程主存峰值 579.74 MiB，显存 0，最大复算误差 `9.24e-14`，`pytest` 43 passed，未触碰 `protocol.json` 与 `contest.*`），产出 `results/manifold_transfer/antihijack.{md,json.gz}`。核心裁决见第 2 节第 4 条：**用户已拍板采纳方案 A（`reducible_lq` + $\pi=(1/2,1/4,1/4)$ + $K=4, \kappa_0=0.5$），永久淘汰 `branch_lq` 与 `mix_quantile` 并锁死定标。** 剪枝落选分支与写入 `calibration_frozen.json`（含 SHA-256）并入步骤 0.2 前置收口一次性执行，此后严禁再新增任何留一试错。

### 步骤 0.2 方案 A 剪枝冻结、合并核心库主评估与 2022–2025 顶刊新基线接入【已完成，禁止重跑】

> **实测执行回执：** 末次评测墙钟 2,949.91 s，共 `378` 条主动轨迹，付费 `84,165` 次，等效仿真 `384,342.2 s`，单进程主存峰值 `1,436.2 MiB`，显存 `0.00 MiB`，最大复算误差 `7.82e-14`，非有限浮点 `0`，`pytest` `45 passed`；核心结论与 4 处边界裁决见第 2 节第 5 条；产出 `results/manifold_transfer/{calibration_frozen.{json,sha256},paired.{md,json.gz},evaluation.json.gz,inputs.json.gz,contrasts.csv,gates.csv,losses.csv}` 与 `testing_methods/baselines/recent.py`、`experiments/manifold_transfer/{priors,lock}.py`。以下规格清单保留用于审计追溯。

**前置代码收口与永久冻结（执行主评估前同步完成）：**
1. **剪枝落选分支、$t_0$ 泛化并冻结方案 A：** 从 `testing_methods/manifold_transfer/selection.py`、`experiments/manifold_transfer/ledger.py` 与 `tests/manifold_transfer/` 删除已淘汰的 `branch_lq` 与 `mix_quantile`（保留 `reducible_lq`、`latent_quantile`、`greedy` 与 `Gate` 的 `flat_uniform`），并将 `selection.py`、`posterior.py`（`fit(..., warmup=t0)`）与 `ledger.py` 中硬编码的 `20` 统一泛化为 `t0 = len(initial)`；跑通 `pytest` 并抽检 1 折 $t_0=20$ 的 `reducible_lq` 确认与 `antihijack.json.gz` 零漂移；将唯一冻结配置 `Settings(w0=(0.5, 0.25, 0.25), share_target=(0.5, 0.25, 0.25), k=4, acquisition="reducible_lq", kappa=0.5)` 写入 `results/manifold_transfer/calibration_frozen.json` 与 `.sha256`（记录 `contest.json.gz` 与 `antihijack.json.gz` 双证据 SHA-256 及收口后 `posterior.py` / `selection.py` / `ledger.py` 代码 SHA-256）。
2. `experiments/manifold_transfer/banks.py`：`regression()` 仅产出 `changed == True` 的 18 项真实换权任务（跳过 30 项未换权）；平台 A 加载 `ExecutionBank` 时同步按 `experiments/rss.py` 派生轨迹级连续 `RSS` 裕度（注意 `bank(case).feedback` 不含 `rss_margin` 字段），专供补跑平台 A `strict`、`huang_bo_rf` 等合法读取已付费 `RSS` 的对照使用（`manifold` 本身仍只接收纯二值 `binary` 反馈）。
3. **新增 3 个 2022–2025 顶刊公开基线实现与评测接入**（集中置于 `testing_methods/baselines/recent.py`，单元测试置于 `tests/manifold_transfer/test_recent_baselines.py`，离线先验缓存于 `results/manifold_transfer/baselines/{hyperbo,atslg}/`，付费轨迹缓存于 `results/manifold_transfer/paid/<method>/`，严守 `QueryLedger` + `run_isolated` 隔离与零目标泄露；在平台 A 240 条 + 平台 B 100 条上按相同 `t_0=20` 前缀与 `t=21` 留出校准快照运行，零新增物理仿真）：
   - `huang_bo_rf`（Huang, Sun, Tian, *IEEE T-ITS* 2025）：无历史随机森林代理（`sklearn.ensemble.RandomForestRegressor(n_estimators=100, bootstrap=True, n_jobs=1, random_state=seed)`），在已付费目标反馈上拟合碰撞优先连续目标 `y_obj = collision + 0.25 * expit(-z_rss)`（其中 `z_rss` 仅由当前已付费目标裕度在线标准化，严格零历史信息），以决策树预测均值与标准差的 UCB（$\beta=1.0$）在剩余候选池选例，并在 `t=21` 输出基于已付费碰撞标签的随机森林概率校准快照（`RandomForestClassifier` 或树预测截断概率）。
   - `hyperbo`（Wang et al., *JMLR* 2024）：离线多源预训练单一共享 GP 函数先验 $(m_\theta(x), k_\theta(x,x'))$（2 层 MLP 均值函数 + 深度 Matérn-5/2 核，在当前场景全部 $M$ 个历史源的标准化碰撞优先目标 `y_obj` 上最大化各源精确 GP 对数边际似然之和，严格不接触目标库）；在线冻结 $(m_\theta, k_\theta)$ 后用**单一 GP** 在已付费目标 `y_obj` 上条件化，以 UCB（$\beta=1.0$）选例，并在 `t=21` 以高斯 CDF 跨越阈值 `0.625`（同 `rgpe.py`）输出校准快照。
   - `atslg`（Feng, Feng, Sun, Zhang, Liu, *IEEE T-ITS* 2022）：离线单代理模型（SM）先验——在合池历史档案上拟合单一二分类 `Laplace` GP（与现有特征同构，严格零目标泄露）导出待测池先验对数几率 $\mu_{\mathrm{SM}}(x)$；在线在待测目标的已付费纯二值碰撞反馈上用二分类 `Laplace` GP（复用 `testing_methods/common/gp_laplace.py`）建模代理–目标残差，结合预测碰撞关键度与认知不确定性选例，并在 `t=21` 输出校准概率快照。
4. `experiments/manifold_transfer/evaluate.py`：
   - 更新 `frozen()` 校验新冻结架构（校验 `contest.json.gz`、`antihijack.json.gz` 证据哈希与剪枝收口后代码哈希，并将 `w0`/`share_target` 列表还原为元组构造 `Settings`）；
   - 总行数断言由 `408` 改为 `378`（A 240 + B 100 + 真实换权 18 + 反应式 20）；已核实平台 A 全部 5 种子均满足 `order[:20] == prefix`，无需额外重放 `prediction.json.gz`；
   - 补跑平台 A 的 `strict` 对照（48 项 × 5 种子 = 240 条轨迹，按 `experiments/low_rate/selection.py` 规格运行双通道 `StandardizedJointKernel(dim, deep=False)` + `MarginScale(0., 1.)` + `raw_only=True, ucb=False`，与平台 B 严格同口径，预计约 4–8 分钟；独立缓存至 `results/manifold_transfer/paid/strict_A/`，结果并入对应平台 A 记录行的 `methods["strict"]` 字段，保持总行数 `378`）；同时在平台 A/B 接入 `huang_bo_rf`、`hyperbo`、`atslg` 并记入对应记录行的 `methods` 字段与时间窗核算；
   - 并发提交改为**最慢任务优先 `LPT` 调度**（优先提交 18 项回归长轨迹，再提交 A/B/`strict`/3 个新基线/反应式）；为 A/B 计算 `Cluster Recall@100`（连接半径 $1.5\rho$）、**Oracle 归一化效率**（$\mathrm{AURC}/\mathrm{AURC}_{\max}$）并标记饱和层（$M\ge T$）与未饱和层（$M<T$）。
5. `experiments/manifold_transfer/report.py`：补出饱和层 / 未饱和层分层表、Oracle 归一化效率、`Cluster Recall@100` 与对称 4 项 `Holm` 校正（`A/strict`、`A/gp50`、`B 合并/strict`、`B 合并/gp50`）；将 `huang_bo_rf`、`hyperbo`、`atslg` 纳入平台 A/B 主表、留出校准表与共同物理时间窗对比（含 0.5/5/15/30 s 假设）；兼容方案 A 冻结元数据；按 `INVARIANTS.md` 第 11 条分三类归属呈现基线，不将 `joint` 内部演化回执列入论文主表。

在合并核心封存库上运行最终冻结配置（与 3 个新基线、平台 A `strict`），并读取存量外部基线回执做配对比较：

| 库 | 内容 | 对应 RQ |
|---|---|---|
| 平台 A | 高速公路 48 项（预算 200）；补算 `AURC`（第 21–200 次）、Oracle 归一化效率、$R(100)$、$R_{\mathrm{UU}}(100)$；**补跑平台 A 的 `strict` 对照**（凑齐对称 4 项 `Holm` 家族）及 **3 个 2022–2025 新基线**（`huang_bo_rf`、`hyperbo`、`atslg`） | `RQ1` |
| 平台 B | `MetaDrive` 20 项（`MD-S1` 至 `MD-S4`，标注确认 / 先导）及 **3 个 2022–2025 新基线**（`huang_bo_rf`、`hyperbo`、`atslg`） | `RQ1` |
| 回归 | **18 项真实换权任务**（含 15 项确有新增碰撞），口径复用 `experiments/low_rate/regression_audit.py`；**不运行 30 项未换权对照**（最慢单条约 1,767 s，决定本步墙钟下界） | `RQ2` |
| 稳健性 | `HighwayEnv` 反应式背景交通切入 4 目标 | `RQ3` |

**验收（只检查工程完整性）：** 无崩溃；无 `NaN` / `Inf`；新基线单元测试全过；账本复算与回放的最大绝对误差小于 $10^{-12}$；封存真值库与存量外部基线回执的哈希未变。

**汇报内容（不设数值门限）：**

1. 每个库的并列表：本文方法与全部外部基线及对照（按 1.1 三类归属分列，含 `huang_bo_rf`、`hyperbo`、`atslg`），含样本量、均值、配对差、`ADS` 整块 95% 区间、胜/平/负与最差任务。
2. `RQ1`：平台 A 的 $C(200)$、`AUC`、`AURC`、Oracle 归一化效率、$R(100)$、$R_{\mathrm{UU}}(100)$，及剔除 `Decision Transformer` 的敏感性子集；平台 B 总体与去掉 `MD-S2` 后的 `AURC` 差、$R_{\mathrm{UU}}(100)$。
3. **饱和层与未饱和层：** 平台 A 按 $M\ge T$ 与 $M<T$ 分层；平台 B（全部 $M<T$）与平台 A 的 $M<T$ 子集合并为低碰撞率多簇层，另报 `Cluster Recall@100`。
4. `RQ2`：18 项真实换权的 $Q_{90}$、实际付费查询、`AUC@500`、前 100 次新增命中；其中 15 项确有新增碰撞的子集。
5. 固定前缀预测：第 20 次共同前缀后的留出集 `NLL`、`Brier` 与前 20 名命中（含 3 个新基线）。
6. 开销：单条轨迹适配、选例与总墙钟；共同时间窗内命中数，并给出单次仿真 0.5 s、5 s、15 s、30 s 假设下的等时盈亏；回归库须明确指出低单次仿真成本下 $O(N^3)$ 精确求解带来的墙钟劣势边界。
7. 诊断：门控权重（历史迁移族、`shared_target`、`raw_target`）随查询的演化；前 60 步探索项占比；平台 A `target_beam/cut_out_rear_gap` 的命中与源权重轨迹。

**暂停点：【本暂停点已完成用户审阅，待启动步骤 0.3。】** 严禁据目标库结果回调步骤 0.1/0.1b 定标。

### 步骤 0.3 `RQ3` 机理消融、`t_0=5` 极短冷启动与 `RQ4` 范式错配压力测试【已完成，零新增物理仿真，禁止重跑】

> **实测执行回执（含 P1 受控单槽计时）：** 新增模块 `testing_methods/manifold_transfer/ablations.py`、`experiments/manifold_transfer/{ablation,cold_start,mechanisms,mismatch,regression_arms,study_audit,study_inputs,study_replay,study_report,subset_training,timing_bench}.py` 与 `tests/manifold_transfer/test_ablations_and_mismatch.py`；冻结配置 SHA-256 仍为 `05755dd6...` 零改动；独立 `pytest` `52 passed in 46.96s`；全部 5 类结果 `nonfinite=0`、`new_physical_calls=0`、全局复算最大误差 `8.53e-14`：
> - **`t_0=5` 极短冷启动（`cold_start.{md,json.gz}`，2,040 条轨迹，`T=100`）：** 首撞达成率 `100%`；`低碰撞率合并`（37 项）`AURC 0.3712` 显著胜全部 5 对照（`HyperBO +2.63 pp*`、`ATSLG +3.01 pp*`、`RGPE-Mean +3.11 pp*`、`Huang-BO-RF +6.52 pp*`、`strict +7.28 pp*`）；`B 合并` `AURC 0.4970` 全胜（`+4.77*` 至 `+8.88* pp`）；`A` 首撞均值 `3.82` 显著快于 `Huang-BO-RF (-1.45*)` 与 `strict (-1.65*)`。
> - **受控单槽位时延（`controlled_timing.{md,json}`，28 条串行 1-thread CPU 轨迹，测前主机 CPU `0.9%`）：** 本文 `wall_s = 4.130 s`（比 `Huang-BO-RF 11.030 s` 快 `2.67×`、比 `strict 14.748 s` 快 `3.57×`、比 `GP50 64.343 s` 快 `15.58×`），在 `measured / 0.5 s / 5 s / 15 s / 30 s` 全部 5 档公共时间窗均居第 1（`130.25 / 128.50 / 130.25 / 130.25 / 130.25` 命中）。
> - **`RQ3` 机理消融（`ablations.{md,json.gz}`，2,516 条轨迹与 `mechanism_diagnostics.json`）：** 正面效应——`no_offline_rss` 在 `低碰撞率合并 (-1.29* pp)` / `B 合并 (-2.64* pp)` / `R_UU(100) (-3.35* 至 -10.50* pp)` 与 `NLL` 全线显著掉分；`latent_greedy` 在 `A / A 未饱和 / 低碰撞率 / B` 全部 `AURC` 显著劣于 `reducible_lq`；`full_var_lq` 在 `Cluster@100`（`A -1.52* pp`、`低碰撞率 -3.08* pp`）及错配下（`A 未饱和 -0.21* pp`、`低碰撞率 -0.15* pp`）显著落后；`lse_straddle` 在 B 溃败 `-20.10* pp`；未校准 `online_rss_gate` 在 B 显著伤 `NLL (+0.0165*)` 且诊断证实 `car_following_braking_onset` 上 `80.5%–92.0%` 步向最差历史源赋更大权重。诚实披露 3 项张力——（1）因果秩归一化 `online_rank_rss` 与纯二值门控在全队列 `AURC` 上 95% 区间跨零（受 `target_beam/cut_out_rear_gap` s11/s23 `-0.3178/-0.2852` 拉动），且全局留出 `t=21` `NLL` 优 `0.0048–0.0061`；（2）`flat_uniform` 仅在 B `AURC` 弱于本文 `-0.19* pp`，但在全覆盖库中享有更低 `t=21` `NLL (-0.0040 至 -0.0061)` 与更高 `Cluster@100 (+1.38* 至 +8.08* pp)`；（3）低碰撞率信息诊断于 `101≤M<200` / `51≤M≤100` 桶呈强正累计对数损失差（`+0.42` / `+2.46 nats @60`），`M≤50`（20 对）随探索分叉转负（`-0.70 @60`）但 `holdout_nll 0.11835` 仍略低于 `0.12064`。
> - **`RQ4` 范式错配（`mismatch.{md,json.gz}`，24 子集重训 72 模型，1,360 条轨迹）：** 在 A、低碰撞率及 `B 规划型`（留 3 RL 源，6/6 零损，胜 `GP50 +9.00 pp`、`strict +9.64 pp`、`ATSLG_mm +8.33 pp`、`HyperBO_mm +4.65 pp`）全面占优；在仅余单源 `target_linear_mpc` 的 `B 学习型`（`MD-S1/S3` 仅 1/3 例碰撞）彻底避免 `HyperBO_mm (-24.60* pp)` 崩溃并持平 `ATSLG_mm`，但因近零碰撞单源在 $y=0$ 样本似然虚高导致 `MD-S1/md_ppo_hist (-32.78 pp)` 回撤（组均值相对 `GP50 -3.68 pp` 跨零）。以下规格保留追溯。

**（一）`RQ3`：7 臂机理消融**（每臂只切换一个开关，基准为方案 A 冻结配置 `reducible_lq`；并发池跨臂按 `LPT` 优先提交回归 36 条长轨迹，其余 A/B 臂协同并发）：

| 臂 | 切换 | 检验的论点 | 运行库 |
|---|---|---|---|
| `no_offline_rss` | 离线核换为已存纯碰撞核（A：`collision_only/`，B：`models/collision/`，全部已核实落盘，零重训） | 离线连续 `RSS` 塑造风险流形的价值 | 平台 A、B |
| `online_rss_gate` | 保持单通道残差后验不变，仅在门控更新端混入 `0.1 * rss_ll`（由离线条件 `RSS` 高斯预测通道 1 + 观测噪声计算；平台 A 从轨迹经 `experiments/rss.py` 派生真实 `RSS`，平台 B 读 `trials.json.gz`） | 纯粹隔离在线绝对 `RSS` 门控风格偏置危害（不跑回归库，避免缺失 `rss` 字段及双通道超时） | 平台 A、B |
| `online_rank_rss` | 保持单通道残差后验不变，将已付费目标 `RSS` 与离线分源预测 `RSS` 均做单调秩/正态分位归一化后再以 `0.1 * rank_rss_ll` 混入门控 | 直接反证单调秩归一化能否消除跨架构跟驰风格偏置（零物理仿真，不跑回归库） | 平台 A、B |
| `flat_uniform` | 门控先验与转移分布改回教科书标准平坦均匀 $\pi_j=1/(M+2)$（Herbster & Warmuth 1998，同 $K=4$；平台 A $M=8$ 时为 $(0.80,0.10,0.10)$，平台 B $M=4$ 时为 $(2/3,1/6,1/6)$） | 对称非稀释层次先验抵抗历史源数 $M$ 稀释的价值（定理 2） | 平台 A、B、回归 |
| `latent_greedy` | $\kappa_0=0$（同对称门控） | 有限视野潜空间主动探索的净增益 | 平台 A、B、回归 |
| `full_var_lq` | 切换回 `latent_quantile`（探索项不剥离不可约异方差先验块金 $v_{m,0}$） | 不确定性角色解耦（先验块金留校准、可约残差方差入探索）的独立价值（定理 3） | 平台 A、B、回归（或 A、B 及 `RQ4`，优先 A、B 及 `RQ4` 以控墙钟） |
| `prob_ucb` | 概率空间上置信界（`torch_moments` 混合概率均值 + $\kappa_0\lambda_t\sqrt{\mathrm{Var}_{\mathrm{prob}}}$） | 概率空间 $O(p^2(1-p)^2)$ 方差塌缩 | 平台 A、B |

回归 18 项真实换权只跑 `flat_uniform` 与 `latent_greedy` 两臂（共 36 条长轨迹）。另加 `lse_straddle`（$1.96\sqrt{\tilde\Sigma_{\mathrm{within}}+\Sigma_{\mathrm{dis}}}-|\mu_{\mathrm{mix}}|$）于平台 B 作命中导向对比。保存 `results/manifold_transfer/mechanism_diagnostics.json`，除低碰撞率分桶信息增益、风格偏置似然偏移、门控权重演化轨迹与回归新增碰撞逃逸轨迹外，额外导出**跨控制器 `RSS` 风格偏置物理机理可视化数据**（同一典型场景池下规划型如 `cbf_qp`/`target_linear_mpc` 与学习型如 `ccppo_round`/`target_ppo` 的 `RSS` 裕度分布、原生碰撞分布与在线门控似然偏移，供论文作图）。

**（二）`RQ1` 极短冷启动补充子实验（`t_0=5`，预算 $T=100$，零新增物理仿真，约 15 分钟）：**
- 在平台 A（48 项 × 5 种子 = 240）与平台 B（20 项 × 5 种子 = 100）上统一使用 `prefix[:5]` 启动，预算 `100`，复用 `t0 = len(initial)` 泛化与 `rgpe.py` 原生 `minimum=2` 支持，同口径配对运行 6 方法：**最终冻结版方案 A（`reducible_lq`）、`huang_bo_rf` (2025)、`hyperbo` (2024)、`atslg` (2022)、`rgpe_mean`、`strict`**。
- 报告首撞查询数 `First-Hit`（无碰撞删失处理）、`C(20)`、`C(50)`、`R(50)`、`R(100)` 与第 6–100 次 `AURC@100`，产出 `results/manifold_transfer/cold_start.{md,json.gz}`，量化释放早期冷启动知识迁移增益并正面回应“前 20 步盲抽浪费”质疑。

**（三）`RQ4`：严格留出同范式压力测试**（零新增物理仿真，需重训离线核与对照先验，约 25–35 分钟）。只改历史档案，不改待测具体场景集合与随机种子。

1. 按目标的决策范式整类移除同范式历史源。平台 A 的四类范式见 1.2；平台 B 分为规划型（历史源 `target_linear_mpc`）与强化学习型（`md_ppo_expert`、`copo_inter`、`md_sac_hist`）两类，目标按真实范式归类（`frenet_lattice`、`cbf_qp` 归规划型，`ccppo_round`、`cl_inter`、`md_ppo_hist`、`di_drive_macro_dqn` 归强化学习型）。注意平台 B 移去全部 3 个强化学习源后仅余单一规划源 `target_linear_mpc`（已核实 `train_target` 支持单源；且 `MD-S1`、`MD-S3` 剩余历史仅含 1–3 例碰撞，天然构成“近零碰撞历史档案下的极端退化压力测试”，如实报告）。
2. **必须在留出后的剩余历史子集上重训离线双输出核，并同步在完全相同的 24 个剩余历史子集上重训 `hyperbo`（24 个预训练 GP 先验）与 `atslg`（24 个单代理 SM 先验）**，严禁复用在全部历史源上训练的核或先验（杜绝表征泄露）。平台 A 每场景 4 个留出子集共 16 个、平台 B 每场景 2 个共 8 个。
3. 将留出后的完整方法与重训 `hyperbo`、重训 `atslg`、`GP50`、严格无历史及完整历史基准做严格因果配对比较，直证单一预训练先验/单代理修正的负迁移风险与本文对称非稀释双轨保底的平稳退化；专项记录完全错配下 `shared_target` 与 `raw_target` 的权重演化及 `shared_params` 漂移诊断（检验无权求和梯度是否拖慢 `shared_target` 退化）；平台 B **必须按“规划型目标 vs 学习型目标”分范式报告**。平台 B 扩充目标后（步骤 1.1）补跑新增目标的 `RQ4` 臂。

**验收：** 工程完整性同上。全量如实披露各臂相对基准的配对差与 95% 区间、胜/平/负、最差任务。对没有正净增益的模块明确标出，并交由用户决定是否删除；不得自行保留或删除。

## 6. 阶段 1：平台 B 扩充目标并汇总

### 步骤 1.1 平台 B 扩充 2 个独立谱系目标 `ADS`（已完成，Round 1 + Round 2 物理盲筛 5,747 次 + 正式目标采集 7,200 次，共 12,947 次仿真，回放耗时 10,735.79 s）

> 属事后扩样本：开跑前锁定候选名单与准入顺序，准入只凭物理盲检，准入者全部纳入，原 6 个目标的结果与扩充后的 8 个目标结果并列报告。

1. 这里新增的是**被测自动驾驶系统（Target ADS / SUT）**，不是外部测试方法基线；基线仍为 `GP50`、`RGPE-Mean`、`Pooled GP`、`ScenarioFuzz` 等，不变。
2. 现有目标与历史源见 1.3。
3. 新增目标从**已在 `controllers/metadrive/sources.json` 登记**（含 URL 与 SHA-256）且仓库已有推理实现的独立谱系中，按以下顺序选取。**允许联网下载已登记的检查点，但必须逐文件核验 SHA-256，严禁绕过校验；下载失败或校验未通过时，不执行该候选对应的实验，记录原因，顺位改用后续候选。**

   | 顺序 | 标识 | 范式 | 来源与实现 |
   |---|---|---|---|
   | 1 | `md_cdt` | 序列安全决策 `Transformer`（`CDT`） | 本地缓存已就绪：`cache/metadrive_agents/osrl_weights/cdt/{model.pt, config.yaml}`；推理实现 `controllers/metadrive/published.py` 中的 `CDTPolicy` |
   | 2 | `md_cpq_hist` | 离线安全强化学习（`CPQ`） | 需按 `sources.json` 登记 URL 下载到 `cache/metadrive_agents/osrl_weights/cpq/{model.pt, config.yaml}` 并核验 SHA-256；推理实现 `controllers/metadrive/published.py` 中的 `cpq_actor` |
   | 3 | `ts2c_bc_teacher` | 行为克隆（`BC`） | 本地缓存已就绪：`cache/metadrive_agents/TS2C/egpo_utils/saved_expert/bc_expert.npz`；推理分支在 `controllers/metadrive/published.py`；前序候选失败或盲检未过时递补 |
   | 备选 | `ippo_inter` | 多智能体 `PPO` | 本地缓存已就绪：`cache/metadrive_agents/decisionforce_CoPO/copo_code/copo/best_checkpoints/ippo_inter.npz`；加载器 `experiments/low_rate/metadrive.py` |

   目标是补足 2 个独立谱系新目标（`md_cdt`、`ts2c_bc_teacher`、`ippo_inter` 均已核实本地缓存就绪，仅 `md_cpq_hist` 需联网下载，无网络单点阻塞风险）；可用候选不足 2 个时，按实际准入数量执行并如实说明。

   > **首轮盲检早停回执与预登记第二轮增补顺位：**
   > 1. **首轮 3 候选物理盲检早停审计（已完成，2,463 次冷启动物理仿真，`admission_audit.json` SHA-256 `5e1295ec...`，`max_error = 2.998e-15`，`new_physical_calls_during_selection = 0`，`selector_calls = 0`）：** `md_cpq_hist` 已通过 `fetch_artifact` 成功下载并校验 SHA-256，但 `md_cdt`（`isolated` 通过；`MD-S2` `25/3` 通过；`MD-S1` `35/106`、`MD-S3` `34/88`、`MD-S4` `20/38` 未过，仅 `1/4`）、`md_cpq_hist`（`isolated` `0 crossings / 3 interactions` 未过；`MD-S1` `30/0`、`MD-S2` `0/200`、`MD-S3` `22/0` 无通行、`MD-S4` `0/200`，`0/4`）与 `ts2c_bc_teacher`（`isolated` 通过；`MD-S1..S4` 碰撞率 `34/25, 137/0, 27/14, 187/0` 超限，`0/4`）均未达“孤立能力通过且 $\ge 2$ 场景通过盲检”硬标准，触发护栏干净早停。
   > 2. **接触任何选例成绩前锁定第二轮 7 候选顺位（达到 2 个准入即停）：**
   >    - **Tier A（`controllers/metadrive/osrl_candidates.json` 独立离线安全 RL 检查点，均已预拉取并通过 SHA-256 与推理冒烟校验）：** `(4) coptidice`（`COptiDICE`，`learning` 范式）→ `(5) bcql`（`BCQ-Lag`，`learning` 范式）→ `(6) bearl`（`BEAR-Lag`，`learning` 范式）；
   >    - **Tier B（MetaDrive 官方规则基线与复用 `planner_checks.py:RoutePlanner` 5 Hz 双槽可见雷达 / `16.0 m/s` 接口的仓内多范式解析控制器，同 `frenet_lattice`、`cbf_qp` 口径，归入非学习/规划组）：** `(7) md_idm_policy`（官方 `IDMPolicy`）→ `(8) route_idm_mobil`（仓内 `RuleController("idm_mobil", desired_speed_mps=16.0, headway_s=1.3, politeness=0.5, rear_brake_limit=2.5)`）→ `(9) route_fvdm_lane`（仓内 `RuleController("fvdm_lane", desired_speed_mps=16.0, headway_s=1.8, velocity_gain=0.5, rear_brake_limit=4.0)`）→ `(10) route_beam`（仓内 `SearchController("beam", horizon_steps=5, beam_width=12, desired_speed_mps=16.0)`）。
   >    - 严禁纳入复用 `md_ppo_hist` 权重的 `shielded_policy`、已淘汰的 `ippo_inter` 或同算法检查点（`CoPO`/`CCPPO`/`CL`/`PPO`）。
   > 3. **第二轮盲筛准入、正式目标采集与 Step 1.1 实测回执（已完成，`admission_audit.json`，`max_error = 5.107e-15`，`new_physical_calls_during_selection = 0`，`selector_calls = 0`）：**
   >    - **盲筛裁决与零重合核验（3,284 次物理仿真：84 次能力验收 + 3,200 次场景盲筛）：** `(4) coptidice`（`learning`，4/4 场景全通过）与 `(7) md_idm_policy`（`planning`，`MD-S2` 与 `MD-S4` 2/4 场景通过）准入后立即停筛；`(5) bcql` 仅通过 `MD-S2`（1/4）未准入，`(6) bearl` 四场景均提前驶离（0/4）未准入；`(8)–(10)` 未执行。`protocol.hashes.overlap = []`（与平台 A/B 现有模型及首轮检查点哈希零重合），首轮审计 `admission_audit_round1.json`（SHA-256 `5e1295ec...`）完整保留。
   >    - **正式原生采集与付费回放：** 6 项通过盲筛组合共执行 `7,200` 次物理仿真（`max_error = 3.664e-15`，背景车互撞 0：`coptidice` 在 `MD-S1/S2/S3/S4` 碰撞 `170/167/139/120`；`md_idm_policy` 在 `MD-S2/S4` 碰撞 `87/120`），生成 `810` 份选例/回放收据（`117,000` 次回放查询，`new_physical_calls = 0`，最大复算误差 `8.35e-14`，冻结校准 SHA-256 `05755dd6...` 不变）。
   >    - **核心实测结果（明确为事后扩样，并列原 6 块与扩充 8 块双读数）：**
   >      - 平台 B 由 6 块/20 项扩充至 **8 块/26 项（5 学习型 + 3 规划/非学习型）**；`AURC = 0.66186`（原 B6 `0.68863`）、`Oracle` 归一化效率 `78.40%`（原 `77.92%`）、`R(100) = 75.26%`、`Cluster Recall@100 = 84.04%`、`NLL = 0.13347`、`Brier = 0.03618`。
   >      - 4 项精确符号翻转 `Holm` 主家族：`A/strict`（`+4.38* pp`，`Holm p = 0.001953`）、`A/gp50`（`+2.94* pp`，`Holm p = 0.002930`）、`B/strict` 由 B6 `+8.47 pp`（`Holm p = 0.0625`）升格为 B8 `+7.97* pp`（8/8 块全正，原始 `p = 0.0078125`，`Holm p = 0.015625`）、`B/gp50` 由 B6 `+7.08 pp`（`Holm p = 0.0625`）升格为 B8 `+6.63* pp`（8/8 块全正，原始 `p = 0.0078125`，`Holm p = 0.015625`）。
   >      - `B8` 主评估 `AURC` 相对全部 10 个对照基线 95% 区间均严格 > 0（含 `Huang-BO-RF +2.86* pp`、`HyperBO +3.48* pp`、`RGPE-Mean +4.89* pp`、`ATSLG +5.56* pp`、`GP50 +6.63* pp`、`strict +7.97* pp`、`Pooled +11.71* pp`、`Static +17.32* pp`、`ScenarioFuzz +19.25* pp`、`random +57.75* pp`）；同时诚实记录 `B8` 对 `Huang-BO-RF` 的总命中 `C`（`+1.54`，`[-0.23, +3.56]`）及 `15 s/30 s` 窗内命中（`+1.66 / +1.57`）、对 `HyperBO` 的 `Cluster Recall@100`（`-0.86 pp`）区间跨零。
   >      - 跨平台 `A+B8`（20 块/74 项，`AURC = 0.43482`，`Oracle = 80.54%`，`NLL = 0.20042`）与 `扩充低碰撞率合并`（17 块/43 项，`AURC = 0.58193`，`Oracle = 77.18%`，`NLL = 0.10991`）在全部对照上 `AURC` 与 `NLL` 双双严格显著胜出（`A+B8` 上 `pooled NLL -0.1365*`）；`$t_0=5$` 冷启动在 `A+B8` 上对全部 5 基线 `AURC`、`R(100)` 与 `NLL` 全面严格显著胜出（`B8` 上 `AURC` 与 `R(100)` 全胜，`ATSLG` `NLL` 差 `+0.00402` 跨零）。
   >      - `RQ4` 范式错配分范式读数：`B8 规划/非学习型`（3 块/8 项，保留 3 RL 源）相对 `GP50 (+7.96* pp)`、`strict (+8.93* pp)`、`ATSLG_mm (+7.11* pp)`、`HyperBO_mm (+3.32* pp)` 全胜且零损（`NLL` 相对 `GP50 -0.0784*`）；`B8 学习型`（5 块/18 项，仅留单规划源 `target_linear_mpc`）彻底阻断 `HyperBO_mm` 崩溃（`+18.05* pp`，`NLL -0.3573*`），相对 `GP50` 收敛至 `-2.29 pp`（区间 `[-8.14, +2.36]` 跨零，`NLL +0.0357*`），相对 `strict` `-0.73 pp`、相对 `ATSLG_mm` `+0.24 pp` 均跨零。
4. 按原有 200 点盲检与能力验收标准核验准入（不接触任何选例成绩），通过后在平台 B 的 4 个冻结的 1,200 个待测具体场景上采集原生真值（每个新目标 $4\times1{,}200=4{,}800$ 次，两个共 9,600 次），运行冻结配置、`huang_bo_rf`、`hyperbo`、`atslg` 与全部存量外部基线；补跑新增目标的 `RQ4` 范式错配臂（含重训 `hyperbo` 与 `atslg` 对照）。

**验收（硬检查）：** 新增目标的检查点哈希与现有目标、历史源无重合；所有下载文件通过 SHA-256 核验（失败的候选已跳过并记录）；盲检准入记录完整；封存目标库未被改动。

**汇报（不设门限）：** 平台 B 同时给出原 6 个目标与扩充后 8 个目标两种读数，统计单位为 `ADS` 整块（第二轮实际准入 1 学习型 `coptidice` + 1 规划型 `md_idm_policy`，扩充后为 5 学习型 + 3 规划/非学习型，`RQ4` 按“规划型 vs 学习型”分范式并列汇报）；对（平台 × 严格无历史 / `GP50`）的主比较做 `Holm` 校正并如实报告（注：8 块双侧符号翻转检验下，8/8 全正时原始 $p=0.0078$ 可过 4 项 `Holm`，若 7/8 正则原始 $p=0.0703$，无论结果如何均如实披露）；平台 A（12 个目标块）与平台 B 合并给出跨平台汇总。

### 步骤 1.2 汇总与待确认清单（已完成，零新增物理仿真，pytest 92 passed，最大复算误差 8.53e-14）

1. 输出 `results/manifold_transfer/summary_rq1_to_rq4.md` 与 `.json`，覆盖 `RQ1–RQ4` 全部配对统计表（含 `Huang-BO-RF`、`HyperBO`、`ATSLG` 3 个 2022–2025 顶刊新基线）、`$t_0=5$` 极短冷启动补充表、`online_rank_rss` 与跨控制器 `RSS` 风格偏置物理机理诊断摘要、饱和层 / 未饱和层分层表、Oracle 归一化效率、`Cluster Recall@100`、共同时间窗对比（含 0.5 s、5 s、15 s、30 s 假设下的等时盈亏曲线数据）以及资源账本。
2. 按 `docs/CLEAN.md`，可删除的旧 `Risk-UCB` 代码与结果，以及 1.4 退出库的处置建议已列在 `summary_rq1_to_rq4.md` 末尾；已于 2026-12-19 完成 B 级退出库/废弃代码清理及 D 级 `.git` 瘦身重建。

### 步骤 1.3 `RQ2` 在线迁移顶刊新基线补强（待执行，约 20–30 分钟，零物理仿真）

1. 复用仓库已实现的 `HyperBO`（*JMLR* 2024）与 `Huang-BO-RF`（*IEEE T-ITS* 2025）在线主动迁移基线，在封存的 **18 项真实换权回归任务**（其中 **15 项**确有新增回归碰撞）上执行与本文方法完全配对的回归复测（共用候选池、共同前 20 次初始化前缀与 $\max(500, Q_{90})$ 停止规则，零新增物理仿真）。
2. 输出 `Q90`、`AUC@500`、`C(100)`、早期新增碰撞命中 `new@100` 以及实测/`5 s`/`15 s`/`30 s` 共同物理时间窗命中，与既有 4 个静态/离线公开回归基线（`SDC-Scissor`、`SPECTRE`、`DETOUR`、`Birchler`）构成完整“离线回归 + 最新在线迁移”双维对照矩阵。

## 7. 下一阶段扩展计划：创新 3 算法理论升华与标准合规全对齐新基准

> **注意：** 本节步骤 2.1 为零仿真历史留一算法实验；步骤 2.2 为不受既有旧实验设置束缚的新标准基准规划（执行前需先确认预算与硬件资源）。阶段 2/3 真实数据与硬件闭环按 `docs/RESEARCH.md` 第 5 节双轨规划推进。

### 步骤 2.1 主动学习算法理论升华：路线 A（非短视 Bellman 搜索）与路线 B（信息论 `EPIG` / `GP-IDS`）（待执行，约 40–60 分钟，零新增物理仿真）

在 **96 折零泄露历史留一池**（零接触目标测试库）上，将两个具备独立决策论/信息论基础、**免手工探索系数 $\kappa_0$** 的候选采集算法与现役冻结版 `reducible_lq` 正面公平对比：

1. **路线 A（最契合本文）——非短视多源主动搜索 `ENS-Mixture`（一步前瞻 Bellman 价值近似）：**
   - 在 $(M+2)$ 分支门控混合后验下，将有限剩余预算 $H_t=T-t$ 的累计失效发现建模为一步前瞻 Bellman 价值：
     $$V_t(x) = p_t(x) + \mathbb{E}_{y(x)\sim\mathrm{Bern}(p_t(x))}\!\Big[\max_{\substack{S\subset\mathcal{U}_t\setminus\{x\}\\ |S|=H_t-1}} \sum_{x'\in S} p_{t+1}(x'\mid x,y) - \sum_{x'\in S_t} p_t(x')\Big]$$
   - 同时刻画观测 $(x,y)$ 引起的**分支门控权重更新 $\Delta w_m$**（跨源模型辨识价值）与**单通道残差后验更新**（同源不确定性缩减价值），采用闭式/低秩 Woodbury 增量近似将单步复杂度压至 $O(|\mathcal{U}|)$；
   - **理论副产品：** 严格证明逐点边际先验方差 $v_{m,0}(x)$ 无法改变任意未测点 $x'\ne x$ 的后验预测均值与方差，因此其在一步前瞻信息价值中的边际贡献**恒为零**（从第一性原理导出块金剥离规则）。
2. **路线 B（信息论预测导向扩展）——风险加权 `EPIG` 与核化 `GP-IDS`：**
   - **风险加权 `EPIG`（*AISTATS* 2023 扩展）：** 最大化候选点 $x$ 对未测高危候选池预测分布的期望预测互信息 $\mathbb{E}_{x^*\sim p_{\mathrm{risk}}}[I(y(x); y(x^*)\mid \mathcal{H}_t)]$，规避 `BALD` 在无关边界耗费预算；
   - **核化 `GP-IDS`（信息导向采样）：** 最小化单步期望遗憾平方与信息增益比值 $\Delta_t(x)^2 / I_t(x)$，免调 $\kappa_0$。
3. **裁决与收口原则：** 同报 `AURC`、`R(100)`、`R_UU(100)`、`Cluster Recall@100` 与单槽 CPU 耗时；若路线 A/B 在 96 折留一上显著超越 `reducible_lq` 且单步耗时可控，则立项升级第三段算法并冻结重验；否则保留 `reducible_lq` 并在论文中直接以 **Bellman 一步前瞻 + 舒尔补块金正交分解定理**完成理论升华。

### 步骤 2.2 标准合规、公开规范 `ADS` 与全对齐矩形新基准设计（待执行，设计期）

鼓励突破既有历史实验设置的局限，重新按高水平顶刊规范设计一套**100% 矩形全对齐（$N_{\mathrm{ADS}}\times N_{\mathrm{scenes}}$ 零缺格）**的新验证基准：

1. **权威法规与标准场景依据：** 所有功能场景与逻辑场景参数域必须逐项映射至 **`GB/T 41798—2022`、《NHTSA Pre-Crash Scenario Typology》与 `ISO 34502`** 核心场景类（`LVD` 急刹跟车、`Cut-In` 邻道切入、`Cut-Out` 切出露障、`Merging` 匝道/交织合流、`SCP` 无信号交叉口、`LTAP/OD` 无保护左转）。
2. **公开规范 `ADS` 选型原则：** 优先选用学术界公开可复现、范式覆盖完整（规则跟驰、优化规划、离线/在线安全 RL、公开模块化/端到端栈如 `Autoware` / `InterFuser`）的独立谱系 `ADS`，前置统一参数标定确保每套 `ADS` 在全部功能场景均落入有效低–中碰撞率窗口，彻底杜绝非对齐缺格表格。
3. **延后阶段（`RQ5` 与双轨实机）：**
   - `highD` / `inD` / `Waymo` 自然驾驶暴露概率加权评估；
   - `MMRHP` 缩比混合现实 HIL 双轨实验（见 `docs/RESEARCH.md` 第 5 节第 3 条）：**轨道 A** 融入期刊压轴（纯软件 `CARLA` 历史 → `MMRHP + Autoware` 跨虚实加速发现）；**轨道 B** 独立投稿 `IROS` / `ICRA`（`Autoware + CARLA` SiL → `MMRHP` HIL 虚实失效差异主动发现）。
- **可选扩展：**
  1. `MetaDrive` 低碰撞率多车场景同谱系真实换权回归复测；
  2. 30 项未换权对照的附录补跑；
  3. 高维冗余维度压力测试（平台 B 拼接 +15 维无关均匀参数，同深度核架构对照）。

## 8. 进度追踪与验证命令

| 步骤 | 核心产出 | 预计耗时 | 新增仿真 | 验收要点（无性能数值门限） | 状态 |
|---|---|---|---|---|---|
| 前置资产 | 96 个留一离线核、480 条留一审计回执、首轮诊断汇总 | — | — | 复用，禁止重跑 | **已完成** |
| 0.0 | 历史留一技术路线试金石：4 条路线 × 3 档探索，12 臂 | 约 47 分钟（实测 2,820 s） | 0 | 测试全过；零接触目标库；删除仿射与局部门控 | **已完成** |
| 0.1 | 代码剪枝与测试、首轮归档、正交 12 臂零泄露竞选 | 约 40–50 分钟（实测 2,266 s） | 0 | 测试全过；误差 `9.24e-14`；锁定 `d_sym_k4` 骨架、淘汰 `lq_cluster`/`oc_100` | **已完成** |
| 0.1b | 抗异方差劫持 3 臂 + `greedy_sym` + 先验敏感性 2 臂（`prior_third`/`flat_uniform`）零超参终验 | 约 18–22 分钟（实测 1,373.63 s） | 0 | 测试 43 全过；误差 `9.24e-14`；零接触目标库；**已拍板方案 A（`reducible_lq`），淘汰 `branch_lq`/`mix_quantile`** | **已完成** |
| 0.2 | 方案 A 剪枝冻结、$t_0$ 泛化 + 合并核心库主评估 + 3 个 2022–2025 顶刊新基线接入与分层汇报 | 实测 2,949.91 s（总行 378，不跑 30 项未换权） | 0 | 冻结 SHA-256 `05755dd6...` 零漂移；`pytest` 45 全过；误差 `7.82e-14`；对称 `Holm`、分层与 3 个新基线全量落盘 | **已完成** |
| 0.3 | `RQ3` 消融（A/B 7 臂含 `online_rank_rss` 与物理机理诊断 + `lse_straddle`，回归 2 臂）、`t_0=5` 极短冷启动子实验、`RQ4` 重训 24 核（含 `HyperBO`/`ATSLG`）+ P1 单槽计时 | 实测 `Task-1489` 2h25m46s + P1 468.65 s | 0 | `pytest` 52 全过；冻结 `05755dd6...`；5 档时间窗全胜；误差 `8.53e-14`；4 项张力均已诚实建档 | **已完成** |
| 1.1 | 平台 B 扩充至完整 8 套 `ADS` / 26 项（含 3 个新基线）与分范式 `RQ4` | 物理 12,947 次 + 回放 10,735.79 s | 12,947（盲筛 5,747 + 正式 7,200） | 哈希零重合、SHA-256 核验、盲检合规；B8 `AURC 0.66186`（对 `strict`/`GP50` 8/8 全正 `Holm p=0.015625`）；`A+B8` 全胜；`RQ4` 分范式如实报告 | **已完成** |
| 1.2 | `RQ1–RQ4` 与冷启动汇总报告及清理归档 | — | 0 | 产出 `summary_rq1_to_rq4.{md,json}`；冻结 `05755dd6...`；误差 `8.53e-14`；`pytest` 92 全过；已完成 B 级清理与 D 级 `.git` 瘦身 | **已完成** |
| 1.3 | `RQ2` 真实换权 18 项补跑 `HyperBO` 与 `Huang-BO-RF` 在线迁移基线 | 约 20–30 分钟 | 0 | 同前缀与停止规则；补齐 `Q90`/`AUC@500`/`new@100`/共同时间窗 | 待执行 |
| 2.1 | 创新 3 理论/算法升华：96 折留一试跑 `ENS-Mixture` 与 `Risk-Weighted EPIG` / `GP-IDS` | 约 40–60 分钟 | 0 | 零目标接触；免 $\kappa_0$；对比 `reducible_lq` 发现效率与单步耗时 | 待执行 |
| 2.2 | 法规标准合规（`GB/T 41798`/`ISO 34502`/`NHTSA`）全对齐公开 `ADS` 矩形新基准 | 设计期 | 待评估 | $N_{\mathrm{ADS}}\times N_{\mathrm{scenes}}$ 零缺格 | 待执行 |

**命令模板：**

```powershell
conda run -n metadrive python -B -m pytest tests/manifold_transfer -q
conda run -n metadrive python -B -m pytest tests/experiments/reporting/test_paired_statistics.py -q
conda run -n metadrive python -B -m pytest tests/history_transfer/test_joint_likelihood.py -q
git status -s docs/
```

**完成后：** 停止，向用户汇报每个步骤的实测数值、负结果与异常，不得自行进入阶段 2 或阶段 3。
