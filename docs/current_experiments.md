# 当前待执行实验计划（P0–P2 纯软件路线）

> 本文件仅维护 `docs/RESEARCH.md` 纯软件仿真主线的**待执行实验（P0–P2）**、冻结基座锚点、已封存数据索引与本地自然驾驶数据集资产。
> **归档与分册说明：** 已完成的阶段 0–1 全部步骤（历史留一定标、主评估、2022–2025 顶刊基线、`t_0=5` 极短冷启动、`RQ3` 消融、`RQ4` 范式错配、平台 B 扩充至 8 套 `ADS` / 26 项、受控单槽 CPU 计时及项目清洁归档）永久归档于 `docs/EXPERIMENTS.md` 第 7 节与 `results/manifold_transfer/summary_rq1_to_rq4.{md,json}`；`MMRHP` 混合现实硬件在环双轨实验与 `IROS` / `ICRA` 虚实失效差异独立课题统一维护于 `docs/hil_experiments.md`。
> **执行原则：** 本计划不设性能数值门限，只核验工程/数学正确性、查询隔离合规与结果披露完整性；所有待执行步骤不得重跑或覆盖已封存数据及冻结配置。

## 0. 基座状态、硬件环境与执行红线

### 0.1 冻结配置锚点（未经用户拍板禁止改动）

| 项目 | 锁定值 |
|---|---|
| 方法配置 | `w0 = share_target = (1/2, 1/4, 1/4)`、`K = 4`、`acquisition = "reducible_lq"`、`kappa = 0.5` |
| 冻结文件 | `results/manifold_transfer/calibration_frozen.json`（及 `.sha256`） |
| 冻结 `SHA-256` | `05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a` |
| 最新代码测试 | `pytest` `136 passed, 1 warning`（`tests/manifold_transfer` + `test_paired_statistics` + `test_joint_likelihood`） |
| 物理隔离契约 | 选择器仅通过 `QueryLedger` 与 `run_isolated` 单向读取已付费反馈；禁止接触未测具体场景真值或补跑历史 `ADS` |

### 0.2 硬件与环境基准

| 项目 | 配置 |
|---|---|
| CPU / 内存 / GPU | `Intel i9-14900K`（24 核 / 32 线程）/ `127.7 GB` / `RTX 4090 D`（24 GB） |
| Python 环境 | `conda run -n metadrive`，Python 3.10+（自然驾驶数据解析同样统一运行于 `metadrive`） |
| 并发约定 | 子进程固定 `torch.set_num_threads(1)`，CPU 多进程 12–16 workers；`Pooled GP` 类 CUDA 臂串行 |

### 0.3 执行红线（`docs/INVARIANTS.md` 第 1–13 条摘要）

1. **哈希锁与封存保护：** 禁止修改 `results/low_rate/**/registration.json` 与 `calibration_protocol.json` 锁定的文件、`posterior.py` / `selection.py` / `ledger.py`、`calibration_frozen.*`、已封存真值库及外部基线回执；禁止擅自修改 `docs/RESEARCH.md`、`docs/EXPERIMENTS.md`、`docs/INVARIANTS.md`、`docs/CLEAN.md`。
2. **核心前提与统计口径：** 功能场景与逻辑场景不变，历史档案与待测具体场景（测试用例）互不重合。共同前缀 `t_0 = 20`，5 个配对种子 `[11, 23, 37, 53, 71]`，`ADS` 整块 `bootstrap` 10,000 次（种子 202）；全部报告均值、配对差、95% 区间、胜/平/负与最差任务。
3. **零目标调参与零内部基线：** 超参仅允许在 96 折零泄露历史留一池定标，严禁看目标库回调 `calibration_frozen.json`。论文与对外报告禁止将内部演化回执（如旧版 `HRT-JF` / `joint`）作为对照基线，严格遵循 1.4 的三类外部基线归属。
4. **规范命名与合并口径：** 正文统一使用“功能场景 / 逻辑场景 / 具体场景（测试用例）”及规范 `ADS` 名称（无 `target_` / `md_` / `_hist` / `_round` / `_inter` 前缀）；平台 B 对外统一按完整 **8 套 `ADS` / 26 项任务**（`5 学习 + 3 规划/非学习`）汇报，两轮准入溯源仅留存于 `admission_audit.json` 与 `docs/EXPERIMENTS.md` §7.5。
5. **多维成本与异常披露：** 分别记录原生执行次数、等效仿真时长、适配耗时、选例耗时、实测墙钟、`CPU` 主存峰值与 `GPU` 显存峰值；无碰撞任务召回率记为未定义，预算内未达 $Q_{50}$ / $Q_{90}$ 按右删失处理；不将极值范围作置信区间。
6. **范围约束：** 严格按 `docs/CLEAN.md` 命名，不建版本号或日期后缀文件；不纳入已退出论文主实验的历史库（多车低率 `HighwayEnv` 28 项、早期 `MetaDrive` 24 项、7–9 月开发诊断库与宽域 `W1`）。
7. **候选升级隔离：** 所有 P0–P2 算法与门控升级候选（`P0-3`、`P0-4`、`P1-4` 等）均须在独立新模块或试验分支实现，先在 **96 折零泄露历史留一池**（或相应开发口径）完成验证；未经用户拍板冻结，不得覆盖已锁定代码与 `calibration_frozen.json`。

## 1. 现役可复用封存数据、本地自然驾驶资产与规范命名索引

### 1.1 主实验封存库与活跃包路径

| 角色 / 包 | 规模与构成 | 路径 |
|---|---|---|
| 平台 A（`HighwayEnv`） | 12 套 `ADS` × 4 场景 = 48 项（预算 200，5 种子）；8 个全范式历史源每源 500 点，目标 2,000 点；中位碰撞数 $M=350$，31/48 项饱和（$M\ge 200$，`side_encroachment` 全饱和） | 历史：`results/k_shot_adaptation/physical/history/<scene>/`；目标：`results/k_shot_adaptation/physical/target/<scene>/` 与 `results/public_ads/physical/target/<scene>/` |
| 平台 B（`MetaDrive`，50 Hz / 10 Hz） | 完整 8 套 `ADS` / 26 项（`5×4 + 3×2`，预算 180，5 种子）；4 个混合历史源每场景 800 点，目标 1,200 点 | `results/low_rate/pilot/ramp_arrival_strata/` 与 `results/low_rate/confirmation/banks/`（见 1.3） |
| `RQ2` 真实换权回归 | 18 项真实更换权重轮次（`PPO` 12、持续训练 `DQN` 4、`SAC` 2；15 项含新增碰撞；停止条件 $\max(500, Q_{90})$）；30 项未换权仅作 `P2-2` 可选附录 | `results/unified_ablation/fixed_suite_regression/`、`results/policy_regression/`、`results/dqn_continual_learning/` |
| `RQ3` 反应式背景交通 | `HighwayEnv` 4 目标 × 2,000 点 × 5 种子 | `results/unified_ablation/supplement/reactive_traffic/` |
| 96 折零泄露历史留一池 | 平台 A 32 单元 + 平台 B 16 单元，每单元双方向（零目标接触） | `results/manifold_transfer/history/` |
| 活跃代码与结果包 | 方法 / 驱动 / 结果 / 测试 | `testing_methods/manifold_transfer/`、`experiments/manifold_transfer/`、`results/manifold_transfer/`、`tests/manifold_transfer/` |

> **离线先验导出差异：** 平台 A 的 `results/lifelong_transfer/joint_likelihood/models/<scene>/joint/` 仅含 `target_kernel.pt` 与 `historical_encoder.pt`、**不含 `prior.json.gz`**，须调用 `testing_methods/history_transfer/joint_likelihood.py:build_sources` 结合历史真值实时导出；平台 B 各场景 `models/joint/` 下已有 `prior.json.gz`，可直接加载。

### 1.2 本地自然驾驶数据集与处理资产索引（`natural_dataset/` 共约 18.06 GB）

| 数据集 | 规模与目录（已核实落盘） | 关键可用字段 / 预处理资产 | 对接仿真平台与场景映射 |
|---|---|---|---|
| `highD` | `8,896.9 MB`，60 段录像 / 6 地点（高速直道多车道）；`prepared/` **共享缓存已就绪** | `scenario_conditions/dataset.npz`：96,055 个 6 秒自然窗口（`train=72,771`、`val=13,133`、`test=10,151`），含 `features (96055, 26)`、`trajectory_constraint (96055, 6, 6)`、`event_risk`、`is_evt_tail`（2,964 条 POT-GPD 尾部）、`recording_id`、`split_index`；`sequence_cache/agent_states.npy`：`(96055, 174, 7, 6)` 25 Hz；`driver_behavior/{train,val,test}_behavior_events.csv` 含 `front_gap`、`rear_gap`、`front_relative_speed`、`rear_relative_speed`、`duration`、`peak_lateral_speed` | **`HighwayEnv`**：平台 A 急刹跟车 / 切入 / 侧方侵占全 4 维与前车切出可观测 3 维（`P1-1`）；`GB/T 41798` `LVD` / `Cut-In` / `Cut-Out` 参数标定（`P2-1`） |
| `exiD` | `6,173.6 MB`，93 段录像 / 7 地点 + Lanelet2 `.osm` / OpenDRIVE `.xodr` | 原始 `*_tracks.csv` 自带 `lonVelocity`、`latVelocity`、`laneletId`、`laneChange`、`leadDHW`、`leadDV`、`leadTHW`、`leadTTC` 及邻车槽位 ID | **`MetaDrive`**：`MD-S1` 匝道合流、`MD-S3` 错开到达织入（`P1-1`）；`Merging` 逻辑场景标定（`P2-1`） |
| `inD` | `2,193.5 MB`，33 段录像 / 4 地点 + Lanelet2 `.osm` / OpenDRIVE `.xodr` | 原始 `*_tracks.csv` 含 `xCenter`、`yCenter`、`heading`、`xVelocity`、`yVelocity`、`lonVelocity`、`lonAcceleration` | **`MetaDrive`**：`MD-S2` 无信号交叉口、`MD-S4` 顺序冲突左转（`P1-1`）；`SCP` / `LTAP/OD` 标定（`P2-1`） |
| `rounD` | `799.4 MB`，24 段录像 / 3 地点（Neuweiler 22 段为主）+ Lanelet2 / OpenDRIVE | 原始 `*_tracks.csv` 含 `xCenter`、`yCenter`、`heading`、`lonVelocity`、`latVelocity`、`lonAcceleration` 等 | **`MetaDrive`**：`simulator/metadrive/` 现有环岛让行拓扑标定（`P2-1`） |

> **工程避坑（`process_dataset/` 上游依赖提示）：** 本仓库未附带 `results/evt/` 及上游模块 `tools`、`normalizing_flow`、`diffusion`、`hierarchical_world_model`、`ads`；且 `process_dataset/{exid_ind,rounD,comparison}/` 顶层脚本依赖未在 `metadrive` / `tread` 安装的 `pyproj` 或 `shapely`。**统一执行策略：** `highD` 直接在 `metadrive` 环境用纯 `numpy + pandas + scipy` 读取 `natural_dataset/highD/prepared/`；`exiD` / `inD` / `rounD` 直接用纯 `pandas + numpy + scipy`（需拓扑时用标准库 `xml.etree.ElementTree` 解析 `.osm`）读取原始 `*_tracks.csv` / `*_tracksMeta.csv` / `*_recordingMeta.csv`，仅按需参考复用 `process_dataset/shared/safety_envelope_risk.py` 等无外部依赖纯数值算子，避免重建上游重型世界模型流水线。

### 1.3 平台 A 与平台 B 规范命名表（括号内为封存目录键）

**平台 A（`HighwayEnv`）：** 功能场景为 `car_following_braking_onset`、`cut_in_onset`、`cut_out_rear_gap`、`side_encroachment`。

| 角色 | 范式 | 规范名称（封存目录键） |
|---|---|---|
| 目标 `ADS` | 规则 / 优化 | `IDM-MOBIL`（`target_idm_mobil`）、`FVDM-Lane`（`target_fvdm_lane`）、`Linear-MPC`（`target_linear_mpc`）、`Nonlinear-MPC`（`target_nonlinear_trajectory`） |
| 目标 `ADS` | 搜索 / 学习 | `UCT`（`target_uct`）、`Beam-Search`（`target_beam`）、`PPO`（`target_ppo`）、`DQN`（`target_dqn`） |
| 目标 `ADS`（`public_ads`） | 学习 | `SAC`（`continuous_sac`，前瞻盲测）、`Decision-Transformer`（`decision_transformer`，依赖 `DQN` 示范）、`MC-PPO`（`online_mc_ppo`）、`Social-DDQN`（`social_attention_ddqn`） |
| 历史源（8 个） | 四范式全覆盖 | `IDM-MOBIL (Hist)`（`history_idm_mobil`）、`FVDM-Lane (Hist)`（`history_fvdm_lane`）、`Linear-MPC (Hist)`（`history_linear_mpc`）、`Nonlinear-MPC (Hist)`（`history_nonlinear_trajectory`）、`UCT (Hist)`（`history_uct`）、`Beam-Search (Hist)`（`history_beam`）、`PPO (Hist)`（`history_ppo`）、`DQN (Hist)`（`history_dqn_native`） |

**平台 B（`MetaDrive`，完整 8 套 `ADS` / 26 项）：**

| 标签 | 实际场景 | 封存目录 | 准入目标（规范名） |
|---|---|---|---|
| `MD-S1` | `ramp_arrival_strata` | `results/low_rate/pilot/ramp_arrival_strata/` | `CCPPO`、`PPO-MD`、`Macro-DQN`、`CBF-QP`、`COptiDICE`（5 项） |
| `MD-S2` | `two_vehicle_unsignalized_intersection_reverse_order` | `results/low_rate/confirmation/banks/two_vehicle_unsignalized_intersection/` | 全 8 项通过 |
| `MD-S3` | `weaving_split_arrival` | `results/low_rate/confirmation/banks/two_vehicle_t_junction_merge/` | `CCPPO`、`PPO-MD`、`Macro-DQN`、`CBF-QP`、`COptiDICE`（5 项） |
| `MD-S4` | `left_turn_sequential_conflicts` | `results/low_rate/confirmation/banks/two_vehicle_unprotected_left_turn/` | 全 8 项通过 |

目录键映射：`CCPPO`（`ccppo_round`）、`CL-PPO`（`cl_inter`）、`PPO-MD`（`md_ppo_hist`）、`Macro-DQN`（`di_drive_macro_dqn`）、`COptiDICE`（`coptidice`）、`Frenet-Lattice`（`frenet_lattice`）、`CBF-QP`（`cbf_qp`）、`IDM-MD`（`md_idm_policy`）；4 个历史源：`Route-MPC (Hist)`（`target_linear_mpc`，规划）、`PPO-Expert (Hist)`（`md_ppo_expert`）、`CoPO (Hist)`（`copo_inter`）、`SAC-MD (Hist)`（`md_sac_hist`）。

### 1.4 三类外部基线归属表（`docs/INVARIANTS.md` 第 11 条）

| 归属 | 方法 | 适用 |
|---|---|---|
| 自动驾驶领域已发表方法 | `Huang-BO-RF`（*IEEE T-ITS* 2025）、`ATSLG`（*IEEE T-ITS* 2022）、`ScenarioFuzz`；回归选择类 `SDC-Scissor`、`SPECTRE`、`DETOUR`、`Birchler` | `RQ1`、`RQ2`（`ATSLG` 兼入 `RQ4`） |
| 通用元学习 / 贝叶斯优化领域移植 | `HyperBO`（*JMLR* 2024）、`RGPE-Mean` | `RQ1`、`RQ2` 待 `P0-1` 补跑（`HyperBO` 兼入 `RQ4`） |
| 本文自建规范工程对照 | `GP50`、严格无历史（`strict`）、`Standardized Pooled GP`、静态先验、随机 | `RQ1`、`RQ4` |

## 2. 待执行纯软件实验计划（P0 → P1 → P2）

### 2.1 P0：口径对齐、零仿真核心补强与算法升级（新增仿真 = 0，预计约 2.5–3 小时）

#### 步骤 P0-0：口径对齐与 `RQ3`/`RQ4` 关键盲区补齐【待执行，约 15–20 分钟，零物理仿真】

1. **对齐 `RQ3` 消融与敏感性至完整 B8：** 在平台 B 新增 2 套 `ADS`（`COptiDICE` 与 `IDM-MD`，共 6 项任务）上补跑全部 8 臂 `RQ3` 消融（`no_offline_rss`、`online_rss_gate`、`online_rank_rss`、`flat_uniform`、`latent_greedy`、`full_var_lq`、`prob_ucb`、`lse_straddle`），将 `RQ1`、`RQ3`、`RQ4` 统一至 **B8（26 项 / 8 块）与扩充低碰撞率合并层（43 项 / 17 块）**；同步补出 **`B8 去 MD-S2`** 敏感性读数（核查相对 `Huang-BO-RF` 等强基线的真实稳健性）。
2. **复用已存 24 个留出子集模型补跑 `RQ4` 两关键消融臂：** 零重训核直接运行 **`flat_uniform`** 与 **`online_rank_rss`**，正面拿到两项直接因果证据——（a）对称两层先验在真实范式错配下相对 `flat_uniform` 的逃逸与防负迁移增益究竟有多大；（b）因果分位秩门控 `online_rank_rss` 在跨范式错配下究竟是缓解回撤还是放大负迁移。

#### 步骤 P0-1（原步骤 1.3）：`RQ2` 真实换权回归补跑最新在线迁移基线【待执行，约 20–30 分钟，零物理仿真】

1. 复用 `testing_methods/baselines/recent.py` 中已实现的 `HyperBO`（*JMLR* 2024）与 `Huang-BO-RF`（*IEEE T-ITS* 2025），在封存的 **18 项真实换权回归任务**（其中 **15 项**确有新增回归碰撞）上执行与本文方法完全配对的回归复测（共用候选池、共同 `t_0=20` 前缀与 $\max(500, Q_{90})$ 停止规则）。
2. 输出 `Q90`、`AUC@500`、`C(100)`、早期新增碰撞命中 `new@100` 及实测 / `5 s` / `15 s` / `30 s` 共同物理时间窗命中，与既有 4 个公开回归基线（`SDC-Scissor`、`SPECTRE`、`DETOUR`、`Birchler`）组成“离线回归 + 最新在线迁移”双维对照矩阵。

#### 步骤 P0-2：定理 2 双层抗稀释压测（$M=4\to 8\to 16\to 32$）【待执行，约 25–35 分钟，零物理仿真】

1. 保持真实历史源与目标库不变，在零目标接触条件下构造受控劣质/扰动/无关噪声历史源，将总历史源规模扩展至 **$M \in \{4, 8, 16, 32\}$**，拆分为两层以杜绝公平性质疑：
   - **层（a）在线门控纯抗稀释层：** 仅向门控追加噪声/扰动/反相先验分支（零离线重训），纯粹检验定理 2 常数编码代价（$\ln 2$ / $\ln 4$）相对 `flat_uniform`（$\ln(M+2)$）的理论优势；
   - **层（b）端到端抗污染层：** 将劣质/无关源同步混入离线特征训练及 `HyperBO` / `RGPE-Mean` / `ATSLG` 预训练，全面对比多源融合稳健性。
2. 每层均设“**全覆盖 + 噪声稀释**”与“**错配 + 噪声稀释**”双组，输出 `AURC`、$R(100)$、`Cluster Recall@100`、`NLL` 与纯目标族逃逸步数随 $\ln(M+2)$ 的退化曲线。

#### 步骤 P0-3：假安全似然陷阱修复与 `online_rank_rss` 角色裁决【待执行，约 25–35 分钟，零物理仿真】

1. 在 **96 折零泄露历史留一池**（按“全覆盖良源”与“极稀疏错配”分层）上同步评估两条路线，**严禁接触目标测试库调参**：
   - **路线（a）纯二值零遥测门控免魔数修复：** 针对 `RQ4` 平台 B 学习型仅余单一极稀疏规划源 `Route-MPC (Hist)` 时，连续 $y=0$ 样本使恒低风险源（$p \approx 0$）获得虚高伯努利对数似然、导致 `PPO-MD` 在 `MD-S1` 单项回撤 `-32.78 pp` 的缺陷，在独立试验模块测试极稀疏源无信息收缩、有效正例信息量门槛与面向连续零命中的非对称早停机制；
   - **路线（b）单通道 `online_rank_rss` 综合裁决：** 结合 `RQ3` 既有信号（低碰撞率 37 项 `online_rank_rss` 在 `R_UU(100)`、簇召回与 `NLL` 上显著优于纯二值默认，且无 `2N×2N` 矩阵翻倍开销）及 `P0-0` 的真实 `RQ4` 错配结果，在 96 折留一上复核其跨场景稳定性与计算代价，为论文最终拍板“纯二值默认 + 因果秩可选扩展”还是“正式升级门控”提供完整闭环依据。

#### 步骤 P0-4（原步骤 2.1）：创新 3 主动学习方法论升级 —— 直面 `prob_ucb` 热点垄断与簇覆盖短板【待执行，约 40–60 分钟，零物理仿真】

针对现役 `reducible_lq` 在 `RQ3` 中相对 `prob_ucb` 全分层 `AURC` 跨零且簇覆盖显著落败（低碰撞率 37 项 `Cluster Recall@100 -0.04309*`，机理根因是无界潜均值 $\mu$ 在高确定性热点区垄断 $\kappa_0=0.5$ 探索项，亦解释了平台 A 相对 `HyperBO` / `Huang-BO-RF` 的簇召回差距）的短板，在 **96 折零泄露历史留一池** 上将 **`prob_ucb`、`reducible_lq`、`full_var_lq`、`latent_greedy`** 全数纳入基准对照，并将 **`Cluster Recall@100`** 与 **`R_UU(100)`** 升格为核心决胜指标，对比两条免 $\kappa_0$ 升级路线（并与 `P0-3` 胜出候选做单因素 + 联合正交对照）：

1. **路线 A —— 非短视多源主动搜索 `ENS-Mixture`（一步前瞻期望概率发现增益）：**
   - 在 $(M+2)$ 分支门控混合后验下，将有限剩余预算 $H_t=T-t$ 的累计失效发现建模为一步前瞻 Bellman 价值：
     $$V_t(x) = p_t(x) + \mathbb{E}_{y(x)\sim\mathrm{Bern}(p_t(x))}\!\Big[\max_{\substack{S\subset\mathcal{U}_t\setminus\{x\}\\ |S|=H_t-1}} \sum_{x'\in S} p_{t+1}(x'\mid x,y) - \sum_{x'\in S_t} p_t(x')\Big]$$
   - 天然兼具 **`[0,1]` 概率有界性（抑制热点垄断）** 与 **潜在 `y=1` 翻转更新（防止盲区方差塌缩）**，联合刻画分支权重更新 $\Delta w_m$ 与单通道残差后验更新，用低秩 Woodbury 近似压至 $O(|\mathcal{U}|)$。
   - **理论副产品：** 严格证明逐点边际先验方差 $v_{m,0}(x)$ 无法改变任意未测点 $x'\ne x$ 的后验预测分布，故其在一步前瞻信息价值中的边际贡献恒为零。
2. **路线 B —— 风险加权 `EPIG` 与核化 `GP-IDS`：**
   - **风险加权 `EPIG`（*AISTATS* 2023 扩展）：** 最大化 $\mathbb{E}_{x^*\sim p_{\mathrm{risk}}}[I(y(x); y(x^*)\mid \mathcal{H}_t)]$，规避 `BALD` 在无关边界耗费预算；
   - **核化 `GP-IDS`（信息导向采样）：** 最小化单步期望遗憾平方与信息增益比值 $\Delta_t(x)^2 / I_t(x)$，免调 $\kappa_0$。
3. **输出：** 同报 `AURC`、`R(100)`、`R_UU(100)`、`Cluster Recall@100`、`NLL` 与单槽 CPU 耗时，以及与 `P0-3` 的正交交互读数。

> **【P0 暂停裁决点】** 完成 `P0-0` 至 `P0-4` 后立即停止汇报。由用户依据 `P0-0` 完整对齐证据与 96 折零泄露实证拍板是否升级方法三与/或门控修正；若升级，则一次性在封存 74 项 + 回归 18 项 + `RQ3` + `RQ4` 上零物理仿真复算并重签冻结哈希；否则保留 `reducible_lq` 并据实收紧论文论点边界。

### 2.2 P1：自然驾驶暴露校准、高维冗余、物理相关噪声与长预算提速（新增仿真 = 0，预计约 1.8–2.5 小时）

#### 步骤 P1-1：基于 `highD` / `exiD` / `inD` 的双平台自然驾驶暴露加权评估【待执行，约 40–60 分钟，零物理仿真】

1. **零依赖密度拟合与可观测边界声明（按录像划分校验留出似然）：**
   - **`HighwayEnv`（平台 A）：** 由 `natural_dataset/highD/prepared/`（`dataset.npz` 96,055 窗口与 `driver_behavior/*_behavior_events.csv` 换道/切入事件）直接拟合急刹跟车、切入、侧方侵占 **全 4 维联合密度**；对 `cut_out_rear_gap` 中自然高速罕见的静止障碍物距离 `obstacle_distance_m`，**仅在可观测 3 维**（`ego_speed_mps`, `rear_gap_m`, `lateral_duration_s`）拟合联合密度，不可观测维取均匀边际，严禁虚构密度。
   - **`MetaDrive`（平台 B）：** 用纯 `pandas + numpy + scipy`（必要时 `xml.etree.ElementTree` 解析 `.osm`）从 `exiD`（93 段）拟合 `MD-S1` / `MD-S3`、从 `inD`（33 段）拟合 `MD-S2` / `MD-S4`；双车冲突按单车冲突到达时差 × 车速条件/独立分解构造透明 $q_{\mathrm{nat}}(x)$。
2. **强制审计与双层验证：** 报告留出录像对数似然、自然数据与候选池支撑重叠率，以及暴露权重的有效样本量（**`ESS`**），防止极少数异常样本主导加权。执行（a）对封存 74 项全基线轨迹重加权计算 **`W-AURC`**、**`W-R(100)`** 与高暴露 Top-20% 召回；（b）测试暴露导向主动采集 $q_{\mathrm{nat}}(x)$ 扩展。

#### 步骤 P1-2：高维冗余特征压力测试（+15 维无关均匀干扰参数）【待执行，约 30–40 分钟，零物理仿真】

1. 在平台 B 完整 8 套 `ADS` / 26 项任务上将原始 6 维物理参数拼接 **+15 维无关均匀干扰参数**（总 21 维），离线重训深度风险流形 $\phi(x)$，并统计特征层对无关维度的权重/梯度收缩比。
2. 与 `GP50`、`strict`、`HyperBO`、`Huang-BO-RF`、`ATSLG` 公平对照，显式披露各基线与本文是否启用 `ARD`，量化高维退化斜率与单槽耗时。

#### 步骤 P1-3：物理相关近失边界噪声稳健性测试【待执行，约 20–30 分钟，零物理仿真】

1. 按轨迹连续裕度 `|rss_margin|` 递减映射受控伯努利标签翻转概率（近失边界区 **10%–20%**、远离边界极低翻转，贴合真实感知/执行不确定性），同时保留全池 **5% / 10% 均匀随机翻转** 对照。
2. 在低碰撞率合并封存库（43 项 / 17 块）上 5 种子配对对比本文方法（及若启用的 `P0-3`/`P0-4` 候选）与外部基线在无噪真值底标上的 `AURC`、$R(100)$ 与 `NLL` 退化幅度。

#### 步骤 P1-4：`RQ2` 长预算（$N > 200$）低秩 / 增量更新墙钟提速验证【待执行，约 15–20 分钟，零物理仿真】

1. 针对 `RQ2` 实测精确 $O(N^3)$ 求解墙钟达 `580.92 s`、导致 `0.5 s` 等时窗命中大幅负于 `SDC-Scissor`（`-143.97` 例，需 `≥ 5 s/sim` 才转正 `+92.42` 至 `+140.19` 例）的瓶颈，在 18 项真实换权任务上测试 $N>200$ 后的延迟超参更新 + 诱导集 / Nyström 低秩 Laplace 近似（独立试验模块，不改动现役锁定代码）。
2. 对比 `Q90`、`AUC@500`、`new@100`、决策墙钟及 `0.5 s / 1 s / 5 s / 15 s / 30 s` 共同物理时间窗命中，核验能否将等时盈亏点从 `5 s/sim` 下探至 `0.5–1 s/sim`。

### 2.3 P2：真实数据校准 + 法规标准全对齐多源对称矩形新基准与跨平台回归（需新增物理仿真，确认预算后启动）

#### 步骤 P2-1（原步骤 2.2 升级）：`highD` / `exiD` / `inD` / `rounD` 驱动的多源对称全对齐矩形新基准【待执行，设计期】

1. **法规标准与真实数据双锚定：** 功能场景逐项映射 **`GB/T 41798—2022`、`ISO 34502` 与《NHTSA Pre-Crash Scenario Typology》**，逻辑场景物理参数域由本地四套自然驾驶数据集实测分位数标定：
   - **`HighwayEnv` + `highD`：** 覆盖 `LVD` 急刹跟车、`Cut-In` 邻道切入、`Cut-Out` 切出露障，标定参数窗口使碰撞率严格落入非饱和低–中区间（消除平台 A 饱和问题）；
   - **`MetaDrive` + `exiD` / `inD` / `rounD`：** 复用 `simulator/metadrive/` 现有四类拓扑，`exiD` 标定匝道合流（`Merging`）、`inD` 标定无信号交叉口（`SCP`）与无保护左转（`LTAP/OD`）、`rounD` 标定环岛让行。
2. **多源范式对称与 100% 零缺格硬约束：** 选用学术界公开可复现、范式完整的独立谱系 `ADS`，前置盲筛确保 **$N_{\mathrm{ADS}}\times N_{\mathrm{scenes}}$ 零缺格**；且**每个功能场景的各主流决策范式均须配置 $\ge 2$ 个独立历史源**，从源头彻底消除旧平台 B `RQ4` 移去学习源后仅剩 $M=1$ 单规划源导致的“源数与范式混杂”。执行前先提交预算与耗时估算确认。

#### 步骤 P2-2：`MetaDrive` 跨平台同谱系真实换权回归复测与附录补齐【待执行，设计期】

1. 选取 `MetaDrive` 策略族（如 `PPO` / `CCPPO` / `DQN` 类）真实训练迭代检查点对，按与平台 A 回归套件相同的互斥具体场景与 $\max(500, Q_{90})$ 协议补验 `RQ2` 跨平台泛化能力（并覆盖 `HyperBO` / `Huang-BO-RF` 与离线回归基线）。
2. 视篇幅需要决定是否补跑 30 项未换权对照作为论文附录。

## 3. 活跃进度追踪与验证命令

| 步骤 | 优先级 | 核心产出 | 预计耗时 | 新增仿真 | 核心验收要点（无性能数值门限） | 状态 |
|---|---|---|---:|---:|---|---|
| `P0-0` | P0 | `RQ3` 补齐 B8（43 项）+ `B8 去 MD-S2` + `RQ4` 补跑 `flat_uniform`/`online_rank_rss` | 15–20 min | 0 | `b8_ablations.{md,json.gz}`、`mismatch_gating.{md,json.gz}`；`max_err <= 8.53e-14` | 已完成 |
| `P0-1` | P0 | `RQ2` 18 项真实换权补跑 `HyperBO` 与 `Huang-BO-RF` | 20–30 min | 0 | `regression_recent.{md,json.gz}`；`Q90 = 766.14` 显著优，但 `wall_s = 580.92 s` 与 `new@100 = 3.67` 偏弱 | 已完成 |
| `P0-2` | P0 | 定理 2 双层抗稀释压测（$M=4\to 8\to 16\to 32$） | 25–35 min | 0 | `dilution_stress.{md,json.gz}`；B 在线逃逸步数 `1.05` vs `167.575`，端到端错配 `+1.596 pp*` | 已完成 |
| `P0-3` | P0 | 假安全似然修复 + `online_rank_rss` 角色裁决（96 折） | 25–35 min | 0 | `upgrade_contest.{md,json.gz}`；维持纯二值默认，因果秩留作遥测可用时的校准增强 | 已完成 |
| `P0-4` | P0 | 创新 3 升级：`ENS-Mixture` / `EPIG` / `GP-IDS` 对标 `prob_ucb` | 40–60 min | 0 | `upgrade_contest.{md,json.gz}`；新近似臂均劣于冻结版（`-2.394` 至 `-15.917 pp*`），保留 `reducible_lq` | 已完成 |
| `P1-1` | P1 | `highD`/`exiD`/`inD` 自然暴露加权 `W-AURC` 与 `ESS` 审计 | 40–60 min | 0 | `naturalistic_exposure.{md,json.gz}`；被动 74 项 `W-AURC +0.0200*`，朴素乘权主动采集 `-0.1775` | 已完成 |
| `P1-2` | P1 | 高维冗余压测（平台 B 6D → 21D，+15D 干扰） | 30–40 min | 0 | `high_dim_stress.{md,json.gz}`；梯度收缩 `60.04%–76.75%`，纯 6D→21D `ΔAURC = -0.0433` | 已完成 |
| `P1-3` | P1 | 物理相关近失边界噪声稳健性（附 5%/10% 均匀对照） | 20–30 min | 0 | `noise_robustness.{md,json.gz}`；`AURC -0.0103` 稳健，`NLL` 43/43 恶化 `+0.0796` | 已完成 |
| `P1-4` | P1 | `RQ2` 长预算（$N>200$）低秩 / 增量 Laplace 提速验证 | 15–20 min | 0 | `regression_scaling.{md,json.gz}`；`nystrom` 5.61×、`lazy_stride` 3.96×（`ΔQ90 +5.11`） | 已完成 |
| `P2-0a` | P2 | `RQ2` 长预算复合后端 `lazy_nystrom`（平台 A 18 项） | — | 0 | `lazy_nystrom_scaling.{md,json.gz}`；全量加速 14.76×（受控 6.91×），前三窗点估计超 `HyperBO`（3 块跨零） | 已完成 |
| `P2-0b` | P2 | 潜空间对数暴露倾角 `log_nat_tilt`（96 折零泄露定标） | — | 0 | `exposure_tilt.{md,json.gz}`；`β* = 0.50`，43 项 `W-AURC +3.03 pp*`，高暴露召回 `+12.71 pp*`，无权 `AURC -1.21 pp*` | 已完成 |
| `P2-0c` | P2 | 零泄露版本变化敏感回归采集 `change_aware_lq` | — | 0 | `regression_novelty.{md,json.gz}`；96 折定标 `γ* = 0.00`，保留冻结配置并披露双平台 `new@100` 短板 | 已完成 |
| `P2-1` | P2 | 真实数据校准 + 法规标准多源对称（$\ge 2$ 源/范式）矩形新基准 | — | 80,058（盲筛） | 初版 `p2_standard_benchmark/` + 解耦修订 `symmetric_benchmark/` → `standard_benchmark.{md,json.gz}`；21 档自然密度完成，两平台均触发零缺格停止规则 | 已停止（预登记归档） |
| `P2-2` | P2 | `MetaDrive` 真实换权回归（5 谱系 × 4 场景） | — | 68,135（+40k 续训） | `metadrive_regression.{md,json.gz}`；18/28 盲准入（5 块，全部 18 项含新增碰撞、17 项新增 `>= 5` 例），`Q90` 显著优 `HyperBO` `-137.60*` | 已完成 |

> **注：** `MMRHP` 混合现实硬件在环双轨验证与 `IROS` / `ICRA` 虚实差异独立课题见 `docs/hil_experiments.md`，不列入本纯软件清单。

**验证命令：**

```powershell
conda run -n metadrive python -B -m pytest tests/manifold_transfer -q
conda run -n metadrive python -B -m pytest tests/experiments/reporting/test_paired_statistics.py -q
conda run -n metadrive python -B -m pytest tests/history_transfer/test_joint_likelihood.py -q
git status -s docs/
```
