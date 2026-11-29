# MetaDrive 跨仿真器与非直道拓扑零调参验证计划

本文件是 [HighwayEnv 主实验规范](experiment_plan.md) 的**跨仿真器、非直道拓扑与强异质架构外部效度验证协议**。文件包含三部分：
1. **已封存基线验证（Gate 0–5，15,600 次物理仿真）**：完整记录 3 类非直道拓扑 × 4 个历史源 × 4 个目标 ADS 的冻结直迁结果与暴露出的具体问题；
2. **强化论证增量方案（Gate 6–8）**：在已封存基线上量化联合反馈（Collision + RSS）的贡献，拆解局部可信度因子，复算低越界子集并比较双平台的同一控制器。增补规则目标 `md_idm_policy`，按主动选例阶段重构图件。

3. **方法迭代与审稿防线闭环方案（Gate 9–11，0 新增物理仿真）**：针对 Gate 6–8 暴露的联合反馈耦合坍缩、`Target-only GP` 初始化不公平、`LocalRel` 内耗、缺少多种子与非 GP 外部基线、物理截断未审计及未覆盖持续演化等问题，全量复用 18,600 次封存物理库，补做迭代版复验、外部基线、跨平台轻量演化与物理审计（M-E07 至 M-E09）。

> **科学严谨性与隔离原则（遵守 [AGENTS.md](../AGENTS.md)）**
> 1. **主实验与已封存基线零触碰**：所有 MetaDrive 资产独立存放于 `controllers/metadrive/`、`experiments/metadrive_transfer/`、`results/metadrive_transfer/` 与 `figures/metadrive_transfer/`，绝不改动 HighwayEnv 封存数据，也不删除、替换已封存的 12 个 MetaDrive 基线任务结果。
> 2. **算法与超参数 100% 冻结直迁（零 MetaDrive 调参）**：核心主方法直接调用 [testing_methods/history_transfer/](../testing_methods/history_transfer/README.md)，完整沿用 HighwayEnv 冻结模型结构、六标量十步适配超参数、局部可信度默认参数与 `20` 点共同初始化前缀。新增的因子拆解实验严格定位为**离线机制诊断消融**，不作为针对 MetaDrive 的调参后主结果替换基线。
> 3. **诚实汇报与无筛选原则**：如实保留全量任务中的稀疏碰撞（含 0 碰撞任务）、高越界率与不显著/负向增量，通过敏感性分层与机理解释回应边界问题，绝不事后剔除不利任务或更换坐标种子。
> 4. **暂停与恢复约束**：在用户明确授权解除暂停前，Gate 6–11 涉及的任何代码迭代、离线重算、物理仿真采集与出图脚本均保持暂停；本文档更新仅确立执行规范，不代表恢复实验。

---

## 一、论文创新证据定位与基线诊断

### 1. 与 HighwayEnv 主实验的证据分工

HighwayEnv 12-ADS 主实验（232,000 次仿真、48 个跨系统任务、36 个同谱系回归任务、608 个演化位置）已承担统计效力主证、同谱系高召回复测（E04）与跨任务持续演化（E05）验证（[12-ADS 结果汇总](../results/lifelong_transfer/README.md) · [配对报表](../results/lifelong_transfer/reports/summary.json)）。MetaDrive 补充实验**不重复 E04 与 E05**，而是聚焦证明以下四项核心论文主张：

1. **跨引擎与非直道零调参正迁移（核心支撑创新 1）**：在 50 Hz Bullet 刚体动力学与匝道合流（`SrS`）、环岛让行（`O`）、无信号交叉口（`SX`）三类非直道冲突拓扑上，冻结超参数的分来源联合迁移能否稳定超越从零学习（`Target-only GP`）并根除混合池化负迁移（`Pooled historical GP`）与静态先验失效（`Static prior`）。
2. **双输出联合反馈的独立贡献（补齐论文标题级核心消融）**：同次仿真零额外成本产出的连续 2D Frenet-RSS 安全裕度，在稀疏碰撞非直道场景与少反馈冷启动阶段到底贡献了多少预测校准与碰撞发现增益。
3. **跨架构融合与局部可信度的机制边界（客观强化创新 2）**：在向量 MLP、BEV 视觉离散宏动作、运行时安全护栏、显式 MPC 与显式规则 IDM 五类强异质目标上，厘清“全局似然加权承接主迁移增益”与“指数遗忘 $\gamma_w$、空间核局部残差、目标保底及 `Risk-UCB` 在短预算下的各自作用与权衡边界”。
4. **物理干净度与双平台可控对照**：通过洁净子集稳健性复算、同控制器（`target_linear_mpc`）双平台对照及增补零越界显式规则目标 `md_idm_policy`，排除越界噪声、退化空任务与控制器混杂对跨平台结论的干扰。

### 2. 已封存基线（Gate 0–5）的成绩与暴露出的问题

Gate 0–5 已完成 **3 拓扑 ×（4 历史源 × 300 + 4 目标 × 1,000）= 15,600 次物理执行**（RSS 独立复算最大误差 $6.99\times 10^{-15}$），并在 12 个目标任务上完成 M-E01/M-E02 评估与 144 份账本复算（[物理审计](../results/metadrive_transfer/physical/audit.json) · [评估报告](../results/metadrive_transfer/README.md) · [逐任务汇总](../results/metadrive_transfer/reports/summary.json)）。

#### （1）已坐实的强证据（充分支撑创新 1）
- **显著优于纯目标学习并根除混合池化负迁移**：12 任务少反馈 NLL（$K\in\{5,10,20,50\}$）相对 `Target-only GP` 平均降低 **0.0823**（11/12 胜，参考区间 `[+0.0538, +0.1111]`），相对 `Pooled historical GP` 平均降低 **0.1871**（11/12 胜，`[+0.0947, +0.2956]`）。
- **跨平台反负迁移对比鲜明**：12 任务 10% 预算累计发现数呈现 **`Ours method (547)` ≈ `Global weighting (543)` > `Target-only GP (460)` > `Pooled historical GP (401)` >> `Static prior (184)` ≈ `Random (159)`**。混合池化 GP 总发现数反而低于从零学习的纯目标 GP，零反馈静态先验几乎退化至随机，而本文分来源在线自适应方法将发现数提升至静态先验的近 **3 倍**、相对 `Target-only GP` 平均 **+7.25** 起（8/2/2）、相对 `Pooled GP` 平均 **+12.17** 起（9/2/1），且四个目标架构在三拓扑均值上全部为正。
- **在线开销低**：单次付费查询平均决策耗时约 `0.26 s`（低于 `Pooled GP` 的 `0.60 s`），相对 Bullet 闭环物理开销可忽略。

#### （2）基线暴露出的 6 个待补强问题（Gate 6–8 直接对症解决）

| 编号 | 暴露出的具体问题（均有封存数据实证） | 对论文论证的潜在攻击点 | 对应强化解决方案 |
|---|---|---|---|
| **P1** | **缺少“联合反馈（Collision + RSS）vs. 纯碰撞（Collision-only）”消融** | 审稿人质疑论文核心的“联合反馈”究竟贡献了多少增益 | **新增 M-E03**（0 新增仿真）：复用封存物理库直接关闭 RSS 通道（$a=0$），严格配对量化 RSS 辅助反馈贡献 |
| **P2** | **`Ours` 相对 `Global weighting` 的 NLL 在 11/12 个任务中变差，平均上升 0.0018，`C(50)` 平均减少 0.50，历史低危区共少发现 12 起碰撞。** `target_linear_mpc \| SX` 的第 50 步历史权重为 0.78，全局加权为 0.29 | 需要解释局部校正与探索在短预算下的作用 | **M-E04**（0 新增仿真）：分别检验遗忘、空间核残差、目标保底与 `Risk-UCB`，用共同反馈区分校准变化，并在主动查询中统计不同先验误差区域的发现与查询投入 |
| **P3** | **数据质量局部瑕疵**：`shielded_policy \| SrS` 全库 `0/1,000` 碰撞（空任务占 1/12）；`di_drive_macro_dqn \| O` 越界率 `57.6%`；`SX` 碰撞率 `23%–34%` 偏高致纯目标 GP 局部反超 | 审稿人质疑跨平台增益是否由高越界失控任务驱动，或样本过小且含退化任务 | **新增 M-E05（0 新增仿真）+ M-E06（+3,000 次仿真）**：输出 11 非退化任务 / 10 低越界任务敏感性复算表；增补已通过 Gate 1 零越界验收的 `md_idm_policy` 扩充至 5 架构 × 15 任务 |
| **P4** | **原 4 源一致高危区仅占 1.7%（208/12,000 候选、14 起碰撞）**，导致机制图第一栏几乎为空 | 无法展示共识高危区保留迁移加速、失配区及时切回目标的完整故事 | **M-E04 区域口径升级**：保留原 4 源交集表确保连续性，新增“多数一致（≥3/4）”与“历史高估误导区 / 共识区 / 历史低估盲区”双口径分区 |
| **P5** | **基线 GIF 选例**：环岛取第 3 次查询，交叉口取第 1 次查询，均落在前 20 次随机初始化内 | 随机前缀案例无法展示主动发现 | **Gate 8 强制规则**：三拓扑回放均从 **`paid_query > 20` 主动选例阶段**选取最早原生碰撞，优先选择 `Ours` 命中而 `Target-only/Pooled` 中至少一个同预算未命中的案例 |
| **P6** | **两张插图版面重心错位**：图 1 e–f、图 2 d–f 将近半版面聚焦于 `+0.33 / -0.0018` 的微小差异，反把压倒性的 `Static prior / Pooled GP / Target-only GP → Ours` 证据压在角落 | 读者第一眼看到的是微弱甚至负向散点，削弱整篇实验冲击力 | **Gate 8 图件重构**：图 1 聚焦跨平台主增益（相对 `Target-only GP` 与 `Pooled GP`），图 2 聚焦联合反馈消融 + `LocalRel` 四因子拆解与机制剖析 |

#### （3）Gate 6–8 诊断后暴露的深层方法与设置问题（驱动 Gate 9–11）

| 编号 | 封存数据与模型权重的实证 | 性质 | Gate 9–11 对应解法 |
|---|---|---|---|
| **Q1** | 连续 RSS 对碰撞有强判别力：14 个有碰撞目标任务上 `-rss_margin` 的 AUROC 为 0.802–0.976，7/1,000 与 8/1,000 碰撞的匝道任务分别为 0.948 与 0.976；但已训练核的跨输出相关性坍缩（匝道约 -0.09、环岛约 0.003、路口约 0.009，HighwayEnv 四场景 $\lvert\rho\rvert\le0.024$），且在线源权重 `update_scores` 只使用二值碰撞标签 | 方法设计 | RSS 标准化、可学习观测噪声、平衡联合似然、单调非正载荷与联合似然源加权，按 Go/No-Go 门控裁决去留（M-E07） |
| **Q2** | `Target-only GP` 以 `margin_mean=+0.5` 重置、十步 `lr=0.01` 无法收敛，加入 RSS 后平均少发现 3.40 次碰撞；相对 `Target-only (Collision-only)` 的 C(100) 增益由 +7.80 降至 +4.40，`C(50)` 与 Recall@50 区间跨过零 | 基线实现 | 统一初值、增列 50 步收敛对照与 `Collision-only` 对照，主表并列三版本配对差（M-E07） |
| **Q3** | `LocalRel` 各因子：单独遗忘使 13/15 任务少反馈 NLL 变差（-0.00249）；保底因子 15/15 任务影响为零；`Ours` 相对 `Global weighting` 在 14/15 任务 NLL 变差；图 2e 中 `+Risk-UCB` 同时 NLL 更低、C(100) 更高 | 方法设计 | 移除遗忘、保底与核平滑残差，保留 `Legacy LocalRel` 为对照，主方法改为联合似然源加权 + 分来源残差 GP + 分歧驱动 `Risk-UCB`（M-E07） |
| **Q4** | 15 任务全部单一种子（`seed=11`），许多比较的差值仅 0–3 次碰撞；无非 GP 外部基线 | 实验设置 | 5 种子复核（M-E07）；`ScenarioFuzz`、树模型代理与多源集成平均（M-E08） |
| **Q5** | `target_linear_mpc \| roundabout_yield` 截断 859/1,000 未审计；三段 GIF 均为第 21 次查询 | 实验设置 | 轨迹级截断审计与低截断敏感性子表；新增 `paid_query∈[35,90]` 回放（M-E09、§五.4） |
| **Q6** | MetaDrive 未覆盖创新 4（风险重加权归档与门控演化） | 覆盖缺口 | 跨目标轻量接力演化（M-E09） |

---

## 二、非直道拓扑场景与物理仿真协议（已冻结）

统一采用 MetaDrive 0.4.3 原生 Bullet 刚体动力学与原生可见传感器管线（`physics_world_step_size = 0.02 s`、`decision_repeat = 5`，即 **50 Hz 物理 / 10 Hz 控制决策**，禁用随机地图抖动与特权状态泄漏），每幕统一采用 **15 秒（150 控制步）** 局部观察窗口。

### 1. 三类正交非直道拓扑

| 顺序 | 场景身份 | MetaDrive 地图块 | 非直道冲突机理 | 离散参数域（已排除全部开发坐标） | 工程与封存状态 |
|---|---|---|---|---|---|
| 1 | `ramp_merge` | `SrS`（`InRampOnStraight`） | 匝道车经加速车道并入自车主路 | 3 种合流起始位置、两车距冲突点距离与初速 | 已封存 5,200 次执行（`300×4` 历史 + `1,000×4` 目标） |
| 2 | `roundabout_yield` | `O`（`Roundabout`） | 自车入环并与环内来车共享下游车道 | 2 种入口路线、两车距冲突点距离与初速 | 已封存 5,200 次执行 |
| 3 | `unsignalized_intersection` | `SX`（`StdInterSection`） | 自车直行或无保护左转与正交来车相交 | 直行/左转路线、两车距冲突点距离与初速 | 已封存 5,200 次执行 |

> 主动舍弃弯道急刹/切入（`SC`），以避免曲率跟踪越界引入大面积非交互几何噪声。

### 2. 双输出联合反馈、坐标隔离与准入标准

- **真实失效标签 $y \in \{0, 1\}$**：取 Bullet 原生自车车车碰撞事件 `crash_vehicle`。同步独立记录越界（`out_of_road`）、撞路缘、截断标志与实际观察时长；若越界提前终止且此前未发生车车碰撞则 $y = 0$，并在报表中如实披露越界分母。
- **伴随连续辅助响应 $r$（零额外仿真成本）**：由同次闭环轨迹离线派生**弯道 Frenet 坐标系归一化 2D-RSS 安全距离裕度**（沿自车参考线切向/法向分解车身与速度，远离风险时上限裁剪为 10），独立实现全量复算误差须 $\le 10^{-12}$（当前封存库实测最大误差 $6.99\times 10^{-15}$）。
- **坐标严格互斥**：先在冻结离散域划出并永久排除全部开发与抽检坐标，再均匀不放回采样 **300 个历史坐标**（种子 `41013`）与 **1,000 个互斥目标坐标**（种子 `71001`），记录于 [frozen_coordinates.json](../results/metadrive_transfer/scene_design/frozen_coordinates.json)。新增目标 `md_idm_policy`（M-E06）直接复用这批已冻结的目标坐标与既有历史库，零更改历史模型。
- **Gate 1 局部交互准入判据**：以“控制器 × 适配器 × 拓扑”为单位，在开发坐标运行“无背景车 vs. 有背景车”双进程配对重放；须满足空路至少半数驶过参考冲突点后 5 米、空路通过线前 0 越界、至少半数有车配对具有可见交通与制动/转向响应差异，且双进程轨迹摘要完全一致（[paired_interactions.json.gz](../results/metadrive_transfer/qualification/paired_interactions.json.gz)）。

---

## 三、历史源与五架构强异质目标队列

全部控制器严格采用 MetaDrive 原生可见观测（状态向量 / LiDAR / 俯视栅格）与原生动作执行，严禁读取敌车未来规划或场景真值参数。历史池与目标池零重叠。

### 1. 固定历史来源池（4 源，已封存 3,600 次执行）

四个历史源均为向量输入与连续动作 MLP，覆盖四种训练范式，均在三类场景以 0 越界（或极低越界）通过配对验收（[sources.json](../controllers/metadrive/sources.json) · [native_policies.md](../experiments/metadrive_transfer/native_policies.md) · [published_models.md](../experiments/metadrive_transfer/published_models.md)）：

| 历史源 ID | 算法与训练范式 | 公开出处 | 正式库碰撞数 / 越界数（`SrS` · `O` · `SX`，各 300 点） |
|---|---|---|---|
| `md_ppo_expert` | 在线策略梯度（`PPO`） | *IEEE TPAMI 2023*，MetaDrive 官方冻结专家（Apache-2.0） | `40/0` · `79/7` · `104/1` |
| `ts2c_bc_teacher` | 行为克隆（`BC`） | *ICLR 2023*，TS2C 公开教师权重（MIT） | `93/0` · `117/3` · `125/0` |
| `copo_inter` | 多智能体协调策略（`CoPO`，72 束雷达） | *NeurIPS 2021*，CoPO 路口权重（Apache-2.0） | `6/0` · `11/0` · `87/0` |
| `coptidice` | 离线约束安全 RL（`COptiDICE`） | *ICLR 2022* 算法，OSRL 公开 MetaDrive 权重 | `74/0` · `151/0` · `133/0` |

### 2. 目标测试 ADS 队列（4 封存基线目标 + 1 增补零越界规则目标）

| 席位 | 目标 ID | 决策机制与来源 | 验证作用 | 物理状态与碰撞 / 越界（各 1,000 点） |
|---|---|---|---|---|
| **T1**（已封存） | `ccppo_round` | CoPO 团队公开 CCPPO 环岛权重（*NeurIPS 2021*），集中式评价器训练、2×256 MLP + 72 束雷达 | 同观测模态跨策略迁移 | `SrS: 8/0` · `O: 29/91` · `SX: 293/10` |
| **T2**（已封存） | `di_drive_macro_dqn` | OpenDILab DI-drive 官方权重（与 DI-engine 0.3.1 逐层核对一致），5 通道 BEV 俯视 CNN + 5 离散宏动作（0.6 s） | 观测模态、网络结构与动作空间三重异质迁移 | `SrS: 40/0` · `O: 325/576` · `SX: 335/156`（环岛 57.6% 越界单列敏感性审计） |
| **T3**（已封存） | `shielded_policy` | 冻结 AIM PPO 教师 + 运行时可见 RSS 纵向/侧向制动护栏 | 运行时安全约束改写失效边界；`SrS` 零碰撞检验误报校准 | `SrS: 0/0` · `O: 60/42` · `SX: 317/0` |
| **T4**（已封存） | `target_linear_mpc` | 复用 HighwayEnv 线性 MPC 求解器接入 MetaDrive Frenet 路线与可见观测（[architecture_replays.json](../results/metadrive_transfer/qualification/architecture_replays.json)） | 显式优化规划跨架构迁移 + 同控制器双平台配对对照 | `SrS: 7/0` · `O: 93/48` · `SX: 229/37` |
| **T5**（Gate 7 增补） | `md_idm_policy` | MetaDrive 原生显式规则 `IDMPolicy`（参数化跟驰与让行规则） | 三场景 Gate 1 配对验收均为 **0 越界、100% 通过、100% 有效交互** | `SrS: 336/0` · `O: 421/0` · `SX: 493/0`。已通过 [Gate 2 抽检](../results/metadrive_transfer/scene_design/idm_development_audit.json.gz) 与 [3,000 次正式执行审计](../results/metadrive_transfer/physical/idm_audit.json) |

> **明确不纳入清单（已审计淘汰）**：`md_cdt`（环岛 6/6 无车配对在通过线前越界）、`ASAP-RL`（接入 Bullet 物理跟踪后 4 条路线均越界）、`CPQ`（近乎停滞）、`TS2C SAC / BCQ-Lag / BEAR-Lag`（默认空路越界）、`TransFuser / HPP / XPlan-N`（CARLA/nuScenes 多摄视觉域不匹配）。`aim_ppo_teacher` 作为 `shielded_policy` 的无护栏底座保留在开发档案中，不重复计入独立目标以免谱系重叠。

---

## 四、核心实验与强化论证模块协议（M-E01 至 M-E09）

全部在线评估通过与 HighwayEnv 同款的受限付费账本 `QueryLedger` 执行；选择器子进程仅获取公开候选参数与当前已付费反馈。每任务统一预算 **`B = 100`（10% 占比）**，前 **`20` 点为共同随机初始化前缀**，后 `80` 点主动选择。

### 1. M-E01（已封存）：非直道少反馈预测与校准
- **设置**：共同反馈序列长度 `100`（种子 `11`），留出评价集 `900` 点，检查点 $K\in\{0,5,10,20,50,100\}$，主少反馈区间 $K\in\{5,10,20,50\}$；指标为 `NLL`、`Brier`、`Recall@50`、`AUROC`、`AUPRC`、`10-bin ECE`。
- **对照（5 路）**：`Target-only GP`、`Pooled historical GP`、`Frozen weights`、`Global weighting`、`Ours method`。

### 2. M-E02（已封存）：10% 预算主动发现与主消融
- **设置**：`B = 100`（共同 20 点初始化前缀），报告 `C(50)`、`C(100)`、`Discovery AUC` 与单次付费查询平均决策墙钟耗时（物理耗时单列）。
- **对照（7 路）**：`Random`、`Static Prior (K=0)`、`Target-only GP`、`Pooled historical GP`、`Global weighting`、`+LocalRel`（$\beta_t=0$）、`Ours method`（`+LocalRel + Risk-UCB`）。

### 3. M-E03（新增，0 新增物理仿真 — 必做）：双输出联合反馈（`Collision + RSS`）vs. 纯碰撞（`Collision-only`）消融
- **核心科学问题**：验证论文标题核心要素“联合反馈”在跨引擎非直道与稀疏碰撞下的真实收益，排除“增益完全来自历史二值碰撞先验、与连续 RSS 伴随输出无关”的质疑。
- **实现协议（零模型魔改、严格公平配对）**：
  - 复用已封存物理执行库，依据 [shared_private.py](../testing_methods/history_transfer/shared_private.py#L66-L75) 的原理解耦语义，构造 `Collision-only` 变体：在离线两阶段训练与在线十步条件适配中强制关闭跨输出耦合（$a = 0$）并跳过连续 RSS 观测条件化，仅保留二值碰撞观测的 Laplace 推断，其余网络结构、优化步数、种子与 20 点共同前缀 100% 一致；
  - 对照 4 组：`Target-only GP (Collision-only)`、`Target-only GP (Joint)`、`Global weighting (Collision-only)`、`Ours method (Collision-only)` vs. 完整 `Ours method (Joint)`；
  - 重点检验稀疏碰撞任务（`ramp_merge` 全体、`roundabout_yield` 低碰撞目标）在 $K\in\{5,10,20,50\}$ 的 NLL / Recall@50 及主动发现 `C(50)`、`C(100)`、`AUC` 增益，并同步在 HighwayEnv 48 任务上按同一协议补跑一份主实验对称消融表（若后续授权）。

### 4. M-E04（新增，0 新增物理仿真 — 必做）：局部可信度四因子正交拆解与误差分区机制诊断
- **核心科学问题**：检验哪些组件与基线中观察到的校准和发现变化有关。完整方法相对全局加权在 11/12 个任务中少反馈 NLL 上升，平均上升 `0.0018`，平均 `C(50)` 减少 `0.50`，部分任务的历史权重上升。
- **A. 四因子正交拆解（基于 [lifelong_reliability.py](../testing_methods/history_transfer/lifelong_reliability.py)）**：
  在已封存 12 任务上，以 `Global weighting`（$\gamma_w=1.0$, `spatial=False`, `floor=0`, `ucb=False`）为基准，逐项开启/组合：
  1. `+Discount only`（仅开启 $\gamma_w=0.985$）——直接检验指数遗忘在短预算下是否削弱了对失配历史源的累积淘汰、造成 NLL 退化与权重反弹；
  2. `+Spatial + floor`（$\gamma_w=1.0$ + 空间核残差 + `floor=0.05`，关闭遗忘与 UCB）。同步执行仅空间核残差和仅保底两组，分别估计两项作用；
  3. `+LocalRel`（$\gamma_w=0.985$ + 空间核残差 + `floor=0.05`，已封存）；
  4. `+Risk-UCB only`（$\gamma_w=1.0$ + `ucb=True`，关闭遗忘与空间残差）——独立量化短预算（80 主动步）下不确定性探索的收益/代价；
  5. `Ours method`（全部冻结开启，已封存）。
- **B. 双口径区域分析（修复原 4 源交集过稀问题）**：
  - **口径 1（向后兼容）**：保留原“4 源全上四分位（共识高危）/ 部分（分歧）/ 全否（共识低危）”统计表；
  - **口径 2**：① **多数共识分区**（≥3/4 源标记高危 / 1–2 源分歧 / 0 源低危）。② **先验误差分区**用于离线归因。以历史源先验均值 $\bar{p}_{\text{hist}}(x)$ 的上四分位为高风险，结合目标真值统计**历史高估误导区**（高先验且无碰撞）、**历史正确识别区**（高先验且有碰撞）和**历史低估盲区**（其余先验且有碰撞）。比较 `Pooled GP`、`Target-only GP`、`Global weighting`、`+Spatial + floor` 与 `Ours method` 的误导区查询占比和盲区召回率，并单列主动阶段查询。

### 5. M-E05（新增，0 新增物理仿真 — 必做）：洁净子集稳健性审计与双平台同控制器配对剖析
- **A. 三档敏感性汇总表（回应数据质量质疑）**：
  - **全量 12 任务主表**（已封存基准，绝不删改）；
  - **11 非退化有碰撞任务子表**（单列 `shielded_policy | ramp_merge` 作为“全安全零碰撞目标校准测试”，突出其少反馈 NLL 降至 `0.1811`，显著优于 `Target-only GP` 的 `0.2685` 和 `Pooled GP` 的 `0.2404`，证明方法不会在零碰撞系统上持续高估风险）；
  - **10 任务低越界敏感性子表**：从 11 个有碰撞任务中再剔除 `di_drive_macro_dqn | roundabout_yield`（57.6% 越界）。比较剔除前后相对 `Target-only GP` 与 `Pooled historical GP` 的预测与发现收益，并保留其余任务的越界分母。
- **B. `target_linear_mpc` 双平台同控制器对照**：
  - 在 [单车道匹配回放](../results/metadrive_transfer/qualification/architecture_replays.json) 中检查同一线性 MPC 求解器在两平台的行驶时间、制动时刻和最小间距。并列 **HighwayEnv（4 直道场景，20 Hz 运动学）** 与 **MetaDrive（3 非直道场景，50 Hz Bullet）** 的碰撞基率、少反馈 NLL、`C(10%)` 与 `AUC` 配对收益。正式场景同时变更物理引擎、道路拓扑和观测适配，结果用于考察这些条件共同变化时的迁移表现。

### 6. M-E06（新增，+3,000 次仿真 — 强推荐扩展）：增补第 5 目标 `md_idm_policy` 达成五架构 15 任务全覆盖
- **执行范围**：仅对已通过 Gate 1 三场景零越界配对验收的 `md_idm_policy`，执行 Gate 2 独立 24 点开发抽检与 `3 拓扑 × 1,000` 已冻结目标坐标的物理采集（复用现有 3,600 次历史库与冻结历史模型，不重训历史编码器、不改动已有 12 任务）。
- **准入复核**：核验 `md_idm_policy` 在三类场景的碰撞率非退化、越界率低、Frenet-RSS 独立复算误差 $\le 10^{-12}$ 后，以 100% 冻结超参数运行 M-E01/M-E02/M-E03/M-E04，在报表中**同时给出 4 目标 12 任务原基线与 5 目标 15 任务扩展汇总**（跨 5 类正交架构：向量 MLP、BEV 视觉宏动作、安全护栏、显式 MPC、显式规则 IDM），大幅提升外部效度与洁净样本比例。

### 7. M-E07（新增，0 新增物理仿真 — 必做）：迭代版方法复验、对称 RSS Go/No-Go 消融与 5 种子稳健性
- **方法版本**：沿用 [experiment_plan.md](experiment_plan.md) §3 第 4 条的迭代版（历史 RSS 标准化、可学习观测噪声、平衡联合似然、单调非正载荷、联合似然源加权、无遗忘分来源残差 GP、分歧驱动 `Risk-UCB`），超参数 $(\lambda_r, \lambda_w)$ 100% 沿用 HighwayEnv 历史池 LOSO 内部验证折选定的唯一全局常数，严禁在 MetaDrive 上逐拓扑搜参或调参。
- **设置**：15 任务 × 5 个共同初始化种子（`11, 23, 37, 53, 71`），预算与共同前缀不变（`B=100`、前 20 点）；沿用封存的 18,600 条物理记录，不新增仿真。执行分两步：先跑 `seed = 11` 最小决策闭环并配合 HighwayEnv 完成 §3.5 Go/No-Go 裁决，定型后再补齐其余 4 个种子（`23, 37, 53, 71`）。
- **对照矩阵**：`Random`、`Static prior`、`Pooled historical GP`、`Target-only GP`（`Fair Joint` / 50 步 / `Collision-only`）、`Global weighting`、`Legacy LocalRel`（原版完整方法）、迭代版 `Collision-only`、`Joint-Pretrained + Collision-Only Online` 与迭代版完整方法。
- **判定**：按 experiment_plan.md §3.5 的 Go/No-Go 判据，结合 HighwayEnv 48 任务同协议对称消融统一裁决；同时报告学得的跨输出相关性 $\rho$、各来源权重轨迹与稀疏碰撞任务（`ramp_merge` 全体、低碰撞目标）的冷启动指标。

### 8. M-E08（新增，0 新增物理仿真 — 必做）：非 GP 外部竞争基线
- 在封存的 15 个任务候选库与 `QueryLedger` 上接入与 HighwayEnv 同款的 `ScenarioFuzz`、表格树模型代理（`GBDT` / `Random Forest` + 不确定性采集）与多源集成平均（逐来源先验均值平均后在线微调），每组 5 种子，统一比较 `C(50)`、`C(100)`、`Discovery AUC` 与决策耗时；选择器仍仅通过 `QueryLedger` 获取公开候选参数与已付费反馈。

### 9. M-E09（新增，0 新增物理仿真 — 推荐）：跨平台轻量持续演化与物理截断审计
- **轻量接力演化**：以 4 个历史源中的 2 个冷启动，依次完成多个目标 ADS 的任务，将已完成任务的付费记录按风险重加权归档（保留前 20 点随机前缀、按查询前预测概率缓解富集、有效样本量配权），并经 LOSO 门控更新共享表征，对比朴素归档、重加权归档与完整门控更新在后续任务的 `K=0` 先验与早期发现上的配对差；坐标仍与历史库互斥，仅使用已完成任务的已付费反馈。**防坐标泄漏互斥分块规则**：同拓扑下 5 个目标 ADS 共用同一批 1,000 个冻结目标坐标，执行 M-E09 前须按固定随机种子将这 1,000 个目标坐标严格互斥切分为互不相交的子块（例如 4 块 × 250 点、每任务预算 50，或 2 块 × 500 点、接力两轮），序列内每个目标任务仅在专属子块上选例，确保归档坐标与后续目标候选坐标零重合，满足 `lifelong_archive.py` 的防泄漏断言，仍为 0 新增仿真。
- **物理截断审计**：逐轨迹检查 `target_linear_mpc | roundabout_yield` 的 859/1,000 截断记录，区分礼让后超时与入口停滞，输出截断子集与非截断子集上的敏感性复算，并在报表中保留全量分母。

---

## 五、统计口径、图件重构与回放规范

### 1. 诚实统计口径
- 4 目标（12 任务）或 5 目标（15 任务）属于中等规模跨系统验证，继续采用**全量逐任务配对表 + 分架构分层均值 + 任务级配对 bootstrap 95% 描述性参考区间 + 胜/平/负计数**，明确标注跨系统样本数 $N_{\text{ADS}} \in \{4, 5\}$，不将其包装为大样本渐近显著性检验。

### 2. 两张 600 dpi 正式插图重构规范（聚焦最强证据链）
所有插图统一遵守项目视觉规范：本文方法标为 `Ours method`、底部图例、保留指标方向箭头（`↑`/`↓`）、无图内标题，并通过面板对齐（$\le 1.5\text{ pt}$）、最小字号（$\ge 5\text{ pt}$）与严格零碰撞排版审计。

- **图 1：[budget_discovery.png](../figures/metadrive_transfer/budget_discovery.png)（跨平台零调参主动发现主图）**
  - **上排（发现曲线）**：逐目标架构三拓扑平均 10% 预算累计碰撞发现曲线（含 `Random`、`Static prior`、`Pooled historical GP`、`Target-only GP`、`Global weighting`、`Ours method`，灰线标明 20 点共同初始化）；
  - **下排（配对增益主证）**：改为展示 `Ours method` 相对 **`Target-only GP`** 与 **`Pooled historical GP`** 在三类非直道拓扑上的配对 `ΔC(100)` 与 `ΔDiscovery AUC` 散点及拓扑均值红线，直观呈现“消除池化负迁移 + 超越从零学习”的跨平台主证（若纳入 `md_idm_policy`，同步呈现 5 架构 15 任务分布）。
- **图 2：[calibration_and_reliability.png](../figures/metadrive_transfer/calibration_and_reliability.png)（联合反馈消融与局部可信度机制剖析图）**
  - **a–b**：少反馈概率校准（NLL `↓`）与高危排序（Recall@50 `↑`），对比 `Target-only GP`、`Pooled GP`、`Frozen weights`、`Global weighting` 与 `Ours method`；
  - **c–d**：**M-E03 联合反馈消融**（`Collision + RSS` vs. `Collision-only` 在少反馈 NLL 与 `C(100)`/`AUC` 上的逐任务/逐拓扑收益），直接支撑“联合反馈”标题创新；
  - **e–f**：**M-E04 机制诊断**——四因子正交拆解（展示 `Global`、`+Discount`、`+Spatial only`、`+LocalRel`、`+Risk-UCB only`、`Ours` 的 NLL 与 `C(100)` 权衡）以及先验误差三分区（历史高估误导区查询浪费率 vs. 历史低估盲区发现率）。

### 3. 三拓扑代表性回放 GIF 选例硬性规则（修正随机前缀漏洞）
- **强制规则**：每类拓扑的俯视 10 fps 代表性回放必须从 **`Ours method` 主动选例阶段（`paid_query > 20`）** 中选取最早原生车车碰撞；若同拓扑存在多个目标在主动阶段命中，优先选择 **`Ours method` 在 100 预算内命中、而 `Target-only GP` 或 `Pooled historical GP` 未命中**的高辨识度案例（并在 [replays.json](../results/metadrive_transfer/reports/replays.json) 中登记三方对比结果、查询序号、账本 SHA-256 与物理块 SHA-256）。严禁将前 20 次共同随机初始化前缀内的碰撞当作算法主动发现回放。

### 4. Gate 9–11 图件与回放升级规范（待授权执行）
- **图 1**：补入 `ScenarioFuzz`、树模型代理与多源集成平均，并以 `Target-only GP (Collision-only)` 与 `Fair Joint` 版本作为纯目标参照，配对增益面板统一给出 5 种子 × 15 任务的分布。
- **图 2**：e–f 面板替换为 ① 迭代前后学得的跨输出相关性 $\rho$ 及三段 RSS 解耦消融（`Collision-only`、`Joint-Pretrained + Collision-Only Online`、`Collision + RSS`）；② 迭代版方法相对 `Legacy LocalRel`、`Global weighting` 与 `Pooled historical GP` 的 5 种子均值与区间。
- **回放**：保留 `paid_query=21` 的冷启动先验命中案例，另为每类拓扑增补 `paid_query∈[35,90]` 的主动阶段案例，优先选择迭代版在预算内命中、而 `Target-only GP` 或 `Pooled historical GP` 未命中的最早原生碰撞，登记三方账本与物理块 SHA-256。

---

## 六、分阶段执行路线与验收门控（Gate 0 – Gate 11）

| 阶段 | 状态 | 核心交付物 | 强制验收判据 |
|---|---|---|---|
| **Gate 0 – Gate 5** | **已完成并封存** | 15,600 次物理执行库（4 历史 + 4 目标）、12 任务 M-E01/M-E02 账本与复算报表（[summary.json](../results/metadrive_transfer/reports/summary.json)） | 24 组合双进程确定性一致；RSS 最大复算误差 $6.99\times 10^{-15}$；144 份账本权限隔离与统计复算通过 |
| **Gate 6　离线强化消融与敏感性审计（0 新增仿真）** | **已完成** | M-E03 联合反馈消融、M-E04 四因子拆解与区域剖析、M-E05 敏感性与线性 MPC 双平台对照。 [独立复算](../results/metadrive_transfer/reports/feedback_and_reliability.json) | 复用已封存物理库与 `QueryLedger`。核验 90 份纯碰撞账本，历史建模和在线适配固定 $a=0$，付费反馈仅披露原生碰撞标签 |
| **Gate 7　零越界规则目标增量建库（+3,000 次正式仿真）** | **已完成** | `md_idm_policy` 的 72 次独立开发抽检、3,000 次正式执行和 15 任务完整评估。 [物理审计](../results/metadrive_transfer/physical/idm_audit.json) | 三拓扑共 1,250 次碰撞、0 次越界，最大 RSS 复算误差 $4.88\times10^{-15}$。并列汇报原 12 个任务与扩展 15 个任务，总计核验 435 份账本 |
| **Gate 8　图件重构与主动选例 GIF 复现** | **已完成** | 2 张 600 dpi 正式 PNG 和 3 段主动选例俯视 GIF。 [发现主图审计](../results/metadrive_transfer/reports/figure_audit/budget_discovery.json) · [机制图审计](../results/metadrive_transfer/reports/figure_audit/calibration_and_reliability.json) · [回放校验](../results/metadrive_transfer/reports/replays.json) | 图件通过 1.5 pt 面板对齐、7 pt 实测最小字号与严格零碰撞排版审计。三段回放均为第 21 次付费查询，校验三方账本和原生执行块摘要 |
| **Gate 9　迭代版复验、对称 RSS 消融与 5 种子稳健性（0 新增仿真）** | **已规划 / 暂停待授权** | M-E07 逐任务逐种子账本与复算报表，三段 RSS 解耦消融，跨输出相关性 $\rho$ 报告，Go/No-Go 裁决记录 | 15 任务 × 5 种子全部配对；迭代版源码以新 `training_contract` 登记；原版账本只读保留；全局唯一 $(\lambda_r, \lambda_w)$ 零 MetaDrive 调参，先单种子裁决再 5 种子封板；Go/No-Go 判据见 [experiment_plan.md](experiment_plan.md) §3.5 |
| **Gate 10　外部非 GP 基线（0 新增仿真）** | **已规划 / 暂停待授权** | M-E08 的 `ScenarioFuzz`、树模型代理与多源集成平均账本与耗时报表 | 选择器权限隔离通过；共同前缀与种子与 Gate 9 一致 |
| **Gate 11　轻量持续演化、截断审计与图件回放升级（0 新增仿真）** | **已规划 / 暂停待授权** | M-E09 接力演化报表与截断审计表，Gate 9–11 图件与新增主动阶段回放 | 归档仅使用已完成任务的已付费反馈；目标库 1,000 坐标严格互斥分块、归档与候选零重合；截断审计保留全量分母；图件通过 1.5 pt 对齐与零碰撞排版审计 |

---

## 七、论文写作定调与诚实汇报纪律

1. **冻结迁移的主结果。** 五类决策机制在三种非直道拓扑构成 15 个目标任务。相对 `Target-only GP` 和 `Pooled historical GP`，本文方法分别在 14/15 个任务中降低少反馈 NLL，100 次查询平均多发现 7.80 和 10.53 次碰撞。原 12 个任务的结果和账本保持封存。
2. **RSS 的贡献。** 完整方法在 15 个任务中加入 RSS 后，100 次查询平均多发现 2.33 次碰撞，95% 描述性参考区间为 0.93 至 4.00，平均发现 AUC 增加 0.676。少反馈 NLL、Recall@50 与 7 个稀疏碰撞任务的发现增益区间跨过零。仅目标 GP 加入 RSS 后平均少发现 3.40 次，表明收益取决于响应的使用方式。
3. **局部可信度的作用边界。** 全局加权承接主要迁移收益。原 12 个任务中，单独的遗忘使少反馈 NLL 平均上升 0.0027，单独的空间校正使其下降 0.0007。固定反馈与主动发现分别报告。主动查询中的历史权重变化也受各方法所选案例影响。
4. **物理边界与跨平台对照。** 保留安全护栏 PPO 的匝道零碰撞任务与 BEV DQN 的环岛越界分母。排除这两个特例后，余下 10 个任务相对两项 GP 对照仍平均多发现 8.70 和 12.80 次碰撞。线性 MPC 在两个平台均表现出平均发现收益，MetaDrive 路口的少反馈 NLL 存在退化。HighwayEnv 主实验承担同谱系回归与跨任务演化的验证。 [结果与图注](../results/metadrive_transfer/README.md)
5. **迭代后的定调（待 Gate 9–11 结果确定后落笔）。** 论文主干为分来源历史响应迁移对混合池化与从零学习的稳定优势；联合反馈是否保留按 Go/No-Go 判据裁决，不满足则移除 RSS 通道并如实说明；局部可信度的原版组件降为对照消融，不再宣称其优于全局似然加权；多种子与外部基线结果并列汇报，已封存的原版结果与账本不删改。
