# Phase S 稀疏孤岛基准

从仓库根目录启动，使用已安装项目依赖的 Python。`PYTHONPATH` 指向仓库现有的 MetaDrive 0.4.3、Panda3D 1.10.13、OSRL 和 HighwayEnv 补充依赖。常规选择器在单线程 CPU 子进程运行，Pooled GP 串行使用单卡 CUDA。

```powershell
$env:PYTHONPATH = 'cache/metadrive_agents/metadrive;cache/metadrive_agents/OSRL;cache/metadrive_agents/physics_runtime;cache/highway_agents/dependencies'
$env:PYTHONDONTWRITEBYTECODE = '1'
$python = 'cache/metadrive_agents/runtime/Scripts/python.exe'
& $python -B -m pytest -q -p no:cacheprovider experiments/atbd/interactive/test_sparse.py
& $python -B -u -m experiments.atbd.interactive.sparse_pilot --workers 26
```

入口复算 200 个 W1 Pilot 坐标上的 2,400 条原生记录。W1 通过 Gate S1 后自动按冻结方案执行 Step S2。可用 `--s1-only` 仅复算 Pilot 或用 `--collect-only` 停在正式建库完成处，已有物理块和付费回执在再次执行时复用。失效门槛及机制归因记录在 `gate_s1.md` 和 `acceptance.md`。

W1 Pilot 包含 4 个历史 ADS 和 8 个候选目标 ADS。目标准入要求首次碰撞在 1 秒内的占比低于 2%、非碰撞越界率低于 5%、3–40 次碰撞且至少两个碰撞连通分量。至少两个历史源各有 3 次碰撞，至少 4 个目标达标，达标目标平均支撑外碰撞占比达到 35%。四场景历史采集共 9,400 条。复核读取 W1 的 2,400 条原生记录；其余三场景的统计取自[封存门控](../../../results/atbd/sparse_island/gate_s1.json)。历史 HighwayEnv Pilot 与 Phase S 的全部已查看坐标保留在[黑名单](../../../results/atbd/sparse_island/pilot_blacklist.json)中。

碰撞分量按归一化物理空间中的候选近邻中位数连边。支撑半径取去重历史碰撞点的最近邻间距第 75 百分位，以上述中位数的 1.25 倍为上限。目标到历史碰撞点的最短距离超过支撑半径时计入支撑外。三名 KU 目标在 Pilot 中只与切入车相撞且均在历史支撑内。三名 UU 学习型目标在 Pilot 中只与避让车道后车相撞且过半碰撞在历史支撑外。正式评测采集 4 个历史 ADS 各 800 点、6 个准入目标各 1,200 点，两套坐标严格互斥且避开 Pilot。正式支撑与连通分量基于正式库计算。配对区间将同一 ADS 的五个种子放入同一抽样块。全部目标真值由评估端持有，选择器仅通过付费账本接收反馈。

八臂共用 20 次初始化与 180 次查询预算。`escape_ucb` 沿用 Stage 3 的冻结实现与原有在线更新日程，探索系数为 0.85。`clean_global` 关闭探索抬升，`without_dynamic_switching` 固定组权重，`without_rss_joint` 使用独立训练的纯碰撞深度核。Target-only GP 使用原始特征、0.01 学习率与 50 步更新。Pooled GP 将四个来源的完整历史库与已付费目标响应合并，RGPE-Mean 使用独立拟合的历史专家，Static Prior 按历史专家的平均碰撞概率选例。

`confirmation_design.json` 冻结坐标、五个种子、预算和 Gate S2 检查。总体和 UU 的排序判据使用配对均值，KU 对 Target-only GP (50-step) 的显著性判据使用 ADS 整块 bootstrap 95% 区间下界大于零。`gate_s2.json` 汇总三套队列、逐 ADS 逐种子召回和逃生记录，并链接账本与资源开销。300 dpi 图件保存到 `figures/sparse_island/`，导出审校记录保存在结果目录。
