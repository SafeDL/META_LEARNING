# Social Attention DDQN 同谱系固定套件回归

四个 HighwayEnv 场景共记录 20 个场景–版本，复用 h0 的 8,000 条原生执行，并新采 32,000 条固定套件响应。正式驾驶能力合格的修复版本共 16 个，其中 0 个采用新权重。实际在线训练 2,097,152 步。五方法共完成 60/60 条回放、85,240 次逻辑查询，独立重建交通属性 SPECTRE 排序 12/12 条。

| 对照方法 | 有定义的 Q₉₀ 配对 | 节省查询数中位数 | 本文方法胜 / 平 / 负 |
|---|---:|---:|---:|
| DETOUR | 12 | 323.0 | 12 / 0 / 0 |
| Birchler 贪心 | 12 | 681.0 | 12 / 0 / 0 |
| SDC-Scissor | 12 | 241.5 | 12 / 0 / 0 |
| SPECTRE | 12 | 402.5 | 12 / 0 / 0 |

本轮所有合格版本均沿用 h0 权重。Q₉₀ 和 AUC@500 比较反映固定策略及逐轮增加的套件外参考档案下的复测排序效率。策略更新引入的新失效需要实际权重更新的版本提供证据。

节省查询数等于对照方法的 Q₉₀ 减去 Ours method 的 Q₉₀。逐任务报告总碰撞数、Q₉₀、Q₉₀/2,000、AUC@500 与前 100 次新增碰撞发现。相邻版本按固定套件坐标配对，版本沿用父权重和未形成的轮次见各场景链。四个场景各有 500 条 h0 套件外历史。每个场景的 h0 训练折仅用于构建共享响应模型，在线选例仍把 h0 作为一个来源。

[逐方法指标](reports/metrics.csv) · [配对差值](reports/contrasts.csv) · [版本碰撞变化](reports/versions.csv) · [各阶段资源统计](reports/costs.csv) · [续训成本](reports/repair_costs.csv) · [套件外参考成本](reports/reference_costs.csv) · [审计汇总](reports/summary.json)

[碰撞召回曲线](../../../figures/policy_regression/social_attention_ddqn/collision_recall.png) · [版本碰撞率](../../../figures/policy_regression/social_attention_ddqn/version_collision_rates.png) · [达标查询节省热图](../../../figures/policy_regression/social_attention_ddqn/q90_queries_saved.png)
