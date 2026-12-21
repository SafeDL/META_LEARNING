# 风险流形、门控和选例消融

冻结方法直接复用主评估，所有差值为冻结方法减干预。AURC 取第 21 次至预算末，留出预测取第 21 次前的快照。回归使用封存共同前缀，按 max(500,Q90) 停止。回归没有登记的留出预测和失效簇分层，仅报告套件端点。

## 零或负净增益

按指标方向统一判断，以下为点估计。区间跨零时无法确认方向。各表保留全部差值与区间，未据此调整模型。
- A · aurc · online_rank_rss (-0.002639)、online_rss_gate (-0.000947)
- A · r100 · flat_uniform (-0.000046)、online_rank_rss (-0.003687)、online_rss_gate (-0.002189)
- A · cluster100 · flat_uniform (-0.031952)、online_rank_rss (-0.022075)、online_rss_gate (-0.017096)、prob_ucb (-0.023364)
- A 未饱和 · aurc · flat_uniform (-0.000220)、online_rank_rss (-0.006495)、online_rss_gate (-0.002284)
- A 未饱和 · r100 · online_rank_rss (-0.009413)、online_rss_gate (-0.005577)
- A 未饱和 · cluster100 · flat_uniform (-0.080799)、online_rank_rss (-0.048302)、online_rss_gate (-0.058227)、prob_ucb (-0.070243)
- 低碰撞率合并 · aurc · online_rank_rss (-0.004695)、online_rss_gate (-0.000319)
- 低碰撞率合并 · r100 · online_rank_rss (-0.005823)、online_rss_gate (-0.001354)
- 低碰撞率合并 · cluster100 · flat_uniform (-0.054016)、lse_straddle (-0.036667)、online_rank_rss (-0.032702)、online_rss_gate (-0.032462)、prob_ucb (-0.043094)
- B 合并 · aurc · online_rank_rss (-0.001995)
- B 合并 · r100 · online_rank_rss (-0.000436)、prob_ucb (-0.001109)
- B 合并 · cluster100 · flat_uniform (-0.013841)、full_var_lq (-0.001627)、lse_straddle (-0.036667)、online_rank_rss (-0.009302)、prob_ucb (-0.002370)
- B 仅确认 · aurc · online_rank_rss (-0.001376)
- B 仅确认 · r100 · online_rank_rss (-0.000620)、prob_ucb (-0.000247)
- B 仅确认 · cluster100 · flat_uniform (-0.018881)、full_var_lq (-0.002169)、lse_straddle (-0.033052)、no_offline_rss (-0.028869)、online_rank_rss (-0.008550)、prob_ucb (-0.003432)
- B 合并去 MD-S2 · aurc · full_var_lq (-0.000489)、online_rank_rss (-0.003381)、prob_ucb (-0.000433)
- B 合并去 MD-S2 · r100 · online_rank_rss (-0.000023)、prob_ucb (-0.000971)
- B 合并去 MD-S2 · cluster100 · flat_uniform (-0.016589)、full_var_lq (-0.003179)、latent_greedy (-0.011990)、lse_straddle (-0.037579)、online_rank_rss (-0.012580)、online_rss_gate (-0.022036)、prob_ucb (-0.004982)
- B 确认去 MD-S2 · aurc · full_var_lq (-0.000090)、online_rank_rss (-0.002778)
- B 确认去 MD-S2 · r100 · online_rank_rss (-0.000372)、prob_ucb (-0.000131)
- B 确认去 MD-S2 · cluster100 · flat_uniform (-0.026166)、full_var_lq (-0.004769)、latent_greedy (-0.017985)、lse_straddle (-0.032970)、no_offline_rss (-0.019116)、online_rank_rss (-0.015771)、online_rss_gate (-0.030277)、prob_ucb (-0.011320)
- A 饱和 · aurc · full_var_lq (-0.000152)、latent_greedy (-0.000245)、online_rank_rss (-0.000332)、online_rss_gate (-0.000361)、prob_ucb (-0.000425)
- A 饱和 · r100 · flat_uniform (-0.000121)、full_var_lq (-0.000081)、latent_greedy (-0.000146)、online_rank_rss (-0.000150)、online_rss_gate (-0.000206)、prob_ucb (-0.000338)
- A 饱和 · cluster100 · flat_uniform (-0.009371)、online_rank_rss (-0.005916)、online_rss_gate (-0.003295)、prob_ucb (-0.005372)
- 真实换权 · q90 · flat_uniform (+5.777778)、latent_greedy (+0.583333)
- 真实换权 · new100 · flat_uniform (-0.166667)
- 换权且有新增 · q90 · flat_uniform (+7.453704)、latent_greedy (+1.194444)
- 换权且有新增 · new100 · flat_uniform (-0.055556)

## 机理读数

绝对裕度门控只加 0.1 倍 RSS 条件高斯对数似然。两纯目标分支分别在冻结特征及原始特征上用已付费裕度做单通道条件预测。秩门控对目标与逐次预测分别取当前前缀中秩和正态分位。首步无附加似然，方差用一份单位方差与此前有效秩残差平方的均值。两者的碰撞后验和参数优化均未读取裕度。

机理数据见 mechanism_diagnostics.json。以同种子冻结轨迹上二值对数似然最高和最低的历史源作为事后参照，记录最差减最佳的似然差和 RSS 引起的单步权重变化。前 20 次信息增益比较同一批具体场景，后续包含选例路径差异。完整方差在历史错配下的配对差另见 mismatch.md。

|低碰撞率层|配对数|共同前缀累计对数损失下降|联合离线留出 NLL|纯碰撞离线留出 NLL|
|---|---:|---:|---:|---:|
|101≤M<200|75|+0.209600|0.100755|0.111406|
|51≤M≤100|90|+0.209674|0.143041|0.153645|
|M≤50|20|-0.039457|0.118346|0.120644|

## 配对口径

差值为左臂减右臂，箭头给出优劣方向。召回率、AURC 与效率按比例报告。先在任务内平均配对种子，再在功能场景内平均换权轮次，最后按功能场景和 ADS 逐层等权。95% 区间由 ADS 整块配对重抽样 10,000 次取得，种子 202。胜平负按任务，容差 1e-12。无共同观测的单元省略，最差差值及所有受损任务保存在配套 JSON 中。各层均为描述性分析，少块区间尤其不稳定，DT 使用 DQN 示范。只计登记压力分布下的碰撞用例。

沿用主协议分层，A 未饱和为 M < 200，低碰撞率合并再纳入 B 全部任务。逻辑场景保持不变，历史档案与待测具体场景（测试用例）互斥。R_UU 和簇覆盖均固定主协议评估掩码，1.5ρ 单链接，至少两个碰撞用例成簇。无历史支撑外碰撞、无簇或零碰撞时相应比例未定义。Oracle 分母使用同窗 min(t,M)/M 均值。Top20 按命中数。

自动驾驶文献方法为 Huang-BO-RF、ATSLG，通用方法移植为 HyperBO、RGPE-Mean，严格无历史和 GP50 为工程对照。其余干预为本文消融或历史子集变更。

- MD-S1 · 先导 · ramp_arrival_strata · cbf_qp, ccppo_round, di_drive_macro_dqn, md_ppo_hist
- MD-S2 · 确认 · two_vehicle_unsignalized_intersection · cbf_qp, ccppo_round, cl_inter, di_drive_macro_dqn, frenet_lattice, md_ppo_hist
- MD-S3 · 确认 · two_vehicle_t_junction_merge · cbf_qp, ccppo_round, di_drive_macro_dqn, md_ppo_hist
- MD-S4 · 确认 · two_vehicle_unprotected_left_turn · cbf_qp, ccppo_round, cl_inter, di_drive_macro_dqn, frenet_lattice, md_ppo_hist

## 回放成本

冻结摘要 `05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a`。新增物理执行 0，最大复算误差 7.82e-14。i9-14900K，CPU 每槽单线程。各批工作槽数及墙钟分别为 10 槽 2037.35 秒、16 槽 3695.94 秒。查询与等效仿真为合计，其余秒数为单轨迹均值，内存为进程峰值。墙钟含揭示等待，原生执行秒数取封存记录。并发耗时不用于受控加速比。

|方法|轨迹|查询|等效仿真 s|原生执行 s|适配 s|选例 s|墙钟 s|主存 MiB|显存 MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|no_offline_rss|340|66000|305619.100|472.994|5.461|15.268|21.047|721.816|0.000|
|online_rss_gate|340|66000|305344.000|471.606|6.514|15.554|22.431|763.270|0.000|
|online_rank_rss|340|66000|303948.500|465.995|6.655|15.601|22.620|766.039|0.000|
|flat_uniform|358|80191|369629.500|459.634|17.853|22.937|41.135|1624.320|0.000|
|latent_greedy|358|80095|368111.800|461.308|17.544|22.708|40.603|1644.238|0.000|
|full_var_lq|340|66000|304152.800|473.033|5.809|15.702|21.829|768.844|0.000|
|prob_ucb|340|66000|303577.300|475.850|5.682|19.367|25.369|769.598|0.000|
|lse_straddle|100|18000|125730.000|103.241|2.596|4.383|7.180|626.738|0.000|

## A

至多一簇的任务 0 项。

|指标|左臂|右臂|任务/配对/ADS|左均值|右均值|差值|95% 区间|胜/平/负|最差任务与差值|
|---|---|---|---|---:|---:|---:|---|---|---|
|AURC ↑|本文方法|flat_uniform|48/240/12|0.283464|0.283305|+0.000159|[-0.000811, +0.000854]|23/15/10|target_beam/cut_out_rear_gap -0.016631|
|AURC ↑|本文方法|full_var_lq|48/240/12|0.283464|0.282359|+0.001105|[-0.000243, +0.003595]|17/18/13|target_nonlinear_trajectory/cut_out_rear_gap -0.002784|
|AURC ↑|本文方法|latent_greedy|48/240/12|0.283464|0.281981|+0.001483|[+0.000107, +0.003598]|14/17/17|target_beam/cut_in_onset -0.003404|
|AURC ↑|本文方法|no_offline_rss|48/240/12|0.283464|0.281198|+0.002266|[-0.000978, +0.005675]|24/13/11|target_beam/cut_out_rear_gap -0.039788|
|AURC ↑|本文方法|online_rank_rss|48/240/12|0.283464|0.286103|-0.002639|[-0.008045, +0.000376]|17/16/15|target_beam/cut_out_rear_gap -0.123439|
|AURC ↑|本文方法|online_rss_gate|48/240/12|0.283464|0.284411|-0.000947|[-0.004331, +0.001554]|18/14/16|target_beam/cut_out_rear_gap -0.065485|
|AURC ↑|本文方法|prob_ucb|48/240/12|0.283464|0.282642|+0.000822|[-0.001398, +0.003854]|21/14/13|target_linear_mpc/cut_out_rear_gap -0.019138|
|R(100) ↑|本文方法|flat_uniform|48/240/12|0.264429|0.264475|-0.000046|[-0.001002, +0.001087]|10/31/7|target_beam/cut_out_rear_gap -0.012698|
|R(100) ↑|本文方法|full_var_lq|48/240/12|0.264429|0.263520|+0.000909|[-0.000694, +0.003520]|5/35/8|target_idm_mobil/cut_out_rear_gap -0.009677|
|R(100) ↑|本文方法|latent_greedy|48/240/12|0.264429|0.262801|+0.001628|[-0.000134, +0.004226]|7/32/9|target_fvdm_lane/cut_out_rear_gap -0.004651|
|R(100) ↑|本文方法|no_offline_rss|48/240/12|0.264429|0.263597|+0.000833|[-0.002839, +0.004453]|14/27/7|target_beam/cut_out_rear_gap -0.050794|
|R(100) ↑|本文方法|online_rank_rss|48/240/12|0.264429|0.268116|-0.003687|[-0.010318, +0.000093]|6/30/12|target_beam/cut_out_rear_gap -0.152381|
|R(100) ↑|本文方法|online_rss_gate|48/240/12|0.264429|0.266618|-0.002189|[-0.006657, +0.000417]|7/31/10|target_beam/cut_out_rear_gap -0.101587|
|R(100) ↑|本文方法|prob_ucb|48/240/12|0.264429|0.263397|+0.001032|[-0.000861, +0.003939]|11/29/8|target_idm_mobil/cut_out_rear_gap -0.009677|
|R_UU(100) ↑|本文方法|flat_uniform|48/240/12|0.265228|0.267783|-0.002555|[-0.004937, -0.000284]|10/5/33|online_mc_ppo/cut_in_onset -0.045833|
|R_UU(100) ↑|本文方法|full_var_lq|48/240/12|0.265228|0.264986|+0.000242|[-0.001956, +0.003499]|12/10/26|target_idm_mobil/cut_out_rear_gap -0.017778|
|R_UU(100) ↑|本文方法|latent_greedy|48/240/12|0.265228|0.262116|+0.003112|[-0.000251, +0.007043]|31/5/12|target_ppo/cut_in_onset -0.018723|
|R_UU(100) ↑|本文方法|no_offline_rss|48/240/12|0.265228|0.231766|+0.033462|[+0.021978, +0.044788]|27/0/21|online_mc_ppo/cut_in_onset -0.050000|
|R_UU(100) ↑|本文方法|online_rank_rss|48/240/12|0.265228|0.268944|-0.003715|[-0.010385, +0.000403]|21/5/22|target_beam/cut_out_rear_gap -0.146667|
|R_UU(100) ↑|本文方法|online_rss_gate|48/240/12|0.265228|0.268379|-0.003151|[-0.008096, +0.000329]|18/2/28|target_beam/cut_out_rear_gap -0.113333|
|R_UU(100) ↑|本文方法|prob_ucb|48/240/12|0.265228|0.267451|-0.002223|[-0.004874, +0.001310]|17/3/28|target_idm_mobil/cut_out_rear_gap -0.026667|
|Cluster Recall@100 ↑|本文方法|flat_uniform|48/240/12|0.663285|0.695238|-0.031952|[-0.038340, -0.024792]|2/29/17|online_mc_ppo/cut_in_onset -0.126316|
|Cluster Recall@100 ↑|本文方法|full_var_lq|48/240/12|0.663285|0.648104|+0.015181|[+0.010296, +0.019952]|15/29/4|target_nonlinear_trajectory/cut_out_rear_gap -0.047619|
|Cluster Recall@100 ↑|本文方法|latent_greedy|48/240/12|0.663285|0.638100|+0.025186|[+0.018669, +0.032169]|23/23/2|target_ppo/cut_in_onset -0.031579|
|Cluster Recall@100 ↑|本文方法|no_offline_rss|48/240/12|0.663285|0.641107|+0.022179|[+0.005905, +0.039823]|22/13/13|online_mc_ppo/cut_in_onset -0.126316|
|Cluster Recall@100 ↑|本文方法|online_rank_rss|48/240/12|0.663285|0.685361|-0.022075|[-0.032459, -0.011850]|7/25/16|target_beam/cut_out_rear_gap -0.180000|
|Cluster Recall@100 ↑|本文方法|online_rss_gate|48/240/12|0.663285|0.680381|-0.017096|[-0.027741, -0.005206]|6/22/20|target_beam/cut_out_rear_gap -0.140000|
|Cluster Recall@100 ↑|本文方法|prob_ucb|48/240/12|0.663285|0.686649|-0.023364|[-0.033540, -0.012139]|5/25/18|target_beam/car_following_braking_onset -0.120000|
|Oracle 归一化效率 ↑|本文方法|flat_uniform|48/240/12|0.819553|0.818778|+0.000775|[-0.000620, +0.002027]|23/15/10|target_beam/cut_out_rear_gap -0.018070|
|Oracle 归一化效率 ↑|本文方法|full_var_lq|48/240/12|0.819553|0.818619|+0.000934|[-0.000703, +0.003704]|17/18/13|target_nonlinear_trajectory/cut_out_rear_gap -0.008969|
|Oracle 归一化效率 ↑|本文方法|latent_greedy|48/240/12|0.819553|0.818293|+0.001260|[-0.000526, +0.003608]|14/17/17|target_ppo/cut_in_onset -0.014148|
|Oracle 归一化效率 ↑|本文方法|no_offline_rss|48/240/12|0.819553|0.814997|+0.004556|[+0.000453, +0.008699]|24/13/11|target_beam/cut_out_rear_gap -0.043231|
|Oracle 归一化效率 ↑|本文方法|online_rank_rss|48/240/12|0.819553|0.822930|-0.003377|[-0.009434, +0.000349]|17/16/15|target_beam/cut_out_rear_gap -0.134119|
|Oracle 归一化效率 ↑|本文方法|online_rss_gate|48/240/12|0.819553|0.820994|-0.001441|[-0.005415, +0.001970]|18/14/16|target_beam/cut_out_rear_gap -0.071151|
|Oracle 归一化效率 ↑|本文方法|prob_ucb|48/240/12|0.819553|0.819364|+0.000189|[-0.002748, +0.003613]|21/14/13|target_linear_mpc/cut_out_rear_gap -0.026504|
|C(100) ↑|本文方法|flat_uniform|48/240/12|79.383333|79.370833|+0.012500|[-0.087500, +0.108333]|10/31/7|online_mc_ppo/cut_in_onset -2.200000|
|C(100) ↑|本文方法|full_var_lq|48/240/12|79.383333|79.362500|+0.020833|[-0.116667, +0.204167]|5/35/8|target_nonlinear_trajectory/cut_out_rear_gap -1.000000|
|C(100) ↑|本文方法|latent_greedy|48/240/12|79.383333|79.312500|+0.070833|[-0.091667, +0.258333]|7/32/9|target_nonlinear_trajectory/cut_out_rear_gap -1.600000|
|C(100) ↑|本文方法|no_offline_rss|48/240/12|79.383333|79.091667|+0.291667|[-0.087500, +0.683333]|14/27/7|online_mc_ppo/cut_in_onset -3.200000|
|C(100) ↑|本文方法|online_rank_rss|48/240/12|79.383333|79.637500|-0.254167|[-0.716667, +0.041667]|6/30/12|target_beam/cut_out_rear_gap -9.600000|
|C(100) ↑|本文方法|online_rss_gate|48/240/12|79.383333|79.575000|-0.191667|[-0.520833, +0.058333]|7/31/10|target_beam/cut_out_rear_gap -6.400000|
|C(100) ↑|本文方法|prob_ucb|48/240/12|79.383333|79.383333|-0.000000|[-0.245833, +0.245833]|11/29/8|social_attention_ddqn/cut_in_onset -2.600000|
|C ↑|本文方法|flat_uniform|48/240/12|162.220833|162.087500|+0.133333|[-0.262604, +0.470833]|12/30/6|target_beam/cut_out_rear_gap -5.600000|
|C ↑|本文方法|full_var_lq|48/240/12|162.220833|162.179167|+0.041667|[-0.133333, +0.279167]|4/36/8|target_nonlinear_trajectory/cut_out_rear_gap -2.000000|
|C ↑|本文方法|latent_greedy|48/240/12|162.220833|162.183333|+0.037500|[-0.200000, +0.287500]|7/31/10|target_ppo/cut_in_onset -3.000000|
|C ↑|本文方法|no_offline_rss|48/240/12|162.220833|161.866667|+0.354167|[-0.391667, +1.116667]|20/16/12|decision_transformer/cut_in_onset -9.800000|
|C ↑|本文方法|online_rank_rss|48/240/12|162.220833|162.616667|-0.395833|[-0.912500, +0.058333]|9/27/12|target_beam/cut_out_rear_gap -10.800000|
|C ↑|本文方法|online_rss_gate|48/240/12|162.220833|162.133333|+0.087500|[-0.358333, +0.612500]|11/28/9|target_beam/cut_out_rear_gap -5.200000|
|C ↑|本文方法|prob_ucb|48/240/12|162.220833|162.554167|-0.333333|[-0.929167, +0.216667]|14/22/12|target_linear_mpc/cut_out_rear_gap -9.400000|
|NLL ↓|本文方法|flat_uniform|48/240/12|0.245054|0.240704|+0.004350|[+0.003063, +0.005525]|8/0/40|continuous_sac/cut_in_onset +0.010479|
|NLL ↓|本文方法|full_var_lq|48/240/12|0.245054|0.245054|+0.000000|[+0.000000, +0.000000]|0/48/0|continuous_sac/car_following_braking_onset +0.000000|
|NLL ↓|本文方法|latent_greedy|48/240/12|0.245054|0.245054|+0.000000|[+0.000000, +0.000000]|0/48/0|continuous_sac/car_following_braking_onset +0.000000|
|NLL ↓|本文方法|no_offline_rss|48/240/12|0.245054|0.256156|-0.011102|[-0.014347, -0.008248]|42/0/6|social_attention_ddqn/cut_out_rear_gap +0.012617|
|NLL ↓|本文方法|online_rank_rss|48/240/12|0.245054|0.240260|+0.004794|[+0.003083, +0.006572]|8/0/40|target_fvdm_lane/cut_out_rear_gap +0.025310|
|NLL ↓|本文方法|online_rss_gate|48/240/12|0.245054|0.245660|-0.000605|[-0.009780, +0.006921]|15/0/33|target_fvdm_lane/cut_in_onset +0.033915|
|NLL ↓|本文方法|prob_ucb|48/240/12|0.245054|0.245054|+0.000000|[+0.000000, +0.000000]|0/48/0|continuous_sac/car_following_braking_onset +0.000000|
|Brier ↓|本文方法|flat_uniform|48/240/12|0.071510|0.070936|+0.000574|[+0.000294, +0.000843]|8/0/40|continuous_sac/cut_in_onset +0.004879|
|Brier ↓|本文方法|full_var_lq|48/240/12|0.071510|0.071510|+0.000000|[+0.000000, +0.000000]|0/48/0|continuous_sac/car_following_braking_onset +0.000000|
|Brier ↓|本文方法|latent_greedy|48/240/12|0.071510|0.071510|+0.000000|[+0.000000, +0.000000]|0/48/0|continuous_sac/car_following_braking_onset +0.000000|
|Brier ↓|本文方法|no_offline_rss|48/240/12|0.071510|0.074121|-0.002611|[-0.003954, -0.001465]|38/0/10|social_attention_ddqn/cut_out_rear_gap +0.005567|
|Brier ↓|本文方法|online_rank_rss|48/240/12|0.071510|0.070424|+0.001087|[+0.000661, +0.001587]|10/0/38|target_fvdm_lane/cut_out_rear_gap +0.007292|
|Brier ↓|本文方法|online_rss_gate|48/240/12|0.071510|0.071846|-0.000336|[-0.003776, +0.002136]|15/0/33|target_fvdm_lane/cut_in_onset +0.012492|
|Brier ↓|本文方法|prob_ucb|48/240/12|0.071510|0.071510|+0.000000|[+0.000000, +0.000000]|0/48/0|continuous_sac/car_following_braking_onset +0.000000|
|Top20 ↑|本文方法|flat_uniform|48/240/12|18.204167|18.166667|+0.037500|[-0.062500, +0.158333]|9/35/4|online_mc_ppo/cut_in_onset -1.200000|
|Top20 ↑|本文方法|full_var_lq|48/240/12|18.204167|18.204167|+0.000000|[+0.000000, +0.000000]|0/48/0|continuous_sac/car_following_braking_onset +0.000000|
|Top20 ↑|本文方法|latent_greedy|48/240/12|18.204167|18.204167|+0.000000|[+0.000000, +0.000000]|0/48/0|continuous_sac/car_following_braking_onset +0.000000|
|Top20 ↑|本文方法|no_offline_rss|48/240/12|18.204167|17.716667|+0.487500|[+0.024896, +1.058333]|13/28/7|social_attention_ddqn/cut_out_rear_gap -1.400000|
|Top20 ↑|本文方法|online_rank_rss|48/240/12|18.204167|18.200000|+0.004167|[-0.095833, +0.108333]|7/34/7|target_fvdm_lane/cut_out_rear_gap -1.200000|
|Top20 ↑|本文方法|online_rss_gate|48/240/12|18.204167|18.241667|-0.037500|[-0.137500, +0.070833]|8/29/11|social_attention_ddqn/cut_in_onset -1.400000|
|Top20 ↑|本文方法|prob_ucb|48/240/12|18.204167|18.204167|+0.000000|[+0.000000, +0.000000]|0/48/0|continuous_sac/car_following_braking_onset +0.000000|


## A 未饱和

至多一簇的任务 0 项。

|指标|左臂|右臂|任务/配对/ADS|左均值|右均值|差值|95% 区间|胜/平/负|最差任务与差值|
|---|---|---|---|---:|---:|---:|---|---|---|
|AURC ↑|本文方法|flat_uniform|17/85/9|0.510883|0.511103|-0.000220|[-0.002452, +0.001223]|12/0/5|target_beam/cut_out_rear_gap -0.016631|
|AURC ↑|本文方法|full_var_lq|17/85/9|0.510883|0.507686|+0.003197|[-0.000370, +0.009904]|13/1/3|target_idm_mobil/cut_out_rear_gap -0.002688|
|AURC ↑|本文方法|latent_greedy|17/85/9|0.510883|0.506939|+0.003943|[+0.000517, +0.009830]|9/2/6|target_linear_mpc/cut_in_onset -0.000157|
|AURC ↑|本文方法|no_offline_rss|17/85/9|0.510883|0.506953|+0.003929|[-0.003560, +0.011518]|13/0/4|target_beam/cut_out_rear_gap -0.039788|
|AURC ↑|本文方法|online_rank_rss|17/85/9|0.510883|0.517377|-0.006495|[-0.020529, +0.000920]|11/0/6|target_beam/cut_out_rear_gap -0.123439|
|AURC ↑|本文方法|online_rss_gate|17/85/9|0.510883|0.513166|-0.002284|[-0.010601, +0.003222]|11/0/6|target_beam/cut_out_rear_gap -0.065485|
|AURC ↑|本文方法|prob_ucb|17/85/9|0.510883|0.507883|+0.003000|[-0.002272, +0.010970]|11/0/6|target_linear_mpc/cut_out_rear_gap -0.019138|
|R(100) ↑|本文方法|flat_uniform|17/85/9|0.478225|0.477944|+0.000281|[-0.002116, +0.003152]|3/10/4|target_beam/cut_out_rear_gap -0.012698|
|R(100) ↑|本文方法|full_var_lq|17/85/9|0.478225|0.475621|+0.002604|[-0.001609, +0.009472]|3/11/3|target_idm_mobil/cut_out_rear_gap -0.009677|
|R(100) ↑|本文方法|latent_greedy|17/85/9|0.478225|0.473798|+0.004427|[+0.000169, +0.011157]|4/10/3|target_uct/cut_out_rear_gap -0.004301|
|R(100) ↑|本文方法|no_offline_rss|17/85/9|0.478225|0.477963|+0.000262|[-0.007731, +0.007283]|4/9/4|target_beam/cut_out_rear_gap -0.050794|
|R(100) ↑|本文方法|online_rank_rss|17/85/9|0.478225|0.487639|-0.009413|[-0.026663, +0.000103]|2/10/5|target_beam/cut_out_rear_gap -0.152381|
|R(100) ↑|本文方法|online_rss_gate|17/85/9|0.478225|0.483802|-0.005577|[-0.017272, +0.000850]|2/13/2|target_beam/cut_out_rear_gap -0.101587|
|R(100) ↑|本文方法|prob_ucb|17/85/9|0.478225|0.474860|+0.003365|[-0.001189, +0.010794]|5/11/1|target_idm_mobil/cut_out_rear_gap -0.009677|
|R_UU(100) ↑|本文方法|flat_uniform|17/85/9|0.476041|0.481015|-0.004974|[-0.008292, -0.001058]|3/2/12|target_beam/cut_out_rear_gap -0.013333|
|R_UU(100) ↑|本文方法|full_var_lq|17/85/9|0.476041|0.474927|+0.001114|[-0.004437, +0.009565]|2/4/11|target_idm_mobil/cut_out_rear_gap -0.017778|
|R_UU(100) ↑|本文方法|latent_greedy|17/85/9|0.476041|0.469264|+0.006778|[-0.000064, +0.015919]|13/1/3|decision_transformer/cut_in_onset -0.017500|
|R_UU(100) ↑|本文方法|no_offline_rss|17/85/9|0.476041|0.371030|+0.105012|[+0.078715, +0.129141]|13/0/4|target_beam/cut_out_rear_gap -0.033333|
|R_UU(100) ↑|本文方法|online_rank_rss|17/85/9|0.476041|0.487739|-0.011698|[-0.029043, -0.001348]|4/2/11|target_beam/cut_out_rear_gap -0.146667|
|R_UU(100) ↑|本文方法|online_rss_gate|17/85/9|0.476041|0.487631|-0.011590|[-0.023190, -0.004436]|3/1/13|target_beam/cut_out_rear_gap -0.113333|
|R_UU(100) ↑|本文方法|prob_ucb|17/85/9|0.476041|0.479275|-0.003234|[-0.009372, +0.005983]|2/2/13|target_idm_mobil/cut_out_rear_gap -0.026667|
|Cluster Recall@100 ↑|本文方法|flat_uniform|17/85/9|0.774218|0.855017|-0.080799|[-0.101786, -0.059375]|2/4/11|target_beam/car_following_braking_onset -0.120000|
|Cluster Recall@100 ↑|本文方法|full_var_lq|17/85/9|0.774218|0.721740|+0.052478|[+0.036122, +0.068148]|12/4/1|target_linear_mpc/cut_out_rear_gap -0.018182|
|Cluster Recall@100 ↑|本文方法|latent_greedy|17/85/9|0.774218|0.717302|+0.056916|[+0.040092, +0.071796]|13/3/1|decision_transformer/cut_in_onset -0.016667|
|Cluster Recall@100 ↑|本文方法|no_offline_rss|17/85/9|0.774218|0.719438|+0.054780|[+0.027473, +0.079007]|13/0/4|decision_transformer/cut_in_onset -0.116667|
|Cluster Recall@100 ↑|本文方法|online_rank_rss|17/85/9|0.774218|0.822520|-0.048302|[-0.086049, -0.008796]|4/4/9|target_beam/cut_out_rear_gap -0.180000|
|Cluster Recall@100 ↑|本文方法|online_rss_gate|17/85/9|0.774218|0.832445|-0.058227|[-0.083333, -0.032536]|1/6/10|target_beam/cut_out_rear_gap -0.140000|
|Cluster Recall@100 ↑|本文方法|prob_ucb|17/85/9|0.774218|0.844461|-0.070243|[-0.097778, -0.041601]|3/4/10|target_beam/car_following_braking_onset -0.120000|
|Oracle 归一化效率 ↑|本文方法|flat_uniform|17/85/9|0.760968|0.761080|-0.000112|[-0.002579, +0.001506]|12/0/5|target_beam/cut_out_rear_gap -0.018070|
|Oracle 归一化效率 ↑|本文方法|full_var_lq|17/85/9|0.760968|0.757487|+0.003482|[-0.000384, +0.010766]|13/1/3|target_idm_mobil/cut_out_rear_gap -0.002913|
|Oracle 归一化效率 ↑|本文方法|latent_greedy|17/85/9|0.760968|0.756535|+0.004433|[+0.000587, +0.010832]|9/2/6|target_linear_mpc/cut_in_onset -0.000226|
|Oracle 归一化效率 ↑|本文方法|no_offline_rss|17/85/9|0.760968|0.756052|+0.004916|[-0.003432, +0.013229]|13/0/4|target_beam/cut_out_rear_gap -0.043231|
|Oracle 归一化效率 ↑|本文方法|online_rank_rss|17/85/9|0.760968|0.767919|-0.006951|[-0.022286, +0.001259]|11/0/6|target_beam/cut_out_rear_gap -0.134119|
|Oracle 归一化效率 ↑|本文方法|online_rss_gate|17/85/9|0.760968|0.763101|-0.002132|[-0.011467, +0.004443]|11/0/6|target_beam/cut_out_rear_gap -0.071151|
|Oracle 归一化效率 ↑|本文方法|prob_ucb|17/85/9|0.760968|0.757814|+0.003154|[-0.002853, +0.012025]|11/0/6|target_linear_mpc/cut_out_rear_gap -0.026504|
|C(100) ↑|本文方法|flat_uniform|17/85/9|70.600000|70.585185|+0.014815|[-0.133333, +0.192593]|3/10/4|target_beam/cut_out_rear_gap -0.800000|
|C(100) ↑|本文方法|full_var_lq|17/85/9|70.600000|70.440741|+0.159259|[-0.118519, +0.592685]|3/11/3|target_linear_mpc/cut_out_rear_gap -0.600000|
|C(100) ↑|本文方法|latent_greedy|17/85/9|70.600000|70.314815|+0.285185|[+0.000000, +0.714815]|4/10/3|decision_transformer/cut_in_onset -0.400000|
|C(100) ↑|本文方法|no_offline_rss|17/85/9|70.600000|70.607407|-0.007407|[-0.570370, +0.496296]|4/9/4|target_beam/cut_out_rear_gap -3.200000|
|C(100) ↑|本文方法|online_rank_rss|17/85/9|70.600000|71.192593|-0.592593|[-1.688889, +0.051852]|2/10/5|target_beam/cut_out_rear_gap -9.600000|
|C(100) ↑|本文方法|online_rss_gate|17/85/9|70.600000|70.918519|-0.318519|[-1.081481, +0.133333]|2/13/2|target_beam/cut_out_rear_gap -6.400000|
|C(100) ↑|本文方法|prob_ucb|17/85/9|70.600000|70.366667|+0.233333|[-0.055556, +0.700000]|5/11/1|target_idm_mobil/cut_out_rear_gap -0.600000|
|C ↑|本文方法|flat_uniform|17/85/9|138.570370|138.637037|-0.066667|[-0.822222, +0.437037]|5/10/2|target_beam/cut_out_rear_gap -5.600000|
|C ↑|本文方法|full_var_lq|17/85/9|138.570370|138.274074|+0.296296|[-0.044444, +0.896296]|2/13/2|decision_transformer/cut_in_onset -0.400000|
|C ↑|本文方法|latent_greedy|17/85/9|138.570370|138.192593|+0.377778|[-0.059259, +1.000000]|4/10/3|target_dqn/car_following_braking_onset -0.200000|
|C ↑|本文方法|no_offline_rss|17/85/9|138.570370|138.670370|-0.100000|[-1.429630, +1.081481]|10/1/6|decision_transformer/cut_in_onset -9.800000|
|C ↑|本文方法|online_rank_rss|17/85/9|138.570370|139.022222|-0.451852|[-1.800000, +0.400000]|4/10/3|target_beam/cut_out_rear_gap -10.800000|
|C ↑|本文方法|online_rss_gate|17/85/9|138.570370|138.392593|+0.177778|[-0.740741, +1.118519]|4/11/2|target_beam/cut_out_rear_gap -5.200000|
|C ↑|本文方法|prob_ucb|17/85/9|138.570370|138.862963|-0.292593|[-1.518519, +0.933426]|5/5/7|target_linear_mpc/cut_out_rear_gap -9.400000|
|NLL ↓|本文方法|flat_uniform|17/85/9|0.088968|0.081446|+0.007523|[+0.007177, +0.007867]|0/0/17|target_uct/cut_in_onset +0.008454|
|NLL ↓|本文方法|full_var_lq|17/85/9|0.088968|0.088968|+0.000000|[+0.000000, +0.000000]|0/17/0|continuous_sac/car_following_braking_onset +0.000000|
|NLL ↓|本文方法|latent_greedy|17/85/9|0.088968|0.088968|+0.000000|[+0.000000, +0.000000]|0/17/0|continuous_sac/car_following_braking_onset +0.000000|
|NLL ↓|本文方法|no_offline_rss|17/85/9|0.088968|0.100803|-0.011835|[-0.014559, -0.009633]|16/0/1|target_uct/cut_out_rear_gap +0.000202|
|NLL ↓|本文方法|online_rank_rss|17/85/9|0.088968|0.082889|+0.006079|[+0.005281, +0.007128]|0/0/17|target_idm_mobil/cut_out_rear_gap +0.013723|
|NLL ↓|本文方法|online_rss_gate|17/85/9|0.088968|0.084749|+0.004219|[-0.002800, +0.008634]|3/0/14|target_uct/cut_in_onset +0.017413|
|NLL ↓|本文方法|prob_ucb|17/85/9|0.088968|0.088968|+0.000000|[+0.000000, +0.000000]|0/17/0|continuous_sac/car_following_braking_onset +0.000000|
|Brier ↓|本文方法|flat_uniform|17/85/9|0.018768|0.017873|+0.000896|[+0.000777, +0.001010]|1/0/16|decision_transformer/cut_out_rear_gap +0.001468|
|Brier ↓|本文方法|full_var_lq|17/85/9|0.018768|0.018768|+0.000000|[+0.000000, +0.000000]|0/17/0|continuous_sac/car_following_braking_onset +0.000000|
|Brier ↓|本文方法|latent_greedy|17/85/9|0.018768|0.018768|+0.000000|[+0.000000, +0.000000]|0/17/0|continuous_sac/car_following_braking_onset +0.000000|
|Brier ↓|本文方法|no_offline_rss|17/85/9|0.018768|0.020555|-0.001787|[-0.002802, -0.000978]|15/0/2|target_uct/car_following_braking_onset +0.000511|
|Brier ↓|本文方法|online_rank_rss|17/85/9|0.018768|0.017923|+0.000845|[+0.000732, +0.000980]|1/0/16|target_linear_mpc/cut_in_onset +0.003015|
|Brier ↓|本文方法|online_rss_gate|17/85/9|0.018768|0.018154|+0.000615|[-0.000656, +0.001431]|4/0/13|target_uct/cut_in_onset +0.005092|
|Brier ↓|本文方法|prob_ucb|17/85/9|0.018768|0.018768|+0.000000|[+0.000000, +0.000000]|0/17/0|continuous_sac/car_following_braking_onset +0.000000|
|Top20 ↑|本文方法|flat_uniform|17/85/9|17.788889|17.796296|-0.007407|[-0.074074, +0.059259]|3/12/2|target_linear_mpc/cut_out_rear_gap -0.800000|
|Top20 ↑|本文方法|full_var_lq|17/85/9|17.788889|17.788889|+0.000000|[+0.000000, +0.000000]|0/17/0|continuous_sac/car_following_braking_onset +0.000000|
|Top20 ↑|本文方法|latent_greedy|17/85/9|17.788889|17.788889|+0.000000|[+0.000000, +0.000000]|0/17/0|continuous_sac/car_following_braking_onset +0.000000|
|Top20 ↑|本文方法|no_offline_rss|17/85/9|17.788889|16.929630|+0.859259|[-0.114815, +2.155556]|4/10/3|target_beam/cut_out_rear_gap -1.000000|
|Top20 ↑|本文方法|online_rank_rss|17/85/9|17.788889|17.711111|+0.077778|[-0.029630, +0.188889]|5/11/1|target_uct/cut_out_rear_gap -0.600000|
|Top20 ↑|本文方法|online_rss_gate|17/85/9|17.788889|17.766667|+0.022222|[-0.122222, +0.181481]|4/9/4|target_uct/cut_out_rear_gap -0.600000|
|Top20 ↑|本文方法|prob_ucb|17/85/9|17.788889|17.788889|+0.000000|[+0.000000, +0.000000]|0/17/0|continuous_sac/car_following_braking_onset +0.000000|


## 低碰撞率合并

至多一簇的任务 0 项。

|指标|左臂|右臂|任务/配对/ADS|左均值|右均值|差值|95% 区间|胜/平/负|最差任务与差值|
|---|---|---|---|---:|---:|---:|---|---|---|
|AURC ↑|本文方法|flat_uniform|37/185/15|0.581980|0.581333|+0.000647|[-0.000968, +0.002023]|25/0/12|target_beam/cut_out_rear_gap -0.016631|
|AURC ↑|本文方法|full_var_lq|37/185/15|0.581980|0.580011|+0.001969|[-0.000412, +0.006148]|23/1/13|md_ppo_hist/ramp_arrival_strata -0.007386|
|AURC ↑|本文方法|latent_greedy|37/185/15|0.581980|0.577589|+0.004392|[+0.001433, +0.008317]|23/2/12|md_ppo_hist/two_vehicle_t_junction_merge -0.009312|
|AURC ↑|本文方法|lse_straddle|20/100/6|0.688627|0.487597|+0.201030|[+0.165482, +0.243600]|20/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.022768|
|AURC ↑|本文方法|no_offline_rss|37/185/15|0.581980|0.569073|+0.012907|[+0.003249, +0.023551]|29/0/8|target_beam/cut_out_rear_gap -0.039788|
|AURC ↑|本文方法|online_rank_rss|37/185/15|0.581980|0.586675|-0.004695|[-0.013631, +0.000605]|18/0/19|target_beam/cut_out_rear_gap -0.123439|
|AURC ↑|本文方法|online_rss_gate|37/185/15|0.581980|0.582300|-0.000319|[-0.007023, +0.005739]|20/0/17|target_beam/cut_out_rear_gap -0.065485|
|AURC ↑|本文方法|prob_ucb|37/185/15|0.581980|0.579981|+0.001999|[-0.001751, +0.007220]|21/0/16|target_linear_mpc/cut_out_rear_gap -0.019138|
|R(100) ↑|本文方法|flat_uniform|37/185/15|0.603636|0.602751|+0.000885|[-0.001470, +0.003511]|11/16/10|ccppo_round/two_vehicle_unprotected_left_turn -0.023810|
|R(100) ↑|本文方法|full_var_lq|37/185/15|0.603636|0.601354|+0.002282|[-0.000639, +0.006759]|8/21/8|cbf_qp/ramp_arrival_strata -0.009877|
|R(100) ↑|本文方法|latent_greedy|37/185/15|0.603636|0.596731|+0.006905|[+0.003095, +0.011572]|16/14/7|md_ppo_hist/two_vehicle_t_junction_merge -0.026087|
|R(100) ↑|本文方法|lse_straddle|20/100/6|0.791752|0.529646|+0.262107|[+0.217612, +0.301301]|20/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.028571|
|R(100) ↑|本文方法|no_offline_rss|37/185/15|0.603636|0.592699|+0.010937|[-0.003217, +0.026958]|15/12/10|frenet_lattice/two_vehicle_unsignalized_intersection -0.075556|
|R(100) ↑|本文方法|online_rank_rss|37/185/15|0.603636|0.609459|-0.005823|[-0.016641, +0.000600]|9/14/14|target_beam/cut_out_rear_gap -0.152381|
|R(100) ↑|本文方法|online_rss_gate|37/185/15|0.603636|0.604990|-0.001354|[-0.010102, +0.005383]|13/16/8|target_beam/cut_out_rear_gap -0.101587|
|R(100) ↑|本文方法|prob_ucb|37/185/15|0.603636|0.602060|+0.001576|[-0.002077, +0.006625]|11/18/8|ccppo_round/two_vehicle_unprotected_left_turn -0.033333|
|R_UU(100) ↑|本文方法|flat_uniform|37/185/15|0.602386|0.604445|-0.002059|[-0.006114, +0.003032]|9/11/17|ccppo_round/two_vehicle_unprotected_left_turn -0.025806|
|R_UU(100) ↑|本文方法|full_var_lq|37/185/15|0.602386|0.601261|+0.001125|[-0.003090, +0.006677]|8/12/17|cbf_qp/ramp_arrival_strata -0.020408|
|R_UU(100) ↑|本文方法|latent_greedy|37/185/15|0.602386|0.593923|+0.008462|[+0.003133, +0.014902]|23/5/9|cbf_qp/ramp_arrival_strata -0.028571|
|R_UU(100) ↑|本文方法|lse_straddle|20/100/6|0.791903|0.538468|+0.253435|[+0.208194, +0.293927]|20/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.032258|
|R_UU(100) ↑|本文方法|no_offline_rss|37/185/15|0.602386|0.527924|+0.074462|[+0.046383, +0.101107]|22/5/10|frenet_lattice/two_vehicle_unsignalized_intersection -0.071429|
|R_UU(100) ↑|本文方法|online_rank_rss|37/185/15|0.602386|0.611008|-0.008622|[-0.019655, -0.001218]|9/5/23|target_beam/cut_out_rear_gap -0.146667|
|R_UU(100) ↑|本文方法|online_rss_gate|37/185/15|0.602386|0.606802|-0.004417|[-0.013890, +0.003923]|12/6/19|target_beam/cut_out_rear_gap -0.113333|
|R_UU(100) ↑|本文方法|prob_ucb|37/185/15|0.602386|0.606391|-0.004005|[-0.008283, +0.001762]|8/6/23|ccppo_round/two_vehicle_unprotected_left_turn -0.051613|
|Cluster Recall@100 ↑|本文方法|flat_uniform|37/185/15|0.811395|0.865411|-0.054016|[-0.075981, -0.032812]|3/18/16|ccppo_round/two_vehicle_unprotected_left_turn -0.133333|
|Cluster Recall@100 ↑|本文方法|full_var_lq|37/185/15|0.811395|0.780559|+0.030836|[+0.014249, +0.047790]|14/19/4|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Cluster Recall@100 ↑|本文方法|latent_greedy|37/185/15|0.811395|0.774959|+0.036436|[+0.019905, +0.052928]|17/14/6|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Cluster Recall@100 ↑|本文方法|lse_straddle|20/100/6|0.867160|0.903828|-0.036667|[-0.107808, +0.037248]|4/6/10|md_ppo_hist/two_vehicle_unsignalized_intersection -0.342857|
|Cluster Recall@100 ↑|本文方法|no_offline_rss|37/185/15|0.811395|0.777895|+0.033500|[+0.006961, +0.058288]|18/6/13|frenet_lattice/two_vehicle_unsignalized_intersection -0.166667|
|Cluster Recall@100 ↑|本文方法|online_rank_rss|37/185/15|0.811395|0.844097|-0.032702|[-0.059969, -0.007363]|6/13/18|target_beam/cut_out_rear_gap -0.180000|
|Cluster Recall@100 ↑|本文方法|online_rss_gate|37/185/15|0.811395|0.843857|-0.032462|[-0.056110, -0.008946]|5/14/18|target_beam/cut_out_rear_gap -0.140000|
|Cluster Recall@100 ↑|本文方法|prob_ucb|37/185/15|0.811395|0.854489|-0.043094|[-0.068056, -0.019417]|8/13/16|target_beam/car_following_braking_onset -0.120000|
|Oracle 归一化效率 ↑|本文方法|flat_uniform|37/185/15|0.768239|0.767460|+0.000779|[-0.000971, +0.002255]|25/0/12|target_beam/cut_out_rear_gap -0.018070|
|Oracle 归一化效率 ↑|本文方法|full_var_lq|37/185/15|0.768239|0.766086|+0.002153|[-0.000445, +0.006699]|23/1/13|md_ppo_hist/ramp_arrival_strata -0.007922|
|Oracle 归一化效率 ↑|本文方法|latent_greedy|37/185/15|0.768239|0.763263|+0.004976|[+0.001758, +0.009225]|23/2/12|md_ppo_hist/two_vehicle_t_junction_merge -0.010422|
|Oracle 归一化效率 ↑|本文方法|lse_straddle|20/100/6|0.779146|0.550725|+0.228420|[+0.196321, +0.268321]|20/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.023578|
|Oracle 归一化效率 ↑|本文方法|no_offline_rss|37/185/15|0.768239|0.753302|+0.014937|[+0.004101, +0.026975]|29/0/8|target_beam/cut_out_rear_gap -0.043231|
|Oracle 归一化效率 ↑|本文方法|online_rank_rss|37/185/15|0.768239|0.773251|-0.005012|[-0.014747, +0.000774]|18/0/19|target_beam/cut_out_rear_gap -0.134119|
|Oracle 归一化效率 ↑|本文方法|online_rss_gate|37/185/15|0.768239|0.768169|+0.000070|[-0.007312, +0.006870]|20/0/17|target_beam/cut_out_rear_gap -0.071151|
|Oracle 归一化效率 ↑|本文方法|prob_ucb|37/185/15|0.768239|0.766087|+0.002152|[-0.002059, +0.007812]|21/0/16|target_linear_mpc/cut_out_rear_gap -0.026504|
|C(100) ↑|本文方法|flat_uniform|37/185/15|64.206667|64.147778|+0.058889|[-0.080000, +0.215583]|11/16/10|ccppo_round/two_vehicle_unprotected_left_turn -1.000000|
|C(100) ↑|本文方法|full_var_lq|37/185/15|64.206667|64.067778|+0.138889|[-0.050000, +0.423333]|8/21/8|cbf_qp/ramp_arrival_strata -0.800000|
|C(100) ↑|本文方法|latent_greedy|37/185/15|64.206667|63.742222|+0.464444|[+0.197778, +0.774444]|16/14/7|md_ppo_hist/two_vehicle_t_junction_merge -1.800000|
|C(100) ↑|本文方法|lse_straddle|20/100/6|54.616667|36.241667|+18.375000|[+16.500000, +20.741667]|20/0/0|ccppo_round/two_vehicle_unprotected_left_turn +1.200000|
|C(100) ↑|本文方法|no_offline_rss|37/185/15|64.206667|63.394444|+0.812222|[-0.133333, +1.962250]|15/12/10|frenet_lattice/two_vehicle_unsignalized_intersection -3.400000|
|C(100) ↑|本文方法|online_rank_rss|37/185/15|64.206667|64.572222|-0.365556|[-1.053361, +0.054444]|9/14/14|target_beam/cut_out_rear_gap -9.600000|
|C(100) ↑|本文方法|online_rss_gate|37/185/15|64.206667|64.171111|+0.035556|[-0.580000, +0.583361]|13/16/8|target_beam/cut_out_rear_gap -6.400000|
|C(100) ↑|本文方法|prob_ucb|37/185/15|64.206667|64.060000|+0.146667|[-0.090000, +0.463333]|11/18/8|ccppo_round/two_vehicle_unprotected_left_turn -1.400000|
|C ↑|本文方法|flat_uniform|37/185/15|110.908889|110.935556|-0.026667|[-0.485583, +0.284444]|8/26/3|target_beam/cut_out_rear_gap -5.600000|
|C ↑|本文方法|full_var_lq|37/185/15|110.908889|110.721111|+0.187778|[-0.014444, +0.547778]|5/30/2|decision_transformer/cut_in_onset -0.400000|
|C ↑|本文方法|latent_greedy|37/185/15|110.908889|110.622222|+0.286667|[-0.011111, +0.688889]|7/24/6|target_dqn/car_following_braking_onset -0.200000|
|C ↑|本文方法|lse_straddle|20/100/6|69.416667|56.191667|+13.225000|[+10.750000, +15.691667]|18/2/0|ccppo_round/two_vehicle_unprotected_left_turn +0.000000|
|C ↑|本文方法|no_offline_rss|37/185/15|110.908889|110.592222|+0.316667|[-0.633333, +1.160000]|17/12/8|decision_transformer/cut_in_onset -9.800000|
|C ↑|本文方法|online_rank_rss|37/185/15|110.908889|111.190000|-0.281111|[-1.096667, +0.240000]|6/27/4|target_beam/cut_out_rear_gap -10.800000|
|C ↑|本文方法|online_rss_gate|37/185/15|110.908889|110.685556|+0.223333|[-0.333361, +0.793333]|10/23/4|target_beam/cut_out_rear_gap -5.200000|
|C ↑|本文方法|prob_ucb|37/185/15|110.908889|111.111111|-0.202222|[-0.963361, +0.544500]|7/19/11|target_linear_mpc/cut_out_rear_gap -9.400000|
|NLL ↓|本文方法|flat_uniform|37/185/15|0.107326|0.101195|+0.006131|[+0.005259, +0.007001]|0/0/37|target_uct/cut_in_onset +0.008454|
|NLL ↓|本文方法|full_var_lq|37/185/15|0.107326|0.107326|+0.000000|[+0.000000, +0.000000]|0/37/0|cbf_qp/ramp_arrival_strata +0.000000|
|NLL ↓|本文方法|latent_greedy|37/185/15|0.107326|0.107326|+0.000000|[+0.000000, +0.000000]|0/37/0|cbf_qp/ramp_arrival_strata +0.000000|
|NLL ↓|本文方法|lse_straddle|20/100/6|0.134862|0.134862|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|NLL ↓|本文方法|no_offline_rss|37/185/15|0.107326|0.117250|-0.009924|[-0.012141, -0.007975]|32/0/5|md_ppo_hist/two_vehicle_unsignalized_intersection +0.008190|
|NLL ↓|本文方法|online_rank_rss|37/185/15|0.107326|0.101709|+0.005616|[+0.004440, +0.006819]|3/0/34|cbf_qp/ramp_arrival_strata +0.019667|
|NLL ↓|本文方法|online_rss_gate|37/185/15|0.107326|0.111398|-0.004073|[-0.012436, +0.003307]|20/0/17|cbf_qp/ramp_arrival_strata +0.027220|
|NLL ↓|本文方法|prob_ucb|37/185/15|0.107326|0.107326|+0.000000|[+0.000000, +0.000000]|0/37/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|flat_uniform|37/185/15|0.026023|0.025411|+0.000612|[+0.000416, +0.000804]|6/0/31|decision_transformer/cut_out_rear_gap +0.001468|
|Brier ↓|本文方法|full_var_lq|37/185/15|0.026023|0.026023|+0.000000|[+0.000000, +0.000000]|0/37/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|latent_greedy|37/185/15|0.026023|0.026023|+0.000000|[+0.000000, +0.000000]|0/37/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|lse_straddle|20/100/6|0.036905|0.036905|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|no_offline_rss|37/185/15|0.026023|0.027413|-0.001390|[-0.002094, -0.000801]|28/0/9|md_ppo_hist/two_vehicle_unsignalized_intersection +0.003376|
|Brier ↓|本文方法|online_rank_rss|37/185/15|0.026023|0.025132|+0.000891|[+0.000522, +0.001273]|7/0/30|cbf_qp/ramp_arrival_strata +0.005389|
|Brier ↓|本文方法|online_rss_gate|37/185/15|0.026023|0.026176|-0.000153|[-0.001625, +0.001114]|15/0/22|cbf_qp/ramp_arrival_strata +0.007627|
|Brier ↓|本文方法|prob_ucb|37/185/15|0.026023|0.026023|+0.000000|[+0.000000, +0.000000]|0/37/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|flat_uniform|37/185/15|15.536667|15.557778|-0.021111|[-0.093333, +0.044444]|9/18/10|target_linear_mpc/cut_out_rear_gap -0.800000|
|Top20 ↑|本文方法|full_var_lq|37/185/15|15.536667|15.536667|+0.000000|[+0.000000, +0.000000]|0/37/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|latent_greedy|37/185/15|15.536667|15.536667|+0.000000|[+0.000000, +0.000000]|0/37/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|lse_straddle|20/100/6|12.158333|12.158333|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|no_offline_rss|37/185/15|15.536667|14.761111|+0.775556|[+0.101083, +1.602222]|16/13/8|md_ppo_hist/ramp_arrival_strata -2.000000|
|Top20 ↑|本文方法|online_rank_rss|37/185/15|15.536667|15.486667|+0.050000|[-0.297778, +0.451111]|10/13/14|cbf_qp/ramp_arrival_strata -3.800000|
|Top20 ↑|本文方法|online_rss_gate|37/185/15|15.536667|15.860000|-0.323333|[-0.764444, +0.025583]|10/9/18|cbf_qp/ramp_arrival_strata -6.800000|
|Top20 ↑|本文方法|prob_ucb|37/185/15|15.536667|15.536667|+0.000000|[+0.000000, +0.000000]|0/37/0|cbf_qp/ramp_arrival_strata +0.000000|


## B 合并

至多一簇的任务 0 项。

|指标|左臂|右臂|任务/配对/ADS|左均值|右均值|差值|95% 区间|胜/平/负|最差任务与差值|
|---|---|---|---|---:|---:|---:|---|---|---|
|AURC ↑|本文方法|flat_uniform|20/100/6|0.688627|0.686679|+0.001948|[+0.000268, +0.004080]|13/0/7|di_drive_macro_dqn/ramp_arrival_strata -0.002446|
|AURC ↑|本文方法|full_var_lq|20/100/6|0.688627|0.688499|+0.000127|[-0.001181, +0.001221]|10/0/10|md_ppo_hist/ramp_arrival_strata -0.007386|
|AURC ↑|本文方法|latent_greedy|20/100/6|0.688627|0.683562|+0.005064|[+0.001251, +0.008824]|14/0/6|md_ppo_hist/two_vehicle_t_junction_merge -0.009312|
|AURC ↑|本文方法|lse_straddle|20/100/6|0.688627|0.487597|+0.201030|[+0.165482, +0.243600]|20/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.022768|
|AURC ↑|本文方法|no_offline_rss|20/100/6|0.688627|0.662253|+0.026373|[+0.008105, +0.044306]|16/0/4|ccppo_round/two_vehicle_unsignalized_intersection -0.013475|
|AURC ↑|本文方法|online_rank_rss|20/100/6|0.688627|0.690621|-0.001995|[-0.005895, +0.001625]|7/0/13|ccppo_round/two_vehicle_unprotected_left_turn -0.022589|
|AURC ↑|本文方法|online_rss_gate|20/100/6|0.688627|0.685999|+0.002627|[-0.007730, +0.013265]|9/0/11|ccppo_round/two_vehicle_unprotected_left_turn -0.027708|
|AURC ↑|本文方法|prob_ucb|20/100/6|0.688627|0.688128|+0.000499|[-0.003223, +0.005297]|10/0/10|md_ppo_hist/ramp_arrival_strata -0.013773|
|R(100) ↑|本文方法|flat_uniform|20/100/6|0.791752|0.789962|+0.001790|[-0.002976, +0.007028]|8/6/6|ccppo_round/two_vehicle_unprotected_left_turn -0.023810|
|R(100) ↑|本文方法|full_var_lq|20/100/6|0.791752|0.789954|+0.001798|[-0.000747, +0.004625]|5/10/5|cbf_qp/ramp_arrival_strata -0.009877|
|R(100) ↑|本文方法|latent_greedy|20/100/6|0.791752|0.781131|+0.010621|[+0.006220, +0.014859]|12/4/4|md_ppo_hist/two_vehicle_t_junction_merge -0.026087|
|R(100) ↑|本文方法|lse_straddle|20/100/6|0.791752|0.529646|+0.262107|[+0.217612, +0.301301]|20/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.028571|
|R(100) ↑|本文方法|no_offline_rss|20/100/6|0.791752|0.764802|+0.026950|[-0.005927, +0.058082]|11/3/6|frenet_lattice/two_vehicle_unsignalized_intersection -0.075556|
|R(100) ↑|本文方法|online_rank_rss|20/100/6|0.791752|0.792189|-0.000436|[-0.004057, +0.003334]|7/4/9|ccppo_round/two_vehicle_unprotected_left_turn -0.014286|
|R(100) ↑|本文方法|online_rss_gate|20/100/6|0.791752|0.786771|+0.004981|[-0.002615, +0.014755]|11/3/6|cbf_qp/ramp_arrival_strata -0.041975|
|R(100) ↑|本文方法|prob_ucb|20/100/6|0.791752|0.792861|-0.001109|[-0.005592, +0.003094]|6/7/7|ccppo_round/two_vehicle_unprotected_left_turn -0.033333|
|R_UU(100) ↑|本文方法|flat_uniform|20/100/6|0.791903|0.789589|+0.002314|[-0.005652, +0.012331]|6/9/5|ccppo_round/two_vehicle_unprotected_left_turn -0.025806|
|R_UU(100) ↑|本文方法|full_var_lq|20/100/6|0.791903|0.790761|+0.001142|[-0.003933, +0.007057]|6/8/6|cbf_qp/ramp_arrival_strata -0.020408|
|R_UU(100) ↑|本文方法|latent_greedy|20/100/6|0.791903|0.780913|+0.010989|[+0.003917, +0.020112]|10/4/6|cbf_qp/ramp_arrival_strata -0.028571|
|R_UU(100) ↑|本文方法|lse_straddle|20/100/6|0.791903|0.538468|+0.253435|[+0.208194, +0.293927]|20/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.032258|
|R_UU(100) ↑|本文方法|no_offline_rss|20/100/6|0.791903|0.763266|+0.028637|[-0.002896, +0.057636]|9/5/6|frenet_lattice/two_vehicle_unsignalized_intersection -0.071429|
|R_UU(100) ↑|本文方法|online_rank_rss|20/100/6|0.791903|0.795912|-0.004009|[-0.010719, +0.003252]|5/3/12|cbf_qp/ramp_arrival_strata -0.036735|
|R_UU(100) ↑|本文方法|online_rss_gate|20/100/6|0.791903|0.785559|+0.006344|[-0.003965, +0.018178]|9/5/6|cbf_qp/ramp_arrival_strata -0.081633|
|R_UU(100) ↑|本文方法|prob_ucb|20/100/6|0.791903|0.797065|-0.005162|[-0.010059, -0.000619]|6/4/10|ccppo_round/two_vehicle_unprotected_left_turn -0.051613|
|Cluster Recall@100 ↑|本文方法|flat_uniform|20/100/6|0.867160|0.881001|-0.013841|[-0.028622, -0.000574]|1/14/5|ccppo_round/two_vehicle_unprotected_left_turn -0.133333|
|Cluster Recall@100 ↑|本文方法|full_var_lq|20/100/6|0.867160|0.868787|-0.001627|[-0.012229, +0.006162]|2/15/3|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Cluster Recall@100 ↑|本文方法|latent_greedy|20/100/6|0.867160|0.861445|+0.005715|[-0.005792, +0.019654]|4/11/5|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Cluster Recall@100 ↑|本文方法|lse_straddle|20/100/6|0.867160|0.903828|-0.036667|[-0.107808, +0.037248]|4/6/10|md_ppo_hist/two_vehicle_unsignalized_intersection -0.342857|
|Cluster Recall@100 ↑|本文方法|no_offline_rss|20/100/6|0.867160|0.865580|+0.001580|[-0.037801, +0.037367]|5/6/9|frenet_lattice/two_vehicle_unsignalized_intersection -0.166667|
|Cluster Recall@100 ↑|本文方法|online_rank_rss|20/100/6|0.867160|0.876462|-0.009302|[-0.029140, +0.011164]|2/9/9|ccppo_round/two_vehicle_t_junction_merge -0.080000|
|Cluster Recall@100 ↑|本文方法|online_rss_gate|20/100/6|0.867160|0.860975|+0.006185|[-0.015866, +0.028208]|4/8/8|ccppo_round/two_vehicle_t_junction_merge -0.120000|
|Cluster Recall@100 ↑|本文方法|prob_ucb|20/100/6|0.867160|0.869530|-0.002370|[-0.016444, +0.012388]|5/9/6|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Oracle 归一化效率 ↑|本文方法|flat_uniform|20/100/6|0.779146|0.777030|+0.002116|[+0.000340, +0.004304]|13/0/7|di_drive_macro_dqn/ramp_arrival_strata -0.002737|
|Oracle 归一化效率 ↑|本文方法|full_var_lq|20/100/6|0.779146|0.778986|+0.000160|[-0.001304, +0.001399]|10/0/10|md_ppo_hist/ramp_arrival_strata -0.007922|
|Oracle 归一化效率 ↑|本文方法|latent_greedy|20/100/6|0.779146|0.773355|+0.005791|[+0.001578, +0.009842]|14/0/6|md_ppo_hist/two_vehicle_t_junction_merge -0.010422|
|Oracle 归一化效率 ↑|本文方法|lse_straddle|20/100/6|0.779146|0.550725|+0.228420|[+0.196321, +0.268321]|20/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.023578|
|Oracle 归一化效率 ↑|本文方法|no_offline_rss|20/100/6|0.779146|0.749177|+0.029969|[+0.009321, +0.050074]|16/0/4|ccppo_round/two_vehicle_unsignalized_intersection -0.014250|
|Oracle 归一化效率 ↑|本文方法|online_rank_rss|20/100/6|0.779146|0.781250|-0.002105|[-0.006202, +0.001709]|7/0/13|ccppo_round/two_vehicle_unprotected_left_turn -0.023393|
|Oracle 归一化效率 ↑|本文方法|online_rss_gate|20/100/6|0.779146|0.775772|+0.003374|[-0.008219, +0.015819]|9/0/11|ccppo_round/two_vehicle_unprotected_left_turn -0.028695|
|Oracle 归一化效率 ↑|本文方法|prob_ucb|20/100/6|0.779146|0.778496|+0.000650|[-0.003308, +0.005731]|10/0/10|md_ppo_hist/ramp_arrival_strata -0.014771|
|C(100) ↑|本文方法|flat_uniform|20/100/6|54.616667|54.491667|+0.125000|[-0.133333, +0.416667]|8/6/6|ccppo_round/two_vehicle_unprotected_left_turn -1.000000|
|C(100) ↑|本文方法|full_var_lq|20/100/6|54.616667|54.508333|+0.108333|[-0.058333, +0.291667]|5/10/5|cbf_qp/ramp_arrival_strata -0.800000|
|C(100) ↑|本文方法|latent_greedy|20/100/6|54.616667|53.883333|+0.733333|[+0.366667, +1.125000]|12/4/4|md_ppo_hist/two_vehicle_t_junction_merge -1.800000|
|C(100) ↑|本文方法|lse_straddle|20/100/6|54.616667|36.241667|+18.375000|[+16.500000, +20.741667]|20/0/0|ccppo_round/two_vehicle_unprotected_left_turn +1.200000|
|C(100) ↑|本文方法|no_offline_rss|20/100/6|54.616667|52.575000|+2.041667|[+0.008333, +4.283333]|11/3/6|frenet_lattice/two_vehicle_unsignalized_intersection -3.400000|
|C(100) ↑|本文方法|online_rank_rss|20/100/6|54.616667|54.641667|-0.025000|[-0.266667, +0.241667]|7/4/9|cbf_qp/ramp_arrival_strata -0.800000|
|C(100) ↑|本文方法|online_rss_gate|20/100/6|54.616667|54.050000|+0.566667|[-0.116667, +1.541667]|11/3/6|cbf_qp/ramp_arrival_strata -3.400000|
|C(100) ↑|本文方法|prob_ucb|20/100/6|54.616667|54.600000|+0.016667|[-0.283333, +0.333333]|6/7/7|ccppo_round/two_vehicle_unprotected_left_turn -1.400000|
|C ↑|本文方法|flat_uniform|20/100/6|69.416667|69.383333|+0.033333|[-0.016667, +0.091667]|3/16/1|md_ppo_hist/ramp_arrival_strata -0.200000|
|C ↑|本文方法|full_var_lq|20/100/6|69.416667|69.391667|+0.025000|[+0.008333, +0.041667]|3/17/0|cbf_qp/ramp_arrival_strata +0.000000|
|C ↑|本文方法|latent_greedy|20/100/6|69.416667|69.266667|+0.150000|[-0.033333, +0.458333]|3/14/3|cbf_qp/two_vehicle_unsignalized_intersection -0.200000|
|C ↑|本文方法|lse_straddle|20/100/6|69.416667|56.191667|+13.225000|[+10.750000, +15.691667]|18/2/0|ccppo_round/two_vehicle_unprotected_left_turn +0.000000|
|C ↑|本文方法|no_offline_rss|20/100/6|69.416667|68.475000|+0.941667|[+0.058333, +1.825000]|7/11/2|cbf_qp/two_vehicle_unsignalized_intersection -1.000000|
|C ↑|本文方法|online_rank_rss|20/100/6|69.416667|69.441667|-0.025000|[-0.116667, +0.033333]|2/17/1|cbf_qp/two_vehicle_unsignalized_intersection -1.000000|
|C ↑|本文方法|online_rss_gate|20/100/6|69.416667|69.125000|+0.291667|[-0.050000, +0.683333]|6/12/2|cbf_qp/two_vehicle_unsignalized_intersection -1.000000|
|C ↑|本文方法|prob_ucb|20/100/6|69.416667|69.483333|-0.066667|[-0.158333, +0.016667]|2/14/4|cbf_qp/two_vehicle_unsignalized_intersection -1.000000|
|NLL ↓|本文方法|flat_uniform|20/100/6|0.134862|0.130818|+0.004044|[+0.003818, +0.004326]|0/0/20|cbf_qp/two_vehicle_unsignalized_intersection +0.007399|
|NLL ↓|本文方法|full_var_lq|20/100/6|0.134862|0.134862|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|NLL ↓|本文方法|latent_greedy|20/100/6|0.134862|0.134862|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|NLL ↓|本文方法|lse_straddle|20/100/6|0.134862|0.134862|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|NLL ↓|本文方法|no_offline_rss|20/100/6|0.134862|0.141920|-0.007058|[-0.009204, -0.004913]|16/0/4|md_ppo_hist/two_vehicle_unsignalized_intersection +0.008190|
|NLL ↓|本文方法|online_rank_rss|20/100/6|0.134862|0.129939|+0.004922|[+0.002519, +0.007351]|3/0/17|cbf_qp/ramp_arrival_strata +0.019667|
|NLL ↓|本文方法|online_rss_gate|20/100/6|0.134862|0.151372|-0.016511|[-0.028314, -0.004760]|17/0/3|cbf_qp/ramp_arrival_strata +0.027220|
|NLL ↓|本文方法|prob_ucb|20/100/6|0.134862|0.134862|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|flat_uniform|20/100/6|0.036905|0.036719|+0.000187|[+0.000033, +0.000321]|5/0/15|cbf_qp/two_vehicle_unsignalized_intersection +0.001343|
|Brier ↓|本文方法|full_var_lq|20/100/6|0.036905|0.036905|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|latent_greedy|20/100/6|0.036905|0.036905|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|lse_straddle|20/100/6|0.036905|0.036905|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|no_offline_rss|20/100/6|0.036905|0.037700|-0.000794|[-0.001411, -0.000167]|13/0/7|md_ppo_hist/two_vehicle_unsignalized_intersection +0.003376|
|Brier ↓|本文方法|online_rank_rss|20/100/6|0.036905|0.035946|+0.000959|[+0.000089, +0.001852]|6/0/14|cbf_qp/ramp_arrival_strata +0.005389|
|Brier ↓|本文方法|online_rss_gate|20/100/6|0.036905|0.038208|-0.001303|[-0.004119, +0.001341]|11/0/9|cbf_qp/ramp_arrival_strata +0.007627|
|Brier ↓|本文方法|prob_ucb|20/100/6|0.036905|0.036905|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|flat_uniform|20/100/6|12.158333|12.200000|-0.041667|[-0.166667, +0.083333]|6/6/8|cl_inter/two_vehicle_unprotected_left_turn -0.600000|
|Top20 ↑|本文方法|full_var_lq|20/100/6|12.158333|12.158333|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|latent_greedy|20/100/6|12.158333|12.158333|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|lse_straddle|20/100/6|12.158333|12.158333|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|no_offline_rss|20/100/6|12.158333|11.508333|+0.650000|[-0.141667, +1.500000]|12/3/5|md_ppo_hist/ramp_arrival_strata -2.000000|
|Top20 ↑|本文方法|online_rank_rss|20/100/6|12.158333|12.150000|+0.008333|[-0.783333, +1.000000]|5/2/13|cbf_qp/ramp_arrival_strata -3.800000|
|Top20 ↑|本文方法|online_rss_gate|20/100/6|12.158333|13.000000|-0.841667|[-1.675000, -0.066667]|6/0/14|cbf_qp/ramp_arrival_strata -6.800000|
|Top20 ↑|本文方法|prob_ucb|20/100/6|12.158333|12.158333|+0.000000|[+0.000000, +0.000000]|0/20/0|cbf_qp/ramp_arrival_strata +0.000000|


## B 仅确认

至多一簇的任务 0 项。

|指标|左臂|右臂|任务/配对/ADS|左均值|右均值|差值|95% 区间|胜/平/负|最差任务与差值|
|---|---|---|---|---:|---:|---:|---|---|---|
|AURC ↑|本文方法|flat_uniform|16/80/6|0.699890|0.697397|+0.002493|[+0.000415, +0.005236]|10/0/6|cl_inter/two_vehicle_unsignalized_intersection -0.001230|
|AURC ↑|本文方法|full_var_lq|16/80/6|0.699890|0.699524|+0.000367|[-0.000278, +0.000965]|8/0/8|md_ppo_hist/two_vehicle_t_junction_merge -0.002989|
|AURC ↑|本文方法|latent_greedy|16/80/6|0.699890|0.695999|+0.003891|[-0.000210, +0.008820]|11/0/5|md_ppo_hist/two_vehicle_t_junction_merge -0.009312|
|AURC ↑|本文方法|lse_straddle|16/80/6|0.699890|0.496928|+0.202962|[+0.161808, +0.248574]|16/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.022768|
|AURC ↑|本文方法|no_offline_rss|16/80/6|0.699890|0.686574|+0.013316|[+0.002755, +0.025889]|12/0/4|ccppo_round/two_vehicle_unsignalized_intersection -0.013475|
|AURC ↑|本文方法|online_rank_rss|16/80/6|0.699890|0.701267|-0.001376|[-0.006175, +0.002276]|7/0/9|ccppo_round/two_vehicle_unprotected_left_turn -0.022589|
|AURC ↑|本文方法|online_rss_gate|16/80/6|0.699890|0.697072|+0.002818|[-0.008675, +0.014251]|8/0/8|ccppo_round/two_vehicle_unprotected_left_turn -0.027708|
|AURC ↑|本文方法|prob_ucb|16/80/6|0.699890|0.698768|+0.001122|[-0.003375, +0.005926]|8/0/8|ccppo_round/two_vehicle_unprotected_left_turn -0.012321|
|R(100) ↑|本文方法|flat_uniform|16/80/6|0.805791|0.804676|+0.001115|[-0.003285, +0.004303]|6/6/4|ccppo_round/two_vehicle_unprotected_left_turn -0.023810|
|R(100) ↑|本文方法|full_var_lq|16/80/6|0.805791|0.803602|+0.002190|[-0.000768, +0.005188]|4/9/3|frenet_lattice/two_vehicle_unprotected_left_turn -0.005556|
|R(100) ↑|本文方法|latent_greedy|16/80/6|0.805791|0.798947|+0.006844|[+0.000002, +0.013064]|10/4/2|md_ppo_hist/two_vehicle_t_junction_merge -0.026087|
|R(100) ↑|本文方法|lse_straddle|16/80/6|0.805791|0.542399|+0.263392|[+0.210129, +0.315571]|16/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.028571|
|R(100) ↑|本文方法|no_offline_rss|16/80/6|0.805791|0.795755|+0.010036|[-0.013035, +0.031637]|8/2/6|frenet_lattice/two_vehicle_unsignalized_intersection -0.075556|
|R(100) ↑|本文方法|online_rank_rss|16/80/6|0.805791|0.806411|-0.000620|[-0.004178, +0.003190]|5/4/7|ccppo_round/two_vehicle_unprotected_left_turn -0.014286|
|R(100) ↑|本文方法|online_rss_gate|16/80/6|0.805791|0.800394|+0.005397|[-0.003347, +0.014914]|8/3/5|cl_inter/two_vehicle_unsignalized_intersection -0.012500|
|R(100) ↑|本文方法|prob_ucb|16/80/6|0.805791|0.806038|-0.000247|[-0.005787, +0.005132]|5/7/4|ccppo_round/two_vehicle_unprotected_left_turn -0.033333|
|R_UU(100) ↑|本文方法|flat_uniform|16/80/6|0.812560|0.813206|-0.000646|[-0.006172, +0.004335]|4/8/4|ccppo_round/two_vehicle_unprotected_left_turn -0.025806|
|R_UU(100) ↑|本文方法|full_var_lq|16/80/6|0.812560|0.811599|+0.000961|[-0.001391, +0.003183]|5/7/4|cbf_qp/two_vehicle_t_junction_merge -0.012000|
|R_UU(100) ↑|本文方法|latent_greedy|16/80/6|0.812560|0.805100|+0.007460|[+0.000329, +0.013986]|8/4/4|md_ppo_hist/two_vehicle_t_junction_merge -0.024242|
|R_UU(100) ↑|本文方法|lse_straddle|16/80/6|0.812560|0.557018|+0.255542|[+0.202298, +0.304841]|16/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.032258|
|R_UU(100) ↑|本文方法|no_offline_rss|16/80/6|0.812560|0.794117|+0.018443|[-0.007676, +0.040721]|6/5/5|frenet_lattice/two_vehicle_unsignalized_intersection -0.071429|
|R_UU(100) ↑|本文方法|online_rank_rss|16/80/6|0.812560|0.816398|-0.003837|[-0.008057, +0.000110]|4/3/9|frenet_lattice/two_vehicle_unsignalized_intersection -0.021429|
|R_UU(100) ↑|本文方法|online_rss_gate|16/80/6|0.812560|0.805174|+0.007386|[-0.006363, +0.021616]|6/5/5|ccppo_round/two_vehicle_t_junction_merge -0.029412|
|R_UU(100) ↑|本文方法|prob_ucb|16/80/6|0.812560|0.815264|-0.002704|[-0.008898, +0.004006]|6/4/6|ccppo_round/two_vehicle_unprotected_left_turn -0.051613|
|Cluster Recall@100 ↑|本文方法|flat_uniform|16/80/6|0.872324|0.891205|-0.018881|[-0.038163, -0.001621]|1/10/5|ccppo_round/two_vehicle_unprotected_left_turn -0.133333|
|Cluster Recall@100 ↑|本文方法|full_var_lq|16/80/6|0.872324|0.874493|-0.002169|[-0.016306, +0.008215]|2/11/3|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Cluster Recall@100 ↑|本文方法|latent_greedy|16/80/6|0.872324|0.864704|+0.007620|[-0.003651, +0.018571]|3/9/4|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Cluster Recall@100 ↑|本文方法|lse_straddle|16/80/6|0.872324|0.905376|-0.033052|[-0.100095, +0.039373]|4/4/8|md_ppo_hist/two_vehicle_unsignalized_intersection -0.342857|
|Cluster Recall@100 ↑|本文方法|no_offline_rss|16/80/6|0.872324|0.901193|-0.028869|[-0.052706, -0.011736]|2/6/8|frenet_lattice/two_vehicle_unsignalized_intersection -0.166667|
|Cluster Recall@100 ↑|本文方法|online_rank_rss|16/80/6|0.872324|0.880873|-0.008550|[-0.028635, +0.013009]|2/7/7|ccppo_round/two_vehicle_t_junction_merge -0.080000|
|Cluster Recall@100 ↑|本文方法|online_rss_gate|16/80/6|0.872324|0.862140|+0.010183|[-0.020154, +0.042577]|4/5/7|ccppo_round/two_vehicle_t_junction_merge -0.120000|
|Cluster Recall@100 ↑|本文方法|prob_ucb|16/80/6|0.872324|0.875756|-0.003432|[-0.020664, +0.013736]|5/5/6|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Oracle 归一化效率 ↑|本文方法|flat_uniform|16/80/6|0.796032|0.793323|+0.002710|[+0.000480, +0.005547]|10/0/6|cl_inter/two_vehicle_unsignalized_intersection -0.001356|
|Oracle 归一化效率 ↑|本文方法|full_var_lq|16/80/6|0.796032|0.795614|+0.000419|[-0.000317, +0.001100]|8/0/8|md_ppo_hist/two_vehicle_t_junction_merge -0.003345|
|Oracle 归一化效率 ↑|本文方法|latent_greedy|16/80/6|0.796032|0.791453|+0.004579|[+0.000055, +0.009730]|11/0/5|md_ppo_hist/two_vehicle_t_junction_merge -0.010422|
|Oracle 归一化效率 ↑|本文方法|lse_straddle|16/80/6|0.796032|0.564173|+0.231859|[+0.191495, +0.277216]|16/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.023578|
|Oracle 归一化效率 ↑|本文方法|no_offline_rss|16/80/6|0.796032|0.781228|+0.014805|[+0.003549, +0.027786]|12/0/4|ccppo_round/two_vehicle_unsignalized_intersection -0.014250|
|Oracle 归一化效率 ↑|本文方法|online_rank_rss|16/80/6|0.796032|0.797414|-0.001382|[-0.006456, +0.002482]|7/0/9|ccppo_round/two_vehicle_unprotected_left_turn -0.023393|
|Oracle 归一化效率 ↑|本文方法|online_rss_gate|16/80/6|0.796032|0.792200|+0.003832|[-0.008462, +0.016361]|8/0/8|ccppo_round/two_vehicle_unprotected_left_turn -0.028695|
|Oracle 归一化效率 ↑|本文方法|prob_ucb|16/80/6|0.796032|0.794671|+0.001361|[-0.003428, +0.006376]|8/0/8|ccppo_round/two_vehicle_unprotected_left_turn -0.012760|
|C(100) ↑|本文方法|flat_uniform|16/80/6|56.361111|56.255556|+0.105556|[-0.116667, +0.272222]|6/6/4|ccppo_round/two_vehicle_unprotected_left_turn -1.000000|
|C(100) ↑|本文方法|full_var_lq|16/80/6|56.361111|56.211111|+0.150000|[-0.044444, +0.344444]|4/9/3|frenet_lattice/two_vehicle_unprotected_left_turn -0.400000|
|C(100) ↑|本文方法|latent_greedy|16/80/6|56.361111|55.805556|+0.555556|[+0.027778, +1.072222]|10/4/2|md_ppo_hist/two_vehicle_t_junction_merge -1.800000|
|C(100) ↑|本文方法|lse_straddle|16/80/6|56.361111|37.672222|+18.688889|[+16.066667, +22.455556]|16/0/0|ccppo_round/two_vehicle_unprotected_left_turn +1.200000|
|C(100) ↑|本文方法|no_offline_rss|16/80/6|56.361111|55.733333|+0.627778|[-0.561111, +1.677778]|8/2/6|frenet_lattice/two_vehicle_unsignalized_intersection -3.400000|
|C(100) ↑|本文方法|online_rank_rss|16/80/6|56.361111|56.388889|-0.027778|[-0.266667, +0.250000]|5/4/7|cbf_qp/two_vehicle_unsignalized_intersection -0.800000|
|C(100) ↑|本文方法|online_rss_gate|16/80/6|56.361111|55.666667|+0.694444|[-0.150000, +1.638889]|8/3/5|cl_inter/two_vehicle_unsignalized_intersection -0.800000|
|C(100) ↑|本文方法|prob_ucb|16/80/6|56.361111|56.261111|+0.100000|[-0.233333, +0.433333]|5/7/4|ccppo_round/two_vehicle_unprotected_left_turn -1.400000|
|C ↑|本文方法|flat_uniform|16/80/6|71.261111|71.250000|+0.011111|[+0.000000, +0.033333]|1/15/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|C ↑|本文方法|full_var_lq|16/80/6|71.261111|71.261111|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|C ↑|本文方法|latent_greedy|16/80/6|71.261111|71.105556|+0.155556|[-0.033333, +0.500000]|1/13/2|cbf_qp/two_vehicle_unsignalized_intersection -0.200000|
|C ↑|本文方法|lse_straddle|16/80/6|71.261111|57.805556|+13.455556|[+10.077778, +17.022500]|14/2/0|ccppo_round/two_vehicle_unprotected_left_turn +0.000000|
|C ↑|本文方法|no_offline_rss|16/80/6|71.261111|71.105556|+0.155556|[-0.200000, +0.611111]|3/11/2|cbf_qp/two_vehicle_unsignalized_intersection -1.000000|
|C ↑|本文方法|online_rank_rss|16/80/6|71.261111|71.316667|-0.055556|[-0.166667, +0.000000]|0/15/1|cbf_qp/two_vehicle_unsignalized_intersection -1.000000|
|C ↑|本文方法|online_rss_gate|16/80/6|71.261111|71.022222|+0.238889|[-0.088889, +0.605556]|3/11/2|cbf_qp/two_vehicle_unsignalized_intersection -1.000000|
|C ↑|本文方法|prob_ucb|16/80/6|71.261111|71.338889|-0.077778|[-0.188889, -0.000000]|1/12/3|cbf_qp/two_vehicle_unsignalized_intersection -1.000000|
|NLL ↓|本文方法|flat_uniform|16/80/6|0.129773|0.125497|+0.004276|[+0.003956, +0.004679]|0/0/16|cbf_qp/two_vehicle_unsignalized_intersection +0.007399|
|NLL ↓|本文方法|full_var_lq|16/80/6|0.129773|0.129773|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|NLL ↓|本文方法|latent_greedy|16/80/6|0.129773|0.129773|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|NLL ↓|本文方法|lse_straddle|16/80/6|0.129773|0.129773|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|NLL ↓|本文方法|no_offline_rss|16/80/6|0.129773|0.135530|-0.005758|[-0.007766, -0.004061]|12/0/4|md_ppo_hist/two_vehicle_unsignalized_intersection +0.008190|
|NLL ↓|本文方法|online_rank_rss|16/80/6|0.129773|0.125015|+0.004758|[+0.002696, +0.006702]|3/0/13|cbf_qp/two_vehicle_unsignalized_intersection +0.015497|
|NLL ↓|本文方法|online_rss_gate|16/80/6|0.129773|0.148642|-0.018869|[-0.031575, -0.006633]|14/0/2|cl_inter/two_vehicle_unprotected_left_turn +0.008962|
|NLL ↓|本文方法|prob_ucb|16/80/6|0.129773|0.129773|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Brier ↓|本文方法|flat_uniform|16/80/6|0.034941|0.034612|+0.000329|[+0.000117, +0.000549]|1/0/15|cbf_qp/two_vehicle_unsignalized_intersection +0.001343|
|Brier ↓|本文方法|full_var_lq|16/80/6|0.034941|0.034941|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Brier ↓|本文方法|latent_greedy|16/80/6|0.034941|0.034941|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Brier ↓|本文方法|lse_straddle|16/80/6|0.034941|0.034941|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Brier ↓|本文方法|no_offline_rss|16/80/6|0.034941|0.035487|-0.000545|[-0.001098, -0.000044]|10/0/6|md_ppo_hist/two_vehicle_unsignalized_intersection +0.003376|
|Brier ↓|本文方法|online_rank_rss|16/80/6|0.034941|0.034001|+0.000940|[+0.000166, +0.001713]|5/0/11|cbf_qp/two_vehicle_unsignalized_intersection +0.004683|
|Brier ↓|本文方法|online_rss_gate|16/80/6|0.034941|0.037268|-0.002327|[-0.005509, +0.000722]|11/0/5|cl_inter/two_vehicle_unprotected_left_turn +0.005138|
|Brier ↓|本文方法|prob_ucb|16/80/6|0.034941|0.034941|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Top20 ↑|本文方法|flat_uniform|16/80/6|13.211111|13.266667|-0.055556|[-0.172222, +0.061111]|4/5/7|cl_inter/two_vehicle_unprotected_left_turn -0.600000|
|Top20 ↑|本文方法|full_var_lq|16/80/6|13.211111|13.211111|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Top20 ↑|本文方法|latent_greedy|16/80/6|13.211111|13.211111|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Top20 ↑|本文方法|lse_straddle|16/80/6|13.211111|13.211111|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Top20 ↑|本文方法|no_offline_rss|16/80/6|13.211111|12.700000|+0.511111|[+0.022222, +0.988889]|9/3/4|ccppo_round/two_vehicle_unprotected_left_turn -1.800000|
|Top20 ↑|本文方法|online_rank_rss|16/80/6|13.211111|12.922222|+0.288889|[-0.388889, +1.155556]|5/2/9|cbf_qp/two_vehicle_t_junction_merge -1.600000|
|Top20 ↑|本文方法|online_rss_gate|16/80/6|13.211111|13.550000|-0.338889|[-0.822222, +0.138889]|6/0/10|md_ppo_hist/two_vehicle_unsignalized_intersection -1.400000|
|Top20 ↑|本文方法|prob_ucb|16/80/6|13.211111|13.211111|+0.000000|[+0.000000, +0.000000]|0/16/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|


## B 合并去 MD-S2

至多一簇的任务 0 项。

|指标|左臂|右臂|任务/配对/ADS|左均值|右均值|差值|95% 区间|胜/平/负|最差任务与差值|
|---|---|---|---|---:|---:|---:|---|---|---|
|AURC ↑|本文方法|flat_uniform|14/70/6|0.702328|0.699925|+0.002402|[+0.000874, +0.004179]|11/0/3|di_drive_macro_dqn/ramp_arrival_strata -0.002446|
|AURC ↑|本文方法|full_var_lq|14/70/6|0.702328|0.702816|-0.000489|[-0.002193, +0.001264]|6/0/8|md_ppo_hist/ramp_arrival_strata -0.007386|
|AURC ↑|本文方法|latent_greedy|14/70/6|0.702328|0.696582|+0.005746|[+0.001482, +0.009427]|9/0/5|md_ppo_hist/two_vehicle_t_junction_merge -0.009312|
|AURC ↑|本文方法|lse_straddle|14/70/6|0.702328|0.537700|+0.164628|[+0.139797, +0.192408]|14/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.022768|
|AURC ↑|本文方法|no_offline_rss|14/70/6|0.702328|0.666357|+0.035971|[+0.011636, +0.060287]|13/0/1|cl_inter/two_vehicle_unprotected_left_turn -0.002880|
|AURC ↑|本文方法|online_rank_rss|14/70/6|0.702328|0.705709|-0.003381|[-0.006916, +0.000050]|3/0/11|ccppo_round/two_vehicle_unprotected_left_turn -0.022589|
|AURC ↑|本文方法|online_rss_gate|14/70/6|0.702328|0.702255|+0.000073|[-0.006659, +0.006370]|6/0/8|ccppo_round/two_vehicle_unprotected_left_turn -0.027708|
|AURC ↑|本文方法|prob_ucb|14/70/6|0.702328|0.702761|-0.000433|[-0.002194, +0.001279]|7/0/7|md_ppo_hist/ramp_arrival_strata -0.013773|
|R(100) ↑|本文方法|flat_uniform|14/70/6|0.817667|0.815528|+0.002140|[-0.004241, +0.009782]|7/3/4|ccppo_round/two_vehicle_unprotected_left_turn -0.023810|
|R(100) ↑|本文方法|full_var_lq|14/70/6|0.817667|0.817383|+0.000284|[-0.002333, +0.003003]|3/6/5|cbf_qp/ramp_arrival_strata -0.009877|
|R(100) ↑|本文方法|latent_greedy|14/70/6|0.817667|0.807858|+0.009809|[+0.003983, +0.016161]|8/2/4|md_ppo_hist/two_vehicle_t_junction_merge -0.026087|
|R(100) ↑|本文方法|lse_straddle|14/70/6|0.817667|0.589665|+0.228002|[+0.184344, +0.275282]|14/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.028571|
|R(100) ↑|本文方法|no_offline_rss|14/70/6|0.817667|0.773641|+0.044027|[+0.011408, +0.077072]|9/3/2|frenet_lattice/two_vehicle_unprotected_left_turn -0.005556|
|R(100) ↑|本文方法|online_rank_rss|14/70/6|0.817667|0.817690|-0.000023|[-0.003442, +0.002978]|5/3/6|ccppo_round/two_vehicle_unprotected_left_turn -0.014286|
|R(100) ↑|本文方法|online_rss_gate|14/70/6|0.817667|0.812197|+0.005470|[-0.000551, +0.013063]|8/2/4|cbf_qp/ramp_arrival_strata -0.041975|
|R(100) ↑|本文方法|prob_ucb|14/70/6|0.817667|0.818639|-0.000971|[-0.006404, +0.003014]|4/4/6|ccppo_round/two_vehicle_unprotected_left_turn -0.033333|
|R_UU(100) ↑|本文方法|flat_uniform|14/70/6|0.815423|0.812709|+0.002714|[-0.007052, +0.016071]|5/5/4|ccppo_round/two_vehicle_unprotected_left_turn -0.025806|
|R_UU(100) ↑|本文方法|full_var_lq|14/70/6|0.815423|0.814641|+0.000782|[-0.005588, +0.009146]|5/4/5|cbf_qp/ramp_arrival_strata -0.020408|
|R_UU(100) ↑|本文方法|latent_greedy|14/70/6|0.815423|0.804074|+0.011349|[+0.003068, +0.023712]|7/2/5|cbf_qp/ramp_arrival_strata -0.028571|
|R_UU(100) ↑|本文方法|lse_straddle|14/70/6|0.815423|0.589435|+0.225988|[+0.175628, +0.283257]|14/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.032258|
|R_UU(100) ↑|本文方法|no_offline_rss|14/70/6|0.815423|0.766150|+0.049273|[+0.015449, +0.083097]|8/4/2|md_ppo_hist/ramp_arrival_strata -0.030769|
|R_UU(100) ↑|本文方法|online_rank_rss|14/70/6|0.815423|0.818741|-0.003318|[-0.009599, +0.003370]|3/2/9|cbf_qp/ramp_arrival_strata -0.036735|
|R_UU(100) ↑|本文方法|online_rss_gate|14/70/6|0.815423|0.808176|+0.007247|[-0.001806, +0.015997]|7/3/4|cbf_qp/ramp_arrival_strata -0.081633|
|R_UU(100) ↑|本文方法|prob_ucb|14/70/6|0.815423|0.820241|-0.004818|[-0.009116, -0.001584]|4/2/8|ccppo_round/two_vehicle_unprotected_left_turn -0.051613|
|Cluster Recall@100 ↑|本文方法|flat_uniform|14/70/6|0.881089|0.897678|-0.016589|[-0.035954, +0.001954]|1/9/4|ccppo_round/two_vehicle_unprotected_left_turn -0.133333|
|Cluster Recall@100 ↑|本文方法|full_var_lq|14/70/6|0.881089|0.884269|-0.003179|[-0.017316, +0.007778]|1/10/3|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Cluster Recall@100 ↑|本文方法|latent_greedy|14/70/6|0.881089|0.893079|-0.011990|[-0.031705, +0.006349]|1/8/5|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Cluster Recall@100 ↑|本文方法|lse_straddle|14/70/6|0.881089|0.918668|-0.037579|[-0.120973, +0.057393]|1/5/8|ccppo_round/ramp_arrival_strata -0.250000|
|Cluster Recall@100 ↑|本文方法|no_offline_rss|14/70/6|0.881089|0.857722|+0.023367|[-0.015916, +0.058487]|4/4/6|ccppo_round/two_vehicle_t_junction_merge -0.120000|
|Cluster Recall@100 ↑|本文方法|online_rank_rss|14/70/6|0.881089|0.893669|-0.012580|[-0.038420, +0.015385]|1/5/8|ccppo_round/two_vehicle_t_junction_merge -0.080000|
|Cluster Recall@100 ↑|本文方法|online_rss_gate|14/70/6|0.881089|0.903126|-0.022036|[-0.040945, -0.005195]|0/7/7|ccppo_round/two_vehicle_t_junction_merge -0.120000|
|Cluster Recall@100 ↑|本文方法|prob_ucb|14/70/6|0.881089|0.886072|-0.004982|[-0.024373, +0.017151]|2/7/5|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Oracle 归一化效率 ↑|本文方法|flat_uniform|14/70/6|0.781393|0.778775|+0.002619|[+0.001008, +0.004429]|11/0/3|di_drive_macro_dqn/ramp_arrival_strata -0.002737|
|Oracle 归一化效率 ↑|本文方法|full_var_lq|14/70/6|0.781393|0.781907|-0.000513|[-0.002368, +0.001394]|6/0/8|md_ppo_hist/ramp_arrival_strata -0.007922|
|Oracle 归一化效率 ↑|本文方法|latent_greedy|14/70/6|0.781393|0.775084|+0.006309|[+0.001685, +0.010272]|9/0/5|md_ppo_hist/two_vehicle_t_junction_merge -0.010422|
|Oracle 归一化效率 ↑|本文方法|lse_straddle|14/70/6|0.781393|0.595911|+0.185482|[+0.155444, +0.217408]|14/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.023578|
|Oracle 归一化效率 ↑|本文方法|no_offline_rss|14/70/6|0.781393|0.740856|+0.040537|[+0.013076, +0.067927]|13/0/1|cl_inter/two_vehicle_unprotected_left_turn -0.003014|
|Oracle 归一化效率 ↑|本文方法|online_rank_rss|14/70/6|0.781393|0.785030|-0.003637|[-0.007352, +0.000069]|3/0/11|ccppo_round/two_vehicle_unprotected_left_turn -0.023393|
|Oracle 归一化效率 ↑|本文方法|online_rss_gate|14/70/6|0.781393|0.781136|+0.000258|[-0.007051, +0.007223]|6/0/8|ccppo_round/two_vehicle_unprotected_left_turn -0.028695|
|Oracle 归一化效率 ↑|本文方法|prob_ucb|14/70/6|0.781393|0.781715|-0.000321|[-0.002195, +0.001516]|7/0/7|md_ppo_hist/ramp_arrival_strata -0.014771|
|C(100) ↑|本文方法|flat_uniform|14/70/6|53.577778|53.411111|+0.166667|[-0.188889, +0.600000]|7/3/4|ccppo_round/two_vehicle_unprotected_left_turn -1.000000|
|C(100) ↑|本文方法|full_var_lq|14/70/6|53.577778|53.577778|+0.000000|[-0.177778, +0.166667]|3/6/5|cbf_qp/ramp_arrival_strata -0.800000|
|C(100) ↑|本文方法|latent_greedy|14/70/6|53.577778|53.011111|+0.566667|[+0.211111, +0.977778]|8/2/4|md_ppo_hist/two_vehicle_t_junction_merge -1.800000|
|C(100) ↑|本文方法|lse_straddle|14/70/6|53.577778|37.733333|+15.844444|[+12.011111, +19.555556]|14/0/0|ccppo_round/two_vehicle_unprotected_left_turn +1.200000|
|C(100) ↑|本文方法|no_offline_rss|14/70/6|53.577778|50.488889|+3.088889|[+0.777778, +5.733333]|9/3/2|di_drive_macro_dqn/two_vehicle_unprotected_left_turn -0.400000|
|C(100) ↑|本文方法|online_rank_rss|14/70/6|53.577778|53.588889|-0.011111|[-0.222222, +0.177778]|5/3/6|cbf_qp/ramp_arrival_strata -0.800000|
|C(100) ↑|本文方法|online_rss_gate|14/70/6|53.577778|53.200000|+0.377778|[-0.011111, +0.888889]|8/2/4|cbf_qp/ramp_arrival_strata -3.400000|
|C(100) ↑|本文方法|prob_ucb|14/70/6|53.577778|53.588889|-0.011111|[-0.288889, +0.200000]|4/4/6|ccppo_round/two_vehicle_unprotected_left_turn -1.400000|
|C ↑|本文方法|flat_uniform|14/70/6|65.633333|65.600000|+0.033333|[-0.022222, +0.111111]|2/11/1|md_ppo_hist/ramp_arrival_strata -0.200000|
|C ↑|本文方法|full_var_lq|14/70/6|65.633333|65.600000|+0.033333|[+0.011111, +0.055556]|3/11/0|cbf_qp/ramp_arrival_strata +0.000000|
|C ↑|本文方法|latent_greedy|14/70/6|65.633333|65.600000|+0.033333|[-0.022222, +0.088889]|2/10/2|di_drive_macro_dqn/two_vehicle_t_junction_merge -0.200000|
|C ↑|本文方法|lse_straddle|14/70/6|65.633333|58.188889|+7.444444|[+4.144444, +10.288889]|12/2/0|ccppo_round/two_vehicle_unprotected_left_turn +0.000000|
|C ↑|本文方法|no_offline_rss|14/70/6|65.633333|64.488889|+1.144444|[+0.133333, +2.300000]|6/7/1|md_ppo_hist/two_vehicle_t_junction_merge -0.800000|
|C ↑|本文方法|online_rank_rss|14/70/6|65.633333|65.611111|+0.022222|[+0.000000, +0.044444]|2/12/0|cbf_qp/ramp_arrival_strata +0.000000|
|C ↑|本文方法|online_rss_gate|14/70/6|65.633333|65.511111|+0.122222|[+0.011111, +0.277778]|4/9/1|di_drive_macro_dqn/two_vehicle_t_junction_merge -0.200000|
|C ↑|本文方法|prob_ucb|14/70/6|65.633333|65.677778|-0.044444|[-0.133333, +0.000000]|1/10/3|md_ppo_hist/two_vehicle_t_junction_merge -0.400000|
|NLL ↓|本文方法|flat_uniform|14/70/6|0.122712|0.119048|+0.003664|[+0.003376, +0.003949]|0/0/14|cbf_qp/two_vehicle_t_junction_merge +0.006038|
|NLL ↓|本文方法|full_var_lq|14/70/6|0.122712|0.122712|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|
|NLL ↓|本文方法|latent_greedy|14/70/6|0.122712|0.122712|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|
|NLL ↓|本文方法|lse_straddle|14/70/6|0.122712|0.122712|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|
|NLL ↓|本文方法|no_offline_rss|14/70/6|0.122712|0.131605|-0.008893|[-0.011286, -0.006561]|12/0/2|md_ppo_hist/two_vehicle_unprotected_left_turn +0.001122|
|NLL ↓|本文方法|online_rank_rss|14/70/6|0.122712|0.118580|+0.004132|[+0.002220, +0.006375]|2/0/12|cbf_qp/ramp_arrival_strata +0.019667|
|NLL ↓|本文方法|online_rss_gate|14/70/6|0.122712|0.134729|-0.012017|[-0.025117, +0.001084]|11/0/3|cbf_qp/ramp_arrival_strata +0.027220|
|NLL ↓|本文方法|prob_ucb|14/70/6|0.122712|0.122712|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|flat_uniform|14/70/6|0.034364|0.034233|+0.000130|[+0.000018, +0.000235]|4/0/10|md_ppo_hist/two_vehicle_unprotected_left_turn +0.000688|
|Brier ↓|本文方法|full_var_lq|14/70/6|0.034364|0.034364|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|latent_greedy|14/70/6|0.034364|0.034364|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|lse_straddle|14/70/6|0.034364|0.034364|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|
|Brier ↓|本文方法|no_offline_rss|14/70/6|0.034364|0.035549|-0.001186|[-0.001833, -0.000681]|11/0/3|md_ppo_hist/two_vehicle_unprotected_left_turn +0.001696|
|Brier ↓|本文方法|online_rank_rss|14/70/6|0.034364|0.033563|+0.000801|[+0.000124, +0.001514]|4/0/10|cbf_qp/ramp_arrival_strata +0.005389|
|Brier ↓|本文方法|online_rss_gate|14/70/6|0.034364|0.034381|-0.000018|[-0.002711, +0.002675]|7/0/7|cbf_qp/ramp_arrival_strata +0.007627|
|Brier ↓|本文方法|prob_ucb|14/70/6|0.034364|0.034364|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|flat_uniform|14/70/6|11.766667|11.766667|-0.000000|[-0.277778, +0.244444]|6/4/4|cl_inter/two_vehicle_unprotected_left_turn -0.600000|
|Top20 ↑|本文方法|full_var_lq|14/70/6|11.766667|11.766667|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|latent_greedy|14/70/6|11.766667|11.766667|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|lse_straddle|14/70/6|11.766667|11.766667|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|
|Top20 ↑|本文方法|no_offline_rss|14/70/6|11.766667|10.711111|+1.055556|[+0.077778, +2.077778]|10/1/3|md_ppo_hist/ramp_arrival_strata -2.000000|
|Top20 ↑|本文方法|online_rank_rss|14/70/6|11.766667|11.888889|-0.122222|[-1.045000, +1.288889]|2/1/11|cbf_qp/ramp_arrival_strata -3.800000|
|Top20 ↑|本文方法|online_rss_gate|14/70/6|11.766667|13.144444|-1.377778|[-2.133333, -0.688889]|2/0/12|cbf_qp/ramp_arrival_strata -6.800000|
|Top20 ↑|本文方法|prob_ucb|14/70/6|11.766667|11.766667|+0.000000|[+0.000000, +0.000000]|0/14/0|cbf_qp/ramp_arrival_strata +0.000000|


## B 确认去 MD-S2

至多一簇的任务 0 项。

|指标|左臂|右臂|任务/配对/ADS|左均值|右均值|差值|95% 区间|胜/平/负|最差任务与差值|
|---|---|---|---|---:|---:|---:|---|---|---|
|AURC ↑|本文方法|flat_uniform|10/50/6|0.722677|0.719340|+0.003337|[+0.001236, +0.005853]|8/0/2|ccppo_round/two_vehicle_t_junction_merge -0.000854|
|AURC ↑|本文方法|full_var_lq|10/50/6|0.722677|0.722767|-0.000090|[-0.001371, +0.001259]|4/0/6|md_ppo_hist/two_vehicle_t_junction_merge -0.002989|
|AURC ↑|本文方法|latent_greedy|10/50/6|0.722677|0.718659|+0.004018|[-0.001121, +0.009503]|6/0/4|md_ppo_hist/two_vehicle_t_junction_merge -0.009312|
|AURC ↑|本文方法|lse_straddle|10/50/6|0.722677|0.560386|+0.162291|[+0.127876, +0.199454]|10/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.022768|
|AURC ↑|本文方法|no_offline_rss|10/50/6|0.722677|0.701665|+0.021012|[+0.004568, +0.042160]|9/0/1|cl_inter/two_vehicle_unprotected_left_turn -0.002880|
|AURC ↑|本文方法|online_rank_rss|10/50/6|0.722677|0.725455|-0.002778|[-0.007612, +0.001093]|3/0/7|ccppo_round/two_vehicle_unprotected_left_turn -0.022589|
|AURC ↑|本文方法|online_rss_gate|10/50/6|0.722677|0.722485|+0.000192|[-0.007142, +0.006467]|5/0/5|ccppo_round/two_vehicle_unprotected_left_turn -0.027708|
|AURC ↑|本文方法|prob_ucb|10/50/6|0.722677|0.722171|+0.000507|[-0.002489, +0.003516]|5/0/5|ccppo_round/two_vehicle_unprotected_left_turn -0.012321|
|R(100) ↑|本文方法|flat_uniform|10/50/6|0.842944|0.841498|+0.001446|[-0.005219, +0.006932]|5/3/2|ccppo_round/two_vehicle_unprotected_left_turn -0.023810|
|R(100) ↑|本文方法|full_var_lq|10/50/6|0.842944|0.841947|+0.000997|[-0.002335, +0.004777]|2/5/3|frenet_lattice/two_vehicle_unprotected_left_turn -0.005556|
|R(100) ↑|本文方法|latent_greedy|10/50/6|0.842944|0.838411|+0.004534|[-0.003688, +0.012477]|6/2/2|md_ppo_hist/two_vehicle_t_junction_merge -0.026087|
|R(100) ↑|本文方法|lse_straddle|10/50/6|0.842944|0.617235|+0.225709|[+0.171264, +0.292565]|10/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.028571|
|R(100) ↑|本文方法|no_offline_rss|10/50/6|0.842944|0.818407|+0.024538|[+0.002112, +0.050760]|6/2/2|frenet_lattice/two_vehicle_unprotected_left_turn -0.005556|
|R(100) ↑|本文方法|online_rank_rss|10/50/6|0.842944|0.843316|-0.000372|[-0.004196, +0.002800]|3/3/4|ccppo_round/two_vehicle_unprotected_left_turn -0.014286|
|R(100) ↑|本文方法|online_rss_gate|10/50/6|0.842944|0.837614|+0.005331|[-0.002321, +0.013842]|5/2/3|ccppo_round/two_vehicle_t_junction_merge -0.010000|
|R(100) ↑|本文方法|prob_ucb|10/50/6|0.842944|0.843076|-0.000131|[-0.007619, +0.006251]|3/4/3|ccppo_round/two_vehicle_unprotected_left_turn -0.033333|
|R_UU(100) ↑|本文方法|flat_uniform|10/50/6|0.848205|0.849474|-0.001269|[-0.009393, +0.005902]|3/4/3|ccppo_round/two_vehicle_unprotected_left_turn -0.025806|
|R_UU(100) ↑|本文方法|full_var_lq|10/50/6|0.848205|0.847393|+0.000812|[-0.002828, +0.004256]|4/3/3|cbf_qp/two_vehicle_t_junction_merge -0.012000|
|R_UU(100) ↑|本文方法|latent_greedy|10/50/6|0.848205|0.841319|+0.006887|[-0.002910, +0.016209]|5/2/3|md_ppo_hist/two_vehicle_t_junction_merge -0.024242|
|R_UU(100) ↑|本文方法|lse_straddle|10/50/6|0.848205|0.622863|+0.225342|[+0.166885, +0.286517]|10/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.032258|
|R_UU(100) ↑|本文方法|no_offline_rss|10/50/6|0.848205|0.807080|+0.041125|[+0.015466, +0.066894]|5/4/1|di_drive_macro_dqn/two_vehicle_unprotected_left_turn -0.002597|
|R_UU(100) ↑|本文方法|online_rank_rss|10/50/6|0.848205|0.851472|-0.003267|[-0.005925, -0.000947]|2/2/6|cbf_qp/two_vehicle_t_junction_merge -0.020000|
|R_UU(100) ↑|本文方法|online_rss_gate|10/50/6|0.848205|0.840599|+0.007606|[-0.008667, +0.026694]|4/3/3|ccppo_round/two_vehicle_t_junction_merge -0.029412|
|R_UU(100) ↑|本文方法|prob_ucb|10/50/6|0.848205|0.849419|-0.001214|[-0.009841, +0.005993]|4/2/4|ccppo_round/two_vehicle_unprotected_left_turn -0.051613|
|Cluster Recall@100 ↑|本文方法|flat_uniform|10/50/6|0.884988|0.911154|-0.026166|[-0.055214, +0.000366]|1/5/4|ccppo_round/two_vehicle_unprotected_left_turn -0.133333|
|Cluster Recall@100 ↑|本文方法|full_var_lq|10/50/6|0.884988|0.889757|-0.004769|[-0.025974, +0.011667]|1/6/3|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Cluster Recall@100 ↑|本文方法|latent_greedy|10/50/6|0.884988|0.902974|-0.017985|[-0.033370, -0.003333]|0/6/4|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Cluster Recall@100 ↑|本文方法|lse_straddle|10/50/6|0.884988|0.917959|-0.032970|[-0.110626, +0.059890]|1/3/6|ccppo_round/two_vehicle_unprotected_left_turn -0.200000|
|Cluster Recall@100 ↑|本文方法|no_offline_rss|10/50/6|0.884988|0.904104|-0.019116|[-0.036832, -0.001667]|1/4/5|ccppo_round/two_vehicle_t_junction_merge -0.120000|
|Cluster Recall@100 ↑|本文方法|online_rank_rss|10/50/6|0.884988|0.900760|-0.015771|[-0.042353, +0.014469]|1/3/6|ccppo_round/two_vehicle_t_junction_merge -0.080000|
|Cluster Recall@100 ↑|本文方法|online_rss_gate|10/50/6|0.884988|0.915265|-0.030277|[-0.055833, -0.007792]|0/4/6|ccppo_round/two_vehicle_t_junction_merge -0.120000|
|Cluster Recall@100 ↑|本文方法|prob_ucb|10/50/6|0.884988|0.896308|-0.011320|[-0.036559, +0.014419]|2/3/5|cbf_qp/two_vehicle_t_junction_merge -0.085714|
|Oracle 归一化效率 ↑|本文方法|flat_uniform|10/50/6|0.803315|0.799675|+0.003640|[+0.001398, +0.006191]|8/0/2|ccppo_round/two_vehicle_t_junction_merge -0.000930|
|Oracle 归一化效率 ↑|本文方法|full_var_lq|10/50/6|0.803315|0.803400|-0.000085|[-0.001476, +0.001369]|4/0/6|md_ppo_hist/two_vehicle_t_junction_merge -0.003345|
|Oracle 归一化效率 ↑|本文方法|latent_greedy|10/50/6|0.803315|0.798898|+0.004417|[-0.001139, +0.010158]|6/0/4|md_ppo_hist/two_vehicle_t_junction_merge -0.010422|
|Oracle 归一化效率 ↑|本文方法|lse_straddle|10/50/6|0.803315|0.620744|+0.182571|[+0.140550, +0.225535]|10/0/0|ccppo_round/two_vehicle_unprotected_left_turn +0.023578|
|Oracle 归一化效率 ↑|本文方法|no_offline_rss|10/50/6|0.803315|0.780418|+0.022897|[+0.005332, +0.044919]|9/0/1|cl_inter/two_vehicle_unprotected_left_turn -0.003014|
|Oracle 归一化效率 ↑|本文方法|online_rank_rss|10/50/6|0.803315|0.806247|-0.002932|[-0.008095, +0.001238]|3/0/7|ccppo_round/two_vehicle_unprotected_left_turn -0.023393|
|Oracle 归一化效率 ↑|本文方法|online_rss_gate|10/50/6|0.803315|0.802818|+0.000497|[-0.007355, +0.007410]|5/0/5|ccppo_round/two_vehicle_unprotected_left_turn -0.028695|
|Oracle 归一化效率 ↑|本文方法|prob_ucb|10/50/6|0.803315|0.802590|+0.000726|[-0.002512, +0.003994]|5/0/5|ccppo_round/two_vehicle_unprotected_left_turn -0.012760|
|C(100) ↑|本文方法|flat_uniform|10/50/6|55.000000|54.833333|+0.166667|[-0.200000, +0.483333]|5/3/2|ccppo_round/two_vehicle_unprotected_left_turn -1.000000|
|C(100) ↑|本文方法|full_var_lq|10/50/6|55.000000|54.933333|+0.066667|[-0.166667, +0.333333]|2/5/3|frenet_lattice/two_vehicle_unprotected_left_turn -0.400000|
|C(100) ↑|本文方法|latent_greedy|10/50/6|55.000000|54.733333|+0.266667|[-0.283333, +0.816667]|6/2/2|md_ppo_hist/two_vehicle_t_junction_merge -1.800000|
|C(100) ↑|本文方法|lse_straddle|10/50/6|55.000000|39.366667|+15.633333|[+10.850000, +20.983333]|10/0/0|ccppo_round/two_vehicle_unprotected_left_turn +1.200000|
|C(100) ↑|本文方法|no_offline_rss|10/50/6|55.000000|53.616667|+1.383333|[+0.150000, +2.716667]|6/2/2|di_drive_macro_dqn/two_vehicle_unprotected_left_turn -0.400000|
|C(100) ↑|本文方法|online_rank_rss|10/50/6|55.000000|55.016667|-0.016667|[-0.233333, +0.183333]|3/3/4|di_drive_macro_dqn/two_vehicle_unprotected_left_turn -0.600000|
|C(100) ↑|本文方法|online_rss_gate|10/50/6|55.000000|54.583333|+0.416667|[-0.066667, +1.000000]|5/2/3|ccppo_round/two_vehicle_t_junction_merge -0.600000|
|C(100) ↑|本文方法|prob_ucb|10/50/6|55.000000|54.933333|+0.066667|[-0.300000, +0.450000]|3/4/3|ccppo_round/two_vehicle_unprotected_left_turn -1.400000|
|C ↑|本文方法|flat_uniform|10/50/6|66.133333|66.133333|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|C ↑|本文方法|full_var_lq|10/50/6|66.133333|66.133333|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|C ↑|本文方法|latent_greedy|10/50/6|66.133333|66.150000|-0.016667|[-0.050000, +0.000000]|0/9/1|di_drive_macro_dqn/two_vehicle_t_junction_merge -0.200000|
|C ↑|本文方法|lse_straddle|10/50/6|66.133333|60.050000|+6.083333|[+3.250000, +8.866667]|8/2/0|ccppo_round/two_vehicle_unprotected_left_turn +0.000000|
|C ↑|本文方法|no_offline_rss|10/50/6|66.133333|66.066667|+0.066667|[-0.150000, +0.300000]|2/7/1|md_ppo_hist/two_vehicle_t_junction_merge -0.800000|
|C ↑|本文方法|online_rank_rss|10/50/6|66.133333|66.133333|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|C ↑|本文方法|online_rss_gate|10/50/6|66.133333|66.116667|+0.016667|[-0.050000, +0.100000]|1/8/1|di_drive_macro_dqn/two_vehicle_t_junction_merge -0.200000|
|C ↑|本文方法|prob_ucb|10/50/6|66.133333|66.183333|-0.050000|[-0.116667, +0.000000]|0/8/2|md_ppo_hist/two_vehicle_t_junction_merge -0.400000|
|NLL ↓|本文方法|flat_uniform|10/50/6|0.112047|0.108113|+0.003933|[+0.003497, +0.004339]|0/0/10|cbf_qp/two_vehicle_t_junction_merge +0.006038|
|NLL ↓|本文方法|full_var_lq|10/50/6|0.112047|0.112047|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|NLL ↓|本文方法|latent_greedy|10/50/6|0.112047|0.112047|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|NLL ↓|本文方法|lse_straddle|10/50/6|0.112047|0.112047|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|NLL ↓|本文方法|no_offline_rss|10/50/6|0.112047|0.119730|-0.007683|[-0.009279, -0.006048]|8/0/2|md_ppo_hist/two_vehicle_unprotected_left_turn +0.001122|
|NLL ↓|本文方法|online_rank_rss|10/50/6|0.112047|0.108706|+0.003341|[+0.002122, +0.004652]|2/0/8|cbf_qp/two_vehicle_t_junction_merge +0.008209|
|NLL ↓|本文方法|online_rss_gate|10/50/6|0.112047|0.126391|-0.014345|[-0.028071, -0.000618]|8/0/2|cl_inter/two_vehicle_unprotected_left_turn +0.008962|
|NLL ↓|本文方法|prob_ucb|10/50/6|0.112047|0.112047|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Brier ↓|本文方法|flat_uniform|10/50/6|0.030731|0.030426|+0.000305|[+0.000190, +0.000431]|0/0/10|md_ppo_hist/two_vehicle_unprotected_left_turn +0.000688|
|Brier ↓|本文方法|full_var_lq|10/50/6|0.030731|0.030731|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Brier ↓|本文方法|latent_greedy|10/50/6|0.030731|0.030731|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Brier ↓|本文方法|lse_straddle|10/50/6|0.030731|0.030731|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Brier ↓|本文方法|no_offline_rss|10/50/6|0.030731|0.031721|-0.000990|[-0.001275, -0.000693]|8/0/2|md_ppo_hist/two_vehicle_unprotected_left_turn +0.001696|
|Brier ↓|本文方法|online_rank_rss|10/50/6|0.030731|0.030126|+0.000606|[+0.000100, +0.001108]|3/0/7|md_ppo_hist/two_vehicle_t_junction_merge +0.001611|
|Brier ↓|本文方法|online_rss_gate|10/50/6|0.030731|0.031937|-0.001206|[-0.004224, +0.001924]|7/0/3|cl_inter/two_vehicle_unprotected_left_turn +0.005138|
|Brier ↓|本文方法|prob_ucb|10/50/6|0.030731|0.030731|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Top20 ↑|本文方法|flat_uniform|10/50/6|12.900000|12.900000|-0.000000|[-0.266667, +0.216667]|4/3/3|cl_inter/two_vehicle_unprotected_left_turn -0.600000|
|Top20 ↑|本文方法|full_var_lq|10/50/6|12.900000|12.900000|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Top20 ↑|本文方法|latent_greedy|10/50/6|12.900000|12.900000|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Top20 ↑|本文方法|lse_straddle|10/50/6|12.900000|12.900000|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|
|Top20 ↑|本文方法|no_offline_rss|10/50/6|12.900000|11.983333|+0.916667|[+0.266667, +1.533333]|7/1/2|ccppo_round/two_vehicle_unprotected_left_turn -1.800000|
|Top20 ↑|本文方法|online_rank_rss|10/50/6|12.900000|12.666667|+0.233333|[-0.700000, +1.500000]|2/1/7|cbf_qp/two_vehicle_t_junction_merge -1.600000|
|Top20 ↑|本文方法|online_rss_gate|10/50/6|12.900000|13.633333|-0.733333|[-1.000000, -0.433333]|2/0/8|md_ppo_hist/two_vehicle_t_junction_merge -1.400000|
|Top20 ↑|本文方法|prob_ucb|10/50/6|12.900000|12.900000|+0.000000|[+0.000000, +0.000000]|0/10/0|cbf_qp/two_vehicle_t_junction_merge +0.000000|


## A 饱和

至多一簇的任务 0 项。

|指标|左臂|右臂|任务/配对/ADS|左均值|右均值|差值|95% 区间|胜/平/负|最差任务与差值|
|---|---|---|---|---:|---:|---:|---|---|---|
|AURC ↑|本文方法|flat_uniform|31/155/12|0.155693|0.155517|+0.000177|[-0.000141, +0.000583]|11/15/5|target_beam/cut_in_onset -0.001478|
|AURC ↑|本文方法|full_var_lq|31/155/12|0.155693|0.155845|-0.000152|[-0.000335, -0.000008]|4/17/10|target_nonlinear_trajectory/cut_out_rear_gap -0.002784|
|AURC ↑|本文方法|latent_greedy|31/155/12|0.155693|0.155938|-0.000245|[-0.000603, +0.000074]|5/15/11|target_beam/cut_in_onset -0.003404|
|AURC ↑|本文方法|no_offline_rss|31/155/12|0.155693|0.155081|+0.000612|[-0.000120, +0.001462]|11/13/7|online_mc_ppo/cut_in_onset -0.008741|
|AURC ↑|本文方法|online_rank_rss|31/155/12|0.155693|0.156025|-0.000332|[-0.000771, +0.000040]|6/16/9|target_nonlinear_trajectory/cut_out_rear_gap -0.006133|
|AURC ↑|本文方法|online_rss_gate|31/155/12|0.155693|0.156055|-0.000361|[-0.000952, +0.000074]|7/14/10|online_mc_ppo/cut_in_onset -0.012722|
|AURC ↑|本文方法|prob_ucb|31/155/12|0.155693|0.156118|-0.000425|[-0.001057, +0.000104]|10/14/7|target_nonlinear_trajectory/cut_out_rear_gap -0.007809|
|R(100) ↑|本文方法|flat_uniform|31/155/12|0.140086|0.140208|-0.000121|[-0.000598, +0.000210]|7/21/3|online_mc_ppo/cut_in_onset -0.010427|
|R(100) ↑|本文方法|full_var_lq|31/155/12|0.140086|0.140167|-0.000081|[-0.000258, +0.000051]|2/24/5|target_nonlinear_trajectory/cut_out_rear_gap -0.002809|
|R(100) ↑|本文方法|latent_greedy|31/155/12|0.140086|0.140233|-0.000146|[-0.000523, +0.000224]|3/22/6|target_fvdm_lane/cut_out_rear_gap -0.004651|
|R(100) ↑|本文方法|no_offline_rss|31/155/12|0.140086|0.139471|+0.000615|[-0.000368, +0.001651]|10/18/3|online_mc_ppo/cut_in_onset -0.015166|
|R(100) ↑|本文方法|online_rank_rss|31/155/12|0.140086|0.140237|-0.000150|[-0.000517, +0.000196]|4/20/7|target_nonlinear_trajectory/cut_out_rear_gap -0.003933|
|R(100) ↑|本文方法|online_rss_gate|31/155/12|0.140086|0.140293|-0.000206|[-0.000490, +0.000040]|5/18/8|online_mc_ppo/cut_in_onset -0.005687|
|R(100) ↑|本文方法|prob_ucb|31/155/12|0.140086|0.140424|-0.000338|[-0.000946, +0.000216]|6/18/7|target_fvdm_lane/cut_out_rear_gap -0.009302|
|R_UU(100) ↑|本文方法|flat_uniform|31/155/12|0.139952|0.141528|-0.001577|[-0.003970, +0.000900]|7/3/21|online_mc_ppo/cut_in_onset -0.045833|
|R_UU(100) ↑|本文方法|full_var_lq|31/155/12|0.139952|0.140479|-0.000528|[-0.001107, -0.000028]|10/6/15|target_ppo/cut_in_onset -0.006809|
|R_UU(100) ↑|本文方法|latent_greedy|31/155/12|0.139952|0.139301|+0.000651|[-0.001182, +0.002385]|18/4/9|target_ppo/cut_in_onset -0.018723|
|R_UU(100) ↑|本文方法|no_offline_rss|31/155/12|0.139952|0.139206|+0.000746|[-0.003834, +0.006687]|14/0/17|online_mc_ppo/cut_in_onset -0.050000|
|R_UU(100) ↑|本文方法|online_rank_rss|31/155/12|0.139952|0.139241|+0.000711|[-0.001452, +0.003436]|17/3/11|target_nonlinear_trajectory/cut_out_rear_gap -0.015707|
|R_UU(100) ↑|本文方法|online_rss_gate|31/155/12|0.139952|0.138726|+0.001225|[-0.001031, +0.003782]|15/1/15|social_attention_ddqn/car_following_braking_onset -0.014157|
|R_UU(100) ↑|本文方法|prob_ucb|31/155/12|0.139952|0.141141|-0.001189|[-0.003484, +0.001370]|15/1/15|target_ppo/cut_in_onset -0.018723|
|Cluster Recall@100 ↑|本文方法|flat_uniform|31/155/12|0.608233|0.617603|-0.009371|[-0.018481, -0.001271]|0/25/6|online_mc_ppo/cut_in_onset -0.126316|
|Cluster Recall@100 ↑|本文方法|full_var_lq|31/155/12|0.608233|0.607969|+0.000263|[-0.004031, +0.004687]|3/25/3|target_nonlinear_trajectory/cut_out_rear_gap -0.047619|
|Cluster Recall@100 ↑|本文方法|latent_greedy|31/155/12|0.608233|0.598733|+0.009499|[+0.002317, +0.016986]|10/20/1|target_ppo/cut_in_onset -0.031579|
|Cluster Recall@100 ↑|本文方法|no_offline_rss|31/155/12|0.608233|0.602327|+0.005905|[-0.010644, +0.023498]|9/13/9|online_mc_ppo/cut_in_onset -0.126316|
|Cluster Recall@100 ↑|本文方法|online_rank_rss|31/155/12|0.608233|0.614149|-0.005916|[-0.012737, -0.000494]|3/21/7|online_mc_ppo/cut_in_onset -0.136842|
|Cluster Recall@100 ↑|本文方法|online_rss_gate|31/155/12|0.608233|0.611528|-0.003295|[-0.013008, +0.005637]|5/16/10|target_fvdm_lane/car_following_braking_onset -0.066667|
|Cluster Recall@100 ↑|本文方法|prob_ucb|31/155/12|0.608233|0.613605|-0.005372|[-0.013907, +0.002412]|2/21/8|target_fvdm_lane/car_following_braking_onset -0.100000|
|Oracle 归一化效率 ↑|本文方法|flat_uniform|31/155/12|0.873159|0.872391|+0.000768|[-0.000305, +0.002087]|11/15/5|target_ppo/cut_in_onset -0.005611|
|Oracle 归一化效率 ↑|本文方法|full_var_lq|31/155/12|0.873159|0.873681|-0.000521|[-0.001070, -0.000085]|4/17/10|target_nonlinear_trajectory/cut_out_rear_gap -0.008969|
|Oracle 归一化效率 ↑|本文方法|latent_greedy|31/155/12|0.873159|0.874056|-0.000897|[-0.001891, -0.000034]|5/15/11|target_ppo/cut_in_onset -0.014148|
|Oracle 归一化效率 ↑|本文方法|no_offline_rss|31/155/12|0.873159|0.869759|+0.003401|[+0.000819, +0.006665]|11/13/7|online_mc_ppo/cut_in_onset -0.016692|
|Oracle 归一化效率 ↑|本文方法|online_rank_rss|31/155/12|0.873159|0.874194|-0.001034|[-0.002336, +0.000045]|6/16/9|target_nonlinear_trajectory/cut_out_rear_gap -0.019759|
|Oracle 归一化效率 ↑|本文方法|online_rss_gate|31/155/12|0.873159|0.874192|-0.001032|[-0.002593, +0.000295]|7/14/10|online_mc_ppo/cut_in_onset -0.024294|
|Oracle 归一化效率 ↑|本文方法|prob_ucb|31/155/12|0.873159|0.874340|-0.001181|[-0.003147, +0.000543]|10/14/7|target_nonlinear_trajectory/cut_out_rear_gap -0.025158|
|C(100) ↑|本文方法|flat_uniform|31/155/12|86.640278|86.631944|+0.008333|[-0.087500, +0.098611]|7/21/3|online_mc_ppo/cut_in_onset -2.200000|
|C(100) ↑|本文方法|full_var_lq|31/155/12|86.640278|86.684722|-0.044444|[-0.120833, +0.019444]|2/24/5|target_nonlinear_trajectory/cut_out_rear_gap -1.000000|
|C(100) ↑|本文方法|latent_greedy|31/155/12|86.640278|86.705556|-0.065278|[-0.180556, +0.037500]|3/22/6|target_nonlinear_trajectory/cut_out_rear_gap -1.600000|
|C(100) ↑|本文方法|no_offline_rss|31/155/12|86.640278|86.216667|+0.423611|[+0.097222, +0.852778]|10/18/3|online_mc_ppo/cut_in_onset -3.200000|
|C(100) ↑|本文方法|online_rank_rss|31/155/12|86.640278|86.668056|-0.027778|[-0.150000, +0.094444]|4/20/7|target_nonlinear_trajectory/cut_out_rear_gap -1.400000|
|C(100) ↑|本文方法|online_rss_gate|31/155/12|86.640278|86.738889|-0.098611|[-0.262535, +0.026389]|5/18/8|social_attention_ddqn/cut_in_onset -2.000000|
|C(100) ↑|本文方法|prob_ucb|31/155/12|86.640278|86.731944|-0.091667|[-0.316667, +0.125000]|6/18/7|social_attention_ddqn/cut_in_onset -2.600000|
|C ↑|本文方法|flat_uniform|31/155/12|182.281944|182.159722|+0.122222|[-0.133333, +0.398611]|7/20/4|target_ppo/cut_in_onset -1.800000|
|C ↑|本文方法|full_var_lq|31/155/12|182.281944|182.376389|-0.094444|[-0.201389, -0.013889]|2/23/6|target_nonlinear_trajectory/cut_out_rear_gap -2.000000|
|C ↑|本文方法|latent_greedy|31/155/12|182.281944|182.475000|-0.193056|[-0.384722, -0.037500]|3/21/7|target_ppo/cut_in_onset -3.000000|
|C ↑|本文方法|no_offline_rss|31/155/12|182.281944|181.568056|+0.713889|[+0.187500, +1.437535]|10/15/6|online_mc_ppo/cut_in_onset -1.600000|
|C ↑|本文方法|online_rank_rss|31/155/12|182.281944|182.543056|-0.261111|[-0.634757, +0.041667]|5/17/9|target_nonlinear_trajectory/cut_out_rear_gap -5.800000|
|C ↑|本文方法|online_rss_gate|31/155/12|182.281944|182.327778|-0.045833|[-0.218056, +0.133333]|7/17/7|social_attention_ddqn/cut_in_onset -2.400000|
|C ↑|本文方法|prob_ucb|31/155/12|182.281944|182.468056|-0.186111|[-0.456944, +0.072222]|9/17/5|target_nonlinear_trajectory/cut_out_rear_gap -4.000000|
|NLL ↓|本文方法|flat_uniform|31/155/12|0.304848|0.302267|+0.002582|[+0.000818, +0.004175]|8/0/23|continuous_sac/cut_in_onset +0.010479|
|NLL ↓|本文方法|full_var_lq|31/155/12|0.304848|0.304848|+0.000000|[+0.000000, +0.000000]|0/31/0|continuous_sac/cut_in_onset +0.000000|
|NLL ↓|本文方法|latent_greedy|31/155/12|0.304848|0.304848|+0.000000|[+0.000000, +0.000000]|0/31/0|continuous_sac/cut_in_onset +0.000000|
|NLL ↓|本文方法|no_offline_rss|31/155/12|0.304848|0.314253|-0.009404|[-0.013300, -0.005912]|26/0/5|social_attention_ddqn/cut_out_rear_gap +0.012617|
|NLL ↓|本文方法|online_rank_rss|31/155/12|0.304848|0.300252|+0.004597|[+0.002300, +0.007029]|8/0/23|target_fvdm_lane/cut_out_rear_gap +0.025310|
|NLL ↓|本文方法|online_rss_gate|31/155/12|0.304848|0.305656|-0.000807|[-0.012737, +0.008519]|12/0/19|target_fvdm_lane/cut_in_onset +0.033915|
|NLL ↓|本文方法|prob_ucb|31/155/12|0.304848|0.304848|+0.000000|[+0.000000, +0.000000]|0/31/0|continuous_sac/cut_in_onset +0.000000|
|Brier ↓|本文方法|flat_uniform|31/155/12|0.091152|0.090795|+0.000357|[-0.000127, +0.000784]|7/0/24|continuous_sac/cut_in_onset +0.004879|
|Brier ↓|本文方法|full_var_lq|31/155/12|0.091152|0.091152|+0.000000|[+0.000000, +0.000000]|0/31/0|continuous_sac/cut_in_onset +0.000000|
|Brier ↓|本文方法|latent_greedy|31/155/12|0.091152|0.091152|+0.000000|[+0.000000, +0.000000]|0/31/0|continuous_sac/cut_in_onset +0.000000|
|Brier ↓|本文方法|no_offline_rss|31/155/12|0.091152|0.093749|-0.002597|[-0.004256, -0.001172]|23/0/8|social_attention_ddqn/cut_out_rear_gap +0.005567|
|Brier ↓|本文方法|online_rank_rss|31/155/12|0.091152|0.089751|+0.001402|[+0.000676, +0.002183]|9/0/22|target_fvdm_lane/cut_out_rear_gap +0.007292|
|Brier ↓|本文方法|online_rss_gate|31/155/12|0.091152|0.091386|-0.000234|[-0.004900, +0.003015]|11/0/20|target_fvdm_lane/cut_in_onset +0.012492|
|Brier ↓|本文方法|prob_ucb|31/155/12|0.091152|0.091152|+0.000000|[+0.000000, +0.000000]|0/31/0|continuous_sac/cut_in_onset +0.000000|
|Top20 ↑|本文方法|flat_uniform|31/155/12|19.055556|18.994444|+0.061111|[-0.047222, +0.209722]|6/23/2|online_mc_ppo/cut_in_onset -1.200000|
|Top20 ↑|本文方法|full_var_lq|31/155/12|19.055556|19.055556|+0.000000|[+0.000000, +0.000000]|0/31/0|continuous_sac/cut_in_onset +0.000000|
|Top20 ↑|本文方法|latent_greedy|31/155/12|19.055556|19.055556|+0.000000|[+0.000000, +0.000000]|0/31/0|continuous_sac/cut_in_onset +0.000000|
|Top20 ↑|本文方法|no_offline_rss|31/155/12|19.055556|18.968056|+0.087500|[-0.111146, +0.284722]|9/18/4|social_attention_ddqn/cut_out_rear_gap -1.400000|
|Top20 ↑|本文方法|online_rank_rss|31/155/12|19.055556|19.090278|-0.034722|[-0.137500, +0.086111]|2/23/6|target_fvdm_lane/cut_out_rear_gap -1.200000|
|Top20 ↑|本文方法|online_rss_gate|31/155/12|19.055556|19.123611|-0.068056|[-0.145833, +0.001389]|4/20/7|social_attention_ddqn/cut_in_onset -1.400000|
|Top20 ↑|本文方法|prob_ucb|31/155/12|19.055556|19.055556|+0.000000|[+0.000000, +0.000000]|0/31/0|continuous_sac/cut_in_onset +0.000000|


## 真实换权


|指标|左臂|右臂|任务/配对/ADS|左均值|右均值|差值|95% 区间|胜/平/负|最差任务与差值|
|---|---|---|---|---:|---:|---:|---|---|---|
|Q90 ↓|本文方法|flat_uniform|18/18/3|766.138889|760.361111|+5.777778|[-1.250000, +15.083333]|5/9/4|ppo/cut_in_onset/R2 +194.000000|
|Q90 ↓|本文方法|latent_greedy|18/18/3|766.138889|765.555556|+0.583333|[-5.500000, +5.500000]|5/3/10|ppo/cut_out_rear_gap/R0 +66.000000|
|Q90 达成率 ↑|本文方法|flat_uniform|18/18/3|1.000000|1.000000|+0.000000|[+0.000000, +0.000000]|0/18/0|continuous_sac/cut_out_rear_gap/R0 +0.000000|
|Q90 达成率 ↑|本文方法|latent_greedy|18/18/3|1.000000|1.000000|+0.000000|[+0.000000, +0.000000]|0/18/0|continuous_sac/cut_out_rear_gap/R0 +0.000000|
|C(100) ↑|本文方法|flat_uniform|18/18/3|70.888889|70.833333|+0.055556|[-1.000000, +1.166667]|2/14/2|ppo/cut_out_rear_gap/R2 -3.000000|
|C(100) ↑|本文方法|latent_greedy|18/18/3|70.888889|70.972222|-0.083333|[-0.250000, +0.000000]|4/8/6|ppo/side_encroachment/R1 -4.000000|
|AUC@500 ↑|本文方法|flat_uniform|18/18/3|0.419325|0.421228|-0.001903|[-0.004638, +0.000014]|8/7/3|ppo/cut_in_onset/R2 -0.023297|
|AUC@500 ↑|本文方法|latent_greedy|18/18/3|0.419325|0.413420|+0.005904|[-0.000040, +0.012253]|12/1/5|ppo/side_encroachment/R1 -0.003704|
|新增@100 ↑|本文方法|flat_uniform|18/18/3|3.666667|3.833333|-0.166667|[-1.500000, +1.000000]|2/14/2|ppo/cut_out_rear_gap/R2 -4.000000|
|新增@100 ↑|本文方法|latent_greedy|18/18/3|3.666667|3.472222|+0.194444|[+0.000000, +0.583333]|4/11/3|ppo/side_encroachment/R1 -4.000000|
|付费查询 ↓|本文方法|flat_uniform|18/18/3|853.277778|854.833333|-1.555556|[-2.000000, -1.250000]|5/13/0|continuous_sac/cut_out_rear_gap/R0 +0.000000|
|付费查询 ↓|本文方法|latent_greedy|18/18/3|853.277778|850.250000|+3.027778|[+1.750000, +4.833333]|3/7/8|ppo/cut_out_rear_gap/R0 +66.000000|


## 换权且有新增


|指标|左臂|右臂|任务/配对/ADS|左均值|右均值|差值|95% 区间|胜/平/负|最差任务与差值|
|---|---|---|---|---:|---:|---:|---|---|---|
|Q90 ↓|本文方法|flat_uniform|15/15/3|806.462963|799.009259|+7.453704|[-1.250000, +20.111111]|5/6/4|ppo/cut_in_onset/R2 +194.000000|
|Q90 ↓|本文方法|latent_greedy|15/15/3|806.462963|805.268519|+1.194444|[-5.500000, +7.333333]|5/0/10|ppo/cut_out_rear_gap/R0 +66.000000|
|Q90 达成率 ↑|本文方法|flat_uniform|15/15/3|1.000000|1.000000|+0.000000|[+0.000000, +0.000000]|0/15/0|continuous_sac/cut_out_rear_gap/R0 +0.000000|
|Q90 达成率 ↑|本文方法|latent_greedy|15/15/3|1.000000|1.000000|+0.000000|[+0.000000, +0.000000]|0/15/0|continuous_sac/cut_out_rear_gap/R0 +0.000000|
|C(100) ↑|本文方法|flat_uniform|15/15/3|68.851852|68.666667|+0.185185|[-1.000000, +1.555556]|2/11/2|ppo/cut_out_rear_gap/R2 -3.000000|
|C(100) ↑|本文方法|latent_greedy|15/15/3|68.851852|68.962963|-0.111111|[-0.333333, +0.000000]|4/5/6|ppo/side_encroachment/R1 -4.000000|
|AUC@500 ↑|本文方法|flat_uniform|15/15/3|0.390734|0.392760|-0.002026|[-0.004638, +0.000014]|7/5/3|ppo/cut_in_onset/R2 -0.023297|
|AUC@500 ↑|本文方法|latent_greedy|15/15/3|0.390734|0.383484|+0.007250|[-0.000040, +0.016291]|10/1/4|ppo/side_encroachment/R1 -0.003704|
|新增@100 ↑|本文方法|flat_uniform|15/15/3|4.555556|4.611111|-0.055556|[-1.500000, +1.333333]|2/11/2|ppo/cut_out_rear_gap/R2 -4.000000|
|新增@100 ↑|本文方法|latent_greedy|15/15/3|4.555556|4.296296|+0.259259|[+0.000000, +0.777778]|4/8/3|ppo/side_encroachment/R1 -4.000000|
|付费查询 ↓|本文方法|flat_uniform|15/15/3|868.925926|870.638889|-1.712963|[-2.000000, -1.250000]|5/10/0|continuous_sac/cut_out_rear_gap/R0 +0.000000|
|付费查询 ↓|本文方法|latent_greedy|15/15/3|868.925926|865.361111|+3.564815|[+1.750000, +6.444444]|3/4/8|ppo/cut_out_rear_gap/R0 +66.000000|
