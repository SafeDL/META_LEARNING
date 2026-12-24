# 历史留一门控与主动搜索竞选

历史留一 96 折，每折同时排除留出 ADS 与验证具体场景。所有评估及选择进程仅开放历史输入。5 个共同种子为 11、23、37、53、71，前缀 20，A 预算 200，B 预算 180。M 为折内碰撞数。零碰撞折保留绝对命中，比例未定义。B-Covered 留出学习型，B-Mismatched 留出 Route-MPC (Hist)，后者仅一块。对 480 条冻结轨迹逐一核对顺序、标签、整份前缀外快照和冻结读数，漂移为 0。潜均值贪心与完整方差另对照 960 条历史轨迹。

共 5760 条轨迹、1113600 次付费查询，本次汇总与续跑墙钟 818.03 秒。每槽单线程，轮换首臂。AURC 从第 21 步起计，支撑外召回和 1.5 倍支撑半径单链接簇覆盖沿用历史协议。表中 ADS 等权，区别于原终验的折等权汇总，逐折冻结读数不变。

## 单因素与正交选择

在 91 个 M≥3 折上，按簇召回、支撑外召回与 AURC 相对冻结臂的等权平均增益选各类首名。组合只在汇总单因素后运行。增量行左侧为组合减门控，右侧为搜索减冻结，两者之差为交互。选择与评价共用历史折，区间为探索性描述。

- sparse_shrink 的综合增益为 -0.000638
- bounded_zero_gate 的综合增益为 -0.003321
- online_rank_rss 的综合增益为 +0.004010
- ens_mixture 的综合增益为 -0.025780
- risk_epig 的综合增益为 -0.115610
- gp_ids 的综合增益为 -0.027906
- 联合验证包括 online_rank_rss+ens_mixture、online_rank_rss+risk_epig

## 门控与一步前瞻

稀疏收缩按源先验期望碰撞总数 m 取 m/(m+1)，只缩小零标签时相对共享纯目标的优势。零标签封顶取两个纯目标对数似然的较大值。二者对命中均使用完整伯努利似然。因果秩复用逐步裕度预测与前缀中秩，碰撞 GP 保持单通道。

设 D 为已付费点，U 为未测点。固定当前 Laplace 曲率 W，条件协方差为 K_UU + diag(v_U) − K_UD (K_DD + diag(v_D) + W⁻¹)⁻¹ K_DU。两个不同未测点之间 diag(v_U) 的贡献为零，独立数值复核误差 0。这不意味着整体预测对块金不敏感。新观测的自方差 s² 含块金，且门控概率也依赖它。对新点二次展开，令 w=p(1−p)，由 Woodbury 公式得到均值增量 k(y−p)/(1+w s²)，方差减少 w k²/(1+w s²)。此处固定旧站点，精确对应一次局部二次更新，重新收敛的非线性 Laplace 后验可与它有差异。

候选最多 32 个，一半取最高混合风险，另一半取互斥的最大概率标准差。当前风险、最终查询概率和门控用精确 Gauss-Hermite 积分。两种假设反馈分别执行伯努利贝叶斯更新与 Fixed-Share，未来概率采用 σ(μ/√(1+πs²/8)) 的变化量加当前精确概率，限于概率范围。组合中的秩门控仅在真实付费反馈后加入裕度似然。

ENS 把余下 H−1 次查询近似为一次批量选择。对每种假设反馈，将剔除当前点的前 H−1 项概率总和减去同池原总和，按当前命中概率求期望后加即时概率。H 从 min(T,500) 减已付费数。纯 EPIG 按剩余点当前风险归一化加权，计算边际熵减期望条件熵，近似值可能为负。IDS 采用最高的概率均值加一个标准差（上限 1）减当前概率为遗憾，最小化遗憾平方除以非负分支互信息、截零 EPIG 和 1e−15 之和。终步均为概率贪心。

同一功能场景和逻辑场景内，历史与待测具体场景（测试用例）互斥。差值取左减右。先在任务内平均种子，再在功能场景内平均轮次或方向，最后按功能场景、ADS 逐层等权。95% 区间按 ADS 整块配对重抽 10,000 次，种子 202，单块区间未定义。胜平负按任务，容差 1e-12。受损任务与逐项差值见配套 JSON。无共同有效观测的指标省略。区间为逐项描述，未作多重检验裁决。耗时单位为秒，CPU 每进程单线程，墙钟含揭示等待，并发运行的时间不能相加。NLL、Brier、达标查询数、未越线比例、逃逸步数及成本越低越好。碰撞仅指登记压力分布下的用例。

冻结摘要 `05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a`。new_physical_calls = 0，nonfinite = 0，最大绝对复算误差 8.17124e-14。

## 付费回放成本

按所列回执汇总，查询为合计，秒数按轨迹平均，主存与显存取进程峰值。原生实测取封存记录，历史留一回放只计等效仿真时间。各不同规模合并计时。

|方法|轨迹|查询|适配 s|选例 s|墙钟 s|原生实测 s|等效仿真 s|主存 MiB|显存 MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|reducible_lq|480|92800|4.6613|0.8839|5.9762|0.0000|1661.1463|589.0859|0.0000|
|prob_ucb|480|92800|4.6849|1.0192|6.1290|0.0000|1663.4904|588.1562|0.0000|
|full_var_lq|480|92800|4.6801|0.8652|5.9769|0.0000|1661.1629|588.4648|0.0000|
|latent_greedy|480|92800|4.6669|0.8584|5.9614|0.0000|1660.5604|589.1094|0.0000|
|sparse_shrink|480|92800|4.6792|0.8794|5.9802|0.0000|1661.1723|588.8594|0.0000|
|bounded_zero_gate|480|92800|4.6605|0.8751|5.9520|0.0000|1661.1665|588.8555|0.0000|
|online_rank_rss|480|92800|5.5546|0.8897|6.9465|0.0000|1661.5142|588.4492|0.0000|
|ens_mixture|480|92800|4.6835|2.5386|7.6566|0.0000|1664.5027|589.2539|0.0000|
|risk_epig|480|92800|4.6274|2.5222|7.5703|0.0000|1707.4771|589.9609|0.0000|
|gp_ids|480|92800|4.6493|2.5690|7.6787|0.0000|1668.2592|589.5781|0.0000|
|online_rank_rss+ens_mixture|480|92800|3.2918|1.5314|5.1296|0.0000|1664.8783|582.5273|0.0000|
|online_rank_rss+risk_epig|480|92800|3.2422|1.4913|5.0465|0.0000|1706.5917|579.8945|0.0000|

## 全库 96 折

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|prob_ucb|reducible_lq|AURC|95/475/12|0.770359|0.777233|-0.006874 [-0.015969, +0.000445]|37/9/49|Beam-Search (Hist)/cut_out_rear_gap/0 -0.166000|
|full_var_lq|reducible_lq|AURC|95/475/12|0.776997|0.777233|-0.000236 [-0.001018, +0.000404]|39/16/40|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.011889|
|latent_greedy|reducible_lq|AURC|95/475/12|0.776908|0.777233|-0.000325 [-0.005483, +0.005624]|41/9/45|Linear-MPC (Hist)/cut_out_rear_gap/0 -0.064630|
|sparse_shrink|reducible_lq|AURC|95/475/12|0.776962|0.777233|-0.000271 [-0.001066, +0.000286]|27/48/20|Route-MPC (Hist)/MD-S2/1 -0.013860|
|bounded_zero_gate|reducible_lq|AURC|95/475/12|0.774720|0.777233|-0.002514 [-0.008025, +0.001606]|43/13/39|Route-MPC (Hist)/MD-S3/0 -0.101250|
|online_rank_rss|reducible_lq|AURC|95/475/12|0.779006|0.777233|+0.001773 [+0.000357, +0.003388]|48/9/38|Route-MPC (Hist)/MD-S1/0 -0.041250|
|ens_mixture|reducible_lq|AURC|95/475/12|0.749587|0.777233|-0.027647 [-0.052408, -0.009066]|23/3/69|PPO-Expert (Hist)/MD-S3/0 -0.665278|
|risk_epig|reducible_lq|AURC|95/475/12|0.622351|0.777233|-0.154883 [-0.189166, -0.117124]|2/0/93|CoPO (Hist)/MD-S2/1 -0.478424|
|gp_ids|reducible_lq|AURC|95/475/12|0.738511|0.777233|-0.038722 [-0.062539, -0.021324]|6/3/86|Route-MPC (Hist)/MD-S3/0 -0.722500|
|online_rank_rss+ens_mixture|reducible_lq|AURC|95/475/12|0.752867|0.777233|-0.024366 [-0.046708, -0.009184]|22/3/70|PPO-Expert (Hist)/MD-S3/0 -0.659583|
|online_rank_rss+risk_epig|reducible_lq|AURC|95/475/12|0.622196|0.777233|-0.155038 [-0.189222, -0.116804]|2/0/93|SAC-MD (Hist)/MD-S4/1 -0.450543|
|ens_mixture|prob_ucb|AURC|95/475/12|0.749587|0.770359|-0.020773 [-0.043387, -0.006055]|24/4/67|PPO-Expert (Hist)/MD-S3/0 -0.657500|
|risk_epig|prob_ucb|AURC|95/475/12|0.622351|0.770359|-0.148009 [-0.185001, -0.107140]|2/0/93|CoPO (Hist)/MD-S2/1 -0.476630|
|gp_ids|prob_ucb|AURC|95/475/12|0.738511|0.770359|-0.031848 [-0.048454, -0.019808]|7/3/85|Route-MPC (Hist)/MD-S3/0 -0.591250|
|online_rank_rss+ens_mixture|prob_ucb|AURC|95/475/12|0.752867|0.770359|-0.017492 [-0.038428, -0.004480]|21/5/69|PPO-Expert (Hist)/MD-S3/0 -0.651806|
|online_rank_rss+risk_epig|prob_ucb|AURC|95/475/12|0.622196|0.770359|-0.148164 [-0.184596, -0.106935]|2/0/93|SAC-MD (Hist)/MD-S4/1 -0.452663|
|online_rank_rss+ens_mixture|online_rank_rss|AURC|95/475/12|0.752867|0.779006|-0.026139 [-0.048947, -0.010354]|20/3/72|PPO-Expert (Hist)/MD-S3/0 -0.658750|
|online_rank_rss+ens_mixture|ens_mixture|AURC|95/475/12|0.752867|0.749587|+0.003281 [-0.002231, +0.009807]|44/5/46|SAC-MD (Hist)/MD-S2/0 -0.067121|
|online_rank_rss+risk_epig|online_rank_rss|AURC|95/475/12|0.622196|0.779006|-0.156811 [-0.191331, -0.118777]|2/0/93|SAC-MD (Hist)/MD-S4/1 -0.451087|
|online_rank_rss+risk_epig|risk_epig|AURC|95/475/12|0.622196|0.622351|-0.000155 [-0.004022, +0.003758]|53/0/42|Beam-Search (Hist)/cut_out_rear_gap/0 -0.087333|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|AURC|95/475/12|-0.026139|-0.027647|+0.001508 [-0.003971, +0.007707]|45/8/42|SAC-MD (Hist)/MD-S2/0 -0.090265|
|online_rank_rss+risk_epig 增量|risk_epig 增量|AURC|95/475/12|-0.156811|-0.154883|-0.001928 [-0.005869, +0.002013]|52/0/43|UCT (Hist)/cut_out_rear_gap/1 -0.071778|
|prob_ucb|reducible_lq|R(100)|95/475/12|0.839902|0.852876|-0.012975 [-0.033924, +0.002648]|17/55/23|Beam-Search (Hist)/cut_out_rear_gap/0 -0.440000|
|full_var_lq|reducible_lq|R(100)|95/475/12|0.851793|0.852876|-0.001084 [-0.002089, -0.000008]|5/72/18|Route-MPC (Hist)/MD-S2/1 -0.042105|
|latent_greedy|reducible_lq|R(100)|95/475/12|0.849425|0.852876|-0.003452 [-0.009280, +0.002378]|13/66/16|PPO-Expert (Hist)/MD-S1/1 -0.168000|
|sparse_shrink|reducible_lq|R(100)|95/475/12|0.852380|0.852876|-0.000496 [-0.001652, +0.000216]|3/90/2|Route-MPC (Hist)/MD-S2/1 -0.049123|
|bounded_zero_gate|reducible_lq|R(100)|95/475/12|0.846912|0.852876|-0.005965 [-0.017062, +0.000577]|7/74/14|Beam-Search (Hist)/cut_out_rear_gap/0 -0.440000|
|online_rank_rss|reducible_lq|R(100)|95/475/12|0.851763|0.852876|-0.001113 [-0.004169, +0.001315]|12/64/19|Beam-Search (Hist)/cut_out_rear_gap/0 -0.120000|
|ens_mixture|reducible_lq|R(100)|95/475/12|0.807800|0.852876|-0.045076 [-0.081871, -0.015502]|7/40/48|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|R(100)|95/475/12|0.654586|0.852876|-0.198290 [-0.246873, -0.147955]|1/2/92|Route-MPC (Hist)/MD-S3/1 -0.600000|
|gp_ids|reducible_lq|R(100)|95/475/12|0.792703|0.852876|-0.060173 [-0.104171, -0.027816]|6/33/56|Route-MPC (Hist)/MD-S3/0 -1.000000|
|online_rank_rss+ens_mixture|reducible_lq|R(100)|95/475/12|0.811624|0.852876|-0.041252 [-0.073679, -0.015215]|10/37/48|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|R(100)|95/475/12|0.657172|0.852876|-0.195704 [-0.242972, -0.146301]|1/2/92|Route-MPC (Hist)/MD-S3/1 -0.600000|
|ens_mixture|prob_ucb|R(100)|95/475/12|0.807800|0.839902|-0.032102 [-0.067963, -0.004288]|9/39/47|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|R(100)|95/475/12|0.654586|0.839902|-0.185315 [-0.236057, -0.134528]|1/2/92|CoPO (Hist)/MD-S2/1 -0.573913|
|gp_ids|prob_ucb|R(100)|95/475/12|0.792703|0.839902|-0.047199 [-0.081252, -0.023075]|5/34/56|Route-MPC (Hist)/MD-S3/0 -1.000000|
|online_rank_rss+ens_mixture|prob_ucb|R(100)|95/475/12|0.811624|0.839902|-0.028277 [-0.060616, -0.003345]|12/41/42|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|R(100)|95/475/12|0.657172|0.839902|-0.182729 [-0.232753, -0.132339]|1/2/92|CoPO (Hist)/MD-S2/1 -0.513043|
|online_rank_rss+ens_mixture|online_rank_rss|R(100)|95/475/12|0.811624|0.851763|-0.040139 [-0.071904, -0.015054]|8/39/48|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|R(100)|95/475/12|0.811624|0.807800|+0.003824 [-0.003469, +0.011443]|26/51/18|SAC-MD (Hist)/MD-S2/0 -0.145455|
|online_rank_rss+risk_epig|online_rank_rss|R(100)|95/475/12|0.657172|0.851763|-0.194591 [-0.241883, -0.145371]|1/2/92|Route-MPC (Hist)/MD-S3/1 -0.600000|
|online_rank_rss+risk_epig|risk_epig|R(100)|95/475/12|0.657172|0.654586|+0.002586 [-0.003370, +0.007831]|42/18/35|UCT (Hist)/cut_out_rear_gap/1 -0.066667|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R(100)|95/475/12|-0.040139|-0.045076|+0.004937 [-0.003474, +0.013140]|30/47/18|SAC-MD (Hist)/MD-S2/0 -0.230303|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R(100)|95/475/12|-0.194591|-0.198290|+0.003699 [-0.003348, +0.010771]|45/15/35|SAC-MD (Hist)/MD-S2/0 -0.096970|
|prob_ucb|reducible_lq|R_UU(100)|94/470/12|0.833833|0.845669|-0.011835 [-0.031362, +0.002497]|13/52/29|Beam-Search (Hist)/cut_out_rear_gap/0 -0.466667|
|full_var_lq|reducible_lq|R_UU(100)|94/470/12|0.844683|0.845669|-0.000986 [-0.002681, +0.001124]|8/67/19|Route-MPC (Hist)/MD-S2/1 -0.050980|
|latent_greedy|reducible_lq|R_UU(100)|94/470/12|0.843307|0.845669|-0.002362 [-0.008605, +0.004251]|12/57/25|PPO-Expert (Hist)/MD-S1/1 -0.173333|
|sparse_shrink|reducible_lq|R_UU(100)|94/470/12|0.844888|0.845669|-0.000780 [-0.002646, +0.000305]|2/90/2|Route-MPC (Hist)/MD-S2/1 -0.062745|
|bounded_zero_gate|reducible_lq|R_UU(100)|94/470/12|0.840058|0.845669|-0.005611 [-0.017927, +0.002013]|10/75/9|Beam-Search (Hist)/cut_out_rear_gap/0 -0.466667|
|online_rank_rss|reducible_lq|R_UU(100)|94/470/12|0.844741|0.845669|-0.000928 [-0.006186, +0.002990]|19/59/16|Beam-Search (Hist)/cut_out_rear_gap/0 -0.200000|
|ens_mixture|reducible_lq|R_UU(100)|94/470/12|0.789050|0.845669|-0.056619 [-0.102130, -0.019419]|7/42/45|Route-MPC (Hist)/MD-S3/1 -1.000000|
|risk_epig|reducible_lq|R_UU(100)|94/470/12|0.647024|0.845669|-0.198645 [-0.246807, -0.146709]|5/2/87|Route-MPC (Hist)/MD-S3/1 -0.600000|
|gp_ids|reducible_lq|R_UU(100)|94/470/12|0.777641|0.845669|-0.068028 [-0.120560, -0.029974]|11/30/53|Route-MPC (Hist)/MD-S3/0 -1.000000|
|online_rank_rss+ens_mixture|reducible_lq|R_UU(100)|94/470/12|0.791883|0.845669|-0.053786 [-0.094912, -0.020455]|8/42/44|Route-MPC (Hist)/MD-S3/1 -1.000000|
|online_rank_rss+risk_epig|reducible_lq|R_UU(100)|94/470/12|0.644285|0.845669|-0.201384 [-0.249843, -0.148488]|3/2/89|UCT (Hist)/cut_out_rear_gap/1 -0.600000|
|ens_mixture|prob_ucb|R_UU(100)|94/470/12|0.789050|0.833833|-0.044783 [-0.088624, -0.008972]|14/41/39|Route-MPC (Hist)/MD-S3/1 -1.000000|
|risk_epig|prob_ucb|R_UU(100)|94/470/12|0.647024|0.833833|-0.186810 [-0.236109, -0.137159]|4/3/87|Route-MPC (Hist)/MD-S3/1 -0.600000|
|gp_ids|prob_ucb|R_UU(100)|94/470/12|0.777641|0.833833|-0.056192 [-0.102429, -0.024687]|14/29/51|Route-MPC (Hist)/MD-S3/0 -1.000000|
|online_rank_rss+ens_mixture|prob_ucb|R_UU(100)|94/470/12|0.791883|0.833833|-0.041951 [-0.080947, -0.010656]|19/37/38|Route-MPC (Hist)/MD-S3/1 -1.000000|
|online_rank_rss+risk_epig|prob_ucb|R_UU(100)|94/470/12|0.644285|0.833833|-0.189549 [-0.239607, -0.138692]|3/4/87|Route-MPC (Hist)/MD-S3/1 -0.600000|
|online_rank_rss+ens_mixture|online_rank_rss|R_UU(100)|94/470/12|0.791883|0.844741|-0.052859 [-0.092847, -0.021553]|9/41/44|Route-MPC (Hist)/MD-S3/1 -1.000000|
|online_rank_rss+ens_mixture|ens_mixture|R_UU(100)|94/470/12|0.791883|0.789050|+0.002832 [-0.004146, +0.009866]|29/47/18|SAC-MD (Hist)/MD-S2/0 -0.160000|
|online_rank_rss+risk_epig|online_rank_rss|R_UU(100)|94/470/12|0.644285|0.844741|-0.200457 [-0.247860, -0.149432]|2/2/90|UCT (Hist)/cut_out_rear_gap/1 -0.600000|
|online_rank_rss+risk_epig|risk_epig|R_UU(100)|94/470/12|0.644285|0.647024|-0.002739 [-0.011160, +0.003864]|39/13/42|UCT (Hist)/cut_out_rear_gap/1 -0.160000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R_UU(100)|94/470/12|-0.052859|-0.056619|+0.003760 [-0.004037, +0.011927]|28/45/21|SAC-MD (Hist)/MD-S2/0 -0.248000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R_UU(100)|94/470/12|-0.200457|-0.198645|-0.001811 [-0.011949, +0.007787]|36/14/44|UCT (Hist)/cut_out_rear_gap/1 -0.160000|
|prob_ucb|reducible_lq|Cluster Recall@100|90/450/12|0.928655|0.936003|-0.007349 [-0.017699, +0.001102]|14/64/12|PPO (Hist)/cut_out_rear_gap/0 -0.256000|
|full_var_lq|reducible_lq|Cluster Recall@100|90/450/12|0.939809|0.936003|+0.003806 [-0.001302, +0.012592]|4/83/3|Linear-MPC (Hist)/cut_out_rear_gap/1 -0.040000|
|latent_greedy|reducible_lq|Cluster Recall@100|90/450/12|0.936362|0.936003|+0.000358 [-0.007343, +0.011247]|11/65/14|PPO (Hist)/cut_out_rear_gap/0 -0.136000|
|sparse_shrink|reducible_lq|Cluster Recall@100|90/450/12|0.935587|0.936003|-0.000417 [-0.001250, +0.000000]|0/89/1|Linear-MPC (Hist)/cut_out_rear_gap/1 -0.040000|
|bounded_zero_gate|reducible_lq|Cluster Recall@100|90/450/12|0.932843|0.936003|-0.003161 [-0.011828, +0.002007]|6/80/4|Beam-Search (Hist)/cut_out_rear_gap/0 -0.200000|
|online_rank_rss|reducible_lq|Cluster Recall@100|90/450/12|0.948321|0.936003|+0.012318 [-0.003073, +0.038963]|12/68/10|PPO (Hist)/cut_out_rear_gap/0 -0.136000|
|ens_mixture|reducible_lq|Cluster Recall@100|90/450/12|0.912495|0.936003|-0.023508 [-0.061606, +0.006743]|14/55/21|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|Cluster Recall@100|90/450/12|0.931628|0.936003|-0.004375 [-0.044780, +0.037074]|24/48/18|Route-MPC (Hist)/MD-S3/1 -0.400000|
|gp_ids|reducible_lq|Cluster Recall@100|90/450/12|0.928491|0.936003|-0.007513 [-0.037344, +0.020338]|19/58/13|Route-MPC (Hist)/MD-S3/1 -0.400000|
|online_rank_rss+ens_mixture|reducible_lq|Cluster Recall@100|90/450/12|0.919432|0.936003|-0.016571 [-0.051827, +0.015031]|10/58/22|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|Cluster Recall@100|90/450/12|0.932224|0.936003|-0.003780 [-0.043816, +0.037517]|23/46/21|Route-MPC (Hist)/MD-S3/1 -0.400000|
|ens_mixture|prob_ucb|Cluster Recall@100|90/450/12|0.912495|0.928655|-0.016160 [-0.057383, +0.019449]|18/55/17|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|Cluster Recall@100|90/450/12|0.931628|0.928655|+0.002973 [-0.041793, +0.051098]|22/48/20|Route-MPC (Hist)/MD-S3/1 -0.400000|
|gp_ids|prob_ucb|Cluster Recall@100|90/450/12|0.928491|0.928655|-0.000164 [-0.034302, +0.035141]|19/60/11|Route-MPC (Hist)/MD-S3/1 -0.400000|
|online_rank_rss+ens_mixture|prob_ucb|Cluster Recall@100|90/450/12|0.919432|0.928655|-0.009223 [-0.048227, +0.029800]|16/54/20|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|Cluster Recall@100|90/450/12|0.932224|0.928655|+0.003569 [-0.040518, +0.051998]|21/46/23|Route-MPC (Hist)/MD-S3/1 -0.400000|
|online_rank_rss+ens_mixture|online_rank_rss|Cluster Recall@100|90/450/12|0.919432|0.948321|-0.028889 [-0.060134, -0.005319]|13/51/26|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|Cluster Recall@100|90/450/12|0.919432|0.912495|+0.006937 [-0.004946, +0.022245]|12/66/12|SAC-MD (Hist)/MD-S2/0 -0.200000|
|online_rank_rss+risk_epig|online_rank_rss|Cluster Recall@100|90/450/12|0.932224|0.948321|-0.016097 [-0.050922, +0.017282]|21/44/25|Route-MPC (Hist)/MD-S3/1 -0.400000|
|online_rank_rss+risk_epig|risk_epig|Cluster Recall@100|90/450/12|0.932224|0.931628|+0.000596 [-0.002938, +0.004103]|13/58/19|UCT (Hist)/cut_out_rear_gap/0 -0.066667|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Cluster Recall@100|90/450/12|-0.028889|-0.023508|-0.005381 [-0.026526, +0.013620]|12/65/13|Beam-Search (Hist)/cut_out_rear_gap/0 -0.400000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Cluster Recall@100|90/450/12|-0.016097|-0.004375|-0.011722 [-0.038302, +0.004796]|15/57/18|Beam-Search (Hist)/cut_out_rear_gap/0 -0.600000|
|prob_ucb|reducible_lq|NLL|96/480/12|0.218479|0.218479|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|NLL|96/480/12|0.218479|0.218479|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|NLL|96/480/12|0.218479|0.218479|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|NLL|96/480/12|0.218667|0.218479|+0.000188 [+0.000010, +0.000396]|26/0/70|PPO-Expert (Hist)/MD-S1/1 +0.002473|
|bounded_zero_gate|reducible_lq|NLL|96/480/12|0.225867|0.218479|+0.007387 [+0.004580, +0.010001]|12/0/84|Linear-MPC (Hist)/cut_in_onset/0 +0.027047|
|online_rank_rss|reducible_lq|NLL|96/480/12|0.214364|0.218479|-0.004115 [-0.004781, -0.003370]|82/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|ens_mixture|reducible_lq|NLL|96/480/12|0.218479|0.218479|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|NLL|96/480/12|0.218479|0.218479|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|NLL|96/480/12|0.218479|0.218479|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|NLL|96/480/12|0.214364|0.218479|-0.004115 [-0.004781, -0.003370]|82/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|reducible_lq|NLL|96/480/12|0.214364|0.218479|-0.004115 [-0.004781, -0.003370]|82/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|ens_mixture|prob_ucb|NLL|96/480/12|0.218479|0.218479|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|NLL|96/480/12|0.218479|0.218479|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|NLL|96/480/12|0.218479|0.218479|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|NLL|96/480/12|0.214364|0.218479|-0.004115 [-0.004781, -0.003370]|82/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|prob_ucb|NLL|96/480/12|0.214364|0.218479|-0.004115 [-0.004781, -0.003370]|82/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+ens_mixture|online_rank_rss|NLL|96/480/12|0.214364|0.214364|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|NLL|96/480/12|0.214364|0.218479|-0.004115 [-0.004781, -0.003370]|82/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|online_rank_rss|NLL|96/480/12|0.214364|0.214364|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|NLL|96/480/12|0.214364|0.218479|-0.004115 [-0.004781, -0.003370]|82/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|NLL|96/480/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|NLL|96/480/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|Brier|96/480/12|0.061279|0.061279|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|Brier|96/480/12|0.061279|0.061279|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|Brier|96/480/12|0.061279|0.061279|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|Brier|96/480/12|0.061302|0.061279|+0.000023 [-0.000039, +0.000088]|36/0/60|PPO-Expert (Hist)/MD-S3/0 +0.000645|
|bounded_zero_gate|reducible_lq|Brier|96/480/12|0.062337|0.061279|+0.001058 [+0.000112, +0.001874]|28/0/68|UCT (Hist)/side_encroachment/0 +0.008700|
|online_rank_rss|reducible_lq|Brier|96/480/12|0.060277|0.061279|-0.001002 [-0.001220, -0.000797]|75/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|ens_mixture|reducible_lq|Brier|96/480/12|0.061279|0.061279|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|Brier|96/480/12|0.061279|0.061279|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|Brier|96/480/12|0.061279|0.061279|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Brier|96/480/12|0.060277|0.061279|-0.001002 [-0.001220, -0.000797]|75/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+risk_epig|reducible_lq|Brier|96/480/12|0.060277|0.061279|-0.001002 [-0.001220, -0.000797]|75/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|ens_mixture|prob_ucb|Brier|96/480/12|0.061279|0.061279|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|Brier|96/480/12|0.061279|0.061279|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|Brier|96/480/12|0.061279|0.061279|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Brier|96/480/12|0.060277|0.061279|-0.001002 [-0.001220, -0.000797]|75/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+risk_epig|prob_ucb|Brier|96/480/12|0.060277|0.061279|-0.001002 [-0.001220, -0.000797]|75/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+ens_mixture|online_rank_rss|Brier|96/480/12|0.060277|0.060277|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Brier|96/480/12|0.060277|0.061279|-0.001002 [-0.001220, -0.000797]|75/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+risk_epig|online_rank_rss|Brier|96/480/12|0.060277|0.060277|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Brier|96/480/12|0.060277|0.061279|-0.001002 [-0.001220, -0.000797]|75/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Brier|96/480/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Brier|96/480/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|Top20|96/480/12|13.525000|13.525000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|Top20|96/480/12|13.525000|13.525000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|Top20|96/480/12|13.525000|13.525000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|Top20|96/480/12|13.535417|13.525000|+0.010417 [-0.004167, +0.029167]|6/88/2|Beam-Search (Hist)/cut_in_onset/1 -0.200000|
|bounded_zero_gate|reducible_lq|Top20|96/480/12|13.637500|13.525000|+0.112500 [+0.020833, +0.241667]|23/63/10|Beam-Search (Hist)/cut_in_onset/1 -1.000000|
|online_rank_rss|reducible_lq|Top20|96/480/12|13.672917|13.525000|+0.147917 [+0.029167, +0.300000]|28/59/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|ens_mixture|reducible_lq|Top20|96/480/12|13.525000|13.525000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|Top20|96/480/12|13.525000|13.525000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|Top20|96/480/12|13.525000|13.525000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Top20|96/480/12|13.672917|13.525000|+0.147917 [+0.029167, +0.300000]|28/59/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+risk_epig|reducible_lq|Top20|96/480/12|13.672917|13.525000|+0.147917 [+0.029167, +0.300000]|28/59/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|ens_mixture|prob_ucb|Top20|96/480/12|13.525000|13.525000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|Top20|96/480/12|13.525000|13.525000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|Top20|96/480/12|13.525000|13.525000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Top20|96/480/12|13.672917|13.525000|+0.147917 [+0.029167, +0.300000]|28/59/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+risk_epig|prob_ucb|Top20|96/480/12|13.672917|13.525000|+0.147917 [+0.029167, +0.300000]|28/59/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+ens_mixture|online_rank_rss|Top20|96/480/12|13.672917|13.672917|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Top20|96/480/12|13.672917|13.525000|+0.147917 [+0.029167, +0.300000]|28/59/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+risk_epig|online_rank_rss|Top20|96/480/12|13.672917|13.672917|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Top20|96/480/12|13.672917|13.525000|+0.147917 [+0.029167, +0.300000]|28/59/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Top20|96/480/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Top20|96/480/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/96/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|wall_s|96/480/12|6.129027|5.976248|+0.152779 [+0.098735, +0.218539]|20/0/76|Nonlinear-MPC (Hist)/cut_in_onset/1 +0.955306|
|full_var_lq|reducible_lq|wall_s|96/480/12|5.976870|5.976248|+0.000621 [-0.100966, +0.125375]|55/0/41|Nonlinear-MPC (Hist)/cut_in_onset/1 +1.426178|
|latent_greedy|reducible_lq|wall_s|96/480/12|5.961436|5.976248|-0.014812 [-0.141430, +0.118696]|52/0/44|PPO (Hist)/car_following_braking_onset/1 +1.724270|
|sparse_shrink|reducible_lq|wall_s|96/480/12|5.980237|5.976248|+0.003989 [-0.122985, +0.136085]|51/0/45|PPO (Hist)/car_following_braking_onset/1 +1.737161|
|bounded_zero_gate|reducible_lq|wall_s|96/480/12|5.951962|5.976248|-0.024286 [-0.129473, +0.086523]|52/0/44|PPO (Hist)/car_following_braking_onset/1 +1.350629|
|online_rank_rss|reducible_lq|wall_s|96/480/12|6.946549|5.976248|+0.970301 [+0.827877, +1.119033]|1/0/95|PPO (Hist)/car_following_braking_onset/1 +2.486084|
|ens_mixture|reducible_lq|wall_s|96/480/12|7.656593|5.976248|+1.680345 [+1.562823, +1.783651]|0/0/96|PPO (Hist)/car_following_braking_onset/1 +3.262221|
|risk_epig|reducible_lq|wall_s|96/480/12|7.570251|5.976248|+1.594003 [+1.501308, +1.673789]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +2.973878|
|gp_ids|reducible_lq|wall_s|96/480/12|7.678660|5.976248|+1.702412 [+1.631549, +1.753717]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +2.952511|
|online_rank_rss+ens_mixture|reducible_lq|wall_s|96/480/12|5.129578|5.976248|-0.846671 [-1.220934, -0.451656]|77/0/19|SAC-MD (Hist)/MD-S4/0 +1.323514|
|online_rank_rss+risk_epig|reducible_lq|wall_s|96/480/12|5.046458|5.976248|-0.929790 [-1.304434, -0.535004]|78/0/18|SAC-MD (Hist)/MD-S4/0 +1.175899|
|ens_mixture|prob_ucb|wall_s|96/480/12|7.656593|6.129027|+1.527566 [+1.408901, +1.636791]|0/0/96|PPO (Hist)/car_following_braking_onset/1 +2.851314|
|risk_epig|prob_ucb|wall_s|96/480/12|7.570251|6.129027|+1.441224 [+1.331129, +1.548895]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +2.779746|
|gp_ids|prob_ucb|wall_s|96/480/12|7.678660|6.129027|+1.549633 [+1.451167, +1.637460]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +2.758378|
|online_rank_rss+ens_mixture|prob_ucb|wall_s|96/480/12|5.129578|6.129027|-0.999450 [-1.394086, -0.584399]|81/0/15|SAC-MD (Hist)/MD-S4/0 +1.093750|
|online_rank_rss+risk_epig|prob_ucb|wall_s|96/480/12|5.046458|6.129027|-1.082569 [-1.477268, -0.666121]|83/0/13|SAC-MD (Hist)/MD-S4/0 +0.946134|
|online_rank_rss+ens_mixture|online_rank_rss|wall_s|96/480/12|5.129578|6.946549|-1.816971 [-2.271198, -1.332941]|96/0/0|PPO-Expert (Hist)/MD-S4/1 -0.030273|
|online_rank_rss+ens_mixture|ens_mixture|wall_s|96/480/12|5.129578|7.656593|-2.527016 [-2.890177, -2.135515]|96/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.650968|
|online_rank_rss+risk_epig|online_rank_rss|wall_s|96/480/12|5.046458|6.946549|-1.900091 [-2.358180, -1.413290]|95/0/1|PPO-Expert (Hist)/MD-S4/1 +0.113501|
|online_rank_rss+risk_epig|risk_epig|wall_s|96/480/12|5.046458|7.570251|-2.523793 [-2.881483, -2.144862]|96/0/0|SAC-MD (Hist)/MD-S4/0 -0.851531|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|wall_s|96/480/12|-1.816971|1.680345|-3.497317 [-3.970108, -2.998264]|96/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.972083|
|online_rank_rss+risk_epig 增量|risk_epig 增量|wall_s|96/480/12|-1.900091|1.594003|-3.494094 [-3.942195, -3.015818]|96/0/0|CoPO (Hist)/MD-S4/1 -1.285093|
|prob_ucb|reducible_lq|selection_s|96/480/12|1.019234|0.883864|+0.135371 [+0.123774, +0.147814]|0/0/96|Nonlinear-MPC (Hist)/cut_in_onset/1 +0.245981|
|full_var_lq|reducible_lq|selection_s|96/480/12|0.865153|0.883864|-0.018711 [-0.033848, +0.000727]|66/0/30|Nonlinear-MPC (Hist)/cut_in_onset/1 +0.179772|
|latent_greedy|reducible_lq|selection_s|96/480/12|0.858417|0.883864|-0.025447 [-0.045180, -0.005035]|66/0/30|PPO (Hist)/car_following_braking_onset/1 +0.241733|
|sparse_shrink|reducible_lq|selection_s|96/480/12|0.879446|0.883864|-0.004417 [-0.022675, +0.013554]|57/0/39|PPO (Hist)/car_following_braking_onset/1 +0.261492|
|bounded_zero_gate|reducible_lq|selection_s|96/480/12|0.875065|0.883864|-0.008799 [-0.023709, +0.007246]|56/0/40|PPO (Hist)/car_following_braking_onset/1 +0.206813|
|online_rank_rss|reducible_lq|selection_s|96/480/12|0.889723|0.883864|+0.005859 [-0.012713, +0.023506]|45/0/51|PPO (Hist)/car_following_braking_onset/1 +0.232427|
|ens_mixture|reducible_lq|selection_s|96/480/12|2.538561|0.883864|+1.654697 [+1.620120, +1.688300]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +1.979035|
|risk_epig|reducible_lq|selection_s|96/480/12|2.522241|0.883864|+1.638377 [+1.609552, +1.669138]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +1.982147|
|gp_ids|reducible_lq|selection_s|96/480/12|2.569004|0.883864|+1.685140 [+1.663044, +1.708537]|0/0/96|FVDM-Lane (Hist)/car_following_braking_onset/0 +1.944782|
|online_rank_rss+ens_mixture|reducible_lq|selection_s|96/480/12|1.531378|0.883864|+0.647515 [+0.618806, +0.671019]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +1.032556|
|online_rank_rss+risk_epig|reducible_lq|selection_s|96/480/12|1.491315|0.883864|+0.607452 [+0.575259, +0.637191]|0/0/96|FVDM-Lane (Hist)/car_following_braking_onset/0 +1.049814|
|ens_mixture|prob_ucb|selection_s|96/480/12|2.538561|1.019234|+1.519326 [+1.483062, +1.554788]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +1.888375|
|risk_epig|prob_ucb|selection_s|96/480/12|2.522241|1.019234|+1.503006 [+1.468321, +1.539620]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +1.891487|
|gp_ids|prob_ucb|selection_s|96/480/12|2.569004|1.019234|+1.549770 [+1.520176, +1.579386]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +1.851476|
|online_rank_rss+ens_mixture|prob_ucb|selection_s|96/480/12|1.531378|1.019234|+0.512144 [+0.484523, +0.537786]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +0.941896|
|online_rank_rss+risk_epig|prob_ucb|selection_s|96/480/12|1.491315|1.019234|+0.472081 [+0.440100, +0.503142]|0/0/96|Linear-MPC (Hist)/car_following_braking_onset/0 +0.914737|
|online_rank_rss+ens_mixture|online_rank_rss|selection_s|96/480/12|1.531378|0.889723|+0.641655 [+0.619856, +0.665073]|0/0/96|Beam-Search (Hist)/cut_in_onset/0 +1.035845|
|online_rank_rss+ens_mixture|ens_mixture|selection_s|96/480/12|1.531378|2.538561|-1.007182 [-1.039344, -0.975598]|96/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.362932|
|online_rank_rss+risk_epig|online_rank_rss|selection_s|96/480/12|1.491315|0.889723|+0.601592 [+0.572950, +0.630707]|0/0/96|FVDM-Lane (Hist)/car_following_braking_onset/0 +1.032514|
|online_rank_rss+risk_epig|risk_epig|selection_s|96/480/12|1.491315|2.522241|-1.030925 [-1.072211, -0.987782]|96/0/0|FVDM-Lane (Hist)/side_encroachment/0 -0.605021|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|selection_s|96/480/12|0.641655|1.654697|-1.013042 [-1.055248, -0.970734]|96/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.273836|
|online_rank_rss+risk_epig 增量|risk_epig 增量|selection_s|96/480/12|0.601592|1.638377|-1.036785 [-1.078340, -0.990861]|96/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.502724|
|prob_ucb|reducible_lq|adaptation_s|96/480/12|4.684862|4.661278|+0.023585 [-0.055698, +0.124354]|50/0/46|Nonlinear-MPC (Hist)/cut_in_onset/1 +1.267656|
|full_var_lq|reducible_lq|adaptation_s|96/480/12|4.680127|4.661278|+0.018849 [-0.103162, +0.178803]|51/0/45|Nonlinear-MPC (Hist)/cut_in_onset/1 +1.812598|
|latent_greedy|reducible_lq|adaptation_s|96/480/12|4.666883|4.661278|+0.005606 [-0.146525, +0.175732]|47/0/49|PPO (Hist)/car_following_braking_onset/1 +2.222567|
|sparse_shrink|reducible_lq|adaptation_s|96/480/12|4.679170|4.661278|+0.017892 [-0.134771, +0.183923]|48/0/48|PPO (Hist)/car_following_braking_onset/1 +2.229846|
|bounded_zero_gate|reducible_lq|adaptation_s|96/480/12|4.660544|4.661278|-0.000733 [-0.124577, +0.133646]|55/0/41|PPO (Hist)/car_following_braking_onset/1 +1.902747|
|online_rank_rss|reducible_lq|adaptation_s|96/480/12|5.554630|4.661278|+0.893352 [+0.725283, +1.067918]|5/0/91|PPO (Hist)/car_following_braking_onset/1 +2.889766|
|ens_mixture|reducible_lq|adaptation_s|96/480/12|4.683479|4.661278|+0.022201 [-0.104072, +0.126899]|44/0/52|PPO (Hist)/car_following_braking_onset/1 +1.809092|
|risk_epig|reducible_lq|adaptation_s|96/480/12|4.627392|4.661278|-0.033886 [-0.150343, +0.059908]|52/0/44|PPO (Hist)/car_following_braking_onset/1 +1.236486|
|gp_ids|reducible_lq|adaptation_s|96/480/12|4.649278|4.661278|-0.012000 [-0.077421, +0.034362]|51/0/45|Linear-MPC (Hist)/car_following_braking_onset/0 +1.015487|
|online_rank_rss+ens_mixture|reducible_lq|adaptation_s|96/480/12|3.291835|4.661278|-1.369443 [-1.735360, -0.980513]|94/0/2|SAC-MD (Hist)/MD-S4/0 +0.219693|
|online_rank_rss+risk_epig|reducible_lq|adaptation_s|96/480/12|3.242155|4.661278|-1.419122 [-1.796068, -1.025550]|94/0/2|SAC-MD (Hist)/MD-S4/0 +0.143111|
|ens_mixture|prob_ucb|adaptation_s|96/480/12|4.683479|4.684862|-0.001383 [-0.135200, +0.128111]|45/0/51|Linear-MPC (Hist)/car_following_braking_onset/0 +1.141887|
|risk_epig|prob_ucb|adaptation_s|96/480/12|4.627392|4.684862|-0.057470 [-0.198293, +0.081323]|50/0/46|UCT (Hist)/cut_in_onset/0 +1.250112|
|gp_ids|prob_ucb|adaptation_s|96/480/12|4.649278|4.684862|-0.035584 [-0.167902, +0.080326]|49/0/47|UCT (Hist)/cut_in_onset/0 +1.021027|
|online_rank_rss+ens_mixture|prob_ucb|adaptation_s|96/480/12|3.291835|4.684862|-1.393027 [-1.777374, -0.988771]|95/0/1|SAC-MD (Hist)/MD-S4/0 +0.191046|
|online_rank_rss+risk_epig|prob_ucb|adaptation_s|96/480/12|3.242155|4.684862|-1.442707 [-1.835353, -1.032124]|95/0/1|SAC-MD (Hist)/MD-S4/0 +0.114464|
|online_rank_rss+ens_mixture|online_rank_rss|adaptation_s|96/480/12|3.291835|5.554630|-2.262795 [-2.714301, -1.788372]|96/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.650668|
|online_rank_rss+ens_mixture|ens_mixture|adaptation_s|96/480/12|3.291835|4.683479|-1.391644 [-1.756418, -1.011569]|96/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.058267|
|online_rank_rss+risk_epig|online_rank_rss|adaptation_s|96/480/12|3.242155|5.554630|-2.312475 [-2.771929, -1.829831]|96/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.639387|
|online_rank_rss+risk_epig|risk_epig|adaptation_s|96/480/12|3.242155|4.627392|-1.385237 [-1.743590, -1.005101]|96/0/0|PPO-Expert (Hist)/MD-S4/0 -0.096066|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|adaptation_s|96/480/12|-2.262795|0.022201|-2.284996 [-2.772099, -1.784076]|95/0/1|Beam-Search (Hist)/cut_in_onset/0 +0.167882|
|online_rank_rss+risk_epig 增量|risk_epig 增量|adaptation_s|96/480/12|-2.312475|-0.033886|-2.278589 [-2.734196, -1.800261]|96/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.388883|

## 全部 M≥3

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|prob_ucb|reducible_lq|AURC|91/455/12|0.753054|0.759849|-0.006795 [-0.015409, +0.000182]|36/9/46|Beam-Search (Hist)/cut_out_rear_gap/0 -0.166000|
|full_var_lq|reducible_lq|AURC|91/455/12|0.759686|0.759849|-0.000164 [-0.000707, +0.000342]|38/16/37|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.011889|
|latent_greedy|reducible_lq|AURC|91/455/12|0.759508|0.759849|-0.000342 [-0.005908, +0.006358]|39/9/43|Linear-MPC (Hist)/cut_out_rear_gap/0 -0.064630|
|sparse_shrink|reducible_lq|AURC|91/455/12|0.759567|0.759849|-0.000283 [-0.001055, +0.000258]|26/48/17|Route-MPC (Hist)/MD-S2/1 -0.013860|
|bounded_zero_gate|reducible_lq|AURC|91/455/12|0.759140|0.759849|-0.000709 [-0.003816, +0.002158]|42/13/36|Beam-Search (Hist)/cut_out_rear_gap/0 -0.068889|
|online_rank_rss|reducible_lq|AURC|91/455/12|0.760640|0.759849|+0.000790 [-0.000455, +0.002068]|46/9/36|Beam-Search (Hist)/cut_out_rear_gap/0 -0.024889|
|ens_mixture|reducible_lq|AURC|91/455/12|0.735910|0.759849|-0.023939 [-0.049023, -0.006475]|21/3/67|PPO-Expert (Hist)/MD-S3/0 -0.665278|
|risk_epig|reducible_lq|AURC|91/455/12|0.600680|0.759849|-0.159169 [-0.190272, -0.125684]|0/0/91|CoPO (Hist)/MD-S2/1 -0.478424|
|gp_ids|reducible_lq|AURC|91/455/12|0.726369|0.759849|-0.033481 [-0.048264, -0.020533]|5/3/83|Beam-Search (Hist)/cut_out_rear_gap/0 -0.216222|
|online_rank_rss+ens_mixture|reducible_lq|AURC|91/455/12|0.735638|0.759849|-0.024211 [-0.047475, -0.007774]|20/3/68|PPO-Expert (Hist)/MD-S3/0 -0.659583|
|online_rank_rss+risk_epig|reducible_lq|AURC|91/455/12|0.601210|0.759849|-0.158639 [-0.189817, -0.124809]|0/0/91|SAC-MD (Hist)/MD-S4/1 -0.450543|
|ens_mixture|prob_ucb|AURC|91/455/12|0.735910|0.753054|-0.017144 [-0.039293, -0.004796]|22/4/65|PPO-Expert (Hist)/MD-S3/0 -0.657500|
|risk_epig|prob_ucb|AURC|91/455/12|0.600680|0.753054|-0.152374 [-0.185101, -0.118181]|0/0/91|CoPO (Hist)/MD-S2/1 -0.476630|
|gp_ids|prob_ucb|AURC|91/455/12|0.726369|0.753054|-0.026686 [-0.035733, -0.018620]|6/3/82|PPO-Expert (Hist)/MD-S3/0 -0.153333|
|online_rank_rss+ens_mixture|prob_ucb|AURC|91/455/12|0.735638|0.753054|-0.017416 [-0.038076, -0.005411]|19/5/67|PPO-Expert (Hist)/MD-S3/0 -0.651806|
|online_rank_rss+risk_epig|prob_ucb|AURC|91/455/12|0.601210|0.753054|-0.151844 [-0.184341, -0.117056]|0/0/91|SAC-MD (Hist)/MD-S4/1 -0.452663|
|online_rank_rss+ens_mixture|online_rank_rss|AURC|91/455/12|0.735638|0.760640|-0.025001 [-0.048423, -0.008383]|19/3/69|PPO-Expert (Hist)/MD-S3/0 -0.658750|
|online_rank_rss+ens_mixture|ens_mixture|AURC|91/455/12|0.735638|0.735910|-0.000272 [-0.003158, +0.002481]|40/5/46|SAC-MD (Hist)/MD-S2/0 -0.067121|
|online_rank_rss+risk_epig|online_rank_rss|AURC|91/455/12|0.601210|0.760640|-0.159429 [-0.191454, -0.125080]|0/0/91|SAC-MD (Hist)/MD-S4/1 -0.451087|
|online_rank_rss+risk_epig|risk_epig|AURC|91/455/12|0.601210|0.600680|+0.000530 [-0.003807, +0.005160]|51/0/40|Beam-Search (Hist)/cut_out_rear_gap/0 -0.087333|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|AURC|91/455/12|-0.025001|-0.023939|-0.001062 [-0.004610, +0.002166]|43/8/40|SAC-MD (Hist)/MD-S2/0 -0.090265|
|online_rank_rss+risk_epig 增量|risk_epig 增量|AURC|91/455/12|-0.159429|-0.159169|-0.000261 [-0.005099, +0.004989]|52/0/39|UCT (Hist)/cut_out_rear_gap/1 -0.071778|
|prob_ucb|reducible_lq|R(100)|91/455/12|0.814468|0.826110|-0.011642 [-0.031379, +0.002762]|17/52/22|Beam-Search (Hist)/cut_out_rear_gap/0 -0.440000|
|full_var_lq|reducible_lq|R(100)|91/455/12|0.824840|0.826110|-0.001270 [-0.002397, -0.000097]|5/68/18|Route-MPC (Hist)/MD-S2/1 -0.042105|
|latent_greedy|reducible_lq|R(100)|91/455/12|0.823897|0.826110|-0.002213 [-0.009080, +0.005750]|13/62/16|PPO-Expert (Hist)/MD-S1/1 -0.168000|
|sparse_shrink|reducible_lq|R(100)|91/455/12|0.825103|0.826110|-0.001007 [-0.003187, +0.000216]|3/86/2|Route-MPC (Hist)/MD-S2/1 -0.049123|
|bounded_zero_gate|reducible_lq|R(100)|91/455/12|0.819558|0.826110|-0.006552 [-0.017776, +0.000478]|7/70/14|Beam-Search (Hist)/cut_out_rear_gap/0 -0.440000|
|online_rank_rss|reducible_lq|R(100)|91/455/12|0.824862|0.826110|-0.001248 [-0.004306, +0.001214]|12/60/19|Beam-Search (Hist)/cut_out_rear_gap/0 -0.120000|
|ens_mixture|reducible_lq|R(100)|91/455/12|0.789007|0.826110|-0.037103 [-0.072655, -0.011519]|7/38/46|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|R(100)|91/455/12|0.628782|0.826110|-0.197328 [-0.246185, -0.146217]|1/0/90|CoPO (Hist)/MD-S2/1 -0.573913|
|gp_ids|reducible_lq|R(100)|91/455/12|0.778138|0.826110|-0.047972 [-0.067394, -0.028323]|6/31/54|Beam-Search (Hist)/cut_out_rear_gap/1 -0.400000|
|online_rank_rss+ens_mixture|reducible_lq|R(100)|91/455/12|0.790700|0.826110|-0.035410 [-0.066781, -0.011911]|10/35/46|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|R(100)|91/455/12|0.631492|0.826110|-0.194618 [-0.242426, -0.144492]|1/0/90|Beam-Search (Hist)/cut_out_rear_gap/1 -0.566667|
|ens_mixture|prob_ucb|R(100)|91/455/12|0.789007|0.814468|-0.025461 [-0.061399, +0.000017]|9/37/45|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|R(100)|91/455/12|0.628782|0.814468|-0.185686 [-0.236195, -0.134763]|1/0/90|CoPO (Hist)/MD-S2/1 -0.573913|
|gp_ids|prob_ucb|R(100)|91/455/12|0.778138|0.814468|-0.036331 [-0.049490, -0.023025]|5/32/54|Nonlinear-MPC (Hist)/cut_out_rear_gap/1 -0.223256|
|online_rank_rss+ens_mixture|prob_ucb|R(100)|91/455/12|0.790700|0.814468|-0.023768 [-0.056506, +0.000395]|12/39/40|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|R(100)|91/455/12|0.631492|0.814468|-0.182976 [-0.233028, -0.132539]|1/0/90|CoPO (Hist)/MD-S2/1 -0.513043|
|online_rank_rss+ens_mixture|online_rank_rss|R(100)|91/455/12|0.790700|0.824862|-0.034162 [-0.064864, -0.011506]|8/37/46|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|R(100)|91/455/12|0.790700|0.789007|+0.001693 [-0.004180, +0.007663]|24/49/18|SAC-MD (Hist)/MD-S2/0 -0.145455|
|online_rank_rss+risk_epig|online_rank_rss|R(100)|91/455/12|0.631492|0.824862|-0.193370 [-0.241543, -0.143367]|1/0/90|Beam-Search (Hist)/cut_out_rear_gap/1 -0.566667|
|online_rank_rss+risk_epig|risk_epig|R(100)|91/455/12|0.631492|0.628782|+0.002710 [-0.003244, +0.007932]|42/14/35|UCT (Hist)/cut_out_rear_gap/1 -0.066667|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R(100)|91/455/12|-0.034162|-0.037103|+0.002941 [-0.004356, +0.009970]|28/45/18|SAC-MD (Hist)/MD-S2/0 -0.230303|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R(100)|91/455/12|-0.193370|-0.197328|+0.003958 [-0.003168, +0.011002]|45/11/35|SAC-MD (Hist)/MD-S2/0 -0.096970|
|prob_ucb|reducible_lq|R_UU(100)|91/455/12|0.813231|0.826521|-0.013289 [-0.033739, +0.002350]|13/49/29|Beam-Search (Hist)/cut_out_rear_gap/0 -0.466667|
|full_var_lq|reducible_lq|R_UU(100)|91/455/12|0.825356|0.826521|-0.001164 [-0.003055, +0.001071]|8/64/19|Route-MPC (Hist)/MD-S2/1 -0.050980|
|latent_greedy|reducible_lq|R_UU(100)|91/455/12|0.825058|0.826521|-0.001462 [-0.008469, +0.006726]|12/54/25|PPO-Expert (Hist)/MD-S1/1 -0.173333|
|sparse_shrink|reducible_lq|R_UU(100)|91/455/12|0.825304|0.826521|-0.001216 [-0.003953, +0.000305]|2/87/2|Route-MPC (Hist)/MD-S2/1 -0.062745|
|bounded_zero_gate|reducible_lq|R_UU(100)|91/455/12|0.820428|0.826521|-0.006093 [-0.018523, +0.001980]|10/72/9|Beam-Search (Hist)/cut_out_rear_gap/0 -0.466667|
|online_rank_rss|reducible_lq|R_UU(100)|91/455/12|0.825442|0.826521|-0.001078 [-0.006328, +0.002912]|19/56/16|Beam-Search (Hist)/cut_out_rear_gap/0 -0.200000|
|ens_mixture|reducible_lq|R_UU(100)|91/455/12|0.785518|0.826521|-0.041002 [-0.075179, -0.014523]|7/41/43|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|R_UU(100)|91/455/12|0.632124|0.826521|-0.194396 [-0.244436, -0.141768]|5/1/85|CoPO (Hist)/MD-S2/1 -0.589474|
|gp_ids|reducible_lq|R_UU(100)|91/455/12|0.772684|0.826521|-0.053836 [-0.076956, -0.030690]|11/29/51|Beam-Search (Hist)/cut_out_rear_gap/0 -0.533333|
|online_rank_rss+ens_mixture|reducible_lq|R_UU(100)|91/455/12|0.786844|0.826521|-0.039676 [-0.068835, -0.016136]|8/41/42|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|R_UU(100)|91/455/12|0.629050|0.826521|-0.197471 [-0.247655, -0.143666]|3/1/87|UCT (Hist)/cut_out_rear_gap/1 -0.600000|
|ens_mixture|prob_ucb|R_UU(100)|91/455/12|0.785518|0.813231|-0.027713 [-0.062046, -0.002133]|14/40/37|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|R_UU(100)|91/455/12|0.632124|0.813231|-0.181107 [-0.233439, -0.129100]|4/2/85|CoPO (Hist)/MD-S2/1 -0.589474|
|gp_ids|prob_ucb|R_UU(100)|91/455/12|0.772684|0.813231|-0.040547 [-0.055734, -0.024901]|14/28/49|CoPO (Hist)/MD-S3/1 -0.242105|
|online_rank_rss+ens_mixture|prob_ucb|R_UU(100)|91/455/12|0.786844|0.813231|-0.026387 [-0.056304, -0.004394]|19/36/36|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|R_UU(100)|91/455/12|0.629050|0.813231|-0.184181 [-0.237178, -0.130311]|3/3/85|CoPO (Hist)/MD-S2/1 -0.536842|
|online_rank_rss+ens_mixture|online_rank_rss|R_UU(100)|91/455/12|0.786844|0.825442|-0.038598 [-0.066011, -0.017446]|9/40/42|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|R_UU(100)|91/455/12|0.786844|0.785518|+0.001326 [-0.005134, +0.008311]|28/45/18|SAC-MD (Hist)/MD-S2/0 -0.160000|
|online_rank_rss+risk_epig|online_rank_rss|R_UU(100)|91/455/12|0.629050|0.825442|-0.196392 [-0.245999, -0.144115]|2/1/88|UCT (Hist)/cut_out_rear_gap/1 -0.600000|
|online_rank_rss+risk_epig|risk_epig|R_UU(100)|91/455/12|0.629050|0.632124|-0.003075 [-0.011251, +0.003427]|39/10/42|UCT (Hist)/cut_out_rear_gap/1 -0.160000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R_UU(100)|91/455/12|-0.038598|-0.041002|+0.002405 [-0.004970, +0.010737]|27/43/21|SAC-MD (Hist)/MD-S2/0 -0.248000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R_UU(100)|91/455/12|-0.196392|-0.194396|-0.001996 [-0.012067, +0.007568]|36/11/44|UCT (Hist)/cut_out_rear_gap/1 -0.160000|
|prob_ucb|reducible_lq|Cluster Recall@100|89/445/12|0.928655|0.936003|-0.007349 [-0.017699, +0.001102]|14/63/12|PPO (Hist)/cut_out_rear_gap/0 -0.256000|
|full_var_lq|reducible_lq|Cluster Recall@100|89/445/12|0.939809|0.936003|+0.003806 [-0.001302, +0.012592]|4/82/3|Linear-MPC (Hist)/cut_out_rear_gap/1 -0.040000|
|latent_greedy|reducible_lq|Cluster Recall@100|89/445/12|0.936362|0.936003|+0.000358 [-0.007343, +0.011247]|11/64/14|PPO (Hist)/cut_out_rear_gap/0 -0.136000|
|sparse_shrink|reducible_lq|Cluster Recall@100|89/445/12|0.935587|0.936003|-0.000417 [-0.001250, +0.000000]|0/88/1|Linear-MPC (Hist)/cut_out_rear_gap/1 -0.040000|
|bounded_zero_gate|reducible_lq|Cluster Recall@100|89/445/12|0.932843|0.936003|-0.003161 [-0.011828, +0.002007]|6/79/4|Beam-Search (Hist)/cut_out_rear_gap/0 -0.200000|
|online_rank_rss|reducible_lq|Cluster Recall@100|89/445/12|0.948321|0.936003|+0.012318 [-0.003073, +0.038963]|12/67/10|PPO (Hist)/cut_out_rear_gap/0 -0.136000|
|ens_mixture|reducible_lq|Cluster Recall@100|89/445/12|0.923606|0.936003|-0.012397 [-0.044836, +0.010443]|14/55/20|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|Cluster Recall@100|89/445/12|0.942739|0.936003|+0.006736 [-0.026517, +0.042096]|24/48/17|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|gp_ids|reducible_lq|Cluster Recall@100|89/445/12|0.939602|0.936003|+0.003599 [-0.011812, +0.024622]|19/58/12|PPO (Hist)/cut_out_rear_gap/0 -0.208000|
|online_rank_rss+ens_mixture|reducible_lq|Cluster Recall@100|89/445/12|0.924988|0.936003|-0.011016 [-0.046704, +0.018945]|10/58/21|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|Cluster Recall@100|89/445/12|0.943335|0.936003|+0.007332 [-0.025530, +0.042709]|23/46/20|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|ens_mixture|prob_ucb|Cluster Recall@100|89/445/12|0.923606|0.928655|-0.005049 [-0.040947, +0.024173]|18/55/16|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|Cluster Recall@100|89/445/12|0.942739|0.928655|+0.014084 [-0.023551, +0.056938]|22/48/19|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|gp_ids|prob_ucb|Cluster Recall@100|89/445/12|0.939602|0.928655|+0.010947 [-0.008120, +0.039251]|19/60/10|Nonlinear-MPC (Hist)/cut_out_rear_gap/0 -0.166667|
|online_rank_rss+ens_mixture|prob_ucb|Cluster Recall@100|89/445/12|0.924988|0.928655|-0.003667 [-0.042745, +0.033773]|16/54/19|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|Cluster Recall@100|89/445/12|0.943335|0.928655|+0.014680 [-0.022667, +0.057742]|21/46/22|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|online_rank_rss+ens_mixture|online_rank_rss|Cluster Recall@100|89/445/12|0.924988|0.948321|-0.023333 [-0.053648, -0.001505]|13/51/25|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|Cluster Recall@100|89/445/12|0.924988|0.923606|+0.001382 [-0.006087, +0.012001]|11/66/12|SAC-MD (Hist)/MD-S2/0 -0.200000|
|online_rank_rss+risk_epig|online_rank_rss|Cluster Recall@100|89/445/12|0.943335|0.948321|-0.004986 [-0.032027, +0.022868]|21/44/24|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|online_rank_rss+risk_epig|risk_epig|Cluster Recall@100|89/445/12|0.943335|0.942739|+0.000596 [-0.002938, +0.004103]|13/57/19|UCT (Hist)/cut_out_rear_gap/0 -0.066667|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Cluster Recall@100|89/445/12|-0.023333|-0.012397|-0.010936 [-0.028482, +0.000299]|11/65/13|Beam-Search (Hist)/cut_out_rear_gap/0 -0.400000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Cluster Recall@100|89/445/12|-0.004986|0.006736|-0.011722 [-0.038302, +0.004796]|15/56/18|Beam-Search (Hist)/cut_out_rear_gap/0 -0.600000|
|prob_ucb|reducible_lq|NLL|91/455/12|0.229503|0.229503|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|NLL|91/455/12|0.229503|0.229503|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|NLL|91/455/12|0.229503|0.229503|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|NLL|91/455/12|0.229664|0.229503|+0.000161 [-0.000029, +0.000379]|26/0/65|PPO-Expert (Hist)/MD-S1/1 +0.002473|
|bounded_zero_gate|reducible_lq|NLL|91/455/12|0.236497|0.229503|+0.006994 [+0.003675, +0.009931]|12/0/79|Linear-MPC (Hist)/cut_in_onset/0 +0.027047|
|online_rank_rss|reducible_lq|NLL|91/455/12|0.225806|0.229503|-0.003697 [-0.004522, -0.002748]|77/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|ens_mixture|reducible_lq|NLL|91/455/12|0.229503|0.229503|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|NLL|91/455/12|0.229503|0.229503|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|NLL|91/455/12|0.229503|0.229503|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|NLL|91/455/12|0.225806|0.229503|-0.003697 [-0.004522, -0.002748]|77/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|reducible_lq|NLL|91/455/12|0.225806|0.229503|-0.003697 [-0.004522, -0.002748]|77/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|ens_mixture|prob_ucb|NLL|91/455/12|0.229503|0.229503|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|NLL|91/455/12|0.229503|0.229503|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|NLL|91/455/12|0.229503|0.229503|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|NLL|91/455/12|0.225806|0.229503|-0.003697 [-0.004522, -0.002748]|77/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|prob_ucb|NLL|91/455/12|0.225806|0.229503|-0.003697 [-0.004522, -0.002748]|77/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+ens_mixture|online_rank_rss|NLL|91/455/12|0.225806|0.225806|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|NLL|91/455/12|0.225806|0.229503|-0.003697 [-0.004522, -0.002748]|77/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|online_rank_rss|NLL|91/455/12|0.225806|0.225806|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|NLL|91/455/12|0.225806|0.229503|-0.003697 [-0.004522, -0.002748]|77/0/14|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|NLL|91/455/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|NLL|91/455/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|Brier|91/455/12|0.064726|0.064726|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|Brier|91/455/12|0.064726|0.064726|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|Brier|91/455/12|0.064726|0.064726|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|Brier|91/455/12|0.064743|0.064726|+0.000017 [-0.000047, +0.000085]|33/0/58|PPO-Expert (Hist)/MD-S3/0 +0.000645|
|bounded_zero_gate|reducible_lq|Brier|91/455/12|0.065798|0.064726|+0.001072 [+0.000151, +0.001873]|24/0/67|UCT (Hist)/side_encroachment/0 +0.008700|
|online_rank_rss|reducible_lq|Brier|91/455/12|0.063845|0.064726|-0.000880 [-0.001133, -0.000627]|70/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|ens_mixture|reducible_lq|Brier|91/455/12|0.064726|0.064726|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|Brier|91/455/12|0.064726|0.064726|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|Brier|91/455/12|0.064726|0.064726|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Brier|91/455/12|0.063845|0.064726|-0.000880 [-0.001133, -0.000627]|70/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+risk_epig|reducible_lq|Brier|91/455/12|0.063845|0.064726|-0.000880 [-0.001133, -0.000627]|70/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|ens_mixture|prob_ucb|Brier|91/455/12|0.064726|0.064726|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|Brier|91/455/12|0.064726|0.064726|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|Brier|91/455/12|0.064726|0.064726|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Brier|91/455/12|0.063845|0.064726|-0.000880 [-0.001133, -0.000627]|70/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+risk_epig|prob_ucb|Brier|91/455/12|0.063845|0.064726|-0.000880 [-0.001133, -0.000627]|70/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+ens_mixture|online_rank_rss|Brier|91/455/12|0.063845|0.063845|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Brier|91/455/12|0.063845|0.064726|-0.000880 [-0.001133, -0.000627]|70/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+risk_epig|online_rank_rss|Brier|91/455/12|0.063845|0.063845|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Brier|91/455/12|0.063845|0.064726|-0.000880 [-0.001133, -0.000627]|70/0/21|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Brier|91/455/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Brier|91/455/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|Top20|91/455/12|13.627083|13.627083|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|Top20|91/455/12|13.627083|13.627083|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|Top20|91/455/12|13.627083|13.627083|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|Top20|91/455/12|13.637500|13.627083|+0.010417 [-0.004167, +0.029167]|6/83/2|Beam-Search (Hist)/cut_in_onset/1 -0.200000|
|bounded_zero_gate|reducible_lq|Top20|91/455/12|13.756250|13.627083|+0.129167 [+0.025000, +0.266667]|23/58/10|Beam-Search (Hist)/cut_in_onset/1 -1.000000|
|online_rank_rss|reducible_lq|Top20|91/455/12|13.787500|13.627083|+0.160417 [+0.035417, +0.314635]|27/55/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|ens_mixture|reducible_lq|Top20|91/455/12|13.627083|13.627083|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|Top20|91/455/12|13.627083|13.627083|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|Top20|91/455/12|13.627083|13.627083|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Top20|91/455/12|13.787500|13.627083|+0.160417 [+0.035417, +0.314635]|27/55/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+risk_epig|reducible_lq|Top20|91/455/12|13.787500|13.627083|+0.160417 [+0.035417, +0.314635]|27/55/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|ens_mixture|prob_ucb|Top20|91/455/12|13.627083|13.627083|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|Top20|91/455/12|13.627083|13.627083|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|Top20|91/455/12|13.627083|13.627083|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Top20|91/455/12|13.787500|13.627083|+0.160417 [+0.035417, +0.314635]|27/55/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+risk_epig|prob_ucb|Top20|91/455/12|13.787500|13.627083|+0.160417 [+0.035417, +0.314635]|27/55/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+ens_mixture|online_rank_rss|Top20|91/455/12|13.787500|13.787500|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Top20|91/455/12|13.787500|13.627083|+0.160417 [+0.035417, +0.314635]|27/55/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+risk_epig|online_rank_rss|Top20|91/455/12|13.787500|13.787500|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Top20|91/455/12|13.787500|13.627083|+0.160417 [+0.035417, +0.314635]|27/55/9|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Top20|91/455/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Top20|91/455/12|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/91/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|wall_s|91/455/12|6.129571|5.978188|+0.151383 [+0.096059, +0.218313]|20/0/71|Nonlinear-MPC (Hist)/cut_in_onset/1 +0.955306|
|full_var_lq|reducible_lq|wall_s|91/455/12|5.983075|5.978188|+0.004887 [-0.097181, +0.128873]|53/0/38|Nonlinear-MPC (Hist)/cut_in_onset/1 +1.426178|
|latent_greedy|reducible_lq|wall_s|91/455/12|5.964083|5.978188|-0.014106 [-0.140962, +0.119396]|50/0/41|PPO (Hist)/car_following_braking_onset/1 +1.724270|
|sparse_shrink|reducible_lq|wall_s|91/455/12|5.981603|5.978188|+0.003415 [-0.122934, +0.135105]|47/0/44|PPO (Hist)/car_following_braking_onset/1 +1.737161|
|bounded_zero_gate|reducible_lq|wall_s|91/455/12|5.947878|5.978188|-0.030311 [-0.137006, +0.083395]|49/0/42|PPO (Hist)/car_following_braking_onset/1 +1.350629|
|online_rank_rss|reducible_lq|wall_s|91/455/12|6.957042|5.978188|+0.978854 [+0.838207, +1.123850]|1/0/90|PPO (Hist)/car_following_braking_onset/1 +2.486084|
|ens_mixture|reducible_lq|wall_s|91/455/12|7.657606|5.978188|+1.679418 [+1.565635, +1.779553]|0/0/91|PPO (Hist)/car_following_braking_onset/1 +3.262221|
|risk_epig|reducible_lq|wall_s|91/455/12|7.567818|5.978188|+1.589630 [+1.500060, +1.667285]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +2.973878|
|gp_ids|reducible_lq|wall_s|91/455/12|7.681788|5.978188|+1.703600 [+1.642191, +1.749797]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +2.952511|
|online_rank_rss+ens_mixture|reducible_lq|wall_s|91/455/12|5.122125|5.978188|-0.856063 [-1.225319, -0.470707]|74/0/17|SAC-MD (Hist)/MD-S4/0 +1.323514|
|online_rank_rss+risk_epig|reducible_lq|wall_s|91/455/12|5.040412|5.978188|-0.937776 [-1.304530, -0.551155]|75/0/16|SAC-MD (Hist)/MD-S4/0 +1.175899|
|ens_mixture|prob_ucb|wall_s|91/455/12|7.657606|6.129571|+1.528035 [+1.418378, +1.629062]|0/0/91|PPO (Hist)/car_following_braking_onset/1 +2.851314|
|risk_epig|prob_ucb|wall_s|91/455/12|7.567818|6.129571|+1.438247 [+1.339082, +1.538235]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +2.779746|
|gp_ids|prob_ucb|wall_s|91/455/12|7.681788|6.129571|+1.552217 [+1.465547, +1.630131]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +2.758378|
|online_rank_rss+ens_mixture|prob_ucb|wall_s|91/455/12|5.122125|6.129571|-1.007446 [-1.389591, -0.604447]|78/0/13|SAC-MD (Hist)/MD-S4/0 +1.093750|
|online_rank_rss+risk_epig|prob_ucb|wall_s|91/455/12|5.040412|6.129571|-1.089159 [-1.472289, -0.684328]|80/0/11|SAC-MD (Hist)/MD-S4/0 +0.946134|
|online_rank_rss+ens_mixture|online_rank_rss|wall_s|91/455/12|5.122125|6.957042|-1.834917 [-2.276943, -1.360079]|91/0/0|PPO-Expert (Hist)/MD-S4/1 -0.030273|
|online_rank_rss+ens_mixture|ens_mixture|wall_s|91/455/12|5.122125|7.657606|-2.535481 [-2.892300, -2.148447]|91/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.650968|
|online_rank_rss+risk_epig|online_rank_rss|wall_s|91/455/12|5.040412|6.957042|-1.916630 [-2.366427, -1.438940]|90/0/1|PPO-Expert (Hist)/MD-S4/1 +0.113501|
|online_rank_rss+risk_epig|risk_epig|wall_s|91/455/12|5.040412|7.567818|-2.527406 [-2.882522, -2.150411]|91/0/0|SAC-MD (Hist)/MD-S4/0 -0.851531|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|wall_s|91/455/12|-1.834917|1.679418|-3.514335 [-3.979104, -3.018908]|91/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.972083|
|online_rank_rss+risk_epig 增量|risk_epig 增量|wall_s|91/455/12|-1.916630|1.589630|-3.506260 [-3.947921, -3.035155]|91/0/0|CoPO (Hist)/MD-S4/1 -1.285093|
|prob_ucb|reducible_lq|selection_s|91/455/12|1.020852|0.883432|+0.137420 [+0.124861, +0.150503]|0/0/91|Nonlinear-MPC (Hist)/cut_in_onset/1 +0.245981|
|full_var_lq|reducible_lq|selection_s|91/455/12|0.865979|0.883432|-0.017452 [-0.032726, +0.001858]|62/0/29|Nonlinear-MPC (Hist)/cut_in_onset/1 +0.179772|
|latent_greedy|reducible_lq|selection_s|91/455/12|0.858393|0.883432|-0.025039 [-0.044645, -0.004901]|63/0/28|PPO (Hist)/car_following_braking_onset/1 +0.241733|
|sparse_shrink|reducible_lq|selection_s|91/455/12|0.879244|0.883432|-0.004188 [-0.022626, +0.013862]|54/0/37|PPO (Hist)/car_following_braking_onset/1 +0.261492|
|bounded_zero_gate|reducible_lq|selection_s|91/455/12|0.873646|0.883432|-0.009786 [-0.024821, +0.006343]|53/0/38|PPO (Hist)/car_following_braking_onset/1 +0.206813|
|online_rank_rss|reducible_lq|selection_s|91/455/12|0.888452|0.883432|+0.005020 [-0.012989, +0.022785]|43/0/48|PPO (Hist)/car_following_braking_onset/1 +0.232427|
|ens_mixture|reducible_lq|selection_s|91/455/12|2.534612|0.883432|+1.651180 [+1.618605, +1.683176]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +1.979035|
|risk_epig|reducible_lq|selection_s|91/455/12|2.515716|0.883432|+1.632285 [+1.605176, +1.662619]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +1.982147|
|gp_ids|reducible_lq|selection_s|91/455/12|2.568809|0.883432|+1.685378 [+1.663488, +1.708756]|0/0/91|FVDM-Lane (Hist)/car_following_braking_onset/0 +1.944782|
|online_rank_rss+ens_mixture|reducible_lq|selection_s|91/455/12|1.527848|0.883432|+0.644416 [+0.613950, +0.671049]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +1.032556|
|online_rank_rss+risk_epig|reducible_lq|selection_s|91/455/12|1.486834|0.883432|+0.603402 [+0.567060, +0.637188]|0/0/91|FVDM-Lane (Hist)/car_following_braking_onset/0 +1.049814|
|ens_mixture|prob_ucb|selection_s|91/455/12|2.534612|1.020852|+1.513760 [+1.479946, +1.548023]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +1.888375|
|risk_epig|prob_ucb|selection_s|91/455/12|2.515716|1.020852|+1.494864 [+1.461268, +1.531864]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +1.891487|
|gp_ids|prob_ucb|selection_s|91/455/12|2.568809|1.020852|+1.547957 [+1.517429, +1.578560]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +1.851476|
|online_rank_rss+ens_mixture|prob_ucb|selection_s|91/455/12|1.527848|1.020852|+0.506996 [+0.475175, +0.536502]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +0.941896|
|online_rank_rss+risk_epig|prob_ucb|selection_s|91/455/12|1.486834|1.020852|+0.465982 [+0.426727, +0.502588]|0/0/91|Linear-MPC (Hist)/car_following_braking_onset/0 +0.914737|
|online_rank_rss+ens_mixture|online_rank_rss|selection_s|91/455/12|1.527848|0.888452|+0.639396 [+0.616043, +0.664450]|0/0/91|Beam-Search (Hist)/cut_in_onset/0 +1.035845|
|online_rank_rss+ens_mixture|ens_mixture|selection_s|91/455/12|1.527848|2.534612|-1.006764 [-1.039281, -0.974575]|91/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.362932|
|online_rank_rss+risk_epig|online_rank_rss|selection_s|91/455/12|1.486834|0.888452|+0.598382 [+0.566982, +0.629169]|0/0/91|FVDM-Lane (Hist)/car_following_braking_onset/0 +1.032514|
|online_rank_rss+risk_epig|risk_epig|selection_s|91/455/12|1.486834|2.515716|-1.028882 [-1.069494, -0.985822]|91/0/0|FVDM-Lane (Hist)/side_encroachment/0 -0.605021|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|selection_s|91/455/12|0.639396|1.651180|-1.011784 [-1.053218, -0.970640]|91/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.273836|
|online_rank_rss+risk_epig 增量|risk_epig 增量|selection_s|91/455/12|0.598382|1.632285|-1.033902 [-1.073131, -0.989847]|91/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.502724|
|prob_ucb|reducible_lq|adaptation_s|91/455/12|4.689294|4.662654|+0.026640 [-0.054393, +0.127042]|47/0/44|Nonlinear-MPC (Hist)/cut_in_onset/1 +1.267656|
|full_var_lq|reducible_lq|adaptation_s|91/455/12|4.686543|4.662654|+0.023889 [-0.097845, +0.184472]|48/0/43|Nonlinear-MPC (Hist)/cut_in_onset/1 +1.812598|
|latent_greedy|reducible_lq|adaptation_s|91/455/12|4.671800|4.662654|+0.009146 [-0.141962, +0.177913]|44/0/47|PPO (Hist)/car_following_braking_onset/1 +2.222567|
|sparse_shrink|reducible_lq|adaptation_s|91/455/12|4.683680|4.662654|+0.021025 [-0.130873, +0.186469]|45/0/46|PPO (Hist)/car_following_braking_onset/1 +2.229846|
|bounded_zero_gate|reducible_lq|adaptation_s|91/455/12|4.662728|4.662654|+0.000073 [-0.121374, +0.131965]|52/0/39|PPO (Hist)/car_following_braking_onset/1 +1.902747|
|online_rank_rss|reducible_lq|adaptation_s|91/455/12|5.561736|4.662654|+0.899081 [+0.728971, +1.072546]|5/0/86|PPO (Hist)/car_following_braking_onset/1 +2.889766|
|ens_mixture|reducible_lq|adaptation_s|91/455/12|4.686996|4.662654|+0.024341 [-0.093767, +0.122541]|42/0/49|PPO (Hist)/car_following_braking_onset/1 +1.809092|
|risk_epig|reducible_lq|adaptation_s|91/455/12|4.630865|4.662654|-0.031789 [-0.133125, +0.055286]|50/0/41|PPO (Hist)/car_following_braking_onset/1 +1.236486|
|gp_ids|reducible_lq|adaptation_s|91/455/12|4.657970|4.662654|-0.004684 [-0.056108, +0.034589]|47/0/44|Linear-MPC (Hist)/car_following_braking_onset/0 +1.015487|
|online_rank_rss+ens_mixture|reducible_lq|adaptation_s|91/455/12|3.287301|4.662654|-1.375353 [-1.736014, -0.995524]|89/0/2|SAC-MD (Hist)/MD-S4/0 +0.219693|
|online_rank_rss+risk_epig|reducible_lq|adaptation_s|91/455/12|3.241583|4.662654|-1.421071 [-1.788499, -1.035990]|89/0/2|SAC-MD (Hist)/MD-S4/0 +0.143111|
|ens_mixture|prob_ucb|adaptation_s|91/455/12|4.686996|4.689294|-0.002299 [-0.128369, +0.122750]|44/0/47|Linear-MPC (Hist)/car_following_braking_onset/0 +1.141887|
|risk_epig|prob_ucb|adaptation_s|91/455/12|4.630865|4.689294|-0.058429 [-0.185716, +0.071767]|49/0/42|UCT (Hist)/cut_in_onset/0 +1.250112|
|gp_ids|prob_ucb|adaptation_s|91/455/12|4.657970|4.689294|-0.031324 [-0.157283, +0.078460]|46/0/45|UCT (Hist)/cut_in_onset/0 +1.021027|
|online_rank_rss+ens_mixture|prob_ucb|adaptation_s|91/455/12|3.287301|4.689294|-1.401993 [-1.776411, -1.010771]|90/0/1|SAC-MD (Hist)/MD-S4/0 +0.191046|
|online_rank_rss+risk_epig|prob_ucb|adaptation_s|91/455/12|3.241583|4.689294|-1.447711 [-1.832679, -1.048917]|90/0/1|SAC-MD (Hist)/MD-S4/0 +0.114464|
|online_rank_rss+ens_mixture|online_rank_rss|adaptation_s|91/455/12|3.287301|5.561736|-2.274434 [-2.722021, -1.805562]|91/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.650668|
|online_rank_rss+ens_mixture|ens_mixture|adaptation_s|91/455/12|3.287301|4.686996|-1.399694 [-1.760318, -1.021258]|91/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.058267|
|online_rank_rss+risk_epig|online_rank_rss|adaptation_s|91/455/12|3.241583|5.561736|-2.320153 [-2.776928, -1.839232]|91/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.639387|
|online_rank_rss+risk_epig|risk_epig|adaptation_s|91/455/12|3.241583|4.630865|-1.389282 [-1.745811, -1.012677]|91/0/0|PPO-Expert (Hist)/MD-S4/0 -0.096066|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|adaptation_s|91/455/12|-2.274434|0.024341|-2.298776 [-2.783405, -1.796292]|90/0/1|Beam-Search (Hist)/cut_in_onset/0 +0.167882|
|online_rank_rss+risk_epig 增量|risk_epig 增量|adaptation_s|91/455/12|-2.320153|-0.031789|-2.288363 [-2.743343, -1.810252]|91/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.388883|

## A M≥3

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|prob_ucb|reducible_lq|AURC|63/315/8|0.772220|0.777835|-0.005615 [-0.014582, +0.000841]|23/7/33|Beam-Search (Hist)/cut_out_rear_gap/0 -0.166000|
|full_var_lq|reducible_lq|AURC|63/315/8|0.777875|0.777835|+0.000040 [-0.000477, +0.000576]|24/13/26|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.011889|
|latent_greedy|reducible_lq|AURC|63/315/8|0.776912|0.777835|-0.000922 [-0.005763, +0.004413]|28/7/28|Linear-MPC (Hist)/cut_out_rear_gap/0 -0.064630|
|sparse_shrink|reducible_lq|AURC|63/315/8|0.777827|0.777835|-0.000008 [-0.000358, +0.000347]|16/40/7|Beam-Search (Hist)/cut_out_rear_gap/0 -0.004000|
|bounded_zero_gate|reducible_lq|AURC|63/315/8|0.777005|0.777835|-0.000829 [-0.004799, +0.002599]|25/11/27|Beam-Search (Hist)/cut_out_rear_gap/0 -0.068889|
|online_rank_rss|reducible_lq|AURC|63/315/8|0.778130|0.777835|+0.000295 [-0.001044, +0.001854]|30/6/27|Beam-Search (Hist)/cut_out_rear_gap/0 -0.024889|
|ens_mixture|reducible_lq|AURC|63/315/8|0.767504|0.777835|-0.010331 [-0.018915, -0.003679]|13/1/49|Beam-Search (Hist)/cut_out_rear_gap/0 -0.220444|
|risk_epig|reducible_lq|AURC|63/315/8|0.641066|0.777835|-0.136769 [-0.167241, -0.102166]|0/0/63|Linear-MPC (Hist)/cut_in_onset/1 -0.393333|
|gp_ids|reducible_lq|AURC|63/315/8|0.753241|0.777835|-0.024594 [-0.035986, -0.013992]|3/1/59|Beam-Search (Hist)/cut_out_rear_gap/0 -0.216222|
|online_rank_rss+ens_mixture|reducible_lq|AURC|63/315/8|0.767304|0.777835|-0.010530 [-0.020673, -0.003554]|13/1/49|Beam-Search (Hist)/cut_out_rear_gap/0 -0.261111|
|online_rank_rss+risk_epig|reducible_lq|AURC|63/315/8|0.638922|0.777835|-0.138913 [-0.171394, -0.103332]|0/0/63|FVDM-Lane (Hist)/cut_out_rear_gap/0 -0.400764|
|ens_mixture|prob_ucb|AURC|63/315/8|0.767504|0.772220|-0.004716 [-0.006521, -0.003117]|13/2/48|Beam-Search (Hist)/cut_out_rear_gap/0 -0.054444|
|risk_epig|prob_ucb|AURC|63/315/8|0.641066|0.772220|-0.131154 [-0.158555, -0.099412]|0/0/63|Linear-MPC (Hist)/cut_in_onset/1 -0.393535|
|gp_ids|prob_ucb|AURC|63/315/8|0.753241|0.772220|-0.018979 [-0.025516, -0.012902]|5/1/57|FVDM-Lane (Hist)/cut_out_rear_gap/0 -0.149028|
|online_rank_rss+ens_mixture|prob_ucb|AURC|63/315/8|0.767304|0.772220|-0.004916 [-0.007014, -0.002689]|13/3/47|Beam-Search (Hist)/cut_out_rear_gap/0 -0.095111|
|online_rank_rss+risk_epig|prob_ucb|AURC|63/315/8|0.638922|0.772220|-0.133298 [-0.162012, -0.100660]|0/0/63|FVDM-Lane (Hist)/cut_out_rear_gap/0 -0.392569|
|online_rank_rss+ens_mixture|online_rank_rss|AURC|63/315/8|0.767304|0.778130|-0.010826 [-0.021493, -0.002967]|14/1/48|Beam-Search (Hist)/cut_out_rear_gap/0 -0.236222|
|online_rank_rss+ens_mixture|ens_mixture|AURC|63/315/8|0.767304|0.767504|-0.000200 [-0.002684, +0.002062]|28/3/32|Beam-Search (Hist)/cut_out_rear_gap/0 -0.040667|
|online_rank_rss+risk_epig|online_rank_rss|AURC|63/315/8|0.638922|0.778130|-0.139208 [-0.172496, -0.103289]|0/0/63|FVDM-Lane (Hist)/cut_out_rear_gap/0 -0.399375|
|online_rank_rss+risk_epig|risk_epig|AURC|63/315/8|0.638922|0.641066|-0.002144 [-0.007176, +0.003744]|34/0/29|Beam-Search (Hist)/cut_out_rear_gap/0 -0.087333|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|AURC|63/315/8|-0.010826|-0.010331|-0.000495 [-0.003260, +0.002014]|30/5/28|Beam-Search (Hist)/cut_out_rear_gap/1 -0.051667|
|online_rank_rss+risk_epig 增量|risk_epig 增量|AURC|63/315/8|-0.139208|-0.136769|-0.002439 [-0.008357, +0.004631]|34/0/29|UCT (Hist)/cut_out_rear_gap/1 -0.071778|
|prob_ucb|reducible_lq|R(100)|63/315/8|0.808450|0.821875|-0.013425 [-0.041006, +0.004739]|13/37/13|Beam-Search (Hist)/cut_out_rear_gap/0 -0.440000|
|full_var_lq|reducible_lq|R(100)|63/315/8|0.821607|0.821875|-0.000268 [-0.001194, +0.000890]|3/50/10|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.010000|
|latent_greedy|reducible_lq|R(100)|63/315/8|0.820530|0.821875|-0.001345 [-0.005898, +0.002892]|9/46/8|Linear-MPC (Hist)/cut_out_rear_gap/0 -0.066667|
|sparse_shrink|reducible_lq|R(100)|63/315/8|0.821987|0.821875|+0.000112 [+0.000000, +0.000335]|1/62/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|bounded_zero_gate|reducible_lq|R(100)|63/315/8|0.812942|0.821875|-0.008933 [-0.024908, -0.000062]|2/51/10|Beam-Search (Hist)/cut_out_rear_gap/0 -0.440000|
|online_rank_rss|reducible_lq|R(100)|63/315/8|0.819806|0.821875|-0.002069 [-0.005920, +0.000052]|7/44/12|Beam-Search (Hist)/cut_out_rear_gap/0 -0.120000|
|ens_mixture|reducible_lq|R(100)|63/315/8|0.808031|0.821875|-0.013844 [-0.029228, -0.002277]|6/28/29|Beam-Search (Hist)/cut_out_rear_gap/0 -0.240000|
|risk_epig|reducible_lq|R(100)|63/315/8|0.657614|0.821875|-0.164261 [-0.210839, -0.114342]|1/0/62|Beam-Search (Hist)/cut_out_rear_gap/1 -0.566667|
|gp_ids|reducible_lq|R(100)|63/315/8|0.784626|0.821875|-0.037249 [-0.063587, -0.013941]|6/23/34|Beam-Search (Hist)/cut_out_rear_gap/1 -0.400000|
|online_rank_rss+ens_mixture|reducible_lq|R(100)|63/315/8|0.809156|0.821875|-0.012719 [-0.029146, -0.001420]|9/27/27|Beam-Search (Hist)/cut_out_rear_gap/0 -0.280000|
|online_rank_rss+risk_epig|reducible_lq|R(100)|63/315/8|0.659280|0.821875|-0.162595 [-0.208561, -0.113373]|1/0/62|Beam-Search (Hist)/cut_out_rear_gap/1 -0.566667|
|ens_mixture|prob_ucb|R(100)|63/315/8|0.808031|0.808450|-0.000419 [-0.009393, +0.013463]|7/27/29|UCT (Hist)/cut_out_rear_gap/1 -0.093333|
|risk_epig|prob_ucb|R(100)|63/315/8|0.657614|0.808450|-0.150837 [-0.186644, -0.109360]|1/0/62|Linear-MPC (Hist)/cut_in_onset/1 -0.445455|
|gp_ids|prob_ucb|R(100)|63/315/8|0.784626|0.808450|-0.023825 [-0.036951, -0.011083]|5/24/34|Nonlinear-MPC (Hist)/cut_out_rear_gap/1 -0.223256|
|online_rank_rss+ens_mixture|prob_ucb|R(100)|63/315/8|0.809156|0.808450|+0.000706 [-0.008510, +0.013385]|10/30/23|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.120000|
|online_rank_rss+risk_epig|prob_ucb|R(100)|63/315/8|0.659280|0.808450|-0.149171 [-0.185381, -0.108078]|1/0/62|Linear-MPC (Hist)/cut_in_onset/1 -0.436364|
|online_rank_rss+ens_mixture|online_rank_rss|R(100)|63/315/8|0.809156|0.819806|-0.010650 [-0.023385, -0.001293]|6/29/28|Beam-Search (Hist)/cut_out_rear_gap/1 -0.233333|
|online_rank_rss+ens_mixture|ens_mixture|R(100)|63/315/8|0.809156|0.808031|+0.001125 [-0.003263, +0.006088]|15/36/12|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.070000|
|online_rank_rss+risk_epig|online_rank_rss|R(100)|63/315/8|0.659280|0.819806|-0.160526 [-0.204174, -0.113080]|1/0/62|Beam-Search (Hist)/cut_out_rear_gap/1 -0.566667|
|online_rank_rss+risk_epig|risk_epig|R(100)|63/315/8|0.659280|0.657614|+0.001666 [-0.006626, +0.008607]|27/11/25|UCT (Hist)/cut_out_rear_gap/1 -0.066667|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R(100)|63/315/8|-0.010650|-0.013844|+0.003194 [-0.001430, +0.008047]|18/34/11|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.060000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R(100)|63/315/8|-0.160526|-0.164261|+0.003735 [-0.006039, +0.013393]|30/8/25|UCT (Hist)/cut_out_rear_gap/1 -0.066667|
|prob_ucb|reducible_lq|R_UU(100)|63/315/8|0.807436|0.822142|-0.014707 [-0.042179, +0.003729]|9/32/22|Beam-Search (Hist)/cut_out_rear_gap/0 -0.466667|
|full_var_lq|reducible_lq|R_UU(100)|63/315/8|0.822406|0.822142|+0.000263 [-0.001497, +0.002878]|6/45/12|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.018182|
|latent_greedy|reducible_lq|R_UU(100)|63/315/8|0.821532|0.822142|-0.000610 [-0.004724, +0.003582]|8/38/17|Linear-MPC (Hist)/cut_out_rear_gap/0 -0.054545|
|sparse_shrink|reducible_lq|R_UU(100)|63/315/8|0.822326|0.822142|+0.000184 [+0.000000, +0.000551]|1/62/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|bounded_zero_gate|reducible_lq|R_UU(100)|63/315/8|0.813795|0.822142|-0.008347 [-0.025948, +0.001458]|5/52/6|Beam-Search (Hist)/cut_out_rear_gap/0 -0.466667|
|online_rank_rss|reducible_lq|R_UU(100)|63/315/8|0.821021|0.822142|-0.001122 [-0.008782, +0.004130]|14/39/10|Beam-Search (Hist)/cut_out_rear_gap/0 -0.200000|
|ens_mixture|reducible_lq|R_UU(100)|63/315/8|0.804864|0.822142|-0.017278 [-0.035127, -0.003466]|6/31/26|UCT (Hist)/cut_out_rear_gap/1 -0.360000|
|risk_epig|reducible_lq|R_UU(100)|63/315/8|0.663032|0.822142|-0.159110 [-0.207218, -0.106790]|5/1/57|Beam-Search (Hist)/cut_out_rear_gap/0 -0.533333|
|gp_ids|reducible_lq|R_UU(100)|63/315/8|0.778549|0.822142|-0.043594 [-0.074553, -0.014969]|11/21/31|Beam-Search (Hist)/cut_out_rear_gap/0 -0.533333|
|online_rank_rss+ens_mixture|reducible_lq|R_UU(100)|63/315/8|0.803375|0.822142|-0.018767 [-0.037870, -0.004015]|7/33/23|Beam-Search (Hist)/cut_out_rear_gap/0 -0.400000|
|online_rank_rss+risk_epig|reducible_lq|R_UU(100)|63/315/8|0.657502|0.822142|-0.164641 [-0.217099, -0.108795]|3/1/59|UCT (Hist)/cut_out_rear_gap/1 -0.600000|
|ens_mixture|prob_ucb|R_UU(100)|63/315/8|0.804864|0.807436|-0.002572 [-0.013839, +0.012296]|11/30/22|UCT (Hist)/cut_out_rear_gap/1 -0.160000|
|risk_epig|prob_ucb|R_UU(100)|63/315/8|0.663032|0.807436|-0.144404 [-0.182743, -0.100431]|4/1/58|FVDM-Lane (Hist)/cut_out_rear_gap/0 -0.500000|
|gp_ids|prob_ucb|R_UU(100)|63/315/8|0.778549|0.807436|-0.028887 [-0.045802, -0.011685]|13/20/30|UCT (Hist)/cut_out_rear_gap/1 -0.240000|
|online_rank_rss+ens_mixture|prob_ucb|R_UU(100)|63/315/8|0.803375|0.807436|-0.004061 [-0.012816, +0.006624]|16/27/20|Linear-MPC (Hist)/cut_out_rear_gap/1 -0.152941|
|online_rank_rss+risk_epig|prob_ucb|R_UU(100)|63/315/8|0.657502|0.807436|-0.149934 [-0.194110, -0.102059]|3/2/58|FVDM-Lane (Hist)/cut_out_rear_gap/0 -0.525000|
|online_rank_rss+ens_mixture|online_rank_rss|R_UU(100)|63/315/8|0.803375|0.821021|-0.017646 [-0.030390, -0.007080]|8/31/24|UCT (Hist)/cut_out_rear_gap/1 -0.320000|
|online_rank_rss+ens_mixture|ens_mixture|R_UU(100)|63/315/8|0.803375|0.804864|-0.001489 [-0.006709, +0.003818]|17/33/13|Beam-Search (Hist)/cut_out_rear_gap/0 -0.133333|
|online_rank_rss+risk_epig|online_rank_rss|R_UU(100)|63/315/8|0.657502|0.821021|-0.163519 [-0.212242, -0.111674]|2/1/60|UCT (Hist)/cut_out_rear_gap/1 -0.600000|
|online_rank_rss+risk_epig|risk_epig|R_UU(100)|63/315/8|0.657502|0.663032|-0.005530 [-0.016598, +0.002320]|25/7/31|UCT (Hist)/cut_out_rear_gap/1 -0.160000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R_UU(100)|63/315/8|-0.017646|-0.017278|-0.000367 [-0.005288, +0.005019]|15/33/15|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.072727|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R_UU(100)|63/315/8|-0.163519|-0.159110|-0.004408 [-0.018037, +0.009218]|23/9/31|UCT (Hist)/cut_out_rear_gap/1 -0.160000|
|prob_ucb|reducible_lq|Cluster Recall@100|62/310/8|0.894544|0.906907|-0.012362 [-0.026195, -0.000741]|13/37/12|PPO (Hist)/cut_out_rear_gap/0 -0.256000|
|full_var_lq|reducible_lq|Cluster Recall@100|62/310/8|0.912616|0.906907|+0.005709 [-0.002023, +0.018888]|4/55/3|Linear-MPC (Hist)/cut_out_rear_gap/1 -0.040000|
|latent_greedy|reducible_lq|Cluster Recall@100|62/310/8|0.908784|0.906907|+0.001877 [-0.009231, +0.017540]|11/38/13|PPO (Hist)/cut_out_rear_gap/0 -0.136000|
|sparse_shrink|reducible_lq|Cluster Recall@100|62/310/8|0.906282|0.906907|-0.000625 [-0.001875, +0.000000]|0/61/1|Linear-MPC (Hist)/cut_out_rear_gap/1 -0.040000|
|bounded_zero_gate|reducible_lq|Cluster Recall@100|62/310/8|0.901273|0.906907|-0.005634 [-0.018135, +0.001471]|5/53/4|Beam-Search (Hist)/cut_out_rear_gap/0 -0.200000|
|online_rank_rss|reducible_lq|Cluster Recall@100|62/310/8|0.924565|0.906907|+0.017658 [-0.005533, +0.057445]|11/42/9|PPO (Hist)/cut_out_rear_gap/0 -0.136000|
|ens_mixture|reducible_lq|Cluster Recall@100|62/310/8|0.913683|0.906907|+0.006776 [-0.006677, +0.021664]|13/37/12|UCT (Hist)/cut_out_rear_gap/1 -0.150000|
|risk_epig|reducible_lq|Cluster Recall@100|62/310/8|0.931177|0.906907|+0.024270 [-0.018508, +0.068323]|24/26/12|Nonlinear-MPC (Hist)/cut_out_rear_gap/0 -0.233333|
|gp_ids|reducible_lq|Cluster Recall@100|62/310/8|0.914388|0.906907|+0.007481 [-0.015725, +0.037872]|19/32/11|PPO (Hist)/cut_out_rear_gap/0 -0.208000|
|online_rank_rss+ens_mixture|reducible_lq|Cluster Recall@100|62/310/8|0.917318|0.906907|+0.010411 [-0.008549, +0.037967]|9/40/13|UCT (Hist)/cut_out_rear_gap/1 -0.150000|
|online_rank_rss+risk_epig|reducible_lq|Cluster Recall@100|62/310/8|0.929988|0.906907|+0.023081 [-0.020706, +0.068710]|23/24/15|Nonlinear-MPC (Hist)/cut_out_rear_gap/0 -0.233333|
|ens_mixture|prob_ucb|Cluster Recall@100|62/310/8|0.913683|0.894544|+0.019138 [+0.000657, +0.044067]|18/36/8|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.066667|
|risk_epig|prob_ucb|Cluster Recall@100|62/310/8|0.931177|0.894544|+0.036633 [-0.011209, +0.092006]|22/27/13|Nonlinear-MPC (Hist)/cut_out_rear_gap/0 -0.233333|
|gp_ids|prob_ucb|Cluster Recall@100|62/310/8|0.914388|0.894544|+0.019844 [-0.007865, +0.060211]|19/35/8|Nonlinear-MPC (Hist)/cut_out_rear_gap/0 -0.166667|
|online_rank_rss+ens_mixture|prob_ucb|Cluster Recall@100|62/310/8|0.917318|0.894544|+0.022773 [-0.000573, +0.060418]|15/36/11|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.066667|
|online_rank_rss+risk_epig|prob_ucb|Cluster Recall@100|62/310/8|0.929988|0.894544|+0.035443 [-0.012800, +0.092265]|21/25/16|Nonlinear-MPC (Hist)/cut_out_rear_gap/0 -0.233333|
|online_rank_rss+ens_mixture|online_rank_rss|Cluster Recall@100|62/310/8|0.917318|0.924565|-0.007247 [-0.023115, +0.005792]|12/33/17|Beam-Search (Hist)/cut_out_rear_gap/0 -0.200000|
|online_rank_rss+ens_mixture|ens_mixture|Cluster Recall@100|62/310/8|0.917318|0.913683|+0.003635 [-0.006001, +0.018654]|9/42/11|PPO (Hist)/cut_out_rear_gap/0 -0.064000|
|online_rank_rss+risk_epig|online_rank_rss|Cluster Recall@100|62/310/8|0.929988|0.924565|+0.005423 [-0.030656, +0.039969]|20/24/18|Nonlinear-MPC (Hist)/cut_out_rear_gap/0 -0.233333|
|online_rank_rss+risk_epig|risk_epig|Cluster Recall@100|62/310/8|0.929988|0.931177|-0.001189 [-0.005629, +0.003405]|11/32/19|UCT (Hist)/cut_out_rear_gap/0 -0.066667|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Cluster Recall@100|62/310/8|-0.007247|0.006776|-0.014023 [-0.039356, +0.000754]|9/41/12|Beam-Search (Hist)/cut_out_rear_gap/0 -0.400000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Cluster Recall@100|62/310/8|0.005423|0.024270|-0.018848 [-0.057887, +0.005394]|12/33/17|Beam-Search (Hist)/cut_out_rear_gap/0 -0.600000|
|prob_ucb|reducible_lq|NLL|63/315/8|0.238549|0.238549|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|full_var_lq|reducible_lq|NLL|63/315/8|0.238549|0.238549|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|latent_greedy|reducible_lq|NLL|63/315/8|0.238549|0.238549|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|sparse_shrink|reducible_lq|NLL|63/315/8|0.238745|0.238549|+0.000195 [+0.000104, +0.000280]|13/0/50|Beam-Search (Hist)/cut_out_rear_gap/1 +0.000775|
|bounded_zero_gate|reducible_lq|NLL|63/315/8|0.246725|0.238549|+0.008176 [+0.005098, +0.010951]|6/0/57|Linear-MPC (Hist)/cut_in_onset/0 +0.027047|
|online_rank_rss|reducible_lq|NLL|63/315/8|0.234388|0.238549|-0.004161 [-0.005002, -0.003209]|59/0/4|Linear-MPC (Hist)/cut_out_rear_gap/1 +0.002796|
|ens_mixture|reducible_lq|NLL|63/315/8|0.238549|0.238549|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|risk_epig|reducible_lq|NLL|63/315/8|0.238549|0.238549|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|gp_ids|reducible_lq|NLL|63/315/8|0.238549|0.238549|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|NLL|63/315/8|0.234388|0.238549|-0.004161 [-0.005002, -0.003209]|59/0/4|Linear-MPC (Hist)/cut_out_rear_gap/1 +0.002796|
|online_rank_rss+risk_epig|reducible_lq|NLL|63/315/8|0.234388|0.238549|-0.004161 [-0.005002, -0.003209]|59/0/4|Linear-MPC (Hist)/cut_out_rear_gap/1 +0.002796|
|ens_mixture|prob_ucb|NLL|63/315/8|0.238549|0.238549|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|risk_epig|prob_ucb|NLL|63/315/8|0.238549|0.238549|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|gp_ids|prob_ucb|NLL|63/315/8|0.238549|0.238549|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|NLL|63/315/8|0.234388|0.238549|-0.004161 [-0.005002, -0.003209]|59/0/4|Linear-MPC (Hist)/cut_out_rear_gap/1 +0.002796|
|online_rank_rss+risk_epig|prob_ucb|NLL|63/315/8|0.234388|0.238549|-0.004161 [-0.005002, -0.003209]|59/0/4|Linear-MPC (Hist)/cut_out_rear_gap/1 +0.002796|
|online_rank_rss+ens_mixture|online_rank_rss|NLL|63/315/8|0.234388|0.234388|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|NLL|63/315/8|0.234388|0.238549|-0.004161 [-0.005002, -0.003209]|59/0/4|Linear-MPC (Hist)/cut_out_rear_gap/1 +0.002796|
|online_rank_rss+risk_epig|online_rank_rss|NLL|63/315/8|0.234388|0.234388|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|NLL|63/315/8|0.234388|0.238549|-0.004161 [-0.005002, -0.003209]|59/0/4|Linear-MPC (Hist)/cut_out_rear_gap/1 +0.002796|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|NLL|63/315/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|NLL|63/315/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|prob_ucb|reducible_lq|Brier|63/315/8|0.067264|0.067264|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|full_var_lq|reducible_lq|Brier|63/315/8|0.067264|0.067264|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|latent_greedy|reducible_lq|Brier|63/315/8|0.067264|0.067264|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|sparse_shrink|reducible_lq|Brier|63/315/8|0.067300|0.067264|+0.000036 [+0.000013, +0.000057]|16/0/47|Nonlinear-MPC (Hist)/cut_in_onset/0 +0.000174|
|bounded_zero_gate|reducible_lq|Brier|63/315/8|0.068954|0.067264|+0.001690 [+0.000892, +0.002395]|10/0/53|UCT (Hist)/side_encroachment/0 +0.008700|
|online_rank_rss|reducible_lq|Brier|63/315/8|0.066431|0.067264|-0.000833 [-0.000980, -0.000680]|53/0/10|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|ens_mixture|reducible_lq|Brier|63/315/8|0.067264|0.067264|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|risk_epig|reducible_lq|Brier|63/315/8|0.067264|0.067264|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|gp_ids|reducible_lq|Brier|63/315/8|0.067264|0.067264|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Brier|63/315/8|0.066431|0.067264|-0.000833 [-0.000980, -0.000680]|53/0/10|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+risk_epig|reducible_lq|Brier|63/315/8|0.066431|0.067264|-0.000833 [-0.000980, -0.000680]|53/0/10|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|ens_mixture|prob_ucb|Brier|63/315/8|0.067264|0.067264|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|risk_epig|prob_ucb|Brier|63/315/8|0.067264|0.067264|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|gp_ids|prob_ucb|Brier|63/315/8|0.067264|0.067264|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Brier|63/315/8|0.066431|0.067264|-0.000833 [-0.000980, -0.000680]|53/0/10|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+risk_epig|prob_ucb|Brier|63/315/8|0.066431|0.067264|-0.000833 [-0.000980, -0.000680]|53/0/10|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+ens_mixture|online_rank_rss|Brier|63/315/8|0.066431|0.066431|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Brier|63/315/8|0.066431|0.067264|-0.000833 [-0.000980, -0.000680]|53/0/10|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+risk_epig|online_rank_rss|Brier|63/315/8|0.066431|0.066431|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Brier|63/315/8|0.066431|0.067264|-0.000833 [-0.000980, -0.000680]|53/0/10|Beam-Search (Hist)/side_encroachment/0 +0.001403|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Brier|63/315/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Brier|63/315/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|prob_ucb|reducible_lq|Top20|63/315/8|16.043750|16.043750|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|full_var_lq|reducible_lq|Top20|63/315/8|16.043750|16.043750|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|latent_greedy|reducible_lq|Top20|63/315/8|16.043750|16.043750|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|sparse_shrink|reducible_lq|Top20|63/315/8|16.040625|16.043750|-0.003125 [-0.012500, +0.006250]|1/60/2|Beam-Search (Hist)/cut_in_onset/1 -0.200000|
|bounded_zero_gate|reducible_lq|Top20|63/315/8|16.065625|16.043750|+0.021875 [-0.028125, +0.062500]|7/51/5|Beam-Search (Hist)/cut_in_onset/1 -1.000000|
|online_rank_rss|reducible_lq|Top20|63/315/8|16.065625|16.043750|+0.021875 [-0.009375, +0.043750]|9/47/7|UCT (Hist)/cut_in_onset/0 -0.600000|
|ens_mixture|reducible_lq|Top20|63/315/8|16.043750|16.043750|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|risk_epig|reducible_lq|Top20|63/315/8|16.043750|16.043750|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|gp_ids|reducible_lq|Top20|63/315/8|16.043750|16.043750|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Top20|63/315/8|16.065625|16.043750|+0.021875 [-0.009375, +0.043750]|9/47/7|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+risk_epig|reducible_lq|Top20|63/315/8|16.065625|16.043750|+0.021875 [-0.009375, +0.043750]|9/47/7|UCT (Hist)/cut_in_onset/0 -0.600000|
|ens_mixture|prob_ucb|Top20|63/315/8|16.043750|16.043750|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|risk_epig|prob_ucb|Top20|63/315/8|16.043750|16.043750|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|gp_ids|prob_ucb|Top20|63/315/8|16.043750|16.043750|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Top20|63/315/8|16.065625|16.043750|+0.021875 [-0.009375, +0.043750]|9/47/7|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+risk_epig|prob_ucb|Top20|63/315/8|16.065625|16.043750|+0.021875 [-0.009375, +0.043750]|9/47/7|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+ens_mixture|online_rank_rss|Top20|63/315/8|16.065625|16.065625|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Top20|63/315/8|16.065625|16.043750|+0.021875 [-0.009375, +0.043750]|9/47/7|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+risk_epig|online_rank_rss|Top20|63/315/8|16.065625|16.065625|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Top20|63/315/8|16.065625|16.043750|+0.021875 [-0.009375, +0.043750]|9/47/7|UCT (Hist)/cut_in_onset/0 -0.600000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Top20|63/315/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Top20|63/315/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/63/0|Beam-Search (Hist)/car_following_braking_onset/0 +0.000000|
|prob_ucb|reducible_lq|wall_s|63/315/8|7.354028|7.183760|+0.170268 [+0.090575, +0.260063]|15/0/48|Nonlinear-MPC (Hist)/cut_in_onset/1 +0.955306|
|full_var_lq|reducible_lq|wall_s|63/315/8|7.204890|7.183760|+0.021130 [-0.134751, +0.194443]|34/0/29|Nonlinear-MPC (Hist)/cut_in_onset/1 +1.426178|
|latent_greedy|reducible_lq|wall_s|63/315/8|7.184521|7.183760|+0.000761 [-0.189165, +0.194489]|32/0/31|PPO (Hist)/car_following_braking_onset/1 +1.724270|
|sparse_shrink|reducible_lq|wall_s|63/315/8|7.202602|7.183760|+0.018842 [-0.167424, +0.215355]|29/0/34|PPO (Hist)/car_following_braking_onset/1 +1.737161|
|bounded_zero_gate|reducible_lq|wall_s|63/315/8|7.181470|7.183760|-0.002290 [-0.157448, +0.161018]|33/0/30|PPO (Hist)/car_following_braking_onset/1 +1.350629|
|online_rank_rss|reducible_lq|wall_s|63/315/8|8.275805|7.183760|+1.092045 [+0.924625, +1.251999]|1/0/62|PPO (Hist)/car_following_braking_onset/1 +2.486084|
|ens_mixture|reducible_lq|wall_s|63/315/8|8.861839|7.183760|+1.678079 [+1.513585, +1.826027]|0/0/63|PPO (Hist)/car_following_braking_onset/1 +3.262221|
|risk_epig|reducible_lq|wall_s|63/315/8|8.755556|7.183760|+1.571796 [+1.447439, +1.686749]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +2.973878|
|gp_ids|reducible_lq|wall_s|63/315/8|8.874916|7.183760|+1.691156 [+1.601420, +1.758390]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +2.952511|
|online_rank_rss+ens_mixture|reducible_lq|wall_s|63/315/8|5.875178|7.183760|-1.308582 [-1.475235, -1.178603]|60/0/3|Linear-MPC (Hist)/car_following_braking_onset/0 +0.858802|
|online_rank_rss+risk_epig|reducible_lq|wall_s|63/315/8|5.796581|7.183760|-1.387179 [-1.536550, -1.251890]|59/0/4|Linear-MPC (Hist)/car_following_braking_onset/0 +0.732680|
|ens_mixture|prob_ucb|wall_s|63/315/8|8.861839|7.354028|+1.507811 [+1.349896, +1.659502]|0/0/63|PPO (Hist)/car_following_braking_onset/1 +2.851314|
|risk_epig|prob_ucb|wall_s|63/315/8|8.755556|7.354028|+1.401528 [+1.270468, +1.548814]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +2.779746|
|gp_ids|prob_ucb|wall_s|63/315/8|8.874916|7.354028|+1.520888 [+1.404470, +1.634950]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +2.758378|
|online_rank_rss+ens_mixture|prob_ucb|wall_s|63/315/8|5.875178|7.354028|-1.478850 [-1.635261, -1.344563]|62/0/1|Linear-MPC (Hist)/car_following_braking_onset/0 +0.664670|
|online_rank_rss+risk_epig|prob_ucb|wall_s|63/315/8|5.796581|7.354028|-1.557447 [-1.719652, -1.417731]|62/0/1|Linear-MPC (Hist)/car_following_braking_onset/0 +0.538547|
|online_rank_rss+ens_mixture|online_rank_rss|wall_s|63/315/8|5.875178|8.275805|-2.400627 [-2.508828, -2.278897]|63/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.546742|
|online_rank_rss+ens_mixture|ens_mixture|wall_s|63/315/8|5.875178|8.861839|-2.986661 [-3.110205, -2.843827]|63/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.650968|
|online_rank_rss+risk_epig|online_rank_rss|wall_s|63/315/8|5.796581|8.275805|-2.479224 [-2.616701, -2.345873]|63/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.560832|
|online_rank_rss+risk_epig|risk_epig|wall_s|63/315/8|5.796581|8.755556|-2.958976 [-3.109510, -2.792377]|63/0/0|IDM-MOBIL (Hist)/car_following_braking_onset/1 -1.469461|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|wall_s|63/315/8|-2.400627|1.678079|-4.078706 [-4.302572, -3.846678]|63/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.972083|
|online_rank_rss+risk_epig 增量|risk_epig 增量|wall_s|63/315/8|-2.479224|1.571796|-4.051020 [-4.225816, -3.852617]|63/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -1.792500|
|prob_ucb|reducible_lq|selection_s|63/315/8|1.028337|0.887353|+0.140984 [+0.128557, +0.156217]|0/0/63|Nonlinear-MPC (Hist)/cut_in_onset/1 +0.245981|
|full_var_lq|reducible_lq|selection_s|63/315/8|0.870890|0.887353|-0.016462 [-0.038222, +0.010896]|41/0/22|Nonlinear-MPC (Hist)/cut_in_onset/1 +0.179772|
|latent_greedy|reducible_lq|selection_s|63/315/8|0.865946|0.887353|-0.021407 [-0.048852, +0.006321]|42/0/21|PPO (Hist)/car_following_braking_onset/1 +0.241733|
|sparse_shrink|reducible_lq|selection_s|63/315/8|0.888043|0.887353|+0.000690 [-0.025961, +0.025137]|35/0/28|PPO (Hist)/car_following_braking_onset/1 +0.261492|
|bounded_zero_gate|reducible_lq|selection_s|63/315/8|0.885858|0.887353|-0.001494 [-0.022950, +0.019451]|34/0/29|PPO (Hist)/car_following_braking_onset/1 +0.206813|
|online_rank_rss|reducible_lq|selection_s|63/315/8|0.899629|0.887353|+0.012277 [-0.013702, +0.035965]|26/0/37|PPO (Hist)/car_following_braking_onset/1 +0.232427|
|ens_mixture|reducible_lq|selection_s|63/315/8|2.546417|0.887353|+1.659065 [+1.611081, +1.702452]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +1.979035|
|risk_epig|reducible_lq|selection_s|63/315/8|2.529924|0.887353|+1.642572 [+1.606348, +1.682046]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +1.982147|
|gp_ids|reducible_lq|selection_s|63/315/8|2.581871|0.887353|+1.694518 [+1.663796, +1.724595]|0/0/63|FVDM-Lane (Hist)/car_following_braking_onset/0 +1.944782|
|online_rank_rss+ens_mixture|reducible_lq|selection_s|63/315/8|1.538255|0.887353|+0.650902 [+0.610746, +0.682096]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +1.032556|
|online_rank_rss+risk_epig|reducible_lq|selection_s|63/315/8|1.510390|0.887353|+0.623038 [+0.584367, +0.657963]|0/0/63|FVDM-Lane (Hist)/car_following_braking_onset/0 +1.049814|
|ens_mixture|prob_ucb|selection_s|63/315/8|2.546417|1.028337|+1.518080 [+1.467567, +1.566993]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +1.888375|
|risk_epig|prob_ucb|selection_s|63/315/8|2.529924|1.028337|+1.501587 [+1.456283, +1.550874]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +1.891487|
|gp_ids|prob_ucb|selection_s|63/315/8|2.581871|1.028337|+1.553534 [+1.510549, +1.594361]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +1.851476|
|online_rank_rss+ens_mixture|prob_ucb|selection_s|63/315/8|1.538255|1.028337|+0.509918 [+0.471998, +0.540789]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +0.941896|
|online_rank_rss+risk_epig|prob_ucb|selection_s|63/315/8|1.510390|1.028337|+0.482053 [+0.442478, +0.515590]|0/0/63|Linear-MPC (Hist)/car_following_braking_onset/0 +0.914737|
|online_rank_rss+ens_mixture|online_rank_rss|selection_s|63/315/8|1.538255|0.899629|+0.638626 [+0.611118, +0.670169]|0/0/63|Beam-Search (Hist)/cut_in_onset/0 +1.035845|
|online_rank_rss+ens_mixture|ens_mixture|selection_s|63/315/8|1.538255|2.546417|-1.008163 [-1.048271, -0.967323]|63/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.362932|
|online_rank_rss+risk_epig|online_rank_rss|selection_s|63/315/8|1.510390|0.899629|+0.610761 [+0.577851, +0.646025]|0/0/63|FVDM-Lane (Hist)/car_following_braking_onset/0 +1.032514|
|online_rank_rss+risk_epig|risk_epig|selection_s|63/315/8|1.510390|2.529924|-1.019534 [-1.072063, -0.961771]|63/0/0|FVDM-Lane (Hist)/side_encroachment/0 -0.605021|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|selection_s|63/315/8|0.638626|1.659065|-1.020439 [-1.074307, -0.964968]|63/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.273836|
|online_rank_rss+risk_epig 增量|risk_epig 增量|selection_s|63/315/8|0.610761|1.642572|-1.031811 [-1.082506, -0.969608]|63/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.502724|
|prob_ucb|reducible_lq|adaptation_s|63/315/8|5.879910|5.842721|+0.037189 [-0.083873, +0.178611]|31/0/32|Nonlinear-MPC (Hist)/cut_in_onset/1 +1.267656|
|full_var_lq|reducible_lq|adaptation_s|63/315/8|5.889262|5.842721|+0.046541 [-0.139687, +0.275348]|31/0/32|Nonlinear-MPC (Hist)/cut_in_onset/1 +1.812598|
|latent_greedy|reducible_lq|adaptation_s|63/315/8|5.871746|5.842721|+0.029024 [-0.197877, +0.274567]|28/0/35|PPO (Hist)/car_following_braking_onset/1 +2.222567|
|sparse_shrink|reducible_lq|adaptation_s|63/315/8|5.883335|5.842721|+0.040614 [-0.185204, +0.288358]|30/0/33|PPO (Hist)/car_following_braking_onset/1 +2.229846|
|bounded_zero_gate|reducible_lq|adaptation_s|63/315/8|5.869954|5.842721|+0.027233 [-0.151808, +0.222113]|35/0/28|PPO (Hist)/car_following_braking_onset/1 +1.902747|
|online_rank_rss|reducible_lq|adaptation_s|63/315/8|6.859093|5.842721|+1.016372 [+0.794372, +1.221844]|5/0/58|PPO (Hist)/car_following_braking_onset/1 +2.889766|
|ens_mixture|reducible_lq|adaptation_s|63/315/8|5.874071|5.842721|+0.031350 [-0.141015, +0.175109]|27/0/36|PPO (Hist)/car_following_braking_onset/1 +1.809092|
|risk_epig|reducible_lq|adaptation_s|63/315/8|5.795440|5.842721|-0.047281 [-0.190091, +0.080717]|35/0/28|PPO (Hist)/car_following_braking_onset/1 +1.236486|
|gp_ids|reducible_lq|adaptation_s|63/315/8|5.825615|5.842721|-0.017106 [-0.092029, +0.040132]|33/0/30|Linear-MPC (Hist)/car_following_braking_onset/0 +1.015487|
|online_rank_rss+ens_mixture|reducible_lq|adaptation_s|63/315/8|4.015368|5.842721|-1.827354 [-1.974369, -1.713387]|63/0/0|Linear-MPC (Hist)/car_following_braking_onset/0 -0.004726|
|online_rank_rss+risk_epig|reducible_lq|adaptation_s|63/315/8|3.962599|5.842721|-1.880122 [-2.002689, -1.769653]|63/0/0|Linear-MPC (Hist)/car_following_braking_onset/0 -0.181483|
|ens_mixture|prob_ucb|adaptation_s|63/315/8|5.874071|5.879910|-0.005839 [-0.185667, +0.181072]|30/0/33|Linear-MPC (Hist)/car_following_braking_onset/0 +1.141887|
|risk_epig|prob_ucb|adaptation_s|63/315/8|5.795440|5.879910|-0.084470 [-0.263388, +0.104964]|34/0/29|UCT (Hist)/cut_in_onset/0 +1.250112|
|gp_ids|prob_ucb|adaptation_s|63/315/8|5.825615|5.879910|-0.054295 [-0.232515, +0.105619]|32/0/31|UCT (Hist)/cut_in_onset/0 +1.021027|
|online_rank_rss+ens_mixture|prob_ucb|adaptation_s|63/315/8|4.015368|5.879910|-1.864543 [-2.002716, -1.744224]|63/0/0|Linear-MPC (Hist)/car_following_braking_onset/0 -0.142372|
|online_rank_rss+risk_epig|prob_ucb|adaptation_s|63/315/8|3.962599|5.879910|-1.917311 [-2.068210, -1.780699]|63/0/0|Linear-MPC (Hist)/car_following_braking_onset/0 -0.319130|
|online_rank_rss+ens_mixture|online_rank_rss|adaptation_s|63/315/8|4.015368|6.859093|-2.843725 [-2.980567, -2.707207]|63/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.650668|
|online_rank_rss+ens_mixture|ens_mixture|adaptation_s|63/315/8|4.015368|5.874071|-1.858704 [-1.953176, -1.754947]|63/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.058267|
|online_rank_rss+risk_epig|online_rank_rss|adaptation_s|63/315/8|3.962599|6.859093|-2.896494 [-3.043927, -2.743784]|63/0/0|Beam-Search (Hist)/cut_in_onset/0 -0.639387|
|online_rank_rss+risk_epig|risk_epig|adaptation_s|63/315/8|3.962599|5.795440|-1.832841 [-1.966948, -1.686576]|63/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.410007|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|adaptation_s|63/315/8|-2.843725|0.031350|-2.875076 [-3.120672, -2.605034]|62/0/1|Beam-Search (Hist)/cut_in_onset/0 +0.167882|
|online_rank_rss+risk_epig 增量|risk_epig 增量|adaptation_s|63/315/8|-2.896494|-0.047281|-2.849212 [-3.034489, -2.639511]|63/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.388883|

## B M≥3

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|prob_ucb|reducible_lq|AURC|28/140/4|0.714722|0.723878|-0.009156 [-0.027899, +0.004649]|13/2/13|PPO-Expert (Hist)/MD-S3/1 -0.051023|
|full_var_lq|reducible_lq|AURC|28/140/4|0.723308|0.723878|-0.000570 [-0.001585, +0.000445]|14/3/11|Route-MPC (Hist)/MD-S2/1 -0.011798|
|latent_greedy|reducible_lq|AURC|28/140/4|0.724698|0.723878|+0.000820 [-0.012242, +0.018179]|11/2/15|SAC-MD (Hist)/MD-S2/1 -0.058684|
|sparse_shrink|reducible_lq|AURC|28/140/4|0.723047|0.723878|-0.000831 [-0.002754, +0.000528]|10/8/10|Route-MPC (Hist)/MD-S2/1 -0.013860|
|bounded_zero_gate|reducible_lq|AURC|28/140/4|0.723409|0.723878|-0.000469 [-0.005281, +0.004342]|17/2/9|Route-MPC (Hist)/MD-S2/1 -0.017895|
|online_rank_rss|reducible_lq|AURC|28/140/4|0.725658|0.723878|+0.001780 [-0.000612, +0.003585]|16/3/9|Route-MPC (Hist)/MD-S2/1 -0.016754|
|ens_mixture|reducible_lq|AURC|28/140/4|0.672722|0.723878|-0.051156 [-0.107590, -0.003657]|8/2/18|PPO-Expert (Hist)/MD-S3/0 -0.665278|
|risk_epig|reducible_lq|AURC|28/140/4|0.519909|0.723878|-0.203969 [-0.234765, -0.147835]|0/0/28|CoPO (Hist)/MD-S2/1 -0.478424|
|gp_ids|reducible_lq|AURC|28/140/4|0.672623|0.723878|-0.051255 [-0.077573, -0.024936]|2/2/24|PPO-Expert (Hist)/MD-S3/0 -0.161111|
|online_rank_rss+ens_mixture|reducible_lq|AURC|28/140/4|0.672306|0.723878|-0.051572 [-0.102216, -0.010964]|7/2/19|PPO-Expert (Hist)/MD-S3/0 -0.659583|
|online_rank_rss+risk_epig|reducible_lq|AURC|28/140/4|0.525786|0.723878|-0.198092 [-0.232339, -0.138253]|0/0/28|SAC-MD (Hist)/MD-S4/1 -0.450543|
|ens_mixture|prob_ucb|AURC|28/140/4|0.672722|0.714722|-0.042000 [-0.103158, -0.008306]|9/2/17|PPO-Expert (Hist)/MD-S3/0 -0.657500|
|risk_epig|prob_ucb|AURC|28/140/4|0.519909|0.714722|-0.194813 [-0.235294, -0.118600]|0/0/28|CoPO (Hist)/MD-S2/1 -0.476630|
|gp_ids|prob_ucb|AURC|28/140/4|0.672623|0.714722|-0.042099 [-0.054613, -0.029585]|1/2/25|PPO-Expert (Hist)/MD-S3/0 -0.153333|
|online_rank_rss+ens_mixture|prob_ucb|AURC|28/140/4|0.672306|0.714722|-0.042416 [-0.097600, -0.014029]|6/2/20|PPO-Expert (Hist)/MD-S3/0 -0.651806|
|online_rank_rss+risk_epig|prob_ucb|AURC|28/140/4|0.525786|0.714722|-0.188937 [-0.228521, -0.110354]|0/0/28|SAC-MD (Hist)/MD-S4/1 -0.452663|
|online_rank_rss+ens_mixture|online_rank_rss|AURC|28/140/4|0.672306|0.725658|-0.053352 [-0.104400, -0.014549]|5/2/21|PPO-Expert (Hist)/MD-S3/0 -0.658750|
|online_rank_rss+ens_mixture|ens_mixture|AURC|28/140/4|0.672306|0.672722|-0.000416 [-0.007308, +0.006475]|12/2/14|SAC-MD (Hist)/MD-S2/0 -0.067121|
|online_rank_rss+risk_epig|online_rank_rss|AURC|28/140/4|0.525786|0.725658|-0.199872 [-0.234520, -0.137828]|0/0/28|SAC-MD (Hist)/MD-S4/1 -0.451087|
|online_rank_rss+risk_epig|risk_epig|AURC|28/140/4|0.525786|0.519909|+0.005877 [+0.002224, +0.009530]|17/0/11|PPO-Expert (Hist)/MD-S3/1 -0.041136|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|AURC|28/140/4|-0.053352|-0.051156|-0.002196 [-0.010893, +0.006500]|13/3/12|SAC-MD (Hist)/MD-S2/0 -0.090265|
|online_rank_rss+risk_epig 增量|risk_epig 增量|AURC|28/140/4|-0.199872|-0.203969|+0.004097 [-0.000300, +0.008665]|18/0/10|PPO-Expert (Hist)/MD-S3/1 -0.047159|
|prob_ucb|reducible_lq|R(100)|28/140/4|0.826505|0.834580|-0.008075 [-0.032486, +0.009337]|4/15/9|PPO-Expert (Hist)/MD-S1/1 -0.056000|
|full_var_lq|reducible_lq|R(100)|28/140/4|0.831307|0.834580|-0.003273 [-0.004318, -0.001568]|2/18/8|Route-MPC (Hist)/MD-S2/1 -0.042105|
|latent_greedy|reducible_lq|R(100)|28/140/4|0.830630|0.834580|-0.003950 [-0.020705, +0.017674]|4/16/8|PPO-Expert (Hist)/MD-S1/1 -0.168000|
|sparse_shrink|reducible_lq|R(100)|28/140/4|0.831335|0.834580|-0.003246 [-0.009211, +0.000284]|2/24/2|Route-MPC (Hist)/MD-S2/1 -0.049123|
|bounded_zero_gate|reducible_lq|R(100)|28/140/4|0.832791|0.834580|-0.001789 [-0.010083, +0.003863]|5/19/4|Route-MPC (Hist)/MD-S2/1 -0.049123|
|online_rank_rss|reducible_lq|R(100)|28/140/4|0.834974|0.834580|+0.000394 [-0.003083, +0.004792]|5/16/7|Route-MPC (Hist)/MD-S2/1 -0.049123|
|ens_mixture|reducible_lq|R(100)|28/140/4|0.750960|0.834580|-0.083620 [-0.163177, -0.026373]|1/10/17|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|R(100)|28/140/4|0.571120|0.834580|-0.263460 [-0.320024, -0.165548]|0/0/28|CoPO (Hist)/MD-S2/1 -0.573913|
|gp_ids|reducible_lq|R(100)|28/140/4|0.765162|0.834580|-0.069419 [-0.088191, -0.053249]|0/8/20|CoPO (Hist)/MD-S2/0 -0.176471|
|online_rank_rss+ens_mixture|reducible_lq|R(100)|28/140/4|0.753789|0.834580|-0.080791 [-0.149978, -0.034125]|1/8/19|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|R(100)|28/140/4|0.575918|0.834580|-0.258662 [-0.308989, -0.163684]|0/0/28|CoPO (Hist)/MD-S2/1 -0.513043|
|ens_mixture|prob_ucb|R(100)|28/140/4|0.750960|0.826505|-0.075545 [-0.158499, -0.027610]|2/10/16|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|R(100)|28/140/4|0.571120|0.826505|-0.255385 [-0.322037, -0.136507]|0/0/28|CoPO (Hist)/MD-S2/1 -0.573913|
|gp_ids|prob_ucb|R(100)|28/140/4|0.765162|0.826505|-0.061343 [-0.067516, -0.055417]|0/8/20|PPO-Expert (Hist)/MD-S1/0 -0.200000|
|online_rank_rss+ens_mixture|prob_ucb|R(100)|28/140/4|0.753789|0.826505|-0.072716 [-0.144474, -0.026543]|2/9/17|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|R(100)|28/140/4|0.575918|0.826505|-0.250587 [-0.315575, -0.131713]|0/0/28|CoPO (Hist)/MD-S2/1 -0.513043|
|online_rank_rss+ens_mixture|online_rank_rss|R(100)|28/140/4|0.753789|0.834974|-0.081185 [-0.147733, -0.038984]|2/8/18|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|R(100)|28/140/4|0.753789|0.750960|+0.002829 [-0.012473, +0.018131]|9/13/6|SAC-MD (Hist)/MD-S2/0 -0.145455|
|online_rank_rss+risk_epig|online_rank_rss|R(100)|28/140/4|0.575918|0.834974|-0.259056 [-0.312860, -0.161862]|0/0/28|CoPO (Hist)/MD-S2/1 -0.513043|
|online_rank_rss+risk_epig|risk_epig|R(100)|28/140/4|0.575918|0.571120|+0.004798 [-0.000362, +0.012239]|15/3/10|PPO-Expert (Hist)/MD-S3/1 -0.054545|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R(100)|28/140/4|-0.081185|-0.083620|+0.002435 [-0.016344, +0.021214]|10/11/7|SAC-MD (Hist)/MD-S2/0 -0.230303|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R(100)|28/140/4|-0.259056|-0.263460|+0.004404 [-0.005074, +0.012686]|15/3/10|SAC-MD (Hist)/MD-S2/0 -0.096970|
|prob_ucb|reducible_lq|R_UU(100)|28/140/4|0.824822|0.835277|-0.010454 [-0.039808, +0.010700]|4/17/7|PPO-Expert (Hist)/MD-S1/1 -0.093333|
|full_var_lq|reducible_lq|R_UU(100)|28/140/4|0.831258|0.835277|-0.004019 [-0.005974, -0.001250]|2/19/7|Route-MPC (Hist)/MD-S2/1 -0.050980|
|latent_greedy|reducible_lq|R_UU(100)|28/140/4|0.832111|0.835277|-0.003166 [-0.020138, +0.020422]|4/16/8|PPO-Expert (Hist)/MD-S1/1 -0.173333|
|sparse_shrink|reducible_lq|R_UU(100)|28/140/4|0.831260|0.835277|-0.004016 [-0.011765, +0.000000]|1/25/2|Route-MPC (Hist)/MD-S2/1 -0.062745|
|bounded_zero_gate|reducible_lq|R_UU(100)|28/140/4|0.833692|0.835277|-0.001584 [-0.012228, +0.005850]|5/20/3|Route-MPC (Hist)/MD-S2/1 -0.062745|
|online_rank_rss|reducible_lq|R_UU(100)|28/140/4|0.834285|0.835277|-0.000992 [-0.005111, +0.003128]|5/17/6|Route-MPC (Hist)/MD-S2/1 -0.058824|
|ens_mixture|reducible_lq|R_UU(100)|28/140/4|0.746826|0.835277|-0.088451 [-0.161357, -0.029247]|1/10/17|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|R_UU(100)|28/140/4|0.570309|0.835277|-0.264967 [-0.324811, -0.171886]|0/0/28|CoPO (Hist)/MD-S2/1 -0.589474|
|gp_ids|reducible_lq|R_UU(100)|28/140/4|0.760955|0.835277|-0.074322 [-0.100178, -0.051179]|0/8/20|CoPO (Hist)/MD-S3/1 -0.242105|
|online_rank_rss+ens_mixture|reducible_lq|R_UU(100)|28/140/4|0.753782|0.835277|-0.081494 [-0.143768, -0.034884]|1/8/19|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|R_UU(100)|28/140/4|0.572146|0.835277|-0.263130 [-0.317157, -0.167642]|0/0/28|CoPO (Hist)/MD-S2/1 -0.536842|
|ens_mixture|prob_ucb|R_UU(100)|28/140/4|0.746826|0.824822|-0.077996 [-0.153089, -0.030118]|3/10/15|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|R_UU(100)|28/140/4|0.570309|0.824822|-0.254513 [-0.324823, -0.134141]|0/1/27|CoPO (Hist)/MD-S2/1 -0.589474|
|gp_ids|prob_ucb|R_UU(100)|28/140/4|0.760955|0.824822|-0.063867 [-0.076021, -0.049605]|1/8/19|CoPO (Hist)/MD-S3/1 -0.242105|
|online_rank_rss+ens_mixture|prob_ucb|R_UU(100)|28/140/4|0.753782|0.824822|-0.071040 [-0.135693, -0.026629]|3/9/16|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|R_UU(100)|28/140/4|0.572146|0.824822|-0.252676 [-0.318989, -0.131568]|0/1/27|CoPO (Hist)/MD-S2/1 -0.536842|
|online_rank_rss+ens_mixture|online_rank_rss|R_UU(100)|28/140/4|0.753782|0.834285|-0.080503 [-0.139423, -0.038311]|1/9/18|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|R_UU(100)|28/140/4|0.753782|0.746826|+0.006956 [-0.008691, +0.022604]|11/12/5|SAC-MD (Hist)/MD-S2/0 -0.160000|
|online_rank_rss+risk_epig|online_rank_rss|R_UU(100)|28/140/4|0.572146|0.834285|-0.262139 [-0.317523, -0.164227]|0/0/28|CoPO (Hist)/MD-S2/1 -0.536842|
|online_rank_rss+risk_epig|risk_epig|R_UU(100)|28/140/4|0.572146|0.570309|+0.001837 [-0.006388, +0.010062]|14/3/11|PPO-Expert (Hist)/MD-S1/0 -0.075000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R_UU(100)|28/140/4|-0.080503|-0.088451|+0.007948 [-0.011819, +0.027715]|12/10/6|SAC-MD (Hist)/MD-S2/0 -0.248000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R_UU(100)|28/140/4|-0.262139|-0.264967|+0.002828 [-0.007976, +0.012119]|13/2/13|SAC-MD (Hist)/MD-S2/0 -0.096000|
|prob_ucb|reducible_lq|Cluster Recall@100|27/135/4|0.996875|0.994196|+0.002679 [+0.000000, +0.008036]|1/26/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|Cluster Recall@100|27/135/4|0.994196|0.994196|+0.000000 [+0.000000, +0.000000]|0/27/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|Cluster Recall@100|27/135/4|0.991518|0.994196|-0.002679 [-0.008036, +0.000000]|0/26/1|SAC-MD (Hist)/MD-S2/0 -0.085714|
|sparse_shrink|reducible_lq|Cluster Recall@100|27/135/4|0.994196|0.994196|+0.000000 [+0.000000, +0.000000]|0/27/0|CoPO (Hist)/MD-S1/0 +0.000000|
|bounded_zero_gate|reducible_lq|Cluster Recall@100|27/135/4|0.995982|0.994196|+0.001786 [+0.000000, +0.005357]|1/26/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss|reducible_lq|Cluster Recall@100|27/135/4|0.995833|0.994196|+0.001637 [+0.000000, +0.004911]|1/25/1|SAC-MD (Hist)/MD-S2/1 -0.033333|
|ens_mixture|reducible_lq|Cluster Recall@100|27/135/4|0.943452|0.994196|-0.050744 [-0.130952, -0.005208]|1/18/8|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|Cluster Recall@100|27/135/4|0.965863|0.994196|-0.028333 [-0.072500, +0.000000]|0/22/5|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|gp_ids|reducible_lq|Cluster Recall@100|27/135/4|0.990030|0.994196|-0.004167 [-0.012500, +0.000000]|0/26/1|CoPO (Hist)/MD-S3/1 -0.133333|
|online_rank_rss+ens_mixture|reducible_lq|Cluster Recall@100|27/135/4|0.940327|0.994196|-0.053869 [-0.132292, -0.006994]|1/18/8|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|Cluster Recall@100|27/135/4|0.970030|0.994196|-0.024167 [-0.066250, +0.000000]|0/22/5|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|ens_mixture|prob_ucb|Cluster Recall@100|27/135/4|0.943452|0.996875|-0.053423 [-0.133333, -0.005506]|0/19/8|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|Cluster Recall@100|27/135/4|0.965863|0.996875|-0.031012 [-0.075179, -0.004167]|0/21/6|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|gp_ids|prob_ucb|Cluster Recall@100|27/135/4|0.990030|0.996875|-0.006845 [-0.013690, +0.000000]|0/25/2|CoPO (Hist)/MD-S3/1 -0.133333|
|online_rank_rss+ens_mixture|prob_ucb|Cluster Recall@100|27/135/4|0.940327|0.996875|-0.056548 [-0.132292, -0.008333]|1/18/8|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|Cluster Recall@100|27/135/4|0.970030|0.996875|-0.026845 [-0.068333, -0.002679]|0/21/6|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|online_rank_rss+ens_mixture|online_rank_rss|Cluster Recall@100|27/135/4|0.940327|0.995833|-0.055506 [-0.132292, -0.008333]|1/18/8|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|Cluster Recall@100|27/135/4|0.940327|0.943452|-0.003125 [-0.012500, +0.003125]|2/24/1|SAC-MD (Hist)/MD-S2/0 -0.200000|
|online_rank_rss+risk_epig|online_rank_rss|Cluster Recall@100|27/135/4|0.970030|0.995833|-0.025804 [-0.067887, -0.002083]|1/20/6|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|online_rank_rss+risk_epig|risk_epig|Cluster Recall@100|27/135/4|0.970030|0.965863|+0.004167 [+0.000000, +0.008333]|2/25/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Cluster Recall@100|27/135/4|-0.055506|-0.050744|-0.004762 [-0.017411, +0.003125]|2/24/1|SAC-MD (Hist)/MD-S2/0 -0.285714|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Cluster Recall@100|27/135/4|-0.025804|-0.028333|+0.002530 [-0.003274, +0.008333]|3/23/1|SAC-MD (Hist)/MD-S2/0 -0.085714|
|prob_ucb|reducible_lq|NLL|28/140/4|0.211410|0.211410|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|NLL|28/140/4|0.211410|0.211410|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|NLL|28/140/4|0.211410|0.211410|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|NLL|28/140/4|0.211503|0.211410|+0.000093 [-0.000299, +0.000778]|13/0/15|PPO-Expert (Hist)/MD-S1/1 +0.002473|
|bounded_zero_gate|reducible_lq|NLL|28/140/4|0.216041|0.211410|+0.004631 [-0.002461, +0.011288]|6/0/22|PPO-Expert (Hist)/MD-S2/1 +0.023828|
|online_rank_rss|reducible_lq|NLL|28/140/4|0.208641|0.211410|-0.002769 [-0.004207, -0.001288]|18/0/10|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|ens_mixture|reducible_lq|NLL|28/140/4|0.211410|0.211410|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|NLL|28/140/4|0.211410|0.211410|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|NLL|28/140/4|0.211410|0.211410|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|NLL|28/140/4|0.208641|0.211410|-0.002769 [-0.004207, -0.001288]|18/0/10|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|reducible_lq|NLL|28/140/4|0.208641|0.211410|-0.002769 [-0.004207, -0.001288]|18/0/10|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|ens_mixture|prob_ucb|NLL|28/140/4|0.211410|0.211410|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|NLL|28/140/4|0.211410|0.211410|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|NLL|28/140/4|0.211410|0.211410|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|NLL|28/140/4|0.208641|0.211410|-0.002769 [-0.004207, -0.001288]|18/0/10|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|prob_ucb|NLL|28/140/4|0.208641|0.211410|-0.002769 [-0.004207, -0.001288]|18/0/10|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+ens_mixture|online_rank_rss|NLL|28/140/4|0.208641|0.208641|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|NLL|28/140/4|0.208641|0.211410|-0.002769 [-0.004207, -0.001288]|18/0/10|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|online_rank_rss|NLL|28/140/4|0.208641|0.208641|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|NLL|28/140/4|0.208641|0.211410|-0.002769 [-0.004207, -0.001288]|18/0/10|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|NLL|28/140/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|NLL|28/140/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|Brier|28/140/4|0.059648|0.059648|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|Brier|28/140/4|0.059648|0.059648|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|Brier|28/140/4|0.059648|0.059648|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|Brier|28/140/4|0.059627|0.059648|-0.000022 [-0.000161, +0.000200]|17/0/11|PPO-Expert (Hist)/MD-S3/0 +0.000645|
|bounded_zero_gate|reducible_lq|Brier|28/140/4|0.059486|0.059648|-0.000162 [-0.001817, +0.001242]|14/0/14|CoPO (Hist)/MD-S4/1 +0.005104|
|online_rank_rss|reducible_lq|Brier|28/140/4|0.058673|0.059648|-0.000975 [-0.001636, -0.000314]|17/0/11|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|ens_mixture|reducible_lq|Brier|28/140/4|0.059648|0.059648|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|Brier|28/140/4|0.059648|0.059648|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|Brier|28/140/4|0.059648|0.059648|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Brier|28/140/4|0.058673|0.059648|-0.000975 [-0.001636, -0.000314]|17/0/11|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|online_rank_rss+risk_epig|reducible_lq|Brier|28/140/4|0.058673|0.059648|-0.000975 [-0.001636, -0.000314]|17/0/11|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|ens_mixture|prob_ucb|Brier|28/140/4|0.059648|0.059648|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|Brier|28/140/4|0.059648|0.059648|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|Brier|28/140/4|0.059648|0.059648|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Brier|28/140/4|0.058673|0.059648|-0.000975 [-0.001636, -0.000314]|17/0/11|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|online_rank_rss+risk_epig|prob_ucb|Brier|28/140/4|0.058673|0.059648|-0.000975 [-0.001636, -0.000314]|17/0/11|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|online_rank_rss+ens_mixture|online_rank_rss|Brier|28/140/4|0.058673|0.058673|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Brier|28/140/4|0.058673|0.059648|-0.000975 [-0.001636, -0.000314]|17/0/11|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|online_rank_rss+risk_epig|online_rank_rss|Brier|28/140/4|0.058673|0.058673|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Brier|28/140/4|0.058673|0.059648|-0.000975 [-0.001636, -0.000314]|17/0/11|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Brier|28/140/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Brier|28/140/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|Top20|28/140/4|8.793750|8.793750|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|Top20|28/140/4|8.793750|8.793750|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|Top20|28/140/4|8.793750|8.793750|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|Top20|28/140/4|8.831250|8.793750|+0.037500 [+0.006250, +0.081250]|5/23/0|CoPO (Hist)/MD-S3/0 +0.000000|
|bounded_zero_gate|reducible_lq|Top20|28/140/4|9.137500|8.793750|+0.343750 [+0.125000, +0.587500]|16/7/5|PPO-Expert (Hist)/MD-S1/1 -1.000000|
|online_rank_rss|reducible_lq|Top20|28/140/4|9.231250|8.793750|+0.437500 [+0.200000, +0.675000]|18/8/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|ens_mixture|reducible_lq|Top20|28/140/4|8.793750|8.793750|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|Top20|28/140/4|8.793750|8.793750|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|Top20|28/140/4|8.793750|8.793750|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Top20|28/140/4|9.231250|8.793750|+0.437500 [+0.200000, +0.675000]|18/8/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|online_rank_rss+risk_epig|reducible_lq|Top20|28/140/4|9.231250|8.793750|+0.437500 [+0.200000, +0.675000]|18/8/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|ens_mixture|prob_ucb|Top20|28/140/4|8.793750|8.793750|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|Top20|28/140/4|8.793750|8.793750|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|Top20|28/140/4|8.793750|8.793750|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Top20|28/140/4|9.231250|8.793750|+0.437500 [+0.200000, +0.675000]|18/8/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|online_rank_rss+risk_epig|prob_ucb|Top20|28/140/4|9.231250|8.793750|+0.437500 [+0.200000, +0.675000]|18/8/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|online_rank_rss+ens_mixture|online_rank_rss|Top20|28/140/4|9.231250|9.231250|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Top20|28/140/4|9.231250|8.793750|+0.437500 [+0.200000, +0.675000]|18/8/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|online_rank_rss+risk_epig|online_rank_rss|Top20|28/140/4|9.231250|9.231250|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Top20|28/140/4|9.231250|8.793750|+0.437500 [+0.200000, +0.675000]|18/8/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Top20|28/140/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Top20|28/140/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/28/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|wall_s|28/140/4|3.680657|3.567044|+0.113613 [+0.062954, +0.163423]|5/0/23|PPO-Expert (Hist)/MD-S2/0 +0.360201|
|full_var_lq|reducible_lq|wall_s|28/140/4|3.539445|3.567044|-0.027599 [-0.088243, +0.033045]|19/0/9|PPO-Expert (Hist)/MD-S2/0 +0.441535|
|latent_greedy|reducible_lq|wall_s|28/140/4|3.523206|3.567044|-0.043838 [-0.100511, -0.012996]|18/0/10|SAC-MD (Hist)/MD-S4/0 +0.535200|
|sparse_shrink|reducible_lq|wall_s|28/140/4|3.539604|3.567044|-0.027441 [-0.059586, +0.007163]|18/0/10|SAC-MD (Hist)/MD-S4/0 +0.959776|
|bounded_zero_gate|reducible_lq|wall_s|28/140/4|3.480693|3.567044|-0.086351 [-0.098400, -0.074302]|16/0/12|SAC-MD (Hist)/MD-S4/0 +0.671081|
|online_rank_rss|reducible_lq|wall_s|28/140/4|4.319518|3.567044|+0.752473 [+0.707901, +0.787081]|0/0/28|SAC-MD (Hist)/MD-S4/0 +1.391358|
|ens_mixture|reducible_lq|wall_s|28/140/4|5.249140|3.567044|+1.682096 [+1.622734, +1.741458]|0/0/28|SAC-MD (Hist)/MD-S4/0 +2.306736|
|risk_epig|reducible_lq|wall_s|28/140/4|5.192342|3.567044|+1.625298 [+1.598576, +1.658426]|0/0/28|SAC-MD (Hist)/MD-S4/0 +2.027430|
|gp_ids|reducible_lq|wall_s|28/140/4|5.295533|3.567044|+1.728488 [+1.704884, +1.757923]|0/0/28|PPO-Expert (Hist)/MD-S2/0 +2.129465|
|online_rank_rss+ens_mixture|reducible_lq|wall_s|28/140/4|3.616020|3.567044|+0.048976 [-0.050817, +0.148768]|14/0/14|SAC-MD (Hist)/MD-S4/0 +1.323514|
|online_rank_rss+risk_epig|reducible_lq|wall_s|28/140/4|3.528075|3.567044|-0.038969 [-0.181039, +0.103101]|16/0/12|SAC-MD (Hist)/MD-S4/0 +1.175899|
|ens_mixture|prob_ucb|wall_s|28/140/4|5.249140|3.680657|+1.568483 [+1.535824, +1.601143]|0/0/28|SAC-MD (Hist)/MD-S4/0 +2.076972|
|risk_epig|prob_ucb|wall_s|28/140/4|5.192342|3.680657|+1.511685 [+1.482705, +1.557903]|0/0/28|PPO-Expert (Hist)/MD-S1/0 +2.077791|
|gp_ids|prob_ucb|wall_s|28/140/4|5.295533|3.680657|+1.614875 [+1.566256, +1.651575]|0/0/28|SAC-MD (Hist)/MD-S1/0 +2.176650|
|online_rank_rss+ens_mixture|prob_ucb|wall_s|28/140/4|3.616020|3.680657|-0.064637 [-0.190476, +0.061201]|16/0/12|SAC-MD (Hist)/MD-S4/0 +1.093750|
|online_rank_rss+risk_epig|prob_ucb|wall_s|28/140/4|3.528075|3.680657|-0.152582 [-0.320698, +0.015535]|18/0/10|SAC-MD (Hist)/MD-S4/0 +0.946134|
|online_rank_rss+ens_mixture|online_rank_rss|wall_s|28/140/4|3.616020|4.319518|-0.703498 [-0.837898, -0.569098]|28/0/0|PPO-Expert (Hist)/MD-S4/1 -0.030273|
|online_rank_rss+ens_mixture|ens_mixture|wall_s|28/140/4|3.616020|5.249140|-1.633121 [-1.728548, -1.535047]|28/0/0|SAC-MD (Hist)/MD-S3/1 -0.772232|
|online_rank_rss+risk_epig|online_rank_rss|wall_s|28/140/4|3.528075|4.319518|-0.791442 [-0.968120, -0.614765]|27/0/1|PPO-Expert (Hist)/MD-S4/1 +0.113501|
|online_rank_rss+risk_epig|risk_epig|wall_s|28/140/4|3.528075|5.192342|-1.664267 [-1.812743, -1.515791]|28/0/0|SAC-MD (Hist)/MD-S4/0 -0.851531|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|wall_s|28/140/4|-0.703498|1.682096|-2.385594 [-2.513381, -2.242948]|28/0/0|CoPO (Hist)/MD-S4/1 -1.218545|
|online_rank_rss+risk_epig 增量|risk_epig 增量|wall_s|28/140/4|-0.791442|1.625298|-2.416740 [-2.599824, -2.233656]|28/0/0|CoPO (Hist)/MD-S4/1 -1.285093|
|prob_ucb|reducible_lq|selection_s|28/140/4|1.005883|0.875590|+0.130292 [+0.106780, +0.151899]|0/0/28|Route-MPC (Hist)/MD-S2/0 +0.200411|
|full_var_lq|reducible_lq|selection_s|28/140/4|0.856158|0.875590|-0.019433 [-0.035308, -0.001587]|21/0/7|SAC-MD (Hist)/MD-S4/0 +0.075735|
|latent_greedy|reducible_lq|selection_s|28/140/4|0.843286|0.875590|-0.032304 [-0.051655, -0.012953]|21/0/7|SAC-MD (Hist)/MD-S4/0 +0.117064|
|sparse_shrink|reducible_lq|selection_s|28/140/4|0.861646|0.875590|-0.013944 [-0.024140, -0.000846]|19/0/9|SAC-MD (Hist)/MD-S4/0 +0.159870|
|bounded_zero_gate|reducible_lq|selection_s|28/140/4|0.849220|0.875590|-0.026370 [-0.029499, -0.022055]|19/0/9|PPO-Expert (Hist)/MD-S2/0 +0.145793|
|online_rank_rss|reducible_lq|selection_s|28/140/4|0.866097|0.875590|-0.009493 [-0.012609, -0.006378]|17/0/11|SAC-MD (Hist)/MD-S4/0 +0.135729|
|ens_mixture|reducible_lq|selection_s|28/140/4|2.511001|0.875590|+1.635411 [+1.610047, +1.660775]|0/0/28|Route-MPC (Hist)/MD-S2/0 +1.810734|
|risk_epig|reducible_lq|selection_s|28/140/4|2.487301|0.875590|+1.611710 [+1.593051, +1.635602]|0/0/28|SAC-MD (Hist)/MD-S3/0 +1.847359|
|gp_ids|reducible_lq|selection_s|28/140/4|2.542687|0.875590|+1.667096 [+1.648544, +1.687536]|0/0/28|CoPO (Hist)/MD-S1/0 +1.857210|
|online_rank_rss+ens_mixture|reducible_lq|selection_s|28/140/4|1.507035|0.875590|+0.631445 [+0.586472, +0.676418]|0/0/28|SAC-MD (Hist)/MD-S4/0 +1.019617|
|online_rank_rss+risk_epig|reducible_lq|selection_s|28/140/4|1.439722|0.875590|+0.564131 [+0.502478, +0.625785]|0/0/28|PPO-Expert (Hist)/MD-S4/0 +0.948080|
|ens_mixture|prob_ucb|selection_s|28/140/4|2.511001|1.005883|+1.505119 [+1.492140, +1.517871]|0/0/28|SAC-MD (Hist)/MD-S1/0 +1.721319|
|risk_epig|prob_ucb|selection_s|28/140/4|2.487301|1.005883|+1.481418 [+1.449014, +1.528298]|0/0/28|SAC-MD (Hist)/MD-S1/0 +1.782050|
|gp_ids|prob_ucb|selection_s|28/140/4|2.542687|1.005883|+1.536804 [+1.504836, +1.565156]|0/0/28|CoPO (Hist)/MD-S4/0 +1.773776|
|online_rank_rss+ens_mixture|prob_ucb|selection_s|28/140/4|1.507035|1.005883|+0.501152 [+0.444736, +0.557569]|0/0/28|SAC-MD (Hist)/MD-S4/0 +0.912808|
|online_rank_rss+risk_epig|prob_ucb|selection_s|28/140/4|1.439722|1.005883|+0.433839 [+0.360743, +0.506935]|0/0/28|PPO-Expert (Hist)/MD-S4/0 +0.782916|
|online_rank_rss+ens_mixture|online_rank_rss|selection_s|28/140/4|1.507035|0.866097|+0.640938 [+0.599081, +0.682796]|0/0/28|SAC-MD (Hist)/MD-S3/1 +0.952374|
|online_rank_rss+ens_mixture|ens_mixture|selection_s|28/140/4|1.507035|2.511001|-1.003966 [-1.055904, -0.953473]|28/0/0|SAC-MD (Hist)/MD-S3/1 -0.631769|
|online_rank_rss+risk_epig|online_rank_rss|selection_s|28/140/4|1.439722|0.866097|+0.573625 [+0.515087, +0.632162]|0/0/28|SAC-MD (Hist)/MD-S3/1 +0.905873|
|online_rank_rss+risk_epig|risk_epig|selection_s|28/140/4|1.439722|2.487301|-1.047579 [-1.101702, -0.993456]|28/0/0|PPO-Expert (Hist)/MD-S4/1 -0.661642|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|selection_s|28/140/4|0.640938|1.635411|-0.994473 [-1.045382, -0.944906]|28/0/0|CoPO (Hist)/MD-S4/1 -0.519526|
|online_rank_rss+risk_epig 增量|risk_epig 增量|selection_s|28/140/4|0.573625|1.611710|-1.038085 [-1.089093, -0.987078]|28/0/0|CoPO (Hist)/MD-S4/1 -0.550967|
|prob_ucb|reducible_lq|adaptation_s|28/140/4|2.308062|2.302520|+0.005542 [-0.041946, +0.054323]|16/0/12|Route-MPC (Hist)/MD-S2/0 +0.174752|
|full_var_lq|reducible_lq|adaptation_s|28/140/4|2.281105|2.302520|-0.021415 [-0.053555, +0.013386]|17/0/11|SAC-MD (Hist)/MD-S4/0 +0.197220|
|latent_greedy|reducible_lq|adaptation_s|28/140/4|2.271909|2.302520|-0.030611 [-0.078947, +0.017725]|16/0/12|SAC-MD (Hist)/MD-S4/0 +0.334870|
|sparse_shrink|reducible_lq|adaptation_s|28/140/4|2.284368|2.302520|-0.018152 [-0.045218, +0.017055]|15/0/13|SAC-MD (Hist)/MD-S4/0 +0.412441|
|bounded_zero_gate|reducible_lq|adaptation_s|28/140/4|2.248274|2.302520|-0.054246 [-0.057922, -0.050478]|17/0/11|PPO-Expert (Hist)/MD-S2/0 +0.381747|
|online_rank_rss|reducible_lq|adaptation_s|28/140/4|2.967021|2.302520|+0.664501 [+0.652887, +0.678813]|0/0/28|PPO-Expert (Hist)/MD-S2/0 +1.023536|
|ens_mixture|reducible_lq|adaptation_s|28/140/4|2.312844|2.302520|+0.010324 [-0.017078, +0.037726]|15/0/13|SAC-MD (Hist)/MD-S4/0 +0.308222|
|risk_epig|reducible_lq|adaptation_s|28/140/4|2.301716|2.302520|-0.000804 [-0.035731, +0.040794]|15/0/13|SAC-MD (Hist)/MD-S4/0 +0.241409|
|gp_ids|reducible_lq|adaptation_s|28/140/4|2.322681|2.302520|+0.020161 [+0.001825, +0.038496]|14/0/14|SAC-MD (Hist)/MD-S2/0 +0.202053|
|online_rank_rss+ens_mixture|reducible_lq|adaptation_s|28/140/4|1.831168|2.302520|-0.471352 [-0.530175, -0.412528]|26/0/2|SAC-MD (Hist)/MD-S4/0 +0.219693|
|online_rank_rss+risk_epig|reducible_lq|adaptation_s|28/140/4|1.799551|2.302520|-0.502969 [-0.577923, -0.428015]|26/0/2|SAC-MD (Hist)/MD-S4/0 +0.143111|
|ens_mixture|prob_ucb|adaptation_s|28/140/4|2.312844|2.308062|+0.004782 [-0.037117, +0.072790]|14/0/14|SAC-MD (Hist)/MD-S3/0 +0.282403|
|risk_epig|prob_ucb|adaptation_s|28/140/4|2.301716|2.308062|-0.006346 [-0.071445, +0.077022]|15/0/13|SAC-MD (Hist)/MD-S3/0 +0.326522|
|gp_ids|prob_ucb|adaptation_s|28/140/4|2.322681|2.308062|+0.014618 [-0.048913, +0.078150]|14/0/14|SAC-MD (Hist)/MD-S3/0 +0.281705|
|online_rank_rss+ens_mixture|prob_ucb|adaptation_s|28/140/4|1.831168|2.308062|-0.476894 [-0.575710, -0.373718]|27/0/1|SAC-MD (Hist)/MD-S4/0 +0.191046|
|online_rank_rss+risk_epig|prob_ucb|adaptation_s|28/140/4|1.799551|2.308062|-0.508511 [-0.609002, -0.403191]|27/0/1|SAC-MD (Hist)/MD-S4/0 +0.114464|
|online_rank_rss+ens_mixture|online_rank_rss|adaptation_s|28/140/4|1.831168|2.967021|-1.135853 [-1.191977, -1.078381]|28/0/0|CoPO (Hist)/MD-S4/1 -0.687541|
|online_rank_rss+ens_mixture|ens_mixture|adaptation_s|28/140/4|1.831168|2.312844|-0.481676 [-0.537147, -0.431492]|28/0/0|SAC-MD (Hist)/MD-S4/0 -0.088529|
|online_rank_rss+risk_epig|online_rank_rss|adaptation_s|28/140/4|1.799551|2.967021|-1.167470 [-1.239725, -1.095215]|28/0/0|CoPO (Hist)/MD-S4/1 -0.720342|
|online_rank_rss+risk_epig|risk_epig|adaptation_s|28/140/4|1.799551|2.301716|-0.502165 [-0.568653, -0.435677]|28/0/0|PPO-Expert (Hist)/MD-S4/0 -0.096066|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|adaptation_s|28/140/4|-1.135853|0.010324|-1.146176 [-1.200899, -1.098692]|28/0/0|CoPO (Hist)/MD-S4/1 -0.439639|
|online_rank_rss+risk_epig 增量|risk_epig 增量|adaptation_s|28/140/4|-1.167470|-0.000804|-1.166666 [-1.230455, -1.102876]|28/0/0|CoPO (Hist)/MD-S4/1 -0.454127|

## B-Covered

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|prob_ucb|reducible_lq|AURC|24/120/3|0.835231|0.834570|+0.000661 [-0.007316, +0.005081]|13/2/9|PPO-Expert (Hist)/MD-S3/1 -0.051023|
|full_var_lq|reducible_lq|AURC|24/120/3|0.834477|0.834570|-0.000093 [-0.001170, +0.000800]|12/3/9|PPO-Expert (Hist)/MD-S1/1 -0.005850|
|latent_greedy|reducible_lq|AURC|24/120/3|0.827082|0.834570|-0.007488 [-0.015513, -0.002430]|7/2/15|SAC-MD (Hist)/MD-S2/1 -0.058684|
|sparse_shrink|reducible_lq|AURC|24/120/3|0.834736|0.834570|+0.000166 [-0.000558, +0.000600]|9/7/8|PPO-Expert (Hist)/MD-S1/0 -0.003750|
|bounded_zero_gate|reducible_lq|AURC|24/120/3|0.836337|0.834570|+0.001767 [-0.003383, +0.006157]|16/2/6|PPO-Expert (Hist)/MD-S1/1 -0.011650|
|online_rank_rss|reducible_lq|AURC|24/120/3|0.837573|0.834570|+0.003002 [+0.001837, +0.003959]|14/3/7|CoPO (Hist)/MD-S1/0 -0.010189|
|ens_mixture|reducible_lq|AURC|24/120/3|0.784904|0.834570|-0.049666 [-0.141685, -0.002006]|8/2/14|PPO-Expert (Hist)/MD-S3/0 -0.665278|
|risk_epig|reducible_lq|AURC|24/120/3|0.602410|0.834570|-0.232160 [-0.236377, -0.226950]|0/0/24|CoPO (Hist)/MD-S2/1 -0.478424|
|gp_ids|reducible_lq|AURC|24/120/3|0.796231|0.834570|-0.038339 [-0.065145, -0.020832]|2/2/20|PPO-Expert (Hist)/MD-S3/0 -0.161111|
|online_rank_rss+ens_mixture|reducible_lq|AURC|24/120/3|0.783090|0.834570|-0.051480 [-0.132511, -0.010597]|7/2/15|PPO-Expert (Hist)/MD-S3/0 -0.659583|
|online_rank_rss+risk_epig|reducible_lq|AURC|24/120/3|0.607035|0.834570|-0.227536 [-0.235239, -0.223640]|0/0/24|SAC-MD (Hist)/MD-S4/1 -0.450543|
|ens_mixture|prob_ucb|AURC|24/120/3|0.784904|0.835231|-0.050327 [-0.134369, -0.007087]|8/2/14|PPO-Expert (Hist)/MD-S3/0 -0.657500|
|risk_epig|prob_ucb|AURC|24/120/3|0.602410|0.835231|-0.232821 [-0.237372, -0.229061]|0/0/24|CoPO (Hist)/MD-S2/1 -0.476630|
|gp_ids|prob_ucb|AURC|24/120/3|0.796231|0.835231|-0.039000 [-0.057830, -0.025913]|1/2/21|PPO-Expert (Hist)/MD-S3/0 -0.153333|
|online_rank_rss+ens_mixture|prob_ucb|AURC|24/120/3|0.783090|0.835231|-0.052141 [-0.125195, -0.014815]|5/2/17|PPO-Expert (Hist)/MD-S3/0 -0.651806|
|online_rank_rss+risk_epig|prob_ucb|AURC|24/120/3|0.607035|0.835231|-0.228197 [-0.228721, -0.227923]|0/0/24|SAC-MD (Hist)/MD-S4/1 -0.452663|
|online_rank_rss+ens_mixture|online_rank_rss|AURC|24/120/3|0.783090|0.837573|-0.054482 [-0.134348, -0.014542]|5/2/17|PPO-Expert (Hist)/MD-S3/0 -0.658750|
|online_rank_rss+ens_mixture|ens_mixture|AURC|24/120/3|0.783090|0.784904|-0.001814 [-0.009326, +0.009174]|9/2/13|SAC-MD (Hist)/MD-S2/0 -0.067121|
|online_rank_rss+risk_epig|online_rank_rss|AURC|24/120/3|0.607035|0.837573|-0.230538 [-0.237076, -0.226850]|0/0/24|SAC-MD (Hist)/MD-S4/1 -0.451087|
|online_rank_rss+risk_epig|risk_epig|AURC|24/120/3|0.607035|0.602410|+0.004624 [+0.001137, +0.009426]|15/0/9|PPO-Expert (Hist)/MD-S3/1 -0.041136|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|AURC|24/120/3|-0.054482|-0.049666|-0.004816 [-0.012536, +0.007337]|10/3/11|SAC-MD (Hist)/MD-S2/0 -0.090265|
|online_rank_rss+risk_epig 增量|risk_epig 增量|AURC|24/120/3|-0.230538|-0.232160|+0.001622 [-0.000699, +0.005467]|15/0/9|PPO-Expert (Hist)/MD-S3/1 -0.047159|
|prob_ucb|reducible_lq|R(100)|24/120/3|0.983250|0.979681|+0.003569 [-0.001231, +0.012860]|4/15/5|PPO-Expert (Hist)/MD-S1/1 -0.056000|
|full_var_lq|reducible_lq|R(100)|24/120/3|0.976806|0.979681|-0.002875 [-0.004000, -0.000758]|0/18/6|PPO-Expert (Hist)/MD-S1/1 -0.032000|
|latent_greedy|reducible_lq|R(100)|24/120/3|0.964505|0.979681|-0.015176 [-0.022923, -0.004117]|1/16/7|PPO-Expert (Hist)/MD-S1/1 -0.168000|
|sparse_shrink|reducible_lq|R(100)|24/120/3|0.979447|0.979681|-0.000234 [-0.001270, +0.000568]|2/21/1|SAC-MD (Hist)/MD-S1/1 -0.013793|
|bounded_zero_gate|reducible_lq|R(100)|24/120/3|0.981991|0.979681|+0.002310 [-0.000214, +0.005222]|4/18/2|SAC-MD (Hist)/MD-S1/1 -0.010345|
|online_rank_rss|reducible_lq|R(100)|24/120/3|0.981287|0.979681|+0.001606 [-0.002923, +0.007364]|3/16/5|SAC-MD (Hist)/MD-S2/1 -0.026316|
|ens_mixture|reducible_lq|R(100)|24/120/3|0.893289|0.979681|-0.086392 [-0.201797, -0.010063]|1/10/13|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|R(100)|24/120/3|0.667924|0.979681|-0.311757 [-0.325653, -0.303135]|0/0/24|CoPO (Hist)/MD-S2/1 -0.573913|
|gp_ids|reducible_lq|R(100)|24/120/3|0.920072|0.979681|-0.059609 [-0.072331, -0.050271]|0/8/16|CoPO (Hist)/MD-S2/0 -0.176471|
|online_rank_rss+ens_mixture|reducible_lq|R(100)|24/120/3|0.891889|0.979681|-0.087792 [-0.181052, -0.025571]|0/8/16|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|R(100)|24/120/3|0.673329|0.979681|-0.306352 [-0.310020, -0.301078]|0/0/24|CoPO (Hist)/MD-S2/1 -0.513043|
|ens_mixture|prob_ucb|R(100)|24/120/3|0.893289|0.983250|-0.089961 [-0.200566, -0.022923]|0/10/14|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|R(100)|24/120/3|0.667924|0.983250|-0.315326 [-0.324731, -0.301905]|0/0/24|CoPO (Hist)/MD-S2/1 -0.573913|
|gp_ids|prob_ucb|R(100)|24/120/3|0.920072|0.983250|-0.063178 [-0.071408, -0.054996]|0/8/16|PPO-Expert (Hist)/MD-S1/0 -0.200000|
|online_rank_rss+ens_mixture|prob_ucb|R(100)|24/120/3|0.891889|0.983250|-0.091361 [-0.179821, -0.038431]|0/8/16|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|R(100)|24/120/3|0.673329|0.983250|-0.309921 [-0.320818, -0.299847]|0/0/24|CoPO (Hist)/MD-S2/1 -0.513043|
|online_rank_rss+ens_mixture|online_rank_rss|R(100)|24/120/3|0.891889|0.981287|-0.089399 [-0.178129, -0.032934]|0/8/16|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|R(100)|24/120/3|0.891889|0.893289|-0.001400 [-0.015508, +0.020745]|6/12/6|SAC-MD (Hist)/MD-S2/0 -0.145455|
|online_rank_rss+risk_epig|online_rank_rss|R(100)|24/120/3|0.673329|0.981287|-0.307959 [-0.315322, -0.298155]|0/0/24|CoPO (Hist)/MD-S2/1 -0.513043|
|online_rank_rss+risk_epig|risk_epig|R(100)|24/120/3|0.673329|0.667924|+0.005405 [-0.001475, +0.015633]|12/3/9|PPO-Expert (Hist)/MD-S3/1 -0.054545|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R(100)|24/120/3|-0.089399|-0.086392|-0.003006 [-0.022871, +0.023668]|7/11/6|SAC-MD (Hist)/MD-S2/0 -0.230303|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R(100)|24/120/3|-0.307959|-0.311757|+0.003799 [-0.008839, +0.015254]|14/3/7|SAC-MD (Hist)/MD-S2/0 -0.096970|
|prob_ucb|reducible_lq|R_UU(100)|24/120/3|0.982405|0.978898|+0.003507 [-0.002292, +0.015030]|4/17/3|PPO-Expert (Hist)/MD-S1/1 -0.093333|
|full_var_lq|reducible_lq|R_UU(100)|24/120/3|0.975677|0.978898|-0.003222 [-0.005000, +0.000000]|0/19/5|PPO-Expert (Hist)/MD-S1/1 -0.040000|
|latent_greedy|reducible_lq|R_UU(100)|24/120/3|0.963880|0.978898|-0.015019 [-0.024792, -0.004779]|1/16/7|PPO-Expert (Hist)/MD-S1/1 -0.173333|
|sparse_shrink|reducible_lq|R_UU(100)|24/120/3|0.978772|0.978898|-0.000126 [-0.000379, +0.000000]|1/22/1|SAC-MD (Hist)/MD-S1/1 -0.009091|
|bounded_zero_gate|reducible_lq|R_UU(100)|24/120/3|0.982568|0.978898|+0.003669 [+0.000125, +0.007758]|4/19/1|CoPO (Hist)/MD-S1/1 -0.009524|
|online_rank_rss|reducible_lq|R_UU(100)|24/120/3|0.979386|0.978898|+0.000488 [-0.004792, +0.004939]|3/17/4|SAC-MD (Hist)/MD-S2/1 -0.033333|
|ens_mixture|reducible_lq|R_UU(100)|24/120/3|0.890237|0.978898|-0.088661 [-0.194583, -0.009723]|1/10/13|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|R_UU(100)|24/120/3|0.668369|0.978898|-0.310530 [-0.335179, -0.293707]|0/0/24|CoPO (Hist)/MD-S2/1 -0.589474|
|gp_ids|reducible_lq|R_UU(100)|24/120/3|0.917837|0.978898|-0.061061 [-0.080827, -0.043954]|0/8/16|CoPO (Hist)/MD-S3/1 -0.242105|
|online_rank_rss+ens_mixture|reducible_lq|R_UU(100)|24/120/3|0.892587|0.978898|-0.086311 [-0.170151, -0.024164]|0/8/16|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|R_UU(100)|24/120/3|0.668593|0.978898|-0.310305 [-0.321730, -0.303438]|0/0/24|CoPO (Hist)/MD-S2/1 -0.536842|
|ens_mixture|prob_ucb|R_UU(100)|24/120/3|0.890237|0.982405|-0.092168 [-0.192292, -0.024753]|1/10/13|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|R_UU(100)|24/120/3|0.668369|0.982405|-0.314036 [-0.332960, -0.300411]|0/1/23|CoPO (Hist)/MD-S2/1 -0.589474|
|gp_ids|prob_ucb|R_UU(100)|24/120/3|0.917837|0.982405|-0.064568 [-0.078608, -0.041662]|1/8/15|CoPO (Hist)/MD-S3/1 -0.242105|
|online_rank_rss+ens_mixture|prob_ucb|R_UU(100)|24/120/3|0.892587|0.982405|-0.089818 [-0.167859, -0.039194]|1/8/15|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|R_UU(100)|24/120/3|0.668593|0.982405|-0.313812 [-0.319511, -0.303457]|0/0/24|CoPO (Hist)/MD-S2/1 -0.536842|
|online_rank_rss+ens_mixture|online_rank_rss|R_UU(100)|24/120/3|0.892587|0.979386|-0.086799 [-0.165359, -0.029103]|0/8/16|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|R_UU(100)|24/120/3|0.892587|0.890237|+0.002350 [-0.014441, +0.024432]|8/11/5|SAC-MD (Hist)/MD-S2/0 -0.160000|
|online_rank_rss+risk_epig|online_rank_rss|R_UU(100)|24/120/3|0.668593|0.979386|-0.310793 [-0.323045, -0.300957]|0/0/24|CoPO (Hist)/MD-S2/1 -0.536842|
|online_rank_rss+risk_epig|risk_epig|R_UU(100)|24/120/3|0.668593|0.668369|+0.000224 [-0.009730, +0.013449]|11/2/11|PPO-Expert (Hist)/MD-S1/0 -0.075000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R_UU(100)|24/120/3|-0.086799|-0.088661|+0.001862 [-0.019380, +0.029224]|9/10/5|SAC-MD (Hist)/MD-S2/0 -0.248000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R_UU(100)|24/120/3|-0.310793|-0.310530|-0.000263 [-0.014669, +0.012134]|11/2/11|SAC-MD (Hist)/MD-S2/0 -0.096000|
|prob_ucb|reducible_lq|Cluster Recall@100|23/115/3|0.995833|0.992262|+0.003571 [+0.000000, +0.010714]|1/22/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|Cluster Recall@100|23/115/3|0.992262|0.992262|+0.000000 [+0.000000, +0.000000]|0/23/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|Cluster Recall@100|23/115/3|0.988690|0.992262|-0.003571 [-0.010714, +0.000000]|0/22/1|SAC-MD (Hist)/MD-S2/0 -0.085714|
|sparse_shrink|reducible_lq|Cluster Recall@100|23/115/3|0.992262|0.992262|+0.000000 [+0.000000, +0.000000]|0/23/0|CoPO (Hist)/MD-S1/0 +0.000000|
|bounded_zero_gate|reducible_lq|Cluster Recall@100|23/115/3|0.994643|0.992262|+0.002381 [+0.000000, +0.007143]|1/22/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss|reducible_lq|Cluster Recall@100|23/115/3|0.994444|0.992262|+0.002183 [+0.000000, +0.006548]|1/21/1|SAC-MD (Hist)/MD-S2/1 -0.033333|
|ens_mixture|reducible_lq|Cluster Recall@100|23/115/3|0.924603|0.992262|-0.067659 [-0.170833, -0.011310]|1/14/8|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|Cluster Recall@100|23/115/3|0.954484|0.992262|-0.037778 [-0.096667, +0.000000]|0/18/5|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|gp_ids|reducible_lq|Cluster Recall@100|23/115/3|0.986706|0.992262|-0.005556 [-0.016667, +0.000000]|0/22/1|CoPO (Hist)/MD-S3/1 -0.133333|
|online_rank_rss+ens_mixture|reducible_lq|Cluster Recall@100|23/115/3|0.920437|0.992262|-0.071825 [-0.170833, -0.016667]|1/14/8|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|Cluster Recall@100|23/115/3|0.960040|0.992262|-0.032222 [-0.088333, +0.000000]|0/18/5|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|ens_mixture|prob_ucb|Cluster Recall@100|23/115/3|0.924603|0.995833|-0.071230 [-0.170833, -0.020833]|0/15/8|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|Cluster Recall@100|23/115/3|0.954484|0.995833|-0.041349 [-0.096667, -0.010714]|0/17/6|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|gp_ids|prob_ucb|Cluster Recall@100|23/115/3|0.986706|0.995833|-0.009127 [-0.016667, +0.000000]|0/21/2|CoPO (Hist)/MD-S3/1 -0.133333|
|online_rank_rss+ens_mixture|prob_ucb|Cluster Recall@100|23/115/3|0.920437|0.995833|-0.075397 [-0.170833, -0.016667]|1/14/8|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|Cluster Recall@100|23/115/3|0.960040|0.995833|-0.035794 [-0.088333, -0.008333]|0/17/6|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|online_rank_rss+ens_mixture|online_rank_rss|Cluster Recall@100|23/115/3|0.920437|0.994444|-0.074008 [-0.170833, -0.016667]|1/14/8|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|Cluster Recall@100|23/115/3|0.920437|0.924603|-0.004167 [-0.016667, +0.004167]|2/20/1|SAC-MD (Hist)/MD-S2/0 -0.200000|
|online_rank_rss+risk_epig|online_rank_rss|Cluster Recall@100|23/115/3|0.960040|0.994444|-0.034405 [-0.088333, -0.006548]|1/16/6|PPO-Expert (Hist)/MD-S2/0 -0.266667|
|online_rank_rss+risk_epig|risk_epig|Cluster Recall@100|23/115/3|0.960040|0.954484|+0.005556 [+0.000000, +0.008333]|2/21/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Cluster Recall@100|23/115/3|-0.074008|-0.067659|-0.006349 [-0.023214, +0.004167]|2/20/1|SAC-MD (Hist)/MD-S2/0 -0.285714|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Cluster Recall@100|23/115/3|-0.034405|-0.037778|+0.003373 [-0.006548, +0.008333]|3/19/1|SAC-MD (Hist)/MD-S2/0 -0.085714|
|prob_ucb|reducible_lq|NLL|24/120/3|0.166044|0.166044|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|NLL|24/120/3|0.166044|0.166044|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|NLL|24/120/3|0.166044|0.166044|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|NLL|24/120/3|0.166238|0.166044|+0.000194 [-0.000336, +0.001108]|9/0/15|PPO-Expert (Hist)/MD-S1/1 +0.002473|
|bounded_zero_gate|reducible_lq|NLL|24/120/3|0.173965|0.166044|+0.007922 [+0.004260, +0.013630]|2/0/22|PPO-Expert (Hist)/MD-S2/1 +0.023828|
|online_rank_rss|reducible_lq|NLL|24/120/3|0.162484|0.166044|-0.003560 [-0.004450, -0.002267]|16/0/8|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|ens_mixture|reducible_lq|NLL|24/120/3|0.166044|0.166044|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|NLL|24/120/3|0.166044|0.166044|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|NLL|24/120/3|0.166044|0.166044|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|NLL|24/120/3|0.162484|0.166044|-0.003560 [-0.004450, -0.002267]|16/0/8|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|reducible_lq|NLL|24/120/3|0.162484|0.166044|-0.003560 [-0.004450, -0.002267]|16/0/8|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|ens_mixture|prob_ucb|NLL|24/120/3|0.166044|0.166044|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|NLL|24/120/3|0.166044|0.166044|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|NLL|24/120/3|0.166044|0.166044|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|NLL|24/120/3|0.162484|0.166044|-0.003560 [-0.004450, -0.002267]|16/0/8|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|prob_ucb|NLL|24/120/3|0.162484|0.166044|-0.003560 [-0.004450, -0.002267]|16/0/8|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+ens_mixture|online_rank_rss|NLL|24/120/3|0.162484|0.162484|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|NLL|24/120/3|0.162484|0.166044|-0.003560 [-0.004450, -0.002267]|16/0/8|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+risk_epig|online_rank_rss|NLL|24/120/3|0.162484|0.162484|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|NLL|24/120/3|0.162484|0.166044|-0.003560 [-0.004450, -0.002267]|16/0/8|PPO-Expert (Hist)/MD-S2/0 +0.003768|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|NLL|24/120/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|NLL|24/120/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|Brier|24/120/3|0.046678|0.046678|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|Brier|24/120/3|0.046678|0.046678|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|Brier|24/120/3|0.046678|0.046678|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|Brier|24/120/3|0.046682|0.046678|+0.000004 [-0.000182, +0.000303]|13/0/11|PPO-Expert (Hist)/MD-S3/0 +0.000645|
|bounded_zero_gate|reducible_lq|Brier|24/120/3|0.047280|0.046678|+0.000602 [+0.000082, +0.001628]|10/0/14|CoPO (Hist)/MD-S4/1 +0.005104|
|online_rank_rss|reducible_lq|Brier|24/120/3|0.045379|0.046678|-0.001299 [-0.001741, -0.000624]|15/0/9|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|ens_mixture|reducible_lq|Brier|24/120/3|0.046678|0.046678|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|Brier|24/120/3|0.046678|0.046678|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|Brier|24/120/3|0.046678|0.046678|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Brier|24/120/3|0.045379|0.046678|-0.001299 [-0.001741, -0.000624]|15/0/9|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|online_rank_rss+risk_epig|reducible_lq|Brier|24/120/3|0.045379|0.046678|-0.001299 [-0.001741, -0.000624]|15/0/9|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|ens_mixture|prob_ucb|Brier|24/120/3|0.046678|0.046678|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|Brier|24/120/3|0.046678|0.046678|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|Brier|24/120/3|0.046678|0.046678|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Brier|24/120/3|0.045379|0.046678|-0.001299 [-0.001741, -0.000624]|15/0/9|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|online_rank_rss+risk_epig|prob_ucb|Brier|24/120/3|0.045379|0.046678|-0.001299 [-0.001741, -0.000624]|15/0/9|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|online_rank_rss+ens_mixture|online_rank_rss|Brier|24/120/3|0.045379|0.045379|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Brier|24/120/3|0.045379|0.046678|-0.001299 [-0.001741, -0.000624]|15/0/9|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|online_rank_rss+risk_epig|online_rank_rss|Brier|24/120/3|0.045379|0.045379|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Brier|24/120/3|0.045379|0.046678|-0.001299 [-0.001741, -0.000624]|15/0/9|PPO-Expert (Hist)/MD-S4/1 +0.001042|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Brier|24/120/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Brier|24/120/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|Top20|24/120/3|10.858333|10.858333|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|full_var_lq|reducible_lq|Top20|24/120/3|10.858333|10.858333|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|latent_greedy|reducible_lq|Top20|24/120/3|10.858333|10.858333|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|sparse_shrink|reducible_lq|Top20|24/120/3|10.908333|10.858333|+0.050000 [+0.025000, +0.100000]|5/19/0|CoPO (Hist)/MD-S3/0 +0.000000|
|bounded_zero_gate|reducible_lq|Top20|24/120/3|11.183333|10.858333|+0.325000 [+0.075000, +0.725000]|14/5/5|PPO-Expert (Hist)/MD-S1/1 -1.000000|
|online_rank_rss|reducible_lq|Top20|24/120/3|11.341667|10.858333|+0.483333 [+0.100000, +0.800000]|15/7/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|ens_mixture|reducible_lq|Top20|24/120/3|10.858333|10.858333|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|reducible_lq|Top20|24/120/3|10.858333|10.858333|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|reducible_lq|Top20|24/120/3|10.858333|10.858333|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Top20|24/120/3|11.341667|10.858333|+0.483333 [+0.100000, +0.800000]|15/7/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|online_rank_rss+risk_epig|reducible_lq|Top20|24/120/3|11.341667|10.858333|+0.483333 [+0.100000, +0.800000]|15/7/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|ens_mixture|prob_ucb|Top20|24/120/3|10.858333|10.858333|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|risk_epig|prob_ucb|Top20|24/120/3|10.858333|10.858333|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|gp_ids|prob_ucb|Top20|24/120/3|10.858333|10.858333|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Top20|24/120/3|11.341667|10.858333|+0.483333 [+0.100000, +0.800000]|15/7/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|online_rank_rss+risk_epig|prob_ucb|Top20|24/120/3|11.341667|10.858333|+0.483333 [+0.100000, +0.800000]|15/7/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|online_rank_rss+ens_mixture|online_rank_rss|Top20|24/120/3|11.341667|11.341667|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Top20|24/120/3|11.341667|10.858333|+0.483333 [+0.100000, +0.800000]|15/7/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|online_rank_rss+risk_epig|online_rank_rss|Top20|24/120/3|11.341667|11.341667|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Top20|24/120/3|11.341667|10.858333|+0.483333 [+0.100000, +0.800000]|15/7/2|SAC-MD (Hist)/MD-S2/0 -0.400000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Top20|24/120/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Top20|24/120/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/24/0|CoPO (Hist)/MD-S1/0 +0.000000|
|prob_ucb|reducible_lq|wall_s|24/120/3|3.651740|3.562652|+0.089088 [+0.038341, +0.136791]|5/0/19|PPO-Expert (Hist)/MD-S2/0 +0.360201|
|full_var_lq|reducible_lq|wall_s|24/120/3|3.507678|3.562652|-0.054974 [-0.102338, +0.011565]|18/0/6|PPO-Expert (Hist)/MD-S2/0 +0.441535|
|latent_greedy|reducible_lq|wall_s|24/120/3|3.510514|3.562652|-0.052138 [-0.128323, -0.011015]|16/0/8|SAC-MD (Hist)/MD-S4/0 +0.535200|
|sparse_shrink|reducible_lq|wall_s|24/120/3|3.540338|3.562652|-0.022314 [-0.073789, +0.023824]|16/0/8|SAC-MD (Hist)/MD-S4/0 +0.959776|
|bounded_zero_gate|reducible_lq|wall_s|24/120/3|3.482233|3.562652|-0.080419 [-0.092653, -0.070861]|14/0/10|SAC-MD (Hist)/MD-S4/0 +0.671081|
|online_rank_rss|reducible_lq|wall_s|24/120/3|4.302471|3.562652|+0.739820 [+0.682625, +0.783729]|0/0/24|SAC-MD (Hist)/MD-S4/0 +1.391358|
|ens_mixture|reducible_lq|wall_s|24/120/3|5.226422|3.562652|+1.663770 [+1.613893, +1.745842]|0/0/24|SAC-MD (Hist)/MD-S4/0 +2.306736|
|risk_epig|reducible_lq|wall_s|24/120/3|5.172329|3.562652|+1.609678 [+1.591250, +1.620555]|0/0/24|SAC-MD (Hist)/MD-S4/0 +2.027430|
|gp_ids|reducible_lq|wall_s|24/120/3|5.290771|3.562652|+1.728119 [+1.701844, +1.774589]|0/0/24|PPO-Expert (Hist)/MD-S2/0 +2.129465|
|online_rank_rss+ens_mixture|reducible_lq|wall_s|24/120/3|3.640199|3.562652|+0.077548 [-0.064892, +0.153094]|12/0/12|SAC-MD (Hist)/MD-S4/0 +1.323514|
|online_rank_rss+risk_epig|reducible_lq|wall_s|24/120/3|3.569640|3.562652|+0.006988 [-0.185236, +0.103478]|13/0/11|SAC-MD (Hist)/MD-S4/0 +1.175899|
|ens_mixture|prob_ucb|wall_s|24/120/3|5.226422|3.651740|+1.574682 [+1.521761, +1.609051]|0/0/24|SAC-MD (Hist)/MD-S4/0 +2.076972|
|risk_epig|prob_ucb|wall_s|24/120/3|5.172329|3.651740|+1.520590 [+1.480438, +1.582213]|0/0/24|PPO-Expert (Hist)/MD-S1/0 +2.077791|
|gp_ids|prob_ucb|wall_s|24/120/3|5.290771|3.651740|+1.639031 [+1.615793, +1.663502]|0/0/24|SAC-MD (Hist)/MD-S1/0 +2.176650|
|online_rank_rss+ens_mixture|prob_ucb|wall_s|24/120/3|3.640199|3.651740|-0.011541 [-0.157025, +0.106099]|13/0/11|SAC-MD (Hist)/MD-S4/0 +1.093750|
|online_rank_rss+risk_epig|prob_ucb|wall_s|24/120/3|3.569640|3.651740|-0.082100 [-0.277368, +0.064382]|15/0/9|SAC-MD (Hist)/MD-S4/0 +0.946134|
|online_rank_rss+ens_mixture|online_rank_rss|wall_s|24/120/3|3.640199|4.302471|-0.662272 [-0.848621, -0.538184]|24/0/0|PPO-Expert (Hist)/MD-S4/1 -0.030273|
|online_rank_rss+ens_mixture|ens_mixture|wall_s|24/120/3|3.640199|5.226422|-1.586223 [-1.678786, -1.487135]|24/0/0|SAC-MD (Hist)/MD-S3/1 -0.772232|
|online_rank_rss+risk_epig|online_rank_rss|wall_s|24/120/3|3.569640|4.302471|-0.732831 [-0.968965, -0.579901]|23/0/1|PPO-Expert (Hist)/MD-S4/1 +0.113501|
|online_rank_rss+risk_epig|risk_epig|wall_s|24/120/3|3.569640|5.172329|-1.602689 [-1.776485, -1.513751]|24/0/0|SAC-MD (Hist)/MD-S4/0 -0.851531|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|wall_s|24/120/3|-0.662272|1.663770|-2.326042 [-2.462514, -2.169759]|24/0/0|CoPO (Hist)/MD-S4/1 -1.218545|
|online_rank_rss+risk_epig 增量|risk_epig 增量|wall_s|24/120/3|-0.732831|1.609678|-2.342509 [-2.560214, -2.200455]|24/0/0|CoPO (Hist)/MD-S4/1 -1.285093|
|prob_ucb|reducible_lq|selection_s|24/120/3|0.994301|0.874181|+0.120120 [+0.094710, +0.142988]|0/0/24|PPO-Expert (Hist)/MD-S2/0 +0.194359|
|full_var_lq|reducible_lq|selection_s|24/120/3|0.846355|0.874181|-0.027826 [-0.040675, -0.019209]|20/0/4|SAC-MD (Hist)/MD-S4/0 +0.075735|
|latent_greedy|reducible_lq|selection_s|24/120/3|0.836247|0.874181|-0.037934 [-0.057843, -0.010493]|19/0/5|SAC-MD (Hist)/MD-S4/0 +0.117064|
|sparse_shrink|reducible_lq|selection_s|24/120/3|0.860385|0.874181|-0.013795 [-0.027390, +0.005306]|17/0/7|SAC-MD (Hist)/MD-S4/0 +0.159870|
|bounded_zero_gate|reducible_lq|selection_s|24/120/3|0.847941|0.874181|-0.026240 [-0.030411, -0.019955]|16/0/8|PPO-Expert (Hist)/MD-S2/0 +0.145793|
|online_rank_rss|reducible_lq|selection_s|24/120/3|0.865567|0.874181|-0.008614 [-0.013087, -0.005696]|15/0/9|SAC-MD (Hist)/MD-S4/0 +0.135729|
|ens_mixture|reducible_lq|selection_s|24/120/3|2.500843|0.874181|+1.626662 [+1.606546, +1.659892]|0/0/24|SAC-MD (Hist)/MD-S3/0 +1.805586|
|risk_epig|reducible_lq|selection_s|24/120/3|2.485781|0.874181|+1.611600 [+1.589784, +1.648697]|0/0/24|SAC-MD (Hist)/MD-S3/0 +1.847359|
|gp_ids|reducible_lq|selection_s|24/120/3|2.547077|0.874181|+1.672896 [+1.647391, +1.700149]|0/0/24|CoPO (Hist)/MD-S1/0 +1.857210|
|online_rank_rss+ens_mixture|reducible_lq|selection_s|24/120/3|1.521707|0.874181|+0.647526 [+0.589743, +0.681184]|0/0/24|SAC-MD (Hist)/MD-S4/0 +1.019617|
|online_rank_rss+risk_epig|reducible_lq|selection_s|24/120/3|1.460585|0.874181|+0.586404 [+0.507643, +0.628348]|0/0/24|PPO-Expert (Hist)/MD-S4/0 +0.948080|
|ens_mixture|prob_ucb|selection_s|24/120/3|2.500843|0.994301|+1.506542 [+1.483885, +1.518837]|0/0/24|SAC-MD (Hist)/MD-S1/0 +1.721319|
|risk_epig|prob_ucb|selection_s|24/120/3|2.485781|0.994301|+1.491480 [+1.446796, +1.553986]|0/0/24|SAC-MD (Hist)/MD-S1/0 +1.782050|
|gp_ids|prob_ucb|selection_s|24/120/3|2.547077|0.994301|+1.552776 [+1.528161, +1.577488]|0/0/24|CoPO (Hist)/MD-S4/0 +1.773776|
|online_rank_rss+ens_mixture|prob_ucb|selection_s|24/120/3|1.521707|0.994301|+0.527406 [+0.467082, +0.586474]|0/0/24|SAC-MD (Hist)/MD-S4/0 +0.912808|
|online_rank_rss+risk_epig|prob_ucb|selection_s|24/120/3|1.460585|0.994301|+0.466284 [+0.384982, +0.533637]|0/0/24|PPO-Expert (Hist)/MD-S4/0 +0.782916|
|online_rank_rss+ens_mixture|online_rank_rss|selection_s|24/120/3|1.521707|0.865567|+0.656141 [+0.602830, +0.688244]|0/0/24|SAC-MD (Hist)/MD-S3/1 +0.952374|
|online_rank_rss+ens_mixture|ens_mixture|selection_s|24/120/3|1.521707|2.500843|-0.979136 [-1.016803, -0.932363]|24/0/0|SAC-MD (Hist)/MD-S3/1 -0.631769|
|online_rank_rss+risk_epig|online_rank_rss|selection_s|24/120/3|1.460585|0.865567|+0.595018 [+0.520730, +0.635408]|0/0/24|SAC-MD (Hist)/MD-S3/1 +0.905873|
|online_rank_rss+risk_epig|risk_epig|selection_s|24/120/3|1.460585|2.485781|-1.025196 [-1.088676, -0.966563]|24/0/0|PPO-Expert (Hist)/MD-S4/1 -0.661642|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|selection_s|24/120/3|0.656141|1.626662|-0.970521 [-1.003716, -0.925303]|24/0/0|CoPO (Hist)/MD-S4/1 -0.519526|
|online_rank_rss+risk_epig 增量|risk_epig 增量|selection_s|24/120/3|0.595018|1.611600|-1.016582 [-1.075589, -0.960867]|24/0/0|CoPO (Hist)/MD-S4/1 -0.550967|
|prob_ucb|reducible_lq|adaptation_s|24/120/3|2.280285|2.298752|-0.018466 [-0.063897, +0.023909]|16/0/8|PPO-Expert (Hist)/MD-S2/0 +0.156276|
|full_var_lq|reducible_lq|adaptation_s|24/120/3|2.260274|2.298752|-0.038478 [-0.067284, -0.012370]|16/0/8|SAC-MD (Hist)/MD-S4/0 +0.197220|
|latent_greedy|reducible_lq|adaptation_s|24/120/3|2.256931|2.298752|-0.041821 [-0.098746, +0.032431]|15/0/9|SAC-MD (Hist)/MD-S4/0 +0.334870|
|sparse_shrink|reducible_lq|adaptation_s|24/120/3|2.283378|2.298752|-0.015373 [-0.051592, +0.031569]|13/0/11|SAC-MD (Hist)/MD-S4/0 +0.412441|
|bounded_zero_gate|reducible_lq|adaptation_s|24/120/3|2.246259|2.298752|-0.052493 [-0.055494, -0.048806]|14/0/10|PPO-Expert (Hist)/MD-S2/0 +0.381747|
|online_rank_rss|reducible_lq|adaptation_s|24/120/3|2.964890|2.298752|+0.666138 [+0.649178, +0.685222]|0/0/24|PPO-Expert (Hist)/MD-S2/0 +1.023536|
|ens_mixture|reducible_lq|adaptation_s|24/120/3|2.301608|2.298752|+0.002856 [-0.029358, +0.042724]|13/0/11|SAC-MD (Hist)/MD-S4/0 +0.308222|
|risk_epig|reducible_lq|adaptation_s|24/120/3|2.295761|2.298752|-0.002991 [-0.047168, +0.062491]|13/0/11|SAC-MD (Hist)/MD-S4/0 +0.241409|
|gp_ids|reducible_lq|adaptation_s|24/120/3|2.324773|2.298752|+0.026021 [+0.001071, +0.046674]|11/0/13|SAC-MD (Hist)/MD-S2/0 +0.202053|
|online_rank_rss+ens_mixture|reducible_lq|adaptation_s|24/120/3|1.849663|2.298752|-0.449088 [-0.522208, -0.393256]|22/0/2|SAC-MD (Hist)/MD-S4/0 +0.219693|
|online_rank_rss+risk_epig|reducible_lq|adaptation_s|24/120/3|1.818711|2.298752|-0.480041 [-0.584093, -0.411925]|22/0/2|SAC-MD (Hist)/MD-S4/0 +0.143111|
|ens_mixture|prob_ucb|adaptation_s|24/120/3|2.301608|2.280285|+0.021323 [-0.028706, +0.106621]|11/0/13|SAC-MD (Hist)/MD-S3/0 +0.282403|
|risk_epig|prob_ucb|adaptation_s|24/120/3|2.295761|2.280285|+0.015476 [-0.071077, +0.126388]|11/0/13|SAC-MD (Hist)/MD-S3/0 +0.326522|
|gp_ids|prob_ucb|adaptation_s|24/120/3|2.324773|2.280285|+0.044488 [-0.022838, +0.110571]|10/0/14|SAC-MD (Hist)/MD-S3/0 +0.281705|
|online_rank_rss+ens_mixture|prob_ucb|adaptation_s|24/120/3|1.849663|2.280285|-0.430622 [-0.506798, -0.329358]|23/0/1|SAC-MD (Hist)/MD-S4/0 +0.191046|
|online_rank_rss+risk_epig|prob_ucb|adaptation_s|24/120/3|1.818711|2.280285|-0.461575 [-0.568682, -0.348027]|23/0/1|SAC-MD (Hist)/MD-S4/0 +0.114464|
|online_rank_rss+ens_mixture|online_rank_rss|adaptation_s|24/120/3|1.849663|2.964890|-1.115227 [-1.186224, -1.042434]|24/0/0|CoPO (Hist)/MD-S4/1 -0.687541|
|online_rank_rss+ens_mixture|ens_mixture|adaptation_s|24/120/3|1.849663|2.301608|-0.451945 [-0.492850, -0.427004]|24/0/0|SAC-MD (Hist)/MD-S4/0 -0.088529|
|online_rank_rss+risk_epig|online_rank_rss|adaptation_s|24/120/3|1.818711|2.964890|-1.146179 [-1.248108, -1.061103]|24/0/0|CoPO (Hist)/MD-S4/1 -0.720342|
|online_rank_rss+risk_epig|risk_epig|adaptation_s|24/120/3|1.818711|2.295761|-0.477050 [-0.559798, -0.396938]|24/0/0|PPO-Expert (Hist)/MD-S4/0 -0.096066|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|adaptation_s|24/120/3|-1.115227|0.002856|-1.118083 [-1.156866, -1.085158]|24/0/0|CoPO (Hist)/MD-S4/1 -0.439639|
|online_rank_rss+risk_epig 增量|risk_epig 增量|adaptation_s|24/120/3|-1.146179|-0.002991|-1.143189 [-1.223813, -1.082159]|24/0/0|CoPO (Hist)/MD-S4/1 -0.454127|

## B-Mismatched

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|prob_ucb|reducible_lq|AURC|4/20/1|0.353196|0.391801|-0.038605 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.046121|
|full_var_lq|reducible_lq|AURC|4/20/1|0.389801|0.391801|-0.002000 —|2/0/2|Route-MPC (Hist)/MD-S2/1 -0.011798|
|latent_greedy|reducible_lq|AURC|4/20/1|0.417547|0.391801|+0.025746 —|4/0/0|Route-MPC (Hist)/MD-S4/0 +0.009612|
|sparse_shrink|reducible_lq|AURC|4/20/1|0.387977|0.391801|-0.003824 —|1/1/2|Route-MPC (Hist)/MD-S2/1 -0.013860|
|bounded_zero_gate|reducible_lq|AURC|4/20/1|0.384623|0.391801|-0.007178 —|1/0/3|Route-MPC (Hist)/MD-S2/1 -0.017895|
|online_rank_rss|reducible_lq|AURC|4/20/1|0.389914|0.391801|-0.001887 —|2/0/2|Route-MPC (Hist)/MD-S2/1 -0.016754|
|ens_mixture|reducible_lq|AURC|4/20/1|0.336176|0.391801|-0.055625 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.090000|
|risk_epig|reducible_lq|AURC|4/20/1|0.272406|0.391801|-0.119395 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.202328|
|gp_ids|reducible_lq|AURC|4/20/1|0.301800|0.391801|-0.090001 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.111207|
|online_rank_rss+ens_mixture|reducible_lq|AURC|4/20/1|0.339953|0.391801|-0.051848 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.084526|
|online_rank_rss+risk_epig|reducible_lq|AURC|4/20/1|0.282039|0.391801|-0.109762 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.204095|
|ens_mixture|prob_ucb|AURC|4/20/1|0.336176|0.353196|-0.017020 —|1/0/3|Route-MPC (Hist)/MD-S4/0 -0.043879|
|risk_epig|prob_ucb|AURC|4/20/1|0.272406|0.353196|-0.080790 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.156207|
|gp_ids|prob_ucb|AURC|4/20/1|0.301800|0.353196|-0.051396 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.065086|
|online_rank_rss+ens_mixture|prob_ucb|AURC|4/20/1|0.339953|0.353196|-0.013243 —|1/0/3|Route-MPC (Hist)/MD-S4/0 -0.038405|
|online_rank_rss+risk_epig|prob_ucb|AURC|4/20/1|0.282039|0.353196|-0.071157 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.157974|
|online_rank_rss+ens_mixture|online_rank_rss|AURC|4/20/1|0.339953|0.389914|-0.049962 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.096767|
|online_rank_rss+ens_mixture|ens_mixture|AURC|4/20/1|0.339953|0.336176|+0.003777 —|3/0/1|Route-MPC (Hist)/MD-S2/1 -0.015395|
|online_rank_rss+risk_epig|online_rank_rss|AURC|4/20/1|0.282039|0.389914|-0.107875 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.216336|
|online_rank_rss+risk_epig|risk_epig|AURC|4/20/1|0.282039|0.272406|+0.009633 —|2/0/2|Route-MPC (Hist)/MD-S4/0 -0.001767|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|AURC|4/20/1|-0.049962|-0.055625|+0.005663 —|3/0/1|Route-MPC (Hist)/MD-S4/0 -0.006767|
|online_rank_rss+risk_epig 增量|risk_epig 增量|AURC|4/20/1|-0.107875|-0.119395|+0.011520 —|3/0/1|Route-MPC (Hist)/MD-S4/0 -0.014009|
|prob_ucb|reducible_lq|R(100)|4/20/1|0.356270|0.399277|-0.043008 —|0/0/4|Route-MPC (Hist)/MD-S4/1 -0.052941|
|full_var_lq|reducible_lq|R(100)|4/20/1|0.394809|0.399277|-0.004469 —|2/0/2|Route-MPC (Hist)/MD-S2/1 -0.042105|
|latent_greedy|reducible_lq|R(100)|4/20/1|0.429005|0.399277|+0.029728 —|3/0/1|Route-MPC (Hist)/MD-S4/0 -0.020690|
|sparse_shrink|reducible_lq|R(100)|4/20/1|0.386997|0.399277|-0.012281 —|0/3/1|Route-MPC (Hist)/MD-S2/1 -0.049123|
|bounded_zero_gate|reducible_lq|R(100)|4/20/1|0.385192|0.399277|-0.014086 —|1/1/2|Route-MPC (Hist)/MD-S2/1 -0.049123|
|online_rank_rss|reducible_lq|R(100)|4/20/1|0.396035|0.399277|-0.003243 —|2/0/2|Route-MPC (Hist)/MD-S2/1 -0.049123|
|ens_mixture|reducible_lq|R(100)|4/20/1|0.323974|0.399277|-0.075304 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.172414|
|risk_epig|reducible_lq|R(100)|4/20/1|0.280708|0.399277|-0.118570 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.220690|
|gp_ids|reducible_lq|R(100)|4/20/1|0.300431|0.399277|-0.098846 —|0/0/4|Route-MPC (Hist)/MD-S2/1 -0.133333|
|online_rank_rss+ens_mixture|reducible_lq|R(100)|4/20/1|0.339490|0.399277|-0.059788 —|1/0/3|Route-MPC (Hist)/MD-S4/0 -0.172414|
|online_rank_rss+risk_epig|reducible_lq|R(100)|4/20/1|0.283685|0.399277|-0.115592 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.234483|
|ens_mixture|prob_ucb|R(100)|4/20/1|0.323974|0.356270|-0.032296 —|2/0/2|Route-MPC (Hist)/MD-S4/0 -0.124138|
|risk_epig|prob_ucb|R(100)|4/20/1|0.280708|0.356270|-0.075562 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.172414|
|gp_ids|prob_ucb|R(100)|4/20/1|0.300431|0.356270|-0.055838 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.082759|
|online_rank_rss+ens_mixture|prob_ucb|R(100)|4/20/1|0.339490|0.356270|-0.016780 —|2/1/1|Route-MPC (Hist)/MD-S4/0 -0.124138|
|online_rank_rss+risk_epig|prob_ucb|R(100)|4/20/1|0.283685|0.356270|-0.072585 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.186207|
|online_rank_rss+ens_mixture|online_rank_rss|R(100)|4/20/1|0.339490|0.396035|-0.056545 —|2/0/2|Route-MPC (Hist)/MD-S4/0 -0.165517|
|online_rank_rss+ens_mixture|ens_mixture|R(100)|4/20/1|0.339490|0.323974|+0.015516 —|3/1/0|Route-MPC (Hist)/MD-S4/0 -0.000000|
|online_rank_rss+risk_epig|online_rank_rss|R(100)|4/20/1|0.283685|0.396035|-0.112350 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.227586|
|online_rank_rss+risk_epig|risk_epig|R(100)|4/20/1|0.283685|0.280708|+0.002977 —|3/0/1|Route-MPC (Hist)/MD-S4/0 -0.013793|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R(100)|4/20/1|-0.056545|-0.075304|+0.018759 —|3/0/1|Route-MPC (Hist)/MD-S4/1 -0.011765|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R(100)|4/20/1|-0.112350|-0.118570|+0.006220 —|1/0/3|Route-MPC (Hist)/MD-S4/1 -0.011765|
|prob_ucb|reducible_lq|R_UU(100)|4/20/1|0.352074|0.404412|-0.052338 —|0/0/4|Route-MPC (Hist)/MD-S2/1 -0.066667|
|full_var_lq|reducible_lq|R_UU(100)|4/20/1|0.398002|0.404412|-0.006410 —|2/0/2|Route-MPC (Hist)/MD-S2/1 -0.050980|
|latent_greedy|reducible_lq|R_UU(100)|4/20/1|0.436802|0.404412|+0.032391 —|3/0/1|Route-MPC (Hist)/MD-S4/0 -0.023077|
|sparse_shrink|reducible_lq|R_UU(100)|4/20/1|0.388725|0.404412|-0.015686 —|0/3/1|Route-MPC (Hist)/MD-S2/1 -0.062745|
|bounded_zero_gate|reducible_lq|R_UU(100)|4/20/1|0.387066|0.404412|-0.017345 —|1/1/2|Route-MPC (Hist)/MD-S2/1 -0.062745|
|online_rank_rss|reducible_lq|R_UU(100)|4/20/1|0.398982|0.404412|-0.005430 —|2/0/2|Route-MPC (Hist)/MD-S2/1 -0.058824|
|ens_mixture|reducible_lq|R_UU(100)|4/20/1|0.316591|0.404412|-0.087821 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.192308|
|risk_epig|reducible_lq|R_UU(100)|4/20/1|0.276131|0.404412|-0.128281 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.223077|
|gp_ids|reducible_lq|R_UU(100)|4/20/1|0.290309|0.404412|-0.114103 —|0/0/4|Route-MPC (Hist)/MD-S2/1 -0.156863|
|online_rank_rss+ens_mixture|reducible_lq|R_UU(100)|4/20/1|0.337368|0.404412|-0.067044 —|1/0/3|Route-MPC (Hist)/MD-S4/0 -0.192308|
|online_rank_rss+risk_epig|reducible_lq|R_UU(100)|4/20/1|0.282805|0.404412|-0.121606 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.223077|
|ens_mixture|prob_ucb|R_UU(100)|4/20/1|0.316591|0.352074|-0.035483 —|2/0/2|Route-MPC (Hist)/MD-S4/0 -0.138462|
|risk_epig|prob_ucb|R_UU(100)|4/20/1|0.276131|0.352074|-0.075943 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.169231|
|gp_ids|prob_ucb|R_UU(100)|4/20/1|0.290309|0.352074|-0.061765 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.092308|
|online_rank_rss+ens_mixture|prob_ucb|R_UU(100)|4/20/1|0.337368|0.352074|-0.014706 —|2/1/1|Route-MPC (Hist)/MD-S4/0 -0.138462|
|online_rank_rss+risk_epig|prob_ucb|R_UU(100)|4/20/1|0.282805|0.352074|-0.069268 —|0/1/3|Route-MPC (Hist)/MD-S4/0 -0.169231|
|online_rank_rss+ens_mixture|online_rank_rss|R_UU(100)|4/20/1|0.337368|0.398982|-0.061614 —|1/1/2|Route-MPC (Hist)/MD-S4/0 -0.184615|
|online_rank_rss+ens_mixture|ens_mixture|R_UU(100)|4/20/1|0.337368|0.316591|+0.020777 —|3/1/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig|online_rank_rss|R_UU(100)|4/20/1|0.282805|0.398982|-0.116176 —|0/0/4|Route-MPC (Hist)/MD-S4/0 -0.215385|
|online_rank_rss+risk_epig|risk_epig|R_UU(100)|4/20/1|0.282805|0.276131|+0.006674 —|3/1/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R_UU(100)|4/20/1|-0.061614|-0.087821|+0.026207 —|3/0/1|Route-MPC (Hist)/MD-S4/1 -0.011765|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R_UU(100)|4/20/1|-0.116176|-0.128281|+0.012104 —|2/0/2|Route-MPC (Hist)/MD-S4/1 -0.011765|
|prob_ucb|reducible_lq|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|full_var_lq|reducible_lq|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|latent_greedy|reducible_lq|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|sparse_shrink|reducible_lq|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|bounded_zero_gate|reducible_lq|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss|reducible_lq|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|ens_mixture|reducible_lq|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|risk_epig|reducible_lq|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|gp_ids|reducible_lq|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig|reducible_lq|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|ens_mixture|prob_ucb|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|risk_epig|prob_ucb|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|gp_ids|prob_ucb|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig|prob_ucb|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|online_rank_rss|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig|online_rank_rss|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Cluster Recall@100|4/20/1|1.000000|1.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Cluster Recall@100|4/20/1|0.000000|0.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Cluster Recall@100|4/20/1|0.000000|0.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|prob_ucb|reducible_lq|NLL|4/20/1|0.347507|0.347507|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|full_var_lq|reducible_lq|NLL|4/20/1|0.347507|0.347507|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|latent_greedy|reducible_lq|NLL|4/20/1|0.347507|0.347507|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|sparse_shrink|reducible_lq|NLL|4/20/1|0.347297|0.347507|-0.000211 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -0.000066|
|bounded_zero_gate|reducible_lq|NLL|4/20/1|0.342268|0.347507|-0.005240 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -0.000388|
|online_rank_rss|reducible_lq|NLL|4/20/1|0.347111|0.347507|-0.000396 —|2/0/2|Route-MPC (Hist)/MD-S4/0 +0.000633|
|ens_mixture|reducible_lq|NLL|4/20/1|0.347507|0.347507|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|risk_epig|reducible_lq|NLL|4/20/1|0.347507|0.347507|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|gp_ids|reducible_lq|NLL|4/20/1|0.347507|0.347507|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|NLL|4/20/1|0.347111|0.347507|-0.000396 —|2/0/2|Route-MPC (Hist)/MD-S4/0 +0.000633|
|online_rank_rss+risk_epig|reducible_lq|NLL|4/20/1|0.347111|0.347507|-0.000396 —|2/0/2|Route-MPC (Hist)/MD-S4/0 +0.000633|
|ens_mixture|prob_ucb|NLL|4/20/1|0.347507|0.347507|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|risk_epig|prob_ucb|NLL|4/20/1|0.347507|0.347507|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|gp_ids|prob_ucb|NLL|4/20/1|0.347507|0.347507|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|NLL|4/20/1|0.347111|0.347507|-0.000396 —|2/0/2|Route-MPC (Hist)/MD-S4/0 +0.000633|
|online_rank_rss+risk_epig|prob_ucb|NLL|4/20/1|0.347111|0.347507|-0.000396 —|2/0/2|Route-MPC (Hist)/MD-S4/0 +0.000633|
|online_rank_rss+ens_mixture|online_rank_rss|NLL|4/20/1|0.347111|0.347111|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|NLL|4/20/1|0.347111|0.347507|-0.000396 —|2/0/2|Route-MPC (Hist)/MD-S4/0 +0.000633|
|online_rank_rss+risk_epig|online_rank_rss|NLL|4/20/1|0.347111|0.347111|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|NLL|4/20/1|0.347111|0.347507|-0.000396 —|2/0/2|Route-MPC (Hist)/MD-S4/0 +0.000633|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|NLL|4/20/1|0.000000|0.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|NLL|4/20/1|0.000000|0.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|prob_ucb|reducible_lq|Brier|4/20/1|0.098560|0.098560|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|full_var_lq|reducible_lq|Brier|4/20/1|0.098560|0.098560|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|latent_greedy|reducible_lq|Brier|4/20/1|0.098560|0.098560|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|sparse_shrink|reducible_lq|Brier|4/20/1|0.098461|0.098560|-0.000099 —|4/0/0|Route-MPC (Hist)/MD-S4/0 -0.000066|
|bounded_zero_gate|reducible_lq|Brier|4/20/1|0.096106|0.098560|-0.002454 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -0.001723|
|online_rank_rss|reducible_lq|Brier|4/20/1|0.098556|0.098560|-0.000004 —|2/0/2|Route-MPC (Hist)/MD-S4/1 +0.000350|
|ens_mixture|reducible_lq|Brier|4/20/1|0.098560|0.098560|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|risk_epig|reducible_lq|Brier|4/20/1|0.098560|0.098560|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|gp_ids|reducible_lq|Brier|4/20/1|0.098560|0.098560|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Brier|4/20/1|0.098556|0.098560|-0.000004 —|2/0/2|Route-MPC (Hist)/MD-S4/1 +0.000350|
|online_rank_rss+risk_epig|reducible_lq|Brier|4/20/1|0.098556|0.098560|-0.000004 —|2/0/2|Route-MPC (Hist)/MD-S4/1 +0.000350|
|ens_mixture|prob_ucb|Brier|4/20/1|0.098560|0.098560|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|risk_epig|prob_ucb|Brier|4/20/1|0.098560|0.098560|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|gp_ids|prob_ucb|Brier|4/20/1|0.098560|0.098560|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Brier|4/20/1|0.098556|0.098560|-0.000004 —|2/0/2|Route-MPC (Hist)/MD-S4/1 +0.000350|
|online_rank_rss+risk_epig|prob_ucb|Brier|4/20/1|0.098556|0.098560|-0.000004 —|2/0/2|Route-MPC (Hist)/MD-S4/1 +0.000350|
|online_rank_rss+ens_mixture|online_rank_rss|Brier|4/20/1|0.098556|0.098556|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Brier|4/20/1|0.098556|0.098560|-0.000004 —|2/0/2|Route-MPC (Hist)/MD-S4/1 +0.000350|
|online_rank_rss+risk_epig|online_rank_rss|Brier|4/20/1|0.098556|0.098556|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Brier|4/20/1|0.098556|0.098560|-0.000004 —|2/0/2|Route-MPC (Hist)/MD-S4/1 +0.000350|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Brier|4/20/1|0.000000|0.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Brier|4/20/1|0.000000|0.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|prob_ucb|reducible_lq|Top20|4/20/1|2.600000|2.600000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|full_var_lq|reducible_lq|Top20|4/20/1|2.600000|2.600000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|latent_greedy|reducible_lq|Top20|4/20/1|2.600000|2.600000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|sparse_shrink|reducible_lq|Top20|4/20/1|2.600000|2.600000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|bounded_zero_gate|reducible_lq|Top20|4/20/1|3.000000|2.600000|+0.400000 —|2/2/0|Route-MPC (Hist)/MD-S4/1 +0.000000|
|online_rank_rss|reducible_lq|Top20|4/20/1|2.900000|2.600000|+0.300000 —|3/1/0|Route-MPC (Hist)/MD-S4/1 +0.000000|
|ens_mixture|reducible_lq|Top20|4/20/1|2.600000|2.600000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|risk_epig|reducible_lq|Top20|4/20/1|2.600000|2.600000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|gp_ids|reducible_lq|Top20|4/20/1|2.600000|2.600000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Top20|4/20/1|2.900000|2.600000|+0.300000 —|3/1/0|Route-MPC (Hist)/MD-S4/1 +0.000000|
|online_rank_rss+risk_epig|reducible_lq|Top20|4/20/1|2.900000|2.600000|+0.300000 —|3/1/0|Route-MPC (Hist)/MD-S4/1 +0.000000|
|ens_mixture|prob_ucb|Top20|4/20/1|2.600000|2.600000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|risk_epig|prob_ucb|Top20|4/20/1|2.600000|2.600000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|gp_ids|prob_ucb|Top20|4/20/1|2.600000|2.600000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Top20|4/20/1|2.900000|2.600000|+0.300000 —|3/1/0|Route-MPC (Hist)/MD-S4/1 +0.000000|
|online_rank_rss+risk_epig|prob_ucb|Top20|4/20/1|2.900000|2.600000|+0.300000 —|3/1/0|Route-MPC (Hist)/MD-S4/1 +0.000000|
|online_rank_rss+ens_mixture|online_rank_rss|Top20|4/20/1|2.900000|2.900000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Top20|4/20/1|2.900000|2.600000|+0.300000 —|3/1/0|Route-MPC (Hist)/MD-S4/1 +0.000000|
|online_rank_rss+risk_epig|online_rank_rss|Top20|4/20/1|2.900000|2.900000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Top20|4/20/1|2.900000|2.600000|+0.300000 —|3/1/0|Route-MPC (Hist)/MD-S4/1 +0.000000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Top20|4/20/1|0.000000|0.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Top20|4/20/1|0.000000|0.000000|+0.000000 —|0/4/0|Route-MPC (Hist)/MD-S4/0 +0.000000|
|prob_ucb|reducible_lq|wall_s|4/20/1|3.767409|3.580223|+0.187186 —|0/0/4|Route-MPC (Hist)/MD-S2/0 +0.357130|
|full_var_lq|reducible_lq|wall_s|4/20/1|3.634748|3.580223|+0.054526 —|1/0/3|Route-MPC (Hist)/MD-S2/0 +0.191483|
|latent_greedy|reducible_lq|wall_s|4/20/1|3.561284|3.580223|-0.018938 —|2/0/2|Route-MPC (Hist)/MD-S2/0 +0.079224|
|sparse_shrink|reducible_lq|wall_s|4/20/1|3.537402|3.580223|-0.042820 —|2/0/2|Route-MPC (Hist)/MD-S2/1 +0.034160|
|bounded_zero_gate|reducible_lq|wall_s|4/20/1|3.476075|3.580223|-0.104147 —|2/0/2|Route-MPC (Hist)/MD-S4/0 +0.251180|
|online_rank_rss|reducible_lq|wall_s|4/20/1|4.370656|3.580223|+0.790434 —|0/0/4|Route-MPC (Hist)/MD-S4/0 +0.961801|
|ens_mixture|reducible_lq|wall_s|4/20/1|5.317296|3.580223|+1.737074 —|0/0/4|Route-MPC (Hist)/MD-S4/0 +2.147653|
|risk_epig|reducible_lq|wall_s|4/20/1|5.252381|3.580223|+1.672159 —|0/0/4|Route-MPC (Hist)/MD-S2/0 +1.949143|
|gp_ids|reducible_lq|wall_s|4/20/1|5.309818|3.580223|+1.729596 —|0/0/4|Route-MPC (Hist)/MD-S4/0 +1.924668|
|online_rank_rss+ens_mixture|reducible_lq|wall_s|4/20/1|3.543482|3.580223|-0.036741 —|2/0/2|Route-MPC (Hist)/MD-S4/0 +0.482415|
|online_rank_rss+risk_epig|reducible_lq|wall_s|4/20/1|3.403381|3.580223|-0.176842 —|3/0/1|Route-MPC (Hist)/MD-S4/0 +0.301071|
|ens_mixture|prob_ucb|wall_s|4/20/1|5.317296|3.767409|+1.549887 —|0/0/4|Route-MPC (Hist)/MD-S4/0 +1.944287|
|risk_epig|prob_ucb|wall_s|4/20/1|5.252381|3.767409|+1.484972 —|0/0/4|Route-MPC (Hist)/MD-S4/0 +1.656871|
|gp_ids|prob_ucb|wall_s|4/20/1|5.309818|3.767409|+1.542409 —|0/0/4|Route-MPC (Hist)/MD-S4/0 +1.721303|
|online_rank_rss+ens_mixture|prob_ucb|wall_s|4/20/1|3.543482|3.767409|-0.223927 —|3/0/1|Route-MPC (Hist)/MD-S4/0 +0.279050|
|online_rank_rss+risk_epig|prob_ucb|wall_s|4/20/1|3.403381|3.767409|-0.364028 —|3/0/1|Route-MPC (Hist)/MD-S4/0 +0.097705|
|online_rank_rss+ens_mixture|online_rank_rss|wall_s|4/20/1|3.543482|4.370656|-0.827174 —|4/0/0|Route-MPC (Hist)/MD-S4/0 -0.479386|
|online_rank_rss+ens_mixture|ens_mixture|wall_s|4/20/1|3.543482|5.317296|-1.773814 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -1.443294|
|online_rank_rss+risk_epig|online_rank_rss|wall_s|4/20/1|3.403381|4.370656|-0.967275 —|4/0/0|Route-MPC (Hist)/MD-S4/0 -0.660730|
|online_rank_rss+risk_epig|risk_epig|wall_s|4/20/1|3.403381|5.252381|-1.849000 —|4/0/0|Route-MPC (Hist)/MD-S4/0 -1.559165|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|wall_s|4/20/1|-0.827174|1.737074|-2.564248 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -2.045762|
|online_rank_rss+risk_epig 增量|risk_epig 增量|wall_s|4/20/1|-0.967275|1.672159|-2.639434 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -2.305879|
|prob_ucb|reducible_lq|selection_s|4/20/1|1.040628|0.879818|+0.160810 —|0/0/4|Route-MPC (Hist)/MD-S2/0 +0.200411|
|full_var_lq|reducible_lq|selection_s|4/20/1|0.885567|0.879818|+0.005748 —|1/0/3|Route-MPC (Hist)/MD-S2/1 +0.060062|
|latent_greedy|reducible_lq|selection_s|4/20/1|0.864404|0.879818|-0.015414 —|2/0/2|Route-MPC (Hist)/MD-S2/1 +0.039480|
|sparse_shrink|reducible_lq|selection_s|4/20/1|0.865427|0.879818|-0.014391 —|2/0/2|Route-MPC (Hist)/MD-S2/1 +0.058975|
|bounded_zero_gate|reducible_lq|selection_s|4/20/1|0.853057|0.879818|-0.026761 —|3/0/1|Route-MPC (Hist)/MD-S2/0 +0.018537|
|online_rank_rss|reducible_lq|selection_s|4/20/1|0.867688|0.879818|-0.012131 —|2/0/2|Route-MPC (Hist)/MD-S4/0 +0.019015|
|ens_mixture|reducible_lq|selection_s|4/20/1|2.541476|0.879818|+1.661658 —|0/0/4|Route-MPC (Hist)/MD-S2/0 +1.810734|
|risk_epig|reducible_lq|selection_s|4/20/1|2.491860|0.879818|+1.612042 —|0/0/4|Route-MPC (Hist)/MD-S2/0 +1.747060|
|gp_ids|reducible_lq|selection_s|4/20/1|2.529515|0.879818|+1.649697 —|0/0/4|Route-MPC (Hist)/MD-S2/0 +1.732536|
|online_rank_rss+ens_mixture|reducible_lq|selection_s|4/20/1|1.463018|0.879818|+0.583200 —|0/0/4|Route-MPC (Hist)/MD-S2/1 +0.746138|
|online_rank_rss+risk_epig|reducible_lq|selection_s|4/20/1|1.377132|0.879818|+0.497314 —|0/0/4|Route-MPC (Hist)/MD-S2/1 +0.585959|
|ens_mixture|prob_ucb|selection_s|4/20/1|2.541476|1.040628|+1.500849 —|0/0/4|Route-MPC (Hist)/MD-S2/0 +1.610323|
|risk_epig|prob_ucb|selection_s|4/20/1|2.491860|1.040628|+1.451232 —|0/0/4|Route-MPC (Hist)/MD-S2/0 +1.546649|
|gp_ids|prob_ucb|selection_s|4/20/1|2.529515|1.040628|+1.488887 —|0/0/4|Route-MPC (Hist)/MD-S2/0 +1.532125|
|online_rank_rss+ens_mixture|prob_ucb|selection_s|4/20/1|1.463018|1.040628|+0.422391 —|0/0/4|Route-MPC (Hist)/MD-S2/1 +0.575465|
|online_rank_rss+risk_epig|prob_ucb|selection_s|4/20/1|1.377132|1.040628|+0.336505 —|0/0/4|Route-MPC (Hist)/MD-S4/0 +0.445657|
|online_rank_rss+ens_mixture|online_rank_rss|selection_s|4/20/1|1.463018|0.867688|+0.595331 —|0/0/4|Route-MPC (Hist)/MD-S2/1 +0.795283|
|online_rank_rss+ens_mixture|ens_mixture|selection_s|4/20/1|1.463018|2.541476|-1.078458 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -0.828468|
|online_rank_rss+risk_epig|online_rank_rss|selection_s|4/20/1|1.377132|0.867688|+0.509445 —|0/0/4|Route-MPC (Hist)/MD-S2/1 +0.635105|
|online_rank_rss+risk_epig|risk_epig|selection_s|4/20/1|1.377132|2.491860|-1.114728 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -0.961956|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|selection_s|4/20/1|0.595331|1.661658|-1.066327 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -0.779323|
|online_rank_rss+risk_epig 增量|risk_epig 增量|selection_s|4/20/1|0.509445|1.612042|-1.102597 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -0.912811|
|prob_ucb|reducible_lq|adaptation_s|4/20/1|2.391393|2.313825|+0.077568 —|0/0/4|Route-MPC (Hist)/MD-S2/0 +0.174752|
|full_var_lq|reducible_lq|adaptation_s|4/20/1|2.343600|2.313825|+0.029774 —|1/0/3|Route-MPC (Hist)/MD-S2/1 +0.080376|
|latent_greedy|reducible_lq|adaptation_s|4/20/1|2.316844|2.313825|+0.003019 —|1/0/3|Route-MPC (Hist)/MD-S2/1 +0.119587|
|sparse_shrink|reducible_lq|adaptation_s|4/20/1|2.287338|2.313825|-0.026487 —|2/0/2|Route-MPC (Hist)/MD-S4/1 +0.116467|
|bounded_zero_gate|reducible_lq|adaptation_s|4/20/1|2.254322|2.313825|-0.059504 —|3/0/1|Route-MPC (Hist)/MD-S2/0 +0.046334|
|online_rank_rss|reducible_lq|adaptation_s|4/20/1|2.973413|2.313825|+0.659588 —|0/0/4|Route-MPC (Hist)/MD-S4/0 +0.759555|
|ens_mixture|reducible_lq|adaptation_s|4/20/1|2.346552|2.313825|+0.032727 —|2/0/2|Route-MPC (Hist)/MD-S2/0 +0.149521|
|risk_epig|reducible_lq|adaptation_s|4/20/1|2.319580|2.313825|+0.005755 —|2/0/2|Route-MPC (Hist)/MD-S2/0 +0.092030|
|gp_ids|reducible_lq|adaptation_s|4/20/1|2.316404|2.313825|+0.002579 —|3/0/1|Route-MPC (Hist)/MD-S2/0 +0.082072|
|online_rank_rss+ens_mixture|reducible_lq|adaptation_s|4/20/1|1.775683|2.313825|-0.538142 —|4/0/0|Route-MPC (Hist)/MD-S4/0 -0.433752|
|online_rank_rss+risk_epig|reducible_lq|adaptation_s|4/20/1|1.742072|2.313825|-0.571753 —|4/0/0|Route-MPC (Hist)/MD-S4/0 -0.470006|
|ens_mixture|prob_ucb|adaptation_s|4/20/1|2.346552|2.391393|-0.044841 —|3/0/1|Route-MPC (Hist)/MD-S4/0 +0.051558|
|risk_epig|prob_ucb|adaptation_s|4/20/1|2.319580|2.391393|-0.071813 —|4/0/0|Route-MPC (Hist)/MD-S4/0 -0.027964|
|gp_ids|prob_ucb|adaptation_s|4/20/1|2.316404|2.391393|-0.074989 —|4/0/0|Route-MPC (Hist)/MD-S4/1 -0.031956|
|online_rank_rss+ens_mixture|prob_ucb|adaptation_s|4/20/1|1.775683|2.391393|-0.615710 —|4/0/0|Route-MPC (Hist)/MD-S4/0 -0.481410|
|online_rank_rss+risk_epig|prob_ucb|adaptation_s|4/20/1|1.742072|2.391393|-0.649321 —|4/0/0|Route-MPC (Hist)/MD-S4/0 -0.517665|
|online_rank_rss+ens_mixture|online_rank_rss|adaptation_s|4/20/1|1.775683|2.973413|-1.197730 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -0.973550|
|online_rank_rss+ens_mixture|ens_mixture|adaptation_s|4/20/1|1.775683|2.346552|-0.570869 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -0.395370|
|online_rank_rss+risk_epig|online_rank_rss|adaptation_s|4/20/1|1.742072|2.973413|-1.231341 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -1.049526|
|online_rank_rss+risk_epig|risk_epig|adaptation_s|4/20/1|1.742072|2.319580|-0.577508 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -0.482594|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|adaptation_s|4/20/1|-1.197730|0.032727|-1.230457 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -0.914940|
|online_rank_rss+risk_epig 增量|risk_epig 增量|adaptation_s|4/20/1|-1.231341|0.005755|-1.237096 —|4/0/0|Route-MPC (Hist)/MD-S2/1 -1.002164|

## 极稀疏 M≤20

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|prob_ucb|reducible_lq|AURC|16/80/8|0.743790|0.766602|-0.022813 [-0.059201, +0.006979]|4/0/12|Beam-Search (Hist)/cut_out_rear_gap/0 -0.166000|
|full_var_lq|reducible_lq|AURC|16/80/8|0.766790|0.766602|+0.000188 [-0.002469, +0.002590]|9/0/7|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.011889|
|latent_greedy|reducible_lq|AURC|16/80/8|0.764711|0.766602|-0.001891 [-0.024967, +0.020942]|9/0/7|Linear-MPC (Hist)/cut_out_rear_gap/0 -0.064630|
|sparse_shrink|reducible_lq|AURC|16/80/8|0.765937|0.766602|-0.000666 [-0.002367, +0.001117]|6/1/9|Route-MPC (Hist)/MD-S3/0 -0.008750|
|bounded_zero_gate|reducible_lq|AURC|16/80/8|0.757106|0.766602|-0.009496 [-0.027281, +0.006377]|6/0/10|Route-MPC (Hist)/MD-S3/0 -0.101250|
|online_rank_rss|reducible_lq|AURC|16/80/8|0.772330|0.766602|+0.005727 [-0.001401, +0.012947]|8/0/8|Route-MPC (Hist)/MD-S1/0 -0.041250|
|ens_mixture|reducible_lq|AURC|16/80/8|0.673225|0.766602|-0.093377 [-0.164856, -0.030178]|3/0/13|PPO-Expert (Hist)/MD-S3/0 -0.665278|
|risk_epig|reducible_lq|AURC|16/80/8|0.567661|0.766602|-0.198941 [-0.284273, -0.106451]|2/0/14|IDM-MOBIL (Hist)/cut_out_rear_gap/0 -0.418889|
|gp_ids|reducible_lq|AURC|16/80/8|0.669089|0.766602|-0.097514 [-0.142851, -0.049411]|2/0/14|Route-MPC (Hist)/MD-S3/0 -0.722500|
|online_rank_rss+ens_mixture|reducible_lq|AURC|16/80/8|0.686609|0.766602|-0.079993 [-0.142282, -0.024860]|4/0/12|PPO-Expert (Hist)/MD-S3/0 -0.659583|
|online_rank_rss+risk_epig|reducible_lq|AURC|16/80/8|0.548710|0.766602|-0.217892 [-0.301355, -0.121863]|2/0/14|IDM-MOBIL (Hist)/cut_out_rear_gap/0 -0.423889|
|ens_mixture|prob_ucb|AURC|16/80/8|0.673225|0.743790|-0.070564 [-0.139986, -0.015524]|4/0/12|PPO-Expert (Hist)/MD-S3/0 -0.657500|
|risk_epig|prob_ucb|AURC|16/80/8|0.567661|0.743790|-0.176129 [-0.268074, -0.080865]|2/0/14|IDM-MOBIL (Hist)/cut_out_rear_gap/0 -0.426667|
|gp_ids|prob_ucb|AURC|16/80/8|0.669089|0.743790|-0.074701 [-0.111234, -0.039147]|2/0/14|Route-MPC (Hist)/MD-S3/0 -0.591250|
|online_rank_rss+ens_mixture|prob_ucb|AURC|16/80/8|0.686609|0.743790|-0.057181 [-0.116880, -0.010457]|5/0/11|PPO-Expert (Hist)/MD-S3/0 -0.651806|
|online_rank_rss+risk_epig|prob_ucb|AURC|16/80/8|0.548710|0.743790|-0.195079 [-0.281469, -0.099059]|2/0/14|IDM-MOBIL (Hist)/cut_out_rear_gap/0 -0.431667|
|online_rank_rss+ens_mixture|online_rank_rss|AURC|16/80/8|0.686609|0.772330|-0.085721 [-0.149324, -0.028918]|4/0/12|PPO-Expert (Hist)/MD-S3/0 -0.658750|
|online_rank_rss+ens_mixture|ens_mixture|AURC|16/80/8|0.686609|0.673225|+0.013384 [-0.017563, +0.045274]|11/0/5|CoPO (Hist)/MD-S2/0 -0.061250|
|online_rank_rss+risk_epig|online_rank_rss|AURC|16/80/8|0.548710|0.772330|-0.223619 [-0.306189, -0.129178]|2/0/14|IDM-MOBIL (Hist)/cut_out_rear_gap/0 -0.423333|
|online_rank_rss+risk_epig|risk_epig|AURC|16/80/8|0.548710|0.567661|-0.018951 [-0.034677, -0.003828]|4/0/12|Beam-Search (Hist)/cut_out_rear_gap/0 -0.087333|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|AURC|16/80/8|-0.085721|-0.093377|+0.007656 [-0.024822, +0.041608]|10/0/6|CoPO (Hist)/MD-S2/0 -0.075368|
|online_rank_rss+risk_epig 增量|risk_epig 增量|AURC|16/80/8|-0.223619|-0.198941|-0.024678 [-0.040281, -0.008969]|2/0/14|UCT (Hist)/cut_out_rear_gap/1 -0.071778|
|prob_ucb|reducible_lq|R(100)|16/80/8|0.819368|0.871136|-0.051768 [-0.170449, +0.030671]|3/8/5|Beam-Search (Hist)/cut_out_rear_gap/0 -0.440000|
|full_var_lq|reducible_lq|R(100)|16/80/8|0.872178|0.871136|+0.001042 [-0.001875, +0.005000]|1/14/1|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.010000|
|latent_greedy|reducible_lq|R(100)|16/80/8|0.863092|0.871136|-0.008045 [-0.028750, +0.010288]|1/12/3|Linear-MPC (Hist)/cut_out_rear_gap/0 -0.066667|
|sparse_shrink|reducible_lq|R(100)|16/80/8|0.871136|0.871136|+0.000000 [+0.000000, +0.000000]|0/16/0|CoPO (Hist)/MD-S2/0 +0.000000|
|bounded_zero_gate|reducible_lq|R(100)|16/80/8|0.839042|0.871136|-0.032094 [-0.098205, +0.005962]|2/10/4|Beam-Search (Hist)/cut_out_rear_gap/0 -0.440000|
|online_rank_rss|reducible_lq|R(100)|16/80/8|0.862050|0.871136|-0.009087 [-0.024087, -0.000625]|0/13/3|Beam-Search (Hist)/cut_out_rear_gap/0 -0.120000|
|ens_mixture|reducible_lq|R(100)|16/80/8|0.723838|0.871136|-0.147298 [-0.250943, -0.048362]|1/3/12|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|R(100)|16/80/8|0.594033|0.871136|-0.277104 [-0.387351, -0.157065]|1/2/13|Route-MPC (Hist)/MD-S3/1 -0.600000|
|gp_ids|reducible_lq|R(100)|16/80/8|0.698032|0.871136|-0.173104 [-0.279667, -0.079036]|1/3/12|Route-MPC (Hist)/MD-S3/0 -1.000000|
|online_rank_rss+ens_mixture|reducible_lq|R(100)|16/80/8|0.739316|0.871136|-0.131820 [-0.230655, -0.032978]|1/4/11|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|R(100)|16/80/8|0.579197|0.871136|-0.291940 [-0.392211, -0.177290]|1/2/13|Route-MPC (Hist)/MD-S3/1 -0.600000|
|ens_mixture|prob_ucb|R(100)|16/80/8|0.723838|0.819368|-0.095530 [-0.216153, +0.018064]|3/3/10|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|R(100)|16/80/8|0.594033|0.819368|-0.225336 [-0.335495, -0.117431]|1/2/13|CoPO (Hist)/MD-S2/0 -0.470588|
|gp_ids|prob_ucb|R(100)|16/80/8|0.698032|0.819368|-0.121336 [-0.204114, -0.052053]|1/4/11|Route-MPC (Hist)/MD-S3/0 -1.000000|
|online_rank_rss+ens_mixture|prob_ucb|R(100)|16/80/8|0.739316|0.819368|-0.080052 [-0.191905, +0.022019]|4/5/7|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|R(100)|16/80/8|0.579197|0.819368|-0.240172 [-0.348559, -0.130330]|1/2/13|CoPO (Hist)/MD-S2/0 -0.470588|
|online_rank_rss+ens_mixture|online_rank_rss|R(100)|16/80/8|0.739316|0.862050|-0.122734 [-0.216192, -0.028739]|1/4/11|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|R(100)|16/80/8|0.739316|0.723838|+0.015478 [-0.024044, +0.053482]|7/6/3|CoPO (Hist)/MD-S2/0 -0.082353|
|online_rank_rss+risk_epig|online_rank_rss|R(100)|16/80/8|0.579197|0.862050|-0.282853 [-0.377975, -0.172502]|1/2/13|Route-MPC (Hist)/MD-S3/1 -0.600000|
|online_rank_rss+risk_epig|risk_epig|R(100)|16/80/8|0.579197|0.594033|-0.014836 [-0.030729, +0.000833]|2/7/7|UCT (Hist)/cut_out_rear_gap/1 -0.066667|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R(100)|16/80/8|-0.122734|-0.147298|+0.024565 [-0.015105, +0.060134]|8/6/2|CoPO (Hist)/MD-S2/0 -0.082353|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R(100)|16/80/8|-0.282853|-0.277104|-0.005750 [-0.029083, +0.023063]|2/8/6|UCT (Hist)/cut_out_rear_gap/1 -0.066667|
|prob_ucb|reducible_lq|R_UU(100)|15/75/8|0.847453|0.899924|-0.052472 [-0.167311, +0.023011]|3/8/4|Beam-Search (Hist)/cut_out_rear_gap/0 -0.466667|
|full_var_lq|reducible_lq|R_UU(100)|15/75/8|0.902955|0.899924|+0.003030 [-0.003409, +0.012500]|1/13/1|FVDM-Lane (Hist)/cut_out_rear_gap/1 -0.018182|
|latent_greedy|reducible_lq|R_UU(100)|15/75/8|0.894574|0.899924|-0.005350 [-0.022017, +0.009801]|1/11/3|Linear-MPC (Hist)/cut_out_rear_gap/0 -0.054545|
|sparse_shrink|reducible_lq|R_UU(100)|15/75/8|0.899924|0.899924|+0.000000 [+0.000000, +0.000000]|0/15/0|CoPO (Hist)/MD-S2/0 +0.000000|
|bounded_zero_gate|reducible_lq|R_UU(100)|15/75/8|0.865047|0.899924|-0.034877 [-0.104773, +0.003125]|1/11/3|Beam-Search (Hist)/cut_out_rear_gap/0 -0.466667|
|online_rank_rss|reducible_lq|R_UU(100)|15/75/8|0.886998|0.899924|-0.012926 [-0.039062, +0.002273]|1/12/2|Beam-Search (Hist)/cut_out_rear_gap/0 -0.200000|
|ens_mixture|reducible_lq|R_UU(100)|15/75/8|0.703087|0.899924|-0.196837 [-0.324168, -0.078750]|1/4/10|Route-MPC (Hist)/MD-S3/1 -1.000000|
|risk_epig|reducible_lq|R_UU(100)|15/75/8|0.564868|0.899924|-0.335056 [-0.433428, -0.216961]|1/1/13|Route-MPC (Hist)/MD-S3/1 -0.600000|
|gp_ids|reducible_lq|R_UU(100)|15/75/8|0.673999|0.899924|-0.225925 [-0.398302, -0.086217]|0/3/12|Route-MPC (Hist)/MD-S3/0 -1.000000|
|online_rank_rss+ens_mixture|reducible_lq|R_UU(100)|15/75/8|0.710306|0.899924|-0.189618 [-0.315678, -0.071127]|1/4/10|Route-MPC (Hist)/MD-S3/1 -1.000000|
|online_rank_rss+risk_epig|reducible_lq|R_UU(100)|15/75/8|0.535811|0.899924|-0.364113 [-0.453167, -0.255837]|0/1/14|UCT (Hist)/cut_out_rear_gap/1 -0.600000|
|ens_mixture|prob_ucb|R_UU(100)|15/75/8|0.703087|0.847453|-0.144366 [-0.297937, +0.000920]|2/4/9|Route-MPC (Hist)/MD-S3/1 -1.000000|
|risk_epig|prob_ucb|R_UU(100)|15/75/8|0.564868|0.847453|-0.282585 [-0.372579, -0.183807]|0/1/14|Route-MPC (Hist)/MD-S3/1 -0.600000|
|gp_ids|prob_ucb|R_UU(100)|15/75/8|0.673999|0.847453|-0.173453 [-0.335647, -0.070196]|1/2/12|Route-MPC (Hist)/MD-S3/0 -1.000000|
|online_rank_rss+ens_mixture|prob_ucb|R_UU(100)|15/75/8|0.710306|0.847453|-0.137146 [-0.284268, -0.008902]|4/3/8|Route-MPC (Hist)/MD-S3/1 -1.000000|
|online_rank_rss+risk_epig|prob_ucb|R_UU(100)|15/75/8|0.535811|0.847453|-0.311641 [-0.400110, -0.208456]|0/2/13|Route-MPC (Hist)/MD-S3/1 -0.600000|
|online_rank_rss+ens_mixture|online_rank_rss|R_UU(100)|15/75/8|0.710306|0.886998|-0.176692 [-0.299419, -0.065455]|1/4/10|Route-MPC (Hist)/MD-S3/1 -1.000000|
|online_rank_rss+ens_mixture|ens_mixture|R_UU(100)|15/75/8|0.710306|0.703087|+0.007219 [-0.031819, +0.045060]|6/6/3|Beam-Search (Hist)/cut_out_rear_gap/0 -0.133333|
|online_rank_rss+risk_epig|online_rank_rss|R_UU(100)|15/75/8|0.535811|0.886998|-0.351187 [-0.434682, -0.246184]|0/1/14|UCT (Hist)/cut_out_rear_gap/1 -0.600000|
|online_rank_rss+risk_epig|risk_epig|R_UU(100)|15/75/8|0.535811|0.564868|-0.029057 [-0.061261, +0.003314]|3/4/8|UCT (Hist)/cut_out_rear_gap/1 -0.160000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|R_UU(100)|15/75/8|-0.176692|-0.196837|+0.020145 [-0.018069, +0.054274]|7/6/2|CoPO (Hist)/MD-S2/0 -0.072727|
|online_rank_rss+risk_epig 增量|risk_epig 增量|R_UU(100)|15/75/8|-0.351187|-0.335056|-0.016131 [-0.060468, +0.036508]|3/4/8|UCT (Hist)/cut_out_rear_gap/1 -0.160000|
|prob_ucb|reducible_lq|Cluster Recall@100|12/60/8|0.818750|0.840625|-0.021875 [-0.084375, +0.028125]|1/9/2|Beam-Search (Hist)/cut_out_rear_gap/0 -0.200000|
|full_var_lq|reducible_lq|Cluster Recall@100|12/60/8|0.865625|0.840625|+0.025000 [+0.000000, +0.075000]|1/11/0|CoPO (Hist)/MD-S2/0 +0.000000|
|latent_greedy|reducible_lq|Cluster Recall@100|12/60/8|0.852083|0.840625|+0.011458 [-0.037500, +0.073984]|2/8/2|Linear-MPC (Hist)/cut_out_rear_gap/0 -0.100000|
|sparse_shrink|reducible_lq|Cluster Recall@100|12/60/8|0.840625|0.840625|+0.000000 [+0.000000, +0.000000]|0/12/0|CoPO (Hist)/MD-S2/0 +0.000000|
|bounded_zero_gate|reducible_lq|Cluster Recall@100|12/60/8|0.821875|0.840625|-0.018750 [-0.075000, +0.018750]|1/10/1|Beam-Search (Hist)/cut_out_rear_gap/0 -0.200000|
|online_rank_rss|reducible_lq|Cluster Recall@100|12/60/8|0.918750|0.840625|+0.078125 [+0.000000, +0.228125]|2/10/0|CoPO (Hist)/MD-S2/0 +0.000000|
|ens_mixture|reducible_lq|Cluster Recall@100|12/60/8|0.772917|0.840625|-0.067708 [-0.218750, +0.067708]|2/4/6|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|reducible_lq|Cluster Recall@100|12/60/8|0.847917|0.840625|+0.007292 [-0.176042, +0.220885]|2/4/6|Route-MPC (Hist)/MD-S3/1 -0.400000|
|gp_ids|reducible_lq|Cluster Recall@100|12/60/8|0.836458|0.840625|-0.004167 [-0.150000, +0.145833]|2/7/3|Route-MPC (Hist)/MD-S3/1 -0.400000|
|online_rank_rss+ens_mixture|reducible_lq|Cluster Recall@100|12/60/8|0.822917|0.840625|-0.017708 [-0.159401, +0.139583]|2/4/6|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|reducible_lq|Cluster Recall@100|12/60/8|0.852083|0.840625|+0.011458 [-0.169792, +0.223958]|2/3/7|Route-MPC (Hist)/MD-S3/1 -0.400000|
|ens_mixture|prob_ucb|Cluster Recall@100|12/60/8|0.772917|0.818750|-0.045833 [-0.202083, +0.112500]|2/5/5|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|risk_epig|prob_ucb|Cluster Recall@100|12/60/8|0.847917|0.818750|+0.029167 [-0.170833, +0.287500]|2/5/5|Route-MPC (Hist)/MD-S3/1 -0.400000|
|gp_ids|prob_ucb|Cluster Recall@100|12/60/8|0.836458|0.818750|+0.017708 [-0.154167, +0.218750]|1/8/3|Route-MPC (Hist)/MD-S3/1 -0.400000|
|online_rank_rss+ens_mixture|prob_ucb|Cluster Recall@100|12/60/8|0.822917|0.818750|+0.004167 [-0.160417, +0.206250]|2/5/5|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+risk_epig|prob_ucb|Cluster Recall@100|12/60/8|0.852083|0.818750|+0.033333 [-0.162552, +0.287500]|2/4/6|Route-MPC (Hist)/MD-S3/1 -0.400000|
|online_rank_rss+ens_mixture|online_rank_rss|Cluster Recall@100|12/60/8|0.822917|0.918750|-0.095833 [-0.206250, +0.006250]|1/4/7|PPO-Expert (Hist)/MD-S3/0 -0.800000|
|online_rank_rss+ens_mixture|ens_mixture|Cluster Recall@100|12/60/8|0.822917|0.772917|+0.050000 [+0.000000, +0.125000]|2/10/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+risk_epig|online_rank_rss|Cluster Recall@100|12/60/8|0.852083|0.918750|-0.066667 [-0.191667, +0.056250]|1/4/7|Route-MPC (Hist)/MD-S3/1 -0.400000|
|online_rank_rss+risk_epig|risk_epig|Cluster Recall@100|12/60/8|0.852083|0.847917|+0.004167 [-0.008333, +0.016667]|2/9/1|UCT (Hist)/cut_out_rear_gap/0 -0.066667|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Cluster Recall@100|12/60/8|-0.095833|-0.067708|-0.028125 [-0.153125, +0.071875]|1/9/2|Beam-Search (Hist)/cut_out_rear_gap/0 -0.400000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Cluster Recall@100|12/60/8|-0.066667|0.007292|-0.073958 [-0.231250, +0.016667]|2/7/3|Beam-Search (Hist)/cut_out_rear_gap/0 -0.600000|
|prob_ucb|reducible_lq|NLL|17/85/8|0.198027|0.198027|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|full_var_lq|reducible_lq|NLL|17/85/8|0.198027|0.198027|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|latent_greedy|reducible_lq|NLL|17/85/8|0.198027|0.198027|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|sparse_shrink|reducible_lq|NLL|17/85/8|0.198533|0.198027|+0.000506 [+0.000181, +0.000898]|2/0/15|PPO-Expert (Hist)/MD-S3/0 +0.002048|
|bounded_zero_gate|reducible_lq|NLL|17/85/8|0.204626|0.198027|+0.006599 [+0.002337, +0.010298]|1/0/16|IDM-MOBIL (Hist)/cut_out_rear_gap/0 +0.013671|
|online_rank_rss|reducible_lq|NLL|17/85/8|0.191461|0.198027|-0.006566 [-0.009568, -0.003346]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.001904|
|ens_mixture|reducible_lq|NLL|17/85/8|0.198027|0.198027|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|risk_epig|reducible_lq|NLL|17/85/8|0.198027|0.198027|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|gp_ids|reducible_lq|NLL|17/85/8|0.198027|0.198027|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|NLL|17/85/8|0.191461|0.198027|-0.006566 [-0.009568, -0.003346]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.001904|
|online_rank_rss+risk_epig|reducible_lq|NLL|17/85/8|0.191461|0.198027|-0.006566 [-0.009568, -0.003346]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.001904|
|ens_mixture|prob_ucb|NLL|17/85/8|0.198027|0.198027|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|risk_epig|prob_ucb|NLL|17/85/8|0.198027|0.198027|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|gp_ids|prob_ucb|NLL|17/85/8|0.198027|0.198027|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|NLL|17/85/8|0.191461|0.198027|-0.006566 [-0.009568, -0.003346]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.001904|
|online_rank_rss+risk_epig|prob_ucb|NLL|17/85/8|0.191461|0.198027|-0.006566 [-0.009568, -0.003346]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.001904|
|online_rank_rss+ens_mixture|online_rank_rss|NLL|17/85/8|0.191461|0.191461|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|NLL|17/85/8|0.191461|0.198027|-0.006566 [-0.009568, -0.003346]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.001904|
|online_rank_rss+risk_epig|online_rank_rss|NLL|17/85/8|0.191461|0.191461|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|NLL|17/85/8|0.191461|0.198027|-0.006566 [-0.009568, -0.003346]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.001904|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|NLL|17/85/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|NLL|17/85/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|prob_ucb|reducible_lq|Brier|17/85/8|0.048089|0.048089|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|full_var_lq|reducible_lq|Brier|17/85/8|0.048089|0.048089|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|latent_greedy|reducible_lq|Brier|17/85/8|0.048089|0.048089|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|sparse_shrink|reducible_lq|Brier|17/85/8|0.048184|0.048089|+0.000095 [-0.000015, +0.000241]|5/0/12|PPO-Expert (Hist)/MD-S3/0 +0.000645|
|bounded_zero_gate|reducible_lq|Brier|17/85/8|0.047681|0.048089|-0.000408 [-0.002270, +0.001146]|8/0/9|Beam-Search (Hist)/cut_out_rear_gap/1 +0.002541|
|online_rank_rss|reducible_lq|Brier|17/85/8|0.046303|0.048089|-0.001785 [-0.003240, -0.000467]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.000937|
|ens_mixture|reducible_lq|Brier|17/85/8|0.048089|0.048089|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|risk_epig|reducible_lq|Brier|17/85/8|0.048089|0.048089|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|gp_ids|reducible_lq|Brier|17/85/8|0.048089|0.048089|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Brier|17/85/8|0.046303|0.048089|-0.001785 [-0.003240, -0.000467]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.000937|
|online_rank_rss+risk_epig|reducible_lq|Brier|17/85/8|0.046303|0.048089|-0.001785 [-0.003240, -0.000467]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.000937|
|ens_mixture|prob_ucb|Brier|17/85/8|0.048089|0.048089|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|risk_epig|prob_ucb|Brier|17/85/8|0.048089|0.048089|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|gp_ids|prob_ucb|Brier|17/85/8|0.048089|0.048089|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Brier|17/85/8|0.046303|0.048089|-0.001785 [-0.003240, -0.000467]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.000937|
|online_rank_rss+risk_epig|prob_ucb|Brier|17/85/8|0.046303|0.048089|-0.001785 [-0.003240, -0.000467]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.000937|
|online_rank_rss+ens_mixture|online_rank_rss|Brier|17/85/8|0.046303|0.046303|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Brier|17/85/8|0.046303|0.048089|-0.001785 [-0.003240, -0.000467]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.000937|
|online_rank_rss+risk_epig|online_rank_rss|Brier|17/85/8|0.046303|0.046303|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Brier|17/85/8|0.046303|0.048089|-0.001785 [-0.003240, -0.000467]|16/0/1|Linear-MPC (Hist)/cut_out_rear_gap/0 +0.000937|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Brier|17/85/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Brier|17/85/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|prob_ucb|reducible_lq|Top20|17/85/8|1.750000|1.750000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|full_var_lq|reducible_lq|Top20|17/85/8|1.750000|1.750000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|latent_greedy|reducible_lq|Top20|17/85/8|1.750000|1.750000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|sparse_shrink|reducible_lq|Top20|17/85/8|1.762500|1.750000|+0.012500 [+0.000000, +0.037500]|1/16/0|CoPO (Hist)/MD-S2/0 +0.000000|
|bounded_zero_gate|reducible_lq|Top20|17/85/8|2.037500|1.750000|+0.287500 [+0.075000, +0.525000]|6/11/0|Beam-Search (Hist)/cut_out_rear_gap/0 +0.000000|
|online_rank_rss|reducible_lq|Top20|17/85/8|2.043750|1.750000|+0.293750 [+0.112500, +0.500000]|10/7/0|Beam-Search (Hist)/cut_out_rear_gap/0 +0.000000|
|ens_mixture|reducible_lq|Top20|17/85/8|1.750000|1.750000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|risk_epig|reducible_lq|Top20|17/85/8|1.750000|1.750000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|gp_ids|reducible_lq|Top20|17/85/8|1.750000|1.750000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+ens_mixture|reducible_lq|Top20|17/85/8|2.043750|1.750000|+0.293750 [+0.112500, +0.500000]|10/7/0|Beam-Search (Hist)/cut_out_rear_gap/0 +0.000000|
|online_rank_rss+risk_epig|reducible_lq|Top20|17/85/8|2.043750|1.750000|+0.293750 [+0.112500, +0.500000]|10/7/0|Beam-Search (Hist)/cut_out_rear_gap/0 +0.000000|
|ens_mixture|prob_ucb|Top20|17/85/8|1.750000|1.750000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|risk_epig|prob_ucb|Top20|17/85/8|1.750000|1.750000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|gp_ids|prob_ucb|Top20|17/85/8|1.750000|1.750000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+ens_mixture|prob_ucb|Top20|17/85/8|2.043750|1.750000|+0.293750 [+0.112500, +0.500000]|10/7/0|Beam-Search (Hist)/cut_out_rear_gap/0 +0.000000|
|online_rank_rss+risk_epig|prob_ucb|Top20|17/85/8|2.043750|1.750000|+0.293750 [+0.112500, +0.500000]|10/7/0|Beam-Search (Hist)/cut_out_rear_gap/0 +0.000000|
|online_rank_rss+ens_mixture|online_rank_rss|Top20|17/85/8|2.043750|2.043750|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+ens_mixture|ens_mixture|Top20|17/85/8|2.043750|1.750000|+0.293750 [+0.112500, +0.500000]|10/7/0|Beam-Search (Hist)/cut_out_rear_gap/0 +0.000000|
|online_rank_rss+risk_epig|online_rank_rss|Top20|17/85/8|2.043750|2.043750|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+risk_epig|risk_epig|Top20|17/85/8|2.043750|1.750000|+0.293750 [+0.112500, +0.500000]|10/7/0|Beam-Search (Hist)/cut_out_rear_gap/0 +0.000000|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|Top20|17/85/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|online_rank_rss+risk_epig 增量|risk_epig 增量|Top20|17/85/8|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/17/0|CoPO (Hist)/MD-S2/0 +0.000000|
|prob_ucb|reducible_lq|wall_s|17/85/8|5.863605|5.783851|+0.079755 [-0.002451, +0.150273]|5/0/12|IDM-MOBIL (Hist)/cut_out_rear_gap/0 +0.481852|
|full_var_lq|reducible_lq|wall_s|17/85/8|5.664494|5.783851|-0.119357 [-0.296743, +0.054470]|10/0/7|FVDM-Lane (Hist)/cut_out_rear_gap/0 +0.344117|
|latent_greedy|reducible_lq|wall_s|17/85/8|5.674348|5.783851|-0.109503 [-0.345145, +0.048719]|10/0/7|FVDM-Lane (Hist)/cut_out_rear_gap/0 +0.413695|
|sparse_shrink|reducible_lq|wall_s|17/85/8|5.756511|5.783851|-0.027340 [-0.158662, +0.082795]|10/0/7|Route-MPC (Hist)/MD-S1/0 +0.547131|
|bounded_zero_gate|reducible_lq|wall_s|17/85/8|5.697283|5.783851|-0.086567 [-0.256682, +0.072538]|10/0/7|UCT (Hist)/cut_out_rear_gap/0 +0.664018|
|online_rank_rss|reducible_lq|wall_s|17/85/8|6.624526|5.783851|+0.840675 [+0.608960, +1.085038]|0/0/17|FVDM-Lane (Hist)/cut_out_rear_gap/1 +1.613844|
|ens_mixture|reducible_lq|wall_s|17/85/8|7.500350|5.783851|+1.716499 [+1.472294, +1.894804]|0/0/17|Route-MPC (Hist)/MD-S1/0 +2.163345|
|risk_epig|reducible_lq|wall_s|17/85/8|7.433832|5.783851|+1.649981 [+1.445029, +1.816487]|0/0/17|FVDM-Lane (Hist)/cut_out_rear_gap/0 +2.095053|
|gp_ids|reducible_lq|wall_s|17/85/8|7.412730|5.783851|+1.628879 [+1.426865, +1.812335]|0/0/17|Route-MPC (Hist)/MD-S1/0 +2.206947|
|online_rank_rss+ens_mixture|reducible_lq|wall_s|17/85/8|4.969456|5.783851|-0.814395 [-1.314065, -0.284598]|14/0/3|Route-MPC (Hist)/MD-S1/0 +0.811080|
|online_rank_rss+risk_epig|reducible_lq|wall_s|17/85/8|4.877868|5.783851|-0.905983 [-1.395643, -0.408329]|14/0/3|Route-MPC (Hist)/MD-S1/0 +0.446696|
|ens_mixture|prob_ucb|wall_s|17/85/8|7.500350|5.863605|+1.636745 [+1.467590, +1.764327]|0/0/17|Route-MPC (Hist)/MD-S1/0 +2.026919|
|risk_epig|prob_ucb|wall_s|17/85/8|7.433832|5.863605|+1.570227 [+1.385444, +1.725875]|0/0/17|UCT (Hist)/cut_out_rear_gap/1 +2.139483|
|gp_ids|prob_ucb|wall_s|17/85/8|7.412730|5.863605|+1.549125 [+1.339017, +1.720122]|0/0/17|Route-MPC (Hist)/MD-S1/0 +2.070521|
|online_rank_rss+ens_mixture|prob_ucb|wall_s|17/85/8|4.969456|5.863605|-0.894149 [-1.428049, -0.348096]|13/0/4|Route-MPC (Hist)/MD-S1/0 +0.674654|
|online_rank_rss+risk_epig|prob_ucb|wall_s|17/85/8|4.877868|5.863605|-0.985738 [-1.514502, -0.467732]|14/0/3|Route-MPC (Hist)/MD-S1/0 +0.310270|
|online_rank_rss+ens_mixture|online_rank_rss|wall_s|17/85/8|4.969456|6.624526|-1.655070 [-2.333713, -1.018116]|17/0/0|PPO-Expert (Hist)/MD-S3/1 -0.055046|
|online_rank_rss+ens_mixture|ens_mixture|wall_s|17/85/8|4.969456|7.500350|-2.530894 [-3.121739, -1.981686]|17/0/0|PPO-Expert (Hist)/MD-S3/1 -1.300077|
|online_rank_rss+risk_epig|online_rank_rss|wall_s|17/85/8|4.877868|6.624526|-1.746658 [-2.433756, -1.127210]|17/0/0|PPO-Expert (Hist)/MD-S3/1 -0.219847|
|online_rank_rss+risk_epig|risk_epig|wall_s|17/85/8|4.877868|7.433832|-2.555965 [-3.108291, -2.038194]|17/0/0|PPO-Expert (Hist)/MD-S3/1 -1.279798|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|wall_s|17/85/8|-1.655070|1.716499|-3.371569 [-4.164631, -2.663757]|17/0/0|Route-MPC (Hist)/MD-S3/1 -1.574879|
|online_rank_rss+risk_epig 增量|risk_epig 增量|wall_s|17/85/8|-1.746658|1.649981|-3.396640 [-4.140462, -2.729128]|17/0/0|PPO-Expert (Hist)/MD-S3/1 -1.683229|
|prob_ucb|reducible_lq|selection_s|17/85/8|1.012025|0.885860|+0.126166 [+0.111791, +0.143931]|0/0/17|UCT (Hist)/cut_out_rear_gap/0 +0.202197|
|full_var_lq|reducible_lq|selection_s|17/85/8|0.846708|0.885860|-0.039152 [-0.063166, -0.017453]|12/0/5|Route-MPC (Hist)/MD-S3/0 +0.067713|
|latent_greedy|reducible_lq|selection_s|17/85/8|0.845337|0.885860|-0.040523 [-0.067550, -0.017281]|13/0/4|PPO-Expert (Hist)/MD-S3/1 +0.044811|
|sparse_shrink|reducible_lq|selection_s|17/85/8|0.871511|0.885860|-0.014349 [-0.040722, +0.011312]|10/0/7|FVDM-Lane (Hist)/cut_out_rear_gap/0 +0.070254|
|bounded_zero_gate|reducible_lq|selection_s|17/85/8|0.865594|0.885860|-0.020266 [-0.047732, +0.005515]|11/0/6|UCT (Hist)/cut_out_rear_gap/0 +0.150959|
|online_rank_rss|reducible_lq|selection_s|17/85/8|0.873625|0.885860|-0.012235 [-0.048309, +0.021121]|7/0/10|Route-MPC (Hist)/MD-S3/0 +0.138713|
|ens_mixture|reducible_lq|selection_s|17/85/8|2.551160|0.885860|+1.665301 [+1.599218, +1.714575]|0/0/17|Route-MPC (Hist)/MD-S3/0 +1.934582|
|risk_epig|reducible_lq|selection_s|17/85/8|2.543668|0.885860|+1.657808 [+1.581152, +1.725907]|0/0/17|Route-MPC (Hist)/MD-S1/0 +1.863173|
|gp_ids|reducible_lq|selection_s|17/85/8|2.574433|0.885860|+1.688574 [+1.628096, +1.746495]|0/0/17|Beam-Search (Hist)/cut_out_rear_gap/0 +1.859605|
|online_rank_rss+ens_mixture|reducible_lq|selection_s|17/85/8|1.517098|0.885860|+0.631239 [+0.561563, +0.685117]|0/0/17|Route-MPC (Hist)/MD-S1/0 +0.883345|
|online_rank_rss+risk_epig|reducible_lq|selection_s|17/85/8|1.470527|0.885860|+0.584667 [+0.503132, +0.657259]|0/0/17|UCT (Hist)/cut_out_rear_gap/0 +0.791350|
|ens_mixture|prob_ucb|selection_s|17/85/8|2.551160|1.012025|+1.539135 [+1.475943, +1.590741]|0/0/17|Route-MPC (Hist)/MD-S3/0 +1.759957|
|risk_epig|prob_ucb|selection_s|17/85/8|2.543668|1.012025|+1.531643 [+1.450266, +1.602878]|0/0/17|Route-MPC (Hist)/MD-S1/0 +1.775809|
|gp_ids|prob_ucb|selection_s|17/85/8|2.574433|1.012025|+1.562408 [+1.490485, +1.627089]|0/0/17|PPO-Expert (Hist)/MD-S1/0 +1.745642|
|online_rank_rss+ens_mixture|prob_ucb|selection_s|17/85/8|1.517098|1.012025|+0.505073 [+0.437743, +0.563395]|0/0/17|Route-MPC (Hist)/MD-S1/0 +0.795981|
|online_rank_rss+risk_epig|prob_ucb|selection_s|17/85/8|1.470527|1.012025|+0.458501 [+0.378811, +0.534047]|0/0/17|Route-MPC (Hist)/MD-S1/0 +0.645215|
|online_rank_rss+ens_mixture|online_rank_rss|selection_s|17/85/8|1.517098|0.873625|+0.643473 [+0.551170, +0.727336]|0/0/17|Beam-Search (Hist)/cut_out_rear_gap/1 +0.934249|
|online_rank_rss+ens_mixture|ens_mixture|selection_s|17/85/8|1.517098|2.551160|-1.034062 [-1.133633, -0.922821]|17/0/0|Beam-Search (Hist)/cut_out_rear_gap/0 -0.713850|
|online_rank_rss+risk_epig|online_rank_rss|selection_s|17/85/8|1.470527|0.873625|+0.596902 [+0.489693, +0.700631]|0/0/17|Beam-Search (Hist)/cut_out_rear_gap/1 +0.832330|
|online_rank_rss+risk_epig|risk_epig|selection_s|17/85/8|1.470527|2.543668|-1.073141 [-1.188514, -0.942137]|17/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.615729|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|selection_s|17/85/8|0.643473|1.665301|-1.021827 [-1.147480, -0.881054]|17/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.613145|
|online_rank_rss+risk_epig 增量|risk_epig 增量|selection_s|17/85/8|0.596902|1.657808|-1.060907 [-1.204758, -0.903151]|17/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.502724|
|prob_ucb|reducible_lq|adaptation_s|17/85/8|4.420415|4.475630|-0.055216 [-0.135508, +0.030499]|11/0/6|UCT (Hist)/cut_out_rear_gap/0 +0.314522|
|full_var_lq|reducible_lq|adaptation_s|17/85/8|4.383194|4.475630|-0.092436 [-0.283693, +0.076365]|11/0/6|IDM-MOBIL (Hist)/cut_out_rear_gap/1 +0.428643|
|latent_greedy|reducible_lq|adaptation_s|17/85/8|4.376671|4.475630|-0.098960 [-0.318620, +0.052173]|11/0/6|FVDM-Lane (Hist)/cut_out_rear_gap/0 +0.413620|
|sparse_shrink|reducible_lq|adaptation_s|17/85/8|4.430284|4.475630|-0.045347 [-0.175745, +0.102300]|9/0/8|UCT (Hist)/cut_out_rear_gap/0 +0.488658|
|bounded_zero_gate|reducible_lq|adaptation_s|17/85/8|4.326787|4.475630|-0.148844 [-0.398550, +0.030043]|11/0/6|UCT (Hist)/cut_out_rear_gap/0 +0.703229|
|online_rank_rss|reducible_lq|adaptation_s|17/85/8|5.210369|4.475630|+0.734739 [+0.472008, +1.001679]|1/0/16|FVDM-Lane (Hist)/cut_out_rear_gap/1 +1.700635|
|ens_mixture|reducible_lq|adaptation_s|17/85/8|4.484291|4.475630|+0.008660 [-0.255738, +0.190856]|7/0/10|Route-MPC (Hist)/MD-S3/0 +0.416135|
|risk_epig|reducible_lq|adaptation_s|17/85/8|4.396068|4.475630|-0.079562 [-0.302073, +0.105041]|7/0/10|Beam-Search (Hist)/cut_out_rear_gap/0 +0.339023|
|gp_ids|reducible_lq|adaptation_s|17/85/8|4.363560|4.475630|-0.112071 [-0.261027, +0.021908]|10/0/7|Beam-Search (Hist)/cut_out_rear_gap/0 +0.373876|
|online_rank_rss+ens_mixture|reducible_lq|adaptation_s|17/85/8|3.161771|4.475630|-1.313859 [-1.799305, -0.782472]|17/0/0|Route-MPC (Hist)/MD-S3/0 -0.076906|
|online_rank_rss+risk_epig|reducible_lq|adaptation_s|17/85/8|3.113554|4.475630|-1.362077 [-1.847676, -0.852720]|17/0/0|Route-MPC (Hist)/MD-S3/0 -0.171402|
|ens_mixture|prob_ucb|adaptation_s|17/85/8|4.484291|4.420415|+0.063876 [-0.169249, +0.256107]|5/0/12|UCT (Hist)/cut_out_rear_gap/1 +0.542779|
|risk_epig|prob_ucb|adaptation_s|17/85/8|4.396068|4.420415|-0.024346 [-0.295734, +0.188329]|5/0/12|UCT (Hist)/cut_out_rear_gap/1 +0.749857|
|gp_ids|prob_ucb|adaptation_s|17/85/8|4.363560|4.420415|-0.056855 [-0.255312, +0.082080]|8/0/9|Beam-Search (Hist)/cut_out_rear_gap/0 +0.495052|
|online_rank_rss+ens_mixture|prob_ucb|adaptation_s|17/85/8|3.161771|4.420415|-1.258644 [-1.736592, -0.742097]|17/0/0|Route-MPC (Hist)/MD-S1/0 -0.074487|
|online_rank_rss+risk_epig|prob_ucb|adaptation_s|17/85/8|3.113554|4.420415|-1.306861 [-1.800800, -0.796767]|17/0/0|Route-MPC (Hist)/MD-S1/0 -0.243969|
|online_rank_rss+ens_mixture|online_rank_rss|adaptation_s|17/85/8|3.161771|5.210369|-2.048598 [-2.697776, -1.438565]|17/0/0|PPO-Expert (Hist)/MD-S3/1 -0.715877|
|online_rank_rss+ens_mixture|ens_mixture|adaptation_s|17/85/8|3.161771|4.484291|-1.322519 [-1.895578, -0.757682]|17/0/0|PPO-Expert (Hist)/MD-S3/1 -0.177581|
|online_rank_rss+risk_epig|online_rank_rss|adaptation_s|17/85/8|3.113554|5.210369|-2.096816 [-2.769535, -1.478438]|17/0/0|PPO-Expert (Hist)/MD-S3/1 -0.831432|
|online_rank_rss+risk_epig|risk_epig|adaptation_s|17/85/8|3.113554|4.396068|-1.282515 [-1.823772, -0.781173]|17/0/0|PPO-Expert (Hist)/MD-S3/1 -0.197828|
|online_rank_rss+ens_mixture 增量|ens_mixture 增量|adaptation_s|17/85/8|-2.048598|0.008660|-2.057258 [-2.820297, -1.352477]|17/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.628585|
|online_rank_rss+risk_epig 增量|risk_epig 增量|adaptation_s|17/85/8|-2.096816|-0.079562|-2.017254 [-2.742798, -1.370702]|17/0/0|Beam-Search (Hist)/cut_out_rear_gap/1 -0.388883|
