# 近失边界反馈噪声

共同前缀 20。自动驾驶文献方法包括 Huang-BO-RF、ATSLG、ScenarioFuzz、SDC-Scissor、SPECTRE、DETOUR 和 Birchler。HyperBO、RGPE-Mean 和 Paired-system active evaluation 属于通用方法的领域移植。GP50、严格无历史、合并 GP、纯目标联合反馈、静态和随机为工程对照。本文方法的各干预臂为机理消融。

同一功能场景和逻辑场景内，历史与待测具体场景（测试用例）互斥。差值取左减右。先在任务内平均种子，再在功能场景内平均轮次或方向，最后按功能场景、ADS 逐层等权。95% 区间按 ADS 整块配对重抽 10,000 次，种子 202，单块区间未定义。胜平负按任务，容差 1e-12。受损任务与逐项差值见配套 JSON。无共同有效观测的指标省略。区间为逐项描述，未作多重检验裁决。耗时单位为秒，CPU 每进程单线程，墙钟含揭示等待，并发运行的时间不能相加。NLL、Brier、达标查询数、未越线比例、逃逸步数及成本越低越好。碰撞仅指登记压力分布下的用例。

平台 A 预算 200，平台 B8 预算 180。配对种子 11、23、37、53、71。AURC 从第 21 次至预算末。每个固定预算完整执行，未达 90% 的比例记作 censored。无碰撞或无合格簇时对应召回未定义，保留空值。簇沿用原始物理输入和封存半径。NLL 用第 21 次选例前的快照，在封存固定预测留出集上计算。

每个场景仅从历史未碰撞样本取 |RSS| 的下四分位内样本为近失，τ 为其中位数。两平台均取封存的归一化最小 RSS 裕度。boundary 的翻转概率为 0.20 exp(−|RSS|/τ)，均匀对照为 5% 和 10%。按功能场景、ADS、种子固定随机流，按候选序号取同一均匀数，只在查询付费后翻转。边界工况的秩门控在标准化后叠加独立 N(0,0.1²) 抖动，其他 RSS 使用者不加抖动。全部指标用无噪底标。差值为含噪减无噪，前三个召回指标下降和 NLL 上升均表示退化。

|功能场景|历史非碰撞|近失数|四分位上界|τ|
|---|---:|---:|---:|---:|
|car_following_braking_onset|3570|894|0.60821|0.549229|
|cut_in_onset|2691|673|0.717834|0.679718|
|cut_out_rear_gap|3038|801|0.82762|0.80807|
|MD-S1|2976|744|0.439742|0.357322|
|MD-S3|2990|748|0.423636|0.34474|
|MD-S4|2936|734|0.69447|0.670034|
|MD-S2|2932|733|0.651936|0.601015|

翻转率按各臂实际付费记录汇总。近区为 |RSS|≤τ，远安全区要求未碰撞且 RSS>τ，没有满足该条件的已付费记录。另列 |RSS|>τ 的未碰撞远区，负裕度仍表示安全包络被侵入。分母为零记缺失。各任务的分子和分母见 JSON。

|工况及方法|总体|碰撞|非碰撞|近区|远安全区|远区未碰撞|
|---|---:|---:|---:|---:|---:|---:|
|boundary.manifold|4.733%|4.242%|5.289%|7.418%|—|5.074%|
|boundary.hyperbo|4.765%|4.238%|5.314%|8.712%|—|4.895%|
|boundary.huang_bo_rf|4.874%|4.123%|5.530%|9.016%|—|5.061%|
|boundary.atslg|4.795%|4.252%|5.356%|8.489%|—|4.974%|
|boundary.gp50|4.743%|4.236%|5.233%|8.211%|—|5.021%|
|boundary.strict|4.790%|4.256%|5.251%|8.265%|—|4.908%|
|boundary.online_rank_rss|4.842%|4.284%|5.474%|7.606%|—|5.228%|
|uniform05.manifold|5.064%|5.023%|5.111%|4.759%|—|5.144%|
|uniform05.hyperbo|4.903%|4.985%|4.818%|4.786%|—|4.819%|
|uniform05.huang_bo_rf|4.812%|4.997%|4.648%|5.016%|—|4.606%|
|uniform05.atslg|5.007%|5.014%|5.001%|5.104%|—|4.981%|
|uniform05.gp50|4.933%|5.030%|4.839%|4.906%|—|4.835%|
|uniform05.strict|5.002%|5.035%|4.974%|5.585%|—|4.905%|
|uniform05.online_rank_rss|5.045%|5.022%|5.070%|4.687%|—|5.110%|
|uniform10.manifold|10.235%|10.385%|10.068%|9.816%|—|10.095%|
|uniform10.hyperbo|10.022%|10.367%|9.687%|10.848%|—|9.547%|
|uniform10.huang_bo_rf|10.082%|10.233%|9.953%|10.630%|—|9.860%|
|uniform10.atslg|10.166%|10.421%|9.912%|9.949%|—|9.899%|
|uniform10.gp50|10.166%|10.502%|9.858%|10.179%|—|9.837%|
|uniform10.strict|10.111%|10.403%|9.876%|10.376%|—|9.819%|
|uniform10.online_rank_rss|10.270%|10.368%|10.160%|9.521%|—|10.230%|

冻结摘要 `05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a`。new_physical_calls = 0，nonfinite = 0，最大复算误差 2.84217e-14。

## 相对无噪回执 · 43 项 / 17 块

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|boundary.manifold|本文方法|AURC|43/215/17|0.571646|0.581932|-0.010286 [-0.016826, -0.004919]|5/2/36|Frenet-Lattice/MD-S2 -0.095278|
|boundary.hyperbo|HyperBO|AURC|43/215/17|0.535916|0.555430|-0.019515 [-0.025661, -0.014438]|0/0/43|IDM-MOBIL/cut_out_rear_gap -0.089355|
|boundary.huang_bo_rf|Huang-BO-RF|AURC|43/215/17|0.465762|0.526061|-0.060299 [-0.083602, -0.037150]|3/0/40|CCPPO/MD-S4 -0.231994|
|boundary.atslg|ATSLG|AURC|43/215/17|0.538792|0.545681|-0.006888 [-0.009439, -0.004276]|5/2/36|CCPPO/MD-S2 -0.029250|
|boundary.gp50|GP50|AURC|43/215/17|0.513761|0.528124|-0.014363 [-0.022767, -0.006964]|3/3/37|Frenet-Lattice/MD-S2 -0.089389|
|boundary.strict|严格无历史|AURC|43/215/17|0.480774|0.505315|-0.024541 [-0.032448, -0.016590]|4/2/37|Frenet-Lattice/MD-S2 -0.095556|
|boundary.online_rank_rss|online_rank_rss|AURC|43/215/17|0.572010|0.586313|-0.014304 [-0.022684, -0.006931]|1/2/40|Macro-DQN/MD-S1 -0.115851|
|uniform05.manifold|本文方法|AURC|43/215/17|0.570696|0.581932|-0.011235 [-0.018664, -0.004802]|4/2/37|Frenet-Lattice/MD-S2 -0.089694|
|uniform05.hyperbo|HyperBO|AURC|43/215/17|0.536800|0.555430|-0.018630 [-0.024318, -0.014298]|2/0/41|IDM-MOBIL/cut_out_rear_gap -0.086487|
|uniform05.huang_bo_rf|Huang-BO-RF|AURC|43/215/17|0.468400|0.526061|-0.057661 [-0.077267, -0.038004]|3/1/39|Frenet-Lattice/MD-S2 -0.187556|
|uniform05.atslg|ATSLG|AURC|43/215/17|0.538678|0.545681|-0.007002 [-0.009698, -0.004207]|6/2/35|Linear-MPC/cut_out_rear_gap -0.028961|
|uniform05.gp50|GP50|AURC|43/215/17|0.514950|0.528124|-0.013174 [-0.019522, -0.007120]|2/2/39|Frenet-Lattice/MD-S2 -0.063972|
|uniform05.strict|严格无历史|AURC|43/215/17|0.482973|0.505315|-0.022342 [-0.029409, -0.015446]|3/2/38|Frenet-Lattice/MD-S2 -0.087750|
|uniform05.online_rank_rss|online_rank_rss|AURC|43/215/17|0.574214|0.586313|-0.012099 [-0.019028, -0.005937]|3/2/38|Macro-DQN/MD-S1 -0.122736|
|uniform10.manifold|本文方法|AURC|43/215/17|0.556880|0.581932|-0.025052 [-0.036419, -0.014548]|1/2/40|Macro-DQN/MD-S1 -0.159149|
|uniform10.hyperbo|HyperBO|AURC|43/215/17|0.509563|0.555430|-0.045867 [-0.055007, -0.038232]|0/0/43|IDM-MOBIL/cut_out_rear_gap -0.140806|
|uniform10.huang_bo_rf|Huang-BO-RF|AURC|43/215/17|0.449692|0.526061|-0.076370 [-0.100112, -0.054799]|0/0/43|CCPPO/MD-S4 -0.299673|
|uniform10.atslg|ATSLG|AURC|43/215/17|0.528059|0.545681|-0.017621 [-0.021838, -0.013434]|0/1/42|CCPPO/MD-S2 -0.053675|
|uniform10.gp50|GP50|AURC|43/215/17|0.495902|0.528124|-0.032222 [-0.041191, -0.024181]|0/2/41|PPO-MD/MD-S1 -0.167432|
|uniform10.strict|严格无历史|AURC|43/215/17|0.447217|0.505315|-0.058098 [-0.069766, -0.046461]|1/0/42|CCPPO/MD-S3 -0.176062|
|uniform10.online_rank_rss|online_rank_rss|AURC|43/215/17|0.563214|0.586313|-0.023100 [-0.034113, -0.013293]|0/2/41|Beam-Search/cut_out_rear_gap -0.153810|
|boundary.manifold|本文方法|R(100)|43/215/17|0.596810|0.607344|-0.010534 [-0.019412, -0.003482]|4/7/32|CL-PPO/MD-S2 -0.115625|
|boundary.hyperbo|HyperBO|R(100)|43/215/17|0.555622|0.577181|-0.021558 [-0.028238, -0.015229]|2/0/41|IDM-MOBIL/cut_out_rear_gap -0.087097|
|boundary.huang_bo_rf|Huang-BO-RF|R(100)|43/215/17|0.476611|0.556850|-0.080238 [-0.112825, -0.048701]|5/0/38|CCPPO/MD-S4 -0.385714|
|boundary.atslg|ATSLG|R(100)|43/215/17|0.556161|0.563404|-0.007243 [-0.011693, -0.002853]|13/5/25|CCPPO/MD-S2 -0.064000|
|boundary.gp50|GP50|R(100)|43/215/17|0.516441|0.540474|-0.024033 [-0.043721, -0.009154]|5/3/35|Frenet-Lattice/MD-S2 -0.213333|
|boundary.strict|严格无历史|R(100)|43/215/17|0.483101|0.514341|-0.031239 [-0.043005, -0.019525]|5/3/35|CCPPO/MD-S3 -0.163333|
|boundary.online_rank_rss|online_rank_rss|R(100)|43/215/17|0.597653|0.612519|-0.014866 [-0.023770, -0.007271]|3/9/31|CCPPO/MD-S2 -0.188000|
|uniform05.manifold|本文方法|R(100)|43/215/17|0.593371|0.607344|-0.013973 [-0.025136, -0.004347]|5/9/29|CCPPO/MD-S2 -0.156000|
|uniform05.hyperbo|HyperBO|R(100)|43/215/17|0.554958|0.577181|-0.022223 [-0.029618, -0.015529]|3/0/40|IDM-MOBIL/cut_out_rear_gap -0.100000|
|uniform05.huang_bo_rf|Huang-BO-RF|R(100)|43/215/17|0.478688|0.556850|-0.078162 [-0.108194, -0.049127]|3/0/40|Frenet-Lattice/MD-S2 -0.293333|
|uniform05.atslg|ATSLG|R(100)|43/215/17|0.557539|0.563404|-0.005865 [-0.010509, -0.000841]|14/3/26|PPO-MD/MD-S3 -0.057971|
|uniform05.gp50|GP50|R(100)|43/215/17|0.520292|0.540474|-0.020182 [-0.034409, -0.008782]|3/5/35|Frenet-Lattice/MD-S2 -0.142222|
|uniform05.strict|严格无历史|R(100)|43/215/17|0.484559|0.514341|-0.029781 [-0.041818, -0.017945]|6/3/34|PPO-MD/MD-S1 -0.170909|
|uniform05.online_rank_rss|online_rank_rss|R(100)|43/215/17|0.601828|0.612519|-0.010691 [-0.016786, -0.005525]|4/10/29|Macro-DQN/MD-S1 -0.139130|
|uniform10.manifold|本文方法|R(100)|43/215/17|0.578578|0.607344|-0.028765 [-0.045177, -0.014787]|3/6/34|Macro-DQN/MD-S1 -0.252174|
|uniform10.hyperbo|HyperBO|R(100)|43/215/17|0.525801|0.577181|-0.051379 [-0.064237, -0.039621]|1/0/42|IDM-MOBIL/cut_out_rear_gap -0.183871|
|uniform10.huang_bo_rf|Huang-BO-RF|R(100)|43/215/17|0.456531|0.556850|-0.100319 [-0.134851, -0.069678]|1/0/42|CCPPO/MD-S4 -0.419048|
|uniform10.atslg|ATSLG|R(100)|43/215/17|0.549562|0.563404|-0.013842 [-0.019729, -0.008142]|9/2/32|CCPPO/MD-S2 -0.092000|
|uniform10.gp50|GP50|R(100)|43/215/17|0.503104|0.540474|-0.037370 [-0.052159, -0.023651]|3/6/34|PPO-MD/MD-S1 -0.247273|
|uniform10.strict|严格无历史|R(100)|43/215/17|0.442104|0.514341|-0.072236 [-0.091924, -0.052998]|2/2/39|CCPPO/MD-S3 -0.343333|
|uniform10.online_rank_rss|online_rank_rss|R(100)|43/215/17|0.588183|0.612519|-0.024336 [-0.036350, -0.013676]|3/3/37|Macro-DQN/MD-S1 -0.159420|
|boundary.manifold|本文方法|Cluster Recall@100|43/215/17|0.812348|0.805355|+0.006993 [-0.007169, +0.024417]|12/21/10|CL-PPO/MD-S2 -0.090909|
|boundary.hyperbo|HyperBO|Cluster Recall@100|43/215/17|0.850343|0.862888|-0.012545 [-0.023099, -0.001893]|4/24/15|UCT/cut_in_onset -0.112500|
|boundary.huang_bo_rf|Huang-BO-RF|Cluster Recall@100|43/215/17|0.763784|0.835408|-0.071624 [-0.121862, -0.022748]|12/7/24|CBF-QP/MD-S4 -0.381818|
|boundary.atslg|ATSLG|Cluster Recall@100|43/215/17|0.739663|0.732715|+0.006947 [-0.004585, +0.018338]|16/19/8|IDM-MOBIL/cut_out_rear_gap -0.100000|
|boundary.gp50|GP50|Cluster Recall@100|43/215/17|0.597817|0.604294|-0.006477 [-0.028498, +0.011885]|14/14/15|Frenet-Lattice/MD-S2 -0.200000|
|boundary.strict|严格无历史|Cluster Recall@100|43/215/17|0.561124|0.581702|-0.020578 [-0.034047, -0.007529]|6/19/18|CCPPO/MD-S2 -0.160000|
|boundary.online_rank_rss|online_rank_rss|Cluster Recall@100|43/215/17|0.818481|0.837436|-0.018954 [-0.045402, +0.011116]|8/13/22|CCPPO/MD-S2 -0.160000|
|uniform05.manifold|本文方法|Cluster Recall@100|43/215/17|0.814374|0.805355|+0.009019 [-0.009580, +0.030938]|14/15/14|UCT/cut_in_onset -0.125000|
|uniform05.hyperbo|HyperBO|Cluster Recall@100|43/215/17|0.847358|0.862888|-0.015530 [-0.027593, -0.003412]|9/16/18|UCT/cut_in_onset -0.100000|
|uniform05.huang_bo_rf|Huang-BO-RF|Cluster Recall@100|43/215/17|0.776094|0.835408|-0.059314 [-0.103827, -0.014569]|11/7/25|UCT/car_following_braking_onset -0.400000|
|uniform05.atslg|ATSLG|Cluster Recall@100|43/215/17|0.737599|0.732715|+0.004884 [-0.004785, +0.014257]|14/22/7|IDM-MOBIL/cut_out_rear_gap -0.100000|
|uniform05.gp50|GP50|Cluster Recall@100|43/215/17|0.607587|0.604294|+0.003293 [-0.016846, +0.021690]|14/14/15|Frenet-Lattice/MD-S2 -0.133333|
|uniform05.strict|严格无历史|Cluster Recall@100|43/215/17|0.573050|0.581702|-0.008652 [-0.021054, +0.004751]|10/16/17|Macro-DQN/MD-S3 -0.114286|
|uniform05.online_rank_rss|online_rank_rss|Cluster Recall@100|43/215/17|0.828010|0.837436|-0.009426 [-0.032561, +0.016012]|12/15/16|CCPPO/MD-S3 -0.120000|
|uniform10.manifold|本文方法|Cluster Recall@100|43/215/17|0.812563|0.805355|+0.007208 [-0.013221, +0.029429]|17/16/10|CBF-QP/MD-S2 -0.200000|
|uniform10.hyperbo|HyperBO|Cluster Recall@100|43/215/17|0.852094|0.862888|-0.010794 [-0.031160, +0.007972]|15/13/15|Decision-Transformer/car_following_braking_onset -0.166667|
|uniform10.huang_bo_rf|Huang-BO-RF|Cluster Recall@100|43/215/17|0.757154|0.835408|-0.078254 [-0.116208, -0.040659]|9/5/29|CCPPO/MD-S4 -0.433333|
|uniform10.atslg|ATSLG|Cluster Recall@100|43/215/17|0.750325|0.732715|+0.017609 [-0.003902, +0.037307]|19/16/8|Macro-DQN/MD-S3 -0.114286|
|uniform10.gp50|GP50|Cluster Recall@100|43/215/17|0.598520|0.604294|-0.005774 [-0.026127, +0.016988]|14/8/21|Decision-Transformer/cut_out_rear_gap -0.160000|
|uniform10.strict|严格无历史|Cluster Recall@100|43/215/17|0.552172|0.581702|-0.029530 [-0.053353, -0.005477]|12/7/24|CCPPO/MD-S2 -0.280000|
|uniform10.online_rank_rss|online_rank_rss|Cluster Recall@100|43/215/17|0.822765|0.837436|-0.014671 [-0.040715, +0.012552]|11/11/21|Beam-Search/cut_out_rear_gap -0.180000|
|boundary.manifold|本文方法|NLL|43/215/17|0.189508|0.109908|+0.079600 [+0.069097, +0.091308]|0/0/43|IDM-MOBIL/car_following_braking_onset +0.150229|
|boundary.hyperbo|HyperBO|NLL|43/215/17|0.351824|0.161999|+0.189825 [+0.132581, +0.259317]|0/0/43|IDM-MOBIL/car_following_braking_onset +0.961701|
|boundary.huang_bo_rf|Huang-BO-RF|NLL|43/215/17|0.493113|0.859683|-0.366570 [-0.514124, -0.228259]|30/0/13|COptiDICE/MD-S4 +0.089433|
|boundary.atslg|ATSLG|NLL|43/215/17|0.179894|0.159387|+0.020507 [+0.015052, +0.027230]|0/0/43|Frenet-Lattice/MD-S4 +0.084586|
|boundary.gp50|GP50|NLL|43/215/17|0.256840|0.217134|+0.039706 [+0.030325, +0.049995]|0/0/43|Frenet-Lattice/MD-S4 +0.103512|
|boundary.strict|严格无历史|NLL|43/215/17|0.322370|0.306062|+0.016307 [+0.011421, +0.021930]|0/0/43|Frenet-Lattice/MD-S4 +0.074950|
|boundary.online_rank_rss|online_rank_rss|NLL|43/215/17|0.179319|0.104503|+0.074816 [+0.064953, +0.085524]|0/0/43|IDM-MOBIL/car_following_braking_onset +0.136637|
|uniform05.manifold|本文方法|NLL|43/215/17|0.171620|0.109908|+0.061712 [+0.054922, +0.069633]|0/0/43|IDM-MOBIL/car_following_braking_onset +0.116304|
|uniform05.hyperbo|HyperBO|NLL|43/215/17|0.307806|0.161999|+0.145808 [+0.104488, +0.191267]|0/0/43|IDM-MOBIL/car_following_braking_onset +0.603176|
|uniform05.huang_bo_rf|Huang-BO-RF|NLL|43/215/17|0.502139|0.859683|-0.357544 [-0.506072, -0.220259]|33/0/10|PPO-MD/MD-S4 +0.082787|
|uniform05.atslg|ATSLG|NLL|43/215/17|0.173981|0.159387|+0.014595 [+0.011469, +0.018064]|0/0/43|PPO-MD/MD-S4 +0.046718|
|uniform05.gp50|GP50|NLL|43/215/17|0.244964|0.217134|+0.027830 [+0.022200, +0.033333]|0/0/43|CL-PPO/MD-S2 +0.061549|
|uniform05.strict|严格无历史|NLL|43/215/17|0.317488|0.306062|+0.011426 [+0.008457, +0.014563]|0/0/43|PPO-MD/MD-S4 +0.045754|
|uniform05.online_rank_rss|online_rank_rss|NLL|43/215/17|0.161067|0.104503|+0.056565 [+0.050550, +0.062696]|0/0/43|IDM-MOBIL/car_following_braking_onset +0.101382|
|uniform10.manifold|本文方法|NLL|43/215/17|0.228856|0.109908|+0.118948 [+0.107797, +0.132137]|0/0/43|DQN/car_following_braking_onset +0.194381|
|uniform10.hyperbo|HyperBO|NLL|43/215/17|0.488142|0.161999|+0.326143 [+0.238013, +0.422936]|0/0/43|IDM-MOBIL/car_following_braking_onset +1.117409|
|uniform10.huang_bo_rf|Huang-BO-RF|NLL|43/215/17|0.461330|0.859683|-0.398353 [-0.556331, -0.247808]|31/0/12|CCPPO/MD-S2 +0.249557|
|uniform10.atslg|ATSLG|NLL|43/215/17|0.191266|0.159387|+0.031879 [+0.024515, +0.040356]|0/0/43|Frenet-Lattice/MD-S4 +0.104294|
|uniform10.gp50|GP50|NLL|43/215/17|0.278645|0.217134|+0.061511 [+0.051764, +0.072027]|0/0/43|Macro-DQN/MD-S4 +0.121457|
|uniform10.strict|严格无历史|NLL|43/215/17|0.331750|0.306062|+0.025688 [+0.018682, +0.033239]|0/0/43|Macro-DQN/MD-S4 +0.089311|
|uniform10.online_rank_rss|online_rank_rss|NLL|43/215/17|0.217304|0.104503|+0.112801 [+0.102792, +0.124552]|0/0/43|DQN/car_following_braking_onset +0.178032|
|boundary.manifold|本文方法|未越线比例|43/215/17|0.234314|0.204902|+0.029412 [+0.000000, +0.088235]|0/42/1|Frenet-Lattice/MD-S2 +1.000000|
|boundary.hyperbo|HyperBO|未越线比例|43/215/17|0.307843|0.255882|+0.051961 [+0.017647, +0.094118]|0/35/8|UCT/car_following_braking_onset +0.800000|
|boundary.huang_bo_rf|Huang-BO-RF|未越线比例|43/215/17|0.663725|0.603922|+0.059804 [+0.024510, +0.099020]|0/32/11|Decision-Transformer/cut_out_rear_gap +0.800000|
|boundary.atslg|ATSLG|未越线比例|43/215/17|0.292157|0.271569|+0.020588 [+0.000000, +0.052941]|0/41/2|Macro-DQN/MD-S3 +0.600000|
|boundary.gp50|GP50|未越线比例|43/215/17|0.303922|0.284314|+0.019608 [+0.000000, +0.047059]|0/40/3|Decision-Transformer/car_following_braking_onset +0.200000|
|boundary.strict|严格无历史|未越线比例|43/215/17|0.524510|0.404902|+0.119608 [+0.039216, +0.213725]|0/35/8|Nonlinear-MPC/car_following_braking_onset +0.600000|
|boundary.online_rank_rss|online_rank_rss|未越线比例|43/215/17|0.234314|0.204902|+0.029412 [-0.005882, +0.091176]|1/40/2|Frenet-Lattice/MD-S2 +1.000000|
|uniform05.manifold|本文方法|未越线比例|43/215/17|0.225490|0.204902|+0.020588 [-0.008824, +0.070588]|1/41/1|Frenet-Lattice/MD-S2 +0.800000|
|uniform05.hyperbo|HyperBO|未越线比例|43/215/17|0.323529|0.255882|+0.067647 [+0.029412, +0.111765]|0/34/9|UCT/car_following_braking_onset +0.800000|
|uniform05.huang_bo_rf|Huang-BO-RF|未越线比例|43/215/17|0.646078|0.603922|+0.042157 [+0.006863, +0.083333]|1/31/11|Frenet-Lattice/MD-S2 +0.400000|
|uniform05.atslg|ATSLG|未越线比例|43/215/17|0.292157|0.271569|+0.020588 [+0.000000, +0.045098]|0/40/3|Macro-DQN/MD-S3 +0.600000|
|uniform05.gp50|GP50|未越线比例|43/215/17|0.318627|0.284314|+0.034314 [+0.003922, +0.085294]|0/39/4|SAC/car_following_braking_onset +0.400000|
|uniform05.strict|严格无历史|未越线比例|43/215/17|0.515686|0.404902|+0.110784 [+0.034314, +0.202941]|0/35/8|IDM-MOBIL/car_following_braking_onset +0.600000|
|uniform05.online_rank_rss|online_rank_rss|未越线比例|43/215/17|0.219608|0.204902|+0.014706 [-0.008824, +0.052941]|1/41/1|Frenet-Lattice/MD-S2 +0.600000|
|uniform10.manifold|本文方法|未越线比例|43/215/17|0.240196|0.204902|+0.035294 [-0.002941, +0.100000]|1/38/4|Frenet-Lattice/MD-S2 +1.000000|
|uniform10.hyperbo|HyperBO|未越线比例|43/215/17|0.430392|0.255882|+0.174510 [+0.094118, +0.262745]|0/29/14|Decision-Transformer/car_following_braking_onset +0.800000|
|uniform10.huang_bo_rf|Huang-BO-RF|未越线比例|43/215/17|0.678431|0.603922|+0.074510 [+0.033333, +0.120588]|0/27/16|CCPPO/MD-S4 +0.400000|
|uniform10.atslg|ATSLG|未越线比例|43/215/17|0.336275|0.271569|+0.064706 [+0.020588, +0.120588]|0/37/6|CBF-QP/MD-S1 +0.600000|
|uniform10.gp50|GP50|未越线比例|43/215/17|0.426471|0.284314|+0.142157 [+0.050980, +0.271569]|0/33/10|SAC/car_following_braking_onset +1.000000|
|uniform10.strict|严格无历史|未越线比例|43/215/17|0.657843|0.404902|+0.252941 [+0.109804, +0.417647]|0/28/15|IDM-MOBIL/car_following_braking_onset +1.000000|
|uniform10.online_rank_rss|online_rank_rss|未越线比例|43/215/17|0.240196|0.204902|+0.035294 [-0.002941, +0.100000]|1/39/3|Frenet-Lattice/MD-S2 +1.000000|

## boundary

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|boundary.manifold|boundary.hyperbo|AURC|43/215/17|0.571646|0.535916|+0.035730 [+0.023809, +0.049371]|36/0/7|CBF-QP/MD-S3 -0.065694|
|boundary.manifold|boundary.huang_bo_rf|AURC|43/215/17|0.571646|0.465762|+0.105883 [+0.078779, +0.133276]|40/0/3|COptiDICE/MD-S1 -0.026360|
|boundary.manifold|boundary.atslg|AURC|43/215/17|0.571646|0.538792|+0.032853 [+0.021632, +0.044071]|38/2/3|PPO-MD/MD-S4 -0.018556|
|boundary.manifold|boundary.gp50|AURC|43/215/17|0.571646|0.513761|+0.057884 [+0.044027, +0.072152]|37/2/4|CCPPO/MD-S4 -0.019167|
|boundary.manifold|boundary.strict|AURC|43/215/17|0.571646|0.480774|+0.090871 [+0.078796, +0.103572]|38/2/3|CCPPO/MD-S4 -0.028571|
|boundary.manifold|boundary.online_rank_rss|AURC|43/215/17|0.571646|0.572010|-0.000364 [-0.003756, +0.003412]|18/2/23|Linear-MPC/cut_out_rear_gap -0.030862|
|boundary.manifold|boundary.hyperbo|R(100)|43/215/17|0.596810|0.555622|+0.041188 [+0.025885, +0.059240]|39/0/4|CBF-QP/MD-S3 -0.128395|
|boundary.manifold|boundary.huang_bo_rf|R(100)|43/215/17|0.596810|0.476611|+0.120199 [+0.089665, +0.151588]|40/0/3|CBF-QP/MD-S3 -0.081481|
|boundary.manifold|boundary.atslg|R(100)|43/215/17|0.596810|0.556161|+0.040649 [+0.023766, +0.058565]|34/3/6|CCPPO/MD-S4 -0.042857|
|boundary.manifold|boundary.gp50|R(100)|43/215/17|0.596810|0.516441|+0.080369 [+0.055280, +0.105796]|37/5/1|CL-PPO/MD-S4 -0.008696|
|boundary.manifold|boundary.strict|R(100)|43/215/17|0.596810|0.483101|+0.113709 [+0.091657, +0.136714]|38/3/2|CL-PPO/MD-S4 -0.008696|
|boundary.manifold|boundary.online_rank_rss|R(100)|43/215/17|0.596810|0.597653|-0.000843 [-0.006333, +0.004943]|16/14/13|CL-PPO/MD-S2 -0.056250|
|boundary.manifold|boundary.hyperbo|Cluster Recall@100|43/215/17|0.812348|0.850343|-0.037995 [-0.059322, -0.015645]|9/11/23|Macro-DQN/MD-S3 -0.400000|
|boundary.manifold|boundary.huang_bo_rf|Cluster Recall@100|43/215/17|0.812348|0.763784|+0.048564 [+0.007587, +0.087290]|24/5/14|UCT/cut_in_onset -0.187500|
|boundary.manifold|boundary.atslg|Cluster Recall@100|43/215/17|0.812348|0.739663|+0.072685 [+0.053410, +0.092128]|28/8/7|Macro-DQN/MD-S3 -0.171429|
|boundary.manifold|boundary.gp50|Cluster Recall@100|43/215/17|0.812348|0.597817|+0.214531 [+0.182035, +0.246497]|39/3/1|COptiDICE/MD-S2 -0.028571|
|boundary.manifold|boundary.strict|Cluster Recall@100|43/215/17|0.812348|0.561124|+0.251224 [+0.209499, +0.292113]|39/2/2|COptiDICE/MD-S2 -0.028571|
|boundary.manifold|boundary.online_rank_rss|Cluster Recall@100|43/215/17|0.812348|0.818481|-0.006133 [-0.017026, +0.005059]|10/20/13|CL-PPO/MD-S2 -0.090909|
|boundary.manifold|boundary.hyperbo|NLL|43/215/17|0.189508|0.351824|-0.162316 [-0.226507, -0.108773]|42/0/1|CL-PPO/MD-S2 +0.021623|
|boundary.manifold|boundary.huang_bo_rf|NLL|43/215/17|0.189508|0.493113|-0.303605 [-0.391576, -0.223072]|41/0/2|IDM-MD/MD-S4 +0.006685|
|boundary.manifold|boundary.atslg|NLL|43/215/17|0.189508|0.179894|+0.009614 [-0.014121, +0.032785]|11/0/32|Nonlinear-MPC/car_following_braking_onset +0.107397|
|boundary.manifold|boundary.gp50|NLL|43/215/17|0.189508|0.256840|-0.067332 [-0.089050, -0.046195]|33/0/10|Beam-Search/cut_out_rear_gap +0.022497|
|boundary.manifold|boundary.strict|NLL|43/215/17|0.189508|0.322370|-0.132862 [-0.158566, -0.108565]|43/0/0|Linear-MPC/cut_out_rear_gap -0.036274|
|boundary.manifold|boundary.online_rank_rss|NLL|43/215/17|0.189508|0.179319|+0.010189 [+0.007350, +0.013291]|3/0/40|Nonlinear-MPC/car_following_braking_onset +0.026016|
|boundary.manifold|boundary.hyperbo|未越线比例|43/215/17|0.234314|0.307843|-0.073529 [-0.132353, -0.023529]|8/35/0|Beam-Search/car_following_braking_onset +0.000000|
|boundary.manifold|boundary.huang_bo_rf|未越线比例|43/215/17|0.234314|0.663725|-0.429412 [-0.609828, -0.253922]|20/23/0|Beam-Search/cut_out_rear_gap +0.000000|
|boundary.manifold|boundary.atslg|未越线比例|43/215/17|0.234314|0.292157|-0.057843 [-0.113725, -0.007843]|5/37/1|Frenet-Lattice/MD-S2 +0.200000|
|boundary.manifold|boundary.gp50|未越线比例|43/215/17|0.234314|0.303922|-0.069608 [-0.131397, -0.018627]|5/38/0|Beam-Search/car_following_braking_onset +0.000000|
|boundary.manifold|boundary.strict|未越线比例|43/215/17|0.234314|0.524510|-0.290196 [-0.425490, -0.164706]|15/28/0|Beam-Search/cut_out_rear_gap +0.000000|
|boundary.manifold|boundary.online_rank_rss|未越线比例|43/215/17|0.234314|0.234314|+0.000000 [-0.008824, +0.008824]|1/41/1|Macro-DQN/MD-S1 +0.200000|

## uniform05

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|uniform05.manifold|uniform05.hyperbo|AURC|43/215/17|0.570696|0.536800|+0.033896 [+0.022207, +0.046943]|36/0/7|CBF-QP/MD-S3 -0.054676|
|uniform05.manifold|uniform05.huang_bo_rf|AURC|43/215/17|0.570696|0.468400|+0.102296 [+0.077933, +0.127185]|41/0/2|Macro-DQN/MD-S3 -0.059503|
|uniform05.manifold|uniform05.atslg|AURC|43/215/17|0.570696|0.538678|+0.032018 [+0.021587, +0.042749]|39/2/2|CCPPO/MD-S4 -0.039048|
|uniform05.manifold|uniform05.gp50|AURC|43/215/17|0.570696|0.514950|+0.055747 [+0.042796, +0.069136]|38/2/3|CCPPO/MD-S4 -0.033452|
|uniform05.manifold|uniform05.strict|AURC|43/215/17|0.570696|0.482973|+0.087723 [+0.076367, +0.099529]|39/2/2|CCPPO/MD-S4 -0.047560|
|uniform05.manifold|uniform05.online_rank_rss|AURC|43/215/17|0.570696|0.574214|-0.003518 [-0.006956, -0.000535]|13/2/28|CCPPO/MD-S2 -0.034700|
|uniform05.manifold|uniform05.hyperbo|R(100)|43/215/17|0.593371|0.554958|+0.038412 [+0.023066, +0.055726]|38/1/4|CBF-QP/MD-S3 -0.123457|
|uniform05.manifold|uniform05.huang_bo_rf|R(100)|43/215/17|0.593371|0.478688|+0.114683 [+0.087130, +0.144608]|42/0/1|Macro-DQN/MD-S3 -0.161538|
|uniform05.manifold|uniform05.atslg|R(100)|43/215/17|0.593371|0.557539|+0.035832 [+0.021164, +0.051621]|32/4/7|CCPPO/MD-S4 -0.042857|
|uniform05.manifold|uniform05.gp50|R(100)|43/215/17|0.593371|0.520292|+0.073078 [+0.051959, +0.094480]|38/4/1|UCT/cut_out_rear_gap -0.010753|
|uniform05.manifold|uniform05.strict|R(100)|43/215/17|0.593371|0.484559|+0.108811 [+0.087322, +0.131390]|38/4/1|UCT/cut_out_rear_gap -0.019355|
|uniform05.manifold|uniform05.online_rank_rss|R(100)|43/215/17|0.593371|0.601828|-0.008458 [-0.016325, -0.001951]|6/16/21|CCPPO/MD-S2 -0.140000|
|uniform05.manifold|uniform05.hyperbo|Cluster Recall@100|43/215/17|0.814374|0.847358|-0.032984 [-0.057088, -0.008810]|12/7/24|Macro-DQN/MD-S3 -0.228571|
|uniform05.manifold|uniform05.huang_bo_rf|Cluster Recall@100|43/215/17|0.814374|0.776094|+0.038280 [+0.002489, +0.070380]|24/7/12|UCT/cut_in_onset -0.187500|
|uniform05.manifold|uniform05.atslg|Cluster Recall@100|43/215/17|0.814374|0.737599|+0.076775 [+0.055883, +0.099729]|29/7/7|Macro-DQN/MD-S1 -0.100000|
|uniform05.manifold|uniform05.gp50|Cluster Recall@100|43/215/17|0.814374|0.607587|+0.206787 [+0.174173, +0.239271]|39/3/1|COptiDICE/MD-S2 -0.028571|
|uniform05.manifold|uniform05.strict|Cluster Recall@100|43/215/17|0.814374|0.573050|+0.241324 [+0.201184, +0.280182]|38/3/2|COptiDICE/MD-S2 -0.028571|
|uniform05.manifold|uniform05.online_rank_rss|Cluster Recall@100|43/215/17|0.814374|0.828010|-0.013636 [-0.026487, -0.001504]|6/21/16|Beam-Search/cut_out_rear_gap -0.120000|
|uniform05.manifold|uniform05.hyperbo|NLL|43/215/17|0.171620|0.307806|-0.136186 [-0.177869, -0.098017]|42/0/1|CL-PPO/MD-S2 +0.000516|
|uniform05.manifold|uniform05.huang_bo_rf|NLL|43/215/17|0.171620|0.502139|-0.330519 [-0.421604, -0.245515]|39/0/4|Frenet-Lattice/MD-S4 +0.012743|
|uniform05.manifold|uniform05.atslg|NLL|43/215/17|0.171620|0.173981|-0.002361 [-0.025561, +0.019350]|13/0/30|IDM-MOBIL/car_following_braking_onset +0.079016|
|uniform05.manifold|uniform05.gp50|NLL|43/215/17|0.171620|0.244964|-0.073344 [-0.096810, -0.050754]|36/0/7|Beam-Search/cut_out_rear_gap +0.022497|
|uniform05.manifold|uniform05.strict|NLL|43/215/17|0.171620|0.317488|-0.145868 [-0.172185, -0.121543]|43/0/0|Linear-MPC/cut_out_rear_gap -0.038093|
|uniform05.manifold|uniform05.online_rank_rss|NLL|43/215/17|0.171620|0.161067|+0.010553 [+0.007729, +0.013685]|2/0/41|Nonlinear-MPC/car_following_braking_onset +0.026329|
|uniform05.manifold|uniform05.hyperbo|未越线比例|43/215/17|0.225490|0.323529|-0.098039 [-0.150980, -0.049020]|12/31/0|Beam-Search/car_following_braking_onset +0.000000|
|uniform05.manifold|uniform05.huang_bo_rf|未越线比例|43/215/17|0.225490|0.646078|-0.420588 [-0.596078, -0.252941]|22/20/1|IDM-MOBIL/cut_out_rear_gap +0.200000|
|uniform05.manifold|uniform05.atslg|未越线比例|43/215/17|0.225490|0.292157|-0.066667 [-0.119632, -0.019608]|7/36/0|Beam-Search/car_following_braking_onset +0.000000|
|uniform05.manifold|uniform05.gp50|未越线比例|43/215/17|0.225490|0.318627|-0.093137 [-0.164706, -0.031373]|8/35/0|Beam-Search/car_following_braking_onset +0.000000|
|uniform05.manifold|uniform05.strict|未越线比例|43/215/17|0.225490|0.515686|-0.290196 [-0.420588, -0.171544]|17/26/0|Beam-Search/cut_out_rear_gap +0.000000|
|uniform05.manifold|uniform05.online_rank_rss|未越线比例|43/215/17|0.225490|0.219608|+0.005882 [+0.000000, +0.017647]|0/42/1|Frenet-Lattice/MD-S2 +0.200000|

## uniform10

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|uniform10.manifold|uniform10.hyperbo|AURC|43/215/17|0.556880|0.509563|+0.047316 [+0.032313, +0.064354]|37/0/6|CBF-QP/MD-S3 -0.056790|
|uniform10.manifold|uniform10.huang_bo_rf|AURC|43/215/17|0.556880|0.449692|+0.107188 [+0.083873, +0.129878]|41/0/2|Macro-DQN/MD-S1 -0.094185|
|uniform10.manifold|uniform10.atslg|AURC|43/215/17|0.556880|0.528059|+0.028820 [+0.020039, +0.038068]|37/1/5|CCPPO/MD-S4 -0.038304|
|uniform10.manifold|uniform10.gp50|AURC|43/215/17|0.556880|0.495902|+0.060978 [+0.046876, +0.074129]|37/2/4|CCPPO/MD-S4 -0.048750|
|uniform10.manifold|uniform10.strict|AURC|43/215/17|0.556880|0.447217|+0.109662 [+0.093182, +0.125854]|38/0/5|CCPPO/MD-S4 -0.029554|
|uniform10.manifold|uniform10.online_rank_rss|AURC|43/215/17|0.556880|0.563214|-0.006334 [-0.013675, -0.001183]|17/2/24|Beam-Search/cut_out_rear_gap -0.112310|
|uniform10.manifold|uniform10.hyperbo|R(100)|43/215/17|0.578578|0.525801|+0.052777 [+0.032112, +0.076916]|37/2/4|CBF-QP/MD-S3 -0.145679|
|uniform10.manifold|uniform10.huang_bo_rf|R(100)|43/215/17|0.578578|0.456531|+0.122047 [+0.095739, +0.149923]|41/0/2|Macro-DQN/MD-S1 -0.115942|
|uniform10.manifold|uniform10.atslg|R(100)|43/215/17|0.578578|0.549562|+0.029016 [+0.015286, +0.044285]|28/3/12|CL-PPO/MD-S4 -0.026087|
|uniform10.manifold|uniform10.gp50|R(100)|43/215/17|0.578578|0.503104|+0.075475 [+0.052354, +0.098399]|34/4/5|Beam-Search/cut_out_rear_gap -0.066667|
|uniform10.manifold|uniform10.strict|R(100)|43/215/17|0.578578|0.442104|+0.136474 [+0.108819, +0.164681]|40/1/2|CL-PPO/MD-S4 -0.039130|
|uniform10.manifold|uniform10.online_rank_rss|R(100)|43/215/17|0.578578|0.588183|-0.009605 [-0.017730, -0.002748]|12/9/22|Beam-Search/cut_out_rear_gap -0.114286|
|uniform10.manifold|uniform10.hyperbo|Cluster Recall@100|43/215/17|0.812563|0.852094|-0.039531 [-0.066684, -0.013788]|9/10/24|CCPPO/MD-S1 -0.200000|
|uniform10.manifold|uniform10.huang_bo_rf|Cluster Recall@100|43/215/17|0.812563|0.757154|+0.055409 [+0.021867, +0.089285]|28/6/9|CBF-QP/MD-S3 -0.171429|
|uniform10.manifold|uniform10.atslg|Cluster Recall@100|43/215/17|0.812563|0.750325|+0.062239 [+0.037566, +0.087478]|28/8/7|Macro-DQN/MD-S1 -0.100000|
|uniform10.manifold|uniform10.gp50|Cluster Recall@100|43/215/17|0.812563|0.598520|+0.214044 [+0.175566, +0.252198]|39/2/2|Beam-Search/cut_out_rear_gap -0.080000|
|uniform10.manifold|uniform10.strict|Cluster Recall@100|43/215/17|0.812563|0.552172|+0.260391 [+0.212106, +0.307389]|39/2/2|COptiDICE/MD-S2 -0.028571|
|uniform10.manifold|uniform10.online_rank_rss|Cluster Recall@100|43/215/17|0.812563|0.822765|-0.010202 [-0.025870, +0.005459]|10/18/15|Beam-Search/cut_out_rear_gap -0.120000|
|uniform10.manifold|uniform10.hyperbo|NLL|43/215/17|0.228856|0.488142|-0.259285 [-0.346365, -0.175562]|41/0/2|CBF-QP/MD-S2 +0.022342|
|uniform10.manifold|uniform10.huang_bo_rf|NLL|43/215/17|0.228856|0.461330|-0.232474 [-0.339285, -0.145395]|40/0/3|CBF-QP/MD-S3 +0.010730|
|uniform10.manifold|uniform10.atslg|NLL|43/215/17|0.228856|0.191266|+0.037591 [+0.010698, +0.064519]|8/0/35|DQN/car_following_braking_onset +0.152311|
|uniform10.manifold|uniform10.gp50|NLL|43/215/17|0.228856|0.278645|-0.049789 [-0.067028, -0.032795]|33/0/10|Beam-Search/cut_out_rear_gap +0.039112|
|uniform10.manifold|uniform10.strict|NLL|43/215/17|0.228856|0.331750|-0.102894 [-0.123364, -0.083332]|43/0/0|Linear-MPC/cut_out_rear_gap -0.020977|
|uniform10.manifold|uniform10.online_rank_rss|NLL|43/215/17|0.228856|0.217304|+0.011553 [+0.007810, +0.015584]|5/0/38|Nonlinear-MPC/car_following_braking_onset +0.029114|
|uniform10.manifold|uniform10.hyperbo|未越线比例|43/215/17|0.240196|0.430392|-0.190196 [-0.284314, -0.100000]|16/24/3|CCPPO/MD-S2 +0.200000|
|uniform10.manifold|uniform10.huang_bo_rf|未越线比例|43/215/17|0.240196|0.678431|-0.438235 [-0.609804, -0.270588]|24/18/1|PPO-MD/MD-S2 +0.200000|
|uniform10.manifold|uniform10.atslg|未越线比例|43/215/17|0.240196|0.336275|-0.096078 [-0.171569, -0.028431]|10/29/4|CCPPO/MD-S2 +0.200000|
|uniform10.manifold|uniform10.gp50|未越线比例|43/215/17|0.240196|0.426471|-0.186275 [-0.316667, -0.085294]|13/27/3|CCPPO/MD-S2 +0.200000|
|uniform10.manifold|uniform10.strict|未越线比例|43/215/17|0.240196|0.657843|-0.417647 [-0.592157, -0.251961]|21/20/2|CCPPO/MD-S2 +0.200000|
|uniform10.manifold|uniform10.online_rank_rss|未越线比例|43/215/17|0.240196|0.240196|+0.000000 [-0.014706, +0.011765]|1/40/2|CCPPO/MD-S4 +0.200000|
