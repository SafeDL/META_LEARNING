# 留出同范式历史后的门控对照

平台 A 预算 200，平台 B 为完整 8 套 ADS、26 项任务，预算 180。配对种子 11、23、37、53、71，共同前缀 20。AURC 从第 21 次计至末次，Oracle 效率以同窗 min(t,碰撞数) 除以碰撞数的均值为分母。R_UU(100) 限于历史支撑外碰撞，簇按 1.5 倍历史支撑半径单链接，至少两例。留出预测取第 21 次查询前的快照。零分母记为未定义。Decision-Transformer 使用 DQN 示范。Huang-BO-RF、ATSLG、ScenarioFuzz 属自动驾驶文献方法，HyperBO、RGPE-Mean 为通用移植，GP50、严格无历史、合并 GP、静态和随机为工程对照。

24 个子集核均直接读取封存权重。规划及非学习型留 3 个学习源，学习型留 1 个规划源。MD-S1 与 MD-S3 的 Route-MPC (Hist) 各有 1、3 个碰撞用例。逃逸取纯目标权重首次严格超过 0.5 时的已付费次数，含初值与最后一次更新，未越线截至预算末。与完整历史相比同时改变了离线训练集，门控净效应只比较同一子集内的干预。

同一功能场景和逻辑场景内，历史与待测具体场景（测试用例）互斥。差值取左减右。先在任务内平均种子，再在功能场景内平均轮次或方向，最后按功能场景、ADS 逐层等权。95% 区间按 ADS 整块配对重抽 10,000 次，种子 202，单块区间未定义。胜平负按任务，容差 1e-12。受损任务与逐项差值见配套 JSON。无共同有效观测的指标省略。区间为逐项描述，未作多重检验裁决。耗时单位为秒，CPU 每进程单线程，墙钟含揭示等待，并发运行的时间不能相加。NLL、Brier、达标查询数、未越线比例、逃逸步数及成本越低越好。碰撞仅指登记压力分布下的用例。

冻结摘要 `05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a`。new_physical_calls = 0，nonfinite = 0，最大绝对复算误差 8.52651e-14。

## 付费回放成本

按所列回执汇总，查询为合计，秒数按轨迹平均，主存与显存取进程峰值。原生实测取封存记录，历史留一回放只计等效仿真时间。各不同规模合并计时。

|方法|轨迹|查询|适配 s|选例 s|墙钟 s|原生实测 s|等效仿真 s|主存 MiB|显存 MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|本文错配|370|71400|3.7921|11.4216|15.4868|439.0420|928.0808|756.7422|0.0000|
|HyperBO 错配|370|71400|0.5743|0.7190|1.4644|468.1585|974.3668|760.5664|0.0000|
|ATSLG 错配|370|71400|1.0550|0.9642|2.1668|471.2765|948.3362|762.5000|0.0000|
|full_var_lq_mismatch|370|71400|3.7928|11.1245|15.1729|439.5304|925.4254|764.8984|0.0000|
|flat_uniform_mismatch|370|71400|5.5809|17.1500|23.2996|441.6529|926.8703|735.3750|0.0000|
|online_rank_rss_mismatch|370|71400|6.3702|17.1045|24.1592|442.7473|930.2141|738.0898|0.0000|

## 平台 A

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|本文错配|flat_uniform_mismatch|AURC|48/240/12|0.278911|0.277609|+0.001302 [+0.000642, +0.002136]|28/12/8|MC-PPO/cut_out_rear_gap -0.000838|
|本文错配|online_rank_rss_mismatch|AURC|48/240/12|0.278911|0.277865|+0.001046 [+0.000219, +0.002052]|25/12/11|Decision-Transformer/cut_in_onset -0.002480|
|本文错配|full_var_lq_mismatch|AURC|48/240/12|0.278911|0.278148|+0.000762 [-0.000091, +0.002042]|20/17/11|Nonlinear-MPC/cut_out_rear_gap -0.003995|
|本文错配|HyperBO 错配|AURC|48/240/12|0.278911|0.272814|+0.006096 [+0.000776, +0.011901]|43/0/5|Linear-MPC/cut_out_rear_gap -0.044291|
|本文错配|ATSLG 错配|AURC|48/240/12|0.278911|0.268658|+0.010252 [+0.003500, +0.018035]|39/2/7|Linear-MPC/cut_out_rear_gap -0.035620|
|本文错配|GP50|AURC|48/240/12|0.278911|0.254078|+0.024833 [+0.013165, +0.036911]|39/2/7|Linear-MPC/cut_out_rear_gap -0.023824|
|本文错配|严格无历史|AURC|48/240/12|0.278911|0.239644|+0.039266 [+0.024389, +0.054278]|45/1/2|Social-DDQN/cut_in_onset -0.004354|
|本文错配|本文完整历史|AURC|48/240/12|0.278911|0.283464|-0.004553 [-0.009171, -0.000939]|6/12/30|Linear-MPC/cut_out_rear_gap -0.073977|
|flat_uniform_mismatch|online_rank_rss_mismatch|AURC|48/240/12|0.277609|0.277865|-0.000256 [-0.000853, +0.000408]|16/12/20|Decision-Transformer/cut_in_onset -0.008109|
|flat_uniform_mismatch|full_var_lq_mismatch|AURC|48/240/12|0.277609|0.278148|-0.000540 [-0.001459, +0.000546]|7/12/29|Linear-MPC/cut_out_rear_gap -0.013229|
|flat_uniform_mismatch|HyperBO 错配|AURC|48/240/12|0.277609|0.272814|+0.004794 [-0.000778, +0.010700]|43/0/5|Linear-MPC/cut_out_rear_gap -0.062794|
|flat_uniform_mismatch|ATSLG 错配|AURC|48/240/12|0.277609|0.268658|+0.008950 [+0.002157, +0.016640]|40/2/6|Linear-MPC/cut_out_rear_gap -0.054122|
|flat_uniform_mismatch|GP50|AURC|48/240/12|0.277609|0.254078|+0.023531 [+0.012372, +0.035071]|39/2/7|Linear-MPC/cut_out_rear_gap -0.042327|
|flat_uniform_mismatch|严格无历史|AURC|48/240/12|0.277609|0.239644|+0.037965 [+0.023650, +0.052306]|44/1/3|Linear-MPC/cut_out_rear_gap -0.015008|
|flat_uniform_mismatch|本文完整历史|AURC|48/240/12|0.277609|0.283464|-0.005855 [-0.011167, -0.001914]|5/12/31|Linear-MPC/cut_out_rear_gap -0.092480|
|flat_uniform_mismatch|flat_uniform_full|AURC|48/240/12|0.277609|0.283305|-0.005696 [-0.010710, -0.002007]|4/12/32|Linear-MPC/cut_out_rear_gap -0.087770|
|online_rank_rss_mismatch|full_var_lq_mismatch|AURC|48/240/12|0.277865|0.278148|-0.000283 [-0.000927, +0.000371]|10/12/26|Linear-MPC/cut_out_rear_gap -0.007440|
|online_rank_rss_mismatch|HyperBO 错配|AURC|48/240/12|0.277865|0.272814|+0.005051 [-0.000318, +0.010607]|43/0/5|Linear-MPC/cut_out_rear_gap -0.057005|
|online_rank_rss_mismatch|ATSLG 错配|AURC|48/240/12|0.277865|0.268658|+0.009207 [+0.002824, +0.016442]|41/2/5|Linear-MPC/cut_out_rear_gap -0.048333|
|online_rank_rss_mismatch|GP50|AURC|48/240/12|0.277865|0.254078|+0.023787 [+0.012721, +0.035239]|39/2/7|Linear-MPC/cut_out_rear_gap -0.036538|
|online_rank_rss_mismatch|严格无历史|AURC|48/240/12|0.277865|0.239644|+0.038221 [+0.023953, +0.052611]|44/1/3|Linear-MPC/cut_out_rear_gap -0.009219|
|online_rank_rss_mismatch|本文完整历史|AURC|48/240/12|0.277865|0.283464|-0.005599 [-0.010656, -0.001968]|8/12/28|Linear-MPC/cut_out_rear_gap -0.086691|
|online_rank_rss_mismatch|online_rank_rss_full|AURC|48/240/12|0.277865|0.286103|-0.008238 [-0.014441, -0.003043]|4/12/32|Beam-Search/cut_out_rear_gap -0.121305|
|HyperBO 错配|HyperBO 完整历史|AURC|48/240/12|0.272814|0.272831|-0.000016 [-0.002701, +0.002382]|24/0/24|IDM-MOBIL/cut_out_rear_gap -0.039337|
|ATSLG 错配|ATSLG 完整历史|AURC|48/240/12|0.268658|0.271772|-0.003113 [-0.005116, -0.001218]|10/2/36|FVDM-Lane/cut_out_rear_gap -0.039587|
|full_var_lq_mismatch|full_var_lq_full|AURC|48/240/12|0.278148|0.282359|-0.004210 [-0.009457, +0.000338]|6/12/30|Linear-MPC/cut_out_rear_gap -0.079694|
|本文错配|flat_uniform_mismatch|Oracle 归一化效率|48/240/12|0.810744|0.808755|+0.001989 [+0.001139, +0.003065]|28/12/8|MC-PPO/cut_out_rear_gap -0.007159|
|本文错配|online_rank_rss_mismatch|Oracle 归一化效率|48/240/12|0.810744|0.809651|+0.001093 [-0.000285, +0.002522]|25/12/11|Social-DDQN/cut_in_onset -0.015696|
|本文错配|full_var_lq_mismatch|Oracle 归一化效率|48/240/12|0.810744|0.810588|+0.000156 [-0.001490, +0.001910]|20/17/11|Social-DDQN/cut_in_onset -0.016360|
|本文错配|HyperBO 错配|Oracle 归一化效率|48/240/12|0.810744|0.795058|+0.015686 [+0.007047, +0.023780]|43/0/5|Linear-MPC/cut_out_rear_gap -0.061337|
|本文错配|ATSLG 错配|Oracle 归一化效率|48/240/12|0.810744|0.789323|+0.021421 [+0.010843, +0.032542]|39/2/7|Linear-MPC/cut_out_rear_gap -0.049328|
|本文错配|GP50|Oracle 归一化效率|48/240/12|0.810744|0.758654|+0.052090 [+0.028309, +0.074839]|39/2/7|Social-DDQN/cut_in_onset -0.042685|
|本文错配|严格无历史|Oracle 归一化效率|48/240/12|0.810744|0.731157|+0.079587 [+0.052414, +0.105499]|45/1/2|Social-DDQN/cut_in_onset -0.032388|
|本文错配|本文完整历史|Oracle 归一化效率|48/240/12|0.810744|0.819553|-0.008809 [-0.014646, -0.003970]|6/12/30|Linear-MPC/cut_out_rear_gap -0.102447|
|flat_uniform_mismatch|online_rank_rss_mismatch|Oracle 归一化效率|48/240/12|0.808755|0.809651|-0.000896 [-0.002110, +0.000222]|16/12/20|Social-DDQN/cut_in_onset -0.019407|
|flat_uniform_mismatch|full_var_lq_mismatch|Oracle 归一化效率|48/240/12|0.808755|0.810588|-0.001833 [-0.003549, -0.000138]|7/12/29|Nonlinear-MPC/cut_out_rear_gap -0.022272|
|flat_uniform_mismatch|HyperBO 错配|Oracle 归一化效率|48/240/12|0.808755|0.795058|+0.013697 [+0.004673, +0.022032]|43/0/5|Linear-MPC/cut_out_rear_gap -0.086960|
|flat_uniform_mismatch|ATSLG 错配|Oracle 归一化效率|48/240/12|0.808755|0.789323|+0.019432 [+0.008845, +0.030663]|40/2/6|Linear-MPC/cut_out_rear_gap -0.074951|
|flat_uniform_mismatch|GP50|Oracle 归一化效率|48/240/12|0.808755|0.758654|+0.050101 [+0.026850, +0.072375]|39/2/7|Linear-MPC/cut_out_rear_gap -0.058616|
|flat_uniform_mismatch|严格无历史|Oracle 归一化效率|48/240/12|0.808755|0.731157|+0.077598 [+0.050892, +0.102981]|44/1/3|Social-DDQN/cut_in_onset -0.036099|
|flat_uniform_mismatch|本文完整历史|Oracle 归一化效率|48/240/12|0.808755|0.819553|-0.010798 [-0.017476, -0.005589]|5/12/31|Linear-MPC/cut_out_rear_gap -0.128070|
|flat_uniform_mismatch|flat_uniform_full|Oracle 归一化效率|48/240/12|0.808755|0.818778|-0.010023 [-0.016627, -0.004894]|4/12/32|Linear-MPC/cut_out_rear_gap -0.121548|
|online_rank_rss_mismatch|full_var_lq_mismatch|Oracle 归一化效率|48/240/12|0.809651|0.810588|-0.000936 [-0.001961, +0.000037]|10/12/26|Nonlinear-MPC/cut_out_rear_gap -0.015284|
|online_rank_rss_mismatch|HyperBO 错配|Oracle 归一化效率|48/240/12|0.809651|0.795058|+0.014593 [+0.005613, +0.022511]|43/0/5|Linear-MPC/cut_out_rear_gap -0.078943|
|online_rank_rss_mismatch|ATSLG 错配|Oracle 归一化效率|48/240/12|0.809651|0.789323|+0.020328 [+0.010127, +0.031080]|41/2/5|Linear-MPC/cut_out_rear_gap -0.066934|
|online_rank_rss_mismatch|GP50|Oracle 归一化效率|48/240/12|0.809651|0.758654|+0.050998 [+0.028246, +0.072781]|39/2/7|Linear-MPC/cut_out_rear_gap -0.050599|
|online_rank_rss_mismatch|严格无历史|Oracle 归一化效率|48/240/12|0.809651|0.731157|+0.078495 [+0.052237, +0.103471]|44/1/3|Social-DDQN/cut_in_onset -0.016692|
|online_rank_rss_mismatch|本文完整历史|Oracle 归一化效率|48/240/12|0.809651|0.819553|-0.009902 [-0.016574, -0.004792]|8/12/28|Linear-MPC/cut_out_rear_gap -0.120054|
|online_rank_rss_mismatch|online_rank_rss_full|Oracle 归一化效率|48/240/12|0.809651|0.822930|-0.013279 [-0.020194, -0.007370]|4/12/32|Beam-Search/cut_out_rear_gap -0.131800|
|HyperBO 错配|HyperBO 完整历史|Oracle 归一化效率|48/240/12|0.795058|0.796954|-0.001896 [-0.008441, +0.002844]|24/0/24|PPO/cut_in_onset -0.110287|
|ATSLG 错配|ATSLG 完整历史|Oracle 归一化效率|48/240/12|0.789323|0.796285|-0.006962 [-0.010487, -0.003688]|10/2/36|FVDM-Lane/cut_out_rear_gap -0.077024|
|full_var_lq_mismatch|full_var_lq_full|Oracle 归一化效率|48/240/12|0.810588|0.818619|-0.008031 [-0.014863, -0.002084]|6/12/30|Linear-MPC/cut_out_rear_gap -0.110364|
|本文错配|flat_uniform_mismatch|R(100)|48/240/12|0.259951|0.258094|+0.001857 [+0.001037, +0.002704]|13/28/7|Nonlinear-MPC/cut_in_onset -0.001747|
|本文错配|online_rank_rss_mismatch|R(100)|48/240/12|0.259951|0.259163|+0.000788 [-0.000032, +0.001736]|10/28/10|IDM-MOBIL/cut_out_rear_gap -0.006452|
|本文错配|full_var_lq_mismatch|R(100)|48/240/12|0.259951|0.258566|+0.001385 [+0.000153, +0.003232]|9/33/6|Decision-Transformer/cut_out_rear_gap -0.003077|
|本文错配|HyperBO 错配|R(100)|48/240/12|0.259951|0.255730|+0.004221 [-0.000743, +0.009108]|38/4/6|Linear-MPC/cut_out_rear_gap -0.052174|
|本文错配|ATSLG 错配|R(100)|48/240/12|0.259951|0.252273|+0.007678 [+0.000150, +0.015869]|34/5/9|IDM-MOBIL/cut_out_rear_gap -0.061290|
|本文错配|GP50|R(100)|48/240/12|0.259951|0.236823|+0.023128 [+0.011591, +0.036405]|36/4/8|Linear-MPC/cut_out_rear_gap -0.042029|
|本文错配|严格无历史|R(100)|48/240/12|0.259951|0.220538|+0.039414 [+0.022366, +0.059184]|39/4/5|UCT/cut_out_rear_gap -0.012903|
|本文错配|本文完整历史|R(100)|48/240/12|0.259951|0.264429|-0.004478 [-0.009727, +0.000024]|5/24/19|Linear-MPC/cut_out_rear_gap -0.069565|
|flat_uniform_mismatch|online_rank_rss_mismatch|R(100)|48/240/12|0.258094|0.259163|-0.001069 [-0.002217, -0.000010]|8/26/14|IDM-MOBIL/cut_out_rear_gap -0.022581|
|flat_uniform_mismatch|full_var_lq_mismatch|R(100)|48/240/12|0.258094|0.258566|-0.000472 [-0.001659, +0.000975]|6/31/11|Decision-Transformer/cut_out_rear_gap -0.015385|
|flat_uniform_mismatch|HyperBO 错配|R(100)|48/240/12|0.258094|0.255730|+0.002363 [-0.002706, +0.007110]|39/4/5|Linear-MPC/cut_out_rear_gap -0.068116|
|flat_uniform_mismatch|ATSLG 错配|R(100)|48/240/12|0.258094|0.252273|+0.005821 [-0.001788, +0.013866]|34/5/9|IDM-MOBIL/cut_out_rear_gap -0.077419|
|flat_uniform_mismatch|GP50|R(100)|48/240/12|0.258094|0.236823|+0.021271 [+0.010298, +0.033974]|38/2/8|Linear-MPC/cut_out_rear_gap -0.057971|
|flat_uniform_mismatch|严格无历史|R(100)|48/240/12|0.258094|0.220538|+0.037556 [+0.021166, +0.056691]|40/3/5|UCT/cut_out_rear_gap -0.019355|
|flat_uniform_mismatch|本文完整历史|R(100)|48/240/12|0.258094|0.264429|-0.006335 [-0.012119, -0.001561]|5/24/19|Linear-MPC/cut_out_rear_gap -0.085507|
|flat_uniform_mismatch|flat_uniform_full|R(100)|48/240/12|0.258094|0.264475|-0.006381 [-0.011932, -0.002083]|4/23/21|Linear-MPC/cut_out_rear_gap -0.086957|
|online_rank_rss_mismatch|full_var_lq_mismatch|R(100)|48/240/12|0.259163|0.258566|+0.000597 [-0.000720, +0.002162]|12/26/10|UCT/cut_out_rear_gap -0.015054|
|online_rank_rss_mismatch|HyperBO 错配|R(100)|48/240/12|0.259163|0.255730|+0.003433 [-0.001308, +0.007724]|39/3/6|Linear-MPC/cut_out_rear_gap -0.052174|
|online_rank_rss_mismatch|ATSLG 错配|R(100)|48/240/12|0.259163|0.252273|+0.006890 [-0.000080, +0.014574]|34/6/8|IDM-MOBIL/cut_out_rear_gap -0.054839|
|online_rank_rss_mismatch|GP50|R(100)|48/240/12|0.259163|0.236823|+0.022341 [+0.011195, +0.035446]|36/2/10|Linear-MPC/cut_out_rear_gap -0.042029|
|online_rank_rss_mismatch|严格无历史|R(100)|48/240/12|0.259163|0.220538|+0.038626 [+0.021760, +0.058264]|41/3/4|UCT/cut_out_rear_gap -0.030108|
|online_rank_rss_mismatch|本文完整历史|R(100)|48/240/12|0.259163|0.264429|-0.005266 [-0.010304, -0.001104]|6/23/19|Linear-MPC/cut_out_rear_gap -0.069565|
|online_rank_rss_mismatch|online_rank_rss_full|R(100)|48/240/12|0.259163|0.268116|-0.008952 [-0.015005, -0.003664]|4/24/20|Beam-Search/cut_out_rear_gap -0.120635|
|HyperBO 错配|HyperBO 完整历史|R(100)|48/240/12|0.255730|0.253789|+0.001942 [-0.001010, +0.005423]|26/6/16|IDM-MOBIL/cut_out_rear_gap -0.029032|
|ATSLG 错配|ATSLG 完整历史|R(100)|48/240/12|0.252273|0.254256|-0.001983 [-0.004470, +0.000351]|10/12/26|FVDM-Lane/cut_out_rear_gap -0.041860|
|full_var_lq_mismatch|full_var_lq_full|R(100)|48/240/12|0.258566|0.263520|-0.004954 [-0.011230, +0.000464]|4/26/18|Linear-MPC/cut_out_rear_gap -0.088406|
|本文错配|flat_uniform_mismatch|R_UU(100)|48/240/12|0.264147|0.263673|+0.000474 [-0.001977, +0.002691]|18/4/26|Nonlinear-MPC/cut_in_onset -0.022222|
|本文错配|online_rank_rss_mismatch|R_UU(100)|48/240/12|0.264147|0.262540|+0.001607 [+0.000054, +0.003182]|28/6/14|Beam-Search/cut_in_onset -0.012389|
|本文错配|full_var_lq_mismatch|R_UU(100)|48/240/12|0.264147|0.262716|+0.001431 [+0.000288, +0.002810]|21/9/18|Beam-Search/car_following_braking_onset -0.009231|
|本文错配|HyperBO 错配|R_UU(100)|48/240/12|0.264147|0.270421|-0.006274 [-0.014662, +0.002241]|15/0/33|Linear-MPC/cut_out_rear_gap -0.058667|
|本文错配|ATSLG 错配|R_UU(100)|48/240/12|0.264147|0.256094|+0.008053 [+0.000157, +0.018535]|28/1/19|Linear-MPC/cut_out_rear_gap -0.069333|
|本文错配|GP50|R_UU(100)|48/240/12|0.264147|0.232079|+0.032068 [+0.016293, +0.048752]|34/0/14|FVDM-Lane/cut_out_rear_gap -0.087037|
|本文错配|严格无历史|R_UU(100)|48/240/12|0.264147|0.222207|+0.041940 [+0.020082, +0.065003]|36/0/12|Social-DDQN/car_following_braking_onset -0.067470|
|本文错配|本文完整历史|R_UU(100)|48/240/12|0.264147|0.265228|-0.001081 [-0.006606, +0.003899]|23/1/24|Linear-MPC/cut_out_rear_gap -0.058667|
|flat_uniform_mismatch|online_rank_rss_mismatch|R_UU(100)|48/240/12|0.263673|0.262540|+0.001133 [-0.001171, +0.003241]|27/4/17|IDM-MOBIL/cut_out_rear_gap -0.026667|
|flat_uniform_mismatch|full_var_lq_mismatch|R_UU(100)|48/240/12|0.263673|0.262716|+0.000957 [-0.001737, +0.004043]|24/4/20|Decision-Transformer/cut_out_rear_gap -0.026087|
|flat_uniform_mismatch|HyperBO 错配|R_UU(100)|48/240/12|0.263673|0.270421|-0.006748 [-0.015757, +0.002182]|13/0/35|Linear-MPC/cut_out_rear_gap -0.090667|
|flat_uniform_mismatch|ATSLG 错配|R_UU(100)|48/240/12|0.263673|0.256094|+0.007580 [-0.001026, +0.019300]|29/1/18|Linear-MPC/cut_out_rear_gap -0.101333|
|flat_uniform_mismatch|GP50|R_UU(100)|48/240/12|0.263673|0.232079|+0.031594 [+0.015579, +0.048006]|34/1/13|FVDM-Lane/cut_out_rear_gap -0.101852|
|flat_uniform_mismatch|严格无历史|R_UU(100)|48/240/12|0.263673|0.222207|+0.041466 [+0.019942, +0.064096]|36/0/12|Social-DDQN/car_following_braking_onset -0.067169|
|flat_uniform_mismatch|本文完整历史|R_UU(100)|48/240/12|0.263673|0.265228|-0.001555 [-0.008063, +0.004162]|26/0/22|Linear-MPC/cut_out_rear_gap -0.090667|
|flat_uniform_mismatch|flat_uniform_full|R_UU(100)|48/240/12|0.263673|0.267783|-0.004110 [-0.009989, +0.001429]|22/1/25|Linear-MPC/cut_out_rear_gap -0.085333|
|online_rank_rss_mismatch|full_var_lq_mismatch|R_UU(100)|48/240/12|0.262540|0.262716|-0.000176 [-0.002161, +0.001939]|17/5/26|Decision-Transformer/cut_out_rear_gap -0.021739|
|online_rank_rss_mismatch|HyperBO 错配|R_UU(100)|48/240/12|0.262540|0.270421|-0.007881 [-0.017278, +0.001079]|14/0/34|Linear-MPC/cut_out_rear_gap -0.074667|
|online_rank_rss_mismatch|ATSLG 错配|R_UU(100)|48/240/12|0.262540|0.256094|+0.006447 [-0.002012, +0.017492]|26/0/22|Linear-MPC/cut_out_rear_gap -0.085333|
|online_rank_rss_mismatch|GP50|R_UU(100)|48/240/12|0.262540|0.232079|+0.030461 [+0.015106, +0.046220]|33/1/14|FVDM-Lane/cut_out_rear_gap -0.085185|
|online_rank_rss_mismatch|严格无历史|R_UU(100)|48/240/12|0.262540|0.222207|+0.040333 [+0.018901, +0.062800]|35/3/10|Social-DDQN/car_following_braking_onset -0.069578|
|online_rank_rss_mismatch|本文完整历史|R_UU(100)|48/240/12|0.262540|0.265228|-0.002688 [-0.008926, +0.002546]|19/2/27|Linear-MPC/cut_out_rear_gap -0.074667|
|online_rank_rss_mismatch|online_rank_rss_full|R_UU(100)|48/240/12|0.262540|0.268944|-0.006403 [-0.014482, +0.000640]|21/0/27|Beam-Search/cut_out_rear_gap -0.146667|
|HyperBO 错配|HyperBO 完整历史|R_UU(100)|48/240/12|0.270421|0.275707|-0.005286 [-0.008866, -0.001509]|22/0/26|IDM-MOBIL/car_following_braking_onset -0.052308|
|ATSLG 错配|ATSLG 完整历史|R_UU(100)|48/240/12|0.256094|0.255383|+0.000711 [-0.001910, +0.003492]|22/1/25|Beam-Search/cut_in_onset -0.035398|
|full_var_lq_mismatch|full_var_lq_full|R_UU(100)|48/240/12|0.262716|0.264986|-0.002270 [-0.008860, +0.003315]|23/0/25|Linear-MPC/cut_out_rear_gap -0.082667|
|本文错配|flat_uniform_mismatch|Cluster Recall@100|48/240/12|0.665406|0.670370|-0.004964 [-0.013549, +0.002690]|8/28/12|DQN/car_following_braking_onset -0.080000|
|本文错配|online_rank_rss_mismatch|Cluster Recall@100|48/240/12|0.665406|0.665890|-0.000483 [-0.007991, +0.006074]|13/28/7|IDM-MOBIL/cut_in_onset -0.109091|
|本文错配|full_var_lq_mismatch|Cluster Recall@100|48/240/12|0.665406|0.661484|+0.003922 [-0.000206, +0.008404]|10/31/7|Linear-MPC/cut_in_onset -0.053333|
|本文错配|HyperBO 错配|Cluster Recall@100|48/240/12|0.665406|0.721794|-0.056388 [-0.075778, -0.040847]|8/12/28|MC-PPO/cut_in_onset -0.378947|
|本文错配|ATSLG 错配|Cluster Recall@100|48/240/12|0.665406|0.655958|+0.009448 [-0.006699, +0.026435]|21/10/17|MC-PPO/cut_in_onset -0.263158|
|本文错配|GP50|Cluster Recall@100|48/240/12|0.665406|0.479088|+0.186318 [+0.149797, +0.220352]|42/4/2|IDM-MOBIL/cut_out_rear_gap -0.050000|
|本文错配|严格无历史|Cluster Recall@100|48/240/12|0.665406|0.459898|+0.205508 [+0.163673, +0.243907]|43/4/1|UCT/cut_out_rear_gap -0.047059|
|本文错配|本文完整历史|Cluster Recall@100|48/240/12|0.665406|0.663285|+0.002121 [-0.010257, +0.015840]|15/19/14|Linear-MPC/cut_out_rear_gap -0.181818|
|flat_uniform_mismatch|online_rank_rss_mismatch|Cluster Recall@100|48/240/12|0.670370|0.665890|+0.004481 [-0.005901, +0.014860]|13/28/7|IDM-MOBIL/cut_in_onset -0.109091|
|flat_uniform_mismatch|full_var_lq_mismatch|Cluster Recall@100|48/240/12|0.670370|0.661484|+0.008886 [-0.000069, +0.018591]|10/32/6|IDM-MOBIL/cut_out_rear_gap -0.050000|
|flat_uniform_mismatch|HyperBO 错配|Cluster Recall@100|48/240/12|0.670370|0.721794|-0.051424 [-0.073379, -0.032551]|11/11/26|MC-PPO/cut_in_onset -0.389474|
|flat_uniform_mismatch|ATSLG 错配|Cluster Recall@100|48/240/12|0.670370|0.655958|+0.014412 [-0.002870, +0.030722]|21/9/18|MC-PPO/cut_in_onset -0.273684|
|flat_uniform_mismatch|GP50|Cluster Recall@100|48/240/12|0.670370|0.479088|+0.191282 [+0.158307, +0.220476]|40/6/2|IDM-MOBIL/cut_out_rear_gap -0.100000|
|flat_uniform_mismatch|严格无历史|Cluster Recall@100|48/240/12|0.670370|0.459898|+0.210472 [+0.173047, +0.244797]|41/6/1|UCT/cut_out_rear_gap -0.058824|
|flat_uniform_mismatch|本文完整历史|Cluster Recall@100|48/240/12|0.670370|0.663285|+0.007085 [-0.007641, +0.022062]|19/17/12|IDM-MOBIL/cut_out_rear_gap -0.200000|
|flat_uniform_mismatch|flat_uniform_full|Cluster Recall@100|48/240/12|0.670370|0.695238|-0.024867 [-0.039542, -0.009807]|8/23/17|IDM-MOBIL/cut_out_rear_gap -0.200000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Cluster Recall@100|48/240/12|0.665890|0.661484|+0.004406 [-0.003312, +0.012397]|9/27/12|FVDM-Lane/cut_out_rear_gap -0.066667|
|online_rank_rss_mismatch|HyperBO 错配|Cluster Recall@100|48/240/12|0.665890|0.721794|-0.055905 [-0.077930, -0.037159]|8/11/29|MC-PPO/cut_in_onset -0.378947|
|online_rank_rss_mismatch|ATSLG 错配|Cluster Recall@100|48/240/12|0.665890|0.655958|+0.009931 [-0.006212, +0.026426]|18/10/20|MC-PPO/cut_in_onset -0.263158|
|online_rank_rss_mismatch|GP50|Cluster Recall@100|48/240/12|0.665890|0.479088|+0.186801 [+0.149143, +0.220676]|39/7/2|IDM-MOBIL/cut_out_rear_gap -0.050000|
|online_rank_rss_mismatch|严格无历史|Cluster Recall@100|48/240/12|0.665890|0.459898|+0.205991 [+0.163696, +0.243990]|42/5/1|UCT/cut_out_rear_gap -0.058824|
|online_rank_rss_mismatch|本文完整历史|Cluster Recall@100|48/240/12|0.665890|0.663285|+0.002604 [-0.011646, +0.016741]|17/17/14|Linear-MPC/cut_out_rear_gap -0.200000|
|online_rank_rss_mismatch|online_rank_rss_full|Cluster Recall@100|48/240/12|0.665890|0.685361|-0.019471 [-0.034846, -0.005076]|8/23/17|Linear-MPC/cut_out_rear_gap -0.200000|
|HyperBO 错配|HyperBO 完整历史|Cluster Recall@100|48/240/12|0.721794|0.738609|-0.016815 [-0.031224, -0.001015]|11/14/23|Decision-Transformer/car_following_braking_onset -0.200000|
|ATSLG 错配|ATSLG 完整历史|Cluster Recall@100|48/240/12|0.655958|0.663449|-0.007491 [-0.018138, +0.003588]|10/23/15|Decision-Transformer/car_following_braking_onset -0.133333|
|full_var_lq_mismatch|full_var_lq_full|Cluster Recall@100|48/240/12|0.661484|0.648104|+0.013380 [-0.000150, +0.028345]|16/22/10|Linear-MPC/cut_out_rear_gap -0.236364|
|本文错配|flat_uniform_mismatch|NLL|48/240/12|0.273736|0.270526|+0.003210 [+0.002090, +0.004240]|10/0/38|MC-PPO/car_following_braking_onset +0.008132|
|本文错配|online_rank_rss_mismatch|NLL|48/240/12|0.273736|0.271412|+0.002325 [+0.001522, +0.003069]|12/0/36|UCT/cut_in_onset +0.009633|
|本文错配|full_var_lq_mismatch|NLL|48/240/12|0.273736|0.273736|+0.000000 [+0.000000, +0.000000]|0/48/0|SAC/car_following_braking_onset +0.000000|
|本文错配|HyperBO 错配|NLL|48/240/12|0.273736|0.427189|-0.153453 [-0.250102, -0.083436]|47/0/1|MC-PPO/car_following_braking_onset +0.031108|
|本文错配|ATSLG 错配|NLL|48/240/12|0.273736|0.444144|-0.170407 [-0.227084, -0.133323]|44/0/4|PPO/cut_in_onset +0.030238|
|本文错配|GP50|NLL|48/240/12|0.273736|0.411609|-0.137873 [-0.177624, -0.090743]|35/0/13|Social-DDQN/cut_out_rear_gap +0.125670|
|本文错配|严格无历史|NLL|48/240/12|0.273736|0.522412|-0.248676 [-0.294315, -0.205631]|47/0/1|Social-DDQN/cut_in_onset +0.004910|
|本文错配|本文完整历史|NLL|48/240/12|0.273736|0.245054|+0.028682 [+0.019511, +0.039264]|6/0/42|PPO/side_encroachment +0.191813|
|flat_uniform_mismatch|online_rank_rss_mismatch|NLL|48/240/12|0.270526|0.271412|-0.000885 [-0.001492, -0.000235]|32/0/16|Linear-MPC/side_encroachment +0.005692|
|flat_uniform_mismatch|full_var_lq_mismatch|NLL|48/240/12|0.270526|0.273736|-0.003210 [-0.004240, -0.002090]|38/0/10|PPO/cut_out_rear_gap +0.007185|
|flat_uniform_mismatch|HyperBO 错配|NLL|48/240/12|0.270526|0.427189|-0.156663 [-0.252721, -0.087383]|47/0/1|MC-PPO/car_following_braking_onset +0.022976|
|flat_uniform_mismatch|ATSLG 错配|NLL|48/240/12|0.270526|0.444144|-0.173617 [-0.229932, -0.136597]|44/0/4|PPO/cut_in_onset +0.032737|
|flat_uniform_mismatch|GP50|NLL|48/240/12|0.270526|0.411609|-0.141083 [-0.181599, -0.093017]|35/0/13|Social-DDQN/cut_out_rear_gap +0.131561|
|flat_uniform_mismatch|严格无历史|NLL|48/240/12|0.270526|0.522412|-0.251886 [-0.297423, -0.208312]|47/0/1|Social-DDQN/cut_in_onset +0.005457|
|flat_uniform_mismatch|本文完整历史|NLL|48/240/12|0.270526|0.245054|+0.025472 [+0.015957, +0.036726]|16/0/32|PPO/side_encroachment +0.190452|
|flat_uniform_mismatch|flat_uniform_full|NLL|48/240/12|0.270526|0.240704|+0.029823 [+0.019982, +0.041045]|7/0/41|PPO/side_encroachment +0.193793|
|online_rank_rss_mismatch|full_var_lq_mismatch|NLL|48/240/12|0.271412|0.273736|-0.002325 [-0.003069, -0.001522]|36/0/12|FVDM-Lane/side_encroachment +0.003716|
|online_rank_rss_mismatch|HyperBO 错配|NLL|48/240/12|0.271412|0.427189|-0.155778 [-0.251833, -0.086165]|47/0/1|MC-PPO/car_following_braking_onset +0.025695|
|online_rank_rss_mismatch|ATSLG 错配|NLL|48/240/12|0.271412|0.444144|-0.172732 [-0.229334, -0.135410]|44/0/4|PPO/cut_in_onset +0.031156|
|online_rank_rss_mismatch|GP50|NLL|48/240/12|0.271412|0.411609|-0.140198 [-0.180583, -0.092297]|35/0/13|Social-DDQN/cut_out_rear_gap +0.127456|
|online_rank_rss_mismatch|严格无历史|NLL|48/240/12|0.271412|0.522412|-0.251000 [-0.296710, -0.207419]|47/0/1|Social-DDQN/cut_in_onset +0.005217|
|online_rank_rss_mismatch|本文完整历史|NLL|48/240/12|0.271412|0.245054|+0.026358 [+0.017174, +0.037110]|16/0/32|PPO/side_encroachment +0.190771|
|online_rank_rss_mismatch|online_rank_rss_full|NLL|48/240/12|0.271412|0.240260|+0.031152 [+0.021543, +0.041953]|6/0/42|PPO/side_encroachment +0.205833|
|HyperBO 错配|HyperBO 完整历史|NLL|48/240/12|0.427189|0.368223|+0.058967 [+0.022039, +0.099951]|13/0/35|Social-DDQN/cut_in_onset +0.683328|
|ATSLG 错配|ATSLG 完整历史|NLL|48/240/12|0.444144|0.379155|+0.064988 [+0.024277, +0.111995]|6/0/42|DQN/cut_in_onset +0.782802|
|full_var_lq_mismatch|full_var_lq_full|NLL|48/240/12|0.273736|0.245054|+0.028682 [+0.019511, +0.039264]|6/0/42|PPO/side_encroachment +0.191813|
|本文错配|flat_uniform_mismatch|Brier|48/240/12|0.081445|0.081182|+0.000263 [+0.000039, +0.000465]|13/0/35|Social-DDQN/side_encroachment +0.002321|
|本文错配|online_rank_rss_mismatch|Brier|48/240/12|0.081445|0.081205|+0.000240 [+0.000071, +0.000402]|18/0/30|Linear-MPC/side_encroachment +0.002921|
|本文错配|full_var_lq_mismatch|Brier|48/240/12|0.081445|0.081445|+0.000000 [+0.000000, +0.000000]|0/48/0|SAC/car_following_braking_onset +0.000000|
|本文错配|HyperBO 错配|Brier|48/240/12|0.081445|0.117183|-0.035738 [-0.047867, -0.024817]|46/0/2|MC-PPO/car_following_braking_onset +0.017084|
|本文错配|ATSLG 错配|Brier|48/240/12|0.081445|0.142800|-0.061354 [-0.084881, -0.045138]|46/0/2|Social-DDQN/car_following_braking_onset +0.009234|
|本文错配|GP50|Brier|48/240/12|0.081445|0.130775|-0.049329 [-0.064511, -0.031354]|36/0/12|Social-DDQN/cut_out_rear_gap +0.058613|
|本文错配|严格无历史|Brier|48/240/12|0.081445|0.173061|-0.091615 [-0.111705, -0.075051]|47/0/1|Social-DDQN/cut_in_onset +0.001768|
|本文错配|本文完整历史|Brier|48/240/12|0.081445|0.071510|+0.009935 [+0.006568, +0.013813]|6/0/42|PPO/side_encroachment +0.069294|
|flat_uniform_mismatch|online_rank_rss_mismatch|Brier|48/240/12|0.081182|0.081205|-0.000023 [-0.000240, +0.000202]|30/0/18|Linear-MPC/side_encroachment +0.002587|
|flat_uniform_mismatch|full_var_lq_mismatch|Brier|48/240/12|0.081182|0.081445|-0.000263 [-0.000465, -0.000039]|35/0/13|PPO/cut_out_rear_gap +0.003106|
|flat_uniform_mismatch|HyperBO 错配|Brier|48/240/12|0.081182|0.117183|-0.036001 [-0.048034, -0.025082]|46/0/2|MC-PPO/car_following_braking_onset +0.015402|
|flat_uniform_mismatch|ATSLG 错配|Brier|48/240/12|0.081182|0.142800|-0.061618 [-0.085091, -0.045455]|46/0/2|Social-DDQN/car_following_braking_onset +0.007991|
|flat_uniform_mismatch|GP50|Brier|48/240/12|0.081182|0.130775|-0.049593 [-0.064890, -0.031557]|36/0/12|Social-DDQN/cut_out_rear_gap +0.061252|
|flat_uniform_mismatch|严格无历史|Brier|48/240/12|0.081182|0.173061|-0.091879 [-0.111911, -0.075317]|47/0/1|Social-DDQN/cut_in_onset +0.002060|
|flat_uniform_mismatch|本文完整历史|Brier|48/240/12|0.081182|0.071510|+0.009672 [+0.006265, +0.013638]|16/0/32|PPO/side_encroachment +0.069209|
|flat_uniform_mismatch|flat_uniform_full|Brier|48/240/12|0.081182|0.070936|+0.010245 [+0.006703, +0.014284]|6/0/42|PPO/side_encroachment +0.069635|
|online_rank_rss_mismatch|full_var_lq_mismatch|Brier|48/240/12|0.081205|0.081445|-0.000240 [-0.000402, -0.000071]|30/0/18|FVDM-Lane/side_encroachment +0.001369|
|online_rank_rss_mismatch|HyperBO 错配|Brier|48/240/12|0.081205|0.117183|-0.035978 [-0.048097, -0.025071]|46/0/2|MC-PPO/car_following_braking_onset +0.016188|
|online_rank_rss_mismatch|ATSLG 错配|Brier|48/240/12|0.081205|0.142800|-0.061594 [-0.085145, -0.045351]|46/0/2|Social-DDQN/car_following_braking_onset +0.009468|
|online_rank_rss_mismatch|GP50|Brier|48/240/12|0.081205|0.130775|-0.049569 [-0.064808, -0.031482]|36/0/12|Social-DDQN/cut_out_rear_gap +0.059457|
|online_rank_rss_mismatch|严格无历史|Brier|48/240/12|0.081205|0.173061|-0.091855 [-0.111914, -0.075209]|47/0/1|Social-DDQN/cut_in_onset +0.001876|
|online_rank_rss_mismatch|本文完整历史|Brier|48/240/12|0.081205|0.071510|+0.009695 [+0.006335, +0.013567]|13/0/35|PPO/side_encroachment +0.068953|
|online_rank_rss_mismatch|online_rank_rss_full|Brier|48/240/12|0.081205|0.070424|+0.010782 [+0.007308, +0.014703]|5/0/43|PPO/side_encroachment +0.073988|
|HyperBO 错配|HyperBO 完整历史|Brier|48/240/12|0.117183|0.103350|+0.013834 [+0.005688, +0.022629]|12/0/36|PPO/cut_out_rear_gap +0.126991|
|ATSLG 错配|ATSLG 完整历史|Brier|48/240/12|0.142800|0.118085|+0.024715 [+0.010165, +0.041756]|7/0/41|DQN/cut_in_onset +0.273849|
|full_var_lq_mismatch|full_var_lq_full|Brier|48/240/12|0.081445|0.071510|+0.009935 [+0.006568, +0.013813]|6/0/42|PPO/side_encroachment +0.069294|
|本文错配|flat_uniform_mismatch|Top20|48/240/12|17.537500|17.425000|+0.112500 [+0.008333, +0.229167]|9/35/4|SAC/side_encroachment -0.600000|
|本文错配|online_rank_rss_mismatch|Top20|48/240/12|17.537500|17.312500|+0.225000 [+0.041667, +0.466771]|11/30/7|MC-PPO/cut_out_rear_gap -0.600000|
|本文错配|full_var_lq_mismatch|Top20|48/240/12|17.537500|17.537500|+0.000000 [+0.000000, +0.000000]|0/48/0|SAC/car_following_braking_onset +0.000000|
|本文错配|HyperBO 错配|Top20|48/240/12|17.537500|16.608333|+0.929167 [+0.300000, +1.554167]|35/8/5|FVDM-Lane/cut_out_rear_gap -6.200000|
|本文错配|ATSLG 错配|Top20|48/240/12|17.537500|17.445833|+0.091667 [-0.225000, +0.404167]|12/26/10|MC-PPO/cut_in_onset -3.200000|
|本文错配|GP50|Top20|48/240/12|17.537500|15.620833|+1.916667 [+1.208333, +2.683333]|34/6/8|PPO/cut_in_onset -4.200000|
|本文错配|严格无历史|Top20|48/240/12|17.537500|14.533333|+3.004167 [+2.208333, +3.808333]|35/5/8|FVDM-Lane/cut_out_rear_gap -2.200000|
|本文错配|本文完整历史|Top20|48/240/12|17.537500|18.204167|-0.666667 [-1.237500, -0.179063]|5/27/16|IDM-MOBIL/cut_out_rear_gap -11.400000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Top20|48/240/12|17.425000|17.312500|+0.112500 [-0.091667, +0.387604]|6/33/9|MC-PPO/cut_out_rear_gap -0.800000|
|flat_uniform_mismatch|full_var_lq_mismatch|Top20|48/240/12|17.425000|17.537500|-0.112500 [-0.229167, -0.008333]|4/35/9|FVDM-Lane/cut_out_rear_gap -1.600000|
|flat_uniform_mismatch|HyperBO 错配|Top20|48/240/12|17.425000|16.608333|+0.816667 [+0.162500, +1.433333]|33/9/6|FVDM-Lane/cut_out_rear_gap -7.800000|
|flat_uniform_mismatch|ATSLG 错配|Top20|48/240/12|17.425000|17.445833|-0.020833 [-0.304167, +0.250000]|10/28/10|PPO/cut_in_onset -4.200000|
|flat_uniform_mismatch|GP50|Top20|48/240/12|17.425000|15.620833|+1.804167 [+1.041667, +2.616667]|33/6/9|PPO/cut_in_onset -5.800000|
|flat_uniform_mismatch|严格无历史|Top20|48/240/12|17.425000|14.533333|+2.891667 [+2.020833, +3.754167]|35/5/8|FVDM-Lane/cut_out_rear_gap -3.800000|
|flat_uniform_mismatch|本文完整历史|Top20|48/240/12|17.425000|18.204167|-0.779167 [-1.375104, -0.287500]|4/28/16|IDM-MOBIL/cut_out_rear_gap -11.800000|
|flat_uniform_mismatch|flat_uniform_full|Top20|48/240/12|17.425000|18.166667|-0.741667 [-1.366667, -0.212396]|8/27/13|IDM-MOBIL/cut_out_rear_gap -11.800000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Top20|48/240/12|17.312500|17.537500|-0.225000 [-0.466771, -0.041667]|7/30/11|Decision-Transformer/cut_out_rear_gap -5.600000|
|online_rank_rss_mismatch|HyperBO 错配|Top20|48/240/12|17.312500|16.608333|+0.704167 [+0.100000, +1.275000]|33/8/7|FVDM-Lane/cut_out_rear_gap -7.200000|
|online_rank_rss_mismatch|ATSLG 错配|Top20|48/240/12|17.312500|17.445833|-0.133333 [-0.487500, +0.220833]|12/26/10|Decision-Transformer/cut_out_rear_gap -6.200000|
|online_rank_rss_mismatch|GP50|Top20|48/240/12|17.312500|15.620833|+1.691667 [+1.037500, +2.441667]|31/6/11|PPO/cut_in_onset -5.000000|
|online_rank_rss_mismatch|严格无历史|Top20|48/240/12|17.312500|14.533333|+2.779167 [+2.025000, +3.504167]|33/8/7|FVDM-Lane/cut_out_rear_gap -3.200000|
|online_rank_rss_mismatch|本文完整历史|Top20|48/240/12|17.312500|18.204167|-0.891667 [-1.554271, -0.316667]|5/29/14|IDM-MOBIL/cut_out_rear_gap -13.200000|
|online_rank_rss_mismatch|online_rank_rss_full|Top20|48/240/12|17.312500|18.200000|-0.887500 [-1.537500, -0.329167]|6/28/14|IDM-MOBIL/cut_out_rear_gap -12.400000|
|HyperBO 错配|HyperBO 完整历史|Top20|48/240/12|16.608333|16.687500|-0.079167 [-0.350000, +0.141667]|17/16/15|PPO/cut_in_onset -4.400000|
|ATSLG 错配|ATSLG 完整历史|Top20|48/240/12|17.445833|17.854167|-0.408333 [-0.783333, -0.025000]|5/30/13|FVDM-Lane/cut_out_rear_gap -5.600000|
|full_var_lq_mismatch|full_var_lq_full|Top20|48/240/12|17.537500|18.204167|-0.666667 [-1.237500, -0.179063]|5/27/16|IDM-MOBIL/cut_out_rear_gap -11.400000|
|本文错配|flat_uniform_mismatch|首次越线步数|48/240/12|72.804167|112.537500|-39.733333 [-50.683542, -28.616562]|47/1/0|Social-DDQN/car_following_braking_onset +0.000000|
|本文错配|online_rank_rss_mismatch|首次越线步数|48/240/12|72.804167|70.575000|+2.229167 [-0.858333, +5.804271]|16/16/16|FVDM-Lane/cut_in_onset +65.400000|
|flat_uniform_mismatch|online_rank_rss_mismatch|首次越线步数|48/240/12|112.537500|70.575000|+41.962500 [+29.975000, +54.212500]|2/2/44|FVDM-Lane/side_encroachment +119.000000|
|本文错配|flat_uniform_mismatch|未越线比例|48/240/12|0.141667|0.400000|-0.258333 [-0.329167, -0.183333]|28/20/0|SAC/cut_in_onset +0.000000|
|本文错配|online_rank_rss_mismatch|未越线比例|48/240/12|0.141667|0.137500|+0.004167 [-0.041667, +0.054167]|5/37/6|DQN/side_encroachment +0.800000|
|flat_uniform_mismatch|online_rank_rss_mismatch|未越线比例|48/240/12|0.400000|0.137500|+0.262500 [+0.200000, +0.320833]|2/21/25|DQN/side_encroachment +1.000000|

## 平台 B

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|本文错配|flat_uniform_mismatch|AURC|26/130/8|0.611094|0.614797|-0.003703 [-0.009016, +0.000104]|10/1/15|PPO-MD/MD-S1 -0.073023|
|本文错配|online_rank_rss_mismatch|AURC|26/130/8|0.611094|0.612073|-0.000978 [-0.002677, +0.000714]|10/1/15|CCPPO/MD-S4 -0.014643|
|本文错配|full_var_lq_mismatch|AURC|26/130/8|0.611094|0.610596|+0.000498 [-0.000373, +0.001849]|11/1/14|CCPPO/MD-S4 -0.004464|
|本文错配|HyperBO 错配|AURC|26/130/8|0.611094|0.485833|+0.125261 [+0.055733, +0.218742]|22/1/3|PPO-MD/MD-S1 -0.143364|
|本文错配|ATSLG 错配|AURC|26/130/8|0.611094|0.582912|+0.028182 [-0.016298, +0.060925]|18/1/7|PPO-MD/MD-S1 -0.316682|
|本文错配|GP50|AURC|26/130/8|0.611094|0.595527|+0.015568 [-0.036991, +0.059323]|16/1/9|PPO-MD/MD-S1 -0.327750|
|本文错配|严格无历史|AURC|26/130/8|0.611094|0.582191|+0.028903 [-0.021532, +0.070127]|19/1/6|PPO-MD/MD-S1 -0.297432|
|本文错配|本文完整历史|AURC|26/130/8|0.611094|0.661862|-0.050768 [-0.091099, -0.019064]|2/1/23|PPO-MD/MD-S1 -0.420182|
|flat_uniform_mismatch|online_rank_rss_mismatch|AURC|26/130/8|0.614797|0.612073|+0.002724 [-0.000845, +0.007988]|17/1/8|CBF-QP/MD-S1 -0.011034|
|flat_uniform_mismatch|full_var_lq_mismatch|AURC|26/130/8|0.614797|0.610596|+0.004201 [+0.000477, +0.009083]|17/1/8|CBF-QP/MD-S1 -0.013410|
|flat_uniform_mismatch|HyperBO 错配|AURC|26/130/8|0.614797|0.485833|+0.128964 [+0.057259, +0.224114]|22/1/3|PPO-MD/MD-S3 -0.141268|
|flat_uniform_mismatch|ATSLG 错配|AURC|26/130/8|0.614797|0.582912|+0.031885 [-0.007723, +0.061591]|19/1/6|PPO-MD/MD-S1 -0.243659|
|flat_uniform_mismatch|GP50|AURC|26/130/8|0.614797|0.595527|+0.019270 [-0.028253, +0.059446]|16/1/9|PPO-MD/MD-S1 -0.254727|
|flat_uniform_mismatch|严格无历史|AURC|26/130/8|0.614797|0.582191|+0.032606 [-0.012492, +0.070087]|18/1/7|PPO-MD/MD-S1 -0.224409|
|flat_uniform_mismatch|本文完整历史|AURC|26/130/8|0.614797|0.661862|-0.047065 [-0.082472, -0.019202]|3/1/22|PPO-MD/MD-S1 -0.347159|
|flat_uniform_mismatch|flat_uniform_full|AURC|26/130/8|0.614797|0.661048|-0.046250 [-0.080891, -0.018871]|2/1/23|PPO-MD/MD-S1 -0.342977|
|online_rank_rss_mismatch|full_var_lq_mismatch|AURC|26/130/8|0.612073|0.610596|+0.001476 [-0.000239, +0.003180]|16/1/9|COptiDICE/MD-S1 -0.011838|
|online_rank_rss_mismatch|HyperBO 错配|AURC|26/130/8|0.612073|0.485833|+0.126239 [+0.055592, +0.221063]|22/1/3|PPO-MD/MD-S3 -0.143659|
|online_rank_rss_mismatch|ATSLG 错配|AURC|26/130/8|0.612073|0.582912|+0.029161 [-0.015288, +0.061973]|18/1/7|PPO-MD/MD-S1 -0.312909|
|online_rank_rss_mismatch|GP50|AURC|26/130/8|0.612073|0.595527|+0.016546 [-0.035479, +0.059628]|15/1/10|PPO-MD/MD-S1 -0.323977|
|online_rank_rss_mismatch|严格无历史|AURC|26/130/8|0.612073|0.582191|+0.029882 [-0.020309, +0.070263]|16/1/9|PPO-MD/MD-S1 -0.293659|
|online_rank_rss_mismatch|本文完整历史|AURC|26/130/8|0.612073|0.661862|-0.049790 [-0.089611, -0.019100]|2/1/23|PPO-MD/MD-S1 -0.416409|
|online_rank_rss_mismatch|online_rank_rss_full|AURC|26/130/8|0.612073|0.663866|-0.051793 [-0.092821, -0.019939]|2/1/23|PPO-MD/MD-S1 -0.430909|
|HyperBO 错配|HyperBO 完整历史|AURC|26/130/8|0.485833|0.627110|-0.141276 [-0.263899, -0.035249]|5/1/20|CL-PPO/MD-S4 -0.571712|
|ATSLG 错配|ATSLG 完整历史|AURC|26/130/8|0.582912|0.606226|-0.023314 [-0.039043, -0.010150]|6/2/18|CL-PPO/MD-S2 -0.116875|
|full_var_lq_mismatch|full_var_lq_full|AURC|26/130/8|0.610596|0.661396|-0.050800 [-0.091238, -0.019044]|3/1/22|PPO-MD/MD-S1 -0.425568|
|本文错配|flat_uniform_mismatch|Oracle 归一化效率|26/130/8|0.725240|0.729245|-0.004005 [-0.009733, +0.000221]|10/1/15|PPO-MD/MD-S1 -0.078318|
|本文错配|online_rank_rss_mismatch|Oracle 归一化效率|26/130/8|0.725240|0.726077|-0.000837 [-0.002863, +0.001351]|10/1/15|CCPPO/MD-S4 -0.015164|
|本文错配|full_var_lq_mismatch|Oracle 归一化效率|26/130/8|0.725240|0.724642|+0.000598 [-0.000339, +0.002047]|11/1/14|CBF-QP/MD-S4 -0.004820|
|本文错配|HyperBO 错配|Oracle 归一化效率|26/130/8|0.725240|0.581680|+0.143560 [+0.068401, +0.241070]|22/1/3|PPO-MD/MD-S3 -0.157806|
|本文错配|ATSLG 错配|Oracle 归一化效率|26/130/8|0.725240|0.691107|+0.034133 [-0.015097, +0.069776]|18/1/7|PPO-MD/MD-S1 -0.339647|
|本文错配|GP50|Oracle 归一化效率|26/130/8|0.725240|0.704337|+0.020903 [-0.038370, +0.069822]|16/1/9|PPO-MD/MD-S1 -0.351517|
|本文错配|严格无历史|Oracle 归一化效率|26/130/8|0.725240|0.688252|+0.036988 [-0.019940, +0.083696]|19/1/6|PPO-MD/MD-S1 -0.319001|
|本文错配|本文完整历史|Oracle 归一化效率|26/130/8|0.725240|0.784039|-0.058799 [-0.102144, -0.023635]|2/1/23|PPO-MD/MD-S1 -0.450652|
|flat_uniform_mismatch|online_rank_rss_mismatch|Oracle 归一化效率|26/130/8|0.729245|0.726077|+0.003167 [-0.000859, +0.008895]|17/1/8|CBF-QP/MD-S1 -0.012848|
|flat_uniform_mismatch|full_var_lq_mismatch|Oracle 归一化效率|26/130/8|0.729245|0.724642|+0.004602 [+0.000446, +0.009949]|17/1/8|CBF-QP/MD-S1 -0.015615|
|flat_uniform_mismatch|HyperBO 错配|Oracle 归一化效率|26/130/8|0.729245|0.581680|+0.147565 [+0.069795, +0.246580]|22/1/3|PPO-MD/MD-S3 -0.158110|
|flat_uniform_mismatch|ATSLG 错配|Oracle 归一化效率|26/130/8|0.729245|0.691107|+0.038138 [-0.005571, +0.070484]|19/1/6|PPO-MD/MD-S1 -0.261328|
|flat_uniform_mismatch|GP50|Oracle 归一化效率|26/130/8|0.729245|0.704337|+0.024908 [-0.028592, +0.069998]|16/1/9|PPO-MD/MD-S1 -0.273199|
|flat_uniform_mismatch|严格无历史|Oracle 归一化效率|26/130/8|0.729245|0.688252|+0.040992 [-0.009891, +0.083588]|18/1/7|PPO-MD/MD-S1 -0.240683|
|flat_uniform_mismatch|本文完整历史|Oracle 归一化效率|26/130/8|0.729245|0.784039|-0.054794 [-0.092758, -0.023426]|3/1/22|PPO-MD/MD-S1 -0.372334|
|flat_uniform_mismatch|flat_uniform_full|Oracle 归一化效率|26/130/8|0.729245|0.783408|-0.054163 [-0.091333, -0.023797]|2/1/23|PPO-MD/MD-S1 -0.367849|
|online_rank_rss_mismatch|full_var_lq_mismatch|Oracle 归一化效率|26/130/8|0.726077|0.724642|+0.001435 [-0.000724, +0.003409]|16/1/9|COptiDICE/MD-S1 -0.020094|
|online_rank_rss_mismatch|HyperBO 错配|Oracle 归一化效率|26/130/8|0.726077|0.581680|+0.144397 [+0.067911, +0.242948]|22/1/3|PPO-MD/MD-S3 -0.160787|
|online_rank_rss_mismatch|ATSLG 错配|Oracle 归一化效率|26/130/8|0.726077|0.691107|+0.034970 [-0.014369, +0.071186]|18/1/7|PPO-MD/MD-S1 -0.335600|
|online_rank_rss_mismatch|GP50|Oracle 归一化效率|26/130/8|0.726077|0.704337|+0.021740 [-0.036824, +0.069906]|15/1/10|PPO-MD/MD-S1 -0.347471|
|online_rank_rss_mismatch|严格无历史|Oracle 归一化效率|26/130/8|0.726077|0.688252|+0.037825 [-0.018775, +0.083737]|16/1/9|PPO-MD/MD-S1 -0.314954|
|online_rank_rss_mismatch|本文完整历史|Oracle 归一化效率|26/130/8|0.726077|0.784039|-0.057962 [-0.100996, -0.023663]|2/1/23|PPO-MD/MD-S1 -0.446606|
|online_rank_rss_mismatch|online_rank_rss_full|Oracle 归一化效率|26/130/8|0.726077|0.786328|-0.060251 [-0.104630, -0.024887]|2/1/23|PPO-MD/MD-S1 -0.462157|
|HyperBO 错配|HyperBO 完整历史|Oracle 归一化效率|26/130/8|0.581680|0.744641|-0.162961 [-0.293914, -0.046191]|5/1/20|CL-PPO/MD-S4 -0.598124|
|ATSLG 错配|ATSLG 完整历史|Oracle 归一化效率|26/130/8|0.691107|0.717763|-0.026656 [-0.044187, -0.011998]|6/2/18|CL-PPO/MD-S2 -0.128771|
|full_var_lq_mismatch|full_var_lq_full|Oracle 归一化效率|26/130/8|0.724642|0.783337|-0.058695 [-0.102455, -0.023715]|3/1/22|PPO-MD/MD-S1 -0.456429|
|本文错配|flat_uniform_mismatch|R(100)|26/130/8|0.688003|0.692939|-0.004935 [-0.014529, +0.003519]|7/7/12|PPO-MD/MD-S1 -0.101818|
|本文错配|online_rank_rss_mismatch|R(100)|26/130/8|0.688003|0.689977|-0.001974 [-0.008460, +0.002730]|6/8/12|CCPPO/MD-S2 -0.036000|
|本文错配|full_var_lq_mismatch|R(100)|26/130/8|0.688003|0.686831|+0.001172 [-0.000817, +0.003107]|8/12/6|CCPPO/MD-S3 -0.006667|
|本文错配|HyperBO 错配|R(100)|26/130/8|0.688003|0.536542|+0.151461 [+0.051943, +0.286961]|20/1/5|PPO-MD/MD-S1 -0.247273|
|本文错配|ATSLG 错配|R(100)|26/130/8|0.688003|0.656715|+0.031289 [-0.035126, +0.075398]|17/2/7|PPO-MD/MD-S1 -0.527273|
|本文错配|GP50|R(100)|26/130/8|0.688003|0.656600|+0.031403 [-0.038336, +0.084541]|13/3/10|PPO-MD/MD-S1 -0.512727|
|本文错配|严格无历史|R(100)|26/130/8|0.688003|0.639868|+0.048135 [-0.024244, +0.101194]|17/4/5|PPO-MD/MD-S1 -0.472727|
|本文错配|本文完整历史|R(100)|26/130/8|0.688003|0.752602|-0.064599 [-0.129021, -0.013642]|5/4/17|PPO-MD/MD-S1 -0.665455|
|flat_uniform_mismatch|online_rank_rss_mismatch|R(100)|26/130/8|0.692939|0.689977|+0.002962 [-0.003409, +0.011717]|10/7/9|CCPPO/MD-S2 -0.016000|
|flat_uniform_mismatch|full_var_lq_mismatch|R(100)|26/130/8|0.692939|0.686831|+0.006107 [-0.001318, +0.015186]|11/8/7|CBF-QP/MD-S1 -0.012346|
|flat_uniform_mismatch|HyperBO 错配|R(100)|26/130/8|0.692939|0.536542|+0.156397 [+0.052609, +0.290657]|20/1/5|PPO-MD/MD-S3 -0.214493|
|flat_uniform_mismatch|ATSLG 错配|R(100)|26/130/8|0.692939|0.656715|+0.036224 [-0.023912, +0.076891]|16/2/8|PPO-MD/MD-S1 -0.425455|
|flat_uniform_mismatch|GP50|R(100)|26/130/8|0.692939|0.656600|+0.036338 [-0.025603, +0.085320]|14/4/8|PPO-MD/MD-S1 -0.410909|
|flat_uniform_mismatch|严格无历史|R(100)|26/130/8|0.692939|0.639868|+0.053070 [-0.012482, +0.102854]|19/3/4|PPO-MD/MD-S1 -0.370909|
|flat_uniform_mismatch|本文完整历史|R(100)|26/130/8|0.692939|0.752602|-0.059663 [-0.117255, -0.014034]|6/3/17|PPO-MD/MD-S1 -0.563636|
|flat_uniform_mismatch|flat_uniform_full|R(100)|26/130/8|0.692939|0.752171|-0.059232 [-0.112954, -0.015181]|4/4/18|PPO-MD/MD-S1 -0.530909|
|online_rank_rss_mismatch|full_var_lq_mismatch|R(100)|26/130/8|0.689977|0.686831|+0.003145 [-0.000580, +0.008034]|12/9/5|COptiDICE/MD-S1 -0.012941|
|online_rank_rss_mismatch|HyperBO 错配|R(100)|26/130/8|0.689977|0.536542|+0.153435 [+0.052549, +0.286332]|20/1/5|PPO-MD/MD-S1 -0.247273|
|online_rank_rss_mismatch|ATSLG 错配|R(100)|26/130/8|0.689977|0.656715|+0.033262 [-0.035224, +0.078674]|17/3/6|PPO-MD/MD-S1 -0.527273|
|online_rank_rss_mismatch|GP50|R(100)|26/130/8|0.689977|0.656600|+0.033376 [-0.037117, +0.086975]|14/4/8|PPO-MD/MD-S1 -0.512727|
|online_rank_rss_mismatch|严格无历史|R(100)|26/130/8|0.689977|0.639868|+0.050109 [-0.023621, +0.104851]|18/3/5|PPO-MD/MD-S1 -0.472727|
|online_rank_rss_mismatch|本文完整历史|R(100)|26/130/8|0.689977|0.752602|-0.062625 [-0.128203, -0.011433]|5/4/17|PPO-MD/MD-S1 -0.665455|
|online_rank_rss_mismatch|online_rank_rss_full|R(100)|26/130/8|0.689977|0.753010|-0.063033 [-0.126217, -0.013645]|6/3/17|PPO-MD/MD-S1 -0.661818|
|HyperBO 错配|HyperBO 完整历史|R(100)|26/130/8|0.536542|0.709940|-0.173398 [-0.342781, -0.024348]|4/2/20|CL-PPO/MD-S4 -0.760870|
|ATSLG 错配|ATSLG 完整历史|R(100)|26/130/8|0.656715|0.675816|-0.019101 [-0.038086, -0.000589]|9/3/14|CCPPO/MD-S2 -0.212000|
|full_var_lq_mismatch|full_var_lq_full|R(100)|26/130/8|0.686831|0.750177|-0.063345 [-0.127479, -0.013633]|7/3/16|PPO-MD/MD-S1 -0.654545|
|本文错配|flat_uniform_mismatch|R_UU(100)|26/130/8|0.683799|0.689259|-0.005460 [-0.016300, +0.004133]|9/6/11|PPO-MD/MD-S1 -0.123077|
|本文错配|online_rank_rss_mismatch|R_UU(100)|26/130/8|0.683799|0.688176|-0.004377 [-0.012109, +0.001484]|7/8/11|CCPPO/MD-S1 -0.040909|
|本文错配|full_var_lq_mismatch|R_UU(100)|26/130/8|0.683799|0.683027|+0.000772 [-0.001504, +0.003163]|8/11/7|CBF-QP/MD-S1 -0.008163|
|本文错配|HyperBO 错配|R_UU(100)|26/130/8|0.683799|0.535494|+0.148306 [+0.048161, +0.283648]|17/1/8|PPO-MD/MD-S1 -0.223077|
|本文错配|ATSLG 错配|R_UU(100)|26/130/8|0.683799|0.661701|+0.022098 [-0.044632, +0.068900]|16/1/9|PPO-MD/MD-S1 -0.576923|
|本文错配|GP50|R_UU(100)|26/130/8|0.683799|0.649629|+0.034171 [-0.039514, +0.087694]|15/2/9|PPO-MD/MD-S1 -0.561538|
|本文错配|严格无历史|R_UU(100)|26/130/8|0.683799|0.626518|+0.057281 [-0.018765, +0.112033]|18/3/5|PPO-MD/MD-S1 -0.507692|
|本文错配|本文完整历史|R_UU(100)|26/130/8|0.683799|0.745076|-0.061277 [-0.126809, -0.009852]|6/4/16|PPO-MD/MD-S1 -0.661538|
|flat_uniform_mismatch|online_rank_rss_mismatch|R_UU(100)|26/130/8|0.689259|0.688176|+0.001083 [-0.005731, +0.011466]|7/7/12|Frenet-Lattice/MD-S2 -0.021429|
|flat_uniform_mismatch|full_var_lq_mismatch|R_UU(100)|26/130/8|0.689259|0.683027|+0.006232 [-0.004206, +0.017877]|12/5/9|CL-PPO/MD-S2 -0.033333|
|flat_uniform_mismatch|HyperBO 错配|R_UU(100)|26/130/8|0.689259|0.535494|+0.153766 [+0.050578, +0.286135]|18/0/8|PPO-MD/MD-S3 -0.206061|
|flat_uniform_mismatch|ATSLG 错配|R_UU(100)|26/130/8|0.689259|0.661701|+0.027559 [-0.031532, +0.068387]|16/1/9|PPO-MD/MD-S1 -0.453846|
|flat_uniform_mismatch|GP50|R_UU(100)|26/130/8|0.689259|0.649629|+0.039631 [-0.026403, +0.088465]|15/4/7|PPO-MD/MD-S1 -0.438462|
|flat_uniform_mismatch|严格无历史|R_UU(100)|26/130/8|0.689259|0.626518|+0.062741 [-0.007006, +0.113144]|18/2/6|PPO-MD/MD-S1 -0.384615|
|flat_uniform_mismatch|本文完整历史|R_UU(100)|26/130/8|0.689259|0.745076|-0.055817 [-0.114886, -0.009161]|7/4/15|PPO-MD/MD-S1 -0.538462|
|flat_uniform_mismatch|flat_uniform_full|R_UU(100)|26/130/8|0.689259|0.743363|-0.054104 [-0.106300, -0.010526]|7/3/16|PPO-MD/MD-S1 -0.461538|
|online_rank_rss_mismatch|full_var_lq_mismatch|R_UU(100)|26/130/8|0.688176|0.683027|+0.005149 [-0.001114, +0.012683]|10/10/6|CL-PPO/MD-S2 -0.014286|
|online_rank_rss_mismatch|HyperBO 错配|R_UU(100)|26/130/8|0.688176|0.535494|+0.152682 [+0.050280, +0.286747]|17/0/9|PPO-MD/MD-S3 -0.224242|
|online_rank_rss_mismatch|ATSLG 错配|R_UU(100)|26/130/8|0.688176|0.661701|+0.026475 [-0.042226, +0.072992]|16/1/9|PPO-MD/MD-S1 -0.576923|
|online_rank_rss_mismatch|GP50|R_UU(100)|26/130/8|0.688176|0.649629|+0.038547 [-0.036957, +0.092541]|17/2/7|PPO-MD/MD-S1 -0.561538|
|online_rank_rss_mismatch|严格无历史|R_UU(100)|26/130/8|0.688176|0.626518|+0.061658 [-0.017810, +0.117391]|18/4/4|PPO-MD/MD-S1 -0.507692|
|online_rank_rss_mismatch|本文完整历史|R_UU(100)|26/130/8|0.688176|0.745076|-0.056900 [-0.125646, -0.005330]|7/4/15|PPO-MD/MD-S1 -0.661538|
|online_rank_rss_mismatch|online_rank_rss_full|R_UU(100)|26/130/8|0.688176|0.748087|-0.059911 [-0.122993, -0.012186]|8/2/16|PPO-MD/MD-S1 -0.623077|
|HyperBO 错配|HyperBO 完整历史|R_UU(100)|26/130/8|0.535494|0.705577|-0.170084 [-0.343847, -0.019019]|8/0/18|CL-PPO/MD-S4 -0.750000|
|ATSLG 错配|ATSLG 完整历史|R_UU(100)|26/130/8|0.661701|0.674374|-0.012673 [-0.034016, +0.006925]|14/2/10|CCPPO/MD-S2 -0.154286|
|full_var_lq_mismatch|full_var_lq_full|R_UU(100)|26/130/8|0.683027|0.744124|-0.061097 [-0.123714, -0.012407]|5/4/17|PPO-MD/MD-S1 -0.615385|
|本文错配|flat_uniform_mismatch|Cluster Recall@100|26/130/8|0.792393|0.785915|+0.006477 [-0.008902, +0.021477]|5/19/2|PPO-MD/MD-S1 -0.133333|
|本文错配|online_rank_rss_mismatch|Cluster Recall@100|26/130/8|0.792393|0.793429|-0.001036 [-0.010897, +0.008403]|3/18/5|IDM-MD/MD-S4 -0.055556|
|本文错配|full_var_lq_mismatch|Cluster Recall@100|26/130/8|0.792393|0.789201|+0.003191 [-0.003409, +0.010900]|3/22/1|Macro-DQN/MD-S2 -0.054545|
|本文错配|HyperBO 错配|Cluster Recall@100|26/130/8|0.792393|0.712916|+0.079477 [-0.033312, +0.235043]|13/4/9|CBF-QP/MD-S3 -0.285714|
|本文错配|ATSLG 错配|Cluster Recall@100|26/130/8|0.792393|0.729469|+0.062924 [+0.011784, +0.098781]|13/7/6|PPO-MD/MD-S1 -0.300000|
|本文错配|GP50|Cluster Recall@100|26/130/8|0.792393|0.686658|+0.105734 [+0.033803, +0.170088]|16/6/4|PPO-MD/MD-S1 -0.333333|
|本文错配|严格无历史|Cluster Recall@100|26/130/8|0.792393|0.665691|+0.126701 [+0.041123, +0.202042]|17/5/4|PPO-MD/MD-S1 -0.333333|
|本文错配|本文完整历史|Cluster Recall@100|26/130/8|0.792393|0.840384|-0.047991 [-0.104939, -0.002324]|6/7/13|PPO-MD/MD-S1 -0.500000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Cluster Recall@100|26/130/8|0.785915|0.793429|-0.007514 [-0.021327, +0.008042]|2/16/8|CCPPO/MD-S2 -0.080000|
|flat_uniform_mismatch|full_var_lq_mismatch|Cluster Recall@100|26/130/8|0.785915|0.789201|-0.003286 [-0.016780, +0.011155]|2/19/5|CL-PPO/MD-S2 -0.072727|
|flat_uniform_mismatch|HyperBO 错配|Cluster Recall@100|26/130/8|0.785915|0.712916|+0.073000 [-0.030651, +0.219824]|13/4/9|CBF-QP/MD-S3 -0.285714|
|flat_uniform_mismatch|ATSLG 错配|Cluster Recall@100|26/130/8|0.785915|0.729469|+0.056447 [+0.014157, +0.092761]|13/5/8|CBF-QP/MD-S3 -0.285714|
|flat_uniform_mismatch|GP50|Cluster Recall@100|26/130/8|0.785915|0.686658|+0.099257 [+0.032301, +0.164121]|15/6/5|PPO-MD/MD-S1 -0.200000|
|flat_uniform_mismatch|严格无历史|Cluster Recall@100|26/130/8|0.785915|0.665691|+0.120224 [+0.041165, +0.194506]|15/7/4|COptiDICE/MD-S2 -0.200000|
|flat_uniform_mismatch|本文完整历史|Cluster Recall@100|26/130/8|0.785915|0.840384|-0.054468 [-0.103220, -0.010181]|5/8/13|PPO-MD/MD-S1 -0.366667|
|flat_uniform_mismatch|flat_uniform_full|Cluster Recall@100|26/130/8|0.785915|0.852223|-0.066307 [-0.113358, -0.018685]|4/7/15|PPO-MD/MD-S1 -0.366667|
|online_rank_rss_mismatch|full_var_lq_mismatch|Cluster Recall@100|26/130/8|0.793429|0.789201|+0.004228 [-0.001693, +0.012197]|4/19/3|CCPPO/MD-S1 -0.050000|
|online_rank_rss_mismatch|HyperBO 错配|Cluster Recall@100|26/130/8|0.793429|0.712916|+0.080513 [-0.025836, +0.232155]|13/4/9|CBF-QP/MD-S3 -0.285714|
|online_rank_rss_mismatch|ATSLG 错配|Cluster Recall@100|26/130/8|0.793429|0.729469|+0.063960 [+0.011272, +0.103589]|14/6/6|PPO-MD/MD-S1 -0.300000|
|online_rank_rss_mismatch|GP50|Cluster Recall@100|26/130/8|0.793429|0.686658|+0.106771 [+0.033394, +0.174714]|18/5/3|PPO-MD/MD-S1 -0.333333|
|online_rank_rss_mismatch|严格无历史|Cluster Recall@100|26/130/8|0.793429|0.665691|+0.127738 [+0.041265, +0.205349]|18/4/4|PPO-MD/MD-S1 -0.333333|
|online_rank_rss_mismatch|本文完整历史|Cluster Recall@100|26/130/8|0.793429|0.840384|-0.046955 [-0.104256, -0.002324]|6/7/13|PPO-MD/MD-S1 -0.500000|
|online_rank_rss_mismatch|online_rank_rss_full|Cluster Recall@100|26/130/8|0.793429|0.854215|-0.060786 [-0.110490, -0.013457]|5/8/13|PPO-MD/MD-S1 -0.500000|
|HyperBO 错配|HyperBO 完整历史|Cluster Recall@100|26/130/8|0.712916|0.849028|-0.136112 [-0.310983, +0.016225]|9/3/14|CL-PPO/MD-S2 -0.727273|
|ATSLG 错配|ATSLG 完整历史|Cluster Recall@100|26/130/8|0.729469|0.748561|-0.019092 [-0.058527, +0.020084]|6/9/11|COptiDICE/MD-S2 -0.457143|
|full_var_lq_mismatch|full_var_lq_full|Cluster Recall@100|26/130/8|0.789201|0.841604|-0.052403 [-0.107278, -0.009563]|6/8/12|PPO-MD/MD-S1 -0.500000|
|本文错配|flat_uniform_mismatch|NLL|26/130/8|0.191666|0.190056|+0.001610 [+0.000681, +0.002459]|8/0/18|PPO-MD/MD-S4 +0.008457|
|本文错配|online_rank_rss_mismatch|NLL|26/130/8|0.191666|0.187669|+0.003998 [+0.002255, +0.005745]|3/0/23|CBF-QP/MD-S3 +0.015403|
|本文错配|full_var_lq_mismatch|NLL|26/130/8|0.191666|0.191666|+0.000000 [+0.000000, +0.000000]|0/26/0|CBF-QP/MD-S1 +0.000000|
|本文错配|HyperBO 错配|NLL|26/130/8|0.191666|0.410968|-0.219302 [-0.404686, -0.058746]|20/0/6|CBF-QP/MD-S1 +0.038689|
|本文错配|ATSLG 错配|NLL|26/130/8|0.191666|0.187353|+0.004314 [-0.005169, +0.013599]|10/0/16|COptiDICE/MD-S4 +0.074086|
|本文错配|GP50|NLL|26/130/8|0.191666|0.198772|-0.007106 [-0.054607, +0.032887]|15/0/11|COptiDICE/MD-S4 +0.102677|
|本文错配|严格无历史|NLL|26/130/8|0.191666|0.282858|-0.091191 [-0.133962, -0.053924]|21/0/5|Macro-DQN/MD-S4 +0.022896|
|本文错配|本文完整历史|NLL|26/130/8|0.191666|0.133465|+0.058201 [+0.021412, +0.093969]|4/0/22|COptiDICE/MD-S4 +0.215116|
|flat_uniform_mismatch|online_rank_rss_mismatch|NLL|26/130/8|0.190056|0.187669|+0.002388 [+0.000599, +0.004056]|8/0/18|COptiDICE/MD-S1 +0.012379|
|flat_uniform_mismatch|full_var_lq_mismatch|NLL|26/130/8|0.190056|0.191666|-0.001610 [-0.002459, -0.000681]|18/0/8|CCPPO/MD-S1 +0.006010|
|flat_uniform_mismatch|HyperBO 错配|NLL|26/130/8|0.190056|0.410968|-0.220912 [-0.405725, -0.061205]|20/0/6|CBF-QP/MD-S1 +0.038133|
|flat_uniform_mismatch|ATSLG 错配|NLL|26/130/8|0.190056|0.187353|+0.002703 [-0.006976, +0.012163]|10/0/16|COptiDICE/MD-S4 +0.067043|
|flat_uniform_mismatch|GP50|NLL|26/130/8|0.190056|0.198772|-0.008716 [-0.056168, +0.031312]|15/0/11|COptiDICE/MD-S4 +0.095634|
|flat_uniform_mismatch|严格无历史|NLL|26/130/8|0.190056|0.282858|-0.092802 [-0.135686, -0.055525]|21/0/5|Macro-DQN/MD-S4 +0.015181|
|flat_uniform_mismatch|本文完整历史|NLL|26/130/8|0.190056|0.133465|+0.056591 [+0.019583, +0.092365]|7/0/19|COptiDICE/MD-S4 +0.208073|
|flat_uniform_mismatch|flat_uniform_full|NLL|26/130/8|0.190056|0.129753|+0.060303 [+0.023275, +0.096060]|4/0/22|COptiDICE/MD-S4 +0.210695|
|online_rank_rss_mismatch|full_var_lq_mismatch|NLL|26/130/8|0.187669|0.191666|-0.003998 [-0.005745, -0.002255]|23/0/3|Macro-DQN/MD-S4 +0.005859|
|online_rank_rss_mismatch|HyperBO 错配|NLL|26/130/8|0.187669|0.410968|-0.223300 [-0.408426, -0.063714]|20/0/6|CBF-QP/MD-S1 +0.030964|
|online_rank_rss_mismatch|ATSLG 错配|NLL|26/130/8|0.187669|0.187353|+0.000316 [-0.009957, +0.009876]|10/0/16|Macro-DQN/MD-S4 +0.073534|
|online_rank_rss_mismatch|GP50|NLL|26/130/8|0.187669|0.198772|-0.011103 [-0.058956, +0.029219]|15/0/11|COptiDICE/MD-S4 +0.100876|
|online_rank_rss_mismatch|严格无历史|NLL|26/130/8|0.187669|0.282858|-0.095189 [-0.137927, -0.057758]|21/0/5|Macro-DQN/MD-S4 +0.028754|
|online_rank_rss_mismatch|本文完整历史|NLL|26/130/8|0.187669|0.133465|+0.054203 [+0.017242, +0.089828]|6/0/20|COptiDICE/MD-S4 +0.213315|
|online_rank_rss_mismatch|online_rank_rss_full|NLL|26/130/8|0.187669|0.128818|+0.058851 [+0.022401, +0.094004]|5/0/21|COptiDICE/MD-S4 +0.213850|
|HyperBO 错配|HyperBO 完整历史|NLL|26/130/8|0.410968|0.181152|+0.229816 [+0.054079, +0.414820]|6/0/20|COptiDICE/MD-S1 +1.645283|
|ATSLG 错配|ATSLG 完整历史|NLL|26/130/8|0.187353|0.157614|+0.029739 [-0.002644, +0.059523]|6/0/20|COptiDICE/MD-S2 +0.146994|
|full_var_lq_mismatch|full_var_lq_full|NLL|26/130/8|0.191666|0.133465|+0.058201 [+0.021412, +0.093969]|4/0/22|COptiDICE/MD-S4 +0.215116|
|本文错配|flat_uniform_mismatch|Brier|26/130/8|0.050759|0.049939|+0.000820 [+0.000301, +0.001387]|9/0/17|COptiDICE/MD-S2 +0.003342|
|本文错配|online_rank_rss_mismatch|Brier|26/130/8|0.050759|0.049324|+0.001435 [+0.000792, +0.001966]|4/0/22|PPO-MD/MD-S2 +0.004622|
|本文错配|full_var_lq_mismatch|Brier|26/130/8|0.050759|0.050759|+0.000000 [+0.000000, +0.000000]|0/26/0|CBF-QP/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Brier|26/130/8|0.050759|0.060616|-0.009858 [-0.015295, -0.004422]|21/0/5|CBF-QP/MD-S1 +0.006448|
|本文错配|ATSLG 错配|Brier|26/130/8|0.050759|0.052637|-0.001878 [-0.004567, +0.000674]|14/0/12|COptiDICE/MD-S4 +0.013802|
|本文错配|GP50|Brier|26/130/8|0.050759|0.051600|-0.000841 [-0.013700, +0.009405]|14/0/12|COptiDICE/MD-S4 +0.027643|
|本文错配|严格无历史|Brier|26/130/8|0.050759|0.072058|-0.021299 [-0.033631, -0.011746]|21/0/5|PPO-MD/MD-S4 +0.006725|
|本文错配|本文完整历史|Brier|26/130/8|0.050759|0.036184|+0.014575 [+0.005359, +0.024181]|7/0/19|COptiDICE/MD-S4 +0.063404|
|flat_uniform_mismatch|online_rank_rss_mismatch|Brier|26/130/8|0.049939|0.049324|+0.000615 [+0.000007, +0.001259]|10/0/16|CBF-QP/MD-S3 +0.004104|
|flat_uniform_mismatch|full_var_lq_mismatch|Brier|26/130/8|0.049939|0.050759|-0.000820 [-0.001387, -0.000301]|17/0/9|COptiDICE/MD-S1 +0.001320|
|flat_uniform_mismatch|HyperBO 错配|Brier|26/130/8|0.049939|0.060616|-0.010678 [-0.016465, -0.004753]|21/0/5|CBF-QP/MD-S1 +0.007728|
|flat_uniform_mismatch|ATSLG 错配|Brier|26/130/8|0.049939|0.052637|-0.002698 [-0.005022, -0.000405]|13/0/13|PPO-MD/MD-S3 +0.012974|
|flat_uniform_mismatch|GP50|Brier|26/130/8|0.049939|0.051600|-0.001662 [-0.014228, +0.008124]|14/0/12|COptiDICE/MD-S4 +0.025431|
|flat_uniform_mismatch|严格无历史|Brier|26/130/8|0.049939|0.072058|-0.022119 [-0.034117, -0.013043]|21/0/5|PPO-MD/MD-S4 +0.004080|
|flat_uniform_mismatch|本文完整历史|Brier|26/130/8|0.049939|0.036184|+0.013755 [+0.004873, +0.023139]|7/0/19|COptiDICE/MD-S4 +0.061192|
|flat_uniform_mismatch|flat_uniform_full|Brier|26/130/8|0.049939|0.035963|+0.013976 [+0.005155, +0.023435]|6/0/20|COptiDICE/MD-S4 +0.061663|
|online_rank_rss_mismatch|full_var_lq_mismatch|Brier|26/130/8|0.049324|0.050759|-0.001435 [-0.001966, -0.000792]|22/0/4|Macro-DQN/MD-S4 +0.001519|
|online_rank_rss_mismatch|HyperBO 错配|Brier|26/130/8|0.049324|0.060616|-0.011292 [-0.016974, -0.005631]|21/0/5|CCPPO/MD-S3 +0.004805|
|online_rank_rss_mismatch|ATSLG 错配|Brier|26/130/8|0.049324|0.052637|-0.003313 [-0.006076, -0.000726]|14/0/12|COptiDICE/MD-S4 +0.013091|
|online_rank_rss_mismatch|GP50|Brier|26/130/8|0.049324|0.051600|-0.002276 [-0.015162, +0.007818]|13/0/13|COptiDICE/MD-S4 +0.026932|
|online_rank_rss_mismatch|严格无历史|Brier|26/130/8|0.049324|0.072058|-0.022733 [-0.035065, -0.013138]|21/0/5|Macro-DQN/MD-S4 +0.007177|
|online_rank_rss_mismatch|本文完整历史|Brier|26/130/8|0.049324|0.036184|+0.013140 [+0.003993, +0.022602]|6/0/20|COptiDICE/MD-S4 +0.062693|
|online_rank_rss_mismatch|online_rank_rss_full|Brier|26/130/8|0.049324|0.035204|+0.014120 [+0.005175, +0.023413]|6/0/20|COptiDICE/MD-S4 +0.062732|
|HyperBO 错配|HyperBO 完整历史|Brier|26/130/8|0.060616|0.040960|+0.019656 [+0.003782, +0.035109]|6/0/20|COptiDICE/MD-S4 +0.073953|
|ATSLG 错配|ATSLG 完整历史|Brier|26/130/8|0.052637|0.042679|+0.009958 [+0.002166, +0.017574]|7/0/19|COptiDICE/MD-S2 +0.050970|
|full_var_lq_mismatch|full_var_lq_full|Brier|26/130/8|0.050759|0.036184|+0.014575 [+0.005359, +0.024181]|7/0/19|COptiDICE/MD-S4 +0.063404|
|本文错配|flat_uniform_mismatch|Top20|26/130/8|9.175000|9.806250|-0.631250 [-1.143750, -0.125000]|6/5/15|COptiDICE/MD-S2 -4.600000|
|本文错配|online_rank_rss_mismatch|Top20|26/130/8|9.175000|9.743750|-0.568750 [-0.856250, -0.268750]|7/5/14|COptiDICE/MD-S2 -4.200000|
|本文错配|full_var_lq_mismatch|Top20|26/130/8|9.175000|9.175000|+0.000000 [+0.000000, +0.000000]|0/26/0|CBF-QP/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Top20|26/130/8|9.175000|9.318750|-0.143750 [-1.175000, +0.850000]|13/1/12|PPO-MD/MD-S3 -7.800000|
|本文错配|ATSLG 错配|Top20|26/130/8|9.175000|8.068750|+1.106250 [-0.275156, +2.606250]|14/2/10|PPO-MD/MD-S3 -5.800000|
|本文错配|GP50|Top20|26/130/8|9.175000|12.150000|-2.975000 [-6.487500, +0.418906]|8/2/16|PPO-MD/MD-S2 -14.000000|
|本文错配|严格无历史|Top20|26/130/8|9.175000|11.843750|-2.668750 [-6.325313, +0.781250]|8/1/17|PPO-MD/MD-S2 -14.800000|
|本文错配|本文完整历史|Top20|26/130/8|9.175000|13.325000|-4.150000 [-7.112656, -1.543750]|7/2/17|PPO-MD/MD-S2 -13.800000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Top20|26/130/8|9.806250|9.743750|+0.062500 [-0.325000, +0.412500]|12/5/9|CBF-QP/MD-S3 -3.200000|
|flat_uniform_mismatch|full_var_lq_mismatch|Top20|26/130/8|9.806250|9.175000|+0.631250 [+0.125000, +1.143750]|15/5/6|CBF-QP/MD-S1 -0.800000|
|flat_uniform_mismatch|HyperBO 错配|Top20|26/130/8|9.806250|9.318750|+0.487500 [-0.375000, +1.325000]|13/2/11|CBF-QP/MD-S1 -6.600000|
|flat_uniform_mismatch|ATSLG 错配|Top20|26/130/8|9.806250|8.068750|+1.737500 [+0.768594, +2.775000]|17/1/8|COptiDICE/MD-S3 -4.600000|
|flat_uniform_mismatch|GP50|Top20|26/130/8|9.806250|12.150000|-2.343750 [-5.387500, +0.600000]|8/1/17|PPO-MD/MD-S2 -12.000000|
|flat_uniform_mismatch|严格无历史|Top20|26/130/8|9.806250|11.843750|-2.037500 [-5.275000, +0.956406]|8/1/17|PPO-MD/MD-S2 -12.800000|
|flat_uniform_mismatch|本文完整历史|Top20|26/130/8|9.806250|13.325000|-3.518750 [-6.093750, -1.299844]|7/2/17|PPO-MD/MD-S2 -11.800000|
|flat_uniform_mismatch|flat_uniform_full|Top20|26/130/8|9.806250|13.343750|-3.537500 [-6.156250, -1.268750]|7/1/18|PPO-MD/MD-S2 -12.000000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Top20|26/130/8|9.743750|9.175000|+0.568750 [+0.268750, +0.856250]|14/5/7|CBF-QP/MD-S4 -1.400000|
|online_rank_rss_mismatch|HyperBO 错配|Top20|26/130/8|9.743750|9.318750|+0.425000 [-0.456250, +1.250000]|12/3/11|PPO-MD/MD-S3 -8.000000|
|online_rank_rss_mismatch|ATSLG 错配|Top20|26/130/8|9.743750|8.068750|+1.675000 [+0.475000, +3.062500]|17/1/8|PPO-MD/MD-S3 -6.000000|
|online_rank_rss_mismatch|GP50|Top20|26/130/8|9.743750|12.150000|-2.406250 [-5.656563, +0.775000]|8/1/17|PPO-MD/MD-S3 -13.000000|
|online_rank_rss_mismatch|严格无历史|Top20|26/130/8|9.743750|11.843750|-2.100000 [-5.537813, +1.181250]|8/1/17|PPO-MD/MD-S2 -12.800000|
|online_rank_rss_mismatch|本文完整历史|Top20|26/130/8|9.743750|13.325000|-3.581250 [-6.381406, -1.124844]|7/2/17|PPO-MD/MD-S2 -11.800000|
|online_rank_rss_mismatch|online_rank_rss_full|Top20|26/130/8|9.743750|13.300000|-3.556250 [-6.568750, -0.812500]|8/1/17|Macro-DQN/MD-S2 -12.200000|
|HyperBO 错配|HyperBO 完整历史|Top20|26/130/8|9.318750|12.612500|-3.293750 [-7.281250, +0.450156]|8/2/16|PPO-MD/MD-S4 -16.400000|
|ATSLG 错配|ATSLG 完整历史|Top20|26/130/8|8.068750|11.525000|-3.456250 [-6.562500, -0.950000]|7/3/16|COptiDICE/MD-S2 -15.800000|
|full_var_lq_mismatch|full_var_lq_full|Top20|26/130/8|9.175000|13.325000|-4.150000 [-7.112656, -1.543750]|7/2/17|PPO-MD/MD-S2 -13.800000|
|本文错配|flat_uniform_mismatch|首次越线步数|26/130/8|39.968750|34.875000|+5.093750 [-8.494219, +18.112812]|7/0/19|Macro-DQN/MD-S3 +63.800000|
|本文错配|online_rank_rss_mismatch|首次越线步数|26/130/8|39.968750|30.962500|+9.006250 [+0.000000, +25.443750]|8/7/11|IDM-MD/MD-S4 +70.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|首次越线步数|26/130/8|34.875000|30.962500|+3.912500 [-17.050000, +30.301875]|18/0/8|IDM-MD/MD-S4 +93.000000|
|本文错配|flat_uniform_mismatch|未越线比例|26/130/8|0.025000|0.125000|-0.100000 [-0.300000, +0.000000]|2/24/0|CBF-QP/MD-S1 +0.000000|
|本文错配|online_rank_rss_mismatch|未越线比例|26/130/8|0.025000|0.000000|+0.025000 [+0.000000, +0.075000]|0/25/1|IDM-MD/MD-S2 +0.400000|
|flat_uniform_mismatch|online_rank_rss_mismatch|未越线比例|26/130/8|0.125000|0.000000|+0.125000 [+0.000000, +0.375000]|0/24/2|IDM-MD/MD-S4 +1.000000|

## 平台 A 未饱和

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|本文错配|flat_uniform_mismatch|AURC|17/85/9|0.504133|0.501940|+0.002192 [+0.000785, +0.003769]|16/0/1|SAC/car_following_braking_onset -0.000048|
|本文错配|online_rank_rss_mismatch|AURC|17/85/9|0.504133|0.502151|+0.001982 [+0.000237, +0.004316]|12/0/5|Decision-Transformer/cut_in_onset -0.002480|
|本文错配|full_var_lq_mismatch|AURC|17/85/9|0.504133|0.502008|+0.002125 [+0.000287, +0.005265]|12/4/1|Beam-Search/car_following_braking_onset -0.000014|
|本文错配|HyperBO 错配|AURC|17/85/9|0.504133|0.494278|+0.009855 [+0.001310, +0.019130]|15/0/2|Linear-MPC/cut_out_rear_gap -0.044291|
|本文错配|ATSLG 错配|AURC|17/85/9|0.504133|0.489014|+0.015119 [+0.002470, +0.031484]|14/0/3|Linear-MPC/cut_out_rear_gap -0.035620|
|本文错配|GP50|AURC|17/85/9|0.504133|0.468210|+0.035923 [+0.019927, +0.052129]|16/0/1|Linear-MPC/cut_out_rear_gap -0.023824|
|本文错配|严格无历史|AURC|17/85/9|0.504133|0.436981|+0.067151 [+0.053181, +0.081623]|17/0/0|Linear-MPC/cut_out_rear_gap +0.003494|
|本文错配|本文完整历史|AURC|17/85/9|0.504133|0.510883|-0.006750 [-0.016517, +0.001139]|3/0/14|Linear-MPC/cut_out_rear_gap -0.073977|
|flat_uniform_mismatch|online_rank_rss_mismatch|AURC|17/85/9|0.501940|0.502151|-0.000211 [-0.001557, +0.001256]|8/0/9|Decision-Transformer/cut_in_onset -0.008109|
|flat_uniform_mismatch|full_var_lq_mismatch|AURC|17/85/9|0.501940|0.502008|-0.000068 [-0.002010, +0.002530]|2/0/15|Linear-MPC/cut_out_rear_gap -0.013229|
|flat_uniform_mismatch|HyperBO 错配|AURC|17/85/9|0.501940|0.494278|+0.007662 [-0.001385, +0.016956]|15/0/2|Linear-MPC/cut_out_rear_gap -0.062794|
|flat_uniform_mismatch|ATSLG 错配|AURC|17/85/9|0.501940|0.489014|+0.012927 [-0.000059, +0.028698]|14/0/3|Linear-MPC/cut_out_rear_gap -0.054122|
|flat_uniform_mismatch|GP50|AURC|17/85/9|0.501940|0.468210|+0.033730 [+0.018858, +0.048900]|16/0/1|Linear-MPC/cut_out_rear_gap -0.042327|
|flat_uniform_mismatch|严格无历史|AURC|17/85/9|0.501940|0.436981|+0.064959 [+0.052005, +0.078338]|16/0/1|Linear-MPC/cut_out_rear_gap -0.015008|
|flat_uniform_mismatch|本文完整历史|AURC|17/85/9|0.501940|0.510883|-0.008942 [-0.019920, -0.000424]|2/0/15|Linear-MPC/cut_out_rear_gap -0.092480|
|flat_uniform_mismatch|flat_uniform_full|AURC|17/85/9|0.501940|0.511103|-0.009163 [-0.019380, -0.001456]|1/0/16|Linear-MPC/cut_out_rear_gap -0.087770|
|online_rank_rss_mismatch|full_var_lq_mismatch|AURC|17/85/9|0.502151|0.502008|+0.000143 [-0.001133, +0.001559]|7/0/10|Linear-MPC/cut_out_rear_gap -0.007440|
|online_rank_rss_mismatch|HyperBO 错配|AURC|17/85/9|0.502151|0.494278|+0.007873 [-0.000882, +0.016803]|15/0/2|Linear-MPC/cut_out_rear_gap -0.057005|
|online_rank_rss_mismatch|ATSLG 错配|AURC|17/85/9|0.502151|0.489014|+0.013137 [+0.001319, +0.027637]|15/0/2|Linear-MPC/cut_out_rear_gap -0.048333|
|online_rank_rss_mismatch|GP50|AURC|17/85/9|0.502151|0.468210|+0.033941 [+0.019383, +0.048832]|16/0/1|Linear-MPC/cut_out_rear_gap -0.036538|
|online_rank_rss_mismatch|严格无历史|AURC|17/85/9|0.502151|0.436981|+0.065169 [+0.052722, +0.078637]|16/0/1|Linear-MPC/cut_out_rear_gap -0.009219|
|online_rank_rss_mismatch|本文完整历史|AURC|17/85/9|0.502151|0.510883|-0.008732 [-0.018686, -0.001042]|3/0/14|Linear-MPC/cut_out_rear_gap -0.086691|
|online_rank_rss_mismatch|online_rank_rss_full|AURC|17/85/9|0.502151|0.517377|-0.015227 [-0.029804, -0.002711]|2/0/15|Beam-Search/cut_out_rear_gap -0.121305|
|HyperBO 错配|HyperBO 完整历史|AURC|17/85/9|0.494278|0.491716|+0.002562 [-0.004569, +0.008641]|13/0/4|IDM-MOBIL/cut_out_rear_gap -0.039337|
|ATSLG 错配|ATSLG 完整历史|AURC|17/85/9|0.489014|0.491862|-0.002849 [-0.005682, -0.000223]|7/0/10|IDM-MOBIL/cut_out_rear_gap -0.021505|
|full_var_lq_mismatch|full_var_lq_full|AURC|17/85/9|0.502008|0.507686|-0.005678 [-0.016355, +0.004520]|2/0/15|Linear-MPC/cut_out_rear_gap -0.079694|
|本文错配|flat_uniform_mismatch|Oracle 归一化效率|17/85/9|0.752224|0.749485|+0.002740 [+0.000964, +0.004748]|16/0/1|SAC/car_following_braking_onset -0.000081|
|本文错配|online_rank_rss_mismatch|Oracle 归一化效率|17/85/9|0.752224|0.749877|+0.002347 [+0.000281, +0.004933]|12/0/5|Decision-Transformer/cut_in_onset -0.003611|
|本文错配|full_var_lq_mismatch|Oracle 归一化效率|17/85/9|0.752224|0.749782|+0.002443 [+0.000365, +0.005848]|12/4/1|Beam-Search/car_following_braking_onset -0.000021|
|本文错配|HyperBO 错配|Oracle 归一化效率|17/85/9|0.752224|0.739635|+0.012589 [+0.001663, +0.024458]|15/0/2|Linear-MPC/cut_out_rear_gap -0.061337|
|本文错配|ATSLG 错配|Oracle 归一化效率|17/85/9|0.752224|0.732029|+0.020196 [+0.005316, +0.038400]|14/0/3|Linear-MPC/cut_out_rear_gap -0.049328|
|本文错配|GP50|Oracle 归一化效率|17/85/9|0.752224|0.700836|+0.051389 [+0.030073, +0.073455]|16/0/1|Linear-MPC/cut_out_rear_gap -0.032993|
|本文错配|严格无历史|Oracle 归一化效率|17/85/9|0.752224|0.654448|+0.097777 [+0.080712, +0.115757]|17/0/0|Linear-MPC/cut_out_rear_gap +0.004839|
|本文错配|本文完整历史|Oracle 归一化效率|17/85/9|0.752224|0.760968|-0.008744 [-0.020666, +0.000973]|3/0/14|Linear-MPC/cut_out_rear_gap -0.102447|
|flat_uniform_mismatch|online_rank_rss_mismatch|Oracle 归一化效率|17/85/9|0.749485|0.749877|-0.000393 [-0.001996, +0.001306]|8/0/9|Decision-Transformer/cut_in_onset -0.011808|
|flat_uniform_mismatch|full_var_lq_mismatch|Oracle 归一化效率|17/85/9|0.749485|0.749782|-0.000297 [-0.002666, +0.002665]|2/0/15|Linear-MPC/cut_out_rear_gap -0.018320|
|flat_uniform_mismatch|HyperBO 错配|Oracle 归一化效率|17/85/9|0.749485|0.739635|+0.009850 [-0.002078, +0.021959]|15/0/2|Linear-MPC/cut_out_rear_gap -0.086960|
|flat_uniform_mismatch|ATSLG 错配|Oracle 归一化效率|17/85/9|0.749485|0.732029|+0.017456 [+0.001881, +0.035368]|14/0/3|Linear-MPC/cut_out_rear_gap -0.074951|
|flat_uniform_mismatch|GP50|Oracle 归一化效率|17/85/9|0.749485|0.700836|+0.048649 [+0.028687, +0.069502]|16/0/1|Linear-MPC/cut_out_rear_gap -0.058616|
|flat_uniform_mismatch|严格无历史|Oracle 归一化效率|17/85/9|0.749485|0.654448|+0.095037 [+0.079212, +0.111669]|16/0/1|Linear-MPC/cut_out_rear_gap -0.020784|
|flat_uniform_mismatch|本文完整历史|Oracle 归一化效率|17/85/9|0.749485|0.760968|-0.011484 [-0.024784, -0.000885]|2/0/15|Linear-MPC/cut_out_rear_gap -0.128070|
|flat_uniform_mismatch|flat_uniform_full|Oracle 归一化效率|17/85/9|0.749485|0.761080|-0.011595 [-0.024136, -0.001972]|1/0/16|Linear-MPC/cut_out_rear_gap -0.121548|
|online_rank_rss_mismatch|full_var_lq_mismatch|Oracle 归一化效率|17/85/9|0.749877|0.749782|+0.000095 [-0.001524, +0.001756]|7/0/10|Linear-MPC/cut_out_rear_gap -0.010303|
|online_rank_rss_mismatch|HyperBO 错配|Oracle 归一化效率|17/85/9|0.749877|0.739635|+0.010242 [-0.001361, +0.022052]|15/0/2|Linear-MPC/cut_out_rear_gap -0.078943|
|online_rank_rss_mismatch|ATSLG 错配|Oracle 归一化效率|17/85/9|0.749877|0.732029|+0.017849 [+0.003715, +0.034353]|15/0/2|Linear-MPC/cut_out_rear_gap -0.066934|
|online_rank_rss_mismatch|GP50|Oracle 归一化效率|17/85/9|0.749877|0.700836|+0.049042 [+0.029395, +0.069635]|16/0/1|Linear-MPC/cut_out_rear_gap -0.050599|
|online_rank_rss_mismatch|严格无历史|Oracle 归一化效率|17/85/9|0.749877|0.654448|+0.095429 [+0.079683, +0.112473]|16/0/1|Linear-MPC/cut_out_rear_gap -0.012767|
|online_rank_rss_mismatch|本文完整历史|Oracle 归一化效率|17/85/9|0.749877|0.760968|-0.011091 [-0.023454, -0.001401]|3/0/14|Linear-MPC/cut_out_rear_gap -0.120054|
|online_rank_rss_mismatch|online_rank_rss_full|Oracle 归一化效率|17/85/9|0.749877|0.767919|-0.018042 [-0.035115, -0.003614]|2/0/15|Beam-Search/cut_out_rear_gap -0.131800|
|HyperBO 错配|HyperBO 完整历史|Oracle 归一化效率|17/85/9|0.739635|0.735824|+0.003811 [-0.004334, +0.010607]|13/0/4|IDM-MOBIL/cut_out_rear_gap -0.042625|
|ATSLG 错配|ATSLG 完整历史|Oracle 归一化效率|17/85/9|0.732029|0.735637|-0.003608 [-0.006978, -0.000299]|7/0/10|IDM-MOBIL/cut_out_rear_gap -0.023303|
|full_var_lq_mismatch|full_var_lq_full|Oracle 归一化效率|17/85/9|0.749782|0.757487|-0.007705 [-0.021561, +0.004553]|2/0/15|Linear-MPC/cut_out_rear_gap -0.110364|
|本文错配|flat_uniform_mismatch|R(100)|17/85/9|0.471676|0.468395|+0.003281 [+0.001123, +0.005678]|7/9/1|Linear-MPC/cut_in_onset -0.001342|
|本文错配|online_rank_rss_mismatch|R(100)|17/85/9|0.471676|0.470553|+0.001123 [-0.000537, +0.002991]|4/10/3|IDM-MOBIL/cut_out_rear_gap -0.006452|
|本文错配|full_var_lq_mismatch|R(100)|17/85/9|0.471676|0.468709|+0.002967 [+0.000065, +0.007724]|5/10/2|Decision-Transformer/cut_out_rear_gap -0.003077|
|本文错配|HyperBO 错配|R(100)|17/85/9|0.471676|0.465897|+0.005779 [-0.002692, +0.014249]|13/1/3|Linear-MPC/cut_out_rear_gap -0.052174|
|本文错配|ATSLG 错配|R(100)|17/85/9|0.471676|0.462264|+0.009412 [-0.005577, +0.028032]|13/0/4|IDM-MOBIL/cut_out_rear_gap -0.061290|
|本文错配|GP50|R(100)|17/85/9|0.471676|0.437250|+0.034425 [+0.017704, +0.055237]|15/0/2|Linear-MPC/cut_out_rear_gap -0.042029|
|本文错配|严格无历史|R(100)|17/85/9|0.471676|0.402760|+0.068915 [+0.045781, +0.097200]|15/0/2|UCT/cut_out_rear_gap -0.012903|
|本文错配|本文完整历史|R(100)|17/85/9|0.471676|0.478225|-0.006549 [-0.016988, +0.003657]|1/10/6|Linear-MPC/cut_out_rear_gap -0.069565|
|flat_uniform_mismatch|online_rank_rss_mismatch|R(100)|17/85/9|0.468395|0.470553|-0.002158 [-0.004982, +0.000150]|2/9/6|IDM-MOBIL/cut_out_rear_gap -0.022581|
|flat_uniform_mismatch|full_var_lq_mismatch|R(100)|17/85/9|0.468395|0.468709|-0.000314 [-0.003044, +0.002987]|1/11/5|Decision-Transformer/cut_out_rear_gap -0.015385|
|flat_uniform_mismatch|HyperBO 错配|R(100)|17/85/9|0.468395|0.465897|+0.002498 [-0.006090, +0.010432]|13/1/3|Linear-MPC/cut_out_rear_gap -0.068116|
|flat_uniform_mismatch|ATSLG 错配|R(100)|17/85/9|0.468395|0.462264|+0.006131 [-0.009146, +0.023817]|13/0/4|IDM-MOBIL/cut_out_rear_gap -0.077419|
|flat_uniform_mismatch|GP50|R(100)|17/85/9|0.468395|0.437250|+0.031145 [+0.015966, +0.050950]|15/0/2|Linear-MPC/cut_out_rear_gap -0.057971|
|flat_uniform_mismatch|严格无历史|R(100)|17/85/9|0.468395|0.402760|+0.065635 [+0.044298, +0.092505]|15/0/2|UCT/cut_out_rear_gap -0.019355|
|flat_uniform_mismatch|本文完整历史|R(100)|17/85/9|0.468395|0.478225|-0.009830 [-0.021319, +0.000290]|1/9/7|Linear-MPC/cut_out_rear_gap -0.085507|
|flat_uniform_mismatch|flat_uniform_full|R(100)|17/85/9|0.468395|0.477944|-0.009549 [-0.019560, -0.000751]|1/9/7|Linear-MPC/cut_out_rear_gap -0.086957|
|online_rank_rss_mismatch|full_var_lq_mismatch|R(100)|17/85/9|0.470553|0.468709|+0.001844 [-0.001058, +0.005601]|5/9/3|UCT/cut_out_rear_gap -0.015054|
|online_rank_rss_mismatch|HyperBO 错配|R(100)|17/85/9|0.470553|0.465897|+0.004656 [-0.003384, +0.012497]|13/1/3|Linear-MPC/cut_out_rear_gap -0.052174|
|online_rank_rss_mismatch|ATSLG 错配|R(100)|17/85/9|0.470553|0.462264|+0.008289 [-0.005249, +0.025342]|13/0/4|IDM-MOBIL/cut_out_rear_gap -0.054839|
|online_rank_rss_mismatch|GP50|R(100)|17/85/9|0.470553|0.437250|+0.033303 [+0.017293, +0.053859]|15/0/2|Linear-MPC/cut_out_rear_gap -0.042029|
|online_rank_rss_mismatch|严格无历史|R(100)|17/85/9|0.470553|0.402760|+0.067793 [+0.044693, +0.096183]|15/0/2|UCT/cut_out_rear_gap -0.030108|
|online_rank_rss_mismatch|本文完整历史|R(100)|17/85/9|0.470553|0.478225|-0.007672 [-0.017174, +0.001472]|1/9/7|Linear-MPC/cut_out_rear_gap -0.069565|
|online_rank_rss_mismatch|online_rank_rss_full|R(100)|17/85/9|0.470553|0.487639|-0.017086 [-0.031424, -0.005671]|0/9/8|Beam-Search/cut_out_rear_gap -0.120635|
|HyperBO 错配|HyperBO 完整历史|R(100)|17/85/9|0.465897|0.459173|+0.006724 [-0.001012, +0.016373]|15/0/2|IDM-MOBIL/cut_out_rear_gap -0.029032|
|ATSLG 错配|ATSLG 完整历史|R(100)|17/85/9|0.462264|0.463483|-0.001220 [-0.005364, +0.002868]|6/3/8|IDM-MOBIL/cut_out_rear_gap -0.022581|
|full_var_lq_mismatch|full_var_lq_full|R(100)|17/85/9|0.468709|0.475621|-0.006912 [-0.019747, +0.005635]|1/10/6|Linear-MPC/cut_out_rear_gap -0.088406|
|本文错配|flat_uniform_mismatch|R_UU(100)|17/85/9|0.483917|0.483891|+0.000026 [-0.004304, +0.004864]|5/3/9|Linear-MPC/cut_in_onset -0.017500|
|本文错配|online_rank_rss_mismatch|R_UU(100)|17/85/9|0.483917|0.483067|+0.000851 [-0.002407, +0.004007]|7/5/5|DQN/car_following_braking_onset -0.008571|
|本文错配|full_var_lq_mismatch|R_UU(100)|17/85/9|0.483917|0.481163|+0.002755 [-0.000031, +0.006070]|6/7/4|Beam-Search/car_following_braking_onset -0.009231|
|本文错配|HyperBO 错配|R_UU(100)|17/85/9|0.483917|0.490904|-0.006987 [-0.021806, +0.009918]|6/0/11|Linear-MPC/cut_out_rear_gap -0.058667|
|本文错配|ATSLG 错配|R_UU(100)|17/85/9|0.483917|0.483737|+0.000180 [-0.015243, +0.020766]|6/1/10|Linear-MPC/cut_out_rear_gap -0.069333|
|本文错配|GP50|R_UU(100)|17/85/9|0.483917|0.417870|+0.066047 [+0.051687, +0.082344]|14/0/3|Linear-MPC/cut_out_rear_gap -0.018667|
|本文错配|严格无历史|R_UU(100)|17/85/9|0.483917|0.415247|+0.068670 [+0.038901, +0.103068]|16/0/1|UCT/cut_out_rear_gap -0.023256|
|本文错配|本文完整历史|R_UU(100)|17/85/9|0.483917|0.476041|+0.007876 [-0.005335, +0.019901]|11/0/6|Linear-MPC/cut_out_rear_gap -0.058667|
|flat_uniform_mismatch|online_rank_rss_mismatch|R_UU(100)|17/85/9|0.483891|0.483067|+0.000824 [-0.002950, +0.003764]|9/3/5|IDM-MOBIL/cut_out_rear_gap -0.026667|
|flat_uniform_mismatch|full_var_lq_mismatch|R_UU(100)|17/85/9|0.483891|0.481163|+0.002728 [-0.002480, +0.008639]|7/2/8|Decision-Transformer/cut_out_rear_gap -0.026087|
|flat_uniform_mismatch|HyperBO 错配|R_UU(100)|17/85/9|0.483891|0.490904|-0.007014 [-0.021787, +0.008328]|4/0/13|Linear-MPC/cut_out_rear_gap -0.090667|
|flat_uniform_mismatch|ATSLG 错配|R_UU(100)|17/85/9|0.483891|0.483737|+0.000154 [-0.016473, +0.022515]|8/1/8|Linear-MPC/cut_out_rear_gap -0.101333|
|flat_uniform_mismatch|GP50|R_UU(100)|17/85/9|0.483891|0.417870|+0.066021 [+0.054684, +0.080467]|14/1/2|Linear-MPC/cut_out_rear_gap -0.050667|
|flat_uniform_mismatch|严格无历史|R_UU(100)|17/85/9|0.483891|0.415247|+0.068643 [+0.041951, +0.099651]|16/0/1|UCT/cut_out_rear_gap -0.041860|
|flat_uniform_mismatch|本文完整历史|R_UU(100)|17/85/9|0.483891|0.476041|+0.007850 [-0.008434, +0.022541]|12/0/5|Linear-MPC/cut_out_rear_gap -0.090667|
|flat_uniform_mismatch|flat_uniform_full|R_UU(100)|17/85/9|0.483891|0.481015|+0.002876 [-0.010361, +0.014933]|10/1/6|Linear-MPC/cut_out_rear_gap -0.085333|
|online_rank_rss_mismatch|full_var_lq_mismatch|R_UU(100)|17/85/9|0.483067|0.481163|+0.001904 [-0.002501, +0.006494]|7/3/7|Decision-Transformer/cut_out_rear_gap -0.021739|
|online_rank_rss_mismatch|HyperBO 错配|R_UU(100)|17/85/9|0.483067|0.490904|-0.007838 [-0.023189, +0.008402]|5/0/12|Linear-MPC/cut_out_rear_gap -0.074667|
|online_rank_rss_mismatch|ATSLG 错配|R_UU(100)|17/85/9|0.483067|0.483737|-0.000670 [-0.015928, +0.020400]|6/0/11|Linear-MPC/cut_out_rear_gap -0.085333|
|online_rank_rss_mismatch|GP50|R_UU(100)|17/85/9|0.483067|0.417870|+0.065196 [+0.053004, +0.079210]|14/0/3|Linear-MPC/cut_out_rear_gap -0.034667|
|online_rank_rss_mismatch|严格无历史|R_UU(100)|17/85/9|0.483067|0.415247|+0.067819 [+0.039868, +0.099605]|16/0/1|UCT/cut_out_rear_gap -0.041860|
|online_rank_rss_mismatch|本文完整历史|R_UU(100)|17/85/9|0.483067|0.476041|+0.007025 [-0.008433, +0.021124]|11/1/5|Linear-MPC/cut_out_rear_gap -0.074667|
|online_rank_rss_mismatch|online_rank_rss_full|R_UU(100)|17/85/9|0.483067|0.487739|-0.004672 [-0.026756, +0.014906]|10/0/7|Beam-Search/cut_out_rear_gap -0.146667|
|HyperBO 错配|HyperBO 完整历史|R_UU(100)|17/85/9|0.490904|0.504028|-0.013123 [-0.023202, -0.002262]|6/0/11|IDM-MOBIL/car_following_braking_onset -0.052308|
|ATSLG 错配|ATSLG 完整历史|R_UU(100)|17/85/9|0.483737|0.474479|+0.009258 [+0.001552, +0.016443]|11/1/5|Decision-Transformer/cut_out_rear_gap -0.026087|
|full_var_lq_mismatch|full_var_lq_full|R_UU(100)|17/85/9|0.481163|0.474927|+0.006235 [-0.009075, +0.020324]|12/0/5|Linear-MPC/cut_out_rear_gap -0.082667|
|本文错配|flat_uniform_mismatch|Cluster Recall@100|17/85/9|0.784861|0.806869|-0.022008 [-0.048957, +0.004620]|4/6/7|DQN/car_following_braking_onset -0.080000|
|本文错配|online_rank_rss_mismatch|Cluster Recall@100|17/85/9|0.784861|0.794955|-0.010095 [-0.030438, +0.005394]|5/8/4|DQN/car_following_braking_onset -0.080000|
|本文错配|full_var_lq_mismatch|Cluster Recall@100|17/85/9|0.784861|0.766473|+0.018387 [+0.005795, +0.030621]|8/7/2|Linear-MPC/cut_in_onset -0.053333|
|本文错配|HyperBO 错配|Cluster Recall@100|17/85/9|0.784861|0.815243|-0.030383 [-0.063200, +0.007290]|4/2/11|Linear-MPC/cut_out_rear_gap -0.218182|
|本文错配|ATSLG 错配|Cluster Recall@100|17/85/9|0.784861|0.703640|+0.081221 [+0.037834, +0.133232]|12/2/3|IDM-MOBIL/cut_out_rear_gap -0.100000|
|本文错配|GP50|Cluster Recall@100|17/85/9|0.784861|0.531081|+0.253780 [+0.212551, +0.301193]|15/0/2|IDM-MOBIL/cut_out_rear_gap -0.050000|
|本文错配|严格无历史|Cluster Recall@100|17/85/9|0.784861|0.507044|+0.277817 [+0.236542, +0.321875]|16/0/1|UCT/cut_out_rear_gap -0.047059|
|本文错配|本文完整历史|Cluster Recall@100|17/85/9|0.784861|0.774218|+0.010643 [-0.030074, +0.057037]|7/2/8|Linear-MPC/cut_out_rear_gap -0.181818|
|flat_uniform_mismatch|online_rank_rss_mismatch|Cluster Recall@100|17/85/9|0.806869|0.794955|+0.011914 [-0.006545, +0.031605]|5/9/3|IDM-MOBIL/cut_out_rear_gap -0.050000|
|flat_uniform_mismatch|full_var_lq_mismatch|Cluster Recall@100|17/85/9|0.806869|0.766473|+0.040396 [+0.005277, +0.077315]|7/7/3|IDM-MOBIL/cut_out_rear_gap -0.050000|
|flat_uniform_mismatch|HyperBO 错配|Cluster Recall@100|17/85/9|0.806869|0.815243|-0.008375 [-0.044269, +0.023333]|7/3/7|Linear-MPC/cut_out_rear_gap -0.236364|
|flat_uniform_mismatch|ATSLG 错配|Cluster Recall@100|17/85/9|0.806869|0.703640|+0.103229 [+0.067598, +0.141590]|13/1/3|IDM-MOBIL/cut_out_rear_gap -0.150000|
|flat_uniform_mismatch|GP50|Cluster Recall@100|17/85/9|0.806869|0.531081|+0.275788 [+0.229983, +0.321947]|14/1/2|IDM-MOBIL/cut_out_rear_gap -0.100000|
|flat_uniform_mismatch|严格无历史|Cluster Recall@100|17/85/9|0.806869|0.507044|+0.299825 [+0.263757, +0.335044]|15/1/1|UCT/cut_out_rear_gap -0.058824|
|flat_uniform_mismatch|本文完整历史|Cluster Recall@100|17/85/9|0.806869|0.774218|+0.032651 [-0.000988, +0.067163]|11/1/5|IDM-MOBIL/cut_out_rear_gap -0.200000|
|flat_uniform_mismatch|flat_uniform_full|Cluster Recall@100|17/85/9|0.806869|0.855017|-0.048148 [-0.075309, -0.017160]|2/7/8|IDM-MOBIL/cut_out_rear_gap -0.200000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Cluster Recall@100|17/85/9|0.794955|0.766473|+0.028482 [+0.003877, +0.057532]|6/8/3|Linear-MPC/cut_in_onset -0.053333|
|online_rank_rss_mismatch|HyperBO 错配|Cluster Recall@100|17/85/9|0.794955|0.815243|-0.020288 [-0.059128, +0.018594]|5/2/10|Linear-MPC/cut_out_rear_gap -0.236364|
|online_rank_rss_mismatch|ATSLG 错配|Cluster Recall@100|17/85/9|0.794955|0.703640|+0.091315 [+0.047407, +0.138738]|11/2/4|Linear-MPC/cut_out_rear_gap -0.109091|
|online_rank_rss_mismatch|GP50|Cluster Recall@100|17/85/9|0.794955|0.531081|+0.263874 [+0.216789, +0.313072]|13/2/2|IDM-MOBIL/cut_out_rear_gap -0.050000|
|online_rank_rss_mismatch|严格无历史|Cluster Recall@100|17/85/9|0.794955|0.507044|+0.287911 [+0.245750, +0.327969]|16/0/1|UCT/cut_out_rear_gap -0.058824|
|online_rank_rss_mismatch|本文完整历史|Cluster Recall@100|17/85/9|0.794955|0.774218|+0.020737 [-0.018951, +0.062779]|8/1/8|Linear-MPC/cut_out_rear_gap -0.200000|
|online_rank_rss_mismatch|online_rank_rss_full|Cluster Recall@100|17/85/9|0.794955|0.822520|-0.027565 [-0.075097, +0.030251]|3/5/9|Linear-MPC/cut_out_rear_gap -0.200000|
|HyperBO 错配|HyperBO 完整历史|Cluster Recall@100|17/85/9|0.815243|0.875207|-0.059964 [-0.105822, -0.006209]|4/2/11|Decision-Transformer/car_following_braking_onset -0.200000|
|ATSLG 错配|ATSLG 完整历史|Cluster Recall@100|17/85/9|0.703640|0.718630|-0.014991 [-0.039371, +0.003038]|4/8/5|Decision-Transformer/car_following_braking_onset -0.133333|
|full_var_lq_mismatch|full_var_lq_full|Cluster Recall@100|17/85/9|0.766473|0.721740|+0.044733 [-0.001254, +0.098869]|8/6/3|Linear-MPC/cut_out_rear_gap -0.236364|
|本文错配|flat_uniform_mismatch|NLL|17/85/9|0.096065|0.090016|+0.006049 [+0.005610, +0.006455]|0/0/17|Decision-Transformer/cut_out_rear_gap +0.007735|
|本文错配|online_rank_rss_mismatch|NLL|17/85/9|0.096065|0.091666|+0.004399 [+0.003411, +0.005320]|1/0/16|UCT/cut_in_onset +0.009633|
|本文错配|full_var_lq_mismatch|NLL|17/85/9|0.096065|0.096065|+0.000000 [+0.000000, +0.000000]|0/17/0|SAC/car_following_braking_onset +0.000000|
|本文错配|HyperBO 错配|NLL|17/85/9|0.096065|0.148484|-0.052419 [-0.075784, -0.031620]|17/0/0|DQN/car_following_braking_onset -0.017911|
|本文错配|ATSLG 错配|NLL|17/85/9|0.096065|0.163695|-0.067630 [-0.099726, -0.040860]|17/0/0|UCT/car_following_braking_onset -0.005830|
|本文错配|GP50|NLL|17/85/9|0.096065|0.233455|-0.137390 [-0.170761, -0.104127]|13/0/4|Beam-Search/cut_out_rear_gap +0.034377|
|本文错配|严格无历史|NLL|17/85/9|0.096065|0.326689|-0.230624 [-0.265778, -0.195293]|17/0/0|Linear-MPC/cut_out_rear_gap -0.052790|
|本文错配|本文完整历史|NLL|17/85/9|0.096065|0.088968|+0.007097 [+0.002712, +0.012236]|1/0/16|IDM-MOBIL/cut_out_rear_gap +0.039594|
|flat_uniform_mismatch|online_rank_rss_mismatch|NLL|17/85/9|0.090016|0.091666|-0.001650 [-0.002460, -0.000933]|16/0/1|UCT/cut_in_onset +0.002873|
|flat_uniform_mismatch|full_var_lq_mismatch|NLL|17/85/9|0.090016|0.096065|-0.006049 [-0.006455, -0.005610]|17/0/0|Linear-MPC/cut_out_rear_gap -0.001009|
|flat_uniform_mismatch|HyperBO 错配|NLL|17/85/9|0.090016|0.148484|-0.058468 [-0.081460, -0.037955]|17/0/0|DQN/car_following_braking_onset -0.024514|
|flat_uniform_mismatch|ATSLG 错配|NLL|17/85/9|0.090016|0.163695|-0.073679 [-0.105406, -0.047168]|17/0/0|UCT/car_following_braking_onset -0.012319|
|flat_uniform_mismatch|GP50|NLL|17/85/9|0.090016|0.233455|-0.143439 [-0.177176, -0.109775]|13/0/4|Beam-Search/cut_out_rear_gap +0.028491|
|flat_uniform_mismatch|严格无历史|NLL|17/85/9|0.090016|0.326689|-0.236673 [-0.272155, -0.201103]|17/0/0|Linear-MPC/cut_out_rear_gap -0.053799|
|flat_uniform_mismatch|本文完整历史|NLL|17/85/9|0.090016|0.088968|+0.001048 [-0.003683, +0.006573]|10/0/7|IDM-MOBIL/cut_out_rear_gap +0.034691|
|flat_uniform_mismatch|flat_uniform_full|NLL|17/85/9|0.090016|0.081446|+0.008570 [+0.003991, +0.013906]|1/0/16|IDM-MOBIL/cut_out_rear_gap +0.042895|
|online_rank_rss_mismatch|full_var_lq_mismatch|NLL|17/85/9|0.091666|0.096065|-0.004399 [-0.005320, -0.003411]|16/0/1|Linear-MPC/cut_out_rear_gap +0.002794|
|online_rank_rss_mismatch|HyperBO 错配|NLL|17/85/9|0.091666|0.148484|-0.056818 [-0.080072, -0.036301]|17/0/0|DQN/car_following_braking_onset -0.023076|
|online_rank_rss_mismatch|ATSLG 错配|NLL|17/85/9|0.091666|0.163695|-0.072030 [-0.104012, -0.045163]|17/0/0|UCT/car_following_braking_onset -0.009748|
|online_rank_rss_mismatch|GP50|NLL|17/85/9|0.091666|0.233455|-0.141789 [-0.175760, -0.108064]|13/0/4|Beam-Search/cut_out_rear_gap +0.029242|
|online_rank_rss_mismatch|严格无历史|NLL|17/85/9|0.091666|0.326689|-0.235023 [-0.270908, -0.199316]|17/0/0|Linear-MPC/cut_out_rear_gap -0.049996|
|online_rank_rss_mismatch|本文完整历史|NLL|17/85/9|0.091666|0.088968|+0.002697 [-0.002116, +0.008217]|10/0/7|IDM-MOBIL/cut_out_rear_gap +0.035365|
|online_rank_rss_mismatch|online_rank_rss_full|NLL|17/85/9|0.091666|0.082889|+0.008777 [+0.003541, +0.014906]|1/0/16|IDM-MOBIL/cut_out_rear_gap +0.049088|
|HyperBO 错配|HyperBO 完整历史|NLL|17/85/9|0.148484|0.144973|+0.003511 [-0.011184, +0.017892]|9/0/8|IDM-MOBIL/cut_out_rear_gap +0.065416|
|ATSLG 错配|ATSLG 完整历史|NLL|17/85/9|0.163695|0.160963|+0.002733 [-0.027706, +0.021668]|2/0/15|UCT/cut_in_onset +0.057617|
|full_var_lq_mismatch|full_var_lq_full|NLL|17/85/9|0.096065|0.088968|+0.007097 [+0.002712, +0.012236]|1/0/16|IDM-MOBIL/cut_out_rear_gap +0.039594|
|本文错配|flat_uniform_mismatch|Brier|17/85/9|0.020716|0.020038|+0.000678 [+0.000565, +0.000802]|3/0/14|Decision-Transformer/cut_out_rear_gap +0.001184|
|本文错配|online_rank_rss_mismatch|Brier|17/85/9|0.020716|0.020246|+0.000470 [+0.000259, +0.000673]|3/0/14|UCT/cut_in_onset +0.001975|
|本文错配|full_var_lq_mismatch|Brier|17/85/9|0.020716|0.020716|+0.000000 [+0.000000, +0.000000]|0/17/0|SAC/car_following_braking_onset +0.000000|
|本文错配|HyperBO 错配|Brier|17/85/9|0.020716|0.039657|-0.018941 [-0.025886, -0.013197]|17/0/0|Beam-Search/car_following_braking_onset -0.009988|
|本文错配|ATSLG 错配|Brier|17/85/9|0.020716|0.040612|-0.019896 [-0.030734, -0.010552]|17/0/0|UCT/car_following_braking_onset -0.002575|
|本文错配|GP50|Brier|17/85/9|0.020716|0.061381|-0.040665 [-0.050890, -0.030508]|13/0/4|Beam-Search/cut_out_rear_gap +0.007302|
|本文错配|严格无历史|Brier|17/85/9|0.020716|0.084944|-0.064228 [-0.075045, -0.053571]|17/0/0|Linear-MPC/cut_out_rear_gap -0.012699|
|本文错配|本文完整历史|Brier|17/85/9|0.020716|0.018768|+0.001948 [+0.000717, +0.003407]|1/0/16|IDM-MOBIL/cut_out_rear_gap +0.010653|
|flat_uniform_mismatch|online_rank_rss_mismatch|Brier|17/85/9|0.020038|0.020246|-0.000208 [-0.000374, -0.000028]|14/0/3|UCT/cut_in_onset +0.001027|
|flat_uniform_mismatch|full_var_lq_mismatch|Brier|17/85/9|0.020038|0.020716|-0.000678 [-0.000802, -0.000565]|14/0/3|Decision-Transformer/cut_in_onset +0.000307|
|flat_uniform_mismatch|HyperBO 错配|Brier|17/85/9|0.020038|0.039657|-0.019619 [-0.026494, -0.013947]|17/0/0|Beam-Search/car_following_braking_onset -0.010658|
|flat_uniform_mismatch|ATSLG 错配|Brier|17/85/9|0.020038|0.040612|-0.020574 [-0.031300, -0.011338]|17/0/0|UCT/car_following_braking_onset -0.003465|
|flat_uniform_mismatch|GP50|Brier|17/85/9|0.020038|0.061381|-0.041343 [-0.051672, -0.031078]|13/0/4|Beam-Search/cut_out_rear_gap +0.006843|
|flat_uniform_mismatch|严格无历史|Brier|17/85/9|0.020038|0.084944|-0.064906 [-0.075842, -0.054146]|17/0/0|Linear-MPC/cut_out_rear_gap -0.012594|
|flat_uniform_mismatch|本文完整历史|Brier|17/85/9|0.020038|0.018768|+0.001270 [-0.000053, +0.002831]|10/0/7|IDM-MOBIL/cut_out_rear_gap +0.010287|
|flat_uniform_mismatch|flat_uniform_full|Brier|17/85/9|0.020038|0.017873|+0.002165 [+0.000855, +0.003714]|1/0/16|IDM-MOBIL/cut_out_rear_gap +0.011582|
|online_rank_rss_mismatch|full_var_lq_mismatch|Brier|17/85/9|0.020246|0.020716|-0.000470 [-0.000673, -0.000259]|14/0/3|Decision-Transformer/cut_out_rear_gap +0.000548|
|online_rank_rss_mismatch|HyperBO 错配|Brier|17/85/9|0.020246|0.039657|-0.019411 [-0.026310, -0.013682]|17/0/0|Beam-Search/car_following_braking_onset -0.010353|
|online_rank_rss_mismatch|ATSLG 错配|Brier|17/85/9|0.020246|0.040612|-0.020366 [-0.031240, -0.010988]|17/0/0|UCT/car_following_braking_onset -0.003119|
|online_rank_rss_mismatch|GP50|Brier|17/85/9|0.020246|0.061381|-0.041135 [-0.051496, -0.030894]|13/0/4|Beam-Search/cut_out_rear_gap +0.006719|
|online_rank_rss_mismatch|严格无历史|Brier|17/85/9|0.020246|0.084944|-0.064698 [-0.075605, -0.053929]|17/0/0|Linear-MPC/cut_out_rear_gap -0.012235|
|online_rank_rss_mismatch|本文完整历史|Brier|17/85/9|0.020246|0.018768|+0.001478 [+0.000170, +0.003043]|8/0/9|IDM-MOBIL/cut_out_rear_gap +0.010422|
|online_rank_rss_mismatch|online_rank_rss_full|Brier|17/85/9|0.020246|0.017923|+0.002323 [+0.000931, +0.004005]|0/0/17|Linear-MPC/cut_in_onset +0.012725|
|HyperBO 错配|HyperBO 完整历史|Brier|17/85/9|0.039657|0.038067|+0.001590 [-0.003003, +0.006155]|9/0/8|IDM-MOBIL/cut_out_rear_gap +0.026170|
|ATSLG 错配|ATSLG 完整历史|Brier|17/85/9|0.040612|0.039188|+0.001424 [-0.008139, +0.008020]|2/0/15|UCT/cut_in_onset +0.024793|
|full_var_lq_mismatch|full_var_lq_full|Brier|17/85/9|0.020716|0.018768|+0.001948 [+0.000717, +0.003407]|1/0/16|IDM-MOBIL/cut_out_rear_gap +0.010653|
|本文错配|flat_uniform_mismatch|Top20|17/85/9|16.840741|16.833333|+0.007407 [-0.044444, +0.066667]|2/12/3|Linear-MPC/cut_out_rear_gap -0.400000|
|本文错配|online_rank_rss_mismatch|Top20|17/85/9|16.840741|16.551852|+0.288889 [-0.037037, +0.714815]|3/10/4|Decision-Transformer/cut_in_onset -0.200000|
|本文错配|full_var_lq_mismatch|Top20|17/85/9|16.840741|16.840741|+0.000000 [+0.000000, +0.000000]|0/17/0|SAC/car_following_braking_onset +0.000000|
|本文错配|HyperBO 错配|Top20|17/85/9|16.840741|16.011111|+0.829630 [+0.266667, +1.600000]|13/1/3|UCT/cut_out_rear_gap -1.800000|
|本文错配|ATSLG 错配|Top20|17/85/9|16.840741|16.907407|-0.066667 [-0.377778, +0.133333]|4/8/5|Linear-MPC/cut_in_onset -2.000000|
|本文错配|GP50|Top20|17/85/9|16.840741|12.359259|+4.481481 [+3.314815, +5.585278]|13/0/4|Linear-MPC/cut_out_rear_gap -3.800000|
|本文错配|严格无历史|Top20|17/85/9|16.840741|9.700000|+7.140741 [+5.740741, +8.488889]|13/0/4|Linear-MPC/cut_out_rear_gap -2.000000|
|本文错配|本文完整历史|Top20|17/85/9|16.840741|17.788889|-0.948148 [-2.288889, -0.048148]|1/8/8|IDM-MOBIL/cut_out_rear_gap -11.400000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Top20|17/85/9|16.833333|16.551852|+0.281481 [-0.037037, +0.729630]|3/11/3|UCT/cut_out_rear_gap -0.600000|
|flat_uniform_mismatch|full_var_lq_mismatch|Top20|17/85/9|16.833333|16.840741|-0.007407 [-0.066667, +0.044444]|3/12/2|IDM-MOBIL/cut_out_rear_gap -0.400000|
|flat_uniform_mismatch|HyperBO 错配|Top20|17/85/9|16.833333|16.011111|+0.822222 [+0.259259, +1.600000]|13/2/2|UCT/cut_out_rear_gap -2.200000|
|flat_uniform_mismatch|ATSLG 错配|Top20|17/85/9|16.833333|16.907407|-0.074074 [-0.355556, +0.111111]|3/10/4|Linear-MPC/cut_in_onset -2.000000|
|flat_uniform_mismatch|GP50|Top20|17/85/9|16.833333|12.359259|+4.474074 [+3.277778, +5.588889]|13/0/4|Linear-MPC/cut_out_rear_gap -3.400000|
|flat_uniform_mismatch|严格无历史|Top20|17/85/9|16.833333|9.700000|+7.133333 [+5.703704, +8.496296]|13/0/4|UCT/cut_out_rear_gap -1.800000|
|flat_uniform_mismatch|本文完整历史|Top20|17/85/9|16.833333|17.788889|-0.955556 [-2.329630, -0.066667]|1/9/7|IDM-MOBIL/cut_out_rear_gap -11.800000|
|flat_uniform_mismatch|flat_uniform_full|Top20|17/85/9|16.833333|17.796296|-0.962963 [-2.366667, -0.014815]|2/9/6|IDM-MOBIL/cut_out_rear_gap -11.800000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Top20|17/85/9|16.551852|16.840741|-0.288889 [-0.714815, +0.037037]|4/10/3|Decision-Transformer/cut_out_rear_gap -5.600000|
|online_rank_rss_mismatch|HyperBO 错配|Top20|17/85/9|16.551852|16.011111|+0.540741 [+0.188889, +0.970370]|11/1/5|UCT/cut_out_rear_gap -1.600000|
|online_rank_rss_mismatch|ATSLG 错配|Top20|17/85/9|16.551852|16.907407|-0.355556 [-0.822222, +0.055556]|3/9/5|Decision-Transformer/cut_out_rear_gap -6.200000|
|online_rank_rss_mismatch|GP50|Top20|17/85/9|16.551852|12.359259|+4.192593 [+2.881481, +5.429630]|12/0/5|IDM-MOBIL/cut_out_rear_gap -4.400000|
|online_rank_rss_mismatch|严格无历史|Top20|17/85/9|16.551852|9.700000|+6.851852 [+5.333333, +8.359259]|13/0/4|IDM-MOBIL/cut_out_rear_gap -2.600000|
|online_rank_rss_mismatch|本文完整历史|Top20|17/85/9|16.551852|17.788889|-1.237037 [-2.762963, +0.000000]|1/10/6|IDM-MOBIL/cut_out_rear_gap -13.200000|
|online_rank_rss_mismatch|online_rank_rss_full|Top20|17/85/9|16.551852|17.711111|-1.159259 [-2.618796, -0.037037]|2/9/6|IDM-MOBIL/cut_out_rear_gap -12.400000|
|HyperBO 错配|HyperBO 完整历史|Top20|17/85/9|16.011111|15.925926|+0.085185 [-0.385278, +0.444444]|10/3/4|IDM-MOBIL/cut_out_rear_gap -3.000000|
|ATSLG 错配|ATSLG 完整历史|Top20|17/85/9|16.907407|17.300000|-0.392593 [-0.933333, +0.144444]|2/10/5|IDM-MOBIL/cut_out_rear_gap -3.800000|
|full_var_lq_mismatch|full_var_lq_full|Top20|17/85/9|16.840741|17.788889|-0.948148 [-2.288889, -0.048148]|1/8/8|IDM-MOBIL/cut_out_rear_gap -11.400000|
|本文错配|flat_uniform_mismatch|首次越线步数|17/85/9|124.700000|163.900000|-39.200000 [-53.559259, -25.503704]|17/0/0|SAC/car_following_braking_onset -8.400000|
|本文错配|online_rank_rss_mismatch|首次越线步数|17/85/9|124.700000|135.481481|-10.781481 [-17.122315, -4.444444]|11/2/4|Decision-Transformer/car_following_braking_onset +20.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|首次越线步数|17/85/9|163.900000|135.481481|+28.418519 [+12.014722, +45.886019]|2/0/15|UCT/cut_in_onset +100.800000|
|本文错配|flat_uniform_mismatch|未越线比例|17/85/9|0.000000|0.448148|-0.448148 [-0.562963, -0.344444]|12/5/0|Decision-Transformer/cut_in_onset +0.000000|
|本文错配|online_rank_rss_mismatch|未越线比例|17/85/9|0.000000|0.203704|-0.203704 [-0.433426, -0.037037]|4/13/0|SAC/car_following_braking_onset +0.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|未越线比例|17/85/9|0.448148|0.203704|+0.244444 [+0.103704, +0.366667]|2/5/10|UCT/cut_in_onset +0.800000|

## 低碰撞率合并

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|本文错配|flat_uniform_mismatch|AURC|43/215/17|0.554468|0.555049|-0.000582 [-0.003663, +0.001698]|26/1/16|PPO-MD/MD-S1 -0.073023|
|本文错配|online_rank_rss_mismatch|AURC|43/215/17|0.554468|0.553879|+0.000589 [-0.000838, +0.002169]|22/1/20|CCPPO/MD-S4 -0.014643|
|本文错配|full_var_lq_mismatch|AURC|43/215/17|0.554468|0.553108|+0.001359 [+0.000123, +0.003214]|23/5/15|CCPPO/MD-S4 -0.004464|
|本文错配|HyperBO 错配|AURC|43/215/17|0.554468|0.490304|+0.064163 [+0.024328, +0.119304]|37/1/5|PPO-MD/MD-S1 -0.143364|
|本文错配|ATSLG 错配|AURC|43/215/17|0.554468|0.533201|+0.021266 [-0.000040, +0.039978]|32/1/10|PPO-MD/MD-S1 -0.316682|
|本文错配|GP50|AURC|43/215/17|0.554468|0.528124|+0.026344 [-0.000703, +0.048329]|32/1/10|PPO-MD/MD-S1 -0.327750|
|本文错配|严格无历史|AURC|43/215/17|0.554468|0.505315|+0.049152 [+0.021847, +0.070121]|36/1/6|PPO-MD/MD-S1 -0.297432|
|本文错配|本文完整历史|AURC|43/215/17|0.554468|0.581932|-0.027464 [-0.050779, -0.009606]|5/1/37|PPO-MD/MD-S1 -0.420182|
|flat_uniform_mismatch|online_rank_rss_mismatch|AURC|43/215/17|0.555049|0.553879|+0.001171 [-0.000747, +0.003886]|25/1/17|CBF-QP/MD-S1 -0.011034|
|flat_uniform_mismatch|full_var_lq_mismatch|AURC|43/215/17|0.555049|0.553108|+0.001941 [-0.000380, +0.004775]|19/1/23|CBF-QP/MD-S1 -0.013410|
|flat_uniform_mismatch|HyperBO 错配|AURC|43/215/17|0.555049|0.490304|+0.064745 [+0.023479, +0.121284]|37/1/5|PPO-MD/MD-S3 -0.141268|
|flat_uniform_mismatch|ATSLG 错配|AURC|43/215/17|0.555049|0.533201|+0.021848 [+0.002268, +0.039621]|33/1/9|PPO-MD/MD-S1 -0.243659|
|flat_uniform_mismatch|GP50|AURC|43/215/17|0.555049|0.528124|+0.026926 [+0.002664, +0.047189]|32/1/10|PPO-MD/MD-S1 -0.254727|
|flat_uniform_mismatch|严格无历史|AURC|43/215/17|0.555049|0.505315|+0.049734 [+0.025215, +0.068662]|34/1/8|PPO-MD/MD-S1 -0.224409|
|flat_uniform_mismatch|本文完整历史|AURC|43/215/17|0.555049|0.581932|-0.026883 [-0.047358, -0.010681]|5/1/37|PPO-MD/MD-S1 -0.347159|
|flat_uniform_mismatch|flat_uniform_full|AURC|43/215/17|0.555049|0.581665|-0.026616 [-0.046622, -0.010985]|3/1/39|PPO-MD/MD-S1 -0.342977|
|online_rank_rss_mismatch|full_var_lq_mismatch|AURC|43/215/17|0.553879|0.553108|+0.000770 [-0.000342, +0.001909]|23/1/19|COptiDICE/MD-S1 -0.011838|
|online_rank_rss_mismatch|HyperBO 错配|AURC|43/215/17|0.553879|0.490304|+0.063575 [+0.023073, +0.119652]|37/1/5|PPO-MD/MD-S3 -0.143659|
|online_rank_rss_mismatch|ATSLG 错配|AURC|43/215/17|0.553879|0.533201|+0.020678 [-0.000703, +0.039231]|33/1/9|PPO-MD/MD-S1 -0.312909|
|online_rank_rss_mismatch|GP50|AURC|43/215/17|0.553879|0.528124|+0.025755 [-0.000786, +0.047101]|31/1/11|PPO-MD/MD-S1 -0.323977|
|online_rank_rss_mismatch|严格无历史|AURC|43/215/17|0.553879|0.505315|+0.048564 [+0.021823, +0.068907]|32/1/10|PPO-MD/MD-S1 -0.293659|
|online_rank_rss_mismatch|本文完整历史|AURC|43/215/17|0.553879|0.581932|-0.028053 [-0.050770, -0.010816]|5/1/37|PPO-MD/MD-S1 -0.416409|
|online_rank_rss_mismatch|online_rank_rss_full|AURC|43/215/17|0.553879|0.586313|-0.032435 [-0.055516, -0.014456]|4/1/38|PPO-MD/MD-S1 -0.430909|
|HyperBO 错配|HyperBO 完整历史|AURC|43/215/17|0.490304|0.555430|-0.065126 [-0.136508, -0.010169]|18/1/24|CL-PPO/MD-S4 -0.571712|
|ATSLG 错配|ATSLG 完整历史|AURC|43/215/17|0.533201|0.545681|-0.012480 [-0.022154, -0.004922]|13/2/28|CL-PPO/MD-S2 -0.116875|
|full_var_lq_mismatch|full_var_lq_full|AURC|43/215/17|0.553108|0.580020|-0.026912 [-0.050722, -0.008502]|5/1/37|PPO-MD/MD-S1 -0.425568|
|本文错配|flat_uniform_mismatch|Oracle 归一化效率|43/215/17|0.739526|0.739960|-0.000434 [-0.003824, +0.002200]|26/1/16|PPO-MD/MD-S1 -0.078318|
|本文错配|online_rank_rss_mismatch|Oracle 归一化效率|43/215/17|0.739526|0.738677|+0.000849 [-0.000831, +0.002695]|22/1/20|CCPPO/MD-S4 -0.015164|
|本文错配|full_var_lq_mismatch|Oracle 归一化效率|43/215/17|0.739526|0.737951|+0.001574 [+0.000211, +0.003576]|23/5/15|CBF-QP/MD-S4 -0.004820|
|本文错配|HyperBO 错配|Oracle 归一化效率|43/215/17|0.739526|0.665303|+0.074223 [+0.030121, +0.133274]|37/1/5|PPO-MD/MD-S3 -0.157806|
|本文错配|ATSLG 错配|Oracle 归一化效率|43/215/17|0.739526|0.712771|+0.026755 [+0.003265, +0.047264]|32/1/10|PPO-MD/MD-S1 -0.339647|
|本文错配|GP50|Oracle 归一化效率|43/215/17|0.739526|0.702483|+0.037043 [+0.005896, +0.062512]|32/1/10|PPO-MD/MD-S1 -0.351517|
|本文错配|严格无历史|Oracle 归一化效率|43/215/17|0.739526|0.670356|+0.069170 [+0.036119, +0.095137]|36/1/6|PPO-MD/MD-S1 -0.319001|
|本文错配|本文完整历史|Oracle 归一化效率|43/215/17|0.739526|0.771825|-0.032299 [-0.057707, -0.012099]|5/1/37|PPO-MD/MD-S1 -0.450652|
|flat_uniform_mismatch|online_rank_rss_mismatch|Oracle 归一化效率|43/215/17|0.739960|0.738677|+0.001283 [-0.000911, +0.004272]|25/1/17|CBF-QP/MD-S1 -0.012848|
|flat_uniform_mismatch|full_var_lq_mismatch|Oracle 归一化效率|43/215/17|0.739960|0.737951|+0.002008 [-0.000641, +0.005129]|19/1/23|Linear-MPC/cut_out_rear_gap -0.018320|
|flat_uniform_mismatch|HyperBO 错配|Oracle 归一化效率|43/215/17|0.739960|0.665303|+0.074657 [+0.028716, +0.134969]|37/1/5|PPO-MD/MD-S3 -0.158110|
|flat_uniform_mismatch|ATSLG 错配|Oracle 归一化效率|43/215/17|0.739960|0.712771|+0.027189 [+0.005498, +0.046588]|33/1/9|PPO-MD/MD-S1 -0.261328|
|flat_uniform_mismatch|GP50|Oracle 归一化效率|43/215/17|0.739960|0.702483|+0.037477 [+0.009097, +0.061075]|32/1/10|PPO-MD/MD-S1 -0.273199|
|flat_uniform_mismatch|严格无历史|Oracle 归一化效率|43/215/17|0.739960|0.670356|+0.069604 [+0.039630, +0.093290]|34/1/8|PPO-MD/MD-S1 -0.240683|
|flat_uniform_mismatch|本文完整历史|Oracle 归一化效率|43/215/17|0.739960|0.771825|-0.031865 [-0.054483, -0.013446]|5/1/37|PPO-MD/MD-S1 -0.372334|
|flat_uniform_mismatch|flat_uniform_full|Oracle 归一化效率|43/215/17|0.739960|0.771587|-0.031627 [-0.053734, -0.013768]|3/1/39|PPO-MD/MD-S1 -0.367849|
|online_rank_rss_mismatch|full_var_lq_mismatch|Oracle 归一化效率|43/215/17|0.738677|0.737951|+0.000726 [-0.000661, +0.002047]|23/1/19|COptiDICE/MD-S1 -0.020094|
|online_rank_rss_mismatch|HyperBO 错配|Oracle 归一化效率|43/215/17|0.738677|0.665303|+0.073374 [+0.028474, +0.133288]|37/1/5|PPO-MD/MD-S3 -0.160787|
|online_rank_rss_mismatch|ATSLG 错配|Oracle 归一化效率|43/215/17|0.738677|0.712771|+0.025906 [+0.002352, +0.046139]|33/1/9|PPO-MD/MD-S1 -0.335600|
|online_rank_rss_mismatch|GP50|Oracle 归一化效率|43/215/17|0.738677|0.702483|+0.036194 [+0.005498, +0.060863]|31/1/11|PPO-MD/MD-S1 -0.347471|
|online_rank_rss_mismatch|严格无历史|Oracle 归一化效率|43/215/17|0.738677|0.670356|+0.068321 [+0.035958, +0.093533]|32/1/10|PPO-MD/MD-S1 -0.314954|
|online_rank_rss_mismatch|本文完整历史|Oracle 归一化效率|43/215/17|0.738677|0.771825|-0.033148 [-0.057975, -0.013501]|5/1/37|PPO-MD/MD-S1 -0.446606|
|online_rank_rss_mismatch|online_rank_rss_full|Oracle 归一化效率|43/215/17|0.738677|0.776582|-0.037905 [-0.063254, -0.017708]|4/1/38|PPO-MD/MD-S1 -0.462157|
|HyperBO 错配|HyperBO 完整历史|Oracle 归一化效率|43/215/17|0.665303|0.739973|-0.074670 [-0.152724, -0.012990]|18/1/24|CL-PPO/MD-S4 -0.598124|
|ATSLG 错配|ATSLG 完整历史|Oracle 归一化效率|43/215/17|0.712771|0.727226|-0.014454 [-0.025120, -0.005895]|13/2/28|CL-PPO/MD-S2 -0.128771|
|full_var_lq_mismatch|full_var_lq_full|Oracle 归一化效率|43/215/17|0.737951|0.769651|-0.031700 [-0.057785, -0.010887]|5/1/37|PPO-MD/MD-S1 -0.456429|
|本文错配|flat_uniform_mismatch|R(100)|43/215/17|0.573477|0.574063|-0.000586 [-0.005916, +0.003751]|14/16/13|PPO-MD/MD-S1 -0.101818|
|本文错配|online_rank_rss_mismatch|R(100)|43/215/17|0.573477|0.573811|-0.000334 [-0.003641, +0.002225]|10/18/15|CCPPO/MD-S2 -0.036000|
|本文错配|full_var_lq_mismatch|R(100)|43/215/17|0.573477|0.571355|+0.002122 [+0.000139, +0.004877]|13/22/8|CCPPO/MD-S3 -0.006667|
|本文错配|HyperBO 错配|R(100)|43/215/17|0.573477|0.499142|+0.074335 [+0.020646, +0.151262]|33/2/8|PPO-MD/MD-S1 -0.247273|
|本文错配|ATSLG 错配|R(100)|43/215/17|0.573477|0.553770|+0.019707 [-0.012198, +0.045777]|30/2/11|PPO-MD/MD-S1 -0.527273|
|本文错配|GP50|R(100)|43/215/17|0.573477|0.540474|+0.033003 [-0.000835, +0.060591]|28/3/12|PPO-MD/MD-S1 -0.512727|
|本文错配|严格无历史|R(100)|43/215/17|0.573477|0.514341|+0.059136 [+0.021940, +0.088607]|32/4/7|PPO-MD/MD-S1 -0.472727|
|本文错配|本文完整历史|R(100)|43/215/17|0.573477|0.607344|-0.033867 [-0.069190, -0.007608]|6/14/23|PPO-MD/MD-S1 -0.665455|
|flat_uniform_mismatch|online_rank_rss_mismatch|R(100)|43/215/17|0.574063|0.573811|+0.000251 [-0.003208, +0.004915]|12/16/15|IDM-MOBIL/cut_out_rear_gap -0.022581|
|flat_uniform_mismatch|full_var_lq_mismatch|R(100)|43/215/17|0.574063|0.571355|+0.002708 [-0.001322, +0.007597]|12/19/12|Decision-Transformer/cut_out_rear_gap -0.015385|
|flat_uniform_mismatch|HyperBO 错配|R(100)|43/215/17|0.574063|0.499142|+0.074921 [+0.018734, +0.152592]|33/2/8|PPO-MD/MD-S3 -0.214493|
|flat_uniform_mismatch|ATSLG 错配|R(100)|43/215/17|0.574063|0.553770|+0.020293 [-0.009291, +0.045444]|29/2/12|PPO-MD/MD-S1 -0.425455|
|flat_uniform_mismatch|GP50|R(100)|43/215/17|0.574063|0.540474|+0.033589 [+0.002923, +0.059621]|29/4/10|PPO-MD/MD-S1 -0.410909|
|flat_uniform_mismatch|严格无历史|R(100)|43/215/17|0.574063|0.514341|+0.059722 [+0.026121, +0.087531]|34/3/6|PPO-MD/MD-S1 -0.370909|
|flat_uniform_mismatch|本文完整历史|R(100)|43/215/17|0.574063|0.607344|-0.033281 [-0.064690, -0.009637]|7/12/24|PPO-MD/MD-S1 -0.563636|
|flat_uniform_mismatch|flat_uniform_full|R(100)|43/215/17|0.574063|0.606992|-0.032929 [-0.062777, -0.010281]|5/13/25|PPO-MD/MD-S1 -0.530909|
|online_rank_rss_mismatch|full_var_lq_mismatch|R(100)|43/215/17|0.573811|0.571355|+0.002456 [-0.000010, +0.005318]|17/18/8|UCT/cut_out_rear_gap -0.015054|
|online_rank_rss_mismatch|HyperBO 错配|R(100)|43/215/17|0.573811|0.499142|+0.074670 [+0.020362, +0.151509]|33/2/8|PPO-MD/MD-S1 -0.247273|
|online_rank_rss_mismatch|ATSLG 错配|R(100)|43/215/17|0.573811|0.553770|+0.020041 [-0.012593, +0.046601]|30/3/10|PPO-MD/MD-S1 -0.527273|
|online_rank_rss_mismatch|GP50|R(100)|43/215/17|0.573811|0.540474|+0.033337 [-0.001080, +0.061236]|29/4/10|PPO-MD/MD-S1 -0.512727|
|online_rank_rss_mismatch|严格无历史|R(100)|43/215/17|0.573811|0.514341|+0.059471 [+0.021751, +0.089558]|33/3/7|PPO-MD/MD-S1 -0.472727|
|online_rank_rss_mismatch|本文完整历史|R(100)|43/215/17|0.573811|0.607344|-0.033532 [-0.068797, -0.007690]|6/13/24|PPO-MD/MD-S1 -0.665455|
|online_rank_rss_mismatch|online_rank_rss_full|R(100)|43/215/17|0.573811|0.612519|-0.038708 [-0.072180, -0.013764]|6/12/25|PPO-MD/MD-S1 -0.661818|
|HyperBO 错配|HyperBO 完整历史|R(100)|43/215/17|0.499142|0.577181|-0.078039 [-0.175683, -0.003805]|19/2/22|CL-PPO/MD-S4 -0.760870|
|ATSLG 错配|ATSLG 完整历史|R(100)|43/215/17|0.553770|0.563404|-0.009634 [-0.020470, -0.000485]|15/6/22|CCPPO/MD-S2 -0.212000|
|full_var_lq_mismatch|full_var_lq_full|R(100)|43/215/17|0.571355|0.604824|-0.033469 [-0.068923, -0.007119]|8/13/22|PPO-MD/MD-S1 -0.654545|
|本文错配|flat_uniform_mismatch|R_UU(100)|43/215/17|0.577979|0.580535|-0.002556 [-0.008391, +0.002756]|14/9/20|PPO-MD/MD-S1 -0.123077|
|本文错配|online_rank_rss_mismatch|R_UU(100)|43/215/17|0.577979|0.579589|-0.001609 [-0.005870, +0.001848]|14/13/16|CCPPO/MD-S1 -0.040909|
|本文错配|full_var_lq_mismatch|R_UU(100)|43/215/17|0.577979|0.576158|+0.001822 [+0.000001, +0.003841]|14/18/11|Beam-Search/car_following_braking_onset -0.009231|
|本文错配|HyperBO 错配|R_UU(100)|43/215/17|0.577979|0.511888|+0.066092 [+0.010692, +0.144787]|23/1/19|PPO-MD/MD-S1 -0.223077|
|本文错配|ATSLG 错配|R_UU(100)|43/215/17|0.577979|0.567485|+0.010495 [-0.021139, +0.037501]|22/2/19|PPO-MD/MD-S1 -0.576923|
|本文错配|GP50|R_UU(100)|43/215/17|0.577979|0.526933|+0.051046 [+0.014312, +0.077262]|29/2/12|PPO-MD/MD-S1 -0.561538|
|本文错配|严格无历史|R_UU(100)|43/215/17|0.577979|0.514669|+0.063310 [+0.023757, +0.095572]|34/3/6|PPO-MD/MD-S1 -0.507692|
|本文错配|本文完整历史|R_UU(100)|43/215/17|0.577979|0.602646|-0.024667 [-0.061933, +0.003472]|17/4/22|PPO-MD/MD-S1 -0.661538|
|flat_uniform_mismatch|online_rank_rss_mismatch|R_UU(100)|43/215/17|0.580535|0.579589|+0.000946 [-0.003034, +0.006039]|16/10/17|IDM-MOBIL/cut_out_rear_gap -0.026667|
|flat_uniform_mismatch|full_var_lq_mismatch|R_UU(100)|43/215/17|0.580535|0.576158|+0.004377 [-0.001410, +0.010622]|19/7/17|CL-PPO/MD-S2 -0.033333|
|flat_uniform_mismatch|HyperBO 错配|R_UU(100)|43/215/17|0.580535|0.511888|+0.068647 [+0.011425, +0.146719]|22/0/21|PPO-MD/MD-S3 -0.206061|
|flat_uniform_mismatch|ATSLG 错配|R_UU(100)|43/215/17|0.580535|0.567485|+0.013050 [-0.016077, +0.038273]|24/2/17|PPO-MD/MD-S1 -0.453846|
|flat_uniform_mismatch|GP50|R_UU(100)|43/215/17|0.580535|0.526933|+0.053602 [+0.020548, +0.077439]|29/5/9|PPO-MD/MD-S1 -0.438462|
|flat_uniform_mismatch|严格无历史|R_UU(100)|43/215/17|0.580535|0.514669|+0.065866 [+0.030113, +0.095130]|34/2/7|PPO-MD/MD-S1 -0.384615|
|flat_uniform_mismatch|本文完整历史|R_UU(100)|43/215/17|0.580535|0.602646|-0.022111 [-0.056281, +0.004301]|19/4/20|PPO-MD/MD-S1 -0.538462|
|flat_uniform_mismatch|flat_uniform_full|R_UU(100)|43/215/17|0.580535|0.604473|-0.023938 [-0.054507, -0.000072]|17/4/22|PPO-MD/MD-S1 -0.461538|
|online_rank_rss_mismatch|full_var_lq_mismatch|R_UU(100)|43/215/17|0.579589|0.576158|+0.003431 [-0.000420, +0.007672]|17/13/13|Decision-Transformer/cut_out_rear_gap -0.021739|
|online_rank_rss_mismatch|HyperBO 错配|R_UU(100)|43/215/17|0.579589|0.511888|+0.067701 [+0.010808, +0.146345]|22/0/21|PPO-MD/MD-S3 -0.224242|
|online_rank_rss_mismatch|ATSLG 错配|R_UU(100)|43/215/17|0.579589|0.567485|+0.012104 [-0.020904, +0.040074]|22/1/20|PPO-MD/MD-S1 -0.576923|
|online_rank_rss_mismatch|GP50|R_UU(100)|43/215/17|0.579589|0.526933|+0.052656 [+0.015079, +0.078575]|31/2/10|PPO-MD/MD-S1 -0.561538|
|online_rank_rss_mismatch|严格无历史|R_UU(100)|43/215/17|0.579589|0.514669|+0.064920 [+0.024654, +0.096719]|34/4/5|PPO-MD/MD-S1 -0.507692|
|online_rank_rss_mismatch|本文完整历史|R_UU(100)|43/215/17|0.579589|0.602646|-0.023057 [-0.060830, +0.004719]|18/5/20|PPO-MD/MD-S1 -0.661538|
|online_rank_rss_mismatch|online_rank_rss_full|R_UU(100)|43/215/17|0.579589|0.610256|-0.030667 [-0.066222, -0.003843]|18/2/23|PPO-MD/MD-S1 -0.623077|
|HyperBO 错配|HyperBO 完整历史|R_UU(100)|43/215/17|0.511888|0.598875|-0.086987 [-0.183879, -0.014623]|14/0/29|CL-PPO/MD-S4 -0.750000|
|ATSLG 错配|ATSLG 完整历史|R_UU(100)|43/215/17|0.567485|0.568547|-0.001063 [-0.013856, +0.009841]|25/3/15|CCPPO/MD-S2 -0.154286|
|full_var_lq_mismatch|full_var_lq_full|R_UU(100)|43/215/17|0.576158|0.601608|-0.025450 [-0.060819, +0.002049]|17/4/22|PPO-MD/MD-S1 -0.615385|
|本文错配|flat_uniform_mismatch|Cluster Recall@100|43/215/17|0.788405|0.797008|-0.008603 [-0.026438, +0.007687]|9/25/9|PPO-MD/MD-S1 -0.133333|
|本文错配|online_rank_rss_mismatch|Cluster Recall@100|43/215/17|0.788405|0.794237|-0.005832 [-0.018324, +0.003865]|8/26/9|DQN/car_following_braking_onset -0.080000|
|本文错配|full_var_lq_mismatch|Cluster Recall@100|43/215/17|0.788405|0.777169|+0.011236 [+0.003052, +0.019933]|11/29/3|Macro-DQN/MD-S2 -0.054545|
|本文错配|HyperBO 错配|Cluster Recall@100|43/215/17|0.788405|0.767089|+0.021316 [-0.037211, +0.106604]|17/6/20|CBF-QP/MD-S3 -0.285714|
|本文错配|ATSLG 错配|Cluster Recall@100|43/215/17|0.788405|0.715794|+0.072611 [+0.040123, +0.105497]|25/9/9|PPO-MD/MD-S1 -0.300000|
|本文错配|GP50|Cluster Recall@100|43/215/17|0.788405|0.604294|+0.184111 [+0.129409, +0.235671]|31/6/6|PPO-MD/MD-S1 -0.333333|
|本文错配|严格无历史|Cluster Recall@100|43/215/17|0.788405|0.581702|+0.206703 [+0.147150, +0.260065]|33/5/5|PPO-MD/MD-S1 -0.333333|
|本文错配|本文完整历史|Cluster Recall@100|43/215/17|0.788405|0.805355|-0.016950 [-0.053855, +0.018206]|13/9/21|PPO-MD/MD-S1 -0.500000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Cluster Recall@100|43/215/17|0.797008|0.794237|+0.002771 [-0.009840, +0.016373]|7/25/11|CCPPO/MD-S2 -0.080000|
|flat_uniform_mismatch|full_var_lq_mismatch|Cluster Recall@100|43/215/17|0.797008|0.777169|+0.019840 [-0.001257, +0.043842]|9/26/8|CL-PPO/MD-S2 -0.072727|
|flat_uniform_mismatch|HyperBO 错配|Cluster Recall@100|43/215/17|0.797008|0.767089|+0.029919 [-0.023585, +0.108173]|20/7/16|CBF-QP/MD-S3 -0.285714|
|flat_uniform_mismatch|ATSLG 错配|Cluster Recall@100|43/215/17|0.797008|0.715794|+0.081214 [+0.052162, +0.109962]|26/6/11|CBF-QP/MD-S3 -0.285714|
|flat_uniform_mismatch|GP50|Cluster Recall@100|43/215/17|0.797008|0.604294|+0.192715 [+0.133794, +0.249137]|29/7/7|PPO-MD/MD-S1 -0.200000|
|flat_uniform_mismatch|严格无历史|Cluster Recall@100|43/215/17|0.797008|0.581702|+0.215307 [+0.154536, +0.271252]|30/8/5|COptiDICE/MD-S2 -0.200000|
|flat_uniform_mismatch|本文完整历史|Cluster Recall@100|43/215/17|0.797008|0.805355|-0.008347 [-0.044420, +0.025347]|16/9/18|PPO-MD/MD-S1 -0.366667|
|flat_uniform_mismatch|flat_uniform_full|Cluster Recall@100|43/215/17|0.797008|0.853702|-0.056694 [-0.083327, -0.029763]|6/14/23|PPO-MD/MD-S1 -0.366667|
|online_rank_rss_mismatch|full_var_lq_mismatch|Cluster Recall@100|43/215/17|0.794237|0.777169|+0.017068 [+0.003209, +0.034687]|10/27/6|Linear-MPC/cut_in_onset -0.053333|
|online_rank_rss_mismatch|HyperBO 错配|Cluster Recall@100|43/215/17|0.794237|0.767089|+0.027148 [-0.029912, +0.109212]|18/6/19|CBF-QP/MD-S3 -0.285714|
|online_rank_rss_mismatch|ATSLG 错配|Cluster Recall@100|43/215/17|0.794237|0.715794|+0.078442 [+0.045326, +0.110719]|25/8/10|PPO-MD/MD-S1 -0.300000|
|online_rank_rss_mismatch|GP50|Cluster Recall@100|43/215/17|0.794237|0.604294|+0.189943 [+0.132158, +0.244376]|31/7/5|PPO-MD/MD-S1 -0.333333|
|online_rank_rss_mismatch|严格无历史|Cluster Recall@100|43/215/17|0.794237|0.581702|+0.212535 [+0.151768, +0.266918]|34/4/5|PPO-MD/MD-S1 -0.333333|
|online_rank_rss_mismatch|本文完整历史|Cluster Recall@100|43/215/17|0.794237|0.805355|-0.011118 [-0.047668, +0.023669]|14/8/21|PPO-MD/MD-S1 -0.500000|
|online_rank_rss_mismatch|online_rank_rss_full|Cluster Recall@100|43/215/17|0.794237|0.837436|-0.043199 [-0.078345, -0.005114]|8/13/22|PPO-MD/MD-S1 -0.500000|
|HyperBO 错配|HyperBO 完整历史|Cluster Recall@100|43/215/17|0.767089|0.862888|-0.095798 [-0.188668, -0.020553]|13/5/25|CL-PPO/MD-S2 -0.727273|
|ATSLG 错配|ATSLG 完整历史|Cluster Recall@100|43/215/17|0.715794|0.732715|-0.016921 [-0.039317, +0.004076]|10/17/16|COptiDICE/MD-S2 -0.457143|
|full_var_lq_mismatch|full_var_lq_full|Cluster Recall@100|43/215/17|0.777169|0.778146|-0.000978 [-0.042930, +0.040312]|14/14/15|PPO-MD/MD-S1 -0.500000|
|本文错配|flat_uniform_mismatch|NLL|43/215/17|0.141054|0.137094|+0.003960 [+0.002735, +0.005097]|8/0/35|PPO-MD/MD-S4 +0.008457|
|本文错配|online_rank_rss_mismatch|NLL|43/215/17|0.141054|0.136844|+0.004210 [+0.003237, +0.005189]|4/0/39|CBF-QP/MD-S3 +0.015403|
|本文错配|full_var_lq_mismatch|NLL|43/215/17|0.141054|0.141054|+0.000000 [+0.000000, +0.000000]|0/43/0|CBF-QP/MD-S1 +0.000000|
|本文错配|HyperBO 错配|NLL|43/215/17|0.141054|0.272006|-0.130952 [-0.235248, -0.051749]|37/0/6|CBF-QP/MD-S1 +0.038689|
|本文错配|ATSLG 错配|NLL|43/215/17|0.141054|0.174828|-0.033774 [-0.058750, -0.011584]|27/0/16|COptiDICE/MD-S4 +0.074086|
|本文错配|GP50|NLL|43/215/17|0.141054|0.217134|-0.076080 [-0.116529, -0.034997]|28/0/15|COptiDICE/MD-S4 +0.102677|
|本文错配|严格无历史|NLL|43/215/17|0.141054|0.306062|-0.165009 [-0.206578, -0.123213]|38/0/5|Macro-DQN/MD-S4 +0.022896|
|本文错配|本文完整历史|NLL|43/215/17|0.141054|0.109908|+0.031146 [+0.011990, +0.053740]|5/0/38|COptiDICE/MD-S4 +0.215116|
|flat_uniform_mismatch|online_rank_rss_mismatch|NLL|43/215/17|0.137094|0.136844|+0.000250 [-0.001002, +0.001646]|24/0/19|COptiDICE/MD-S1 +0.012379|
|flat_uniform_mismatch|full_var_lq_mismatch|NLL|43/215/17|0.137094|0.141054|-0.003960 [-0.005097, -0.002735]|35/0/8|CCPPO/MD-S1 +0.006010|
|flat_uniform_mismatch|HyperBO 错配|NLL|43/215/17|0.137094|0.272006|-0.134912 [-0.238079, -0.056619]|37/0/6|CBF-QP/MD-S1 +0.038133|
|flat_uniform_mismatch|ATSLG 错配|NLL|43/215/17|0.137094|0.174828|-0.037734 [-0.063421, -0.014731]|27/0/16|COptiDICE/MD-S4 +0.067043|
|flat_uniform_mismatch|GP50|NLL|43/215/17|0.137094|0.217134|-0.080040 [-0.121379, -0.038250]|28/0/15|COptiDICE/MD-S4 +0.095634|
|flat_uniform_mismatch|严格无历史|NLL|43/215/17|0.137094|0.306062|-0.168969 [-0.211515, -0.126301]|38/0/5|Macro-DQN/MD-S4 +0.015181|
|flat_uniform_mismatch|本文完整历史|NLL|43/215/17|0.137094|0.109908|+0.027186 [+0.007325, +0.050473]|17/0/26|COptiDICE/MD-S4 +0.208073|
|flat_uniform_mismatch|flat_uniform_full|NLL|43/215/17|0.137094|0.104178|+0.032915 [+0.013630, +0.055663]|5/0/38|COptiDICE/MD-S4 +0.210695|
|online_rank_rss_mismatch|full_var_lq_mismatch|NLL|43/215/17|0.136844|0.141054|-0.004210 [-0.005189, -0.003237]|39/0/4|Macro-DQN/MD-S4 +0.005859|
|online_rank_rss_mismatch|HyperBO 错配|NLL|43/215/17|0.136844|0.272006|-0.135162 [-0.239471, -0.056147]|37/0/6|CBF-QP/MD-S1 +0.030964|
|online_rank_rss_mismatch|ATSLG 错配|NLL|43/215/17|0.136844|0.174828|-0.037985 [-0.063068, -0.015694]|27/0/16|Macro-DQN/MD-S4 +0.073534|
|online_rank_rss_mismatch|GP50|NLL|43/215/17|0.136844|0.217134|-0.080290 [-0.120877, -0.038936]|28/0/15|COptiDICE/MD-S4 +0.100876|
|online_rank_rss_mismatch|严格无历史|NLL|43/215/17|0.136844|0.306062|-0.169219 [-0.210967, -0.127133]|38/0/5|Macro-DQN/MD-S4 +0.028754|
|online_rank_rss_mismatch|本文完整历史|NLL|43/215/17|0.136844|0.109908|+0.026935 [+0.007591, +0.049585]|16/0/27|COptiDICE/MD-S4 +0.213315|
|online_rank_rss_mismatch|online_rank_rss_full|NLL|43/215/17|0.136844|0.104503|+0.032341 [+0.013333, +0.054707]|6/0/37|COptiDICE/MD-S4 +0.213850|
|HyperBO 错配|HyperBO 完整历史|NLL|43/215/17|0.272006|0.161999|+0.110007 [+0.018895, +0.221609]|15/0/28|COptiDICE/MD-S1 +1.645283|
|ATSLG 错配|ATSLG 完整历史|NLL|43/215/17|0.174828|0.159387|+0.015441 [-0.007073, +0.035305]|8/0/35|COptiDICE/MD-S2 +0.146994|
|full_var_lq_mismatch|full_var_lq_full|NLL|43/215/17|0.141054|0.109908|+0.031146 [+0.011990, +0.053740]|5/0/38|COptiDICE/MD-S4 +0.215116|
|本文错配|flat_uniform_mismatch|Brier|43/215/17|0.034854|0.034109|+0.000745 [+0.000500, +0.001035]|12/0/31|COptiDICE/MD-S2 +0.003342|
|本文错配|online_rank_rss_mismatch|Brier|43/215/17|0.034854|0.033930|+0.000924 [+0.000564, +0.001306]|7/0/36|PPO-MD/MD-S2 +0.004622|
|本文错配|full_var_lq_mismatch|Brier|43/215/17|0.034854|0.034854|+0.000000 [+0.000000, +0.000000]|0/43/0|CBF-QP/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Brier|43/215/17|0.034854|0.049520|-0.014666 [-0.019450, -0.010233]|38/0/5|CBF-QP/MD-S1 +0.006448|
|本文错配|ATSLG 错配|Brier|43/215/17|0.034854|0.046271|-0.011417 [-0.018797, -0.005032]|31/0/12|COptiDICE/MD-S4 +0.013802|
|本文错配|GP50|Brier|43/215/17|0.034854|0.056778|-0.021925 [-0.033932, -0.009919]|27/0/16|COptiDICE/MD-S4 +0.027643|
|本文错配|严格无历史|Brier|43/215/17|0.034854|0.078880|-0.044026 [-0.056613, -0.031564]|38/0/5|PPO-MD/MD-S4 +0.006725|
|本文错配|本文完整历史|Brier|43/215/17|0.034854|0.026964|+0.007890 [+0.003048, +0.013744]|8/0/35|COptiDICE/MD-S4 +0.063404|
|flat_uniform_mismatch|online_rank_rss_mismatch|Brier|43/215/17|0.034109|0.033930|+0.000179 [-0.000149, +0.000585]|24/0/19|CBF-QP/MD-S3 +0.004104|
|flat_uniform_mismatch|full_var_lq_mismatch|Brier|43/215/17|0.034109|0.034854|-0.000745 [-0.001035, -0.000500]|31/0/12|COptiDICE/MD-S1 +0.001320|
|flat_uniform_mismatch|HyperBO 错配|Brier|43/215/17|0.034109|0.049520|-0.015411 [-0.020213, -0.010889]|38/0/5|CBF-QP/MD-S1 +0.007728|
|flat_uniform_mismatch|ATSLG 错配|Brier|43/215/17|0.034109|0.046271|-0.012162 [-0.019495, -0.005869]|30/0/13|PPO-MD/MD-S3 +0.012974|
|flat_uniform_mismatch|GP50|Brier|43/215/17|0.034109|0.056778|-0.022669 [-0.034594, -0.010749]|27/0/16|COptiDICE/MD-S4 +0.025431|
|flat_uniform_mismatch|严格无历史|Brier|43/215/17|0.034109|0.078880|-0.044771 [-0.057321, -0.032374]|38/0/5|PPO-MD/MD-S4 +0.004080|
|flat_uniform_mismatch|本文完整历史|Brier|43/215/17|0.034109|0.026964|+0.007145 [+0.002434, +0.012874]|17/0/26|COptiDICE/MD-S4 +0.061192|
|flat_uniform_mismatch|flat_uniform_full|Brier|43/215/17|0.034109|0.026386|+0.007723 [+0.003099, +0.013341]|7/0/36|COptiDICE/MD-S4 +0.061663|
|online_rank_rss_mismatch|full_var_lq_mismatch|Brier|43/215/17|0.033930|0.034854|-0.000924 [-0.001306, -0.000564]|36/0/7|Macro-DQN/MD-S4 +0.001519|
|online_rank_rss_mismatch|HyperBO 错配|Brier|43/215/17|0.033930|0.049520|-0.015590 [-0.020324, -0.011177]|38/0/5|CCPPO/MD-S3 +0.004805|
|online_rank_rss_mismatch|ATSLG 错配|Brier|43/215/17|0.033930|0.046271|-0.012341 [-0.019619, -0.006112]|31/0/12|COptiDICE/MD-S4 +0.013091|
|online_rank_rss_mismatch|GP50|Brier|43/215/17|0.033930|0.056778|-0.022849 [-0.034666, -0.011008]|26/0/17|COptiDICE/MD-S4 +0.026932|
|online_rank_rss_mismatch|严格无历史|Brier|43/215/17|0.033930|0.078880|-0.044950 [-0.057351, -0.032652]|38/0/5|Macro-DQN/MD-S4 +0.007177|
|online_rank_rss_mismatch|本文完整历史|Brier|43/215/17|0.033930|0.026964|+0.006966 [+0.002232, +0.012627]|14/0/29|COptiDICE/MD-S4 +0.062693|
|online_rank_rss_mismatch|online_rank_rss_full|Brier|43/215/17|0.033930|0.026055|+0.007875 [+0.003200, +0.013531]|6/0/37|COptiDICE/MD-S4 +0.062732|
|HyperBO 错配|HyperBO 完整历史|Brier|43/215/17|0.049520|0.039429|+0.010092 [+0.001860, +0.019431]|15/0/28|COptiDICE/MD-S4 +0.073953|
|ATSLG 错配|ATSLG 完整历史|Brier|43/215/17|0.046271|0.040831|+0.005440 [-0.001031, +0.011052]|9/0/34|COptiDICE/MD-S2 +0.050970|
|full_var_lq_mismatch|full_var_lq_full|Brier|43/215/17|0.034854|0.026964|+0.007890 [+0.003048, +0.013744]|8/0/35|COptiDICE/MD-S4 +0.063404|
|本文错配|flat_uniform_mismatch|Top20|43/215/17|13.233333|13.526471|-0.293137 [-0.599020, -0.033333]|8/17/18|COptiDICE/MD-S2 -4.600000|
|本文错配|online_rank_rss_mismatch|Top20|43/215/17|13.233333|13.348039|-0.114706 [-0.419608, +0.220588]|10/15/18|COptiDICE/MD-S2 -4.200000|
|本文错配|full_var_lq_mismatch|Top20|43/215/17|13.233333|13.233333|+0.000000 [+0.000000, +0.000000]|0/43/0|CBF-QP/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Top20|43/215/17|13.233333|12.861765|+0.371569 [-0.282402, +1.016667]|26/2/15|PPO-MD/MD-S3 -7.800000|
|本文错配|ATSLG 错配|Top20|43/215/17|13.233333|12.748039|+0.485294 [-0.198039, +1.290196]|18/10/15|PPO-MD/MD-S3 -5.800000|
|本文错配|GP50|Top20|43/215/17|13.233333|12.260784|+0.972549 [-1.615711, +3.310784]|21/2/20|PPO-MD/MD-S2 -14.000000|
|本文错配|严格无历史|Top20|43/215/17|13.233333|10.708824|+2.524510 [-0.564730, +5.329412]|21/1/21|PPO-MD/MD-S2 -14.800000|
|本文错配|本文完整历史|Top20|43/215/17|13.233333|15.688235|-2.454902 [-4.258848, -0.975417]|8/10/25|PPO-MD/MD-S2 -13.800000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Top20|43/215/17|13.526471|13.348039|+0.178431 [-0.084314, +0.471593]|15/16/12|CBF-QP/MD-S3 -3.200000|
|flat_uniform_mismatch|full_var_lq_mismatch|Top20|43/215/17|13.526471|13.233333|+0.293137 [+0.033333, +0.599020]|18/17/8|CBF-QP/MD-S1 -0.800000|
|flat_uniform_mismatch|HyperBO 错配|Top20|43/215/17|13.526471|12.861765|+0.664706 [+0.125490, +1.231373]|26/4/13|CBF-QP/MD-S1 -6.600000|
|flat_uniform_mismatch|ATSLG 错配|Top20|43/215/17|13.526471|12.748039|+0.778431 [+0.182353, +1.485294]|20/11/12|COptiDICE/MD-S3 -4.600000|
|flat_uniform_mismatch|GP50|Top20|43/215/17|13.526471|12.260784|+1.265686 [-1.087328, +3.371593]|21/1/21|PPO-MD/MD-S2 -12.000000|
|flat_uniform_mismatch|严格无历史|Top20|43/215/17|13.526471|10.708824|+2.817647 [-0.045245, +5.421593]|21/1/21|PPO-MD/MD-S2 -12.800000|
|flat_uniform_mismatch|本文完整历史|Top20|43/215/17|13.526471|15.688235|-2.161765 [-3.723529, -0.858799]|8/11/24|IDM-MOBIL/cut_out_rear_gap -11.800000|
|flat_uniform_mismatch|flat_uniform_full|Top20|43/215/17|13.526471|15.700980|-2.174510 [-3.767672, -0.849951]|9/10/24|PPO-MD/MD-S2 -12.000000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Top20|43/215/17|13.348039|13.233333|+0.114706 [-0.220588, +0.419608]|18/15/10|Decision-Transformer/cut_out_rear_gap -5.600000|
|online_rank_rss_mismatch|HyperBO 错配|Top20|43/215/17|13.348039|12.861765|+0.486275 [+0.024485, +0.945098]|23/4/16|PPO-MD/MD-S3 -8.000000|
|online_rank_rss_mismatch|ATSLG 错配|Top20|43/215/17|13.348039|12.748039|+0.600000 [-0.144118, +1.473603]|20/10/13|Decision-Transformer/cut_out_rear_gap -6.200000|
|online_rank_rss_mismatch|GP50|Top20|43/215/17|13.348039|12.260784|+1.087255 [-1.329436, +3.239240]|20/1/22|PPO-MD/MD-S3 -13.000000|
|online_rank_rss_mismatch|严格无历史|Top20|43/215/17|13.348039|10.708824|+2.639216 [-0.266667, +5.269608]|21/1/21|PPO-MD/MD-S2 -12.800000|
|online_rank_rss_mismatch|本文完整历史|Top20|43/215/17|13.348039|15.688235|-2.340196 [-4.017647, -0.904853]|8/12/23|IDM-MOBIL/cut_out_rear_gap -13.200000|
|online_rank_rss_mismatch|online_rank_rss_full|Top20|43/215/17|13.348039|15.635294|-2.287255 [-4.033431, -0.797034]|10/10/23|IDM-MOBIL/cut_out_rear_gap -12.400000|
|HyperBO 错配|HyperBO 完整历史|Top20|43/215/17|12.861765|14.366667|-1.504902 [-3.684363, +0.251961]|18/5/20|PPO-MD/MD-S4 -16.400000|
|ATSLG 错配|ATSLG 完整历史|Top20|43/215/17|12.748039|14.582353|-1.834314 [-3.541225, -0.530368]|9/13/21|COptiDICE/MD-S2 -15.800000|
|full_var_lq_mismatch|full_var_lq_full|Top20|43/215/17|13.233333|15.688235|-2.454902 [-4.258848, -0.975417]|8/10/25|PPO-MD/MD-S2 -13.800000|
|本文错配|flat_uniform_mismatch|首次越线步数|43/215/17|84.826471|103.182353|-18.355882 [-32.768824, -4.190956]|24/0/19|Macro-DQN/MD-S3 +63.800000|
|本文错配|online_rank_rss_mismatch|首次越线步数|43/215/17|84.826471|86.296078|-1.469608 [-9.065833, +8.861985]|19/9/15|IDM-MD/MD-S4 +70.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|首次越线步数|43/215/17|103.182353|86.296078|+16.886275 [+1.556569, +33.129510]|20/0/23|UCT/cut_in_onset +100.800000|
|本文错配|flat_uniform_mismatch|未越线比例|43/215/17|0.011765|0.296078|-0.284314 [-0.419608, -0.156863]|14/29/0|CBF-QP/MD-S1 +0.000000|
|本文错配|online_rank_rss_mismatch|未越线比例|43/215/17|0.011765|0.107843|-0.096078 [-0.239216, +0.007843]|4/38/1|IDM-MD/MD-S2 +0.400000|
|flat_uniform_mismatch|online_rank_rss_mismatch|未越线比例|43/215/17|0.296078|0.107843|+0.188235 [+0.068627, +0.331373]|2/29/12|IDM-MD/MD-S4 +1.000000|

## 平台 B 规划及非学习型

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|本文错配|flat_uniform_mismatch|AURC|8/40/3|0.682741|0.681711|+0.001030 [-0.000266, +0.003059]|3/1/4|CBF-QP/MD-S4 -0.005527|
|本文错配|online_rank_rss_mismatch|AURC|8/40/3|0.682741|0.682680|+0.000061 [-0.001067, +0.001410]|3/1/4|CBF-QP/MD-S4 -0.005156|
|本文错配|full_var_lq_mismatch|AURC|8/40/3|0.682741|0.681287|+0.001454 [-0.000494, +0.004878]|4/1/3|CBF-QP/MD-S4 -0.004375|
|本文错配|HyperBO 错配|AURC|8/40/3|0.682741|0.649536|+0.033206 [+0.006523, +0.064719]|6/1/1|CBF-QP/MD-S3 -0.010309|
|本文错配|ATSLG 错配|AURC|8/40/3|0.682741|0.611614|+0.071127 [+0.046746, +0.090304]|7/1/0|IDM-MD/MD-S4 +0.000000|
|本文错配|GP50|AURC|8/40/3|0.682741|0.603105|+0.079636 [+0.058908, +0.100335]|7/1/0|IDM-MD/MD-S4 +0.000000|
|本文错配|严格无历史|AURC|8/40/3|0.682741|0.593472|+0.089269 [+0.075065, +0.103811]|7/1/0|IDM-MD/MD-S4 +0.000000|
|本文错配|本文完整历史|AURC|8/40/3|0.682741|0.690903|-0.008162 [-0.013330, -0.000776]|2/1/5|CBF-QP/MD-S1 -0.032793|
|flat_uniform_mismatch|online_rank_rss_mismatch|AURC|8/40/3|0.681711|0.682680|-0.000969 [-0.004126, +0.001113]|3/1/4|CBF-QP/MD-S1 -0.011034|
|flat_uniform_mismatch|full_var_lq_mismatch|AURC|8/40/3|0.681711|0.681287|+0.000424 [-0.003553, +0.004582]|4/1/3|CBF-QP/MD-S1 -0.013410|
|flat_uniform_mismatch|HyperBO 错配|AURC|8/40/3|0.681711|0.649536|+0.032176 [+0.006789, +0.064422]|6/1/1|CBF-QP/MD-S3 -0.014552|
|flat_uniform_mismatch|ATSLG 错配|AURC|8/40/3|0.681711|0.611614|+0.070097 [+0.047011, +0.090007]|7/1/0|IDM-MD/MD-S4 +0.000000|
|flat_uniform_mismatch|GP50|AURC|8/40/3|0.681711|0.603105|+0.078606 [+0.059174, +0.100038]|7/1/0|IDM-MD/MD-S4 +0.000000|
|flat_uniform_mismatch|严格无历史|AURC|8/40/3|0.681711|0.593472|+0.088239 [+0.075330, +0.100752]|7/1/0|IDM-MD/MD-S4 +0.000000|
|flat_uniform_mismatch|本文完整历史|AURC|8/40/3|0.681711|0.690903|-0.009192 [-0.013627, -0.000510]|2/1/5|CBF-QP/MD-S1 -0.046466|
|flat_uniform_mismatch|flat_uniform_full|AURC|8/40/3|0.681711|0.690457|-0.008746 [-0.013550, -0.000625]|2/1/5|CBF-QP/MD-S1 -0.046173|
|online_rank_rss_mismatch|full_var_lq_mismatch|AURC|8/40/3|0.682680|0.681287|+0.001393 [+0.000136, +0.003469]|5/1/2|CBF-QP/MD-S1 -0.002377|
|online_rank_rss_mismatch|HyperBO 错配|AURC|8/40/3|0.682680|0.649536|+0.033144 [+0.006681, +0.063309]|6/1/1|CBF-QP/MD-S3 -0.010432|
|online_rank_rss_mismatch|ATSLG 错配|AURC|8/40/3|0.682680|0.611614|+0.071066 [+0.046904, +0.088894]|7/1/0|IDM-MD/MD-S4 +0.000000|
|online_rank_rss_mismatch|GP50|AURC|8/40/3|0.682680|0.603105|+0.079575 [+0.059066, +0.098925]|7/1/0|IDM-MD/MD-S4 +0.000000|
|online_rank_rss_mismatch|严格无历史|AURC|8/40/3|0.682680|0.593472|+0.089208 [+0.075223, +0.104878]|7/1/0|IDM-MD/MD-S4 +0.000000|
|online_rank_rss_mismatch|本文完整历史|AURC|8/40/3|0.682680|0.690903|-0.008223 [-0.014740, -0.000618]|2/1/5|CBF-QP/MD-S1 -0.035432|
|online_rank_rss_mismatch|online_rank_rss_full|AURC|8/40/3|0.682680|0.690059|-0.007379 [-0.010439, -0.001688]|2/1/5|CBF-QP/MD-S1 -0.037623|
|HyperBO 错配|HyperBO 完整历史|AURC|8/40/3|0.649536|0.630369|+0.019167 [+0.003312, +0.047889]|5/1/2|CBF-QP/MD-S3 -0.062191|
|ATSLG 错配|ATSLG 完整历史|AURC|8/40/3|0.611614|0.624091|-0.012476 [-0.016165, -0.009504]|1/1/6|CBF-QP/MD-S1 -0.024213|
|full_var_lq_mismatch|full_var_lq_full|AURC|8/40/3|0.681287|0.691229|-0.009942 [-0.018007, -0.000898]|2/1/5|CBF-QP/MD-S1 -0.036975|
|本文错配|flat_uniform_mismatch|Oracle 归一化效率|8/40/3|0.802286|0.801052|+0.001234 [-0.000316, +0.003643]|3/1/4|CBF-QP/MD-S4 -0.006090|
|本文错配|online_rank_rss_mismatch|Oracle 归一化效率|8/40/3|0.802286|0.802208|+0.000078 [-0.001233, +0.001654]|3/1/4|CBF-QP/MD-S4 -0.005681|
|本文错配|full_var_lq_mismatch|Oracle 归一化效率|8/40/3|0.802286|0.800714|+0.001573 [-0.000517, +0.005260]|4/1/3|CBF-QP/MD-S4 -0.004820|
|本文错配|HyperBO 错配|Oracle 归一化效率|8/40/3|0.802286|0.765402|+0.036884 [+0.007755, +0.070171]|6/1/1|CBF-QP/MD-S3 -0.012004|
|本文错配|ATSLG 错配|Oracle 归一化效率|8/40/3|0.802286|0.721183|+0.081103 [+0.055573, +0.095994]|7/1/0|IDM-MD/MD-S4 +0.000000|
|本文错配|GP50|Oracle 归一化效率|8/40/3|0.802286|0.710555|+0.091731 [+0.070032, +0.107161]|7/1/0|IDM-MD/MD-S4 +0.000000|
|本文错配|严格无历史|Oracle 归一化效率|8/40/3|0.802286|0.698590|+0.103697 [+0.089239, +0.127292]|7/1/0|IDM-MD/MD-S4 +0.000000|
|本文错配|本文完整历史|Oracle 归一化效率|8/40/3|0.802286|0.811607|-0.009321 [-0.013974, -0.000922]|2/1/5|CBF-QP/MD-S1 -0.038185|
|flat_uniform_mismatch|online_rank_rss_mismatch|Oracle 归一化效率|8/40/3|0.801052|0.802208|-0.001156 [-0.004875, +0.001279]|3/1/4|CBF-QP/MD-S1 -0.012848|
|flat_uniform_mismatch|full_var_lq_mismatch|Oracle 归一化效率|8/40/3|0.801052|0.800714|+0.000339 [-0.004160, +0.004885]|4/1/3|CBF-QP/MD-S1 -0.015615|
|flat_uniform_mismatch|HyperBO 错配|Oracle 归一化效率|8/40/3|0.801052|0.765402|+0.035650 [+0.008071, +0.069796]|6/1/1|CBF-QP/MD-S3 -0.016945|
|flat_uniform_mismatch|ATSLG 错配|Oracle 归一化效率|8/40/3|0.801052|0.721183|+0.079869 [+0.055889, +0.095619]|7/1/0|IDM-MD/MD-S4 +0.000000|
|flat_uniform_mismatch|GP50|Oracle 归一化效率|8/40/3|0.801052|0.710555|+0.090497 [+0.070348, +0.106786]|7/1/0|IDM-MD/MD-S4 +0.000000|
|flat_uniform_mismatch|严格无历史|Oracle 归一化效率|8/40/3|0.801052|0.698590|+0.102463 [+0.089555, +0.123649]|7/1/0|IDM-MD/MD-S4 +0.000000|
|flat_uniform_mismatch|本文完整历史|Oracle 归一化效率|8/40/3|0.801052|0.811607|-0.010555 [-0.016709, -0.000606]|2/1/5|CBF-QP/MD-S1 -0.054106|
|flat_uniform_mismatch|flat_uniform_full|Oracle 归一化效率|8/40/3|0.801052|0.811102|-0.010049 [-0.015175, -0.000743]|2/1/5|CBF-QP/MD-S1 -0.053765|
|online_rank_rss_mismatch|full_var_lq_mismatch|Oracle 归一化效率|8/40/3|0.802208|0.800714|+0.001495 [+0.000162, +0.003606]|5/1/2|CBF-QP/MD-S1 -0.002767|
|online_rank_rss_mismatch|HyperBO 错配|Oracle 归一化效率|8/40/3|0.802208|0.765402|+0.036806 [+0.007943, +0.068517]|6/1/1|CBF-QP/MD-S3 -0.012147|
|online_rank_rss_mismatch|ATSLG 错配|Oracle 归一化效率|8/40/3|0.802208|0.721183|+0.081025 [+0.055761, +0.094340]|7/1/0|IDM-MD/MD-S4 +0.000000|
|online_rank_rss_mismatch|GP50|Oracle 归一化效率|8/40/3|0.802208|0.710555|+0.091653 [+0.070219, +0.105506]|7/1/0|IDM-MD/MD-S4 +0.000000|
|online_rank_rss_mismatch|严格无历史|Oracle 归一化效率|8/40/3|0.802208|0.698590|+0.103619 [+0.089427, +0.128525]|7/1/0|IDM-MD/MD-S4 +0.000000|
|online_rank_rss_mismatch|本文完整历史|Oracle 归一化效率|8/40/3|0.802208|0.811607|-0.009399 [-0.015629, -0.000734]|2/1/5|CBF-QP/MD-S1 -0.041258|
|online_rank_rss_mismatch|online_rank_rss_full|Oracle 归一化效率|8/40/3|0.802208|0.810791|-0.008583 [-0.012697, -0.002007]|2/1/5|CBF-QP/MD-S1 -0.043810|
|HyperBO 错配|HyperBO 完整历史|Oracle 归一化效率|8/40/3|0.765402|0.743639|+0.021763 [+0.003937, +0.053639]|5/1/2|CBF-QP/MD-S3 -0.072417|
|ATSLG 错配|ATSLG 完整历史|Oracle 归一化效率|8/40/3|0.721183|0.735292|-0.014109 [-0.017754, -0.011299]|1/1/6|CBF-QP/MD-S1 -0.028194|
|full_var_lq_mismatch|full_var_lq_full|Oracle 归一化效率|8/40/3|0.800714|0.812009|-0.011295 [-0.019033, -0.001068]|2/1/5|CBF-QP/MD-S1 -0.043055|
|本文错配|flat_uniform_mismatch|R(100)|8/40/3|0.766880|0.762518|+0.004362 [+0.000000, +0.010000]|3/5/0|CBF-QP/MD-S3 +0.000000|
|本文错配|online_rank_rss_mismatch|R(100)|8/40/3|0.766880|0.767844|-0.000964 [-0.001741, -0.000000]|1/4/3|CBF-QP/MD-S4 -0.006250|
|本文错配|full_var_lq_mismatch|R(100)|8/40/3|0.766880|0.765597|+0.001284 [-0.001149, +0.005000]|2/5/1|IDM-MD/MD-S2 -0.002299|
|本文错配|HyperBO 错配|R(100)|8/40/3|0.766880|0.748770|+0.018110 [-0.004598, +0.030556]|5/1/2|CBF-QP/MD-S3 -0.061728|
|本文错配|ATSLG 错配|R(100)|8/40/3|0.766880|0.684797|+0.082083 [+0.062778, +0.101863]|7/1/0|IDM-MD/MD-S4 +0.000000|
|本文错配|GP50|R(100)|8/40/3|0.766880|0.660787|+0.106093 [+0.073333, +0.128736]|7/1/0|IDM-MD/MD-S4 +0.000000|
|本文错配|严格无历史|R(100)|8/40/3|0.766880|0.646354|+0.120526 [+0.077222, +0.142529]|7/1/0|IDM-MD/MD-S4 +0.000000|
|本文错配|本文完整历史|R(100)|8/40/3|0.766880|0.762019|+0.004862 [-0.009783, +0.026667]|3/2/3|CBF-QP/MD-S1 -0.079012|
|flat_uniform_mismatch|online_rank_rss_mismatch|R(100)|8/40/3|0.762518|0.767844|-0.005326 [-0.010000, -0.001149]|1/2/5|CBF-QP/MD-S1 -0.014815|
|flat_uniform_mismatch|full_var_lq_mismatch|R(100)|8/40/3|0.762518|0.765597|-0.003079 [-0.005000, -0.001149]|0/4/4|CBF-QP/MD-S1 -0.012346|
|flat_uniform_mismatch|HyperBO 错配|R(100)|8/40/3|0.762518|0.748770|+0.013748 [-0.004598, +0.025285]|5/1/2|CBF-QP/MD-S3 -0.061728|
|flat_uniform_mismatch|ATSLG 错配|R(100)|8/40/3|0.762518|0.684797|+0.077721 [+0.052778, +0.098776]|6/1/1|Frenet-Lattice/MD-S4 -0.005556|
|flat_uniform_mismatch|GP50|R(100)|8/40/3|0.762518|0.660787|+0.101731 [+0.063333, +0.128736]|7/1/0|IDM-MD/MD-S4 +0.000000|
|flat_uniform_mismatch|严格无历史|R(100)|8/40/3|0.762518|0.646354|+0.116164 [+0.067222, +0.142529]|7/1/0|IDM-MD/MD-S4 +0.000000|
|flat_uniform_mismatch|本文完整历史|R(100)|8/40/3|0.762518|0.762019|+0.000499 [-0.012870, +0.016667]|3/1/4|CBF-QP/MD-S1 -0.091358|
|flat_uniform_mismatch|flat_uniform_full|R(100)|8/40/3|0.762518|0.760295|+0.002223 [-0.010236, +0.018056]|3/1/4|CBF-QP/MD-S1 -0.088889|
|online_rank_rss_mismatch|full_var_lq_mismatch|R(100)|8/40/3|0.767844|0.765597|+0.002247 [+0.000000, +0.005000]|4/3/1|CBF-QP/MD-S2 -0.001754|
|online_rank_rss_mismatch|HyperBO 错配|R(100)|8/40/3|0.767844|0.748770|+0.019073 [-0.003448, +0.030556]|5/1/2|CBF-QP/MD-S3 -0.061728|
|online_rank_rss_mismatch|ATSLG 错配|R(100)|8/40/3|0.767844|0.684797|+0.083047 [+0.062778, +0.103604]|7/1/0|IDM-MD/MD-S4 +0.000000|
|online_rank_rss_mismatch|GP50|R(100)|8/40/3|0.767844|0.660787|+0.107057 [+0.073333, +0.129885]|7/1/0|IDM-MD/MD-S4 +0.000000|
|online_rank_rss_mismatch|严格无历史|R(100)|8/40/3|0.767844|0.646354|+0.121490 [+0.077222, +0.143678]|7/1/0|IDM-MD/MD-S4 +0.000000|
|online_rank_rss_mismatch|本文完整历史|R(100)|8/40/3|0.767844|0.762019|+0.005825 [-0.008042, +0.026667]|3/2/3|CBF-QP/MD-S1 -0.076543|
|online_rank_rss_mismatch|online_rank_rss_full|R(100)|8/40/3|0.767844|0.763612|+0.004232 [-0.010992, +0.021389]|5/1/2|CBF-QP/MD-S1 -0.086420|
|HyperBO 错配|HyperBO 完整历史|R(100)|8/40/3|0.748770|0.702106|+0.046664 [+0.004598, +0.106944]|4/2/2|CBF-QP/MD-S3 -0.074074|
|ATSLG 错配|ATSLG 完整历史|R(100)|8/40/3|0.684797|0.684768|+0.000029 [-0.013793, +0.016667]|3/1/4|IDM-MD/MD-S2 -0.027586|
|full_var_lq_mismatch|full_var_lq_full|R(100)|8/40/3|0.765597|0.762001|+0.003596 [-0.010400, +0.018889]|4/1/3|CBF-QP/MD-S1 -0.088889|
|本文错配|flat_uniform_mismatch|R_UU(100)|8/40/3|0.769652|0.766007|+0.003644 [+0.000693, +0.007143]|4/2/2|CBF-QP/MD-S4 -0.003774|
|本文错配|online_rank_rss_mismatch|R_UU(100)|8/40/3|0.769652|0.770772|-0.001120 [-0.003872, +0.000693]|3/1/4|CBF-QP/MD-S2 -0.011940|
|本文错配|full_var_lq_mismatch|R_UU(100)|8/40/3|0.769652|0.769017|+0.000634 [-0.003181, +0.005085]|2/4/2|CBF-QP/MD-S1 -0.008163|
|本文错配|HyperBO 错配|R_UU(100)|8/40/3|0.769652|0.743143|+0.026508 [-0.016495, +0.050605]|5/1/2|CBF-QP/MD-S3 -0.052000|
|本文错配|ATSLG 错配|R_UU(100)|8/40/3|0.769652|0.689368|+0.080284 [+0.056239, +0.093826]|7/0/1|IDM-MD/MD-S4 -0.018557|
|本文错配|GP50|R_UU(100)|8/40/3|0.769652|0.658802|+0.110850 [+0.097276, +0.123506]|7/0/1|IDM-MD/MD-S4 -0.024742|
|本文错配|严格无历史|R_UU(100)|8/40/3|0.769652|0.636988|+0.132663 [+0.120763, +0.151348]|7/0/1|IDM-MD/MD-S4 -0.010309|
|本文错配|本文完整历史|R_UU(100)|8/40/3|0.769652|0.760915|+0.008737 [-0.006203, +0.028571]|4/1/3|CBF-QP/MD-S1 -0.053061|
|flat_uniform_mismatch|online_rank_rss_mismatch|R_UU(100)|8/40/3|0.766007|0.770772|-0.004765 [-0.007324, +0.000000]|1/2/5|Frenet-Lattice/MD-S2 -0.021429|
|flat_uniform_mismatch|full_var_lq_mismatch|R_UU(100)|8/40/3|0.766007|0.769017|-0.003010 [-0.006279, -0.000693]|3/0/5|CBF-QP/MD-S1 -0.016327|
|flat_uniform_mismatch|HyperBO 错配|R_UU(100)|8/40/3|0.766007|0.743143|+0.022864 [-0.017188, +0.043462]|5/0/3|CBF-QP/MD-S3 -0.060000|
|flat_uniform_mismatch|ATSLG 错配|R_UU(100)|8/40/3|0.766007|0.689368|+0.076640 [+0.055546, +0.087690]|7/0/1|IDM-MD/MD-S4 -0.016495|
|flat_uniform_mismatch|GP50|R_UU(100)|8/40/3|0.766007|0.658802|+0.107205 [+0.090133, +0.120409]|7/0/1|IDM-MD/MD-S4 -0.022680|
|flat_uniform_mismatch|严格无历史|R_UU(100)|8/40/3|0.766007|0.636988|+0.129019 [+0.113620, +0.148250]|7/0/1|IDM-MD/MD-S4 -0.008247|
|flat_uniform_mismatch|本文完整历史|R_UU(100)|8/40/3|0.766007|0.760915|+0.005092 [-0.006897, +0.021429]|3/2/3|CBF-QP/MD-S1 -0.061224|
|flat_uniform_mismatch|flat_uniform_full|R_UU(100)|8/40/3|0.766007|0.759818|+0.006189 [-0.005172, +0.023123]|4/1/3|CBF-QP/MD-S1 -0.053061|
|online_rank_rss_mismatch|full_var_lq_mismatch|R_UU(100)|8/40/3|0.770772|0.769017|+0.001755 [-0.000693, +0.005266]|4/1/3|CBF-QP/MD-S1 -0.008163|
|online_rank_rss_mismatch|HyperBO 错配|R_UU(100)|8/40/3|0.770772|0.743143|+0.027629 [-0.017188, +0.050787]|5/0/3|CBF-QP/MD-S3 -0.056000|
|online_rank_rss_mismatch|ATSLG 错配|R_UU(100)|8/40/3|0.770772|0.689368|+0.081404 [+0.055546, +0.094660]|7/0/1|IDM-MD/MD-S4 -0.016495|
|online_rank_rss_mismatch|GP50|R_UU(100)|8/40/3|0.770772|0.658802|+0.111970 [+0.097458, +0.127378]|7/0/1|IDM-MD/MD-S4 -0.022680|
|online_rank_rss_mismatch|严格无历史|R_UU(100)|8/40/3|0.770772|0.636988|+0.133784 [+0.120944, +0.155220]|7/0/1|IDM-MD/MD-S4 -0.008247|
|online_rank_rss_mismatch|本文完整历史|R_UU(100)|8/40/3|0.770772|0.760915|+0.009857 [-0.006897, +0.028753]|3/2/3|CBF-QP/MD-S1 -0.053061|
|online_rank_rss_mismatch|online_rank_rss_full|R_UU(100)|8/40/3|0.770772|0.767994|+0.002778 [-0.006624, +0.016344]|4/0/4|CBF-QP/MD-S1 -0.089796|
|HyperBO 错配|HyperBO 完整历史|R_UU(100)|8/40/3|0.743143|0.700218|+0.042926 [+0.001015, +0.120884]|5/0/3|CBF-QP/MD-S3 -0.104000|
|ATSLG 错配|ATSLG 完整历史|R_UU(100)|8/40/3|0.689368|0.684995|+0.004373 [-0.018966, +0.017434]|4/1/3|IDM-MD/MD-S2 -0.037931|
|full_var_lq_mismatch|full_var_lq_full|R_UU(100)|8/40/3|0.769017|0.763791|+0.005227 [-0.004479, +0.020097]|3/0/5|CBF-QP/MD-S1 -0.065306|
|本文错配|flat_uniform_mismatch|Cluster Recall@100|8/40/3|0.864597|0.864597|+0.000000 [+0.000000, +0.000000]|0/8/0|CBF-QP/MD-S1 +0.000000|
|本文错配|online_rank_rss_mismatch|Cluster Recall@100|8/40/3|0.864597|0.868300|-0.003704 [-0.027778, +0.016667]|1/6/1|IDM-MD/MD-S4 -0.055556|
|本文错配|full_var_lq_mismatch|Cluster Recall@100|8/40/3|0.864597|0.859041|+0.005556 [+0.000000, +0.016667]|1/7/0|CBF-QP/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Cluster Recall@100|8/40/3|0.864597|0.907922|-0.043325 [-0.077778, +0.019231]|1/4/3|CBF-QP/MD-S3 -0.285714|
|本文错配|ATSLG 错配|Cluster Recall@100|8/40/3|0.864597|0.767371|+0.097225 [+0.073571, +0.111538]|4/2/2|CBF-QP/MD-S3 -0.285714|
|本文错配|GP50|Cluster Recall@100|8/40/3|0.864597|0.691686|+0.172910 [+0.097436, +0.240487]|7/0/1|CBF-QP/MD-S3 -0.057143|
|本文错配|严格无历史|Cluster Recall@100|8/40/3|0.864597|0.634328|+0.230268 [+0.173077, +0.295000]|7/1/0|CBF-QP/MD-S3 +0.000000|
|本文错配|本文完整历史|Cluster Recall@100|8/40/3|0.864597|0.857021|+0.007576 [-0.027273, +0.050000]|2/5/1|CBF-QP/MD-S3 -0.200000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Cluster Recall@100|8/40/3|0.864597|0.868300|-0.003704 [-0.027778, +0.016667]|1/6/1|IDM-MD/MD-S4 -0.055556|
|flat_uniform_mismatch|full_var_lq_mismatch|Cluster Recall@100|8/40/3|0.864597|0.859041|+0.005556 [+0.000000, +0.016667]|1/7/0|CBF-QP/MD-S1 +0.000000|
|flat_uniform_mismatch|HyperBO 错配|Cluster Recall@100|8/40/3|0.864597|0.907922|-0.043325 [-0.077778, +0.019231]|1/4/3|CBF-QP/MD-S3 -0.285714|
|flat_uniform_mismatch|ATSLG 错配|Cluster Recall@100|8/40/3|0.864597|0.767371|+0.097225 [+0.073571, +0.111538]|4/2/2|CBF-QP/MD-S3 -0.285714|
|flat_uniform_mismatch|GP50|Cluster Recall@100|8/40/3|0.864597|0.691686|+0.172910 [+0.097436, +0.240487]|7/0/1|CBF-QP/MD-S3 -0.057143|
|flat_uniform_mismatch|严格无历史|Cluster Recall@100|8/40/3|0.864597|0.634328|+0.230268 [+0.173077, +0.295000]|7/1/0|CBF-QP/MD-S3 +0.000000|
|flat_uniform_mismatch|本文完整历史|Cluster Recall@100|8/40/3|0.864597|0.857021|+0.007576 [-0.027273, +0.050000]|2/5/1|CBF-QP/MD-S3 -0.200000|
|flat_uniform_mismatch|flat_uniform_full|Cluster Recall@100|8/40/3|0.864597|0.865832|-0.001236 [-0.055844, +0.057692]|3/3/2|CBF-QP/MD-S3 -0.314286|
|online_rank_rss_mismatch|full_var_lq_mismatch|Cluster Recall@100|8/40/3|0.868300|0.859041|+0.009259 [+0.000000, +0.027778]|1/7/0|CBF-QP/MD-S1 +0.000000|
|online_rank_rss_mismatch|HyperBO 错配|Cluster Recall@100|8/40/3|0.868300|0.907922|-0.039621 [-0.071429, +0.002564]|1/4/3|CBF-QP/MD-S3 -0.285714|
|online_rank_rss_mismatch|ATSLG 错配|Cluster Recall@100|8/40/3|0.868300|0.767371|+0.100929 [+0.073571, +0.134343]|4/2/2|CBF-QP/MD-S3 -0.285714|
|online_rank_rss_mismatch|GP50|Cluster Recall@100|8/40/3|0.868300|0.691686|+0.176614 [+0.080769, +0.240487]|7/0/1|CBF-QP/MD-S3 -0.057143|
|online_rank_rss_mismatch|严格无历史|Cluster Recall@100|8/40/3|0.868300|0.634328|+0.233972 [+0.156410, +0.295000]|7/1/0|CBF-QP/MD-S3 +0.000000|
|online_rank_rss_mismatch|本文完整历史|Cluster Recall@100|8/40/3|0.868300|0.857021|+0.011279 [-0.027273, +0.033333]|3/4/1|CBF-QP/MD-S3 -0.200000|
|online_rank_rss_mismatch|online_rank_rss_full|Cluster Recall@100|8/40/3|0.868300|0.862147|+0.006153 [-0.043506, +0.056410]|4/3/1|CBF-QP/MD-S3 -0.228571|
|HyperBO 错配|HyperBO 完整历史|Cluster Recall@100|8/40/3|0.907922|0.826323|+0.081598 [+0.030769, +0.145455]|5/2/1|CBF-QP/MD-S3 -0.085714|
|ATSLG 错配|ATSLG 完整历史|Cluster Recall@100|8/40/3|0.767371|0.755748|+0.011624 [-0.003535, +0.030714]|3/3/2|CBF-QP/MD-S2 -0.020000|
|full_var_lq_mismatch|full_var_lq_full|Cluster Recall@100|8/40/3|0.859041|0.865679|-0.006638 [-0.053247, +0.033333]|2/5/1|CBF-QP/MD-S3 -0.285714|
|本文错配|flat_uniform_mismatch|NLL|8/40/3|0.111915|0.109807|+0.002108 [+0.001726, +0.002464]|0/0/8|CBF-QP/MD-S2 +0.004747|
|本文错配|online_rank_rss_mismatch|NLL|8/40/3|0.111915|0.107321|+0.004594 [+0.000206, +0.008540]|2/0/6|CBF-QP/MD-S3 +0.015403|
|本文错配|full_var_lq_mismatch|NLL|8/40/3|0.111915|0.111915|+0.000000 [+0.000000, +0.000000]|0/8/0|CBF-QP/MD-S1 +0.000000|
|本文错配|HyperBO 错配|NLL|8/40/3|0.111915|0.101301|+0.010614 [+0.007655, +0.013193]|2/0/6|CBF-QP/MD-S1 +0.038689|
|本文错配|ATSLG 错配|NLL|8/40/3|0.111915|0.122115|-0.010200 [-0.016860, -0.002078]|5/0/3|CBF-QP/MD-S4 +0.017006|
|本文错配|GP50|NLL|8/40/3|0.111915|0.190359|-0.078444 [-0.142292, -0.033150]|8/0/0|Frenet-Lattice/MD-S4 -0.008014|
|本文错配|严格无历史|NLL|8/40/3|0.111915|0.270898|-0.158983 [-0.209660, -0.122812]|8/0/0|CBF-QP/MD-S4 -0.077240|
|本文错配|本文完整历史|NLL|8/40/3|0.111915|0.116056|-0.004141 [-0.008442, -0.000011]|4/0/4|CBF-QP/MD-S1 +0.017903|
|flat_uniform_mismatch|online_rank_rss_mismatch|NLL|8/40/3|0.109807|0.107321|+0.002486 [-0.001928, +0.006076]|3/0/5|CBF-QP/MD-S3 +0.011779|
|flat_uniform_mismatch|full_var_lq_mismatch|NLL|8/40/3|0.109807|0.111915|-0.002108 [-0.002464, -0.001726]|8/0/0|CBF-QP/MD-S1 -0.000556|
|flat_uniform_mismatch|HyperBO 错配|NLL|8/40/3|0.109807|0.101301|+0.008506 [+0.005929, +0.010729]|2/0/6|CBF-QP/MD-S1 +0.038133|
|flat_uniform_mismatch|ATSLG 错配|NLL|8/40/3|0.109807|0.122115|-0.012309 [-0.018586, -0.004213]|5/0/3|CBF-QP/MD-S4 +0.016076|
|flat_uniform_mismatch|GP50|NLL|8/40/3|0.109807|0.190359|-0.080552 [-0.144018, -0.035285]|8/0/0|Frenet-Lattice/MD-S4 -0.009802|
|flat_uniform_mismatch|严格无历史|NLL|8/40/3|0.109807|0.270898|-0.161092 [-0.211386, -0.124946]|8/0/0|CBF-QP/MD-S4 -0.078171|
|flat_uniform_mismatch|本文完整历史|NLL|8/40/3|0.109807|0.116056|-0.006249 [-0.010167, -0.002476]|7/0/1|CBF-QP/MD-S1 +0.017347|
|flat_uniform_mismatch|flat_uniform_full|NLL|8/40/3|0.109807|0.112218|-0.002411 [-0.007263, +0.002190]|4/0/4|CBF-QP/MD-S1 +0.020664|
|online_rank_rss_mismatch|full_var_lq_mismatch|NLL|8/40/3|0.107321|0.111915|-0.004594 [-0.008540, -0.000206]|6/0/2|CBF-QP/MD-S4 +0.000829|
|online_rank_rss_mismatch|HyperBO 错配|NLL|8/40/3|0.107321|0.101301|+0.006020 [+0.002619, +0.010787]|2/0/6|CBF-QP/MD-S1 +0.030964|
|online_rank_rss_mismatch|ATSLG 错配|NLL|8/40/3|0.107321|0.122115|-0.014794 [-0.021896, -0.002285]|5/0/3|CBF-QP/MD-S4 +0.017836|
|online_rank_rss_mismatch|GP50|NLL|8/40/3|0.107321|0.190359|-0.083038 [-0.147328, -0.033357]|8/0/0|Frenet-Lattice/MD-S4 -0.008775|
|online_rank_rss_mismatch|严格无历史|NLL|8/40/3|0.107321|0.270898|-0.163578 [-0.214696, -0.123018]|8/0/0|CBF-QP/MD-S4 -0.076411|
|online_rank_rss_mismatch|本文完整历史|NLL|8/40/3|0.107321|0.116056|-0.008735 [-0.013477, -0.004176]|6/0/2|CBF-QP/MD-S1 +0.010178|
|online_rank_rss_mismatch|online_rank_rss_full|NLL|8/40/3|0.107321|0.110490|-0.003170 [-0.007994, +0.001876]|5/0/3|CBF-QP/MD-S1 +0.029846|
|HyperBO 错配|HyperBO 完整历史|NLL|8/40/3|0.101301|0.150475|-0.049174 [-0.075698, -0.016906]|6/0/2|CBF-QP/MD-S3 +0.016234|
|ATSLG 错配|ATSLG 完整历史|NLL|8/40/3|0.122115|0.147498|-0.025383 [-0.044832, -0.007351]|6/0/2|CBF-QP/MD-S1 +0.014052|
|full_var_lq_mismatch|full_var_lq_full|NLL|8/40/3|0.111915|0.116056|-0.004141 [-0.008442, -0.000011]|4/0/4|CBF-QP/MD-S1 +0.017903|
|本文错配|flat_uniform_mismatch|Brier|8/40/3|0.030200|0.030197|+0.000003 [-0.000125, +0.000196]|2/0/6|CBF-QP/MD-S2 +0.000747|
|本文错配|online_rank_rss_mismatch|Brier|8/40/3|0.030200|0.028954|+0.001245 [-0.000275, +0.002156]|3/0/5|CBF-QP/MD-S3 +0.004344|
|本文错配|full_var_lq_mismatch|Brier|8/40/3|0.030200|0.030200|+0.000000 [+0.000000, +0.000000]|0/8/0|CBF-QP/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Brier|8/40/3|0.030200|0.030928|-0.000729 [-0.002876, +0.000896]|5/0/3|CBF-QP/MD-S1 +0.006448|
|本文错配|ATSLG 错配|Brier|8/40/3|0.030200|0.036370|-0.006170 [-0.008158, -0.004134]|8/0/0|CBF-QP/MD-S4 -0.000665|
|本文错配|GP50|Brier|8/40/3|0.030200|0.049117|-0.018917 [-0.039704, -0.005780]|7/0/1|CBF-QP/MD-S1 +0.003651|
|本文错配|严格无历史|Brier|8/40/3|0.030200|0.068240|-0.038041 [-0.058637, -0.024250]|8/0/0|CBF-QP/MD-S4 -0.011264|
|本文错配|本文完整历史|Brier|8/40/3|0.030200|0.030461|-0.000261 [-0.001690, +0.000540]|6/0/2|CBF-QP/MD-S1 +0.005473|
|flat_uniform_mismatch|online_rank_rss_mismatch|Brier|8/40/3|0.030197|0.028954|+0.001243 [-0.000150, +0.002218]|3/0/5|CBF-QP/MD-S3 +0.004104|
|flat_uniform_mismatch|full_var_lq_mismatch|Brier|8/40/3|0.030197|0.030200|-0.000003 [-0.000196, +0.000125]|6/0/2|CBF-QP/MD-S1 +0.001280|
|flat_uniform_mismatch|HyperBO 错配|Brier|8/40/3|0.030197|0.030928|-0.000731 [-0.003072, +0.001021]|5/0/3|CBF-QP/MD-S1 +0.007728|
|flat_uniform_mismatch|ATSLG 错配|Brier|8/40/3|0.030197|0.036370|-0.006173 [-0.008354, -0.004009]|8/0/0|CBF-QP/MD-S4 -0.000709|
|flat_uniform_mismatch|GP50|Brier|8/40/3|0.030197|0.049117|-0.018920 [-0.039901, -0.005655]|7/0/1|CBF-QP/MD-S1 +0.004931|
|flat_uniform_mismatch|严格无历史|Brier|8/40/3|0.030197|0.068240|-0.038044 [-0.058834, -0.024125]|8/0/0|CBF-QP/MD-S4 -0.011307|
|flat_uniform_mismatch|本文完整历史|Brier|8/40/3|0.030197|0.030461|-0.000264 [-0.001886, +0.000602]|6/0/2|CBF-QP/MD-S1 +0.006753|
|flat_uniform_mismatch|flat_uniform_full|Brier|8/40/3|0.030197|0.030179|+0.000018 [-0.001484, +0.000931]|5/0/3|CBF-QP/MD-S1 +0.006085|
|online_rank_rss_mismatch|full_var_lq_mismatch|Brier|8/40/3|0.028954|0.030200|-0.001245 [-0.002156, +0.000275]|5/0/3|CBF-QP/MD-S4 +0.000511|
|online_rank_rss_mismatch|HyperBO 错配|Brier|8/40/3|0.028954|0.030928|-0.001974 [-0.004732, +0.001171]|5/0/3|CBF-QP/MD-S1 +0.004606|
|online_rank_rss_mismatch|ATSLG 错配|Brier|8/40/3|0.028954|0.036370|-0.007416 [-0.010014, -0.003859]|8/0/0|CBF-QP/MD-S4 -0.000154|
|online_rank_rss_mismatch|GP50|Brier|8/40/3|0.028954|0.049117|-0.020163 [-0.041560, -0.005505]|6/0/2|CBF-QP/MD-S1 +0.001809|
|online_rank_rss_mismatch|严格无历史|Brier|8/40/3|0.028954|0.068240|-0.039286 [-0.060493, -0.023975]|8/0/0|CBF-QP/MD-S4 -0.010753|
|online_rank_rss_mismatch|本文完整历史|Brier|8/40/3|0.028954|0.030461|-0.001507 [-0.003546, +0.000641]|5/0/3|CBF-QP/MD-S1 +0.003631|
|online_rank_rss_mismatch|online_rank_rss_full|Brier|8/40/3|0.028954|0.029032|-0.000078 [-0.001598, +0.001163]|5/0/3|CBF-QP/MD-S1 +0.009020|
|HyperBO 错配|HyperBO 完整历史|Brier|8/40/3|0.030928|0.038063|-0.007135 [-0.011635, -0.001594]|6/0/2|CBF-QP/MD-S3 +0.007139|
|ATSLG 错配|ATSLG 完整历史|Brier|8/40/3|0.036370|0.038631|-0.002261 [-0.008046, +0.001288]|4/0/4|Frenet-Lattice/MD-S4 +0.005140|
|full_var_lq_mismatch|full_var_lq_full|Brier|8/40/3|0.030200|0.030461|-0.000261 [-0.001690, +0.000540]|6/0/2|CBF-QP/MD-S1 +0.005473|
|本文错配|flat_uniform_mismatch|Top20|8/40/3|14.250000|14.050000|+0.200000 [+0.000000, +0.400000]|4/3/1|CBF-QP/MD-S3 -0.400000|
|本文错配|online_rank_rss_mismatch|Top20|8/40/3|14.250000|14.533333|-0.283333 [-0.750000, +0.000000]|3/1/4|CBF-QP/MD-S3 -3.600000|
|本文错配|full_var_lq_mismatch|Top20|8/40/3|14.250000|14.250000|+0.000000 [+0.000000, +0.000000]|0/8/0|CBF-QP/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Top20|8/40/3|14.250000|13.300000|+0.950000 [+0.000000, +2.300000]|5/1/2|CBF-QP/MD-S1 -5.800000|
|本文错配|ATSLG 错配|Top20|8/40/3|14.250000|10.783333|+3.466667 [+2.100000, +4.400000]|6/1/1|CBF-QP/MD-S1 -1.400000|
|本文错配|GP50|Top20|8/40/3|14.250000|11.916667|+2.333333 [+0.700000, +3.300000]|5/2/1|CBF-QP/MD-S1 -7.000000|
|本文错配|严格无历史|Top20|8/40/3|14.250000|11.600000|+2.650000 [+1.950000, +3.500000]|5/1/2|CBF-QP/MD-S1 -4.000000|
|本文错配|本文完整历史|Top20|8/40/3|14.250000|14.433333|-0.183333 [-0.600000, +0.600000]|4/2/2|CBF-QP/MD-S1 -4.200000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Top20|8/40/3|14.050000|14.533333|-0.483333 [-0.950000, -0.100000]|1/1/6|CBF-QP/MD-S3 -3.200000|
|flat_uniform_mismatch|full_var_lq_mismatch|Top20|8/40/3|14.050000|14.250000|-0.200000 [-0.400000, +0.000000]|1/3/4|CBF-QP/MD-S1 -0.800000|
|flat_uniform_mismatch|HyperBO 错配|Top20|8/40/3|14.050000|13.300000|+0.750000 [-0.400000, +2.300000]|5/1/2|CBF-QP/MD-S1 -6.600000|
|flat_uniform_mismatch|ATSLG 错配|Top20|8/40/3|14.050000|10.783333|+3.266667 [+2.100000, +4.200000]|6/1/1|CBF-QP/MD-S1 -2.200000|
|flat_uniform_mismatch|GP50|Top20|8/40/3|14.050000|11.916667|+2.133333 [+0.500000, +3.300000]|5/1/2|CBF-QP/MD-S1 -7.800000|
|flat_uniform_mismatch|严格无历史|Top20|8/40/3|14.050000|11.600000|+2.450000 [+1.750000, +3.500000]|5/1/2|CBF-QP/MD-S1 -4.800000|
|flat_uniform_mismatch|本文完整历史|Top20|8/40/3|14.050000|14.433333|-0.383333 [-1.000000, +0.600000]|4/2/2|CBF-QP/MD-S1 -5.000000|
|flat_uniform_mismatch|flat_uniform_full|Top20|8/40/3|14.050000|14.416667|-0.366667 [-0.900000, +0.500000]|4/1/3|CBF-QP/MD-S1 -4.400000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Top20|8/40/3|14.533333|14.250000|+0.283333 [+0.000000, +0.750000]|4/1/3|CBF-QP/MD-S4 -1.400000|
|online_rank_rss_mismatch|HyperBO 错配|Top20|8/40/3|14.533333|13.300000|+1.233333 [+0.000000, +2.400000]|4/2/2|CBF-QP/MD-S1 -6.200000|
|online_rank_rss_mismatch|ATSLG 错配|Top20|8/40/3|14.533333|10.783333|+3.750000 [+2.200000, +5.150000]|6/1/1|CBF-QP/MD-S1 -1.800000|
|online_rank_rss_mismatch|GP50|Top20|8/40/3|14.533333|11.916667|+2.616667 [+1.450000, +3.400000]|5/1/2|CBF-QP/MD-S1 -7.400000|
|online_rank_rss_mismatch|严格无历史|Top20|8/40/3|14.533333|11.600000|+2.933333 [+2.500000, +3.600000]|5/1/2|CBF-QP/MD-S1 -4.400000|
|online_rank_rss_mismatch|本文完整历史|Top20|8/40/3|14.533333|14.433333|+0.100000 [-0.600000, +0.700000]|4/2/2|CBF-QP/MD-S1 -4.600000|
|online_rank_rss_mismatch|online_rank_rss_full|Top20|8/40/3|14.533333|13.983333|+0.550000 [-0.550000, +1.700000]|5/1/2|CBF-QP/MD-S1 -8.400000|
|HyperBO 错配|HyperBO 完整历史|Top20|8/40/3|13.300000|11.516667|+1.783333 [-0.300000, +5.100000]|5/1/2|CBF-QP/MD-S3 -5.600000|
|ATSLG 错配|ATSLG 完整历史|Top20|8/40/3|10.783333|11.033333|-0.250000 [-0.850000, +0.400000]|2/2/4|CBF-QP/MD-S3 -1.400000|
|full_var_lq_mismatch|full_var_lq_full|Top20|8/40/3|14.250000|14.433333|-0.183333 [-0.600000, +0.600000]|4/2/2|CBF-QP/MD-S1 -4.200000|
|本文错配|flat_uniform_mismatch|首次越线步数|8/40/3|76.950000|93.000000|-16.050000 [-24.950000, -2.000000]|7/0/1|CBF-QP/MD-S4 +0.200000|
|本文错配|online_rank_rss_mismatch|首次越线步数|8/40/3|76.950000|53.700000|+23.250000 [+0.650000, +65.200000]|2/1/5|IDM-MD/MD-S4 +70.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|首次越线步数|8/40/3|93.000000|53.700000|+39.300000 [+5.900000, +86.400000]|0/0/8|IDM-MD/MD-S4 +93.000000|
|本文错配|flat_uniform_mismatch|未越线比例|8/40/3|0.066667|0.333333|-0.266667 [-0.800000, +0.000000]|2/6/0|CBF-QP/MD-S1 +0.000000|
|本文错配|online_rank_rss_mismatch|未越线比例|8/40/3|0.066667|0.000000|+0.066667 [+0.000000, +0.200000]|0/7/1|IDM-MD/MD-S2 +0.400000|
|flat_uniform_mismatch|online_rank_rss_mismatch|未越线比例|8/40/3|0.333333|0.000000|+0.333333 [+0.000000, +1.000000]|0/6/2|IDM-MD/MD-S4 +1.000000|

## 平台 B 学习型

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|本文错配|flat_uniform_mismatch|AURC|18/90/5|0.568106|0.574649|-0.006542 [-0.013650, -0.001481]|7/0/11|PPO-MD/MD-S1 -0.073023|
|本文错配|online_rank_rss_mismatch|AURC|18/90/5|0.568106|0.569708|-0.001602 [-0.003960, +0.000928]|7/0/11|CCPPO/MD-S4 -0.014643|
|本文错配|full_var_lq_mismatch|AURC|18/90/5|0.568106|0.568182|-0.000076 [-0.000560, +0.000377]|7/0/11|CCPPO/MD-S4 -0.004464|
|本文错配|HyperBO 错配|AURC|18/90/5|0.568106|0.387612|+0.180494 [+0.097056, +0.303486]|16/0/2|PPO-MD/MD-S1 -0.143364|
|本文错配|ATSLG 错配|AURC|18/90/5|0.568106|0.565691|+0.002415 [-0.053662, +0.038338]|11/0/7|PPO-MD/MD-S1 -0.316682|
|本文错配|GP50|AURC|18/90/5|0.568106|0.590980|-0.022874 [-0.081445, +0.023608]|9/0/9|PPO-MD/MD-S1 -0.327750|
|本文错配|严格无历史|AURC|18/90/5|0.568106|0.575422|-0.007316 [-0.066562, +0.034416]|12/0/6|PPO-MD/MD-S1 -0.297432|
|本文错配|本文完整历史|AURC|18/90/5|0.568106|0.644438|-0.076332 [-0.129741, -0.037308]|0/0/18|PPO-MD/MD-S1 -0.420182|
|flat_uniform_mismatch|online_rank_rss_mismatch|AURC|18/90/5|0.574649|0.569708|+0.004940 [+0.000351, +0.012299]|14/0/4|CCPPO/MD-S2 -0.009700|
|flat_uniform_mismatch|full_var_lq_mismatch|AURC|18/90/5|0.574649|0.568182|+0.006467 [+0.001779, +0.013134]|13/0/5|CCPPO/MD-S2 -0.005075|
|flat_uniform_mismatch|HyperBO 错配|AURC|18/90/5|0.574649|0.387612|+0.187036 [+0.101351, +0.309773]|16/0/2|PPO-MD/MD-S3 -0.141268|
|flat_uniform_mismatch|ATSLG 错配|AURC|18/90/5|0.574649|0.565691|+0.008958 [-0.041002, +0.043021]|12/0/6|PPO-MD/MD-S1 -0.243659|
|flat_uniform_mismatch|GP50|AURC|18/90/5|0.574649|0.590980|-0.016331 [-0.068155, +0.026079]|9/0/9|PPO-MD/MD-S1 -0.254727|
|flat_uniform_mismatch|严格无历史|AURC|18/90/5|0.574649|0.575422|-0.000774 [-0.052760, +0.036887]|11/0/7|PPO-MD/MD-S1 -0.224409|
|flat_uniform_mismatch|本文完整历史|AURC|18/90/5|0.574649|0.644438|-0.069789 [-0.115939, -0.035363]|1/0/17|PPO-MD/MD-S1 -0.347159|
|flat_uniform_mismatch|flat_uniform_full|AURC|18/90/5|0.574649|0.643402|-0.068753 [-0.113810, -0.035349]|0/0/18|PPO-MD/MD-S1 -0.342977|
|online_rank_rss_mismatch|full_var_lq_mismatch|AURC|18/90/5|0.569708|0.568182|+0.001527 [-0.001029, +0.004050]|11/0/7|COptiDICE/MD-S1 -0.011838|
|online_rank_rss_mismatch|HyperBO 错配|AURC|18/90/5|0.569708|0.387612|+0.182096 [+0.096129, +0.307038]|16/0/2|PPO-MD/MD-S3 -0.143659|
|online_rank_rss_mismatch|ATSLG 错配|AURC|18/90/5|0.569708|0.565691|+0.004018 [-0.053116, +0.041785]|11/0/7|PPO-MD/MD-S1 -0.312909|
|online_rank_rss_mismatch|GP50|AURC|18/90/5|0.569708|0.590980|-0.021271 [-0.080269, +0.023908]|8/0/10|PPO-MD/MD-S1 -0.323977|
|online_rank_rss_mismatch|严格无历史|AURC|18/90/5|0.569708|0.575422|-0.005714 [-0.065058, +0.034717]|9/0/9|PPO-MD/MD-S1 -0.293659|
|online_rank_rss_mismatch|本文完整历史|AURC|18/90/5|0.569708|0.644438|-0.074729 [-0.128189, -0.037396]|0/0/18|PPO-MD/MD-S1 -0.416409|
|online_rank_rss_mismatch|online_rank_rss_full|AURC|18/90/5|0.569708|0.648150|-0.078442 [-0.131721, -0.040179]|0/0/18|PPO-MD/MD-S1 -0.430909|
|HyperBO 错配|HyperBO 完整历史|AURC|18/90/5|0.387612|0.625154|-0.237542 [-0.369101, -0.134674]|0/0/18|CL-PPO/MD-S4 -0.571712|
|ATSLG 错配|ATSLG 完整历史|AURC|18/90/5|0.565691|0.595507|-0.029817 [-0.053135, -0.008726]|5/1/12|CL-PPO/MD-S2 -0.116875|
|full_var_lq_mismatch|full_var_lq_full|AURC|18/90/5|0.568182|0.643496|-0.075315 [-0.130296, -0.035141]|1/0/17|PPO-MD/MD-S1 -0.425568|
|本文错配|flat_uniform_mismatch|Oracle 归一化效率|18/90/5|0.679012|0.686160|-0.007148 [-0.014912, -0.001517]|7/0/11|PPO-MD/MD-S1 -0.078318|
|本文错配|online_rank_rss_mismatch|Oracle 归一化效率|18/90/5|0.679012|0.680398|-0.001386 [-0.004278, +0.002155]|7/0/11|CCPPO/MD-S4 -0.015164|
|本文错配|full_var_lq_mismatch|Oracle 归一化效率|18/90/5|0.679012|0.678999|+0.000013 [-0.000520, +0.000491]|7/0/11|CCPPO/MD-S4 -0.004623|
|本文错配|HyperBO 错配|Oracle 归一化效率|18/90/5|0.679012|0.471447|+0.207565 [+0.125248, +0.334227]|16/0/2|PPO-MD/MD-S3 -0.157806|
|本文错配|ATSLG 错配|Oracle 归一化效率|18/90/5|0.679012|0.673061|+0.005951 [-0.056195, +0.045969]|11/0/7|PPO-MD/MD-S1 -0.339647|
|本文错配|GP50|Oracle 归一化效率|18/90/5|0.679012|0.700606|-0.021594 [-0.088578, +0.032340]|9/0/9|PPO-MD/MD-S1 -0.351517|
|本文错配|严格无历史|Oracle 归一化效率|18/90/5|0.679012|0.682050|-0.003038 [-0.071183, +0.046816]|12/0/6|PPO-MD/MD-S1 -0.319001|
|本文错配|本文完整历史|Oracle 归一化效率|18/90/5|0.679012|0.767498|-0.088486 [-0.143279, -0.046538]|0/0/18|PPO-MD/MD-S1 -0.450652|
|flat_uniform_mismatch|online_rank_rss_mismatch|Oracle 归一化效率|18/90/5|0.686160|0.680398|+0.005761 [+0.000704, +0.013424]|14/0/4|CCPPO/MD-S2 -0.010258|
|flat_uniform_mismatch|full_var_lq_mismatch|Oracle 归一化效率|18/90/5|0.686160|0.678999|+0.007161 [+0.001971, +0.014350]|13/0/5|CCPPO/MD-S2 -0.005367|
|flat_uniform_mismatch|HyperBO 错配|Oracle 归一化效率|18/90/5|0.686160|0.471447|+0.214713 [+0.129642, +0.342070]|16/0/2|PPO-MD/MD-S3 -0.158110|
|flat_uniform_mismatch|ATSLG 错配|Oracle 归一化效率|18/90/5|0.686160|0.673061|+0.013099 [-0.042338, +0.051408]|12/0/6|PPO-MD/MD-S1 -0.261328|
|flat_uniform_mismatch|GP50|Oracle 归一化效率|18/90/5|0.686160|0.700606|-0.014446 [-0.073543, +0.035282]|9/0/9|PPO-MD/MD-S1 -0.273199|
|flat_uniform_mismatch|严格无历史|Oracle 归一化效率|18/90/5|0.686160|0.682050|+0.004110 [-0.056148, +0.049759]|11/0/7|PPO-MD/MD-S1 -0.240683|
|flat_uniform_mismatch|本文完整历史|Oracle 归一化效率|18/90/5|0.686160|0.767498|-0.081338 [-0.128669, -0.044494]|1/0/17|PPO-MD/MD-S1 -0.372334|
|flat_uniform_mismatch|flat_uniform_full|Oracle 归一化效率|18/90/5|0.686160|0.766791|-0.080631 [-0.125691, -0.046137]|0/0/18|PPO-MD/MD-S1 -0.367849|
|online_rank_rss_mismatch|full_var_lq_mismatch|Oracle 归一化效率|18/90/5|0.680398|0.678999|+0.001399 [-0.002144, +0.004425]|11/0/7|COptiDICE/MD-S1 -0.020094|
|online_rank_rss_mismatch|HyperBO 错配|Oracle 归一化效率|18/90/5|0.680398|0.471447|+0.208952 [+0.123093, +0.338163]|16/0/2|PPO-MD/MD-S3 -0.160787|
|online_rank_rss_mismatch|ATSLG 错配|Oracle 归一化效率|18/90/5|0.680398|0.673061|+0.007338 [-0.056144, +0.049822]|11/0/7|PPO-MD/MD-S1 -0.335600|
|online_rank_rss_mismatch|GP50|Oracle 归一化效率|18/90/5|0.680398|0.700606|-0.020208 [-0.086967, +0.032126]|8/0/10|PPO-MD/MD-S1 -0.347471|
|online_rank_rss_mismatch|严格无历史|Oracle 归一化效率|18/90/5|0.680398|0.682050|-0.001652 [-0.069572, +0.046603]|9/0/9|PPO-MD/MD-S1 -0.314954|
|online_rank_rss_mismatch|本文完整历史|Oracle 归一化效率|18/90/5|0.680398|0.767498|-0.087099 [-0.141243, -0.046800]|0/0/18|PPO-MD/MD-S1 -0.446606|
|online_rank_rss_mismatch|online_rank_rss_full|Oracle 归一化效率|18/90/5|0.680398|0.771650|-0.091252 [-0.146664, -0.052132]|0/0/18|PPO-MD/MD-S1 -0.462157|
|HyperBO 错配|HyperBO 完整历史|Oracle 归一化效率|18/90/5|0.471447|0.745241|-0.273795 [-0.407037, -0.175198]|0/0/18|CL-PPO/MD-S4 -0.598124|
|ATSLG 错配|ATSLG 完整历史|Oracle 归一化效率|18/90/5|0.673061|0.707245|-0.034184 [-0.059648, -0.011524]|5/1/12|CL-PPO/MD-S2 -0.128771|
|full_var_lq_mismatch|full_var_lq_full|Oracle 归一化效率|18/90/5|0.678999|0.766133|-0.087134 [-0.143883, -0.043738]|1/0/17|PPO-MD/MD-S1 -0.456429|
|本文错配|flat_uniform_mismatch|R(100)|18/90/5|0.640677|0.651191|-0.010514 [-0.022309, +0.001282]|4/2/12|PPO-MD/MD-S1 -0.101818|
|本文错配|online_rank_rss_mismatch|R(100)|18/90/5|0.640677|0.643257|-0.002580 [-0.012329, +0.004731]|5/4/9|CCPPO/MD-S2 -0.036000|
|本文错配|full_var_lq_mismatch|R(100)|18/90/5|0.640677|0.639572|+0.001105 [-0.001659, +0.003407]|6/7/5|CCPPO/MD-S3 -0.006667|
|本文错配|HyperBO 错配|R(100)|18/90/5|0.640677|0.409205|+0.231472 [+0.109182, +0.411879]|15/0/3|PPO-MD/MD-S1 -0.247273|
|本文错配|ATSLG 错配|R(100)|18/90/5|0.640677|0.639865|+0.000812 [-0.092548, +0.061340]|10/1/7|PPO-MD/MD-S1 -0.527273|
|本文错配|GP50|R(100)|18/90/5|0.640677|0.654088|-0.013411 [-0.099139, +0.040773]|6/2/10|PPO-MD/MD-S1 -0.512727|
|本文错配|严格无历史|R(100)|18/90/5|0.640677|0.635977|+0.004700 [-0.086134, +0.055569]|10/3/5|PPO-MD/MD-S1 -0.472727|
|本文错配|本文完整历史|R(100)|18/90/5|0.640677|0.746952|-0.106275 [-0.188799, -0.045601]|2/2/14|PPO-MD/MD-S1 -0.665455|
|flat_uniform_mismatch|online_rank_rss_mismatch|R(100)|18/90/5|0.651191|0.643257|+0.007934 [+0.000917, +0.019242]|9/5/4|CCPPO/MD-S2 -0.016000|
|flat_uniform_mismatch|full_var_lq_mismatch|R(100)|18/90/5|0.651191|0.639572|+0.011619 [+0.001088, +0.023111]|11/4/3|CL-PPO/MD-S2 -0.006250|
|flat_uniform_mismatch|HyperBO 错配|R(100)|18/90/5|0.651191|0.409205|+0.241986 [+0.115067, +0.418331]|15/0/3|PPO-MD/MD-S3 -0.214493|
|flat_uniform_mismatch|ATSLG 错配|R(100)|18/90/5|0.651191|0.639865|+0.011326 [-0.072488, +0.069385]|10/1/7|PPO-MD/MD-S1 -0.425455|
|flat_uniform_mismatch|GP50|R(100)|18/90/5|0.651191|0.654088|-0.002897 [-0.081972, +0.049736]|7/3/8|PPO-MD/MD-S1 -0.410909|
|flat_uniform_mismatch|严格无历史|R(100)|18/90/5|0.651191|0.635977|+0.015214 [-0.069665, +0.067974]|12/2/4|PPO-MD/MD-S1 -0.370909|
|flat_uniform_mismatch|本文完整历史|R(100)|18/90/5|0.651191|0.746952|-0.095761 [-0.171264, -0.037952]|3/2/13|PPO-MD/MD-S1 -0.563636|
|flat_uniform_mismatch|flat_uniform_full|R(100)|18/90/5|0.651191|0.747296|-0.096105 [-0.163627, -0.043972]|1/3/14|PPO-MD/MD-S1 -0.530909|
|online_rank_rss_mismatch|full_var_lq_mismatch|R(100)|18/90/5|0.643257|0.639572|+0.003684 [-0.002202, +0.011231]|8/6/4|COptiDICE/MD-S1 -0.012941|
|online_rank_rss_mismatch|HyperBO 错配|R(100)|18/90/5|0.643257|0.409205|+0.234052 [+0.111153, +0.406322]|15/0/3|PPO-MD/MD-S1 -0.247273|
|online_rank_rss_mismatch|ATSLG 错配|R(100)|18/90/5|0.643257|0.639865|+0.003391 [-0.091208, +0.067742]|10/2/6|PPO-MD/MD-S1 -0.527273|
|online_rank_rss_mismatch|GP50|R(100)|18/90/5|0.643257|0.654088|-0.010832 [-0.101208, +0.046373]|7/3/8|PPO-MD/MD-S1 -0.512727|
|online_rank_rss_mismatch|严格无历史|R(100)|18/90/5|0.643257|0.635977|+0.007280 [-0.088901, +0.064611]|11/2/5|PPO-MD/MD-S1 -0.472727|
|online_rank_rss_mismatch|本文完整历史|R(100)|18/90/5|0.643257|0.746952|-0.103695 [-0.189487, -0.040589]|2/2/14|PPO-MD/MD-S1 -0.665455|
|online_rank_rss_mismatch|online_rank_rss_full|R(100)|18/90/5|0.643257|0.746648|-0.103392 [-0.186273, -0.044251]|1/2/15|PPO-MD/MD-S1 -0.661818|
|HyperBO 错配|HyperBO 完整历史|R(100)|18/90/5|0.409205|0.714640|-0.305435 [-0.485319, -0.156667]|0/0/18|CL-PPO/MD-S4 -0.760870|
|ATSLG 错配|ATSLG 完整历史|R(100)|18/90/5|0.639865|0.670444|-0.030579 [-0.053534, -0.004905]|6/2/10|CCPPO/MD-S2 -0.212000|
|full_var_lq_mismatch|full_var_lq_full|R(100)|18/90/5|0.639572|0.743082|-0.103510 [-0.188895, -0.042624]|3/2/13|PPO-MD/MD-S1 -0.654545|
|本文错配|flat_uniform_mismatch|R_UU(100)|18/90/5|0.632287|0.643210|-0.010923 [-0.024844, +0.003905]|5/4/9|PPO-MD/MD-S1 -0.123077|
|本文错配|online_rank_rss_mismatch|R_UU(100)|18/90/5|0.632287|0.638618|-0.006331 [-0.018091, +0.003237]|4/7/7|CCPPO/MD-S1 -0.040909|
|本文错配|full_var_lq_mismatch|R_UU(100)|18/90/5|0.632287|0.631432|+0.000855 [-0.002053, +0.003763]|6/7/5|CCPPO/MD-S4 -0.006452|
|本文错配|HyperBO 错配|R_UU(100)|18/90/5|0.632287|0.410904|+0.221384 [+0.083981, +0.408792]|12/0/6|PPO-MD/MD-S1 -0.223077|
|本文错配|ATSLG 错配|R_UU(100)|18/90/5|0.632287|0.645101|-0.012813 [-0.100940, +0.045257]|9/1/8|PPO-MD/MD-S1 -0.576923|
|本文错配|GP50|R_UU(100)|18/90/5|0.632287|0.644124|-0.011837 [-0.103768, +0.040559]|8/2/8|PPO-MD/MD-S1 -0.561538|
|本文错配|严格无历史|R_UU(100)|18/90/5|0.632287|0.620236|+0.012051 [-0.087929, +0.072382]|11/3/4|PPO-MD/MD-S1 -0.507692|
|本文错配|本文完整历史|R_UU(100)|18/90/5|0.632287|0.735573|-0.103286 [-0.187699, -0.040051]|2/3/13|PPO-MD/MD-S1 -0.661538|
|flat_uniform_mismatch|online_rank_rss_mismatch|R_UU(100)|18/90/5|0.643210|0.638618|+0.004592 [-0.005566, +0.020246]|6/5/7|Macro-DQN/MD-S2 -0.020225|
|flat_uniform_mismatch|full_var_lq_mismatch|R_UU(100)|18/90/5|0.643210|0.631432|+0.011778 [-0.005876, +0.026359]|9/5/4|CL-PPO/MD-S2 -0.033333|
|flat_uniform_mismatch|HyperBO 错配|R_UU(100)|18/90/5|0.643210|0.410904|+0.232307 [+0.092308, +0.412831]|13/0/5|PPO-MD/MD-S3 -0.206061|
|flat_uniform_mismatch|ATSLG 错配|R_UU(100)|18/90/5|0.643210|0.645101|-0.001890 [-0.084061, +0.050840]|9/1/8|PPO-MD/MD-S1 -0.453846|
|flat_uniform_mismatch|GP50|R_UU(100)|18/90/5|0.643210|0.644124|-0.000914 [-0.084901, +0.055555]|8/4/6|PPO-MD/MD-S1 -0.438462|
|flat_uniform_mismatch|严格无历史|R_UU(100)|18/90/5|0.643210|0.620236|+0.022975 [-0.068865, +0.085694]|11/2/5|PPO-MD/MD-S1 -0.384615|
|flat_uniform_mismatch|本文完整历史|R_UU(100)|18/90/5|0.643210|0.735573|-0.092363 [-0.166928, -0.031294]|4/2/12|PPO-MD/MD-S1 -0.538462|
|flat_uniform_mismatch|flat_uniform_full|R_UU(100)|18/90/5|0.643210|0.733491|-0.090280 [-0.152679, -0.037481]|3/2/13|PPO-MD/MD-S1 -0.461538|
|online_rank_rss_mismatch|full_var_lq_mismatch|R_UU(100)|18/90/5|0.638618|0.631432|+0.007186 [-0.002914, +0.018035]|6/9/3|CL-PPO/MD-S2 -0.014286|
|online_rank_rss_mismatch|HyperBO 错配|R_UU(100)|18/90/5|0.638618|0.410904|+0.227715 [+0.091731, +0.404723]|12/0/6|PPO-MD/MD-S3 -0.224242|
|online_rank_rss_mismatch|ATSLG 错配|R_UU(100)|18/90/5|0.638618|0.645101|-0.006482 [-0.103567, +0.055769]|9/1/8|PPO-MD/MD-S1 -0.576923|
|online_rank_rss_mismatch|GP50|R_UU(100)|18/90/5|0.638618|0.644124|-0.005506 [-0.103874, +0.056919]|10/2/6|PPO-MD/MD-S1 -0.561538|
|online_rank_rss_mismatch|严格无历史|R_UU(100)|18/90/5|0.638618|0.620236|+0.018382 [-0.087838, +0.087441]|11/4/3|PPO-MD/MD-S1 -0.507692|
|online_rank_rss_mismatch|本文完整历史|R_UU(100)|18/90/5|0.638618|0.735573|-0.096955 [-0.185126, -0.030321]|4/2/12|PPO-MD/MD-S1 -0.661538|
|online_rank_rss_mismatch|online_rank_rss_full|R_UU(100)|18/90/5|0.638618|0.736142|-0.097524 [-0.179365, -0.036095]|4/2/12|PPO-MD/MD-S1 -0.623077|
|HyperBO 错配|HyperBO 完整历史|R_UU(100)|18/90/5|0.410904|0.708793|-0.297889 [-0.485637, -0.139096]|3/0/15|CL-PPO/MD-S4 -0.750000|
|ATSLG 错配|ATSLG 完整历史|R_UU(100)|18/90/5|0.645101|0.668002|-0.022901 [-0.049559, +0.004959]|10/1/7|CCPPO/MD-S2 -0.154286|
|full_var_lq_mismatch|full_var_lq_full|R_UU(100)|18/90/5|0.631432|0.732323|-0.100891 [-0.179161, -0.039640]|2/4/12|PPO-MD/MD-S1 -0.615385|
|本文错配|flat_uniform_mismatch|Cluster Recall@100|18/90/5|0.749070|0.738707|+0.010364 [-0.013909, +0.032212]|5/11/2|PPO-MD/MD-S1 -0.133333|
|本文错配|online_rank_rss_mismatch|Cluster Recall@100|18/90/5|0.749070|0.748506|+0.000564 [-0.008508, +0.009636]|2/12/4|CCPPO/MD-S2 -0.040000|
|本文错配|full_var_lq_mismatch|Cluster Recall@100|18/90/5|0.749070|0.747298|+0.001773 [-0.008182, +0.013500]|2/15/1|Macro-DQN/MD-S2 -0.054545|
|本文错配|HyperBO 错配|Cluster Recall@100|18/90/5|0.749070|0.595912|+0.153158 [-0.004589, +0.386222]|12/0/6|PPO-MD/MD-S3 -0.266667|
|本文错配|ATSLG 错配|Cluster Recall@100|18/90/5|0.749070|0.706727|+0.042343 [-0.025603, +0.096165]|9/5/4|PPO-MD/MD-S1 -0.300000|
|本文错配|GP50|Cluster Recall@100|18/90/5|0.749070|0.683642|+0.065429 [-0.018381, +0.144866]|9/6/3|PPO-MD/MD-S1 -0.333333|
|本文错配|严格无历史|Cluster Recall@100|18/90/5|0.749070|0.684509|+0.064561 [-0.029924, +0.141304]|10/4/4|PPO-MD/MD-S1 -0.333333|
|本文错配|本文完整历史|Cluster Recall@100|18/90/5|0.749070|0.830402|-0.081331 [-0.149333, -0.028048]|4/2/12|PPO-MD/MD-S1 -0.500000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Cluster Recall@100|18/90/5|0.738707|0.748506|-0.009800 [-0.025576, +0.012870]|1/10/7|CCPPO/MD-S2 -0.080000|
|flat_uniform_mismatch|full_var_lq_mismatch|Cluster Recall@100|18/90/5|0.738707|0.747298|-0.008591 [-0.026818, +0.014515]|1/12/5|CL-PPO/MD-S2 -0.072727|
|flat_uniform_mismatch|HyperBO 错配|Cluster Recall@100|18/90/5|0.738707|0.595912|+0.142794 [-0.003437, +0.357047]|12/0/6|PPO-MD/MD-S3 -0.266667|
|flat_uniform_mismatch|ATSLG 错配|Cluster Recall@100|18/90/5|0.738707|0.706727|+0.031980 [-0.018344, +0.085465]|9/3/6|PPO-MD/MD-S3 -0.200000|
|flat_uniform_mismatch|GP50|Cluster Recall@100|18/90/5|0.738707|0.683642|+0.055065 [-0.013307, +0.136926]|8/6/4|PPO-MD/MD-S1 -0.200000|
|flat_uniform_mismatch|严格无历史|Cluster Recall@100|18/90/5|0.738707|0.684509|+0.054197 [-0.015000, +0.121849]|8/6/4|COptiDICE/MD-S2 -0.200000|
|flat_uniform_mismatch|本文完整历史|Cluster Recall@100|18/90/5|0.738707|0.830402|-0.091695 [-0.140000, -0.047502]|3/3/12|PPO-MD/MD-S1 -0.366667|
|flat_uniform_mismatch|flat_uniform_full|Cluster Recall@100|18/90/5|0.738707|0.844057|-0.105350 [-0.147000, -0.071732]|1/4/13|PPO-MD/MD-S1 -0.366667|
|online_rank_rss_mismatch|full_var_lq_mismatch|Cluster Recall@100|18/90/5|0.748506|0.747298|+0.001209 [-0.004094, +0.006360]|3/12/3|CCPPO/MD-S1 -0.050000|
|online_rank_rss_mismatch|HyperBO 错配|Cluster Recall@100|18/90/5|0.748506|0.595912|+0.152594 [+0.002936, +0.380354]|12/0/6|PPO-MD/MD-S3 -0.266667|
|online_rank_rss_mismatch|ATSLG 错配|Cluster Recall@100|18/90/5|0.748506|0.706727|+0.041779 [-0.028890, +0.100641]|10/4/4|PPO-MD/MD-S1 -0.300000|
|online_rank_rss_mismatch|GP50|Cluster Recall@100|18/90/5|0.748506|0.683642|+0.064864 [-0.019714, +0.151295]|11/5/2|PPO-MD/MD-S1 -0.333333|
|online_rank_rss_mismatch|严格无历史|Cluster Recall@100|18/90/5|0.748506|0.684509|+0.063997 [-0.025670, +0.138661]|11/3/4|PPO-MD/MD-S1 -0.333333|
|online_rank_rss_mismatch|本文完整历史|Cluster Recall@100|18/90/5|0.748506|0.830402|-0.081895 [-0.150667, -0.030691]|3/3/12|PPO-MD/MD-S1 -0.500000|
|online_rank_rss_mismatch|online_rank_rss_full|Cluster Recall@100|18/90/5|0.748506|0.849456|-0.100950 [-0.152389, -0.062506]|1/5/12|PPO-MD/MD-S1 -0.500000|
|HyperBO 错配|HyperBO 完整历史|Cluster Recall@100|18/90/5|0.595912|0.862650|-0.266738 [-0.458955, -0.107450]|4/1/13|CL-PPO/MD-S2 -0.727273|
|ATSLG 错配|ATSLG 完整历史|Cluster Recall@100|18/90/5|0.706727|0.744249|-0.037522 [-0.087468, +0.023182]|3/6/9|COptiDICE/MD-S2 -0.457143|
|full_var_lq_mismatch|full_var_lq_full|Cluster Recall@100|18/90/5|0.747298|0.827159|-0.079862 [-0.151500, -0.025109]|4/3/11|PPO-MD/MD-S1 -0.500000|
|本文错配|flat_uniform_mismatch|NLL|18/90/5|0.239517|0.238206|+0.001311 [+0.000026, +0.002672]|8/0/10|PPO-MD/MD-S4 +0.008457|
|本文错配|online_rank_rss_mismatch|NLL|18/90/5|0.239517|0.235877|+0.003640 [+0.002154, +0.005126]|1/0/17|COptiDICE/MD-S2 +0.008276|
|本文错配|full_var_lq_mismatch|NLL|18/90/5|0.239517|0.239517|+0.000000 [+0.000000, +0.000000]|0/18/0|CCPPO/MD-S1 +0.000000|
|本文错配|HyperBO 错配|NLL|18/90/5|0.239517|0.596769|-0.357251 [-0.582350, -0.178781]|18/0/0|CCPPO/MD-S3 -0.049731|
|本文错配|ATSLG 错配|NLL|18/90/5|0.239517|0.226495|+0.013022 [+0.006068, +0.020167]|5/0/13|COptiDICE/MD-S4 +0.074086|
|本文错配|GP50|NLL|18/90/5|0.239517|0.203820|+0.035697 [+0.018254, +0.053552]|7/0/11|COptiDICE/MD-S4 +0.102677|
|本文错配|严格无历史|NLL|18/90/5|0.239517|0.290033|-0.050516 [-0.061332, -0.036143]|13/0/5|Macro-DQN/MD-S4 +0.022896|
|本文错配|本文完整历史|NLL|18/90/5|0.239517|0.143911|+0.095606 [+0.074908, +0.115400]|0/0/18|COptiDICE/MD-S4 +0.215116|
|flat_uniform_mismatch|online_rank_rss_mismatch|NLL|18/90/5|0.238206|0.235877|+0.002328 [+0.000823, +0.004052]|5/0/13|COptiDICE/MD-S1 +0.012379|
|flat_uniform_mismatch|full_var_lq_mismatch|NLL|18/90/5|0.238206|0.239517|-0.001311 [-0.002672, -0.000026]|10/0/8|CCPPO/MD-S1 +0.006010|
|flat_uniform_mismatch|HyperBO 错配|NLL|18/90/5|0.238206|0.596769|-0.358563 [-0.582213, -0.181228]|18/0/0|CCPPO/MD-S3 -0.045483|
|flat_uniform_mismatch|ATSLG 错配|NLL|18/90/5|0.238206|0.226495|+0.011711 [+0.004744, +0.018677]|5/0/13|COptiDICE/MD-S4 +0.067043|
|flat_uniform_mismatch|GP50|NLL|18/90/5|0.238206|0.203820|+0.034386 [+0.017220, +0.051649]|7/0/11|COptiDICE/MD-S4 +0.095634|
|flat_uniform_mismatch|严格无历史|NLL|18/90/5|0.238206|0.290033|-0.051828 [-0.061544, -0.038978]|13/0/5|Macro-DQN/MD-S4 +0.015181|
|flat_uniform_mismatch|本文完整历史|NLL|18/90/5|0.238206|0.143911|+0.094295 [+0.074631, +0.114910]|0/0/18|COptiDICE/MD-S4 +0.208073|
|flat_uniform_mismatch|flat_uniform_full|NLL|18/90/5|0.238206|0.140274|+0.097932 [+0.078686, +0.117784]|0/0/18|COptiDICE/MD-S4 +0.210695|
|online_rank_rss_mismatch|full_var_lq_mismatch|NLL|18/90/5|0.235877|0.239517|-0.003640 [-0.005126, -0.002154]|17/0/1|Macro-DQN/MD-S4 +0.005859|
|online_rank_rss_mismatch|HyperBO 错配|NLL|18/90/5|0.235877|0.596769|-0.360891 [-0.586700, -0.183317]|18/0/0|CCPPO/MD-S3 -0.051361|
|online_rank_rss_mismatch|ATSLG 错配|NLL|18/90/5|0.235877|0.226495|+0.009382 [+0.002634, +0.016131]|5/0/13|Macro-DQN/MD-S4 +0.073534|
|online_rank_rss_mismatch|GP50|NLL|18/90/5|0.235877|0.203820|+0.032057 [+0.016376, +0.049123]|7/0/11|COptiDICE/MD-S4 +0.100876|
|online_rank_rss_mismatch|严格无历史|NLL|18/90/5|0.235877|0.290033|-0.054156 [-0.063808, -0.041153]|13/0/5|Macro-DQN/MD-S4 +0.028754|
|online_rank_rss_mismatch|本文完整历史|NLL|18/90/5|0.235877|0.143911|+0.091966 [+0.071952, +0.111133]|0/0/18|COptiDICE/MD-S4 +0.213315|
|online_rank_rss_mismatch|online_rank_rss_full|NLL|18/90/5|0.235877|0.139814|+0.096063 [+0.075052, +0.115521]|0/0/18|COptiDICE/MD-S4 +0.213850|
|HyperBO 错配|HyperBO 完整历史|NLL|18/90/5|0.596769|0.199558|+0.397211 [+0.242826, +0.565137]|0/0/18|COptiDICE/MD-S1 +1.645283|
|ATSLG 错配|ATSLG 完整历史|NLL|18/90/5|0.226495|0.163683|+0.062812 [+0.050219, +0.075019]|0/0/18|COptiDICE/MD-S2 +0.146994|
|full_var_lq_mismatch|full_var_lq_full|NLL|18/90/5|0.239517|0.143911|+0.095606 [+0.074908, +0.115400]|0/0/18|COptiDICE/MD-S4 +0.215116|
|本文错配|flat_uniform_mismatch|Brier|18/90/5|0.063095|0.061784|+0.001310 [+0.000874, +0.001878]|7/0/11|COptiDICE/MD-S2 +0.003342|
|本文错配|online_rank_rss_mismatch|Brier|18/90/5|0.063095|0.061546|+0.001548 [+0.000950, +0.002057]|1/0/17|PPO-MD/MD-S2 +0.004622|
|本文错配|full_var_lq_mismatch|Brier|18/90/5|0.063095|0.063095|+0.000000 [+0.000000, +0.000000]|0/18/0|CCPPO/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Brier|18/90/5|0.063095|0.078430|-0.015335 [-0.019207, -0.012469]|16/0/2|CCPPO/MD-S3 +0.005016|
|本文错配|ATSLG 错配|Brier|18/90/5|0.063095|0.062397|+0.000697 [-0.000697, +0.002365]|6/0/12|COptiDICE/MD-S4 +0.013802|
|本文错配|GP50|Brier|18/90/5|0.063095|0.053091|+0.010004 [+0.006186, +0.013934]|7/0/11|COptiDICE/MD-S4 +0.027643|
|本文错配|严格无历史|Brier|18/90/5|0.063095|0.074348|-0.011253 [-0.014331, -0.006980]|13/0/5|PPO-MD/MD-S4 +0.006725|
|本文错配|本文完整历史|Brier|18/90/5|0.063095|0.039618|+0.023477 [+0.015324, +0.031924]|1/0/17|COptiDICE/MD-S4 +0.063404|
|flat_uniform_mismatch|online_rank_rss_mismatch|Brier|18/90/5|0.061784|0.061546|+0.000238 [-0.000253, +0.000796]|7/0/11|COptiDICE/MD-S1 +0.002931|
|flat_uniform_mismatch|full_var_lq_mismatch|Brier|18/90/5|0.061784|0.063095|-0.001310 [-0.001878, -0.000874]|11/0/7|COptiDICE/MD-S1 +0.001320|
|flat_uniform_mismatch|HyperBO 错配|Brier|18/90/5|0.061784|0.078430|-0.016645 [-0.020322, -0.013544]|16/0/2|CCPPO/MD-S3 +0.005572|
|flat_uniform_mismatch|ATSLG 错配|Brier|18/90/5|0.061784|0.062397|-0.000613 [-0.002432, +0.001212]|5/0/13|PPO-MD/MD-S3 +0.012974|
|flat_uniform_mismatch|GP50|Brier|18/90/5|0.061784|0.053091|+0.008694 [+0.005043, +0.012022]|7/0/11|COptiDICE/MD-S4 +0.025431|
|flat_uniform_mismatch|严格无历史|Brier|18/90/5|0.061784|0.074348|-0.012564 [-0.015205, -0.008858]|13/0/5|PPO-MD/MD-S4 +0.004080|
|flat_uniform_mismatch|本文完整历史|Brier|18/90/5|0.061784|0.039618|+0.022166 [+0.014010, +0.030769]|1/0/17|COptiDICE/MD-S4 +0.061192|
|flat_uniform_mismatch|flat_uniform_full|Brier|18/90/5|0.061784|0.039434|+0.022350 [+0.013999, +0.031006]|1/0/17|COptiDICE/MD-S4 +0.061663|
|online_rank_rss_mismatch|full_var_lq_mismatch|Brier|18/90/5|0.061546|0.063095|-0.001548 [-0.002057, -0.000950]|17/0/1|Macro-DQN/MD-S4 +0.001519|
|online_rank_rss_mismatch|HyperBO 错配|Brier|18/90/5|0.061546|0.078430|-0.016883 [-0.021020, -0.013505]|16/0/2|CCPPO/MD-S3 +0.004805|
|online_rank_rss_mismatch|ATSLG 错配|Brier|18/90/5|0.061546|0.062397|-0.000851 [-0.002541, +0.000973]|6/0/12|COptiDICE/MD-S4 +0.013091|
|online_rank_rss_mismatch|GP50|Brier|18/90/5|0.061546|0.053091|+0.008456 [+0.005281, +0.011925]|7/0/11|COptiDICE/MD-S4 +0.026932|
|online_rank_rss_mismatch|严格无历史|Brier|18/90/5|0.061546|0.074348|-0.012802 [-0.015972, -0.008661]|13/0/5|Macro-DQN/MD-S4 +0.007177|
|online_rank_rss_mismatch|本文完整历史|Brier|18/90/5|0.061546|0.039618|+0.021928 [+0.013729, +0.030192]|1/0/17|COptiDICE/MD-S4 +0.062693|
|online_rank_rss_mismatch|online_rank_rss_full|Brier|18/90/5|0.061546|0.038907|+0.022639 [+0.013921, +0.030845]|1/0/17|COptiDICE/MD-S4 +0.062732|
|HyperBO 错配|HyperBO 完整历史|Brier|18/90/5|0.078430|0.042699|+0.035731 [+0.027399, +0.045687]|0/0/18|COptiDICE/MD-S4 +0.073953|
|ATSLG 错配|ATSLG 完整历史|Brier|18/90/5|0.062397|0.045108|+0.017289 [+0.011498, +0.023202]|3/0/15|COptiDICE/MD-S2 +0.050970|
|full_var_lq_mismatch|full_var_lq_full|Brier|18/90/5|0.063095|0.039618|+0.023477 [+0.015324, +0.031924]|1/0/17|COptiDICE/MD-S4 +0.063404|
|本文错配|flat_uniform_mismatch|Top20|18/90/5|6.130000|7.260000|-1.130000 [-1.500000, -0.720000]|2/2/14|COptiDICE/MD-S2 -4.600000|
|本文错配|online_rank_rss_mismatch|Top20|18/90/5|6.130000|6.870000|-0.740000 [-1.040000, -0.380000]|4/4/10|COptiDICE/MD-S2 -4.200000|
|本文错配|full_var_lq_mismatch|Top20|18/90/5|6.130000|6.130000|+0.000000 [+0.000000, +0.000000]|0/18/0|CCPPO/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Top20|18/90/5|6.130000|6.930000|-0.800000 [-2.020000, +0.320000]|8/0/10|PPO-MD/MD-S3 -7.800000|
|本文错配|ATSLG 错配|Top20|18/90/5|6.130000|6.440000|-0.310000 [-1.110000, +0.540000]|8/1/9|PPO-MD/MD-S3 -5.800000|
|本文错配|GP50|Top20|18/90/5|6.130000|12.290000|-6.160000 [-9.110000, -3.210000]|3/0/15|PPO-MD/MD-S2 -14.000000|
|本文错配|严格无历史|Top20|18/90/5|6.130000|11.990000|-5.860000 [-9.140000, -2.580000]|3/0/15|PPO-MD/MD-S2 -14.800000|
|本文错配|本文完整历史|Top20|18/90/5|6.130000|12.660000|-6.530000 [-9.510000, -3.680000]|3/0/15|PPO-MD/MD-S2 -13.800000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Top20|18/90/5|7.260000|6.870000|+0.390000 [+0.080000, +0.620000]|11/4/3|CCPPO/MD-S2 -0.600000|
|flat_uniform_mismatch|full_var_lq_mismatch|Top20|18/90/5|7.260000|6.130000|+1.130000 [+0.720000, +1.500000]|14/2/2|COptiDICE/MD-S3 -0.400000|
|flat_uniform_mismatch|HyperBO 错配|Top20|18/90/5|7.260000|6.930000|+0.330000 [-0.820000, +1.480000]|8/1/9|PPO-MD/MD-S3 -6.600000|
|flat_uniform_mismatch|ATSLG 错配|Top20|18/90/5|7.260000|6.440000|+0.820000 [+0.140000, +1.500000]|11/0/7|COptiDICE/MD-S3 -4.600000|
|flat_uniform_mismatch|GP50|Top20|18/90/5|7.260000|12.290000|-5.030000 [-7.860000, -2.200000]|3/0/15|PPO-MD/MD-S2 -12.000000|
|flat_uniform_mismatch|严格无历史|Top20|18/90/5|7.260000|11.990000|-4.730000 [-7.890000, -1.570000]|3/0/15|PPO-MD/MD-S2 -12.800000|
|flat_uniform_mismatch|本文完整历史|Top20|18/90/5|7.260000|12.660000|-5.400000 [-8.240000, -2.730000]|3/0/15|PPO-MD/MD-S2 -11.800000|
|flat_uniform_mismatch|flat_uniform_full|Top20|18/90/5|7.260000|12.700000|-5.440000 [-8.390000, -2.660000]|3/0/15|PPO-MD/MD-S2 -12.000000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Top20|18/90/5|6.870000|6.130000|+0.740000 [+0.380000, +1.040000]|10/4/4|Macro-DQN/MD-S4 -0.400000|
|online_rank_rss_mismatch|HyperBO 错配|Top20|18/90/5|6.870000|6.930000|-0.060000 [-1.040000, +0.920000]|8/1/9|PPO-MD/MD-S3 -8.000000|
|online_rank_rss_mismatch|ATSLG 错配|Top20|18/90/5|6.870000|6.440000|+0.430000 [-0.240000, +0.990000]|11/0/7|PPO-MD/MD-S3 -6.000000|
|online_rank_rss_mismatch|GP50|Top20|18/90/5|6.870000|12.290000|-5.420000 [-8.220000, -2.620000]|3/0/15|PPO-MD/MD-S3 -13.000000|
|online_rank_rss_mismatch|严格无历史|Top20|18/90/5|6.870000|11.990000|-5.120000 [-8.250000, -1.990000]|3/0/15|PPO-MD/MD-S2 -12.800000|
|online_rank_rss_mismatch|本文完整历史|Top20|18/90/5|6.870000|12.660000|-5.790000 [-8.610000, -2.970000]|3/0/15|PPO-MD/MD-S2 -11.800000|
|online_rank_rss_mismatch|online_rank_rss_full|Top20|18/90/5|6.870000|12.890000|-6.020000 [-9.010000, -3.030000]|3/0/15|Macro-DQN/MD-S2 -12.200000|
|HyperBO 错配|HyperBO 完整历史|Top20|18/90/5|6.930000|13.270000|-6.340000 [-10.360000, -2.320000]|3/1/14|PPO-MD/MD-S4 -16.400000|
|ATSLG 错配|ATSLG 完整历史|Top20|18/90/5|6.440000|11.820000|-5.380000 [-8.790000, -2.040000]|5/1/12|COptiDICE/MD-S2 -15.800000|
|full_var_lq_mismatch|full_var_lq_full|Top20|18/90/5|6.130000|12.660000|-6.530000 [-9.510000, -3.680000]|3/0/15|PPO-MD/MD-S2 -13.800000|
|本文错配|flat_uniform_mismatch|首次越线步数|18/90/5|17.780000|0.000000|+17.780000 [+9.270000, +25.680000]|0/0/18|Macro-DQN/MD-S3 +63.800000|
|本文错配|online_rank_rss_mismatch|首次越线步数|18/90/5|17.780000|17.320000|+0.460000 [-0.960000, +2.220000]|6/6/6|CCPPO/MD-S1 +14.600000|
|flat_uniform_mismatch|online_rank_rss_mismatch|首次越线步数|18/90/5|0.000000|17.320000|-17.320000 [-25.720000, -8.740000]|18/0/0|Macro-DQN/MD-S4 -2.000000|
|本文错配|flat_uniform_mismatch|未越线比例|18/90/5|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|CCPPO/MD-S1 +0.000000|
|本文错配|online_rank_rss_mismatch|未越线比例|18/90/5|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|CCPPO/MD-S1 +0.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|未越线比例|18/90/5|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|CCPPO/MD-S1 +0.000000|

## MD-S1 学习型

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|本文错配|flat_uniform_mismatch|AURC|4/20/4|0.370414|0.390877|-0.020463 [-0.056333, +0.001454]|1/0/3|PPO-MD/MD-S1 -0.073023|
|本文错配|online_rank_rss_mismatch|AURC|4/20/4|0.370414|0.371035|-0.000621 [-0.005921, +0.008410]|1/0/3|Macro-DQN/MD-S1 -0.006087|
|本文错配|full_var_lq_mismatch|AURC|4/20/4|0.370414|0.370851|-0.000437 [-0.001529, +0.000740]|1/0/3|PPO-MD/MD-S1 -0.002000|
|本文错配|HyperBO 错配|AURC|4/20/4|0.370414|0.358802|+0.011612 [-0.091411, +0.073664]|3/0/1|PPO-MD/MD-S1 -0.143364|
|本文错配|ATSLG 错配|AURC|4/20/4|0.370414|0.427101|-0.056687 [-0.236407, +0.062004]|3/0/1|PPO-MD/MD-S1 -0.316682|
|本文错配|GP50|AURC|4/20/4|0.370414|0.424458|-0.054044 [-0.243967, +0.075359]|3/0/1|PPO-MD/MD-S1 -0.327750|
|本文错配|严格无历史|AURC|4/20/4|0.370414|0.408449|-0.038035 [-0.211224, +0.068550]|3/0/1|PPO-MD/MD-S1 -0.297432|
|本文错配|本文完整历史|AURC|4/20/4|0.370414|0.526888|-0.156474 [-0.330730, -0.053955]|0/0/4|PPO-MD/MD-S1 -0.420182|
|flat_uniform_mismatch|online_rank_rss_mismatch|AURC|4/20/4|0.390877|0.371035|+0.019843 [+0.000590, +0.052105]|4/0/0|CCPPO/MD-S1 +0.000509|
|flat_uniform_mismatch|full_var_lq_mismatch|AURC|4/20/4|0.390877|0.370851|+0.020027 [-0.000636, +0.054725]|3/0/1|COptiDICE/MD-S1 -0.002897|
|flat_uniform_mismatch|HyperBO 错配|AURC|4/20/4|0.390877|0.358802|+0.032076 [-0.035078, +0.080175]|3/0/1|PPO-MD/MD-S1 -0.070341|
|flat_uniform_mismatch|ATSLG 错配|AURC|4/20/4|0.390877|0.427101|-0.036224 [-0.180074, +0.066024]|3/0/1|PPO-MD/MD-S1 -0.243659|
|flat_uniform_mismatch|GP50|AURC|4/20/4|0.390877|0.424458|-0.033581 [-0.187633, +0.079379]|3/0/1|PPO-MD/MD-S1 -0.254727|
|flat_uniform_mismatch|严格无历史|AURC|4/20/4|0.390877|0.408449|-0.017571 [-0.154891, +0.074286]|3/0/1|PPO-MD/MD-S1 -0.224409|
|flat_uniform_mismatch|本文完整历史|AURC|4/20/4|0.390877|0.526888|-0.136011 [-0.274273, -0.052672]|0/0/4|PPO-MD/MD-S1 -0.347159|
|flat_uniform_mismatch|flat_uniform_full|AURC|4/20/4|0.390877|0.526697|-0.135819 [-0.271748, -0.054634]|0/0/4|PPO-MD/MD-S1 -0.342977|
|online_rank_rss_mismatch|full_var_lq_mismatch|AURC|4/20/4|0.371035|0.370851|+0.000184 [-0.007588, +0.005401]|3/0/1|COptiDICE/MD-S1 -0.011838|
|online_rank_rss_mismatch|HyperBO 错配|AURC|4/20/4|0.371035|0.358802|+0.012233 [-0.087142, +0.079585]|3/0/1|PPO-MD/MD-S1 -0.139591|
|online_rank_rss_mismatch|ATSLG 错配|AURC|4/20/4|0.371035|0.427101|-0.056066 [-0.232138, +0.063286]|2/0/2|PPO-MD/MD-S1 -0.312909|
|online_rank_rss_mismatch|GP50|AURC|4/20/4|0.371035|0.424458|-0.053423 [-0.239698, +0.076641]|2/0/2|PPO-MD/MD-S1 -0.323977|
|online_rank_rss_mismatch|严格无历史|AURC|4/20/4|0.371035|0.408449|-0.037414 [-0.206956, +0.073697]|2/0/2|PPO-MD/MD-S1 -0.293659|
|online_rank_rss_mismatch|本文完整历史|AURC|4/20/4|0.371035|0.526888|-0.155853 [-0.326974, -0.057478]|0/0/4|PPO-MD/MD-S1 -0.416409|
|online_rank_rss_mismatch|online_rank_rss_full|AURC|4/20/4|0.371035|0.533202|-0.162167 [-0.340021, -0.062056]|0/0/4|PPO-MD/MD-S1 -0.430909|
|HyperBO 错配|HyperBO 完整历史|AURC|4/20/4|0.358802|0.459716|-0.100915 [-0.150049, -0.062055]|0/0/4|PPO-MD/MD-S1 -0.174227|
|ATSLG 错配|ATSLG 完整历史|AURC|4/20/4|0.427101|0.447254|-0.020153 [-0.060812, +0.009657]|2/0/2|PPO-MD/MD-S1 -0.081136|
|full_var_lq_mismatch|full_var_lq_full|AURC|4/20/4|0.370851|0.525966|-0.155116 [-0.333279, -0.049192]|0/0/4|PPO-MD/MD-S1 -0.425568|
|本文错配|flat_uniform_mismatch|Oracle 归一化效率|4/20/4|0.465673|0.487220|-0.021547 [-0.060594, +0.003445]|1/0/3|PPO-MD/MD-S1 -0.078318|
|本文错配|online_rank_rss_mismatch|Oracle 归一化效率|4/20/4|0.465673|0.464520|+0.001153 [-0.006816, +0.015014]|1/0/3|CCPPO/MD-S1 -0.006819|
|本文错配|full_var_lq_mismatch|Oracle 归一化效率|4/20/4|0.465673|0.465953|-0.000280 [-0.001643, +0.001389]|1/0/3|PPO-MD/MD-S1 -0.002145|
|本文错配|HyperBO 错配|Oracle 归一化效率|4/20/4|0.465673|0.443807|+0.021866 [-0.096233, +0.087599]|3/0/1|PPO-MD/MD-S1 -0.153760|
|本文错配|ATSLG 错配|Oracle 归一化效率|4/20/4|0.465673|0.524732|-0.059059 [-0.252925, +0.069511]|3/0/1|PPO-MD/MD-S1 -0.339647|
|本文错配|GP50|Oracle 归一化效率|4/20/4|0.465673|0.521408|-0.055735 [-0.261276, +0.084973]|3/0/1|PPO-MD/MD-S1 -0.351517|
|本文错配|严格无历史|Oracle 归一化效率|4/20/4|0.465673|0.502586|-0.036913 [-0.225213, +0.078131]|3/0/1|PPO-MD/MD-S1 -0.319001|
|本文错配|本文完整历史|Oracle 归一化效率|4/20/4|0.465673|0.644078|-0.178405 [-0.357312, -0.073551]|0/0/4|PPO-MD/MD-S1 -0.450652|
|flat_uniform_mismatch|online_rank_rss_mismatch|Oracle 归一化效率|4/20/4|0.487220|0.464520|+0.022700 [+0.000676, +0.055891]|4/0/0|CCPPO/MD-S1 +0.000603|
|flat_uniform_mismatch|full_var_lq_mismatch|Oracle 归一化效率|4/20/4|0.487220|0.465953|+0.021267 [-0.001867, +0.058762]|3/0/1|COptiDICE/MD-S1 -0.004917|
|flat_uniform_mismatch|HyperBO 错配|Oracle 归一化效率|4/20/4|0.487220|0.443807|+0.043413 [-0.035639, +0.092048]|3/0/1|PPO-MD/MD-S1 -0.075442|
|flat_uniform_mismatch|ATSLG 错配|Oracle 归一化效率|4/20/4|0.487220|0.524732|-0.037512 [-0.192832, +0.073906]|3/0/1|PPO-MD/MD-S1 -0.261328|
|flat_uniform_mismatch|GP50|Oracle 归一化效率|4/20/4|0.487220|0.521408|-0.034188 [-0.200857, +0.089041]|3/0/1|PPO-MD/MD-S1 -0.273199|
|flat_uniform_mismatch|严格无历史|Oracle 归一化效率|4/20/4|0.487220|0.502586|-0.015366 [-0.164619, +0.084899]|3/0/1|PPO-MD/MD-S1 -0.240683|
|flat_uniform_mismatch|本文完整历史|Oracle 归一化效率|4/20/4|0.487220|0.644078|-0.156858 [-0.300352, -0.073326]|0/0/4|PPO-MD/MD-S1 -0.372334|
|flat_uniform_mismatch|flat_uniform_full|Oracle 归一化效率|4/20/4|0.487220|0.644118|-0.156898 [-0.297615, -0.075699]|0/0/4|PPO-MD/MD-S1 -0.367849|
|online_rank_rss_mismatch|full_var_lq_mismatch|Oracle 归一化效率|4/20/4|0.464520|0.465953|-0.001433 [-0.013626, +0.006230]|3/0/1|COptiDICE/MD-S1 -0.020094|
|online_rank_rss_mismatch|HyperBO 错配|Oracle 归一化效率|4/20/4|0.464520|0.443807|+0.020713 [-0.091493, +0.091371]|3/0/1|PPO-MD/MD-S1 -0.149714|
|online_rank_rss_mismatch|ATSLG 错配|Oracle 归一化效率|4/20/4|0.464520|0.524732|-0.060212 [-0.248687, +0.069549]|2/0/2|PPO-MD/MD-S1 -0.335600|
|online_rank_rss_mismatch|GP50|Oracle 归一化效率|4/20/4|0.464520|0.521408|-0.056888 [-0.256712, +0.084685]|2/0/2|PPO-MD/MD-S1 -0.347471|
|online_rank_rss_mismatch|严格无历史|Oracle 归一化效率|4/20/4|0.464520|0.502586|-0.038066 [-0.220473, +0.084222]|2/0/2|PPO-MD/MD-S1 -0.314954|
|online_rank_rss_mismatch|本文完整历史|Oracle 归一化效率|4/20/4|0.464520|0.644078|-0.179558 [-0.359850, -0.074510]|0/0/4|PPO-MD/MD-S1 -0.446606|
|online_rank_rss_mismatch|online_rank_rss_full|Oracle 归一化效率|4/20/4|0.464520|0.650725|-0.186206 [-0.370702, -0.084275]|0/0/4|PPO-MD/MD-S1 -0.462157|
|HyperBO 错配|HyperBO 完整历史|Oracle 归一化效率|4/20/4|0.443807|0.570984|-0.127177 [-0.181493, -0.072861]|0/0/4|PPO-MD/MD-S1 -0.186862|
|ATSLG 错配|ATSLG 完整历史|Oracle 归一化效率|4/20/4|0.524732|0.543573|-0.018841 [-0.065218, +0.019104]|2/0/2|PPO-MD/MD-S1 -0.087020|
|full_var_lq_mismatch|full_var_lq_full|Oracle 归一化效率|4/20/4|0.465953|0.642238|-0.176285 [-0.360131, -0.067189]|0/0/4|PPO-MD/MD-S1 -0.456429|
|本文错配|flat_uniform_mismatch|R(100)|4/20/4|0.368533|0.404423|-0.035891 [-0.079262, -0.002268]|1/0/3|PPO-MD/MD-S1 -0.101818|
|本文错配|online_rank_rss_mismatch|R(100)|4/20/4|0.368533|0.372123|-0.003591 [-0.019186, +0.009864]|1/1/2|CCPPO/MD-S1 -0.025581|
|本文错配|full_var_lq_mismatch|R(100)|4/20/4|0.368533|0.370126|-0.001593 [-0.003775, +0.000588]|1/1/2|CCPPO/MD-S1 -0.004651|
|本文错配|HyperBO 错配|R(100)|4/20/4|0.368533|0.365490|+0.003042 [-0.161617, +0.108544]|3/0/1|PPO-MD/MD-S1 -0.247273|
|本文错配|ATSLG 错配|R(100)|4/20/4|0.368533|0.451356|-0.082823 [-0.394572, +0.146663]|2/0/2|PPO-MD/MD-S1 -0.527273|
|本文错配|GP50|R(100)|4/20/4|0.368533|0.442802|-0.074269 [-0.378732, +0.146650]|2/0/2|PPO-MD/MD-S1 -0.512727|
|本文错配|严格无历史|R(100)|4/20/4|0.368533|0.420678|-0.052145 [-0.333615, +0.130614]|3/0/1|PPO-MD/MD-S1 -0.472727|
|本文错配|本文完整历史|R(100)|4/20/4|0.368533|0.586864|-0.218331 [-0.515758, -0.055098]|0/0/4|PPO-MD/MD-S1 -0.665455|
|flat_uniform_mismatch|online_rank_rss_mismatch|R(100)|4/20/4|0.404423|0.372123|+0.032300 [+0.007877, +0.078538]|4/0/0|COptiDICE/MD-S1 +0.007059|
|flat_uniform_mismatch|full_var_lq_mismatch|R(100)|4/20/4|0.404423|0.370126|+0.034297 [+0.001407, +0.078538]|3/0/1|COptiDICE/MD-S1 -0.005882|
|flat_uniform_mismatch|HyperBO 错配|R(100)|4/20/4|0.404423|0.365490|+0.038933 [-0.075951, +0.132946]|3/0/1|PPO-MD/MD-S1 -0.145455|
|flat_uniform_mismatch|ATSLG 错配|R(100)|4/20/4|0.404423|0.451356|-0.046933 [-0.310951, +0.155639]|2/0/2|PPO-MD/MD-S1 -0.425455|
|flat_uniform_mismatch|GP50|R(100)|4/20/4|0.404423|0.442802|-0.038378 [-0.293066, +0.153581]|2/0/2|PPO-MD/MD-S1 -0.410909|
|flat_uniform_mismatch|严格无历史|R(100)|4/20/4|0.404423|0.420678|-0.016254 [-0.247949, +0.151769]|3/0/1|PPO-MD/MD-S1 -0.370909|
|flat_uniform_mismatch|本文完整历史|R(100)|4/20/4|0.404423|0.586864|-0.182441 [-0.436495, -0.052830]|0/0/4|PPO-MD/MD-S1 -0.563636|
|flat_uniform_mismatch|flat_uniform_full|R(100)|4/20/4|0.404423|0.583475|-0.179052 [-0.413879, -0.057097]|0/0/4|PPO-MD/MD-S1 -0.530909|
|online_rank_rss_mismatch|full_var_lq_mismatch|R(100)|4/20/4|0.372123|0.370126|+0.001997 [-0.009706, +0.015698]|1/2/1|COptiDICE/MD-S1 -0.012941|
|online_rank_rss_mismatch|HyperBO 错配|R(100)|4/20/4|0.372123|0.365490|+0.006633 [-0.155222, +0.122784]|3/0/1|PPO-MD/MD-S1 -0.247273|
|online_rank_rss_mismatch|ATSLG 错配|R(100)|4/20/4|0.372123|0.451356|-0.079233 [-0.390222, +0.147353]|2/0/2|PPO-MD/MD-S1 -0.527273|
|online_rank_rss_mismatch|GP50|R(100)|4/20/4|0.372123|0.442802|-0.070678 [-0.372336, +0.145294]|2/0/2|PPO-MD/MD-S1 -0.512727|
|online_rank_rss_mismatch|严格无历史|R(100)|4/20/4|0.372123|0.420678|-0.048554 [-0.327220, +0.141608]|2/0/2|PPO-MD/MD-S1 -0.472727|
|online_rank_rss_mismatch|本文完整历史|R(100)|4/20/4|0.372123|0.586864|-0.214741 [-0.515033, -0.060708]|0/0/4|PPO-MD/MD-S1 -0.665455|
|online_rank_rss_mismatch|online_rank_rss_full|R(100)|4/20/4|0.372123|0.583193|-0.211070 [-0.509893, -0.051697]|0/0/4|PPO-MD/MD-S1 -0.661818|
|HyperBO 错配|HyperBO 完整历史|R(100)|4/20/4|0.365490|0.511636|-0.146146 [-0.227995, -0.097280]|0/0/4|PPO-MD/MD-S1 -0.269091|
|ATSLG 错配|ATSLG 完整历史|R(100)|4/20/4|0.451356|0.468766|-0.017410 [-0.057022, +0.022202]|2/0/2|PPO-MD/MD-S1 -0.076364|
|full_var_lq_mismatch|full_var_lq_full|R(100)|4/20/4|0.370126|0.582071|-0.211945 [-0.506851, -0.048943]|0/0/4|PPO-MD/MD-S1 -0.654545|
|本文错配|flat_uniform_mismatch|R_UU(100)|4/20/4|0.370120|0.416977|-0.046856 [-0.093527, -0.000356]|1/0/3|PPO-MD/MD-S1 -0.123077|
|本文错配|online_rank_rss_mismatch|R_UU(100)|4/20/4|0.370120|0.378086|-0.007966 [-0.029640, +0.004522]|2/1/1|CCPPO/MD-S1 -0.040909|
|本文错配|full_var_lq_mismatch|R_UU(100)|4/20/4|0.370120|0.370736|-0.000616 [-0.003409, +0.001562]|1/2/1|CCPPO/MD-S1 -0.004545|
|本文错配|HyperBO 错配|R_UU(100)|4/20/4|0.370120|0.348209|+0.021911 [-0.145356, +0.155729]|3/0/1|PPO-MD/MD-S1 -0.223077|
|本文错配|ATSLG 错配|R_UU(100)|4/20/4|0.370120|0.487393|-0.117272 [-0.424738, +0.065346]|2/0/2|PPO-MD/MD-S1 -0.576923|
|本文错配|GP50|R_UU(100)|4/20/4|0.370120|0.443947|-0.073827 [-0.395017, +0.135200]|2/0/2|PPO-MD/MD-S1 -0.561538|
|本文错配|严格无历史|R_UU(100)|4/20/4|0.370120|0.408293|-0.038172 [-0.347842, +0.168126]|3/0/1|PPO-MD/MD-S1 -0.507692|
|本文错配|本文完整历史|R_UU(100)|4/20/4|0.370120|0.554564|-0.184444 [-0.503471, -0.018561]|0/0/4|PPO-MD/MD-S1 -0.661538|
|flat_uniform_mismatch|online_rank_rss_mismatch|R_UU(100)|4/20/4|0.416977|0.378086|+0.038890 [+0.004878, +0.094747]|3/1/0|COptiDICE/MD-S1 +0.000000|
|flat_uniform_mismatch|full_var_lq_mismatch|R_UU(100)|4/20/4|0.416977|0.370736|+0.046241 [+0.001397, +0.093527]|3/0/1|COptiDICE/MD-S1 -0.002083|
|flat_uniform_mismatch|HyperBO 错配|R_UU(100)|4/20/4|0.416977|0.348209|+0.068767 [-0.051829, +0.202415]|3/0/1|PPO-MD/MD-S1 -0.100000|
|flat_uniform_mismatch|ATSLG 错配|R_UU(100)|4/20/4|0.416977|0.487393|-0.070416 [-0.316521, +0.096508]|2/0/2|PPO-MD/MD-S1 -0.453846|
|flat_uniform_mismatch|GP50|R_UU(100)|4/20/4|0.416977|0.443947|-0.026970 [-0.286801, +0.169457]|2/0/2|PPO-MD/MD-S1 -0.438462|
|flat_uniform_mismatch|严格无历史|R_UU(100)|4/20/4|0.416977|0.408293|+0.008684 [-0.254315, +0.204782]|3/0/1|PPO-MD/MD-S1 -0.384615|
|flat_uniform_mismatch|本文完整历史|R_UU(100)|4/20/4|0.416977|0.554564|-0.137588 [-0.409944, +0.028125]|1/0/3|PPO-MD/MD-S1 -0.538462|
|flat_uniform_mismatch|flat_uniform_full|R_UU(100)|4/20/4|0.416977|0.542473|-0.125496 [-0.356571, +0.025305]|1/0/3|PPO-MD/MD-S1 -0.461538|
|online_rank_rss_mismatch|full_var_lq_mismatch|R_UU(100)|4/20/4|0.378086|0.370736|+0.007351 [-0.003659, +0.026752]|1/1/2|Macro-DQN/MD-S1 -0.004878|
|online_rank_rss_mismatch|HyperBO 错配|R_UU(100)|4/20/4|0.378086|0.348209|+0.029877 [-0.146576, +0.185369]|3/0/1|PPO-MD/MD-S1 -0.223077|
|online_rank_rss_mismatch|ATSLG 错配|R_UU(100)|4/20/4|0.378086|0.487393|-0.109306 [-0.414510, +0.080266]|2/0/2|PPO-MD/MD-S1 -0.576923|
|online_rank_rss_mismatch|GP50|R_UU(100)|4/20/4|0.378086|0.443947|-0.065860 [-0.384790, +0.153215]|2/0/2|PPO-MD/MD-S1 -0.561538|
|online_rank_rss_mismatch|严格无历史|R_UU(100)|4/20/4|0.378086|0.408293|-0.030206 [-0.349062, +0.187737]|3/0/1|PPO-MD/MD-S1 -0.507692|
|online_rank_rss_mismatch|本文完整历史|R_UU(100)|4/20/4|0.378086|0.554564|-0.176478 [-0.504690, +0.011080]|1/0/3|PPO-MD/MD-S1 -0.661538|
|online_rank_rss_mismatch|online_rank_rss_full|R_UU(100)|4/20/4|0.378086|0.549140|-0.171054 [-0.476162, +0.002661]|1/0/3|PPO-MD/MD-S1 -0.623077|
|HyperBO 错配|HyperBO 完整历史|R_UU(100)|4/20/4|0.348209|0.491133|-0.142924 [-0.250000, -0.067315]|0/0/4|PPO-MD/MD-S1 -0.300000|
|ATSLG 错配|ATSLG 完整历史|R_UU(100)|4/20/4|0.487393|0.468329|+0.019063 [-0.038341, +0.065272]|3/0/1|PPO-MD/MD-S1 -0.061538|
|full_var_lq_mismatch|full_var_lq_full|R_UU(100)|4/20/4|0.370736|0.548247|-0.177511 [-0.471955, -0.017794]|0/0/4|PPO-MD/MD-S1 -0.615385|
|本文错配|flat_uniform_mismatch|Cluster Recall@100|4/20/4|0.670833|0.670833|-0.000000 [-0.091667, +0.075000]|2/1/1|PPO-MD/MD-S1 -0.133333|
|本文错配|online_rank_rss_mismatch|Cluster Recall@100|4/20/4|0.670833|0.645833|+0.025000 [+0.000000, +0.075000]|1/3/0|COptiDICE/MD-S1 +0.000000|
|本文错配|full_var_lq_mismatch|Cluster Recall@100|4/20/4|0.670833|0.658333|+0.012500 [+0.000000, +0.037500]|1/3/0|COptiDICE/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Cluster Recall@100|4/20/4|0.670833|0.700000|-0.029167 [-0.166667, +0.108333]|2/0/2|PPO-MD/MD-S1 -0.200000|
|本文错配|ATSLG 错配|Cluster Recall@100|4/20/4|0.670833|0.633333|+0.037500 [-0.187500, +0.225000]|2/1/1|PPO-MD/MD-S1 -0.300000|
|本文错配|GP50|Cluster Recall@100|4/20/4|0.670833|0.529167|+0.141667 [-0.150000, +0.433333]|3/0/1|PPO-MD/MD-S1 -0.333333|
|本文错配|严格无历史|Cluster Recall@100|4/20/4|0.670833|0.562500|+0.108333 [-0.166667, +0.366667]|3/0/1|PPO-MD/MD-S1 -0.333333|
|本文错配|本文完整历史|Cluster Recall@100|4/20/4|0.670833|0.720833|-0.050000 [-0.350000, +0.183333]|2/0/2|PPO-MD/MD-S1 -0.500000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Cluster Recall@100|4/20/4|0.670833|0.645833|+0.025000 [-0.025000, +0.100000]|1/2/1|COptiDICE/MD-S1 -0.033333|
|flat_uniform_mismatch|full_var_lq_mismatch|Cluster Recall@100|4/20/4|0.670833|0.658333|+0.012500 [-0.041667, +0.091667]|1/1/2|CCPPO/MD-S1 -0.050000|
|flat_uniform_mismatch|HyperBO 错配|Cluster Recall@100|4/20/4|0.670833|0.700000|-0.029167 [-0.116667, +0.058333]|2/0/2|COptiDICE/MD-S1 -0.166667|
|flat_uniform_mismatch|ATSLG 错配|Cluster Recall@100|4/20/4|0.670833|0.633333|+0.037500 [-0.112500, +0.216667]|2/0/2|PPO-MD/MD-S1 -0.166667|
|flat_uniform_mismatch|GP50|Cluster Recall@100|4/20/4|0.670833|0.529167|+0.141667 [-0.100000, +0.383333]|2/1/1|PPO-MD/MD-S1 -0.200000|
|flat_uniform_mismatch|严格无历史|Cluster Recall@100|4/20/4|0.670833|0.562500|+0.108333 [-0.100000, +0.316667]|2/1/1|PPO-MD/MD-S1 -0.200000|
|flat_uniform_mismatch|本文完整历史|Cluster Recall@100|4/20/4|0.670833|0.720833|-0.050000 [-0.275000, +0.175000]|1/1/2|PPO-MD/MD-S1 -0.366667|
|flat_uniform_mismatch|flat_uniform_full|Cluster Recall@100|4/20/4|0.670833|0.720833|-0.050000 [-0.275000, +0.175000]|1/1/2|PPO-MD/MD-S1 -0.366667|
|online_rank_rss_mismatch|full_var_lq_mismatch|Cluster Recall@100|4/20/4|0.645833|0.658333|-0.012500 [-0.037500, +0.000000]|0/3/1|CCPPO/MD-S1 -0.050000|
|online_rank_rss_mismatch|HyperBO 错配|Cluster Recall@100|4/20/4|0.645833|0.700000|-0.054167 [-0.166667, +0.058333]|2/0/2|PPO-MD/MD-S1 -0.200000|
|online_rank_rss_mismatch|ATSLG 错配|Cluster Recall@100|4/20/4|0.645833|0.633333|+0.012500 [-0.212500, +0.225000]|2/1/1|PPO-MD/MD-S1 -0.300000|
|online_rank_rss_mismatch|GP50|Cluster Recall@100|4/20/4|0.645833|0.529167|+0.116667 [-0.175000, +0.383333]|3/0/1|PPO-MD/MD-S1 -0.333333|
|online_rank_rss_mismatch|严格无历史|Cluster Recall@100|4/20/4|0.645833|0.562500|+0.083333 [-0.175000, +0.316667]|3/0/1|PPO-MD/MD-S1 -0.333333|
|online_rank_rss_mismatch|本文完整历史|Cluster Recall@100|4/20/4|0.645833|0.720833|-0.075000 [-0.375000, +0.183333]|1/1/2|PPO-MD/MD-S1 -0.500000|
|online_rank_rss_mismatch|online_rank_rss_full|Cluster Recall@100|4/20/4|0.645833|0.741667|-0.095833 [-0.387500, +0.158333]|1/0/3|PPO-MD/MD-S1 -0.500000|
|HyperBO 错配|HyperBO 完整历史|Cluster Recall@100|4/20/4|0.700000|0.779167|-0.079167 [-0.275000, +0.116667]|2/0/2|PPO-MD/MD-S1 -0.300000|
|ATSLG 错配|ATSLG 完整历史|Cluster Recall@100|4/20/4|0.633333|0.650000|-0.016667 [-0.100000, +0.066667]|1/1/2|Macro-DQN/MD-S1 -0.133333|
|full_var_lq_mismatch|full_var_lq_full|Cluster Recall@100|4/20/4|0.658333|0.720833|-0.062500 [-0.362500, +0.183333]|2/0/2|PPO-MD/MD-S1 -0.500000|
|本文错配|flat_uniform_mismatch|NLL|4/20/4|0.238868|0.243293|-0.004424 [-0.005741, -0.002528]|4/0/0|PPO-MD/MD-S1 -0.001546|
|本文错配|online_rank_rss_mismatch|NLL|4/20/4|0.238868|0.235850|+0.003018 [+0.001170, +0.005524]|0/0/4|COptiDICE/MD-S1 +0.006906|
|本文错配|full_var_lq_mismatch|NLL|4/20/4|0.238868|0.238868|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S1 +0.000000|
|本文错配|HyperBO 错配|NLL|4/20/4|0.238868|1.369294|-1.130426 [-1.571637, -0.850611]|4/0/0|Macro-DQN/MD-S1 -0.793880|
|本文错配|ATSLG 错配|NLL|4/20/4|0.238868|0.224771|+0.014097 [+0.004999, +0.027064]|0/0/4|COptiDICE/MD-S1 +0.032878|
|本文错配|GP50|NLL|4/20/4|0.238868|0.251378|-0.012510 [-0.026841, +0.004041]|3/0/1|COptiDICE/MD-S1 +0.010979|
|本文错配|严格无历史|NLL|4/20/4|0.238868|0.331348|-0.092480 [-0.106775, -0.072030]|4/0/0|COptiDICE/MD-S1 -0.060842|
|本文错配|本文完整历史|NLL|4/20/4|0.238868|0.187535|+0.051333 [+0.024154, +0.080509]|0/0/4|COptiDICE/MD-S1 +0.093483|
|flat_uniform_mismatch|online_rank_rss_mismatch|NLL|4/20/4|0.243293|0.235850|+0.007443 [+0.003756, +0.011131]|0/0/4|COptiDICE/MD-S1 +0.012379|
|flat_uniform_mismatch|full_var_lq_mismatch|NLL|4/20/4|0.243293|0.238868|+0.004424 [+0.002528, +0.005741]|0/0/4|CCPPO/MD-S1 +0.006010|
|flat_uniform_mismatch|HyperBO 错配|NLL|4/20/4|0.243293|1.369294|-1.126002 [-1.567145, -0.847259]|4/0/0|Macro-DQN/MD-S1 -0.789211|
|flat_uniform_mismatch|ATSLG 错配|NLL|4/20/4|0.243293|0.224771|+0.018522 [+0.009444, +0.031555]|0/0/4|COptiDICE/MD-S1 +0.038351|
|flat_uniform_mismatch|GP50|NLL|4/20/4|0.243293|0.251378|-0.008086 [-0.024179, +0.009313]|3/0/1|COptiDICE/MD-S1 +0.016452|
|flat_uniform_mismatch|严格无历史|NLL|4/20/4|0.243293|0.331348|-0.088055 [-0.103668, -0.066758]|4/0/0|COptiDICE/MD-S1 -0.055369|
|flat_uniform_mismatch|本文完整历史|NLL|4/20/4|0.243293|0.187535|+0.055757 [+0.028042, +0.086116]|0/0/4|COptiDICE/MD-S1 +0.098956|
|flat_uniform_mismatch|flat_uniform_full|NLL|4/20/4|0.243293|0.184923|+0.058370 [+0.030518, +0.088107]|0/0/4|COptiDICE/MD-S1 +0.100452|
|online_rank_rss_mismatch|full_var_lq_mismatch|NLL|4/20/4|0.235850|0.238868|-0.003018 [-0.005524, -0.001170]|4/0/0|PPO-MD/MD-S1 -0.000963|
|online_rank_rss_mismatch|HyperBO 错配|NLL|4/20/4|0.235850|1.369294|-1.133445 [-1.577057, -0.852507]|4/0/0|Macro-DQN/MD-S1 -0.796708|
|online_rank_rss_mismatch|ATSLG 错配|NLL|4/20/4|0.235850|0.224771|+0.011079 [+0.002534, +0.021643]|0/0/4|COptiDICE/MD-S1 +0.025972|
|online_rank_rss_mismatch|GP50|NLL|4/20/4|0.235850|0.251378|-0.015528 [-0.027908, -0.001846]|3/0/1|COptiDICE/MD-S1 +0.004073|
|online_rank_rss_mismatch|严格无历史|NLL|4/20/4|0.235850|0.331348|-0.095498 [-0.108671, -0.077917]|4/0/0|COptiDICE/MD-S1 -0.067748|
|online_rank_rss_mismatch|本文完整历史|NLL|4/20/4|0.235850|0.187535|+0.048314 [+0.021792, +0.074985]|0/0/4|COptiDICE/MD-S1 +0.086576|
|online_rank_rss_mismatch|online_rank_rss_full|NLL|4/20/4|0.235850|0.184859|+0.050991 [+0.024748, +0.078070]|0/0/4|COptiDICE/MD-S1 +0.090528|
|HyperBO 错配|HyperBO 完整历史|NLL|4/20/4|1.369294|0.237583|+1.131712 [+0.873453, +1.479626]|0/0/4|COptiDICE/MD-S1 +1.645283|
|ATSLG 错配|ATSLG 完整历史|NLL|4/20/4|0.224771|0.189493|+0.035278 [+0.020694, +0.055478]|0/0/4|COptiDICE/MD-S1 +0.065686|
|full_var_lq_mismatch|full_var_lq_full|NLL|4/20/4|0.238868|0.187535|+0.051333 [+0.024154, +0.080509]|0/0/4|COptiDICE/MD-S1 +0.093483|
|本文错配|flat_uniform_mismatch|Brier|4/20/4|0.063784|0.064574|-0.000790 [-0.001190, -0.000354]|4/0/0|PPO-MD/MD-S1 -0.000187|
|本文错配|online_rank_rss_mismatch|Brier|4/20/4|0.063784|0.063213|+0.000571 [+0.000126, +0.001246]|0/0/4|COptiDICE/MD-S1 +0.001611|
|本文错配|full_var_lq_mismatch|Brier|4/20/4|0.063784|0.063784|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Brier|4/20/4|0.063784|0.085368|-0.021584 [-0.028081, -0.015088]|4/0/0|Macro-DQN/MD-S1 -0.014438|
|本文错配|ATSLG 错配|Brier|4/20/4|0.063784|0.061692|+0.002091 [+0.001074, +0.003170]|0/0/4|COptiDICE/MD-S1 +0.003686|
|本文错配|GP50|Brier|4/20/4|0.063784|0.065063|-0.001279 [-0.004185, +0.002625]|3/0/1|COptiDICE/MD-S1 +0.004313|
|本文错配|严格无历史|Brier|4/20/4|0.063784|0.086707|-0.022924 [-0.025103, -0.019944]|4/0/0|COptiDICE/MD-S1 -0.018317|
|本文错配|本文完整历史|Brier|4/20/4|0.063784|0.055209|+0.008575 [-0.000017, +0.019866]|1/0/3|COptiDICE/MD-S1 +0.025681|
|flat_uniform_mismatch|online_rank_rss_mismatch|Brier|4/20/4|0.064574|0.063213|+0.001361 [+0.000521, +0.002450]|0/0/4|COptiDICE/MD-S1 +0.002931|
|flat_uniform_mismatch|full_var_lq_mismatch|Brier|4/20/4|0.064574|0.063784|+0.000790 [+0.000354, +0.001190]|0/0/4|COptiDICE/MD-S1 +0.001320|
|flat_uniform_mismatch|HyperBO 错配|Brier|4/20/4|0.064574|0.085368|-0.020794 [-0.026994, -0.014594]|4/0/0|Macro-DQN/MD-S1 -0.013638|
|flat_uniform_mismatch|ATSLG 错配|Brier|4/20/4|0.064574|0.061692|+0.002881 [+0.001721, +0.004374]|0/0/4|COptiDICE/MD-S1 +0.005006|
|flat_uniform_mismatch|GP50|Brier|4/20/4|0.064574|0.065063|-0.000489 [-0.003831, +0.003815]|3/0/1|COptiDICE/MD-S1 +0.005633|
|flat_uniform_mismatch|严格无历史|Brier|4/20/4|0.064574|0.086707|-0.022133 [-0.024610, -0.018754]|4/0/0|COptiDICE/MD-S1 -0.016997|
|flat_uniform_mismatch|本文完整历史|Brier|4/20/4|0.064574|0.055209|+0.009365 [+0.000810, +0.021070]|1/0/3|COptiDICE/MD-S1 +0.027001|
|flat_uniform_mismatch|flat_uniform_full|Brier|4/20/4|0.064574|0.055558|+0.009016 [+0.000353, +0.020696]|1/0/3|COptiDICE/MD-S1 +0.026679|
|online_rank_rss_mismatch|full_var_lq_mismatch|Brier|4/20/4|0.063213|0.063784|-0.000571 [-0.001246, -0.000126]|4/0/0|PPO-MD/MD-S1 -0.000100|
|online_rank_rss_mismatch|HyperBO 错配|Brier|4/20/4|0.063213|0.085368|-0.022155 [-0.028962, -0.015348]|4/0/0|Macro-DQN/MD-S1 -0.014858|
|online_rank_rss_mismatch|ATSLG 错配|Brier|4/20/4|0.063213|0.061692|+0.001521 [+0.000669, +0.002205]|0/0/4|PPO-MD/MD-S1 +0.002335|
|online_rank_rss_mismatch|GP50|Brier|4/20/4|0.063213|0.065063|-0.001850 [-0.004298, +0.001312]|3/0/1|COptiDICE/MD-S1 +0.002702|
|online_rank_rss_mismatch|严格无历史|Brier|4/20/4|0.063213|0.086707|-0.023494 [-0.025364, -0.021257]|4/0/0|COptiDICE/MD-S1 -0.019929|
|online_rank_rss_mismatch|本文完整历史|Brier|4/20/4|0.063213|0.055209|+0.008004 [-0.000303, +0.018620]|1/0/3|COptiDICE/MD-S1 +0.024070|
|online_rank_rss_mismatch|online_rank_rss_full|Brier|4/20/4|0.063213|0.055060|+0.008153 [-0.000458, +0.018679]|1/0/3|COptiDICE/MD-S1 +0.024392|
|HyperBO 错配|HyperBO 完整历史|Brier|4/20/4|0.085368|0.054630|+0.030738 [+0.020442, +0.041034]|0/0/4|COptiDICE/MD-S1 +0.044706|
|ATSLG 错配|ATSLG 完整历史|Brier|4/20/4|0.061692|0.056760|+0.004933 [-0.001387, +0.013744]|1/0/3|COptiDICE/MD-S1 +0.017796|
|full_var_lq_mismatch|full_var_lq_full|Brier|4/20/4|0.063784|0.055209|+0.008575 [-0.000017, +0.019866]|1/0/3|COptiDICE/MD-S1 +0.025681|
|本文错配|flat_uniform_mismatch|Top20|4/20/4|6.650000|6.750000|-0.100000 [-0.300000, +0.100000]|1/1/2|COptiDICE/MD-S1 -0.400000|
|本文错配|online_rank_rss_mismatch|Top20|4/20/4|6.650000|6.650000|-0.000000 [-0.150000, +0.150000]|1/2/1|COptiDICE/MD-S1 -0.200000|
|本文错配|full_var_lq_mismatch|Top20|4/20/4|6.650000|6.650000|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Top20|4/20/4|6.650000|6.850000|-0.200000 [-3.650000, +3.100000]|2/0/2|COptiDICE/MD-S1 -5.400000|
|本文错配|ATSLG 错配|Top20|4/20/4|6.650000|6.950000|-0.300000 [-3.800000, +3.200000]|2/0/2|PPO-MD/MD-S1 -4.600000|
|本文错配|GP50|Top20|4/20/4|6.650000|8.100000|-1.450000 [-5.900000, +2.650000]|1/0/3|COptiDICE/MD-S1 -7.600000|
|本文错配|严格无历史|Top20|4/20/4|6.650000|8.500000|-1.850000 [-6.400000, +2.800000]|1/0/3|PPO-MD/MD-S1 -6.600000|
|本文错配|本文完整历史|Top20|4/20/4|6.650000|7.600000|-0.950000 [-5.700000, +3.800000]|2/0/2|PPO-MD/MD-S1 -6.200000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Top20|4/20/4|6.750000|6.650000|+0.100000 [-0.100000, +0.200000]|3/0/1|CCPPO/MD-S1 -0.200000|
|flat_uniform_mismatch|full_var_lq_mismatch|Top20|4/20/4|6.750000|6.650000|+0.100000 [-0.100000, +0.300000]|2/1/1|CCPPO/MD-S1 -0.200000|
|flat_uniform_mismatch|HyperBO 错配|Top20|4/20/4|6.750000|6.850000|-0.100000 [-3.400000, +3.100000]|2/0/2|COptiDICE/MD-S1 -5.000000|
|flat_uniform_mismatch|ATSLG 错配|Top20|4/20/4|6.750000|6.950000|-0.200000 [-3.500000, +3.100000]|2/0/2|PPO-MD/MD-S1 -4.400000|
|flat_uniform_mismatch|GP50|Top20|4/20/4|6.750000|8.100000|-1.350000 [-5.650000, +2.700000]|1/0/3|COptiDICE/MD-S1 -7.200000|
|flat_uniform_mismatch|严格无历史|Top20|4/20/4|6.750000|8.500000|-1.750000 [-6.100000, +2.900000]|1/0/3|PPO-MD/MD-S1 -6.400000|
|flat_uniform_mismatch|本文完整历史|Top20|4/20/4|6.750000|7.600000|-0.850000 [-5.400000, +3.700000]|2/0/2|PPO-MD/MD-S1 -6.000000|
|flat_uniform_mismatch|flat_uniform_full|Top20|4/20/4|6.750000|7.650000|-0.900000 [-5.200000, +3.400000]|2/0/2|PPO-MD/MD-S1 -5.800000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Top20|4/20/4|6.650000|6.650000|+0.000000 [-0.150000, +0.150000]|1/2/1|Macro-DQN/MD-S1 -0.200000|
|online_rank_rss_mismatch|HyperBO 错配|Top20|4/20/4|6.650000|6.850000|-0.200000 [-3.500000, +3.000000]|2/0/2|COptiDICE/MD-S1 -5.200000|
|online_rank_rss_mismatch|ATSLG 错配|Top20|4/20/4|6.650000|6.950000|-0.300000 [-3.700000, +3.100000]|2/0/2|PPO-MD/MD-S1 -4.600000|
|online_rank_rss_mismatch|GP50|Top20|4/20/4|6.650000|8.100000|-1.450000 [-5.750000, +2.500000]|1/0/3|COptiDICE/MD-S1 -7.400000|
|online_rank_rss_mismatch|严格无历史|Top20|4/20/4|6.650000|8.500000|-1.850000 [-6.300000, +2.700000]|1/0/3|PPO-MD/MD-S1 -6.600000|
|online_rank_rss_mismatch|本文完整历史|Top20|4/20/4|6.650000|7.600000|-0.950000 [-5.600000, +3.700000]|2/0/2|PPO-MD/MD-S1 -6.200000|
|online_rank_rss_mismatch|online_rank_rss_full|Top20|4/20/4|6.650000|8.400000|-1.750000 [-6.800000, +3.300000]|2/0/2|PPO-MD/MD-S1 -9.400000|
|HyperBO 错配|HyperBO 完整历史|Top20|4/20/4|6.850000|9.350000|-2.500000 [-6.850000, +0.750000]|1/0/3|PPO-MD/MD-S1 -8.800000|
|ATSLG 错配|ATSLG 完整历史|Top20|4/20/4|6.950000|8.400000|-1.450000 [-4.000000, +1.100000]|2/0/2|PPO-MD/MD-S1 -5.200000|
|full_var_lq_mismatch|full_var_lq_full|Top20|4/20/4|6.650000|7.600000|-0.950000 [-5.700000, +3.800000]|2/0/2|PPO-MD/MD-S1 -6.200000|
|本文错配|flat_uniform_mismatch|首次越线步数|4/20/4|39.450000|0.000000|+39.450000 [+15.900000, +52.150000]|0/0/4|PPO-MD/MD-S1 +53.000000|
|本文错配|online_rank_rss_mismatch|首次越线步数|4/20/4|39.450000|38.850000|+0.600000 [-8.400000, +10.700000]|2/1/1|CCPPO/MD-S1 +14.600000|
|flat_uniform_mismatch|online_rank_rss_mismatch|首次越线步数|4/20/4|0.000000|38.850000|-38.850000 [-57.400000, -16.650000]|4/0/0|COptiDICE/MD-S1 -4.200000|
|本文错配|flat_uniform_mismatch|未越线比例|4/20/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S1 +0.000000|
|本文错配|online_rank_rss_mismatch|未越线比例|4/20/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S1 +0.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|未越线比例|4/20/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S1 +0.000000|

## MD-S1 PPO-MD

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|本文错配|flat_uniform_mismatch|AURC|1/5/1|0.256614|0.329636|-0.073023 —|0/0/1|PPO-MD/MD-S1 -0.073023|
|本文错配|online_rank_rss_mismatch|AURC|1/5/1|0.256614|0.260386|-0.003773 —|0/0/1|PPO-MD/MD-S1 -0.003773|
|本文错配|full_var_lq_mismatch|AURC|1/5/1|0.256614|0.258614|-0.002000 —|0/0/1|PPO-MD/MD-S1 -0.002000|
|本文错配|HyperBO 错配|AURC|1/5/1|0.256614|0.399977|-0.143364 —|0/0/1|PPO-MD/MD-S1 -0.143364|
|本文错配|ATSLG 错配|AURC|1/5/1|0.256614|0.573295|-0.316682 —|0/0/1|PPO-MD/MD-S1 -0.316682|
|本文错配|GP50|AURC|1/5/1|0.256614|0.584364|-0.327750 —|0/0/1|PPO-MD/MD-S1 -0.327750|
|本文错配|严格无历史|AURC|1/5/1|0.256614|0.554045|-0.297432 —|0/0/1|PPO-MD/MD-S1 -0.297432|
|本文错配|本文完整历史|AURC|1/5/1|0.256614|0.676795|-0.420182 —|0/0/1|PPO-MD/MD-S1 -0.420182|
|flat_uniform_mismatch|online_rank_rss_mismatch|AURC|1/5/1|0.329636|0.260386|+0.069250 —|1/0/0|PPO-MD/MD-S1 +0.069250|
|flat_uniform_mismatch|full_var_lq_mismatch|AURC|1/5/1|0.329636|0.258614|+0.071023 —|1/0/0|PPO-MD/MD-S1 +0.071023|
|flat_uniform_mismatch|HyperBO 错配|AURC|1/5/1|0.329636|0.399977|-0.070341 —|0/0/1|PPO-MD/MD-S1 -0.070341|
|flat_uniform_mismatch|ATSLG 错配|AURC|1/5/1|0.329636|0.573295|-0.243659 —|0/0/1|PPO-MD/MD-S1 -0.243659|
|flat_uniform_mismatch|GP50|AURC|1/5/1|0.329636|0.584364|-0.254727 —|0/0/1|PPO-MD/MD-S1 -0.254727|
|flat_uniform_mismatch|严格无历史|AURC|1/5/1|0.329636|0.554045|-0.224409 —|0/0/1|PPO-MD/MD-S1 -0.224409|
|flat_uniform_mismatch|本文完整历史|AURC|1/5/1|0.329636|0.676795|-0.347159 —|0/0/1|PPO-MD/MD-S1 -0.347159|
|flat_uniform_mismatch|flat_uniform_full|AURC|1/5/1|0.329636|0.672614|-0.342977 —|0/0/1|PPO-MD/MD-S1 -0.342977|
|online_rank_rss_mismatch|full_var_lq_mismatch|AURC|1/5/1|0.260386|0.258614|+0.001773 —|1/0/0|PPO-MD/MD-S1 +0.001773|
|online_rank_rss_mismatch|HyperBO 错配|AURC|1/5/1|0.260386|0.399977|-0.139591 —|0/0/1|PPO-MD/MD-S1 -0.139591|
|online_rank_rss_mismatch|ATSLG 错配|AURC|1/5/1|0.260386|0.573295|-0.312909 —|0/0/1|PPO-MD/MD-S1 -0.312909|
|online_rank_rss_mismatch|GP50|AURC|1/5/1|0.260386|0.584364|-0.323977 —|0/0/1|PPO-MD/MD-S1 -0.323977|
|online_rank_rss_mismatch|严格无历史|AURC|1/5/1|0.260386|0.554045|-0.293659 —|0/0/1|PPO-MD/MD-S1 -0.293659|
|online_rank_rss_mismatch|本文完整历史|AURC|1/5/1|0.260386|0.676795|-0.416409 —|0/0/1|PPO-MD/MD-S1 -0.416409|
|online_rank_rss_mismatch|online_rank_rss_full|AURC|1/5/1|0.260386|0.691295|-0.430909 —|0/0/1|PPO-MD/MD-S1 -0.430909|
|HyperBO 错配|HyperBO 完整历史|AURC|1/5/1|0.399977|0.574205|-0.174227 —|0/0/1|PPO-MD/MD-S1 -0.174227|
|ATSLG 错配|ATSLG 完整历史|AURC|1/5/1|0.573295|0.654432|-0.081136 —|0/0/1|PPO-MD/MD-S1 -0.081136|
|full_var_lq_mismatch|full_var_lq_full|AURC|1/5/1|0.258614|0.684182|-0.425568 —|0/0/1|PPO-MD/MD-S1 -0.425568|
|本文错配|flat_uniform_mismatch|Oracle 归一化效率|1/5/1|0.275222|0.353541|-0.078318 —|0/0/1|PPO-MD/MD-S1 -0.078318|
|本文错配|online_rank_rss_mismatch|Oracle 归一化效率|1/5/1|0.275222|0.279269|-0.004046 —|0/0/1|PPO-MD/MD-S1 -0.004046|
|本文错配|full_var_lq_mismatch|Oracle 归一化效率|1/5/1|0.275222|0.277367|-0.002145 —|0/0/1|PPO-MD/MD-S1 -0.002145|
|本文错配|HyperBO 错配|Oracle 归一化效率|1/5/1|0.275222|0.428982|-0.153760 —|0/0/1|PPO-MD/MD-S1 -0.153760|
|本文错配|ATSLG 错配|Oracle 归一化效率|1/5/1|0.275222|0.614869|-0.339647 —|0/0/1|PPO-MD/MD-S1 -0.339647|
|本文错配|GP50|Oracle 归一化效率|1/5/1|0.275222|0.626740|-0.351517 —|0/0/1|PPO-MD/MD-S1 -0.351517|
|本文错配|严格无历史|Oracle 归一化效率|1/5/1|0.275222|0.594223|-0.319001 —|0/0/1|PPO-MD/MD-S1 -0.319001|
|本文错配|本文完整历史|Oracle 归一化效率|1/5/1|0.275222|0.725874|-0.450652 —|0/0/1|PPO-MD/MD-S1 -0.450652|
|flat_uniform_mismatch|online_rank_rss_mismatch|Oracle 归一化效率|1/5/1|0.353541|0.279269|+0.074272 —|1/0/0|PPO-MD/MD-S1 +0.074272|
|flat_uniform_mismatch|full_var_lq_mismatch|Oracle 归一化效率|1/5/1|0.353541|0.277367|+0.076173 —|1/0/0|PPO-MD/MD-S1 +0.076173|
|flat_uniform_mismatch|HyperBO 错配|Oracle 归一化效率|1/5/1|0.353541|0.428982|-0.075442 —|0/0/1|PPO-MD/MD-S1 -0.075442|
|flat_uniform_mismatch|ATSLG 错配|Oracle 归一化效率|1/5/1|0.353541|0.614869|-0.261328 —|0/0/1|PPO-MD/MD-S1 -0.261328|
|flat_uniform_mismatch|GP50|Oracle 归一化效率|1/5/1|0.353541|0.626740|-0.273199 —|0/0/1|PPO-MD/MD-S1 -0.273199|
|flat_uniform_mismatch|严格无历史|Oracle 归一化效率|1/5/1|0.353541|0.594223|-0.240683 —|0/0/1|PPO-MD/MD-S1 -0.240683|
|flat_uniform_mismatch|本文完整历史|Oracle 归一化效率|1/5/1|0.353541|0.725874|-0.372334 —|0/0/1|PPO-MD/MD-S1 -0.372334|
|flat_uniform_mismatch|flat_uniform_full|Oracle 归一化效率|1/5/1|0.353541|0.721389|-0.367849 —|0/0/1|PPO-MD/MD-S1 -0.367849|
|online_rank_rss_mismatch|full_var_lq_mismatch|Oracle 归一化效率|1/5/1|0.279269|0.277367|+0.001901 —|1/0/0|PPO-MD/MD-S1 +0.001901|
|online_rank_rss_mismatch|HyperBO 错配|Oracle 归一化效率|1/5/1|0.279269|0.428982|-0.149714 —|0/0/1|PPO-MD/MD-S1 -0.149714|
|online_rank_rss_mismatch|ATSLG 错配|Oracle 归一化效率|1/5/1|0.279269|0.614869|-0.335600 —|0/0/1|PPO-MD/MD-S1 -0.335600|
|online_rank_rss_mismatch|GP50|Oracle 归一化效率|1/5/1|0.279269|0.626740|-0.347471 —|0/0/1|PPO-MD/MD-S1 -0.347471|
|online_rank_rss_mismatch|严格无历史|Oracle 归一化效率|1/5/1|0.279269|0.594223|-0.314954 —|0/0/1|PPO-MD/MD-S1 -0.314954|
|online_rank_rss_mismatch|本文完整历史|Oracle 归一化效率|1/5/1|0.279269|0.725874|-0.446606 —|0/0/1|PPO-MD/MD-S1 -0.446606|
|online_rank_rss_mismatch|online_rank_rss_full|Oracle 归一化效率|1/5/1|0.279269|0.741426|-0.462157 —|0/0/1|PPO-MD/MD-S1 -0.462157|
|HyperBO 错配|HyperBO 完整历史|Oracle 归一化效率|1/5/1|0.428982|0.615844|-0.186862 —|0/0/1|PPO-MD/MD-S1 -0.186862|
|ATSLG 错配|ATSLG 完整历史|Oracle 归一化效率|1/5/1|0.614869|0.701889|-0.087020 —|0/0/1|PPO-MD/MD-S1 -0.087020|
|full_var_lq_mismatch|full_var_lq_full|Oracle 归一化效率|1/5/1|0.277367|0.733796|-0.456429 —|0/0/1|PPO-MD/MD-S1 -0.456429|
|本文错配|flat_uniform_mismatch|R(100)|1/5/1|0.152727|0.254545|-0.101818 —|0/0/1|PPO-MD/MD-S1 -0.101818|
|本文错配|online_rank_rss_mismatch|R(100)|1/5/1|0.152727|0.152727|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|本文错配|full_var_lq_mismatch|R(100)|1/5/1|0.152727|0.152727|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|本文错配|HyperBO 错配|R(100)|1/5/1|0.152727|0.400000|-0.247273 —|0/0/1|PPO-MD/MD-S1 -0.247273|
|本文错配|ATSLG 错配|R(100)|1/5/1|0.152727|0.680000|-0.527273 —|0/0/1|PPO-MD/MD-S1 -0.527273|
|本文错配|GP50|R(100)|1/5/1|0.152727|0.665455|-0.512727 —|0/0/1|PPO-MD/MD-S1 -0.512727|
|本文错配|严格无历史|R(100)|1/5/1|0.152727|0.625455|-0.472727 —|0/0/1|PPO-MD/MD-S1 -0.472727|
|本文错配|本文完整历史|R(100)|1/5/1|0.152727|0.818182|-0.665455 —|0/0/1|PPO-MD/MD-S1 -0.665455|
|flat_uniform_mismatch|online_rank_rss_mismatch|R(100)|1/5/1|0.254545|0.152727|+0.101818 —|1/0/0|PPO-MD/MD-S1 +0.101818|
|flat_uniform_mismatch|full_var_lq_mismatch|R(100)|1/5/1|0.254545|0.152727|+0.101818 —|1/0/0|PPO-MD/MD-S1 +0.101818|
|flat_uniform_mismatch|HyperBO 错配|R(100)|1/5/1|0.254545|0.400000|-0.145455 —|0/0/1|PPO-MD/MD-S1 -0.145455|
|flat_uniform_mismatch|ATSLG 错配|R(100)|1/5/1|0.254545|0.680000|-0.425455 —|0/0/1|PPO-MD/MD-S1 -0.425455|
|flat_uniform_mismatch|GP50|R(100)|1/5/1|0.254545|0.665455|-0.410909 —|0/0/1|PPO-MD/MD-S1 -0.410909|
|flat_uniform_mismatch|严格无历史|R(100)|1/5/1|0.254545|0.625455|-0.370909 —|0/0/1|PPO-MD/MD-S1 -0.370909|
|flat_uniform_mismatch|本文完整历史|R(100)|1/5/1|0.254545|0.818182|-0.563636 —|0/0/1|PPO-MD/MD-S1 -0.563636|
|flat_uniform_mismatch|flat_uniform_full|R(100)|1/5/1|0.254545|0.785455|-0.530909 —|0/0/1|PPO-MD/MD-S1 -0.530909|
|online_rank_rss_mismatch|full_var_lq_mismatch|R(100)|1/5/1|0.152727|0.152727|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|online_rank_rss_mismatch|HyperBO 错配|R(100)|1/5/1|0.152727|0.400000|-0.247273 —|0/0/1|PPO-MD/MD-S1 -0.247273|
|online_rank_rss_mismatch|ATSLG 错配|R(100)|1/5/1|0.152727|0.680000|-0.527273 —|0/0/1|PPO-MD/MD-S1 -0.527273|
|online_rank_rss_mismatch|GP50|R(100)|1/5/1|0.152727|0.665455|-0.512727 —|0/0/1|PPO-MD/MD-S1 -0.512727|
|online_rank_rss_mismatch|严格无历史|R(100)|1/5/1|0.152727|0.625455|-0.472727 —|0/0/1|PPO-MD/MD-S1 -0.472727|
|online_rank_rss_mismatch|本文完整历史|R(100)|1/5/1|0.152727|0.818182|-0.665455 —|0/0/1|PPO-MD/MD-S1 -0.665455|
|online_rank_rss_mismatch|online_rank_rss_full|R(100)|1/5/1|0.152727|0.814545|-0.661818 —|0/0/1|PPO-MD/MD-S1 -0.661818|
|HyperBO 错配|HyperBO 完整历史|R(100)|1/5/1|0.400000|0.669091|-0.269091 —|0/0/1|PPO-MD/MD-S1 -0.269091|
|ATSLG 错配|ATSLG 完整历史|R(100)|1/5/1|0.680000|0.756364|-0.076364 —|0/0/1|PPO-MD/MD-S1 -0.076364|
|full_var_lq_mismatch|full_var_lq_full|R(100)|1/5/1|0.152727|0.807273|-0.654545 —|0/0/1|PPO-MD/MD-S1 -0.654545|
|本文错配|flat_uniform_mismatch|R_UU(100)|1/5/1|0.153846|0.276923|-0.123077 —|0/0/1|PPO-MD/MD-S1 -0.123077|
|本文错配|online_rank_rss_mismatch|R_UU(100)|1/5/1|0.153846|0.153846|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|本文错配|full_var_lq_mismatch|R_UU(100)|1/5/1|0.153846|0.153846|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|本文错配|HyperBO 错配|R_UU(100)|1/5/1|0.153846|0.376923|-0.223077 —|0/0/1|PPO-MD/MD-S1 -0.223077|
|本文错配|ATSLG 错配|R_UU(100)|1/5/1|0.153846|0.730769|-0.576923 —|0/0/1|PPO-MD/MD-S1 -0.576923|
|本文错配|GP50|R_UU(100)|1/5/1|0.153846|0.715385|-0.561538 —|0/0/1|PPO-MD/MD-S1 -0.561538|
|本文错配|严格无历史|R_UU(100)|1/5/1|0.153846|0.661538|-0.507692 —|0/0/1|PPO-MD/MD-S1 -0.507692|
|本文错配|本文完整历史|R_UU(100)|1/5/1|0.153846|0.815385|-0.661538 —|0/0/1|PPO-MD/MD-S1 -0.661538|
|flat_uniform_mismatch|online_rank_rss_mismatch|R_UU(100)|1/5/1|0.276923|0.153846|+0.123077 —|1/0/0|PPO-MD/MD-S1 +0.123077|
|flat_uniform_mismatch|full_var_lq_mismatch|R_UU(100)|1/5/1|0.276923|0.153846|+0.123077 —|1/0/0|PPO-MD/MD-S1 +0.123077|
|flat_uniform_mismatch|HyperBO 错配|R_UU(100)|1/5/1|0.276923|0.376923|-0.100000 —|0/0/1|PPO-MD/MD-S1 -0.100000|
|flat_uniform_mismatch|ATSLG 错配|R_UU(100)|1/5/1|0.276923|0.730769|-0.453846 —|0/0/1|PPO-MD/MD-S1 -0.453846|
|flat_uniform_mismatch|GP50|R_UU(100)|1/5/1|0.276923|0.715385|-0.438462 —|0/0/1|PPO-MD/MD-S1 -0.438462|
|flat_uniform_mismatch|严格无历史|R_UU(100)|1/5/1|0.276923|0.661538|-0.384615 —|0/0/1|PPO-MD/MD-S1 -0.384615|
|flat_uniform_mismatch|本文完整历史|R_UU(100)|1/5/1|0.276923|0.815385|-0.538462 —|0/0/1|PPO-MD/MD-S1 -0.538462|
|flat_uniform_mismatch|flat_uniform_full|R_UU(100)|1/5/1|0.276923|0.738462|-0.461538 —|0/0/1|PPO-MD/MD-S1 -0.461538|
|online_rank_rss_mismatch|full_var_lq_mismatch|R_UU(100)|1/5/1|0.153846|0.153846|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|online_rank_rss_mismatch|HyperBO 错配|R_UU(100)|1/5/1|0.153846|0.376923|-0.223077 —|0/0/1|PPO-MD/MD-S1 -0.223077|
|online_rank_rss_mismatch|ATSLG 错配|R_UU(100)|1/5/1|0.153846|0.730769|-0.576923 —|0/0/1|PPO-MD/MD-S1 -0.576923|
|online_rank_rss_mismatch|GP50|R_UU(100)|1/5/1|0.153846|0.715385|-0.561538 —|0/0/1|PPO-MD/MD-S1 -0.561538|
|online_rank_rss_mismatch|严格无历史|R_UU(100)|1/5/1|0.153846|0.661538|-0.507692 —|0/0/1|PPO-MD/MD-S1 -0.507692|
|online_rank_rss_mismatch|本文完整历史|R_UU(100)|1/5/1|0.153846|0.815385|-0.661538 —|0/0/1|PPO-MD/MD-S1 -0.661538|
|online_rank_rss_mismatch|online_rank_rss_full|R_UU(100)|1/5/1|0.153846|0.776923|-0.623077 —|0/0/1|PPO-MD/MD-S1 -0.623077|
|HyperBO 错配|HyperBO 完整历史|R_UU(100)|1/5/1|0.376923|0.676923|-0.300000 —|0/0/1|PPO-MD/MD-S1 -0.300000|
|ATSLG 错配|ATSLG 完整历史|R_UU(100)|1/5/1|0.730769|0.792308|-0.061538 —|0/0/1|PPO-MD/MD-S1 -0.061538|
|full_var_lq_mismatch|full_var_lq_full|R_UU(100)|1/5/1|0.153846|0.769231|-0.615385 —|0/0/1|PPO-MD/MD-S1 -0.615385|
|本文错配|flat_uniform_mismatch|Cluster Recall@100|1/5/1|0.500000|0.633333|-0.133333 —|0/0/1|PPO-MD/MD-S1 -0.133333|
|本文错配|online_rank_rss_mismatch|Cluster Recall@100|1/5/1|0.500000|0.500000|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|本文错配|full_var_lq_mismatch|Cluster Recall@100|1/5/1|0.500000|0.500000|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Cluster Recall@100|1/5/1|0.500000|0.700000|-0.200000 —|0/0/1|PPO-MD/MD-S1 -0.200000|
|本文错配|ATSLG 错配|Cluster Recall@100|1/5/1|0.500000|0.800000|-0.300000 —|0/0/1|PPO-MD/MD-S1 -0.300000|
|本文错配|GP50|Cluster Recall@100|1/5/1|0.500000|0.833333|-0.333333 —|0/0/1|PPO-MD/MD-S1 -0.333333|
|本文错配|严格无历史|Cluster Recall@100|1/5/1|0.500000|0.833333|-0.333333 —|0/0/1|PPO-MD/MD-S1 -0.333333|
|本文错配|本文完整历史|Cluster Recall@100|1/5/1|0.500000|1.000000|-0.500000 —|0/0/1|PPO-MD/MD-S1 -0.500000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Cluster Recall@100|1/5/1|0.633333|0.500000|+0.133333 —|1/0/0|PPO-MD/MD-S1 +0.133333|
|flat_uniform_mismatch|full_var_lq_mismatch|Cluster Recall@100|1/5/1|0.633333|0.500000|+0.133333 —|1/0/0|PPO-MD/MD-S1 +0.133333|
|flat_uniform_mismatch|HyperBO 错配|Cluster Recall@100|1/5/1|0.633333|0.700000|-0.066667 —|0/0/1|PPO-MD/MD-S1 -0.066667|
|flat_uniform_mismatch|ATSLG 错配|Cluster Recall@100|1/5/1|0.633333|0.800000|-0.166667 —|0/0/1|PPO-MD/MD-S1 -0.166667|
|flat_uniform_mismatch|GP50|Cluster Recall@100|1/5/1|0.633333|0.833333|-0.200000 —|0/0/1|PPO-MD/MD-S1 -0.200000|
|flat_uniform_mismatch|严格无历史|Cluster Recall@100|1/5/1|0.633333|0.833333|-0.200000 —|0/0/1|PPO-MD/MD-S1 -0.200000|
|flat_uniform_mismatch|本文完整历史|Cluster Recall@100|1/5/1|0.633333|1.000000|-0.366667 —|0/0/1|PPO-MD/MD-S1 -0.366667|
|flat_uniform_mismatch|flat_uniform_full|Cluster Recall@100|1/5/1|0.633333|1.000000|-0.366667 —|0/0/1|PPO-MD/MD-S1 -0.366667|
|online_rank_rss_mismatch|full_var_lq_mismatch|Cluster Recall@100|1/5/1|0.500000|0.500000|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|online_rank_rss_mismatch|HyperBO 错配|Cluster Recall@100|1/5/1|0.500000|0.700000|-0.200000 —|0/0/1|PPO-MD/MD-S1 -0.200000|
|online_rank_rss_mismatch|ATSLG 错配|Cluster Recall@100|1/5/1|0.500000|0.800000|-0.300000 —|0/0/1|PPO-MD/MD-S1 -0.300000|
|online_rank_rss_mismatch|GP50|Cluster Recall@100|1/5/1|0.500000|0.833333|-0.333333 —|0/0/1|PPO-MD/MD-S1 -0.333333|
|online_rank_rss_mismatch|严格无历史|Cluster Recall@100|1/5/1|0.500000|0.833333|-0.333333 —|0/0/1|PPO-MD/MD-S1 -0.333333|
|online_rank_rss_mismatch|本文完整历史|Cluster Recall@100|1/5/1|0.500000|1.000000|-0.500000 —|0/0/1|PPO-MD/MD-S1 -0.500000|
|online_rank_rss_mismatch|online_rank_rss_full|Cluster Recall@100|1/5/1|0.500000|1.000000|-0.500000 —|0/0/1|PPO-MD/MD-S1 -0.500000|
|HyperBO 错配|HyperBO 完整历史|Cluster Recall@100|1/5/1|0.700000|1.000000|-0.300000 —|0/0/1|PPO-MD/MD-S1 -0.300000|
|ATSLG 错配|ATSLG 完整历史|Cluster Recall@100|1/5/1|0.800000|0.800000|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|full_var_lq_mismatch|full_var_lq_full|Cluster Recall@100|1/5/1|0.500000|1.000000|-0.500000 —|0/0/1|PPO-MD/MD-S1 -0.500000|
|本文错配|flat_uniform_mismatch|NLL|1/5/1|0.182830|0.184376|-0.001546 —|1/0/0|PPO-MD/MD-S1 -0.001546|
|本文错配|online_rank_rss_mismatch|NLL|1/5/1|0.182830|0.181867|+0.000963 —|0/0/1|PPO-MD/MD-S1 +0.000963|
|本文错配|full_var_lq_mismatch|NLL|1/5/1|0.182830|0.182830|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|本文错配|HyperBO 错配|NLL|1/5/1|0.182830|1.090173|-0.907342 —|1/0/0|PPO-MD/MD-S1 -0.907342|
|本文错配|ATSLG 错配|NLL|1/5/1|0.182830|0.173209|+0.009621 —|0/0/1|PPO-MD/MD-S1 +0.009621|
|本文错配|GP50|NLL|1/5/1|0.182830|0.214390|-0.031560 —|1/0/0|PPO-MD/MD-S1 -0.031560|
|本文错配|严格无历史|NLL|1/5/1|0.182830|0.290786|-0.107955 —|1/0/0|PPO-MD/MD-S1 -0.107955|
|本文错配|本文完整历史|NLL|1/5/1|0.182830|0.125747|+0.057083 —|0/0/1|PPO-MD/MD-S1 +0.057083|
|flat_uniform_mismatch|online_rank_rss_mismatch|NLL|1/5/1|0.184376|0.181867|+0.002509 —|0/0/1|PPO-MD/MD-S1 +0.002509|
|flat_uniform_mismatch|full_var_lq_mismatch|NLL|1/5/1|0.184376|0.182830|+0.001546 —|0/0/1|PPO-MD/MD-S1 +0.001546|
|flat_uniform_mismatch|HyperBO 错配|NLL|1/5/1|0.184376|1.090173|-0.905796 —|1/0/0|PPO-MD/MD-S1 -0.905796|
|flat_uniform_mismatch|ATSLG 错配|NLL|1/5/1|0.184376|0.173209|+0.011167 —|0/0/1|PPO-MD/MD-S1 +0.011167|
|flat_uniform_mismatch|GP50|NLL|1/5/1|0.184376|0.214390|-0.030014 —|1/0/0|PPO-MD/MD-S1 -0.030014|
|flat_uniform_mismatch|严格无历史|NLL|1/5/1|0.184376|0.290786|-0.106409 —|1/0/0|PPO-MD/MD-S1 -0.106409|
|flat_uniform_mismatch|本文完整历史|NLL|1/5/1|0.184376|0.125747|+0.058629 —|0/0/1|PPO-MD/MD-S1 +0.058629|
|flat_uniform_mismatch|flat_uniform_full|NLL|1/5/1|0.184376|0.122478|+0.061898 —|0/0/1|PPO-MD/MD-S1 +0.061898|
|online_rank_rss_mismatch|full_var_lq_mismatch|NLL|1/5/1|0.181867|0.182830|-0.000963 —|1/0/0|PPO-MD/MD-S1 -0.000963|
|online_rank_rss_mismatch|HyperBO 错配|NLL|1/5/1|0.181867|1.090173|-0.908306 —|1/0/0|PPO-MD/MD-S1 -0.908306|
|online_rank_rss_mismatch|ATSLG 错配|NLL|1/5/1|0.181867|0.173209|+0.008658 —|0/0/1|PPO-MD/MD-S1 +0.008658|
|online_rank_rss_mismatch|GP50|NLL|1/5/1|0.181867|0.214390|-0.032523 —|1/0/0|PPO-MD/MD-S1 -0.032523|
|online_rank_rss_mismatch|严格无历史|NLL|1/5/1|0.181867|0.290786|-0.108919 —|1/0/0|PPO-MD/MD-S1 -0.108919|
|online_rank_rss_mismatch|本文完整历史|NLL|1/5/1|0.181867|0.125747|+0.056120 —|0/0/1|PPO-MD/MD-S1 +0.056120|
|online_rank_rss_mismatch|online_rank_rss_full|NLL|1/5/1|0.181867|0.122256|+0.059611 —|0/0/1|PPO-MD/MD-S1 +0.059611|
|HyperBO 错配|HyperBO 完整历史|NLL|1/5/1|1.090173|0.107517|+0.982655 —|0/0/1|PPO-MD/MD-S1 +0.982655|
|ATSLG 错配|ATSLG 完整历史|NLL|1/5/1|0.173209|0.148356|+0.024854 —|0/0/1|PPO-MD/MD-S1 +0.024854|
|full_var_lq_mismatch|full_var_lq_full|NLL|1/5/1|0.182830|0.125747|+0.057083 —|0/0/1|PPO-MD/MD-S1 +0.057083|
|本文错配|flat_uniform_mismatch|Brier|1/5/1|0.043454|0.043641|-0.000187 —|1/0/0|PPO-MD/MD-S1 -0.000187|
|本文错配|online_rank_rss_mismatch|Brier|1/5/1|0.043454|0.043353|+0.000100 —|0/0/1|PPO-MD/MD-S1 +0.000100|
|本文错配|full_var_lq_mismatch|Brier|1/5/1|0.043454|0.043454|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Brier|1/5/1|0.043454|0.059192|-0.015738 —|1/0/0|PPO-MD/MD-S1 -0.015738|
|本文错配|ATSLG 错配|Brier|1/5/1|0.043454|0.041018|+0.002436 —|0/0/1|PPO-MD/MD-S1 +0.002436|
|本文错配|GP50|Brier|1/5/1|0.043454|0.048328|-0.004874 —|1/0/0|PPO-MD/MD-S1 -0.004874|
|本文错配|严格无历史|Brier|1/5/1|0.043454|0.068838|-0.025385 —|1/0/0|PPO-MD/MD-S1 -0.025385|
|本文错配|本文完整历史|Brier|1/5/1|0.043454|0.034801|+0.008653 —|0/0/1|PPO-MD/MD-S1 +0.008653|
|flat_uniform_mismatch|online_rank_rss_mismatch|Brier|1/5/1|0.043641|0.043353|+0.000288 —|0/0/1|PPO-MD/MD-S1 +0.000288|
|flat_uniform_mismatch|full_var_lq_mismatch|Brier|1/5/1|0.043641|0.043454|+0.000187 —|0/0/1|PPO-MD/MD-S1 +0.000187|
|flat_uniform_mismatch|HyperBO 错配|Brier|1/5/1|0.043641|0.059192|-0.015551 —|1/0/0|PPO-MD/MD-S1 -0.015551|
|flat_uniform_mismatch|ATSLG 错配|Brier|1/5/1|0.043641|0.041018|+0.002623 —|0/0/1|PPO-MD/MD-S1 +0.002623|
|flat_uniform_mismatch|GP50|Brier|1/5/1|0.043641|0.048328|-0.004687 —|1/0/0|PPO-MD/MD-S1 -0.004687|
|flat_uniform_mismatch|严格无历史|Brier|1/5/1|0.043641|0.068838|-0.025197 —|1/0/0|PPO-MD/MD-S1 -0.025197|
|flat_uniform_mismatch|本文完整历史|Brier|1/5/1|0.043641|0.034801|+0.008840 —|0/0/1|PPO-MD/MD-S1 +0.008840|
|flat_uniform_mismatch|flat_uniform_full|Brier|1/5/1|0.043641|0.034961|+0.008680 —|0/0/1|PPO-MD/MD-S1 +0.008680|
|online_rank_rss_mismatch|full_var_lq_mismatch|Brier|1/5/1|0.043353|0.043454|-0.000100 —|1/0/0|PPO-MD/MD-S1 -0.000100|
|online_rank_rss_mismatch|HyperBO 错配|Brier|1/5/1|0.043353|0.059192|-0.015838 —|1/0/0|PPO-MD/MD-S1 -0.015838|
|online_rank_rss_mismatch|ATSLG 错配|Brier|1/5/1|0.043353|0.041018|+0.002335 —|0/0/1|PPO-MD/MD-S1 +0.002335|
|online_rank_rss_mismatch|GP50|Brier|1/5/1|0.043353|0.048328|-0.004975 —|1/0/0|PPO-MD/MD-S1 -0.004975|
|online_rank_rss_mismatch|严格无历史|Brier|1/5/1|0.043353|0.068838|-0.025485 —|1/0/0|PPO-MD/MD-S1 -0.025485|
|online_rank_rss_mismatch|本文完整历史|Brier|1/5/1|0.043353|0.034801|+0.008553 —|0/0/1|PPO-MD/MD-S1 +0.008553|
|online_rank_rss_mismatch|online_rank_rss_full|Brier|1/5/1|0.043353|0.034217|+0.009136 —|0/0/1|PPO-MD/MD-S1 +0.009136|
|HyperBO 错配|HyperBO 完整历史|Brier|1/5/1|0.059192|0.033294|+0.025897 —|0/0/1|PPO-MD/MD-S1 +0.025897|
|ATSLG 错配|ATSLG 完整历史|Brier|1/5/1|0.041018|0.039431|+0.001587 —|0/0/1|PPO-MD/MD-S1 +0.001587|
|full_var_lq_mismatch|full_var_lq_full|Brier|1/5/1|0.043454|0.034801|+0.008653 —|0/0/1|PPO-MD/MD-S1 +0.008653|
|本文错配|flat_uniform_mismatch|Top20|1/5/1|2.200000|2.400000|-0.200000 —|0/0/1|PPO-MD/MD-S1 -0.200000|
|本文错配|online_rank_rss_mismatch|Top20|1/5/1|2.200000|2.200000|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|本文错配|full_var_lq_mismatch|Top20|1/5/1|2.200000|2.200000|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|本文错配|HyperBO 错配|Top20|1/5/1|2.200000|3.800000|-1.600000 —|0/0/1|PPO-MD/MD-S1 -1.600000|
|本文错配|ATSLG 错配|Top20|1/5/1|2.200000|6.800000|-4.600000 —|0/0/1|PPO-MD/MD-S1 -4.600000|
|本文错配|GP50|Top20|1/5/1|2.200000|3.600000|-1.400000 —|0/0/1|PPO-MD/MD-S1 -1.400000|
|本文错配|严格无历史|Top20|1/5/1|2.200000|8.800000|-6.600000 —|0/0/1|PPO-MD/MD-S1 -6.600000|
|本文错配|本文完整历史|Top20|1/5/1|2.200000|8.400000|-6.200000 —|0/0/1|PPO-MD/MD-S1 -6.200000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Top20|1/5/1|2.400000|2.200000|+0.200000 —|1/0/0|PPO-MD/MD-S1 +0.200000|
|flat_uniform_mismatch|full_var_lq_mismatch|Top20|1/5/1|2.400000|2.200000|+0.200000 —|1/0/0|PPO-MD/MD-S1 +0.200000|
|flat_uniform_mismatch|HyperBO 错配|Top20|1/5/1|2.400000|3.800000|-1.400000 —|0/0/1|PPO-MD/MD-S1 -1.400000|
|flat_uniform_mismatch|ATSLG 错配|Top20|1/5/1|2.400000|6.800000|-4.400000 —|0/0/1|PPO-MD/MD-S1 -4.400000|
|flat_uniform_mismatch|GP50|Top20|1/5/1|2.400000|3.600000|-1.200000 —|0/0/1|PPO-MD/MD-S1 -1.200000|
|flat_uniform_mismatch|严格无历史|Top20|1/5/1|2.400000|8.800000|-6.400000 —|0/0/1|PPO-MD/MD-S1 -6.400000|
|flat_uniform_mismatch|本文完整历史|Top20|1/5/1|2.400000|8.400000|-6.000000 —|0/0/1|PPO-MD/MD-S1 -6.000000|
|flat_uniform_mismatch|flat_uniform_full|Top20|1/5/1|2.400000|8.200000|-5.800000 —|0/0/1|PPO-MD/MD-S1 -5.800000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Top20|1/5/1|2.200000|2.200000|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|online_rank_rss_mismatch|HyperBO 错配|Top20|1/5/1|2.200000|3.800000|-1.600000 —|0/0/1|PPO-MD/MD-S1 -1.600000|
|online_rank_rss_mismatch|ATSLG 错配|Top20|1/5/1|2.200000|6.800000|-4.600000 —|0/0/1|PPO-MD/MD-S1 -4.600000|
|online_rank_rss_mismatch|GP50|Top20|1/5/1|2.200000|3.600000|-1.400000 —|0/0/1|PPO-MD/MD-S1 -1.400000|
|online_rank_rss_mismatch|严格无历史|Top20|1/5/1|2.200000|8.800000|-6.600000 —|0/0/1|PPO-MD/MD-S1 -6.600000|
|online_rank_rss_mismatch|本文完整历史|Top20|1/5/1|2.200000|8.400000|-6.200000 —|0/0/1|PPO-MD/MD-S1 -6.200000|
|online_rank_rss_mismatch|online_rank_rss_full|Top20|1/5/1|2.200000|11.600000|-9.400000 —|0/0/1|PPO-MD/MD-S1 -9.400000|
|HyperBO 错配|HyperBO 完整历史|Top20|1/5/1|3.800000|12.600000|-8.800000 —|0/0/1|PPO-MD/MD-S1 -8.800000|
|ATSLG 错配|ATSLG 完整历史|Top20|1/5/1|6.800000|12.000000|-5.200000 —|0/0/1|PPO-MD/MD-S1 -5.200000|
|full_var_lq_mismatch|full_var_lq_full|Top20|1/5/1|2.200000|8.400000|-6.200000 —|0/0/1|PPO-MD/MD-S1 -6.200000|
|本文错配|flat_uniform_mismatch|首次越线步数|1/5/1|53.000000|0.000000|+53.000000 —|0/0/1|PPO-MD/MD-S1 +53.000000|
|本文错配|online_rank_rss_mismatch|首次越线步数|1/5/1|53.000000|54.000000|-1.000000 —|1/0/0|PPO-MD/MD-S1 -1.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|首次越线步数|1/5/1|0.000000|54.000000|-54.000000 —|1/0/0|PPO-MD/MD-S1 -54.000000|
|本文错配|flat_uniform_mismatch|未越线比例|1/5/1|0.000000|0.000000|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|本文错配|online_rank_rss_mismatch|未越线比例|1/5/1|0.000000|0.000000|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|未越线比例|1/5/1|0.000000|0.000000|+0.000000 —|0/1/0|PPO-MD/MD-S1 +0.000000|

## MD-S3 学习型

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|本文错配|flat_uniform_mismatch|AURC|4/20/4|0.552920|0.553733|-0.000813 [-0.003670, +0.001501]|2/0/2|Macro-DQN/MD-S3 -0.004984|
|本文错配|online_rank_rss_mismatch|AURC|4/20/4|0.552920|0.549803|+0.003118 [-0.000992, +0.008704]|2/0/2|Macro-DQN/MD-S3 -0.001426|
|本文错配|full_var_lq_mismatch|AURC|4/20/4|0.552920|0.551576|+0.001344 [-0.000953, +0.004967]|2/0/2|PPO-MD/MD-S3 -0.001286|
|本文错配|HyperBO 错配|AURC|4/20/4|0.552920|0.569906|-0.016986 [-0.099378, +0.032488]|3/0/1|PPO-MD/MD-S3 -0.140996|
|本文错配|ATSLG 错配|AURC|4/20/4|0.552920|0.607966|-0.055046 [-0.130672, -0.002523]|1/0/3|PPO-MD/MD-S3 -0.164149|
|本文错配|GP50|AURC|4/20/4|0.552920|0.549792|+0.003128 [-0.112196, +0.099590]|3/0/1|PPO-MD/MD-S3 -0.159094|
|本文错配|严格无历史|AURC|4/20/4|0.552920|0.550050|+0.002870 [-0.112692, +0.103104]|3/0/1|PPO-MD/MD-S3 -0.158478|
|本文错配|本文完整历史|AURC|4/20/4|0.552920|0.614611|-0.061691 [-0.143377, -0.008787]|0/0/4|PPO-MD/MD-S3 -0.180362|
|flat_uniform_mismatch|online_rank_rss_mismatch|AURC|4/20/4|0.553733|0.549803|+0.003930 [+0.001078, +0.007738]|4/0/0|COptiDICE/MD-S3 +0.000252|
|flat_uniform_mismatch|full_var_lq_mismatch|AURC|4/20/4|0.553733|0.551576|+0.002157 [-0.000379, +0.004693]|3/0/1|PPO-MD/MD-S3 -0.001558|
|flat_uniform_mismatch|HyperBO 错配|AURC|4/20/4|0.553733|0.569906|-0.016173 [-0.099380, +0.031758]|3/0/1|PPO-MD/MD-S3 -0.141268|
|flat_uniform_mismatch|ATSLG 错配|AURC|4/20/4|0.553733|0.607966|-0.054233 [-0.129629, -0.002484]|1/0/3|PPO-MD/MD-S3 -0.164420|
|flat_uniform_mismatch|GP50|AURC|4/20/4|0.553733|0.549792|+0.003941 [-0.112967, +0.101443]|3/0/1|PPO-MD/MD-S3 -0.159366|
|flat_uniform_mismatch|严格无历史|AURC|4/20/4|0.553733|0.550050|+0.003683 [-0.113464, +0.104957]|3/0/1|PPO-MD/MD-S3 -0.158750|
|flat_uniform_mismatch|本文完整历史|AURC|4/20/4|0.553733|0.614611|-0.060878 [-0.142335, -0.008748]|1/0/3|PPO-MD/MD-S3 -0.180634|
|flat_uniform_mismatch|flat_uniform_full|AURC|4/20/4|0.553733|0.615859|-0.062125 [-0.135904, -0.018617]|0/0/4|PPO-MD/MD-S3 -0.174746|
|online_rank_rss_mismatch|full_var_lq_mismatch|AURC|4/20/4|0.549803|0.551576|-0.001773 [-0.004558, +0.001011]|2/0/2|CCPPO/MD-S3 -0.005167|
|online_rank_rss_mismatch|HyperBO 错配|AURC|4/20/4|0.549803|0.569906|-0.020103 [-0.101236, +0.026871]|3/0/1|PPO-MD/MD-S3 -0.143659|
|online_rank_rss_mismatch|ATSLG 错配|AURC|4/20/4|0.549803|0.607966|-0.058164 [-0.132312, -0.005053]|1/0/3|PPO-MD/MD-S3 -0.166812|
|online_rank_rss_mismatch|GP50|AURC|4/20/4|0.549803|0.549792|+0.000010 [-0.117091, +0.100315]|3/0/1|PPO-MD/MD-S3 -0.161757|
|online_rank_rss_mismatch|严格无历史|AURC|4/20/4|0.549803|0.550050|-0.000248 [-0.117567, +0.103808]|3/0/1|PPO-MD/MD-S3 -0.161141|
|online_rank_rss_mismatch|本文完整历史|AURC|4/20/4|0.549803|0.614611|-0.064808 [-0.145017, -0.011317]|0/0/4|PPO-MD/MD-S3 -0.183025|
|online_rank_rss_mismatch|online_rank_rss_full|AURC|4/20/4|0.549803|0.620625|-0.070822 [-0.153162, -0.019232]|0/0/4|PPO-MD/MD-S3 -0.195054|
|HyperBO 错配|HyperBO 完整历史|AURC|4/20/4|0.569906|0.626191|-0.056285 [-0.067694, -0.041458]|0/0/4|Macro-DQN/MD-S3 -0.071314|
|ATSLG 错配|ATSLG 完整历史|AURC|4/20/4|0.607966|0.582637|+0.025329 [-0.007374, +0.051384]|3/0/1|PPO-MD/MD-S3 -0.025380|
|full_var_lq_mismatch|full_var_lq_full|AURC|4/20/4|0.551576|0.611669|-0.060093 [-0.144385, -0.003242]|1/0/3|PPO-MD/MD-S3 -0.182065|
|本文错配|flat_uniform_mismatch|Oracle 归一化效率|4/20/4|0.656528|0.657566|-0.001038 [-0.004233, +0.001558]|2/0/2|Macro-DQN/MD-S3 -0.005745|
|本文错配|online_rank_rss_mismatch|Oracle 归一化效率|4/20/4|0.656528|0.653189|+0.003339 [-0.001229, +0.009422]|2/0/2|Macro-DQN/MD-S3 -0.001644|
|本文错配|full_var_lq_mismatch|Oracle 归一化效率|4/20/4|0.656528|0.655074|+0.001453 [-0.001066, +0.005405]|2/0/2|PPO-MD/MD-S3 -0.001440|
|本文错配|HyperBO 错配|Oracle 归一化效率|4/20/4|0.656528|0.673596|-0.017068 [-0.109047, +0.040111]|3/0/1|PPO-MD/MD-S3 -0.157806|
|本文错配|ATSLG 错配|Oracle 归一化效率|4/20/4|0.656528|0.717459|-0.060931 [-0.146503, -0.000551]|1/0/3|PPO-MD/MD-S3 -0.183719|
|本文错配|GP50|Oracle 归一化效率|4/20/4|0.656528|0.642201|+0.014327 [-0.125791, +0.144339]|3/0/1|PPO-MD/MD-S3 -0.178062|
|本文错配|严格无历史|Oracle 归一化效率|4/20/4|0.656528|0.641984|+0.014544 [-0.126317, +0.149763]|3/0/1|PPO-MD/MD-S3 -0.177372|
|本文错配|本文完整历史|Oracle 归一化效率|4/20/4|0.656528|0.725637|-0.069110 [-0.160486, -0.009983]|0/0/4|PPO-MD/MD-S3 -0.201865|
|flat_uniform_mismatch|online_rank_rss_mismatch|Oracle 归一化效率|4/20/4|0.657566|0.653189|+0.004377 [+0.001301, +0.008441]|4/0/0|COptiDICE/MD-S3 +0.000368|
|flat_uniform_mismatch|full_var_lq_mismatch|Oracle 归一化效率|4/20/4|0.657566|0.655074|+0.002491 [-0.000287, +0.005270]|3/0/1|PPO-MD/MD-S3 -0.001744|
|flat_uniform_mismatch|HyperBO 错配|Oracle 归一化效率|4/20/4|0.657566|0.673596|-0.016030 [-0.108980, +0.039467]|3/0/1|PPO-MD/MD-S3 -0.158110|
|flat_uniform_mismatch|ATSLG 错配|Oracle 归一化效率|4/20/4|0.657566|0.717459|-0.059893 [-0.145295, -0.000282]|1/0/3|PPO-MD/MD-S3 -0.184023|
|flat_uniform_mismatch|GP50|Oracle 归一化效率|4/20/4|0.657566|0.642201|+0.015365 [-0.126637, +0.146662]|3/0/1|PPO-MD/MD-S3 -0.178366|
|flat_uniform_mismatch|严格无历史|Oracle 归一化效率|4/20/4|0.657566|0.641984|+0.015582 [-0.127163, +0.152087]|3/0/1|PPO-MD/MD-S3 -0.177676|
|flat_uniform_mismatch|本文完整历史|Oracle 归一化效率|4/20/4|0.657566|0.725637|-0.068072 [-0.159533, -0.009459]|1/0/3|PPO-MD/MD-S3 -0.202170|
|flat_uniform_mismatch|flat_uniform_full|Oracle 归一化效率|4/20/4|0.657566|0.728506|-0.070941 [-0.153210, -0.024216]|0/0/4|PPO-MD/MD-S3 -0.195580|
|online_rank_rss_mismatch|full_var_lq_mismatch|Oracle 归一化效率|4/20/4|0.653189|0.655074|-0.001886 [-0.005022, +0.001251]|2/0/2|CCPPO/MD-S3 -0.005624|
|online_rank_rss_mismatch|HyperBO 错配|Oracle 归一化效率|4/20/4|0.653189|0.673596|-0.020407 [-0.113050, +0.034102]|3/0/1|PPO-MD/MD-S3 -0.160787|
|online_rank_rss_mismatch|ATSLG 错配|Oracle 归一化效率|4/20/4|0.653189|0.717459|-0.064270 [-0.148328, -0.003148]|1/0/3|PPO-MD/MD-S3 -0.186699|
|online_rank_rss_mismatch|GP50|Oracle 归一化效率|4/20/4|0.653189|0.642201|+0.010988 [-0.130910, +0.145035]|3/0/1|PPO-MD/MD-S3 -0.181042|
|online_rank_rss_mismatch|严格无历史|Oracle 归一化效率|4/20/4|0.653189|0.641984|+0.011205 [-0.131473, +0.150497]|3/0/1|PPO-MD/MD-S3 -0.180353|
|online_rank_rss_mismatch|本文完整历史|Oracle 归一化效率|4/20/4|0.653189|0.725637|-0.072449 [-0.162566, -0.012325]|0/0/4|PPO-MD/MD-S3 -0.204846|
|online_rank_rss_mismatch|online_rank_rss_full|Oracle 归一化效率|4/20/4|0.653189|0.733240|-0.080052 [-0.171652, -0.023863]|0/0/4|PPO-MD/MD-S3 -0.218309|
|HyperBO 错配|HyperBO 完整历史|Oracle 归一化效率|4/20/4|0.673596|0.742102|-0.068506 [-0.086820, -0.049443]|0/0/4|COptiDICE/MD-S3 -0.091438|
|ATSLG 错配|ATSLG 完整历史|Oracle 归一化效率|4/20/4|0.717459|0.686953|+0.030506 [-0.008612, +0.057731]|3/0/1|PPO-MD/MD-S3 -0.028406|
|full_var_lq_mismatch|full_var_lq_full|Oracle 归一化效率|4/20/4|0.655074|0.721734|-0.066660 [-0.161861, -0.001572]|1/0/3|PPO-MD/MD-S3 -0.203771|
|本文错配|flat_uniform_mismatch|R(100)|4/20/4|0.599779|0.614885|-0.015107 [-0.021538, -0.008675]|0/0/4|Macro-DQN/MD-S3 -0.023077|
|本文错配|online_rank_rss_mismatch|R(100)|4/20/4|0.599779|0.602555|-0.002776 [-0.008462, +0.004855]|1/0/3|Macro-DQN/MD-S3 -0.010256|
|本文错配|full_var_lq_mismatch|R(100)|4/20/4|0.599779|0.597989|+0.001789 [-0.003718, +0.006912]|2/1/1|CCPPO/MD-S3 -0.006667|
|本文错配|HyperBO 错配|R(100)|4/20/4|0.599779|0.643540|-0.043761 [-0.161292, +0.049880]|2/0/2|PPO-MD/MD-S3 -0.226087|
|本文错配|ATSLG 错配|R(100)|4/20/4|0.599779|0.664548|-0.064769 [-0.168172, +0.038633]|2/0/2|PPO-MD/MD-S3 -0.226087|
|本文错配|GP50|R(100)|4/20/4|0.599779|0.569428|+0.030350 [-0.109964, +0.154736]|2/0/2|PPO-MD/MD-S3 -0.185507|
|本文错配|严格无历史|R(100)|4/20/4|0.599779|0.586123|+0.013656 [-0.134312, +0.159509]|2/0/2|PPO-MD/MD-S3 -0.191304|
|本文错配|本文完整历史|R(100)|4/20/4|0.599779|0.690940|-0.091161 [-0.236775, -0.005456]|1/0/3|PPO-MD/MD-S3 -0.310145|
|flat_uniform_mismatch|online_rank_rss_mismatch|R(100)|4/20/4|0.614885|0.602555|+0.012330 [+0.005492, +0.018423]|4/0/0|COptiDICE/MD-S3 +0.002878|
|flat_uniform_mismatch|full_var_lq_mismatch|R(100)|4/20/4|0.614885|0.597989|+0.016896 [+0.009389, +0.024487]|4/0/0|COptiDICE/MD-S3 +0.005755|
|flat_uniform_mismatch|HyperBO 错配|R(100)|4/20/4|0.614885|0.643540|-0.028655 [-0.151157, +0.062758]|2/0/2|PPO-MD/MD-S3 -0.214493|
|flat_uniform_mismatch|ATSLG 错配|R(100)|4/20/4|0.614885|0.664548|-0.049663 [-0.155114, +0.051511]|2/0/2|PPO-MD/MD-S3 -0.214493|
|flat_uniform_mismatch|GP50|R(100)|4/20/4|0.614885|0.569428|+0.045457 [-0.096268, +0.167614]|3/0/1|PPO-MD/MD-S3 -0.173913|
|flat_uniform_mismatch|严格无历史|R(100)|4/20/4|0.614885|0.586123|+0.028762 [-0.120616, +0.169595]|3/0/1|PPO-MD/MD-S3 -0.179710|
|flat_uniform_mismatch|本文完整历史|R(100)|4/20/4|0.614885|0.690940|-0.076055 [-0.223080, +0.007422]|2/0/2|PPO-MD/MD-S3 -0.298551|
|flat_uniform_mismatch|flat_uniform_full|R(100)|4/20/4|0.614885|0.691607|-0.076722 [-0.209727, -0.004676]|0/1/3|PPO-MD/MD-S3 -0.275362|
|online_rank_rss_mismatch|full_var_lq_mismatch|R(100)|4/20/4|0.602555|0.597989|+0.004566 [+0.000000, +0.011538]|2/2/0|CCPPO/MD-S3 +0.000000|
|online_rank_rss_mismatch|HyperBO 错配|R(100)|4/20/4|0.602555|0.643540|-0.040985 [-0.167094, +0.054652]|2/0/2|PPO-MD/MD-S3 -0.234783|
|online_rank_rss_mismatch|ATSLG 错配|R(100)|4/20/4|0.602555|0.664548|-0.061993 [-0.171051, +0.043405]|2/0/2|PPO-MD/MD-S3 -0.234783|
|online_rank_rss_mismatch|GP50|R(100)|4/20/4|0.602555|0.569428|+0.033127 [-0.114819, +0.159508]|3/0/1|PPO-MD/MD-S3 -0.194203|
|online_rank_rss_mismatch|严格无历史|R(100)|4/20/4|0.602555|0.586123|+0.016432 [-0.139167, +0.164232]|3/0/1|PPO-MD/MD-S3 -0.200000|
|online_rank_rss_mismatch|本文完整历史|R(100)|4/20/4|0.602555|0.690940|-0.088385 [-0.241630, -0.000683]|1/0/3|PPO-MD/MD-S3 -0.318841|
|online_rank_rss_mismatch|online_rank_rss_full|R(100)|4/20/4|0.602555|0.694276|-0.091721 [-0.235942, -0.011703]|0/0/4|PPO-MD/MD-S3 -0.310145|
|HyperBO 错配|HyperBO 完整历史|R(100)|4/20/4|0.643540|0.726038|-0.082498 [-0.102241, -0.068585]|0/0/4|Macro-DQN/MD-S3 -0.112821|
|ATSLG 错配|ATSLG 完整历史|R(100)|4/20/4|0.664548|0.644781|+0.019767 [-0.059149, +0.084936]|3/0/1|PPO-MD/MD-S3 -0.095652|
|full_var_lq_mismatch|full_var_lq_full|R(100)|4/20/4|0.597989|0.683314|-0.085324 [-0.237971, +0.014580]|2/0/2|PPO-MD/MD-S3 -0.321739|
|本文错配|flat_uniform_mismatch|R_UU(100)|4/20/4|0.565881|0.574815|-0.008933 [-0.026667, +0.002941]|1/1/2|Macro-DQN/MD-S3 -0.035556|
|本文错配|online_rank_rss_mismatch|R_UU(100)|4/20/4|0.565881|0.569877|-0.003996 [-0.016667, +0.007620]|1/1/2|Macro-DQN/MD-S3 -0.022222|
|本文错配|full_var_lq_mismatch|R_UU(100)|4/20/4|0.565881|0.560988|+0.004893 [-0.002941, +0.012727]|2/1/1|CCPPO/MD-S3 -0.005882|
|本文错配|HyperBO 错配|R_UU(100)|4/20/4|0.565881|0.635312|-0.069430 [-0.163503, -0.017245]|0/0/4|PPO-MD/MD-S3 -0.212121|
|本文错配|ATSLG 错配|R_UU(100)|4/20/4|0.565881|0.627844|-0.061962 [-0.166444, +0.015263]|1/0/3|PPO-MD/MD-S3 -0.212121|
|本文错配|GP50|R_UU(100)|4/20/4|0.565881|0.540239|+0.025642 [-0.097861, +0.127245]|3/0/1|PPO-MD/MD-S3 -0.169697|
|本文错配|严格无历史|R_UU(100)|4/20/4|0.565881|0.557325|+0.008556 [-0.130481, +0.135497]|3/0/1|PPO-MD/MD-S3 -0.181818|
|本文错配|本文完整历史|R_UU(100)|4/20/4|0.565881|0.668973|-0.103091 [-0.242246, -0.008607]|1/0/3|PPO-MD/MD-S3 -0.315152|
|flat_uniform_mismatch|online_rank_rss_mismatch|R_UU(100)|4/20/4|0.574815|0.569877|+0.004938 [-0.005882, +0.015758]|2/1/1|CCPPO/MD-S3 -0.011765|
|flat_uniform_mismatch|full_var_lq_mismatch|R_UU(100)|4/20/4|0.574815|0.560988|+0.013827 [-0.005882, +0.036667]|2/1/1|CCPPO/MD-S3 -0.011765|
|flat_uniform_mismatch|HyperBO 错配|R_UU(100)|4/20/4|0.574815|0.635312|-0.060497 [-0.158756, -0.002549]|1/0/3|PPO-MD/MD-S3 -0.206061|
|flat_uniform_mismatch|ATSLG 错配|R_UU(100)|4/20/4|0.574815|0.627844|-0.053029 [-0.155657, +0.016440]|1/0/3|PPO-MD/MD-S3 -0.206061|
|flat_uniform_mismatch|GP50|R_UU(100)|4/20/4|0.574815|0.540239|+0.034576 [-0.094786, +0.124303]|3/0/1|PPO-MD/MD-S3 -0.163636|
|flat_uniform_mismatch|严格无历史|R_UU(100)|4/20/4|0.574815|0.557325|+0.017490 [-0.118485, +0.135464]|3/0/1|PPO-MD/MD-S3 -0.175758|
|flat_uniform_mismatch|本文完整历史|R_UU(100)|4/20/4|0.574815|0.668973|-0.094158 [-0.239171, -0.006374]|1/0/3|PPO-MD/MD-S3 -0.309091|
|flat_uniform_mismatch|flat_uniform_full|R_UU(100)|4/20/4|0.574815|0.668485|-0.093670 [-0.223930, -0.014269]|0/0/4|PPO-MD/MD-S3 -0.284848|
|online_rank_rss_mismatch|full_var_lq_mismatch|R_UU(100)|4/20/4|0.569877|0.560988|+0.008889 [+0.000000, +0.026667]|1/3/0|CCPPO/MD-S3 +0.000000|
|online_rank_rss_mismatch|HyperBO 错配|R_UU(100)|4/20/4|0.569877|0.635312|-0.065435 [-0.171123, -0.010327]|0/0/4|PPO-MD/MD-S3 -0.224242|
|online_rank_rss_mismatch|ATSLG 错配|R_UU(100)|4/20/4|0.569877|0.627844|-0.057966 [-0.172626, +0.019381]|1/0/3|PPO-MD/MD-S3 -0.224242|
|online_rank_rss_mismatch|GP50|R_UU(100)|4/20/4|0.569877|0.540239|+0.029638 [-0.105481, +0.130186]|3/0/1|PPO-MD/MD-S3 -0.181818|
|online_rank_rss_mismatch|严格无历史|R_UU(100)|4/20/4|0.569877|0.557325|+0.012552 [-0.135455, +0.138406]|3/0/1|PPO-MD/MD-S3 -0.193939|
|online_rank_rss_mismatch|本文完整历史|R_UU(100)|4/20/4|0.569877|0.668973|-0.099095 [-0.249866, -0.005666]|1/0/3|PPO-MD/MD-S3 -0.327273|
|online_rank_rss_mismatch|online_rank_rss_full|R_UU(100)|4/20/4|0.569877|0.670263|-0.100385 [-0.255882, -0.009064]|1/0/3|PPO-MD/MD-S3 -0.333333|
|HyperBO 错配|HyperBO 完整历史|R_UU(100)|4/20/4|0.635312|0.686662|-0.051350 [-0.121616, +0.018916]|2/0/2|Macro-DQN/MD-S3 -0.164444|
|ATSLG 错配|ATSLG 完整历史|R_UU(100)|4/20/4|0.627844|0.632054|-0.004210 [-0.057321, +0.027337]|3/0/1|PPO-MD/MD-S3 -0.084848|
|full_var_lq_mismatch|full_var_lq_full|R_UU(100)|4/20/4|0.560988|0.659367|-0.098379 [-0.236364, +0.005263]|1/1/2|PPO-MD/MD-S3 -0.315152|
|本文错配|flat_uniform_mismatch|Cluster Recall@100|4/20/4|0.711429|0.701429|+0.010000 [+0.000000, +0.030000]|1/3/0|CCPPO/MD-S3 +0.000000|
|本文错配|online_rank_rss_mismatch|Cluster Recall@100|4/20/4|0.711429|0.711429|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S3 +0.000000|
|本文错配|full_var_lq_mismatch|Cluster Recall@100|4/20/4|0.711429|0.711429|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S3 +0.000000|
|本文错配|HyperBO 错配|Cluster Recall@100|4/20/4|0.711429|0.783810|-0.072381 [-0.204762, +0.060000]|2/0/2|PPO-MD/MD-S3 -0.266667|
|本文错配|ATSLG 错配|Cluster Recall@100|4/20/4|0.711429|0.738571|-0.027143 [-0.140000, +0.060000]|2/0/2|PPO-MD/MD-S3 -0.200000|
|本文错配|GP50|Cluster Recall@100|4/20/4|0.711429|0.605714|+0.105714 [+0.035714, +0.171429]|3/1/0|PPO-MD/MD-S3 +0.000000|
|本文错配|严格无历史|Cluster Recall@100|4/20/4|0.711429|0.637143|+0.074286 [-0.030000, +0.184286]|3/0/1|PPO-MD/MD-S3 -0.066667|
|本文错配|本文完整历史|Cluster Recall@100|4/20/4|0.711429|0.797143|-0.085714 [-0.210000, +0.019524]|1/0/3|PPO-MD/MD-S3 -0.266667|
|flat_uniform_mismatch|online_rank_rss_mismatch|Cluster Recall@100|4/20/4|0.701429|0.711429|-0.010000 [-0.030000, +0.000000]|0/3/1|COptiDICE/MD-S3 -0.040000|
|flat_uniform_mismatch|full_var_lq_mismatch|Cluster Recall@100|4/20/4|0.701429|0.711429|-0.010000 [-0.030000, +0.000000]|0/3/1|COptiDICE/MD-S3 -0.040000|
|flat_uniform_mismatch|HyperBO 错配|Cluster Recall@100|4/20/4|0.701429|0.783810|-0.082381 [-0.204762, +0.040000]|2/0/2|PPO-MD/MD-S3 -0.266667|
|flat_uniform_mismatch|ATSLG 错配|Cluster Recall@100|4/20/4|0.701429|0.738571|-0.037143 [-0.140000, +0.040000]|2/0/2|PPO-MD/MD-S3 -0.200000|
|flat_uniform_mismatch|GP50|Cluster Recall@100|4/20/4|0.701429|0.605714|+0.095714 [+0.035714, +0.151429]|3/1/0|PPO-MD/MD-S3 +0.000000|
|flat_uniform_mismatch|严格无历史|Cluster Recall@100|4/20/4|0.701429|0.637143|+0.064286 [-0.030000, +0.154286]|3/0/1|PPO-MD/MD-S3 -0.066667|
|flat_uniform_mismatch|本文完整历史|Cluster Recall@100|4/20/4|0.701429|0.797143|-0.095714 [-0.210000, +0.009524]|1/0/3|PPO-MD/MD-S3 -0.266667|
|flat_uniform_mismatch|flat_uniform_full|Cluster Recall@100|4/20/4|0.701429|0.824762|-0.123333 [-0.220000, -0.036667]|0/1/3|PPO-MD/MD-S3 -0.266667|
|online_rank_rss_mismatch|full_var_lq_mismatch|Cluster Recall@100|4/20/4|0.711429|0.711429|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S3 +0.000000|
|online_rank_rss_mismatch|HyperBO 错配|Cluster Recall@100|4/20/4|0.711429|0.783810|-0.072381 [-0.204762, +0.060000]|2/0/2|PPO-MD/MD-S3 -0.266667|
|online_rank_rss_mismatch|ATSLG 错配|Cluster Recall@100|4/20/4|0.711429|0.738571|-0.027143 [-0.140000, +0.060000]|2/0/2|PPO-MD/MD-S3 -0.200000|
|online_rank_rss_mismatch|GP50|Cluster Recall@100|4/20/4|0.711429|0.605714|+0.105714 [+0.035714, +0.171429]|3/1/0|PPO-MD/MD-S3 +0.000000|
|online_rank_rss_mismatch|严格无历史|Cluster Recall@100|4/20/4|0.711429|0.637143|+0.074286 [-0.030000, +0.184286]|3/0/1|PPO-MD/MD-S3 -0.066667|
|online_rank_rss_mismatch|本文完整历史|Cluster Recall@100|4/20/4|0.711429|0.797143|-0.085714 [-0.210000, +0.019524]|1/0/3|PPO-MD/MD-S3 -0.266667|
|online_rank_rss_mismatch|online_rank_rss_full|Cluster Recall@100|4/20/4|0.711429|0.841429|-0.130000 [-0.230000, -0.033333]|0/1/3|PPO-MD/MD-S3 -0.266667|
|HyperBO 错配|HyperBO 完整历史|Cluster Recall@100|4/20/4|0.783810|0.933333|-0.149524 [-0.213333, -0.050000]|0/1/3|COptiDICE/MD-S3 -0.226667|
|ATSLG 错配|ATSLG 完整历史|Cluster Recall@100|4/20/4|0.738571|0.793810|-0.055238 [-0.095714, -0.016667]|0/1/3|Macro-DQN/MD-S3 -0.114286|
|full_var_lq_mismatch|full_var_lq_full|Cluster Recall@100|4/20/4|0.711429|0.777143|-0.065714 [-0.190000, +0.048571]|2/0/2|PPO-MD/MD-S3 -0.266667|
|本文错配|flat_uniform_mismatch|NLL|4/20/4|0.232377|0.235241|-0.002864 [-0.004494, -0.001145]|4/0/0|PPO-MD/MD-S3 -0.000111|
|本文错配|online_rank_rss_mismatch|NLL|4/20/4|0.232377|0.230169|+0.002208 [+0.001024, +0.004142]|0/0/4|COptiDICE/MD-S3 +0.005093|
|本文错配|full_var_lq_mismatch|NLL|4/20/4|0.232377|0.232377|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S3 +0.000000|
|本文错配|HyperBO 错配|NLL|4/20/4|0.232377|0.667196|-0.434818 [-0.862508, -0.088980]|4/0/0|CCPPO/MD-S3 -0.049731|
|本文错配|ATSLG 错配|NLL|4/20/4|0.232377|0.206936|+0.025441 [+0.009890, +0.050610]|0/0/4|PPO-MD/MD-S3 +0.062971|
|本文错配|GP50|NLL|4/20/4|0.232377|0.245192|-0.012815 [-0.037930, +0.018255]|3/0/1|PPO-MD/MD-S3 +0.034155|
|本文错配|严格无历史|NLL|4/20/4|0.232377|0.321523|-0.089145 [-0.108508, -0.064994]|4/0/0|PPO-MD/MD-S3 -0.052375|
|本文错配|本文完整历史|NLL|4/20/4|0.232377|0.168866|+0.063512 [+0.035709, +0.109075]|0/0/4|PPO-MD/MD-S3 +0.131257|
|flat_uniform_mismatch|online_rank_rss_mismatch|NLL|4/20/4|0.235241|0.230169|+0.005072 [+0.002169, +0.008286]|0/0/4|COptiDICE/MD-S3 +0.009833|
|flat_uniform_mismatch|full_var_lq_mismatch|NLL|4/20/4|0.235241|0.232377|+0.002864 [+0.001145, +0.004494]|0/0/4|COptiDICE/MD-S3 +0.004740|
|flat_uniform_mismatch|HyperBO 错配|NLL|4/20/4|0.235241|0.667196|-0.431954 [-0.858364, -0.085677]|4/0/0|CCPPO/MD-S3 -0.045483|
|flat_uniform_mismatch|ATSLG 错配|NLL|4/20/4|0.235241|0.206936|+0.028305 [+0.013640, +0.051282]|0/0/4|PPO-MD/MD-S3 +0.063081|
|flat_uniform_mismatch|GP50|NLL|4/20/4|0.235241|0.245192|-0.009951 [-0.033436, +0.019400]|3/0/1|PPO-MD/MD-S3 +0.034266|
|flat_uniform_mismatch|严格无历史|NLL|4/20/4|0.235241|0.321523|-0.086281 [-0.105206, -0.064322]|4/0/0|PPO-MD/MD-S3 -0.052264|
|flat_uniform_mismatch|本文完整历史|NLL|4/20/4|0.235241|0.168866|+0.066376 [+0.039853, +0.110220]|0/0/4|PPO-MD/MD-S3 +0.131368|
|flat_uniform_mismatch|flat_uniform_full|NLL|4/20/4|0.235241|0.164483|+0.070758 [+0.043359, +0.114804]|0/0/4|PPO-MD/MD-S3 +0.135903|
|online_rank_rss_mismatch|full_var_lq_mismatch|NLL|4/20/4|0.230169|0.232377|-0.002208 [-0.004142, -0.001024]|4/0/0|PPO-MD/MD-S3 -0.000822|
|online_rank_rss_mismatch|HyperBO 错配|NLL|4/20/4|0.230169|0.667196|-0.437027 [-0.866650, -0.090439]|4/0/0|CCPPO/MD-S3 -0.051361|
|online_rank_rss_mismatch|ATSLG 错配|NLL|4/20/4|0.230169|0.206936|+0.023233 [+0.007394, +0.049671]|0/0/4|PPO-MD/MD-S3 +0.062149|
|online_rank_rss_mismatch|GP50|NLL|4/20/4|0.230169|0.245192|-0.015023 [-0.041341, +0.017231]|3/0/1|PPO-MD/MD-S3 +0.033333|
|online_rank_rss_mismatch|严格无历史|NLL|4/20/4|0.230169|0.321523|-0.091354 [-0.109968, -0.065932]|4/0/0|PPO-MD/MD-S3 -0.053197|
|online_rank_rss_mismatch|本文完整历史|NLL|4/20/4|0.230169|0.168866|+0.061303 [+0.031567, +0.108051]|0/0/4|PPO-MD/MD-S3 +0.130436|
|online_rank_rss_mismatch|online_rank_rss_full|NLL|4/20/4|0.230169|0.165959|+0.064210 [+0.034920, +0.112265]|0/0/4|PPO-MD/MD-S3 +0.136484|
|HyperBO 错配|HyperBO 完整历史|NLL|4/20/4|0.667196|0.288973|+0.378223 [+0.137236, +0.619211]|0/0/4|COptiDICE/MD-S3 +0.638348|
|ATSLG 错配|ATSLG 完整历史|NLL|4/20/4|0.206936|0.178619|+0.028318 [+0.018484, +0.043065]|0/0/4|PPO-MD/MD-S3 +0.050043|
|full_var_lq_mismatch|full_var_lq_full|NLL|4/20/4|0.232377|0.168866|+0.063512 [+0.035709, +0.109075]|0/0/4|PPO-MD/MD-S3 +0.131257|
|本文错配|flat_uniform_mismatch|Brier|4/20/4|0.060233|0.060757|-0.000524 [-0.001045, -0.000052]|3/0/1|PPO-MD/MD-S3 +0.000116|
|本文错配|online_rank_rss_mismatch|Brier|4/20/4|0.060233|0.059798|+0.000435 [+0.000077, +0.001014]|0/0/4|COptiDICE/MD-S3 +0.001282|
|本文错配|full_var_lq_mismatch|Brier|4/20/4|0.060233|0.060233|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S3 +0.000000|
|本文错配|HyperBO 错配|Brier|4/20/4|0.060233|0.062272|-0.002039 [-0.011059, +0.004747]|2/0/2|CCPPO/MD-S3 +0.005016|
|本文错配|ATSLG 错配|Brier|4/20/4|0.060233|0.055603|+0.004630 [+0.000768, +0.010349]|1/0/3|PPO-MD/MD-S3 +0.013090|
|本文错配|GP50|Brier|4/20/4|0.060233|0.062748|-0.002515 [-0.010842, +0.006029]|3/0/1|PPO-MD/MD-S3 +0.009376|
|本文错配|严格无历史|Brier|4/20/4|0.060233|0.082661|-0.022428 [-0.026067, -0.016410]|4/0/0|PPO-MD/MD-S3 -0.013294|
|本文错配|本文完整历史|Brier|4/20/4|0.060233|0.047919|+0.012314 [+0.006532, +0.022764]|0/0/4|PPO-MD/MD-S3 +0.027981|
|flat_uniform_mismatch|online_rank_rss_mismatch|Brier|4/20/4|0.060757|0.059798|+0.000958 [+0.000128, +0.002060]|1/0/3|COptiDICE/MD-S3 +0.002544|
|flat_uniform_mismatch|full_var_lq_mismatch|Brier|4/20/4|0.060757|0.060233|+0.000524 [+0.000052, +0.001045]|1/0/3|COptiDICE/MD-S3 +0.001262|
|flat_uniform_mismatch|HyperBO 错配|Brier|4/20/4|0.060757|0.062272|-0.001515 [-0.010014, +0.005222]|2/0/2|CCPPO/MD-S3 +0.005572|
|flat_uniform_mismatch|ATSLG 错配|Brier|4/20/4|0.060757|0.055603|+0.005154 [+0.001813, +0.010401]|0/0/4|PPO-MD/MD-S3 +0.012974|
|flat_uniform_mismatch|GP50|Brier|4/20/4|0.060757|0.062748|-0.001991 [-0.009797, +0.006081]|3/0/1|PPO-MD/MD-S3 +0.009260|
|flat_uniform_mismatch|严格无历史|Brier|4/20/4|0.060757|0.082661|-0.021904 [-0.025335, -0.016182]|4/0/0|PPO-MD/MD-S3 -0.013410|
|flat_uniform_mismatch|本文完整历史|Brier|4/20/4|0.060757|0.047919|+0.012838 [+0.007048, +0.022992]|0/0/4|PPO-MD/MD-S3 +0.027865|
|flat_uniform_mismatch|flat_uniform_full|Brier|4/20/4|0.060757|0.047683|+0.013074 [+0.007191, +0.023136]|0/0/4|PPO-MD/MD-S3 +0.027938|
|online_rank_rss_mismatch|full_var_lq_mismatch|Brier|4/20/4|0.059798|0.060233|-0.000435 [-0.001014, -0.000077]|4/0/0|PPO-MD/MD-S3 -0.000031|
|online_rank_rss_mismatch|HyperBO 错配|Brier|4/20/4|0.059798|0.062272|-0.002474 [-0.012074, +0.004534]|2/0/2|CCPPO/MD-S3 +0.004805|
|online_rank_rss_mismatch|ATSLG 错配|Brier|4/20/4|0.059798|0.055603|+0.004195 [-0.000247, +0.010273]|1/0/3|PPO-MD/MD-S3 +0.013060|
|online_rank_rss_mismatch|GP50|Brier|4/20/4|0.059798|0.062748|-0.002950 [-0.011857, +0.005953]|3/0/1|PPO-MD/MD-S3 +0.009345|
|online_rank_rss_mismatch|严格无历史|Brier|4/20/4|0.059798|0.082661|-0.022862 [-0.026813, -0.016640]|4/0/0|PPO-MD/MD-S3 -0.013325|
|online_rank_rss_mismatch|本文完整历史|Brier|4/20/4|0.059798|0.047919|+0.011880 [+0.005800, +0.022420]|0/0/4|PPO-MD/MD-S3 +0.027951|
|online_rank_rss_mismatch|online_rank_rss_full|Brier|4/20/4|0.059798|0.047531|+0.012267 [+0.005286, +0.023734]|0/0/4|PPO-MD/MD-S3 +0.029561|
|HyperBO 错配|HyperBO 完整历史|Brier|4/20/4|0.062272|0.044066|+0.018206 [+0.007741, +0.028671]|0/0/4|COptiDICE/MD-S3 +0.028844|
|ATSLG 错配|ATSLG 完整历史|Brier|4/20/4|0.055603|0.053212|+0.002392 [-0.002334, +0.007737]|2/0/2|PPO-MD/MD-S3 +0.010545|
|full_var_lq_mismatch|full_var_lq_full|Brier|4/20/4|0.060233|0.047919|+0.012314 [+0.006532, +0.022764]|0/0/4|PPO-MD/MD-S3 +0.027981|
|本文错配|flat_uniform_mismatch|Top20|4/20/4|7.400000|7.650000|-0.250000 [-0.900000, +0.250000]|1/1/2|PPO-MD/MD-S3 -1.200000|
|本文错配|online_rank_rss_mismatch|Top20|4/20/4|7.400000|7.300000|+0.100000 [+0.000000, +0.200000]|2/2/0|CCPPO/MD-S3 +0.000000|
|本文错配|full_var_lq_mismatch|Top20|4/20/4|7.400000|7.400000|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S3 +0.000000|
|本文错配|HyperBO 错配|Top20|4/20/4|7.400000|11.200000|-3.800000 [-6.900000, +0.100000]|1/0/3|PPO-MD/MD-S3 -7.800000|
|本文错配|ATSLG 错配|Top20|4/20/4|7.400000|11.650000|-4.250000 [-5.300000, -3.450000]|0/0/4|PPO-MD/MD-S3 -5.800000|
|本文错配|GP50|Top20|4/20/4|7.400000|9.850000|-2.450000 [-9.100000, +2.600000]|2/0/2|PPO-MD/MD-S3 -12.800000|
|本文错配|严格无历史|Top20|4/20/4|7.400000|9.500000|-2.100000 [-8.150000, +2.900000]|2/0/2|PPO-MD/MD-S3 -11.600000|
|本文错配|本文完整历史|Top20|4/20/4|7.400000|10.050000|-2.650000 [-7.100000, +1.650000]|1/0/3|PPO-MD/MD-S3 -8.800000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Top20|4/20/4|7.650000|7.300000|+0.350000 [-0.100000, +1.050000]|2/1/1|COptiDICE/MD-S3 -0.200000|
|flat_uniform_mismatch|full_var_lq_mismatch|Top20|4/20/4|7.650000|7.400000|+0.250000 [-0.250000, +0.900000]|2/1/1|COptiDICE/MD-S3 -0.400000|
|flat_uniform_mismatch|HyperBO 错配|Top20|4/20/4|7.650000|11.200000|-3.550000 [-5.950000, -0.200000]|1/0/3|PPO-MD/MD-S3 -6.600000|
|flat_uniform_mismatch|ATSLG 错配|Top20|4/20/4|7.650000|11.650000|-4.000000 [-4.600000, -3.400000]|0/0/4|COptiDICE/MD-S3 -4.600000|
|flat_uniform_mismatch|GP50|Top20|4/20/4|7.650000|9.850000|-2.200000 [-8.300000, +2.500000]|2/0/2|PPO-MD/MD-S3 -11.600000|
|flat_uniform_mismatch|严格无历史|Top20|4/20/4|7.650000|9.500000|-1.850000 [-7.350000, +2.800000]|2/0/2|PPO-MD/MD-S3 -10.400000|
|flat_uniform_mismatch|本文完整历史|Top20|4/20/4|7.650000|10.050000|-2.400000 [-6.200000, +1.400000]|1/0/3|PPO-MD/MD-S3 -7.600000|
|flat_uniform_mismatch|flat_uniform_full|Top20|4/20/4|7.650000|9.900000|-2.250000 [-6.050000, +1.800000]|1/0/3|PPO-MD/MD-S3 -7.400000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Top20|4/20/4|7.300000|7.400000|-0.100000 [-0.200000, +0.000000]|0/2/2|PPO-MD/MD-S3 -0.200000|
|online_rank_rss_mismatch|HyperBO 错配|Top20|4/20/4|7.300000|11.200000|-3.900000 [-7.050000, -0.050000]|1/0/3|PPO-MD/MD-S3 -8.000000|
|online_rank_rss_mismatch|ATSLG 错配|Top20|4/20/4|7.300000|11.650000|-4.350000 [-5.450000, -3.500000]|0/0/4|PPO-MD/MD-S3 -6.000000|
|online_rank_rss_mismatch|GP50|Top20|4/20/4|7.300000|9.850000|-2.550000 [-9.300000, +2.500000]|2/0/2|PPO-MD/MD-S3 -13.000000|
|online_rank_rss_mismatch|严格无历史|Top20|4/20/4|7.300000|9.500000|-2.200000 [-8.350000, +2.800000]|2/0/2|PPO-MD/MD-S3 -11.800000|
|online_rank_rss_mismatch|本文完整历史|Top20|4/20/4|7.300000|10.050000|-2.750000 [-7.250000, +1.500000]|1/0/3|PPO-MD/MD-S3 -9.000000|
|online_rank_rss_mismatch|online_rank_rss_full|Top20|4/20/4|7.300000|10.650000|-3.350000 [-8.200000, +1.550000]|1/0/3|PPO-MD/MD-S3 -10.200000|
|HyperBO 错配|HyperBO 完整历史|Top20|4/20/4|11.200000|12.900000|-1.700000 [-4.900000, +1.100000]|2/0/2|PPO-MD/MD-S3 -6.800000|
|ATSLG 错配|ATSLG 完整历史|Top20|4/20/4|11.650000|8.050000|+3.600000 [-2.600000, +7.600000]|3/0/1|PPO-MD/MD-S3 -5.800000|
|full_var_lq_mismatch|full_var_lq_full|Top20|4/20/4|7.400000|10.050000|-2.650000 [-7.100000, +1.650000]|1/0/3|PPO-MD/MD-S3 -8.800000|
|本文错配|flat_uniform_mismatch|首次越线步数|4/20/4|33.950000|0.000000|+33.950000 [+21.400000, +54.350000]|0/0/4|Macro-DQN/MD-S3 +63.800000|
|本文错配|online_rank_rss_mismatch|首次越线步数|4/20/4|33.950000|33.350000|+0.600000 [-0.800000, +2.400000]|1/1/2|COptiDICE/MD-S3 +3.200000|
|flat_uniform_mismatch|online_rank_rss_mismatch|首次越线步数|4/20/4|0.000000|33.350000|-33.350000 [-53.250000, -21.300000]|4/0/0|PPO-MD/MD-S3 -19.800000|
|本文错配|flat_uniform_mismatch|未越线比例|4/20/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S3 +0.000000|
|本文错配|online_rank_rss_mismatch|未越线比例|4/20/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S3 +0.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|未越线比例|4/20/4|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/4/0|CCPPO/MD-S3 +0.000000|

## MD-S3 PPO-MD

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|本文错配|flat_uniform_mismatch|AURC|1/5/1|0.499076|0.498804|+0.000272 —|1/0/0|PPO-MD/MD-S3 +0.000272|
|本文错配|online_rank_rss_mismatch|AURC|1/5/1|0.499076|0.496413|+0.002663 —|1/0/0|PPO-MD/MD-S3 +0.002663|
|本文错配|full_var_lq_mismatch|AURC|1/5/1|0.499076|0.500362|-0.001286 —|0/0/1|PPO-MD/MD-S3 -0.001286|
|本文错配|HyperBO 错配|AURC|1/5/1|0.499076|0.640072|-0.140996 —|0/0/1|PPO-MD/MD-S3 -0.140996|
|本文错配|ATSLG 错配|AURC|1/5/1|0.499076|0.663225|-0.164149 —|0/0/1|PPO-MD/MD-S3 -0.164149|
|本文错配|GP50|AURC|1/5/1|0.499076|0.658170|-0.159094 —|0/0/1|PPO-MD/MD-S3 -0.159094|
|本文错配|严格无历史|AURC|1/5/1|0.499076|0.657554|-0.158478 —|0/0/1|PPO-MD/MD-S3 -0.158478|
|本文错配|本文完整历史|AURC|1/5/1|0.499076|0.679438|-0.180362 —|0/0/1|PPO-MD/MD-S3 -0.180362|
|flat_uniform_mismatch|online_rank_rss_mismatch|AURC|1/5/1|0.498804|0.496413|+0.002391 —|1/0/0|PPO-MD/MD-S3 +0.002391|
|flat_uniform_mismatch|full_var_lq_mismatch|AURC|1/5/1|0.498804|0.500362|-0.001558 —|0/0/1|PPO-MD/MD-S3 -0.001558|
|flat_uniform_mismatch|HyperBO 错配|AURC|1/5/1|0.498804|0.640072|-0.141268 —|0/0/1|PPO-MD/MD-S3 -0.141268|
|flat_uniform_mismatch|ATSLG 错配|AURC|1/5/1|0.498804|0.663225|-0.164420 —|0/0/1|PPO-MD/MD-S3 -0.164420|
|flat_uniform_mismatch|GP50|AURC|1/5/1|0.498804|0.658170|-0.159366 —|0/0/1|PPO-MD/MD-S3 -0.159366|
|flat_uniform_mismatch|严格无历史|AURC|1/5/1|0.498804|0.657554|-0.158750 —|0/0/1|PPO-MD/MD-S3 -0.158750|
|flat_uniform_mismatch|本文完整历史|AURC|1/5/1|0.498804|0.679438|-0.180634 —|0/0/1|PPO-MD/MD-S3 -0.180634|
|flat_uniform_mismatch|flat_uniform_full|AURC|1/5/1|0.498804|0.673551|-0.174746 —|0/0/1|PPO-MD/MD-S3 -0.174746|
|online_rank_rss_mismatch|full_var_lq_mismatch|AURC|1/5/1|0.496413|0.500362|-0.003949 —|0/0/1|PPO-MD/MD-S3 -0.003949|
|online_rank_rss_mismatch|HyperBO 错配|AURC|1/5/1|0.496413|0.640072|-0.143659 —|0/0/1|PPO-MD/MD-S3 -0.143659|
|online_rank_rss_mismatch|ATSLG 错配|AURC|1/5/1|0.496413|0.663225|-0.166812 —|0/0/1|PPO-MD/MD-S3 -0.166812|
|online_rank_rss_mismatch|GP50|AURC|1/5/1|0.496413|0.658170|-0.161757 —|0/0/1|PPO-MD/MD-S3 -0.161757|
|online_rank_rss_mismatch|严格无历史|AURC|1/5/1|0.496413|0.657554|-0.161141 —|0/0/1|PPO-MD/MD-S3 -0.161141|
|online_rank_rss_mismatch|本文完整历史|AURC|1/5/1|0.496413|0.679438|-0.183025 —|0/0/1|PPO-MD/MD-S3 -0.183025|
|online_rank_rss_mismatch|online_rank_rss_full|AURC|1/5/1|0.496413|0.691467|-0.195054 —|0/0/1|PPO-MD/MD-S3 -0.195054|
|HyperBO 错配|HyperBO 完整历史|AURC|1/5/1|0.640072|0.674493|-0.034420 —|0/0/1|PPO-MD/MD-S3 -0.034420|
|ATSLG 错配|ATSLG 完整历史|AURC|1/5/1|0.663225|0.688605|-0.025380 —|0/0/1|PPO-MD/MD-S3 -0.025380|
|full_var_lq_mismatch|full_var_lq_full|AURC|1/5/1|0.500362|0.682428|-0.182065 —|0/0/1|PPO-MD/MD-S3 -0.182065|
|本文错配|flat_uniform_mismatch|Oracle 归一化效率|1/5/1|0.558577|0.558273|+0.000304 —|1/0/0|PPO-MD/MD-S3 +0.000304|
|本文错配|online_rank_rss_mismatch|Oracle 归一化效率|1/5/1|0.558577|0.555596|+0.002981 —|1/0/0|PPO-MD/MD-S3 +0.002981|
|本文错配|full_var_lq_mismatch|Oracle 归一化效率|1/5/1|0.558577|0.560016|-0.001440 —|0/0/1|PPO-MD/MD-S3 -0.001440|
|本文错配|HyperBO 错配|Oracle 归一化效率|1/5/1|0.558577|0.716383|-0.157806 —|0/0/1|PPO-MD/MD-S3 -0.157806|
|本文错配|ATSLG 错配|Oracle 归一化效率|1/5/1|0.558577|0.742295|-0.183719 —|0/0/1|PPO-MD/MD-S3 -0.183719|
|本文错配|GP50|Oracle 归一化效率|1/5/1|0.558577|0.736638|-0.178062 —|0/0/1|PPO-MD/MD-S3 -0.178062|
|本文错配|严格无历史|Oracle 归一化效率|1/5/1|0.558577|0.735949|-0.177372 —|0/0/1|PPO-MD/MD-S3 -0.177372|
|本文错配|本文完整历史|Oracle 归一化效率|1/5/1|0.558577|0.760442|-0.201865 —|0/0/1|PPO-MD/MD-S3 -0.201865|
|flat_uniform_mismatch|online_rank_rss_mismatch|Oracle 归一化效率|1/5/1|0.558273|0.555596|+0.002676 —|1/0/0|PPO-MD/MD-S3 +0.002676|
|flat_uniform_mismatch|full_var_lq_mismatch|Oracle 归一化效率|1/5/1|0.558273|0.560016|-0.001744 —|0/0/1|PPO-MD/MD-S3 -0.001744|
|flat_uniform_mismatch|HyperBO 错配|Oracle 归一化效率|1/5/1|0.558273|0.716383|-0.158110 —|0/0/1|PPO-MD/MD-S3 -0.158110|
|flat_uniform_mismatch|ATSLG 错配|Oracle 归一化效率|1/5/1|0.558273|0.742295|-0.184023 —|0/0/1|PPO-MD/MD-S3 -0.184023|
|flat_uniform_mismatch|GP50|Oracle 归一化效率|1/5/1|0.558273|0.736638|-0.178366 —|0/0/1|PPO-MD/MD-S3 -0.178366|
|flat_uniform_mismatch|严格无历史|Oracle 归一化效率|1/5/1|0.558273|0.735949|-0.177676 —|0/0/1|PPO-MD/MD-S3 -0.177676|
|flat_uniform_mismatch|本文完整历史|Oracle 归一化效率|1/5/1|0.558273|0.760442|-0.202170 —|0/0/1|PPO-MD/MD-S3 -0.202170|
|flat_uniform_mismatch|flat_uniform_full|Oracle 归一化效率|1/5/1|0.558273|0.753852|-0.195580 —|0/0/1|PPO-MD/MD-S3 -0.195580|
|online_rank_rss_mismatch|full_var_lq_mismatch|Oracle 归一化效率|1/5/1|0.555596|0.560016|-0.004420 —|0/0/1|PPO-MD/MD-S3 -0.004420|
|online_rank_rss_mismatch|HyperBO 错配|Oracle 归一化效率|1/5/1|0.555596|0.716383|-0.160787 —|0/0/1|PPO-MD/MD-S3 -0.160787|
|online_rank_rss_mismatch|ATSLG 错配|Oracle 归一化效率|1/5/1|0.555596|0.742295|-0.186699 —|0/0/1|PPO-MD/MD-S3 -0.186699|
|online_rank_rss_mismatch|GP50|Oracle 归一化效率|1/5/1|0.555596|0.736638|-0.181042 —|0/0/1|PPO-MD/MD-S3 -0.181042|
|online_rank_rss_mismatch|严格无历史|Oracle 归一化效率|1/5/1|0.555596|0.735949|-0.180353 —|0/0/1|PPO-MD/MD-S3 -0.180353|
|online_rank_rss_mismatch|本文完整历史|Oracle 归一化效率|1/5/1|0.555596|0.760442|-0.204846 —|0/0/1|PPO-MD/MD-S3 -0.204846|
|online_rank_rss_mismatch|online_rank_rss_full|Oracle 归一化效率|1/5/1|0.555596|0.773905|-0.218309 —|0/0/1|PPO-MD/MD-S3 -0.218309|
|HyperBO 错配|HyperBO 完整历史|Oracle 归一化效率|1/5/1|0.716383|0.754907|-0.038524 —|0/0/1|PPO-MD/MD-S3 -0.038524|
|ATSLG 错配|ATSLG 完整历史|Oracle 归一化效率|1/5/1|0.742295|0.770702|-0.028406 —|0/0/1|PPO-MD/MD-S3 -0.028406|
|full_var_lq_mismatch|full_var_lq_full|Oracle 归一化效率|1/5/1|0.560016|0.763788|-0.203771 —|0/0/1|PPO-MD/MD-S3 -0.203771|
|本文错配|flat_uniform_mismatch|R(100)|1/5/1|0.486957|0.498551|-0.011594 —|0/0/1|PPO-MD/MD-S3 -0.011594|
|本文错配|online_rank_rss_mismatch|R(100)|1/5/1|0.486957|0.478261|+0.008696 —|1/0/0|PPO-MD/MD-S3 +0.008696|
|本文错配|full_var_lq_mismatch|R(100)|1/5/1|0.486957|0.478261|+0.008696 —|1/0/0|PPO-MD/MD-S3 +0.008696|
|本文错配|HyperBO 错配|R(100)|1/5/1|0.486957|0.713043|-0.226087 —|0/0/1|PPO-MD/MD-S3 -0.226087|
|本文错配|ATSLG 错配|R(100)|1/5/1|0.486957|0.713043|-0.226087 —|0/0/1|PPO-MD/MD-S3 -0.226087|
|本文错配|GP50|R(100)|1/5/1|0.486957|0.672464|-0.185507 —|0/0/1|PPO-MD/MD-S3 -0.185507|
|本文错配|严格无历史|R(100)|1/5/1|0.486957|0.678261|-0.191304 —|0/0/1|PPO-MD/MD-S3 -0.191304|
|本文错配|本文完整历史|R(100)|1/5/1|0.486957|0.797101|-0.310145 —|0/0/1|PPO-MD/MD-S3 -0.310145|
|flat_uniform_mismatch|online_rank_rss_mismatch|R(100)|1/5/1|0.498551|0.478261|+0.020290 —|1/0/0|PPO-MD/MD-S3 +0.020290|
|flat_uniform_mismatch|full_var_lq_mismatch|R(100)|1/5/1|0.498551|0.478261|+0.020290 —|1/0/0|PPO-MD/MD-S3 +0.020290|
|flat_uniform_mismatch|HyperBO 错配|R(100)|1/5/1|0.498551|0.713043|-0.214493 —|0/0/1|PPO-MD/MD-S3 -0.214493|
|flat_uniform_mismatch|ATSLG 错配|R(100)|1/5/1|0.498551|0.713043|-0.214493 —|0/0/1|PPO-MD/MD-S3 -0.214493|
|flat_uniform_mismatch|GP50|R(100)|1/5/1|0.498551|0.672464|-0.173913 —|0/0/1|PPO-MD/MD-S3 -0.173913|
|flat_uniform_mismatch|严格无历史|R(100)|1/5/1|0.498551|0.678261|-0.179710 —|0/0/1|PPO-MD/MD-S3 -0.179710|
|flat_uniform_mismatch|本文完整历史|R(100)|1/5/1|0.498551|0.797101|-0.298551 —|0/0/1|PPO-MD/MD-S3 -0.298551|
|flat_uniform_mismatch|flat_uniform_full|R(100)|1/5/1|0.498551|0.773913|-0.275362 —|0/0/1|PPO-MD/MD-S3 -0.275362|
|online_rank_rss_mismatch|full_var_lq_mismatch|R(100)|1/5/1|0.478261|0.478261|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|online_rank_rss_mismatch|HyperBO 错配|R(100)|1/5/1|0.478261|0.713043|-0.234783 —|0/0/1|PPO-MD/MD-S3 -0.234783|
|online_rank_rss_mismatch|ATSLG 错配|R(100)|1/5/1|0.478261|0.713043|-0.234783 —|0/0/1|PPO-MD/MD-S3 -0.234783|
|online_rank_rss_mismatch|GP50|R(100)|1/5/1|0.478261|0.672464|-0.194203 —|0/0/1|PPO-MD/MD-S3 -0.194203|
|online_rank_rss_mismatch|严格无历史|R(100)|1/5/1|0.478261|0.678261|-0.200000 —|0/0/1|PPO-MD/MD-S3 -0.200000|
|online_rank_rss_mismatch|本文完整历史|R(100)|1/5/1|0.478261|0.797101|-0.318841 —|0/0/1|PPO-MD/MD-S3 -0.318841|
|online_rank_rss_mismatch|online_rank_rss_full|R(100)|1/5/1|0.478261|0.788406|-0.310145 —|0/0/1|PPO-MD/MD-S3 -0.310145|
|HyperBO 错配|HyperBO 完整历史|R(100)|1/5/1|0.713043|0.779710|-0.066667 —|0/0/1|PPO-MD/MD-S3 -0.066667|
|ATSLG 错配|ATSLG 完整历史|R(100)|1/5/1|0.713043|0.808696|-0.095652 —|0/0/1|PPO-MD/MD-S3 -0.095652|
|full_var_lq_mismatch|full_var_lq_full|R(100)|1/5/1|0.478261|0.800000|-0.321739 —|0/0/1|PPO-MD/MD-S3 -0.321739|
|本文错配|flat_uniform_mismatch|R_UU(100)|1/5/1|0.503030|0.509091|-0.006061 —|0/0/1|PPO-MD/MD-S3 -0.006061|
|本文错配|online_rank_rss_mismatch|R_UU(100)|1/5/1|0.503030|0.490909|+0.012121 —|1/0/0|PPO-MD/MD-S3 +0.012121|
|本文错配|full_var_lq_mismatch|R_UU(100)|1/5/1|0.503030|0.490909|+0.012121 —|1/0/0|PPO-MD/MD-S3 +0.012121|
|本文错配|HyperBO 错配|R_UU(100)|1/5/1|0.503030|0.715152|-0.212121 —|0/0/1|PPO-MD/MD-S3 -0.212121|
|本文错配|ATSLG 错配|R_UU(100)|1/5/1|0.503030|0.715152|-0.212121 —|0/0/1|PPO-MD/MD-S3 -0.212121|
|本文错配|GP50|R_UU(100)|1/5/1|0.503030|0.672727|-0.169697 —|0/0/1|PPO-MD/MD-S3 -0.169697|
|本文错配|严格无历史|R_UU(100)|1/5/1|0.503030|0.684848|-0.181818 —|0/0/1|PPO-MD/MD-S3 -0.181818|
|本文错配|本文完整历史|R_UU(100)|1/5/1|0.503030|0.818182|-0.315152 —|0/0/1|PPO-MD/MD-S3 -0.315152|
|flat_uniform_mismatch|online_rank_rss_mismatch|R_UU(100)|1/5/1|0.509091|0.490909|+0.018182 —|1/0/0|PPO-MD/MD-S3 +0.018182|
|flat_uniform_mismatch|full_var_lq_mismatch|R_UU(100)|1/5/1|0.509091|0.490909|+0.018182 —|1/0/0|PPO-MD/MD-S3 +0.018182|
|flat_uniform_mismatch|HyperBO 错配|R_UU(100)|1/5/1|0.509091|0.715152|-0.206061 —|0/0/1|PPO-MD/MD-S3 -0.206061|
|flat_uniform_mismatch|ATSLG 错配|R_UU(100)|1/5/1|0.509091|0.715152|-0.206061 —|0/0/1|PPO-MD/MD-S3 -0.206061|
|flat_uniform_mismatch|GP50|R_UU(100)|1/5/1|0.509091|0.672727|-0.163636 —|0/0/1|PPO-MD/MD-S3 -0.163636|
|flat_uniform_mismatch|严格无历史|R_UU(100)|1/5/1|0.509091|0.684848|-0.175758 —|0/0/1|PPO-MD/MD-S3 -0.175758|
|flat_uniform_mismatch|本文完整历史|R_UU(100)|1/5/1|0.509091|0.818182|-0.309091 —|0/0/1|PPO-MD/MD-S3 -0.309091|
|flat_uniform_mismatch|flat_uniform_full|R_UU(100)|1/5/1|0.509091|0.793939|-0.284848 —|0/0/1|PPO-MD/MD-S3 -0.284848|
|online_rank_rss_mismatch|full_var_lq_mismatch|R_UU(100)|1/5/1|0.490909|0.490909|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|online_rank_rss_mismatch|HyperBO 错配|R_UU(100)|1/5/1|0.490909|0.715152|-0.224242 —|0/0/1|PPO-MD/MD-S3 -0.224242|
|online_rank_rss_mismatch|ATSLG 错配|R_UU(100)|1/5/1|0.490909|0.715152|-0.224242 —|0/0/1|PPO-MD/MD-S3 -0.224242|
|online_rank_rss_mismatch|GP50|R_UU(100)|1/5/1|0.490909|0.672727|-0.181818 —|0/0/1|PPO-MD/MD-S3 -0.181818|
|online_rank_rss_mismatch|严格无历史|R_UU(100)|1/5/1|0.490909|0.684848|-0.193939 —|0/0/1|PPO-MD/MD-S3 -0.193939|
|online_rank_rss_mismatch|本文完整历史|R_UU(100)|1/5/1|0.490909|0.818182|-0.327273 —|0/0/1|PPO-MD/MD-S3 -0.327273|
|online_rank_rss_mismatch|online_rank_rss_full|R_UU(100)|1/5/1|0.490909|0.824242|-0.333333 —|0/0/1|PPO-MD/MD-S3 -0.333333|
|HyperBO 错配|HyperBO 完整历史|R_UU(100)|1/5/1|0.715152|0.793939|-0.078788 —|0/0/1|PPO-MD/MD-S3 -0.078788|
|ATSLG 错配|ATSLG 完整历史|R_UU(100)|1/5/1|0.715152|0.800000|-0.084848 —|0/0/1|PPO-MD/MD-S3 -0.084848|
|full_var_lq_mismatch|full_var_lq_full|R_UU(100)|1/5/1|0.490909|0.806061|-0.315152 —|0/0/1|PPO-MD/MD-S3 -0.315152|
|本文错配|flat_uniform_mismatch|Cluster Recall@100|1/5/1|0.733333|0.733333|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|本文错配|online_rank_rss_mismatch|Cluster Recall@100|1/5/1|0.733333|0.733333|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|本文错配|full_var_lq_mismatch|Cluster Recall@100|1/5/1|0.733333|0.733333|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|本文错配|HyperBO 错配|Cluster Recall@100|1/5/1|0.733333|1.000000|-0.266667 —|0/0/1|PPO-MD/MD-S3 -0.266667|
|本文错配|ATSLG 错配|Cluster Recall@100|1/5/1|0.733333|0.933333|-0.200000 —|0/0/1|PPO-MD/MD-S3 -0.200000|
|本文错配|GP50|Cluster Recall@100|1/5/1|0.733333|0.733333|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|本文错配|严格无历史|Cluster Recall@100|1/5/1|0.733333|0.800000|-0.066667 —|0/0/1|PPO-MD/MD-S3 -0.066667|
|本文错配|本文完整历史|Cluster Recall@100|1/5/1|0.733333|1.000000|-0.266667 —|0/0/1|PPO-MD/MD-S3 -0.266667|
|flat_uniform_mismatch|online_rank_rss_mismatch|Cluster Recall@100|1/5/1|0.733333|0.733333|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|flat_uniform_mismatch|full_var_lq_mismatch|Cluster Recall@100|1/5/1|0.733333|0.733333|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|flat_uniform_mismatch|HyperBO 错配|Cluster Recall@100|1/5/1|0.733333|1.000000|-0.266667 —|0/0/1|PPO-MD/MD-S3 -0.266667|
|flat_uniform_mismatch|ATSLG 错配|Cluster Recall@100|1/5/1|0.733333|0.933333|-0.200000 —|0/0/1|PPO-MD/MD-S3 -0.200000|
|flat_uniform_mismatch|GP50|Cluster Recall@100|1/5/1|0.733333|0.733333|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|flat_uniform_mismatch|严格无历史|Cluster Recall@100|1/5/1|0.733333|0.800000|-0.066667 —|0/0/1|PPO-MD/MD-S3 -0.066667|
|flat_uniform_mismatch|本文完整历史|Cluster Recall@100|1/5/1|0.733333|1.000000|-0.266667 —|0/0/1|PPO-MD/MD-S3 -0.266667|
|flat_uniform_mismatch|flat_uniform_full|Cluster Recall@100|1/5/1|0.733333|1.000000|-0.266667 —|0/0/1|PPO-MD/MD-S3 -0.266667|
|online_rank_rss_mismatch|full_var_lq_mismatch|Cluster Recall@100|1/5/1|0.733333|0.733333|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|online_rank_rss_mismatch|HyperBO 错配|Cluster Recall@100|1/5/1|0.733333|1.000000|-0.266667 —|0/0/1|PPO-MD/MD-S3 -0.266667|
|online_rank_rss_mismatch|ATSLG 错配|Cluster Recall@100|1/5/1|0.733333|0.933333|-0.200000 —|0/0/1|PPO-MD/MD-S3 -0.200000|
|online_rank_rss_mismatch|GP50|Cluster Recall@100|1/5/1|0.733333|0.733333|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|online_rank_rss_mismatch|严格无历史|Cluster Recall@100|1/5/1|0.733333|0.800000|-0.066667 —|0/0/1|PPO-MD/MD-S3 -0.066667|
|online_rank_rss_mismatch|本文完整历史|Cluster Recall@100|1/5/1|0.733333|1.000000|-0.266667 —|0/0/1|PPO-MD/MD-S3 -0.266667|
|online_rank_rss_mismatch|online_rank_rss_full|Cluster Recall@100|1/5/1|0.733333|1.000000|-0.266667 —|0/0/1|PPO-MD/MD-S3 -0.266667|
|HyperBO 错配|HyperBO 完整历史|Cluster Recall@100|1/5/1|1.000000|1.000000|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|ATSLG 错配|ATSLG 完整历史|Cluster Recall@100|1/5/1|0.933333|1.000000|-0.066667 —|0/0/1|PPO-MD/MD-S3 -0.066667|
|full_var_lq_mismatch|full_var_lq_full|Cluster Recall@100|1/5/1|0.733333|1.000000|-0.266667 —|0/0/1|PPO-MD/MD-S3 -0.266667|
|本文错配|flat_uniform_mismatch|NLL|1/5/1|0.248663|0.248774|-0.000111 —|1/0/0|PPO-MD/MD-S3 -0.000111|
|本文错配|online_rank_rss_mismatch|NLL|1/5/1|0.248663|0.247842|+0.000822 —|0/0/1|PPO-MD/MD-S3 +0.000822|
|本文错配|full_var_lq_mismatch|NLL|1/5/1|0.248663|0.248663|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|本文错配|HyperBO 错配|NLL|1/5/1|0.248663|0.702709|-0.454046 —|1/0/0|PPO-MD/MD-S3 -0.454046|
|本文错配|ATSLG 错配|NLL|1/5/1|0.248663|0.185693|+0.062971 —|0/0/1|PPO-MD/MD-S3 +0.062971|
|本文错配|GP50|NLL|1/5/1|0.248663|0.214508|+0.034155 —|0/0/1|PPO-MD/MD-S3 +0.034155|
|本文错配|严格无历史|NLL|1/5/1|0.248663|0.301038|-0.052375 —|1/0/0|PPO-MD/MD-S3 -0.052375|
|本文错配|本文完整历史|NLL|1/5/1|0.248663|0.117406|+0.131257 —|0/0/1|PPO-MD/MD-S3 +0.131257|
|flat_uniform_mismatch|online_rank_rss_mismatch|NLL|1/5/1|0.248774|0.247842|+0.000932 —|0/0/1|PPO-MD/MD-S3 +0.000932|
|flat_uniform_mismatch|full_var_lq_mismatch|NLL|1/5/1|0.248774|0.248663|+0.000111 —|0/0/1|PPO-MD/MD-S3 +0.000111|
|flat_uniform_mismatch|HyperBO 错配|NLL|1/5/1|0.248774|0.702709|-0.453935 —|1/0/0|PPO-MD/MD-S3 -0.453935|
|flat_uniform_mismatch|ATSLG 错配|NLL|1/5/1|0.248774|0.185693|+0.063081 —|0/0/1|PPO-MD/MD-S3 +0.063081|
|flat_uniform_mismatch|GP50|NLL|1/5/1|0.248774|0.214508|+0.034266 —|0/0/1|PPO-MD/MD-S3 +0.034266|
|flat_uniform_mismatch|严格无历史|NLL|1/5/1|0.248774|0.301038|-0.052264 —|1/0/0|PPO-MD/MD-S3 -0.052264|
|flat_uniform_mismatch|本文完整历史|NLL|1/5/1|0.248774|0.117406|+0.131368 —|0/0/1|PPO-MD/MD-S3 +0.131368|
|flat_uniform_mismatch|flat_uniform_full|NLL|1/5/1|0.248774|0.112871|+0.135903 —|0/0/1|PPO-MD/MD-S3 +0.135903|
|online_rank_rss_mismatch|full_var_lq_mismatch|NLL|1/5/1|0.247842|0.248663|-0.000822 —|1/0/0|PPO-MD/MD-S3 -0.000822|
|online_rank_rss_mismatch|HyperBO 错配|NLL|1/5/1|0.247842|0.702709|-0.454867 —|1/0/0|PPO-MD/MD-S3 -0.454867|
|online_rank_rss_mismatch|ATSLG 错配|NLL|1/5/1|0.247842|0.185693|+0.062149 —|0/0/1|PPO-MD/MD-S3 +0.062149|
|online_rank_rss_mismatch|GP50|NLL|1/5/1|0.247842|0.214508|+0.033333 —|0/0/1|PPO-MD/MD-S3 +0.033333|
|online_rank_rss_mismatch|严格无历史|NLL|1/5/1|0.247842|0.301038|-0.053197 —|1/0/0|PPO-MD/MD-S3 -0.053197|
|online_rank_rss_mismatch|本文完整历史|NLL|1/5/1|0.247842|0.117406|+0.130436 —|0/0/1|PPO-MD/MD-S3 +0.130436|
|online_rank_rss_mismatch|online_rank_rss_full|NLL|1/5/1|0.247842|0.111358|+0.136484 —|0/0/1|PPO-MD/MD-S3 +0.136484|
|HyperBO 错配|HyperBO 完整历史|NLL|1/5/1|0.702709|0.102636|+0.600073 —|0/0/1|PPO-MD/MD-S3 +0.600073|
|ATSLG 错配|ATSLG 完整历史|NLL|1/5/1|0.185693|0.135650|+0.050043 —|0/0/1|PPO-MD/MD-S3 +0.050043|
|full_var_lq_mismatch|full_var_lq_full|NLL|1/5/1|0.248663|0.117406|+0.131257 —|0/0/1|PPO-MD/MD-S3 +0.131257|
|本文错配|flat_uniform_mismatch|Brier|1/5/1|0.060436|0.060320|+0.000116 —|0/0/1|PPO-MD/MD-S3 +0.000116|
|本文错配|online_rank_rss_mismatch|Brier|1/5/1|0.060436|0.060405|+0.000031 —|0/0/1|PPO-MD/MD-S3 +0.000031|
|本文错配|full_var_lq_mismatch|Brier|1/5/1|0.060436|0.060436|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|本文错配|HyperBO 错配|Brier|1/5/1|0.060436|0.061849|-0.001413 —|1/0/0|PPO-MD/MD-S3 -0.001413|
|本文错配|ATSLG 错配|Brier|1/5/1|0.060436|0.047346|+0.013090 —|0/0/1|PPO-MD/MD-S3 +0.013090|
|本文错配|GP50|Brier|1/5/1|0.060436|0.051060|+0.009376 —|0/0/1|PPO-MD/MD-S3 +0.009376|
|本文错配|严格无历史|Brier|1/5/1|0.060436|0.073730|-0.013294 —|1/0/0|PPO-MD/MD-S3 -0.013294|
|本文错配|本文完整历史|Brier|1/5/1|0.060436|0.032455|+0.027981 —|0/0/1|PPO-MD/MD-S3 +0.027981|
|flat_uniform_mismatch|online_rank_rss_mismatch|Brier|1/5/1|0.060320|0.060405|-0.000085 —|1/0/0|PPO-MD/MD-S3 -0.000085|
|flat_uniform_mismatch|full_var_lq_mismatch|Brier|1/5/1|0.060320|0.060436|-0.000116 —|1/0/0|PPO-MD/MD-S3 -0.000116|
|flat_uniform_mismatch|HyperBO 错配|Brier|1/5/1|0.060320|0.061849|-0.001529 —|1/0/0|PPO-MD/MD-S3 -0.001529|
|flat_uniform_mismatch|ATSLG 错配|Brier|1/5/1|0.060320|0.047346|+0.012974 —|0/0/1|PPO-MD/MD-S3 +0.012974|
|flat_uniform_mismatch|GP50|Brier|1/5/1|0.060320|0.051060|+0.009260 —|0/0/1|PPO-MD/MD-S3 +0.009260|
|flat_uniform_mismatch|严格无历史|Brier|1/5/1|0.060320|0.073730|-0.013410 —|1/0/0|PPO-MD/MD-S3 -0.013410|
|flat_uniform_mismatch|本文完整历史|Brier|1/5/1|0.060320|0.032455|+0.027865 —|0/0/1|PPO-MD/MD-S3 +0.027865|
|flat_uniform_mismatch|flat_uniform_full|Brier|1/5/1|0.060320|0.032382|+0.027938 —|0/0/1|PPO-MD/MD-S3 +0.027938|
|online_rank_rss_mismatch|full_var_lq_mismatch|Brier|1/5/1|0.060405|0.060436|-0.000031 —|1/0/0|PPO-MD/MD-S3 -0.000031|
|online_rank_rss_mismatch|HyperBO 错配|Brier|1/5/1|0.060405|0.061849|-0.001444 —|1/0/0|PPO-MD/MD-S3 -0.001444|
|online_rank_rss_mismatch|ATSLG 错配|Brier|1/5/1|0.060405|0.047346|+0.013060 —|0/0/1|PPO-MD/MD-S3 +0.013060|
|online_rank_rss_mismatch|GP50|Brier|1/5/1|0.060405|0.051060|+0.009345 —|0/0/1|PPO-MD/MD-S3 +0.009345|
|online_rank_rss_mismatch|严格无历史|Brier|1/5/1|0.060405|0.073730|-0.013325 —|1/0/0|PPO-MD/MD-S3 -0.013325|
|online_rank_rss_mismatch|本文完整历史|Brier|1/5/1|0.060405|0.032455|+0.027951 —|0/0/1|PPO-MD/MD-S3 +0.027951|
|online_rank_rss_mismatch|online_rank_rss_full|Brier|1/5/1|0.060405|0.030844|+0.029561 —|0/0/1|PPO-MD/MD-S3 +0.029561|
|HyperBO 错配|HyperBO 完整历史|Brier|1/5/1|0.061849|0.033352|+0.028498 —|0/0/1|PPO-MD/MD-S3 +0.028498|
|ATSLG 错配|ATSLG 完整历史|Brier|1/5/1|0.047346|0.036801|+0.010545 —|0/0/1|PPO-MD/MD-S3 +0.010545|
|full_var_lq_mismatch|full_var_lq_full|Brier|1/5/1|0.060436|0.032455|+0.027981 —|0/0/1|PPO-MD/MD-S3 +0.027981|
|本文错配|flat_uniform_mismatch|Top20|1/5/1|1.200000|2.400000|-1.200000 —|0/0/1|PPO-MD/MD-S3 -1.200000|
|本文错配|online_rank_rss_mismatch|Top20|1/5/1|1.200000|1.000000|+0.200000 —|1/0/0|PPO-MD/MD-S3 +0.200000|
|本文错配|full_var_lq_mismatch|Top20|1/5/1|1.200000|1.200000|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|本文错配|HyperBO 错配|Top20|1/5/1|1.200000|9.000000|-7.800000 —|0/0/1|PPO-MD/MD-S3 -7.800000|
|本文错配|ATSLG 错配|Top20|1/5/1|1.200000|7.000000|-5.800000 —|0/0/1|PPO-MD/MD-S3 -5.800000|
|本文错配|GP50|Top20|1/5/1|1.200000|14.000000|-12.800000 —|0/0/1|PPO-MD/MD-S3 -12.800000|
|本文错配|严格无历史|Top20|1/5/1|1.200000|12.800000|-11.600000 —|0/0/1|PPO-MD/MD-S3 -11.600000|
|本文错配|本文完整历史|Top20|1/5/1|1.200000|10.000000|-8.800000 —|0/0/1|PPO-MD/MD-S3 -8.800000|
|flat_uniform_mismatch|online_rank_rss_mismatch|Top20|1/5/1|2.400000|1.000000|+1.400000 —|1/0/0|PPO-MD/MD-S3 +1.400000|
|flat_uniform_mismatch|full_var_lq_mismatch|Top20|1/5/1|2.400000|1.200000|+1.200000 —|1/0/0|PPO-MD/MD-S3 +1.200000|
|flat_uniform_mismatch|HyperBO 错配|Top20|1/5/1|2.400000|9.000000|-6.600000 —|0/0/1|PPO-MD/MD-S3 -6.600000|
|flat_uniform_mismatch|ATSLG 错配|Top20|1/5/1|2.400000|7.000000|-4.600000 —|0/0/1|PPO-MD/MD-S3 -4.600000|
|flat_uniform_mismatch|GP50|Top20|1/5/1|2.400000|14.000000|-11.600000 —|0/0/1|PPO-MD/MD-S3 -11.600000|
|flat_uniform_mismatch|严格无历史|Top20|1/5/1|2.400000|12.800000|-10.400000 —|0/0/1|PPO-MD/MD-S3 -10.400000|
|flat_uniform_mismatch|本文完整历史|Top20|1/5/1|2.400000|10.000000|-7.600000 —|0/0/1|PPO-MD/MD-S3 -7.600000|
|flat_uniform_mismatch|flat_uniform_full|Top20|1/5/1|2.400000|9.800000|-7.400000 —|0/0/1|PPO-MD/MD-S3 -7.400000|
|online_rank_rss_mismatch|full_var_lq_mismatch|Top20|1/5/1|1.000000|1.200000|-0.200000 —|0/0/1|PPO-MD/MD-S3 -0.200000|
|online_rank_rss_mismatch|HyperBO 错配|Top20|1/5/1|1.000000|9.000000|-8.000000 —|0/0/1|PPO-MD/MD-S3 -8.000000|
|online_rank_rss_mismatch|ATSLG 错配|Top20|1/5/1|1.000000|7.000000|-6.000000 —|0/0/1|PPO-MD/MD-S3 -6.000000|
|online_rank_rss_mismatch|GP50|Top20|1/5/1|1.000000|14.000000|-13.000000 —|0/0/1|PPO-MD/MD-S3 -13.000000|
|online_rank_rss_mismatch|严格无历史|Top20|1/5/1|1.000000|12.800000|-11.800000 —|0/0/1|PPO-MD/MD-S3 -11.800000|
|online_rank_rss_mismatch|本文完整历史|Top20|1/5/1|1.000000|10.000000|-9.000000 —|0/0/1|PPO-MD/MD-S3 -9.000000|
|online_rank_rss_mismatch|online_rank_rss_full|Top20|1/5/1|1.000000|11.200000|-10.200000 —|0/0/1|PPO-MD/MD-S3 -10.200000|
|HyperBO 错配|HyperBO 完整历史|Top20|1/5/1|9.000000|15.800000|-6.800000 —|0/0/1|PPO-MD/MD-S3 -6.800000|
|ATSLG 错配|ATSLG 完整历史|Top20|1/5/1|7.000000|12.800000|-5.800000 —|0/0/1|PPO-MD/MD-S3 -5.800000|
|full_var_lq_mismatch|full_var_lq_full|Top20|1/5/1|1.200000|10.000000|-8.800000 —|0/0/1|PPO-MD/MD-S3 -8.800000|
|本文错配|flat_uniform_mismatch|首次越线步数|1/5/1|19.800000|0.000000|+19.800000 —|0/0/1|PPO-MD/MD-S3 +19.800000|
|本文错配|online_rank_rss_mismatch|首次越线步数|1/5/1|19.800000|19.800000|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|首次越线步数|1/5/1|0.000000|19.800000|-19.800000 —|1/0/0|PPO-MD/MD-S3 -19.800000|
|本文错配|flat_uniform_mismatch|未越线比例|1/5/1|0.000000|0.000000|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|本文错配|online_rank_rss_mismatch|未越线比例|1/5/1|0.000000|0.000000|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
|flat_uniform_mismatch|online_rank_rss_mismatch|未越线比例|1/5/1|0.000000|0.000000|+0.000000 —|0/1/0|PPO-MD/MD-S3 +0.000000|
