# 历史来源留一终验 · 抗异方差劫持与先验结构

仅使用封存历史来源。96 折 × 5 种子（11、23、37、53、71）× 6 个新臂，另配对读取 d_sym_k4、lq_050 的 960 条既有轨迹。未冻结配置。平台 A 每条预算 200、平台 B 每条 180，均含同折同种子的共同前 20 次。留出整个 ADS，并从训练来源同步排除验证具体场景。选择器只接收公开输入和付费碰撞反馈。

本文用 M 表示留出折的碰撞用例数，另用源数表示可迁移的历史分支数（A 为 7，B 为 3）。先在折内平均五种子，再等权平均有效折。AURC 取第 21 次至末步的累计召回均值，AURC@100 截至第 100 次。R_UU(100) 只计历史支撑外碰撞。ρ 为去重训练碰撞用例的最近邻距离中位数。按 1.5ρ 单链接聚类，至少两个碰撞用例构成一簇。零簇或零分母记为 —。NLL、Brier 与 Top20 在共同前缀外全部用例上评估，Top20 为命中数。Q50、Q90 未达按预算右删失，达成率分母为非零碰撞轨迹。命中仅指登记压力分布下的碰撞用例。

差值均为行臂减参照，用原始单位，召回差乘 100 即百分点。NLL、Brier 和耗时越小越好。胜平负按折计算，绝对差不超过 1e-12 记平。按留出 ADS 整块重采样 10,000 次（种子 202），同一 ADS 的场景和方向一同抽取，按重采样折数重新加权。报告 2.5% 与 97.5% 分位数。单 ADS 时重抽分位点均等于点估计，无法估计跨 ADS 的区间。胜平负和最差折仍逐折报告。区间为描述性逐项区间，不作多重比较显著性裁决。

## 运行成本与核验

i9-14900K，16 个并发选择器进程，Torch 每进程单线程。每种子独立进程，轮换首臂。本轮 2,880 条轨迹、付费 556,800 次，新增原生执行 0，等效历史仿真 4,784,241.60 秒。整轮回放墙钟 1373.63 秒，单进程采样主存峰值 579.74 MiB，显存分配峰值 0.00 MiB。单条墙钟含等待，重叠进程的墙钟不累加。两个存量臂的单条耗时沿用原测量，未计入本轮总耗时。

最大绝对误差 9.23706e-14。门控 5.55112e-16，矩与概率 9.23706e-14，直接采集分 4.44089e-15，独立复算混合 CDF 1.4877e-14。所有轨迹均核对预算、无重复、共同前缀及付费标签，五个同门控臂另核对前缀后整份预测。有效数值无 NaN 或 Inf。逐种子指标、逐折均值、分组配对和受损折清单见 本地压缩汇总 `results/manifold_transfer/antihijack.json.gz`。

|臂|轨迹|付费|选例 s/条|适配 s/条|墙钟 s/条|等效 s/条|主存峰值 MiB|最大误差|
|---|---|---|---|---|---|---|---|---|
|greedy_sym|480|92800|0.844110|4.677668|5.817293|1660.560417|578.38|7.10543e-14|
|d_sym_k4|480|92800|0.765270|4.226307|5.230017|1661.162917|583.42|8.17124e-14|
|branch_lq|480|92800|0.851473|4.675874|5.819302|1661.699167|578.59|7.81597e-14|
|mix_quantile|480|92800|1.544515|4.657272|6.501490|1661.317083|578.98|8.17124e-14|
|reducible_lq|480|92800|0.870494|4.673344|5.838550|1661.146250|579.74|7.81597e-14|
|prior_third|480|92800|0.853666|4.675325|5.830731|1661.101250|578.42|6.39488e-14|
|lq_050|480|92800|0.763126|4.202069|5.207914|1661.088750|582.82|7.81597e-14|
|flat_uniform|480|92800|0.851568|4.682925|5.829366|1661.345833|579.04|9.23706e-14|

## 专项表 1 · 范式体制对照

五臂均采用对称门控 (1/2, 1/4, 1/4) 和 K=4。greedy_sym 按潜均值排序，其余 κ=0.5。B-Covered 含 md_ppo_expert、copo_inter、md_sac_hist 三个强化学习块。B-Mismatched 仅含历史留出的 target_linear_mpc，限 M≥3。

### B-Covered（24 折）

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.827082|0.964505|0.665449|0.963880|0.988199|0.166044|0.046678|10.858333|33.216667|3.275355|2.212861|0.820229|1796.862500|1.000000|1.000000|
|d_sym_k4|0.834477|0.976806|0.674398|0.975677|0.991925|0.166044|0.046678|10.858333|33.216667|2.999750|2.023243|0.755659|1796.970000|1.000000|1.000000|
|branch_lq|0.833705|0.980766|0.672442|0.980619|0.995652|0.166044|0.046678|10.858333|33.250000|3.272758|2.203660|0.828512|1797.365833|1.000000|1.000000|
|mix_quantile|0.834148|0.980469|0.673761|0.978601|0.991925|0.166044|0.046678|10.858333|33.216667|3.889686|2.205892|1.450899|1796.967500|1.000000|1.000000|
|reducible_lq|0.834570|0.979681|0.674292|0.978898|0.991925|0.166044|0.046678|10.858333|33.225000|3.266165|2.190337|0.836230|1796.925833|1.000000|1.000000|

|指标|臂|参照|折/ADS|差|95% 区间|胜/平/负|最差折|最差差值|
|---|---|---|---|---|---|---|---|---|
|AURC|greedy_sym|d_sym_k4|24/3|-0.007395|[-0.015603, -0.003229]|6/2/16|two_vehicle_unsignalized_intersection/md_sac_hist/1|-0.059572|
|AURC|d_sym_k4|greedy_sym|24/3|+0.007395|[+0.003229, +0.015603]|16/2/6|two_vehicle_t_junction_merge/md_ppo_expert/0|-0.014028|
|AURC|branch_lq|greedy_sym|24/3|+0.006623|[-0.003660, +0.016745]|18/2/4|two_vehicle_t_junction_merge/md_ppo_expert/0|-0.049028|
|AURC|branch_lq|d_sym_k4|24/3|-0.000772|[-0.007013, +0.003555]|13/2/9|two_vehicle_t_junction_merge/md_ppo_expert/0|-0.035000|
|AURC|mix_quantile|greedy_sym|24/3|+0.007066|[+0.003043, +0.014145]|15/2/7|two_vehicle_t_junction_merge/md_ppo_expert/0|-0.014722|
|AURC|mix_quantile|d_sym_k4|24/3|-0.000329|[-0.001459, +0.000658]|11/2/11|ramp_arrival_strata/copo_inter/1|-0.008040|
|AURC|reducible_lq|greedy_sym|24/3|+0.007488|[+0.002430, +0.015513]|15/2/7|two_vehicle_t_junction_merge/md_ppo_expert/0|-0.013750|
|AURC|reducible_lq|d_sym_k4|24/3|+0.000093|[-0.000800, +0.001170]|9/3/12|two_vehicle_unsignalized_intersection/copo_inter/0|-0.002574|
|R(100)|greedy_sym|d_sym_k4|24/3|-0.012301|[-0.018923, -0.003360]|2/15/7|ramp_arrival_strata/md_ppo_expert/1|-0.136000|
|R(100)|d_sym_k4|greedy_sym|24/3|+0.012301|[+0.003360, +0.018923]|7/15/2|ramp_arrival_strata/md_sac_hist/0|-0.004000|
|R(100)|branch_lq|greedy_sym|24/3|+0.016260|[+0.002816, +0.024965]|6/18/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|R(100)|branch_lq|d_sym_k4|24/3|+0.003959|[-0.000543, +0.010344]|4/17/3|two_vehicle_unsignalized_intersection/md_sac_hist/1|-0.015789|
|R(100)|mix_quantile|greedy_sym|24/3|+0.015964|[+0.001680, +0.024846]|8/15/1|ramp_arrival_strata/copo_inter/1|-0.009091|
|R(100)|mix_quantile|d_sym_k4|24/3|+0.003663|[-0.001680, +0.006744]|7/15/2|ramp_arrival_strata/copo_inter/1|-0.009091|
|R(100)|reducible_lq|greedy_sym|24/3|+0.015176|[+0.004117, +0.022923]|7/16/1|two_vehicle_t_junction_merge/md_sac_hist/1|-0.003636|
|R(100)|reducible_lq|d_sym_k4|24/3|+0.002875|[+0.000758, +0.004000]|6/18/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|AURC@100|greedy_sym|d_sym_k4|24/3|-0.008949|[-0.022949, +0.002152]|6/2/16|two_vehicle_unsignalized_intersection/md_sac_hist/1|-0.086053|
|AURC@100|d_sym_k4|greedy_sym|24/3|+0.008949|[-0.002152, +0.022949]|16/2/6|two_vehicle_t_junction_merge/md_ppo_expert/0|-0.028056|
|AURC@100|branch_lq|greedy_sym|24/3|+0.006993|[-0.013631, +0.022208]|17/2/5|two_vehicle_t_junction_merge/md_ppo_expert/0|-0.098056|
|AURC@100|branch_lq|d_sym_k4|24/3|-0.001957|[-0.011479, +0.006350]|12/2/10|two_vehicle_t_junction_merge/md_ppo_expert/0|-0.070000|
|AURC@100|mix_quantile|greedy_sym|24/3|+0.008312|[-0.000583, +0.019900]|15/2/7|two_vehicle_t_junction_merge/md_ppo_expert/0|-0.029444|
|AURC@100|mix_quantile|d_sym_k4|24/3|-0.000638|[-0.003049, +0.001569]|11/2/11|ramp_arrival_strata/copo_inter/0|-0.014773|
|AURC@100|reducible_lq|greedy_sym|24/3|+0.008843|[-0.000292, +0.022582]|15/2/7|two_vehicle_t_junction_merge/md_ppo_expert/0|-0.027500|
|AURC@100|reducible_lq|d_sym_k4|24/3|-0.000106|[-0.001812, +0.001861]|8/3/13|two_vehicle_unsignalized_intersection/copo_inter/0|-0.005147|
|R_UU(100)|greedy_sym|d_sym_k4|24/3|-0.011797|[-0.019792, -0.004779]|3/14/7|ramp_arrival_strata/md_ppo_expert/1|-0.133333|
|R_UU(100)|d_sym_k4|greedy_sym|24/3|+0.011797|[+0.004779, +0.019792]|7/14/3|two_vehicle_t_junction_merge/md_sac_hist/1|-0.012121|
|R_UU(100)|branch_lq|greedy_sym|24/3|+0.016739|[+0.003643, +0.024909]|6/17/1|two_vehicle_t_junction_merge/md_sac_hist/1|-0.006061|
|R_UU(100)|branch_lq|d_sym_k4|24/3|+0.004943|[-0.001136, +0.014089]|5/16/3|ramp_arrival_strata/md_ppo_expert/0|-0.025000|
|R_UU(100)|mix_quantile|greedy_sym|24/3|+0.014721|[+0.000125, +0.027917]|5/17/2|ramp_arrival_strata/md_sac_hist/1|-0.036364|
|R_UU(100)|mix_quantile|d_sym_k4|24/3|+0.002924|[-0.004654, +0.008125]|6/15/3|ramp_arrival_strata/md_sac_hist/1|-0.027273|
|R_UU(100)|reducible_lq|greedy_sym|24/3|+0.015019|[+0.004779, +0.024792]|7/16/1|two_vehicle_t_junction_merge/md_sac_hist/1|-0.012121|
|R_UU(100)|reducible_lq|d_sym_k4|24/3|+0.003222|[+0.000000, +0.005000]|5/19/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|greedy_sym|d_sym_k4|23/3|-0.003727|[-0.010714, +0.000000]|0/22/1|two_vehicle_unsignalized_intersection/md_sac_hist/0|-0.085714|
|Cluster Recall@100|d_sym_k4|greedy_sym|23/3|+0.003727|[+0.000000, +0.010714]|1/22/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|branch_lq|greedy_sym|23/3|+0.007453|[+0.000000, +0.021429]|1/22/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|branch_lq|d_sym_k4|23/3|+0.003727|[+0.000000, +0.010714]|1/22/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|mix_quantile|greedy_sym|23/3|+0.003727|[+0.000000, +0.010714]|1/22/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|mix_quantile|d_sym_k4|23/3|+0.000000|[+0.000000, +0.000000]|0/23/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|reducible_lq|greedy_sym|23/3|+0.003727|[+0.000000, +0.010714]|1/22/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|reducible_lq|d_sym_k4|23/3|+0.000000|[+0.000000, +0.000000]|0/23/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|NLL|greedy_sym|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|NLL|d_sym_k4|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|NLL|branch_lq|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|NLL|branch_lq|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|NLL|mix_quantile|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|NLL|mix_quantile|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|NLL|reducible_lq|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|NLL|reducible_lq|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Brier|greedy_sym|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Brier|d_sym_k4|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Brier|branch_lq|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Brier|branch_lq|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Brier|mix_quantile|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Brier|mix_quantile|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Brier|reducible_lq|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Brier|reducible_lq|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Top20|greedy_sym|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Top20|d_sym_k4|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Top20|branch_lq|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Top20|branch_lq|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Top20|mix_quantile|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Top20|mix_quantile|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Top20|reducible_lq|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Top20|reducible_lq|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|命中|greedy_sym|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|命中|d_sym_k4|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|命中|branch_lq|greedy_sym|24/3|+0.033333|[+0.000000, +0.100000]|1/23/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|命中|branch_lq|d_sym_k4|24/3|+0.033333|[+0.000000, +0.100000]|1/23/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|命中|mix_quantile|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|命中|mix_quantile|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|命中|reducible_lq|greedy_sym|24/3|+0.008333|[+0.000000, +0.025000]|1/23/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|命中|reducible_lq|d_sym_k4|24/3|+0.008333|[+0.000000, +0.025000]|1/23/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|墙钟 s|greedy_sym|d_sym_k4|24/3|+0.275604|[+0.205254, +0.327360]|3/0/21|two_vehicle_unprotected_left_turn/md_sac_hist/0|+0.745806|
|墙钟 s|d_sym_k4|greedy_sym|24/3|-0.275604|[-0.327360, -0.205254]|21/0/3|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.361957|
|墙钟 s|branch_lq|greedy_sym|24/3|-0.002596|[-0.027490, +0.021035]|13/0/11|two_vehicle_t_junction_merge/md_ppo_expert/0|+0.284319|
|墙钟 s|branch_lq|d_sym_k4|24/3|+0.273008|[+0.226289, +0.299870]|1/0/23|two_vehicle_unsignalized_intersection/copo_inter/0|+0.508396|
|墙钟 s|mix_quantile|greedy_sym|24/3|+0.614331|[+0.581965, +0.648003]|1/0/23|two_vehicle_unprotected_left_turn/copo_inter/1|+1.068311|
|墙钟 s|mix_quantile|d_sym_k4|24/3|+0.889935|[+0.818278, +0.942201]|0/0/24|ramp_arrival_strata/md_ppo_expert/1|+1.183568|
|墙钟 s|reducible_lq|greedy_sym|24/3|-0.009190|[-0.017968, +0.000947]|13/0/11|two_vehicle_unsignalized_intersection/md_ppo_expert/0|+0.370996|
|墙钟 s|reducible_lq|d_sym_k4|24/3|+0.266415|[+0.187287, +0.316812]|1/0/23|two_vehicle_unsignalized_intersection/md_ppo_expert/0|+0.731203|
|适配 s|greedy_sym|d_sym_k4|24/3|+0.189618|[+0.145179, +0.222560]|4/0/20|two_vehicle_unsignalized_intersection/copo_inter/1|+0.548587|
|适配 s|d_sym_k4|greedy_sym|24/3|-0.189618|[-0.222560, -0.145179]|20/0/4|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.140196|
|适配 s|branch_lq|greedy_sym|24/3|-0.009201|[-0.033549, +0.014040]|12/0/12|two_vehicle_unprotected_left_turn/copo_inter/1|+0.179500|
|适配 s|branch_lq|d_sym_k4|24/3|+0.180417|[+0.137084, +0.215154]|1/0/23|two_vehicle_unsignalized_intersection/copo_inter/1|+0.409630|
|适配 s|mix_quantile|greedy_sym|24/3|-0.006969|[-0.032117, +0.016770]|8/0/16|ramp_arrival_strata/copo_inter/1|+0.347084|
|适配 s|mix_quantile|d_sym_k4|24/3|+0.182648|[+0.139617, +0.217885]|3/0/21|ramp_arrival_strata/md_ppo_expert/1|+0.460937|
|适配 s|reducible_lq|greedy_sym|24/3|-0.022524|[-0.044818, +0.003795]|14/0/10|ramp_arrival_strata/copo_inter/1|+0.241153|
|适配 s|reducible_lq|d_sym_k4|24/3|+0.167093|[+0.118629, +0.204909]|3/0/21|ramp_arrival_strata/md_ppo_expert/1|+0.450039|
|选例 s|greedy_sym|d_sym_k4|24/3|+0.064570|[+0.045010, +0.076627]|5/0/19|two_vehicle_unsignalized_intersection/copo_inter/1|+0.201877|
|选例 s|d_sym_k4|greedy_sym|24/3|-0.064570|[-0.076627, -0.045010]|19/0/5|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.046885|
|选例 s|branch_lq|greedy_sym|24/3|+0.008283|[+0.000917, +0.013426]|7/0/17|two_vehicle_t_junction_merge/md_ppo_expert/0|+0.083686|
|选例 s|branch_lq|d_sym_k4|24/3|+0.072852|[+0.058436, +0.087132]|3/0/21|two_vehicle_unsignalized_intersection/copo_inter/1|+0.158617|
|选例 s|mix_quantile|greedy_sym|24/3|+0.630670|[+0.620294, +0.646980]|0/0/24|ramp_arrival_strata/copo_inter/1|+0.805297|
|选例 s|mix_quantile|d_sym_k4|24/3|+0.695240|[+0.669747, +0.723607]|0/0/24|ramp_arrival_strata/md_ppo_expert/1|+0.801707|
|选例 s|reducible_lq|greedy_sym|24/3|+0.016001|[+0.007192, +0.023897]|11/0/13|two_vehicle_t_junction_merge/md_sac_hist/0|+0.106429|
|选例 s|reducible_lq|d_sym_k4|24/3|+0.080571|[+0.061926, +0.100524]|2/0/22|two_vehicle_unsignalized_intersection/copo_inter/1|+0.191024|
|等效仿真 s|greedy_sym|d_sym_k4|24/3|-0.107500|[-0.210000, +0.065000]|14/4/6|two_vehicle_unsignalized_intersection/copo_inter/1|+0.920000|
|等效仿真 s|d_sym_k4|greedy_sym|24/3|+0.107500|[-0.065000, +0.210000]|6/4/14|two_vehicle_t_junction_merge/md_ppo_expert/0|+0.840000|
|等效仿真 s|branch_lq|greedy_sym|24/3|+0.503333|[-0.060000, +1.140000]|8/0/16|two_vehicle_t_junction_merge/copo_inter/0|+8.080000|
|等效仿真 s|branch_lq|d_sym_k4|24/3|+0.395833|[-0.237500, +1.205000]|8/1/15|two_vehicle_t_junction_merge/copo_inter/0|+7.820000|
|等效仿真 s|mix_quantile|greedy_sym|24/3|+0.105000|[-0.107500, +0.450000]|10/0/14|two_vehicle_unsignalized_intersection/md_sac_hist/0|+2.460000|
|等效仿真 s|mix_quantile|d_sym_k4|24/3|-0.002500|[-0.285000, +0.240000]|12/2/10|two_vehicle_unsignalized_intersection/md_sac_hist/0|+2.080000|
|等效仿真 s|reducible_lq|greedy_sym|24/3|+0.063333|[-0.142500, +0.232500]|7/3/14|two_vehicle_t_junction_merge/md_ppo_expert/0|+0.840000|
|等效仿真 s|reducible_lq|d_sym_k4|24/3|-0.044167|[-0.110000, +0.055000]|8/11/5|two_vehicle_unsignalized_intersection/md_ppo_expert/0|+0.360000|
|Q50 达成率|greedy_sym|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|d_sym_k4|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|branch_lq|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|branch_lq|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|mix_quantile|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|mix_quantile|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|reducible_lq|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|reducible_lq|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|greedy_sym|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|d_sym_k4|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|branch_lq|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|branch_lq|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|mix_quantile|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|mix_quantile|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|reducible_lq|greedy_sym|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|reducible_lq|d_sym_k4|24/3|+0.000000|[+0.000000, +0.000000]|0/24/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|

### B-Mismatched（4 折）

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.417547|0.429005|0.253303|0.436802|1.000000|0.347507|0.098560|2.600000|29.900000|3.289369|2.216523|0.819643|1288.390000|0.950000|0.000000|
|d_sym_k4|0.389801|0.394809|0.226254|0.398002|1.000000|0.347507|0.098560|2.600000|29.150000|3.038725|2.056367|0.772097|1303.510000|0.950000|0.000000|
|branch_lq|0.389193|0.391603|0.228728|0.394910|1.000000|0.347507|0.098560|2.600000|29.100000|3.297460|2.209398|0.817709|1305.230000|0.950000|0.000000|
|mix_quantile|0.384510|0.391090|0.222504|0.393175|1.000000|0.347507|0.098560|2.600000|29.050000|3.881490|2.212596|1.432405|1306.045000|0.850000|0.000000|
|reducible_lq|0.391801|0.399277|0.226317|0.404412|1.000000|0.347507|0.098560|2.600000|29.200000|3.258331|2.175870|0.822059|1302.035000|0.950000|0.000000|

|指标|臂|参照|折/ADS|差|95% 区间|胜/平/负|最差折|最差差值|
|---|---|---|---|---|---|---|---|---|
|AURC|greedy_sym|d_sym_k4|4/1|+0.027747|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.013664|
|AURC|d_sym_k4|greedy_sym|4/1|-0.027747|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.038684|
|AURC|branch_lq|greedy_sym|4/1|-0.028354|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.039091|
|AURC|branch_lq|d_sym_k4|4/1|-0.000607|—（单块）|1/0/3|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.004338|
|AURC|mix_quantile|greedy_sym|4/1|-0.033037|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.047102|
|AURC|mix_quantile|d_sym_k4|4/1|-0.005291|—（单块）|1/0/3|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.011140|
|AURC|reducible_lq|greedy_sym|4/1|-0.025746|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.039943|
|AURC|reducible_lq|d_sym_k4|4/1|+0.002000|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.006287|
|R(100)|greedy_sym|d_sym_k4|4/1|+0.034196|—（单块）|3/1/0|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.000000|
|R(100)|d_sym_k4|greedy_sym|4/1|-0.034196|—（单块）|0/1/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.073684|
|R(100)|branch_lq|greedy_sym|4/1|-0.037402|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.066667|
|R(100)|branch_lq|d_sym_k4|4/1|-0.003206|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.017647|
|R(100)|mix_quantile|greedy_sym|4/1|-0.037915|—（单块）|0/1/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.063158|
|R(100)|mix_quantile|d_sym_k4|4/1|-0.003719|—（单块）|1/1/2|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.013636|
|R(100)|reducible_lq|greedy_sym|4/1|-0.029728|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.072727|
|R(100)|reducible_lq|d_sym_k4|4/1|+0.004469|—（单块）|2/0/2|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.027273|
|AURC@100|greedy_sym|d_sym_k4|4/1|+0.027049|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.003879|
|AURC@100|d_sym_k4|greedy_sym|4/1|-0.027049|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.044261|
|AURC@100|branch_lq|greedy_sym|4/1|-0.024575|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.036420|
|AURC@100|branch_lq|d_sym_k4|4/1|+0.002474|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.005515|
|AURC@100|mix_quantile|greedy_sym|4/1|-0.030799|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.045284|
|AURC@100|mix_quantile|d_sym_k4|4/1|-0.003749|—（单块）|1/0/3|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.011029|
|AURC@100|reducible_lq|greedy_sym|4/1|-0.026986|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.047841|
|AURC@100|reducible_lq|d_sym_k4|4/1|+0.000063|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.004706|
|R_UU(100)|greedy_sym|d_sym_k4|4/1|+0.038801|—（单块）|3/1/0|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.000000|
|R_UU(100)|d_sym_k4|greedy_sym|4/1|-0.038801|—（单块）|0/1/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.086275|
|R_UU(100)|branch_lq|greedy_sym|4/1|-0.041893|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.078431|
|R_UU(100)|branch_lq|d_sym_k4|4/1|-0.003092|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.017647|
|R_UU(100)|mix_quantile|greedy_sym|4/1|-0.043627|—（单块）|0/1/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.078431|
|R_UU(100)|mix_quantile|d_sym_k4|4/1|-0.004827|—（单块）|1/1/2|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.015385|
|R_UU(100)|reducible_lq|greedy_sym|4/1|-0.032391|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.082051|
|R_UU(100)|reducible_lq|d_sym_k4|4/1|+0.006410|—（单块）|2/0/2|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.030769|
|Cluster Recall@100|greedy_sym|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|d_sym_k4|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|branch_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|branch_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|mix_quantile|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|mix_quantile|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|reducible_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|reducible_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|NLL|greedy_sym|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|NLL|d_sym_k4|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|NLL|branch_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|NLL|branch_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|NLL|mix_quantile|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|NLL|mix_quantile|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|NLL|reducible_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|NLL|reducible_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Brier|greedy_sym|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Brier|d_sym_k4|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Brier|branch_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Brier|branch_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Brier|mix_quantile|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Brier|mix_quantile|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Brier|reducible_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Brier|reducible_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Top20|greedy_sym|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Top20|d_sym_k4|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Top20|branch_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Top20|branch_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Top20|mix_quantile|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Top20|mix_quantile|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Top20|reducible_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Top20|reducible_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|命中|greedy_sym|d_sym_k4|4/1|+0.750000|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.400000|
|命中|d_sym_k4|greedy_sym|4/1|-0.750000|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-1.000000|
|命中|branch_lq|greedy_sym|4/1|-0.800000|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-1.000000|
|命中|branch_lq|d_sym_k4|4/1|-0.050000|—（单块）|1/2/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.600000|
|命中|mix_quantile|greedy_sym|4/1|-0.850000|—（单块）|0/1/3|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-1.600000|
|命中|mix_quantile|d_sym_k4|4/1|-0.100000|—（单块）|1/0/3|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.800000|
|命中|reducible_lq|greedy_sym|4/1|-0.700000|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-1.000000|
|命中|reducible_lq|d_sym_k4|4/1|+0.050000|—（单块）|1/3/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|墙钟 s|greedy_sym|d_sym_k4|4/1|+0.250644|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.409747|
|墙钟 s|d_sym_k4|greedy_sym|4/1|-0.250644|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/0|-0.021574|
|墙钟 s|branch_lq|greedy_sym|4/1|+0.008091|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.211825|
|墙钟 s|branch_lq|d_sym_k4|4/1|+0.258735|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.414406|
|墙钟 s|mix_quantile|greedy_sym|4/1|+0.592121|—（单块）|0/0/4|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.660044|
|墙钟 s|mix_quantile|d_sym_k4|4/1|+0.842765|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+1.032505|
|墙钟 s|reducible_lq|greedy_sym|4/1|-0.031038|—（单块）|3/0/1|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.097970|
|墙钟 s|reducible_lq|d_sym_k4|4/1|+0.219606|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.364301|
|适配 s|greedy_sym|d_sym_k4|4/1|+0.160156|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.321009|
|适配 s|d_sym_k4|greedy_sym|4/1|-0.160156|—（单块）|3/0/1|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.043175|
|适配 s|branch_lq|greedy_sym|4/1|-0.007125|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.157907|
|适配 s|branch_lq|d_sym_k4|4/1|+0.153031|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.347396|
|适配 s|mix_quantile|greedy_sym|4/1|-0.003927|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.147697|
|适配 s|mix_quantile|d_sym_k4|4/1|+0.156229|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.367272|
|适配 s|reducible_lq|greedy_sym|4/1|-0.040653|—（单块）|3/0/1|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.148449|
|适配 s|reducible_lq|d_sym_k4|4/1|+0.119503|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.284804|
|选例 s|greedy_sym|d_sym_k4|4/1|+0.047546|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.087914|
|选例 s|d_sym_k4|greedy_sym|4/1|-0.047546|—（单块）|3/0/1|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.014875|
|选例 s|branch_lq|greedy_sym|4/1|-0.001934|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.065227|
|选例 s|branch_lq|d_sym_k4|4/1|+0.045611|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.097084|
|选例 s|mix_quantile|greedy_sym|4/1|+0.612762|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.652562|
|选例 s|mix_quantile|d_sym_k4|4/1|+0.660308|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.740477|
|选例 s|reducible_lq|greedy_sym|4/1|+0.002416|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.052392|
|选例 s|reducible_lq|d_sym_k4|4/1|+0.049962|—（单块）|0/0/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.112814|
|等效仿真 s|greedy_sym|d_sym_k4|4/1|-15.120000|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-3.120000|
|等效仿真 s|d_sym_k4|greedy_sym|4/1|+15.120000|—（单块）|0/0/4|two_vehicle_unprotected_left_turn/target_linear_mpc/1|+21.880000|
|等效仿真 s|branch_lq|greedy_sym|4/1|+16.840000|—（单块）|0/0/4|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+29.260000|
|等效仿真 s|branch_lq|d_sym_k4|4/1|+1.720000|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+7.440000|
|等效仿真 s|mix_quantile|greedy_sym|4/1|+17.655000|—（单块）|0/0/4|two_vehicle_unprotected_left_turn/target_linear_mpc/1|+27.780000|
|等效仿真 s|mix_quantile|d_sym_k4|4/1|+2.535000|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+8.020000|
|等效仿真 s|reducible_lq|greedy_sym|4/1|+13.645000|—（单块）|0/0/4|two_vehicle_unprotected_left_turn/target_linear_mpc/1|+19.880000|
|等效仿真 s|reducible_lq|d_sym_k4|4/1|-1.475000|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.320000|
|Q50 达成率|greedy_sym|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q50 达成率|d_sym_k4|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q50 达成率|branch_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q50 达成率|branch_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q50 达成率|mix_quantile|greedy_sym|4/1|-0.100000|—（单块）|0/3/1|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.400000|
|Q50 达成率|mix_quantile|d_sym_k4|4/1|-0.100000|—（单块）|0/3/1|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.400000|
|Q50 达成率|reducible_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q50 达成率|reducible_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|greedy_sym|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|d_sym_k4|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|branch_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|branch_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|mix_quantile|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|mix_quantile|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|reducible_lq|greedy_sym|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|reducible_lq|d_sym_k4|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|

### A 3≤M≤20（8 折）

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.737222|0.801076|0.488681|0.857045|0.826190|0.237021|0.057726|2.125000|13.200000|7.071088|5.858796|0.849882|1933.145000|1.000000|0.975000|
|d_sym_k4|0.736743|0.808993|0.482980|0.863864|0.842857|0.237021|0.057726|2.125000|13.225000|6.204308|5.193274|0.751595|1932.990000|1.000000|1.000000|
|branch_lq|0.724524|0.767049|0.464157|0.799924|0.900000|0.237021|0.057726|2.125000|13.250000|7.101832|5.895556|0.864691|1932.925000|1.000000|1.000000|
|mix_quantile|0.725802|0.747465|0.474022|0.796894|0.785714|0.237021|0.057726|2.125000|13.225000|7.741561|5.789602|1.616515|1932.990000|1.000000|1.000000|
|reducible_lq|0.736470|0.806910|0.484575|0.857803|0.814286|0.237021|0.057726|2.125000|13.225000|7.068430|5.848271|0.890990|1932.990000|1.000000|1.000000|

|指标|臂|参照|折/ADS|差|95% 区间|胜/平/负|最差折|最差差值|
|---|---|---|---|---|---|---|---|---|
|AURC|greedy_sym|d_sym_k4|8/5|+0.000479|[-0.035877, +0.031203]|4/0/4|cut_out_rear_gap/history_linear_mpc/0|-0.067407|
|AURC|d_sym_k4|greedy_sym|8/5|-0.000479|[-0.031203, +0.035877]|4/0/4|cut_out_rear_gap/history_beam/0|-0.064000|
|AURC|branch_lq|greedy_sym|8/5|-0.012698|[-0.054211, +0.031915]|3/0/5|cut_out_rear_gap/history_beam/1|-0.108148|
|AURC|branch_lq|d_sym_k4|8/5|-0.012220|[-0.026789, +0.001171]|2/0/6|cut_out_rear_gap/history_beam/1|-0.064630|
|AURC|mix_quantile|greedy_sym|8/5|-0.011420|[-0.071210, +0.049446]|3/0/5|cut_out_rear_gap/history_beam/0|-0.148000|
|AURC|mix_quantile|d_sym_k4|8/5|-0.010942|[-0.040930, +0.016427]|2/0/6|cut_out_rear_gap/history_beam/0|-0.084000|
|AURC|reducible_lq|greedy_sym|8/5|-0.000752|[-0.034398, +0.036528]|4/0/4|cut_out_rear_gap/history_beam/0|-0.073333|
|AURC|reducible_lq|d_sym_k4|8/5|-0.000274|[-0.003910, +0.003412]|2/0/6|cut_out_rear_gap/history_beam/0|-0.009333|
|R(100)|greedy_sym|d_sym_k4|8/5|-0.007917|[-0.037778, +0.021667]|1/4/3|cut_out_rear_gap/history_linear_mpc/0|-0.066667|
|R(100)|d_sym_k4|greedy_sym|8/5|+0.007917|[-0.021667, +0.037778]|3/4/1|cut_out_rear_gap/history_beam/0|-0.080000|
|R(100)|branch_lq|greedy_sym|8/5|-0.034028|[-0.154074, +0.070952]|3/3/2|cut_out_rear_gap/history_beam/0|-0.280000|
|R(100)|branch_lq|d_sym_k4|8/5|-0.041944|[-0.130556, +0.031429]|2/3/3|cut_out_rear_gap/history_beam/0|-0.200000|
|R(100)|mix_quantile|greedy_sym|8/5|-0.053611|[-0.197778, +0.045556]|3/3/2|cut_out_rear_gap/history_beam/0|-0.440000|
|R(100)|mix_quantile|d_sym_k4|8/5|-0.061528|[-0.174444, +0.007619]|3/3/2|cut_out_rear_gap/history_beam/0|-0.360000|
|R(100)|reducible_lq|greedy_sym|8/5|+0.005833|[-0.021667, +0.037143]|2/5/1|cut_out_rear_gap/history_beam/0|-0.080000|
|R(100)|reducible_lq|d_sym_k4|8/5|-0.002083|[-0.008889, +0.003333]|1/6/1|cut_out_rear_gap/history_uct/1|-0.026667|
|AURC@100|greedy_sym|d_sym_k4|8/5|+0.005701|[-0.060149, +0.060944]|4/0/4|cut_out_rear_gap/history_idm_mobil/1|-0.092917|
|AURC@100|d_sym_k4|greedy_sym|8/5|-0.005701|[-0.060944, +0.060149]|4/0/4|cut_out_rear_gap/history_beam/0|-0.108500|
|AURC@100|branch_lq|greedy_sym|8/5|-0.024524|[-0.093226, +0.036226]|3/0/5|cut_out_rear_gap/history_beam/1|-0.190417|
|AURC@100|branch_lq|d_sym_k4|8/5|-0.018823|[-0.047415, +0.003883]|3/0/5|cut_out_rear_gap/history_beam/1|-0.093750|
|AURC@100|mix_quantile|greedy_sym|8/5|-0.014658|[-0.104782, +0.084298]|4/0/4|cut_out_rear_gap/history_beam/1|-0.175417|
|AURC@100|mix_quantile|d_sym_k4|8/5|-0.008958|[-0.045759, +0.030523]|2/0/6|cut_out_rear_gap/history_beam/1|-0.078750|
|AURC@100|reducible_lq|greedy_sym|8/5|-0.004106|[-0.064796, +0.063475]|4/0/4|cut_out_rear_gap/history_beam/0|-0.122000|
|AURC@100|reducible_lq|d_sym_k4|8/5|+0.001595|[-0.005087, +0.008385]|4/0/4|cut_out_rear_gap/history_beam/0|-0.013500|
|R_UU(100)|greedy_sym|d_sym_k4|8/5|-0.006818|[-0.027273, +0.000000]|0/7/1|cut_out_rear_gap/history_linear_mpc/0|-0.054545|
|R_UU(100)|d_sym_k4|greedy_sym|8/5|+0.006818|[+0.000000, +0.027273]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|R_UU(100)|branch_lq|greedy_sym|8/5|-0.057121|[-0.166465, +0.021818]|1/4/3|cut_out_rear_gap/history_beam/0|-0.333333|
|R_UU(100)|branch_lq|d_sym_k4|8/5|-0.063939|[-0.166465, +0.000000]|0/5/3|cut_out_rear_gap/history_beam/0|-0.333333|
|R_UU(100)|mix_quantile|greedy_sym|8/5|-0.060152|[-0.208889, +0.045455]|2/4/2|cut_out_rear_gap/history_beam/0|-0.466667|
|R_UU(100)|mix_quantile|d_sym_k4|8/5|-0.066970|[-0.208889, +0.025974]|2/4/2|cut_out_rear_gap/history_beam/0|-0.466667|
|R_UU(100)|reducible_lq|greedy_sym|8/5|+0.000758|[-0.019071, +0.025974]|2/5/1|cut_out_rear_gap/history_beam/0|-0.066667|
|R_UU(100)|reducible_lq|d_sym_k4|8/5|-0.006061|[-0.022222, +0.006061]|1/6/1|cut_out_rear_gap/history_beam/0|-0.066667|
|Cluster Recall@100|greedy_sym|d_sym_k4|7/5|-0.016667|[-0.060000, +0.014286]|1/4/2|cut_out_rear_gap/history_linear_mpc/0|-0.100000|
|Cluster Recall@100|d_sym_k4|greedy_sym|7/5|+0.016667|[-0.014286, +0.060000]|2/4/1|cut_out_rear_gap/history_uct/1|-0.050000|
|Cluster Recall@100|branch_lq|greedy_sym|7/5|+0.073810|[+0.008333, +0.180000]|3/4/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Cluster Recall@100|branch_lq|d_sym_k4|7/5|+0.057143|[+0.006250, +0.140000]|3/4/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Cluster Recall@100|mix_quantile|greedy_sym|7/5|-0.040476|[-0.200000, +0.047619]|2/3/2|cut_out_rear_gap/history_beam/0|-0.400000|
|Cluster Recall@100|mix_quantile|d_sym_k4|7/5|-0.057143|[-0.200000, +0.000000]|0/6/1|cut_out_rear_gap/history_beam/0|-0.400000|
|Cluster Recall@100|reducible_lq|greedy_sym|7/5|-0.011905|[-0.100000, +0.047619]|2/3/2|cut_out_rear_gap/history_beam/0|-0.200000|
|Cluster Recall@100|reducible_lq|d_sym_k4|7/5|-0.028571|[-0.100000, +0.000000]|0/6/1|cut_out_rear_gap/history_beam/0|-0.200000|
|NLL|greedy_sym|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|NLL|d_sym_k4|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|NLL|branch_lq|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|NLL|branch_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|NLL|mix_quantile|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|NLL|mix_quantile|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|NLL|reducible_lq|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|NLL|reducible_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Brier|greedy_sym|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Brier|d_sym_k4|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Brier|branch_lq|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Brier|branch_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Brier|mix_quantile|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Brier|mix_quantile|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Brier|reducible_lq|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Brier|reducible_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Top20|greedy_sym|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Top20|d_sym_k4|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Top20|branch_lq|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Top20|branch_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Top20|mix_quantile|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Top20|mix_quantile|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Top20|reducible_lq|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Top20|reducible_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|命中|greedy_sym|d_sym_k4|8/5|-0.025000|[-0.100000, +0.000000]|0/7/1|cut_out_rear_gap/history_linear_mpc/0|-0.200000|
|命中|d_sym_k4|greedy_sym|8/5|+0.025000|[+0.000000, +0.100000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|命中|branch_lq|greedy_sym|8/5|+0.050000|[+0.000000, +0.200000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|命中|branch_lq|d_sym_k4|8/5|+0.025000|[+0.000000, +0.100000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|命中|mix_quantile|greedy_sym|8/5|+0.025000|[+0.000000, +0.100000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|命中|mix_quantile|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|命中|reducible_lq|greedy_sym|8/5|+0.025000|[+0.000000, +0.100000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|命中|reducible_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|墙钟 s|greedy_sym|d_sym_k4|8/5|+0.866780|[+0.594012, +1.137835]|0/0/8|cut_out_rear_gap/history_fvdm_lane/0|+1.690377|
|墙钟 s|d_sym_k4|greedy_sym|8/5|-0.866780|[-1.137835, -0.594012]|8/0/0|cut_out_rear_gap/history_fvdm_lane/1|-0.162945|
|墙钟 s|branch_lq|greedy_sym|8/5|+0.030744|[-0.199723, +0.246843]|4/0/4|cut_out_rear_gap/history_fvdm_lane/1|+0.632464|
|墙钟 s|branch_lq|d_sym_k4|8/5|+0.897524|[+0.735768, +1.079730]|0/0/8|cut_out_rear_gap/history_fvdm_lane/0|+1.550336|
|墙钟 s|mix_quantile|greedy_sym|8/5|+0.670473|[+0.233121, +1.101631]|2/0/6|cut_out_rear_gap/history_idm_mobil/1|+1.498036|
|墙钟 s|mix_quantile|d_sym_k4|8/5|+1.537253|[+1.240284, +1.823950]|0/0/8|cut_out_rear_gap/history_fvdm_lane/0|+2.245835|
|墙钟 s|reducible_lq|greedy_sym|8/5|-0.002658|[-0.184154, +0.235091]|4/0/4|cut_out_rear_gap/history_idm_mobil/1|+0.545776|
|墙钟 s|reducible_lq|d_sym_k4|8/5|+0.864123|[+0.608695, +1.053477]|0/0/8|cut_out_rear_gap/history_fvdm_lane/0|+1.483798|
|适配 s|greedy_sym|d_sym_k4|8/5|+0.665522|[+0.351260, +0.937224]|1/0/7|cut_out_rear_gap/history_fvdm_lane/0|+1.687076|
|适配 s|d_sym_k4|greedy_sym|8/5|-0.665522|[-0.937224, -0.351260]|7/0/1|cut_out_rear_gap/history_fvdm_lane/1|+0.117750|
|适配 s|branch_lq|greedy_sym|8/5|+0.036761|[-0.269382, +0.302914]|4/0/4|cut_out_rear_gap/history_fvdm_lane/1|+0.733121|
|适配 s|branch_lq|d_sym_k4|8/5|+0.702282|[+0.536280, +0.925703]|0/0/8|cut_out_rear_gap/history_fvdm_lane/0|+1.536505|
|适配 s|mix_quantile|greedy_sym|8/5|-0.069194|[-0.538705, +0.379451]|5/0/3|cut_out_rear_gap/history_fvdm_lane/1|+0.752396|
|适配 s|mix_quantile|d_sym_k4|8/5|+0.596328|[+0.286148, +0.946071]|0/0/8|cut_out_rear_gap/history_fvdm_lane/0|+1.608205|
|适配 s|reducible_lq|greedy_sym|8/5|-0.010525|[-0.221496, +0.225752]|4/0/4|cut_out_rear_gap/history_fvdm_lane/1|+0.505391|
|适配 s|reducible_lq|d_sym_k4|8/5|+0.654997|[+0.361949, +0.885862]|1/0/7|cut_out_rear_gap/history_fvdm_lane/0|+1.500625|
|选例 s|greedy_sym|d_sym_k4|8/5|+0.098287|[+0.075877, +0.118580]|0/0/8|cut_out_rear_gap/history_fvdm_lane/0|+0.208416|
|选例 s|d_sym_k4|greedy_sym|8/5|-0.098287|[-0.118580, -0.075877]|8/0/0|cut_out_rear_gap/history_fvdm_lane/1|-0.039446|
|选例 s|branch_lq|greedy_sym|8/5|+0.014809|[-0.007654, +0.043247]|4/0/4|cut_out_rear_gap/history_idm_mobil/1|+0.075340|
|选例 s|branch_lq|d_sym_k4|8/5|+0.113095|[+0.091074, +0.133380]|0/0/8|cut_out_rear_gap/history_fvdm_lane/0|+0.190340|
|选例 s|mix_quantile|greedy_sym|8/5|+0.766633|[+0.713661, +0.838511]|0/0/8|cut_out_rear_gap/history_idm_mobil/1|+0.934830|
|选例 s|mix_quantile|d_sym_k4|8/5|+0.864920|[+0.820326, +0.920001]|0/0/8|cut_out_rear_gap/history_idm_mobil/1|+0.990600|
|选例 s|reducible_lq|greedy_sym|8/5|+0.041108|[+0.026295, +0.073477]|2/0/6|cut_out_rear_gap/history_idm_mobil/1|+0.120353|
|选例 s|reducible_lq|d_sym_k4|8/5|+0.139394|[+0.124568, +0.160685]|0/0/8|cut_out_rear_gap/history_fvdm_lane/0|+0.205976|
|等效仿真 s|greedy_sym|d_sym_k4|8/5|+0.155000|[+0.000000, +0.620000]|0/7/1|cut_out_rear_gap/history_linear_mpc/0|+1.240000|
|等效仿真 s|d_sym_k4|greedy_sym|8/5|-0.155000|[-0.620000, +0.000000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|等效仿真 s|branch_lq|greedy_sym|8/5|-0.220000|[-0.880000, +0.000000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|等效仿真 s|branch_lq|d_sym_k4|8/5|-0.065000|[-0.260000, +0.000000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|等效仿真 s|mix_quantile|greedy_sym|8/5|-0.155000|[-0.620000, +0.000000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|等效仿真 s|mix_quantile|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|等效仿真 s|reducible_lq|greedy_sym|8/5|-0.155000|[-0.620000, +0.000000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|等效仿真 s|reducible_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q50 达成率|greedy_sym|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q50 达成率|d_sym_k4|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q50 达成率|branch_lq|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q50 达成率|branch_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q50 达成率|mix_quantile|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q50 达成率|mix_quantile|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q50 达成率|reducible_lq|greedy_sym|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q50 达成率|reducible_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q90 达成率|greedy_sym|d_sym_k4|8/5|-0.025000|[-0.100000, +0.000000]|0/7/1|cut_out_rear_gap/history_linear_mpc/0|-0.200000|
|Q90 达成率|d_sym_k4|greedy_sym|8/5|+0.025000|[+0.000000, +0.100000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q90 达成率|branch_lq|greedy_sym|8/5|+0.025000|[+0.000000, +0.100000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q90 达成率|branch_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q90 达成率|mix_quantile|greedy_sym|8/5|+0.025000|[+0.000000, +0.100000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q90 达成率|mix_quantile|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q90 达成率|reducible_lq|greedy_sym|8/5|+0.025000|[+0.000000, +0.100000]|1/7/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|
|Q90 达成率|reducible_lq|d_sym_k4|8/5|+0.000000|[+0.000000, +0.000000]|0/8/0|cut_out_rear_gap/history_idm_mobil/1|+0.000000|

### cut_out_rear_gap/history_beam 两方向明细

|方向|M|簇数|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|ΔAURC 对贪心|ΔAURC 对 d_sym_k4|ΔR(100) 对贪心|ΔR(100) 对 d_sym_k4|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|5|1|greedy_sym|0.716222|0.760000|0.388500|0.800000|0.400000|0.000000|0.064000|0.000000|0.080000|
|0|5|1|d_sym_k4|0.652222|0.680000|0.280000|0.800000|0.400000|-0.064000|0.000000|-0.080000|0.000000|
|0|5|1|branch_lq|0.651556|0.480000|0.295500|0.466667|0.600000|-0.064667|-0.000667|-0.280000|-0.200000|
|0|5|1|mix_quantile|0.568222|0.320000|0.216000|0.333333|0.000000|-0.148000|-0.084000|-0.440000|-0.360000|
|0|5|1|reducible_lq|0.642889|0.680000|0.266500|0.733333|0.200000|-0.073333|-0.009333|-0.080000|0.000000|
|1|6|0|greedy_sym|0.794259|0.933333|0.542500|0.920000|—|0.000000|0.043519|0.000000|0.000000|
|1|6|0|d_sym_k4|0.750741|0.933333|0.445833|0.920000|—|-0.043519|0.000000|0.000000|0.000000|
|1|6|0|branch_lq|0.686111|0.733333|0.352083|0.760000|—|-0.108148|-0.064630|-0.200000|-0.200000|
|1|6|0|mix_quantile|0.708704|0.766667|0.367083|0.760000|—|-0.085556|-0.042037|-0.166667|-0.166667|
|1|6|0|reducible_lq|0.749444|0.933333|0.443750|0.920000|—|-0.044815|-0.001296|0.000000|0.000000|

## 专项表 2 · 先验结构敏感性

四臂均用 latent_quantile、K=4、κ=0.5。d_sym_k4 初始与切换质量均为 (1/2, 1/4, 1/4)，prior_third 均为 (1/3, 1/3, 1/3)，flat_uniform 两者均为每分支 A 1/9、B 1/5。据存量 protocol.json，lq_050 仅初始质量为 (2/3, 1/6, 1/6)，切换质量为 (1/2, 1/4, 1/4)，不能解读为全程历史偏重。

### 全部 M≥3（91 折）

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|d_sym_k4|0.776077|0.843649|0.594853|0.844969|0.941817|0.224940|0.063578|14.250549|60.582418|5.321053|4.314040|0.764723|1654.061538|0.997802|0.929670|
|prior_third|0.776620|0.844502|0.595753|0.846916|0.937496|0.228651|0.064080|14.334066|60.602198|5.933257|4.776367|0.853821|1654.005275|0.997802|0.929670|
|lq_050|0.775755|0.843536|0.594276|0.844852|0.941299|0.223810|0.063521|14.224176|60.591209|5.297386|4.289402|0.761773|1653.985714|0.997802|0.929670|
|flat_uniform|0.774611|0.842736|0.592926|0.843036|0.941955|0.221553|0.063262|14.204396|60.573626|5.937517|4.786785|0.852801|1654.250769|0.997802|0.927473|

|指标|臂|参照|折/ADS|差|95% 区间|胜/平/负|最差折|最差差值|
|---|---|---|---|---|---|---|---|---|
|AURC|d_sym_k4|prior_third|91/12|-0.000542|[-0.001811, +0.000796]|33/13/45|two_vehicle_unsignalized_intersection/md_sac_hist/0|-0.021212|
|AURC|d_sym_k4|lq_050|91/12|+0.000322|[-0.000206, +0.000898]|28/45/18|cut_out_rear_gap/history_beam/1|-0.007407|
|AURC|d_sym_k4|flat_uniform|91/12|+0.001466|[+0.000015, +0.002998]|55/15/21|cut_out_rear_gap/history_beam/1|-0.019074|
|AURC|prior_third|lq_050|91/12|+0.000865|[-0.000932, +0.002587]|46/13/32|cut_out_rear_gap/history_beam/0|-0.032444|
|AURC|prior_third|flat_uniform|91/12|+0.002009|[-0.000674, +0.004536]|54/11/26|cut_out_rear_gap/history_beam/0|-0.041556|
|AURC|lq_050|flat_uniform|91/12|+0.001144|[+0.000176, +0.002143]|55/14/22|cut_out_rear_gap/history_beam/1|-0.011667|
|R(100)|d_sym_k4|prior_third|91/12|-0.000853|[-0.004210, +0.003036]|8/65/18|two_vehicle_unsignalized_intersection/md_sac_hist/0|-0.090909|
|R(100)|d_sym_k4|lq_050|91/12|+0.000114|[-0.001153, +0.001385]|7/77/7|cut_out_rear_gap/history_beam/0|-0.040000|
|R(100)|d_sym_k4|flat_uniform|91/12|+0.000914|[-0.001688, +0.003347]|18/63/10|cut_out_rear_gap/history_beam/0|-0.080000|
|R(100)|prior_third|lq_050|91/12|+0.000967|[-0.003916, +0.005078]|17/65/9|cut_out_rear_gap/history_beam/0|-0.160000|
|R(100)|prior_third|flat_uniform|91/12|+0.001767|[-0.004614, +0.007318]|20/59/12|cut_out_rear_gap/history_beam/0|-0.200000|
|R(100)|lq_050|flat_uniform|91/12|+0.000800|[-0.000774, +0.002408]|15/68/8|cut_out_rear_gap/history_beam/0|-0.040000|
|AURC@100|d_sym_k4|prior_third|91/12|-0.000900|[-0.003071, +0.001451]|24/20/47|cut_out_rear_gap/history_idm_mobil/1|-0.054583|
|AURC@100|d_sym_k4|lq_050|91/12|+0.000577|[-0.000554, +0.001862]|25/48/18|cut_out_rear_gap/history_beam/1|-0.017083|
|AURC@100|d_sym_k4|flat_uniform|91/12|+0.001928|[-0.001035, +0.005279]|47/20/24|cut_out_rear_gap/history_beam/1|-0.045833|
|AURC@100|prior_third|lq_050|91/12|+0.001477|[-0.001934, +0.004892]|45/19/27|cut_out_rear_gap/history_beam/0|-0.049500|
|AURC@100|prior_third|flat_uniform|91/12|+0.002827|[-0.002416, +0.008174]|50/16/25|cut_out_rear_gap/history_beam/1|-0.069583|
|AURC@100|lq_050|flat_uniform|91/12|+0.001351|[-0.000600, +0.003527]|49/20/22|cut_out_rear_gap/history_beam/1|-0.028750|
|R_UU(100)|d_sym_k4|prior_third|91/12|-0.001947|[-0.006708, +0.004205]|7/61/23|two_vehicle_unsignalized_intersection/md_sac_hist/0|-0.104000|
|R_UU(100)|d_sym_k4|lq_050|91/12|+0.000117|[-0.000894, +0.001263]|7/76/8|cut_out_rear_gap/history_linear_mpc/1|-0.023529|
|R_UU(100)|d_sym_k4|flat_uniform|91/12|+0.001933|[+0.000010, +0.004173]|20/62/9|side_encroachment/history_uct/0|-0.022222|
|R_UU(100)|prior_third|lq_050|91/12|+0.002064|[-0.004312, +0.007276]|20/63/8|cut_out_rear_gap/history_beam/0|-0.200000|
|R_UU(100)|prior_third|flat_uniform|91/12|+0.003880|[-0.003156, +0.010131]|26/54/11|cut_out_rear_gap/history_beam/0|-0.200000|
|R_UU(100)|lq_050|flat_uniform|91/12|+0.001816|[+0.000262, +0.003417]|20/65/6|side_encroachment/history_uct/0|-0.022222|
|Cluster Recall@100|d_sym_k4|prior_third|89/12|+0.004321|[-0.002914, +0.015112]|7/75/7|two_vehicle_unsignalized_intersection/md_sac_hist/0|-0.085714|
|Cluster Recall@100|d_sym_k4|lq_050|89/12|+0.000517|[-0.000497, +0.001753]|4/83/2|cut_out_rear_gap/history_dqn_native/0|-0.028571|
|Cluster Recall@100|d_sym_k4|flat_uniform|89/12|-0.000139|[-0.002308, +0.002110]|5/76/8|cut_out_rear_gap/history_nonlinear_trajectory/1|-0.044444|
|Cluster Recall@100|prior_third|lq_050|89/12|-0.003803|[-0.014845, +0.004209]|8/75/6|cut_out_rear_gap/history_beam/0|-0.400000|
|Cluster Recall@100|prior_third|flat_uniform|89/12|-0.004459|[-0.015521, +0.003992]|7/72/10|cut_out_rear_gap/history_beam/0|-0.400000|
|Cluster Recall@100|lq_050|flat_uniform|89/12|-0.000656|[-0.002051, +0.000666]|4/78/7|cut_out_rear_gap/history_nonlinear_trajectory/1|-0.044444|
|NLL|d_sym_k4|prior_third|91/12|-0.003711|[-0.004730, -0.002414]|79/0/12|cut_out_rear_gap/history_ppo/1|+0.009670|
|NLL|d_sym_k4|lq_050|91/12|+0.001130|[+0.000456, +0.001646]|13/0/78|cut_in_onset/history_ppo/1|+0.004936|
|NLL|d_sym_k4|flat_uniform|91/12|+0.003387|[+0.001701, +0.004919]|13/0/78|side_encroachment/history_uct/0|+0.015834|
|NLL|prior_third|lq_050|91/12|+0.004841|[+0.002872, +0.006372]|12/0/79|side_encroachment/history_uct/0|+0.016414|
|NLL|prior_third|flat_uniform|91/12|+0.007098|[+0.004197, +0.009551]|13/0/78|side_encroachment/history_uct/0|+0.028226|
|NLL|lq_050|flat_uniform|91/12|+0.002257|[+0.001097, +0.003383]|12/0/79|side_encroachment/history_uct/0|+0.011813|
|Brier|d_sym_k4|prior_third|91/12|-0.000502|[-0.000846, -0.000091]|68/0/23|cut_out_rear_gap/history_ppo/1|+0.004495|
|Brier|d_sym_k4|lq_050|91/12|+0.000058|[-0.000177, +0.000238]|26/0/65|cut_in_onset/history_ppo/1|+0.002074|
|Brier|d_sym_k4|flat_uniform|91/12|+0.000316|[-0.000186, +0.000766]|28/0/63|side_encroachment/history_uct/0|+0.005066|
|Brier|prior_third|lq_050|91/12|+0.000559|[-0.000082, +0.001080]|24/0/67|side_encroachment/history_uct/0|+0.005778|
|Brier|prior_third|flat_uniform|91/12|+0.000818|[-0.000071, +0.001602]|28/0/63|side_encroachment/history_uct/0|+0.009381|
|Brier|lq_050|flat_uniform|91/12|+0.000259|[-0.000055, +0.000544]|26/0/65|side_encroachment/history_uct/0|+0.003603|
|Top20|d_sym_k4|prior_third|91/12|-0.083516|[-0.157448, -0.030769]|5/59/27|two_vehicle_unprotected_left_turn/target_linear_mpc/0|-1.000000|
|Top20|d_sym_k4|lq_050|91/12|+0.026374|[+0.002151, +0.057831]|15/65/11|cut_in_onset/history_ppo/0|-0.200000|
|Top20|d_sym_k4|flat_uniform|91/12|+0.046154|[+0.008511, +0.085057]|18/61/12|cut_out_rear_gap/history_dqn_native/0|-0.400000|
|Top20|prior_third|lq_050|91/12|+0.109890|[+0.039583, +0.204353]|27/54/10|ramp_arrival_strata/md_sac_hist/0|-0.800000|
|Top20|prior_third|flat_uniform|91/12|+0.129670|[+0.051684, +0.226374]|28/52/11|ramp_arrival_strata/md_sac_hist/0|-0.800000|
|Top20|lq_050|flat_uniform|91/12|+0.019780|[-0.017788, +0.057143]|11/73/7|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.400000|
|命中|d_sym_k4|prior_third|91/12|-0.019780|[-0.054762, +0.010417]|5/80/6|cut_in_onset/history_ppo/1|-1.000000|
|命中|d_sym_k4|lq_050|91/12|-0.008791|[-0.016867, -0.002105]|1/85/5|cut_out_rear_gap/history_dqn_native/1|-0.200000|
|命中|d_sym_k4|flat_uniform|91/12|+0.008791|[-0.019149, +0.051112]|5/80/6|car_following_braking_onset/history_uct/1|-0.400000|
|命中|prior_third|lq_050|91/12|+0.010989|[-0.013640, +0.039026]|6/79/6|car_following_braking_onset/history_uct/1|-0.600000|
|命中|prior_third|flat_uniform|91/12|+0.028571|[-0.023158, +0.100000]|8/78/5|car_following_braking_onset/history_uct/1|-1.000000|
|命中|lq_050|flat_uniform|91/12|+0.017582|[-0.012500, +0.064368]|5/83/3|car_following_braking_onset/history_uct/1|-0.400000|
|墙钟 s|d_sym_k4|prior_third|91/12|-0.612204|[-0.763837, -0.446828]|83/0/8|cut_in_onset/history_ppo/1|+1.300924|
|墙钟 s|d_sym_k4|lq_050|91/12|+0.023668|[-0.030422, +0.077722]|48/0/43|cut_out_rear_gap/history_nonlinear_trajectory/1|+1.111355|
|墙钟 s|d_sym_k4|flat_uniform|91/12|-0.616464|[-0.761758, -0.463867]|81/0/10|cut_in_onset/history_ppo/1|+1.233600|
|墙钟 s|prior_third|lq_050|91/12|+0.635871|[+0.458290, +0.807094]|8/0/83|cut_out_rear_gap/history_nonlinear_trajectory/1|+2.214631|
|墙钟 s|prior_third|flat_uniform|91/12|-0.004260|[-0.065161, +0.058726]|46/0/45|cut_in_onset/history_nonlinear_trajectory/0|+1.406281|
|墙钟 s|lq_050|flat_uniform|91/12|-0.640131|[-0.786233, -0.484132]|84/0/7|cut_in_onset/history_ppo/1|+1.469154|
|适配 s|d_sym_k4|prior_third|91/12|-0.462327|[-0.592015, -0.321722]|82/0/9|cut_in_onset/history_ppo/1|+1.152493|
|适配 s|d_sym_k4|lq_050|91/12|+0.024638|[-0.029035, +0.080190]|46/0/45|cut_in_onset/history_linear_mpc/0|+1.020586|
|适配 s|d_sym_k4|flat_uniform|91/12|-0.472745|[-0.591538, -0.345914]|77/0/14|cut_in_onset/history_ppo/1|+0.948573|
|适配 s|prior_third|lq_050|91/12|+0.486965|[+0.327513, +0.645677]|12/0/79|cut_out_rear_gap/history_nonlinear_trajectory/1|+1.955720|
|适配 s|prior_third|flat_uniform|91/12|-0.010418|[-0.071129, +0.050216]|45/0/46|cut_in_onset/history_nonlinear_trajectory/0|+1.207893|
|适配 s|lq_050|flat_uniform|91/12|-0.497383|[-0.626948, -0.361418]|82/0/9|cut_in_onset/history_ppo/1|+1.240463|
|选例 s|d_sym_k4|prior_third|91/12|-0.089097|[-0.099907, -0.076439]|84/0/7|cut_in_onset/history_ppo/1|+0.126646|
|选例 s|d_sym_k4|lq_050|91/12|+0.002950|[-0.004872, +0.011307]|47/0/44|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.117967|
|选例 s|d_sym_k4|flat_uniform|91/12|-0.088078|[-0.099598, -0.075712]|82/0/9|cut_in_onset/history_ppo/1|+0.152552|
|选例 s|prior_third|lq_050|91/12|+0.092048|[+0.078374, +0.104309]|9/0/82|cut_out_rear_gap/history_nonlinear_trajectory/1|+0.249729|
|选例 s|prior_third|flat_uniform|91/12|+0.001020|[-0.006722, +0.008597]|44/0/47|cut_in_onset/history_nonlinear_trajectory/0|+0.154252|
|选例 s|lq_050|flat_uniform|91/12|-0.091028|[-0.101330, -0.081465]|87/0/4|cut_in_onset/history_ppo/1|+0.176321|
|等效仿真 s|d_sym_k4|prior_third|91/12|+0.056264|[-0.444254, +0.847087]|19/53/19|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+9.420000|
|等效仿真 s|d_sym_k4|lq_050|91/12|+0.075824|[+0.005417, +0.194881]|5/74/12|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+3.200000|
|等效仿真 s|d_sym_k4|flat_uniform|91/12|-0.189231|[-0.797482, +0.250118]|17/56/18|car_following_braking_onset/history_uct/1|+3.840000|
|等效仿真 s|prior_third|lq_050|91/12|+0.019560|[-0.682156, +0.500426]|18/53/20|cut_in_onset/history_dqn_native/0|+14.440000|
|等效仿真 s|prior_third|flat_uniform|91/12|-0.245495|[-1.605268, +0.667374]|23/52/16|cut_in_onset/history_dqn_native/0|+18.280000|
|等效仿真 s|lq_050|flat_uniform|91/12|-0.265055|[-0.976791, +0.212858]|17/56/18|car_following_braking_onset/history_uct/1|+3.840000|
|Q50 达成率|d_sym_k4|prior_third|91/12|+0.000000|[+0.000000, +0.000000]|0/91/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q50 达成率|d_sym_k4|lq_050|91/12|+0.000000|[+0.000000, +0.000000]|0/91/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q50 达成率|d_sym_k4|flat_uniform|91/12|+0.000000|[+0.000000, +0.000000]|0/91/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q50 达成率|prior_third|lq_050|91/12|+0.000000|[+0.000000, +0.000000]|0/91/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q50 达成率|prior_third|flat_uniform|91/12|+0.000000|[+0.000000, +0.000000]|0/91/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q50 达成率|lq_050|flat_uniform|91/12|+0.000000|[+0.000000, +0.000000]|0/91/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q90 达成率|d_sym_k4|prior_third|91/12|-0.000000|[-0.006383, +0.006522]|1/89/1|cut_in_onset/history_ppo/1|-0.200000|
|Q90 达成率|d_sym_k4|lq_050|91/12|+0.000000|[+0.000000, +0.000000]|0/91/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q90 达成率|d_sym_k4|flat_uniform|91/12|+0.002198|[+0.000000, +0.006818]|1/90/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q90 达成率|prior_third|lq_050|91/12|+0.000000|[-0.006522, +0.006383]|1/89/1|cut_out_rear_gap/history_linear_mpc/0|-0.200000|
|Q90 达成率|prior_third|flat_uniform|91/12|+0.002198|[-0.006383, +0.013043]|2/88/1|cut_out_rear_gap/history_linear_mpc/0|-0.200000|
|Q90 达成率|lq_050|flat_uniform|91/12|+0.002198|[+0.000000, +0.006818]|1/90/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|

### A M≥3（63 折）

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|d_sym_k4|0.778355|0.821421|0.587953|0.823555|0.919474|0.239594|0.067796|16.282540|73.003175|6.350269|5.330069|0.767708|1621.877460|1.000000|0.961905|
|prior_third|0.777982|0.820003|0.587677|0.823094|0.911889|0.243716|0.068582|16.307937|73.012698|7.113186|5.916860|0.865327|1622.161905|1.000000|0.961905|
|lq_050|0.778206|0.821995|0.587651|0.824348|0.919192|0.238239|0.067609|16.276190|73.009524|6.322085|5.297601|0.765332|1621.838095|1.000000|0.961905|
|flat_uniform|0.777159|0.821939|0.586474|0.823055|0.920595|0.235172|0.067241|16.253968|72.990476|7.116915|5.929701|0.863351|1621.911111|1.000000|0.958730|

|指标|臂|参照|折/ADS|差|95% 区间|胜/平/负|最差折|最差差值|
|---|---|---|---|---|---|---|---|---|
|AURC|d_sym_k4|prior_third|63/8|+0.000373|[-0.000721, +0.001864]|27/10/26|cut_out_rear_gap/history_idm_mobil/1|-0.014259|
|AURC|d_sym_k4|lq_050|63/8|+0.000149|[-0.000512, +0.000935]|13/38/12|cut_out_rear_gap/history_beam/1|-0.007407|
|AURC|d_sym_k4|flat_uniform|63/8|+0.001196|[-0.000799, +0.003415]|34/11/18|cut_out_rear_gap/history_beam/1|-0.019074|
|AURC|prior_third|lq_050|63/8|-0.000224|[-0.002339, +0.001540]|26/10/27|cut_out_rear_gap/history_beam/0|-0.032444|
|AURC|prior_third|flat_uniform|63/8|+0.000823|[-0.002618, +0.004002]|34/8/21|cut_out_rear_gap/history_beam/0|-0.041556|
|AURC|lq_050|flat_uniform|63/8|+0.001047|[-0.000305, +0.002485]|35/10/18|cut_out_rear_gap/history_beam/1|-0.011667|
|R(100)|d_sym_k4|prior_third|63/8|+0.001418|[-0.001193, +0.005685]|6/47/10|cut_out_rear_gap/history_linear_mpc/0|-0.011111|
|R(100)|d_sym_k4|lq_050|63/8|-0.000575|[-0.002182, +0.000920]|3/54/6|cut_out_rear_gap/history_beam/0|-0.040000|
|R(100)|d_sym_k4|flat_uniform|63/8|-0.000518|[-0.003559, +0.001408]|10/45/8|cut_out_rear_gap/history_beam/0|-0.080000|
|R(100)|prior_third|lq_050|63/8|-0.001992|[-0.007497, +0.001044]|9/47/7|cut_out_rear_gap/history_beam/0|-0.160000|
|R(100)|prior_third|flat_uniform|63/8|-0.001936|[-0.009081, +0.002223]|11/44/8|cut_out_rear_gap/history_beam/0|-0.200000|
|R(100)|lq_050|flat_uniform|63/8|+0.000056|[-0.001717, +0.001494]|8/49/6|cut_out_rear_gap/history_beam/0|-0.040000|
|AURC@100|d_sym_k4|prior_third|63/8|+0.000276|[-0.002451, +0.003204]|18/17/28|cut_out_rear_gap/history_idm_mobil/1|-0.054583|
|AURC@100|d_sym_k4|lq_050|63/8|+0.000303|[-0.001136, +0.002090]|11/41/11|cut_out_rear_gap/history_beam/1|-0.017083|
|AURC@100|d_sym_k4|flat_uniform|63/8|+0.001480|[-0.002675, +0.006482]|27/16/20|cut_out_rear_gap/history_beam/1|-0.045833|
|AURC@100|prior_third|lq_050|63/8|+0.000027|[-0.004227, +0.004459]|26/16/21|cut_out_rear_gap/history_beam/0|-0.049500|
|AURC@100|prior_third|flat_uniform|63/8|+0.001204|[-0.005865, +0.008975]|31/13/19|cut_out_rear_gap/history_beam/1|-0.069583|
|AURC@100|lq_050|flat_uniform|63/8|+0.001177|[-0.001662, +0.004452]|30/15/18|cut_out_rear_gap/history_beam/1|-0.028750|
|R_UU(100)|d_sym_k4|prior_third|63/8|+0.000461|[-0.004871, +0.008231]|5/43/15|cut_out_rear_gap/history_ppo/0|-0.057576|
|R_UU(100)|d_sym_k4|lq_050|63/8|-0.000793|[-0.001650, -0.000040]|3/53/7|cut_out_rear_gap/history_linear_mpc/1|-0.023529|
|R_UU(100)|d_sym_k4|flat_uniform|63/8|+0.000500|[-0.001306, +0.002469]|12/42/9|side_encroachment/history_uct/0|-0.022222|
|R_UU(100)|prior_third|lq_050|63/8|-0.001254|[-0.008952, +0.004172]|12/45/6|cut_out_rear_gap/history_beam/0|-0.200000|
|R_UU(100)|prior_third|flat_uniform|63/8|+0.000039|[-0.008346, +0.006755]|17/36/10|cut_out_rear_gap/history_beam/0|-0.200000|
|R_UU(100)|lq_050|flat_uniform|63/8|+0.001293|[-0.000564, +0.003017]|14/43/6|side_encroachment/history_uct/0|-0.022222|
|Cluster Recall@100|d_sym_k4|prior_third|62/8|+0.007585|[-0.002072, +0.022114]|7/49/6|cut_out_rear_gap/history_linear_mpc/0|-0.050000|
|Cluster Recall@100|d_sym_k4|lq_050|62/8|+0.000282|[-0.000984, +0.001899]|3/57/2|cut_out_rear_gap/history_dqn_native/0|-0.028571|
|Cluster Recall@100|d_sym_k4|flat_uniform|62/8|-0.001121|[-0.003580, +0.001250]|4/50/8|cut_out_rear_gap/history_nonlinear_trajectory/1|-0.044444|
|Cluster Recall@100|prior_third|lq_050|62/8|-0.007303|[-0.022340, +0.003116]|7/49/6|cut_out_rear_gap/history_beam/0|-0.400000|
|Cluster Recall@100|prior_third|flat_uniform|62/8|-0.008705|[-0.023211, +0.001578]|6/46/10|cut_out_rear_gap/history_beam/0|-0.400000|
|Cluster Recall@100|lq_050|flat_uniform|62/8|-0.001402|[-0.003076, -0.000012]|3/52/7|cut_out_rear_gap/history_nonlinear_trajectory/1|-0.044444|
|NLL|d_sym_k4|prior_third|63/8|-0.004122|[-0.005223, -0.002831]|57/0/6|cut_out_rear_gap/history_ppo/1|+0.009670|
|NLL|d_sym_k4|lq_050|63/8|+0.001355|[+0.000745, +0.001889]|7/0/56|cut_in_onset/history_ppo/1|+0.004936|
|NLL|d_sym_k4|flat_uniform|63/8|+0.004422|[+0.002364, +0.006140]|7/0/56|side_encroachment/history_uct/0|+0.015834|
|NLL|prior_third|lq_050|63/8|+0.005477|[+0.003567, +0.007107]|6/0/57|side_encroachment/history_uct/0|+0.016414|
|NLL|prior_third|flat_uniform|63/8|+0.008544|[+0.005211, +0.011354]|7/0/56|side_encroachment/history_uct/0|+0.028226|
|NLL|lq_050|flat_uniform|63/8|+0.003067|[+0.001624, +0.004269]|8/0/55|side_encroachment/history_uct/0|+0.011813|
|Brier|d_sym_k4|prior_third|63/8|-0.000787|[-0.001114, -0.000411]|53/0/10|cut_out_rear_gap/history_ppo/1|+0.004495|
|Brier|d_sym_k4|lq_050|63/8|+0.000187|[-0.000014, +0.000363]|11/0/52|cut_in_onset/history_ppo/1|+0.002074|
|Brier|d_sym_k4|flat_uniform|63/8|+0.000554|[-0.000091, +0.001107]|14/0/49|side_encroachment/history_uct/0|+0.005066|
|Brier|prior_third|lq_050|63/8|+0.000973|[+0.000401, +0.001475]|10/0/53|side_encroachment/history_uct/0|+0.005778|
|Brier|prior_third|flat_uniform|63/8|+0.001341|[+0.000321, +0.002213]|14/0/49|side_encroachment/history_uct/0|+0.009381|
|Brier|lq_050|flat_uniform|63/8|+0.000368|[-0.000078, +0.000745]|15/0/48|side_encroachment/history_uct/0|+0.003603|
|Top20|d_sym_k4|prior_third|63/8|-0.025397|[-0.041935, -0.000000]|4/48/11|cut_out_rear_gap/history_linear_mpc/0|-0.400000|
|Top20|d_sym_k4|lq_050|63/8|+0.006349|[-0.012698, +0.019048]|7/50/6|cut_in_onset/history_ppo/0|-0.200000|
|Top20|d_sym_k4|flat_uniform|63/8|+0.028571|[-0.015625, +0.076190]|8/48/7|cut_out_rear_gap/history_dqn_native/0|-0.400000|
|Top20|prior_third|lq_050|63/8|+0.031746|[-0.003175, +0.059375]|11/44/8|cut_in_onset/history_beam/1|-0.400000|
|Top20|prior_third|flat_uniform|63/8|+0.053968|[+0.000000, +0.107937]|12/42/9|cut_in_onset/history_beam/1|-0.400000|
|Top20|lq_050|flat_uniform|63/8|+0.022222|[-0.025397, +0.071904]|7/50/6|cut_out_rear_gap/history_dqn_native/0|-0.400000|
|命中|d_sym_k4|prior_third|63/8|-0.009524|[-0.050000, +0.025397]|4/56/3|cut_in_onset/history_ppo/1|-1.000000|
|命中|d_sym_k4|lq_050|63/8|-0.006349|[-0.015625, +0.000000]|0/61/2|cut_out_rear_gap/history_dqn_native/1|-0.200000|
|命中|d_sym_k4|flat_uniform|63/8|+0.012698|[-0.025806, +0.069841]|3/56/4|car_following_braking_onset/history_uct/1|-0.400000|
|命中|prior_third|lq_050|63/8|+0.003175|[-0.028125, +0.037500]|3/56/4|car_following_braking_onset/history_uct/1|-0.600000|
|命中|prior_third|flat_uniform|63/8|+0.022222|[-0.047619, +0.120635]|5/54/4|car_following_braking_onset/history_uct/1|-1.000000|
|命中|lq_050|flat_uniform|63/8|+0.019048|[-0.021875, +0.082540]|3/58/2|car_following_braking_onset/history_uct/1|-0.400000|
|墙钟 s|d_sym_k4|prior_third|63/8|-0.762917|[-0.874728, -0.630702]|58/0/5|cut_in_onset/history_ppo/1|+1.300924|
|墙钟 s|d_sym_k4|lq_050|63/8|+0.028183|[-0.043480, +0.100501]|33/0/30|cut_out_rear_gap/history_nonlinear_trajectory/1|+1.111355|
|墙钟 s|d_sym_k4|flat_uniform|63/8|-0.766646|[-0.877218, -0.678331]|57/0/6|cut_in_onset/history_ppo/1|+1.233600|
|墙钟 s|prior_third|lq_050|63/8|+0.791100|[+0.623178, +0.938617]|5/0/58|cut_out_rear_gap/history_nonlinear_trajectory/1|+2.214631|
|墙钟 s|prior_third|flat_uniform|63/8|-0.003729|[-0.091830, +0.084569]|31/0/32|cut_in_onset/history_nonlinear_trajectory/0|+1.406281|
|墙钟 s|lq_050|flat_uniform|63/8|-0.794829|[-0.907406, -0.692945]|59/0/4|cut_in_onset/history_ppo/1|+1.469154|
|适配 s|d_sym_k4|prior_third|63/8|-0.586791|[-0.686856, -0.463224]|57/0/6|cut_in_onset/history_ppo/1|+1.152493|
|适配 s|d_sym_k4|lq_050|63/8|+0.032468|[-0.041797, +0.107337]|32/0/31|cut_in_onset/history_linear_mpc/0|+1.020586|
|适配 s|d_sym_k4|flat_uniform|63/8|-0.599632|[-0.685420, -0.526021]|55/0/8|cut_in_onset/history_ppo/1|+0.948573|
|适配 s|prior_third|lq_050|63/8|+0.619259|[+0.453734, +0.768951]|7/0/56|cut_out_rear_gap/history_nonlinear_trajectory/1|+1.955720|
|适配 s|prior_third|flat_uniform|63/8|-0.012841|[-0.098623, +0.075941]|32/0/31|cut_in_onset/history_nonlinear_trajectory/0|+1.207893|
|适配 s|lq_050|flat_uniform|63/8|-0.632100|[-0.731233, -0.533298]|57/0/6|cut_in_onset/history_ppo/1|+1.240463|
|选例 s|d_sym_k4|prior_third|63/8|-0.097620|[-0.107179, -0.085162]|59/0/4|cut_in_onset/history_ppo/1|+0.126646|
|选例 s|d_sym_k4|lq_050|63/8|+0.002376|[-0.005464, +0.011031]|34/0/29|cut_in_onset/history_linear_mpc/0|+0.116450|
|选例 s|d_sym_k4|flat_uniform|63/8|-0.095643|[-0.107151, -0.085609]|57/0/6|cut_in_onset/history_ppo/1|+0.152552|
|选例 s|prior_third|lq_050|63/8|+0.099995|[+0.083361, +0.113454]|5/0/58|cut_out_rear_gap/history_nonlinear_trajectory/1|+0.249729|
|选例 s|prior_third|flat_uniform|63/8|+0.001976|[-0.009086, +0.012187]|30/0/33|cut_in_onset/history_nonlinear_trajectory/0|+0.154252|
|选例 s|lq_050|flat_uniform|63/8|-0.098019|[-0.109972, -0.088629]|61/0/2|cut_in_onset/history_ppo/1|+0.176321|
|等效仿真 s|d_sym_k4|prior_third|63/8|-0.284444|[-0.683333, +0.012258]|8/52/3|cut_in_onset/history_ppo/1|+6.800000|
|等效仿真 s|d_sym_k4|lq_050|63/8|+0.039365|[+0.000000, +0.089375]|1/58/4|cut_out_rear_gap/history_dqn_native/1|+1.080000|
|等效仿真 s|d_sym_k4|flat_uniform|63/8|-0.033651|[-0.581481, +0.421875]|3/54/6|car_following_braking_onset/history_uct/1|+3.840000|
|等效仿真 s|prior_third|lq_050|63/8|+0.323810|[+0.020000, +0.754375]|3/52/8|cut_in_onset/history_dqn_native/0|+14.440000|
|等效仿真 s|prior_third|flat_uniform|63/8|+0.250794|[-0.518750, +1.087619]|6/52/5|cut_in_onset/history_dqn_native/0|+18.280000|
|等效仿真 s|lq_050|flat_uniform|63/8|-0.073016|[-0.641905, +0.356250]|3/54/6|car_following_braking_onset/history_uct/1|+3.840000|
|Q50 达成率|d_sym_k4|prior_third|63/8|+0.000000|[+0.000000, +0.000000]|0/63/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q50 达成率|d_sym_k4|lq_050|63/8|+0.000000|[+0.000000, +0.000000]|0/63/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q50 达成率|d_sym_k4|flat_uniform|63/8|+0.000000|[+0.000000, +0.000000]|0/63/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q50 达成率|prior_third|lq_050|63/8|+0.000000|[+0.000000, +0.000000]|0/63/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q50 达成率|prior_third|flat_uniform|63/8|+0.000000|[+0.000000, +0.000000]|0/63/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q50 达成率|lq_050|flat_uniform|63/8|+0.000000|[+0.000000, +0.000000]|0/63/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q90 达成率|d_sym_k4|prior_third|63/8|-0.000000|[-0.009375, +0.009524]|1/61/1|cut_in_onset/history_ppo/1|-0.200000|
|Q90 达成率|d_sym_k4|lq_050|63/8|+0.000000|[+0.000000, +0.000000]|0/63/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q90 达成率|d_sym_k4|flat_uniform|63/8|+0.003175|[+0.000000, +0.009524]|1/62/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|
|Q90 达成率|prior_third|lq_050|63/8|+0.000000|[-0.009524, +0.009375]|1/61/1|cut_out_rear_gap/history_linear_mpc/0|-0.200000|
|Q90 达成率|prior_third|flat_uniform|63/8|+0.003175|[-0.009375, +0.018750]|2/60/1|cut_out_rear_gap/history_linear_mpc/0|-0.200000|
|Q90 达成率|lq_050|flat_uniform|63/8|+0.003175|[+0.000000, +0.009524]|1/62/0|car_following_braking_onset/history_idm_mobil/0|+0.000000|

### B M≥3（28 折）

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|d_sym_k4|0.770952|0.893664|0.610378|0.893152|0.993122|0.191967|0.054090|9.678571|32.635714|3.005318|2.027975|0.758008|1726.475714|0.992857|0.857143|
|prior_third|0.773555|0.899626|0.613924|0.900517|0.996296|0.194754|0.053950|9.892857|32.678571|3.278417|2.210258|0.827930|1725.652857|0.992857|0.857143|
|lq_050|0.770241|0.892001|0.609184|0.890987|0.992063|0.191343|0.054322|9.607143|32.650000|2.991811|2.020956|0.753765|1726.317857|0.992857|0.857143|
|flat_uniform|0.768878|0.889528|0.607443|0.887995|0.991005|0.190910|0.054308|9.592857|32.635714|3.283872|2.215224|0.829063|1727.015000|0.992857|0.857143|

|指标|臂|参照|折/ADS|差|95% 区间|胜/平/负|最差折|最差差值|
|---|---|---|---|---|---|---|---|---|
|AURC|d_sym_k4|prior_third|28/4|-0.002603|[-0.004542, -0.001149]|6/3/19|two_vehicle_unsignalized_intersection/md_sac_hist/0|-0.021212|
|AURC|d_sym_k4|lq_050|28/4|+0.000711|[+0.000297, +0.001181]|15/7/6|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.003443|
|AURC|d_sym_k4|flat_uniform|28/4|+0.002073|[+0.001371, +0.002769]|21/4/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.000811|
|AURC|prior_third|lq_050|28/4|+0.003314|[+0.001560, +0.005625]|20/3/5|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.004460|
|AURC|prior_third|flat_uniform|28/4|+0.004676|[+0.002710, +0.007248]|20/3/5|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.003693|
|AURC|lq_050|flat_uniform|28/4|+0.001362|[+0.001013, +0.002024]|20/4/4|two_vehicle_unsignalized_intersection/copo_inter/1|-0.000815|
|R(100)|d_sym_k4|prior_third|28/4|-0.005962|[-0.010820, -0.001073]|2/18/8|two_vehicle_unsignalized_intersection/md_sac_hist/0|-0.090909|
|R(100)|d_sym_k4|lq_050|28/4|+0.001662|[+0.000379, +0.004068]|4/23/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.003509|
|R(100)|d_sym_k4|flat_uniform|28/4|+0.004136|[+0.000564, +0.009142]|8/18/2|ramp_arrival_strata/copo_inter/0|-0.006061|
|R(100)|prior_third|lq_050|28/4|+0.007624|[+0.001554, +0.012922]|8/18/2|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.013636|
|R(100)|prior_third|flat_uniform|28/4|+0.010098|[+0.001163, +0.018911]|9/15/4|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.013636|
|R(100)|lq_050|flat_uniform|28/4|+0.002474|[-0.000163, +0.005989]|7/19/2|ramp_arrival_strata/copo_inter/0|-0.006061|
|AURC@100|d_sym_k4|prior_third|28/4|-0.003546|[-0.005488, -0.001882]|6/3/19|two_vehicle_unsignalized_intersection/md_sac_hist/0|-0.037197|
|AURC@100|d_sym_k4|lq_050|28/4|+0.001193|[+0.000121, +0.002280]|14/7/7|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.004518|
|AURC@100|d_sym_k4|flat_uniform|28/4|+0.002935|[+0.001297, +0.004164]|20/4/4|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.003070|
|AURC@100|prior_third|lq_050|28/4|+0.004739|[+0.002065, +0.007774]|19/3/6|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.008523|
|AURC@100|prior_third|flat_uniform|28/4|+0.006481|[+0.003241, +0.009448]|19/3/6|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.008466|
|AURC@100|lq_050|flat_uniform|28/4|+0.001742|[+0.000974, +0.002634]|19/5/4|two_vehicle_unsignalized_intersection/copo_inter/1|-0.001630|
|R_UU(100)|d_sym_k4|prior_third|28/4|-0.007365|[-0.013053, -0.001138]|2/18/8|two_vehicle_unsignalized_intersection/md_sac_hist/0|-0.104000|
|R_UU(100)|d_sym_k4|lq_050|28/4|+0.002164|[+0.000500, +0.004540]|4/23/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.003922|
|R_UU(100)|d_sym_k4|flat_uniform|28/4|+0.005157|[+0.002158, +0.010368]|8/20/0|ramp_arrival_strata/md_ppo_expert/1|+0.000000|
|R_UU(100)|prior_third|lq_050|28/4|+0.009529|[+0.001920, +0.015529]|8/18/2|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.015385|
|R_UU(100)|prior_third|flat_uniform|28/4|+0.012522|[+0.003356, +0.021718]|9/18/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.015385|
|R_UU(100)|lq_050|flat_uniform|28/4|+0.002993|[+0.000595, +0.006189]|6/22/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|d_sym_k4|prior_third|27/4|-0.003175|[-0.008295, +0.000000]|0/26/1|two_vehicle_unsignalized_intersection/md_sac_hist/0|-0.085714|
|Cluster Recall@100|d_sym_k4|lq_050|27/4|+0.001058|[+0.000000, +0.002765]|1/26/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|d_sym_k4|flat_uniform|27/4|+0.002116|[+0.000000, +0.005530]|1/26/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|prior_third|lq_050|27/4|+0.004233|[+0.000000, +0.011060]|1/26/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|prior_third|flat_uniform|27/4|+0.005291|[+0.000000, +0.013825]|1/26/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Cluster Recall@100|lq_050|flat_uniform|27/4|+0.001058|[+0.000000, +0.002765]|1/26/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|NLL|d_sym_k4|prior_third|28/4|-0.002787|[-0.004526, +0.000876]|22/0/6|two_vehicle_unprotected_left_turn/target_linear_mpc/1|+0.008134|
|NLL|d_sym_k4|lq_050|28/4|+0.000624|[-0.001456, +0.001560]|6/0/22|two_vehicle_unsignalized_intersection/md_ppo_expert/1|+0.002775|
|NLL|d_sym_k4|flat_uniform|28/4|+0.001057|[-0.001215, +0.002069]|6/0/22|two_vehicle_unsignalized_intersection/md_ppo_expert/1|+0.003295|
|NLL|prior_third|lq_050|28/4|+0.003410|[-0.002332, +0.006086]|6/0/22|two_vehicle_unsignalized_intersection/md_ppo_expert/1|+0.010376|
|NLL|prior_third|flat_uniform|28/4|+0.003844|[-0.002083, +0.006595]|6/0/22|two_vehicle_unsignalized_intersection/md_ppo_expert/1|+0.010896|
|NLL|lq_050|flat_uniform|28/4|+0.000433|[+0.000178, +0.000612]|4/0/24|two_vehicle_t_junction_merge/copo_inter/1|+0.001452|
|Brier|d_sym_k4|prior_third|28/4|+0.000139|[-0.000213, +0.001134]|15/0/13|two_vehicle_unprotected_left_turn/target_linear_mpc/1|+0.003773|
|Brier|d_sym_k4|lq_050|28/4|-0.000232|[-0.000932, +0.000028]|15/0/13|two_vehicle_unprotected_left_turn/copo_inter/1|+0.000898|
|Brier|d_sym_k4|flat_uniform|28/4|-0.000219|[-0.000908, +0.000011]|14/0/14|two_vehicle_unprotected_left_turn/copo_inter/1|+0.001010|
|Brier|prior_third|lq_050|28/4|-0.000372|[-0.002030, +0.000209]|14/0/14|two_vehicle_unprotected_left_turn/copo_inter/1|+0.003304|
|Brier|prior_third|flat_uniform|28/4|-0.000358|[-0.002042, +0.000223]|14/0/14|two_vehicle_unprotected_left_turn/copo_inter/1|+0.003415|
|Brier|lq_050|flat_uniform|28/4|+0.000014|[-0.000037, +0.000063]|11/0/17|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.000255|
|Top20|d_sym_k4|prior_third|28/4|-0.214286|[-0.366667, -0.100000]|1/11/16|two_vehicle_unprotected_left_turn/target_linear_mpc/0|-1.000000|
|Top20|d_sym_k4|lq_050|28/4|+0.071429|[+0.018750, +0.170000]|8/15/5|two_vehicle_t_junction_merge/copo_inter/1|-0.200000|
|Top20|d_sym_k4|flat_uniform|28/4|+0.085714|[+0.025000, +0.133333]|10/13/5|two_vehicle_t_junction_merge/copo_inter/1|-0.200000|
|Top20|prior_third|lq_050|28/4|+0.285714|[+0.137500, +0.483333]|16/10/2|ramp_arrival_strata/md_sac_hist/0|-0.800000|
|Top20|prior_third|flat_uniform|28/4|+0.300000|[+0.162500, +0.483333]|16/10/2|ramp_arrival_strata/md_sac_hist/0|-0.800000|
|Top20|lq_050|flat_uniform|28/4|+0.014286|[-0.040000, +0.050000]|4/23/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.400000|
|命中|d_sym_k4|prior_third|28/4|-0.042857|[-0.120000, +0.000000]|1/24/3|two_vehicle_unprotected_left_turn/target_linear_mpc/0|-0.800000|
|命中|d_sym_k4|lq_050|28/4|-0.014286|[-0.033333, +0.000000]|1/24/3|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.200000|
|命中|d_sym_k4|flat_uniform|28/4|+0.000000|[-0.018750, +0.030000]|2/24/2|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.200000|
|命中|prior_third|lq_050|28/4|+0.028571|[+0.000000, +0.090000]|3/23/2|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.200000|
|命中|prior_third|flat_uniform|28/4|+0.042857|[+0.000000, +0.150000]|3/24/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.200000|
|命中|lq_050|flat_uniform|28/4|+0.014286|[+0.000000, +0.060000]|2/25/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.200000|
|墙钟 s|d_sym_k4|prior_third|28/4|-0.273099|[-0.331139, -0.206899]|25/0/3|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.502446|
|墙钟 s|d_sym_k4|lq_050|28/4|+0.013507|[-0.055240, +0.065067]|15/0/13|two_vehicle_unsignalized_intersection/copo_inter/1|+0.512814|
|墙钟 s|d_sym_k4|flat_uniform|28/4|-0.278554|[-0.364341, -0.196170]|24/0/4|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.489599|
|墙钟 s|prior_third|lq_050|28/4|+0.286606|[+0.244748, +0.329609]|3/0/25|two_vehicle_unsignalized_intersection/copo_inter/1|+0.803490|
|墙钟 s|prior_third|flat_uniform|28/4|-0.005455|[-0.029541, +0.022850]|15/0/13|ramp_arrival_strata/copo_inter/1|+0.329262|
|墙钟 s|lq_050|flat_uniform|28/4|-0.292061|[-0.342728, -0.224504]|25/0/3|two_vehicle_unprotected_left_turn/copo_inter/0|+0.125085|
|适配 s|d_sym_k4|prior_third|28/4|-0.182283|[-0.220676, -0.136115]|25/0/3|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.257189|
|适配 s|d_sym_k4|lq_050|28/4|+0.007020|[-0.037942, +0.055544]|14/0/14|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.285010|
|适配 s|d_sym_k4|flat_uniform|28/4|-0.187249|[-0.237122, -0.133875]|22/0/6|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.247516|
|适配 s|prior_third|lq_050|28/4|+0.189302|[+0.165392, +0.207206]|5/0/23|two_vehicle_unsignalized_intersection/copo_inter/1|+0.577535|
|适配 s|prior_third|flat_uniform|28/4|-0.004966|[-0.016013, +0.005284]|13/0/15|ramp_arrival_strata/copo_inter/1|+0.229904|
|适配 s|lq_050|flat_uniform|28/4|-0.194268|[-0.209578, -0.164540]|25/0/3|two_vehicle_unprotected_left_turn/md_ppo_expert/1|+0.088156|
|选例 s|d_sym_k4|prior_third|28/4|-0.069923|[-0.082693, -0.052895]|25/0/3|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.086473|
|选例 s|d_sym_k4|lq_050|28/4|+0.004243|[-0.010887, +0.022128]|13/0/15|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.117967|
|选例 s|d_sym_k4|flat_uniform|28/4|-0.071056|[-0.088490, -0.048412]|25/0/3|two_vehicle_unprotected_left_turn/md_sac_hist/1|+0.079395|
|选例 s|prior_third|lq_050|28/4|+0.074166|[+0.063456, +0.082198]|4/0/24|two_vehicle_unsignalized_intersection/copo_inter/1|+0.240799|
|选例 s|prior_third|flat_uniform|28/4|-0.001133|[-0.008361, +0.004483]|14/0/14|ramp_arrival_strata/copo_inter/1|+0.079475|
|选例 s|lq_050|flat_uniform|28/4|-0.075298|[-0.082013, -0.061661]|26/0/2|two_vehicle_unprotected_left_turn/copo_inter/0|+0.036545|
|等效仿真 s|d_sym_k4|prior_third|28/4|+0.822857|[-0.260000, +3.740000]|11/1/16|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+9.420000|
|等效仿真 s|d_sym_k4|lq_050|28/4|+0.157857|[-0.018750, +0.611000]|4/16/8|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+3.200000|
|等效仿真 s|d_sym_k4|flat_uniform|28/4|-0.539286|[-2.541000, +0.261250]|14/2/12|two_vehicle_unsignalized_intersection/md_sac_hist/0|+1.900000|
|等效仿真 s|prior_third|lq_050|28/4|-0.665000|[-3.098000, +0.303750]|15/1/12|two_vehicle_unsignalized_intersection/md_sac_hist/0|+3.140000|
|等效仿真 s|prior_third|flat_uniform|28/4|-1.362143|[-6.234000, +0.521250]|17/0/11|two_vehicle_unsignalized_intersection/md_sac_hist/0|+5.120000|
|等效仿真 s|lq_050|flat_uniform|28/4|-0.697143|[-3.152000, +0.217500]|14/2/12|two_vehicle_unsignalized_intersection/md_sac_hist/0|+1.980000|
|Q50 达成率|d_sym_k4|prior_third|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|d_sym_k4|lq_050|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|d_sym_k4|flat_uniform|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|prior_third|lq_050|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|prior_third|flat_uniform|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q50 达成率|lq_050|flat_uniform|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|d_sym_k4|prior_third|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|d_sym_k4|lq_050|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|d_sym_k4|flat_uniform|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|prior_third|lq_050|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|prior_third|flat_uniform|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|
|Q90 达成率|lq_050|flat_uniform|28/4|+0.000000|[+0.000000, +0.000000]|0/28/0|ramp_arrival_strata/md_ppo_expert/0|+0.000000|

### B-Mismatched（4 折）

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|d_sym_k4|0.389801|0.394809|0.226254|0.398002|1.000000|0.347507|0.098560|2.600000|29.150000|3.038725|2.056367|0.772097|1303.510000|0.950000|0.000000|
|prior_third|0.395470|0.400879|0.229244|0.406297|1.000000|0.343163|0.096562|2.950000|29.350000|3.325945|2.224540|0.829094|1297.150000|0.950000|0.000000|
|lq_050|0.389232|0.388533|0.225747|0.391101|1.000000|0.350853|0.100079|2.350000|29.200000|3.092005|2.075842|0.775628|1302.495000|0.950000|0.000000|
|flat_uniform|0.386606|0.381520|0.223865|0.382805|1.000000|0.350905|0.100072|2.450000|29.100000|3.282675|2.214689|0.825179|1307.880000|0.950000|0.000000|

|指标|臂|参照|折/ADS|差|95% 区间|胜/平/负|最差折|最差差值|
|---|---|---|---|---|---|---|---|---|
|AURC|d_sym_k4|prior_third|4/1|-0.005669|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.012346|
|AURC|d_sym_k4|lq_050|4/1|+0.000569|—（单块）|2/0/2|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.003443|
|AURC|d_sym_k4|flat_uniform|4/1|+0.003195|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.000811|
|AURC|prior_third|lq_050|4/1|+0.006238|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.004460|
|AURC|prior_third|flat_uniform|4/1|+0.008864|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.003693|
|AURC|lq_050|flat_uniform|4/1|+0.002626|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000767|
|R(100)|d_sym_k4|prior_third|4/1|-0.006070|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.035088|
|R(100)|d_sym_k4|lq_050|4/1|+0.006275|—（单块）|2/1/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.003509|
|R(100)|d_sym_k4|flat_uniform|4/1|+0.013288|—（单块）|3/1/0|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.000000|
|R(100)|prior_third|lq_050|4/1|+0.012346|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.013636|
|R(100)|prior_third|flat_uniform|4/1|+0.019359|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.013636|
|R(100)|lq_050|flat_uniform|4/1|+0.007013|—（单块）|3/1/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|AURC@100|d_sym_k4|prior_third|4/1|-0.002991|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.008026|
|AURC@100|d_sym_k4|lq_050|4/1|+0.000507|—（单块）|2/0/2|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.004518|
|AURC@100|d_sym_k4|flat_uniform|4/1|+0.002388|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.003070|
|AURC@100|prior_third|lq_050|4/1|+0.003497|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.008523|
|AURC@100|prior_third|flat_uniform|4/1|+0.005379|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.008466|
|AURC@100|lq_050|flat_uniform|4/1|+0.001881|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000057|
|R_UU(100)|d_sym_k4|prior_third|4/1|-0.008296|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.047059|
|R_UU(100)|d_sym_k4|lq_050|4/1|+0.006900|—（单块）|2/1/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.003922|
|R_UU(100)|d_sym_k4|flat_uniform|4/1|+0.015196|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.003922|
|R_UU(100)|prior_third|lq_050|4/1|+0.015196|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.015385|
|R_UU(100)|prior_third|flat_uniform|4/1|+0.023492|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.015385|
|R_UU(100)|lq_050|flat_uniform|4/1|+0.008296|—（单块）|3/1/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|d_sym_k4|prior_third|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|d_sym_k4|lq_050|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|d_sym_k4|flat_uniform|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|prior_third|lq_050|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|prior_third|flat_uniform|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Cluster Recall@100|lq_050|flat_uniform|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|NLL|d_sym_k4|prior_third|4/1|+0.004344|—（单块）|0/0/4|two_vehicle_unprotected_left_turn/target_linear_mpc/1|+0.008134|
|NLL|d_sym_k4|lq_050|4/1|-0.003346|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.001145|
|NLL|d_sym_k4|flat_uniform|4/1|-0.003398|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.000557|
|NLL|prior_third|lq_050|4/1|-0.007690|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.001158|
|NLL|prior_third|flat_uniform|4/1|-0.007742|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.000570|
|NLL|lq_050|flat_uniform|4/1|-0.000052|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.000588|
|Brier|d_sym_k4|prior_third|4/1|+0.001998|—（单块）|0/0/4|two_vehicle_unprotected_left_turn/target_linear_mpc/1|+0.003773|
|Brier|d_sym_k4|lq_050|4/1|-0.001519|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.000885|
|Brier|d_sym_k4|flat_uniform|4/1|-0.001512|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.000879|
|Brier|prior_third|lq_050|4/1|-0.003516|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.002170|
|Brier|prior_third|flat_uniform|4/1|-0.003510|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.001915|
|Brier|lq_050|flat_uniform|4/1|+0.000006|—（单块）|3/0/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.000255|
|Top20|d_sym_k4|prior_third|4/1|-0.350000|—（单块）|0/2/2|two_vehicle_unprotected_left_turn/target_linear_mpc/0|-1.000000|
|Top20|d_sym_k4|lq_050|4/1|+0.250000|—（单块）|2/1/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.200000|
|Top20|d_sym_k4|flat_uniform|4/1|+0.150000|—（单块）|2/1/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.200000|
|Top20|prior_third|lq_050|4/1|+0.600000|—（单块）|2/1/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.200000|
|Top20|prior_third|flat_uniform|4/1|+0.500000|—（单块）|2/1/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.200000|
|Top20|lq_050|flat_uniform|4/1|-0.100000|—（单块）|0/3/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.400000|
|命中|d_sym_k4|prior_third|4/1|-0.200000|—（单块）|1/1/2|two_vehicle_unprotected_left_turn/target_linear_mpc/0|-0.800000|
|命中|d_sym_k4|lq_050|4/1|-0.050000|—（单块）|1/1/2|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.200000|
|命中|d_sym_k4|flat_uniform|4/1|+0.050000|—（单块）|2/1/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.200000|
|命中|prior_third|lq_050|4/1|+0.150000|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.200000|
|命中|prior_third|flat_uniform|4/1|+0.250000|—（单块）|2/1/1|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-0.200000|
|命中|lq_050|flat_uniform|4/1|+0.100000|—（单块）|2/1/1|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-0.200000|
|墙钟 s|d_sym_k4|prior_third|4/1|-0.287220|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.155874|
|墙钟 s|d_sym_k4|lq_050|4/1|-0.053280|—（单块）|3/0/1|two_vehicle_unprotected_left_turn/target_linear_mpc/1|+0.146585|
|墙钟 s|d_sym_k4|flat_uniform|4/1|-0.243950|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.121915|
|墙钟 s|prior_third|lq_050|4/1|+0.233939|—（单块）|0/0/4|two_vehicle_unprotected_left_turn/target_linear_mpc/1|+0.302459|
|墙钟 s|prior_third|flat_uniform|4/1|+0.043270|—（单块）|1/0/3|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+0.152392|
|墙钟 s|lq_050|flat_uniform|4/1|-0.190670|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/0|-0.120667|
|适配 s|d_sym_k4|prior_third|4/1|-0.168173|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.048465|
|适配 s|d_sym_k4|lq_050|4/1|-0.019475|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/1|+0.118149|
|适配 s|d_sym_k4|flat_uniform|4/1|-0.158322|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.029030|
|适配 s|prior_third|lq_050|4/1|+0.148697|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.300691|
|适配 s|prior_third|flat_uniform|4/1|+0.009851|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.096239|
|适配 s|lq_050|flat_uniform|4/1|-0.138846|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/0|-0.083572|
|选例 s|d_sym_k4|prior_third|4/1|-0.056997|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.017995|
|选例 s|d_sym_k4|lq_050|4/1|-0.003531|—（单块）|2/0/2|two_vehicle_unprotected_left_turn/target_linear_mpc/1|+0.028922|
|选例 s|d_sym_k4|flat_uniform|4/1|-0.053082|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.007636|
|选例 s|prior_third|lq_050|4/1|+0.053466|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.105254|
|选例 s|prior_third|flat_uniform|4/1|+0.003915|—（单块）|1/0/3|two_vehicle_unsignalized_intersection/target_linear_mpc/1|+0.034370|
|选例 s|lq_050|flat_uniform|4/1|-0.049551|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-0.036558|
|等效仿真 s|d_sym_k4|prior_third|4/1|+6.360000|—（单块）|0/0/4|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+9.420000|
|等效仿真 s|d_sym_k4|lq_050|4/1|+1.015000|—（单块）|1/0/3|two_vehicle_unprotected_left_turn/target_linear_mpc/0|+3.200000|
|等效仿真 s|d_sym_k4|flat_uniform|4/1|-4.370000|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-1.480000|
|等效仿真 s|prior_third|lq_050|4/1|-5.345000|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/1|-3.400000|
|等效仿真 s|prior_third|flat_uniform|4/1|-10.730000|—（单块）|4/0/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|-8.540000|
|等效仿真 s|lq_050|flat_uniform|4/1|-5.385000|—（单块）|4/0/0|two_vehicle_unprotected_left_turn/target_linear_mpc/1|-1.960000|
|Q50 达成率|d_sym_k4|prior_third|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q50 达成率|d_sym_k4|lq_050|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q50 达成率|d_sym_k4|flat_uniform|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q50 达成率|prior_third|lq_050|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q50 达成率|prior_third|flat_uniform|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q50 达成率|lq_050|flat_uniform|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|d_sym_k4|prior_third|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|d_sym_k4|lq_050|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|d_sym_k4|flat_uniform|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|prior_third|lq_050|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|prior_third|flat_uniform|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|
|Q90 达成率|lq_050|flat_uniform|4/1|+0.000000|—（单块）|0/4/0|two_vehicle_unsignalized_intersection/target_linear_mpc/0|+0.000000|

## 全库、平台及碰撞规模分层

B 含先导与确认两部分。确认单列。下表中费用与发现指标均按同一折集汇总。

### 全部 M≥3（91 折）

簇数≤1 有 9 折。R_UU(100) 有效 91 折，Cluster Recall@100 有效 89 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.775083|0.841151|0.593720|0.842949|0.938098|0.224940|0.063578|14.250549|60.606593|5.923027|4.779887|0.844036|1653.424835|0.997802|0.925275|
|d_sym_k4|0.776077|0.843649|0.594853|0.844969|0.941817|0.224940|0.063578|14.250549|60.582418|5.321053|4.314040|0.764723|1654.061538|0.997802|0.929670|
|branch_lq|0.774645|0.840935|0.592748|0.841022|0.941594|0.224940|0.063578|14.250549|60.567033|5.927352|4.782843|0.852020|1654.648571|0.997802|0.929670|
|mix_quantile|0.774413|0.838690|0.592907|0.839803|0.936387|0.224940|0.063578|14.250549|60.575824|6.605692|4.761642|1.545784|1654.205714|0.993407|0.931868|
|reducible_lq|0.776168|0.844792|0.594965|0.845916|0.939959|0.224940|0.063578|14.250549|60.582418|5.943863|4.777097|0.871084|1654.043956|0.997802|0.929670|
|prior_third|0.776620|0.844502|0.595753|0.846916|0.937496|0.228651|0.064080|14.334066|60.602198|5.933257|4.776367|0.853821|1654.005275|0.997802|0.929670|
|lq_050|0.775755|0.843536|0.594276|0.844852|0.941299|0.223810|0.063521|14.224176|60.591209|5.297386|4.289402|0.761773|1653.985714|0.997802|0.929670|
|flat_uniform|0.774611|0.842736|0.592926|0.843036|0.941955|0.221553|0.063262|14.204396|60.573626|5.937517|4.786785|0.852801|1654.250769|0.997802|0.927473|

### 全部 M≥1（95 折）

簇数≤1 有 13 折。R_UU(100) 有效 94 折，Cluster Recall@100 有效 90 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.776086|0.847840|0.593734|0.847961|0.938786|0.219786|0.061723|13.667368|58.117895|5.848017|4.706728|0.844894|1659.725895|0.997895|0.928421|
|d_sym_k4|0.776163|0.850232|0.593096|0.849917|0.942463|0.219786|0.061723|13.667368|58.094737|5.255423|4.251308|0.765390|1660.334947|0.997895|0.932632|
|branch_lq|0.773337|0.846580|0.588158|0.843968|0.942243|0.219786|0.061723|13.667368|58.080000|5.848114|4.703648|0.851802|1660.840842|0.997895|0.932632|
|mix_quantile|0.774095|0.845482|0.590298|0.844916|0.937094|0.219786|0.061723|13.667368|58.088421|6.527944|4.682917|1.544442|1660.488632|0.993684|0.934737|
|reducible_lq|0.776362|0.851328|0.593414|0.850833|0.940626|0.219786|0.061723|13.667368|58.094737|5.863673|4.698578|0.869814|1660.318105|0.997895|0.932632|
|prior_third|0.776606|0.851050|0.593813|0.851802|0.938190|0.223436|0.062151|13.747368|58.113684|5.858696|4.702989|0.853990|1660.269684|0.997895|0.932632|
|lq_050|0.776211|0.850124|0.593254|0.849804|0.941951|0.218662|0.061692|13.642105|58.103158|5.232844|4.226078|0.762949|1660.260000|0.997895|0.932632|
|flat_uniform|0.774905|0.849357|0.591513|0.848046|0.942600|0.216470|0.061447|13.621053|58.086316|5.859203|4.712141|0.852446|1660.520000|0.997895|0.930526|

### 全部 M=1–2（4 折）

簇数≤1 有 4 折。R_UU(100) 有效 3 折，Cluster Recall@100 有效 1 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.798906|1.000000|0.594062|1.000000|1.000000|0.102530|0.019517|0.400000|1.500000|4.141543|3.042354|0.864395|1803.075000|1.000000|1.000000|
|d_sym_k4|0.778108|1.000000|0.553125|1.000000|1.000000|0.102530|0.019517|0.400000|1.500000|3.762341|2.824159|0.780562|1803.055000|1.000000|1.000000|
|branch_lq|0.743576|0.975000|0.483750|0.933333|1.000000|0.102530|0.019517|0.400000|1.500000|4.045456|2.901963|0.846849|1801.715000|1.000000|1.000000|
|mix_quantile|0.766858|1.000000|0.530937|1.000000|1.000000|0.102530|0.019517|0.400000|1.500000|4.759175|2.891936|1.513918|1803.425000|1.000000|1.000000|
|reducible_lq|0.780781|1.000000|0.558125|1.000000|1.000000|0.102530|0.019517|0.400000|1.500000|4.039360|2.912276|0.840921|1803.055000|1.000000|1.000000|
|prior_third|0.776285|1.000000|0.549687|1.000000|1.000000|0.104795|0.018277|0.400000|1.500000|4.162429|3.033626|0.857841|1802.785000|1.000000|1.000000|
|lq_050|0.786580|1.000000|0.570000|1.000000|1.000000|0.101552|0.020082|0.400000|1.500000|3.764508|2.785447|0.789716|1803.000000|1.000000|1.000000|
|flat_uniform|0.781597|1.000000|0.559375|1.000000|1.000000|0.100837|0.020171|0.350000|1.500000|4.077572|3.013991|0.844365|1803.145000|1.000000|1.000000|

### 全部 3≤M≤20（12 折）

簇数≤1 有 5 折。R_UU(100) 有效 12 折，Cluster Recall@100 有效 11 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.766096|0.860974|0.544936|0.894280|0.889394|0.206986|0.051225|1.983333|12.966667|5.863482|4.694577|0.856643|2043.951667|1.000000|0.983333|
|d_sym_k4|0.765538|0.867534|0.537853|0.900909|0.900000|0.206986|0.051225|1.983333|12.983333|5.150821|4.152059|0.759388|2043.931667|1.000000|1.000000|
|branch_lq|0.753774|0.838289|0.519384|0.856199|0.936364|0.206986|0.051225|1.983333|13.000000|5.874564|4.701998|0.865464|2044.226667|1.000000|1.000000|
|mix_quantile|0.758448|0.827797|0.532227|0.858346|0.863636|0.206986|0.051225|1.983333|12.983333|6.479356|4.605173|1.566640|2043.951667|1.000000|1.000000|
|reducible_lq|0.765337|0.866145|0.538751|0.896869|0.881818|0.206986|0.051225|1.983333|12.983333|5.793742|4.625838|0.869762|2043.925000|1.000000|1.000000|
|prior_third|0.763883|0.859464|0.537849|0.889356|0.868182|0.210062|0.051036|2.116667|12.966667|5.783715|4.592750|0.858041|2044.000000|1.000000|0.983333|
|lq_050|0.764267|0.868196|0.535784|0.900341|0.900000|0.205394|0.051335|1.983333|12.983333|5.196612|4.201828|0.761272|2043.928333|1.000000|1.000000|
|flat_uniform|0.761613|0.869863|0.532066|0.898826|0.900000|0.203953|0.051455|1.966667|12.983333|5.813269|4.635723|0.866807|2043.963333|1.000000|1.000000|

### 全部 1≤M≤20（16 折）

簇数≤1 有 9 折。R_UU(100) 有效 15 折，Cluster Recall@100 有效 12 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.774299|0.895731|0.557218|0.915424|0.898611|0.180872|0.043298|1.587500|10.100000|5.432997|4.281521|0.858581|1983.732500|1.000000|0.987500|
|d_sym_k4|0.768680|0.900650|0.541671|0.920727|0.908333|0.180872|0.043298|1.587500|10.112500|4.803701|3.820084|0.764681|1983.712500|1.000000|1.000000|
|branch_lq|0.751225|0.872467|0.510476|0.871626|0.941667|0.180872|0.043298|1.587500|10.125000|5.417287|4.251989|0.860810|1983.598750|1.000000|1.000000|
|mix_quantile|0.760551|0.870848|0.531905|0.886677|0.875000|0.180872|0.043298|1.587500|10.112500|6.049311|4.176864|1.553460|1983.820000|1.000000|1.000000|
|reducible_lq|0.769198|0.899609|0.543594|0.917495|0.891667|0.180872|0.043298|1.587500|10.112500|5.355146|4.197448|0.862552|1983.707500|1.000000|1.000000|
|prior_third|0.766984|0.894598|0.540809|0.911485|0.879167|0.183745|0.042846|1.687500|10.100000|5.378394|4.202969|0.857991|1983.696250|1.000000|0.987500|
|lq_050|0.769845|0.901147|0.544338|0.920273|0.908333|0.179434|0.043522|1.587500|10.112500|4.838586|3.847733|0.768383|1983.696250|1.000000|1.000000|
|flat_uniform|0.766609|0.902397|0.538893|0.919061|0.908333|0.178174|0.043634|1.562500|10.112500|5.379345|4.230290|0.861197|1983.758750|1.000000|1.000000|

### 全部 20<M≤60（54 折）

簇数≤1 有 4 折。R_UU(100) 有效 54 折，Cluster Recall@100 有效 53 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.840849|0.931739|0.709126|0.932226|0.990854|0.170577|0.046804|14.466667|32.962963|5.289675|4.161935|0.849979|1912.537778|0.996296|0.925926|
|d_sym_k4|0.842674|0.934770|0.712652|0.934835|0.991716|0.170577|0.046804|14.466667|32.903704|4.755992|3.757188|0.763568|1913.722593|0.996296|0.925926|
|branch_lq|0.843145|0.937072|0.713418|0.937216|0.994507|0.170577|0.046804|14.466667|32.903704|5.299126|4.164256|0.859583|1914.057407|0.996296|0.925926|
|mix_quantile|0.841522|0.935232|0.710571|0.934380|0.992052|0.170577|0.046804|14.466667|32.900000|6.014757|4.194514|1.545125|1913.869259|0.988889|0.925926|
|reducible_lq|0.842819|0.936914|0.712542|0.936916|0.992471|0.170577|0.046804|14.466667|32.911111|5.336053|4.173641|0.878406|1913.595185|0.996296|0.925926|
|prior_third|0.843852|0.937980|0.714092|0.938907|0.993753|0.174921|0.047464|14.562963|32.914815|5.307129|4.162210|0.859067|1913.410370|0.996296|0.925926|
|lq_050|0.842427|0.934428|0.712115|0.934779|0.990422|0.169236|0.046659|14.422222|32.911111|4.731520|3.729029|0.762144|1913.641481|0.996296|0.925926|
|flat_uniform|0.841340|0.932667|0.710740|0.932792|0.990722|0.166557|0.046228|14.403704|32.911111|5.298765|4.160017|0.857251|1913.924074|0.996296|0.925926|

### 全部 M>60（25 折）

簇数≤1 有 0 折。R_UU(100) 有效 25 折，Cluster Recall@100 有效 25 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.637343|0.635966|0.367859|0.625473|0.847687|0.350981|0.105741|19.672000|143.184000|7.319649|6.155613|0.825148|906.288000|1.000000|0.896000|
|d_sym_k4|0.637287|0.635364|0.367767|0.624009|0.854429|0.350981|0.105741|19.672000|143.216000|6.623297|5.594591|0.769780|906.056000|1.000000|0.904000|
|branch_lq|0.636702|0.634548|0.367315|0.625958|0.831720|0.350981|0.105741|19.672000|143.152000|7.309659|6.157797|0.829231|907.328000|1.000000|0.904000|
|mix_quantile|0.637123|0.635387|0.367880|0.626616|0.850389|0.350981|0.105741|19.672000|143.200000|7.942752|6.061742|1.537196|906.254400|1.000000|0.912000|
|reducible_lq|0.637400|0.635561|0.367980|0.624897|0.854215|0.350981|0.105741|19.672000|143.200000|7.328789|6.153165|0.855903|906.270400|1.000000|0.904000|
|prior_third|0.637511|0.635410|0.367935|0.627845|0.848730|0.353629|0.106231|19.704000|143.272000|7.357473|6.191082|0.840463|906.492800|1.000000|0.912000|
|lq_050|0.637259|0.635370|0.367820|0.623975|0.855330|0.350529|0.105792|19.672000|143.232000|6.568028|5.541845|0.761210|905.956800|1.000000|0.904000|
|flat_uniform|0.636716|0.635462|0.367659|0.622386|0.857030|0.348793|0.105723|19.648000|143.168000|7.376860|6.213114|0.836466|906.294400|1.000000|0.896000|

### A M≥3（63 折）

簇数≤1 有 3 折。R_UU(100) 有效 63 折，Cluster Recall@100 有效 62 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.777974|0.820327|0.588008|0.822667|0.915519|0.239594|0.067796|16.282540|72.990476|7.098881|5.920555|0.854655|1621.958730|1.000000|0.955556|
|d_sym_k4|0.778355|0.821421|0.587953|0.823555|0.919474|0.239594|0.067796|16.282540|73.003175|6.350269|5.330069|0.767708|1621.877460|1.000000|0.961905|
|branch_lq|0.776619|0.816195|0.585500|0.816166|0.917772|0.239594|0.067796|16.282540|72.971429|7.105603|5.928783|0.863154|1622.465397|1.000000|0.961905|
|mix_quantile|0.776413|0.813098|0.585623|0.815285|0.911680|0.239594|0.067796|16.282540|73.000000|7.813326|5.897105|1.589129|1621.925714|1.000000|0.965079|
|reducible_lq|0.778324|0.821693|0.588151|0.823288|0.916807|0.239594|0.067796|16.282540|72.996825|7.134448|5.927686|0.887474|1621.962540|1.000000|0.961905|
|prior_third|0.777982|0.820003|0.587677|0.823094|0.911889|0.243716|0.068582|16.307937|73.012698|7.113186|5.916860|0.865327|1622.161905|1.000000|0.961905|
|lq_050|0.778206|0.821995|0.587651|0.824348|0.919192|0.238239|0.067609|16.276190|73.009524|6.322085|5.297601|0.765332|1621.838095|1.000000|0.961905|
|flat_uniform|0.777159|0.821939|0.586474|0.823055|0.920595|0.235172|0.067241|16.253968|72.990476|7.116915|5.929701|0.863351|1621.911111|1.000000|0.958730|

### A M≥1（64 折）

簇数≤1 有 4 折。R_UU(100) 有效 64 折，Cluster Recall@100 有效 62 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.780506|0.823134|0.592336|0.825438|0.915519|0.238049|0.067091|16.040625|71.881250|7.095184|5.916330|0.855006|1627.662500|1.000000|0.956250|
|d_sym_k4|0.781046|0.824211|0.592653|0.826312|0.919474|0.238049|0.067091|16.040625|71.893750|6.348937|5.329599|0.767564|1627.582500|1.000000|0.962500|
|branch_lq|0.779259|0.819067|0.590063|0.819039|0.917772|0.238049|0.067091|16.040625|71.862500|7.100004|5.919484|0.863176|1628.161250|1.000000|0.962500|
|mix_quantile|0.779212|0.816018|0.590535|0.818171|0.911680|0.238049|0.067091|16.040625|71.890625|7.804307|5.886001|1.588873|1627.630000|1.000000|0.965625|
|reducible_lq|0.780928|0.824479|0.592653|0.826049|0.916807|0.238049|0.067091|16.040625|71.887500|7.129466|5.922027|0.887570|1627.666250|1.000000|0.962500|
|prior_third|0.780730|0.822815|0.592499|0.825858|0.911889|0.242178|0.067870|16.065625|71.903125|7.111470|5.914199|0.865532|1627.862500|1.000000|0.962500|
|lq_050|0.780882|0.824777|0.592316|0.827092|0.919192|0.236678|0.066904|16.034375|71.900000|6.317627|5.293556|0.765047|1627.543750|1.000000|0.962500|
|flat_uniform|0.779686|0.824721|0.590786|0.825820|0.920595|0.233625|0.066544|16.009375|71.881250|7.113831|5.926626|0.863375|1627.615625|1.000000|0.959375|

### A M=1–2（1 折）

簇数≤1 有 1 折。R_UU(100) 有效 1 折，Cluster Recall@100 有效 0 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.940000|1.000000|0.865000|1.000000|—|0.140729|0.022697|0.800000|2.000000|6.862286|5.650109|0.877126|1987.000000|1.000000|1.000000|
|d_sym_k4|0.950556|1.000000|0.888750|1.000000|—|0.140729|0.022697|0.800000|2.000000|6.265008|5.300004|0.758516|1987.000000|1.000000|1.000000|
|branch_lq|0.945556|1.000000|0.877500|1.000000|—|0.140729|0.022697|0.800000|2.000000|6.747254|5.333671|0.864540|1987.000000|1.000000|1.000000|
|mix_quantile|0.955556|1.000000|0.900000|1.000000|—|0.140729|0.022697|0.800000|2.000000|7.236079|5.186474|1.572794|1987.000000|1.000000|1.000000|
|reducible_lq|0.945000|1.000000|0.876250|1.000000|—|0.140729|0.022697|0.800000|2.000000|6.815602|5.565513|0.893611|1987.000000|1.000000|1.000000|
|prior_third|0.953889|1.000000|0.896250|1.000000|—|0.145308|0.023012|0.800000|2.000000|7.003388|5.746555|0.878450|1987.000000|1.000000|1.000000|
|lq_050|0.949444|1.000000|0.886250|1.000000|—|0.138337|0.022513|0.800000|2.000000|6.036743|5.038711|0.747103|1987.000000|1.000000|1.000000|
|flat_uniform|0.938889|1.000000|0.862500|1.000000|—|0.136163|0.022605|0.600000|2.000000|6.919578|5.732859|0.864887|1987.000000|1.000000|1.000000|

### A 3≤M≤20（8 折）

簇数≤1 有 3 折。R_UU(100) 有效 8 折，Cluster Recall@100 有效 7 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.737222|0.801076|0.488681|0.857045|0.826190|0.237021|0.057726|2.125000|13.200000|7.071088|5.858796|0.849882|1933.145000|1.000000|0.975000|
|d_sym_k4|0.736743|0.808993|0.482980|0.863864|0.842857|0.237021|0.057726|2.125000|13.225000|6.204308|5.193274|0.751595|1932.990000|1.000000|1.000000|
|branch_lq|0.724524|0.767049|0.464157|0.799924|0.900000|0.237021|0.057726|2.125000|13.250000|7.101832|5.895556|0.864691|1932.925000|1.000000|1.000000|
|mix_quantile|0.725802|0.747465|0.474022|0.796894|0.785714|0.237021|0.057726|2.125000|13.225000|7.741561|5.789602|1.616515|1932.990000|1.000000|1.000000|
|reducible_lq|0.736470|0.806910|0.484575|0.857803|0.814286|0.237021|0.057726|2.125000|13.225000|7.068430|5.848271|0.890990|1932.990000|1.000000|1.000000|
|prior_third|0.733603|0.794965|0.481946|0.843409|0.792857|0.240762|0.058068|2.250000|13.200000|7.023784|5.777409|0.874456|1933.145000|1.000000|0.975000|
|lq_050|0.735409|0.811910|0.480633|0.866136|0.842857|0.234822|0.057572|2.125000|13.225000|6.261766|5.271083|0.759205|1932.990000|1.000000|1.000000|
|flat_uniform|0.731903|0.814410|0.475672|0.863864|0.842857|0.232848|0.057722|2.100000|13.225000|7.022098|5.784056|0.864319|1932.990000|1.000000|1.000000|

### A 1≤M≤20（9 折）

簇数≤1 有 4 折。R_UU(100) 有效 9 折，Cluster Recall@100 有效 7 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.759753|0.823179|0.530494|0.872929|0.826190|0.226322|0.053833|1.977778|11.955556|7.047888|5.835608|0.852909|1939.128889|1.000000|0.977778|
|d_sym_k4|0.760500|0.830216|0.528066|0.878990|0.842857|0.226322|0.053833|1.977778|11.977778|6.211052|5.205133|0.752364|1938.991111|1.000000|1.000000|
|branch_lq|0.749083|0.792932|0.510084|0.822155|0.900000|0.226322|0.053833|1.977778|12.000000|7.062434|5.833125|0.864674|1938.933333|1.000000|1.000000|
|mix_quantile|0.751330|0.775525|0.521353|0.819461|0.785714|0.226322|0.053833|1.977778|11.977778|7.685396|5.722587|1.611657|1938.991111|1.000000|1.000000|
|reducible_lq|0.759640|0.828364|0.528094|0.873603|0.814286|0.226322|0.053833|1.977778|11.977778|7.040338|5.816853|0.891281|1938.991111|1.000000|1.000000|
|prior_third|0.758079|0.817747|0.527980|0.860808|0.792857|0.230156|0.054173|2.088889|11.955556|7.021518|5.773981|0.874900|1939.128889|1.000000|0.977778|
|lq_050|0.759190|0.832809|0.525702|0.881010|0.842857|0.224101|0.053677|1.977778|11.977778|6.236764|5.245264|0.757861|1938.991111|1.000000|1.000000|
|flat_uniform|0.754901|0.835031|0.518653|0.878990|0.842857|0.222106|0.053820|1.933333|11.977778|7.010707|5.778368|0.864382|1938.991111|1.000000|1.000000|

### A 20<M≤60（30 折）

簇数≤1 有 0 折。R_UU(100) 有效 30 折，Cluster Recall@100 有效 30 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.906035|0.979095|0.797954|0.977828|0.992889|0.147458|0.038860|17.233333|30.440000|6.922318|5.741144|0.880516|2135.368000|1.000000|1.000000|
|d_sym_k4|0.907008|0.979782|0.799435|0.979094|0.991556|0.147458|0.038860|17.233333|30.433333|6.161669|5.146113|0.770278|2135.432000|1.000000|1.000000|
|branch_lq|0.907109|0.980673|0.799680|0.979005|0.993630|0.147458|0.038860|17.233333|30.413333|6.936562|5.746798|0.891014|2135.624000|1.000000|1.000000|
|mix_quantile|0.905985|0.978693|0.796836|0.977413|0.992148|0.147458|0.038860|17.233333|30.440000|7.724609|5.788575|1.625103|2135.368000|1.000000|1.000000|
|reducible_lq|0.906921|0.980745|0.799247|0.979409|0.992889|0.147458|0.038860|17.233333|30.433333|6.990102|5.760964|0.912846|2135.432000|1.000000|1.000000|
|prior_third|0.906875|0.980507|0.798991|0.980383|0.992296|0.152909|0.040012|17.226667|30.413333|6.933454|5.725529|0.883613|2135.624000|1.000000|1.000000|
|lq_050|0.907075|0.980205|0.799380|0.980181|0.990222|0.145576|0.038466|17.220000|30.433333|6.133219|5.101136|0.770400|2135.432000|1.000000|1.000000|
|flat_uniform|0.906263|0.979344|0.798366|0.979397|0.991704|0.141108|0.037712|17.200000|30.446667|6.925578|5.732363|0.885497|2135.304000|1.000000|1.000000|

### A M>60（25 折）

簇数≤1 有 0 折。R_UU(100) 有效 25 折，Cluster Recall@100 有效 25 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.637343|0.635966|0.367859|0.625473|0.847687|0.350981|0.105741|19.672000|143.184000|7.319649|6.155613|0.825148|906.288000|1.000000|0.896000|
|d_sym_k4|0.637287|0.635364|0.367767|0.624009|0.854429|0.350981|0.105741|19.672000|143.216000|6.623297|5.594591|0.769780|906.056000|1.000000|0.904000|
|branch_lq|0.636702|0.634548|0.367315|0.625958|0.831720|0.350981|0.105741|19.672000|143.152000|7.309659|6.157797|0.829231|907.328000|1.000000|0.904000|
|mix_quantile|0.637123|0.635387|0.367880|0.626616|0.850389|0.350981|0.105741|19.672000|143.200000|7.942752|6.061742|1.537196|906.254400|1.000000|0.912000|
|reducible_lq|0.637400|0.635561|0.367980|0.624897|0.854215|0.350981|0.105741|19.672000|143.200000|7.328789|6.153165|0.855903|906.270400|1.000000|0.904000|
|prior_third|0.637511|0.635410|0.367935|0.627845|0.848730|0.353629|0.106231|19.704000|143.272000|7.357473|6.191082|0.840463|906.492800|1.000000|0.912000|
|lq_050|0.637259|0.635370|0.367820|0.623975|0.855330|0.350529|0.105792|19.672000|143.232000|6.568028|5.541845|0.761210|905.956800|1.000000|0.904000|
|flat_uniform|0.636716|0.635462|0.367659|0.622386|0.857030|0.348793|0.105723|19.648000|143.168000|7.376860|6.213114|0.836466|906.294400|1.000000|0.896000|

### B M≥3（28 折）

簇数≤1 有 6 折。R_UU(100) 有效 28 折，Cluster Recall@100 有效 27 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.768577|0.888005|0.606571|0.888583|0.989947|0.191967|0.054090|9.678571|32.742857|3.277357|2.213384|0.820145|1724.223571|0.992857|0.857143|
|d_sym_k4|0.770952|0.893664|0.610378|0.893152|0.993122|0.191967|0.054090|9.678571|32.635714|3.005318|2.027975|0.758008|1726.475714|0.992857|0.857143|
|branch_lq|0.770203|0.896599|0.609054|0.896947|0.996296|0.191967|0.054090|9.678571|32.657143|3.276287|2.204480|0.826968|1727.060714|0.992857|0.857143|
|mix_quantile|0.769914|0.896272|0.609295|0.894969|0.993122|0.191967|0.054090|9.678571|32.621429|3.888515|2.206849|1.448257|1726.835714|0.978571|0.857143|
|reducible_lq|0.771318|0.896766|0.610296|0.896829|0.993122|0.191967|0.054090|9.678571|32.650000|3.265046|2.188270|0.834206|1726.227143|0.992857|0.857143|
|prior_third|0.773555|0.899626|0.613924|0.900517|0.996296|0.194754|0.053950|9.892857|32.678571|3.278417|2.210258|0.827930|1725.652857|0.992857|0.857143|
|lq_050|0.770241|0.892001|0.609184|0.890987|0.992063|0.191343|0.054322|9.607143|32.650000|2.991811|2.020956|0.753765|1726.317857|0.992857|0.857143|
|flat_uniform|0.768878|0.889528|0.607443|0.887995|0.991005|0.190910|0.054308|9.592857|32.635714|3.283872|2.215224|0.829063|1727.015000|0.992857|0.857143|

### B M≥1（31 折）

簇数≤1 有 9 折。R_UU(100) 有效 30 折，Cluster Recall@100 有效 28 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.766961|0.898843|0.596621|0.896011|0.990306|0.182080|0.050641|8.767742|29.703226|3.273222|2.209486|0.824017|1725.921290|0.993548|0.870968|
|d_sym_k4|0.766081|0.903954|0.594010|0.900275|0.993367|0.182080|0.050641|8.767742|29.606452|2.997847|2.025159|0.760901|1727.952903|0.993548|0.870968|
|branch_lq|0.761111|0.903380|0.584226|0.897150|0.996429|0.182080|0.050641|8.767742|29.625806|3.263568|2.193536|0.828322|1728.308387|0.993548|0.870968|
|mix_quantile|0.763531|0.906310|0.589807|0.901971|0.993367|0.182080|0.050641|8.767742|29.593548|3.892872|2.199131|1.452712|1728.325806|0.980645|0.870968|
|reducible_lq|0.766936|0.906757|0.594985|0.903707|0.993367|0.182080|0.050641|8.767742|29.619355|3.250423|2.172747|0.833156|1727.728387|0.993548|0.870968|
|prior_third|0.768090|0.909339|0.596528|0.907149|0.996429|0.184741|0.050345|8.961290|29.645161|3.272323|2.202425|0.830160|1727.174839|0.993548|0.870968|
|lq_050|0.766568|0.902453|0.595191|0.898255|0.992347|0.181467|0.050930|8.703226|29.619355|2.993291|2.022253|0.758618|1727.803226|0.993548|0.870968|
|flat_uniform|0.765035|0.900219|0.593013|0.895462|0.991327|0.181054|0.050926|8.690323|29.606452|3.269004|2.204819|0.829882|1728.451613|0.993548|0.870968|

### B M=1–2（3 折）

簇数≤1 有 3 折。R_UU(100) 有效 2 折，Cluster Recall@100 有效 1 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.751875|1.000000|0.503750|1.000000|1.000000|0.089797|0.018456|0.266667|1.333333|3.234629|2.173103|0.860152|1741.766667|1.000000|1.000000|
|d_sym_k4|0.720625|1.000000|0.441250|1.000000|1.000000|0.089797|0.018456|0.266667|1.333333|2.928119|1.998877|0.787910|1741.740000|1.000000|1.000000|
|branch_lq|0.676250|0.966667|0.352500|0.900000|1.000000|0.089797|0.018456|0.266667|1.333333|3.144857|2.091394|0.840952|1739.953333|1.000000|1.000000|
|mix_quantile|0.703958|1.000000|0.407917|1.000000|1.000000|0.089797|0.018456|0.266667|1.333333|3.933541|2.127090|1.494293|1742.233333|1.000000|1.000000|
|reducible_lq|0.726042|1.000000|0.452083|1.000000|1.000000|0.089797|0.018456|0.266667|1.333333|3.113946|2.027864|0.823357|1741.740000|1.000000|1.000000|
|prior_third|0.717083|1.000000|0.434167|1.000000|1.000000|0.091291|0.016698|0.266667|1.333333|3.215442|2.129316|0.850972|1741.380000|1.000000|1.000000|
|lq_050|0.732292|1.000000|0.464583|1.000000|1.000000|0.089291|0.019272|0.266667|1.333333|3.007096|2.034360|0.803920|1741.666667|1.000000|1.000000|
|flat_uniform|0.729167|1.000000|0.458333|1.000000|1.000000|0.089062|0.019359|0.266667|1.333333|3.130236|2.107702|0.837525|1741.860000|1.000000|1.000000|

### B 3≤M≤20（4 折）

簇数≤1 有 2 折。R_UU(100) 有效 4 折，Cluster Recall@100 有效 4 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.823844|0.980769|0.657448|0.968750|1.000000|0.146915|0.038225|1.700000|12.500000|3.448270|2.366140|0.870165|2265.565000|1.000000|1.000000|
|d_sym_k4|0.823127|0.984615|0.647600|0.975000|1.000000|0.146915|0.038225|1.700000|12.500000|3.043848|2.069629|0.774973|2265.815000|1.000000|1.000000|
|branch_lq|0.812275|0.980769|0.629839|0.968750|1.000000|0.146915|0.038225|1.700000|12.500000|3.420028|2.314881|0.867012|2266.830000|1.000000|1.000000|
|mix_quantile|0.823741|0.988462|0.648636|0.981250|1.000000|0.146915|0.038225|1.700000|12.500000|3.954948|2.236315|1.466891|2265.875000|1.000000|1.000000|
|reducible_lq|0.823071|0.984615|0.647103|0.975000|1.000000|0.146915|0.038225|1.700000|12.500000|3.244365|2.180974|0.827307|2265.795000|1.000000|1.000000|
|prior_third|0.824443|0.988462|0.649656|0.981250|1.000000|0.148660|0.036971|1.850000|12.500000|3.303578|2.223432|0.825210|2265.710000|1.000000|1.000000|
|lq_050|0.821985|0.980769|0.646085|0.968750|1.000000|0.146538|0.038861|1.700000|12.500000|3.066304|2.063318|0.765406|2265.805000|1.000000|1.000000|
|flat_uniform|0.821033|0.980769|0.644854|0.968750|1.000000|0.146161|0.038923|1.700000|12.500000|3.395611|2.339056|0.871785|2265.910000|1.000000|1.000000|

### B 1≤M≤20（7 折）

簇数≤1 有 5 折。R_UU(100) 有效 6 折，Cluster Recall@100 有效 5 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.793000|0.989011|0.591577|0.979167|1.000000|0.122436|0.029753|1.085714|7.714286|3.356709|2.283410|0.865874|2041.080000|1.000000|1.000000|
|d_sym_k4|0.779198|0.991209|0.559164|0.983333|1.000000|0.122436|0.029753|1.085714|7.714286|2.994250|2.039307|0.780518|2041.211429|1.000000|1.000000|
|branch_lq|0.753979|0.974725|0.510979|0.945833|1.000000|0.122436|0.029753|1.085714|7.714286|3.302098|2.219101|0.855843|2041.025714|1.000000|1.000000|
|mix_quantile|0.772406|0.993407|0.545471|0.987500|1.000000|0.122436|0.029753|1.085714|7.714286|3.945773|2.189504|1.478634|2041.457143|1.000000|1.000000|
|reducible_lq|0.781487|0.991209|0.563523|0.983333|1.000000|0.122436|0.029753|1.085714|7.714286|3.188471|2.115355|0.825614|2041.200000|1.000000|1.000000|
|prior_third|0.778432|0.993407|0.557303|0.987500|1.000000|0.124073|0.028283|1.171429|7.714286|3.265806|2.183096|0.836251|2040.997143|1.000000|1.000000|
|lq_050|0.783545|0.989011|0.568298|0.979167|1.000000|0.122004|0.030465|1.085714|7.714286|3.040929|2.050907|0.781912|2041.174286|1.000000|1.000000|
|flat_uniform|0.781662|0.989011|0.564917|0.979167|1.000000|0.121690|0.030538|1.085714|7.714286|3.281879|2.239905|0.857102|2041.317143|1.000000|1.000000|

### B 20<M≤60（24 折）

簇数≤1 有 4 折。R_UU(100) 有效 24 折，Cluster Recall@100 有效 23 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.759366|0.872545|0.598092|0.875222|0.988199|0.199476|0.056734|11.008333|36.116667|3.248871|2.187925|0.811809|1634.000000|0.991667|0.833333|
|d_sym_k4|0.762256|0.878505|0.604174|0.879510|0.991925|0.199476|0.056734|11.008333|35.991667|2.998897|2.021033|0.755180|1636.585833|0.991667|0.833333|
|branch_lq|0.763191|0.882571|0.605590|0.884979|0.995652|0.199476|0.056734|11.008333|36.016667|3.252330|2.186079|0.820295|1637.099167|0.991667|0.833333|
|mix_quantile|0.760943|0.880907|0.602739|0.880588|0.991925|0.199476|0.056734|11.008333|35.975000|3.877443|2.201938|1.445152|1636.995833|0.975000|0.833333|
|reducible_lq|0.762692|0.882125|0.604161|0.883800|0.991925|0.199476|0.056734|11.008333|36.008333|3.268493|2.189486|0.835356|1636.299167|0.991667|0.833333|
|prior_third|0.765073|0.884820|0.607968|0.887061|0.995652|0.202436|0.056780|11.233333|36.041667|3.274224|2.208062|0.828384|1635.643333|0.991667|0.833333|
|lq_050|0.761617|0.877207|0.603034|0.878027|0.990683|0.198811|0.056899|10.925000|36.008333|2.979396|2.013895|0.751824|1636.403333|0.991667|0.833333|
|flat_uniform|0.760186|0.874321|0.601207|0.874535|0.989441|0.198368|0.056872|10.908333|35.991667|3.265249|2.194585|0.821943|1637.199167|0.991667|0.833333|

### B仅确认 M≥3（22 折）

簇数≤1 有 6 折。R_UU(100) 有效 22 折，Cluster Recall@100 有效 21 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.770808|0.878698|0.623962|0.880710|0.987075|0.183989|0.050833|10.300000|31.536364|3.242036|2.187211|0.811624|1629.628182|0.990909|0.818182|
|d_sym_k4|0.769983|0.878061|0.624485|0.878795|0.991156|0.183989|0.050833|10.300000|31.400000|2.987469|2.008957|0.752045|1632.474545|0.990909|0.818182|
|branch_lq|0.769659|0.880860|0.623397|0.882630|0.995238|0.183989|0.050833|10.300000|31.427273|3.242759|2.182563|0.819926|1633.132727|0.990909|0.818182|
|mix_quantile|0.769154|0.879301|0.624034|0.880772|0.991156|0.183989|0.050833|10.300000|31.381818|3.860932|2.191677|1.442276|1633.091818|0.972727|0.818182|
|reducible_lq|0.770012|0.879627|0.623774|0.880931|0.991156|0.183989|0.050833|10.300000|31.418182|3.232543|2.166045|0.826135|1632.176364|0.990909|0.818182|
|prior_third|0.772684|0.883338|0.627750|0.885334|0.995238|0.186538|0.050667|10.527273|31.454545|3.240643|2.183920|0.817990|1631.572727|0.990909|0.818182|
|lq_050|0.769240|0.876644|0.623155|0.877177|0.989796|0.183571|0.051129|10.181818|31.418182|2.966146|2.004369|0.748062|1632.275455|0.990909|0.818182|
|flat_uniform|0.768168|0.873716|0.621957|0.874214|0.988435|0.183134|0.051091|10.181818|31.400000|3.247439|2.187945|0.819761|1633.124545|0.990909|0.818182|

### B仅确认 M≥1（24 折）

簇数≤1 有 8 折。R_UU(100) 有效 24 折，Cluster Recall@100 有效 22 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.764933|0.888807|0.605351|0.890651|0.987662|0.175794|0.048068|9.441667|29.033333|3.224580|2.173855|0.810605|1638.445833|0.991667|0.833333|
|d_sym_k4|0.760219|0.888222|0.597913|0.888896|0.991558|0.175794|0.048068|9.441667|28.908333|2.980511|2.006007|0.755179|1641.051667|0.991667|0.833333|
|branch_lq|0.752709|0.886622|0.582489|0.884077|0.995455|0.175794|0.048068|9.441667|28.933333|3.219545|2.165426|0.817388|1641.671667|0.991667|0.833333|
|mix_quantile|0.757220|0.889359|0.593021|0.890708|0.991558|0.175794|0.048068|9.441667|28.891667|3.851196|2.177626|1.441861|1641.678333|0.975000|0.833333|
|reducible_lq|0.760766|0.889658|0.598304|0.890853|0.991558|0.175794|0.048068|9.441667|28.925000|3.218189|2.151914|0.824802|1640.778333|0.991667|0.833333|
|prior_third|0.763033|0.893060|0.601583|0.894890|0.995455|0.178293|0.047776|9.650000|28.958333|3.227768|2.172930|0.818125|1640.180833|0.991667|0.833333|
|lq_050|0.760632|0.886924|0.598881|0.887412|0.990260|0.175351|0.048406|9.333333|28.925000|2.972072|2.007806|0.753497|1640.860000|0.991667|0.833333|
|flat_uniform|0.759206|0.884240|0.596898|0.884696|0.988961|0.174929|0.048375|9.333333|28.908333|3.233520|2.178558|0.820018|1641.660833|0.991667|0.833333|

### B仅确认 M=1–2（2 折）

簇数≤1 有 2 折。R_UU(100) 有效 2 折，Cluster Recall@100 有效 1 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.700312|1.000000|0.400625|1.000000|1.000000|0.085651|0.017651|0.000000|1.500000|3.032568|2.026937|0.799397|1735.440000|1.000000|1.000000|
|d_sym_k4|0.652813|1.000000|0.305625|1.000000|1.000000|0.085651|0.017651|0.000000|1.500000|2.903971|1.973560|0.789657|1735.400000|1.000000|1.000000|
|branch_lq|0.566250|0.950000|0.132500|0.900000|1.000000|0.085651|0.017651|0.000000|1.500000|2.964186|1.976929|0.789475|1735.600000|1.000000|1.000000|
|mix_quantile|0.625938|1.000000|0.251875|1.000000|1.000000|0.085651|0.017651|0.000000|1.500000|3.744103|2.023076|1.437296|1736.130000|1.000000|1.000000|
|reducible_lq|0.659062|1.000000|0.318125|1.000000|1.000000|0.085651|0.017651|0.000000|1.500000|3.060299|1.996466|0.810136|1735.400000|1.000000|1.000000|
|prior_third|0.656875|1.000000|0.313750|1.000000|1.000000|0.087605|0.015986|0.000000|1.500000|3.086141|2.052046|0.819611|1734.870000|1.000000|1.000000|
|lq_050|0.665937|1.000000|0.331875|1.000000|1.000000|0.084926|0.018455|0.000000|1.500000|3.037254|2.045606|0.813283|1735.290000|1.000000|1.000000|
|flat_uniform|0.660625|1.000000|0.321250|1.000000|1.000000|0.084675|0.018499|0.000000|1.500000|3.080415|2.075299|0.822839|1735.560000|1.000000|1.000000|

### B仅确认 3≤M≤20（3 折）

簇数≤1 有 2 折。R_UU(100) 有效 3 折，Cluster Recall@100 有效 3 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.848266|1.000000|0.696533|1.000000|1.000000|0.143505|0.036283|1.800000|12.333333|3.401746|2.343667|0.863937|2189.813333|1.000000|1.000000|
|d_sym_k4|0.841445|1.000000|0.682890|1.000000|1.000000|0.143505|0.036283|1.800000|12.333333|3.004822|2.048281|0.762732|2190.120000|1.000000|1.000000|
|branch_lq|0.830694|1.000000|0.661388|1.000000|1.000000|0.143505|0.036283|1.800000|12.333333|3.426547|2.341367|0.878048|2191.293333|1.000000|1.000000|
|mix_quantile|0.840052|1.000000|0.680105|1.000000|1.000000|0.143505|0.036283|1.800000|12.333333|4.019148|2.284275|1.493463|2190.133333|1.000000|1.000000|
|reducible_lq|0.840377|1.000000|0.680753|1.000000|1.000000|0.143505|0.036283|1.800000|12.333333|3.268456|2.179747|0.824548|2190.093333|1.000000|1.000000|
|prior_third|0.842719|1.000000|0.685439|1.000000|1.000000|0.145246|0.034953|1.933333|12.333333|3.288103|2.195277|0.810847|2189.980000|1.000000|1.000000|
|lq_050|0.840114|1.000000|0.680228|1.000000|1.000000|0.143166|0.037013|1.800000|12.333333|3.050283|2.062414|0.766544|2190.106667|1.000000|1.000000|
|flat_uniform|0.839294|1.000000|0.678587|1.000000|1.000000|0.142785|0.037047|1.800000|12.333333|3.317248|2.272525|0.845667|2190.106667|1.000000|1.000000|

### B仅确认 1≤M≤20（5 折）

簇数≤1 有 4 折。R_UU(100) 有效 5 折，Cluster Recall@100 有效 4 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.789085|1.000000|0.578170|1.000000|1.000000|0.120363|0.028830|1.080000|8.000000|3.254075|2.216975|0.838121|2008.064000|1.000000|1.000000|
|d_sym_k4|0.765992|1.000000|0.531984|1.000000|1.000000|0.120363|0.028830|1.080000|8.000000|2.964482|2.018393|0.773502|2008.232000|1.000000|1.000000|
|branch_lq|0.724916|0.980000|0.449833|0.960000|1.000000|0.120363|0.028830|1.080000|8.000000|3.241602|2.195592|0.842619|2009.016000|1.000000|1.000000|
|mix_quantile|0.754406|1.000000|0.508813|1.000000|1.000000|0.120363|0.028830|1.080000|8.000000|3.909130|2.179795|1.470996|2008.532000|1.000000|1.000000|
|reducible_lq|0.767851|1.000000|0.535702|1.000000|1.000000|0.120363|0.028830|1.080000|8.000000|3.185194|2.106435|0.818783|2008.216000|1.000000|1.000000|
|prior_third|0.768382|1.000000|0.536763|1.000000|1.000000|0.122190|0.027366|1.160000|8.000000|3.207318|2.137984|0.814352|2007.936000|1.000000|1.000000|
|lq_050|0.770443|1.000000|0.540887|1.000000|1.000000|0.119870|0.029590|1.080000|8.000000|3.045071|2.055691|0.785240|2008.180000|1.000000|1.000000|
|flat_uniform|0.767826|1.000000|0.535652|1.000000|1.000000|0.119541|0.029628|1.080000|8.000000|3.222515|2.193635|0.836536|2008.288000|1.000000|1.000000|

### B仅确认 20<M≤60（19 折）

簇数≤1 有 4 折。R_UU(100) 有效 19 折，Cluster Recall@100 有效 18 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.758577|0.859545|0.612503|0.861875|0.984921|0.190381|0.053131|11.642105|34.568421|3.216818|2.162508|0.803364|1541.177895|0.989474|0.789474|
|d_sym_k4|0.758700|0.858807|0.615263|0.859658|0.989683|0.190381|0.053131|11.642105|34.410526|2.984729|2.002748|0.750358|1544.425263|0.989474|0.789474|
|branch_lq|0.760022|0.862048|0.617399|0.864098|0.994444|0.190381|0.053131|11.642105|34.442105|3.213740|2.157488|0.810749|1545.002105|0.989474|0.789474|
|mix_quantile|0.757960|0.860243|0.615180|0.861946|0.989683|0.190381|0.053131|11.642105|34.389474|3.835951|2.177056|1.434194|1545.137895|0.968421|0.789474|
|reducible_lq|0.758901|0.860621|0.614778|0.862130|0.989683|0.190381|0.053131|11.642105|34.431579|3.226872|2.163882|0.826386|1544.084211|0.989474|0.789474|
|prior_third|0.761625|0.864918|0.618641|0.867229|0.994444|0.193058|0.053148|11.884211|34.473684|3.233150|2.182127|0.819118|1543.403158|0.989474|0.789474|
|lq_050|0.758050|0.857167|0.614143|0.857784|0.988095|0.189951|0.053358|11.505263|34.431579|2.952861|1.995204|0.745144|1544.196842|0.989474|0.789474|
|flat_uniform|0.756937|0.853777|0.613015|0.854353|0.986508|0.189505|0.053309|11.505263|34.410526|3.236417|2.174591|0.815671|1545.180000|0.989474|0.789474|

### B-Covered（24 折）

簇数≤1 有 3 折。R_UU(100) 有效 24 折，Cluster Recall@100 有效 23 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.827082|0.964505|0.665449|0.963880|0.988199|0.166044|0.046678|10.858333|33.216667|3.275355|2.212861|0.820229|1796.862500|1.000000|1.000000|
|d_sym_k4|0.834477|0.976806|0.674398|0.975677|0.991925|0.166044|0.046678|10.858333|33.216667|2.999750|2.023243|0.755659|1796.970000|1.000000|1.000000|
|branch_lq|0.833705|0.980766|0.672442|0.980619|0.995652|0.166044|0.046678|10.858333|33.250000|3.272758|2.203660|0.828512|1797.365833|1.000000|1.000000|
|mix_quantile|0.834148|0.980469|0.673761|0.978601|0.991925|0.166044|0.046678|10.858333|33.216667|3.889686|2.205892|1.450899|1796.967500|1.000000|1.000000|
|reducible_lq|0.834570|0.979681|0.674292|0.978898|0.991925|0.166044|0.046678|10.858333|33.225000|3.266165|2.190337|0.836230|1796.925833|1.000000|1.000000|
|prior_third|0.836569|0.982750|0.678037|0.982887|0.995652|0.170019|0.046848|11.050000|33.233333|3.270496|2.207878|0.827736|1797.070000|1.000000|1.000000|
|lq_050|0.833742|0.975913|0.673091|0.974302|0.990683|0.164759|0.046696|10.816667|33.225000|2.975112|2.011808|0.750121|1796.955000|1.000000|1.000000|
|flat_uniform|0.832591|0.974196|0.671372|0.972193|0.989441|0.164244|0.046681|10.783333|33.225000|3.284071|2.215313|0.829710|1796.870833|1.000000|1.000000|

### B-Mismatched（4 折）

簇数≤1 有 3 折。R_UU(100) 有效 4 折，Cluster Recall@100 有效 4 折。

|臂|AURC|R(100)|AURC@100|R_UU(100)|Cluster Recall@100|NLL|Brier|Top20|命中|墙钟 s|适配 s|选例 s|等效仿真 s|Q50 达成率|Q90 达成率|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|greedy_sym|0.417547|0.429005|0.253303|0.436802|1.000000|0.347507|0.098560|2.600000|29.900000|3.289369|2.216523|0.819643|1288.390000|0.950000|0.000000|
|d_sym_k4|0.389801|0.394809|0.226254|0.398002|1.000000|0.347507|0.098560|2.600000|29.150000|3.038725|2.056367|0.772097|1303.510000|0.950000|0.000000|
|branch_lq|0.389193|0.391603|0.228728|0.394910|1.000000|0.347507|0.098560|2.600000|29.100000|3.297460|2.209398|0.817709|1305.230000|0.950000|0.000000|
|mix_quantile|0.384510|0.391090|0.222504|0.393175|1.000000|0.347507|0.098560|2.600000|29.050000|3.881490|2.212596|1.432405|1306.045000|0.850000|0.000000|
|reducible_lq|0.391801|0.399277|0.226317|0.404412|1.000000|0.347507|0.098560|2.600000|29.200000|3.258331|2.175870|0.822059|1302.035000|0.950000|0.000000|
|prior_third|0.395470|0.400879|0.229244|0.406297|1.000000|0.343163|0.096562|2.950000|29.350000|3.325945|2.224540|0.829094|1297.150000|0.950000|0.000000|
|lq_050|0.389232|0.388533|0.225747|0.391101|1.000000|0.350853|0.100079|2.350000|29.200000|3.092005|2.075842|0.775628|1302.495000|0.950000|0.000000|
|flat_uniform|0.386606|0.381520|0.223865|0.382805|1.000000|0.350905|0.100072|2.450000|29.100000|3.282675|2.214689|0.825179|1307.880000|0.950000|0.000000|

## 逐折分母

M=0 时各臂命中均为 0，召回未定义。M=1–2 仅用于敏感性与分层。

|组别|场景/留出 ADS/方向|源数|M|支撑外|簇数|
|---|---|---|---|---|---|
|A|car_following_braking_onset/history_idm_mobil/0|7|24|10|4|
|A|car_following_braking_onset/history_idm_mobil/1|7|25|14|5|
|A|car_following_braking_onset/history_fvdm_lane/0|7|32|16|5|
|A|car_following_braking_onset/history_fvdm_lane/1|7|32|20|6|
|A|car_following_braking_onset/history_linear_mpc/0|7|24|10|4|
|A|car_following_braking_onset/history_linear_mpc/1|7|25|14|5|
|A|car_following_braking_onset/history_nonlinear_trajectory/0|7|24|10|4|
|A|car_following_braking_onset/history_nonlinear_trajectory/1|7|25|14|5|
|A|car_following_braking_onset/history_uct/0|7|32|14|6|
|A|car_following_braking_onset/history_uct/1|7|30|19|5|
|A|car_following_braking_onset/history_beam/0|7|24|10|4|
|A|car_following_braking_onset/history_beam/1|7|25|14|5|
|A|car_following_braking_onset/history_ppo/0|7|28|11|4|
|A|car_following_braking_onset/history_ppo/1|7|26|15|5|
|A|car_following_braking_onset/history_dqn_native/0|7|28|11|4|
|A|car_following_braking_onset/history_dqn_native/1|7|26|15|5|
|A|cut_in_onset/history_idm_mobil/0|7|48|32|8|
|A|cut_in_onset/history_idm_mobil/1|7|54|26|11|
|A|cut_in_onset/history_fvdm_lane/0|7|66|40|14|
|A|cut_in_onset/history_fvdm_lane/1|7|58|27|12|
|A|cut_in_onset/history_linear_mpc/0|7|28|18|5|
|A|cut_in_onset/history_linear_mpc/1|7|22|13|4|
|A|cut_in_onset/history_nonlinear_trajectory/0|7|31|20|6|
|A|cut_in_onset/history_nonlinear_trajectory/1|7|27|15|5|
|A|cut_in_onset/history_uct/0|7|23|16|2|
|A|cut_in_onset/history_uct/1|7|21|12|6|
|A|cut_in_onset/history_beam/0|7|31|22|4|
|A|cut_in_onset/history_beam/1|7|34|19|7|
|A|cut_in_onset/history_ppo/0|7|191|100|35|
|A|cut_in_onset/history_ppo/1|7|193|94|23|
|A|cut_in_onset/history_dqn_native/0|7|242|136|29|
|A|cut_in_onset/history_dqn_native/1|7|240|125|29|
|A|cut_out_rear_gap/history_idm_mobil/0|7|2|2|0|
|A|cut_out_rear_gap/history_idm_mobil/1|7|6|4|1|
|A|cut_out_rear_gap/history_fvdm_lane/0|7|16|8|3|
|A|cut_out_rear_gap/history_fvdm_lane/1|7|20|11|3|
|A|cut_out_rear_gap/history_linear_mpc/0|7|18|11|4|
|A|cut_out_rear_gap/history_linear_mpc/1|7|28|17|5|
|A|cut_out_rear_gap/history_nonlinear_trajectory/0|7|36|22|6|
|A|cut_out_rear_gap/history_nonlinear_trajectory/1|7|43|33|9|
|A|cut_out_rear_gap/history_uct/0|7|20|12|3|
|A|cut_out_rear_gap/history_uct/1|7|15|5|4|
|A|cut_out_rear_gap/history_beam/0|7|5|3|1|
|A|cut_out_rear_gap/history_beam/1|7|6|5|0|
|A|cut_out_rear_gap/history_ppo/0|7|200|132|25|
|A|cut_out_rear_gap/history_ppo/1|7|181|108|28|
|A|cut_out_rear_gap/history_dqn_native/0|7|180|102|21|
|A|cut_out_rear_gap/history_dqn_native/1|7|186|116|24|
|A|side_encroachment/history_idm_mobil/0|7|134|73|24|
|A|side_encroachment/history_idm_mobil/1|7|143|63|24|
|A|side_encroachment/history_fvdm_lane/0|7|136|73|24|
|A|side_encroachment/history_fvdm_lane/1|7|146|64|28|
|A|side_encroachment/history_linear_mpc/0|7|119|65|24|
|A|side_encroachment/history_linear_mpc/1|7|120|49|27|
|A|side_encroachment/history_nonlinear_trajectory/0|7|130|68|25|
|A|side_encroachment/history_nonlinear_trajectory/1|7|132|57|28|
|A|side_encroachment/history_uct/0|7|86|45|18|
|A|side_encroachment/history_uct/1|7|86|37|21|
|A|side_encroachment/history_beam/0|7|116|66|22|
|A|side_encroachment/history_beam/1|7|108|48|22|
|A|side_encroachment/history_ppo/0|7|146|94|27|
|A|side_encroachment/history_ppo/1|7|151|78|27|
|A|side_encroachment/history_dqn_native/0|7|146|95|30|
|A|side_encroachment/history_dqn_native/1|7|148|81|27|
|先导|ramp_arrival_strata/target_linear_mpc/0|3|1|0|0|
|先导|ramp_arrival_strata/target_linear_mpc/1|3|0|0|0|
|先导|ramp_arrival_strata/md_ppo_expert/0|3|13|8|3|
|先导|ramp_arrival_strata/md_ppo_expert/1|3|25|15|4|
|先导|ramp_arrival_strata/copo_inter/0|3|33|22|4|
|先导|ramp_arrival_strata/copo_inter/1|3|44|21|5|
|先导|ramp_arrival_strata/md_sac_hist/0|3|50|29|5|
|先导|ramp_arrival_strata/md_sac_hist/1|3|58|22|3|
|确认|two_vehicle_unsignalized_intersection/target_linear_mpc/0|3|44|39|1|
|确认|two_vehicle_unsignalized_intersection/target_linear_mpc/1|3|57|51|1|
|确认|two_vehicle_unsignalized_intersection/md_ppo_expert/0|3|33|26|3|
|确认|two_vehicle_unsignalized_intersection/md_ppo_expert/1|3|23|17|5|
|确认|two_vehicle_unsignalized_intersection/copo_inter/0|3|17|11|3|
|确认|two_vehicle_unsignalized_intersection/copo_inter/1|3|23|19|3|
|确认|two_vehicle_unsignalized_intersection/md_sac_hist/0|3|33|25|7|
|确认|two_vehicle_unsignalized_intersection/md_sac_hist/1|3|38|30|6|
|确认|two_vehicle_t_junction_merge/target_linear_mpc/0|3|1|1|0|
|确认|two_vehicle_t_junction_merge/target_linear_mpc/1|3|2|1|1|
|确认|two_vehicle_t_junction_merge/md_ppo_expert/0|3|9|7|1|
|确认|two_vehicle_t_junction_merge/md_ppo_expert/1|3|11|9|1|
|确认|two_vehicle_t_junction_merge/copo_inter/0|3|37|21|6|
|确认|two_vehicle_t_junction_merge/copo_inter/1|3|46|19|6|
|确认|two_vehicle_t_junction_merge/md_sac_hist/0|3|49|21|7|
|确认|two_vehicle_t_junction_merge/md_sac_hist/1|3|55|33|7|
|确认|two_vehicle_unprotected_left_turn/target_linear_mpc/0|3|29|26|2|
|确认|two_vehicle_unprotected_left_turn/target_linear_mpc/1|3|34|34|1|
|确认|two_vehicle_unprotected_left_turn/md_ppo_expert/0|3|41|41|3|
|确认|two_vehicle_unprotected_left_turn/md_ppo_expert/1|3|28|17|5|
|确认|two_vehicle_unprotected_left_turn/copo_inter/0|3|45|45|0|
|确认|two_vehicle_unprotected_left_turn/copo_inter/1|3|35|20|6|
|确认|two_vehicle_unprotected_left_turn/md_sac_hist/0|3|29|27|2|
|确认|two_vehicle_unprotected_left_turn/md_sac_hist/1|3|23|10|5|
