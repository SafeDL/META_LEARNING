# 真实换权后的长预算推断

共同前缀 20。自动驾驶文献方法包括 Huang-BO-RF、ATSLG、ScenarioFuzz、SDC-Scissor、SPECTRE、DETOUR 和 Birchler。HyperBO、RGPE-Mean 和 Paired-system active evaluation 属于通用方法的领域移植。GP50、严格无历史、合并 GP、纯目标联合反馈、静态和随机为工程对照。本文方法的各干预臂为机理消融。

同一功能场景和逻辑场景内，历史与待测具体场景（测试用例）互斥。差值取左减右。先在任务内平均种子，再在功能场景内平均轮次或方向，最后按功能场景、ADS 逐层等权。95% 区间按 ADS 整块配对重抽 10,000 次，种子 202，单块区间未定义。胜平负按任务，容差 1e-12。受损任务与逐项差值见配套 JSON。无共同有效观测的指标省略。区间为逐项描述，未作多重检验裁决。耗时单位为秒，CPU 每进程单线程，墙钟含揭示等待，并发运行的时间不能相加。NLL、Brier、达标查询数、未越线比例、逃逸步数及成本越低越好。碰撞仅指登记压力分布下的用例。

18 项沿用登记种子 81001，PPO 12、持续训练 DQN 4、SAC 2。每条轨迹至少查询 500 次且达到 90% 召回才停止，耗尽仍未达标记右删失。只有 3 个 ADS 块。

N≤200 直接调用冻结拟合、预测和采集，逐条比对前 201 次选例、分支矩、概率、权重、分数及预测快照，相同。之后核参数固定。Nyström 在第 200 个观测的核上选 160 个主元，此后每百步重选，补足残差对角并加 1e−5。权重低于 0.001 的分支每十步更新。秩门控用截至本次的观测及逐次先验预测计算并列中秩正态分数，方差只累积过去残差，首次用于第 201 条反馈后的门控，系数 0.1。因此不可能改善 new@100。lazy_stride 在 N=201、N 为 5 的倍数、上次命中且预测概率小于 0.2 或失活分支恢复时重解，失活阈值 0.001，其余执行单站点秩一更新。

共同窗取所有参比臂适配、选例和执行累计时间的最小终点。measured 为封存原生秒数，其余为假定每例秒数。完整矩阵沿用既有方法原计时，负载不同。受控计时每族取冻结付费数最少的一条，逐臂单独启动，含查询等待，主存按 10 ms 采样。倍数为冻结墙钟均值除以干预臂均值。

|后端|全体倍数|串行倍数|相对 HyperBO 的非负固定窗（秒）|
|---|---:|---:|---|
|lazy_stride|3.961|3.656|未观察到|
|nystrom_laplace|5.610|4.818|未观察到|
|nystrom_rank_rss|5.243|4.500|未观察到|

仅判断离散时间窗，命中差无需单调，不外推连续拐点。

|受控任务|臂|查询|适配 s|选例 s|墙钟 s|峰值 MiB|
|---|---|---:|---:|---:|---:|---:|
|PPO/cut_out_rear_gap/R2|lazy_stride|500|5.8923|2.2515|9.1475|888.79|
|PPO/cut_out_rear_gap/R2|nystrom_laplace|500|8.8133|2.2734|12.1372|597.96|
|PPO/cut_out_rear_gap/R2|nystrom_rank_rss|500|9.3438|2.2700|12.7092|757.83|
|PPO/cut_out_rear_gap/R2|manifold|500|9.1521|16.4018|26.6030|678.52|
|持续训练 DQN/side_encroachment/R0|lazy_stride|1071|39.8328|1.9907|43.0476|1084.94|
|持续训练 DQN/side_encroachment/R0|nystrom_laplace|1071|21.2956|2.0916|24.7054|651.14|
|持续训练 DQN/side_encroachment/R0|nystrom_rank_rss|1071|23.1858|2.0469|26.6437|790.55|
|持续训练 DQN/side_encroachment/R0|manifold|1068|106.7879|60.6641|168.7304|953.81|
|SAC/cut_out_rear_gap/R0|lazy_stride|500|3.3639|1.5764|5.9465|871.89|
|SAC/cut_out_rear_gap/R0|nystrom_laplace|500|4.6500|1.5775|7.2694|556.88|
|SAC/cut_out_rear_gap/R0|nystrom_rank_rss|500|5.1870|1.5847|7.8756|723.09|
|SAC/cut_out_rear_gap/R0|manifold|500|5.3930|10.7837|17.2135|601.50|

冻结摘要 `05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a`。new_physical_calls = 0，nonfinite = 0，最大复算误差 1.13687e-13。

## 换权 18 项 / 3 块

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|lazy_stride|Birchler|Q90|18/18/3|771.250000|1644.250000|-873.000000 [-1191.500000, -511.750000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -128.000000|
|lazy_stride|DETOUR|Q90|18/18/3|771.250000|1466.805556|-695.555556 [-1142.000000, -328.750000]|18/0/0|PPO/car_following_braking_onset/R2 -88.000000|
|lazy_stride|Huang-BO-RF|Q90|18/18/3|771.250000|805.694444|-34.444444 [-70.250000, -8.500000]|13/1/4|PPO/cut_in_onset/R2 +248.000000|
|lazy_stride|HyperBO|Q90|18/18/3|771.250000|990.583333|-219.333333 [-573.500000, -12.000000]|11/1/6|PPO/cut_in_onset/R2 +141.000000|
|lazy_stride|本文方法|Q90|18/18/3|771.250000|766.138889|+5.111111 [+1.083333, +9.000000]|4/4/10|PPO/cut_in_onset/R1 +26.000000|
|lazy_stride|SDC-Scissor|Q90|18/18/3|771.250000|1177.583333|-406.333333 [-664.000000, -208.750000]|16/0/2|PPO/cut_in_onset/R2 +140.000000|
|lazy_stride|SPECTRE|Q90|18/18/3|771.250000|1408.722222|-637.472222 [-950.500000, -321.250000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -71.000000|
|nystrom_laplace|Birchler|Q90|18/18/3|786.000000|1644.250000|-858.250000 [-1161.000000, -511.750000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -128.000000|
|nystrom_laplace|DETOUR|Q90|18/18/3|786.000000|1466.805556|-680.805556 [-1111.500000, -328.750000]|18/0/0|PPO/car_following_braking_onset/R2 -88.000000|
|nystrom_laplace|Huang-BO-RF|Q90|18/18/3|786.000000|805.694444|-19.694444 [-70.250000, +22.000000]|12/0/6|PPO/cut_in_onset/R2 +247.000000|
|nystrom_laplace|HyperBO|Q90|18/18/3|786.000000|990.583333|-204.583333 [-543.000000, -12.000000]|8/3/7|PPO/cut_in_onset/R2 +140.000000|
|nystrom_laplace|本文方法|Q90|18/18/3|786.000000|766.138889|+19.861111 [+5.250000, +39.500000]|1/4/13|SAC/side_encroachment/R0 +79.000000|
|nystrom_laplace|SDC-Scissor|Q90|18/18/3|786.000000|1177.583333|-391.583333 [-633.500000, -195.000000]|16/0/2|PPO/cut_in_onset/R2 +139.000000|
|nystrom_laplace|SPECTRE|Q90|18/18/3|786.000000|1408.722222|-622.722222 [-920.000000, -321.250000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -71.000000|
|nystrom_rank_rss|Birchler|Q90|18/18/3|783.638889|1644.250000|-860.611111 [-1172.000000, -511.500000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -132.000000|
|nystrom_rank_rss|DETOUR|Q90|18/18/3|783.638889|1466.805556|-683.166667 [-1122.500000, -328.500000]|18/0/0|PPO/car_following_braking_onset/R2 -88.000000|
|nystrom_rank_rss|Huang-BO-RF|Q90|18/18/3|783.638889|805.694444|-22.055556 [-70.000000, +11.000000]|12/0/6|PPO/cut_in_onset/R2 +279.000000|
|nystrom_rank_rss|HyperBO|Q90|18/18/3|783.638889|990.583333|-206.944444 [-554.000000, -11.750000]|10/1/7|PPO/cut_in_onset/R2 +172.000000|
|nystrom_rank_rss|本文方法|Q90|18/18/3|783.638889|766.138889|+17.500000 [+5.500000, +28.500000]|1/5/12|PPO/cut_out_rear_gap/R0 +74.000000|
|nystrom_rank_rss|SDC-Scissor|Q90|18/18/3|783.638889|1177.583333|-393.944444 [-644.500000, -191.333333]|16/0/2|PPO/cut_in_onset/R2 +171.000000|
|nystrom_rank_rss|SPECTRE|Q90|18/18/3|783.638889|1408.722222|-625.083333 [-931.000000, -321.000000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -75.000000|
|nystrom_rank_rss|nystrom_laplace|Q90|18/18/3|783.638889|786.000000|-2.361111 [-11.000000, +3.666667]|8/5/5|PPO/cut_in_onset/R2 +32.000000|
|lazy_stride|Birchler|Q50|18/18/3|401.305556|911.944444|-510.638889 [-701.000000, -387.750000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -124.000000|
|lazy_stride|DETOUR|Q50|18/18/3|401.305556|709.111111|-307.805556 [-496.500000, -127.500000]|18/0/0|PPO/car_following_braking_onset/R1 -27.000000|
|lazy_stride|Huang-BO-RF|Q50|18/18/3|401.305556|433.111111|-31.805556 [-75.000000, -4.916667]|12/0/6|PPO/cut_in_onset/R1 +99.000000|
|lazy_stride|HyperBO|Q50|18/18/3|401.305556|398.694444|+2.611111 [-17.250000, +21.583333]|9/1/8|PPO/cut_in_onset/R1 +159.000000|
|lazy_stride|本文方法|Q50|18/18/3|401.305556|401.027778|+0.277778 [+0.000000, +0.500000]|1/12/5|PPO/cut_out_rear_gap/R0 +2.000000|
|lazy_stride|SDC-Scissor|Q50|18/18/3|401.305556|596.833333|-195.527778 [-349.500000, -74.083333]|17/0/1|PPO/cut_in_onset/R2 +5.000000|
|lazy_stride|SPECTRE|Q50|18/18/3|401.305556|603.055556|-201.750000 [-273.500000, -112.750000]|17/0/1|SAC/cut_out_rear_gap/R0 +32.000000|
|nystrom_laplace|Birchler|Q50|18/18/3|402.250000|911.944444|-509.694444 [-700.500000, -387.500000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -124.000000|
|nystrom_laplace|DETOUR|Q50|18/18/3|402.250000|709.111111|-306.861111 [-496.000000, -127.250000]|18/0/0|PPO/car_following_braking_onset/R1 -27.000000|
|nystrom_laplace|Huang-BO-RF|Q50|18/18/3|402.250000|433.111111|-30.861111 [-74.750000, -2.833333]|12/0/6|PPO/cut_in_onset/R1 +112.000000|
|nystrom_laplace|HyperBO|Q50|18/18/3|402.250000|398.694444|+3.555556 [-17.000000, +23.666667]|9/1/8|PPO/cut_in_onset/R1 +172.000000|
|nystrom_laplace|本文方法|Q50|18/18/3|402.250000|401.027778|+1.222222 [+0.250000, +2.416667]|1/10/7|PPO/cut_out_rear_gap/R0 +15.000000|
|nystrom_laplace|SDC-Scissor|Q50|18/18/3|402.250000|596.833333|-194.583333 [-349.000000, -72.000000]|17/0/1|PPO/cut_in_onset/R2 +5.000000|
|nystrom_laplace|SPECTRE|Q50|18/18/3|402.250000|603.055556|-200.805556 [-271.416667, -112.500000]|17/0/1|SAC/cut_out_rear_gap/R0 +32.000000|
|nystrom_rank_rss|Birchler|Q50|18/18/3|401.444444|911.944444|-510.500000 [-701.500000, -389.250000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -125.000000|
|nystrom_rank_rss|DETOUR|Q50|18/18/3|401.444444|709.111111|-307.666667 [-497.000000, -129.000000]|18/0/0|PPO/car_following_braking_onset/R1 -27.000000|
|nystrom_rank_rss|Huang-BO-RF|Q50|18/18/3|401.444444|433.111111|-31.666667 [-76.500000, -2.500000]|12/0/6|PPO/cut_in_onset/R1 +110.000000|
|nystrom_rank_rss|HyperBO|Q50|18/18/3|401.444444|398.694444|+2.750000 [-18.750000, +24.000000]|8/1/9|PPO/cut_in_onset/R1 +170.000000|
|nystrom_rank_rss|本文方法|Q50|18/18/3|401.444444|401.027778|+0.416667 [-1.500000, +2.750000]|2/9/7|PPO/cut_out_rear_gap/R0 +14.000000|
|nystrom_rank_rss|SDC-Scissor|Q50|18/18/3|401.444444|596.833333|-195.388889 [-350.000000, -71.666667]|17/0/1|PPO/cut_in_onset/R2 +5.000000|
|nystrom_rank_rss|SPECTRE|Q50|18/18/3|401.444444|603.055556|-201.611111 [-271.083333, -114.250000]|17/0/1|SAC/cut_out_rear_gap/R0 +32.000000|
|nystrom_rank_rss|nystrom_laplace|Q50|18/18/3|401.444444|402.250000|-0.805556 [-1.750000, +0.333333]|5/11/2|PPO/side_encroachment/R2 +5.000000|
|lazy_stride|Birchler|AUC@500|18/18/3|0.419092|0.152931|+0.266161 [+0.072724, +0.392830]|18/0/0|持续训练 DQN/cut_in_onset/R0 +0.023267|
|lazy_stride|DETOUR|AUC@500|18/18/3|0.419092|0.220096|+0.198996 [+0.024174, +0.352278]|18/0/0|持续训练 DQN/cut_in_onset/R0 +0.004739|
|lazy_stride|Huang-BO-RF|AUC@500|18/18/3|0.419092|0.410374|+0.008718 [-0.009509, +0.022306]|11/0/7|PPO/cut_in_onset/R2 -0.102721|
|lazy_stride|HyperBO|AUC@500|18/18/3|0.419092|0.407776|+0.011316 [-0.020126, +0.046053]|9/0/9|PPO/cut_in_onset/R1 -0.223053|
|lazy_stride|本文方法|AUC@500|18/18/3|0.419092|0.419325|-0.000233 [-0.000772, +0.000061]|4/4/10|PPO/cut_out_rear_gap/R0 -0.002144|
|lazy_stride|SDC-Scissor|AUC@500|18/18/3|0.419092|0.280762|+0.138330 [+0.040532, +0.311203]|17/0/1|PPO/cut_in_onset/R2 -0.043477|
|lazy_stride|SPECTRE|AUC@500|18/18/3|0.419092|0.297420|+0.121672 [+0.014785, +0.195431]|18/0/0|持续训练 DQN/cut_in_onset/R0 +0.001669|
|nystrom_laplace|Birchler|AUC@500|18/18/3|0.419186|0.152931|+0.266255 [+0.072702, +0.392801]|18/0/0|持续训练 DQN/cut_in_onset/R0 +0.023267|
|nystrom_laplace|DETOUR|AUC@500|18/18/3|0.419186|0.220096|+0.199090 [+0.024152, +0.352249]|18/0/0|持续训练 DQN/cut_in_onset/R0 +0.004739|
|nystrom_laplace|Huang-BO-RF|AUC@500|18/18/3|0.419186|0.410374|+0.008812 [-0.009176, +0.022284]|11/0/7|PPO/cut_in_onset/R2 -0.102144|
|nystrom_laplace|HyperBO|AUC@500|18/18/3|0.419186|0.407776|+0.011410 [-0.019792, +0.046024]|9/0/9|PPO/cut_in_onset/R1 -0.212286|
|nystrom_laplace|本文方法|AUC@500|18/18/3|0.419186|0.419325|-0.000138 [-0.000801, +0.000395]|6/3/9|PPO/cut_out_rear_gap/R0 -0.009459|
|nystrom_laplace|SDC-Scissor|AUC@500|18/18/3|0.419186|0.280762|+0.138424 [+0.040510, +0.311174]|17/0/1|PPO/cut_in_onset/R2 -0.042901|
|nystrom_laplace|SPECTRE|AUC@500|18/18/3|0.419186|0.297420|+0.121766 [+0.014763, +0.195764]|18/0/0|持续训练 DQN/cut_in_onset/R0 +0.001669|
|nystrom_rank_rss|Birchler|AUC@500|18/18/3|0.418583|0.152931|+0.265652 [+0.072775, +0.392270]|18/0/0|持续训练 DQN/cut_in_onset/R0 +0.023267|
|nystrom_rank_rss|DETOUR|AUC@500|18/18/3|0.418583|0.220096|+0.198488 [+0.024225, +0.351718]|18/0/0|持续训练 DQN/cut_in_onset/R0 +0.004739|
|nystrom_rank_rss|Huang-BO-RF|AUC@500|18/18/3|0.418583|0.410374|+0.008209 [-0.010526, +0.022357]|11/0/7|PPO/cut_in_onset/R2 -0.112775|
|nystrom_rank_rss|HyperBO|AUC@500|18/18/3|0.418583|0.407776|+0.010807 [-0.021143, +0.045493]|9/0/9|PPO/cut_in_onset/R1 -0.212316|
|nystrom_rank_rss|本文方法|AUC@500|18/18/3|0.418583|0.419325|-0.000741 [-0.001332, +0.000064]|7/1/10|PPO/cut_in_onset/R2 -0.010847|
|nystrom_rank_rss|SDC-Scissor|AUC@500|18/18/3|0.418583|0.280762|+0.137821 [+0.040583, +0.310643]|17/0/1|PPO/cut_in_onset/R2 -0.053532|
|nystrom_rank_rss|SPECTRE|AUC@500|18/18/3|0.418583|0.297420|+0.121163 [+0.014836, +0.194414]|18/0/0|持续训练 DQN/cut_in_onset/R0 +0.001669|
|nystrom_rank_rss|nystrom_laplace|AUC@500|18/18/3|0.418583|0.419186|-0.000603 [-0.001351, +0.000073]|5/4/9|PPO/cut_in_onset/R2 -0.010631|
|lazy_stride|Birchler|C(100)|18/18/3|70.888889|34.194444|+36.694444 [+33.750000, +38.833333]|18/0/0|PPO/cut_out_rear_gap/R2 +8.000000|
|lazy_stride|DETOUR|C(100)|18/18/3|70.888889|50.944444|+19.944444 [+8.250000, +27.000000]|18/0/0|持续训练 DQN/cut_in_onset/R0 +1.000000|
|lazy_stride|Huang-BO-RF|C(100)|18/18/3|70.888889|67.805556|+3.083333 [-3.000000, +12.250000]|10/0/8|PPO/cut_out_rear_gap/R2 -22.000000|
|lazy_stride|HyperBO|C(100)|18/18/3|70.888889|69.555556|+1.333333 [-5.250000, +7.750000]|9/4/5|PPO/cut_in_onset/R1 -23.000000|
|lazy_stride|本文方法|C(100)|18/18/3|70.888889|70.888889|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|SDC-Scissor|C(100)|18/18/3|70.888889|39.472222|+31.416667 [+16.500000, +41.000000]|15/1/2|PPO/cut_in_onset/R2 -7.000000|
|lazy_stride|SPECTRE|C(100)|18/18/3|70.888889|61.888889|+9.000000 [+2.750000, +16.750000]|14/1/3|SAC/cut_out_rear_gap/R0 -3.000000|
|nystrom_laplace|Birchler|C(100)|18/18/3|70.888889|34.194444|+36.694444 [+33.750000, +38.833333]|18/0/0|PPO/cut_out_rear_gap/R2 +8.000000|
|nystrom_laplace|DETOUR|C(100)|18/18/3|70.888889|50.944444|+19.944444 [+8.250000, +27.000000]|18/0/0|持续训练 DQN/cut_in_onset/R0 +1.000000|
|nystrom_laplace|Huang-BO-RF|C(100)|18/18/3|70.888889|67.805556|+3.083333 [-3.000000, +12.250000]|10/0/8|PPO/cut_out_rear_gap/R2 -22.000000|
|nystrom_laplace|HyperBO|C(100)|18/18/3|70.888889|69.555556|+1.333333 [-5.250000, +7.750000]|9/4/5|PPO/cut_in_onset/R1 -23.000000|
|nystrom_laplace|本文方法|C(100)|18/18/3|70.888889|70.888889|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|SDC-Scissor|C(100)|18/18/3|70.888889|39.472222|+31.416667 [+16.500000, +41.000000]|15/1/2|PPO/cut_in_onset/R2 -7.000000|
|nystrom_laplace|SPECTRE|C(100)|18/18/3|70.888889|61.888889|+9.000000 [+2.750000, +16.750000]|14/1/3|SAC/cut_out_rear_gap/R0 -3.000000|
|nystrom_rank_rss|Birchler|C(100)|18/18/3|70.888889|34.194444|+36.694444 [+33.750000, +38.833333]|18/0/0|PPO/cut_out_rear_gap/R2 +8.000000|
|nystrom_rank_rss|DETOUR|C(100)|18/18/3|70.888889|50.944444|+19.944444 [+8.250000, +27.000000]|18/0/0|持续训练 DQN/cut_in_onset/R0 +1.000000|
|nystrom_rank_rss|Huang-BO-RF|C(100)|18/18/3|70.888889|67.805556|+3.083333 [-3.000000, +12.250000]|10/0/8|PPO/cut_out_rear_gap/R2 -22.000000|
|nystrom_rank_rss|HyperBO|C(100)|18/18/3|70.888889|69.555556|+1.333333 [-5.250000, +7.750000]|9/4/5|PPO/cut_in_onset/R1 -23.000000|
|nystrom_rank_rss|本文方法|C(100)|18/18/3|70.888889|70.888889|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|SDC-Scissor|C(100)|18/18/3|70.888889|39.472222|+31.416667 [+16.500000, +41.000000]|15/1/2|PPO/cut_in_onset/R2 -7.000000|
|nystrom_rank_rss|SPECTRE|C(100)|18/18/3|70.888889|61.888889|+9.000000 [+2.750000, +16.750000]|14/1/3|SAC/cut_out_rear_gap/R0 -3.000000|
|nystrom_rank_rss|nystrom_laplace|C(100)|18/18/3|70.888889|70.888889|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|Birchler|新增@100|18/18/3|3.666667|3.388889|+0.277778 [-2.500000, +5.083333]|7/5/6|SAC/side_encroachment/R0 -5.000000|
|lazy_stride|DETOUR|新增@100|18/18/3|3.666667|3.138889|+0.527778 [-3.500000, +6.083333]|8/6/4|SAC/side_encroachment/R0 -8.000000|
|lazy_stride|Huang-BO-RF|新增@100|18/18/3|3.666667|12.861111|-9.194444 [-18.000000, -3.500000]|3/7/8|SAC/side_encroachment/R0 -36.000000|
|lazy_stride|HyperBO|新增@100|18/18/3|3.666667|7.333333|-3.666667 [-8.000000, -0.750000]|2/8/8|PPO/cut_in_onset/R2 -16.000000|
|lazy_stride|本文方法|新增@100|18/18/3|3.666667|3.666667|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|SDC-Scissor|新增@100|18/18/3|3.666667|4.250000|-0.583333 [-2.750000, +1.000000]|7/7/4|持续训练 DQN/side_encroachment/R0 -9.000000|
|lazy_stride|SPECTRE|新增@100|18/18/3|3.666667|2.416667|+1.250000 [-0.250000, +3.500000]|7/9/2|PPO/cut_in_onset/R1 -7.000000|
|nystrom_laplace|Birchler|新增@100|18/18/3|3.666667|3.388889|+0.277778 [-2.500000, +5.083333]|7/5/6|SAC/side_encroachment/R0 -5.000000|
|nystrom_laplace|DETOUR|新增@100|18/18/3|3.666667|3.138889|+0.527778 [-3.500000, +6.083333]|8/6/4|SAC/side_encroachment/R0 -8.000000|
|nystrom_laplace|Huang-BO-RF|新增@100|18/18/3|3.666667|12.861111|-9.194444 [-18.000000, -3.500000]|3/7/8|SAC/side_encroachment/R0 -36.000000|
|nystrom_laplace|HyperBO|新增@100|18/18/3|3.666667|7.333333|-3.666667 [-8.000000, -0.750000]|2/8/8|PPO/cut_in_onset/R2 -16.000000|
|nystrom_laplace|本文方法|新增@100|18/18/3|3.666667|3.666667|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|SDC-Scissor|新增@100|18/18/3|3.666667|4.250000|-0.583333 [-2.750000, +1.000000]|7/7/4|持续训练 DQN/side_encroachment/R0 -9.000000|
|nystrom_laplace|SPECTRE|新增@100|18/18/3|3.666667|2.416667|+1.250000 [-0.250000, +3.500000]|7/9/2|PPO/cut_in_onset/R1 -7.000000|
|nystrom_rank_rss|Birchler|新增@100|18/18/3|3.666667|3.388889|+0.277778 [-2.500000, +5.083333]|7/5/6|SAC/side_encroachment/R0 -5.000000|
|nystrom_rank_rss|DETOUR|新增@100|18/18/3|3.666667|3.138889|+0.527778 [-3.500000, +6.083333]|8/6/4|SAC/side_encroachment/R0 -8.000000|
|nystrom_rank_rss|Huang-BO-RF|新增@100|18/18/3|3.666667|12.861111|-9.194444 [-18.000000, -3.500000]|3/7/8|SAC/side_encroachment/R0 -36.000000|
|nystrom_rank_rss|HyperBO|新增@100|18/18/3|3.666667|7.333333|-3.666667 [-8.000000, -0.750000]|2/8/8|PPO/cut_in_onset/R2 -16.000000|
|nystrom_rank_rss|本文方法|新增@100|18/18/3|3.666667|3.666667|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|SDC-Scissor|新增@100|18/18/3|3.666667|4.250000|-0.583333 [-2.750000, +1.000000]|7/7/4|持续训练 DQN/side_encroachment/R0 -9.000000|
|nystrom_rank_rss|SPECTRE|新增@100|18/18/3|3.666667|2.416667|+1.250000 [-0.250000, +3.500000]|7/9/2|PPO/cut_in_onset/R1 -7.000000|
|nystrom_rank_rss|nystrom_laplace|新增@100|18/18/3|3.666667|3.666667|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|Birchler|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|DETOUR|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|Huang-BO-RF|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|HyperBO|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|本文方法|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|SDC-Scissor|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|SPECTRE|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|Birchler|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|DETOUR|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|Huang-BO-RF|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|HyperBO|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|本文方法|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|SDC-Scissor|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|SPECTRE|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|Birchler|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|DETOUR|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|Huang-BO-RF|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|HyperBO|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|本文方法|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|SDC-Scissor|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|SPECTRE|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|nystrom_laplace|未越线比例|18/18/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/18/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|Birchler|付费查询|18/18/3|858.250000|1644.250000|-786.000000 [-1033.000000, -511.750000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -128.000000|
|lazy_stride|DETOUR|付费查询|18/18/3|858.250000|1482.972222|-624.722222 [-983.500000, -328.750000]|15/3/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|Huang-BO-RF|付费查询|18/18/3|858.250000|899.750000|-41.500000 [-70.250000, +0.000000]|9/8/1|PPO/cut_in_onset/R0 +48.000000|
|lazy_stride|HyperBO|付费查询|18/18/3|858.250000|1023.583333|-165.333333 [-415.000000, -12.000000]|9/4/5|SAC/side_encroachment/R0 +38.000000|
|lazy_stride|本文方法|付费查询|18/18/3|858.250000|853.277778|+4.972222 [+0.666667, +9.000000]|3/7/8|PPO/cut_in_onset/R1 +26.000000|
|lazy_stride|SDC-Scissor|付费查询|18/18/3|858.250000|1214.416667|-356.166667 [-505.500000, -216.750000]|13/5/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|SPECTRE|付费查询|18/18/3|858.250000|1428.166667|-569.916667 [-792.000000, -321.250000]|15/3/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|Birchler|付费查询|18/18/3|872.722222|1644.250000|-771.527778 [-1002.500000, -511.750000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -128.000000|
|nystrom_laplace|DETOUR|付费查询|18/18/3|872.722222|1482.972222|-610.250000 [-953.000000, -328.750000]|15/3/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|Huang-BO-RF|付费查询|18/18/3|872.722222|899.750000|-27.027778 [-70.250000, +30.500000]|8/7/3|PPO/cut_out_rear_gap/R0 +81.000000|
|nystrom_laplace|HyperBO|付费查询|18/18/3|872.722222|1023.583333|-150.861111 [-384.500000, -12.000000]|6/6/6|SAC/side_encroachment/R0 +99.000000|
|nystrom_laplace|本文方法|付费查询|18/18/3|872.722222|853.277778|+19.444444 [+5.250000, +39.500000]|1/7/10|SAC/side_encroachment/R0 +79.000000|
|nystrom_laplace|SDC-Scissor|付费查询|18/18/3|872.722222|1214.416667|-341.694444 [-475.000000, -203.833333]|13/5/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|SPECTRE|付费查询|18/18/3|872.722222|1428.166667|-555.444444 [-761.500000, -321.250000]|15/3/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|Birchler|付费查询|18/18/3|869.083333|1644.250000|-775.166667 [-1013.500000, -511.500000]|18/0/0|持续训练 DQN/cut_in_onset/R0 -132.000000|
|nystrom_rank_rss|DETOUR|付费查询|18/18/3|869.083333|1482.972222|-613.888889 [-964.000000, -328.500000]|15/3/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|Huang-BO-RF|付费查询|18/18/3|869.083333|899.750000|-30.666667 [-70.000000, +19.500000]|8/7/3|PPO/cut_out_rear_gap/R0 +94.000000|
|nystrom_rank_rss|HyperBO|付费查询|18/18/3|869.083333|1023.583333|-154.500000 [-395.500000, -11.750000]|8/4/6|SAC/side_encroachment/R0 +77.000000|
|nystrom_rank_rss|本文方法|付费查询|18/18/3|869.083333|853.277778|+15.805556 [+5.500000, +28.500000]|1/8/9|PPO/cut_out_rear_gap/R0 +74.000000|
|nystrom_rank_rss|SDC-Scissor|付费查询|18/18/3|869.083333|1214.416667|-345.333333 [-486.000000, -204.000000]|13/5/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|SPECTRE|付费查询|18/18/3|869.083333|1428.166667|-559.083333 [-772.500000, -321.000000]|15/3/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|nystrom_laplace|付费查询|18/18/3|869.083333|872.722222|-3.638889 [-11.000000, +0.250000]|7/8/3|PPO/cut_out_rear_gap/R0 +13.000000|
|lazy_stride|Birchler|adaptation_s|18/18/3|130.733457|0.000000|+130.733457 [+24.475809, +308.179759]|0/0/18|持续训练 DQN/cut_in_onset/R0 +417.965161|
|lazy_stride|DETOUR|adaptation_s|18/18/3|130.733457|0.000000|+130.733457 [+24.475809, +308.179759]|0/0/18|持续训练 DQN/cut_in_onset/R0 +417.965161|
|lazy_stride|Huang-BO-RF|adaptation_s|18/18/3|130.733457|137.819604|-7.086147 [-45.453550, +56.104220]|14/0/4|持续训练 DQN/cut_in_onset/R1 +133.530986|
|lazy_stride|HyperBO|adaptation_s|18/18/3|130.733457|23.987100|+106.746357 [+5.126286, +264.202869]|2/0/16|持续训练 DQN/cut_in_onset/R1 +348.191660|
|lazy_stride|本文方法|adaptation_s|18/18/3|130.733457|344.909719|-214.176262 [-521.836647, -57.407969]|18/0/0|PPO/car_following_braking_onset/R0 -13.806239|
|lazy_stride|SDC-Scissor|adaptation_s|18/18/3|130.733457|3.751402|+126.982055 [+21.343713, +301.630102]|0/0/18|持续训练 DQN/cut_in_onset/R0 +409.922077|
|lazy_stride|SPECTRE|adaptation_s|18/18/3|130.733457|0.000000|+130.733457 [+24.475809, +308.179759]|0/0/18|持续训练 DQN/cut_in_onset/R0 +417.965161|
|nystrom_laplace|Birchler|adaptation_s|18/18/3|87.554842|0.000000|+87.554842 [+28.675652, +179.204820]|0/0/18|持续训练 DQN/cut_in_onset/R1 +256.591174|
|nystrom_laplace|DETOUR|adaptation_s|18/18/3|87.554842|0.000000|+87.554842 [+28.675652, +179.204820]|0/0/18|持续训练 DQN/cut_in_onset/R1 +256.591174|
|nystrom_laplace|Huang-BO-RF|adaptation_s|18/18/3|87.554842|137.819604|-50.264762 [-72.870719, -36.669860]|18/0/0|持续训练 DQN/cut_in_onset/R1 -10.977144|
|nystrom_laplace|HyperBO|adaptation_s|18/18/3|87.554842|23.987100|+63.567742 [+9.326129, +135.227931]|1/0/17|持续训练 DQN/cut_in_onset/R1 +203.683530|
|nystrom_laplace|本文方法|adaptation_s|18/18/3|87.554842|344.909719|-257.354876 [-650.811585, -53.208126]|18/0/0|PPO/car_following_braking_onset/R0 -15.114147|
|nystrom_laplace|SDC-Scissor|adaptation_s|18/18/3|87.554842|3.751402|+83.803440 [+25.543556, +172.655164]|0/0/18|持续训练 DQN/cut_in_onset/R1 +250.276533|
|nystrom_laplace|SPECTRE|adaptation_s|18/18/3|87.554842|0.000000|+87.554842 [+28.675652, +179.204820]|0/0/18|持续训练 DQN/cut_in_onset/R1 +256.591174|
|nystrom_rank_rss|Birchler|adaptation_s|18/18/3|94.470625|0.000000|+94.470625 [+30.013029, +196.108902]|0/0/18|持续训练 DQN/cut_in_onset/R1 +268.469663|
|nystrom_rank_rss|DETOUR|adaptation_s|18/18/3|94.470625|0.000000|+94.470625 [+30.013029, +196.108902]|0/0/18|持续训练 DQN/cut_in_onset/R1 +268.469663|
|nystrom_rank_rss|Huang-BO-RF|adaptation_s|18/18/3|94.470625|137.819604|-43.348979 [-55.966636, -34.163970]|17/0/1|持续训练 DQN/cut_in_onset/R1 +0.901345|
|nystrom_rank_rss|HyperBO|adaptation_s|18/18/3|94.470625|23.987100|+70.483525 [+10.663506, +152.132013]|1/0/17|持续训练 DQN/cut_in_onset/R1 +215.562019|
|nystrom_rank_rss|本文方法|adaptation_s|18/18/3|94.470625|344.909719|-250.439094 [-633.907503, -51.870749]|18/0/0|PPO/car_following_braking_onset/R0 -14.667865|
|nystrom_rank_rss|SDC-Scissor|adaptation_s|18/18/3|94.470625|3.751402|+90.719223 [+26.880933, +189.559246]|0/0/18|持续训练 DQN/cut_in_onset/R1 +262.155022|
|nystrom_rank_rss|SPECTRE|adaptation_s|18/18/3|94.470625|0.000000|+94.470625 [+30.013029, +196.108902]|0/0/18|持续训练 DQN/cut_in_onset/R1 +268.469663|
|nystrom_rank_rss|nystrom_laplace|adaptation_s|18/18/3|94.470625|87.554842|+6.915783 [+1.337377, +16.904082]|3/0/15|持续训练 DQN/cut_in_onset/R0 +37.666406|
|lazy_stride|Birchler|selection_s|18/18/3|11.628275|0.118564|+11.509711 [+8.734466, +13.919540]|0/0/18|PPO/side_encroachment/R2 +18.632112|
|lazy_stride|DETOUR|selection_s|18/18/3|11.628275|2.027238|+9.601037 [+7.645686, +12.119766]|0/0/18|PPO/side_encroachment/R2 +17.246601|
|lazy_stride|Huang-BO-RF|selection_s|18/18/3|11.628275|10.920971|+0.707304 [-3.259090, +3.735392]|6/0/12|PPO/car_following_braking_onset/R2 +6.910693|
|lazy_stride|HyperBO|selection_s|18/18/3|11.628275|28.741590|-17.113315 [-33.515392, -1.226276]|11/0/7|PPO/car_following_braking_onset/R2 +9.041415|
|lazy_stride|本文方法|selection_s|18/18/3|11.628275|232.249398|-220.621123 [-386.048337, -125.233401]|18/0/0|PPO/car_following_braking_onset/R0 -62.221458|
|lazy_stride|SDC-Scissor|selection_s|18/18/3|11.628275|0.478908|+11.149368 [+8.334832, +13.307154]|0/0/18|PPO/side_encroachment/R2 +18.402468|
|lazy_stride|SPECTRE|selection_s|18/18/3|11.628275|26.156781|-14.528506 [-16.097734, -12.465932]|18/0/0|PPO/side_encroachment/R2 -9.169494|
|nystrom_laplace|Birchler|selection_s|18/18/3|11.572915|0.118564|+11.454351 [+8.492802, +14.570641]|0/0/18|PPO/side_encroachment/R1 +17.451181|
|nystrom_laplace|DETOUR|selection_s|18/18/3|11.572915|2.027238|+9.545676 [+7.404022, +12.770867]|0/0/18|PPO/side_encroachment/R1 +16.281493|
|nystrom_laplace|Huang-BO-RF|selection_s|18/18/3|11.572915|10.920971|+0.651943 [-2.607989, +3.159872]|6/0/12|PPO/cut_out_rear_gap/R1 +6.498350|
|nystrom_laplace|HyperBO|selection_s|18/18/3|11.572915|28.741590|-17.168676 [-32.864290, -1.801796]|10/0/8|PPO/cut_in_onset/R2 +8.802613|
|nystrom_laplace|本文方法|selection_s|18/18/3|11.572915|232.249398|-220.676483 [-385.397236, -125.475065]|18/0/0|PPO/car_following_braking_onset/R0 -62.928825|
|nystrom_laplace|SDC-Scissor|selection_s|18/18/3|11.572915|0.478908|+11.094007 [+8.093168, +13.958256]|0/0/18|PPO/side_encroachment/R1 +17.210935|
|nystrom_laplace|SPECTRE|selection_s|18/18/3|11.572915|26.156781|-14.583867 [-16.339398, -11.814831]|18/0/0|持续训练 DQN/cut_in_onset/R0 -9.681991|
|nystrom_rank_rss|Birchler|selection_s|18/18/3|11.604443|0.118564|+11.485879 [+8.406080, +14.602611]|0/0/18|持续训练 DQN/cut_in_onset/R1 +17.612946|
|nystrom_rank_rss|DETOUR|selection_s|18/18/3|11.604443|2.027238|+9.577205 [+7.317300, +12.802837]|0/0/18|持续训练 DQN/cut_in_onset/R1 +16.292207|
|nystrom_rank_rss|Huang-BO-RF|selection_s|18/18/3|11.604443|10.920971|+0.683472 [-2.576019, +3.309210]|4/0/14|PPO/car_following_braking_onset/R2 +6.902696|
|nystrom_rank_rss|HyperBO|selection_s|18/18/3|11.604443|28.741590|-17.137147 [-32.832320, -1.652458]|10/0/8|PPO/cut_in_onset/R2 +9.437819|
|nystrom_rank_rss|本文方法|selection_s|18/18/3|11.604443|232.249398|-220.644955 [-385.365266, -125.561787]|18/0/0|PPO/car_following_braking_onset/R0 -63.309953|
|nystrom_rank_rss|SDC-Scissor|selection_s|18/18/3|11.604443|0.478908|+11.125536 [+8.006446, +13.990226]|0/0/18|持续训练 DQN/cut_in_onset/R1 +16.994792|
|nystrom_rank_rss|SPECTRE|selection_s|18/18/3|11.604443|26.156781|-14.552338 [-16.426120, -11.782861]|18/0/0|持续训练 DQN/cut_in_onset/R1 -8.761396|
|nystrom_rank_rss|nystrom_laplace|selection_s|18/18/3|11.604443|11.572915|+0.031529 [-0.086722, +0.149339]|8/0/10|持续训练 DQN/cut_in_onset/R1 +1.879928|
|lazy_stride|Birchler|wall_s|18/18/3|146.650062|6.716501|+139.933562 [+29.599677, +318.537640]|0/0/18|持续训练 DQN/cut_in_onset/R0 +430.025795|
|lazy_stride|DETOUR|wall_s|18/18/3|146.650062|7.828655|+138.821407 [+29.362899, +317.827173]|0/0/18|持续训练 DQN/cut_in_onset/R0 +429.211640|
|lazy_stride|Huang-BO-RF|wall_s|18/18/3|146.650062|150.580090|-3.930028 [-41.073830, +54.884248]|14/0/4|持续训练 DQN/cut_in_onset/R1 +134.345386|
|lazy_stride|HyperBO|wall_s|18/18/3|146.650062|54.266107|+92.383955 [-9.199038, +233.673073]|2/0/16|持续训练 DQN/cut_in_onset/R1 +311.068468|
|lazy_stride|本文方法|wall_s|18/18/3|146.650062|580.918084|-434.268021 [-907.514438, -181.797986]|18/0/0|PPO/car_following_braking_onset/R0 -75.988820|
|lazy_stride|SDC-Scissor|wall_s|18/18/3|146.650062|9.089445|+137.560617 [+29.329934, +312.138572]|0/0/18|持续训练 DQN/cut_in_onset/R0 +422.220065|
|lazy_stride|SPECTRE|wall_s|18/18/3|146.650062|30.604955|+116.045108 [+7.804567, +295.423217]|2/0/16|持续训练 DQN/cut_in_onset/R0 +406.498191|
|nystrom_laplace|Birchler|wall_s|18/18/3|103.554724|6.716501|+96.838223 [+33.623021, +190.419571]|0/0/18|持续训练 DQN/cut_in_onset/R1 +271.653108|
|nystrom_laplace|DETOUR|wall_s|18/18/3|103.554724|7.828655|+95.726069 [+33.386242, +189.709105]|0/0/18|持续训练 DQN/cut_in_onset/R1 +270.471273|
|nystrom_laplace|Huang-BO-RF|wall_s|18/18/3|103.554724|150.580090|-47.025366 [-73.233821, -30.791789]|18/0/0|PPO/car_following_braking_onset/R2 -4.791154|
|nystrom_laplace|HyperBO|wall_s|18/18/3|103.554724|54.266107|+49.288617 [-5.175694, +105.555004]|2/0/16|持续训练 DQN/cut_in_onset/R1 +166.260778|
|nystrom_laplace|本文方法|wall_s|18/18/3|103.554724|580.918084|-477.363360 [-1035.632507, -177.774642]|18/0/0|PPO/car_following_braking_onset/R0 -79.341496|
|nystrom_laplace|SDC-Scissor|wall_s|18/18/3|103.554724|9.089445|+94.465279 [+33.353277, +184.020503]|0/0/18|持续训练 DQN/cut_in_onset/R1 +265.270075|
|nystrom_laplace|SPECTRE|wall_s|18/18/3|103.554724|30.604955|+72.949769 [+11.827910, +167.305148]|1/0/17|持续训练 DQN/cut_in_onset/R1 +245.607116|
|nystrom_rank_rss|Birchler|wall_s|18/18/3|110.793193|6.716501|+104.076693 [+35.183030, +207.865899]|0/0/18|持续训练 DQN/cut_in_onset/R1 +286.439350|
|nystrom_rank_rss|DETOUR|wall_s|18/18/3|110.793193|7.828655|+102.964538 [+34.946251, +207.155432]|0/0/18|持续训练 DQN/cut_in_onset/R1 +285.257514|
|nystrom_rank_rss|Huang-BO-RF|wall_s|18/18/3|110.793193|150.580090|-39.786896 [-55.787493, -28.082718]|17/0/1|持续训练 DQN/cut_in_onset/R1 +4.323937|
|nystrom_rank_rss|HyperBO|wall_s|18/18/3|110.793193|54.266107|+56.527086 [-3.615685, +123.001332]|2/0/16|持续训练 DQN/cut_in_onset/R1 +181.047019|
|nystrom_rank_rss|本文方法|wall_s|18/18/3|110.793193|580.918084|-470.124890 [-1018.186179, -176.214633]|18/0/0|PPO/car_following_braking_onset/R0 -78.701613|
|nystrom_rank_rss|SDC-Scissor|wall_s|18/18/3|110.793193|9.089445|+101.703748 [+34.913286, +201.466831]|0/0/18|持续训练 DQN/cut_in_onset/R1 +280.056316|
|nystrom_rank_rss|SPECTRE|wall_s|18/18/3|110.793193|30.604955|+80.188239 [+13.387919, +184.751476]|1/0/17|持续训练 DQN/cut_in_onset/R1 +260.393358|
|nystrom_rank_rss|nystrom_laplace|wall_s|18/18/3|110.793193|103.554724|+7.238469 [+1.560009, +17.446328]|3/0/15|持续训练 DQN/cut_in_onset/R0 +34.420427|
|lazy_stride|Birchler|cpu_mb|18/18/3|977.406793|524.621528|+452.785265 [+318.042969, +677.499023]|0/0/18|持续训练 DQN/cut_in_onset/R1 +854.542969|
|lazy_stride|DETOUR|cpu_mb|18/18/3|977.406793|551.554362|+425.852431 [+299.246094, +657.042969]|0/0/18|持续训练 DQN/cut_in_onset/R1 +831.164062|
|lazy_stride|Huang-BO-RF|cpu_mb|18/18/3|977.406793|546.228733|+431.178060 [+340.076172, +587.058594]|0/0/18|持续训练 DQN/cut_in_onset/R1 +763.496094|
|lazy_stride|HyperBO|cpu_mb|18/18/3|977.406793|658.648003|+318.758789 [+220.550781, +482.509766]|0/0/18|持续训练 DQN/cut_in_onset/R1 +657.601562|
|lazy_stride|本文方法|cpu_mb|18/18/3|977.406793|849.019423|+128.387370 [-38.563477, +256.003906]|4/0/14|SAC/cut_out_rear_gap/R0 +267.105469|
|lazy_stride|SDC-Scissor|cpu_mb|18/18/3|977.406793|475.699761|+501.707031 [+338.955078, +700.101562]|0/0/18|持续训练 DQN/cut_in_onset/R1 +876.417969|
|lazy_stride|SPECTRE|cpu_mb|18/18/3|977.406793|537.028320|+440.378472 [+305.085938, +639.397461]|0/0/18|持续训练 DQN/cut_in_onset/R1 +814.742188|
|nystrom_laplace|Birchler|cpu_mb|18/18/3|618.591146|524.621528|+93.969618 [+0.337891, +233.571289]|1/0/17|持续训练 DQN/cut_in_onset/R0 +326.332031|
|nystrom_laplace|DETOUR|cpu_mb|18/18/3|618.591146|551.554362|+67.036784 [-18.458984, +213.115234]|11/0/7|持续训练 DQN/cut_in_onset/R0 +309.531250|
|nystrom_laplace|Huang-BO-RF|cpu_mb|18/18/3|618.591146|546.228733|+72.362413 [+22.371094, +143.130859]|0/0/18|持续训练 DQN/cut_in_onset/R0 +223.828125|
|nystrom_laplace|HyperBO|cpu_mb|18/18/3|618.591146|658.648003|-40.056858 [-97.154297, +38.582031]|14/0/4|持续训练 DQN/cut_in_onset/R0 +107.761719|
|nystrom_laplace|本文方法|cpu_mb|18/18/3|618.591146|849.019423|-230.428277 [-482.491211, -61.701172]|18/0/0|SAC/cut_out_rear_gap/R0 -44.335938|
|nystrom_laplace|SDC-Scissor|cpu_mb|18/18/3|618.591146|475.699761|+142.891385 [+21.250000, +256.173828]|0/0/18|持续训练 DQN/cut_in_onset/R0 +348.101562|
|nystrom_laplace|SPECTRE|cpu_mb|18/18/3|618.591146|537.028320|+81.562826 [-12.619141, +195.469727]|2/0/16|持续训练 DQN/cut_in_onset/R0 +293.738281|
|nystrom_rank_rss|Birchler|cpu_mb|18/18/3|776.137695|524.621528|+251.516168 [+164.001953, +377.559570]|0/0/18|持续训练 DQN/cut_in_onset/R0 +490.382812|
|nystrom_rank_rss|DETOUR|cpu_mb|18/18/3|776.137695|551.554362|+224.583333 [+145.205078, +357.103516]|0/0/18|持续训练 DQN/cut_in_onset/R0 +473.582031|
|nystrom_rank_rss|Huang-BO-RF|cpu_mb|18/18/3|776.137695|546.228733|+229.908963 [+186.035156, +287.119141]|0/0/18|持续训练 DQN/cut_in_onset/R0 +387.878906|
|nystrom_rank_rss|HyperBO|cpu_mb|18/18/3|776.137695|658.648003|+117.489692 [+66.509766, +182.570312]|0/0/18|持续训练 DQN/cut_in_onset/R0 +271.812500|
|nystrom_rank_rss|本文方法|cpu_mb|18/18/3|776.137695|849.019423|-72.881727 [-338.502930, +101.962891]|7/0/11|PPO/car_following_braking_onset/R1 +126.816406|
|nystrom_rank_rss|SDC-Scissor|cpu_mb|18/18/3|776.137695|475.699761|+300.437934 [+184.914062, +400.162109]|0/0/18|持续训练 DQN/cut_in_onset/R0 +512.152344|
|nystrom_rank_rss|SPECTRE|cpu_mb|18/18/3|776.137695|537.028320|+239.109375 [+151.044922, +339.458008]|0/0/18|持续训练 DQN/cut_in_onset/R0 +457.789062|
|nystrom_rank_rss|nystrom_laplace|cpu_mb|18/18/3|776.137695|618.591146|+157.546549 [+143.988281, +164.987305]|0/0/18|PPO/cut_in_onset/R0 +192.648438|
|lazy_stride|Birchler|hits_measured|18/18/3|518.666667|294.194444|+224.472222 [+184.666667, +269.250000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -227.000000|
|lazy_stride|DETOUR|hits_measured|18/18/3|518.666667|434.222222|+84.444444 [-23.500000, +191.000000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -379.000000|
|lazy_stride|Huang-BO-RF|hits_measured|18/18/3|518.666667|384.111111|+134.555556 [+56.916667, +268.750000]|10/4/4|PPO/cut_in_onset/R0 -17.000000|
|lazy_stride|HyperBO|hits_measured|18/18/3|518.666667|625.805556|-107.138889 [-231.250000, -29.500000]|5/3/10|持续训练 DQN/cut_in_onset/R0 -282.000000|
|lazy_stride|本文方法|hits_measured|18/18/3|518.666667|333.638889|+185.027778 [+80.500000, +390.500000]|14/4/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|SDC-Scissor|hits_measured|18/18/3|518.666667|434.861111|+83.805556 [-18.500000, +220.500000]|10/3/5|持续训练 DQN/cut_in_onset/R0 -473.000000|
|lazy_stride|SPECTRE|hits_measured|18/18/3|518.666667|426.472222|+92.194444 [-16.250000, +176.500000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -404.000000|
|nystrom_laplace|Birchler|hits_measured|18/18/3|547.055556|294.194444|+252.861111 [+182.083333, +365.000000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -21.000000|
|nystrom_laplace|DETOUR|hits_measured|18/18/3|547.055556|434.222222|+112.833333 [+72.250000, +183.000000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -173.000000|
|nystrom_laplace|Huang-BO-RF|hits_measured|18/18/3|547.055556|384.111111|+162.944444 [+54.333333, +364.500000]|9/4/5|PPO/cut_out_rear_gap/R0 -33.000000|
|nystrom_laplace|HyperBO|hits_measured|18/18/3|547.055556|625.805556|-78.750000 [-135.500000, -37.500000]|4/3/11|PPO/side_encroachment/R1 -276.000000|
|nystrom_laplace|本文方法|hits_measured|18/18/3|547.055556|333.638889|+213.416667 [+72.500000, +486.250000]|14/4/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|SDC-Scissor|hits_measured|18/18/3|547.055556|434.861111|+112.194444 [+46.833333, +212.500000]|10/3/5|PPO/side_encroachment/R0 -308.000000|
|nystrom_laplace|SPECTRE|hits_measured|18/18/3|547.055556|426.472222|+120.583333 [+79.500000, +168.500000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -198.000000|
|nystrom_rank_rss|Birchler|hits_measured|18/18/3|539.138889|294.194444|+244.944444 [+177.333333, +346.000000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -55.000000|
|nystrom_rank_rss|DETOUR|hits_measured|18/18/3|539.138889|434.222222|+104.916667 [+53.250000, +183.000000]|16/0/2|持续训练 DQN/cut_in_onset/R0 -207.000000|
|nystrom_rank_rss|Huang-BO-RF|hits_measured|18/18/3|539.138889|384.111111|+155.027778 [+49.583333, +345.500000]|9/4/5|PPO/cut_out_rear_gap/R0 -23.000000|
|nystrom_rank_rss|HyperBO|hits_measured|18/18/3|539.138889|625.805556|-86.666667 [-154.500000, -37.500000]|2/4/12|PPO/side_encroachment/R1 -286.000000|
|nystrom_rank_rss|本文方法|hits_measured|18/18/3|539.138889|333.638889|+205.500000 [+72.500000, +467.250000]|13/5/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|SDC-Scissor|hits_measured|18/18/3|539.138889|434.861111|+104.277778 [+42.083333, +212.500000]|10/3/5|PPO/side_encroachment/R0 -319.000000|
|nystrom_rank_rss|SPECTRE|hits_measured|18/18/3|539.138889|426.472222|+112.666667 [+60.500000, +168.500000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -232.000000|
|nystrom_rank_rss|nystrom_laplace|hits_measured|18/18/3|539.138889|547.055556|-7.916667 [-19.000000, +0.000000]|2/7/9|持续训练 DQN/cut_in_onset/R0 -34.000000|
|lazy_stride|Birchler|hits_0.5|18/18/3|551.527778|431.972222|+119.555556 [+35.000000, +188.000000]|16/0/2|持续训练 DQN/cut_in_onset/R0 -385.000000|
|lazy_stride|DETOUR|hits_0.5|18/18/3|551.527778|524.027778|+27.500000 [-124.000000, +143.500000]|15/0/3|持续训练 DQN/cut_in_onset/R0 -409.000000|
|lazy_stride|Huang-BO-RF|hits_0.5|18/18/3|551.527778|509.388889|+42.138889 [+24.166667, +65.750000]|9/4/5|PPO/cut_in_onset/R0 -15.000000|
|lazy_stride|HyperBO|hits_0.5|18/18/3|551.527778|628.527778|-77.000000 [-183.500000, -15.500000]|4/3/11|持续训练 DQN/cut_in_onset/R0 -276.000000|
|lazy_stride|本文方法|hits_0.5|18/18/3|551.527778|408.694444|+142.833333 [+57.500000, +295.750000]|14/4/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|SDC-Scissor|hits_0.5|18/18/3|551.527778|523.000000|+28.527778 [-73.500000, +139.000000]|10/3/5|持续训练 DQN/cut_in_onset/R0 -434.000000|
|lazy_stride|SPECTRE|hits_0.5|18/18/3|551.527778|516.916667|+34.611111 [-106.000000, +138.500000]|16/0/2|持续训练 DQN/cut_in_onset/R0 -389.000000|
|nystrom_laplace|Birchler|hits_0.5|18/18/3|578.638889|431.972222|+146.666667 [+119.500000, +183.500000]|16/0/2|持续训练 DQN/cut_in_onset/R0 -207.000000|
|nystrom_laplace|DETOUR|hits_0.5|18/18/3|578.638889|524.027778|+54.611111 [-39.500000, +139.000000]|16/0/2|持续训练 DQN/cut_in_onset/R0 -231.000000|
|nystrom_laplace|Huang-BO-RF|hits_0.5|18/18/3|578.638889|509.388889|+69.250000 [+25.500000, +150.250000]|9/4/5|PPO/cut_out_rear_gap/R0 -22.000000|
|nystrom_laplace|HyperBO|hits_0.5|18/18/3|578.638889|628.527778|-49.888889 [-99.000000, -20.000000]|2/4/12|PPO/side_encroachment/R1 -132.000000|
|nystrom_laplace|本文方法|hits_0.5|18/18/3|578.638889|408.694444|+169.944444 [+53.000000, +380.250000]|13/5/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|SDC-Scissor|hits_0.5|18/18/3|578.638889|523.000000|+55.638889 [+11.000000, +134.500000]|10/3/5|持续训练 DQN/cut_in_onset/R0 -256.000000|
|nystrom_laplace|SPECTRE|hits_0.5|18/18/3|578.638889|516.916667|+61.722222 [-21.500000, +134.000000]|16/0/2|持续训练 DQN/cut_in_onset/R0 -211.000000|
|nystrom_rank_rss|Birchler|hits_0.5|18/18/3|574.583333|431.972222|+142.611111 [+111.750000, +181.500000]|16/0/2|持续训练 DQN/cut_in_onset/R0 -220.000000|
|nystrom_rank_rss|DETOUR|hits_0.5|18/18/3|574.583333|524.027778|+50.555556 [-47.250000, +137.000000]|16/0/2|持续训练 DQN/cut_in_onset/R0 -244.000000|
|nystrom_rank_rss|Huang-BO-RF|hits_0.5|18/18/3|574.583333|509.388889|+65.194444 [+23.083333, +142.500000]|9/4/5|PPO/cut_in_onset/R0 -20.000000|
|nystrom_rank_rss|HyperBO|hits_0.5|18/18/3|574.583333|628.527778|-53.944444 [-106.750000, -22.000000]|2/4/12|PPO/side_encroachment/R1 -138.000000|
|nystrom_rank_rss|本文方法|hits_0.5|18/18/3|574.583333|408.694444|+165.888889 [+51.000000, +372.500000]|12/6/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|SDC-Scissor|hits_0.5|18/18/3|574.583333|523.000000|+51.583333 [+3.250000, +132.500000]|10/3/5|持续训练 DQN/cut_in_onset/R0 -269.000000|
|nystrom_rank_rss|SPECTRE|hits_0.5|18/18/3|574.583333|516.916667|+57.666667 [-29.250000, +132.000000]|16/0/2|持续训练 DQN/cut_in_onset/R0 -224.000000|
|nystrom_rank_rss|nystrom_laplace|hits_0.5|18/18/3|574.583333|578.638889|-4.055556 [-7.750000, -2.000000]|2/7/9|持续训练 DQN/cut_in_onset/R0 -13.000000|
|lazy_stride|Birchler|hits_1|18/18/3|587.611111|422.694444|+164.916667 [+145.750000, +194.000000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -218.000000|
|lazy_stride|DETOUR|hits_1|18/18/3|587.611111|514.916667|+72.694444 [-14.250000, +150.000000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -245.000000|
|lazy_stride|Huang-BO-RF|hits_1|18/18/3|587.611111|559.333333|+28.277778 [+20.583333, +43.250000]|8/4/6|持续训练 DQN/cut_in_onset/R0 -28.000000|
|lazy_stride|HyperBO|hits_1|18/18/3|587.611111|640.694444|-53.083333 [-129.000000, -11.000000]|5/3/10|持续训练 DQN/cut_in_onset/R0 -208.000000|
|lazy_stride|本文方法|hits_1|18/18/3|587.611111|485.361111|+102.250000 [+43.000000, +210.000000]|14/4/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|SDC-Scissor|hits_1|18/18/3|587.611111|513.888889|+73.722222 [+29.500000, +152.000000]|10/3/5|持续训练 DQN/cut_in_onset/R0 -276.000000|
|lazy_stride|SPECTRE|hits_1|18/18/3|587.611111|516.388889|+71.222222 [-12.000000, +141.500000]|16/0/2|持续训练 DQN/cut_in_onset/R0 -249.000000|
|nystrom_laplace|Birchler|hits_1|18/18/3|611.166667|422.694444|+188.472222 [+156.416667, +220.500000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -68.000000|
|nystrom_laplace|DETOUR|hits_1|18/18/3|611.166667|514.916667|+96.250000 [+60.500000, +144.500000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -95.000000|
|nystrom_laplace|Huang-BO-RF|hits_1|18/18/3|611.166667|559.333333|+51.833333 [+15.500000, +118.000000]|9/4/5|PPO/cut_out_rear_gap/R0 -25.000000|
|nystrom_laplace|HyperBO|hits_1|18/18/3|611.166667|640.694444|-29.527778 [-54.250000, -16.500000]|4/3/11|PPO/side_encroachment/R1 -83.000000|
|nystrom_laplace|本文方法|hits_1|18/18/3|611.166667|485.361111|+125.805556 [+37.500000, +284.750000]|14/4/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_laplace|SDC-Scissor|hits_1|18/18/3|611.166667|513.888889|+97.277778 [+41.083333, +146.500000]|10/3/5|持续训练 DQN/cut_in_onset/R0 -126.000000|
|nystrom_laplace|SPECTRE|hits_1|18/18/3|611.166667|516.388889|+94.777778 [+62.750000, +136.000000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -99.000000|
|nystrom_rank_rss|Birchler|hits_1|18/18/3|608.250000|422.694444|+185.555556 [+154.916667, +213.750000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -78.000000|
|nystrom_rank_rss|DETOUR|hits_1|18/18/3|608.250000|514.916667|+93.333333 [+53.750000, +144.000000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -105.000000|
|nystrom_rank_rss|Huang-BO-RF|hits_1|18/18/3|608.250000|559.333333|+48.916667 [+15.000000, +111.250000]|9/4/5|PPO/cut_out_rear_gap/R0 -22.000000|
|nystrom_rank_rss|HyperBO|hits_1|18/18/3|608.250000|640.694444|-32.444444 [-61.000000, -17.000000]|3/3/12|PPO/side_encroachment/R1 -84.000000|
|nystrom_rank_rss|本文方法|hits_1|18/18/3|608.250000|485.361111|+122.888889 [+37.000000, +278.000000]|14/4/0|PPO/car_following_braking_onset/R0 +0.000000|
|nystrom_rank_rss|SDC-Scissor|hits_1|18/18/3|608.250000|513.888889|+94.361111 [+39.583333, +146.000000]|10/3/5|持续训练 DQN/cut_in_onset/R0 -136.000000|
|nystrom_rank_rss|SPECTRE|hits_1|18/18/3|608.250000|516.388889|+91.861111 [+56.000000, +135.500000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -109.000000|
|nystrom_rank_rss|nystrom_laplace|hits_1|18/18/3|608.250000|611.166667|-2.916667 [-6.750000, -0.500000]|3/6/9|PPO/cut_in_onset/R2 -12.000000|
|lazy_stride|Birchler|hits_5|18/18/3|634.222222|407.000000|+227.222222 [+176.166667, +305.000000]|18/0/0|SAC/cut_out_rear_gap/R0 +28.000000|
|lazy_stride|DETOUR|hits_5|18/18/3|634.222222|500.750000|+133.472222 [+103.416667, +156.500000]|18/0/0|PPO/car_following_braking_onset/R2 +1.000000|
|lazy_stride|Huang-BO-RF|hits_5|18/18/3|634.222222|606.055556|+28.166667 [+8.000000, +55.500000]|10/5/3|PPO/cut_in_onset/R0 -17.000000|
|lazy_stride|HyperBO|hits_5|18/18/3|634.222222|646.166667|-11.944444 [-25.250000, -3.583333]|5/3/10|持续训练 DQN/cut_in_onset/R0 -46.000000|
|lazy_stride|本文方法|hits_5|18/18/3|634.222222|594.388889|+39.833333 [+7.000000, +96.750000]|13/5/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|SDC-Scissor|hits_5|18/18/3|634.222222|500.583333|+133.638889 [+63.916667, +175.000000]|12/4/2|持续训练 DQN/cut_in_onset/R0 -21.000000|
|lazy_stride|SPECTRE|hits_5|18/18/3|634.222222|509.138889|+125.083333 [+101.250000, +145.000000]|17/0/1|持续训练 DQN/cut_in_onset/R0 -7.000000|
|nystrom_laplace|Birchler|hits_5|18/18/3|637.388889|407.000000|+230.388889 [+174.666667, +323.500000]|18/0/0|SAC/cut_out_rear_gap/R0 +28.000000|
|nystrom_laplace|DETOUR|hits_5|18/18/3|637.388889|500.750000|+136.638889 [+101.916667, +159.000000]|18/0/0|PPO/car_following_braking_onset/R2 +1.000000|
|nystrom_laplace|Huang-BO-RF|hits_5|18/18/3|637.388889|606.055556|+31.333333 [+0.500000, +74.000000]|9/5/4|PPO/cut_out_rear_gap/R0 -23.000000|
|nystrom_laplace|HyperBO|hits_5|18/18/3|637.388889|646.166667|-8.777778 [-14.500000, -5.083333]|4/3/11|SAC/side_encroachment/R0 -35.000000|
|nystrom_laplace|本文方法|hits_5|18/18/3|637.388889|594.388889|+43.000000 [-0.500000, +115.250000]|9/8/1|SAC/side_encroachment/R0 -1.000000|
|nystrom_laplace|SDC-Scissor|hits_5|18/18/3|637.388889|500.583333|+136.805556 [+62.416667, +193.500000]|13/4/1|PPO/cut_out_rear_gap/R1 -6.000000|
|nystrom_laplace|SPECTRE|hits_5|18/18/3|637.388889|509.138889|+128.250000 [+99.750000, +147.500000]|18/0/0|PPO/car_following_braking_onset/R2 +3.000000|
|nystrom_rank_rss|Birchler|hits_5|18/18/3|636.333333|407.000000|+229.333333 [+174.500000, +321.000000]|18/0/0|SAC/cut_out_rear_gap/R0 +28.000000|
|nystrom_rank_rss|DETOUR|hits_5|18/18/3|636.333333|500.750000|+135.583333 [+101.750000, +156.500000]|18/0/0|PPO/car_following_braking_onset/R2 +1.000000|
|nystrom_rank_rss|Huang-BO-RF|hits_5|18/18/3|636.333333|606.055556|+30.277778 [+0.000000, +71.500000]|9/4/5|PPO/cut_out_rear_gap/R0 -22.000000|
|nystrom_rank_rss|HyperBO|hits_5|18/18/3|636.333333|646.166667|-9.833333 [-15.000000, -5.250000]|4/3/11|SAC/side_encroachment/R0 -36.000000|
|nystrom_rank_rss|本文方法|hits_5|18/18/3|636.333333|594.388889|+41.944444 [-1.000000, +112.750000]|9/8/1|SAC/side_encroachment/R0 -2.000000|
|nystrom_rank_rss|SDC-Scissor|hits_5|18/18/3|636.333333|500.583333|+135.750000 [+62.250000, +191.000000]|13/3/2|PPO/cut_out_rear_gap/R1 -6.000000|
|nystrom_rank_rss|SPECTRE|hits_5|18/18/3|636.333333|509.138889|+127.194444 [+99.583333, +145.000000]|18/0/0|PPO/car_following_braking_onset/R2 +3.000000|
|nystrom_rank_rss|nystrom_laplace|hits_5|18/18/3|636.333333|637.388889|-1.055556 [-2.500000, -0.166667]|2/8/8|持续训练 DQN/side_encroachment/R1 -4.000000|
|lazy_stride|Birchler|hits_15|18/18/3|641.333333|401.416667|+239.916667 [+181.000000, +337.750000]|18/0/0|SAC/cut_out_rear_gap/R0 +28.000000|
|lazy_stride|DETOUR|hits_15|18/18/3|641.333333|495.583333|+145.750000 [+108.000000, +171.750000]|18/0/0|PPO/car_following_braking_onset/R2 +1.000000|
|lazy_stride|Huang-BO-RF|hits_15|18/18/3|641.333333|612.472222|+28.861111 [+5.000000, +60.500000]|10/5/3|PPO/cut_in_onset/R0 -17.000000|
|lazy_stride|HyperBO|hits_15|18/18/3|641.333333|644.166667|-2.833333 [-6.500000, -0.000000]|7/3/8|PPO/side_encroachment/R1 -21.000000|
|lazy_stride|本文方法|hits_15|18/18/3|641.333333|626.222222|+15.111111 [-1.500000, +39.750000]|10/7/1|SAC/side_encroachment/R0 -3.000000|
|lazy_stride|SDC-Scissor|hits_15|18/18/3|641.333333|496.000000|+145.333333 [+68.750000, +203.750000]|13/4/1|PPO/cut_out_rear_gap/R1 -1.000000|
|lazy_stride|SPECTRE|hits_15|18/18/3|641.333333|505.277778|+136.055556 [+105.166667, +157.500000]|18/0/0|PPO/car_following_braking_onset/R2 +3.000000|
|nystrom_laplace|Birchler|hits_15|18/18/3|640.111111|401.416667|+238.694444 [+178.583333, +344.000000]|18/0/0|SAC/cut_out_rear_gap/R0 +28.000000|
|nystrom_laplace|DETOUR|hits_15|18/18/3|640.111111|495.583333|+144.527778 [+105.583333, +178.000000]|18/0/0|PPO/car_following_braking_onset/R2 +1.000000|
|nystrom_laplace|Huang-BO-RF|hits_15|18/18/3|640.111111|612.472222|+27.638889 [-2.500000, +66.750000]|8/5/5|PPO/cut_out_rear_gap/R0 -22.000000|
|nystrom_laplace|HyperBO|hits_15|18/18/3|640.111111|644.166667|-4.055556 [-14.000000, +4.250000]|7/3/8|SAC/side_encroachment/R0 -34.000000|
|nystrom_laplace|本文方法|hits_15|18/18/3|640.111111|626.222222|+13.888889 [-9.000000, +46.000000]|8/8/2|SAC/side_encroachment/R0 -18.000000|
|nystrom_laplace|SDC-Scissor|hits_15|18/18/3|640.111111|496.000000|+144.111111 [+66.333333, +210.000000]|13/4/1|PPO/cut_out_rear_gap/R1 -2.000000|
|nystrom_laplace|SPECTRE|hits_15|18/18/3|640.111111|505.277778|+134.833333 [+102.750000, +163.750000]|18/0/0|PPO/car_following_braking_onset/R2 +3.000000|
|nystrom_rank_rss|Birchler|hits_15|18/18/3|639.583333|401.416667|+238.166667 [+178.250000, +343.250000]|18/0/0|SAC/cut_out_rear_gap/R0 +28.000000|
|nystrom_rank_rss|DETOUR|hits_15|18/18/3|639.583333|495.583333|+144.000000 [+105.250000, +177.250000]|18/0/0|PPO/car_following_braking_onset/R2 +1.000000|
|nystrom_rank_rss|Huang-BO-RF|hits_15|18/18/3|639.583333|612.472222|+27.111111 [-3.000000, +66.000000]|8/4/6|PPO/cut_out_rear_gap/R0 -22.000000|
|nystrom_rank_rss|HyperBO|hits_15|18/18/3|639.583333|644.166667|-4.583333 [-14.500000, +3.500000]|7/3/8|SAC/side_encroachment/R0 -35.000000|
|nystrom_rank_rss|本文方法|hits_15|18/18/3|639.583333|626.222222|+13.361111 [-9.500000, +45.250000]|7/8/3|SAC/side_encroachment/R0 -19.000000|
|nystrom_rank_rss|SDC-Scissor|hits_15|18/18/3|639.583333|496.000000|+143.583333 [+66.000000, +209.250000]|13/3/2|PPO/cut_out_rear_gap/R1 -5.000000|
|nystrom_rank_rss|SPECTRE|hits_15|18/18/3|639.583333|505.277778|+134.305556 [+102.416667, +163.000000]|18/0/0|PPO/car_following_braking_onset/R2 +3.000000|
|nystrom_rank_rss|nystrom_laplace|hits_15|18/18/3|639.583333|640.111111|-0.527778 [-0.750000, -0.333333]|2/10/6|持续训练 DQN/cut_in_onset/R1 -4.000000|
|lazy_stride|Birchler|hits_30|18/18/3|642.694444|400.000000|+242.694444 [+182.083333, +345.000000]|18/0/0|SAC/cut_out_rear_gap/R0 +28.000000|
|lazy_stride|DETOUR|hits_30|18/18/3|642.694444|494.083333|+148.611111 [+108.833333, +179.500000]|18/0/0|PPO/car_following_braking_onset/R2 +1.000000|
|lazy_stride|Huang-BO-RF|hits_30|18/18/3|642.694444|613.500000|+29.194444 [+4.500000, +61.750000]|10/5/3|PPO/cut_in_onset/R0 -17.000000|
|lazy_stride|HyperBO|hits_30|18/18/3|642.694444|643.361111|-0.666667 [-6.500000, +3.500000]|8/3/7|SAC/side_encroachment/R0 -19.000000|
|lazy_stride|本文方法|hits_30|18/18/3|642.694444|635.722222|+6.972222 [-4.000000, +20.500000]|9/5/4|SAC/side_encroachment/R0 -7.000000|
|lazy_stride|SDC-Scissor|hits_30|18/18/3|642.694444|494.555556|+148.138889 [+69.916667, +210.500000]|13/5/0|PPO/car_following_braking_onset/R0 +0.000000|
|lazy_stride|SPECTRE|hits_30|18/18/3|642.694444|504.111111|+138.583333 [+106.000000, +164.250000]|18/0/0|PPO/car_following_braking_onset/R2 +3.000000|
|nystrom_laplace|Birchler|hits_30|18/18/3|640.333333|400.000000|+240.333333 [+179.250000, +348.250000]|18/0/0|SAC/cut_out_rear_gap/R0 +28.000000|
|nystrom_laplace|DETOUR|hits_30|18/18/3|640.333333|494.083333|+146.250000 [+106.000000, +182.750000]|18/0/0|PPO/car_following_braking_onset/R2 +1.000000|
|nystrom_laplace|Huang-BO-RF|hits_30|18/18/3|640.333333|613.500000|+26.833333 [-3.000000, +65.000000]|8/5/5|PPO/cut_out_rear_gap/R0 -22.000000|
|nystrom_laplace|HyperBO|hits_30|18/18/3|640.333333|643.361111|-3.027778 [-14.000000, +6.750000]|7/4/7|SAC/side_encroachment/R0 -34.000000|
|nystrom_laplace|本文方法|hits_30|18/18/3|640.333333|635.722222|+4.611111 [-11.500000, +23.750000]|8/5/5|SAC/side_encroachment/R0 -22.000000|
|nystrom_laplace|SDC-Scissor|hits_30|18/18/3|640.333333|494.555556|+145.777778 [+67.083333, +213.750000]|13/4/1|PPO/cut_out_rear_gap/R1 -2.000000|
|nystrom_laplace|SPECTRE|hits_30|18/18/3|640.333333|504.111111|+136.222222 [+103.166667, +167.500000]|18/0/0|PPO/car_following_braking_onset/R2 +3.000000|
|nystrom_rank_rss|Birchler|hits_30|18/18/3|639.972222|400.000000|+239.972222 [+179.166667, +347.750000]|18/0/0|SAC/cut_out_rear_gap/R0 +28.000000|
|nystrom_rank_rss|DETOUR|hits_30|18/18/3|639.972222|494.083333|+145.888889 [+105.916667, +182.250000]|18/0/0|PPO/car_following_braking_onset/R2 +1.000000|
|nystrom_rank_rss|Huang-BO-RF|hits_30|18/18/3|639.972222|613.500000|+26.472222 [-3.500000, +64.500000]|8/4/6|PPO/cut_out_rear_gap/R0 -22.000000|
|nystrom_rank_rss|HyperBO|hits_30|18/18/3|639.972222|643.361111|-3.388889 [-14.500000, +6.250000]|8/3/7|SAC/side_encroachment/R0 -35.000000|
|nystrom_rank_rss|本文方法|hits_30|18/18/3|639.972222|635.722222|+4.250000 [-12.000000, +23.250000]|7/5/6|SAC/side_encroachment/R0 -23.000000|
|nystrom_rank_rss|SDC-Scissor|hits_30|18/18/3|639.972222|494.555556|+145.416667 [+67.000000, +213.250000]|13/3/2|PPO/cut_out_rear_gap/R1 -5.000000|
|nystrom_rank_rss|SPECTRE|hits_30|18/18/3|639.972222|504.111111|+135.861111 [+103.083333, +167.000000]|18/0/0|PPO/car_following_braking_onset/R2 +3.000000|
|nystrom_rank_rss|nystrom_laplace|hits_30|18/18/3|639.972222|640.333333|-0.361111 [-0.500000, -0.083333]|4/8/6|持续训练 DQN/cut_in_onset/R1 -4.000000|

## 有新增碰撞 15 项

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|lazy_stride|Birchler|新增@100|15/15/3|4.555556|3.712963|+0.842593 [-2.500000, +6.777778]|7/2/6|SAC/side_encroachment/R0 -5.000000|
|lazy_stride|DETOUR|新增@100|15/15/3|4.555556|3.351852|+1.203704 [-3.500000, +8.111111]|8/3/4|SAC/side_encroachment/R0 -8.000000|
|lazy_stride|Huang-BO-RF|新增@100|15/15/3|4.555556|14.425926|-9.870370 [-18.000000, -3.500000]|3/4/8|SAC/side_encroachment/R0 -36.000000|
|lazy_stride|HyperBO|新增@100|15/15/3|4.555556|8.305556|-3.750000 [-8.000000, -1.000000]|2/5/8|PPO/cut_in_onset/R2 -16.000000|
|lazy_stride|本文方法|新增@100|15/15/3|4.555556|4.555556|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|lazy_stride|SDC-Scissor|新增@100|15/15/3|4.555556|5.027778|-0.472222 [-2.750000, +1.333333]|7/4/4|持续训练 DQN/side_encroachment/R0 -9.000000|
|lazy_stride|SPECTRE|新增@100|15/15/3|4.555556|2.916667|+1.638889 [-0.250000, +4.666667]|7/6/2|PPO/cut_in_onset/R1 -7.000000|
|nystrom_laplace|Birchler|新增@100|15/15/3|4.555556|3.712963|+0.842593 [-2.500000, +6.777778]|7/2/6|SAC/side_encroachment/R0 -5.000000|
|nystrom_laplace|DETOUR|新增@100|15/15/3|4.555556|3.351852|+1.203704 [-3.500000, +8.111111]|8/3/4|SAC/side_encroachment/R0 -8.000000|
|nystrom_laplace|Huang-BO-RF|新增@100|15/15/3|4.555556|14.425926|-9.870370 [-18.000000, -3.500000]|3/4/8|SAC/side_encroachment/R0 -36.000000|
|nystrom_laplace|HyperBO|新增@100|15/15/3|4.555556|8.305556|-3.750000 [-8.000000, -1.000000]|2/5/8|PPO/cut_in_onset/R2 -16.000000|
|nystrom_laplace|本文方法|新增@100|15/15/3|4.555556|4.555556|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_laplace|SDC-Scissor|新增@100|15/15/3|4.555556|5.027778|-0.472222 [-2.750000, +1.333333]|7/4/4|持续训练 DQN/side_encroachment/R0 -9.000000|
|nystrom_laplace|SPECTRE|新增@100|15/15/3|4.555556|2.916667|+1.638889 [-0.250000, +4.666667]|7/6/2|PPO/cut_in_onset/R1 -7.000000|
|nystrom_rank_rss|Birchler|新增@100|15/15/3|4.555556|3.712963|+0.842593 [-2.500000, +6.777778]|7/2/6|SAC/side_encroachment/R0 -5.000000|
|nystrom_rank_rss|DETOUR|新增@100|15/15/3|4.555556|3.351852|+1.203704 [-3.500000, +8.111111]|8/3/4|SAC/side_encroachment/R0 -8.000000|
|nystrom_rank_rss|Huang-BO-RF|新增@100|15/15/3|4.555556|14.425926|-9.870370 [-18.000000, -3.500000]|3/4/8|SAC/side_encroachment/R0 -36.000000|
|nystrom_rank_rss|HyperBO|新增@100|15/15/3|4.555556|8.305556|-3.750000 [-8.000000, -1.000000]|2/5/8|PPO/cut_in_onset/R2 -16.000000|
|nystrom_rank_rss|本文方法|新增@100|15/15/3|4.555556|4.555556|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_rank_rss|SDC-Scissor|新增@100|15/15/3|4.555556|5.027778|-0.472222 [-2.750000, +1.333333]|7/4/4|持续训练 DQN/side_encroachment/R0 -9.000000|
|nystrom_rank_rss|SPECTRE|新增@100|15/15/3|4.555556|2.916667|+1.638889 [-0.250000, +4.666667]|7/6/2|PPO/cut_in_onset/R1 -7.000000|
|nystrom_rank_rss|nystrom_laplace|新增@100|15/15/3|4.555556|4.555556|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|lazy_stride|Birchler|C(100)|15/15/3|68.851852|35.064815|+33.787037 [+30.111111, +37.500000]|15/0/0|PPO/cut_out_rear_gap/R2 +8.000000|
|lazy_stride|DETOUR|C(100)|15/15/3|68.851852|48.212963|+20.638889 [+8.250000, +27.000000]|15/0/0|持续训练 DQN/cut_in_onset/R0 +1.000000|
|lazy_stride|Huang-BO-RF|C(100)|15/15/3|68.851852|67.101852|+1.750000 [-4.000000, +12.250000]|7/0/8|PPO/cut_out_rear_gap/R2 -22.000000|
|lazy_stride|HyperBO|C(100)|15/15/3|68.851852|68.138889|+0.712963 [-7.111111, +7.750000]|8/2/5|PPO/cut_in_onset/R1 -23.000000|
|lazy_stride|本文方法|C(100)|15/15/3|68.851852|68.851852|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|lazy_stride|SDC-Scissor|C(100)|15/15/3|68.851852|35.675926|+33.175926 [+21.777778, +41.000000]|13/0/2|PPO/cut_in_onset/R2 -7.000000|
|lazy_stride|SPECTRE|C(100)|15/15/3|68.851852|58.250000|+10.601852 [+2.750000, +21.555556]|11/1/3|SAC/cut_out_rear_gap/R0 -3.000000|
|nystrom_laplace|Birchler|C(100)|15/15/3|68.851852|35.064815|+33.787037 [+30.111111, +37.500000]|15/0/0|PPO/cut_out_rear_gap/R2 +8.000000|
|nystrom_laplace|DETOUR|C(100)|15/15/3|68.851852|48.212963|+20.638889 [+8.250000, +27.000000]|15/0/0|持续训练 DQN/cut_in_onset/R0 +1.000000|
|nystrom_laplace|Huang-BO-RF|C(100)|15/15/3|68.851852|67.101852|+1.750000 [-4.000000, +12.250000]|7/0/8|PPO/cut_out_rear_gap/R2 -22.000000|
|nystrom_laplace|HyperBO|C(100)|15/15/3|68.851852|68.138889|+0.712963 [-7.111111, +7.750000]|8/2/5|PPO/cut_in_onset/R1 -23.000000|
|nystrom_laplace|本文方法|C(100)|15/15/3|68.851852|68.851852|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_laplace|SDC-Scissor|C(100)|15/15/3|68.851852|35.675926|+33.175926 [+21.777778, +41.000000]|13/0/2|PPO/cut_in_onset/R2 -7.000000|
|nystrom_laplace|SPECTRE|C(100)|15/15/3|68.851852|58.250000|+10.601852 [+2.750000, +21.555556]|11/1/3|SAC/cut_out_rear_gap/R0 -3.000000|
|nystrom_rank_rss|Birchler|C(100)|15/15/3|68.851852|35.064815|+33.787037 [+30.111111, +37.500000]|15/0/0|PPO/cut_out_rear_gap/R2 +8.000000|
|nystrom_rank_rss|DETOUR|C(100)|15/15/3|68.851852|48.212963|+20.638889 [+8.250000, +27.000000]|15/0/0|持续训练 DQN/cut_in_onset/R0 +1.000000|
|nystrom_rank_rss|Huang-BO-RF|C(100)|15/15/3|68.851852|67.101852|+1.750000 [-4.000000, +12.250000]|7/0/8|PPO/cut_out_rear_gap/R2 -22.000000|
|nystrom_rank_rss|HyperBO|C(100)|15/15/3|68.851852|68.138889|+0.712963 [-7.111111, +7.750000]|8/2/5|PPO/cut_in_onset/R1 -23.000000|
|nystrom_rank_rss|本文方法|C(100)|15/15/3|68.851852|68.851852|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_rank_rss|SDC-Scissor|C(100)|15/15/3|68.851852|35.675926|+33.175926 [+21.777778, +41.000000]|13/0/2|PPO/cut_in_onset/R2 -7.000000|
|nystrom_rank_rss|SPECTRE|C(100)|15/15/3|68.851852|58.250000|+10.601852 [+2.750000, +21.555556]|11/1/3|SAC/cut_out_rear_gap/R0 -3.000000|
|nystrom_rank_rss|nystrom_laplace|C(100)|15/15/3|68.851852|68.851852|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|lazy_stride|Birchler|Q90|15/15/3|811.694444|1673.222222|-861.527778 [-1191.500000, -511.750000]|15/0/0|持续训练 DQN/cut_in_onset/R0 -128.000000|
|lazy_stride|DETOUR|Q90|15/15/3|811.694444|1561.129630|-749.435185 [-1142.000000, -328.750000]|15/0/0|持续训练 DQN/cut_in_onset/R0 -102.000000|
|lazy_stride|Huang-BO-RF|Q90|15/15/3|811.694444|841.092593|-29.398148 [-70.250000, -8.500000]|10/1/4|PPO/cut_in_onset/R2 +248.000000|
|lazy_stride|HyperBO|Q90|15/15/3|811.694444|1039.009259|-227.314815 [-573.500000, -12.000000]|9/0/6|PPO/cut_in_onset/R2 +141.000000|
|lazy_stride|本文方法|Q90|15/15/3|811.694444|806.462963|+5.231481 [+1.444444, +9.000000]|4/1/10|PPO/cut_in_onset/R1 +26.000000|
|lazy_stride|SDC-Scissor|Q90|15/15/3|811.694444|1240.407407|-428.712963 [-664.000000, -275.888889]|13/0/2|PPO/cut_in_onset/R2 +140.000000|
|lazy_stride|SPECTRE|Q90|15/15/3|811.694444|1510.166667|-698.472222 [-950.500000, -321.250000]|15/0/0|持续训练 DQN/cut_in_onset/R0 -71.000000|
|nystrom_laplace|Birchler|Q90|15/15/3|827.972222|1673.222222|-845.250000 [-1161.000000, -511.750000]|15/0/0|持续训练 DQN/cut_in_onset/R0 -128.000000|
|nystrom_laplace|DETOUR|Q90|15/15/3|827.972222|1561.129630|-733.157407 [-1111.500000, -328.750000]|15/0/0|持续训练 DQN/cut_in_onset/R0 -102.000000|
|nystrom_laplace|Huang-BO-RF|Q90|15/15/3|827.972222|841.092593|-13.120370 [-70.250000, +22.000000]|9/0/6|PPO/cut_in_onset/R2 +247.000000|
|nystrom_laplace|HyperBO|Q90|15/15/3|827.972222|1039.009259|-211.037037 [-543.000000, -12.000000]|6/2/7|PPO/cut_in_onset/R2 +140.000000|
|nystrom_laplace|本文方法|Q90|15/15/3|827.972222|806.462963|+21.509259 [+5.250000, +39.500000]|1/1/13|SAC/side_encroachment/R0 +79.000000|
|nystrom_laplace|SDC-Scissor|Q90|15/15/3|827.972222|1240.407407|-412.435185 [-633.500000, -257.555556]|13/0/2|PPO/cut_in_onset/R2 +139.000000|
|nystrom_laplace|SPECTRE|Q90|15/15/3|827.972222|1510.166667|-682.194444 [-920.000000, -321.250000]|15/0/0|持续训练 DQN/cut_in_onset/R0 -71.000000|
|nystrom_rank_rss|Birchler|Q90|15/15/3|826.018519|1673.222222|-847.203704 [-1172.000000, -511.500000]|15/0/0|持续训练 DQN/cut_in_onset/R0 -132.000000|
|nystrom_rank_rss|DETOUR|Q90|15/15/3|826.018519|1561.129630|-735.111111 [-1122.500000, -328.500000]|15/0/0|持续训练 DQN/cut_in_onset/R0 -106.000000|
|nystrom_rank_rss|Huang-BO-RF|Q90|15/15/3|826.018519|841.092593|-15.074074 [-70.000000, +13.777778]|9/0/6|PPO/cut_in_onset/R2 +279.000000|
|nystrom_rank_rss|HyperBO|Q90|15/15/3|826.018519|1039.009259|-212.990741 [-554.000000, -11.750000]|8/0/7|PPO/cut_in_onset/R2 +172.000000|
|nystrom_rank_rss|本文方法|Q90|15/15/3|826.018519|806.462963|+19.555556 [+5.500000, +28.500000]|1/2/12|PPO/cut_out_rear_gap/R0 +74.000000|
|nystrom_rank_rss|SDC-Scissor|Q90|15/15/3|826.018519|1240.407407|-414.388889 [-644.500000, -252.666667]|13/0/2|PPO/cut_in_onset/R2 +171.000000|
|nystrom_rank_rss|SPECTRE|Q90|15/15/3|826.018519|1510.166667|-684.148148 [-931.000000, -321.000000]|15/0/0|持续训练 DQN/cut_in_onset/R0 -75.000000|
|nystrom_rank_rss|nystrom_laplace|Q90|15/15/3|826.018519|827.972222|-1.953704 [-11.000000, +4.888889]|8/2/5|PPO/cut_in_onset/R2 +32.000000|
|lazy_stride|Birchler|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|lazy_stride|DETOUR|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|lazy_stride|Huang-BO-RF|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|lazy_stride|HyperBO|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|lazy_stride|本文方法|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|lazy_stride|SDC-Scissor|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|lazy_stride|SPECTRE|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_laplace|Birchler|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_laplace|DETOUR|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_laplace|Huang-BO-RF|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_laplace|HyperBO|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_laplace|本文方法|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_laplace|SDC-Scissor|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_laplace|SPECTRE|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_rank_rss|Birchler|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_rank_rss|DETOUR|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_rank_rss|Huang-BO-RF|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_rank_rss|HyperBO|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_rank_rss|本文方法|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_rank_rss|SDC-Scissor|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_rank_rss|SPECTRE|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|
|nystrom_rank_rss|nystrom_laplace|未越线比例|15/15/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/15/0|PPO/cut_in_onset/R0 +0.000000|

## 受控串行计时

|左臂|右臂|指标|任务/配对/块|左均值|右均值|左减右 [95% 区间]|胜/平/负|最差任务及差值|
|---|---|---|---:|---:|---:|---|---|---|
|lazy_stride|本文方法|Q90|3/3/3|545.666667|545.000000|+0.666667 [-1.000000, +3.000000]|1/1/1|持续训练 DQN/side_encroachment/R0 +3.000000|
|nystrom_laplace|本文方法|Q90|3/3/3|547.666667|545.000000|+2.666667 [+0.000000, +5.000000]|0/1/2|PPO/cut_out_rear_gap/R2 +5.000000|
|nystrom_rank_rss|本文方法|Q90|3/3/3|547.333333|545.000000|+2.333333 [+0.000000, +4.000000]|0/1/2|PPO/cut_out_rear_gap/R2 +4.000000|
|lazy_stride|本文方法|Q50|3/3/3|288.333333|288.333333|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_laplace|本文方法|Q50|3/3/3|288.333333|288.333333|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_rank_rss|本文方法|Q50|3/3/3|288.333333|288.333333|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|lazy_stride|本文方法|AUC@500|3/3/3|0.518221|0.518324|-0.000103 [-0.000246, -0.000004]|0/0/3|SAC/cut_out_rear_gap/R0 -0.000246|
|nystrom_laplace|本文方法|AUC@500|3/3/3|0.517575|0.518324|-0.000749 [-0.002000, +0.000000]|0/1/2|PPO/cut_out_rear_gap/R2 -0.002000|
|nystrom_rank_rss|本文方法|AUC@500|3/3/3|0.518799|0.518324|+0.000475 [-0.000246, +0.001645]|2/0/1|SAC/cut_out_rear_gap/R0 -0.000246|
|lazy_stride|本文方法|C(100)|3/3/3|52.666667|52.666667|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_laplace|本文方法|C(100)|3/3/3|52.666667|52.666667|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_rank_rss|本文方法|C(100)|3/3/3|52.666667|52.666667|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|lazy_stride|本文方法|新增@100|3/3/3|7.000000|7.000000|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_laplace|本文方法|新增@100|3/3/3|7.000000|7.000000|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_rank_rss|本文方法|新增@100|3/3/3|7.000000|7.000000|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|lazy_stride|本文方法|未越线比例|3/3/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_laplace|本文方法|未越线比例|3/3/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_rank_rss|本文方法|未越线比例|3/3/3|0.000000|0.000000|+0.000000 [+0.000000, +0.000000]|0/3/0|PPO/cut_out_rear_gap/R2 +0.000000|
|lazy_stride|本文方法|付费查询|3/3/3|690.333333|689.333333|+1.000000 [+0.000000, +3.000000]|0/2/1|持续训练 DQN/side_encroachment/R0 +3.000000|
|nystrom_laplace|本文方法|付费查询|3/3/3|690.333333|689.333333|+1.000000 [+0.000000, +3.000000]|0/2/1|持续训练 DQN/side_encroachment/R0 +3.000000|
|nystrom_rank_rss|本文方法|付费查询|3/3/3|690.333333|689.333333|+1.000000 [+0.000000, +3.000000]|0/2/1|持续训练 DQN/side_encroachment/R0 +3.000000|
|lazy_stride|本文方法|adaptation_s|3/3/3|16.363017|40.444317|-24.081300 [-66.955048, -2.029042]|3/0/0|SAC/cut_out_rear_gap/R0 -2.029042|
|nystrom_laplace|本文方法|adaptation_s|3/3/3|11.586293|40.444317|-28.858024 [-85.492331, -0.338797]|3/0/0|PPO/cut_out_rear_gap/R2 -0.338797|
|nystrom_rank_rss|本文方法|adaptation_s|3/3/3|12.572213|40.444317|-27.872104 [-83.602118, +0.191750]|2/0/1|PPO/cut_out_rear_gap/R2 +0.191750|
|lazy_stride|本文方法|selection_s|3/3/3|1.939535|29.283202|-27.343667 [-58.673430, -9.207287]|3/0/0|SAC/cut_out_rear_gap/R0 -9.207287|
|nystrom_laplace|本文方法|selection_s|3/3/3|1.980851|29.283202|-27.302351 [-58.572481, -9.206214]|3/0/0|SAC/cut_out_rear_gap/R0 -9.206214|
|nystrom_rank_rss|本文方法|selection_s|3/3/3|1.967231|29.283202|-27.315971 [-58.617171, -9.198980]|3/0/0|SAC/cut_out_rear_gap/R0 -9.198980|
|lazy_stride|本文方法|wall_s|3/3/3|19.380556|70.848958|-51.468401 [-125.682725, -11.266968]|3/0/0|SAC/cut_out_rear_gap/R0 -11.266968|
|nystrom_laplace|本文方法|wall_s|3/3/3|14.703999|70.848958|-56.144959 [-144.024946, -9.944118]|3/0/0|SAC/cut_out_rear_gap/R0 -9.944118|
|nystrom_rank_rss|本文方法|wall_s|3/3/3|15.742820|70.848958|-55.106138 [-142.086686, -9.337937]|3/0/0|SAC/cut_out_rear_gap/R0 -9.337937|
|lazy_stride|本文方法|cpu_mb|3/3/3|948.541667|744.608073|+203.933594 [+131.132812, +270.394531]|0/0/3|SAC/cut_out_rear_gap/R0 +270.394531|
|nystrom_laplace|本文方法|cpu_mb|3/3/3|601.994792|744.608073|-142.613281 [-302.664062, -44.625000]|3/0/0|SAC/cut_out_rear_gap/R0 -44.625000|
|nystrom_rank_rss|本文方法|cpu_mb|3/3/3|757.156250|744.608073|+12.548177 [-163.261719, +121.589844]|1/0/2|SAC/cut_out_rear_gap/R0 +121.589844|
|lazy_stride|本文方法|hits_measured|3/3/3|402.333333|342.333333|+60.000000 [+0.000000, +180.000000]|1/2/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_laplace|本文方法|hits_measured|3/3/3|416.333333|342.333333|+74.000000 [+0.000000, +222.000000]|1/2/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_rank_rss|本文方法|hits_measured|3/3/3|413.000000|342.333333|+70.666667 [+0.000000, +212.000000]|1/2/0|PPO/cut_out_rear_gap/R2 +0.000000|
|lazy_stride|本文方法|hits_0.5|3/3/3|408.333333|373.666667|+34.666667 [+0.000000, +104.000000]|1/2/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_laplace|本文方法|hits_0.5|3/3/3|416.333333|373.666667|+42.666667 [+0.000000, +128.000000]|1/2/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_rank_rss|本文方法|hits_0.5|3/3/3|415.333333|373.666667|+41.666667 [+0.000000, +125.000000]|1/2/0|PPO/cut_out_rear_gap/R2 +0.000000|
|lazy_stride|本文方法|hits_1|3/3/3|412.333333|389.333333|+23.000000 [+0.000000, +69.000000]|1/2/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_laplace|本文方法|hits_1|3/3/3|416.333333|389.333333|+27.000000 [+0.000000, +81.000000]|1/2/0|PPO/cut_out_rear_gap/R2 +0.000000|
|nystrom_rank_rss|本文方法|hits_1|3/3/3|415.666667|389.333333|+26.333333 [+0.000000, +79.000000]|1/2/0|PPO/cut_out_rear_gap/R2 +0.000000|
|lazy_stride|本文方法|hits_5|3/3/3|415.333333|409.333333|+6.000000 [-1.000000, +19.000000]|1/1/1|SAC/cut_out_rear_gap/R0 -1.000000|
|nystrom_laplace|本文方法|hits_5|3/3/3|416.333333|409.333333|+7.000000 [-1.000000, +22.000000]|1/1/1|SAC/cut_out_rear_gap/R0 -1.000000|
|nystrom_rank_rss|本文方法|hits_5|3/3/3|416.000000|409.333333|+6.666667 [-1.000000, +21.000000]|1/1/1|SAC/cut_out_rear_gap/R0 -1.000000|
|lazy_stride|本文方法|hits_15|3/3/3|415.666667|414.666667|+1.000000 [-1.000000, +4.000000]|1/1/1|SAC/cut_out_rear_gap/R0 -1.000000|
|nystrom_laplace|本文方法|hits_15|3/3/3|416.333333|414.666667|+1.666667 [-1.000000, +6.000000]|1/1/1|SAC/cut_out_rear_gap/R0 -1.000000|
|nystrom_rank_rss|本文方法|hits_15|3/3/3|416.000000|414.666667|+1.333333 [-1.000000, +5.000000]|1/1/1|SAC/cut_out_rear_gap/R0 -1.000000|
|lazy_stride|本文方法|hits_30|3/3/3|416.000000|416.000000|+0.000000 [-1.000000, +1.000000]|1/1/1|SAC/cut_out_rear_gap/R0 -1.000000|
|nystrom_laplace|本文方法|hits_30|3/3/3|416.333333|416.000000|+0.333333 [-1.000000, +2.000000]|1/1/1|SAC/cut_out_rear_gap/R0 -1.000000|
|nystrom_rank_rss|本文方法|hits_30|3/3/3|416.000000|416.000000|+0.000000 [-1.000000, +1.000000]|1/1/1|SAC/cut_out_rear_gap/R0 -1.000000|
